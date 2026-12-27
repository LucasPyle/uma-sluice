"""Kernel-as-Witness dual-budget admission & cooperative reclaim engine.

Core invariant (given truthful telemetry and declared peaks):
  For every active process p:
    B_p = ri_phys_footprint(p) when p's first open lease was granted
    R_p = sum of reserved unified bytes across p's active leases
    M_p = max(0, footprint_now(p) - B_p)       # materialized, kernel-measured
    U_p = max(0, R_p - M_p)                    # promised, not yet materialized

  Admit candidate (req_unified, req_gpu) iff:
    used_unified + sum_p(U_p)     + req_unified + guard_unified <= unified_limit
    wired_now    + sum_p(U_gpu_p) + req_gpu     + guard_gpu     <= gpu_wired_limit

- Eliminates double-counting as allocations materialize in kernel telemetry.
- Eliminates global drain-lock deadlocks.
- Never frees unmaterialized promises on silent EOF while the process generation is still alive.
- Fails closed on unavailable/stale telemetry or critical memory pressure.
- Splits gpu_wired_limit into per-lease in-process allocator ceilings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import secrets
import threading
from typing import Any

from .telemetry import TelemetryProvider
from .types import (
    Budgets,
    LeaseRecord,
    PressureLevel,
    Priority,
    ProcessIdentity,
    ReclaimCommand,
    ReclaimLevel,
    TelemetrySnapshot,
    ThermalState,
)
from .units import require_non_negative_int


@dataclass(frozen=True)
class AdmissionOutcome:
    granted: bool
    lease: LeaseRecord | None = None
    apply_ceilings: dict[str, Any] = field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None
    retry_after_ms: int | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class _ReclaimTracker:
    level: ReclaimLevel
    issued_ns: int
    deadline_ns: int
    need_unified_bytes: int
    need_gpu_bytes: int
    acknowledged: bool = False


class SluiceEngine:
    """Thread-safe Kernel-as-Witness dual-budget scheduler and reclaim planner."""

    def __init__(
        self,
        telemetry: TelemetryProvider,
        budgets: Budgets,
        *,
        epoch: int = 1,
        start_warming: bool = False,
    ) -> None:
        self.telemetry = telemetry
        self.budgets = budgets
        self.epoch = epoch
        self._lock = threading.RLock()
        self._leases: dict[str, LeaseRecord] = {}
        self._pid_baselines: dict[int, tuple[ProcessIdentity, int]] = {}
        self._active_reclaims: dict[str, _ReclaimTracker] = {}
        self._started_ns = telemetry.now_ns()
        self._warming_until_ns = (
            self._started_ns + int(budgets.warming_window_s * 1_000_000_000)
            if start_warming
            else self._started_ns
        )
        self._last_non_normal_pressure_ns: int = 0
        self._last_snapshot: TelemetrySnapshot | None = None
        self._events: list[dict[str, Any]] = []
        self._grants_total = 0
        self._denials_total = 0
        self._reclaims_issued = 0

    # --- Telemetry & State Helpers ---

    def _record_event(self, kind: str, **data: Any) -> None:
        ev = {"ts_ns": self.telemetry.now_ns(), "kind": kind, **data}
        self._events.append(ev)
        if len(self._events) > 200:
            del self._events[: len(self._events) - 200]

    def update_snapshot(self, snap: TelemetrySnapshot | None = None) -> TelemetrySnapshot:
        """Refresh or ingest the latest telemetry snapshot."""
        s = snap if snap is not None else self.telemetry.sample()
        with self._lock:
            self._last_snapshot = s
            if s.ok and s.pressure in (PressureLevel.WARNING, PressureLevel.CRITICAL):
                self._last_non_normal_pressure_ns = s.sampled_ns
            return s

    def _fresh_snapshot(self) -> TelemetrySnapshot:
        now = self.telemetry.now_ns()
        snap = self._last_snapshot
        max_age_ns = self.budgets.max_telemetry_age_ms * 1_000_000
        if snap is None or (now - snap.sampled_ns) > max_age_ns:
            snap = self.update_snapshot()
        return snap

    def is_warming(self, now_ns: int | None = None) -> bool:
        t = self.telemetry.now_ns() if now_ns is None else now_ns
        return t < self._warming_until_ns

    def _reconcile_disconnected_locked(self, now_ns: int) -> None:
        """Drop disconnected leases ONLY after kernel process exit or grace + reconciliation."""
        grace_ns = int(self.budgets.disconnect_grace_s * 1_000_000_000)
        to_remove: list[str] = []
        for lid, lease in self._leases.items():
            if lease.disconnected_ns is None:
                continue
            if not self.telemetry.process_alive(lease.identity):
                to_remove.append(lid)
            elif (now_ns - lease.disconnected_ns) >= grace_ns:
                # Process is still alive after silent disconnect: keep conservative charge
                # only until it exits, OR if its footprint already absorbed its reservation.
                fp, _, err = self.telemetry.process_footprint(lease.identity.pid)
                if err is not None or fp is None:
                    to_remove.append(lid)
                else:
                    base = self._pid_baselines.get(lease.identity.pid, (lease.identity, lease.baseline_footprint_bytes))[1]
                    if max(0, fp - base) >= lease.unified_bytes:
                        # Allocation is now reflected in kernel used_unified; safe to drop unmaterialized promise.
                        to_remove.append(lid)
        for lid in to_remove:
            removed = self._leases.pop(lid, None)
            self._active_reclaims.pop(lid, None)
            if removed is not None:
                self._cleanup_pid_baseline_locked(removed.identity.pid)
                self._record_event("reconciled_disconnect", lease_id=lid, pid=removed.identity.pid)

    def _cleanup_pid_baseline_locked(self, pid: int) -> None:
        if not any(l.identity.pid == pid for l in self._leases.values()):
            self._pid_baselines.pop(pid, None)

    def _unmaterialized_locked(self) -> tuple[int, int, dict[int, int]]:
        """Compute (sum_U_unified, sum_U_gpu, per_pid_materialized) using Kernel-as-Witness."""
        by_pid: dict[int, list[LeaseRecord]] = {}
        for lease in self._leases.values():
            by_pid.setdefault(lease.identity.pid, []).append(lease)

        u_unified_total = 0
        u_gpu_total = 0
        mat_by_pid: dict[int, int] = {}

        for pid, leases in by_pid.items():
            r_unified = sum(l.unified_bytes for l in leases)
            r_gpu = sum(l.current_gpu_limit_bytes for l in leases)
            ident, base_fp = self._pid_baselines.get(pid, (leases[0].identity, leases[0].baseline_footprint_bytes))
            fp, start_abstime, err = self.telemetry.process_footprint(pid)
            if err is not None or fp is None:
                # Process exited or unreadable: if dead and disconnected, reconcile drops it;
                # if unreadable while connected, fail conservatively (assume 0 materialized).
                m_p = 0
            elif ident.start_abstime is not None and start_abstime is not None and start_abstime != ident.start_abstime:
                # PID was reused by another process! Original process exited.
                m_p = 0
            else:
                m_p = max(0, fp - base_fp)
            mat_by_pid[pid] = m_p
            u_unified_total += max(0, r_unified - m_p)
            # GPU wired memory is a subset of footprint; credit at most m_p conservatively.
            u_gpu_total += max(0, r_gpu - min(m_p, r_gpu))

        return u_unified_total, u_gpu_total, mat_by_pid

    def headroom(self, snap: TelemetrySnapshot | None = None) -> dict[str, Any]:
        """Compute current available unified & gpu_wired headroom."""
        with self._lock:
            now = self.telemetry.now_ns()
            self._reconcile_disconnected_locked(now)
            s = snap if snap is not None else self._fresh_snapshot()
            u_uni, u_gpu, _ = self._unmaterialized_locked()
            uni_used_eff = s.used_unified_bytes + u_uni
            gpu_used_eff = s.wired_bytes + u_gpu
            uni_avail = max(0, self.budgets.unified_limit_bytes - self.budgets.guard_unified_bytes - uni_used_eff)
            gpu_avail = max(0, self.budgets.gpu_wired_limit_bytes - self.budgets.guard_gpu_bytes - gpu_used_eff)
            return {
                "ok": s.ok,
                "used_unified_bytes": s.used_unified_bytes,
                "wired_bytes": s.wired_bytes,
                "unmaterialized_unified_bytes": u_uni,
                "unmaterialized_gpu_bytes": u_gpu,
                "effective_unified_bytes": uni_used_eff,
                "effective_gpu_bytes": gpu_used_eff,
                "unified_available_bytes": uni_avail,
                "gpu_available_bytes": gpu_avail,
                "pressure": s.pressure.label,
            }

    def _compute_apply_ceilings(self, unified_bytes: int, gpu_bytes: int) -> dict[str, Any]:
        """Derive per-lease in-process allocator ceilings for MLX & PyTorch MPS."""
        rec_max = max(1, self.budgets.gpu_wired_limit_bytes)
        mps_frac = round(min(1.0, max(0.05, gpu_bytes / rec_max)), 4) if gpu_bytes > 0 else 0.0
        return {
            "mlx_wired_limit_bytes": gpu_bytes,
            "mlx_memory_limit_bytes": unified_bytes,
            "mps_memory_fraction": mps_frac,
        }

    # --- Admission ---

    def try_acquire(
        self,
        *,
        conn_id: str,
        client_name: str,
        runtime: str,
        label: str,
        identity: ProcessIdentity,
        unified_bytes: int,
        gpu_bytes: int | None = None,
        priority: Priority = Priority.STANDARD,
        preemptible: bool | None = None,
        killable: bool = False,
        reclaim_cost: int = 10,
        caps: tuple[str, ...] = (),
        parent_lease_id: str | None = None,
        snap: TelemetrySnapshot | None = None,
    ) -> AdmissionOutcome:
        """Attempt immediate non-blocking admission under both budgets."""
        req_uni = require_non_negative_int(unified_bytes, name="unified_bytes")
        req_gpu = req_uni if gpu_bytes is None else require_non_negative_int(gpu_bytes, name="gpu_bytes")
        if req_gpu > req_uni:
            return AdmissionOutcome(
                granted=False,
                error_code="invalid_request",
                error_message="gpu_bytes cannot exceed unified_bytes on unified memory",
            )
        is_preemptible = (priority <= Priority.BATCH) if preemptible is None else bool(preemptible)
        if priority == Priority.INTERACTIVE:
            is_preemptible = False  # Interactive leases are never preempted

        with self._lock:
            now = self.telemetry.now_ns()
            self._reconcile_disconnected_locked(now)

            if self.is_warming(now):
                rem_ms = max(100, int((self._warming_until_ns - now) / 1_000_000))
                self._denials_total += 1
                return AdmissionOutcome(
                    granted=False,
                    error_code="warming",
                    error_message="Broker is in post-restart warming window accepting reattach tokens",
                    retry_after_ms=rem_ms,
                )

            s = snap if snap is not None else self._fresh_snapshot()
            if not s.ok:
                self._denials_total += 1
                return AdmissionOutcome(
                    granted=False,
                    error_code="telemetry_unavailable",
                    error_message=f"Fail-closed: macOS telemetry unavailable ({s.error})",
                    retry_after_ms=1000,
                )

            # Pressure policy
            if s.pressure == PressureLevel.CRITICAL:
                self._denials_total += 1
                return AdmissionOutcome(
                    granted=False,
                    error_code="memory_pressure",
                    error_message="Fail-closed: macOS memory pressure is CRITICAL",
                    retry_after_ms=3000,
                    detail={"pressure": s.pressure.label},
                )
            if s.pressure == PressureLevel.WARNING and priority <= Priority.BATCH:
                self._denials_total += 1
                return AdmissionOutcome(
                    granted=False,
                    error_code="memory_pressure",
                    error_message="Background/batch admission paused while macOS memory pressure is WARNING",
                    retry_after_ms=3000,
                    detail={"pressure": s.pressure.label},
                )
            # Stabilization hold for background after non-normal pressure clears
            recovery_ns = int(self.budgets.pressure_recovery_s * 1_000_000_000)
            if (
                priority == Priority.BACKGROUND
                and self._last_non_normal_pressure_ns > 0
                and (now - self._last_non_normal_pressure_ns) < recovery_ns
            ):
                rem_ms = max(250, int((recovery_ns - (now - self._last_non_normal_pressure_ns)) / 1_000_000))
                self._denials_total += 1
                return AdmissionOutcome(
                    granted=False,
                    error_code="memory_pressure",
                    error_message="Waiting for post-pressure stabilization window before resuming background work",
                    retry_after_ms=rem_ms,
                )

            # Thermal policy: pause background at SERIOUS, batch at CRITICAL (interactive stays responsive)
            if s.thermal >= ThermalState.SERIOUS and priority == Priority.BACKGROUND:
                self._denials_total += 1
                return AdmissionOutcome(
                    granted=False,
                    error_code="thermal_pressure",
                    error_message=f"Background admission paused while macOS thermal state is {s.thermal.label.upper()}",
                    retry_after_ms=5000,
                    detail={"thermal": s.thermal.label},
                )
            if s.thermal >= ThermalState.CRITICAL and priority == Priority.BATCH:
                self._denials_total += 1
                return AdmissionOutcome(
                    granted=False,
                    error_code="thermal_pressure",
                    error_message="Batch admission paused while macOS thermal state is CRITICAL",
                    retry_after_ms=5000,
                    detail={"thermal": s.thermal.label},
                )

            # Validate hierarchical parent_lease_id (resident model handle owned by same conn + PID)
            if parent_lease_id is not None:
                parent = self._leases.get(parent_lease_id)
                if parent is None or parent.conn_id != conn_id or parent.identity.pid != identity.pid:
                    self._denials_total += 1
                    return AdmissionOutcome(
                        granted=False,
                        error_code="invalid_parent_lease",
                        error_message="parent_lease_id must refer to an active lease owned by the same connection and PID",
                    )
                if parent.release_when_children_done:
                    self._denials_total += 1
                    return AdmissionOutcome(
                        granted=False,
                        error_code="invalid_parent_lease",
                        error_message="parent lease is draining and cannot accept new child requests",
                    )

            # Budget inequalities
            u_uni, u_gpu, _ = self._unmaterialized_locked()
            uni_ceiling = self.budgets.unified_limit_bytes - self.budgets.guard_unified_bytes
            gpu_ceiling = self.budgets.gpu_wired_limit_bytes - self.budgets.guard_gpu_bytes

            projected_uni = s.used_unified_bytes + u_uni + req_uni
            projected_gpu = s.wired_bytes + u_gpu + req_gpu

            if projected_uni > uni_ceiling or projected_gpu > gpu_ceiling:
                self._denials_total += 1
                uni_avail = max(0, uni_ceiling - (s.used_unified_bytes + u_uni))
                gpu_avail = max(0, gpu_ceiling - (s.wired_bytes + u_gpu))
                return AdmissionOutcome(
                    granted=False,
                    error_code="insufficient_memory",
                    error_message=(
                        f"Insufficient unified/GPU budget: requested unified={req_uni}, gpu={req_gpu}; "
                        f"available unified={uni_avail}, gpu={gpu_avail}"
                    ),
                    retry_after_ms=2000,
                    detail={
                        "requested_unified_bytes": req_uni,
                        "requested_gpu_bytes": req_gpu,
                        "unified_available_bytes": uni_avail,
                        "gpu_available_bytes": gpu_avail,
                        "deficit_unified_bytes": max(0, projected_uni - uni_ceiling),
                        "deficit_gpu_bytes": max(0, projected_gpu - gpu_ceiling),
                    },
                )

            # Capture process baseline B_p if this is the first open lease for this PID
            if identity.pid not in self._pid_baselines:
                fp, start_abs, err = self.telemetry.process_footprint(identity.pid)
                base_fp = fp if (err is None and fp is not None) else 0
                ident = ProcessIdentity(
                    uid=identity.uid,
                    pid=identity.pid,
                    pidversion=identity.pidversion,
                    start_abstime=identity.start_abstime if identity.start_abstime is not None else start_abs,
                )
                self._pid_baselines[identity.pid] = (ident, base_fp)
            else:
                ident, base_fp = self._pid_baselines[identity.pid]

            lease_id = f"L_{secrets.token_hex(8)}"
            reattach_token = secrets.token_hex(32)
            lease = LeaseRecord(
                lease_id=lease_id,
                reattach_token=reattach_token,
                conn_id=conn_id,
                client_name=client_name,
                runtime=runtime,
                label=label or client_name,
                identity=ident,
                unified_bytes=req_uni,
                gpu_bytes=req_gpu,
                priority=priority,
                preemptible=is_preemptible,
                killable=bool(killable),
                reclaim_cost=max(0, int(reclaim_cost)),
                caps=tuple(caps),
                granted_ns=now,
                baseline_footprint_bytes=base_fp,
                current_gpu_limit_bytes=req_gpu,
                parent_lease_id=parent_lease_id,
            )
            self._leases[lease_id] = lease
            self._grants_total += 1
            self._record_event(
                "granted",
                lease_id=lease_id,
                client=client_name,
                priority=priority.label,
                unified_bytes=req_uni,
                gpu_bytes=req_gpu,
            )
            return AdmissionOutcome(
                granted=True,
                lease=lease,
                apply_ceilings=self._compute_apply_ceilings(req_uni, req_gpu),
            )

    def reattach(
        self,
        *,
        conn_id: str,
        lease_id: str,
        reattach_token: str,
        client_name: str,
        runtime: str,
        label: str,
        identity: ProcessIdentity,
        unified_bytes: int,
        gpu_bytes: int | None,
        priority: Priority,
        preemptible: bool,
        killable: bool = False,
        caps: tuple[str, ...] = (),
    ) -> AdmissionOutcome:
        """Re-register an already-running lease during post-restart warming."""
        req_uni = require_non_negative_int(unified_bytes, name="unified_bytes")
        req_gpu = req_uni if gpu_bytes is None else require_non_negative_int(gpu_bytes, name="gpu_bytes")
        if not lease_id or len(reattach_token) < 32:
            return AdmissionOutcome(granted=False, error_code="invalid_request", error_message="invalid reattach credentials")

        with self._lock:
            now = self.telemetry.now_ns()
            existing = self._leases.get(lease_id)
            if existing is not None:
                if not secrets.compare_digest(existing.reattach_token, reattach_token):
                    return AdmissionOutcome(granted=False, error_code="lease_not_found", error_message="reattach token mismatch")
                existing.conn_id = conn_id
                existing.disconnected_ns = None
                return AdmissionOutcome(
                    granted=True,
                    lease=existing,
                    apply_ceilings=self._compute_apply_ceilings(existing.unified_bytes, existing.current_gpu_limit_bytes),
                )

            if not self.is_warming(now):
                return AdmissionOutcome(
                    granted=False,
                    error_code="lease_not_found",
                    error_message="reattach only accepted for unknown leases during warming window",
                )

            # During warming, kernel already reflects what's materialized; baseline = 0 so M_p = fp.
            fp, start_abs, err = self.telemetry.process_footprint(identity.pid)
            ident = ProcessIdentity(
                uid=identity.uid,
                pid=identity.pid,
                pidversion=identity.pidversion,
                start_abstime=identity.start_abstime if identity.start_abstime is not None else start_abs,
            )
            if identity.pid not in self._pid_baselines:
                self._pid_baselines[identity.pid] = (ident, 0)
            lease = LeaseRecord(
                lease_id=lease_id,
                reattach_token=reattach_token,
                conn_id=conn_id,
                client_name=client_name,
                runtime=runtime,
                label=label or client_name,
                identity=ident,
                unified_bytes=req_uni,
                gpu_bytes=req_gpu,
                priority=priority,
                preemptible=bool(preemptible) and priority != Priority.INTERACTIVE,
                killable=bool(killable),
                reclaim_cost=10,
                caps=tuple(caps),
                granted_ns=now,
                baseline_footprint_bytes=0 if (err is None and fp is not None) else 0,
                current_gpu_limit_bytes=req_gpu,
                reattach_only=True,
            )
            self._leases[lease_id] = lease
            self._record_event("reattached", lease_id=lease_id, client=client_name, pid=ident.pid)
            return AdmissionOutcome(
                granted=True,
                lease=lease,
                apply_ceilings=self._compute_apply_ceilings(req_uni, req_gpu),
            )

    def release(self, *, conn_id: str, lease_id: str) -> bool:
        """Voluntary release by the owning connection.

        If this lease is a resident-model parent with active child request leases,
        defer parent removal until the last child releases so weight charges never
        vanish underneath active streams.
        """
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None or lease.conn_id != conn_id:
                return False
            active_children = [l for l in self._leases.values() if l.parent_lease_id == lease_id]
            if active_children:
                lease.release_when_children_done = True
                self._record_event("parent_release_deferred", lease_id=lease_id, active_children=len(active_children))
                return True
            parent_id = lease.parent_lease_id
            self._leases.pop(lease_id, None)
            self._active_reclaims.pop(lease_id, None)
            self._cleanup_pid_baseline_locked(lease.identity.pid)
            self._record_event("released", lease_id=lease_id, client=lease.client_name)
            # If this was the last child of a deferred parent, release the parent now.
            if parent_id is not None:
                parent = self._leases.get(parent_id)
                if parent is not None and parent.release_when_children_done:
                    if not any(l.parent_lease_id == parent_id for l in self._leases.values()):
                        self._leases.pop(parent_id, None)
                        self._active_reclaims.pop(parent_id, None)
                        self._cleanup_pid_baseline_locked(parent.identity.pid)
                        self._record_event("released_deferred_parent", lease_id=parent_id)
            return True

    def on_disconnect(self, conn_id: str) -> int:
        """Handle unexpected socket EOF conservatively (verify process exit before freeing U_p)."""
        with self._lock:
            now = self.telemetry.now_ns()
            affected = 0
            for lease in list(self._leases.values()):
                if lease.conn_id != conn_id:
                    continue
                affected += 1
                if not self.telemetry.process_alive(lease.identity):
                    self._leases.pop(lease.lease_id, None)
                    self._active_reclaims.pop(lease.lease_id, None)
                    self._cleanup_pid_baseline_locked(lease.identity.pid)
                    self._record_event("exited_on_disconnect", lease_id=lease.lease_id, pid=lease.identity.pid)
                else:
                    lease.disconnected_ns = now
                    self._record_event("disconnected_alive", lease_id=lease.lease_id, pid=lease.identity.pid)
            return affected

    # --- Cooperative Reclaim Planner ---

    def plan_reclaim(
        self,
        *,
        requester_priority: Priority,
        need_unified_bytes: int,
        need_gpu_bytes: int,
        reason: str = "higher_priority_waiter",
    ) -> list[ReclaimCommand]:
        """Select lower-priority victims and emit the next escalation step."""
        with self._lock:
            now = self.telemetry.now_ns()
            hold_ns = int(self.budgets.anti_thrash_hold_s * 1_000_000_000)

            candidates: list[LeaseRecord] = []
            for lease in self._leases.values():
                if lease.disconnected_ns is not None:
                    continue
                if lease.priority >= requester_priority:
                    continue
                if lease.priority == Priority.INTERACTIVE:
                    continue
                if not lease.preemptible and not lease.killable:
                    continue
                tracker = self._active_reclaims.get(lease.lease_id)
                if tracker is not None and now < tracker.deadline_ns and not tracker.acknowledged:
                    continue  # Give current step until its deadline
                if tracker is None and lease.last_reclaim_ns > 0 and (now - lease.last_reclaim_ns) < hold_ns:
                    continue  # Anti-thrash hold window
                candidates.append(lease)

            # Sort victims: lowest priority, lowest reclaim_cost, largest bytes
            candidates.sort(key=lambda l: (int(l.priority), l.reclaim_cost, -(l.unified_bytes + l.current_gpu_limit_bytes)))

            cmds: list[ReclaimCommand] = []
            for victim in candidates:
                tracker = self._active_reclaims.get(victim.lease_id)
                next_level = self._next_reclaim_level(victim, tracker, need_unified_bytes, need_gpu_bytes)
                if next_level is None:
                    continue

                deadline_ms = {
                    ReclaimLevel.TRIM: 250,
                    ReclaimLevel.UNWIRE: 250,
                    ReclaimLevel.SHED: 2000,
                    ReclaimLevel.YIELD: 8000,
                    ReclaimLevel.EVICT: 10000,
                }[next_level]

                target_gpu = victim.current_gpu_limit_bytes
                if next_level == ReclaimLevel.UNWIRE:
                    target_gpu = max(0, victim.current_gpu_limit_bytes - max(need_gpu_bytes, victim.current_gpu_limit_bytes // 2))

                cmd = ReclaimCommand(
                    lease_id=victim.lease_id,
                    conn_id=victim.conn_id,
                    level=next_level,
                    need_unified_bytes=need_unified_bytes,
                    need_gpu_bytes=need_gpu_bytes,
                    target_gpu_limit_bytes=target_gpu,
                    deadline_ms=deadline_ms,
                    reason=reason,
                )
                self._active_reclaims[victim.lease_id] = _ReclaimTracker(
                    level=next_level,
                    issued_ns=now,
                    deadline_ns=now + deadline_ms * 1_000_000,
                    need_unified_bytes=need_unified_bytes,
                    need_gpu_bytes=need_gpu_bytes,
                )
                victim.last_reclaim_ns = now
                victim.reclaim_count += 1
                self._reclaims_issued += 1
                self._record_event(
                    "reclaim_issued",
                    lease_id=victim.lease_id,
                    client=victim.client_name,
                    level=next_level.value,
                    need_unified_bytes=need_unified_bytes,
                    need_gpu_bytes=need_gpu_bytes,
                )
                cmds.append(cmd)
            return cmds

    def _next_reclaim_level(
        self,
        victim: LeaseRecord,
        tracker: _ReclaimTracker | None,
        need_unified: int,
        need_gpu: int,
    ) -> ReclaimLevel | None:
        caps = set(victim.caps)
        ladder: list[ReclaimLevel] = []
        if "trim" in caps:
            ladder.append(ReclaimLevel.TRIM)
        if "unwire" in caps and need_gpu > 0:
            ladder.append(ReclaimLevel.UNWIRE)
        if "shed" in caps:
            ladder.append(ReclaimLevel.SHED)
        if "yield" in caps or victim.preemptible:
            ladder.append(ReclaimLevel.YIELD)
        if victim.killable:
            ladder.append(ReclaimLevel.EVICT)
        if not ladder:
            return None
        if tracker is None:
            return ladder[0]
        try:
            idx = ladder.index(tracker.level)
        except ValueError:
            return ladder[0]
        if idx + 1 < len(ladder):
            return ladder[idx + 1]
        return None

    def note_reclaimed(
        self,
        *,
        conn_id: str,
        lease_id: str,
        level: str,
        status: str = "done",
        freed_est_bytes: int = 0,
        new_gpu_limit_bytes: int | None = None,
    ) -> bool:
        """Record client reclaim acknowledgement (never credits memory without telemetry)."""
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None or lease.conn_id != conn_id:
                return False
            tracker = self._active_reclaims.get(lease_id)
            if tracker is not None:
                tracker.acknowledged = True
            if level == ReclaimLevel.UNWIRE.value and new_gpu_limit_bytes is not None:
                # Only reduce GPU ceiling; never allow a reclaim reply to raise it.
                lease.current_gpu_limit_bytes = min(lease.current_gpu_limit_bytes, max(0, int(new_gpu_limit_bytes)))
            self._record_event(
                "reclaim_ack",
                lease_id=lease_id,
                level=level,
                status=status,
                freed_est_bytes=max(0, int(freed_est_bytes)),
            )
            return True

    # --- Inspection ---

    def status(self, *, conn_id: str | None = None, include_all_leases: bool = False) -> dict[str, Any]:
        with self._lock:
            now = self.telemetry.now_ns()
            self._reconcile_disconnected_locked(now)
            snap = self._fresh_snapshot()
            hr = self.headroom(snap)

            leases_out = []
            for lease in self._leases.values():
                if include_all_leases or (conn_id is not None and lease.conn_id == conn_id):
                    leases_out.append(lease.public_summary(include_id=True))

            return {
                "epoch": self.epoch,
                "state": "warming" if self.is_warming(now) else "ready",
                "budgets": self.budgets.to_dict(),
                "telemetry": snap.to_dict(),
                "headroom": hr,
                "active_lease_count": len(self._leases),
                "leases": leases_out,
                "stats": {
                    "grants_total": self._grants_total,
                    "denials_total": self._denials_total,
                    "reclaims_issued": self._reclaims_issued,
                },
                "recent_events": self._events[-15:],
            }
