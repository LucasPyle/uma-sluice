"""Kernel-as-Witness dual-budget admission & cooperative reclaim engine (v0.2 hardened).

Core invariants (verified against an independent accounting oracle):
1. Coordinated sampling order (fixes sample-skew double-spend):
   Active process footprints are sampled BEFORE host `used_unified` & `wired_bytes`.
   Therefore any allocation counted as materialized in `M_g` is guaranteed to be
   reflected in `used_unified`, so `used_unified + sum_g(U_g)` never dips below
   true occupancy.
2. Process-generation keyed accounting `(uid, pid, pidversion, start_abstime)`:
   A reused PID can never inherit an earlier process's baseline or leases.
3. Independent & footprint-attributed GPU wired accounting:
   When the first active GPU lease is granted, `W_0 = s.wired_bytes` is recorded.
   While GPU leases remain active, host wired growth `max(0, s.wired_bytes - W_0)`
   is credited against outstanding GPU reservations ONLY up to the measured physical
   footprint growth `sum_g min(M_g, R_gpu,g)` of active GPU-holding generations:
   `attr_wired = min(max(0, s.wired_bytes - W_0), sum_{g: R_gpu,g > 0} min(M_g, R_gpu,g))`,
   `U_gpu = max(0, R_gpu - attr_wired)`.
   Thus ordinary CPU RAM growth (`s.wired_bytes == W_0`) never unlocks GPU wired
   reservations, AND unrelated external wired allocations (`M_g == 0`) can never
   silently erase unmaterialized managed GPU promises.
4. Conservative disconnect & fail-closed telemetry:
   Distinguishes confirmed exit (`ESRCH` / generation mismatch) from inspection
   errors (`EPERM`, kept conservatively). Multi-lease disconnects reconcile only
   against the generation's aggregate reservation, never one lease at a time.
5. Process-wide allocator ceilings sum all active leases for that process generation
   so child leases never shrink a resident model's wired ceiling.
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

GenKey = tuple[int, int, int | None, int | None]


_RECLAIM_SEVERITY_RANK: dict[ReclaimLevel, int] = {
    ReclaimLevel.TRIM: 0,
    ReclaimLevel.UNWIRE: 1,
    ReclaimLevel.SHED: 2,
    ReclaimLevel.YIELD: 3,
    ReclaimLevel.EVICT: 4,
}


def _gen_key(ident: ProcessIdentity) -> GenKey:
    return (ident.uid, ident.pid, ident.pidversion, ident.start_abstime)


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
        # Keyed by exact process generation (uid, pid, pidversion, start_abstime) -> baseline footprint
        self._gen_baselines: dict[GenKey, int] = {}
        # Host wired_bytes observed when active GPU leases transitioned from 0 -> >0
        self._gpu_wired_baseline: int | None = None
        self._active_reclaims: dict[str, _ReclaimTracker] = {}
        self._started_ns = telemetry.now_ns()
        self._warming_until_ns = (
            self._started_ns + int(budgets.warming_window_s * 1_000_000_000)
            if start_warming
            else self._started_ns
        )
        self._last_non_normal_pressure_ns: int = 0
        self._last_snapshot: TelemetrySnapshot | None = None
        self._last_gen_footprints: dict[GenKey, int | None] = {}
        self._events: list[dict[str, Any]] = []
        self._grants_total = 0
        self._denials_total = 0
        self._reclaims_issued = 0

    # --- Coordinated Sampling & Accounting Helpers ---

    def _record_event(self, kind: str, **data: Any) -> None:
        ev = {"ts_ns": self.telemetry.now_ns(), "kind": kind, **data}
        self._events.append(ev)
        if len(self._events) > 200:
            del self._events[: len(self._events) - 200]

    def _sample_coordinated_locked(self) -> tuple[TelemetrySnapshot, dict[GenKey, int | None]]:
        """Sample active process footprints FIRST, then host VM telemetry immediately AFTER.

        This strict ordering guarantees `used_unified` incorporates any growth already
        visible in `process_footprint`, preventing inter-sample double-spend.
        """
        active_gens: dict[GenKey, ProcessIdentity] = {}
        for lease in self._leases.values():
            gk = _gen_key(lease.identity)
            active_gens[gk] = lease.identity

        gen_fps: dict[GenKey, int | None] = {}
        for gk, ident in active_gens.items():
            fp, start_abs, err = self.telemetry.process_footprint(ident.pid)
            if err is not None or fp is None:
                gen_fps[gk] = None
            elif ident.start_abstime is not None and start_abs is not None and start_abs != ident.start_abstime:
                gen_fps[gk] = None  # PID was reused by a different generation
            else:
                gen_fps[gk] = fp

        snap = self.telemetry.sample()
        self._last_snapshot = snap
        self._last_gen_footprints = gen_fps
        if snap.ok and snap.pressure in (PressureLevel.WARNING, PressureLevel.CRITICAL):
            self._last_non_normal_pressure_ns = snap.sampled_ns
        return snap, gen_fps

    def update_snapshot(self, snap: TelemetrySnapshot | None = None) -> TelemetrySnapshot:
        """Refresh coordinated telemetry snapshot (ignores caller-supplied stale snapshots)."""
        with self._lock:
            if snap is not None:
                # Only accept explicit snapshot when no active leases can skew against it
                if not self._leases:
                    self._last_snapshot = snap
                    self._last_gen_footprints = {}
                    if snap.ok and snap.pressure in (PressureLevel.WARNING, PressureLevel.CRITICAL):
                        self._last_non_normal_pressure_ns = snap.sampled_ns
                    return snap
            s, _ = self._sample_coordinated_locked()
            return s

    def is_warming(self, now_ns: int | None = None) -> bool:
        t = self.telemetry.now_ns() if now_ns is None else now_ns
        return t < self._warming_until_ns

    def _alive_status(self, identity: ProcessIdentity) -> str:
        if hasattr(self.telemetry, "process_alive_status"):
            return str(self.telemetry.process_alive_status(identity))
        return "alive" if self.telemetry.process_alive(identity) else "exited"

    def _reconcile_disconnected_locked(self, now_ns: int, gen_fps: dict[GenKey, int | None]) -> None:
        """Reconcile disconnected leases strictly per process generation."""
        grace_ns = int(self.budgets.disconnect_grace_s * 1_000_000_000)

        # Group ALL leases by generation so we never delete multiple leases when only 1 materialized
        by_gen: dict[GenKey, list[LeaseRecord]] = {}
        for lease in self._leases.values():
            by_gen.setdefault(_gen_key(lease.identity), []).append(lease)

        to_remove: list[str] = []
        for gk, leases in by_gen.items():
            disconn = [l for l in leases if l.disconnected_ns is not None]
            if not disconn:
                continue
            ident = leases[0].identity
            status = self._alive_status(ident)
            if status == "exited":
                # Confirmed kernel exit -> all disconnected leases for this generation are gone
                to_remove.extend(l.lease_id for l in disconn)
                continue
            if status == "unknown":
                # Inspection error (e.g. EPERM) -> fail conservative, keep charges intact!
                continue
            # Process is confirmed alive: only retire disconnected leases if ALL leases for this
            # generation are disconnected, past grace, AND aggregate materialized >= aggregate reserved.
            if len(disconn) == len(leases) and all((now_ns - (l.disconnected_ns or now_ns)) >= grace_ns for l in disconn):
                fp = gen_fps.get(gk)
                if fp is not None:
                    base = self._gen_baselines.get(gk, leases[0].baseline_footprint_bytes)
                    mat = max(0, fp - base)
                    total_res = sum(l.unified_bytes for l in leases)
                    if mat >= total_res:
                        to_remove.extend(l.lease_id for l in disconn)

        for lid in to_remove:
            removed = self._leases.pop(lid, None)
            self._active_reclaims.pop(lid, None)
            if removed is not None:
                self._cleanup_after_removal_locked(_gen_key(removed.identity))
                self._record_event("reconciled_disconnect", lease_id=lid, pid=removed.identity.pid)

    def _cleanup_after_removal_locked(self, gk: GenKey) -> None:
        if not any(_gen_key(l.identity) == gk for l in self._leases.values()):
            self._gen_baselines.pop(gk, None)
        if not any(l.current_gpu_limit_bytes > 0 for l in self._leases.values()):
            self._gpu_wired_baseline = None

    def _unmaterialized_locked(
        self,
        snap: TelemetrySnapshot,
        gen_fps: dict[GenKey, int | None],
    ) -> tuple[int, int]:
        """Compute (sum_U_unified, sum_U_gpu) using coordinated snapshots.

        - Unified: per-generation `max(0, R_unified - M_gen)` where `M_gen` was measured
          strictly before `snap.used_unified_bytes`.
        - GPU wired: host wired growth `max(0, snap.wired_bytes - W_0)` is bounded by
          `sum_m_gpu_gens` (the measured physical footprint growth of active GPU-holding
          process generations, capped per generation by its active GPU reservation).
          Ordinary CPU RAM growth (`wired_growth == 0`) never credits GPU budget, and
          unrelated external wired growth (`M_gen == 0`) never erases managed GPU promises.
        """
        by_gen: dict[GenKey, list[LeaseRecord]] = {}
        r_gpu_total = 0
        for lease in self._leases.values():
            by_gen.setdefault(_gen_key(lease.identity), []).append(lease)
            r_gpu_total += lease.current_gpu_limit_bytes

        u_unified_total = 0
        sum_m_gpu_gens = 0
        for gk, leases in by_gen.items():
            r_unified = sum(l.unified_bytes for l in leases)
            r_gpu_gen = sum(l.current_gpu_limit_bytes for l in leases)
            base_fp = self._gen_baselines.get(gk, leases[0].baseline_footprint_bytes)
            fp = gen_fps.get(gk)
            if fp is None:
                # Process unreadable or exited -> credit 0 materialized (stay conservative)
                m_g = 0
            else:
                m_g = max(0, fp - base_fp)
            u_unified_total += max(0, r_unified - m_g)
            if r_gpu_gen > 0:
                sum_m_gpu_gens += min(m_g, r_gpu_gen)

        if r_gpu_total <= 0:
            u_gpu_total = 0
        else:
            w0 = snap.wired_bytes if self._gpu_wired_baseline is None else self._gpu_wired_baseline
            wired_growth = max(0, snap.wired_bytes - w0)
            attributed_wired_growth = min(wired_growth, sum_m_gpu_gens)
            u_gpu_total = max(0, r_gpu_total - attributed_wired_growth)

        return u_unified_total, u_gpu_total

    def headroom(self, *, refresh: bool = True) -> dict[str, Any]:
        """Compute current available unified & gpu_wired headroom."""
        with self._lock:
            now = self.telemetry.now_ns()
            if refresh or self._last_snapshot is None:
                s, gen_fps = self._sample_coordinated_locked()
            else:
                s, gen_fps = self._last_snapshot, self._last_gen_footprints
            self._reconcile_disconnected_locked(now, gen_fps)
            u_uni, u_gpu = self._unmaterialized_locked(s, gen_fps)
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
                "thermal": s.thermal.label,
            }

    def _compute_process_ceilings_locked(self, gk: GenKey) -> dict[str, Any]:
        """Compute process-wide allocator ceilings as the sum across all active leases of `gk`."""
        uni_sum = sum(l.unified_bytes for l in self._leases.values() if _gen_key(l.identity) == gk)
        gpu_sum = sum(l.current_gpu_limit_bytes for l in self._leases.values() if _gen_key(l.identity) == gk)
        rec_max = max(1, self.budgets.effective_mps_denominator_bytes)
        mps_frac = round(min(1.0, max(0.0, gpu_sum / rec_max)), 4) if gpu_sum > 0 else 0.0
        return {
            "mlx_wired_limit_bytes": gpu_sum,
            "mlx_memory_limit_bytes": uni_sum,
            "mps_memory_fraction": mps_frac,
        }

    def _pool_used_bytes_locked(self, pool: str) -> int:
        return sum(l.unified_bytes for l in self._leases.values() if l.pool == pool)

    def _combined_pool_used_bytes_locked(self) -> int:
        return sum(l.unified_bytes for l in self._leases.values() if l.pool is not None)

    def _slot_usage_locked(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for skind, slim in self.budgets.slot_limits.items():
            groups: dict[str, int] = {}
            for l in self._leases.values():
                if l.slot_kind == skind:
                    gkey = l.slot_group if l.slot_group else f"anon:{l.lease_id}"
                    groups[gkey] = groups.get(gkey, 0) + 1
            out[skind] = {
                "limit": slim,
                "active_groups": len(groups),
                "groups": groups,
            }
        return out

    def _check_pool_and_slot_locked(
        self,
        *,
        req_uni: int,
        pool: str | None,
        slot_kind: str | None,
        slot_group: str | None,
        slot_group_concurrency: int,
    ) -> AdmissionOutcome | None:
        if pool is not None:
            if self.budgets.pool_limits_bytes and pool not in self.budgets.pool_limits_bytes:
                return AdmissionOutcome(
                    granted=False,
                    error_code="invalid_request",
                    error_message=f"Unknown memory pool {pool!r}",
                )
            plim = self.budgets.pool_limits_bytes.get(pool)
            if plim is not None:
                pused = self._pool_used_bytes_locked(pool)
                if req_uni > plim:
                    return AdmissionOutcome(
                        granted=False,
                        error_code="exceeds_budget",
                        error_message=f"Requested unified={req_uni} exceeds pool {pool!r} limit={plim}",
                        detail={"pool": pool, "pool_limit_bytes": plim, "requested_unified_bytes": req_uni},
                    )
                if pused + req_uni > plim:
                    return AdmissionOutcome(
                        granted=False,
                        error_code="insufficient_memory",
                        error_message=f"Pool {pool!r} budget full: used={pused}, requested={req_uni}, limit={plim}",
                        retry_after_ms=1000,
                        detail={
                            "pool": pool,
                            "pool_used_bytes": pused,
                            "pool_limit_bytes": plim,
                            "deficit_unified_bytes": (pused + req_uni) - plim,
                            "deficit_gpu_bytes": 0,
                        },
                    )
            if self.budgets.combined_pool_limit_bytes is not None:
                cused = self._combined_pool_used_bytes_locked()
                clim = self.budgets.combined_pool_limit_bytes
                if cused + req_uni > clim:
                    return AdmissionOutcome(
                        granted=False,
                        error_code="insufficient_memory",
                        error_message=f"Combined pool budget full: used={cused}, requested={req_uni}, limit={clim}",
                        retry_after_ms=1000,
                        detail={
                            "pool": pool,
                            "combined_pool_used_bytes": cused,
                            "combined_pool_limit_bytes": clim,
                            "deficit_unified_bytes": (cused + req_uni) - clim,
                            "deficit_gpu_bytes": 0,
                        },
                    )

        if slot_kind is not None:
            slim = self.budgets.slot_limits.get(slot_kind)
            if slim is not None:
                active_same_group = [
                    l for l in self._leases.values()
                    if l.slot_kind == slot_kind and slot_group and l.slot_group == slot_group
                ]
                if active_same_group:
                    eff_conc = min(
                        max(1, int(slot_group_concurrency)),
                        min(max(1, l.slot_group_concurrency) for l in active_same_group),
                    )
                    if len(active_same_group) >= eff_conc:
                        return AdmissionOutcome(
                            granted=False,
                            error_code="slot_busy",
                            error_message=(
                                f"Slot {slot_kind!r} group {slot_group!r} at concurrency cap "
                                f"({len(active_same_group)}/{eff_conc})"
                            ),
                            retry_after_ms=500,
                            detail={
                                "slot_kind": slot_kind,
                                "slot_group": slot_group,
                                "active_in_group": len(active_same_group),
                                "group_concurrency": eff_conc,
                            },
                        )
                else:
                    active_groups = {
                        (l.slot_group if l.slot_group else f"anon:{l.lease_id}")
                        for l in self._leases.values()
                        if l.slot_kind == slot_kind
                    }
                    if len(active_groups) >= slim:
                        return AdmissionOutcome(
                            granted=False,
                            error_code="slot_busy",
                            error_message=(
                                f"Capability slot {slot_kind!r} busy ({len(active_groups)}/{slim} active groups)"
                            ),
                            retry_after_ms=500,
                            detail={
                                "slot_kind": slot_kind,
                                "active_groups": sorted(active_groups),
                                "slot_limit": slim,
                            },
                        )
        return None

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
        pool: str | None = None,
        daemon_id: str | None = None,
        slot_kind: str | None = None,
        slot_group: str | None = None,
        slot_group_concurrency: int = 1,
    ) -> AdmissionOutcome:
        """Attempt immediate non-blocking admission under coordinated telemetry."""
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
            is_preemptible = False

        with self._lock:
            now = self.telemetry.now_ns()
            if self.is_warming(now):
                rem_ms = max(100, int((self._warming_until_ns - now) / 1_000_000))
                self._denials_total += 1
                return AdmissionOutcome(
                    granted=False,
                    error_code="warming",
                    error_message="Broker is in post-restart warming window accepting reattach tokens",
                    retry_after_ms=rem_ms,
                )

            # Coordinated fresh sample (footprints -> host VM) eliminates inter-sample double-spend!
            s, gen_fps = self._sample_coordinated_locked()
            self._reconcile_disconnected_locked(now, gen_fps)

            if not s.ok:
                self._denials_total += 1
                return AdmissionOutcome(
                    granted=False,
                    error_code="telemetry_unavailable",
                    error_message=f"Fail-closed: macOS telemetry unavailable ({s.error})",
                    retry_after_ms=1000,
                )

            # Memory pressure policy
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

            # Thermal policy: pause background at SERIOUS/UNKNOWN, batch at CRITICAL (interactive stays responsive)
            if priority == Priority.BACKGROUND and (s.thermal == ThermalState.UNKNOWN or s.thermal >= ThermalState.SERIOUS):
                self._denials_total += 1
                return AdmissionOutcome(
                    granted=False,
                    error_code="thermal_pressure",
                    error_message=f"Background admission paused while macOS thermal state is {s.thermal.label.upper()}",
                    retry_after_ms=5000,
                    detail={"thermal": s.thermal.label},
                )
            if priority == Priority.BATCH and s.thermal >= ThermalState.CRITICAL:
                self._denials_total += 1
                return AdmissionOutcome(
                    granted=False,
                    error_code="thermal_pressure",
                    error_message="Batch admission paused while macOS thermal state is CRITICAL",
                    retry_after_ms=5000,
                    detail={"thermal": s.thermal.label},
                )

            # Resolve exact caller process identity & baseline footprint
            fp_caller, start_abs_caller, err_caller = self.telemetry.process_footprint(identity.pid)
            if err_caller is not None or fp_caller is None:
                self._denials_total += 1
                return AdmissionOutcome(
                    granted=False,
                    error_code="telemetry_unavailable",
                    error_message=f"Cannot read caller process footprint for pid {identity.pid}: {err_caller}",
                    retry_after_ms=1000,
                )
            ident = ProcessIdentity(
                uid=identity.uid,
                pid=identity.pid,
                pidversion=identity.pidversion,
                start_abstime=identity.start_abstime if identity.start_abstime is not None else start_abs_caller,
            )
            gk = _gen_key(ident)

            # Validate 1-level hierarchical parent_lease_id (must belong to same conn + process generation)
            if parent_lease_id is not None:
                parent = self._leases.get(parent_lease_id)
                if parent is None or parent.conn_id != conn_id or _gen_key(parent.identity) != gk:
                    self._denials_total += 1
                    return AdmissionOutcome(
                        granted=False,
                        error_code="invalid_parent_lease",
                        error_message="parent_lease_id must refer to an active lease owned by the same connection and process generation",
                    )
                if parent.parent_lease_id is not None:
                    self._denials_total += 1
                    return AdmissionOutcome(
                        granted=False,
                        error_code="invalid_parent_lease",
                        error_message="nested parent leases beyond one level are not permitted",
                    )
                if parent.release_when_children_done:
                    self._denials_total += 1
                    return AdmissionOutcome(
                        granted=False,
                        error_code="invalid_parent_lease",
                        error_message="parent lease is draining and cannot accept new child requests",
                    )

            # Enforce named pool limits and capability slot semaphores before host ceiling check
            ps_deny = self._check_pool_and_slot_locked(
                req_uni=req_uni,
                pool=pool,
                slot_kind=slot_kind,
                slot_group=slot_group,
                slot_group_concurrency=max(1, int(slot_group_concurrency)),
            )
            if ps_deny is not None:
                self._denials_total += 1
                return ps_deny

            # Budget inequalities
            u_uni, u_gpu = self._unmaterialized_locked(s, gen_fps)
            uni_ceiling = self.budgets.unified_limit_bytes - self.budgets.guard_unified_bytes
            gpu_ceiling = self.budgets.gpu_wired_limit_bytes - self.budgets.guard_gpu_bytes
            if req_uni > uni_ceiling or req_gpu > gpu_ceiling:
                self._denials_total += 1
                return AdmissionOutcome(
                    granted=False,
                    error_code="exceeds_budget",
                    error_message=(
                        f"Requested unified={req_uni}, gpu={req_gpu} exceeds total usable ceiling "
                        f"unified={uni_ceiling}, gpu={gpu_ceiling}"
                    ),
                    retry_after_ms=None,
                    detail={
                        "requested_unified_bytes": req_uni,
                        "requested_gpu_bytes": req_gpu,
                        "usable_unified_ceiling_bytes": uni_ceiling,
                        "usable_gpu_ceiling_bytes": gpu_ceiling,
                    },
                )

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

            if gk not in self._gen_baselines:
                self._gen_baselines[gk] = fp_caller
            if req_gpu > 0 and self._gpu_wired_baseline is None:
                self._gpu_wired_baseline = s.wired_bytes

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
                baseline_footprint_bytes=self._gen_baselines[gk],
                current_gpu_limit_bytes=req_gpu,
                parent_lease_id=parent_lease_id,
                pool=pool,
                daemon_id=daemon_id,
                slot_kind=slot_kind,
                slot_group=slot_group,
                slot_group_concurrency=max(1, int(slot_group_concurrency)),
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
                apply_ceilings=self._compute_process_ceilings_locked(gk),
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
        parent_lease_id: str | None = None,
        pool: str | None = None,
        daemon_id: str | None = None,
        slot_kind: str | None = None,
        slot_group: str | None = None,
        slot_group_concurrency: int = 1,
    ) -> AdmissionOutcome:
        """Re-register a running lease during post-restart warming with conservative baseline."""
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
                    apply_ceilings=self._compute_process_ceilings_locked(_gen_key(existing.identity)),
                )

            if not self.is_warming(now):
                return AdmissionOutcome(
                    granted=False,
                    error_code="lease_not_found",
                    error_message="reattach only accepted for unknown leases during warming window",
                )

            s, gen_fps = self._sample_coordinated_locked()
            if not s.ok:
                return AdmissionOutcome(granted=False, error_code="telemetry_unavailable", error_message="telemetry unavailable during reattach")

            fp, start_abs, err = self.telemetry.process_footprint(identity.pid)
            if err is not None or fp is None:
                return AdmissionOutcome(granted=False, error_code="telemetry_unavailable", error_message=f"cannot inspect pid {identity.pid}")
            ident = ProcessIdentity(
                uid=identity.uid,
                pid=identity.pid,
                pidversion=identity.pidversion,
                start_abstime=identity.start_abstime if identity.start_abstime is not None else start_abs,
            )
            gk = _gen_key(ident)

            # Enforce budgets on reattach too (never break Guarantee #1); use current `fp` as
            # conservative baseline so pre-existing unrelated RAM is NEVER subtracted from the lease!
            u_uni, u_gpu = self._unmaterialized_locked(s, gen_fps)
            uni_ceiling = self.budgets.unified_limit_bytes - self.budgets.guard_unified_bytes
            gpu_ceiling = self.budgets.gpu_wired_limit_bytes - self.budgets.guard_gpu_bytes
            if s.used_unified_bytes + u_uni + req_uni > uni_ceiling or s.wired_bytes + u_gpu + req_gpu > gpu_ceiling:
                return AdmissionOutcome(
                    granted=False,
                    error_code="insufficient_memory",
                    error_message="reattach exceeds configured machine ceiling",
                )

            if gk not in self._gen_baselines:
                self._gen_baselines[gk] = fp
            if req_gpu > 0 and self._gpu_wired_baseline is None:
                self._gpu_wired_baseline = s.wired_bytes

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
                baseline_footprint_bytes=self._gen_baselines[gk],
                current_gpu_limit_bytes=req_gpu,
                parent_lease_id=parent_lease_id,
                pool=pool,
                daemon_id=daemon_id,
                slot_kind=slot_kind,
                slot_group=slot_group,
                slot_group_concurrency=max(1, int(slot_group_concurrency)),
                reattach_only=True,
            )
            self._leases[lease_id] = lease
            self._record_event("reattached", lease_id=lease_id, client=client_name, pid=ident.pid)
            return AdmissionOutcome(
                granted=True,
                lease=lease,
                apply_ceilings=self._compute_process_ceilings_locked(gk),
            )

    def release(self, *, conn_id: str, lease_id: str) -> tuple[bool, dict[str, Any]]:
        """Voluntary release by the owning connection; returns (ok, updated_process_ceilings)."""
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None or lease.conn_id != conn_id:
                return False, {}
            gk = _gen_key(lease.identity)
            active_children = [l for l in self._leases.values() if l.parent_lease_id == lease_id]
            if active_children:
                lease.release_when_children_done = True
                self._record_event("parent_release_deferred", lease_id=lease_id, active_children=len(active_children))
                return True, self._compute_process_ceilings_locked(gk)

            parent_id = lease.parent_lease_id
            self._leases.pop(lease_id, None)
            self._active_reclaims.pop(lease_id, None)
            self._record_event("released", lease_id=lease_id, client=lease.client_name)

            # Retire drained ancestor chain if this was the last child
            while parent_id is not None:
                parent = self._leases.get(parent_id)
                if parent is None or not parent.release_when_children_done:
                    break
                if any(l.parent_lease_id == parent_id for l in self._leases.values()):
                    break
                next_parent = parent.parent_lease_id
                self._leases.pop(parent_id, None)
                self._active_reclaims.pop(parent_id, None)
                self._record_event("released_deferred_parent", lease_id=parent_id)
                parent_id = next_parent

            self._cleanup_after_removal_locked(gk)
            return True, self._compute_process_ceilings_locked(gk)

    def force_release(self, lease_id: str) -> bool:
        """Operator escape hatch for stale/disconnected leases (same-UID CLI)."""
        with self._lock:
            lease = self._leases.pop(lease_id, None)
            if lease is None:
                return False
            self._active_reclaims.pop(lease_id, None)
            self._cleanup_after_removal_locked(_gen_key(lease.identity))
            self._record_event("force_released", lease_id=lease_id, pid=lease.identity.pid)
            return True

    def on_disconnect(self, conn_id: str) -> int:
        """Handle unexpected socket EOF conservatively (only drop on confirmed ESRCH/generation exit)."""
        with self._lock:
            now = self.telemetry.now_ns()
            affected = 0
            for lease in list(self._leases.values()):
                if lease.conn_id != conn_id:
                    continue
                affected += 1
                if self._alive_status(lease.identity) == "exited":
                    self._leases.pop(lease.lease_id, None)
                    self._active_reclaims.pop(lease.lease_id, None)
                    self._cleanup_after_removal_locked(_gen_key(lease.identity))
                    self._record_event("exited_on_disconnect", lease_id=lease.lease_id, pid=lease.identity.pid)
                else:
                    lease.disconnected_ns = now
                    self._record_event("disconnected_alive", lease_id=lease.lease_id, pid=lease.identity.pid)
            return affected

    # --- Cooperative Reclaim Planner ---

    def reset_reclaim_trackers(self) -> None:
        """Clear finished reclaim escalation trackers once waiting queue drains (allows future reclaims)."""
        with self._lock:
            self._active_reclaims.clear()

    def plan_reclaim(
        self,
        *,
        requester_priority: Priority,
        need_unified_bytes: int,
        need_gpu_bytes: int,
        reason: str = "higher_priority_waiter",
    ) -> list[ReclaimCommand]:
        """Select just enough lower-priority victims to cover the deficit and emit next escalation step."""
        with self._lock:
            now = self.telemetry.now_ns()
            hold_ns = int(self.budgets.anti_thrash_hold_s * 1_000_000_000)

            candidates: list[LeaseRecord] = []
            for lease in self._leases.values():
                if lease.disconnected_ns is not None:
                    continue
                if lease.priority >= requester_priority or lease.priority == Priority.INTERACTIVE:
                    continue
                if not lease.preemptible and not lease.killable:
                    continue
                tracker = self._active_reclaims.get(lease.lease_id)
                if tracker is not None and now < tracker.deadline_ns and not tracker.acknowledged:
                    continue
                if tracker is None and lease.last_reclaim_ns > 0 and (now - lease.last_reclaim_ns) < hold_ns:
                    continue
                candidates.append(lease)

            candidates.sort(key=lambda l: (int(l.priority), l.reclaim_cost, -(l.unified_bytes + l.current_gpu_limit_bytes)))

            cmds: list[ReclaimCommand] = []
            covered_uni = 0
            covered_gpu = 0
            for victim in candidates:
                if cmds and covered_uni >= need_unified_bytes and covered_gpu >= need_gpu_bytes:
                    break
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
                covered_uni += victim.unified_bytes
                covered_gpu += victim.current_gpu_limit_bytes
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
        if "yield" in caps or (victim.preemptible and not victim.killable):
            ladder.append(ReclaimLevel.YIELD)
        if victim.killable:
            ladder.append(ReclaimLevel.EVICT)
        if not ladder:
            return None
        if tracker is None:
            return ladder[0]
        prev_rank = _RECLAIM_SEVERITY_RANK[tracker.level]
        for candidate in ladder:
            if _RECLAIM_SEVERITY_RANK[candidate] > prev_rank:
                return candidate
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
        """Record client reclaim acknowledgement. Only lowers GPU ceiling on matching status='done' UNWIRE."""
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None or lease.conn_id != conn_id:
                return False
            tracker = self._active_reclaims.get(lease_id)
            if tracker is not None and tracker.level.value == level:
                tracker.acknowledged = True
            if (
                status == "done"
                and level == ReclaimLevel.UNWIRE.value
                and tracker is not None
                and tracker.level == ReclaimLevel.UNWIRE
                and new_gpu_limit_bytes is not None
            ):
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

    def status(self, *, conn_id: str | None = None, include_all_leases: bool = False, max_leases: int = 100) -> dict[str, Any]:
        with self._lock:
            now = self.telemetry.now_ns()
            snap, gen_fps = self._sample_coordinated_locked()
            self._reconcile_disconnected_locked(now, gen_fps)
            u_uni, u_gpu = self._unmaterialized_locked(snap, gen_fps)
            uni_used_eff = snap.used_unified_bytes + u_uni
            gpu_used_eff = snap.wired_bytes + u_gpu
            hr = {
                "ok": snap.ok,
                "used_unified_bytes": snap.used_unified_bytes,
                "wired_bytes": snap.wired_bytes,
                "unmaterialized_unified_bytes": u_uni,
                "unmaterialized_gpu_bytes": u_gpu,
                "effective_unified_bytes": uni_used_eff,
                "effective_gpu_bytes": gpu_used_eff,
                "unified_available_bytes": max(0, self.budgets.unified_limit_bytes - self.budgets.guard_unified_bytes - uni_used_eff),
                "gpu_available_bytes": max(0, self.budgets.gpu_wired_limit_bytes - self.budgets.guard_gpu_bytes - gpu_used_eff),
                "pressure": snap.pressure.label,
                "thermal": snap.thermal.label,
            }

            all_matching = [
                lease.public_summary(include_id=True)
                for lease in self._leases.values()
                if include_all_leases or (conn_id is not None and lease.conn_id == conn_id)
            ]
            truncated = len(all_matching) > max_leases
            leases_out = all_matching[:max_leases]

            out_status = {
                "epoch": self.epoch,
                "state": "warming" if self.is_warming(now) else "ready",
                "budgets": self.budgets.to_dict(),
                "telemetry": snap.to_dict(),
                "headroom": hr,
                "active_lease_count": len(self._leases),
                "leases": leases_out,
                "leases_truncated": truncated,
                "stats": {
                    "grants_total": self._grants_total,
                    "denials_total": self._denials_total,
                    "reclaims_issued": self._reclaims_issued,
                },
                "recent_events": self._events[-15:],
            }
            if self.budgets.pool_limits_bytes:
                out_status["pools"] = {
                    pname: {
                        "limit_bytes": plim,
                        "used_bytes": self._pool_used_bytes_locked(pname),
                        "available_bytes": max(0, plim - self._pool_used_bytes_locked(pname)),
                    }
                    for pname, plim in self.budgets.pool_limits_bytes.items()
                }
            if self.budgets.slot_limits:
                out_status["slots"] = self._slot_usage_locked()
            return out_status
