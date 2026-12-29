"""Core domain types for Sluice."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import IntEnum, StrEnum
from typing import Any

from .units import GIB, require_non_negative_int


class Priority(IntEnum):
    """Scheduling priority classes (higher integer = higher priority)."""

    BACKGROUND = 10
    BATCH = 20
    STANDARD = 30
    INTERACTIVE = 40

    @classmethod
    def parse(cls, value: str | int | Priority) -> Priority:
        if isinstance(value, cls):
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            for member in cls:
                if member.value == value:
                    return member
            raise ValueError(f"unknown numeric priority: {value}")
        if isinstance(value, str):
            key = value.strip().lower()
            mapping = {
                "background": cls.BACKGROUND,
                "bg": cls.BACKGROUND,
                "maintenance": cls.BACKGROUND,
                "batch": cls.BATCH,
                "standard": cls.STANDARD,
                "normal": cls.STANDARD,
                "interactive": cls.INTERACTIVE,
                "fg": cls.INTERACTIVE,
                "foreground": cls.INTERACTIVE,
            }
            if key in mapping:
                return mapping[key]
        raise ValueError(f"invalid priority: {value!r}")

    @property
    def label(self) -> str:
        return self.name.lower()


class PressureLevel(IntEnum):
    """macOS memory pressure levels matching XNU/Dispatch values (1/2/4).

    0 is explicitly UNKNOWN/UNAVAILABLE and triggers fail-closed admission.
    """

    UNKNOWN = 0
    NORMAL = 1
    WARNING = 2
    CRITICAL = 4

    @property
    def label(self) -> str:
        return self.name.lower()


class ThermalState(IntEnum):
    """macOS Apple Silicon thermal pressure state (libkern/OSThermalNotification.h).

    On macOS, `com.apple.system.thermalpressurelevel` reports sequential integer levels:
      0 = Nominal, 1 = Moderate (Fair), 2 = Heavy (Serious), 3 = Trapping (Critical), 4 = Sleeping (Critical).
    """

    UNKNOWN = -1
    NOMINAL = 0
    FAIR = 1
    SERIOUS = 2
    CRITICAL = 3

    @classmethod
    def from_notify_level(cls, raw: int) -> ThermalState:
        if raw < 0 or raw > 4:
            return cls.UNKNOWN
        if raw >= 3:
            return cls.CRITICAL
        if raw == 2:
            return cls.SERIOUS
        if raw == 1:
            return cls.FAIR
        return cls.NOMINAL

    @property
    def label(self) -> str:
        return self.name.lower()


class ReclaimLevel(StrEnum):
    TRIM = "trim"
    UNWIRE = "unwire"
    SHED = "shed"
    YIELD = "yield"
    EVICT = "evict"


@dataclass(frozen=True)
class ProcessIdentity:
    """Kernel-verified process generation identity (immune to bare PID reuse)."""

    uid: int
    pid: int
    pidversion: int | None = None
    start_abstime: int | None = None

    def matches(self, other: ProcessIdentity) -> bool:
        if self.uid != other.uid or self.pid != other.pid:
            return False
        if self.pidversion is not None and other.pidversion is not None:
            if self.pidversion != other.pidversion:
                return False
        if self.start_abstime is not None and other.start_abstime is not None:
            if self.start_abstime != other.start_abstime:
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "uid": self.uid,
            "pid": self.pid,
            "pidversion": self.pidversion,
            "start_abstime": self.start_abstime,
        }


@dataclass(frozen=True)
class TelemetrySnapshot:
    """Point-in-time macOS unified memory & pressure snapshot (exact integer bytes)."""

    sampled_ns: int
    memsize_bytes: int
    used_unified_bytes: int
    wired_bytes: int
    compressor_bytes: int
    free_bytes: int
    purgeable_bytes: int
    swap_used_bytes: int
    compressions_total: int
    swapouts_total: int
    pressure: PressureLevel
    thermal: ThermalState = ThermalState.NOMINAL
    memorystatus_level_pct: int | None = None
    iogpu_wired_limit_bytes: int = 0
    gpu_in_use_bytes: int | None = None
    gpu_alloc_bytes: int | None = None
    boot_session_uuid: str = ""
    ok: bool = True
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pressure"] = self.pressure.label
        d["pressure_code"] = int(self.pressure)
        d["thermal"] = self.thermal.label
        d["thermal_code"] = int(self.thermal)
        return d


@dataclass(frozen=True)
class Budgets:
    """Configured dual-budget ceilings (exact integer bytes)."""

    memsize_bytes: int
    unified_limit_bytes: int
    gpu_wired_limit_bytes: int
    guard_unified_bytes: int = 4 * GIB
    guard_gpu_bytes: int = 2 * GIB
    recommended_gpu_working_set_bytes: int | None = None
    max_telemetry_age_ms: int = 2000
    warming_window_s: float = 10.0
    disconnect_grace_s: float = 1.5
    anti_thrash_hold_s: float = 5.0
    pressure_recovery_s: float = 5.0
    pool_limits_bytes: dict[str, int] = field(default_factory=dict)
    combined_pool_limit_bytes: int | None = None
    slot_limits: dict[str, int] = field(default_factory=dict)

    @property
    def effective_mps_denominator_bytes(self) -> int:
        """Estimate of Metal MTLDevice.recommendedMaxWorkingSetSize for MPS fraction math."""
        if self.recommended_gpu_working_set_bytes is not None and self.recommended_gpu_working_set_bytes > 0:
            return self.recommended_gpu_working_set_bytes
        return max(self.gpu_wired_limit_bytes, int(self.memsize_bytes * 0.75))

    def __post_init__(self) -> None:
        require_non_negative_int(self.memsize_bytes, name="memsize_bytes")
        require_non_negative_int(self.unified_limit_bytes, name="unified_limit_bytes")
        require_non_negative_int(self.gpu_wired_limit_bytes, name="gpu_wired_limit_bytes")
        require_non_negative_int(self.guard_unified_bytes, name="guard_unified_bytes")
        require_non_negative_int(self.guard_gpu_bytes, name="guard_gpu_bytes")
        if self.memsize_bytes <= 0:
            raise ValueError("memsize_bytes must be > 0")
        if self.unified_limit_bytes <= 0 or self.unified_limit_bytes > self.memsize_bytes:
            raise ValueError("unified_limit_bytes must be in (0, memsize_bytes]")
        if self.gpu_wired_limit_bytes <= 0 or self.gpu_wired_limit_bytes > self.unified_limit_bytes:
            raise ValueError("gpu_wired_limit_bytes must be in (0, unified_limit_bytes]")
        for pname, plim in self.pool_limits_bytes.items():
            if not isinstance(pname, str) or not pname.strip():
                raise ValueError("pool name must be a non-empty string")
            require_non_negative_int(plim, name=f"pool_limits_bytes[{pname!r}]")
            if plim <= 0 or plim > self.unified_limit_bytes:
                raise ValueError(f"pool limit for {pname!r} must be in (0, unified_limit_bytes]")
        if self.combined_pool_limit_bytes is not None:
            require_non_negative_int(self.combined_pool_limit_bytes, name="combined_pool_limit_bytes")
            if self.combined_pool_limit_bytes <= 0 or self.combined_pool_limit_bytes > self.unified_limit_bytes:
                raise ValueError("combined_pool_limit_bytes must be in (0, unified_limit_bytes]")
        for skind, slim in self.slot_limits.items():
            if not isinstance(skind, str) or not skind.strip():
                raise ValueError("slot kind must be a non-empty string")
            if isinstance(slim, bool) or not isinstance(slim, int) or slim < 1:
                raise ValueError(f"slot limit for {skind!r} must be an integer >= 1")

    @classmethod
    def for_machine(
        cls,
        memsize_bytes: int,
        *,
        iogpu_wired_limit_bytes: int = 0,
        unified_limit_bytes: int | None = None,
        gpu_wired_limit_bytes: int | None = None,
        guard_unified_bytes: int | None = None,
        guard_gpu_bytes: int | None = None,
    ) -> Budgets:
        """Derive sensible conservative ceilings from actual machine RAM & wired limit."""
        mem = require_non_negative_int(memsize_bytes, name="memsize_bytes")
        if mem <= 0:
            raise ValueError("memsize_bytes must be > 0")
        # Reserve OS headroom: ~15% on <=32 GiB Macs, capped at 16 GiB on 128+ GiB Macs.
        os_reserve = min(16 * GIB, max(4 * GIB, mem // 7))
        default_unified = max(2 * GIB, mem - os_reserve)
        unified = unified_limit_bytes if unified_limit_bytes is not None else default_unified
        unified = min(unified, mem)

        # Default macOS GPU wired ceiling is ~72% of RAM (or explicit iogpu.wired_limit_mb).
        if gpu_wired_limit_bytes is not None:
            gpu_limit = require_non_negative_int(gpu_wired_limit_bytes, name="gpu_wired_limit_bytes")
            if gpu_limit <= 0 or gpu_limit > unified:
                raise ValueError("gpu_wired_limit_bytes must be in (0, unified_limit_bytes]")
        elif iogpu_wired_limit_bytes > 0:
            gpu_limit = max(1, min(iogpu_wired_limit_bytes, unified))
        else:
            gpu_limit = max(1, min(int(mem * 0.72), unified))

        g_uni = guard_unified_bytes if guard_unified_bytes is not None else min(4 * GIB, max(1 * GIB, mem // 32))
        g_gpu = guard_gpu_bytes if guard_gpu_bytes is not None else min(2 * GIB, max(512 * 1024**2, mem // 64))
        g_uni = min(g_uni, max(0, unified - 1))
        g_gpu = min(g_gpu, max(0, gpu_limit - 1))
        rec_ws = iogpu_wired_limit_bytes if iogpu_wired_limit_bytes > 0 else int(mem * 0.75)
        return cls(
            memsize_bytes=mem,
            unified_limit_bytes=unified,
            gpu_wired_limit_bytes=gpu_limit,
            guard_unified_bytes=g_uni,
            guard_gpu_bytes=g_gpu,
            recommended_gpu_working_set_bytes=max(gpu_limit, rec_ws),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "memsize_bytes": self.memsize_bytes,
            "unified_limit_bytes": self.unified_limit_bytes,
            "gpu_wired_limit_bytes": self.gpu_wired_limit_bytes,
            "guard_unified_bytes": self.guard_unified_bytes,
            "guard_gpu_bytes": self.guard_gpu_bytes,
        }
        if self.pool_limits_bytes:
            out["pool_limits_bytes"] = dict(self.pool_limits_bytes)
        if self.combined_pool_limit_bytes is not None:
            out["combined_pool_limit_bytes"] = self.combined_pool_limit_bytes
        if self.slot_limits:
            out["slot_limits"] = dict(self.slot_limits)
        return out


@dataclass
class LeaseRecord:
    """Active lease tracked inside the broker."""

    lease_id: str
    reattach_token: str
    conn_id: str
    client_name: str
    runtime: str
    label: str
    identity: ProcessIdentity
    unified_bytes: int
    gpu_bytes: int
    priority: Priority
    preemptible: bool
    killable: bool
    reclaim_cost: int
    caps: tuple[str, ...]
    granted_ns: int
    baseline_footprint_bytes: int
    last_reclaim_ns: int = 0
    reclaim_count: int = 0
    current_gpu_limit_bytes: int = 0
    disconnected_ns: int | None = None
    reattach_only: bool = False
    parent_lease_id: str | None = None
    release_when_children_done: bool = False
    pool: str | None = None
    daemon_id: str | None = None
    slot_kind: str | None = None
    slot_group: str | None = None
    slot_group_concurrency: int = 1
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.current_gpu_limit_bytes == 0:
            self.current_gpu_limit_bytes = self.gpu_bytes

    def public_summary(self, *, include_id: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "client": self.client_name,
            "runtime": self.runtime,
            "label": self.label,
            "pid": self.identity.pid,
            "unified_bytes": self.unified_bytes,
            "gpu_bytes": self.gpu_bytes,
            "current_gpu_limit_bytes": self.current_gpu_limit_bytes,
            "priority": self.priority.label,
            "preemptible": self.preemptible,
            "killable": self.killable,
            "caps": list(self.caps),
            "reclaim_count": self.reclaim_count,
            "disconnected": self.disconnected_ns is not None,
            "parent_lease_id": self.parent_lease_id,
            "pool": self.pool,
            "daemon_id": self.daemon_id,
            "slot_kind": self.slot_kind,
            "slot_group": self.slot_group,
        }
        if include_id:
            out["lease_id"] = self.lease_id
        return out


@dataclass(frozen=True)
class ReclaimCommand:
    """A cooperative reclaim action issued to a specific victim lease."""

    lease_id: str
    conn_id: str
    level: ReclaimLevel
    need_unified_bytes: int
    need_gpu_bytes: int
    target_gpu_limit_bytes: int
    deadline_ms: int
    reason: str

    def to_event(self) -> dict[str, Any]:
        return {
            "v": 1,
            "event": "reclaim",
            "lease_id": self.lease_id,
            "level": self.level.value,
            "need_unified_bytes": self.need_unified_bytes,
            "need_gpu_bytes": self.need_gpu_bytes,
            "target_gpu_limit_bytes": self.target_gpu_limit_bytes,
            "deadline_ms": self.deadline_ms,
            "reason": self.reason,
        }


class SluiceError(Exception):
    """Base exception for Sluice SDK/client errors."""

    def __init__(self, code: str, message: str, *, retry_after_ms: int | None = None, detail: dict[str, Any] | None = None) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.retry_after_ms = retry_after_ms
        self.detail = detail or {}


class AdmissionDenied(SluiceError):
    """Raised when the broker denies a lease request."""


class BrokerUnavailable(SluiceError):
    """Raised when the local Sluice daemon cannot be reached."""
