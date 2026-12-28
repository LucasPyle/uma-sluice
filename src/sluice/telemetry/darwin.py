"""Zero-fork ctypes macOS (Darwin / XNU) telemetry implementation.

Uses public libSystem / Mach / BSD APIs without root privileges:
  - host_statistics64(HOST_VM_INFO64) -> Activity Monitor unified memory & wired pages
  - proc_pid_rusage(RUSAGE_INFO_V4)   -> ri_phys_footprint & ri_proc_start_abstime
  - sysctlbyname                       -> hw.memsize, vm pressure (1/2/4), swapusage, iogpu.wired_limit_mb
  - mach_continuous_time               -> sleep-aware monotonic clock
  - getsockopt(SOL_LOCAL, LOCAL_PEERTOKEN / LOCAL_PEERPID) -> kernel audit-token peer identity
  - proc_pidinfo(PROC_PIDTBSDINFO)     -> parent PID & process verification
  - Optional IOKit IOAccelerator probe -> advisory GPU memory stats
"""

from __future__ import annotations

import ctypes
import ctypes.util
import errno
import os
import socket
import struct
import time
from typing import Any

from ..types import PressureLevel, ProcessIdentity, TelemetrySnapshot, ThermalState

# Mach & BSD constants (macOS arm64 / x86_64)
_HOST_VM_INFO64 = 4
_HOST_VM_INFO64_COUNT = 38  # sizeof(vm_statistics64_data_t) / sizeof(natural_t) = 152 / 4
_RUSAGE_INFO_V4 = 4
_PROC_PIDTBSDINFO = 3
_SOL_LOCAL = 0
_LOCAL_PEERCRED = 0x001
_LOCAL_PEERPID = 0x002
_LOCAL_PEERTOKEN = 0x006


class _MachTimebaseInfo(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


class _VMStatistics64(ctypes.Structure):
    """Exact XNU `struct vm_statistics64` layout (osfmk/mach/vm_statistics.h)."""

    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]


class _XswUsage(ctypes.Structure):
    """XNU `struct xsw_usage` (vm.swapusage)."""

    _fields_ = [
        ("xsu_total", ctypes.c_uint64),
        ("xsu_avail", ctypes.c_uint64),
        ("xsu_used", ctypes.c_uint64),
        ("xsu_pagesize", ctypes.c_uint32),
        ("xsu_encrypted", ctypes.c_uint32),
    ]


class _RUsageInfoV4(ctypes.Structure):
    """Full 296-byte XNU `struct rusage_info_v4` (bsd/sys/resource.h)."""

    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
        ("ri_cpu_time_qos_default", ctypes.c_uint64),
        ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
        ("ri_cpu_time_qos_background", ctypes.c_uint64),
        ("ri_cpu_time_qos_utility", ctypes.c_uint64),
        ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
        ("ri_billed_system_time", ctypes.c_uint64),
        ("ri_serviced_system_time", ctypes.c_uint64),
        ("ri_logical_writes", ctypes.c_uint64),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("ri_instructions", ctypes.c_uint64),
        ("ri_cycles", ctypes.c_uint64),
        ("ri_billed_energy", ctypes.c_uint64),
        ("ri_serviced_energy", ctypes.c_uint64),
        ("ri_interval_max_phys_footprint", ctypes.c_uint64),
        ("ri_runnable_time", ctypes.c_uint64),
    ]


class _ProcBsdInfo(ctypes.Structure):
    """XNU `struct proc_bsdinfo` (bsd/sys/proc_info.h, 136 bytes)."""

    _fields_ = [
        ("pbi_flags", ctypes.c_uint32),
        ("pbi_status", ctypes.c_uint32),
        ("pbi_xstatus", ctypes.c_uint32),
        ("pbi_pid", ctypes.c_uint32),
        ("pbi_ppid", ctypes.c_uint32),
        ("pbi_uid", ctypes.c_uint32),
        ("pbi_gid", ctypes.c_uint32),
        ("pbi_ruid", ctypes.c_uint32),
        ("pbi_rgid", ctypes.c_uint32),
        ("pbi_svuid", ctypes.c_uint32),
        ("pbi_svgid", ctypes.c_uint32),
        ("rfu_1", ctypes.c_uint32),
        ("pbi_comm", ctypes.c_char * 16),
        ("pbi_name", ctypes.c_char * 32),
        ("pbi_nfiles", ctypes.c_uint32),
        ("pbi_pgid", ctypes.c_uint32),
        ("pbi_pjobc", ctypes.c_uint32),
        ("e_tdev", ctypes.c_uint32),
        ("e_tpgid", ctypes.c_uint32),
        ("pbi_nice", ctypes.c_int32),
        ("pbi_start_tvsec", ctypes.c_uint64),
        ("pbi_start_tvusec", ctypes.c_uint64),
    ]


assert ctypes.sizeof(_RUsageInfoV4) == 296, f"unexpected rusage_info_v4 size: {ctypes.sizeof(_RUsageInfoV4)}"
assert ctypes.sizeof(_VMStatistics64) == 152, f"unexpected vm_statistics64 size: {ctypes.sizeof(_VMStatistics64)}"
assert ctypes.sizeof(_ProcBsdInfo) == 136, f"unexpected proc_bsdinfo size: {ctypes.sizeof(_ProcBsdInfo)}"


class DarwinTelemetry:
    """Zero-fork native macOS telemetry provider using libSystem ctypes."""

    def __init__(self) -> None:
        self._lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        self._configure_lib()
        # Cache mach_host_self() once so we never leak Mach send rights.
        self._mach_host = int(self._lib.mach_host_self())
        self._page_size = self._query_page_size()
        self._tb_numer, self._tb_denom = self._query_timebase()
        self._memsize = self._sysctl_u64("hw.memsize") or 0
        self._boot_uuid = self._sysctl_str("kern.bootsessionuuid") or ""
        self._chip_brand = self._sysctl_str("machdep.cpu.brand_string") or ""
        self._proc_translated = (self._sysctl_i32("sysctl.proc_translated") == 1)
        self._thermal_token: int | None = self._register_thermal_notify()

    @property
    def chip_brand(self) -> str:
        return self._chip_brand

    def __del__(self) -> None:
        tok = getattr(self, "_thermal_token", None)
        if tok is not None:
            try:
                self._lib.notify_cancel(int(tok))
            except Exception:
                pass
            self._thermal_token = None

    def _configure_lib(self) -> None:
        lib = self._lib
        lib.mach_host_self.argtypes = []
        lib.mach_host_self.restype = ctypes.c_uint32

        lib.host_page_size.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_size_t)]
        lib.host_page_size.restype = ctypes.c_int

        lib.host_statistics64.argtypes = [
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.host_statistics64.restype = ctypes.c_int

        lib.sysctlbyname.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.sysctlbyname.restype = ctypes.c_int

        lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.proc_pid_rusage.restype = ctypes.c_int

        lib.proc_pidinfo.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        lib.proc_pidinfo.restype = ctypes.c_int

        lib.proc_listallpids.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.proc_listallpids.restype = ctypes.c_int

        lib.mach_continuous_time.argtypes = []
        lib.mach_continuous_time.restype = ctypes.c_uint64

        lib.mach_timebase_info.argtypes = [ctypes.POINTER(_MachTimebaseInfo)]
        lib.mach_timebase_info.restype = ctypes.c_int

        lib.notify_register_check.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
        lib.notify_register_check.restype = ctypes.c_uint32

        lib.notify_get_state.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]
        lib.notify_get_state.restype = ctypes.c_uint32

        lib.notify_cancel.argtypes = [ctypes.c_int]
        lib.notify_cancel.restype = ctypes.c_uint32

    def _register_thermal_notify(self) -> int | None:
        try:
            tok = ctypes.c_int(0)
            rc = self._lib.notify_register_check(b"com.apple.system.thermalpressurelevel", ctypes.byref(tok))
            return int(tok.value) if rc == 0 else None
        except Exception:
            return None

    def _thermal_state(self) -> ThermalState:
        if self._thermal_token is None:
            return ThermalState.UNKNOWN
        try:
            st = ctypes.c_uint64(0)
            rc = self._lib.notify_get_state(self._thermal_token, ctypes.byref(st))
            if rc != 0:
                return ThermalState.UNKNOWN
            return ThermalState.from_notify_level(int(st.value))
        except Exception:
            return ThermalState.UNKNOWN

    def _query_page_size(self) -> int:
        ps = ctypes.c_size_t(0)
        rc = self._lib.host_page_size(self._mach_host, ctypes.byref(ps))
        if rc == 0 and ps.value > 0:
            return int(ps.value)
        return os.sysconf("SC_PAGE_SIZE")

    def _query_timebase(self) -> tuple[int, int]:
        tb = _MachTimebaseInfo()
        if self._lib.mach_timebase_info(ctypes.byref(tb)) == 0 and tb.denom > 0:
            return int(tb.numer), int(tb.denom)
        return 1, 1

    def now_ns(self) -> int:
        try:
            ticks = int(self._lib.mach_continuous_time())
            return (ticks * self._tb_numer) // self._tb_denom
        except Exception:
            return time.monotonic_ns()

    def _sysctl_u64(self, name: str) -> int | None:
        val = ctypes.c_uint64(0)
        size = ctypes.c_size_t(ctypes.sizeof(val))
        rc = self._lib.sysctlbyname(name.encode("ascii"), ctypes.byref(val), ctypes.byref(size), None, 0)
        if rc != 0:
            return None
        if size.value == 4:
            # Some sysctls (e.g. pressure level) are 32-bit int
            val32 = ctypes.c_int32(0)
            size32 = ctypes.c_size_t(4)
            if self._lib.sysctlbyname(name.encode("ascii"), ctypes.byref(val32), ctypes.byref(size32), None, 0) == 0:
                return int(val32.value)
        return int(val.value)

    def _sysctl_i32(self, name: str) -> int | None:
        val = ctypes.c_int32(0)
        size = ctypes.c_size_t(ctypes.sizeof(val))
        rc = self._lib.sysctlbyname(name.encode("ascii"), ctypes.byref(val), ctypes.byref(size), None, 0)
        if rc != 0:
            return None
        return int(val.value)

    def _sysctl_str(self, name: str) -> str | None:
        size = ctypes.c_size_t(0)
        enc = name.encode("ascii")
        if self._lib.sysctlbyname(enc, None, ctypes.byref(size), None, 0) != 0 or size.value == 0:
            return None
        buf = ctypes.create_string_buffer(size.value)
        if self._lib.sysctlbyname(enc, buf, ctypes.byref(size), None, 0) != 0:
            return None
        return buf.value.decode("utf-8", errors="replace").strip()

    def _swap_used_bytes(self) -> int:
        sw = _XswUsage()
        size = ctypes.c_size_t(ctypes.sizeof(sw))
        rc = self._lib.sysctlbyname(b"vm.swapusage", ctypes.byref(sw), ctypes.byref(size), None, 0)
        if rc != 0:
            return 0
        return int(sw.xsu_used)

    def _pressure_level(self) -> PressureLevel:
        raw = self._sysctl_i32("kern.memorystatus_vm_pressure_level")
        if raw is None or raw == 0:
            return PressureLevel.UNKNOWN
        if raw >= 4:
            return PressureLevel.CRITICAL
        if raw >= 2:
            return PressureLevel.WARNING
        if raw == 1:
            return PressureLevel.NORMAL
        return PressureLevel.UNKNOWN

    def sample(self) -> TelemetrySnapshot:
        ts = self.now_ns()
        if self._proc_translated:
            return TelemetrySnapshot(
                sampled_ns=ts,
                memsize_bytes=self._memsize,
                used_unified_bytes=0,
                wired_bytes=0,
                compressor_bytes=0,
                free_bytes=0,
                purgeable_bytes=0,
                swap_used_bytes=0,
                compressions_total=0,
                swapouts_total=0,
                pressure=PressureLevel.UNKNOWN,
                thermal=ThermalState.UNKNOWN,
                boot_session_uuid=self._boot_uuid,
                ok=False,
                error="Rosetta-translated x86_64 Python detected (sysctl.proc_translated=1); run native arm64 Python",
            )
        mem = self._memsize or (self._sysctl_u64("hw.memsize") or 0)
        if mem <= 0:
            return TelemetrySnapshot(
                sampled_ns=ts,
                memsize_bytes=0,
                used_unified_bytes=0,
                wired_bytes=0,
                compressor_bytes=0,
                free_bytes=0,
                purgeable_bytes=0,
                swap_used_bytes=0,
                compressions_total=0,
                swapouts_total=0,
                pressure=PressureLevel.UNKNOWN,
                boot_session_uuid=self._boot_uuid,
                ok=False,
                error="hw.memsize unavailable",
            )

        vm = _VMStatistics64()
        count = ctypes.c_uint32(_HOST_VM_INFO64_COUNT)
        rc = self._lib.host_statistics64(self._mach_host, _HOST_VM_INFO64, ctypes.byref(vm), ctypes.byref(count))
        if rc != 0 or count.value < _HOST_VM_INFO64_COUNT:
            return TelemetrySnapshot(
                sampled_ns=ts,
                memsize_bytes=mem,
                used_unified_bytes=0,
                wired_bytes=0,
                compressor_bytes=0,
                free_bytes=0,
                purgeable_bytes=0,
                swap_used_bytes=0,
                compressions_total=0,
                swapouts_total=0,
                pressure=PressureLevel.UNKNOWN,
                boot_session_uuid=self._boot_uuid,
                ok=False,
                error=f"host_statistics64 failed (rc={rc}, count={count.value})",
            )

        ps = self._page_size
        # Activity Monitor "Memory Used" = (internal - purgeable + wired + compressor) * page_size
        app_pages = max(0, int(vm.internal_page_count) - int(vm.purgeable_count))
        used_unified = (app_pages + int(vm.wire_count) + int(vm.compressor_page_count)) * ps
        wired = int(vm.wire_count) * ps
        compressor = int(vm.compressor_page_count) * ps
        free = int(vm.free_count) * ps
        purgeable = int(vm.purgeable_count) * ps

        pressure = self._pressure_level()
        thermal = self._thermal_state()
        mem_pct = self._sysctl_i32("kern.memorystatus_level")
        wired_mb = self._sysctl_u64("iogpu.wired_limit_mb") or 0
        swap_used = self._swap_used_bytes()

        ok = pressure != PressureLevel.UNKNOWN
        err = None if ok else "kern.memorystatus_vm_pressure_level unavailable"

        return TelemetrySnapshot(
            sampled_ns=ts,
            memsize_bytes=mem,
            used_unified_bytes=used_unified,
            wired_bytes=wired,
            compressor_bytes=compressor,
            free_bytes=free,
            purgeable_bytes=purgeable,
            swap_used_bytes=swap_used,
            compressions_total=int(vm.compressions),
            swapouts_total=int(vm.swapouts),
            pressure=pressure,
            thermal=thermal,
            memorystatus_level_pct=mem_pct,
            iogpu_wired_limit_bytes=int(wired_mb) * 1024 * 1024 if wired_mb > 0 else 0,
            boot_session_uuid=self._boot_uuid,
            ok=ok,
            error=err,
        )

    def process_footprint(self, pid: int) -> tuple[int | None, int | None, str | None]:
        if pid <= 0:
            return None, None, "EINVAL"
        info = _RUsageInfoV4()
        ctypes.set_errno(0)
        rc = self._lib.proc_pid_rusage(int(pid), _RUSAGE_INFO_V4, ctypes.byref(info))
        if rc != 0:
            err = ctypes.get_errno()
            name = errno.errorcode.get(err, f"ERRNO_{err}")
            return None, None, name
        return int(info.ri_phys_footprint), int(info.ri_proc_start_abstime), None

    def process_alive_status(self, identity: ProcessIdentity) -> str:
        """Distinguish confirmed 'alive', confirmed 'exited' (ESRCH/generation mismatch), and 'unknown' (EPERM/error)."""
        fp, start_abstime, err = self.process_footprint(identity.pid)
        if err == "ESRCH":
            return "exited"
        if err is not None or fp is None:
            return "unknown"
        if identity.start_abstime is not None and start_abstime is not None:
            if start_abstime != identity.start_abstime:
                return "exited"
        return "alive"

    def process_alive(self, identity: ProcessIdentity) -> bool:
        return self.process_alive_status(identity) == "alive"

    def parent_pid(self, pid: int) -> int | None:
        if pid <= 0:
            return None
        info = _ProcBsdInfo()
        sz = ctypes.sizeof(info)
        n = self._lib.proc_pidinfo(int(pid), _PROC_PIDTBSDINFO, 0, ctypes.byref(info), sz)
        if n < sz:
            return None
        return int(info.pbi_ppid)

    def peer_identity(self, conn: socket.socket) -> ProcessIdentity | None:
        # 1. Preferred: LOCAL_PEERTOKEN (audit_token_t: 8 x u32 -> [1]=euid, [5]=pid, [7]=pidversion)
        uid: int | None = None
        pid: int | None = None
        pidversion: int | None = None
        try:
            raw_tok = conn.getsockopt(_SOL_LOCAL, _LOCAL_PEERTOKEN, 32)
            if len(raw_tok) == 32:
                vals = struct.unpack("8I", raw_tok)
                uid = int(vals[1])
                pid = int(vals[5])
                pidversion = int(vals[7])
        except OSError:
            pass

        # 2. Fallback: LOCAL_PEERPID + LOCAL_PEERCRED
        if pid is None:
            try:
                raw_pid = conn.getsockopt(_SOL_LOCAL, _LOCAL_PEERPID, 4)
                if len(raw_pid) == 4:
                    pid = int(struct.unpack("i", raw_pid)[0])
            except OSError:
                pass
        if uid is None:
            try:
                # struct xucred starts with cr_version (u32), cr_uid (u32)
                raw_cred = conn.getsockopt(_SOL_LOCAL, _LOCAL_PEERCRED, 76)
                if len(raw_cred) >= 8:
                    _, cr_uid = struct.unpack("II", raw_cred[:8])
                    uid = int(cr_uid)
            except OSError:
                pass

        if pid is None or uid is None or pid <= 0:
            return None
        _, start_abstime, _ = self.process_footprint(pid)
        return ProcessIdentity(uid=uid, pid=pid, pidversion=pidversion, start_abstime=start_abstime)

    def list_top_processes(self, *, limit: int = 8) -> list[dict[str, int | str]]:
        """Best-effort census of same-UID processes sorted by ri_phys_footprint."""
        my_uid = os.getuid()
        n_bytes = self._lib.proc_listallpids(None, 0)
        if n_bytes <= 0:
            return []
        cap = max(256, n_bytes + 64)
        arr = (ctypes.c_int * cap)()
        n_pids = self._lib.proc_listallpids(arr, ctypes.sizeof(arr))
        if n_pids <= 0:
            return []
        rows: list[dict[str, int | str]] = []
        bsd = _ProcBsdInfo()
        bsd_sz = ctypes.sizeof(bsd)
        for i in range(min(n_pids, cap)):
            p = int(arr[i])
            if p <= 0:
                continue
            fp, _, err = self.process_footprint(p)
            if err is not None or fp is None or fp < 64 * 1024 * 1024:
                continue
            got = self._lib.proc_pidinfo(p, _PROC_PIDTBSDINFO, 0, ctypes.byref(bsd), bsd_sz)
            if got <= 0 or int(bsd.pbi_uid) != my_uid:
                continue
            name = (bsd.pbi_name or bsd.pbi_comm).decode("utf-8", errors="replace").strip("\x00") or f"pid:{p}"
            rows.append({"pid": p, "name": name, "phys_footprint_bytes": fp})
        rows.sort(key=lambda r: int(r["phys_footprint_bytes"]), reverse=True)
        return rows[: max(1, limit)]
