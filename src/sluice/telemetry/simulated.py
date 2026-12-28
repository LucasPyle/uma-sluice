"""Deterministic simulated telemetry provider for unit, property, and fault-injection tests."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import socket

from ..types import PressureLevel, ProcessIdentity, TelemetrySnapshot, ThermalState
from ..units import GIB


@dataclass
class SimProcess:
    uid: int
    pid: int
    pidversion: int = 1
    start_abstime: int = 1000
    ppid: int = 1
    footprint_bytes: int = 0
    alive: bool = True
    name: str = "sim-worker"


class SimulatedTelemetry:
    """In-memory telemetry oracle for deterministic simulation & CI verification."""

    def __init__(
        self,
        *,
        memsize_bytes: int = 128 * GIB,
        base_used_bytes: int = 20 * GIB,
        base_wired_bytes: int = 10 * GIB,
        iogpu_wired_limit_bytes: int = 0,
        pressure: PressureLevel = PressureLevel.NORMAL,
        thermal: ThermalState = ThermalState.NOMINAL,
    ) -> None:
        self.memsize_bytes = memsize_bytes
        self.base_used_bytes = base_used_bytes
        self.base_wired_bytes = base_wired_bytes
        self.iogpu_wired_limit_bytes = iogpu_wired_limit_bytes
        self.pressure = pressure
        self.thermal = thermal
        self.swap_used_bytes = 0
        self.compressions_total = 0
        self.swapouts_total = 0
        self.fail_sample_error: str | None = None
        self._now_ns = 1_000_000_000_000
        self.processes: dict[int, SimProcess] = {}
        self.external_wired_bytes: int = 0
        self.peer_override: ProcessIdentity | None = None

    def advance_s(self, seconds: float) -> None:
        self._now_ns += int(seconds * 1_000_000_000)

    def set_now_ns(self, value: int) -> None:
        self._now_ns = int(value)

    def now_ns(self) -> int:
        return self._now_ns

    def register_process(
        self,
        pid: int,
        *,
        uid: int | None = None,
        footprint_bytes: int = 0,
        pidversion: int = 1,
        start_abstime: int = 1000,
        ppid: int = 1,
        name: str = "sim-worker",
    ) -> SimProcess:
        proc = SimProcess(
            uid=os.getuid() if uid is None else uid,
            pid=pid,
            pidversion=pidversion,
            start_abstime=start_abstime,
            ppid=ppid,
            footprint_bytes=footprint_bytes,
            alive=True,
            name=name,
        )
        self.processes[pid] = proc
        return proc

    def materialize(self, pid: int, delta_bytes: int, *, wired_delta_bytes: int | None = None) -> None:
        proc = self.processes[pid]
        proc.footprint_bytes = max(0, proc.footprint_bytes + delta_bytes)
        wd = delta_bytes if wired_delta_bytes is None else wired_delta_bytes
        self.external_wired_bytes = max(0, self.external_wired_bytes + wd)

    def kill_process(self, pid: int, *, release_wired_bytes: int | None = None) -> None:
        proc = self.processes.get(pid)
        if proc is not None:
            freed = proc.footprint_bytes if release_wired_bytes is None else release_wired_bytes
            proc.alive = False
            proc.footprint_bytes = 0
            self.external_wired_bytes = max(0, self.external_wired_bytes - freed)

    def sample(self) -> TelemetrySnapshot:
        if self.fail_sample_error is not None:
            return TelemetrySnapshot(
                sampled_ns=self._now_ns,
                memsize_bytes=self.memsize_bytes,
                used_unified_bytes=0,
                wired_bytes=0,
                compressor_bytes=0,
                free_bytes=0,
                purgeable_bytes=0,
                swap_used_bytes=0,
                compressions_total=self.compressions_total,
                swapouts_total=self.swapouts_total,
                pressure=PressureLevel.UNKNOWN,
                ok=False,
                error=self.fail_sample_error,
            )
        proc_total = sum(p.footprint_bytes for p in self.processes.values() if p.alive)
        used = self.base_used_bytes + proc_total
        wired = self.base_wired_bytes + self.external_wired_bytes
        free = max(0, self.memsize_bytes - used)
        ok = self.pressure != PressureLevel.UNKNOWN
        return TelemetrySnapshot(
            sampled_ns=self._now_ns,
            memsize_bytes=self.memsize_bytes,
            used_unified_bytes=used,
            wired_bytes=wired,
            compressor_bytes=0,
            free_bytes=free,
            purgeable_bytes=0,
            swap_used_bytes=self.swap_used_bytes,
            compressions_total=self.compressions_total,
            swapouts_total=self.swapouts_total,
            pressure=self.pressure,
            thermal=self.thermal,
            memorystatus_level_pct=int(round(100 * free / max(1, self.memsize_bytes))),
            iogpu_wired_limit_bytes=self.iogpu_wired_limit_bytes,
            boot_session_uuid="SIM-BOOT-0001",
            ok=ok,
            error=None if ok else "simulated unknown pressure",
        )

    def process_footprint(self, pid: int) -> tuple[int | None, int | None, str | None]:
        proc = self.processes.get(pid)
        if proc is None or not proc.alive:
            return None, None, "ESRCH"
        return proc.footprint_bytes, proc.start_abstime, None

    def process_alive_status(self, identity: ProcessIdentity) -> str:
        proc = self.processes.get(identity.pid)
        if proc is None or not proc.alive:
            return "exited"
        if identity.pidversion is not None and proc.pidversion != identity.pidversion:
            return "exited"
        if identity.start_abstime is not None and proc.start_abstime != identity.start_abstime:
            return "exited"
        return "alive"

    def process_alive(self, identity: ProcessIdentity) -> bool:
        return self.process_alive_status(identity) == "alive"

    def parent_pid(self, pid: int) -> int | None:
        proc = self.processes.get(pid)
        if proc is None or not proc.alive:
            return None
        return proc.ppid

    def peer_identity(self, conn: socket.socket) -> ProcessIdentity | None:
        if self.peer_override is not None:
            return self.peer_override
        pid = os.getpid()
        if pid not in self.processes:
            self.register_process(pid, footprint_bytes=32 * 1024**2)
        proc = self.processes[pid]
        return ProcessIdentity(
            uid=proc.uid,
            pid=proc.pid,
            pidversion=proc.pidversion,
            start_abstime=proc.start_abstime,
        )

    def list_top_processes(self, *, limit: int = 8) -> list[dict[str, int | str]]:
        rows = [
            {"pid": p.pid, "name": p.name, "phys_footprint_bytes": p.footprint_bytes}
            for p in self.processes.values()
            if p.alive
        ]
        rows.sort(key=lambda r: int(r["phys_footprint_bytes"]), reverse=True)
        return rows[: max(1, limit)]
