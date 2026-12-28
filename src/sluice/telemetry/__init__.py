"""Telemetry provider interface for Sluice."""

from __future__ import annotations

import socket
import sys
from typing import Protocol, runtime_checkable

from ..types import ProcessIdentity, TelemetrySnapshot


@runtime_checkable
class TelemetryProvider(Protocol):
    """Abstract macOS / simulated kernel telemetry provider."""

    def now_ns(self) -> int:
        """Boot-scoped continuous monotonic clock in nanoseconds (advances during sleep)."""
        ...

    def sample(self) -> TelemetrySnapshot:
        """Return a host unified memory and pressure snapshot (ok=False on failure)."""
        ...

    def process_footprint(self, pid: int) -> tuple[int | None, int | None, str | None]:
        """Return (phys_footprint_bytes, proc_start_abstime, error_code).

        Returns (None, None, "ESRCH") if exited, (None, None, "EPERM") if inaccessible.
        Never conflates errors with 0 bytes.
        """
        ...

    def process_alive_status(self, identity: ProcessIdentity) -> str:
        """Return 'alive', 'exited' (confirmed), or 'unknown' (EPERM/unavailable)."""
        ...

    def process_alive(self, identity: ProcessIdentity) -> bool:
        """Return True if the exact process generation (pid + start_abstime/pidversion) is still live."""
        ...

    def parent_pid(self, pid: int) -> int | None:
        """Return parent PID of `pid`, or None if unavailable/exited."""
        ...

    def peer_identity(self, conn: socket.socket) -> ProcessIdentity | None:
        """Extract kernel-verified peer identity from a Unix stream socket."""
        ...

    def list_top_processes(self, *, limit: int = 8) -> list[dict[str, int | str]]:
        """Best-effort census of top same-UID processes by phys_footprint (for doctor/watch)."""
        ...


def default_telemetry() -> TelemetryProvider:
    if sys.platform == "darwin":
        from .darwin import DarwinTelemetry

        return DarwinTelemetry()
    from .simulated import SimulatedTelemetry

    return SimulatedTelemetry()
