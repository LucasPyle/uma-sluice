"""Supervised CLI subprocess runner for `sluice lease -- <cmd>`."""

from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from typing import Sequence

from ..client import Broker
from ..types import AdmissionDenied, BrokerUnavailable, Priority

EXIT_DENIED = 75       # EX_TEMPFAIL (admission denied / timeout)
EXIT_UNAVAILABLE = 69  # EX_UNAVAILABLE (broker unreachable)
EXIT_EVICTED = 143     # Terminated cooperatively via --killable evict


def run_leased_command(
    command: Sequence[str],
    *,
    unified_bytes: int,
    gpu_bytes: int | None = None,
    priority: str | Priority = Priority.STANDARD,
    preemptible: bool | None = None,
    killable: bool = False,
    wait_s: float = 0.0,
    label: str = "",
    socket_path: str | Path | None = None,
    grace_s: float = 5.0,
) -> int:
    """Acquire a Sluice lease, run `command` as a supervised child, and preserve its exit code."""
    if not command:
        raise ValueError("command must be non-empty")

    cmd_label = label or Path(command[0]).name
    evicted = threading.Event()
    proc_holder: list[subprocess.Popen[bytes] | None] = [None]

    def _on_evict() -> None:
        evicted.set()
        proc = proc_holder[0]
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
        except OSError:
            return
        try:
            proc.wait(timeout=max(0.5, grace_s))
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass

    try:
        broker = Broker.connect(
            socket_path=socket_path,
            client_name=f"cli:{cmd_label}",
            runtime="subprocess",
            caps=("evict",) if killable else (),
        )
    except BrokerUnavailable as exc:
        print(f"sluice: {exc.message}", file=sys.stderr)
        return EXIT_UNAVAILABLE

    try:
        with broker:
            try:
                lease = broker.acquire(
                    memory=unified_bytes,
                    gpu=gpu_bytes,
                    priority=priority,
                    preemptible=preemptible if preemptible is not None else killable,
                    killable=killable,
                    wait=wait_s,
                    label=cmd_label,
                    on_evict=_on_evict if killable else None,
                )
            except AdmissionDenied as exc:
                retry = f" (retry_after={exc.retry_after_ms}ms)" if exc.retry_after_ms else ""
                print(f"sluice: admission denied [{exc.code}]: {exc.message}{retry}", file=sys.stderr)
                return EXIT_DENIED

            with lease:
                env = os.environ.copy()
                env["SLUICE_SOCKET"] = str(broker.socket_path)
                env["SLUICE_LEASE_ID"] = lease.lease_id
                env["SLUICE_LEASE_TOKEN"] = lease.reattach_token
                if "mlx_wired_limit_bytes" in lease.apply_ceilings:
                    env["SLUICE_MLX_WIRED_LIMIT_BYTES"] = str(lease.apply_ceilings["mlx_wired_limit_bytes"])
                if "mlx_memory_limit_bytes" in lease.apply_ceilings:
                    env["SLUICE_MLX_MEMORY_LIMIT_BYTES"] = str(lease.apply_ceilings["mlx_memory_limit_bytes"])

                proc = subprocess.Popen(list(command), env=env)
                proc_holder[0] = proc
                try:
                    rc = proc.wait()
                except KeyboardInterrupt:
                    try:
                        proc.send_signal(signal.SIGINT)
                        rc = proc.wait(timeout=3.0)
                    except Exception:
                        proc.kill()
                        rc = 130
                if evicted.is_set():
                    return EXIT_EVICTED
                return int(rc)
    except BrokerUnavailable as exc:
        print(f"sluice: {exc.message}", file=sys.stderr)
        return EXIT_UNAVAILABLE
