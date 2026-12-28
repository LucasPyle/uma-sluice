"""Supervised CLI subprocess runner for `sluice lease -- <cmd>` (v0.2 hardened).

Fixes wrapper-vs-child double-counting:
1. Spawns the child gated on a read-pipe FD (`/bin/sh -c 'read _ <&FD; exec "$@"'`),
   so the child exists as a verified direct child (`pbi_ppid == wrapper_pid`) at 0 MB
   before `exec`ing the real binary.
2. Acquires the Sluice lease with `target_pid=proc.pid`, so the daemon measures the
   actual child workload's `ri_phys_footprint` (no double-counting!).
3. On grant, writes `go\n` to the pipe so the child immediately `exec`s in-place with
   the exact same PID. On denial, terminates and reaps the waiting child cleanly.
4. Forwards `SIGTERM`, `SIGINT`, and `SIGHUP` to the child so killing the wrapper
   never orphans an unleased workload.
"""

from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from typing import Any, Sequence

from ..client import Broker
from ..types import AdmissionDenied, BrokerUnavailable, Priority

EXIT_DENIED = 75       # EX_TEMPFAIL (admission denied / timeout)
EXIT_UNAVAILABLE = 69  # EX_UNAVAILABLE (broker unreachable)
EXIT_EVICTED = 143     # Terminated cooperatively via --killable evict


def _terminate_and_reap(proc: subprocess.Popen[bytes], grace_s: float = 3.0) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=max(0.2, grace_s))
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=1.0)
        except OSError:
            pass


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
    """Acquire a child-PID-bound Sluice lease, exec `command`, and preserve its exit code."""
    if not command:
        raise ValueError("command must be non-empty")

    cmd_label = label or Path(command[0]).name
    evicted = threading.Event()
    proc_holder: list[subprocess.Popen[bytes] | None] = [None]

    def _on_evict() -> None:
        evicted.set()
        proc = proc_holder[0]
        if proc is not None:
            _terminate_and_reap(proc, grace_s=grace_s)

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

    r_fd, w_fd = os.pipe()
    proc: subprocess.Popen[bytes] | None = None
    prev_handlers: dict[int, Any] = {}
    try:
        with broker:
            env = os.environ.copy()
            env["SLUICE_SOCKET"] = str(broker.socket_path)
            # Launch paused child waiting on read-pipe FD so we can bind exact `target_pid` BEFORE exec
            gate_script = f'IFS= read -r _ <&{r_fd} || exit 125; exec "$@"'
            proc = subprocess.Popen(
                ["/bin/sh", "-c", gate_script, "--", *command],
                pass_fds=(r_fd,),
                env=env,
            )
            proc_holder[0] = proc
            os.close(r_fd)
            r_fd = -1

            # Forward SIGTERM/SIGINT/SIGHUP to supervised child
            def _fwd_signal(signum: int, frame: Any) -> None:
                if proc is not None and proc.poll() is None:
                    try:
                        proc.send_signal(signum)
                    except OSError:
                        pass

            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                if threading.current_thread() is threading.main_thread():
                    prev_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, _fwd_signal)

            try:
                lease = broker.acquire(
                    memory=unified_bytes,
                    gpu=gpu_bytes,
                    priority=priority,
                    preemptible=preemptible if preemptible is not None else killable,
                    killable=killable,
                    wait=wait_s,
                    label=cmd_label,
                    target_pid=proc.pid,
                    on_evict=_on_evict if killable else None,
                )
            except AdmissionDenied as exc:
                os.close(w_fd)
                w_fd = -1
                _terminate_and_reap(proc, grace_s=1.0)
                retry = f" (retry_after={exc.retry_after_ms}ms)" if exc.retry_after_ms else ""
                print(f"sluice: admission denied [{exc.code}]: {exc.message}{retry}", file=sys.stderr)
                return EXIT_DENIED
            except BaseException:
                if w_fd >= 0:
                    try:
                        os.close(w_fd)
                    except OSError:
                        pass
                    w_fd = -1
                _terminate_and_reap(proc, grace_s=1.0)
                raise

            with lease:
                # Release the pre-exec gate so the child immediately execs the real workload
                os.write(w_fd, b"go\n")
                os.close(w_fd)
                w_fd = -1
                rc = proc.wait()
                if evicted.is_set():
                    return EXIT_EVICTED
                return int(rc)
    except BrokerUnavailable as exc:
        if proc is not None:
            _terminate_and_reap(proc, grace_s=1.0)
        print(f"sluice: {exc.message}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    finally:
        if r_fd >= 0:
            try:
                os.close(r_fd)
            except OSError:
                pass
        if w_fd >= 0:
            try:
                os.close(w_fd)
            except OSError:
                pass
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except Exception:
                pass
