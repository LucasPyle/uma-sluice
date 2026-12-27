"""Sluice Unix-socket admission daemon.

Guarantees:
- Exclusive lifetime `fcntl.flock` on `broker.lock` (no split-brain brokers).
- Private directory mode 0700, socket mode 0600, Darwin 104-byte `sun_path` check.
- Inode-verified socket cleanup on shutdown (never unlinks a successor's socket).
- Kernel peer authentication via LOCAL_PEERTOKEN / LOCAL_PEERPID (same UID only).
- EMFILE-resilient accept loop, bounded clients, unconditional 64 KiB frame cap.
- Dedicated 10 Hz background telemetry sampler thread (never blocks under locks).
- 4-class priority wait queue with cooperative reclaim dispatch (trim/unwire/yield/evict).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import errno
import fcntl
import os
from pathlib import Path
import queue
import secrets
import socket
import sys
import threading
import time
from typing import Any

from .engine import AdmissionOutcome, SluiceEngine
from .protocol import FrameError, MAX_FRAME_BYTES, PROTOCOL_VERSION, decode_frame, encode_frame, error_reply, ok_reply
from .telemetry import TelemetryProvider, default_telemetry
from .types import Budgets, Priority, ProcessIdentity
from .units import require_non_negative_int

__version__ = "0.2.0"
_DARWIN_SUN_PATH_MAX = 103


def default_socket_path() -> Path:
    """Choose a private, <=103-byte Unix socket path for the current user."""
    env_override = os.environ.get("SLUICE_SOCKET")
    if env_override:
        return Path(env_override).expanduser()
    if sys.platform == "darwin":
        cand = Path.home() / "Library" / "Application Support" / "uma-sluice" / "broker.sock"
        if len(str(cand).encode("utf-8")) <= _DARWIN_SUN_PATH_MAX:
            return cand
    return Path(f"/tmp/uma-sluice-{os.getuid()}") / "broker.sock"


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    st = os.stat(path)
    if st.st_uid != os.getuid():
        raise PermissionError(f"runtime directory {path} is owned by uid {st.st_uid}, expected {os.getuid()}")


@dataclass
class _ClientConn:
    conn_id: str
    sock: socket.socket
    identity: ProcessIdentity
    client_name: str = "unknown"
    runtime: str = "generic"
    caps: tuple[str, ...] = ()
    default_priority: Priority = Priority.STANDARD
    send_lock: threading.Lock = field(default_factory=threading.Lock)
    closed: bool = False

    def send_json(self, payload: dict[str, Any]) -> bool:
        try:
            raw = encode_frame(payload)
        except FrameError:
            return False
        with self.send_lock:
            if self.closed:
                return False
            try:
                self.sock.sendall(raw)
                return True
            except OSError:
                self.closed = True
                return False


@dataclass
class _PendingWaiter:
    seq: int
    req_id: Any
    conn: _ClientConn
    identity: ProcessIdentity
    unified_bytes: int
    gpu_bytes: int
    priority: Priority
    preemptible: bool | None
    killable: bool
    reclaim_cost: int
    label: str
    parent_lease_id: str | None
    deadline_ns: int
    event: threading.Event = field(default_factory=threading.Event)
    outcome: AdmissionOutcome | None = None
    cancelled: bool = False


class SluiceDaemon:
    """Single-user Unix-socket UMA coordination daemon."""

    def __init__(
        self,
        *,
        socket_path: str | Path | None = None,
        telemetry: TelemetryProvider | None = None,
        budgets: Budgets | None = None,
        max_clients: int = 256,
        sampler_hz: float = 10.0,
        start_warming: bool = False,
        epoch: int = 1,
    ) -> None:
        self.socket_path = Path(socket_path) if socket_path is not None else default_socket_path()
        if len(str(self.socket_path).encode("utf-8")) > _DARWIN_SUN_PATH_MAX:
            raise ValueError(
                f"socket path exceeds Darwin sun_path limit ({_DARWIN_SUN_PATH_MAX} bytes): {self.socket_path}"
            )
        self.lock_path = self.socket_path.with_suffix(".lock")
        self.telemetry = telemetry or default_telemetry()
        if budgets is None:
            initial = self.telemetry.sample()
            mem = initial.memsize_bytes if initial.memsize_bytes > 0 else 16 * 1024**3
            budgets = Budgets.for_machine(mem, iogpu_wired_limit_bytes=initial.iogpu_wired_limit_bytes)
        self.budgets = budgets
        self.engine = SluiceEngine(self.telemetry, budgets, epoch=epoch, start_warming=start_warming)
        self.max_clients = max(4, int(max_clients))
        self._sampler_interval = 1.0 / max(1.0, float(sampler_hz))

        self._lock_fd: int | None = None
        self._srv_sock: socket.socket | None = None
        self._sock_inode: int | None = None
        self._stop_evt = threading.Event()
        self._clients_lock = threading.Lock()
        self._clients: dict[str, _ClientConn] = {}
        self._waiters_lock = threading.Lock()
        self._waiters: list[_PendingWaiter] = []
        self._waiter_seq = 0
        self._wake_scheduler = threading.Event()
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        _ensure_private_dir(self.socket_path.parent)

        # 1. Acquire exclusive lifetime lock BEFORE touching socket file
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            raise RuntimeError(f"Another Sluice daemon already owns {self.lock_path}") from exc
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        self._lock_fd = fd

        # 2. Safe stale socket removal (we own the lock, so no live peer daemon can race us)
        if self.socket_path.exists() or self.socket_path.is_symlink():
            try:
                self.socket_path.unlink()
            except OSError:
                pass

        # 3. Bind with strict 0o077 umask so socket is never world-accessible even briefly
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old_umask = os.umask(0o077)
        try:
            srv.bind(str(self.socket_path))
            os.chmod(self.socket_path, 0o600)
        finally:
            os.umask(old_umask)
        srv.listen(min(128, self.max_clients))
        srv.settimeout(0.25)
        self._srv_sock = srv
        self._sock_inode = os.stat(self.socket_path).st_ino

        # Seed initial snapshot immediately
        self.engine.update_snapshot()

        # 4. Launch background sampler, scheduler, and accept threads
        self._stop_evt.clear()
        for name, target in (
            ("sluice-sampler", self._sampler_loop),
            ("sluice-scheduler", self._scheduler_loop),
            ("sluice-accept", self._accept_loop),
        ):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def serve_forever(self) -> None:
        self.start()
        try:
            while not self._stop_evt.is_set():
                self._stop_evt.wait(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop_evt.set()
        self._wake_scheduler.set()

        if self._srv_sock is not None:
            try:
                self._srv_sock.close()
            except OSError:
                pass
            self._srv_sock = None

        # Close all client connections cleanly
        with self._clients_lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for c in clients:
            c.closed = True
            try:
                c.sock.close()
            except OSError:
                pass

        # Wake any blocked waiters
        with self._waiters_lock:
            for w in self._waiters:
                w.cancelled = True
                w.event.set()
            self._waiters.clear()

        for t in self._threads:
            t.join(timeout=1.5)
        self._threads.clear()

        # Inode-verified unlink so we never delete a successor's socket
        if self._sock_inode is not None:
            try:
                st = os.stat(self.socket_path)
                if st.st_ino == self._sock_inode:
                    self.socket_path.unlink()
            except OSError:
                pass
            self._sock_inode = None

        if self._lock_fd is not None:
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
                os.close(self._lock_fd)
            except OSError:
                pass
            self._lock_fd = None

    # --- Background Loops ---

    def _sampler_loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                self.engine.update_snapshot()
            except Exception:
                pass
            self._wake_scheduler.set()
            self._stop_evt.wait(self._sampler_interval)

    def _scheduler_loop(self) -> None:
        """Process priority wait queue and drive cooperative reclaim every 50 ms."""
        while not self._stop_evt.is_set():
            self._wake_scheduler.wait(0.05)
            self._wake_scheduler.clear()
            if self._stop_evt.is_set():
                break
            self._process_waiters()

    def _process_waiters(self) -> None:
        now = self.telemetry.now_ns()
        with self._waiters_lock:
            if not self._waiters:
                return
            # Sort: highest priority first, then FIFO seq
            self._waiters.sort(key=lambda w: (-int(w.priority), w.seq))
            remaining: list[_PendingWaiter] = []
            highest_blocked_prio: Priority | None = None

            for w in self._waiters:
                if w.cancelled or w.conn.closed:
                    w.event.set()
                    continue
                if now >= w.deadline_ns:
                    w.outcome = AdmissionOutcome(
                        granted=False,
                        error_code="queue_timeout",
                        error_message="Timed out waiting for unified/GPU memory budget",
                        retry_after_ms=2000,
                    )
                    w.event.set()
                    continue
                # Strict priority barrier: lower priority may not pass a waiting higher priority
                if highest_blocked_prio is not None and w.priority < highest_blocked_prio:
                    remaining.append(w)
                    continue

                outcome = self.engine.try_acquire(
                    conn_id=w.conn.conn_id,
                    client_name=w.conn.client_name,
                    runtime=w.conn.runtime,
                    label=w.label,
                    identity=w.identity,
                    unified_bytes=w.unified_bytes,
                    gpu_bytes=w.gpu_bytes,
                    priority=w.priority,
                    preemptible=w.preemptible,
                    killable=w.killable,
                    reclaim_cost=w.reclaim_cost,
                    caps=w.conn.caps,
                    parent_lease_id=w.parent_lease_id,
                )
                if outcome.granted:
                    w.outcome = outcome
                    w.event.set()
                    continue

                # Could not grant yet -> trigger cooperative reclaim if insufficient_memory
                if outcome.error_code == "insufficient_memory":
                    need_uni = int(outcome.detail.get("deficit_unified_bytes", w.unified_bytes))
                    need_gpu = int(outcome.detail.get("deficit_gpu_bytes", w.gpu_bytes))
                    cmds = self.engine.plan_reclaim(
                        requester_priority=w.priority,
                        need_unified_bytes=need_uni,
                        need_gpu_bytes=need_gpu,
                        reason=f"{w.priority.label}_waiter",
                    )
                    for cmd in cmds:
                        self._dispatch_reclaim(cmd.conn_id, cmd.to_event())
                    highest_blocked_prio = w.priority
                    remaining.append(w)
                elif outcome.error_code in ("warming", "memory_pressure", "thermal_pressure"):
                    highest_blocked_prio = w.priority
                    remaining.append(w)
                else:
                    # Fatal/invalid/telemetry_unavailable error -> fail immediately
                    w.outcome = outcome
                    w.event.set()

            self._waiters = remaining

    def _dispatch_reclaim(self, conn_id: str, event_payload: dict[str, Any]) -> None:
        with self._clients_lock:
            target = self._clients.get(conn_id)
        if target is not None:
            target.send_json(event_payload)

    # --- Accept & Connection Handling ---

    def _accept_loop(self) -> None:
        my_uid = os.getuid()
        while not self._stop_evt.is_set() and self._srv_sock is not None:
            try:
                conn, _ = self._srv_sock.accept()
            except socket.timeout:
                continue
            except OSError as exc:
                if self._stop_evt.is_set():
                    break
                # Survive transient EMFILE / ENFILE / ECONNABORTED without killing the daemon
                if exc.errno in (errno.EMFILE, errno.ENFILE, errno.ECONNABORTED, errno.EAGAIN, errno.EINTR):
                    time.sleep(0.05)
                    continue
                if exc.errno == errno.EBADF:
                    break
                time.sleep(0.05)
                continue

            ident = self.telemetry.peer_identity(conn)
            if ident is None or ident.uid != my_uid:
                try:
                    conn.close()
                except OSError:
                    pass
                continue

            with self._clients_lock:
                if len(self._clients) >= self.max_clients:
                    try:
                        conn.sendall(encode_frame(error_reply(None, "too_many_clients", "Broker client limit reached", retry_after_ms=500)))
                    except OSError:
                        pass
                    try:
                        conn.close()
                    except OSError:
                        pass
                    continue
                conn_id = f"C_{secrets.token_hex(6)}"
                client = _ClientConn(conn_id=conn_id, sock=conn, identity=ident)
                self._clients[conn_id] = client

            t = threading.Thread(target=self._handle_client, args=(client,), name=f"sluice-{conn_id}", daemon=True)
            t.start()

    def _handle_client(self, client: _ClientConn) -> None:
        client.sock.settimeout(1.0)
        buf = bytearray()
        discarding_oversized = False
        try:
            while not self._stop_evt.is_set() and not client.closed:
                try:
                    chunk = client.sock.recv(8192)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not chunk:
                    break
                buf.extend(chunk)
                while True:
                    nl = buf.find(b"\n")
                    if discarding_oversized:
                        if nl == -1:
                            buf.clear()
                            break
                        del buf[: nl + 1]
                        discarding_oversized = False
                        client.send_json(error_reply(None, "bad_frame", f"frame exceeds {MAX_FRAME_BYTES} bytes"))
                        continue
                    if nl == -1:
                        if len(buf) > MAX_FRAME_BYTES:
                            buf.clear()
                            discarding_oversized = True
                        break
                    line = bytes(buf[: nl + 1])
                    del buf[: nl + 1]
                    self._dispatch_line(client, line)
        finally:
            client.closed = True
            with self._clients_lock:
                self._clients.pop(client.conn_id, None)
            with self._waiters_lock:
                for w in self._waiters:
                    if w.conn.conn_id == client.conn_id:
                        w.cancelled = True
                        w.event.set()
            try:
                client.sock.close()
            except OSError:
                pass
            self.engine.on_disconnect(client.conn_id)
            self._wake_scheduler.set()

    def _dispatch_line(self, client: _ClientConn, raw_line: bytes) -> None:
        try:
            msg = decode_frame(raw_line)
        except FrameError as exc:
            client.send_json(error_reply(exc.req_id, exc.code, exc.message))
            return

        req_id = msg.get("id")
        op = msg.get("op")
        if not isinstance(op, str):
            client.send_json(error_reply(req_id, "bad_frame", "missing string 'op'"))
            return

        if op == "hello":
            self._op_hello(client, req_id, msg)
        elif op == "acquire":
            self._op_acquire(client, req_id, msg)
        elif op == "reattach":
            self._op_reattach(client, req_id, msg)
        elif op == "reclaimed":
            self._op_reclaimed(client, req_id, msg)
        elif op == "release":
            self._op_release(client, req_id, msg)
        elif op == "status":
            self._op_status(client, req_id, msg)
        else:
            client.send_json(error_reply(req_id, "unknown_op", f"unsupported op: {op!r}"))

    def _op_hello(self, client: _ClientConn, req_id: Any, msg: dict[str, Any]) -> None:
        if isinstance(msg.get("client"), str) and msg["client"].strip():
            client.client_name = msg["client"].strip()[:64]
        if isinstance(msg.get("runtime"), str) and msg["runtime"].strip():
            client.runtime = msg["runtime"].strip()[:32]
        caps = msg.get("caps")
        if isinstance(caps, list):
            client.caps = tuple(str(c) for c in caps if isinstance(c, str))[:16]
        if "priority" in msg:
            try:
                client.default_priority = Priority.parse(msg["priority"])
            except ValueError as exc:
                client.send_json(error_reply(req_id, "invalid_request", str(exc)))
                return
        client.send_json(
            ok_reply(
                req_id,
                server=f"uma-sluice/{__version__}",
                epoch=self.engine.epoch,
                state="warming" if self.engine.is_warming() else "ready",
                budgets=self.budgets.to_dict(),
                peer=client.identity.to_dict(),
            )
        )

    def _resolve_target_identity(self, client: _ClientConn, target_pid: Any) -> tuple[ProcessIdentity | None, str | None]:
        if target_pid is None:
            return client.identity, None
        if isinstance(target_pid, bool) or not isinstance(target_pid, int) or target_pid <= 0:
            return None, "target_pid must be a positive integer"
        if target_pid == client.identity.pid:
            return client.identity, None
        # Verify caller is the parent of target_pid (prevents arbitrary PID spoofing)
        ppid = self.telemetry.parent_pid(target_pid)
        if ppid != client.identity.pid:
            return None, f"target_pid {target_pid} is not a direct child of peer pid {client.identity.pid}"
        _, start_abs, err = self.telemetry.process_footprint(target_pid)
        if err is not None:
            return None, f"cannot inspect target_pid {target_pid}: {err}"
        return ProcessIdentity(uid=client.identity.uid, pid=target_pid, start_abstime=start_abs), None

    def _op_acquire(self, client: _ClientConn, req_id: Any, msg: dict[str, Any]) -> None:
        try:
            unified_bytes = require_non_negative_int(msg.get("unified_bytes"), name="unified_bytes")
            raw_gpu = msg.get("gpu_bytes")
            gpu_bytes = unified_bytes if raw_gpu is None else require_non_negative_int(raw_gpu, name="gpu_bytes")
            priority = Priority.parse(msg.get("priority", client.default_priority))
            wait_ms = require_non_negative_int(msg.get("wait_ms", 0), name="wait_ms")
            reclaim_cost = require_non_negative_int(msg.get("reclaim_cost", 10), name="reclaim_cost")
        except ValueError as exc:
            client.send_json(error_reply(req_id, "invalid_request", str(exc)))
            return

        preemptible = msg.get("preemptible")
        if preemptible is not None and not isinstance(preemptible, bool):
            client.send_json(error_reply(req_id, "invalid_request", "preemptible must be boolean"))
            return
        killable = bool(msg.get("killable", False))
        label = str(msg.get("label") or client.client_name)[:80]
        raw_parent = msg.get("parent_lease_id")
        parent_lease_id = str(raw_parent) if isinstance(raw_parent, str) and raw_parent.strip() else None

        ident, err = self._resolve_target_identity(client, msg.get("target_pid"))
        if err is not None or ident is None:
            client.send_json(error_reply(req_id, "unauthorized_target_pid", err or "invalid target_pid"))
            return

        # Fast-path try if no higher-priority waiter is queued
        can_try_fast = True
        with self._waiters_lock:
            if any(w.priority > priority and not w.cancelled for w in self._waiters):
                can_try_fast = False

        if can_try_fast:
            outcome = self.engine.try_acquire(
                conn_id=client.conn_id,
                client_name=client.client_name,
                runtime=client.runtime,
                label=label,
                identity=ident,
                unified_bytes=unified_bytes,
                gpu_bytes=gpu_bytes,
                priority=priority,
                preemptible=preemptible,
                killable=killable,
                reclaim_cost=reclaim_cost,
                caps=client.caps,
                parent_lease_id=parent_lease_id,
            )
            if outcome.granted or wait_ms == 0 or outcome.error_code not in ("insufficient_memory", "warming", "memory_pressure", "thermal_pressure"):
                self._send_acquire_outcome(client, req_id, outcome)
                return

        if wait_ms == 0:
            client.send_json(
                error_reply(req_id, "insufficient_memory", "Higher-priority request is waiting in queue", retry_after_ms=1000)
            )
            return

        # Enqueue in priority wait queue and drive cooperative reclaim
        deadline_ns = self.telemetry.now_ns() + wait_ms * 1_000_000
        with self._waiters_lock:
            self._waiter_seq += 1
            waiter = _PendingWaiter(
                seq=self._waiter_seq,
                req_id=req_id,
                conn=client,
                identity=ident,
                unified_bytes=unified_bytes,
                gpu_bytes=gpu_bytes,
                priority=priority,
                preemptible=preemptible,
                killable=killable,
                reclaim_cost=reclaim_cost,
                label=label,
                parent_lease_id=parent_lease_id,
                deadline_ns=deadline_ns,
            )
            self._waiters.append(waiter)
        self._wake_scheduler.set()

        # Block this client handler thread until granted, timed out, or daemon stopped
        waiter.event.wait(timeout=(wait_ms / 1000.0) + 1.0)
        outcome = waiter.outcome or AdmissionOutcome(
            granted=False,
            error_code="queue_timeout",
            error_message="Timed out waiting for unified/GPU memory budget",
            retry_after_ms=2000,
        )
        self._send_acquire_outcome(client, req_id, outcome)

    def _send_acquire_outcome(self, client: _ClientConn, req_id: Any, outcome: AdmissionOutcome) -> None:
        if outcome.granted and outcome.lease is not None:
            client.send_json(
                ok_reply(
                    req_id,
                    lease_id=outcome.lease.lease_id,
                    reattach_token=outcome.lease.reattach_token,
                    epoch=self.engine.epoch,
                    apply=outcome.apply_ceilings,
                )
            )
        else:
            client.send_json(
                error_reply(
                    req_id,
                    outcome.error_code or "insufficient_memory",
                    outcome.error_message or "admission denied",
                    retry_after_ms=outcome.retry_after_ms,
                    detail=outcome.detail,
                )
            )

    def _op_reattach(self, client: _ClientConn, req_id: Any, msg: dict[str, Any]) -> None:
        try:
            unified_bytes = require_non_negative_int(msg.get("unified_bytes"), name="unified_bytes")
            raw_gpu = msg.get("gpu_bytes")
            gpu_bytes = unified_bytes if raw_gpu is None else require_non_negative_int(raw_gpu, name="gpu_bytes")
            priority = Priority.parse(msg.get("priority", client.default_priority))
        except ValueError as exc:
            client.send_json(error_reply(req_id, "invalid_request", str(exc)))
            return
        lease_id = str(msg.get("lease_id") or "")
        token = str(msg.get("reattach_token") or "")
        preemptible = bool(msg.get("preemptible", priority <= Priority.BATCH))
        killable = bool(msg.get("killable", False))
        label = str(msg.get("label") or client.client_name)[:80]
        raw_parent = msg.get("parent_lease_id")
        parent_lease_id = str(raw_parent) if isinstance(raw_parent, str) and raw_parent.strip() else None
        outcome = self.engine.reattach(
            conn_id=client.conn_id,
            lease_id=lease_id,
            reattach_token=token,
            client_name=client.client_name,
            runtime=client.runtime,
            label=label,
            identity=client.identity,
            unified_bytes=unified_bytes,
            gpu_bytes=gpu_bytes,
            priority=priority,
            preemptible=preemptible,
            killable=killable,
            caps=client.caps,
        )
        self._send_acquire_outcome(client, req_id, outcome)

    def _op_reclaimed(self, client: _ClientConn, req_id: Any, msg: dict[str, Any]) -> None:
        lease_id = str(msg.get("lease_id") or "")
        level = str(msg.get("level") or "")
        status = str(msg.get("status") or "done")
        try:
            freed_est = require_non_negative_int(msg.get("freed_est_bytes", 0), name="freed_est_bytes")
            raw_new_gpu = msg.get("new_gpu_limit_bytes")
            new_gpu = None if raw_new_gpu is None else require_non_negative_int(raw_new_gpu, name="new_gpu_limit_bytes")
        except ValueError as exc:
            client.send_json(error_reply(req_id, "invalid_request", str(exc)))
            return
        ok = self.engine.note_reclaimed(
            conn_id=client.conn_id,
            lease_id=lease_id,
            level=level,
            status=status,
            freed_est_bytes=freed_est,
            new_gpu_limit_bytes=new_gpu,
        )
        if not ok:
            client.send_json(error_reply(req_id, "lease_not_found", f"owned lease not found: {lease_id}"))
            return
        # Refresh telemetry so kernel-measured delta wakes waiters promptly
        self.engine.update_snapshot()
        self._wake_scheduler.set()
        client.send_json(ok_reply(req_id, lease_id=lease_id, acknowledged=True))

    def _op_release(self, client: _ClientConn, req_id: Any, msg: dict[str, Any]) -> None:
        lease_id = str(msg.get("lease_id") or "")
        ok = self.engine.release(conn_id=client.conn_id, lease_id=lease_id)
        if not ok:
            client.send_json(error_reply(req_id, "lease_not_found", f"owned lease not found: {lease_id}"))
            return
        self._wake_scheduler.set()
        client.send_json(ok_reply(req_id, lease_id=lease_id, released=True))

    def _op_status(self, client: _ClientConn, req_id: Any, msg: dict[str, Any]) -> None:
        include_all = bool(msg.get("include_leases", False))
        st = self.engine.status(conn_id=client.conn_id, include_all_leases=include_all)
        with self._waiters_lock:
            st["queued_waiters"] = sum(1 for w in self._waiters if not w.cancelled)
        client.send_json(ok_reply(req_id, **st))
