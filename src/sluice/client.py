"""Synchronous and asynchronous Python SDK for Sluice.

Usage:
    from sluice import Broker, GiB

    broker = Broker.connect()
    with broker.lease(memory=24 * GiB, gpu=22 * GiB, priority="background", apply="mlx") as lease:
        for batch in batches:
            lease.checkpoint()
            run_batch(batch)
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import os
from pathlib import Path
import queue
import random
import socket
import threading
import time
from typing import Any, Callable
import weakref

from .adapters.mlx import apply_mlx_ceilings, trim_mlx_cache, unwire_mlx
from .adapters.mps import apply_mps_ceilings, trim_mps_cache
from .daemon import default_socket_path
from .protocol import FrameError, MAX_FRAME_BYTES, decode_frame, encode_frame
from .telemetry import default_telemetry
from .types import AdmissionDenied, BrokerUnavailable, Priority, ReclaimLevel, SluiceError
from .units import GIB, parse_bytes, require_non_negative_int

_LIVE_BROKERS: weakref.WeakSet[Broker] = weakref.WeakSet()


def _after_fork_child() -> None:
    for b in list(_LIVE_BROKERS):
        b._reset_after_fork()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_child)

ReclaimHandler = Callable[[dict[str, Any]], int | None]


@dataclass
class _LeaseSpec:
    unified_bytes: int
    gpu_bytes: int
    priority: Priority
    preemptible: bool | None
    killable: bool
    reclaim_cost: int
    label: str
    target_pid: int | None
    parent_lease_id: str | None
    apply: str | None
    wait_ms: int
    pool: str | None = None
    daemon_id: str | None = None
    slot_kind: str | None = None
    slot_group: str | None = None
    slot_group_concurrency: int = 1


class Lease:
    """Active resource lease with cooperative reclaim handling and checkpoint() support."""

    def __init__(
        self,
        broker: Broker,
        *,
        lease_id: str,
        reattach_token: str,
        epoch: int,
        apply_ceilings: dict[str, Any],
        spec: _LeaseSpec,
        on_trim: ReclaimHandler | None = None,
        on_unwire: ReclaimHandler | None = None,
        on_shed: ReclaimHandler | None = None,
        on_yield: Callable[[], None] | None = None,
        on_evict: Callable[[], None] | None = None,
    ) -> None:
        self._broker = broker
        self.lease_id = lease_id
        self.reattach_token = reattach_token
        self.epoch = epoch
        self.apply_ceilings = dict(apply_ceilings)
        self._spec = spec
        self._on_trim = on_trim
        self._on_unwire = on_unwire
        self._on_shed = on_shed
        self._on_yield = on_yield
        self._on_evict = on_evict
        self._yield_requested = threading.Event()
        self._lost = False
        self._released = False
        self._lock = threading.Lock()
        self.reclaim_history: list[dict[str, Any]] = []

    @property
    def yield_requested(self) -> bool:
        return self._yield_requested.is_set()

    @property
    def lost(self) -> bool:
        """True if daemon restarted and automatic reattach failed."""
        return self._lost

    def _apply_initial_ceilings(self) -> None:
        mode = (self._spec.apply or "").strip().lower()
        if mode == "mlx":
            apply_mlx_ceilings(
                wired_limit_bytes=self.apply_ceilings.get("mlx_wired_limit_bytes"),
                memory_limit_bytes=self.apply_ceilings.get("mlx_memory_limit_bytes"),
            )
        elif mode == "mps":
            frac = self.apply_ceilings.get("mps_memory_fraction")
            if isinstance(frac, (int, float)) and frac > 0:
                apply_mps_ceilings(memory_fraction=float(frac))

    def _handle_reclaim_event(self, event: dict[str, Any]) -> None:
        level = str(event.get("level") or "")
        self.reclaim_history.append(event)
        freed_est = 0
        new_gpu_limit: int | None = None
        mode = (self._spec.apply or "").strip().lower()

        if level == ReclaimLevel.TRIM.value:
            if self._on_trim is not None:
                res = self._on_trim(event)
                freed_est = int(res or 0)
            elif mode == "mlx":
                rep = trim_mlx_cache()
                freed_est = int(rep.get("freed_cache_bytes", 0))
            elif mode == "mps":
                rep = trim_mps_cache()
                freed_est = int(rep.get("freed_driver_bytes", 0))
            self._broker._send_reclaimed(self.lease_id, level, freed_est_bytes=freed_est)

        elif level == ReclaimLevel.UNWIRE.value:
            target_gpu = int(event.get("target_gpu_limit_bytes", 0))
            if self._on_unwire is not None:
                res = self._on_unwire(event)
                freed_est = int(res or 0)
                new_gpu_limit = target_gpu
            elif mode == "mlx":
                rep = unwire_mlx(target_gpu)
                if rep.get("wired_limit_applied"):
                    new_gpu_limit = target_gpu
            self._broker._send_reclaimed(
                self.lease_id,
                level,
                freed_est_bytes=freed_est,
                new_gpu_limit_bytes=new_gpu_limit,
            )

        elif level == ReclaimLevel.SHED.value:
            if self._on_shed is not None:
                res = self._on_shed(event)
                freed_est = int(res or 0)
            self._broker._send_reclaimed(self.lease_id, level, freed_est_bytes=freed_est)

        elif level == ReclaimLevel.YIELD.value:
            self._yield_requested.set()
            if self._on_yield is not None:
                try:
                    self._on_yield()
                except Exception:
                    pass

        elif level == ReclaimLevel.EVICT.value:
            self._yield_requested.set()
            if self._on_evict is not None:
                try:
                    self._on_evict()
                except Exception:
                    pass

    def checkpoint(
        self,
        *,
        on_save: Callable[[], None] | None = None,
        wait: float | None = None,
        backoff_s: float = 0.5,
    ) -> bool:
        """Cooperative safe point for background loops.

        If the broker requested a `yield`, runs `on_save`, releases the lease,
        waits with jittered backoff, and re-acquires before returning True.
        Returns False when no yield was pending.
        """
        if not self._yield_requested.is_set():
            return False
        if on_save is not None:
            on_save()
        self.release()

        # Jittered backoff before re-entering the priority queue
        time.sleep(max(0.05, backoff_s * random.uniform(0.8, 1.3)))
        # If caller's original wait was 0, default to 30s on checkpoint re-acquire so background loops don't immediately fail
        default_wait_s = max(self._spec.wait_ms / 1000.0, 30.0)
        wait_s = default_wait_s if wait is None else max(0.0, float(wait))
        new_lease = self._broker.acquire(
            memory=self._spec.unified_bytes,
            gpu=self._spec.gpu_bytes,
            priority=self._spec.priority,
            preemptible=self._spec.preemptible,
            killable=self._spec.killable,
            reclaim_cost=self._spec.reclaim_cost,
            label=self._spec.label,
            target_pid=self._spec.target_pid,
            parent_lease_id=self._spec.parent_lease_id,
            pool=self._spec.pool,
            daemon_id=self._spec.daemon_id,
            slot_kind=self._spec.slot_kind,
            slot_group=self._spec.slot_group,
            slot_group_concurrency=self._spec.slot_group_concurrency,
            apply=self._spec.apply,
            wait=wait_s,
            on_trim=self._on_trim,
            on_unwire=self._on_unwire,
            on_shed=self._on_shed,
            on_yield=self._on_yield,
            on_evict=self._on_evict,
        )
        # Atomically transfer ownership & preserve any yield that arrived during replacement registration
        with self._lock:
            self.lease_id = new_lease.lease_id
            self.reattach_token = new_lease.reattach_token
            self.epoch = new_lease.epoch
            self.apply_ceilings = new_lease.apply_ceilings
            self._released = False
            self._lost = False
            if new_lease.yield_requested:
                self._yield_requested.set()
            else:
                self._yield_requested.clear()
            self._broker._register_lease(self)
        return True

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
            lid = self.lease_id
            mode = (self._spec.apply or "").strip().lower()
        self._broker._unregister_lease(lid)
        try:
            reply = self._broker._release_id(lid)
            # Re-apply updated process-wide ceilings if remaining leases exist on this PID
            updated = reply.get("apply") if isinstance(reply, dict) else None
            if isinstance(updated, dict) and updated.get("mlx_memory_limit_bytes", 0) > 0:
                if mode == "mlx":
                    apply_mlx_ceilings(
                        wired_limit_bytes=updated.get("mlx_wired_limit_bytes"),
                        memory_limit_bytes=updated.get("mlx_memory_limit_bytes"),
                    )
                elif mode == "mps" and updated.get("mps_memory_fraction", 0) > 0:
                    apply_mps_ceilings(memory_fraction=float(updated["mps_memory_fraction"]))
        except SluiceError:
            pass

    def __enter__(self) -> Lease:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


class Broker:
    """Synchronous client connection to the local Sluice daemon."""

    def __init__(
        self,
        *,
        socket_path: str | Path | None = None,
        client_name: str = "python-client",
        runtime: str = "python",
        caps: tuple[str, ...] = ("trim", "unwire", "yield"),
        timeout: float = 5.0,
        auto_reattach: bool = True,
        on_reattach_failed: Callable[[Lease, Exception], None] | None = None,
    ) -> None:
        self.socket_path = Path(socket_path) if socket_path is not None else default_socket_path()
        self.client_name = client_name
        self.runtime = runtime
        self.caps = tuple(caps)
        self.timeout = float(timeout)
        self.auto_reattach = auto_reattach
        self._on_reattach_failed = on_reattach_failed

        self._pid = os.getpid()
        self._sock: socket.socket | None = None
        self._send_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._req_seq = 0
        self._leases_lock = threading.Lock()
        self._active_leases: dict[str, Lease] = {}
        self._reader_thread: threading.Thread | None = None
        self._closed = False
        self._server_info: dict[str, Any] = {}
        _LIVE_BROKERS.add(self)

    @classmethod
    def connect(cls, socket_path: str | Path | None = None, **kwargs: Any) -> Broker:
        b = cls(socket_path=socket_path, **kwargs)
        b._connect_and_hello()
        return b

    def _reset_after_fork(self) -> None:
        """Reset inherited parent socket and locks safely inside a forked child."""
        self._pid = os.getpid()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self._send_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._leases_lock = threading.Lock()
        self._active_leases = {}
        self._pending = {}
        self._reader_thread = None
        self._closed = True

    def _check_fork(self) -> None:
        if os.getpid() != self._pid:
            self._reset_after_fork()

    def _connect_and_hello(self) -> None:
        self._check_fork()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self.socket_path.is_symlink():
            raise BrokerUnavailable("unauthorized_peer", f"Refusing symlink socket path: {self.socket_path}")
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        try:
            sock.connect(str(self.socket_path))
        except OSError as exc:
            sock.close()
            raise BrokerUnavailable("broker_unavailable", f"Cannot connect to Sluice daemon at {self.socket_path}: {exc}") from exc
        # Verify server socket peer UID matches our own UID when supported by OS
        try:
            peer = default_telemetry().peer_identity(sock)
            if peer.uid != os.getuid():
                sock.close()
                raise BrokerUnavailable(
                    "unauthorized_peer",
                    f"Refusing Sluice daemon owned by uid {peer.uid} (expected {os.getuid()})",
                )
        except BrokerUnavailable:
            raise
        except Exception:
            # Fallback check via socket path stat on platforms without peer cred support
            try:
                st = os.lstat(self.socket_path)
                if st.st_uid != os.getuid():
                    sock.close()
                    raise BrokerUnavailable(
                        "unauthorized_peer",
                        f"Refusing Sluice socket owned by uid {st.st_uid} (expected {os.getuid()})",
                    )
            except OSError:
                pass
        sock.settimeout(0.5)
        self._sock = sock
        self._closed = False
        self._reader_thread = threading.Thread(target=self._reader_loop, name="sluice-client-rx", daemon=True)
        self._reader_thread.start()
        self._server_info = self._rpc(
            {
                "op": "hello",
                "client": self.client_name,
                "runtime": self.runtime,
                "caps": list(self.caps),
            },
            timeout=self.timeout,
        )

    def _reader_loop(self) -> None:
        buf = bytearray()
        sock = self._sock
        if sock is None:
            return
        while not self._closed:
            try:
                chunk = sock.recv(8192)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf.extend(chunk)
            while True:
                nl = buf.find(b"\n")
                if nl == -1:
                    if len(buf) > MAX_FRAME_BYTES:
                        buf.clear()
                    break
                line = bytes(buf[: nl + 1])
                del buf[: nl + 1]
                try:
                    msg = decode_frame(line)
                except FrameError:
                    continue
                if "event" in msg and "id" not in msg:
                    self._on_server_event(msg)
                else:
                    rid = msg.get("id")
                    with self._pending_lock:
                        q = self._pending.get(rid)
                    if q is not None:
                        q.put(msg)

        # Connection closed: wake any waiting RPCs
        with self._pending_lock:
            for q in self._pending.values():
                q.put({"ok": False, "error": {"code": "broker_disconnected", "message": "Broker connection closed"}})
        if not self._closed and self.auto_reattach:
            self._attempt_reattach_loop()

    def _on_server_event(self, event: dict[str, Any]) -> None:
        if event.get("event") == "reclaim":
            lid = str(event.get("lease_id") or "")
            with self._leases_lock:
                lease = self._active_leases.get(lid)
            if lease is not None:
                # Run reclaim callback on a short worker thread so reader loop stays responsive
                threading.Thread(target=lease._handle_reclaim_event, args=(event,), daemon=True).start()

    def _attempt_reattach_loop(self) -> None:
        """Reconnect during daemon restart warming window and reattach live leases."""
        with self._leases_lock:
            # Reattach parent leases strictly before child leases so parent_lease_id resolves!
            leases = sorted(
                self._active_leases.values(),
                key=lambda l: (0 if l._spec.parent_lease_id is None else 1),
            )
        if not leases:
            return
        deadline = time.monotonic() + 8.0
        last_exc: Exception = BrokerUnavailable("reattach_failed", "Failed to reattach after daemon restart")
        while not self._closed and time.monotonic() < deadline:
            time.sleep(0.3)
            try:
                self._connect_and_hello()
                all_ok = True
                for lease in leases:
                    if lease._released:
                        continue
                    try:
                        payload: dict[str, Any] = {
                            "op": "reattach",
                            "lease_id": lease.lease_id,
                            "reattach_token": lease.reattach_token,
                            "unified_bytes": lease._spec.unified_bytes,
                            "gpu_bytes": lease._spec.gpu_bytes,
                            "priority": lease._spec.priority.label,
                            "preemptible": bool(lease._spec.preemptible),
                            "killable": lease._spec.killable,
                            "label": lease._spec.label,
                        }
                        if lease._spec.parent_lease_id is not None:
                            payload["parent_lease_id"] = lease._spec.parent_lease_id
                        if lease._spec.target_pid is not None:
                            payload["target_pid"] = lease._spec.target_pid
                        if lease._spec.pool is not None:
                            payload["pool"] = lease._spec.pool
                        if lease._spec.daemon_id is not None:
                            payload["daemon_id"] = lease._spec.daemon_id
                        if lease._spec.slot_kind is not None:
                            payload["slot_kind"] = lease._spec.slot_kind
                        if lease._spec.slot_group is not None:
                            payload["slot_group"] = lease._spec.slot_group
                            payload["slot_group_concurrency"] = lease._spec.slot_group_concurrency
                        self._rpc(payload, timeout=self.timeout)
                    except SluiceError as exc:
                        all_ok = False
                        lease._lost = True
                        if self._on_reattach_failed is not None:
                            try:
                                self._on_reattach_failed(lease, exc)
                            except Exception:
                                pass
                if all_ok:
                    return
                return
            except SluiceError as exc:
                last_exc = exc
                continue
        # Reattach window exhausted: surface failure clearly on all active leases
        for lease in leases:
            if not lease._released:
                lease._lost = True
                if self._on_reattach_failed is not None:
                    try:
                        self._on_reattach_failed(lease, last_exc)
                    except Exception:
                        pass

    def _rpc(self, payload: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        self._check_fork()
        if self._sock is None:
            self._connect_and_hello()
        assert self._sock is not None

        with self._pending_lock:
            self._req_seq += 1
            req_id = self._req_seq
            q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
            self._pending[req_id] = q

        msg = {"v": 1, "id": req_id, **payload}
        raw = encode_frame(msg)
        try:
            with self._send_lock:
                self._sock.sendall(raw)
            wait_s = self.timeout if timeout is None else timeout
            reply = q.get(timeout=wait_s)
        except queue.Empty as exc:
            raise BrokerUnavailable("timeout", f"Timed out waiting for broker reply to {payload.get('op')}") from exc
        except OSError as exc:
            raise BrokerUnavailable("broker_unavailable", f"Socket error sending {payload.get('op')}: {exc}") from exc
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)

        if not reply.get("ok"):
            err = reply.get("error") or {}
            code = str(err.get("code") or "error")
            message = str(err.get("message") or "request failed")
            retry = err.get("retry_after_ms")
            detail = err.get("detail") if isinstance(err.get("detail"), dict) else {}
            if code in ("exceeds_budget", "insufficient_memory", "memory_pressure", "thermal_pressure", "telemetry_unavailable", "warming", "queue_timeout", "slot_busy"):
                raise AdmissionDenied(code, message, retry_after_ms=retry, detail=detail)
            raise SluiceError(code, message, retry_after_ms=retry, detail=detail)
        return reply

    def _register_lease(self, lease: Lease) -> None:
        with self._leases_lock:
            self._active_leases[lease.lease_id] = lease

    def _unregister_lease(self, lease_id: str) -> None:
        with self._leases_lock:
            self._active_leases.pop(lease_id, None)

    def _release_id(self, lease_id: str) -> dict[str, Any]:
        return self._rpc({"op": "release", "lease_id": lease_id}, timeout=self.timeout)

    def force_release(self, lease_id: str) -> dict[str, Any]:
        return self._rpc({"op": "force_release", "lease_id": lease_id}, timeout=self.timeout)

    def _send_reclaimed(
        self,
        lease_id: str,
        level: str,
        *,
        status: str = "done",
        freed_est_bytes: int = 0,
        new_gpu_limit_bytes: int | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "op": "reclaimed",
            "lease_id": lease_id,
            "level": level,
            "status": status,
            "freed_est_bytes": max(0, int(freed_est_bytes)),
        }
        if new_gpu_limit_bytes is not None:
            payload["new_gpu_limit_bytes"] = max(0, int(new_gpu_limit_bytes))
        try:
            self._rpc(payload, timeout=self.timeout)
        except SluiceError:
            pass

    def acquire(
        self,
        *,
        memory: int | str | None = None,
        gb: int | float | None = None,
        gpu: int | str | None = None,
        gpu_gb: int | float | None = None,
        priority: str | Priority = Priority.STANDARD,
        preemptible: bool | None = None,
        killable: bool = False,
        reclaim_cost: int = 10,
        wait: float = 0.0,
        label: str = "",
        target_pid: int | None = None,
        parent_lease_id: str | None = None,
        pool: str | None = None,
        daemon_id: str | None = None,
        slot_kind: str | None = None,
        slot_group: str | None = None,
        slot_group_concurrency: int = 1,
        apply: str | None = None,
        on_trim: ReclaimHandler | None = None,
        on_unwire: ReclaimHandler | None = None,
        on_shed: ReclaimHandler | None = None,
        on_yield: Callable[[], None] | None = None,
        on_evict: Callable[[], None] | None = None,
    ) -> Lease:
        if memory is not None:
            unified_bytes = parse_bytes(memory)
        elif gb is not None:
            unified_bytes = int(round(float(gb) * GIB))
        else:
            raise ValueError("specify memory=<bytes|'24GiB'> or gb=<GiB>")

        if gpu is not None:
            gpu_bytes = parse_bytes(gpu)
        elif gpu_gb is not None:
            gpu_bytes = int(round(float(gpu_gb) * GIB))
        else:
            gpu_bytes = unified_bytes

        prio = Priority.parse(priority)
        wait_ms = max(0, int(round(float(wait) * 1000)))
        req: dict[str, Any] = {
            "op": "acquire",
            "unified_bytes": require_non_negative_int(unified_bytes, name="unified_bytes"),
            "gpu_bytes": require_non_negative_int(gpu_bytes, name="gpu_bytes"),
            "priority": prio.label,
            "killable": bool(killable),
            "reclaim_cost": int(reclaim_cost),
            "wait_ms": wait_ms,
            "label": label or self.client_name,
        }
        if preemptible is not None:
            req["preemptible"] = bool(preemptible)
        if target_pid is not None:
            req["target_pid"] = int(target_pid)
        if parent_lease_id is not None:
            req["parent_lease_id"] = str(parent_lease_id)
        if pool is not None:
            req["pool"] = str(pool)
        if daemon_id is not None:
            req["daemon_id"] = str(daemon_id)
        if slot_kind is not None:
            req["slot_kind"] = str(slot_kind)
        if slot_group is not None:
            req["slot_group"] = str(slot_group)
            req["slot_group_concurrency"] = max(1, int(slot_group_concurrency))

        reply = self._rpc(req, timeout=max(self.timeout, (wait_ms / 1000.0) + 2.0))
        spec = _LeaseSpec(
            unified_bytes=unified_bytes,
            gpu_bytes=gpu_bytes,
            priority=prio,
            preemptible=preemptible,
            killable=killable,
            reclaim_cost=reclaim_cost,
            label=label or self.client_name,
            target_pid=target_pid,
            parent_lease_id=parent_lease_id,
            apply=apply,
            wait_ms=wait_ms,
            pool=pool,
            daemon_id=daemon_id,
            slot_kind=slot_kind,
            slot_group=slot_group,
            slot_group_concurrency=max(1, int(slot_group_concurrency)),
        )
        lease = Lease(
            self,
            lease_id=str(reply["lease_id"]),
            reattach_token=str(reply["reattach_token"]),
            epoch=int(reply.get("epoch", 1)),
            apply_ceilings=dict(reply.get("apply") or {}),
            spec=spec,
            on_trim=on_trim,
            on_unwire=on_unwire,
            on_shed=on_shed,
            on_yield=on_yield,
            on_evict=on_evict,
        )
        self._register_lease(lease)
        lease._apply_initial_ceilings()
        return lease

    def lease(self, **kwargs: Any) -> Lease:
        """Acquire a lease for use as a `with broker.lease(...) as l:` context manager."""
        return self.acquire(**kwargs)

    def status(self, *, include_leases: bool = False, max_leases: int = 100) -> dict[str, Any]:
        return self._rpc({"op": "status", "include_leases": bool(include_leases), "max_leases": int(max_leases)}, timeout=self.timeout)

    def close(self) -> None:
        # Release all active leases BEFORE stopping the reader loop (avoids RPC timeout stalls!)
        with self._leases_lock:
            # Reattach parent leases strictly before child leases so parent_lease_id resolves!
            leases = sorted(
                self._active_leases.values(),
                key=lambda l: (0 if l._spec.parent_lease_id is None else 1),
            )
        for lease in leases:
            lease.release()
        self._closed = True
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def __enter__(self) -> Broker:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class AsyncLease:
    """Async context-manager wrapper over Lease."""

    def __init__(self, inner: Lease) -> None:
        self._inner = inner

    @property
    def lease_id(self) -> str:
        return self._inner.lease_id

    @property
    def apply_ceilings(self) -> dict[str, Any]:
        return self._inner.apply_ceilings

    @property
    def yield_requested(self) -> bool:
        return self._inner.yield_requested

    async def checkpoint(self, **kwargs: Any) -> bool:
        return await asyncio.to_thread(self._inner.checkpoint, **kwargs)

    async def release(self) -> None:
        await asyncio.to_thread(self._inner.release)

    async def __aenter__(self) -> AsyncLease:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.release()


class AsyncBroker:
    """Async wrapper over Broker suitable for FastAPI / asyncio pipelines."""

    def __init__(self, inner: Broker) -> None:
        self._inner = inner

    @classmethod
    async def connect(cls, socket_path: str | Path | None = None, **kwargs: Any) -> AsyncBroker:
        b = await asyncio.to_thread(Broker.connect, socket_path, **kwargs)
        return cls(b)

    async def lease(self, **kwargs: Any) -> AsyncLease:
        task = asyncio.create_task(asyncio.to_thread(self._inner.acquire, **kwargs))
        try:
            inner = await task
            return AsyncLease(inner)
        except asyncio.CancelledError:
            # If the underlying acquire completes after cancellation, immediately release it (no orphan leases!)
            def _cleanup(fut: asyncio.Future[Lease]) -> None:
                if not fut.cancelled() and fut.exception() is None:
                    try:
                        fut.result().release()
                    except Exception:
                        pass

            task.add_done_callback(_cleanup)
            raise

    async def status(self, *, include_leases: bool = False, max_leases: int = 100) -> dict[str, Any]:
        return await asyncio.to_thread(self._inner.status, include_leases=include_leases, max_leases=max_leases)

    async def close(self) -> None:
        await asyncio.to_thread(self._inner.close)
