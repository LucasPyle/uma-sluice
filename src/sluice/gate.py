"""Stdlib-only OpenAI & Anthropic reverse-proxy admission gate (`sluice gate`, v0.2 hardened).

Hardening guarantees:
- True incremental SSE streaming via `HTTPResponse.read1(65536)` (zero 4 KiB token buffering).
- Active downstream disconnect propagation during upstream prefill and stalled/streaming SSE
  responses (`kqueue` `KQ_EV_EOF` on macOS/BSD, `poll` `POLLRDHUP | POLLHUP` on Linux, and
  bounded 50 ms degraded polling fallback if event registration fails), with strict
  `resp.close()`-before-`conn.close()` teardown so upstream inference servers receive TCP FIN
  and broker leases release immediately.
- Prompt mid-stream cancellation is guaranteed on dedicated-connection streams and best-effort
  via OS hangup flags (`KQ_EV_EOF` / `POLLRDHUP` / `POLLHUP`) when unread HTTP/1.1 pipelined
  bytes are queued. By default (`cancel_on_client_eof=True`), receive-side TCP `FIN` from the
  downstream client is treated as request cancellation; set `cancel_on_client_eof=False` when
  serving clients that legitimately half-close (`shutdown(SHUT_WR)`) before reading responses.
- Enforces strict fixed `Content-Length` framing verification: premature upstream EOF with
  bytes still outstanding increments `errors` and forces `close_connection = True` so
  downstream HTTP/1.1 keep-alive clients never hang awaiting missing bytes.
- Supports both per-read upstream inactivity timeouts (`upstream_timeout_s`) and optional
  single end-to-end ingress request deadlines (`request_deadline_s`) spanning body read,
  broker admission wait, upstream prefill/streaming, and downstream writes.
- Rejects `Transfer-Encoding` on incoming requests (`HTTP 501` + `Connection: close`) and closes
  connections on early error responses to prevent request smuggling.
- Enforces DNS-rebinding protection (validates loopback `Host` header when bound to loopback).
- Tracks committed headers so mid-stream upstream errors never inject a second HTTP response.
- In non-`shared` privacy modes: normalizes & percent-decodes paths, rejects non-gated paths
  with `HTTP 403`, strips `X-Sluice-Principal`, and authenticates principals strictly via
  `principal_tokens` or HMAC of `Authorization: Bearer <token>` (never trusts client headers!).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import hashlib
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import posixpath
import secrets
import select
import selectors
import socket
import ssl
import threading
import time
from typing import Any
from urllib.parse import unquote, urlparse

from .calibrate import CalibratedKVProfile
from .client import Broker
from .kv import estimate_kv_from_file
from .privacy import PrivacyMode, prepare_isolated_request
from .types import AdmissionDenied, BrokerUnavailable, Priority, SluiceError
from .units import GIB, MIB

ISOLATED_GATED_PATHS = frozenset({
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/messages",
    "/v1/embeddings",
})

GATED_PATHS = ISOLATED_GATED_PATHS | frozenset({
    "/api/chat",
    "/api/generate",
    "/api/embed",
    "/api/embeddings",
    "/completion",
    "/infill",
    "/v1/rerank",
})

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_HOP_BY_HOP_HEADERS = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
    "x-sluice-principal",
})


@dataclass
class GateConfig:
    upstream_url: str
    listen_host: str = "127.0.0.1"
    listen_port: int = 8081
    socket_path: str | Path | None = None
    request_memory_bytes: int = 4 * GIB
    request_gpu_bytes: int | None = None
    priority: Priority = Priority.INTERACTIVE
    wait_s: float = 10.0
    max_body_bytes: int = 8 * MIB
    # Per-read upstream inactivity timeout (maximum silent gap between upstream socket reads)
    upstream_timeout_s: float = 300.0
    # Optional single end-to-end ingress request deadline across body read, broker admission wait, upstream, and downstream writes
    request_deadline_s: float | None = None
    client_timeout_s: float = 60.0
    # Treat downstream receive-side TCP FIN/EOF as immediate cancellation (set False for SHUT_WR half-close clients)
    cancel_on_client_eof: bool = True
    model_config_path: str | Path | None = None
    kv_dtype: str = "bf16"
    calibrated_profile: CalibratedKVProfile | None = None
    privacy_mode: PrivacyMode = PrivacyMode.SHARED
    backend_kind: str = "mlx_lm"
    template_verified: bool = False
    server_key: bytes | None = None
    # Operator-configured bearer token -> principal name map (or derive via HMAC of Bearer token)
    principal_tokens: dict[str, str] = field(default_factory=dict)
    allow_non_loopback: bool = False
    max_concurrent_requests: int = 128


def _normalize_path(raw_target: str) -> str | None:
    """Reject absolute-form URIs, percent-decode, and normalize path segments."""
    if not raw_target or not raw_target.startswith("/"):
        return None
    path_part = raw_target.split("?", 1)[0]
    decoded = unquote(path_part)
    if "\x00" in decoded or "\\" in decoded:
        return None
    norm = posixpath.normpath(decoded)
    return norm


def _is_loopback_host_header(host_header: str | None) -> bool:
    if not host_header:
        return False
    h = host_header.strip().lower()
    if h.startswith("["):
        # IPv6 literal like [::1]:8081
        end = h.find("]")
        if end < 0:
            return False
        host_only = h[1:end]
    else:
        host_only = h.split(":", 1)[0]
    return host_only in _LOOPBACK_HOSTS


def _safe_pos_int(value: Any, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError("integer field cannot be boolean")
    if isinstance(value, int) and value >= 0:
        return value
    raise ValueError(f"expected non-negative integer, got {value!r}")


def _estimate_request_bytes(cfg: GateConfig, path: str, payload: dict[str, Any]) -> tuple[int, int]:
    """Heuristic request memory sizing from calibrated profile, config.json, or base envelope."""
    base_uni = cfg.request_memory_bytes
    base_gpu = cfg.request_gpu_bytes if cfg.request_gpu_bytes is not None else base_uni

    if path in ("/v1/embeddings", "/api/embed", "/api/embeddings", "/v1/rerank"):
        return base_uni, base_gpu

    raw_len = len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    prompt_toks = max(64, raw_len // 3)
    max_new = _safe_pos_int(payload.get("max_tokens", payload.get("max_completion_tokens")), 1024)
    total_toks = prompt_toks + max_new
    n_seq = max(1, _safe_pos_int(payload.get("n"), 1))

    if cfg.calibrated_profile is not None:
        kv_b = cfg.calibrated_profile.predict_bytes(total_toks, sequences=n_seq)
        return max(base_uni, kv_b), max(base_gpu, kv_b)

    if cfg.model_config_path is not None:
        est = estimate_kv_from_file(cfg.model_config_path, tokens=total_toks, sequences=n_seq, kv_dtype=cfg.kv_dtype)
        return max(base_uni, est.total_bytes), max(base_gpu, est.total_bytes)

    return base_uni, base_gpu


def _parse_upstream_content_length(resp: http.client.HTTPResponse) -> int | None:
    """Parse and normalize upstream `Content-Length` headers per RFC 9110 Section 8.6.

    - Returns `None` if no `Content-Length` header was sent.
    - Accepts duplicate headers or comma-separated lists ONLY when every element is a valid
      non-negative ASCII integer and all elements are identical (e.g. `8, 8` -> `8`).
    - Raises `http.client.HTTPException` on malformed or conflicting values (e.g. `8, 12`).
    """
    raw_headers = [v for k, v in resp.getheaders() if k.lower() == "content-length"]
    if not raw_headers:
        return None
    parsed_values: set[int] = set()
    for raw_val in raw_headers:
        parts = raw_val.split(",")
        for part in parts:
            tok = part.strip()
            if not tok or not tok.isascii() or not tok.isdigit():
                raise http.client.HTTPException(f"malformed upstream Content-Length: {raw_headers!r}")
            parsed_values.add(int(tok))
    if len(parsed_values) != 1:
        raise http.client.HTTPException(f"conflicting upstream Content-Length values: {raw_headers!r}")
    return next(iter(parsed_values))


def _format_error_body(path: str, code: str, message: str) -> bytes:
    """SDK-compatible local error body (OpenAI or Anthropic shape)."""
    server_codes = ("insufficient_unified_memory", "broker_unavailable", "upstream_unavailable", "request_deadline_exceeded")
    if path == "/v1/messages":
        if code in ("insufficient_unified_memory", "broker_unavailable"):
            ant_type = "overloaded_error"
        elif code in server_codes:
            ant_type = "api_error"
        else:
            ant_type = "invalid_request_error"
        body = {
            "type": "error",
            "error": {
                "type": ant_type,
                "message": message,
            },
        }
    else:
        body = {
            "error": {
                "type": "server_error" if code in server_codes else "invalid_request_error",
                "code": code,
                "message": message,
            },
        }
    return json.dumps(body).encode("utf-8")


_DEGRADED_POLL_INTERVAL_S = 0.05
_POLLRDHUP = getattr(select, "POLLRDHUP", 0)


class _ClientDisconnectedError(ConnectionResetError):
    """Raised when the downstream HTTP client closes its connection while waiting on upstream."""


def _socket_has_os_hangup(sock: socket.socket) -> bool:
    """Check kernel hangup flags (`KQ_EV_EOF` on BSD/macOS, `POLLRDHUP`/`POLLHUP` on Linux)
    so peer closure is detected even when unread HTTP/1.1 pipelined bytes remain in the buffer.
    """
    try:
        fd = sock.fileno()
    except OSError:
        return True
    if fd < 0:
        return True
    if hasattr(select, "kqueue"):
        kq = select.kqueue()
        try:
            kev = select.kevent(fd, select.KQ_FILTER_READ, select.KQ_EV_ADD | select.KQ_EV_ONESHOT)
            evs = kq.control([kev], 1, 0.0)
            return any(bool(e.flags & (select.KQ_EV_EOF | select.KQ_EV_ERROR)) for e in evs)
        except OSError:
            return True
        finally:
            kq.close()
    if hasattr(select, "poll"):
        poller = select.poll()
        try:
            poller.register(fd, select.POLLIN | _POLLRDHUP)
            evs = poller.poll(0)
            hangup_bits = select.POLLHUP | select.POLLERR | select.POLLNVAL | _POLLRDHUP
            return any(bool(mask & hangup_bits) for _, mask in evs)
        except OSError:
            return True
    return False


def _probe_client_state(client_sock: socket.socket) -> str:
    """Non-destructively probe downstream client TCP state via non-blocking MSG_PEEK + OS hangup flags.

    Returns:
      - "disconnected" if the peer sent TCP FIN (EOF) or the socket was reset/closed
      - "has_data" if unread pipelined bytes are queued and no OS hangup is present (left intact)
      - "idle" if the connection remains open with no unread bytes
    """
    try:
        if client_sock.fileno() < 0:
            return "disconnected"
    except OSError:
        return "disconnected"
    prev_timeout = client_sock.gettimeout()
    try:
        client_sock.setblocking(False)
        try:
            peeked = socket.socket.recv(client_sock, 1, socket.MSG_PEEK)
            if peeked == b"":
                return "disconnected"
            return "disconnected" if _socket_has_os_hangup(client_sock) else "has_data"
        except (BlockingIOError, InterruptedError):
            return "idle"
        except OSError:
            return "disconnected"
    except OSError:
        return "disconnected"
    finally:
        try:
            if client_sock.fileno() >= 0:
                client_sock.settimeout(prev_timeout)
        except OSError:
            pass


class _StreamWaiter:
    """Platform-optimal multiplexer watching upstream I/O readiness and downstream hangup/EOF."""

    def __init__(
        self,
        *,
        upstream_sock: socket.socket,
        client_sock: socket.socket,
        watch_client: bool,
        selector_factory: Callable[[], selectors.BaseSelector] | None = None,
    ) -> None:
        self._upstream_sock = upstream_sock
        self._client_sock = client_sock
        self._watch_client = watch_client
        self.degraded_polling = False

        self._kq: Any = None
        self._poller: Any = None
        self._sel: selectors.BaseSelector | None = None
        self._up_fd = upstream_sock.fileno()
        self._cli_fd: int | None = None
        self._want_write = False

        if selector_factory is None and hasattr(select, "kqueue"):
            kq = select.kqueue()
            try:
                kq.control([select.kevent(self._up_fd, select.KQ_FILTER_READ, select.KQ_EV_ADD)], 0, 0)
                if watch_client:
                    try:
                        cfd = client_sock.fileno()
                        if cfd < 0:
                            raise ValueError("closed client socket")
                        kq.control(
                            [select.kevent(cfd, select.KQ_FILTER_READ, select.KQ_EV_ADD | select.KQ_EV_CLEAR)],
                            0,
                            0,
                        )
                        self._cli_fd = cfd
                    except (ValueError, OSError):
                        self.degraded_polling = True
            except Exception:
                kq.close()
                raise
            self._kq = kq
        elif selector_factory is None and hasattr(select, "poll"):
            poller = select.poll()
            poller.register(self._up_fd, select.POLLIN)
            if watch_client:
                try:
                    cfd = client_sock.fileno()
                    if cfd < 0:
                        raise ValueError("closed client socket")
                    poller.register(cfd, select.POLLIN | _POLLRDHUP)
                    self._cli_fd = cfd
                except (ValueError, OSError):
                    self.degraded_polling = True
            self._poller = poller
        else:
            sel = (selector_factory or selectors.DefaultSelector)()
            try:
                sel.register(upstream_sock, selectors.EVENT_READ, data="upstream")
                if watch_client:
                    try:
                        if client_sock.fileno() < 0:
                            raise ValueError("closed client socket")
                        sel.register(client_sock, selectors.EVENT_READ, data="client")
                        self._cli_fd = client_sock.fileno()
                    except (ValueError, OSError):
                        self.degraded_polling = True
            except Exception:
                sel.close()
                raise
            self._sel = sel

    def set_upstream_want_write(self, want_write: bool) -> None:
        if want_write == self._want_write:
            return
        if self._kq is not None:
            old_f = select.KQ_FILTER_WRITE if self._want_write else select.KQ_FILTER_READ
            new_f = select.KQ_FILTER_WRITE if want_write else select.KQ_FILTER_READ
            self._kq.control(
                [
                    select.kevent(self._up_fd, old_f, select.KQ_EV_DELETE),
                    select.kevent(self._up_fd, new_f, select.KQ_EV_ADD),
                ],
                0,
                0,
            )
        elif self._poller is not None:
            self._poller.modify(self._up_fd, select.POLLOUT if want_write else select.POLLIN)
        elif self._sel is not None:
            self._sel.modify(
                self._upstream_sock,
                selectors.EVENT_WRITE if want_write else selectors.EVENT_READ,
                data="upstream",
            )
        self._want_write = want_write

    def wait(self, timeout: float | None) -> bool:
        """Wait for upstream readiness or downstream disconnect. Returns True if client disconnected."""
        if self._kq is not None:
            t = None if timeout is None else max(0.0, timeout)
            try:
                kev_list = self._kq.control(None, 2, t)
            except InterruptedError:
                return False
            for kev in kev_list:
                if self._cli_fd is not None and kev.ident == self._cli_fd:
                    if kev.flags & (select.KQ_EV_EOF | select.KQ_EV_ERROR):
                        return True
                    if kev.data == 0 and _probe_client_state(self._client_sock) == "disconnected":
                        return True
            return False

        if self._poller is not None:
            ms = None if timeout is None else max(0, int(math.ceil(timeout * 1000.0)))
            try:
                evs = self._poller.poll(ms)
            except InterruptedError:
                return False
            hangup_bits = select.POLLHUP | select.POLLERR | select.POLLNVAL | _POLLRDHUP
            for fd, mask in evs:
                if self._cli_fd is not None and fd == self._cli_fd:
                    if mask & hangup_bits:
                        return True
                    if mask & select.POLLIN:
                        st = _probe_client_state(self._client_sock)
                        if st == "disconnected":
                            return True
                        if st == "has_data":
                            if _POLLRDHUP != 0:
                                self._poller.modify(self._cli_fd, _POLLRDHUP)
                            else:
                                try:
                                    self._poller.unregister(self._cli_fd)
                                except KeyError:
                                    pass
                                self._cli_fd = None
                                self.degraded_polling = True
            return False

        assert self._sel is not None
        t = None if timeout is None else max(0.0, timeout)
        try:
            events = self._sel.select(timeout=t)
        except InterruptedError:
            return False
        for key, _ in events:
            if key.data == "client":
                st = _probe_client_state(self._client_sock)
                if st == "disconnected":
                    return True
                if st == "has_data":
                    try:
                        self._sel.unregister(self._client_sock)
                    except (KeyError, ValueError, OSError):
                        pass
                    self._cli_fd = None
                    self.degraded_polling = True
        return False

    def close(self) -> None:
        if self._kq is not None:
            self._kq.close()
            self._kq = None
        if self._poller is not None:
            self._poller = None
        if self._sel is not None:
            self._sel.close()
            self._sel = None


class _CancellableRawReader(io.RawIOBase):
    """Raw upstream socket reader that aborts immediately when the downstream client disconnects."""

    def __init__(
        self,
        *,
        raw_io: io.RawIOBase,
        upstream_sock: socket.socket,
        client_sock: socket.socket,
        timeout_s: float | None,
        abs_deadline: float | None = None,
        cancel_on_client_eof: bool = True,
        selector_factory: Callable[[], selectors.BaseSelector] | None = None,
        on_degraded: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self._raw = raw_io
        self._upstream_sock = upstream_sock
        self._client_sock = client_sock
        self._timeout_s = timeout_s
        self._abs_deadline = abs_deadline
        self._cancel_on_client_eof = cancel_on_client_eof
        self._on_degraded = on_degraded
        self._degraded_notified = False
        self._waiter = _StreamWaiter(
            upstream_sock=upstream_sock,
            client_sock=client_sock,
            watch_client=cancel_on_client_eof,
            selector_factory=selector_factory,
        )
        if self._waiter.degraded_polling:
            self._notify_degraded()

    def _notify_degraded(self) -> None:
        if not self._degraded_notified:
            self._degraded_notified = True
            if self._on_degraded is not None:
                self._on_degraded()

    @property
    def degraded_polling(self) -> bool:
        return self._waiter.degraded_polling

    def readable(self) -> bool:
        return True

    def fileno(self) -> int:
        return self._raw.fileno()

    def _effective_deadline(self, read_start: float) -> tuple[float | None, bool]:
        """Return `(deadline_monotonic, is_request_deadline)` combining inactivity and total deadlines."""
        inact = (
            read_start + self._timeout_s
            if self._timeout_s is not None and self._timeout_s > 0
            else None
        )
        if inact is not None and self._abs_deadline is not None:
            if self._abs_deadline <= inact:
                return self._abs_deadline, True
            return inact, False
        if self._abs_deadline is not None:
            return self._abs_deadline, True
        return inact, False

    def readinto(self, b: Any) -> int:
        self._checkClosed()
        now = time.monotonic()
        if self._abs_deadline is not None and now >= self._abs_deadline:
            raise TimeoutError("upstream request deadline exceeded")
        deadline, is_req_deadline = self._effective_deadline(now)

        prev_up_timeout = self._upstream_sock.gettimeout()
        self._upstream_sock.setblocking(False)
        try:
            while True:
                if self._cancel_on_client_eof:
                    if _probe_client_state(self._client_sock) == "disconnected":
                        raise _ClientDisconnectedError("downstream client closed connection")

                want_write = False
                try:
                    return self._upstream_sock.recv_into(b)
                except ssl.SSLWantWriteError:
                    want_write = True
                except (ssl.SSLWantReadError, BlockingIOError):
                    want_write = False
                except InterruptedError:
                    continue

                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            "upstream request deadline exceeded" if is_req_deadline else "upstream read timed out"
                        )
                else:
                    remaining = None

                wait_s = remaining
                if self._cancel_on_client_eof and self._waiter.degraded_polling:
                    self._notify_degraded()
                    wait_s = (
                        _DEGRADED_POLL_INTERVAL_S
                        if remaining is None
                        else min(_DEGRADED_POLL_INTERVAL_S, remaining)
                    )

                self._waiter.set_upstream_want_write(want_write)
                client_eof = self._waiter.wait(timeout=wait_s)
                if self._waiter.degraded_polling:
                    self._notify_degraded()
                if client_eof and self._cancel_on_client_eof:
                    raise _ClientDisconnectedError("downstream client closed connection")

                if deadline is not None and time.monotonic() >= deadline:
                    # One final non-blocking upstream attempt before raising timeout
                    try:
                        return self._upstream_sock.recv_into(b)
                    except (ssl.SSLWantReadError, ssl.SSLWantWriteError, BlockingIOError, InterruptedError):
                        raise TimeoutError(
                            "upstream request deadline exceeded" if is_req_deadline else "upstream read timed out"
                        ) from None
        finally:
            try:
                if self._upstream_sock.fileno() >= 0:
                    self._upstream_sock.settimeout(prev_up_timeout)
            except OSError:
                pass

    def close(self) -> None:
        if self.closed:
            return
        try:
            self._waiter.close()
        finally:
            try:
                self._raw.close()
            finally:
                super().close()


class _CancellableHTTPResponse(http.client.HTTPResponse):
    """HTTPResponse backed by `_CancellableRawReader` for immediate downstream EOF propagation."""

    def __init__(
        self,
        sock: socket.socket,
        debuglevel: int = 0,
        method: str | None = None,
        url: str | None = None,
        *,
        client_sock: socket.socket,
        timeout_s: float | None,
        abs_deadline: float | None = None,
        cancel_on_client_eof: bool = True,
        on_degraded: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(sock, debuglevel=debuglevel, method=method, url=url)
        orig_fp = self.fp
        raw_io = sock.makefile("rb", buffering=0)
        try:
            cancellable_raw = _CancellableRawReader(
                raw_io=raw_io,
                upstream_sock=sock,
                client_sock=client_sock,
                timeout_s=timeout_s,
                abs_deadline=abs_deadline,
                cancel_on_client_eof=cancel_on_client_eof,
                on_degraded=on_degraded,
            )
            self.fp = io.BufferedReader(cancellable_raw, io.DEFAULT_BUFFER_SIZE)
        except Exception:
            raw_io.close()
            raise
        else:
            if orig_fp is not None:
                orig_fp.close()


class SluiceGateServer:
    """Threaded HTTP reverse-proxy gate enforcing Sluice leases and RFC 9110 503 retries."""

    def __init__(self, config: GateConfig) -> None:
        parsed = urlparse(config.upstream_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"invalid upstream_url: {config.upstream_url!r}")
        if config.listen_host not in _LOOPBACK_HOSTS and not config.allow_non_loopback:
            raise ValueError(
                f"refusing to bind gate to non-loopback address {config.listen_host!r} without allow_non_loopback=True"
            )
        if config.request_gpu_bytes is not None and config.request_gpu_bytes > config.request_memory_bytes:
            raise ValueError("request_gpu_bytes cannot exceed request_memory_bytes")
        if config.request_deadline_s is not None and (
            not math.isfinite(config.request_deadline_s) or config.request_deadline_s <= 0
        ):
            raise ValueError("request_deadline_s must be a positive finite number or None")
        # Validate model_config_path eagerly at startup instead of silently falling back later
        if config.model_config_path is not None:
            estimate_kv_from_file(config.model_config_path, tokens=1024, kv_dtype=config.kv_dtype)

        self.config = config
        self._upstream_scheme = parsed.scheme
        self._upstream_host = parsed.hostname
        self._upstream_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._server_key = config.server_key or secrets.token_bytes(32)
        self._req_sem = threading.BoundedSemaphore(max(1, int(config.max_concurrent_requests)))
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._stats_lock = threading.Lock()
        self.stats: dict[str, int] = {
            "requests": 0,
            "admitted": 0,
            "denied_503": 0,
            "rejected_403": 0,
            "client_aborts": 0,
            "degraded_poll_fallbacks": 0,
            "errors": 0,
        }

    def _inc(self, key: str) -> None:
        with self._stats_lock:
            self.stats[key] = self.stats.get(key, 0) + 1

    def _authenticate_principal(self, auth_header: str | None) -> str | None:
        """Derive authenticated principal strictly from Authorization Bearer token (never X-Sluice-Principal)."""
        if not auth_header:
            return None
        parts = auth_header.strip().split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
            return None
        token = parts[1].strip()
        if self.config.principal_tokens:
            for expected_tok, principal_name in self.config.principal_tokens.items():
                if secrets.compare_digest(token, expected_tok):
                    return principal_name
            return None
        # Derive opaque principal ID from HMAC of caller's Bearer token
        return "tok_" + hmac.new(self._server_key, token.encode("utf-8"), hashlib.sha256).hexdigest()[:24]

    def _make_handler_cls(self) -> type[BaseHTTPRequestHandler]:
        gate = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = gate.config.client_timeout_s

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def _send_json(
                self,
                status: int,
                body: bytes,
                extra_headers: dict[str, str] | None = None,
                *,
                close: bool = False,
            ) -> None:
                if close:
                    self.close_connection = True
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                if close:
                    self.send_header("Connection", "close")
                for k, v in (extra_headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def _check_host(self) -> bool:
                if gate.config.listen_host in _LOOPBACK_HOSTS:
                    if not _is_loopback_host_header(self.headers.get("Host")):
                        self._send_json(403, _format_error_body(self.path, "invalid_host", "Non-loopback Host header rejected (DNS rebinding protection)"), close=True)
                        return False
                return True

            def _open_upstream(self, abs_deadline: float | None) -> http.client.HTTPConnection:
                client_sock = self.connection
                inact_timeout_s = gate.config.upstream_timeout_s
                cancel_eof = gate.config.cancel_on_client_eof
                connect_timeout_s = inact_timeout_s
                if abs_deadline is not None:
                    rem = abs_deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError("upstream request deadline exceeded")
                    bounded_rem = max(0.005, rem)
                    connect_timeout_s = min(inact_timeout_s, bounded_rem) if inact_timeout_s > 0 else bounded_rem

                def _mark_degraded() -> None:
                    gate._inc("degraded_poll_fallbacks")

                class _BoundResponse(_CancellableHTTPResponse):
                    def __init__(
                        self,
                        sock: socket.socket,
                        debuglevel: int = 0,
                        method: str | None = None,
                        url: str | None = None,
                    ) -> None:
                        super().__init__(
                            sock,
                            debuglevel=debuglevel,
                            method=method,
                            url=url,
                            client_sock=client_sock,
                            timeout_s=inact_timeout_s,
                            abs_deadline=abs_deadline,
                            cancel_on_client_eof=cancel_eof,
                            on_degraded=_mark_degraded,
                        )

                if gate._upstream_scheme == "https":
                    conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                        gate._upstream_host,
                        gate._upstream_port,
                        timeout=connect_timeout_s,
                    )
                else:
                    conn = http.client.HTTPConnection(
                        gate._upstream_host,
                        gate._upstream_port,
                        timeout=connect_timeout_s,
                    )
                conn.response_class = _BoundResponse
                return conn

            def _apply_downstream_write_deadline(
                self,
                abs_deadline: float | None,
                orig_timeout: float | None,
            ) -> None:
                if abs_deadline is None:
                    return
                rem = abs_deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("request deadline exceeded during downstream write")
                eff_timeout = rem if orig_timeout is None else min(orig_timeout, rem)
                self.connection.settimeout(max(0.005, eff_timeout))

            def _write_downstream(
                self,
                data: bytes,
                abs_deadline: float | None = None,
                orig_timeout: float | None = None,
            ) -> None:
                self._apply_downstream_write_deadline(abs_deadline, orig_timeout)
                try:
                    self.wfile.write(data)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError) as exc:
                    raise _ClientDisconnectedError("downstream client disconnected during write") from exc

            def _proxy_pass_through(
                self,
                method: str,
                target_path: str,
                raw_body: bytes | None,
                extra_headers: dict[str, str] | None = None,
                *,
                abs_deadline: float | None = None,
            ) -> None:
                if gate.config.cancel_on_client_eof and _probe_client_state(self.connection) == "disconnected":
                    gate._inc("client_aborts")
                    self.close_connection = True
                    return

                if abs_deadline is None and gate.config.request_deadline_s is not None:
                    abs_deadline = time.monotonic() + gate.config.request_deadline_s
                if abs_deadline is not None and time.monotonic() >= abs_deadline:
                    gate._inc("errors")
                    self._send_json(
                        504,
                        _format_error_body(target_path, "request_deadline_exceeded", "Request deadline exceeded before upstream dispatch"),
                        close=True,
                    )
                    return

                fwd_headers: dict[str, str] = {}
                for k, v in self.headers.items():
                    if k.lower() not in _HOP_BY_HOP_HEADERS:
                        fwd_headers[k] = v
                if extra_headers:
                    fwd_headers.update(extra_headers)
                if raw_body is not None:
                    fwd_headers["Content-Length"] = str(len(raw_body))

                orig_client_timeout = self.connection.gettimeout()
                conn: http.client.HTTPConnection | None = None
                resp: http.client.HTTPResponse | None = None
                headers_sent = False
                try:
                    conn = self._open_upstream(abs_deadline)
                    conn.request(method, target_path, body=raw_body, headers=fwd_headers)
                    resp = conn.getresponse()

                    is_chunked = False
                    no_body = resp.status in (204, 304) or method.upper() == "HEAD"
                    parsed_cl: int | None = None
                    if not resp.chunked:
                        parsed_cl = _parse_upstream_content_length(resp)
                    expected_len: int | None = None if no_body else parsed_cl

                    self._apply_downstream_write_deadline(abs_deadline, orig_client_timeout)
                    headers_sent = True
                    self.send_response(resp.status, resp.reason)
                    for k, v in resp.getheaders():
                        kl = k.lower()
                        if kl in _HOP_BY_HOP_HEADERS or kl in ("date", "server"):
                            continue
                        self.send_header(k, v)
                    if no_body:
                        self.send_header("Content-Length", "0")
                    elif expected_len is not None:
                        self.send_header("Content-Length", str(expected_len))
                    else:
                        self.send_header("Transfer-Encoding", "chunked")
                        is_chunked = True
                    try:
                        self.end_headers()
                    except (BrokenPipeError, ConnectionResetError) as exc:
                        raise _ClientDisconnectedError("downstream client disconnected during headers") from exc

                    if not no_body:
                        bytes_forwarded = 0
                        while True:
                            if expected_len is not None:
                                remaining_bytes = expected_len - bytes_forwarded
                                if remaining_bytes <= 0:
                                    break
                                read_size = min(65536, remaining_bytes)
                            else:
                                read_size = 65536
                            # read1() forwards each SSE chunk IMMEDIATELY without waiting to fill 4 KiB!
                            chunk = resp.read1(read_size) if hasattr(resp, "read1") else resp.read(min(4096, read_size))
                            if not chunk:
                                break
                            bytes_forwarded += len(chunk)
                            if is_chunked:
                                self._write_downstream(
                                    f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n",
                                    abs_deadline=abs_deadline,
                                    orig_timeout=orig_client_timeout,
                                )
                            else:
                                self._write_downstream(
                                    chunk,
                                    abs_deadline=abs_deadline,
                                    orig_timeout=orig_client_timeout,
                                )
                        if expected_len is not None and bytes_forwarded < expected_len:
                            raise http.client.IncompleteRead(b"", expected_len - bytes_forwarded)
                        if not resp.chunked and getattr(resp, "length", None) not in (None, 0):
                            raise http.client.IncompleteRead(b"", int(resp.length))
                        if is_chunked:
                            self._write_downstream(
                                b"0\r\n\r\n",
                                abs_deadline=abs_deadline,
                                orig_timeout=orig_client_timeout,
                            )
                except _ClientDisconnectedError:
                    gate._inc("client_aborts")
                    self.close_connection = True
                except (OSError, http.client.HTTPException) as exc:
                    gate._inc("errors")
                    self.close_connection = True
                    if not headers_sent:
                        try:
                            if self.connection.fileno() >= 0:
                                self.connection.settimeout(orig_client_timeout)
                            if isinstance(exc, TimeoutError) and abs_deadline is not None and time.monotonic() >= abs_deadline:
                                self._send_json(
                                    504,
                                    _format_error_body(target_path, "request_deadline_exceeded", f"Request deadline exceeded: {exc}"),
                                    close=True,
                                )
                            else:
                                self._send_json(
                                    502,
                                    _format_error_body(target_path, "upstream_unavailable", f"Upstream error: {exc}"),
                                    close=True,
                                )
                        except OSError:
                            pass
                finally:
                    try:
                        if self.connection.fileno() >= 0:
                            self.connection.settimeout(orig_client_timeout)
                    except OSError:
                        pass
                    try:
                        if resp is not None:
                            resp.close()
                    finally:
                        if conn is not None:
                            conn.close()

            def do_GET(self) -> None:
                ingress_deadline = (
                    time.monotonic() + gate.config.request_deadline_s
                    if gate.config.request_deadline_s is not None
                    else None
                )
                if not self._check_host():
                    return
                norm = _normalize_path(self.path)
                if norm is None:
                    self._send_json(400, _format_error_body("/", "invalid_request", "invalid request path"), close=True)
                    return
                if norm == "/sluice/health":
                    with gate._stats_lock:
                        snap = dict(gate.stats)
                    self._send_json(200, json.dumps({"ok": True, "stats": snap}).encode("utf-8"))
                    return
                if gate.config.privacy_mode != PrivacyMode.SHARED:
                    gate._inc("rejected_403")
                    self._send_json(403, _format_error_body(norm, "privacy_policy_rejected", "Non-gated GET endpoints are blocked in isolated privacy modes"), close=True)
                    return
                self._proxy_pass_through("GET", self.path, None, abs_deadline=ingress_deadline)

            def do_POST(self) -> None:
                ingress_deadline = (
                    time.monotonic() + gate.config.request_deadline_s
                    if gate.config.request_deadline_s is not None
                    else None
                )
                gate._inc("requests")
                if not gate._req_sem.acquire(blocking=False):
                    gate._inc("denied_503")
                    self._send_json(
                        503,
                        _format_error_body(self.path, "gate_concurrency_limit", "Gate max concurrent requests reached"),
                        {"Retry-After": "1", "retry-after-ms": "1000"},
                        close=True,
                    )
                    return
                try:
                    self._handle_post(ingress_deadline)
                finally:
                    gate._req_sem.release()

            def _handle_post(self, ingress_deadline: float | None = None) -> None:
                if not self._check_host():
                    return
                norm = _normalize_path(self.path)
                if norm is None:
                    self._send_json(400, _format_error_body("/", "invalid_request", "invalid request path"), close=True)
                    return

                # Reject Transfer-Encoding on incoming requests to prevent request smuggling
                if self.headers.get("Transfer-Encoding") is not None:
                    self._send_json(501, _format_error_body(norm, "unsupported_transfer_encoding", "Transfer-Encoding on request bodies is not supported; send Content-Length"), close=True)
                    return

                raw_len_hdr = self.headers.get("Content-Length")
                try:
                    body_len = int(raw_len_hdr) if raw_len_hdr is not None else 0
                except ValueError:
                    self._send_json(400, _format_error_body(norm, "invalid_request", "invalid Content-Length"), close=True)
                    return
                if body_len < 0 or body_len > gate.config.max_body_bytes:
                    self._send_json(413, _format_error_body(norm, "payload_too_large", f"request body exceeds {gate.config.max_body_bytes} bytes"), close=True)
                    return

                if body_len > 0:
                    orig_body_timeout = self.connection.gettimeout()
                    try:
                        if ingress_deadline is not None:
                            rem_body = ingress_deadline - time.monotonic()
                            if rem_body <= 0:
                                gate._inc("errors")
                                self._send_json(
                                    504,
                                    _format_error_body(norm, "request_deadline_exceeded", "Request deadline exceeded before reading request body"),
                                    close=True,
                                )
                                return
                            eff_body_t = rem_body if orig_body_timeout is None else min(orig_body_timeout, rem_body)
                            self.connection.settimeout(max(0.005, eff_body_t))
                        raw_body = self.rfile.read(body_len)
                    except TimeoutError:
                        gate._inc("errors")
                        if ingress_deadline is not None and time.monotonic() >= ingress_deadline:
                            self._send_json(
                                504,
                                _format_error_body(norm, "request_deadline_exceeded", "Request deadline exceeded while reading request body"),
                                close=True,
                            )
                        else:
                            self.close_connection = True
                        return
                    finally:
                        try:
                            if self.connection.fileno() >= 0:
                                self.connection.settimeout(orig_body_timeout)
                        except OSError:
                            pass
                else:
                    raw_body = b""

                if gate.config.privacy_mode != PrivacyMode.SHARED and norm not in ISOLATED_GATED_PATHS:
                    gate._inc("rejected_403")
                    self._send_json(403, _format_error_body(norm, "privacy_policy_rejected", f"Path {norm!r} is blocked in {gate.config.privacy_mode.value} privacy mode"), close=True)
                    return

                if norm not in GATED_PATHS:
                    self._proxy_pass_through("POST", self.path, raw_body, abs_deadline=ingress_deadline)
                    return

                try:
                    payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                    if not isinstance(payload, dict):
                        raise ValueError("JSON body must be an object")
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    self._send_json(400, _format_error_body(norm, "invalid_request", f"invalid JSON body: {exc}"), close=True)
                    return

                extra_headers: dict[str, str] = {}
                if gate.config.privacy_mode != PrivacyMode.SHARED:
                    principal = ""
                    if gate.config.privacy_mode == PrivacyMode.PRINCIPAL:
                        auth_p = gate._authenticate_principal(self.headers.get("Authorization"))
                        if auth_p is None:
                            gate._inc("rejected_403")
                            self._send_json(401, _format_error_body(norm, "authentication_required", "Valid Authorization: Bearer token required in principal privacy mode"), close=True)
                            return
                        principal = auth_p
                    try:
                        payload, extra_headers, receipt = prepare_isolated_request(
                            path=norm,
                            payload=payload,
                            mode=gate.config.privacy_mode,
                            backend_kind=gate.config.backend_kind,
                            principal=principal,
                            server_key=gate._server_key,
                            template_verified=gate.config.template_verified,
                        )
                        raw_body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                        extra_headers["X-Sluice-Isolation"] = receipt.mechanism
                    except PermissionError as exc:
                        gate._inc("rejected_403")
                        self._send_json(403, _format_error_body(norm, "privacy_policy_rejected", str(exc)), close=True)
                        return
                    except ValueError as exc:
                        self._send_json(400, _format_error_body(norm, "invalid_request", str(exc)), close=True)
                        return

                try:
                    uni_bytes, gpu_bytes = _estimate_request_bytes(gate.config, norm, payload)
                except ValueError as exc:
                    self._send_json(400, _format_error_body(norm, "invalid_request", str(exc)), close=True)
                    return

                model_label = str(payload.get("model") or "gate-req")[:48]
                broker_connect_timeout = max(5.0, gate.config.wait_s + 2.0)
                if ingress_deadline is not None:
                    rem_connect = ingress_deadline - time.monotonic()
                    if rem_connect <= 0:
                        gate._inc("errors")
                        self._send_json(
                            504,
                            _format_error_body(norm, "request_deadline_exceeded", "Request deadline exceeded before broker connection"),
                            close=True,
                        )
                        return
                    broker_connect_timeout = max(0.05, min(broker_connect_timeout, rem_connect))

                try:
                    broker = Broker.connect(
                        socket_path=gate.config.socket_path,
                        client_name=f"gate:{model_label}",
                        runtime="gate",
                        caps=(),
                        timeout=broker_connect_timeout,
                    )
                except BrokerUnavailable as exc:
                    if ingress_deadline is not None and time.monotonic() >= ingress_deadline:
                        gate._inc("errors")
                        self._send_json(
                            504,
                            _format_error_body(norm, "request_deadline_exceeded", "Request deadline exceeded while connecting to broker"),
                            close=True,
                        )
                        return
                    gate._inc("denied_503")
                    self._send_json(
                        503,
                        _format_error_body(norm, "broker_unavailable", exc.message),
                        {"Retry-After": "2", "retry-after-ms": "2000"},
                    )
                    return

                try:
                    with broker:
                        acquire_wait_s = gate.config.wait_s
                        if ingress_deadline is not None:
                            rem_wait = ingress_deadline - time.monotonic()
                            if rem_wait <= 0:
                                gate._inc("errors")
                                self._send_json(
                                    504,
                                    _format_error_body(norm, "request_deadline_exceeded", "Request deadline exceeded before broker admission"),
                                    close=True,
                                )
                                return
                            acquire_wait_s = min(gate.config.wait_s, max(0.0, rem_wait))

                        try:
                            lease = broker.acquire(
                                memory=uni_bytes,
                                gpu=gpu_bytes,
                                priority=gate.config.priority,
                                preemptible=False,
                                wait=acquire_wait_s,
                                label=f"gate:{model_label}",
                            )
                        except AdmissionDenied as exc:
                            if exc.code == "exceeds_budget":
                                gate._inc("errors")
                                self._send_json(
                                    413,
                                    _format_error_body(norm, "exceeds_budget", exc.message),
                                    close=True,
                                )
                                return
                            if exc.code == "invalid_request":
                                gate._inc("errors")
                                self._send_json(
                                    400,
                                    _format_error_body(norm, "invalid_request", exc.message),
                                    close=True,
                                )
                                return
                            if ingress_deadline is not None and time.monotonic() >= ingress_deadline:
                                gate._inc("errors")
                                self._send_json(
                                    504,
                                    _format_error_body(norm, "request_deadline_exceeded", "Request deadline exceeded while waiting for memory admission"),
                                    close=True,
                                )
                                return
                            gate._inc("denied_503")
                            retry_ms = int(exc.retry_after_ms or 2000)
                            retry_s = max(1, int(math.ceil(retry_ms / 1000.0)))
                            self._send_json(
                                503,
                                _format_error_body(norm, "insufficient_unified_memory", exc.message),
                                {"Retry-After": str(retry_s), "retry-after-ms": str(retry_ms)},
                            )
                            return

                        if ingress_deadline is not None and time.monotonic() >= ingress_deadline:
                            with lease:
                                gate._inc("errors")
                                self._send_json(
                                    504,
                                    _format_error_body(norm, "request_deadline_exceeded", "Request deadline exceeded immediately after broker admission"),
                                    close=True,
                                )
                            return

                        gate._inc("admitted")
                        with lease:
                            self._proxy_pass_through(
                                "POST",
                                norm,
                                raw_body,
                                extra_headers=extra_headers,
                                abs_deadline=ingress_deadline,
                            )
                except SluiceError as exc:
                    if ingress_deadline is not None and time.monotonic() >= ingress_deadline:
                        gate._inc("errors")
                        self._send_json(
                            504,
                            _format_error_body(norm, "request_deadline_exceeded", f"Request deadline exceeded: {exc.message}"),
                            close=True,
                        )
                        return
                    gate._inc("denied_503")
                    self._send_json(
                        503,
                        _format_error_body(norm, exc.code, exc.message),
                        {"Retry-After": "2", "retry-after-ms": "2000"},
                    )

        return _Handler

    @property
    def port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self.config.listen_port

    def start(self) -> None:
        if ":" in self.config.listen_host:
            class _IPv6Server(ThreadingHTTPServer):
                address_family = socket.AF_INET6

            srv_cls: type[ThreadingHTTPServer] = _IPv6Server
        else:
            srv_cls = ThreadingHTTPServer
        self._httpd = srv_cls((self.config.listen_host, self.config.listen_port), self._make_handler_cls())
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="sluice-gate", daemon=True)
        self._thread.start()

    def serve_forever(self) -> None:
        self.start()
        try:
            while self._thread is not None and self._thread.is_alive():
                self._thread.join(timeout=0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
