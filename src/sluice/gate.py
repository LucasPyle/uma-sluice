"""Stdlib-only OpenAI & Anthropic reverse-proxy admission gate (`sluice gate`, v0.2 hardened).

Hardening guarantees:
- True incremental SSE streaming via `HTTPResponse.read1(65536)` (zero 4 KiB token buffering).
- Rejects `Transfer-Encoding` on incoming requests (`HTTP 501` + `Connection: close`) and closes
  connections on early error responses to prevent request smuggling.
- Enforces DNS-rebinding protection (validates loopback `Host` header when bound to loopback).
- Tracks committed headers so mid-stream upstream errors never inject a second HTTP response.
- In non-`shared` privacy modes: normalizes & percent-decodes paths, rejects non-gated paths
  with `HTTP 403`, strips `X-Sluice-Principal`, and authenticates principals strictly via
  `principal_tokens` or HMAC of `Authorization: Bearer <token>` (never trusts client headers!).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import posixpath
import secrets
import socket
import threading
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
    upstream_timeout_s: float = 300.0
    client_timeout_s: float = 60.0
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


def _format_error_body(path: str, code: str, message: str) -> bytes:
    """SDK-compatible local error body (OpenAI or Anthropic shape)."""
    if path == "/v1/messages":
        body = {
            "type": "error",
            "error": {
                "type": "overloaded_error" if code in ("insufficient_unified_memory", "broker_unavailable") else "invalid_request_error",
                "message": message,
            },
        }
    else:
        body = {
            "error": {
                "type": "server_error" if code in ("insufficient_unified_memory", "broker_unavailable") else "invalid_request_error",
                "code": code,
                "message": message,
            },
        }
    return json.dumps(body).encode("utf-8")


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
        self.stats: dict[str, int] = {"requests": 0, "admitted": 0, "denied_503": 0, "rejected_403": 0, "errors": 0}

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

            def _open_upstream(self) -> http.client.HTTPConnection:
                if gate._upstream_scheme == "https":
                    return http.client.HTTPSConnection(
                        gate._upstream_host,
                        gate._upstream_port,
                        timeout=gate.config.upstream_timeout_s,
                    )
                return http.client.HTTPConnection(
                    gate._upstream_host,
                    gate._upstream_port,
                    timeout=gate.config.upstream_timeout_s,
                )

            def _proxy_pass_through(self, method: str, target_path: str, raw_body: bytes | None, extra_headers: dict[str, str] | None = None) -> None:
                fwd_headers: dict[str, str] = {}
                for k, v in self.headers.items():
                    if k.lower() not in _HOP_BY_HOP_HEADERS:
                        fwd_headers[k] = v
                if extra_headers:
                    fwd_headers.update(extra_headers)
                if raw_body is not None:
                    fwd_headers["Content-Length"] = str(len(raw_body))

                conn = self._open_upstream()
                headers_sent = False
                try:
                    conn.request(method, target_path, body=raw_body, headers=fwd_headers)
                    resp = conn.getresponse()
                    self.send_response(resp.status, resp.reason)
                    is_chunked = False
                    resp_len = resp.getheader("Content-Length")
                    no_body = resp.status in (204, 304)
                    for k, v in resp.getheaders():
                        kl = k.lower()
                        if kl in _HOP_BY_HOP_HEADERS or kl in ("date", "server"):
                            continue
                        self.send_header(k, v)
                    if no_body:
                        self.send_header("Content-Length", "0")
                    elif resp_len is not None:
                        self.send_header("Content-Length", resp_len)
                    else:
                        self.send_header("Transfer-Encoding", "chunked")
                        is_chunked = True
                    self.end_headers()
                    headers_sent = True

                    if not no_body:
                        while True:
                            # read1() forwards each SSE chunk IMMEDIATELY without waiting to fill 4 KiB!
                            chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(4096)
                            if not chunk:
                                break
                            if is_chunked:
                                self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                            else:
                                self.wfile.write(chunk)
                            self.wfile.flush()
                        if is_chunked:
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True
                except OSError as exc:
                    gate._inc("errors")
                    self.close_connection = True
                    if not headers_sent:
                        try:
                            self._send_json(502, _format_error_body(target_path, "upstream_unavailable", f"Upstream error: {exc}"), close=True)
                        except OSError:
                            pass
                finally:
                    conn.close()

            def do_GET(self) -> None:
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
                self._proxy_pass_through("GET", self.path, None)

            def do_POST(self) -> None:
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
                    self._handle_post()
                finally:
                    gate._req_sem.release()

            def _handle_post(self) -> None:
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
                raw_body = self.rfile.read(body_len) if body_len > 0 else b""

                if gate.config.privacy_mode != PrivacyMode.SHARED and norm not in ISOLATED_GATED_PATHS:
                    gate._inc("rejected_403")
                    self._send_json(403, _format_error_body(norm, "privacy_policy_rejected", f"Path {norm!r} is blocked in {gate.config.privacy_mode.value} privacy mode"), close=True)
                    return

                if norm not in GATED_PATHS:
                    self._proxy_pass_through("POST", self.path, raw_body)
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

                try:
                    broker = Broker.connect(
                        socket_path=gate.config.socket_path,
                        client_name=f"gate:{model_label}",
                        runtime="gate",
                        caps=(),
                        timeout=max(5.0, gate.config.wait_s + 2.0),
                    )
                except BrokerUnavailable as exc:
                    gate._inc("denied_503")
                    self._send_json(
                        503,
                        _format_error_body(norm, "broker_unavailable", exc.message),
                        {"Retry-After": "2", "retry-after-ms": "2000"},
                    )
                    return

                try:
                    with broker:
                        try:
                            lease = broker.acquire(
                                memory=uni_bytes,
                                gpu=gpu_bytes,
                                priority=gate.config.priority,
                                preemptible=False,
                                wait=gate.config.wait_s,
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
                            gate._inc("denied_503")
                            retry_ms = int(exc.retry_after_ms or 2000)
                            retry_s = max(1, int(math.ceil(retry_ms / 1000.0)))
                            self._send_json(
                                503,
                                _format_error_body(norm, "insufficient_unified_memory", exc.message),
                                {"Retry-After": str(retry_s), "retry-after-ms": str(retry_ms)},
                            )
                            return

                        gate._inc("admitted")
                        with lease:
                            self._proxy_pass_through("POST", norm, raw_body, extra_headers=extra_headers)
                except SluiceError as exc:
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
