"""Regression tests for `sluice gate` v0.2.2 streaming cancellation, framing & socket ownership:
1. Strict `resp.close()`-before-`conn.close()` teardown on `Connection: close` upstream streams
   (verified with `gc.disable()` so leaked `HTTPResponse.fp` sockets cannot be hidden by GC).
2. Active downstream disconnect propagation while upstream is completely silent/stalled
   (both mid-stream between SSE chunks and pre-header during prompt prefill), verifying
   upstream TCP EOF and broker lease release in < 0.5s rather than waiting out a 5s stall.
3. US-01: Premature upstream EOF on fixed `Content-Length` (`Content-Length: 8`, 3 bytes delivered)
   increments `errors`, forces `close_connection = True`, and closes downstream keep-alive immediately.
4. US-02: Downstream disconnect behind unread HTTP/1.1 pipelined bytes is detected immediately
   via OS hangup notification (`KQ_EV_EOF` on macOS/BSD, `POLLRDHUP`/`POLLHUP` on Linux) in < 0.5s.
5. US-03: TCP half-close (`shutdown(SHUT_WR)`) contract — cancels immediately by default
   (`cancel_on_client_eof=True`) and delivers the full response when `cancel_on_client_eof=False`.
6. P2s: Alternating TLS `SSLWantWriteError` / `SSLWantReadError` state-machine coverage,
   selector-registration failure degraded 50 ms polling fallback (`degraded_poll_fallbacks`),
   and `request_deadline_s` bounding a slow-trickle upstream stream.
7. Zero regressions on persistent HTTP/1.1 keep-alive sequential and pipelined requests.
"""

from __future__ import annotations

import gc
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import selectors
import socket
import ssl
import tempfile
import threading
import time
import unittest

from sluice import (
    Broker,
    Budgets,
    GIB,
    GateConfig,
    Priority,
    PrivacyMode,
    SluiceDaemon,
    SluiceGateServer,
    __version__,
)
from sluice.gate import _CancellableRawReader
from sluice.telemetry.simulated import SimulatedTelemetry


def _wait_for_peer_eof(sock: socket.socket, timeout_s: float) -> tuple[bool, float]:
    """Wait on an upstream server socket until the proxy sends TCP FIN/EOF (or timeout)."""
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    sel = selectors.DefaultSelector()
    try:
        sel.register(sock, selectors.EVENT_READ)
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return False, time.monotonic() - t0
            events = sel.select(timeout=rem)
            if not events:
                return False, time.monotonic() - t0
            prev = sock.gettimeout()
            sock.setblocking(False)
            try:
                data = sock.recv(4096)
                if data == b"":
                    return True, time.monotonic() - t0
            except (BlockingIOError, InterruptedError):
                continue
            except OSError:
                return True, time.monotonic() - t0
            finally:
                try:
                    sock.settimeout(prev)
                except OSError:
                    pass
    finally:
        sel.close()


class TestGateCancellationAndOwnership(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(dir="/tmp", prefix="gate_cancel_")
        self.sock = Path(self._td.name) / "broker.sock"
        self.tel = SimulatedTelemetry(memsize_bytes=32 * GIB, base_used_bytes=0, base_wired_bytes=0)
        self.tel.register_process(os.getpid(), footprint_bytes=0)
        self.budgets = Budgets(
            memsize_bytes=32 * GIB,
            unified_limit_bytes=24 * GIB,
            gpu_wired_limit_bytes=24 * GIB,
            guard_unified_bytes=0,
            guard_gpu_bytes=0,
        )
        self.daemon = SluiceDaemon(
            socket_path=self.sock,
            telemetry=self.tel,
            budgets=self.budgets,
            start_warming=False,
        )
        self.daemon.start()

    def tearDown(self) -> None:
        self.daemon.stop()
        self._td.cleanup()

    def test_version_is_0_2_2(self) -> None:
        self.assertEqual(__version__, "0.2.3")

    def test_connection_close_upstream_observes_eof_immediately_without_gc(self) -> None:
        """Test 1: HTTP/1.1 `Connection: close` upstream detaches `conn.sock` onto `resp.fp`;
        aborting downstream must close `resp` before `conn` so upstream sees EOF in <0.5s even with GC disabled.
        """
        chunk1_flushed = threading.Event()
        upstream_eof_done = threading.Event()
        upstream_eof_result: dict[str, object] = {}

        class _ConnCloseSSEUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or "0")
                if n > 0:
                    _ = self.rfile.read(n)
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(b'data: {"delta":"tok1"}\n\n')
                self.wfile.flush()
                chunk1_flushed.set()

                saw_eof, elapsed = _wait_for_peer_eof(self.connection, timeout_s=5.0)
                upstream_eof_result["saw_eof"] = saw_eof
                upstream_eof_result["elapsed"] = elapsed
                upstream_eof_done.set()

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _ConnCloseSSEUpstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()

        gate = SluiceGateServer(
            GateConfig(
                upstream_url=f"http://127.0.0.1:{upstream.server_address[1]}",
                listen_host="127.0.0.1",
                listen_port=0,
                socket_path=self.sock,
                request_memory_bytes=16 * GIB,
                request_gpu_bytes=16 * GIB,
                priority=Priority.INTERACTIVE,
                wait_s=1.0,
            )
        )
        gate.start()

        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", gate.port, timeout=5.0)
            body = json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode()
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            first = resp.read1(4096)
            self.assertIn(b"tok1", first)
            self.assertTrue(chunk1_flushed.wait(timeout=1.0))
            self.assertEqual(self.daemon.engine.status()["active_lease_count"], 1)

            t_abort = time.monotonic()
            resp.close()
            conn.close()

            self.assertTrue(upstream_eof_done.wait(timeout=2.0))
            eof_elapsed = time.monotonic() - t_abort
            self.assertIs(upstream_eof_result.get("saw_eof"), True)
            self.assertLess(eof_elapsed, 0.5, f"Expected upstream EOF in <0.5s, took {eof_elapsed:.3f}s")

            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline and self.daemon.engine.status()["active_lease_count"] > 0:
                time.sleep(0.01)
            self.assertEqual(self.daemon.engine.status()["active_lease_count"], 0)
            self.assertEqual(gate.stats["client_aborts"], 1)
        finally:
            if gc_was_enabled:
                gc.enable()
            gate.stop()
            upstream.shutdown()
            upstream.server_close()

    def test_stalled_upstream_mid_stream_and_prefill_propagate_client_abort_immediately(self) -> None:
        """Test 2: Upstream emits chunk 1 (or stalls in prefill) then sleeps silently for 5s;
        downstream closes its socket -> gate detects EOF while upstream is silent, closes upstream
        socket in <0.5s (NOT 5s!), and releases the 20 GiB broker lease immediately.
        """
        mode_state = {"phase": "mid_stream"}
        prefill_entered = threading.Event()
        upstream_eof_done = threading.Event()
        upstream_eof_info: dict[str, object] = {}

        class _StalledChunkedUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or "0")
                if n > 0:
                    _ = self.rfile.read(n)
                self.close_connection = True

                if mode_state["phase"] == "prefill":
                    prefill_entered.set()
                    saw_eof, elapsed = _wait_for_peer_eof(self.connection, timeout_s=5.0)
                    upstream_eof_info["saw_eof"] = saw_eof
                    upstream_eof_info["elapsed"] = elapsed
                    upstream_eof_done.set()
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                payload1 = b'data: {"delta":"chunk-one"}\n\n'
                self.wfile.write(f"{len(payload1):x}\r\n".encode("ascii") + payload1 + b"\r\n")
                self.wfile.flush()

                saw_eof, elapsed = _wait_for_peer_eof(self.connection, timeout_s=5.0)
                upstream_eof_info["saw_eof"] = saw_eof
                upstream_eof_info["elapsed"] = elapsed
                upstream_eof_done.set()

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _StalledChunkedUpstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()

        gate = SluiceGateServer(
            GateConfig(
                upstream_url=f"http://127.0.0.1:{upstream.server_address[1]}",
                listen_host="127.0.0.1",
                listen_port=0,
                socket_path=self.sock,
                request_memory_bytes=20 * GIB,
                request_gpu_bytes=20 * GIB,
                priority=Priority.INTERACTIVE,
                wait_s=1.0,
            )
        )
        gate.start()
        try:
            # --- Case A: Mid-stream 5s stall after chunk 1 ---
            conn = http.client.HTTPConnection("127.0.0.1", gate.port, timeout=5.0)
            body = json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode()
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            first = resp.read1(4096)
            self.assertIn(b"chunk-one", first)
            time.sleep(0.03)
            self.assertEqual(self.daemon.engine.status()["active_lease_count"], 1)

            t0 = time.monotonic()
            resp.close()
            conn.close()

            self.assertTrue(upstream_eof_done.wait(timeout=2.0))
            dt_mid = time.monotonic() - t0
            self.assertIs(upstream_eof_info.get("saw_eof"), True)
            self.assertLess(dt_mid, 0.5, f"Mid-stream silent abort took {dt_mid:.3f}s (expected <0.5s, not 5s!)")

            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline and self.daemon.engine.status()["active_lease_count"] > 0:
                time.sleep(0.01)
            self.assertEqual(self.daemon.engine.status()["active_lease_count"], 0)
            self.assertEqual(gate.stats["client_aborts"], 1)

            # --- Case B: Prefill 5s stall BEFORE upstream sends response headers ---
            upstream_eof_done.clear()
            upstream_eof_info.clear()
            mode_state["phase"] = "prefill"

            raw_cli = socket.create_connection(("127.0.0.1", gate.port), timeout=5.0)
            req_bytes = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{gate.port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n\r\n"
            ).encode("ascii") + body
            raw_cli.sendall(req_bytes)
            self.assertTrue(prefill_entered.wait(timeout=2.0))
            time.sleep(0.03)
            self.assertEqual(self.daemon.engine.status()["active_lease_count"], 1)

            t1 = time.monotonic()
            raw_cli.close()

            self.assertTrue(upstream_eof_done.wait(timeout=2.0))
            dt_prefill = time.monotonic() - t1
            self.assertIs(upstream_eof_info.get("saw_eof"), True)
            self.assertLess(dt_prefill, 0.5, f"Prefill silent abort took {dt_prefill:.3f}s (expected <0.5s, not 5s!)")

            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline and self.daemon.engine.status()["active_lease_count"] > 0:
                time.sleep(0.01)
            self.assertEqual(self.daemon.engine.status()["active_lease_count"], 0)
            self.assertEqual(gate.stats["client_aborts"], 2)
        finally:
            gate.stop()
            upstream.shutdown()
            upstream.server_close()

    def test_us01_premature_upstream_fixed_content_length_eof_closes_downstream_keepalive(self) -> None:
        """US-01 (P0): Upstream declares `Content-Length: 8`, delivers 3 bytes (`abc`), then closes.
        Gate MUST increment `errors`, force `close_connection=True`, and close downstream socket
        immediately instead of leaving keep-alive client blocked waiting for 5 missing bytes.
        """
        raw_up = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        raw_up.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        raw_up.bind(("127.0.0.1", 0))
        raw_up.listen(4)
        up_port = raw_up.getsockname()[1]

        def _serve_truncated_once() -> None:
            conn, _ = raw_up.accept()
            try:
                conn.settimeout(3.0)
                buf = b""
                while b"\r\n\r\n" not in buf:
                    part = conn.recv(4096)
                    if not part:
                        break
                    buf += part
                # Declare 8 bytes, send only 3 bytes, and close immediately!
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Content-Length: 8\r\n\r\n"
                    b"abc"
                )
            finally:
                conn.close()

        t_up = threading.Thread(target=_serve_truncated_once, daemon=True)
        t_up.start()

        gate = SluiceGateServer(
            GateConfig(
                upstream_url=f"http://127.0.0.1:{up_port}",
                listen_host="127.0.0.1",
                listen_port=0,
                socket_path=self.sock,
                request_memory_bytes=2 * GIB,
                client_timeout_s=5.0,
            )
        )
        gate.start()
        try:
            body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()
            t0 = time.monotonic()
            with socket.create_connection(("127.0.0.1", gate.port), timeout=3.0) as cli_sock:
                req = (
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{gate.port}\r\n"
                    f"Connection: keep-alive\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n\r\n"
                ).encode("ascii") + body
                cli_sock.sendall(req)

                # Read until EOF — if gate left keep-alive open, this would block for 3.0s and raise TimeoutError!
                received = bytearray()
                while True:
                    chunk = cli_sock.recv(4096)
                    if not chunk:
                        break
                    received.extend(chunk)
            dt = time.monotonic() - t0
            self.assertLess(dt, 0.5, f"Downstream keep-alive must close immediately on truncated body, took {dt:.3f}s")
            head, _, delivered_body = bytes(received).partition(b"\r\n\r\n")
            self.assertIn(b"Content-Length: 8", head)
            self.assertEqual(delivered_body, b"abc")
            self.assertEqual(gate.stats["errors"], 1)
            self.assertEqual(gate.stats["client_aborts"], 0)
            self.assertEqual(self.daemon.engine.status()["active_lease_count"], 0)
        finally:
            gate.stop()
            raw_up.close()
            t_up.join(timeout=1.0)

    def test_us01_duplicate_and_conflicting_content_length_headers(self) -> None:
        """US-01 Residual (P1):
        (a) Two identical `Content-Length: 8` headers + 3-byte truncated body -> normalized to
            single `Content-Length: 8`, `errors == 1`, downstream keep-alive closed, NO `0\\r\\n\\r\\n`.
        (b) Combined `Content-Length: 8, 8` + 3-byte truncated body -> same.
        (c) Conflicting `Content-Length: 8, 12` -> rejected before forwarding with HTTP 502,
            `errors == 1`, `Connection: close`.
        """
        responses = [
            (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: 8\r\n"
                b"Content-Length: 8\r\n\r\n"
                b"abc"
            ),
            (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: 8, 8\r\n\r\n"
                b"abc"
            ),
            (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: 8, 12\r\n\r\n"
                b"12345678"
            ),
        ]

        raw_up = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        raw_up.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        raw_up.bind(("127.0.0.1", 0))
        raw_up.listen(8)
        up_port = raw_up.getsockname()[1]

        def _serve_three() -> None:
            for wire_resp in responses:
                conn, _ = raw_up.accept()
                try:
                    conn.settimeout(3.0)
                    buf = b""
                    while b"\r\n\r\n" not in buf:
                        part = conn.recv(4096)
                        if not part:
                            break
                        buf += part
                    conn.sendall(wire_resp)
                finally:
                    conn.close()

        t_up = threading.Thread(target=_serve_three, daemon=True)
        t_up.start()

        gate = SluiceGateServer(
            GateConfig(
                upstream_url=f"http://127.0.0.1:{up_port}",
                listen_host="127.0.0.1",
                listen_port=0,
                socket_path=self.sock,
                request_memory_bytes=2 * GIB,
                client_timeout_s=5.0,
            )
        )
        gate.start()
        try:
            body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()

            def _raw_keepalive_request() -> tuple[bytes, float]:
                t0 = time.monotonic()
                with socket.create_connection(("127.0.0.1", gate.port), timeout=3.0) as cli_sock:
                    req = (
                        f"POST /v1/chat/completions HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{gate.port}\r\n"
                        f"Connection: keep-alive\r\n"
                        f"Content-Type: application/json\r\n"
                        f"Content-Length: {len(body)}\r\n\r\n"
                    ).encode("ascii") + body
                    cli_sock.sendall(req)
                    out = bytearray()
                    while True:
                        part = cli_sock.recv(4096)
                        if not part:
                            break
                        out.extend(part)
                return bytes(out), time.monotonic() - t0

            # (a) Two identical Content-Length: 8 headers with 3-byte truncated body
            raw_a, dt_a = _raw_keepalive_request()
            self.assertLess(dt_a, 0.5)
            head_a, _, body_a = raw_a.partition(b"\r\n\r\n")
            self.assertEqual(head_a.lower().count(b"content-length:"), 1)
            self.assertIn(b"Content-Length: 8", head_a)
            self.assertNotIn(b"Transfer-Encoding: chunked", head_a)
            self.assertEqual(body_a, b"abc")
            self.assertNotIn(b"0\r\n\r\n", body_a)
            self.assertEqual(gate.stats["errors"], 1)

            # (b) Combined Content-Length: 8, 8 header with 3-byte truncated body
            raw_b, dt_b = _raw_keepalive_request()
            self.assertLess(dt_b, 0.5)
            head_b, _, body_b = raw_b.partition(b"\r\n\r\n")
            self.assertEqual(head_b.lower().count(b"content-length:"), 1)
            self.assertIn(b"Content-Length: 8", head_b)
            self.assertNotIn(b"Transfer-Encoding: chunked", head_b)
            self.assertEqual(body_b, b"abc")
            self.assertNotIn(b"0\r\n\r\n", body_b)
            self.assertEqual(gate.stats["errors"], 2)

            # (c) Conflicting Content-Length: 8, 12 -> HTTP 502 + Connection: close!
            raw_c, dt_c = _raw_keepalive_request()
            self.assertLess(dt_c, 0.5)
            head_c, _, body_c = raw_c.partition(b"\r\n\r\n")
            self.assertIn(b"502", head_c.splitlines()[0])
            self.assertIn(b"connection: close", head_c.lower())
            err_payload = json.loads(body_c.decode("utf-8"))
            self.assertEqual(err_payload["error"]["code"], "upstream_unavailable")
            self.assertEqual(gate.stats["errors"], 3)
            self.assertEqual(self.daemon.engine.status()["active_lease_count"], 0)
        finally:
            gate.stop()
            raw_up.close()
            t_up.join(timeout=1.0)

    def test_us02_pipelined_bytes_followed_by_peer_close_propagates_abort_immediately(self) -> None:
        """US-02 (P1): Unread HTTP/1.1 pipelined bytes remain in `client_sock`'s kernel recv buffer
        while upstream stalls for 5s, and downstream then closes its socket -> OS hangup notification
        (`KQ_EV_EOF` / `POLLRDHUP`) detects peer closure in <0.5s rather than waiting 5s!
        """
        chunk1_sent = threading.Event()
        upstream_eof_done = threading.Event()
        upstream_eof_info: dict[str, object] = {}

        class _StalledUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or "0")
                if n > 0:
                    _ = self.rfile.read(n)
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                payload1 = b'data: {"delta":"first"}\n\n'
                self.wfile.write(f"{len(payload1):x}\r\n".encode("ascii") + payload1 + b"\r\n")
                self.wfile.flush()
                chunk1_sent.set()

                saw_eof, elapsed = _wait_for_peer_eof(self.connection, timeout_s=5.0)
                upstream_eof_info["saw_eof"] = saw_eof
                upstream_eof_info["elapsed"] = elapsed
                upstream_eof_done.set()

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _StalledUpstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()

        gate = SluiceGateServer(
            GateConfig(
                upstream_url=f"http://127.0.0.1:{upstream.server_address[1]}",
                listen_host="127.0.0.1",
                listen_port=0,
                socket_path=self.sock,
                request_memory_bytes=16 * GIB,
                upstream_timeout_s=5.0,
            )
        )
        gate.start()
        try:
            # First request > 8 KiB so `BaseHTTPRequestHandler.rfile` does NOT slurp the pipelined 2nd request!
            b1 = json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "p" * 12000}]}).encode()
            b2 = json.dumps({"model": "m", "messages": [{"role": "user", "content": "pipelined-2"}]}).encode()

            def _mk_post(b: bytes) -> bytes:
                return (
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{gate.port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(b)}\r\n\r\n"
                ).encode("ascii") + b

            cli = socket.create_connection(("127.0.0.1", gate.port), timeout=5.0)
            cli.sendall(_mk_post(b1) + _mk_post(b2))
            self.assertTrue(chunk1_sent.wait(timeout=2.0))
            # Drain chunk 1 on client, let gate block in readinto() with pipelined b2 sitting unread
            _ = cli.recv(4096)
            time.sleep(0.04)

            t_close = time.monotonic()
            cli.close()

            self.assertTrue(upstream_eof_done.wait(timeout=2.0))
            dt = time.monotonic() - t_close
            self.assertIs(upstream_eof_info.get("saw_eof"), True)
            self.assertLess(dt, 0.5, f"Pipelined peer close took {dt:.3f}s (expected <0.5s via KQ_EV_EOF/POLLRDHUP!)")

            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline and self.daemon.engine.status()["active_lease_count"] > 0:
                time.sleep(0.01)
            self.assertEqual(self.daemon.engine.status()["active_lease_count"], 0)
            self.assertEqual(gate.stats["client_aborts"], 1)
        finally:
            gate.stop()
            upstream.shutdown()
            upstream.server_close()

    def test_us03_half_close_shut_wr_contract_configurable(self) -> None:
        """US-03 (P1): Client calls `shutdown(SHUT_WR)` right after sending request:
        - Default `cancel_on_client_eof=True`: treated as streaming cancellation (`client_aborts == 1`).
        - Opt-in `cancel_on_client_eof=False`: half-closed client receives complete HTTP 200 response!
        """
        class _DelayedJSONUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or "0")
                if n > 0:
                    _ = self.rfile.read(n)
                time.sleep(0.08)
                out = json.dumps({"ok": True, "half_close": "supported"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _DelayedJSONUpstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()

        gate_default = SluiceGateServer(
            GateConfig(
                upstream_url=f"http://127.0.0.1:{upstream.server_address[1]}",
                listen_host="127.0.0.1",
                listen_port=0,
                socket_path=self.sock,
                request_memory_bytes=2 * GIB,
                cancel_on_client_eof=True,
            )
        )
        gate_half_close = SluiceGateServer(
            GateConfig(
                upstream_url=f"http://127.0.0.1:{upstream.server_address[1]}",
                listen_host="127.0.0.1",
                listen_port=0,
                socket_path=self.sock,
                request_memory_bytes=2 * GIB,
                cancel_on_client_eof=False,
            )
        )
        gate_default.start()
        gate_half_close.start()
        try:
            body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()

            def _send_half_closed(port: int) -> bytes:
                with socket.create_connection(("127.0.0.1", port), timeout=3.0) as s:
                    req = (
                        f"POST /v1/chat/completions HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{port}\r\n"
                        f"Connection: close\r\n"
                        f"Content-Type: application/json\r\n"
                        f"Content-Length: {len(body)}\r\n\r\n"
                    ).encode("ascii") + body
                    s.sendall(req)
                    s.shutdown(socket.SHUT_WR)
                    chunks: list[bytes] = []
                    while True:
                        part = s.recv(4096)
                        if not part:
                            break
                        chunks.append(part)
                    return b"".join(chunks)

            # 1. Default streaming mode cancels on receive-side FIN
            raw_cancel = _send_half_closed(gate_default.port)
            self.assertEqual(raw_cancel, b"")
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline and gate_default.stats["client_aborts"] < 1:
                time.sleep(0.01)
            self.assertEqual(gate_default.stats["client_aborts"], 1)

            # 2. cancel_on_client_eof=False delivers full response to half-closed client
            raw_ok = _send_half_closed(gate_half_close.port)
            self.assertIn(b"HTTP/1.1 200 OK", raw_ok)
            _, _, resp_json = raw_ok.partition(b"\r\n\r\n")
            self.assertEqual(json.loads(resp_json)["half_close"], "supported")
            self.assertEqual(gate_half_close.stats["client_aborts"], 0)
            self.assertEqual(gate_half_close.stats["errors"], 0)
        finally:
            gate_default.stop()
            gate_half_close.stop()
            upstream.shutdown()
            upstream.server_close()

    def test_keep_alive_sequential_and_pipelined_requests_work_cleanly(self) -> None:
        """Test 3: Sequential HTTP/1.1 keep-alive requests AND pipelined HTTP/1.1 requests on a single
        downstream TCP connection complete cleanly with zero false `client_aborts` and zero errors.
        """
        call_counter = {"n": 0}

        class _KeepAliveUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(n) if n > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                call_counter["n"] += 1
                idx = call_counter["n"]

                if payload.get("stream"):
                    self.close_connection = True
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for tok in (f"seq-{idx}-a", f"seq-{idx}-b"):
                        self.wfile.write(f"data: {json.dumps({'delta': tok})}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(0.03)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    time.sleep(float(payload.get("delay_s", 0.0)))
                    out = json.dumps({"ok": True, "seq": idx, "tag": payload.get("tag")}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _KeepAliveUpstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()

        gate = SluiceGateServer(
            GateConfig(
                upstream_url=f"http://127.0.0.1:{upstream.server_address[1]}",
                listen_host="127.0.0.1",
                listen_port=0,
                socket_path=self.sock,
                request_memory_bytes=4 * GIB,
                privacy_mode=PrivacyMode.SHARED,
            )
        )
        gate.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", gate.port, timeout=5.0)
            try:
                b1 = json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "1"}]}).encode()
                conn.request("POST", "/v1/chat/completions", body=b1, headers={"Content-Type": "application/json"})
                sock_id_1 = id(conn.sock)
                r1 = conn.getresponse()
                self.assertEqual(r1.status, 200)
                self.assertIn("seq-1-b", r1.read().decode("utf-8"))

                b2 = json.dumps({"model": "m", "tag": "second", "messages": [{"role": "user", "content": "2"}]}).encode()
                conn.request("POST", "/v1/chat/completions", body=b2, headers={"Content-Type": "application/json"})
                self.assertEqual(id(conn.sock), sock_id_1, "Keep-alive socket must be reused across requests")
                r2 = conn.getresponse()
                self.assertEqual(r2.status, 200)
                self.assertEqual(json.loads(r2.read())["tag"], "second")

                conn.request("GET", "/sluice/health")
                self.assertEqual(id(conn.sock), sock_id_1)
                r3 = conn.getresponse()
                self.assertEqual(r3.status, 200)
                health = json.loads(r3.read())
                self.assertTrue(health["ok"])
                self.assertEqual(health["stats"]["client_aborts"], 0)
            finally:
                conn.close()

            pad = "x" * 12000
            p1_body = json.dumps({
                "model": "m",
                "tag": "pipe-1",
                "delay_s": 0.15,
                "messages": [{"role": "user", "content": pad}],
            }).encode("utf-8")
            p2_body = json.dumps({
                "model": "m",
                "tag": "pipe-2",
                "messages": [{"role": "user", "content": "after"}],
            }).encode("utf-8")

            def _mk_raw_post(payload_bytes: bytes, close: bool = False) -> bytes:
                conn_hdr = "Connection: close\r\n" if close else ""
                return (
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{gate.port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"{conn_hdr}"
                    f"Content-Length: {len(payload_bytes)}\r\n\r\n"
                ).encode("ascii") + payload_bytes

            with socket.create_connection(("127.0.0.1", gate.port), timeout=5.0) as pipe_sock:
                pipe_sock.sendall(_mk_raw_post(p1_body) + _mk_raw_post(p2_body, close=True))
                chunks: list[bytes] = []
                while True:
                    part = pipe_sock.recv(65536)
                    if not part:
                        break
                    chunks.append(part)
                combined = b"".join(chunks).decode("utf-8")

            self.assertIn('"pipe-1"', combined)
            self.assertIn('"pipe-2"', combined)
            self.assertLess(combined.index('"pipe-1"'), combined.index('"pipe-2"'))
            self.assertEqual(gate.stats["client_aborts"], 0)
            self.assertEqual(gate.stats["errors"], 0)
            self.assertEqual(self.daemon.engine.status()["active_lease_count"], 0)
        finally:
            gate.stop()
            upstream.shutdown()
            upstream.server_close()

    def test_p2_request_deadline_bounds_slow_trickle_stream(self) -> None:
        """P2: `request_deadline_s` bounds total duration even when upstream trickles chunks faster than
        `upstream_timeout_s` inactivity timeout.
        """
        class _TrickleUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or "0")
                if n > 0:
                    _ = self.rfile.read(n)
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for i in range(25):
                    try:
                        self.wfile.write(f"data: {i}\n\n".encode("ascii"))
                        self.wfile.flush()
                    except OSError:
                        return
                    time.sleep(0.04)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _TrickleUpstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()

        gate = SluiceGateServer(
            GateConfig(
                upstream_url=f"http://127.0.0.1:{upstream.server_address[1]}",
                listen_host="127.0.0.1",
                listen_port=0,
                socket_path=self.sock,
                request_memory_bytes=4 * GIB,
                upstream_timeout_s=5.0,
                request_deadline_s=0.14,
            )
        )
        gate.start()
        try:
            t0 = time.monotonic()
            conn = http.client.HTTPConnection("127.0.0.1", gate.port, timeout=3.0)
            body = json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode()
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            with self.assertRaises(http.client.IncompleteRead):
                _ = resp.read()
            conn.close()
            dt = time.monotonic() - t0
            self.assertLess(dt, 0.55, f"Expected trickle stream cut off by request_deadline_s=0.14s, took {dt:.3f}s")

            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline and self.daemon.engine.status()["active_lease_count"] > 0:
                time.sleep(0.01)
            self.assertEqual(self.daemon.engine.status()["active_lease_count"], 0)
            self.assertEqual(gate.stats["errors"], 1)
        finally:
            gate.stop()
            upstream.shutdown()
            upstream.server_close()

    def test_p1_request_deadline_bounds_blocked_downstream_writes(self) -> None:
        """P1 Closure: `request_deadline_s=0.04` with `client_timeout_s=0.5` MUST bound blocked
        downstream socket writes (`self.wfile.write`) so a non-reading downstream receiver cannot
        hold the upstream connection and broker lease open until `client_timeout_s` (0.5s).
        """
        lease_released_dt: dict[str, float] = {}

        class _FloodUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or "0")
                if n > 0:
                    _ = self.rfile.read(n)
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                block = b"data: " + (b"x" * 65500) + b"\n\n"
                for _ in range(128):
                    try:
                        self.wfile.write(block)
                        self.wfile.flush()
                    except OSError:
                        return

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _FloodUpstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()

        gate = SluiceGateServer(
            GateConfig(
                upstream_url=f"http://127.0.0.1:{upstream.server_address[1]}",
                listen_host="127.0.0.1",
                listen_port=0,
                socket_path=self.sock,
                request_memory_bytes=16 * GIB,
                upstream_timeout_s=5.0,
                client_timeout_s=0.5,
                request_deadline_s=0.04,
            )
        )
        gate.start()
        cli_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            try:
                cli_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            except OSError:
                pass
            cli_sock.settimeout(2.0)
            cli_sock.connect(("127.0.0.1", gate.port))
            body = json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode()
            req = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{gate.port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n\r\n"
            ).encode("ascii") + body

            t0 = time.monotonic()
            cli_sock.sendall(req)

            # Never call recv()! Poll broker until gate aborts downstream write & releases the lease.
            deadline = t0 + 1.0
            saw_error_and_release = False
            while time.monotonic() < deadline:
                if gate.stats["errors"] >= 1 and self.daemon.engine.status()["active_lease_count"] == 0:
                    lease_released_dt["dt"] = time.monotonic() - t0
                    saw_error_and_release = True
                    break
                time.sleep(0.005)

            self.assertTrue(saw_error_and_release, "Blocked downstream write did not terminate and release lease")
            dt = lease_released_dt["dt"]
            # Must terminate well below client_timeout_s=0.5s (near request_deadline_s=0.04s)!
            self.assertLess(
                dt,
                0.28,
                f"Expected blocked downstream write bounded near request_deadline_s=0.04s (<0.28s, not 0.5s), took {dt:.3f}s",
            )
            self.assertEqual(gate.stats["errors"], 1)
            self.assertEqual(self.daemon.engine.status()["active_lease_count"], 0)
        finally:
            cli_sock.close()
            gate.stop()
            upstream.shutdown()
            upstream.server_close()

    def test_single_ingress_deadline_spans_admission_wait_and_upstream(self) -> None:
        """Astra P1 regression: `request_deadline_s` starts at HTTP ingress so `wait_s` and
        upstream duration share ONE monotonic deadline (never stacking `wait_s + request_deadline_s`),
        returning HTTP 504 if the deadline expires during admission wait or remaining upstream prefill.
        """
        upstream_delay_s = {"val": 0.0}

        class _ConfigurableDelayUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or "0")
                if n > 0:
                    _ = self.rfile.read(n)
                delay = upstream_delay_s["val"]
                if delay > 0:
                    time.sleep(delay)
                out = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _ConfigurableDelayUpstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()

        gate = SluiceGateServer(
            GateConfig(
                upstream_url=f"http://127.0.0.1:{upstream.server_address[1]}",
                listen_host="127.0.0.1",
                listen_port=0,
                socket_path=self.sock,
                request_memory_bytes=16 * GIB,
                request_gpu_bytes=16 * GIB,
                priority=Priority.INTERACTIVE,
                wait_s=5.0,
                request_deadline_s=0.18,
            )
        )
        gate.start()
        try:
            body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()

            # Part A: Blocker holds full 24 GiB budget -> admission wait capped by request_deadline_s=0.18s
            # (does NOT wait 5.0s!), returning HTTP 504 request_deadline_exceeded!
            with Broker.connect(self.sock, client_name="blocker") as blocker:
                with blocker.lease(memory="24GiB", gpu="24GiB", priority="interactive", preemptible=False):
                    t0 = time.monotonic()
                    conn_a = http.client.HTTPConnection("127.0.0.1", gate.port, timeout=3.0)
                    conn_a.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
                    resp_a = conn_a.getresponse()
                    err_a = json.loads(resp_a.read().decode("utf-8"))
                    conn_a.close()
                    dt_a = time.monotonic() - t0
                    self.assertEqual(resp_a.status, 504)
                    self.assertEqual(err_a["error"]["code"], "request_deadline_exceeded")
                    self.assertLess(dt_a, 0.55, f"Expected 504 near 0.18s deadline (not wait_s=5.0s), took {dt_a:.3f}s")
            self.assertEqual(gate.stats["errors"], 1)

            # Part B: Admission wait consumes 0.11s of the 0.18s budget, leaving ~0.07s for upstream;
            # upstream takes 0.14s (each phase < 0.18s individually, sum 0.25s > 0.18s) -> MUST return 504!
            upstream_delay_s["val"] = 0.14
            holder_ready = threading.Event()

            def _hold_briefly() -> None:
                with Broker.connect(self.sock, client_name="brief-holder") as bh:
                    with bh.lease(memory="24GiB", gpu="24GiB", priority="interactive", preemptible=False):
                        holder_ready.set()
                        time.sleep(0.11)

            t_hold = threading.Thread(target=_hold_briefly, daemon=True)
            t_hold.start()
            self.assertTrue(holder_ready.wait(timeout=1.0))

            t1 = time.monotonic()
            conn_b = http.client.HTTPConnection("127.0.0.1", gate.port, timeout=3.0)
            conn_b.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp_b = conn_b.getresponse()
            err_b = json.loads(resp_b.read().decode("utf-8"))
            conn_b.close()
            dt_b = time.monotonic() - t1
            t_hold.join(timeout=1.0)

            self.assertEqual(resp_b.status, 504)
            self.assertEqual(err_b["error"]["code"], "request_deadline_exceeded")
            self.assertLess(dt_b, 0.50, f"Combined admission + upstream exceeded 0.18s deadline in {dt_b:.3f}s")

            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline and self.daemon.engine.status()["active_lease_count"] > 0:
                time.sleep(0.01)
            self.assertEqual(self.daemon.engine.status()["active_lease_count"], 0)
            self.assertEqual(gate.stats["errors"], 2)
        finally:
            gate.stop()
            upstream.shutdown()
            upstream.server_close()

    def test_real_workloads_harness_telemetry_monitor_and_shared_503_deadline(self) -> None:
        """Verify `benchmarks/real_workloads.py` upgrades: 12 default prompts, accurate Metal stress
        worker labels, failed-sample skipping + gap/overrun duration accounting, and shared 503-retry deadline.
        """
        import importlib.util
        import sys

        bench_path = Path(__file__).resolve().parents[1] / "benchmarks" / "real_workloads.py"
        spec = importlib.util.spec_from_file_location("real_workloads_bench", bench_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.modules.pop(spec.name, None)

        # 1. 12 distinct default prompts & accurate worker labels
        self.assertEqual(len(mod.DEFAULT_PROMPTS), 12)
        self.assertEqual(len(set(mod.select_prompts(12))), 12)
        self.assertIn("metal_batch_stress", mod._MLX_WORKER_CODE)
        self.assertIn("metal_bg_stress", mod._MLX_WORKER_CODE)
        self.assertNotIn("batch_llm", mod._MLX_WORKER_CODE)
        self.assertNotIn("bg_embed", mod._MLX_WORKER_CODE)

        # 2. Telemetry monitor skips failed samples and tracks max_sample_gap_ms + overrun_duration_ms
        sim_tel = SimulatedTelemetry(memsize_bytes=64 * GIB, base_used_bytes=10 * GIB, base_wired_bytes=10 * GIB)
        sim_tel.register_process(901, footprint_bytes=0)
        stats = mod.TelemetryMonitorStats()
        p_mono, p_over = mod.sample_telemetry_step(
            sim_tel,
            base_used_unified_bytes=10 * GIB,
            base_wired_bytes=10 * GIB,
            headroom_gib=4.0,
            stats=stats,
            prev_sample_mono=None,
            prev_was_overrun=False,
            now_mono=10.00,
        )
        # Failed sample at t=10.05 must be counted in samples_failed and skipped from delta arrays
        sim_tel.fail_sample_error = "transient_kern_failure"
        p_mono, p_over = mod.sample_telemetry_step(
            sim_tel,
            base_used_unified_bytes=10 * GIB,
            base_wired_bytes=10 * GIB,
            headroom_gib=4.0,
            stats=stats,
            prev_sample_mono=p_mono,
            prev_was_overrun=p_over,
            now_mono=10.05,
        )
        sim_tel.fail_sample_error = None
        # Overrun excursion (+5 GiB > 4 GiB headroom) across t=10.12 and t=10.17, clearing at t=10.22
        sim_tel.materialize(901, 5 * GIB, wired_delta_bytes=5 * GIB)
        p_mono, p_over = mod.sample_telemetry_step(
            sim_tel,
            base_used_unified_bytes=10 * GIB,
            base_wired_bytes=10 * GIB,
            headroom_gib=4.0,
            stats=stats,
            prev_sample_mono=p_mono,
            prev_was_overrun=p_over,
            now_mono=10.12,
        )
        p_mono, p_over = mod.sample_telemetry_step(
            sim_tel,
            base_used_unified_bytes=10 * GIB,
            base_wired_bytes=10 * GIB,
            headroom_gib=4.0,
            stats=stats,
            prev_sample_mono=p_mono,
            prev_was_overrun=p_over,
            now_mono=10.17,
        )
        sim_tel.materialize(901, -5 * GIB, wired_delta_bytes=-5 * GIB)
        p_mono, p_over = mod.sample_telemetry_step(
            sim_tel,
            base_used_unified_bytes=10 * GIB,
            base_wired_bytes=10 * GIB,
            headroom_gib=4.0,
            stats=stats,
            prev_sample_mono=p_mono,
            prev_was_overrun=p_over,
            now_mono=10.22,
        )
        summary = stats.to_summary_dict(4.0)
        self.assertEqual(summary["samples_total"], 5)
        self.assertEqual(summary["samples_ok"], 4)
        self.assertEqual(summary["samples_failed"], 1)
        self.assertEqual(summary["overrun_samples"], 2)
        self.assertAlmostEqual(summary["max_sample_gap_ms"], 120.0, places=1)
        self.assertGreater(summary["overrun_duration_ms"], 100.0)

        # 3. Shared per-request deadline across repeated 503 Retry-After responses
        class _Always503Server(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or "0")
                if n > 0:
                    _ = self.rfile.read(n)
                out = b'{"error":{"code":"insufficient_unified_memory"}}'
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.send_header("Retry-After", "1")
                self.send_header("retry-after-ms", "70")
                self.end_headers()
                self.wfile.write(out)

        srv_503 = ThreadingHTTPServer(("127.0.0.1", 0), _Always503Server)
        threading.Thread(target=srv_503.serve_forever, daemon=True).start()
        try:
            t_r0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                mod._stream_chat_ttft(
                    f"http://127.0.0.1:{srv_503.server_address[1]}",
                    "test-model",
                    "hello",
                    retry_503=True,
                    request_deadline_s=0.18,
                    max_retries=20,
                )
            dt_r = time.monotonic() - t_r0
            self.assertLess(dt_r, 0.45, f"Shared 503 retry deadline should expire near 0.18s, took {dt_r:.3f}s")
        finally:
            srv_503.shutdown()
            srv_503.server_close()

    def test_p2_alternating_tls_want_write_read_and_registration_failure_degraded_fallback(self) -> None:
        """P2: Verify alternating `SSLWantWriteError` / `SSLWantReadError` transitions AND bounded 50 ms
        degraded polling fallback when registering `client_sock` with the selector fails.
        """
        up_a, up_b = socket.socketpair()
        cli_a, cli_b = socket.socketpair()
        try:
            raw_io = up_a.makefile("rb", buffering=0)

            class _AlternatingTLSUpstream:
                def __init__(self, inner: socket.socket) -> None:
                    self._inner = inner
                    self._step = 0

                def fileno(self) -> int:
                    return self._inner.fileno()

                def gettimeout(self) -> float | None:
                    return self._inner.gettimeout()

                def setblocking(self, flag: bool) -> None:
                    self._inner.setblocking(flag)

                def settimeout(self, value: float | None) -> None:
                    self._inner.settimeout(value)

                def recv_into(self, buf: bytearray | memoryview) -> int:
                    self._step += 1
                    if self._step == 1:
                        raise ssl.SSLWantWriteError("TLS renegotiation write 1")
                    if self._step == 2:
                        raise ssl.SSLWantReadError("TLS record incomplete 1")
                    if self._step == 3:
                        raise ssl.SSLWantWriteError("TLS key update write 2")
                    if self._step == 4:
                        raise ssl.SSLWantReadError("TLS record incomplete 2")
                    return self._inner.recv_into(buf)

            # Part A: Native waiter (kqueue on macOS / poll on Linux) alternating WANT_WRITE <-> WANT_READ
            tls_up = _AlternatingTLSUpstream(up_a)
            reader = _CancellableRawReader(
                raw_io=raw_io,
                upstream_sock=tls_up,  # type: ignore[arg-type]
                client_sock=cli_a,
                timeout_s=2.0,
            )
            try:
                self.assertFalse(reader.degraded_polling)
                def _send_ordered() -> None:
                    time.sleep(0.02)
                    up_b.sendall(b"p1")
                    time.sleep(0.03)
                    up_b.sendall(b"-p2")

                sender = threading.Thread(target=_send_ordered, daemon=True)
                sender.start()
                buf = bytearray(32)
                total = 0
                while total < 5:
                    n = reader.readinto(memoryview(buf)[total:])
                    if not n:
                        break
                    total += n
                sender.join(timeout=2.0)
                self.assertEqual(bytes(buf[:total]), b"p1-p2")
            finally:
                reader.close()

            # Part B: Selector registration failure for client_sock -> degraded_polling=True + 50ms abort fallback!
            up2_a, up2_b = socket.socketpair()
            cli2_a, cli2_b = socket.socketpair()
            try:
                raw_io2 = up2_a.makefile("rb", buffering=0)
                degraded_callbacks = {"count": 0}

                class _FailingClientRegisterSelector(selectors.BaseSelector):
                    def __init__(self) -> None:
                        self._inner = selectors.DefaultSelector()

                    def register(self, fileobj: object, events: int, data: object = None) -> selectors.SelectorKey:
                        if data == "client":
                            raise OSError("simulated client fd selector registration failure")
                        return self._inner.register(fileobj, events, data)  # type: ignore[arg-type]

                    def unregister(self, fileobj: object) -> selectors.SelectorKey:
                        return self._inner.unregister(fileobj)  # type: ignore[arg-type]

                    def modify(self, fileobj: object, events: int, data: object = None) -> selectors.SelectorKey:
                        return self._inner.modify(fileobj, events, data)  # type: ignore[arg-type]

                    def select(self, timeout: float | None = None) -> list[tuple[selectors.SelectorKey, int]]:
                        return self._inner.select(timeout)

                    def close(self) -> None:
                        self._inner.close()

                    def get_map(self) -> selectors.Mapping[object, selectors.SelectorKey]:  # type: ignore[name-defined]
                        return self._inner.get_map()

                tls_up2 = _AlternatingTLSUpstream(up2_a)
                degraded_reader = _CancellableRawReader(
                    raw_io=raw_io2,
                    upstream_sock=tls_up2,  # type: ignore[arg-type]
                    client_sock=cli2_a,
                    timeout_s=5.0,
                    selector_factory=_FailingClientRegisterSelector,
                    on_degraded=lambda: degraded_callbacks.__setitem__("count", degraded_callbacks["count"] + 1),
                )
                try:
                    self.assertTrue(degraded_reader.degraded_polling)
                    self.assertEqual(degraded_callbacks["count"], 1)

                    # Even in degraded mode, alternating WANT_WRITE/WANT_READ succeeds when bytes arrive
                    threading.Timer(0.02, lambda: up2_b.sendall(b"ok")).start()
                    threading.Timer(0.05, lambda: up2_b.sendall(b"!")).start()
                    buf2 = bytearray(16)
                    m1 = degraded_reader.readinto(buf2)
                    m2 = degraded_reader.readinto(memoryview(buf2)[m1:])
                    self.assertEqual(bytes(buf2[: m1 + m2]), b"ok!")

                    # And when upstream stalls for 5s, closing cli2_b aborts via 50ms bounded poll in <0.35s!
                    threading.Timer(0.03, cli2_b.close).start()
                    t_deg = time.monotonic()
                    with self.assertRaises(ConnectionResetError):
                        degraded_reader.readinto(buf2)
                    dt_deg = time.monotonic() - t_deg
                    self.assertLess(dt_deg, 0.35, f"Degraded 50ms polling fallback took {dt_deg:.3f}s")
                    self.assertEqual(degraded_callbacks["count"], 1)
                finally:
                    degraded_reader.close()
            finally:
                for s in (up2_a, up2_b, cli2_a, cli2_b):
                    try:
                        s.close()
                    except OSError:
                        pass
        finally:
            for s in (up_a, up_b, cli_a, cli_b):
                try:
                    s.close()
                except OSError:
                    pass


if __name__ == "__main__":
    unittest.main()
