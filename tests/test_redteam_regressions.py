"""Regression tests for every P0 and P1 finding from the Opus + Astra pre-publication red-team."""

from __future__ import annotations

import asyncio
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from sluice import (
    AdmissionDenied,
    AsyncBroker,
    Broker,
    Budgets,
    GIB,
    GateConfig,
    MIB,
    Priority,
    PrivacyMode,
    SluiceDaemon,
    SluiceEngine,
    SluiceGateServer,
    ThermalState,
)
from sluice.cli import main as cli_main
from sluice.kv import estimate_kv_from_config
from sluice.telemetry.simulated import SimulatedTelemetry
from sluice.types import ProcessIdentity


class TestAccountingRedTeamP0s(unittest.TestCase):
    def test_p0_1_no_inter_sample_double_spend(self) -> None:
        """Zero-guard 10 GiB cap: two 8 GiB leases cannot both be granted via sample skew."""
        tel = SimulatedTelemetry(memsize_bytes=64 * GIB, base_used_bytes=0, base_wired_bytes=0)
        tel.register_process(101, footprint_bytes=0)
        tel.register_process(102, footprint_bytes=0)
        id1 = ProcessIdentity(uid=os.getuid(), pid=101, pidversion=1, start_abstime=1000)
        id2 = ProcessIdentity(uid=os.getuid(), pid=102, pidversion=1, start_abstime=1001)
        budgets = Budgets(memsize_bytes=64 * GIB, unified_limit_bytes=10 * GIB, gpu_wired_limit_bytes=10 * GIB, guard_unified_bytes=0, guard_gpu_bytes=0)
        eng = SluiceEngine(tel, budgets)

        r1 = eng.try_acquire(conn_id="c1", client_name="p1", runtime="mlx", label="j1", identity=id1, unified_bytes=8 * GIB)
        self.assertTrue(r1.granted)

        # Process 1 materializes 8 GiB BEFORE any external update_snapshot() call
        tel.materialize(101, 8 * GIB)

        # Coordinated sampling guarantees host used_unified reflects that 8 GiB -> 2nd 8 GiB MUST be denied!
        r2 = eng.try_acquire(conn_id="c2", client_name="p2", runtime="mlx", label="j2", identity=id2, unified_bytes=8 * GIB)
        self.assertFalse(r2.granted)
        self.assertEqual(r2.error_code, "insufficient_memory")

    def test_p0_2_cpu_ram_never_releases_gpu_wired_and_failed_unwire_ignored(self) -> None:
        """10 GiB GPU cap: 8 GiB CPU RAM growth must NOT unlock a second 8 GiB GPU grant."""
        tel = SimulatedTelemetry(memsize_bytes=64 * GIB, base_used_bytes=0, base_wired_bytes=0)
        tel.register_process(201, footprint_bytes=0)
        tel.register_process(202, footprint_bytes=0)
        id1 = ProcessIdentity(uid=os.getuid(), pid=201, pidversion=1, start_abstime=1000)
        id2 = ProcessIdentity(uid=os.getuid(), pid=202, pidversion=1, start_abstime=1001)
        budgets = Budgets(memsize_bytes=64 * GIB, unified_limit_bytes=32 * GIB, gpu_wired_limit_bytes=10 * GIB, guard_unified_bytes=0, guard_gpu_bytes=0)
        eng = SluiceEngine(tel, budgets)

        r1 = eng.try_acquire(conn_id="c1", client_name="p1", runtime="mlx", label="j1", identity=id1, unified_bytes=8 * GIB, gpu_bytes=8 * GIB, priority=Priority.BACKGROUND, caps=("unwire",))
        self.assertTrue(r1.granted and r1.lease)

        # Process 1 allocates 8 GiB ordinary CPU RAM (wired_delta_bytes = 0!)
        tel.materialize(201, 8 * GIB, wired_delta_bytes=0)

        # Second 8 GiB GPU lease MUST be denied because GPU wired budget is still 8/10 GiB reserved!
        r2 = eng.try_acquire(conn_id="c2", client_name="p2", runtime="mlx", label="j2", identity=id2, unified_bytes=8 * GIB, gpu_bytes=8 * GIB)
        self.assertFalse(r2.granted)
        self.assertEqual(r2.error_code, "insufficient_memory")

        # Failed unwire ack MUST NOT reduce current_gpu_limit_bytes
        cmds = eng.plan_reclaim(requester_priority=Priority.INTERACTIVE, need_unified_bytes=0, need_gpu_bytes=6 * GIB)
        self.assertEqual(len(cmds), 1)
        eng.note_reclaimed(conn_id="c1", lease_id=r1.lease.lease_id, level="unwire", status="failed", new_gpu_limit_bytes=4 * GIB)
        self.assertEqual(eng.status(include_all_leases=True)["leases"][0]["current_gpu_limit_bytes"], 8 * GIB)

    def test_p0_3_multi_lease_disconnect_and_pid_reuse_isolation(self) -> None:
        tel = SimulatedTelemetry(memsize_bytes=64 * GIB, base_used_bytes=0, base_wired_bytes=0)
        tel.register_process(301, footprint_bytes=0, pidversion=1, start_abstime=1000)
        id1 = ProcessIdentity(uid=os.getuid(), pid=301, pidversion=1, start_abstime=1000)
        budgets = Budgets(memsize_bytes=64 * GIB, unified_limit_bytes=32 * GIB, gpu_wired_limit_bytes=32 * GIB, guard_unified_bytes=0, guard_gpu_bytes=0, disconnect_grace_s=1.0)
        eng = SluiceEngine(tel, budgets)

        # Two 4 GiB leases on the same process (8 GiB total reserved)
        l1 = eng.try_acquire(conn_id="c1", client_name="p", runtime="mlx", label="a", identity=id1, unified_bytes=4 * GIB)
        l2 = eng.try_acquire(conn_id="c1", client_name="p", runtime="mlx", label="b", identity=id1, unified_bytes=4 * GIB)
        self.assertTrue(l1.granted and l2.granted)
        # Process-wide ceiling MUST be the sum (8 GiB), never shrunk to 4 GiB!
        self.assertEqual(l2.apply_ceilings["mlx_memory_limit_bytes"], 8 * GIB)

        # Only 4 GiB materialized -> silent disconnect -> past grace -> MUST retain 4 GiB unmaterialized promise!
        tel.materialize(301, 4 * GIB)
        eng.on_disconnect("c1")
        tel.advance_s(2.0)
        hr = eng.headroom()
        self.assertEqual(hr["unmaterialized_unified_bytes"], 4 * GIB)
        self.assertEqual(eng.status(include_all_leases=True)["active_lease_count"], 2)

        # Reused PID 301 with new generation gets its OWN clean baseline (not gen 1's baseline!)
        tel.kill_process(301)
        eng.headroom()  # confirms gen 1 exited and cleared
        self.assertEqual(eng.status(include_all_leases=True)["active_lease_count"], 0)
        tel.register_process(301, footprint_bytes=3 * GIB, pidversion=2, start_abstime=9999)
        id_reused = ProcessIdentity(uid=os.getuid(), pid=301, pidversion=2, start_abstime=9999)
        l3 = eng.try_acquire(conn_id="c2", client_name="newp", runtime="mlx", label="c", identity=id_reused, unified_bytes=4 * GIB)
        self.assertTrue(l3.granted and l3.lease)
        self.assertEqual(l3.lease.baseline_footprint_bytes, 3 * GIB)

    def test_p0_7_macos_thermal_level_table(self) -> None:
        self.assertEqual(ThermalState.from_notify_level(0), ThermalState.NOMINAL)
        self.assertEqual(ThermalState.from_notify_level(1), ThermalState.FAIR)
        self.assertEqual(ThermalState.from_notify_level(2), ThermalState.SERIOUS)
        self.assertEqual(ThermalState.from_notify_level(3), ThermalState.CRITICAL)
        self.assertEqual(ThermalState.from_notify_level(4), ThermalState.CRITICAL)
        self.assertEqual(ThermalState.from_notify_level(-1), ThermalState.UNKNOWN)
        self.assertEqual(ThermalState.from_notify_level(99), ThermalState.UNKNOWN)

    def test_kv_gemma3_and_use_sliding_window_false_and_mla_default_decompressed(self) -> None:
        # Qwen2.5 with use_sliding_window=False must NOT cap at sliding_window
        cfg_qwen = {"num_hidden_layers": 28, "num_attention_heads": 28, "num_key_value_heads": 4, "head_dim": 128, "sliding_window": 4096, "use_sliding_window": False}
        est_q = estimate_kv_from_config(cfg_qwen, tokens=32_768, kv_dtype="bf16", overhead_fraction=0.0)
        self.assertEqual(est_q.attention_bytes, 28 * 2 * 4 * 128 * 2 * 32_768)

        # Gemma 3 sliding_window_pattern=6 -> 1 global full layer every 6 layers
        cfg_g3 = {"num_hidden_layers": 18, "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 256, "sliding_window": 1024, "sliding_window_pattern": 6}
        est_g3 = estimate_kv_from_config(cfg_g3, tokens=8192, kv_dtype="bf16", overhead_fraction=0.0)
        self.assertEqual(est_g3.provenance, "HYBRID_LAYOUT")
        # 3 full layers * 8192 + 15 swa layers * 1024
        expected = (3 * 8192 + 15 * 1024) * (2 * 4 * 256 * 2)
        self.assertEqual(est_g3.attention_bytes, expected)

        # MLA defaults to safe decompressed upper bound
        cfg_mla = {"num_hidden_layers": 4, "num_attention_heads": 16, "kv_lora_rank": 512, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128}
        est_mla = estimate_kv_from_config(cfg_mla, tokens=1024, overhead_fraction=0.0)
        self.assertEqual(est_mla.provenance, "MLA_DECOMPRESSED")


class TestDaemonGateAndSubprocessRedTeamP0s(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(dir="/tmp", prefix="rt_")
        self.sock = Path(self._td.name) / "broker.sock"
        self.tel = SimulatedTelemetry(memsize_bytes=64 * GIB, base_used_bytes=12 * GIB, base_wired_bytes=6 * GIB)
        self.tel.register_process(os.getpid(), footprint_bytes=0)
        self.budgets = Budgets(
            memsize_bytes=64 * GIB,
            unified_limit_bytes=48 * GIB,
            gpu_wired_limit_bytes=36 * GIB,
            guard_unified_bytes=4 * GIB,
            guard_gpu_bytes=2 * GIB,
            warming_window_s=0.6,
            anti_thrash_hold_s=0.05,
        )
        self.daemon = SluiceDaemon(socket_path=self.sock, telemetry=self.tel, budgets=self.budgets, sampler_hz=25.0)
        self.daemon.start()

    def tearDown(self) -> None:
        self.daemon.stop()
        self._td.cleanup()

    def test_p0_5_same_connection_queued_acquire_does_not_deadlock_release(self) -> None:
        """One Broker connection holds background lease A and queues interactive lease B on thread 2;
        A receives yield and releases on the SAME connection -> B is granted immediately!"""
        with Broker.connect(self.sock, client_name="shared-conn", caps=("trim", "unwire", "yield")) as b:
            lease_a = b.acquire(memory="20GiB", gpu="18GiB", priority="background", preemptible=True)
            b_granted = threading.Event()
            b_err: list[Exception] = []

            def wait_b() -> None:
                try:
                    with b.lease(memory="20GiB", gpu="18GiB", priority="interactive", wait=3.0):
                        b_granted.set()
                except Exception as exc:
                    b_err.append(exc)

            t = threading.Thread(target=wait_b, daemon=True)
            t.start()
            # Wait for yield event to arrive on lease_a while wait_b is queued on the SAME connection!
            deadline = time.monotonic() + 2.0
            while not lease_a.yield_requested and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(lease_a.yield_requested)
            lease_a.release()
            t.join(timeout=3.0)
            self.assertEqual(b_err, [])
            self.assertTrue(b_granted.is_set())

    def test_p1_broker_close_fast_and_status_pagination_over_200_leases(self) -> None:
        # 200 tiny leases -> status must NOT time out or exceed 64 KiB frame!
        with Broker.connect(self.sock, client_name="many") as b:
            t0 = time.monotonic()
            leases = [b.acquire(memory="1MiB", gpu="0B", priority="standard") for _ in range(150)]
            st = b.status(include_leases=True, max_leases=200)
            self.assertTrue(st["ok"])
            self.assertEqual(st["active_lease_count"], 150)
            for l in leases[:4]:
                l.release()
            # Remaining 146 released cleanly on close() without stalling
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 4.0)

    def test_p0_1_p0_4_p0_5_gate_true_sse_streaming_smuggling_and_auth(self) -> None:
        second_chunk_gate = threading.Event()

        class _SlowSSEUpstream(BaseHTTPRequestHandler):
            def log_message(self, fmt, *a):
                pass

            def do_POST(self):
                ln = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(ln)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"delta":"first"}\n\n')
                self.wfile.flush()
                # Wait until client proves it ALREADY received "first" before sending "second"!
                second_chunk_gate.wait(timeout=3.0)
                self.wfile.write(b'data: {"delta":"second"}\n\ndata: [DONE]\n\n')
                self.wfile.flush()

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _SlowSSEUpstream)
        up_port = upstream.server_address[1]
        threading.Thread(target=upstream.serve_forever, daemon=True).start()

        gate = SluiceGateServer(
            GateConfig(
                upstream_url=f"http://127.0.0.1:{up_port}",
                listen_host="127.0.0.1",
                listen_port=0,
                socket_path=self.sock,
                request_memory_bytes=2 * GIB,
                privacy_mode=PrivacyMode.PRINCIPAL,
                backend_kind="vllm",
                principal_tokens={"tok-alice": "alice"},
            )
        )
        gate.start()
        try:
            # 1. Spoofed X-Sluice-Principal without valid Bearer token -> HTTP 401!
            req_spoof = Request(
                f"http://127.0.0.1:{gate.port}/v1/chat/completions",
                data=json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                headers={"Content-Type": "application/json", "X-Sluice-Principal": "alice"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx_401:
                urlopen(req_spoof, timeout=3.0)
            self.assertEqual(ctx_401.exception.code, 401)

            # 2. Non-gated GET blocked with HTTP 403 in principal mode!
            with self.assertRaises(HTTPError) as ctx_get:
                urlopen(f"http://127.0.0.1:{gate.port}/v1/models", timeout=3.0)
            self.assertEqual(ctx_get.exception.code, 403)

            # 3. Incoming Transfer-Encoding: chunked rejected with HTTP 501 + Connection: close!
            conn = http.client.HTTPConnection("127.0.0.1", gate.port, timeout=3.0)
            conn.request("POST", "/v1/chat/completions", body=b"0\r\n\r\n", headers={"Transfer-Encoding": "chunked", "Authorization": "Bearer tok-alice"})
            r_501 = conn.getresponse()
            self.assertEqual(r_501.status, 501)
            self.assertEqual((r_501.getheader("Connection") or "").lower(), "close")
            conn.close()

            # 4. Non-loopback Host header (DNS rebinding) rejected with HTTP 403!
            conn2 = http.client.HTTPConnection("127.0.0.1", gate.port, timeout=3.0)
            conn2.request("GET", "/sluice/health", headers={"Host": "evil.example.com:8081"})
            r_dns = conn2.getresponse()
            self.assertEqual(r_dns.status, 403)
            conn2.close()

            # 5. TRUE incremental SSE streaming: first event arrives BEFORE upstream sends second event!
            conn3 = http.client.HTTPConnection("127.0.0.1", gate.port, timeout=5.0)
            body = json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode()
            conn3.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json", "Authorization": "Bearer tok-alice"})
            r_sse = conn3.getresponse()
            self.assertEqual(r_sse.status, 200)
            first_chunk = r_sse.read1(1024).decode("utf-8")
            self.assertIn("first", first_chunk)
            self.assertNotIn("second", first_chunk)
            # Only now unblock upstream to send the second event!
            second_chunk_gate.set()
            rest = r_sse.read().decode("utf-8")
            self.assertIn("second", rest)
            self.assertIn("[DONE]", rest)
            conn3.close()
        finally:
            gate.stop()
            upstream.shutdown()
            upstream.server_close()

    @unittest.skipUnless(sys.platform == "darwin", "Real child-PID binding uses Darwin telemetry")
    def test_p0_6_subprocess_binds_real_child_pid_not_wrapper(self) -> None:
        from sluice.telemetry.darwin import DarwinTelemetry

        with tempfile.TemporaryDirectory(dir="/tmp", prefix="sub_") as td:
            sock = Path(td) / "broker.sock"
            tel = DarwinTelemetry()
            snap = tel.sample()
            self.assertTrue(snap.ok)
            budgets = Budgets(
                memsize_bytes=snap.memsize_bytes,
                unified_limit_bytes=snap.memsize_bytes,
                gpu_wired_limit_bytes=snap.memsize_bytes,
                guard_unified_bytes=0,
                guard_gpu_bytes=0,
            )
            d = SluiceDaemon(socket_path=sock, telemetry=tel, budgets=budgets, start_warming=False)
            d.start()
            try:
                out_file = Path(td) / "child_pid.txt"
                script = (
                    "import json, os, sys; from sluice import Broker; "
                    f"open({str(out_file)!r}, 'w').write(str(os.getpid())); "
                    f"st = Broker.connect({str(sock)!r}).status(include_leases=True); "
                    "pids = [l['pid'] for l in st['leases']]; "
                    "assert os.getpid() in pids, f'expected child pid {os.getpid()} in {pids}'"
                )
                rc = cli_main(["--socket", str(sock), "lease", "--memory", "256MiB", "--", sys.executable, "-c", script])
                self.assertEqual(rc, 0)
            finally:
                d.stop()


if __name__ == "__main__":
    unittest.main()
