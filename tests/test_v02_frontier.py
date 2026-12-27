"""End-to-end tests for uma-sluice v0.2 frontier features:
- Apple Silicon thermal-aware scheduling
- Resident-model parent-child hierarchical leases
- Ollama & llama.cpp cooperative shed adapters
- Empirical KV calibrator & O(T^2) attention materialization detector
- PrefixWall v2 allowlists, HMAC namespaces, backend matrix & render-and-assert
- Live OpenAI/Anthropic reverse-proxy `sluice gate` (SSE streaming, 503 Retry-After, cooperative reclaim, privacy 403)
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from sluice import (
    Broker,
    Budgets,
    GIB,
    GateConfig,
    MIB,
    Priority,
    PrivacyMode,
    ProfileRegistry,
    SluiceDaemon,
    SluiceEngine,
    SluiceGateServer,
    ThermalState,
    calibrate_callable,
    derive_principal_salt,
    fit_kv_samples,
    prepare_isolated_request,
    verify_template_nonce_position,
)
from sluice.adapters.llamacpp import list_slots, shed_idle_slots
from sluice.adapters.ollama import list_loaded_models, make_ollama_shed_handler, shed_model
from sluice.cli import main as cli_main
from sluice.telemetry.simulated import SimulatedTelemetry
from sluice.types import ProcessIdentity


class TestThermalAndParentChild(unittest.TestCase):
    def test_thermal_throttles_background_and_batch_not_interactive(self) -> None:
        tel = SimulatedTelemetry(memsize_bytes=64 * GIB, base_used_bytes=8 * GIB, base_wired_bytes=4 * GIB)
        tel.register_process(10, footprint_bytes=0)
        ident = ProcessIdentity(uid=os.getuid(), pid=10, pidversion=1, start_abstime=1000)
        eng = SluiceEngine(tel, Budgets.for_machine(64 * GIB))

        tel.thermal = ThermalState.SERIOUS
        eng.update_snapshot()
        r_bg = eng.try_acquire(conn_id="c", client_name="bg", runtime="mlx", label="bg", identity=ident, unified_bytes=4 * GIB, priority=Priority.BACKGROUND)
        r_batch = eng.try_acquire(conn_id="c", client_name="ba", runtime="mlx", label="ba", identity=ident, unified_bytes=4 * GIB, priority=Priority.BATCH)
        r_fg = eng.try_acquire(conn_id="c", client_name="fg", runtime="mlx", label="fg", identity=ident, unified_bytes=4 * GIB, priority=Priority.INTERACTIVE)
        self.assertFalse(r_bg.granted)
        self.assertEqual(r_bg.error_code, "thermal_pressure")
        self.assertTrue(r_batch.granted)
        self.assertTrue(r_fg.granted)

        tel.thermal = ThermalState.CRITICAL
        eng.update_snapshot()
        r_batch2 = eng.try_acquire(conn_id="c", client_name="ba2", runtime="mlx", label="ba2", identity=ident, unified_bytes=4 * GIB, priority=Priority.BATCH)
        r_fg2 = eng.try_acquire(conn_id="c", client_name="fg2", runtime="mlx", label="fg2", identity=ident, unified_bytes=4 * GIB, priority=Priority.INTERACTIVE)
        self.assertFalse(r_batch2.granted)
        self.assertTrue(r_fg2.granted)

    def test_parent_child_lease_lifetime_and_isolation(self) -> None:
        tel = SimulatedTelemetry(memsize_bytes=64 * GIB, base_used_bytes=8 * GIB, base_wired_bytes=4 * GIB)
        tel.register_process(20, footprint_bytes=0)
        tel.register_process(21, footprint_bytes=0)
        id_a = ProcessIdentity(uid=os.getuid(), pid=20, pidversion=1, start_abstime=1000)
        id_b = ProcessIdentity(uid=os.getuid(), pid=21, pidversion=1, start_abstime=1001)
        eng = SluiceEngine(tel, Budgets.for_machine(64 * GIB))

        parent = eng.try_acquire(conn_id="ca", client_name="srv", runtime="mlx", label="model-weights", identity=id_a, unified_bytes=20 * GIB)
        self.assertTrue(parent.granted and parent.lease is not None)
        pid_lid = parent.lease.lease_id

        # Foreign connection/PID MUST NOT attach a child to another owner's parent lease
        bad_child = eng.try_acquire(conn_id="cb", client_name="other", runtime="mlx", label="req", identity=id_b, unified_bytes=2 * GIB, parent_lease_id=pid_lid)
        self.assertFalse(bad_child.granted)
        self.assertEqual(bad_child.error_code, "invalid_parent_lease")

        # Same connection & PID attaches two request children
        c1 = eng.try_acquire(conn_id="ca", client_name="srv", runtime="mlx", label="req-1", identity=id_a, unified_bytes=2 * GIB, parent_lease_id=pid_lid)
        c2 = eng.try_acquire(conn_id="ca", client_name="srv", runtime="mlx", label="req-2", identity=id_a, unified_bytes=2 * GIB, parent_lease_id=pid_lid)
        self.assertTrue(c1.granted and c2.granted and c1.lease and c2.lease)

        # Releasing parent while children are active defers parent removal (weight charge stays intact!)
        self.assertTrue(eng.release(conn_id="ca", lease_id=pid_lid))
        self.assertEqual(eng.status(include_all_leases=True)["active_lease_count"], 3)
        self.assertEqual(eng.headroom()["unmaterialized_unified_bytes"], 24 * GIB)

        # Release child 1 -> parent still held
        self.assertTrue(eng.release(conn_id="ca", lease_id=c1.lease.lease_id))
        self.assertEqual(eng.status(include_all_leases=True)["active_lease_count"], 2)

        # Release last child -> deferred parent automatically releases too!
        self.assertTrue(eng.release(conn_id="ca", lease_id=c2.lease.lease_id))
        self.assertEqual(eng.status(include_all_leases=True)["active_lease_count"], 0)
        self.assertEqual(eng.headroom()["unmaterialized_unified_bytes"], 0)


class TestCalibrator(unittest.TestCase):
    def test_linear_fit_and_registry_persistence(self) -> None:
        # Exact linear curve: 256 MiB base + 131,072 B/token
        def measure(t: int) -> int:
            return 256 * MIB + 131_072 * t

        prof = calibrate_callable(measure, token_lengths=(1024, 8192, 32768), config_sha256="a" * 64, runtime="mlx", runtime_version="0.32.5")
        self.assertFalse(prof.quadratic_warning)
        self.assertAlmostEqual(prof.bytes_per_token, 131_072.0, delta=1.0)
        self.assertAlmostEqual(prof.r_squared, 1.0, places=5)
        self.assertEqual(prof.predict_bytes(32_768, overhead_fraction=0.0), 256 * MIB + 4 * GIB)

        with tempfile.TemporaryDirectory() as td:
            reg = ProfileRegistry(Path(td) / "profiles.json")
            reg.save(prof)
            loaded = reg.get(prof.profile_key)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.profile_key, prof.profile_key)

            # CLI calibrate smoke test
            cfg = Path(td) / "config.json"
            cfg.write_text('{"num_hidden_layers": 32}')
            rc = cli_main([
                "calibrate", "--config", str(cfg), "--runtime", "mlx",
                "--samples", "1024:384MiB,8192:1.25GiB,32768:4.25GiB",
                "--save", "--registry", str(Path(td) / "cli_prof.json"), "--json",
            ])
            self.assertEqual(rc, 0)

    def test_quadratic_attention_materialization_warning(self) -> None:
        # Strong O(T^2) term simulating un-fused attention matrix materialization
        samples = [
            (1024, 100 * MIB + 65_536 * 1024 + 8 * (1024**2)),
            (4096, 100 * MIB + 65_536 * 4096 + 8 * (4096**2)),
            (16384, 100 * MIB + 65_536 * 16384 + 8 * (16384**2)),
            (32768, 100 * MIB + 65_536 * 32768 + 8 * (32768**2)),
        ]
        prof = fit_kv_samples(samples, config_sha256="b" * 64, runtime="mlx", runtime_version="0.32.5")
        self.assertTrue(prof.quadratic_warning)
        self.assertGreater(prof.quadratic_coeff, 0.0)


class TestPrefixWallV2(unittest.TestCase):
    def test_allowlist_and_nested_cache_control_rejection(self) -> None:
        key = secrets.token_bytes(32)
        for bad_field in ("cache_salt", "previous_response_id", "n_keep", "n_cache_reuse", "kv_transfer_params", "id_slot", "extra_body"):
            with self.assertRaises(PermissionError):
                prepare_isolated_request(
                    path="/v1/chat/completions",
                    payload={"model": "m", "messages": [{"role": "user", "content": "hi"}], bad_field: "evil"},
                    mode=PrivacyMode.STATELESS,
                    backend_kind="omlx",
                )
        # Nested cache_control inside content block rejected
        with self.assertRaises(PermissionError):
            prepare_isolated_request(
                path="/v1/messages",
                payload={"model": "m", "max_tokens": 64, "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}]},
                mode=PrivacyMode.PRINCIPAL,
                backend_kind="vllm",
                principal="alice",
                server_key=key,
            )

    def test_hmac_principal_salts_and_backend_matrix(self) -> None:
        key = secrets.token_bytes(32)
        s_a1 = derive_principal_salt(key, "alice")
        s_a2 = derive_principal_salt(key, "alice")
        s_b = derive_principal_salt(key, "bob")
        self.assertEqual(s_a1, s_a2)
        self.assertNotEqual(s_a1, s_b)

        # vLLM uses native cache_salt without mutating prompt text!
        out_vllm, _, rec_vllm = prepare_isolated_request(
            path="/v1/chat/completions",
            payload={"model": "m", "messages": [{"role": "user", "content": "hello"}]},
            mode=PrivacyMode.PRINCIPAL,
            backend_kind="vllm",
            principal="alice",
            server_key=key,
        )
        self.assertEqual(out_vllm["cache_salt"], s_a1)
        self.assertEqual(out_vllm["messages"][0]["content"], "hello")
        self.assertEqual(rec_vllm.mechanism, "native_cache_salt_hmac")

        # oMLX stateless sets X-oMLX-Cache: off
        _, hdrs_omlx, _ = prepare_isolated_request(
            path="/v1/chat/completions",
            payload={"model": "m", "messages": [{"role": "user", "content": "hello"}]},
            mode=PrivacyMode.STATELESS,
            backend_kind="omlx",
        )
        self.assertEqual(hdrs_omlx["X-oMLX-Cache"], "off")

        # llama.cpp stateless sets cache_prompt=False
        out_lcpp, _, _ = prepare_isolated_request(
            path="/v1/chat/completions",
            payload={"model": "m", "messages": [{"role": "user", "content": "hello"}]},
            mode=PrivacyMode.STATELESS,
            backend_kind="llamacpp",
        )
        self.assertIs(out_lcpp["cache_prompt"], False)

        # Ollama fails closed for isolated/stateless
        with self.assertRaises(PermissionError):
            prepare_isolated_request(
                path="/v1/chat/completions",
                payload={"model": "m", "messages": [{"role": "user", "content": "hello"}]},
                mode=PrivacyMode.PRINCIPAL,
                backend_kind="ollama",
                principal="alice",
                server_key=key,
            )

        # mlx_lm principal mode refuses unless template_verified=True
        with self.assertRaises(PermissionError):
            prepare_isolated_request(
                path="/v1/chat/completions",
                payload={"model": "m", "messages": [{"role": "user", "content": "hello"}]},
                mode=PrivacyMode.PRINCIPAL,
                backend_kind="mlx_lm",
                principal="alice",
                server_key=key,
                template_verified=False,
            )

    def test_render_and_assert_catches_reordering_templates(self) -> None:
        # Good template: system first, then tools, then user
        def good_template(msgs, tools):
            return f"<|system|>{msgs[0]['content']}<|tools|>{json.dumps(tools)}<|user|>{msgs[1]['content']}"

        v_ok = verify_template_nonce_position(good_template)
        self.assertTrue(v_ok.passed)

        # Bad template (Llama-tools style): renders tool schema BEFORE system message!
        def tools_first_template(msgs, tools):
            return f"<|tools|>{json.dumps(tools)}<|system|>{msgs[0]['content']}<|user|>{msgs[1]['content']}"

        v_tools = verify_template_nonce_position(tools_first_template)
        self.assertFalse(v_tools.passed)

        # Bad template (Mistral style): moves system after user turn!
        def mistral_style_template(msgs, tools):
            return f"[INST]{msgs[1]['content']}\n{msgs[0]['content']}[/INST]"

        v_mistral = verify_template_nonce_position(mistral_style_template)
        self.assertFalse(v_mistral.passed)


class TestOllamaLlamaCppAndGate(unittest.TestCase):
    def test_ollama_and_llamacpp_adapters(self) -> None:
        state = {
            "ollama_models": [
                {"name": "qwen3:30b", "size": 18 * GIB, "size_vram": 18 * GIB},
                {"name": "nomic-embed", "size": 1 * GIB, "size_vram": 1 * GIB},
            ],
            "slots": [
                {"id": 0, "is_processing": True, "n_ctx": 8192, "n_past": 512},
                {"id": 1, "is_processing": False, "n_ctx": 8192, "n_past": 2048},
            ],
            "erased_slots": [],
        }

        class _MockRuntime(BaseHTTPRequestHandler):
            def log_message(self, fmt, *a):
                pass

            def do_GET(self):
                if self.path == "/api/ps":
                    body = json.dumps({"models": state["ollama_models"]}).encode()
                elif self.path == "/slots":
                    body = json.dumps(state["slots"]).encode()
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                ln = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(ln) if ln > 0 else b"{}"
                if self.path == "/api/generate":
                    req = json.loads(raw.decode())
                    if req.get("keep_alive") == 0:
                        state["ollama_models"] = [m for m in state["ollama_models"] if m["name"] != req["model"]]
                    body = b'{"done":true}'
                elif self.path.startswith("/slots/") and "action=erase" in self.path:
                    sid = int(self.path.split("/")[2].split("?")[0])
                    state["erased_slots"].append(sid)
                    body = json.dumps({"id_slot": sid, "n_erased": 2048}).encode()
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockRuntime)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{port}"
        try:
            loaded = list_loaded_models(base)
            self.assertEqual(len(loaded), 2)
            # Shed handler unloads largest non-protected model (qwen3:30b)
            handler = make_ollama_shed_handler(base, keep_models={"nomic-embed"})
            freed = handler({"need_gpu_bytes": 12 * GIB})
            self.assertEqual(freed, 18 * GIB)
            self.assertEqual([m["name"] for m in list_loaded_models(base)], ["nomic-embed"])

            # llama.cpp erases ONLY idle slot 1, leaving active slot 0 untouched
            slots = list_slots(base)
            self.assertEqual(len(slots), 2)
            rep = shed_idle_slots(base)
            self.assertEqual(rep["erased_slot_ids"], [1])
            self.assertEqual(state["erased_slots"], [1])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_live_gate_streaming_503_reclaim_and_privacy(self) -> None:
        upstream_headers_seen: list[dict[str, str]] = []

        class _MockLLM(BaseHTTPRequestHandler):
            def log_message(self, fmt, *a):
                pass

            def do_POST(self):
                ln = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(ln).decode())
                upstream_headers_seen.append(dict(self.headers.items()))
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for tok in ("hello ", "from ", "sluice"):
                        self.wfile.write(f"data: {json.dumps({'delta': tok})}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(0.02)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    out = json.dumps({"ok": True, "echo_model": body.get("model")}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _MockLLM)
        up_port = upstream.server_address[1]
        threading.Thread(target=upstream.serve_forever, daemon=True).start()

        with tempfile.TemporaryDirectory(dir="/tmp", prefix="gt_") as td:
            sock = Path(td) / "broker.sock"
            tel = SimulatedTelemetry(memsize_bytes=64 * GIB, base_used_bytes=12 * GIB, base_wired_bytes=6 * GIB)
            tel.register_process(os.getpid(), footprint_bytes=0)
            budgets = Budgets(
                memsize_bytes=64 * GIB,
                unified_limit_bytes=48 * GIB,
                gpu_wired_limit_bytes=36 * GIB,
                guard_unified_bytes=4 * GIB,
                guard_gpu_bytes=2 * GIB,
                anti_thrash_hold_s=0.05,
            )
            daemon = SluiceDaemon(socket_path=sock, telemetry=tel, budgets=budgets, sampler_hz=25.0)
            daemon.start()

            gate = SluiceGateServer(
                GateConfig(
                    upstream_url=f"http://127.0.0.1:{up_port}",
                    listen_host="127.0.0.1",
                    listen_port=0,
                    socket_path=sock,
                    request_memory_bytes=20 * GIB,
                    request_gpu_bytes=18 * GIB,
                    priority=Priority.INTERACTIVE,
                    wait_s=0.6,
                    privacy_mode=PrivacyMode.STATELESS,
                    backend_kind="omlx",
                )
            )
            gate.start()
            gate_base = f"http://127.0.0.1:{gate.port}"
            try:
                # 1. Streaming OpenAI request admitted cleanly + X-oMLX-Cache: off injected!
                req1 = Request(
                    f"{gate_base}/v1/chat/completions",
                    data=json.dumps({"model": "qwen", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req1, timeout=5.0) as r:
                    self.assertEqual(r.status, 200)
                    txt = r.read().decode("utf-8")
                    self.assertIn("sluice", txt)
                    self.assertIn("[DONE]", txt)
                self.assertEqual(upstream_headers_seen[-1].get("X-oMLX-Cache"), "off")

                # 2. Disallowed cache_salt rejected with HTTP 403 before touching upstream
                req_bad = Request(
                    f"{gate_base}/v1/chat/completions",
                    data=json.dumps({"model": "qwen", "cache_salt": "evil", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as ctx_403:
                    urlopen(req_bad, timeout=5.0)
                self.assertEqual(ctx_403.exception.code, 403)

                # 3. Non-preemptible blocker fills budget -> gate returns RFC 9110 HTTP 503 + Retry-After!
                with Broker.connect(sock, client_name="heavy-holder") as holder:
                    with holder.lease(memory="24GiB", gpu="20GiB", priority="interactive", preemptible=False):
                        # OpenAI shape
                        req_503 = Request(
                            f"{gate_base}/v1/chat/completions",
                            data=json.dumps({"model": "qwen", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with self.assertRaises(HTTPError) as ctx_oai:
                            urlopen(req_503, timeout=5.0)
                        self.assertEqual(ctx_oai.exception.code, 503)
                        self.assertIsNotNone(ctx_oai.exception.headers.get("Retry-After"))
                        self.assertIsNotNone(ctx_oai.exception.headers.get("retry-after-ms"))
                        body_oai = json.loads(ctx_oai.exception.read().decode())
                        self.assertEqual(body_oai["error"]["code"], "insufficient_unified_memory")

                        # Anthropic /v1/messages shape
                        req_ant = Request(
                            f"{gate_base}/v1/messages",
                            data=json.dumps({"model": "claude-local", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}).encode(),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with self.assertRaises(HTTPError) as ctx_ant:
                            urlopen(req_ant, timeout=5.0)
                        self.assertEqual(ctx_ant.exception.code, 503)
                        body_ant = json.loads(ctx_ant.exception.read().decode())
                        self.assertEqual(body_ant["error"]["type"], "overloaded_error")

                # 4. Preemptible background worker yields cooperatively -> interactive gate request succeeds 200!
                bg_yielded = threading.Event()

                def bg_fn() -> None:
                    with Broker.connect(sock, client_name="bg-job", caps=("trim", "unwire", "yield")) as b:
                        with b.lease(memory="20GiB", gpu="18GiB", priority="background", preemptible=True) as l:
                            for _ in range(100):
                                if l.yield_requested:
                                    bg_yielded.set()
                                    l.release()
                                    return
                                time.sleep(0.01)

                t_bg = threading.Thread(target=bg_fn, daemon=True)
                t_bg.start()
                time.sleep(0.1)

                req_reclaim = Request(
                    f"{gate_base}/v1/chat/completions",
                    data=json.dumps({"model": "qwen", "messages": [{"role": "user", "content": "urgent"}]}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req_reclaim, timeout=5.0) as r:
                    self.assertEqual(r.status, 200)
                t_bg.join(timeout=2.0)
                self.assertTrue(bg_yielded.is_set())
            finally:
                gate.stop()
                daemon.stop()
                upstream.shutdown()
                upstream.server_close()


if __name__ == "__main__":
    unittest.main()
