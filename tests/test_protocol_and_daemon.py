"""Unix-socket integration, golden protocol conformance, fault-injection, and CLI tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from sluice import AdmissionDenied, Broker, Budgets, GIB, Priority, SluiceDaemon, SluiceError
from sluice.cli import main as cli_main
from sluice.telemetry.simulated import SimulatedTelemetry

FIXTURE_PATH = Path(__file__).resolve().parent.parent / "protocol" / "fixtures" / "v1_conformance.jsonl"


class TestDaemonAndProtocol(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(dir="/tmp", prefix="sl_")
        self.sock_path = Path(self._td.name) / "broker.sock"
        self.tel = SimulatedTelemetry(memsize_bytes=64 * GIB, base_used_bytes=12 * GIB, base_wired_bytes=6 * GIB)
        self.tel.register_process(os.getpid(), footprint_bytes=0)
        self.budgets = Budgets(
            memsize_bytes=64 * GIB,
            unified_limit_bytes=48 * GIB,
            gpu_wired_limit_bytes=36 * GIB,
            guard_unified_bytes=4 * GIB,
            guard_gpu_bytes=2 * GIB,
            warming_window_s=1.0,
            anti_thrash_hold_s=0.1,
        )
        self.daemon = SluiceDaemon(socket_path=self.sock_path, telemetry=self.tel, budgets=self.budgets, sampler_hz=20.0)
        self.daemon.start()

    def tearDown(self) -> None:
        self.daemon.stop()
        self._td.cleanup()

    def test_flock_singleton_blocks_second_daemon(self) -> None:
        d2 = SluiceDaemon(socket_path=self.sock_path, telemetry=self.tel, budgets=self.budgets)
        with self.assertRaises(RuntimeError):
            d2.start()

    def test_golden_v1_conformance_transcript(self) -> None:
        lines = [ln for ln in FIXTURE_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(3.0)
        s.connect(str(self.sock_path))
        f = s.makefile("rwb", buffering=0)
        lease_id = ""
        child_lease_id = ""
        try:
            for raw in lines:
                payload = raw.replace("$LEASE_ID", lease_id).replace("$CHILD_LEASE_ID", child_lease_id)
                f.write((payload + "\n").encode("utf-8"))
                resp = json.loads(f.readline().decode("utf-8"))
                req_obj = json.loads(payload)
                if req_obj.get("label") == "impossible-1tib":
                    self.assertFalse(resp["ok"])
                    self.assertEqual(resp["error"]["code"], "exceeds_budget")
                else:
                    self.assertTrue(resp["ok"], f"failed step {payload}: {resp}")
                    if "lease_id" in resp:
                        if not lease_id:
                            lease_id = resp["lease_id"]
                        elif not child_lease_id:
                            child_lease_id = resp["lease_id"]
            self.assertTrue(lease_id.startswith("L_"))
            self.assertTrue(child_lease_id.startswith("L_"))
            self.assertEqual(self.daemon.engine.status()["active_lease_count"], 0)
        finally:
            f.close()
            s.close()

    def test_hostile_frames_do_not_drop_connection_or_leases(self) -> None:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(3.0)
        s.connect(str(self.sock_path))
        f = s.makefile("rwb", buffering=0)
        try:
            f.write(b'{"v":1,"id":1,"op":"acquire","unified_bytes":1073741824,"gpu_bytes":1073741824}\n')
            r1 = json.loads(f.readline().decode("utf-8"))
            self.assertTrue(r1["ok"])
            lid = r1["lease_id"]

            # 1. Invalid UTF-8
            f.write(b"\xff\xfe\xfd\n")
            e1 = json.loads(f.readline().decode("utf-8"))
            self.assertFalse(e1["ok"])
            self.assertEqual(e1["error"]["code"], "bad_frame")

            # 2. Non-object JSON array
            f.write(b"[1,2,3]\n")
            e2 = json.loads(f.readline().decode("utf-8"))
            self.assertFalse(e2["ok"])
            self.assertEqual(e2["error"]["code"], "bad_frame")

            # 3. 5000-digit integer (Python 3.11+ int_max_str_digits DoS check)
            f.write(b'{"v":1,"id":2,"op":"status","x":' + (b"9" * 5000) + b"}\n")
            e3 = json.loads(f.readline().decode("utf-8"))
            self.assertFalse(e3["ok"])
            self.assertEqual(e3["error"]["code"], "bad_frame")

            # 4. Oversized >64 KiB frame (use sendall so unbuffered socket transmits full 70 KiB)
            s.sendall((b"x" * 70_000) + b"\n")
            e4 = json.loads(f.readline().decode("utf-8"))
            self.assertFalse(e4["ok"])
            self.assertEqual(e4["error"]["code"], "bad_frame")

            # Connection and original lease must STILL be alive!
            f.write(json.dumps({"v": 1, "id": 9, "op": "release", "lease_id": lid}).encode() + b"\n")
            r9 = json.loads(f.readline().decode("utf-8"))
            self.assertTrue(r9["ok"])
        finally:
            f.close()
            s.close()

    def test_connection_ownership_prevents_cross_client_release(self) -> None:
        with Broker.connect(self.sock_path, client_name="alice") as a, Broker.connect(self.sock_path, client_name="bob") as b:
            lease_a = a.acquire(memory="8GiB", priority="standard")
            with self.assertRaises(SluiceError) as ctx:
                b._release_id(lease_a.lease_id)
            self.assertEqual(ctx.exception.code, "lease_not_found")
            lease_a.release()

    def test_cooperative_reclaim_yield_allows_interactive_request(self) -> None:
        # Budget usable: unified = 48 - 4 - 12 = 32 GiB; gpu = 36 - 2 - 6 = 28 GiB
        bg_yielded = threading.Event()
        bg_reacquired = threading.Event()
        fg_granted = threading.Event()

        def bg_worker() -> None:
            with Broker.connect(self.sock_path, client_name="bg-embed", caps=("trim", "unwire", "yield")) as b:
                with b.lease(memory="20GiB", gpu="18GiB", priority="background", preemptible=True, wait=5.0) as l:
                    for _ in range(100):
                        if l.yield_requested:
                            bg_yielded.set()
                            l.checkpoint(backoff_s=0.1, wait=5.0)
                            bg_reacquired.set()
                            break
                        time.sleep(0.02)

        t_bg = threading.Thread(target=bg_worker, daemon=True)
        t_bg.start()
        time.sleep(0.15)  # Let background acquire 20 GiB

        # Interactive needs 20 GiB (cannot fit alongside 20 GiB in 32 GiB headroom -> triggers reclaim!)
        with Broker.connect(self.sock_path, client_name="fg-chat") as fg:
            with fg.lease(memory="20GiB", gpu="18GiB", priority="interactive", wait=5.0) as l_fg:
                fg_granted.set()
                self.assertTrue(bg_yielded.is_set())
                self.assertEqual(l_fg.apply_ceilings["mlx_wired_limit_bytes"], 18 * GIB)
                time.sleep(0.1)

        t_bg.join(timeout=5.0)
        self.assertTrue(fg_granted.is_set())
        self.assertTrue(bg_reacquired.is_set())

    def test_daemon_restart_warming_and_client_reattach(self) -> None:
        b = Broker.connect(self.sock_path, client_name="long-worker", auto_reattach=True)
        lease = b.acquire(memory="10GiB", priority="standard")
        old_id = lease.lease_id

        # Restart daemon in warming mode (epoch 2)
        self.daemon.stop()
        self.daemon = SluiceDaemon(
            socket_path=self.sock_path,
            telemetry=self.tel,
            budgets=self.budgets,
            sampler_hz=20.0,
            start_warming=True,
            epoch=2,
        )
        self.daemon.start()

        # Give client reader loop a moment to reconnect & reattach during warming
        deadline = time.monotonic() + 3.0
        reattached = False
        while time.monotonic() < deadline:
            st = self.daemon.engine.status(include_all_leases=True)
            if any(l["lease_id"] == old_id for l in st["leases"]):
                reattached = True
                break
            time.sleep(0.05)
        self.assertTrue(reattached, "client failed to auto-reattach during warming window")
        b.close()

    def test_cli_lease_status_doctor(self) -> None:
        rc_status = cli_main(["--socket", str(self.sock_path), "status", "--json"])
        self.assertEqual(rc_status, 0)

        # In SimulatedTelemetry, peer_identity returns current PID; test real child PID on Darwin in test_redteam_regressions.
        self.tel.parent_pid = lambda pid: os.getpid()  # type: ignore[method-assign]
        orig_fp = self.tel.process_footprint
        self.tel.process_footprint = lambda pid: (0, 1000, None) if pid != os.getpid() else orig_fp(pid)  # type: ignore[method-assign]

        rc_lease = cli_main([
            "--socket", str(self.sock_path),
            "lease", "--memory", "4GiB", "--priority", "batch", "--",
            sys.executable, "-c", "import os, sys; assert os.environ.get('SLUICE_SOCKET'); sys.exit(0)",
        ])
        self.assertEqual(rc_lease, 0)

        # Preserves non-zero child exit code
        rc_child = cli_main([
            "--socket", str(self.sock_path),
            "lease", "--memory", "2GiB", "--",
            sys.executable, "-c", "import sys; sys.exit(42)",
        ])
        self.assertEqual(rc_child, 42)

        # Denies oversized lease cleanly with exit code 75
        rc_deny = cli_main([
            "--socket", str(self.sock_path),
            "lease", "--memory", "40GiB", "--",
            sys.executable, "-c", "print('should not run')",
        ])
        self.assertEqual(rc_deny, 75)


if __name__ == "__main__":
    unittest.main()
