"""Live macOS Darwin ctypes telemetry verification tests."""

from __future__ import annotations

import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest

from sluice.types import PressureLevel, ProcessIdentity


@unittest.skipUnless(sys.platform == "darwin", "Darwin-only ctypes telemetry tests")
class TestDarwinTelemetry(unittest.TestCase):
    def setUp(self) -> None:
        from sluice.telemetry.darwin import DarwinTelemetry

        self.tel = DarwinTelemetry()

    def test_host_sample_is_valid_and_positive(self) -> None:
        snap = self.tel.sample()
        self.assertTrue(snap.ok, f"sample failed: {snap.error}")
        self.assertGreater(snap.memsize_bytes, 4 * 1024**3)
        self.assertGreater(snap.used_unified_bytes, 0)
        self.assertLessEqual(snap.used_unified_bytes, snap.memsize_bytes)
        self.assertGreater(snap.wired_bytes, 0)
        self.assertIn(snap.pressure, (PressureLevel.NORMAL, PressureLevel.WARNING, PressureLevel.CRITICAL))
        self.assertNotEqual(snap.pressure, PressureLevel.UNKNOWN)
        self.assertTrue(len(snap.boot_session_uuid) > 0)

    def test_self_footprint_and_missing_pid_fails_explicitly(self) -> None:
        fp, start_abs, err = self.tel.process_footprint(os.getpid())
        self.assertIsNone(err)
        self.assertIsNotNone(fp)
        assert fp is not None
        self.assertGreater(fp, 1024 * 1024)
        self.assertIsNotNone(start_abs)
        self.assertGreater(start_abs or 0, 0)

        # Non-existent PID must NOT silently return 0 bytes
        fp_bad, start_bad, err_bad = self.tel.process_footprint(999_999)
        self.assertIsNone(fp_bad)
        self.assertIsNone(start_bad)
        self.assertIsNotNone(err_bad)

    def test_process_alive_respects_start_abstime(self) -> None:
        _, start_abs, _ = self.tel.process_footprint(os.getpid())
        good = ProcessIdentity(uid=os.getuid(), pid=os.getpid(), start_abstime=start_abs)
        stale = ProcessIdentity(uid=os.getuid(), pid=os.getpid(), start_abstime=(start_abs or 1) + 999999)
        self.assertTrue(self.tel.process_alive(good))
        self.assertFalse(self.tel.process_alive(stale))

    def test_parent_pid_matches_os_getppid(self) -> None:
        self.assertEqual(self.tel.parent_pid(os.getpid()), os.getppid())

    def test_peer_identity_over_unix_socket(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            sock_path = Path(td) / "peer.sock"
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(sock_path))
            srv.listen(1)
            cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                cli.connect(str(sock_path))
                conn, _ = srv.accept()
                try:
                    ident = self.tel.peer_identity(conn)
                    self.assertIsNotNone(ident)
                    assert ident is not None
                    self.assertEqual(ident.uid, os.getuid())
                    self.assertEqual(ident.pid, os.getpid())
                    self.assertIsNotNone(ident.pidversion)
                    self.assertIsNotNone(ident.start_abstime)
                finally:
                    conn.close()
            finally:
                cli.close()
                srv.close()


if __name__ == "__main__":
    unittest.main()
