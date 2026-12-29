"""Tests for named memory pools, capability slot semaphores, and daemon_id lease tags."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import threading
import time
import unittest

from sluice.client import Broker
from sluice.daemon import SluiceDaemon
from sluice.engine import SluiceEngine
from sluice.telemetry.simulated import SimProcess, SimulatedTelemetry
from sluice.types import AdmissionDenied, Budgets, Priority, ProcessIdentity


GB = 1_000_000_000


class PoolsSlotsAndDaemonIdTests(unittest.TestCase):
    def _make_engine(self) -> tuple[SluiceEngine, SimulatedTelemetry, ProcessIdentity]:
        tel = SimulatedTelemetry(memsize_bytes=128 * GB, base_used_bytes=10 * GB, base_wired_bytes=4 * GB)
        ident = ProcessIdentity(uid=os.getuid(), pid=os.getpid(), start_abstime=100)
        tel.processes[ident.pid] = SimProcess(uid=ident.uid, pid=ident.pid, start_abstime=100, footprint_bytes=1 * GB)
        budgets = Budgets(
            memsize_bytes=128 * GB,
            unified_limit_bytes=96 * GB,
            gpu_wired_limit_bytes=84 * GB,
            guard_unified_bytes=4 * GB,
            guard_gpu_bytes=2 * GB,
            pool_limits_bytes={"seat_one": 32 * GB, "shared": 30 * GB},
            combined_pool_limit_bytes=62 * GB,
            slot_limits={"heavy_gpu": 1},
        )
        return SluiceEngine(tel, budgets), tel, ident

    def test_named_pools_and_combined_pool_ceilings(self) -> None:
        eng, _tel, ident = self._make_engine()
        # Seat One residency takes 26 GB in seat_one pool (<=32 GB)
        r1 = eng.try_acquire(
            conn_id="c1",
            client_name="seat-one",
            runtime="omlx",
            label="muse-residency",
            identity=ident,
            unified_bytes=26 * GB,
            gpu_bytes=24 * GB,
            priority=Priority.INTERACTIVE,
            pool="seat_one",
            daemon_id="omlx_seat_one",
        )
        self.assertTrue(r1.granted)
        assert r1.lease is not None
        self.assertEqual(r1.lease.pool, "seat_one")
        self.assertEqual(r1.lease.daemon_id, "omlx_seat_one")

        # 7 GB more in seat_one exceeds 32 GB pool cap (26 + 7 = 33 > 32)
        r_over = eng.try_acquire(
            conn_id="c1",
            client_name="seat-one",
            runtime="omlx",
            label="overflow",
            identity=ident,
            unified_bytes=7 * GB,
            pool="seat_one",
            daemon_id="omlx_seat_one",
        )
        self.assertFalse(r_over.granted)
        self.assertEqual(r_over.error_code, "insufficient_memory")
        self.assertEqual(r_over.detail["pool"], "seat_one")

        # Unknown pool fails closed
        r_unk = eng.try_acquire(
            conn_id="c1",
            client_name="seat-one",
            runtime="omlx",
            label="bad-pool",
            identity=ident,
            unified_bytes=1 * GB,
            pool="mystery",
        )
        self.assertFalse(r_unk.granted)
        self.assertEqual(r_unk.error_code, "invalid_request")

        # Shared pool takes 20 GB (<=30 GB, combined 46 GB <= 62 GB)
        r2 = eng.try_acquire(
            conn_id="c2",
            client_name="shared",
            runtime="omlx",
            label="inkling",
            identity=ident,
            unified_bytes=20 * GB,
            pool="shared",
            daemon_id="omlx_primary",
        )
        self.assertTrue(r2.granted)
        st = eng.status(include_all_leases=True)
        self.assertEqual(st["pools"]["seat_one"]["used_bytes"], 26 * GB)
        self.assertEqual(st["pools"]["shared"]["used_bytes"], 20 * GB)
        self.assertEqual(st["leases"][0]["daemon_id"], "omlx_seat_one")

    def test_capability_slot_semaphore_same_model_group_vs_distinct_group(self) -> None:
        eng, _tel, ident = self._make_engine()
        # Residency lease consumes pool memory WITHOUT occupying heavy_gpu slot
        res = eng.try_acquire(
            conn_id="c1",
            client_name="seat-one",
            runtime="omlx",
            label="muse-residency",
            identity=ident,
            unified_bytes=24 * GB,
            pool="seat_one",
            daemon_id="omlx_seat_one",
        )
        self.assertTrue(res.granted)

        # Up to 4 concurrent same-model streams on :8851 share the single heavy_gpu group
        shared_leases = []
        for i in range(4):
            out = eng.try_acquire(
                conn_id="c2",
                client_name="ingest",
                runtime="omlx",
                label=f"inkling-{i}",
                identity=ident,
                unified_bytes=1 * GB,
                pool="shared",
                daemon_id="omlx_primary",
                slot_kind="heavy_gpu",
                slot_group="model:inkling-2-mini",
                slot_group_concurrency=4,
            )
            self.assertTrue(out.granted, f"Stream {i} should share heavy_gpu group")
            assert out.lease is not None
            shared_leases.append(out.lease.lease_id)

        # 5th stream on same model hits concurrency cap
        r5 = eng.try_acquire(
            conn_id="c2",
            client_name="ingest",
            runtime="omlx",
            label="inkling-5",
            identity=ident,
            unified_bytes=1 * GB,
            pool="shared",
            slot_kind="heavy_gpu",
            slot_group="model:inkling-2-mini",
            slot_group_concurrency=4,
        )
        self.assertFalse(r5.granted)
        self.assertEqual(r5.error_code, "slot_busy")

        # Distinct heavy model group (Seat One) is denied while inkling holds the heavy_gpu slot
        r_seat = eng.try_acquire(
            conn_id="c1",
            client_name="seat-one",
            runtime="omlx",
            label="muse-turn",
            identity=ident,
            unified_bytes=1 * GB,
            pool="seat_one",
            daemon_id="omlx_seat_one",
            slot_kind="heavy_gpu",
            slot_group="model:muse-glimmer",
            slot_group_concurrency=1,
        )
        self.assertFalse(r_seat.granted)
        self.assertEqual(r_seat.error_code, "slot_busy")

        # Release all 4 inkling streams -> Seat One immediately acquires heavy_gpu with concurrency=1
        for lid in shared_leases:
            ok, _ = eng.release(conn_id="c2", lease_id=lid)
            self.assertTrue(ok)

        r_seat_ok = eng.try_acquire(
            conn_id="c1",
            client_name="seat-one",
            runtime="omlx",
            label="muse-turn",
            identity=ident,
            unified_bytes=1 * GB,
            pool="seat_one",
            daemon_id="omlx_seat_one",
            slot_kind="heavy_gpu",
            slot_group="model:muse-glimmer",
            slot_group_concurrency=1,
        )
        self.assertTrue(r_seat_ok.granted)

        # Second concurrent Seat One turn denied (slot_group_concurrency=1)
        r_seat_2 = eng.try_acquire(
            conn_id="c1",
            client_name="seat-one",
            runtime="omlx",
            label="muse-turn-2",
            identity=ident,
            unified_bytes=1 * GB,
            pool="seat_one",
            slot_kind="heavy_gpu",
            slot_group="model:muse-glimmer",
            slot_group_concurrency=1,
        )
        self.assertFalse(r_seat_2.granted)
        self.assertEqual(r_seat_2.error_code, "slot_busy")

    def test_daemon_socket_roundtrip_wait_queue_and_reattach(self) -> None:
        tel = SimulatedTelemetry(memsize_bytes=128 * GB, base_used_bytes=10 * GB, base_wired_bytes=4 * GB)
        tel.processes[os.getpid()] = SimProcess(uid=os.getuid(), pid=os.getpid(), start_abstime=100, footprint_bytes=1 * GB)
        budgets = Budgets(
            memsize_bytes=128 * GB,
            unified_limit_bytes=96 * GB,
            gpu_wired_limit_bytes=84 * GB,
            guard_unified_bytes=4 * GB,
            guard_gpu_bytes=2 * GB,
            pool_limits_bytes={"seat_one": 32 * GB, "shared": 30 * GB},
            combined_pool_limit_bytes=62 * GB,
            slot_limits={"heavy_gpu": 1},
        )
        with tempfile.TemporaryDirectory(prefix="slc-", dir="/tmp") as tmp:
            sock_path = Path(tmp) / "b.sock"
            daemon = SluiceDaemon(socket_path=sock_path, telemetry=tel, budgets=budgets, start_warming=False)
            daemon.start()
            try:
                b1 = Broker.connect(sock_path, client_name="seat-one", runtime="omlx")
                b2 = Broker.connect(sock_path, client_name="shared", runtime="omlx")
                try:
                    l1 = b1.acquire(
                        memory=2 * GB,
                        pool="seat_one",
                        daemon_id="omlx_seat_one",
                        slot_kind="heavy_gpu",
                        slot_group="model:muse",
                        slot_group_concurrency=1,
                    )
                    # Immediate acquire for different model fails with AdmissionDenied(slot_busy)
                    with self.assertRaises(AdmissionDenied) as ctx:
                        b2.acquire(
                            memory=2 * GB,
                            pool="shared",
                            daemon_id="omlx_primary",
                            slot_kind="heavy_gpu",
                            slot_group="model:inkling",
                            slot_group_concurrency=4,
                            wait=0.0,
                        )
                    self.assertEqual(ctx.exception.code, "slot_busy")

                    # Queued waiter wakes up as soon as l1 releases
                    def _release_soon() -> None:
                        time.sleep(0.15)
                        l1.release()

                    threading.Thread(target=_release_soon, daemon=True).start()
                    l2 = b2.acquire(
                        memory=2 * GB,
                        pool="shared",
                        daemon_id="omlx_primary",
                        slot_kind="heavy_gpu",
                        slot_group="model:inkling",
                        slot_group_concurrency=4,
                        wait=2.0,
                    )
                    st = b2.status(include_leases=True)
                    self.assertEqual(st["slots"]["heavy_gpu"]["active_groups"], 1)
                    self.assertEqual(st["leases"][0]["daemon_id"], "omlx_primary")
                    l2.release()
                finally:
                    b1.close()
                    b2.close()
            finally:
                daemon.stop()


if __name__ == "__main__":
    unittest.main()
