"""Property-based & edge-case tests for the Kernel-as-Witness SluiceEngine."""

from __future__ import annotations

import os
import random
import unittest

from sluice.engine import SluiceEngine
from sluice.telemetry.simulated import SimulatedTelemetry
from sluice.types import Budgets, PressureLevel, Priority, ProcessIdentity, ReclaimLevel
from sluice.units import GIB


class TestEngineInvariants(unittest.TestCase):
    def _make_engine(self, *, base_used_gib: int = 20, base_wired_gib: int = 10, warming: bool = False):
        tel = SimulatedTelemetry(
            memsize_bytes=128 * GIB,
            base_used_bytes=base_used_gib * GIB,
            base_wired_bytes=base_wired_gib * GIB,
        )
        budgets = Budgets(
            memsize_bytes=128 * GIB,
            unified_limit_bytes=96 * GIB,
            gpu_wired_limit_bytes=72 * GIB,
            guard_unified_bytes=4 * GIB,
            guard_gpu_bytes=2 * GIB,
            warming_window_s=10.0,
            disconnect_grace_s=1.5,
            anti_thrash_hold_s=5.0,
            pressure_recovery_s=5.0,
        )
        return tel, budgets, SluiceEngine(tel, budgets, start_warming=warming)

    def test_kernel_as_witness_eliminates_double_counting(self) -> None:
        tel, _, eng = self._make_engine(base_used_gib=20, base_wired_gib=10)
        tel.register_process(101, footprint_bytes=1 * GIB)
        ident = ProcessIdentity(uid=os.getuid(), pid=101, pidversion=1, start_abstime=1000)

        # Grant 30 GiB unified / 24 GiB gpu
        out1 = eng.try_acquire(
            conn_id="c1",
            client_name="llm",
            runtime="mlx",
            label="llm",
            identity=ident,
            unified_bytes=30 * GIB,
            gpu_bytes=24 * GIB,
        )
        self.assertTrue(out1.granted)
        # Before materializing: used=21 GiB, U=30 GiB -> effective=51 GiB
        hr0 = eng.headroom()
        self.assertEqual(hr0["used_unified_bytes"], 21 * GIB)
        self.assertEqual(hr0["unmaterialized_unified_bytes"], 30 * GIB)
        self.assertEqual(hr0["effective_unified_bytes"], 51 * GIB)

        # Now process actually allocates 30 GiB in RAM (24 GiB wired)
        tel.materialize(101, 30 * GIB, wired_delta_bytes=24 * GIB)
        tel.advance_s(0.5)
        eng.update_snapshot()

        # After materializing: used=51 GiB, U=0 GiB -> effective STILL 51 GiB (zero double count!)
        hr1 = eng.headroom()
        self.assertEqual(hr1["used_unified_bytes"], 51 * GIB)
        self.assertEqual(hr1["unmaterialized_unified_bytes"], 0)
        self.assertEqual(hr1["effective_unified_bytes"], 51 * GIB)
        self.assertEqual(hr1["effective_gpu_bytes"], 34 * GIB)

    def test_fail_closed_on_telemetry_failure_and_pressure(self) -> None:
        tel, _, eng = self._make_engine()
        tel.register_process(201, footprint_bytes=0)
        ident = ProcessIdentity(uid=os.getuid(), pid=201, pidversion=1, start_abstime=1000)

        # Telemetry failure -> deny
        tel.fail_sample_error = "sysctl_timeout"
        eng.update_snapshot()
        r = eng.try_acquire(conn_id="c", client_name="a", runtime="mlx", label="a", identity=ident, unified_bytes=4 * GIB)
        self.assertFalse(r.granted)
        self.assertEqual(r.error_code, "telemetry_unavailable")

        # Critical pressure -> deny even interactive
        tel.fail_sample_error = None
        tel.pressure = PressureLevel.CRITICAL
        eng.update_snapshot()
        r = eng.try_acquire(
            conn_id="c",
            client_name="a",
            runtime="mlx",
            label="a",
            identity=ident,
            unified_bytes=4 * GIB,
            priority=Priority.INTERACTIVE,
        )
        self.assertFalse(r.granted)
        self.assertEqual(r.error_code, "memory_pressure")

        # Warning pressure -> blocks background, allows interactive
        tel.pressure = PressureLevel.WARNING
        eng.update_snapshot()
        r_bg = eng.try_acquire(
            conn_id="c",
            client_name="bg",
            runtime="mlx",
            label="bg",
            identity=ident,
            unified_bytes=4 * GIB,
            priority=Priority.BACKGROUND,
        )
        r_fg = eng.try_acquire(
            conn_id="c",
            client_name="fg",
            runtime="mlx",
            label="fg",
            identity=ident,
            unified_bytes=4 * GIB,
            priority=Priority.INTERACTIVE,
        )
        self.assertFalse(r_bg.granted)
        self.assertTrue(r_fg.granted)

        # Stabilization window after pressure returns to normal
        tel.pressure = PressureLevel.NORMAL
        tel.advance_s(1.0)
        eng.update_snapshot()
        r_bg_early = eng.try_acquire(
            conn_id="c",
            client_name="bg",
            runtime="mlx",
            label="bg",
            identity=ident,
            unified_bytes=4 * GIB,
            priority=Priority.BACKGROUND,
        )
        self.assertFalse(r_bg_early.granted)
        tel.advance_s(5.0)
        eng.update_snapshot()
        r_bg_ok = eng.try_acquire(
            conn_id="c",
            client_name="bg",
            runtime="mlx",
            label="bg",
            identity=ident,
            unified_bytes=4 * GIB,
            priority=Priority.BACKGROUND,
        )
        self.assertTrue(r_bg_ok.granted)

    def test_silent_disconnect_holds_promise_until_process_exits(self) -> None:
        tel, _, eng = self._make_engine(base_used_gib=20, base_wired_gib=10)
        tel.register_process(301, footprint_bytes=0)
        ident = ProcessIdentity(uid=os.getuid(), pid=301, pidversion=1, start_abstime=1000)

        out = eng.try_acquire(
            conn_id="c301",
            client_name="worker",
            runtime="mlx",
            label="worker",
            identity=ident,
            unified_bytes=40 * GIB,
            gpu_bytes=30 * GIB,
        )
        self.assertTrue(out.granted)

        # Socket drops while process is STILL ALIVE and hasn't finished allocating
        eng.on_disconnect("c301")
        hr = eng.headroom()
        self.assertEqual(hr["unmaterialized_unified_bytes"], 40 * GIB)

        # Process exits -> capacity reconciled immediately
        tel.kill_process(301)
        hr_after = eng.headroom()
        self.assertEqual(hr_after["unmaterialized_unified_bytes"], 0)

    def test_reclaim_escalation_ladder_trim_unwire_yield_evict(self) -> None:
        tel, _, eng = self._make_engine()
        tel.register_process(401, footprint_bytes=0)
        ident = ProcessIdentity(uid=os.getuid(), pid=401, pidversion=1, start_abstime=1000)

        out = eng.try_acquire(
            conn_id="c401",
            client_name="bg-job",
            runtime="mlx",
            label="bg-job",
            identity=ident,
            unified_bytes=24 * GIB,
            gpu_bytes=20 * GIB,
            priority=Priority.BACKGROUND,
            preemptible=True,
            killable=True,
            caps=("trim", "unwire", "yield"),
        )
        self.assertTrue(out.granted)
        assert out.lease is not None

        # Step 1: trim
        c1 = eng.plan_reclaim(requester_priority=Priority.INTERACTIVE, need_unified_bytes=8 * GIB, need_gpu_bytes=8 * GIB)
        self.assertEqual(len(c1), 1)
        self.assertEqual(c1[0].level, ReclaimLevel.TRIM)
        eng.note_reclaimed(conn_id="c401", lease_id=out.lease.lease_id, level="trim", freed_est_bytes=2 * GIB)

        # Step 2: unwire
        c2 = eng.plan_reclaim(requester_priority=Priority.INTERACTIVE, need_unified_bytes=8 * GIB, need_gpu_bytes=8 * GIB)
        self.assertEqual(len(c2), 1)
        self.assertEqual(c2[0].level, ReclaimLevel.UNWIRE)
        eng.note_reclaimed(
            conn_id="c401",
            lease_id=out.lease.lease_id,
            level="unwire",
            new_gpu_limit_bytes=c2[0].target_gpu_limit_bytes,
        )

        # Step 3: yield
        c3 = eng.plan_reclaim(requester_priority=Priority.INTERACTIVE, need_unified_bytes=8 * GIB, need_gpu_bytes=8 * GIB)
        self.assertEqual(len(c3), 1)
        self.assertEqual(c3[0].level, ReclaimLevel.YIELD)

        # Step 4: evict after deadline passes
        tel.advance_s(9.0)
        c4 = eng.plan_reclaim(requester_priority=Priority.INTERACTIVE, need_unified_bytes=8 * GIB, need_gpu_bytes=8 * GIB)
        self.assertEqual(len(c4), 1)
        self.assertEqual(c4[0].level, ReclaimLevel.EVICT)

    def test_warming_window_accepts_reattach_and_blocks_new_grants(self) -> None:
        tel, _, eng = self._make_engine(warming=True)
        tel.register_process(501, footprint_bytes=12 * GIB)
        ident = ProcessIdentity(uid=os.getuid(), pid=501, pidversion=1, start_abstime=1000)

        denied = eng.try_acquire(conn_id="c1", client_name="new", runtime="mlx", label="new", identity=ident, unified_bytes=4 * GIB)
        self.assertFalse(denied.granted)
        self.assertEqual(denied.error_code, "warming")

        reatt = eng.reattach(
            conn_id="c1",
            lease_id="L_prev001",
            reattach_token="a" * 64,
            client_name="existing",
            runtime="mlx",
            label="existing",
            identity=ident,
            unified_bytes=16 * GIB,
            gpu_bytes=12 * GIB,
            priority=Priority.STANDARD,
            preemptible=False,
        )
        self.assertTrue(reatt.granted)

        tel.advance_s(11.0)
        eng.update_snapshot()
        ok = eng.try_acquire(conn_id="c2", client_name="new", runtime="mlx", label="new", identity=ident, unified_bytes=4 * GIB)
        self.assertTrue(ok.granted)

    def test_randomized_50k_transitions_never_exceed_budget(self) -> None:
        rng = random.Random(20261227)
        tel, budgets, eng = self._make_engine(base_used_gib=16, base_wired_gib=8)
        pids = list(range(1000, 1012))
        for p in pids:
            tel.register_process(p, footprint_bytes=0, pidversion=1, start_abstime=1000 + p)

        active: list[tuple[str, str, int, int, int]] = []  # (conn_id, lease_id, pid, uni, gpu)
        uni_limit = budgets.unified_limit_bytes - budgets.guard_unified_bytes
        gpu_limit = budgets.gpu_wired_limit_bytes - budgets.guard_gpu_bytes

        for step in range(50_000):
            action = rng.random()
            if action < 0.45:
                pid = rng.choice(pids)
                if not tel.processes[pid].alive:
                    tel.register_process(pid, footprint_bytes=0, pidversion=tel.processes[pid].pidversion + 1, start_abstime=50_000 + step)
                proc = tel.processes[pid]
                ident = ProcessIdentity(uid=proc.uid, pid=pid, pidversion=proc.pidversion, start_abstime=proc.start_abstime)
                req_uni = rng.randint(2, 24) * GIB
                req_gpu = rng.randint(1, req_uni // GIB) * GIB
                conn = f"conn_{pid}_{step}"
                out = eng.try_acquire(
                    conn_id=conn,
                    client_name=f"p{pid}",
                    runtime="mlx",
                    label=f"j{step}",
                    identity=ident,
                    unified_bytes=req_uni,
                    gpu_bytes=req_gpu,
                    priority=rng.choice(list(Priority)),
                )
                if out.granted:
                    assert out.lease is not None
                    active.append((conn, out.lease.lease_id, pid, req_uni, req_gpu))
                    # Independent accounting oracle (computes ground truth directly from SimulatedTelemetry + active list!)
                    snap_gt = tel.sample()
                    live_by_pid: dict[int, int] = {}
                    total_gpu_res = 0
                    for _, _, apid, auni, agpu in active:
                        live_by_pid[apid] = live_by_pid.get(apid, 0) + auni
                        total_gpu_res += agpu
                    oracle_u_uni = sum(max(0, r_u - tel.processes[apid].footprint_bytes) for apid, r_u in live_by_pid.items() if tel.processes[apid].alive)
                    oracle_eff_uni = snap_gt.used_unified_bytes + oracle_u_uni
                    self.assertLessEqual(oracle_eff_uni, uni_limit)
                    hr = eng.headroom(refresh=False)
                    self.assertLessEqual(hr["effective_unified_bytes"], uni_limit)
                    self.assertLessEqual(hr["effective_gpu_bytes"], gpu_limit)
            elif action < 0.70 and active:
                # Materialize a portion of an active lease (within declared peak)
                conn, lid, pid, uni, gpu = rng.choice(active)
                proc = tel.processes[pid]
                if proc.alive:
                    room = max(0, uni - proc.footprint_bytes)
                    if room > 0:
                        delta = min(room, rng.randint(1, 4) * GIB)
                        w_delta = min(delta, gpu)
                        tel.materialize(pid, delta, wired_delta_bytes=w_delta)
                        eng.update_snapshot()
            elif action < 0.92 and active:
                idx = rng.randrange(len(active))
                conn, lid, pid, uni, gpu = active.pop(idx)
                eng.release(conn_id=conn, lease_id=lid)
                if tel.processes[pid].alive:
                    tel.materialize(pid, -tel.processes[pid].footprint_bytes, wired_delta_bytes=-min(tel.external_wired_bytes, gpu))
                    eng.update_snapshot()
            else:
                # Sudden kill -9 of a random worker + disconnect
                if active:
                    idx = rng.randrange(len(active))
                    conn, lid, pid, uni, gpu = active.pop(idx)
                    tel.kill_process(pid)
                    eng.on_disconnect(conn)
                    active = [a for a in active if a[2] != pid]
                    eng.update_snapshot()


if __name__ == "__main__":
    unittest.main()
