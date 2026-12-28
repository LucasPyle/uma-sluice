"""The 3-Process Mac Benchmark — Uncoordinated vs. Global Mutex vs. Sluice.

Demonstrates three independent AI workloads sharing one Apple Silicon Mac under
a controlled memory budget (so it is 100% safe to run without risking a host
kernel panic):
  1. Interactive LLM bursts   (high priority, 18 GiB peak, 6 Poisson-like arrivals)
  2. Background Embeddings    (low priority, 6 GiB peak, preemptible, runs continuously)
  3. Batch Image Generation   (medium priority, 12 GiB peak, preemptible between steps)

Combined simultaneous peak = 36 GiB vs. controlled budget = 28 GiB (usable = 26 GiB).

Modes:
  --mode sim    Deterministic fast simulation (works anywhere, CI-friendly)
  --mode metal  Real multi-process Apple Silicon MLX Metal GPU allocations scaled
                to a safe controlled budget (requires Apple Silicon + mlx outside sandbox)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

from sluice import Broker, Budgets, GIB, MIB, Priority, SluiceDaemon
from sluice.telemetry.simulated import SimulatedTelemetry


@dataclass
class ArmResult:
    arm: str
    mode: str
    budget_bytes: int
    peak_combined_bytes: int
    budget_overruns: int
    interactive_ttft_ms_p50: float
    interactive_ttft_ms_p95: float
    interactive_completed: int
    background_steps_completed: int
    batch_steps_completed: int
    reclaims_issued: int
    wall_time_s: float


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def run_sim_arm(arm: str) -> ArmResult:
    """Run one experimental arm under deterministic simulated 3-process contention."""
    budget = 28 * GIB
    # Interactive: 18 GiB, Batch Image: 12 GiB, Background Embed: 6 GiB -> combined = 36 GiB > 28 GiB
    fg_bytes = 18 * GIB
    batch_bytes = 12 * GIB
    bg_bytes = 6 * GIB

    t0 = time.monotonic()
    ttfts_ms: list[float] = []
    peak_seen = 0
    overruns = 0
    bg_steps = 0
    batch_steps = 0
    fg_done = 0
    reclaims = 0

    lock_metrics = threading.Lock()
    live_bytes = {"fg": 0, "batch": 0, "bg": 0}
    stop_bg = threading.Event()

    def record_usage() -> None:
        nonlocal peak_seen, overruns
        with lock_metrics:
            cur = live_bytes["fg"] + live_bytes["batch"] + live_bytes["bg"]
            if cur > peak_seen:
                peak_seen = cur
            if cur > budget:
                overruns += 1

    # Normalized work across ALL 3 arms: 6 interactive bursts + 12 batch steps + 20 background steps!
    if arm == "uncoordinated":
        def bg_fn() -> None:
            nonlocal bg_steps
            live_bytes["bg"] = bg_bytes
            for _ in range(20):
                record_usage()
                time.sleep(0.03)
                bg_steps += 1
            live_bytes["bg"] = 0

        def batch_fn() -> None:
            nonlocal batch_steps
            live_bytes["batch"] = batch_bytes
            for _ in range(12):
                record_usage()
                time.sleep(0.04)
                batch_steps += 1
            live_bytes["batch"] = 0

        tb = threading.Thread(target=bg_fn, daemon=True)
        ti = threading.Thread(target=batch_fn, daemon=True)
        tb.start()
        ti.start()
        for _ in range(6):
            time.sleep(0.06)
            arr = time.monotonic()
            live_bytes["fg"] = fg_bytes
            ttfts_ms.append((time.monotonic() - arr) * 1000.0)
            record_usage()
            time.sleep(0.04)
            live_bytes["fg"] = 0
            fg_done += 1
        ti.join()
        tb.join()

    elif arm == "global_mutex":
        # Strawman-free baseline: safe global lock serializes everything for the EXACT same workload
        mutex = threading.Lock()

        def bg_fn() -> None:
            nonlocal bg_steps
            for _ in range(20):
                with mutex:
                    live_bytes["bg"] = bg_bytes
                    record_usage()
                    time.sleep(0.03)
                    live_bytes["bg"] = 0
                    bg_steps += 1

        def batch_fn() -> None:
            nonlocal batch_steps
            for _ in range(12):
                with mutex:
                    live_bytes["batch"] = batch_bytes
                    record_usage()
                    time.sleep(0.04)
                    live_bytes["batch"] = 0
                    batch_steps += 1

        tb = threading.Thread(target=bg_fn, daemon=True)
        ti = threading.Thread(target=batch_fn, daemon=True)
        tb.start()
        ti.start()
        for _ in range(6):
            time.sleep(0.06)
            arr = time.monotonic()
            with mutex:
                ttfts_ms.append((time.monotonic() - arr) * 1000.0)
                live_bytes["fg"] = fg_bytes
                record_usage()
                time.sleep(0.04)
                live_bytes["fg"] = 0
                fg_done += 1
        ti.join()
        tb.join()

    elif arm == "sluice":
        # Real Sluice daemon + 3 independent clients over Unix socket for the EXACT same workload!
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="bench_") as td:
            sock = Path(td) / "broker.sock"
            tel = SimulatedTelemetry(memsize_bytes=64 * GIB, base_used_bytes=0, base_wired_bytes=0)
            tel.register_process(os.getpid(), footprint_bytes=0)
            budgets = Budgets(
                memsize_bytes=64 * GIB,
                unified_limit_bytes=budget,
                gpu_wired_limit_bytes=budget,
                guard_unified_bytes=0,
                guard_gpu_bytes=0,
                anti_thrash_hold_s=0.02,
            )
            daemon = SluiceDaemon(socket_path=sock, telemetry=tel, budgets=budgets, sampler_hz=40.0, start_warming=False)
            daemon.start()
            try:
                def bg_fn() -> None:
                    nonlocal bg_steps
                    with Broker.connect(sock, client_name="bg-embed", caps=("trim", "unwire", "yield")) as b:
                        with b.lease(memory=bg_bytes, gpu=bg_bytes, priority="background", preemptible=True, wait=5.0) as l:
                            live_bytes["bg"] = bg_bytes
                            for _ in range(20):
                                if l.yield_requested:
                                    live_bytes["bg"] = 0
                                    l.checkpoint(backoff_s=0.05, wait=5.0)
                                    live_bytes["bg"] = bg_bytes
                                record_usage()
                                time.sleep(0.03)
                                bg_steps += 1
                            live_bytes["bg"] = 0

                def batch_fn() -> None:
                    nonlocal batch_steps
                    with Broker.connect(sock, client_name="batch-img", caps=("trim", "unwire", "yield")) as b:
                        with b.lease(memory=batch_bytes, gpu=batch_bytes, priority="batch", preemptible=True, wait=5.0) as l:
                            live_bytes["batch"] = batch_bytes
                            for _ in range(12):
                                if l.yield_requested:
                                    live_bytes["batch"] = 0
                                    l.checkpoint(backoff_s=0.05, wait=5.0)
                                    live_bytes["batch"] = batch_bytes
                                record_usage()
                                time.sleep(0.04)
                                batch_steps += 1
                            live_bytes["batch"] = 0

                tb = threading.Thread(target=bg_fn, daemon=True)
                ti = threading.Thread(target=batch_fn, daemon=True)
                tb.start()
                ti.start()
                with Broker.connect(sock, client_name="fg-llm") as fg:
                    for _ in range(6):
                        time.sleep(0.06)
                        arr = time.monotonic()
                        with fg.lease(memory=fg_bytes, gpu=fg_bytes, priority="interactive", wait=5.0):
                            ttfts_ms.append((time.monotonic() - arr) * 1000.0)
                            live_bytes["fg"] = fg_bytes
                            record_usage()
                            time.sleep(0.04)
                            live_bytes["fg"] = 0
                            fg_done += 1
                ti.join()
                tb.join()
                reclaims = daemon.engine.status()["stats"]["reclaims_issued"]
            finally:
                daemon.stop()
    else:
        raise ValueError(f"unknown arm: {arm}")

    return ArmResult(
        arm=arm,
        mode="sim",
        budget_bytes=budget,
        peak_combined_bytes=peak_seen,
        budget_overruns=overruns,
        interactive_ttft_ms_p50=_percentile(ttfts_ms, 50),
        interactive_ttft_ms_p95=_percentile(ttfts_ms, 95),
        interactive_completed=fg_done,
        background_steps_completed=bg_steps,
        batch_steps_completed=batch_steps,
        reclaims_issued=reclaims,
        wall_time_s=round(time.monotonic() - t0, 3),
    )


def run_metal_real_demo() -> dict[str, Any]:
    """Real Apple Silicon multi-process MLX GPU allocation demo under a safe controlled budget.

    Spawns 3 independent Python child processes allocating real MLX Metal arrays:
      - interactive LLM proxy:  2.0 GiB MLX array
      - batch image proxy:      1.5 GiB MLX array (preemptible)
      - background embed proxy: 1.0 GiB MLX array (preemptible)
    Combined = 4.5 GiB against a controlled Sluice budget headroom of ~3.5 GiB above baseline.
    """
    import mlx.core as mx  # type: ignore

    from sluice.telemetry.darwin import DarwinTelemetry

    tel = DarwinTelemetry()
    base_snap = tel.sample()
    if not base_snap.ok:
        raise RuntimeError(f"Darwin telemetry failed: {base_snap.error}")

    # Safe controlled ceiling: current used + 3.5 GiB unified / current wired + 3.5 GiB gpu
    uni_cap = base_snap.used_unified_bytes + int(3.8 * GIB)
    gpu_cap = base_snap.wired_bytes + int(3.8 * GIB)
    budgets = Budgets(
        memsize_bytes=base_snap.memsize_bytes,
        unified_limit_bytes=min(uni_cap, base_snap.memsize_bytes),
        gpu_wired_limit_bytes=min(gpu_cap, uni_cap),
        guard_unified_bytes=256 * MIB,
        guard_gpu_bytes=256 * MIB,
        anti_thrash_hold_s=0.1,
    )

    worker_code = r"""
import json, os, sys, time
import mlx.core as mx
from sluice import Broker, GIB

sock = sys.argv[1]
role = sys.argv[2]
gib = float(sys.argv[3])
prio = sys.argv[4]
steps = int(sys.argv[5])
preempt = prio != "interactive"
n_floats = int((gib * GIB) // 4)
yields = 0
ttft_ms = 0.0

with Broker.connect(sock, client_name=role, runtime="mlx", caps=("trim","unwire","yield")) as b:
    t0 = time.monotonic()
    with b.lease(memory=int(gib * GIB), gpu=int(gib * GIB), priority=prio, preemptible=preempt, wait=15.0, apply="mlx") as l:
        ttft_ms = (time.monotonic() - t0) * 1000.0
        buf = mx.ones((n_floats,), dtype=mx.float32)
        mx.eval(buf)
        for _ in range(steps):
            if preempt and l.yield_requested:
                del buf
                mx.clear_cache()
                yields += 1
                l.checkpoint(backoff_s=0.15, wait=15.0)
                buf = mx.ones((n_floats,), dtype=mx.float32)
                mx.eval(buf)
            mx.eval(buf[:1024] + 1.0)
            time.sleep(0.08)
        del buf
        mx.clear_cache()
print(json.dumps({"role": role, "pid": os.getpid(), "ttft_ms": round(ttft_ms, 2), "yields": yields, "steps": steps}))
"""

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="m5_") as td:
        sock = Path(td) / "broker.sock"
        daemon = SluiceDaemon(socket_path=sock, telemetry=tel, budgets=budgets, sampler_hz=20.0)
        daemon.start()
        try:
            env = os.environ.copy()
            src_dir = str(Path(__file__).resolve().parent.parent / "src")
            env["PYTHONPATH"] = src_dir + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

            p_bg = subprocess.Popen(
                [sys.executable, "-c", worker_code, str(sock), "bg-embed", "1.0", "background", "12"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
            )
            p_batch = subprocess.Popen(
                [sys.executable, "-c", worker_code, str(sock), "batch-img", "1.5", "batch", "10"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
            )
            time.sleep(0.6)  # Let bg (1.0 GiB) + batch (1.5 GiB) both materialize on Metal GPU!

            # Now launch interactive 2.0 GiB LLM worker (1.0 + 1.5 + 2.0 = 4.5 GiB > 3.5 GiB headroom!)
            p_fg = subprocess.Popen(
                [sys.executable, "-c", worker_code, str(sock), "fg-llm", "2.0", "interactive", "5"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
            )

            results = {}
            for name, p in (("fg", p_fg), ("batch", p_batch), ("bg", p_bg)):
                out, err = p.communicate(timeout=30)
                if p.returncode != 0:
                    raise RuntimeError(f"{name} failed (rc={p.returncode}): {err}")
                results[name] = json.loads(out.strip().splitlines()[-1])

            st = daemon.engine.status(include_all_leases=True)
            import platform as _plat

            return {
                "mode": "metal",
                "platform": _plat.platform(),
                "machine": _plat.machine(),
                "mlx_version": mx.__version__,
                "machine_ram_bytes": base_snap.memsize_bytes,
                "controlled_headroom_bytes": int(3.55 * GIB),
                "workers": results,
                "broker_stats": st["stats"],
                "recent_events": st["recent_events"],
            }
        finally:
            daemon.stop()


def main() -> int:
    ap = argparse.ArgumentParser(description="Three Processes, One Mac benchmark for uma-sluice")
    ap.add_argument("--mode", choices=("sim", "metal"), default="sim")
    ap.add_argument("--out", default=None, help="Optional path to write JSON results")
    args = ap.parse_args()

    if args.mode == "sim":
        arms = [asdict(run_sim_arm(a)) for a in ("uncoordinated", "global_mutex", "sluice")]
        payload: dict[str, Any] = {"mode": "sim", "arms": arms}
        print(f"{'ARM':<16} {'PEAK GiB':>9} {'OVERRUNS':>9} {'ADMIT p50':>10} {'ADMIT p95':>10} {'BG':>4} {'BATCH':>6} {'RECLAIMS':>9} {'WALL s':>8}")
        for r in arms:
            print(
                f"{r['arm']:<16} {r['peak_combined_bytes']/GIB:>9.1f} {r['budget_overruns']:>9} "
                f"{r['interactive_ttft_ms_p50']:>8.1f}ms {r['interactive_ttft_ms_p95']:>8.1f}ms {r['background_steps_completed']:>4} "
                f"{r['batch_steps_completed']:>6} {r['reclaims_issued']:>9} {r['wall_time_s']:>8.2f}"
            )
        sluice_arm = [a for a in arms if a["arm"] == "sluice"][0]
        if sluice_arm["budget_overruns"] != 0:
            print("FAIL: sluice arm recorded budget overruns", file=sys.stderr)
            return 1
    else:
        payload = run_metal_real_demo()
        print(json.dumps(payload, indent=2))

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
