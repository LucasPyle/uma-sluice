#!/usr/bin/env python3
"""Multi-Process Apple Silicon Contention Benchmark for `uma-sluice`.

Runs 1 real OpenAI-compatible inference server + 2 real MLX Metal allocation-and-compute
stress workers concurrently on one Apple Silicon Mac against a controlled unified / GPU
wired headroom ceiling (sampled at 20 Hz via live macOS `host_statistics64()` telemetry):

  1. Interactive Foreground LLM: Real live OpenAI-compatible inference server
     (e.g., `oMLX` serving `Qwen3.6-35B-A3B-4bit-DWQ`), optionally fronted by `sluice gate`
  2. `metal_batch_stress`: Real MLX Metal allocation-and-compute stress worker
     (separate OS process, `Priority.BATCH`, preemptible)
  3. `metal_bg_stress`: Real MLX Metal allocation-and-compute stress worker
     (separate OS process, `Priority.BACKGROUND`, preemptible)

When `--include-baselines` is enabled (the default), first measures two uncontended
isolated baselines (zero background Metal stress workers running):
  - `direct_uncontended`: direct HTTP requests to `--upstream-url` (true uncontended TTFT)
  - `gate_uncontended`  : requests through `sluice gate` + `SluiceDaemon` (true proxy + lease overhead)

Then compares the exact same 3-process concurrent workload across 3 contention arms:
  - `uncoordinated`: all three processes run concurrently with zero cross-process admission control
  - `global_mutex` : coarse serial `flock` (0 overruns, priority-blind interactive starvation)
  - `sluice`       : `SluiceDaemon` + `sluice gate` + cooperative MLX reclaim (`trim -> unwire -> yield`)

Usage example (against an already-running local oMLX / llama-server / mlx_lm.server):
    PYTHONPATH=src python3 benchmarks/real_workloads.py \\
      --upstream-url http://127.0.0.1:8080 \\
      --model qwen3.6-35b-a3b-4bit-dwq \\
      --headroom-gib 7.5 \\
      --include-baselines \\
      --output benchmarks/results/real_workloads_local.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import fcntl
import json
import math
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.error
import urllib.request

from sluice import Budgets, GIB, GateConfig, Priority, SluiceDaemon, SluiceGateServer
from sluice.telemetry import TelemetryProvider
from sluice.telemetry.darwin import DarwinTelemetry

_MLX_WORKER_CODE = r"""
import fcntl, gc, json, sys, time
import mlx.core as mx

sys.path.insert(0, sys.argv[7])
from sluice import Broker, GIB, Priority

mode = sys.argv[1]       # uncoordinated | global_mutex | sluice
role = sys.argv[2]       # metal_batch_stress | metal_bg_stress
steps = int(sys.argv[3])
sock_path = sys.argv[4]
lock_path = sys.argv[5]
req_gb = float(sys.argv[6])

req_bytes = int(req_gb * GIB)
gpu_bytes = int(req_gb * GIB)
live_buffers = []

def allocate_real_work():
    n_elems = int((req_bytes * 0.85) // 4)
    chunk = max(1, n_elems // 4)
    bufs = [mx.ones((chunk,), dtype=mx.float32) * (1.0 + 0.01 * i) for i in range(4)]
    mx.eval(*bufs)
    s = mx.sum(bufs[0][:1048576] * bufs[1][:1048576])
    mx.eval(s)
    return bufs

def drop_work():
    live_buffers.clear()
    gc.collect()
    try:
        mx.clear_cache()
    except Exception:
        pass

t0 = time.monotonic()
step_ms = []
reclaim_events = 0
yields_handled = 0

if mode == "sluice":
    prio = Priority.BATCH if role == "metal_batch_stress" else Priority.BACKGROUND
    with Broker.connect(socket_path=sock_path, client_name=role, runtime="mlx") as broker:
        for i in range(steps):
            st0 = time.monotonic()
            with broker.lease(
                memory=req_bytes,
                gpu=gpu_bytes,
                priority=prio,
                preemptible=True,
                wait=60.0,
                apply="mlx",
                label=f"{role}-step-{i}",
            ) as lease:
                live_buffers = allocate_real_work()
                for _sub in range(6):
                    time.sleep(0.08)
                    x = mx.sum(live_buffers[0][:524288])
                    mx.eval(x)
                    if lease.checkpoint(on_save=drop_work, backoff_s=0.20):
                        yields_handled += 1
                        live_buffers = allocate_real_work()
                reclaim_events += len(lease.reclaim_history)
                drop_work()
            step_ms.append((time.monotonic() - st0) * 1000.0)
elif mode == "global_mutex":
    for i in range(steps):
        st0 = time.monotonic()
        with open(lock_path, "a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                live_buffers = allocate_real_work()
                for _sub in range(6):
                    time.sleep(0.08)
                    x = mx.sum(live_buffers[0][:524288])
                    mx.eval(x)
                drop_work()
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        step_ms.append((time.monotonic() - st0) * 1000.0)
else:
    for i in range(steps):
        st0 = time.monotonic()
        live_buffers = allocate_real_work()
        for _sub in range(6):
            time.sleep(0.08)
            x = mx.sum(live_buffers[0][:524288])
            mx.eval(x)
        drop_work()
        step_ms.append((time.monotonic() - st0) * 1000.0)

print(json.dumps({
    "role": role,
    "workload_kind": "mlx_metal_allocation_and_compute_stress",
    "steps": steps,
    "wall_s": round(time.monotonic() - t0, 3),
    "step_p50_ms": round(sorted(step_ms)[len(step_ms) // 2], 1),
    "reclaim_events": reclaim_events,
    "yields_handled": yields_handled,
}))
"""

DEFAULT_PROMPTS = [
    "Explain in 3 concise bullet points why Apple Silicon unified memory simplifies zero-copy GPU inference.",
    "List 3 concrete causes of KV-cache fragmentation in local LLM servers.",
    "Explain what POSIX AF_UNIX LOCAL_PEERTOKEN prevents compared to bare PID checks.",
    "Compare GQA and MLA KV-cache scaling in 3 crisp sentences.",
    "Summarize why HTTP 503 Retry-After beats silent request dropping under memory pressure.",
    "Explain why closing both HTTPResponse and HTTPConnection matters for SSE cancellation.",
    "Describe in 3 short sentences how macOS host_statistics64 reports wired versus compressed pages.",
    "Explain why sampling process footprints before host VM counters prevents double-spend races.",
    "Contrast cooperative Metal cache trimming with full process eviction in 3 bullet points.",
    "Summarize why sliding-window attention changes long-context KV memory slope.",
    "Explain how kqueue EV_EOF detects downstream TCP disconnects behind unread pipelined bytes.",
    "State 3 reasons an admission proxy should enforce a single monotonic ingress deadline.",
]


def select_prompts(num_prompts: int) -> list[str]:
    count = max(1, int(num_prompts))
    return [DEFAULT_PROMPTS[i % len(DEFAULT_PROMPTS)] for i in range(count)]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _parse_retry_delay_s(headers: Any) -> float:
    raw_ms = headers.get("retry-after-ms") if headers is not None else None
    if raw_ms is not None:
        try:
            return max(0.05, min(1.0, float(raw_ms) / 1000.0))
        except (TypeError, ValueError):
            pass
    raw_s = headers.get("Retry-After") if headers is not None else None
    if raw_s is not None:
        try:
            return max(0.05, min(1.0, float(raw_s)))
        except (TypeError, ValueError):
            pass
    return 0.25


def _stream_chat_ttft(
    url: str,
    model: str,
    prompt: str,
    *,
    disable_thinking: bool = True,
    retry_503: bool = True,
    request_deadline_s: float = 60.0,
    max_retries: int = 20,
) -> dict[str, Any]:
    """Stream one chat completion while enforcing a single shared monotonic deadline across 503 retries."""
    if not math.isfinite(request_deadline_s) or request_deadline_s <= 0:
        raise ValueError("request_deadline_s must be a positive finite number")
    payload_obj: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 96,
        "temperature": 0.2,
        "stream": True,
    }
    if disable_thinking:
        payload_obj["enable_thinking"] = False
        payload_obj["chat_template_kwargs"] = {"enable_thinking": False}
    body = json.dumps(payload_obj).encode("utf-8")
    t_start = time.monotonic()
    deadline_mono = t_start + request_deadline_s
    retries = 0
    while True:
        remaining_s = deadline_mono - time.monotonic()
        if remaining_s <= 0:
            raise TimeoutError(
                f"Interactive request exceeded shared {request_deadline_s:.2f}s deadline after {retries} HTTP 503 retries"
            )
        req = urllib.request.Request(
            f"{url.rstrip('/')}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=max(0.05, remaining_s)) as resp:
                ttft_ms = None
                chunks = 0
                for raw in resp:
                    if time.monotonic() >= deadline_mono:
                        raise TimeoutError(
                            f"Interactive stream exceeded shared {request_deadline_s:.2f}s deadline"
                        )
                    if not raw.startswith(b"data:"):
                        continue
                    payload = raw[5:].strip()
                    if not payload or payload == b"[DONE]":
                        continue
                    try:
                        obj = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    choices = obj.get("choices") or []
                    delta = choices[0].get("delta") if choices and isinstance(choices[0], dict) else {}
                    content = (delta or {}).get("content") or (delta or {}).get("reasoning_content") or ""
                    if content:
                        if ttft_ms is None:
                            ttft_ms = (time.monotonic() - t_start) * 1000.0
                        chunks += 1
                total_ms = (time.monotonic() - t_start) * 1000.0
                return {"ttft_ms": ttft_ms or total_ms, "total_ms": total_ms, "chunks": chunks, "retries": retries}
        except urllib.error.HTTPError as exc:
            try:
                _ = exc.read()
            except Exception:
                pass
            finally:
                exc.close()
            if exc.code == 503 and retry_503 and retries < max_retries:
                delay_s = _parse_retry_delay_s(exc.headers)
                rem_after = deadline_mono - time.monotonic()
                if rem_after <= 0 or delay_s >= rem_after:
                    raise TimeoutError(
                        f"Interactive request exceeded shared {request_deadline_s:.2f}s deadline waiting to retry HTTP 503"
                    ) from exc
                retries += 1
                time.sleep(delay_s)
                continue
            raise


def _percentile(xs: list[float], p: float) -> float:
    """Nearest-rank order statistic `sorted(xs)[round((p / 100) * (n - 1))]`."""
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return round(s[idx], 1)


@dataclass
class TelemetryMonitorStats:
    samples_total: int = 0
    samples_ok: int = 0
    samples_failed: int = 0
    overrun_samples: int = 0
    overrun_duration_ms: float = 0.0
    max_sample_gap_ms: float = 0.0
    samples_uni_delta: list[float] = field(default_factory=list)
    samples_wired_delta: list[float] = field(default_factory=list)

    def to_summary_dict(self, headroom_gib: float) -> dict[str, Any]:
        return {
            "peak_delta_unified_gib": round(max(self.samples_uni_delta or [0.0]), 2),
            "peak_delta_wired_gib": round(max(self.samples_wired_delta or [0.0]), 2),
            "headroom_cap_gib": headroom_gib,
            "overrun_samples": self.overrun_samples,
            "overrun_duration_ms": round(self.overrun_duration_ms, 1),
            "samples_total": self.samples_total,
            "samples_ok": self.samples_ok,
            "samples_failed": self.samples_failed,
            "max_sample_gap_ms": round(self.max_sample_gap_ms, 1),
        }


def sample_telemetry_step(
    tel: TelemetryProvider,
    *,
    base_used_unified_bytes: int,
    base_wired_bytes: int,
    headroom_gib: float,
    stats: TelemetryMonitorStats,
    prev_sample_mono: float | None,
    prev_was_overrun: bool,
    now_mono: float | None = None,
) -> tuple[float | None, bool]:
    """Process one telemetry sample, skipping failed (`not sn.ok`) snapshots without polluting deltas."""
    t_now = time.monotonic() if now_mono is None else now_mono
    sn = tel.sample()
    stats.samples_total += 1
    if not sn.ok:
        stats.samples_failed += 1
        return prev_sample_mono, prev_was_overrun

    stats.samples_ok += 1
    gap_ms = 0.0
    if prev_sample_mono is not None:
        gap_ms = max(0.0, (t_now - prev_sample_mono) * 1000.0)
        if gap_ms > stats.max_sample_gap_ms:
            stats.max_sample_gap_ms = gap_ms

    du = max(0.0, (sn.used_unified_bytes - base_used_unified_bytes) / GIB)
    dw = max(0.0, (sn.wired_bytes - base_wired_bytes) / GIB)
    stats.samples_uni_delta.append(du)
    stats.samples_wired_delta.append(dw)

    is_overrun = du > headroom_gib or dw > headroom_gib
    if is_overrun:
        stats.overrun_samples += 1
        if prev_sample_mono is not None and prev_was_overrun:
            stats.overrun_duration_ms += gap_ms
        elif gap_ms > 0.0:
            # Conservative half-interval attribution on rising edge into overrun
            stats.overrun_duration_ms += 0.5 * gap_ms
    elif prev_sample_mono is not None and prev_was_overrun and gap_ms > 0.0:
        # Conservative half-interval attribution on falling edge out of overrun
        stats.overrun_duration_ms += 0.5 * gap_ms

    return t_now, is_overrun


def _summarize_interactive_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    ttfts = [r["ttft_ms"] for r in runs]
    totals = [r["total_ms"] for r in runs]
    return {
        "interactive_requests": len(runs),
        "interactive_ttft_p50_ms": _percentile(ttfts, 50),
        "interactive_ttft_p95_ms": _percentile(ttfts, 95),
        "interactive_ttft_max_ms": round(max(ttfts or [0.0]), 1),
        "interactive_total_p50_ms": _percentile(totals, 50),
        "interactive_total_p95_ms": _percentile(totals, 95),
        "interactive_total_max_ms": round(max(totals or [0.0]), 1),
        "interactive_503_retries": sum(r["retries"] for r in runs),
    }


def _run_uncontended_baseline_arm(
    *,
    arm_name: str,
    target_url: str,
    model: str,
    prompts: list[str],
    disable_thinking: bool,
    request_deadline_s: float,
    tel: TelemetryProvider,
    base_snap: Any,
    headroom_gib: float,
) -> dict[str, Any]:
    stop_mon = threading.Event()
    mon_stats = TelemetryMonitorStats()

    def _monitor() -> None:
        prev_mono: float | None = None
        prev_over = False
        while not stop_mon.is_set():
            prev_mono, prev_over = sample_telemetry_step(
                tel,
                base_used_unified_bytes=base_snap.used_unified_bytes,
                base_wired_bytes=base_snap.wired_bytes,
                headroom_gib=headroom_gib,
                stats=mon_stats,
                prev_sample_mono=prev_mono,
                prev_was_overrun=prev_over,
            )
            stop_mon.wait(0.05)

    mon_t = threading.Thread(target=_monitor, name=f"mon-{arm_name}", daemon=True)
    mon_t.start()
    t0 = time.monotonic()
    try:
        runs = []
        for pr in prompts:
            runs.append(
                _stream_chat_ttft(
                    target_url,
                    model,
                    pr,
                    disable_thinking=disable_thinking,
                    retry_503=True,
                    request_deadline_s=request_deadline_s,
                )
            )
            time.sleep(0.10)
        wall_s = round(time.monotonic() - t0, 2)
    finally:
        stop_mon.set()
        mon_t.join(timeout=2.0)

    out = {"wall_s": wall_s}
    out.update(mon_stats.to_summary_dict(headroom_gib))
    out.update(_summarize_interactive_runs(runs))
    return out


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    tel = DarwinTelemetry()
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    prompts = select_prompts(args.num_prompts)
    disable_thinking = not args.keep_thinking

    # Warm upstream model once so steady-state baseline footprint is measured honestly
    _ = _stream_chat_ttft(
        args.upstream_url,
        args.model,
        "Say OK.",
        disable_thinking=disable_thinking,
        request_deadline_s=args.request_timeout_s,
    )
    time.sleep(1.0)
    base_snap = tel.sample()
    if not base_snap.ok:
        raise RuntimeError(f"Failed to read initial macOS telemetry baseline: {base_snap.error}")
    headroom_gib = float(args.headroom_gib)
    cap_unified = int(base_snap.used_unified_bytes + headroom_gib * GIB)
    cap_gpu = int(base_snap.wired_bytes + headroom_gib * GIB)

    n_req = len(prompts)
    results: dict[str, Any] = {
        "meta": {
            "upstream_url": args.upstream_url,
            "model": args.model,
            "workload_description": (
                "1 real OpenAI-compatible inference server + 2 real MLX Metal "
                "allocation-and-compute stress workers (metal_batch_stress, metal_bg_stress)"
            ),
            "headroom_cap_gib": headroom_gib,
            "interactive_req_gib": args.interactive_gib,
            "metal_batch_stress_req_gib": args.batch_gib,
            "metal_bg_stress_req_gib": args.bg_gib,
            "baseline_unified_gib": round(base_snap.used_unified_bytes / GIB, 2),
            "baseline_wired_gib": round(base_snap.wired_bytes / GIB, 2),
            "interactive_requests_per_arm": n_req,
            "request_deadline_s": args.request_timeout_s,
            "monitor_target_hz": 20.0,
            "percentile_definition": {
                "formula": "sorted(xs)[min(n - 1, round((p / 100.0) * (n - 1)))]",
                "n": n_req,
                "p50_zero_based_index": min(n_req - 1, int(round(0.50 * (n_req - 1)))),
                "p95_zero_based_index": min(n_req - 1, int(round(0.95 * (n_req - 1)))),
            },
        },
        "baselines": {},
        "arms": {},
    }

    with tempfile.TemporaryDirectory(prefix="sluice-real-bench-") as td:
        td_path = Path(td)
        worker_script = td_path / "mlx_worker.py"
        worker_script.write_text(_MLX_WORKER_CODE, encoding="utf-8")

        if args.include_baselines:
            direct_res = _run_uncontended_baseline_arm(
                arm_name="direct_uncontended",
                target_url=args.upstream_url,
                model=args.model,
                prompts=prompts,
                disable_thinking=disable_thinking,
                request_deadline_s=args.request_timeout_s,
                tel=tel,
                base_snap=base_snap,
                headroom_gib=headroom_gib,
            )
            results["baselines"]["direct_uncontended"] = direct_res
            time.sleep(0.5)

            base_sock = td_path / "broker_baseline.sock"
            base_broker = SluiceDaemon(
                socket_path=base_sock,
                budgets=Budgets(
                    memsize_bytes=base_snap.memsize_bytes,
                    unified_limit_bytes=min(base_snap.memsize_bytes - 4 * GIB, cap_unified),
                    gpu_wired_limit_bytes=min(base_snap.memsize_bytes - 6 * GIB, cap_gpu),
                    guard_unified_bytes=int(0.5 * GIB),
                    guard_gpu_bytes=int(0.5 * GIB),
                ),
            )
            base_broker.start()
            base_gate_port = _free_port()
            base_gate = SluiceGateServer(
                GateConfig(
                    upstream_url=args.upstream_url,
                    listen_host="127.0.0.1",
                    listen_port=base_gate_port,
                    socket_path=base_sock,
                    request_memory_bytes=int(args.interactive_gib * GIB),
                    request_gpu_bytes=int(args.interactive_gib * GIB),
                    priority=Priority.INTERACTIVE,
                    wait_s=min(30.0, args.request_timeout_s),
                    request_deadline_s=args.request_timeout_s,
                )
            )
            base_gate.start()
            try:
                gate_res = _run_uncontended_baseline_arm(
                    arm_name="gate_uncontended",
                    target_url=f"http://127.0.0.1:{base_gate_port}",
                    model=args.model,
                    prompts=prompts,
                    disable_thinking=disable_thinking,
                    request_deadline_s=args.request_timeout_s,
                    tel=tel,
                    base_snap=base_snap,
                    headroom_gib=headroom_gib,
                )
            finally:
                base_gate.stop()
                base_broker.stop()

            gate_res["proxy_overhead_ttft_p50_ms"] = round(
                gate_res["interactive_ttft_p50_ms"] - direct_res["interactive_ttft_p50_ms"],
                1,
            )
            gate_res["proxy_overhead_total_p50_ms"] = round(
                gate_res["interactive_total_p50_ms"] - direct_res["interactive_total_p50_ms"],
                1,
            )
            results["baselines"]["gate_uncontended"] = gate_res
            time.sleep(1.0)

        for arm in ("uncoordinated", "global_mutex", "sluice"):
            time.sleep(0.5)
            arm_base_snap = tel.sample()
            arm_cap_unified = int(arm_base_snap.used_unified_bytes + headroom_gib * GIB)
            arm_cap_gpu = int(arm_base_snap.wired_bytes + headroom_gib * GIB)
            sock_path = td_path / f"broker_{arm}.sock"
            lock_path = td_path / f"mutex_{arm}.lock"
            broker = None
            gate = None
            target_url = args.upstream_url

            if arm == "sluice":
                broker = SluiceDaemon(
                    socket_path=sock_path,
                    budgets=Budgets(
                        memsize_bytes=arm_base_snap.memsize_bytes,
                        unified_limit_bytes=min(arm_base_snap.memsize_bytes - 4 * GIB, arm_cap_unified),
                        gpu_wired_limit_bytes=min(arm_base_snap.memsize_bytes - 6 * GIB, arm_cap_gpu),
                        guard_unified_bytes=int(0.5 * GIB),
                        guard_gpu_bytes=int(0.5 * GIB),
                    ),
                )
                broker.start()
                gate_port = _free_port()
                gate = SluiceGateServer(
                    GateConfig(
                        upstream_url=args.upstream_url,
                        listen_host="127.0.0.1",
                        listen_port=gate_port,
                        socket_path=sock_path,
                        request_memory_bytes=int(args.interactive_gib * GIB),
                        request_gpu_bytes=int(args.interactive_gib * GIB),
                        priority=Priority.INTERACTIVE,
                        wait_s=min(30.0, args.request_timeout_s),
                        request_deadline_s=args.request_timeout_s,
                    )
                )
                gate.start()
                target_url = f"http://127.0.0.1:{gate_port}"

            stop_mon = threading.Event()
            mon_stats = TelemetryMonitorStats()

            def _monitor() -> None:
                prev_mono: float | None = None
                prev_over = False
                while not stop_mon.is_set():
                    prev_mono, prev_over = sample_telemetry_step(
                        tel,
                        base_used_unified_bytes=arm_base_snap.used_unified_bytes,
                        base_wired_bytes=arm_base_snap.wired_bytes,
                        headroom_gib=headroom_gib,
                        stats=mon_stats,
                        prev_sample_mono=prev_mono,
                        prev_was_overrun=prev_over,
                    )
                    stop_mon.wait(0.05)

            mon_t = threading.Thread(target=_monitor, name=f"mon-{arm}", daemon=True)
            mon_t.start()

            t_arm0 = time.monotonic()
            try:
                p_batch = subprocess.Popen(
                    [
                        args.mlx_python,
                        str(worker_script),
                        arm,
                        "metal_batch_stress",
                        str(args.batch_steps),
                        str(sock_path),
                        str(lock_path),
                        str(args.batch_gib),
                        src_root,
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                p_bg = subprocess.Popen(
                    [
                        args.mlx_python,
                        str(worker_script),
                        arm,
                        "metal_bg_stress",
                        str(args.bg_steps),
                        str(sock_path),
                        str(lock_path),
                        str(args.bg_gib),
                        src_root,
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                time.sleep(0.35)

                interactive_runs = []
                for pr in prompts:
                    if arm == "global_mutex":
                        t_req0 = time.monotonic()
                        with open(lock_path, "a+") as lf:
                            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                            try:
                                elapsed_lock_s = time.monotonic() - t_req0
                                rem_budget_s = args.request_timeout_s - elapsed_lock_s
                                if rem_budget_s <= 0:
                                    raise TimeoutError(
                                        f"global_mutex wait exceeded {args.request_timeout_s:.2f}s request deadline"
                                    )
                                r = _stream_chat_ttft(
                                    target_url,
                                    args.model,
                                    pr,
                                    disable_thinking=disable_thinking,
                                    retry_503=False,
                                    request_deadline_s=rem_budget_s,
                                )
                            finally:
                                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
                        lock_plus_total = (time.monotonic() - t_req0) * 1000.0
                        wait_extra = max(0.0, lock_plus_total - r["total_ms"])
                        r["ttft_ms"] += wait_extra
                        r["total_ms"] = lock_plus_total
                        interactive_runs.append(r)
                    else:
                        interactive_runs.append(
                            _stream_chat_ttft(
                                target_url,
                                args.model,
                                pr,
                                disable_thinking=disable_thinking,
                                retry_503=True,
                                request_deadline_s=args.request_timeout_s,
                            )
                        )
                    time.sleep(0.25)

                out_b, err_b = p_batch.communicate(timeout=180)
                out_g, err_g = p_bg.communicate(timeout=180)
                if p_batch.returncode != 0:
                    raise RuntimeError(f"metal_batch_stress worker failed ({arm}): {err_b}")
                if p_bg.returncode != 0:
                    raise RuntimeError(f"metal_bg_stress worker failed ({arm}): {err_g}")
                wall_s = round(time.monotonic() - t_arm0, 2)
            finally:
                stop_mon.set()
                mon_t.join(timeout=2.0)
                if gate is not None:
                    gate.stop()
                if broker is not None:
                    broker.stop()

            b_json = json.loads(out_b.strip().splitlines()[-1])
            g_json = json.loads(out_g.strip().splitlines()[-1])
            arm_summary: dict[str, Any] = {
                "wall_s": wall_s,
                "arm_baseline_unified_gib": round(arm_base_snap.used_unified_bytes / GIB, 2),
                "arm_baseline_wired_gib": round(arm_base_snap.wired_bytes / GIB, 2),
            }
            arm_summary.update(mon_stats.to_summary_dict(headroom_gib))
            arm_summary.update(_summarize_interactive_runs(interactive_runs))
            arm_summary["metal_batch_stress_worker"] = b_json
            arm_summary["metal_bg_stress_worker"] = g_json
            results["arms"][arm] = arm_summary
            time.sleep(1.5)

    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Multi-process Apple Silicon contention benchmark (1 live inference server + 2 MLX Metal stress workers)"
    )
    parser.add_argument("--upstream-url", required=True, help="Running OpenAI-compatible local server URL (e.g. http://127.0.0.1:8080)")
    parser.add_argument("--model", required=True, help="Model name served by --upstream-url")
    parser.add_argument("--mlx-python", default=sys.executable, help="Python executable with `mlx` installed")
    parser.add_argument("--headroom-gib", type=float, default=7.5, help="Controlled headroom ceiling above warmed baseline (GiB)")
    parser.add_argument("--interactive-gib", type=float, default=2.5, help="sluice gate per-request reservation (GiB)")
    parser.add_argument("--batch-gib", type=float, default=5.0, help="metal_batch_stress lease & allocation scale (GiB)")
    parser.add_argument("--bg-gib", type=float, default=3.5, help="metal_bg_stress lease & allocation scale (GiB)")
    parser.add_argument("--batch-steps", type=int, default=6)
    parser.add_argument("--bg-steps", type=int, default=8)
    parser.add_argument("--num-prompts", type=int, default=12, help="Interactive requests per arm (default: 12)")
    parser.add_argument("--request-timeout-s", type=float, default=60.0, help="Shared per-request deadline across 503 retries (s)")
    parser.add_argument(
        "--include-baselines",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Measure isolated direct_uncontended + gate_uncontended baselines before contention arms (default: enabled)",
    )
    parser.add_argument("--keep-thinking", action="store_true", help="Do not pass enable_thinking=False")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    res = run_benchmark(args)
    encoded = json.dumps(res, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
