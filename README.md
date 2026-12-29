<p align="center">
  <img src="docs/assets/social-preview.png" alt="uma-sluice — Cross-process unified memory broker and GPU wired-budget splitter for Apple Silicon" width="100%">
</p>

<p align="center">
  <a href="https://github.com/LucasPyle/uma-sluice/actions/workflows/ci.yml"><img src="https://github.com/LucasPyle/uma-sluice/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3b82f6?style=flat" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/platform-macOS%20Apple%20Silicon-111827?style=flat" alt="macOS Apple Silicon">
  <img src="https://img.shields.io/badge/dependencies-zero%20(stdlib)-0f766e?style=flat" alt="Zero Dependencies">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-475569?style=flat" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#the-problem">The Problem</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#recipes">Recipes</a> ·
  <a href="#benchmark-three-processes-one-mac">Benchmarks</a> ·
  <a href="PROTOCOL.md">Protocol</a> ·
  <a href="THREAT_MODEL.md">Threat Model</a>
</p>

---

**Run multiple AI workloads on one Apple Silicon Mac without letting them spend the same memory twice.**

## The Problem

Every local AI runtime on macOS (`mlx-lm`, `oMLX`, `Ollama`, `llama.cpp`, `PyTorch MPS`, `mflux`) sizes itself against the same per-process `MTLDevice.recommendedMaxWorkingSetSize` (~75% of RAM), and none of them can see the others.

Run an interactive coding model alongside background embeddings or batch image generation, and both processes wire GPU memory until macOS hits the wall:

```text
[METAL] Command buffer execution failed: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)
```

**`uma-sluice`** is a zero-dependency Python 3.11+ stdlib daemon, CLI, reverse-proxy gate, and SDK that coordinates unified and GPU wired memory across independent processes on a single Apple Silicon Mac — with zero root privileges, zero kernel extensions, and zero prompt telemetry.

---

## Architecture

```mermaid
flowchart LR
  subgraph Workloads ["Independent Local AI Processes"]
    A["mlx-lm / PyTorch MPS\n(Python SDK · AsyncBroker)"]
    B["Cursor / Claude Code\n→ sluice gate (HTTP/SSE)"]
    C["CLI Batch Job\n(sluice lease -- cmd)"]
    D["Ollama / llama-server\n(shed adapters)"]
  end

  subgraph Broker ["sluice serve (Single-UID 0600 AF_UNIX · NDJSON v1)"]
    E["Coordinated Dual-Budget Engine\nunified + gpu_wired · FIFO queue"]
    F["Cooperative Reclaim Ladder\ntrim → unwire → shed → yield → evict"]
    G["Process-Wide Allocator Ceilings\nmx.set_wired_limit · torch.mps fraction"]
  end

  subgraph Kernel ["macOS Kernel Telemetry (Zero-Fork ctypes)"]
    H["host_statistics64 · proc_pid_rusage(V4)\nsysctlbyname · LOCAL_PEERTOKEN · OSThermalNotification"]
  end

  A <--> E
  B <--> E
  C <--> E
  D <--> F
  E --> F
  E --> G
  H --> E
```

### What makes it different
- **Kernel-as-Witness accounting:** Samples per-process footprints strictly *before* `host_statistics64()` keyed by kernel process generation `(uid, pid, pidversion, ri_proc_start_abstime)` and tracks GPU wired reservations independently of CPU RAM growth (`effective_gpu = max(wired_bytes, W_0 + R_gpu)`).
- **Cooperative reclaim ladder:** When an interactive request arrives, Sluice escalates lower-priority workloads through `trim` → `unwire` → `shed` → `yield` → opt-in `--killable` `evict`, crediting only kernel-measured deltas.
- **Process-wide GPU ceiling splitting:** Sums active leases per process and computes concrete ceilings for MLX (`mx.set_wired_limit`, `mx.set_memory_limit`) and PyTorch MPS (`torch.mps.set_per_process_memory_fraction` against Metal's `recommendedMaxWorkingSetSize`).
- **True unbuffered SSE reverse-proxy gate (`sluice gate`):** Fronts `mlx_lm.server`, `oMLX`, `Ollama`, or `llama-server`, holds leases across token streams (`read1`), actively propagates downstream client disconnects (`kqueue`/`poll`) to cancel stalled upstream streams and release leases immediately, returns RFC 9110 `HTTP 503 Retry-After` (`retry-after-ms`) under contention, and returns `HTTP 413` immediately on impossible requests.
- **Config-derived KV pricing + empirical calibrator (`sluice kv`, `sluice calibrate`):** Prices GQA, SWA (including Gemma 3 patterns), DeepSeek MLA, and hybrid SSM caches from `config.json`, or fits empirical `a + b*T` curves with $O(T^2)$ attention-materialization detection.
- **PrefixWall v2 (`sluice.privacy`, experimental):** Strict endpoint allowlists, authenticated per-principal HMAC salts (`--principal-token` / `Authorization: Bearer`), backend capability matrix, and tokenizer `verify_template_nonce_position()`.

---

## What It Looks Like

```text
$ sluice doctor
uma-sluice doctor (0.2.3)
  Chip         : Apple M5 Max (arm64 · macOS-27.3.1-arm64)
  RAM          : 128.00 GiB (used 48.20 GiB, wired 5.44 GiB)
  Pressure     : NORMAL (thermal=NOMINAL, level_pct=91, swap=16.4 MiB)
  IOGPU wired  : system default (~75%)
  Default caps : unified 112.00 GiB (guard 4.00 GiB), gpu wired 92.16 GiB (guard 2.00 GiB)
  Socket path  : ~/Library/Application Support/uma-sluice/broker.sock (ok=True)
  Daemon live  : True

$ sluice watch
uma-sluice 0.2.3  epoch=1  state=READY  pressure=NORMAL  thermal=NOMINAL
  UNIFIED  [████████████░░░░░░░░░░░░]  54.2 GiB / 112.0 GiB  (avail 53.8 GiB, guard 4.0 GiB)
  GPU WIRE [██████████░░░░░░░░░░░░░░]  36.0 GiB /  92.2 GiB  (avail 54.2 GiB, guard 2.0 GiB)
  ACTIVE LEASES (2) · QUEUED (0) · GRANTS 42 · RECLAIMS 6
    L_6fbc1b8e  interactive  fg-llm       24.0 GiB uni  24.0 GiB gpu  pid=40885
    L_a52ea192  background   bg-embed      6.0 GiB uni   6.0 GiB gpu  pid=40881  [preemptible]
```

---

## Quick Start

Try `sluice doctor` or KV-cache estimation in one command with `uvx` (zero install, zero dependencies):

```bash
uvx --from git+https://github.com/LucasPyle/uma-sluice.git sluice doctor
uvx --from git+https://github.com/LucasPyle/uma-sluice.git sluice kv --preset qwen2.5-32b --tokens 32768 --dtype q8
```

Or install locally:

```bash
pip install "git+https://github.com/LucasPyle/uma-sluice.git"
# or from a local clone:
pip install -e .
```

Start the local daemon (derives conservative ceilings from `hw.memsize` and `iogpu.wired_limit_mb`, persists a monotonic `broker.epoch`, and enters a warming window automatically on restart):

```bash
sluice serve
```

Inspect your Mac or watch live leases and reclaim events in a second terminal:

```bash
sluice doctor
sluice watch
```

---

## Recipes

### 1. Gate an existing OpenAI, Anthropic, Ollama, or `llama-server` backend
Drop `sluice gate` in front of your local inference server so Cursor, Claude Code, or local agents back off cleanly on `HTTP 503 Retry-After` instead of triggering Metal OOMs:

```bash
sluice gate \
  --upstream http://127.0.0.1:8080 \
  --listen 127.0.0.1:8081 \
  --request-memory 4GiB \
  --wait 10s \
  --model-config path/to/config.json
```

In `shared` mode, `sluice gate` admits OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`), Anthropic (`/v1/messages`), native Ollama (`/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`), and llama-server (`/completion`, `/infill`, `/v1/rerank`), propagating downstream aborts cleanly to cancel stalled upstream generations and release broker leases immediately (pass `--request-deadline <sec>` for an absolute end-to-end deadline, or `--no-cancel-on-client-eof` if serving TCP half-close clients). In experimental `principal` / `stateless` modes, pass `--principal-token alice=secret` and authenticate with `Authorization: Bearer` (client `X-Sluice-Principal` headers are stripped).

### 2. Wrap a direct CLI workload (`mlx_lm.generate`, `llama-cli`, `mflux`, Python scripts)

```bash
sluice lease --memory 24GiB --priority interactive -- mlx_lm.generate --model ./model
sluice lease --memory 12GiB --priority background --wait 60s -- python index_corpus.py
```

`sluice lease` pauses the child before `exec`, binds the lease directly to the child's kernel PID (not the wrapper), forwards `SIGTERM`/`SIGINT`/`SIGHUP`, and unblocks execution once granted. For resident server daemons like Ollama, use `sluice gate` + `sluice.adapters.ollama`.

### 3. Coordinate Python MLX / PyTorch MPS workers via SDK

```python
from sluice import Broker, GiB

with Broker.connect(client_name="embed-worker", runtime="mlx") as broker:
    with broker.lease(
        memory=16 * GiB,
        gpu=14 * GiB,
        priority="background",
        preemptible=True,
        wait=30,
        apply="mlx",  # applies process-wide set_wired_limit + set_memory_limit & trim/unwire handlers
    ) as lease:
        for batch in batches:
            # Drop live tensor references in on_save so kernel wired/footprint actually falls
            lease.checkpoint(on_save=drop_cached_buffers)
            embed(batch)
```

Async pipelines (`FastAPI`, `asyncio`) can use `AsyncBroker` and `AsyncLease`.

### 4. Price or empirically calibrate KV-cache memory

```bash
# Instant estimate from built-in presets (no download required):
sluice kv --preset qwen2.5-32b --tokens 32768 --dtype q8
sluice kv --list-presets

# Or from any local Hugging Face config.json + empirical calibration:
sluice kv path/to/config.json --tokens 32768 --dtype q8
sluice calibrate --config path/to/config.json --runtime mlx \
  --samples 1024:384MiB,8192:1.25GiB,32768:4.25GiB --save
```

Load a saved profile directly into `sluice gate` with `--calibrated-profile <profile_key>`.

---

## Benchmark: Three Processes, One Mac

### Live Multi-Process Apple M5 Max Contention (`1` Live `oMLX` Server + `2` MLX Metal Stress Workers)

Three real OS processes sharing one Apple M5 Max (`128 GiB` unified RAM) against a controlled `7.5 GiB` unified/wired headroom ceiling above each arm's quiet baseline (`0.5 GiB` guard), sampled at `20 Hz` via `host_statistics64()` (`0` failed samples across `1,738` total telemetry polls; max sample gap `57.3 ms`):
1. **Interactive Foreground LLM (real inference):** Live `oMLX` serving `Qwen3.6-35B-A3B-4bit-DWQ` (`12` streaming chat completions per arm, `96` tokens each) fronted by `sluice gate` (`2.5 GiB` reservation).
2. **Batch MLX Metal Stress Worker:** Separate OS process running `6` multi-step Metal allocation-and-compute iterations (`5.0 GiB` lease, `85%` realized allocation, `Priority.BATCH`, preemptible).
3. **Background MLX Metal Stress Worker:** Separate OS process running `8` multi-step Metal allocation-and-compute iterations (`3.5 GiB` lease, `85%` realized allocation, `Priority.BACKGROUND`, preemptible).

*(Note: the two background processes are real MLX Metal allocation-and-compute stress workers rather than separate inference engines; "0 observed over-cap" means zero `20 Hz` telemetry samples exceeded the `7.5 GiB` ceiling.)*

<p align="center">
  <img src="docs/assets/real-workloads-benchmark.png" alt="uma-sluice live multi-process contention benchmark on Apple M5 Max" width="100%">
</p>

| Arm *(n=12 req/arm)* | Peak Wired Delta *(7.5 GiB Cap)* | Observed Over-Cap Samples | Live TTFT p50 | Live TTFT p95 | Full-Response p95 | Reclaims / Yields | Total Wall Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `direct_uncontended` *(isolated baseline)* | 0.15 GiB | 0 *(0.0 s)* | 80.3 ms | 86.9 ms | 1,259.0 ms | — | 15.70 s |
| `gate_uncontended` *(isolated proxy)* | 0.18 GiB | 0 *(0.0 s)* | 79.0 ms | 83.7 ms | 1,275.2 ms | — | 15.93 s |
| `uncoordinated` *(contended)* | 8.35 GiB *(over cap)* | **72** *(**3.80 s**)* | 77.5 ms | 82.2 ms | 1,256.3 ms | 0 / 0 | 17.86 s |
| `global_mutex` *(serial lock)* | 7.32 GiB | 0 *(0.0 s)* | 1,029.3 ms | 1,060.0 ms | 2,116.8 ms | 0 / 0 | 23.80 s |
| **`uma-sluice` (`v0.2.3`)** | **4.52 GiB** *(**-46%**)* | **0** *(**0.0 s**)* | **85.1 ms** | **93.0 ms** | **1,317.6 ms** | **26 / 4** | **18.34 s** *(**-22.9%**)* |

- **Negligible proxy overhead:** `gate_uncontended` vs. `direct_uncontended` measured `-1.3 ms` TTFT p50 / `+1.4 ms` total p50 (within measurement noise).
- **`uncoordinated`** blew through the `7.5 GiB` controlled ceiling (`8.42 GiB` unified / `8.35 GiB` wired peak), spending **`3.80 s`** (`72` samples) continuously over cap.
- **`global_mutex`** prevented over-cap excursions by serializing everything, but starved live `Qwen3.6-35B-A3B` requests to **`1,029.3 ms` p50 / `1,060.0 ms` p95 TTFT** (`2,116.8 ms` full-response p95) and stretched total wall time to **`23.80 s`**.
- **`uma-sluice`** held **0 observed over-cap samples** at **`4.52 GiB` peak wired delta (`-46%`)**, delivered **`85.1 ms` p50 / `93.0 ms` p95 TTFT** (**12.1× / 11.4× faster** than `global_mutex`, within **`+4.8 ms` / `+6.1 ms`** of the isolated `direct_uncontended` baseline), and finished in **`18.34 s`** (**`-22.9%`** faster makespan than `global_mutex` and within `0.48 s` of reckless `uncoordinated`) via `26` cooperative reclaim events (`4` clean `checkpoint()` yields, `0` HTTP 503 retries).

Reproduce against your own local OpenAI-compatible server with [`benchmarks/real_workloads.py`](benchmarks/real_workloads.py); raw machine-readable measurements live in [`benchmarks/results/m5_max_real_workloads.json`](benchmarks/results/m5_max_real_workloads.json).

### Controlled Simulation (`python benchmarks/three_processes.py --mode sim`)

Three workloads running the exact same total work (`6` interactive bursts + `12` batch steps + `20` background steps) against a `28 GiB` budget (`36 GiB` combined peak: `18 GiB` interactive + `12 GiB` batch + `6 GiB` background):

| Arm | Peak Combined | Budget Overruns | Interactive Admit p50 | Interactive Admit p95 | Reclaims Issued | Wall Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `uncoordinated` | 36.0 GiB | 15 | 0.0 ms | 0.0 ms | 0 | 0.65 s |
| `global_mutex` *(serial baseline)* | 18.0 GiB | 0 | 0.0 ms | 1007.5 ms | 0 | 1.70 s |
| **`sluice`** | **24.0 GiB** | **0** | **36.0 ms** | **41.7 ms** | **36** | **1.00 s** |

### Synthetic Metal Reclaim Verification (`python benchmarks/three_processes.py --mode metal`)

Verified on `arm64` / `macOS-27.3.1-arm64` (`128 GiB` unified RAM, `mlx 0.32.5`) with 3 separate OS processes allocating MLX Metal GPU arrays (`1.0 GiB` background + `1.5 GiB` batch + `2.0 GiB` interactive = `4.5 GiB` against `3.55 GiB` controlled headroom): Sluice escalated `trim` → `unwire` → `yield` (`6` reclaims), waited for macOS `host_statistics64()` wired-page drop (`941.4 ms`), then resumed both lower-priority workers with **0 Metal OOMs**. Raw artifacts live in [`benchmarks/results/`](benchmarks/results/).

---

## Specifications & Honest Scope

- **[PROTOCOL.md](PROTOCOL.md)** — Versioned NDJSON v1 wire spec (`64 KiB` cap, signed 64-bit bounds, golden fixtures in `protocol/fixtures/v1_conformance.jsonl`) for Swift, Rust, and shell clients.
- **[THREAT_MODEL.md](THREAT_MODEL.md)** — Single-UID trust boundary, `sluice gate` HTTP hardening, fail-closed rules, and explicit non-guarantees.
- **[CHANGELOG.md](CHANGELOG.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** · **[SECURITY.md](SECURITY.md)**

### Honest Scope & Limitations (v0.2)
- Sluice coordinates **participating** workloads and observes unmanaged apps in `used_unified` / `wired_bytes`, but cannot stop an unmanaged application from spiking memory mid-run.
- Allocator ceilings (`mx.set_wired_limit`, `mx.set_memory_limit`, `torch.mps.set_per_process_memory_fraction`) are **process-wide**; Sluice sums all active leases held by a process when applying ceilings.
- `mx.set_cache_limit` bounds cached *bytes*, not live Metal *buffer count* (so Sluice pairs cache caps with explicit `trim` clears and supports `cache_limit_bytes=0`).
- `checkpoint()` clears free caches, but user code must drop live tensor/buffer references inside `on_save` for kernel memory to actually drop.
- `sluice gate` holds per-request leases on its own PID (so size `--request-memory` as the incremental per-request KV delta, not full resident model weights) and rejects `Transfer-Encoding: chunked` request bodies with `HTTP 501`.
- PrefixWall v2 (`sluice.privacy`) is **experimental**: it prevents cross-principal prefix-cache hits on verified backends and render-checked templates, but does not eliminate batching contention or eviction Prime+Probe timing channels.
- Native Swift/Rust SDK bindings and phase-aware scheduling (load vs. prefill vs. decode) are on the v0.3 roadmap.

---

## Development & Testing

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 benchmarks/three_processes.py --mode sim
```

## License

MIT — see [LICENSE](LICENSE).
