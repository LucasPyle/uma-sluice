# uma-sluice

**Run multiple AI workloads on one Apple Silicon Mac without letting them spend the same memory twice.**

Every local AI runtime on macOS (`mlx-lm`, `oMLX`, `Ollama`, `llama.cpp`, `PyTorch MPS`, `mflux`) sizes itself against the same per-process `MTLDevice.recommendedMaxWorkingSetSize` (~75% of RAM) and none can see the others. When two or three runtimes share a Mac, they oversubscribe wired GPU memory and trigger `[METAL] Command buffer execution failed: Insufficient Memory` aborts or severe system thrashing.

**Sluice** is a zero-dependency Python stdlib daemon, SDK, and CLI for single-user Apple Silicon machines:

- **Cross-process, dual-budget admission** (`unified` + `gpu_wired`) using zero-fork macOS `ctypes` telemetry (`host_statistics64`, `proc_pid_rusage(RUSAGE_INFO_V4)`, `sysctlbyname`, `LOCAL_PEERTOKEN`, and macOS `OSThermalNotification` pressure via `notify(3)`).
- **Kernel-as-Witness accounting** — counts `used_unified + unmaterialized_promises` per kernel-verified process generation (`pid + pidversion + ri_proc_start_abstime`) with coordinated pre-host footprint sampling, independent GPU wired reservation tracking, and **1-level resident-model parent-child leases** so shared weights outlive request streams.
- **Process-wide GPU wired-budget ceilings** — sums a process's active leases and returns concrete allocator ceilings (`mx.set_wired_limit`, `mx.set_memory_limit`, `torch.mps.set_per_process_memory_fraction`) with every grant and release.
- **Cooperative reclaim ladder** — when an interactive request arrives, Sluice escalates lower-priority background workloads through `trim` (clear free Metal/MPS cache) → `unwire` (lower `mx.set_wired_limit` without evicting RAM) → `shed` (unload Ollama models via `keep_alive: 0` or erase idle `llama-server` slots) → `yield` (finish current step & checkpoint) → opt-in `--killable` `evict`, crediting only kernel-measured deltas.
- **OpenAI & Anthropic reverse-proxy gate (`sluice gate`)** — drop in front of `mlx_lm.server`, `oMLX`, `Ollama`, or `llama-server` to hold leases across true unbuffered SSE streams and return RFC 9110 `HTTP 503 Retry-After` (`retry-after-ms`) instead of crashing on Metal OOM.
- **Config-derived KV pricing + empirical calibrator (`sluice kv`, `sluice calibrate`)** — calculates GQA/SWA (including Gemma 3 patterns)/MLA/hybrid KV bytes from `config.json` and fits empirical `a + b*T` curves with $O(T^2)$ attention-materialization detection.
- **PrefixWall v2 (`sluice.privacy`, experimental)** — strict endpoint allowlists, authenticated per-principal HMAC namespace salts (`--principal-token` / `Authorization: Bearer`), backend capability matrix (`vllm`, `omlx`, `llamacpp`, fail-closed on shared `ollama`), and tokenizer **render-and-assert** verification.
- **Zero root, zero kernel extensions, zero prompt telemetry.**

---

## Quick Start

> Install from source or GitHub (not yet published to PyPI):

```bash
pip install "git+https://github.com/LucasPyle/uma-sluice.git"
# or from a local checkout:
pip install -e .
```

1. **Inspect your Mac's memory, thermal state, and wired limits:**
   ```bash
   sluice doctor
   ```

2. **Start the local daemon** (derives conservative limits from `hw.memsize` and `iogpu.wired_limit_mb`, persists a monotonic epoch counter, and enters a warming window automatically on restart):
   ```bash
   sluice serve
   ```

3. **Wrap any direct command-line workload** (`mlx_lm.generate`, `llama-cli`, PyTorch MPS scripts, `mflux`):
   ```bash
   sluice lease --memory 24GiB --priority interactive -- mlx_lm.generate --model ./model
   sluice lease --memory 12GiB --priority background --wait 60s -- python index_corpus.py
   ```
   `sluice lease` pauses the child process before `exec`, binds the lease directly to the child's kernel PID (not the wrapper), and unblocks it once the grant is confirmed. For resident server daemons like Ollama or `llama-server`, use `sluice gate` below.

4. **Watch live budgets, leases, and reclaim events (or release a stuck lease):**
   ```bash
   sluice watch
   sluice status --json
   sluice release <lease_id>
   ```

5. **Front any existing OpenAI/Anthropic server (`mlx_lm.server`, `oMLX`, `Ollama`, `llama-server`) with `sluice gate`:**
   ```bash
   sluice gate --upstream http://127.0.0.1:8080 --listen 127.0.0.1:8081 \
     --request-memory 4GiB --wait 10s --model-config path/to/config.json
   ```
   When memory is full even after cooperative reclaim, `sluice gate` returns RFC 9110 `HTTP 503 Service Unavailable` with `Retry-After` and `retry-after-ms` (and OpenAI/Anthropic-shaped error JSON) so clients back off cleanly instead of crashing the backend. In non-`shared` privacy modes, authenticate callers with `--principal-token <principal>=<token>` (client-supplied `X-Sluice-Principal` headers are stripped).

6. **Estimate or calibrate KV-cache bytes (`sluice kv`, `sluice calibrate`):**
   ```bash
   sluice kv path/to/config.json --tokens 32768 --dtype q8
   sluice calibrate --config path/to/config.json --runtime mlx \
     --samples 1024:384MiB,8192:1.25GiB,32768:4.25GiB --save
   ```

---

## Python SDK

```python
from sluice import Broker, GiB

with Broker.connect(client_name="embed-worker", runtime="mlx") as broker:
    with broker.lease(
        memory=16 * GiB,
        gpu=14 * GiB,
        priority="background",
        preemptible=True,
        wait=30,
        apply="mlx",  # applies process-wide set_wired_limit + set_memory_limit & wires trim/unwire
    ) as lease:
        for batch in batches:
            # Free live buffers inside on_save so kernel wired/footprint drops before yielding
            lease.checkpoint(on_save=drop_cached_buffers)
            embed(batch)
```

Async pipelines (`FastAPI`, `asyncio`) can use `AsyncBroker` and `AsyncLease`.

---

## Benchmark: Three Processes, One Mac

Three independent workloads running the **exact same total work** (`6` interactive bursts + `12` batch steps + `20` background steps) against one controlled budget (`28 GiB` cap vs. `36 GiB` combined peak: `18 GiB` interactive LLM + `12 GiB` batch image gen + `6 GiB` background embeddings).

### Controlled Simulation (`python benchmarks/three_processes.py --mode sim`)

| Arm | Peak Combined | Budget Overruns | Interactive Admit p50 | Interactive Admit p95 | Reclaims Issued | Wall Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `uncoordinated` | 36.0 GiB | 15 | 0.0 ms | 0.0 ms | 0 | 0.65 s |
| `global_mutex` *(serial baseline)* | 18.0 GiB | 0 | 0.0 ms | 1007.5 ms | 0 | 1.70 s |
| **`sluice`** | **24.0 GiB** | **0** | **36.0 ms** | **41.7 ms** | **36** | **1.00 s** |

`global_mutex` avoids overruns by serializing everything, but because a plain lock has no priority awareness, background and batch steps starve interactive arrivals (`1007.5 ms` p95 tail latency) and stretch total completion to `1.70 s`. Sluice achieves **0 budget overruns**, **24× lower interactive p95 wait latency** (`41.7 ms`), and **1.7× faster wall time** (`1.00 s`) by safely overlapping compatible workloads (`18 + 6 = 24 GiB <= 28 GiB`) while cooperatively yielding the `12 GiB` batch job when interactive bursts arrive.

### Real Apple Silicon Metal Run (`python benchmarks/three_processes.py --mode metal`)

Verified on `arm64` / `macOS-27.3.1-arm64` (128 GiB unified RAM, `mlx 0.32.5`) with 3 separate OS processes allocating real MLX Metal GPU arrays (`1.0 GiB` background + `1.5 GiB` batch + `2.0 GiB` interactive = `4.5 GiB` against a `3.55 GiB` controlled headroom):
- Background and batch workers acquired in `0.43 ms` and `0.39 ms` and allocated live Metal arrays.
- When the `2.0 GiB` interactive worker arrived, Sluice escalated `trim` → `unwire` → `yield` across the lower-priority workers (`6` reclaims issued). Because Sluice trusts kernel `host_statistics64()` wired-page accounting rather than optimistic client claims, interactive admission waited until macOS actually returned the freed Metal pages (`941.4 ms`), then both lower-priority workers resumed cleanly after the interactive burst finished — **0 Metal OOMs**.
- Raw machine-readable outputs live in `benchmarks/results/`.

---

## Architecture & Specifications

- **[PROTOCOL.md](PROTOCOL.md)** — Versioned NDJSON v1 wire specification over a per-user `0600` Unix stream socket (`64 KiB` frame cap, golden fixtures in `protocol/fixtures/`). Designed so Swift, Rust, and shell clients can speak directly to the daemon.
- **[THREAT_MODEL.md](THREAT_MODEL.md)** — Explicit single-UID trust boundary, fail-closed telemetry rules (including Rosetta translation fail-closed), and honest boundaries on what Sluice does and does not guarantee.

### Honest Scope & Limitations (v0.2)
- Sluice coordinates **participating** workloads and observes unmanaged apps in `used_unified` / `wire_count`, but cannot stop an unmanaged application from spiking memory mid-run.
- Allocator ceilings (`mx.set_wired_limit`, `mx.set_memory_limit`, `torch.mps.set_per_process_memory_fraction`) are **process-wide**; Sluice sums all active leases held by a process when applying ceilings.
- `mx.set_cache_limit` bounds cached *bytes*, not live Metal *buffer count* (so Sluice pairs cache caps with explicit `trim` clears and supports `cache_limit_bytes=0`).
- `checkpoint()` clears free caches, but user code must drop live tensor/buffer references inside `on_save` for kernel memory to actually drop.
- `sluice gate` rejects `Transfer-Encoding: chunked` request bodies with `HTTP 501` (explicit `Content-Length` required) and strips untrusted `X-Sluice-Principal` headers.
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
