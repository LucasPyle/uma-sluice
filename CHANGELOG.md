# Changelog

All notable changes to `uma-sluice` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.3] — 2026-12-28

### Fixed
- **Footprint-attributed GPU wired accounting (`src/sluice/engine.py`):** Bounded host `wired_bytes` growth credited against outstanding managed GPU reservations by the measured physical footprint growth (`sum_m_gpu_gens`) of active GPU-holding process generations, preventing unrelated external process wired-memory spikes from implicitly erasing managed GPU promises.
- **Monotonic reclaim ladder progression (`src/sluice/engine.py`):** Ranked reclaim actions canonically (`trim < unwire < shed < yield < evict`) so shifting deficits (e.g., GPU wired deficit clearing while unified deficit remains) always advance monotonically instead of restarting at `trim`.
- **Single absolute ingress deadline (`src/sluice/gate.py`):** Established `request_deadline_s` at HTTP ingress and threaded the remaining budget across request-body reading, broker admission wait, upstream streaming, and downstream writes so `wait_s` and `request_deadline_s` never stack.

### Added
- **Live multi-process Apple M5 Max contention benchmark (`benchmarks/real_workloads.py`, `benchmarks/results/m5_max_real_workloads.json`, `docs/assets/real-workloads-benchmark.png`):** Pairs a live OpenAI-compatible inference server (`oMLX` serving `Qwen3.6-35B-A3B-4bit-DWQ` through `sluice gate`, `n=12` requests/arm + isolated `direct_uncontended` and `gate_uncontended` baselines) against two real MLX Metal allocation-and-compute stress workers under `20 Hz` `host_statistics64()` kernel monitoring.

## [0.2.2] — 2026-12-28

### Fixed
- `sluice gate` now actively propagates downstream client disconnects while waiting on upstream response headers (`conn.getresponse()`) or stalled/streaming SSE chunks (`resp.read1()`), closing the upstream connection and releasing the broker memory lease immediately instead of blocking until the next upstream write. Prompt mid-stream cancellation is guaranteed on dedicated-connection streams and supported via OS-level hangup flags (`kqueue` `KQ_EV_EOF` on macOS/BSD, `poll` `POLLRDHUP | POLLHUP` on Linux) even when unread HTTP/1.1 pipelined bytes remain in the receive buffer, with a bounded 50 ms degraded polling fallback (`degraded_poll_fallbacks` stat) if selector registration fails.
- `sluice gate` now strictly closes `resp.close()` before `conn.close()` in `_proxy_pass_through`, ensuring `Connection: close` upstream responses (where `http.client.HTTPConnection` detaches `conn.sock` onto `HTTPResponse.fp`) immediately emit TCP `FIN` rather than staying open until garbage collection.
- `sluice gate` now normalizes identical repeated `Content-Length` headers per RFC 9110, rejects conflicting/malformed `Content-Length` responses with `HTTP 502` + `Connection: close`, and verifies fixed `Content-Length` upstream completion against forwarded byte counts: premature upstream EOF with bytes still outstanding increments `errors` and forces `close_connection = True` so downstream HTTP/1.1 keep-alive connections never hang waiting for missing bytes.
- Documented the TCP half-close (`shutdown(SHUT_WR)`) streaming cancellation contract and per-read inactivity timeout (`upstream_timeout_s`), and added `GateConfig.cancel_on_client_eof` (`--no-cancel-on-client-eof`), end-to-end `GateConfig.request_deadline_s` (`--request-deadline`, bounding upstream reads AND downstream header/body writes), and `client_aborts` / `degraded_poll_fallbacks` counters on `SluiceGateServer.stats` and `/sluice/health`.

## [0.2.1] — 2026-12-27

### Added
- `sluice doctor` now reports the exact Apple Silicon chip brand (`machdep.cpu.brand_string`) and auto-derived default `sluice serve` unified/GPU ceilings in both text and `--json` output.
- `sluice kv --preset <name>` and `sluice kv --list-presets` with built-in reference architecture presets (`llama-3.1-8b`, `llama-3.3-70b`, `qwen2.5-32b`, `qwen2.5-72b`, `gemma-3-27b`, `deepseek-r1-671b`) for zero-download KV-cache estimation.
- Zero-install `uvx` trial commands in `README.md`.

## [0.2.0] — 2026-12-27

Initial public release.

### Core Broker & Telemetry
- Cross-process dual-budget admission (`unified` + `gpu_wired`) over a per-user `0600` Unix stream socket (`AF_UNIX`) with versioned NDJSON v1 framing (`64 KiB` hard cap, signed 64-bit integer bounds, golden conformance fixtures).
- Zero-fork macOS `ctypes` telemetry (`host_statistics64`, `proc_pid_rusage(RUSAGE_INFO_V4)`, `sysctlbyname`, `LOCAL_PEERTOKEN`, and `OSThermalNotification` pressure via `notify(3)`), failing closed on unavailable telemetry or Rosetta translation (`sysctl.proc_translated == 1`).
- Coordinated pre-host footprint sampling (`process_footprint` strictly before `host_statistics64`) keyed by full kernel process generation `(uid, pid, pidversion, start_abstime)` to prevent inter-sample double-spend.
- Independent GPU wired reservation accounting (`effective_gpu = max(wired_bytes, W_0 + R_gpu)`) so CPU RAM growth never unlocks GPU wired capacity.
- Monotonic persisted `broker.epoch`, automatic post-restart warming window, parent-before-child reattachment ordering, and `sluice release <lease_id>` operator escape hatch.
- Non-blocking queued `acquire` with FIFO priority ordering, deficit-bounded cooperative reclaim escalation (`trim` → `unwire` → `shed` → `yield` → opt-in `--killable` `evict`), and 1-level parent-child hierarchical leases.
- `exceeds_budget` permanent rejection (no retry loop) for requests exceeding total configured ceilings.
- Process-wide summed allocator ceilings for MLX (`mx.set_wired_limit`, `mx.set_memory_limit`) and PyTorch MPS (`torch.mps.set_per_process_memory_fraction` derived from Metal's `recommendedMaxWorkingSetSize`).

### Subprocess Supervisor, Reverse-Proxy Gate & Adapters
- Pre-exec pipe-gated `sluice lease -- <cmd>` binding leases directly to the child's kernel PID before `exec` and forwarding `SIGTERM`/`SIGINT`/`SIGHUP`.
- `sluice gate` reverse-proxy admission gate for OpenAI, Anthropic, native Ollama (`/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`), and llama-server (`/completion`, `/infill`, `/v1/rerank`) with true unbuffered SSE streaming (`read1`), RFC 9110 `HTTP 503 Retry-After` (`retry-after-ms`), `HTTP 413` on impossible budgets, bounded concurrency, IPv6 `[::1]` support, DNS-rebinding `Host` validation, and `Transfer-Encoding` request rejection (`HTTP 501`).
- Cooperative `shed` adapters for Ollama (`keep_alive: 0` with verified unload reporting) and `llama-server` idle slots.
- Fork-safe `Broker` and cancellation-safe `AsyncBroker` Python SDKs with peer UID verification.

### KV Pricing, Calibration & Experimental PrefixWall v2
- `sluice kv` config-derived KV-cache estimator covering GQA, sliding-window attention (including `use_sliding_window: false` and Gemma 3 `sliding_window_pattern`), DeepSeek MLA (defaulting conservatively to decompressed), and hybrid SSM/recurrent architectures.
- `sluice calibrate` empirical linear (`a + b*T`) and quadratic (`c*T^2`) attention-materialization detector with atomic `flock`-protected profile registry persistence and `sluice gate --calibrated-profile` loading.
- Experimental PrefixWall v2 (`sluice.privacy`) with strict endpoint allowlists, authenticated per-principal HMAC salts (`--principal-token` / `Authorization: Bearer`), backend capability matrix, and tokenizer `verify_template_nonce_position()`.
