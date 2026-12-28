# Threat Model & Guarantees (uma-sluice v0.2)

## 1. Local Daemon Trust Boundary (`sluice serve`)

- **Trust boundary:** Single macOS UID. Runtime directory is `0700`, Unix socket and epoch/lock files are `0600`. Every accepted connection's UID is checked via `LOCAL_PEERTOKEN` (`audit_token_t`) and foreign UIDs are dropped immediately.
- **No elevated privileges:** Zero `root`, `sudo`, kernel extensions, or system-wide `sysctl` writes.
- **Same-UID scope:** Malicious code already running as your own macOS UID can read your files or kill your processes directly; Sluice does not attempt to sandbox mutually untrusted code sharing one UID.

## 2. Reverse-Proxy Gate Trust Boundary (`sluice gate`)

- **Loopback by default:** Binds strictly to loopback (`127.0.0.1` / `localhost` / `::1`) unless `--allow-non-loopback` is explicitly passed, and enforces loopback `Host` header validation to mitigate DNS rebinding.
- **Smuggling & slow-client defenses:** Rejects incoming `Transfer-Encoding` (`HTTP 501` + `Connection: close`), enforces a hard `max_body_bytes` cap (`8 MiB`), bounds concurrent requests (`max_concurrent_requests=128`), sets per-client socket timeouts (`60s`), and closes connections on early error responses.
- **Per-request reservation conservatism:** Because an external upstream server (`mlx_lm.server`, `oMLX`, `Ollama`, `llama-server`) is a separate process and not a child of `sluice gate`, `sluice gate` holds per-request KV leases on its own PID. While an upstream request is active, both the upstream's actual KV growth and the gate's per-request reservation are counted conservatively (size `--request-memory` as the incremental KV envelope, not full model weights).
- **Privacy modes (`--privacy shared|principal|stateless`, Experimental):**
  - In `principal` and `stateless` modes, only normalized, percent-decoded isolated paths (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/embeddings`) are permitted; all other `GET`/`POST` paths (including native Ollama/llama-server endpoints) return `HTTP 403`. In `shared` mode, native Ollama (`/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`) and llama-server (`/completion`, `/infill`, `/v1/rerank`) endpoints are also admission-gated.
  - `X-Sluice-Principal` is stripped and never trusted. In `principal` mode, principals are authenticated strictly via operator-configured `--principal-token` / `principal_tokens` or HMAC of `Authorization: Bearer <token>` (unauthenticated requests receive `HTTP 401`). Anthropic `metadata` is allowed while nested `cache_control` / `cache_salt` fields are rejected with `HTTP 403`.
  - PrefixWall v2 is **experimental**: it prevents cross-principal prefix-cache hits on backends whose native isolation (`vllm` `cache_salt`, `omlx` `X-oMLX-Cache: off`, `llamacpp` `cache_prompt: false`) or tokenizer templates pass `verify_template_nonce_position()`. It does **not** eliminate batching contention, eviction Prime+Probe timing channels, or backend disk-tier retention bugs. Always run independent integration verification against your pinned backend version before relying on it for sensitive isolation.

## 3. What Sluice Guarantees (and What It Does Not)

### Demonstrated Guarantees
1. **Coordinated budget invariant:** Process footprints are sampled strictly before host VM counters (`used_unified`, `wired_bytes`), and GPU wired reservations are tracked independently of CPU RAM growth (`effective_gpu = max(wired_bytes, W_0 + R_gpu)`). Given truthful telemetry and accurate declared peaks, participating workloads cannot exceed configured `unified` or `gpu_wired` ceilings.
2. **Fail-closed telemetry:** Unavailable pressure telemetry, Rosetta translation (`sysctl.proc_translated=1`), or unreadable process footprints deny new memory-consuming grants rather than assuming healthy state.
3. **Generation-bound disconnect safety:** Silent EOF drops capacity only on confirmed kernel exit (`ESRCH` / generation mismatch) or after aggregate generation materialization covers all reserved leases; `EPERM`/inspection errors retain charges conservatively.
4. **Zero prompt telemetry:** No prompts, embeddings, or completions ever enter the daemon, logs, or status output.

### Explicit Non-Guarantees
- **Unmanaged software:** Unleased apps (browsers, Electron apps, unmanaged local models) can allocate memory outside Sluice; Sluice observes them in `used_unified` / `wired_bytes` and holds a guard band, but cannot block them mid-run.
- **Process-global allocator ceilings:** `mx.set_wired_limit`, `mx.set_memory_limit`, and `torch.mps.set_per_process_memory_fraction` apply per-process, not per-lease; Sluice sets them to the sum across all active leases of that process generation.
- **macOS kernel bugs & Metal handle count:** Splitting `recommendedMaxWorkingSetSize` reduces wired oversubscription associated with anecdotal `IOGPUMemory.cpp` panics, and `mx.set_cache_limit` bounds cached *bytes* (not live Metal buffer count), but Apple has not acknowledged a single root cause and Sluice makes no kernel-stability warranty.
