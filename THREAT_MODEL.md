# Threat Model & Guarantees

## Trust Boundary

Sluice v0.1 is a **single-user local coordination daemon** on macOS.

- **Boundary:** One macOS UID. The runtime directory is created mode `0700` and the Unix socket mode `0600`. Every accepted connection's UID is checked via `LOCAL_PEERTOKEN` / `getpeereid`, and foreign UIDs are dropped immediately.
- **No elevated privileges:** Sluice never requires `root`, `sudo`, kernel extensions, or modifying system-wide `sysctl` values (`iogpu.wired_limit_mb`).
- **Out of scope for v0.1:** Multi-user isolation between mutually untrusted macOS accounts, malicious same-UID code (which can already read your files or kill your processes), and cross-tenant prompt/KV-cache isolation (planned for v0.2 with native backend `cache_salt` and render-and-assert checks).

## What Sluice Guarantees

1. **Authorized budget invariant:** Given truthful telemetry and accurate declared peaks, the sum of kernel-measured memory plus unmaterialized active reservations never exceeds the configured `unified` or `gpu_wired` ceilings.
2. **Fail-closed telemetry:** If macOS telemetry sampling fails or goes stale, Sluice refuses new memory-consuming grants (`telemetry_unavailable`) rather than assuming zero usage or normal pressure.
3. **Zero double-spend on silent disconnects:** Unexpected socket EOF never releases unmaterialized capacity while the peer's kernel process generation (`pid` + `pidversion` + `ri_proc_start_abstime`) is still alive.
4. **Connection-bound ownership:** One client cannot release another client's lease or crash the daemon with malformed or unbounded frames (strict 64 KiB cap).
5. **Measured reclaim credit:** A background worker claiming it freed memory never bypasses kernel footprint/wired verification.
6. **Zero prompt telemetry:** No prompts, embeddings, completions, or user payloads ever pass through the daemon or logs.

## What Sluice Explicitly Does *Not* Guarantee

- **Non-participating software:** Unmanaged applications (browsers, Electron apps, unleased local models) can still allocate memory unexpectedly. Sluice accounts for their *observed* usage in `used_unified` and `wire_count` and keeps a safety guard band, but cannot prevent an unleased process from spiking mid-run.
- **Under-declared peaks:** If a client declares `4 GiB` and actually allocates `40 GiB` without applying the returned allocator ceilings, Sluice can only observe the overage once materialized.
- **Apple kernel panics:** While splitting `recommendedMaxWorkingSetSize` via per-lease `set_wired_limit` reduces wired oversubscription associated with anecdotal `IOGPUMemory.cpp` panics, Apple has not acknowledged a single root cause and Sluice makes no warranty against macOS kernel bugs.
- **Metal 499,000 handle exhaustion:** `mx.set_cache_limit` bounds cached *bytes*, not live Metal *buffer count*. Use periodic `clear_cache()` (and `set_cache_limit(0)` where workloads fragment heavily) alongside Sluice's `trim` events.
