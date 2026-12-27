# Sluice Wire Protocol v1

Sluice coordinates local AI workloads over a per-user Unix domain stream socket
(`AF_UNIX`, `SOCK_STREAM`, directory `0700`, socket `0600`) using newline-delimited
UTF-8 JSON (**NDJSON**).

This specification is the public interoperability boundary for Python, Swift, Rust,
and CLI clients.

## 1. Framing & Limits

- **Encoding:** UTF-8 JSON object per line, terminated by `\n` (0x0A).
- **Maximum frame size:** `65536` bytes (`64 KiB`), enforced unconditionally in both directions.
- **Byte quantities:** All memory and budget fields are non-negative 64-bit integers in **bytes**.
- **Version:** Every message includes `"v": 1`.
- **Correlation:** Client requests MUST include `"id"` (int or string). The server echoes `"id"` on the reply. Server-pushed asynchronous notifications omit `"id"` and carry `"event"`.
- **Extensibility:** Unknown fields are ignored; unknown `"op"` values return `"ok": false` with error code `"unknown_op"`.
- **Resilience:** Malformed frames (invalid UTF-8, non-object JSON, oversized integers, schema errors) receive an error reply (`"code": "bad_frame"`) and **do not** drop the connection or release existing leases.
- **No content:** Prompts, completions, tokens, and model outputs never cross this protocol.

## 2. Peer Identity & Lease Lifetime

- On accept, the daemon reads kernel peer identity via `LOCAL_PEERTOKEN` (`audit_token_t` → `uid`, `pid`, `pidversion`) and `proc_pid_rusage(RUSAGE_INFO_V4)` → `ri_proc_start_abstime`.
- Only connections whose effective UID matches the daemon's UID are accepted.
- Every lease is owned by the connection that acquired it (and bound to the process generation `(pid, pidversion, start_abstime)`). No client may release, mutate, or view individual lease details belonging to another connection.
- A lease lives at most as long as its connection. Normal `release` frees the promise immediately; unexpected EOF initiates conservative process-exit / kernel-footprint reconciliation so capacity is never double-spent while a worker still holds allocations.

## 3. Client Operations

### `hello`
Negotiates capabilities and returns current machine budgets.

```json
{"v":1,"id":1,"op":"hello","client":"embed-worker","runtime":"mlx","caps":["trim","unwire","yield"],"priority":"background"}
```
Reply:
```json
{"v":1,"id":1,"ok":true,"server":"uma-sluice/0.1.0","epoch":1,"state":"ready","budgets":{"unified_limit_bytes":110000000000,"gpu_wired_limit_bytes":96000000000,"guard_unified_bytes":4294967296,"guard_gpu_bytes":2147483648}}
```

### `acquire`
Requests an admission lease against both `unified` and `gpu_wired` budgets.

```json
{"v":1,"id":2,"op":"acquire","unified_bytes":25769803776,"gpu_bytes":21474836480,"priority":"background","preemptible":true,"wait_ms":30000,"label":"embed-batch","target_pid":null,"reclaim_cost":10}
```
If `target_pid` is set (used by the `sluice lease -- <cmd>` subprocess supervisor), the daemon verifies `pbi_ppid == peer_pid` via `proc_pidinfo(PROC_PIDTBSDINFO)` before binding that child's process generation.

Grant reply:
```json
{"v":1,"id":2,"ok":true,"lease_id":"L_...","reattach_token":"<64-hex>","epoch":1,"apply":{"mlx_wired_limit_bytes":21474836480,"mlx_memory_limit_bytes":25769803776,"mps_memory_fraction":0.2236}}
```
Denial reply:
```json
{"v":1,"id":2,"ok":false,"error":{"code":"insufficient_memory","retry_after_ms":2000,"message":"...","detail":{"unified_available_bytes":10737418240,"gpu_available_bytes":8589934592}}}
```

Error codes:
- `bad_frame`, `unknown_op`, `invalid_request`
- `insufficient_memory`, `memory_pressure`, `telemetry_unavailable`, `warming`, `queue_timeout`
- `lease_not_found`, `unauthorized_target_pid`

### `reattach`
Re-registers an in-flight lease during the daemon's post-restart `warming` window using the 256-bit `reattach_token` issued at grant time (plus original `lease_id`, `unified_bytes`, `gpu_bytes`, `priority`, `preemptible`, `label`).

```json
{"v":1,"id":3,"op":"reattach","lease_id":"L_...","reattach_token":"<64-hex>","unified_bytes":25769803776,"gpu_bytes":21474836480,"priority":"background","preemptible":true,"label":"embed-batch"}
```

### `reclaimed`
Acknowledges a server-pushed `reclaim` event. The broker credits only **kernel-measured** footprint/wired deltas, never the client's self-reported estimate alone.

```json
{"v":1,"id":4,"op":"reclaimed","lease_id":"L_...","level":"trim","status":"done","freed_est_bytes":3221225472}
```

### `release`
Voluntarily releases an owned lease.

```json
{"v":1,"id":5,"op":"release","lease_id":"L_..."}
```

### `status`
Returns aggregate machine budgets, telemetry snapshot, queue counts, and the caller's own active leases (other clients appear only in aggregate totals unless the caller is the local same-UID operator CLI passing `"include_leases": true` on a same-UID socket).

```json
{"v":1,"id":6,"op":"status"}
```

## 4. Server-Pushed Events

### `reclaim`
Sent to a lower-priority preemptible client when a higher-priority request needs capacity.

```json
{"v":1,"event":"reclaim","lease_id":"L_...","level":"trim","need_unified_bytes":6442450944,"need_gpu_bytes":4294967296,"target_gpu_limit_bytes":15032385536,"deadline_ms":250,"reason":"interactive_waiter"}
```

Reclaim levels (escalating):
1. `trim` — release free Metal/MPS allocator cache (`mx.clear_cache()`, `torch.mps.empty_cache()`).
2. `unwire` — lower `mx.set_wired_limit(target_gpu_limit_bytes)` to free GPU wired budget without evicting RAM.
3. `yield` — finish the current bounded step, checkpoint, and `release` the lease.
4. `evict` — sent only to opt-in `--killable` supervised subprocesses (`SIGTERM` → grace → `SIGKILL`).
