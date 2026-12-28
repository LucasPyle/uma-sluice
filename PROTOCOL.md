# Sluice Wire Protocol v1 (uma-sluice 0.2)

Sluice coordinates local AI workloads over a per-user Unix domain stream socket
(`AF_UNIX`, `SOCK_STREAM`, directory `0700`, socket `0600`) using newline-delimited
UTF-8 JSON (**NDJSON**).

## 1. Framing & Limits

- **Encoding:** UTF-8 JSON object per line, terminated by `\n` (0x0A).
- **Maximum frame size:** `65536` bytes (`64 KiB`), enforced unconditionally in both directions.
- **Byte quantities:** All memory and budget fields are non-negative signed 64-bit integer bytes (`0 <= n <= 2^63 - 1`); all integers in frames are bounded to signed 64-bit range.
- **Version:** Every message includes `"v": 1`.
- **Correlation:** Client requests include `"id"` (`int` or `str`). The server echoes `"id"` on replies. Server-pushed asynchronous events omit `"id"` and carry `"event"`.
- **Non-blocking queued acquire:** Waiting `acquire` calls do not block the connection reader; `release`, `reclaimed`, and `status` continue to be processed on the same connection while another request waits in the priority queue.
- **Resilience:** Malformed or oversized frames receive `"code": "bad_frame"` without dropping the connection or releasing active leases.
- **No content:** Prompts, embeddings, completions, and model outputs never cross this protocol.

## 2. Peer Identity & Lease Lifetime

- On accept, the daemon reads kernel peer identity via `LOCAL_PEERTOKEN` (`audit_token_t` → `uid`, `pid`, `pidversion`) and `proc_pid_rusage(RUSAGE_INFO_V4)` → `ri_proc_start_abstime`.
- Connections from any UID other than the daemon's UID are closed immediately.
- Every lease is bound to its owning connection and exact process generation `(uid, pid, pidversion, start_abstime)`.
- Normal `release` frees capacity immediately (deferring parent removal until child leases finish). Unexpected EOF checks kernel exit status (`ESRCH` vs. alive/error) and preserves unmaterialized promises conservatively while the process generation remains alive or unreadable.

## 3. Client Operations

### `hello`
```json
{"v":1,"id":1,"op":"hello","client":"embed-worker","runtime":"mlx","caps":["trim","unwire","shed","yield"],"priority":"background"}
```
Reply includes `server` (`uma-sluice/0.2.0`), `epoch`, `state` (`ready` | `warming`), `budgets`, and verified `peer`.

### `acquire`
```json
{"v":1,"id":2,"op":"acquire","unified_bytes":25769803776,"gpu_bytes":21474836480,"priority":"background","preemptible":true,"killable":false,"wait_ms":30000,"label":"embed-batch","target_pid":null,"parent_lease_id":null,"reclaim_cost":10}
```
- `target_pid`: used by `sluice lease -- <cmd>` (pre-exec pipe-gated child); verified via `proc_pidinfo(PROC_PIDTBSDINFO).pbi_ppid == peer_pid`.
- `parent_lease_id`: attaches a 1-level child request lease to a resident-model parent lease owned by the same connection and process generation.
- Grant reply returns `lease_id`, `reattach_token` (64 hex chars), `epoch`, and `apply` (process-wide allocator ceilings summed across active leases for that process generation).

Error codes:
`bad_frame`, `unknown_op`, `invalid_request`, `exceeds_budget`, `insufficient_memory`, `memory_pressure`, `thermal_pressure`, `telemetry_unavailable`, `warming`, `queue_timeout`, `lease_not_found`, `invalid_parent_lease`, `unauthorized_target_pid`, `too_many_clients`, `frame_too_large`.

### `reattach`
Re-registers an active lease during the post-restart `warming` window using `lease_id`, `reattach_token`, `unified_bytes`, `gpu_bytes`, `priority`, `preemptible`, `killable`, `label`, and optional `parent_lease_id` / `target_pid`. Enforces configured budgets and captures current process footprint as a conservative baseline.

### `reclaimed`
```json
{"v":1,"id":4,"op":"reclaimed","lease_id":"L_...","level":"unwire","status":"done","freed_est_bytes":0,"new_gpu_limit_bytes":15032385536}
```
GPU ceiling reduction applies only when `status == "done"` and matches an active `unwire` command.

### `release` & `force_release`
- `release`: releases an owned lease and returns updated process-wide `apply` ceilings.
- `force_release`: same-UID operator escape hatch (`sluice release <lease_id>`) for stale disconnected leases.

### `status`
Returns aggregate budgets, telemetry snapshot (including `pressure` and `thermal`), headroom, queue count, and leases (`include_leases`, `max_leases`, auto-paginated with `leases_truncated: true` so replies never exceed 64 KiB).

## 4. Server-Pushed Events

### `reclaim`
Escalation ladder:
1. `trim` (250 ms) — clear free Metal/MPS allocator cache.
2. `unwire` (250 ms) — lower `mx.set_wired_limit(target_gpu_limit_bytes)`.
3. `shed` (2000 ms) — unload resident Ollama models (`keep_alive: 0`) or erase idle `llama-server` slots.
4. `yield` (8000 ms) — finish current bounded step, free buffers, checkpoint, and `release`.
5. `evict` (10000 ms) — sent only to opt-in `--killable` supervised subprocesses (`SIGTERM` → grace → `SIGKILL`).
