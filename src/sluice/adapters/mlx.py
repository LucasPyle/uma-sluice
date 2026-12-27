"""Honest, capability-explicit MLX Metal allocator adapter.

- Applies per-lease wired (`mx.set_wired_limit`) and memory (`mx.set_memory_limit`) ceilings.
- Supports explicit `cache_limit_bytes=0` (for heavily fragmenting workloads) as well as bounded caps.
- Reports individual capability availability and measured active/cache byte deltas honestly.
- Does NOT import `mlx.core` unless already loaded in-process or `allow_import=True`,
  and never permanently disables itself after a transient error.
- Note: `set_cache_limit` bounds cached *bytes*, not live Metal *buffer count*.
"""

from __future__ import annotations

import sys
from typing import Any

from ..units import require_non_negative_int


def _get_mlx(*, allow_import: bool = False) -> tuple[Any | None, str | None]:
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        return mx, None
    if not allow_import:
        return None, "mlx_not_loaded_in_process"
    try:
        import mlx.core as mx  # type: ignore

        return mx, None
    except Exception as exc:
        return None, f"mlx_import_failed: {exc}"


def _resolve_fn(mx: Any, name: str) -> Any | None:
    fn = getattr(mx, name, None)
    if callable(fn):
        return fn
    metal = getattr(mx, "metal", None)
    if metal is not None:
        mfn = getattr(metal, name, None)
        if callable(mfn):
            return mfn
    return None


def _read_int(mx: Any, name: str) -> int | None:
    fn = _resolve_fn(mx, name)
    if fn is None:
        return None
    try:
        return int(fn())
    except Exception:
        return None


def mlx_snapshot(*, allow_import: bool = False) -> dict[str, Any]:
    """Read current MLX active/cache/peak memory and Metal device working set."""
    mx, err = _get_mlx(allow_import=allow_import)
    if mx is None:
        return {"available": False, "reason": err}
    info: dict[str, Any] = {
        "available": True,
        "active_bytes": _read_int(mx, "get_active_memory"),
        "cache_bytes": _read_int(mx, "get_cache_memory"),
        "peak_bytes": _read_int(mx, "get_peak_memory"),
        "resource_count_available": False,
    }
    dev_info_fn = _resolve_fn(mx, "device_info")
    if dev_info_fn is not None:
        try:
            d = dev_info_fn()
            if isinstance(d, dict):
                if "max_recommended_working_set_size" in d:
                    info["recommended_max_working_set_bytes"] = int(d["max_recommended_working_set_size"])
                if "memory_size" in d:
                    info["device_memory_bytes"] = int(d["memory_size"])
        except Exception:
            pass
    return info


def apply_mlx_ceilings(
    *,
    wired_limit_bytes: int | None = None,
    memory_limit_bytes: int | None = None,
    cache_limit_bytes: int | None = None,
    clear_cache: bool = False,
    synchronize: bool = False,
    allow_import: bool = False,
) -> dict[str, Any]:
    """Apply MLX wired, memory, and cache limits with honest per-capability reporting."""
    report: dict[str, Any] = {
        "available": False,
        "wired_limit_applied": False,
        "memory_limit_applied": False,
        "cache_limit_applied": False,
        "cache_cleared": False,
        "synchronized": False,
        "resource_count_available": False,
    }

    if wired_limit_bytes is not None:
        wired_limit_bytes = require_non_negative_int(wired_limit_bytes, name="wired_limit_bytes")
    if memory_limit_bytes is not None:
        memory_limit_bytes = require_non_negative_int(memory_limit_bytes, name="memory_limit_bytes")
    if cache_limit_bytes is not None:
        cache_limit_bytes = require_non_negative_int(cache_limit_bytes, name="cache_limit_bytes")

    mx, err = _get_mlx(allow_import=allow_import)
    if mx is None:
        report["reason"] = err
        return report
    report["available"] = True

    if synchronize:
        sync_fn = _resolve_fn(mx, "synchronize")
        if sync_fn is not None:
            try:
                sync_fn()
                report["synchronized"] = True
            except Exception as exc:
                report["synchronize_error"] = str(exc)[:180]

    if wired_limit_bytes is not None:
        fn = _resolve_fn(mx, "set_wired_limit")
        if fn is not None:
            try:
                prev = fn(wired_limit_bytes)
                report["wired_limit_applied"] = True
                report["wired_limit_bytes"] = wired_limit_bytes
                if isinstance(prev, int):
                    report["previous_wired_limit_bytes"] = prev
            except Exception as exc:
                report["wired_limit_error"] = str(exc)[:180]
        else:
            report["wired_limit_error"] = "set_wired_limit_unavailable"

    if memory_limit_bytes is not None:
        fn = _resolve_fn(mx, "set_memory_limit")
        if fn is not None:
            try:
                prev = fn(memory_limit_bytes)
                report["memory_limit_applied"] = True
                report["memory_limit_bytes"] = memory_limit_bytes
                if isinstance(prev, int):
                    report["previous_memory_limit_bytes"] = prev
            except Exception as exc:
                report["memory_limit_error"] = str(exc)[:180]
        else:
            report["memory_limit_error"] = "set_memory_limit_unavailable"

    if cache_limit_bytes is not None:
        fn = _resolve_fn(mx, "set_cache_limit")
        if fn is not None:
            try:
                prev = fn(cache_limit_bytes)
                report["cache_limit_applied"] = True
                report["cache_limit_bytes"] = cache_limit_bytes
                if isinstance(prev, int):
                    report["previous_cache_limit_bytes"] = prev
            except Exception as exc:
                report["cache_limit_error"] = str(exc)[:180]
        else:
            report["cache_limit_error"] = "set_cache_limit_unavailable"

    before_cache = _read_int(mx, "get_cache_memory")
    if clear_cache:
        fn = _resolve_fn(mx, "clear_cache")
        if fn is not None:
            try:
                fn()
                report["cache_cleared"] = True
            except Exception as exc:
                report["clear_cache_error"] = str(exc)[:180]
        else:
            report["clear_cache_error"] = "clear_cache_unavailable"

    after_cache = _read_int(mx, "get_cache_memory")
    report["active_bytes"] = _read_int(mx, "get_active_memory")
    report["cache_bytes"] = after_cache
    if before_cache is not None and after_cache is not None:
        report["freed_cache_bytes"] = max(0, before_cache - after_cache)
    return report


def trim_mlx_cache(*, cache_limit_bytes: int | None = None, allow_import: bool = False) -> dict[str, Any]:
    """Cooperative `trim` reclaim handler: synchronize default stream and clear MLX free cache."""
    return apply_mlx_ceilings(
        cache_limit_bytes=cache_limit_bytes,
        clear_cache=True,
        synchronize=True,
        allow_import=allow_import,
    )


def unwire_mlx(target_wired_limit_bytes: int, *, allow_import: bool = False) -> dict[str, Any]:
    """Cooperative `unwire` reclaim handler: lower GPU wired limit without freeing RAM."""
    return apply_mlx_ceilings(
        wired_limit_bytes=require_non_negative_int(target_wired_limit_bytes, name="target_wired_limit_bytes"),
        synchronize=True,
        allow_import=allow_import,
    )
