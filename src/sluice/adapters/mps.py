"""PyTorch MPS allocator adapter with explicit capability reporting."""

from __future__ import annotations

import math
import sys
from typing import Any


def _get_torch(*, allow_import: bool = False) -> tuple[Any | None, str | None]:
    torch = sys.modules.get("torch")
    if torch is not None:
        return torch, None
    if not allow_import:
        return None, "torch_not_loaded_in_process"
    try:
        import torch  # type: ignore

        return torch, None
    except Exception as exc:
        return None, f"torch_import_failed: {exc}"


def _mps_available(torch: Any) -> bool:
    try:
        return bool(hasattr(torch, "backends") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    except Exception:
        return False


def _read_mps_int(mps: Any, name: str) -> int | None:
    fn = getattr(mps, name, None)
    if not callable(fn):
        return None
    try:
        return int(fn())
    except Exception:
        return None


def mps_snapshot(*, allow_import: bool = False) -> dict[str, Any]:
    torch, err = _get_torch(allow_import=allow_import)
    if torch is None:
        return {"available": False, "reason": err}
    if not _mps_available(torch):
        return {"available": False, "reason": "mps_unavailable"}
    mps = torch.mps
    return {
        "available": True,
        "allocated_bytes": _read_mps_int(mps, "current_allocated_memory"),
        "driver_allocated_bytes": _read_mps_int(mps, "driver_allocated_memory"),
        "recommended_max_bytes": _read_mps_int(mps, "recommended_max_memory"),
    }


def apply_mps_ceilings(
    *,
    memory_fraction: float | None = None,
    empty_cache: bool = False,
    synchronize: bool = False,
    allow_import: bool = False,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "available": False,
        "fraction_applied": False,
        "cache_emptied": False,
        "synchronized": False,
    }
    if memory_fraction is not None:
        f = float(memory_fraction)
        if not math.isfinite(f) or f < 0.0 or f > 1.0:
            raise ValueError(f"memory_fraction must be in [0.0, 1.0], got {memory_fraction!r}")

    torch, err = _get_torch(allow_import=allow_import)
    if torch is None:
        report["reason"] = err
        return report
    if not _mps_available(torch):
        report["reason"] = "mps_unavailable"
        return report

    report["available"] = True
    mps = torch.mps

    if synchronize and callable(getattr(mps, "synchronize", None)):
        try:
            mps.synchronize()
            report["synchronized"] = True
        except Exception as exc:
            report["synchronize_error"] = str(exc)[:180]

    if memory_fraction is not None:
        fn = getattr(mps, "set_per_process_memory_fraction", None)
        if callable(fn):
            try:
                fn(float(memory_fraction))
                report["fraction_applied"] = True
                report["memory_fraction"] = float(memory_fraction)
            except Exception as exc:
                report["fraction_error"] = str(exc)[:180]
        else:
            report["fraction_error"] = "set_per_process_memory_fraction_unavailable"

    before_driver = _read_mps_int(mps, "driver_allocated_memory")
    if empty_cache:
        fn = getattr(mps, "empty_cache", None)
        if callable(fn):
            try:
                fn()
                report["cache_emptied"] = True
            except Exception as exc:
                report["empty_cache_error"] = str(exc)[:180]
        else:
            report["empty_cache_error"] = "empty_cache_unavailable"

    after_driver = _read_mps_int(mps, "driver_allocated_memory")
    report["allocated_bytes"] = _read_mps_int(mps, "current_allocated_memory")
    report["driver_allocated_bytes"] = after_driver
    if before_driver is not None and after_driver is not None:
        report["freed_driver_bytes"] = max(0, before_driver - after_driver)
    return report


def trim_mps_cache(*, allow_import: bool = False) -> dict[str, Any]:
    return apply_mps_ceilings(empty_cache=True, synchronize=True, allow_import=allow_import)
