"""Strict integer-byte parsing and formatting.

All internal Sluice budgets, reservations, and telemetry counters use exact
integer bytes. Floating-point values are accepted only at explicit CLI/SDK
boundaries and validated strictly (finite, non-negative).
"""

from __future__ import annotations

import math
import re

KIB = 1024
MIB = 1024**2
GIB = 1024**3
TIB = 1024**4

KB = 1000
MB = 1000**2
GB = 1000**3
TB = 1000**4

_UNIT_MULTIPLIERS: dict[str, int] = {
    "b": 1,
    "byte": 1,
    "bytes": 1,
    "k": KIB,
    "kb": KB,
    "kib": KIB,
    "m": MIB,
    "mb": MB,
    "mib": MIB,
    "g": GIB,
    "gb": GB,
    "gib": GIB,
    "t": TIB,
    "tb": TB,
    "tib": TIB,
}

_SIZE_RE = re.compile(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*([a-zA-Z]*)\s*$")


MAX_INT64 = (1 << 63) - 1


def require_non_negative_int(value: object, *, name: str = "bytes") -> int:
    """Validate an exact non-negative signed 64-bit integer (rejects bools, floats, overflow)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0 or value > MAX_INT64:
        raise ValueError(f"{name} must be in [0, {MAX_INT64}], got {value}")
    return value


def gib_to_bytes(value: int | float, *, name: str = "gib") -> int:
    """Convert binary GiB to exact integer bytes (ceiling to stay conservative)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    f = float(value)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return int(math.ceil(f * GIB))


def gb_to_bytes(value: int | float, *, name: str = "gb") -> int:
    """Convert decimal GB (10^9) to exact integer bytes (ceiling to stay conservative)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    f = float(value)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return int(math.ceil(f * GB))


def parse_bytes(spec: str | int) -> int:
    """Parse an explicit size string like '24GiB', '24GB', '512MiB', or integer bytes.

    Bare numbers without a unit are interpreted as bytes.
    """
    if isinstance(spec, bool):
        raise ValueError("size cannot be bool")
    if isinstance(spec, int):
        return require_non_negative_int(spec, name="size")
    if not isinstance(spec, str):
        raise ValueError(f"size must be str or int, got {type(spec).__name__}")
    m = _SIZE_RE.match(spec)
    if not m:
        raise ValueError(f"invalid size specification: {spec!r}")
    num_str, unit_raw = m.group(1), m.group(2).lower()
    num = float(num_str)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"size must be finite and >= 0: {spec!r}")
    if not unit_raw:
        if "." in num_str:
            raise ValueError(f"bare byte count must be an integer, got {spec!r}")
        return int(num_str)
    mult = _UNIT_MULTIPLIERS.get(unit_raw)
    if mult is None:
        raise ValueError(f"unsupported size unit {unit_raw!r} in {spec!r}")
    return int(math.ceil(num * mult))


def format_bytes(num_bytes: int, *, binary: bool = True) -> str:
    """Format integer bytes for human display (GiB/MiB by default)."""
    n = require_non_negative_int(num_bytes, name="num_bytes")
    if binary:
        if n >= TIB:
            return f"{n / TIB:.2f} TiB"
        if n >= GIB:
            return f"{n / GIB:.2f} GiB"
        if n >= MIB:
            return f"{n / MIB:.1f} MiB"
        if n >= KIB:
            return f"{n / KIB:.1f} KiB"
        return f"{n} B"
    if n >= TB:
        return f"{n / TB:.2f} TB"
    if n >= GB:
        return f"{n / GB:.2f} GB"
    if n >= MB:
        return f"{n / MB:.1f} MB"
    if n >= KB:
        return f"{n / KB:.1f} KB"
    return f"{n} B"
