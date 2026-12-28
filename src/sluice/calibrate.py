"""Empirical KV-cache calibrator & profile registry.

Architecture formulas are a strong prior, but runtime implementation details
(decompressed MLA, MLX 256-token concat copies, prefill scratch, attention-score
materialization) can differ dramatically.

This module fits linear (`a + b*T`) and quadratic (`a + b*T + c*T^2`) memory
curves from real measurements across multiple sequence lengths, flags O(T^2)
attention materialization, and stores calibrated profiles keyed by
`sha256(config.json) + runtime + version + kv_dtype`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Sequence

from .units import require_non_negative_int


@dataclass(frozen=True)
class CalibratedKVProfile:
    """Empirically measured KV/prefill memory model for a specific config + runtime."""

    profile_key: str
    config_sha256: str
    runtime: str
    runtime_version: str
    kv_dtype: str
    base_overhead_bytes: int
    bytes_per_token: float
    quadratic_coeff: float
    quadratic_warning: bool
    r_squared: float
    samples: tuple[tuple[int, int], ...]
    restore_multiplier: float = 1.0

    def predict_bytes(
        self,
        tokens: int,
        *,
        sequences: int = 1,
        overhead_fraction: float = 0.10,
        is_restore: bool = False,
    ) -> int:
        t = require_non_negative_int(tokens, name="tokens")
        s = require_non_negative_int(sequences, name="sequences")
        if s <= 0:
            raise ValueError("sequences must be >= 1")
        per_seq = self.base_overhead_bytes + (self.bytes_per_token * t)
        if self.quadratic_warning and self.quadratic_coeff > 0:
            per_seq += self.quadratic_coeff * (t * t)
        total = max(0.0, per_seq) * s * (1.0 + max(0.0, overhead_fraction))
        if is_restore:
            total *= max(1.0, self.restore_multiplier)
        return int(math.ceil(total))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["samples"] = [[int(t), int(b)] for t, b in self.samples]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibratedKVProfile:
        return cls(
            profile_key=str(data["profile_key"]),
            config_sha256=str(data["config_sha256"]),
            runtime=str(data["runtime"]),
            runtime_version=str(data["runtime_version"]),
            kv_dtype=str(data["kv_dtype"]),
            base_overhead_bytes=int(data["base_overhead_bytes"]),
            bytes_per_token=float(data["bytes_per_token"]),
            quadratic_coeff=float(data.get("quadratic_coeff", 0.0)),
            quadratic_warning=bool(data.get("quadratic_warning", False)),
            r_squared=float(data.get("r_squared", 1.0)),
            samples=tuple((int(t), int(b)) for t, b in data.get("samples", [])),
            restore_multiplier=float(data.get("restore_multiplier", 1.0)),
        )


def config_fingerprint(config_path: str | Path) -> str:
    raw = Path(config_path).read_bytes()
    return hashlib.sha256(raw).hexdigest()


def make_profile_key(config_sha256: str, runtime: str, runtime_version: str, kv_dtype: str) -> str:
    return f"{config_sha256[:16]}:{runtime}:{runtime_version}:{kv_dtype.lower()}"


def _solve_3x3(m: list[list[float]], y: list[float]) -> tuple[float, float, float] | None:
    """Tiny Gaussian elimination for 3x3 normal equations (stdlib, zero numpy)."""
    a = [row[:] + [y[i]] for i, row in enumerate(m)]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-18:
            return None
        a[col], a[pivot] = a[pivot], a[col]
        div = a[col][col]
        for j in range(col, 4):
            a[col][j] /= div
        for r in range(3):
            if r == col:
                continue
            factor = a[r][col]
            for j in range(col, 4):
                a[r][j] -= factor * a[col][j]
    return a[0][3], a[1][3], a[2][3]


def fit_kv_samples(
    samples: Sequence[tuple[int, int]],
    *,
    config_sha256: str,
    runtime: str,
    runtime_version: str,
    kv_dtype: str = "bf16",
    restore_multiplier: float = 1.0,
) -> CalibratedKVProfile:
    """Fit `a + b*T` and check for `c*T^2` attention materialization from `(tokens, bytes)` points."""
    pts = [(require_non_negative_int(t, name="tokens"), require_non_negative_int(b, name="bytes")) for t, b in samples]
    if len(pts) < 2:
        raise ValueError("need at least 2 (tokens, bytes) calibration points")
    pts.sort(key=lambda p: p[0])

    n = float(len(pts))
    sx = sum(float(t) for t, _ in pts)
    sy = sum(float(b) for _, b in pts)
    sxx = sum(float(t) ** 2 for t, _ in pts)
    sxy = sum(float(t) * float(b) for t, b in pts)

    denom = n * sxx - sx * sx
    if abs(denom) < 1e-12:
        raise ValueError("calibration points must have distinct token lengths")

    b_lin = (n * sxy - sx * sy) / denom
    a_lin = (sy - b_lin * sx) / n

    mean_y = sy / n
    ss_tot = sum((float(b) - mean_y) ** 2 for _, b in pts)
    ss_res_lin = sum((float(b) - (a_lin + b_lin * float(t))) ** 2 for t, b in pts)
    r2 = 1.0 - (ss_res_lin / ss_tot) if ss_tot > 1e-12 else 1.0

    # Check quadratic term c*T^2 when >= 3 distinct token lengths exist
    c_quad = 0.0
    quad_warn = False
    if len(pts) >= 3:
        # Scale x by max_t for numerical stability
        max_t = float(max(t for t, _ in pts))
        if max_t > 0:
            xs = [float(t) / max_t for t, _ in pts]
            ys = [float(b) for _, b in pts]
            m = [
                [sum(x ** (i + j) for x in xs) for j in range(3)]
                for i in range(3)
            ]
            rhs = [sum(y * (x ** i) for x, y in zip(xs, ys)) for i in range(3)]
            sol = _solve_3x3(m, rhs)
            if sol is not None:
                a_q, b_q_scaled, c_q_scaled = sol
                c_quad = c_q_scaled / (max_t * max_t)
                quad_contrib_at_max = c_q_scaled
                lin_contrib_at_max = max(1.0, abs(b_lin * max_t))
                ss_res_q = sum((y - (a_q + b_q_scaled * x + c_q_scaled * x * x)) ** 2 for x, y in zip(xs, ys))
                # Warn if positive quadratic term is >= 15% of linear bytes at max_t AND visibly improves fit
                if quad_contrib_at_max > 0.15 * lin_contrib_at_max and ss_res_q < 0.5 * ss_res_lin:
                    quad_warn = True
                    a_lin = max(0.0, a_q)
                    b_lin = max(0.0, b_q_scaled / max_t)
                    r2 = 1.0 - (ss_res_q / ss_tot) if ss_tot > 1e-12 else 1.0

    key = make_profile_key(config_sha256, runtime, runtime_version, kv_dtype)
    return CalibratedKVProfile(
        profile_key=key,
        config_sha256=config_sha256,
        runtime=runtime,
        runtime_version=runtime_version,
        kv_dtype=kv_dtype,
        base_overhead_bytes=max(0, int(round(a_lin))),
        bytes_per_token=max(0.0, float(b_lin)),
        quadratic_coeff=max(0.0, float(c_quad)) if quad_warn else 0.0,
        quadratic_warning=quad_warn,
        r_squared=round(max(0.0, min(1.0, r2)), 6),
        samples=tuple(pts),
        restore_multiplier=max(1.0, float(restore_multiplier)),
    )


def calibrate_callable(
    measure_peak_bytes_fn: Callable[[int], int],
    *,
    token_lengths: Sequence[int] = (1024, 8192, 32768),
    config_sha256: str,
    runtime: str,
    runtime_version: str,
    kv_dtype: str = "bf16",
    restore_multiplier: float = 1.0,
) -> CalibratedKVProfile:
    """Run `measure_peak_bytes_fn(T)` across `token_lengths` and fit a calibrated profile."""
    measured: list[tuple[int, int]] = []
    for t in token_lengths:
        measured.append((int(t), int(measure_peak_bytes_fn(int(t)))))
    return fit_kv_samples(
        measured,
        config_sha256=config_sha256,
        runtime=runtime,
        runtime_version=runtime_version,
        kv_dtype=kv_dtype,
        restore_multiplier=restore_multiplier,
    )


class ProfileRegistry:
    """Simple JSON registry mapping `(config_sha256, runtime, version, kv_dtype)` -> profile."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else Path.home() / ".cache" / "uma-sluice" / "kv_profiles.json"

    def load_all(self) -> dict[str, CalibratedKVProfile]:
        if not self.path.exists():
            return {}
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
        return {k: CalibratedKVProfile.from_dict(v) for k, v in raw.items() if isinstance(v, dict)}

    def save(self, profile: CalibratedKVProfile) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            all_p = self.load_all()
            all_p[profile.profile_key] = profile
            payload = json.dumps({k: v.to_dict() for k, v in sorted(all_p.items())}, indent=2) + "\n"
            tmp_fd, tmp_name = tempfile.mkstemp(dir=str(self.path.parent), prefix=".kv_profiles_", suffix=".tmp")
            try:
                with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                    f.write(payload)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_name, self.path)
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        finally:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(lock_fd)

    def get(self, profile_key: str) -> CalibratedKVProfile | None:
        return self.load_all().get(profile_key)
