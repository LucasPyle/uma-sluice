"""Unit tests for honest MLX and PyTorch MPS adapters."""

from __future__ import annotations

import sys
import types
import unittest

from sluice.adapters.mlx import apply_mlx_ceilings, mlx_snapshot, trim_mlx_cache, unwire_mlx
from sluice.adapters.mps import apply_mps_ceilings, mps_snapshot, trim_mps_cache
from sluice.units import GIB


class TestAdapters(unittest.TestCase):
    def tearDown(self) -> None:
        sys.modules.pop("mlx.core", None)
        sys.modules.pop("torch", None)

    def test_mlx_honest_reporting_and_zero_cache_limit(self) -> None:
        state = {"wired": 0, "mem": 0, "cache_lim": None, "cache": 2 * GIB, "active": 8 * GIB, "synced": 0}
        fake = types.ModuleType("mlx.core")
        fake.set_wired_limit = lambda b: state.__setitem__("wired", b) or 0  # type: ignore[attr-defined]
        fake.set_memory_limit = lambda b: state.__setitem__("mem", b) or 0  # type: ignore[attr-defined]
        fake.set_cache_limit = lambda b: state.__setitem__("cache_lim", b) or 0  # type: ignore[attr-defined]
        fake.clear_cache = lambda: state.__setitem__("cache", 0)  # type: ignore[attr-defined]
        fake.synchronize = lambda: state.__setitem__("synced", state["synced"] + 1)  # type: ignore[attr-defined]
        fake.get_active_memory = lambda: state["active"]  # type: ignore[attr-defined]
        fake.get_cache_memory = lambda: state["cache"]  # type: ignore[attr-defined]
        fake.get_peak_memory = lambda: 10 * GIB  # type: ignore[attr-defined]
        sys.modules["mlx.core"] = fake

        rep = apply_mlx_ceilings(
            wired_limit_bytes=20 * GIB,
            memory_limit_bytes=24 * GIB,
            cache_limit_bytes=0,  # Explicit zero must be allowed!
            clear_cache=True,
            synchronize=True,
        )
        self.assertTrue(rep["available"])
        self.assertTrue(rep["wired_limit_applied"])
        self.assertTrue(rep["memory_limit_applied"])
        self.assertTrue(rep["cache_limit_applied"])
        self.assertEqual(rep["cache_limit_bytes"], 0)
        self.assertTrue(rep["cache_cleared"])
        self.assertEqual(rep["freed_cache_bytes"], 2 * GIB)
        self.assertFalse(rep["resource_count_available"])

        # Unwire reduces wired limit cleanly
        rep_u = unwire_mlx(10 * GIB)
        self.assertTrue(rep_u["wired_limit_applied"])
        self.assertEqual(state["wired"], 10 * GIB)

        snap = mlx_snapshot()
        self.assertTrue(snap["available"])
        self.assertEqual(snap["active_bytes"], 8 * GIB)

    def test_mlx_missing_capabilities_reported_honestly(self) -> None:
        fake = types.ModuleType("mlx.core")  # No functions attached
        sys.modules["mlx.core"] = fake
        rep = apply_mlx_ceilings(wired_limit_bytes=8 * GIB, cache_limit_bytes=1 * GIB, clear_cache=True)
        self.assertTrue(rep["available"])
        self.assertFalse(rep["wired_limit_applied"])
        self.assertFalse(rep["cache_limit_applied"])
        self.assertFalse(rep["cache_cleared"])
        self.assertEqual(rep["wired_limit_error"], "set_wired_limit_unavailable")

    def test_mps_adapter_fraction_and_trim(self) -> None:
        state = {"frac": None, "driver": 6 * GIB, "alloc": 4 * GIB}
        fake_torch = types.ModuleType("torch")
        fake_backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True))
        fake_mps = types.SimpleNamespace(
            current_allocated_memory=lambda: state["alloc"],
            driver_allocated_memory=lambda: state["driver"],
            recommended_max_memory=lambda: 64 * GIB,
            set_per_process_memory_fraction=lambda f: state.__setitem__("frac", f),
            synchronize=lambda: None,
            empty_cache=lambda: state.__setitem__("driver", state["alloc"]),
        )
        fake_torch.backends = fake_backends  # type: ignore[attr-defined]
        fake_torch.mps = fake_mps  # type: ignore[attr-defined]
        sys.modules["torch"] = fake_torch

        rep = apply_mps_ceilings(memory_fraction=0.35)
        self.assertTrue(rep["fraction_applied"])
        self.assertAlmostEqual(state["frac"], 0.35)

        t_rep = trim_mps_cache()
        self.assertTrue(t_rep["cache_emptied"])
        self.assertEqual(t_rep["freed_driver_bytes"], 2 * GIB)
        self.assertTrue(mps_snapshot()["available"])


if __name__ == "__main__":
    unittest.main()
