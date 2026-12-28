"""Unit tests for strict integer-byte parsing and config-derived KV pricing."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

from sluice.kv import estimate_kv_from_config, estimate_kv_from_file, kv_bytes_per_element
from sluice.units import GB, GIB, MIB, format_bytes, gb_to_bytes, gib_to_bytes, parse_bytes, require_non_negative_int


class TestUnits(unittest.TestCase):
    def test_exact_binary_vs_decimal_distinction(self) -> None:
        self.assertEqual(parse_bytes("32GiB"), 32 * GIB)
        self.assertEqual(parse_bytes("32GB"), 32 * GB)
        self.assertNotEqual(parse_bytes("64GiB"), parse_bytes("64GB"))
        self.assertEqual(parse_bytes("64GiB") - parse_bytes("64GB"), 4_719_476_736)
        self.assertEqual(parse_bytes("512MiB"), 512 * MIB)
        self.assertEqual(parse_bytes("1024"), 1024)
        self.assertEqual(parse_bytes(0), 0)

    def test_rejects_invalid_inputs(self) -> None:
        for bad in (-1, True, False, 1.5, "abc", "-5GiB", "1.5", "nanGiB"):
            with self.assertRaises(ValueError):
                parse_bytes(bad)  # type: ignore[arg-type]
        for bad_num in (math.nan, math.inf, -math.inf, -0.1, True):
            with self.assertRaises(ValueError):
                gib_to_bytes(bad_num)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                gb_to_bytes(bad_num)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            require_non_negative_int(True)

    def test_format_bytes(self) -> None:
        self.assertEqual(format_bytes(24 * GIB), "24.00 GiB")
        self.assertEqual(format_bytes(24 * GB, binary=False), "24.00 GB")


class TestKVEstimator(unittest.TestCase):
    def test_standard_32_layer_gqa_32k_is_exact_4gib_base(self) -> None:
        # 32 layers, 8 KV heads, 128 head_dim, fp16 (2 B/elem) -> 131,072 B/tok -> 4.000 GiB @ 32,768 tok
        cfg = {
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
        }
        est = estimate_kv_from_config(cfg, tokens=32_768, kv_dtype="fp16", overhead_fraction=0.0)
        self.assertEqual(est.attention_bytes, 4 * GIB)
        self.assertEqual(est.total_bytes, 4 * GIB)
        self.assertEqual(est.bytes_per_token_steady, 131_072.0)
        self.assertEqual(est.provenance, "EXACT_LAYOUT")

    def test_quantized_kv_metadata_overhead(self) -> None:
        self.assertAlmostEqual(kv_bytes_per_element("q8", group_size=64), 1.0625)
        self.assertAlmostEqual(kv_bytes_per_element("q4", group_size=64), 0.5625)
        cfg = {"num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128}
        est_q8 = estimate_kv_from_config(cfg, tokens=32_768, kv_dtype="q8", overhead_fraction=0.0)
        est_q4 = estimate_kv_from_config(cfg, tokens=32_768, kv_dtype="q4", overhead_fraction=0.0)
        self.assertEqual(est_q8.attention_bytes, int(2.125 * GIB))
        self.assertEqual(est_q4.attention_bytes, int(1.125 * GIB))

    def test_deepseek_mla_compressed_vs_decompressed_ratio(self) -> None:
        cfg = {
            "num_hidden_layers": 61,
            "num_attention_heads": 128,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
        }
        comp = estimate_kv_from_config(cfg, tokens=8192, kv_dtype="bf16", mla_mode="compressed", overhead_fraction=0.0)
        decomp = estimate_kv_from_config(cfg, tokens=8192, kv_dtype="bf16", mla_mode="decompressed", overhead_fraction=0.0)
        ratio = decomp.mla_bytes / comp.mla_bytes
        self.assertGreater(ratio, 70.0)
        self.assertEqual(comp.provenance, "MLA_COMPRESSED")
        self.assertEqual(decomp.provenance, "MLA_DECOMPRESSED")

    def test_hybrid_attention_and_recurrent_layers(self) -> None:
        cfg = {
            "num_hidden_layers": 48,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "full_attention_interval": 4,
            "ssm_state_size": 128,
        }
        est_short = estimate_kv_from_config(cfg, tokens=1024, kv_dtype="bf16", overhead_fraction=0.0)
        est_long = estimate_kv_from_config(cfg, tokens=32_768, kv_dtype="bf16", overhead_fraction=0.0)
        # Recurrent state stays constant while attention scales with length
        self.assertGreater(est_short.recurrent_bytes, 0)
        self.assertEqual(est_short.recurrent_bytes, est_long.recurrent_bytes)
        self.assertEqual(est_long.attention_bytes, est_short.attention_bytes * 32)
        self.assertEqual(est_long.provenance, "HYBRID_LAYOUT")

    def test_file_loader_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "config.json"
            p.write_text(json.dumps({"num_hidden_layers": 16, "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 128}))
            est = estimate_kv_from_file(p, tokens=4096)
            self.assertGreater(est.total_bytes, 0)

    def test_builtin_presets_and_cli(self) -> None:
        from sluice.cli import main as cli_main
        from sluice.kv import MODEL_PRESETS, estimate_kv_from_preset

        for name in MODEL_PRESETS:
            est = estimate_kv_from_preset(name, tokens=16_384, kv_dtype="q8")
            self.assertGreater(est.total_bytes, 0)
            self.assertIn(name, est.provenance)

        self.assertEqual(cli_main(["kv", "--list-presets"]), 0)
        self.assertEqual(cli_main(["kv", "--preset", "qwen2.5-32b", "--tokens", "32768", "--dtype", "q8"]), 0)
        self.assertEqual(cli_main(["kv", "--preset", "does-not-exist"]), 2)


if __name__ == "__main__":
    unittest.main()
