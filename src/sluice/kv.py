"""Architecture-derived KV-cache byte estimator (zero hardcoded model name tables).

Computes exact tensor-level KV cache bounds from Hugging Face `config.json`
descriptors across MHA, GQA, sliding-window attention (SWA), DeepSeek MLA
(both compressed latent and decompressed upper bound), hybrid attention +
SSM/recurrent layers, and quantized KV caches (fp16/bf16/fp8/q8/q4).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from .units import require_non_negative_int


# Bytes per element for standard dense and MLX-style group-quantized KV caches
# (for affine q4/q8 with group_size=64 and fp16 scale+bias = 4 bytes per group:
#  q8 = 1 + 4/64 = 1.0625 B/elem, q4 = 0.5 + 4/64 = 0.5625 B/elem).
def kv_bytes_per_element(dtype: str, *, group_size: int = 64, meta_bytes_per_group: int = 4) -> float:
    key = dtype.strip().lower()
    if key in ("fp32", "float32", "f32"):
        return 4.0
    if key in ("fp16", "float16", "f16", "bf16", "bfloat16"):
        return 2.0
    if key in ("fp8", "f8", "float8", "fp8_e4m3", "fp8_e5m2"):
        return 1.0 + (meta_bytes_per_group / max(1, group_size))
    if key in ("q8", "int8", "8bit", "q8_0"):
        return 1.0 + (meta_bytes_per_group / max(1, group_size))
    if key in ("q4", "int4", "4bit", "q4_0"):
        return 0.5 + (meta_bytes_per_group / max(1, group_size))
    raise ValueError(f"unsupported KV cache dtype: {dtype!r}")


@dataclass(frozen=True)
class KVEstimate:
    """Detailed KV cache memory estimate with provenance."""

    total_bytes: int
    bytes_per_token_steady: float
    attention_bytes: int
    mla_bytes: int
    recurrent_bytes: int
    overhead_bytes: int
    provenance: str  # "EXACT_LAYOUT" | "HYBRID_LAYOUT" | "MLA_COMPRESSED" | "MLA_DECOMPRESSED"
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_bytes": self.total_bytes,
            "bytes_per_token_steady": round(self.bytes_per_token_steady, 2),
            "attention_bytes": self.attention_bytes,
            "mla_bytes": self.mla_bytes,
            "recurrent_bytes": self.recurrent_bytes,
            "overhead_bytes": self.overhead_bytes,
            "provenance": self.provenance,
            "notes": list(self.notes),
        }


def estimate_kv_from_config(
    config: dict[str, Any],
    *,
    tokens: int,
    sequences: int = 1,
    kv_dtype: str = "bf16",
    group_size: int = 64,
    page_block_tokens: int = 256,
    mla_mode: str = "decompressed",
    overhead_fraction: float = 0.15,
    restore_staging_multiplier: float = 1.0,
) -> KVEstimate:
    """Compute conservative KV-cache bytes from a model's `config.json` dict.

    Args:
        config: Parsed Hugging Face `config.json` (or `text_config` sub-dict).
        tokens: Total sequence length to price (`prompt_tokens + max_new_tokens`).
        sequences: Number of concurrent active sequences.
        kv_dtype: KV tensor representation (`bf16`, `fp16`, `fp8`, `q8`, `q4`).
        group_size: Quantization group size for q4/q8/fp8 metadata accounting.
        page_block_tokens: Allocator step/block granularity (e.g. MLX 256-token step).
        mla_mode: `"compressed"` (caches latent+rope) or `"decompressed"` (expanded K/V).
        overhead_fraction: Allocator fragmentation & prefill scratch margin (>= 0).
        restore_staging_multiplier: >1.0 when disk-tier restore stages alongside destination.
    """
    toks = require_non_negative_int(tokens, name="tokens")
    seqs = require_non_negative_int(sequences, name="sequences")
    if seqs <= 0:
        raise ValueError("sequences must be >= 1")
    if page_block_tokens <= 0:
        raise ValueError("page_block_tokens must be > 0")
    if overhead_fraction < 0.0 or not math.isfinite(overhead_fraction):
        raise ValueError("overhead_fraction must be finite and >= 0")
    if restore_staging_multiplier < 1.0 or not math.isfinite(restore_staging_multiplier):
        raise ValueError("restore_staging_multiplier must be >= 1.0")

    cfg = config.get("text_config", config) if isinstance(config.get("text_config"), dict) else config
    bpe = kv_bytes_per_element(kv_dtype, group_size=group_size)
    padded_tokens = int(math.ceil(toks / page_block_tokens) * page_block_tokens) if toks > 0 else 0

    num_layers = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or 0)
    if num_layers <= 0:
        raise ValueError("config missing positive num_hidden_layers")

    notes: list[str] = []

    # 1. DeepSeek-style Multi-Head Latent Attention (MLA)
    kv_lora_rank = cfg.get("kv_lora_rank")
    if kv_lora_rank:
        rank = int(kv_lora_rank)
        qk_rope_dim = int(cfg.get("qk_rope_head_dim") or 64)
        if mla_mode == "compressed":
            per_tok = float(num_layers * (rank + qk_rope_dim) * bpe)
            mla_bytes = int(math.ceil(per_tok * padded_tokens * seqs))
            prov = "MLA_COMPRESSED"
            notes.append("Assumes runtime caches compressed MLA latent+rope; use mla_mode='decompressed' if runtime expands K/V.")
        elif mla_mode == "decompressed":
            n_heads = int(cfg.get("num_attention_heads") or 1)
            qk_nope = int(cfg.get("qk_nope_head_dim") or 128)
            v_dim = int(cfg.get("v_head_dim") or qk_nope)
            per_tok = float(num_layers * n_heads * ((qk_nope + qk_rope_dim) + v_dim) * bpe)
            mla_bytes = int(math.ceil(per_tok * padded_tokens * seqs))
            prov = "MLA_DECOMPRESSED"
        else:
            raise ValueError(f"mla_mode must be 'compressed' or 'decompressed', got {mla_mode!r}")

        overhead = int(math.ceil(mla_bytes * overhead_fraction))
        total = int(math.ceil((mla_bytes + overhead) * restore_staging_multiplier))
        return KVEstimate(
            total_bytes=total,
            bytes_per_token_steady=per_tok * seqs,
            attention_bytes=0,
            mla_bytes=mla_bytes,
            recurrent_bytes=0,
            overhead_bytes=total - mla_bytes,
            provenance=prov,
            notes=tuple(notes),
        )

    # 2. Standard MHA / GQA / Sliding-Window / Hybrid Attention+SSM
    num_heads = int(cfg.get("num_attention_heads") or cfg.get("n_head") or 0)
    num_kv_heads = int(cfg.get("num_key_value_heads") or num_heads or 0)
    hidden_size = int(cfg.get("hidden_size") or cfg.get("n_embd") or 0)
    head_dim = int(cfg.get("head_dim") or (hidden_size // num_heads if num_heads > 0 and hidden_size > 0 else 0))
    if num_kv_heads <= 0 or head_dim <= 0:
        raise ValueError("config missing num_key_value_heads / head_dim (or hidden_size + num_attention_heads)")

    use_swa = cfg.get("use_sliding_window", True)
    sliding_window = cfg.get("sliding_window") if use_swa is not False else None
    sliding_window_pattern = cfg.get("sliding_window_pattern")
    layer_types = cfg.get("layer_types")
    full_attn_interval = cfg.get("full_attention_interval")

    full_layers = 0
    swa_layers = 0
    recurrent_layers = 0

    if isinstance(layer_types, list) and len(layer_types) == num_layers:
        for lt in layer_types:
            s = str(lt).lower()
            if ("sliding" in s or "local" in s) and sliding_window:
                swa_layers += 1
            elif any(k in s for k in ("linear", "mamba", "ssm", "recurrent", "deltanet", "gated_delta")):
                recurrent_layers += 1
            else:
                full_layers += 1
    elif isinstance(sliding_window_pattern, int) and sliding_window_pattern > 1 and sliding_window:
        # Gemma 3 style: 1 global full-attention layer every N layers, rest SWA
        for idx in range(num_layers):
            if (idx + 1) % sliding_window_pattern == 0:
                full_layers += 1
            else:
                swa_layers += 1
    elif isinstance(full_attn_interval, int) and full_attn_interval > 1:
        for idx in range(num_layers):
            if (idx + 1) % full_attn_interval == 0:
                full_layers += 1
            elif sliding_window:
                swa_layers += 1
            else:
                recurrent_layers += 1
    elif sliding_window and int(sliding_window) > 0:
        swa_layers = num_layers
    else:
        full_layers = num_layers

    # Exact K + V bytes per layer per token
    per_layer_per_tok = 2.0 * num_kv_heads * head_dim * bpe
    full_bytes = int(math.ceil(full_layers * per_layer_per_tok * padded_tokens * seqs))

    swa_tokens = min(padded_tokens, int(sliding_window)) if (swa_layers > 0 and sliding_window) else padded_tokens
    swa_bytes = int(math.ceil(swa_layers * per_layer_per_tok * swa_tokens * seqs))
    attention_bytes = full_bytes + swa_bytes

    # Recurrent/SSM state is O(1) in sequence length per sequence
    recurrent_bytes = 0
    if recurrent_layers > 0:
        d_state = int(cfg.get("ssm_state_size") or cfg.get("linear_key_head_dim") or cfg.get("d_state") or 128)
        d_conv = int(cfg.get("conv_kernel") or cfg.get("linear_conv_kernel_dim") or cfg.get("d_conv") or 4)
        d_inner = int(cfg.get("linear_num_value_heads", num_kv_heads) * int(cfg.get("linear_value_head_dim", head_dim)))
        # Conservative recurrent + conv state in fp32 (4 B/elem)
        per_rec_layer = (d_inner * d_state + d_inner * d_conv) * 4
        recurrent_bytes = recurrent_layers * per_rec_layer * seqs
        notes.append(f"Hybrid architecture: {full_layers} full-attn, {swa_layers} SWA, {recurrent_layers} recurrent layers.")

    base_bytes = attention_bytes + recurrent_bytes
    overhead = int(math.ceil(base_bytes * overhead_fraction))
    total = int(math.ceil((base_bytes + overhead) * restore_staging_multiplier))

    steady_per_tok = float(full_layers * per_layer_per_tok * seqs)
    if swa_layers > 0 and (not sliding_window or toks <= int(sliding_window)):
        steady_per_tok += float(swa_layers * per_layer_per_tok * seqs)

    prov = "HYBRID_LAYOUT" if (recurrent_layers > 0 or (full_layers > 0 and swa_layers > 0)) else "EXACT_LAYOUT"
    return KVEstimate(
        total_bytes=total,
        bytes_per_token_steady=steady_per_tok,
        attention_bytes=attention_bytes,
        mla_bytes=0,
        recurrent_bytes=recurrent_bytes,
        overhead_bytes=total - base_bytes,
        provenance=prov,
        notes=tuple(notes),
    )


# Reference Hugging Face architecture presets for quick CLI estimation (`sluice kv --preset <name>`).
MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "llama-3.1-8b": {
        "model_type": "llama",
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
    },
    "llama-3.3-70b": {
        "model_type": "llama",
        "num_hidden_layers": 80,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
    },
    "qwen2.5-32b": {
        "model_type": "qwen2",
        "num_hidden_layers": 64,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "use_sliding_window": False,
    },
    "qwen2.5-72b": {
        "model_type": "qwen2",
        "num_hidden_layers": 80,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "use_sliding_window": False,
    },
    "gemma-3-27b": {
        "model_type": "gemma3_text",
        "num_hidden_layers": 62,
        "num_attention_heads": 32,
        "num_key_value_heads": 16,
        "head_dim": 128,
        "sliding_window": 1024,
        "sliding_window_pattern": 6,
    },
    "deepseek-r1-671b": {
        "model_type": "deepseek_v3",
        "num_hidden_layers": 61,
        "num_attention_heads": 128,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "qk_nope_head_dim": 128,
        "v_head_dim": 128,
    },
}


def estimate_kv_from_preset(preset_name: str, **kwargs: Any) -> KVEstimate:
    """Estimate KV cache bytes from a built-in reference model preset."""
    key = preset_name.strip().lower()
    cfg = MODEL_PRESETS.get(key)
    if cfg is None:
        avail = ", ".join(sorted(MODEL_PRESETS))
        raise ValueError(f"unknown preset {preset_name!r}; available presets: {avail}")
    est = estimate_kv_from_config(cfg, **kwargs)
    return KVEstimate(
        total_bytes=est.total_bytes,
        bytes_per_token_steady=est.bytes_per_token_steady,
        attention_bytes=est.attention_bytes,
        mla_bytes=est.mla_bytes,
        recurrent_bytes=est.recurrent_bytes,
        overhead_bytes=est.overhead_bytes,
        provenance=f"PRESET:{key} ({est.provenance})",
        notes=est.notes,
    )


def estimate_kv_from_file(config_path: str | Path, **kwargs: Any) -> KVEstimate:
    """Load a Hugging Face `config.json` from disk and estimate KV cache bytes."""
    path = Path(config_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object in {path}")
    return estimate_kv_from_config(data, **kwargs)
