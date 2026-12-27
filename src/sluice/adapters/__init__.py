"""Runtime adapters for MLX, PyTorch MPS, Ollama, llama.cpp, and supervised CLI commands."""

from .llamacpp import erase_slot, list_slots, make_llamacpp_shed_handler, shed_idle_slots
from .mlx import apply_mlx_ceilings, trim_mlx_cache, unwire_mlx
from .mps import apply_mps_ceilings, trim_mps_cache
from .ollama import list_loaded_models, make_ollama_shed_handler, shed_model, total_vram_bytes

__all__ = [
    "apply_mlx_ceilings",
    "trim_mlx_cache",
    "unwire_mlx",
    "apply_mps_ceilings",
    "trim_mps_cache",
    "list_loaded_models",
    "total_vram_bytes",
    "shed_model",
    "make_ollama_shed_handler",
    "list_slots",
    "erase_slot",
    "shed_idle_slots",
    "make_llamacpp_shed_handler",
]
