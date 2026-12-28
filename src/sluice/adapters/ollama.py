"""Stdlib-only Ollama runtime adapter (live VRAM residency & cooperative model shedding).

Solves the mmap clean-page blindspot: Ollama's GGUF file-backed pages may not appear
fully in `ri_phys_footprint`, so `/api/ps` provides exact `size_vram` residency and
`keep_alive: 0` enables verified `shed` reclamation.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


def _validate_local_base_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"invalid Ollama base_url: {base_url!r}")
    return url


def list_loaded_models(base_url: str = "http://127.0.0.1:11434", *, timeout: float = 2.0) -> list[dict[str, Any]]:
    """Query Ollama `/api/ps` for currently resident models and exact VRAM/RAM byte sizes."""
    url = _validate_local_base_url(base_url) + "/api/ps"
    req = Request(url, method="GET")
    with urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("models") if isinstance(data, dict) else []
    out: list[dict[str, Any]] = []
    for m in models or []:
        if not isinstance(m, dict):
            continue
        out.append({
            "name": str(m.get("name") or m.get("model") or ""),
            "size_bytes": int(m.get("size") or 0),
            "size_vram_bytes": int(m.get("size_vram") or 0),
            "expires_at": m.get("expires_at"),
        })
    return out


def total_vram_bytes(base_url: str = "http://127.0.0.1:11434", *, timeout: float = 2.0) -> int:
    return sum(int(m["size_vram_bytes"]) for m in list_loaded_models(base_url, timeout=timeout))


def shed_model(
    model_name: str,
    base_url: str = "http://127.0.0.1:11434",
    *,
    timeout: float = 5.0,
    verify: bool = True,
) -> dict[str, Any]:
    """Request immediate model unload via `keep_alive: 0` and optionally verify via `/api/ps`."""
    base = _validate_local_base_url(base_url)
    before = list_loaded_models(base, timeout=min(timeout, 2.0)) if verify else []
    before_vram = sum(m["size_vram_bytes"] for m in before if m["name"] == model_name)

    body = json.dumps({"model": model_name, "keep_alive": 0, "prompt": ""}).encode("utf-8")
    req = Request(f"{base}/api/generate", data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(req, timeout=timeout) as resp:
            _ = resp.read()
        requested = True
        error = None
    except (HTTPError, URLError, OSError) as exc:
        requested = False
        error = str(exc)[:180]

    still_loaded = False
    after_vram = 0
    if verify and requested:
        try:
            after = list_loaded_models(base, timeout=min(timeout, 2.0))
            still_loaded = any(m["name"] == model_name for m in after)
            after_vram = sum(m["size_vram_bytes"] for m in after if m["name"] == model_name)
        except Exception:
            still_loaded = True

    verified_unloaded = bool(requested and verify and not still_loaded)
    return {
        "model": model_name,
        "shed_requested": requested,
        "verified_unloaded": verified_unloaded,
        "freed_vram_est_bytes": max(0, before_vram - after_vram) if verified_unloaded else 0,
        "error": error,
    }


def make_ollama_shed_handler(base_url: str = "http://127.0.0.1:11434", *, keep_models: set[str] | None = None):
    """Build an `on_shed` callback for `Broker.lease(..., caps=('shed',))`."""
    protected = set(keep_models or ())

    def _on_shed(event: dict[str, Any]) -> int:
        freed = 0
        try:
            loaded = list_loaded_models(base_url, timeout=2.0)
        except Exception:
            return 0
        # Unload largest non-protected resident models first
        victims = [m for m in loaded if m["name"] not in protected]
        victims.sort(key=lambda m: int(m["size_vram_bytes"]), reverse=True)
        need = int(event.get("need_gpu_bytes") or event.get("need_unified_bytes") or 0)
        for v in victims:
            rep = shed_model(v["name"], base_url=base_url, verify=True)
            freed += int(rep.get("freed_vram_est_bytes") or 0)
            if need > 0 and freed >= need:
                break
        return freed

    return _on_shed
