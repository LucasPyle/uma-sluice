"""Stdlib-only llama.cpp (`llama-server`) adapter for slot inspection and cooperative cache shedding."""

from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


def _validate_base_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"invalid llama.cpp base_url: {base_url!r}")
    return url


def list_slots(base_url: str = "http://127.0.0.1:8080", *, timeout: float = 2.0) -> list[dict[str, Any]]:
    """Query `GET /slots` on llama-server."""
    url = _validate_base_url(base_url) + "/slots"
    req = Request(url, method="GET")
    with urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, list):
        return []
    out: list[dict[str, Any]] = []
    for s in data:
        if not isinstance(s, dict):
            continue
        out.append({
            "id": int(s.get("id", 0)),
            "is_processing": bool(s.get("is_processing", False)),
            "n_ctx": int(s.get("n_ctx", 0)),
            "n_past": int(s.get("n_past", 0)),
        })
    return out


def erase_slot(slot_id: int, base_url: str = "http://127.0.0.1:8080", *, timeout: float = 2.0) -> dict[str, Any]:
    """Erase cached KV tokens in one idle slot via `POST /slots/{id}?action=erase`."""
    base = _validate_base_url(base_url)
    req = Request(f"{base}/slots/{int(slot_id)}?action=erase", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            payload = json.loads(raw) if raw.strip() else {}
        return {"slot_id": int(slot_id), "erased": True, "detail": payload, "error": None}
    except (HTTPError, URLError, OSError, json.JSONDecodeError) as exc:
        return {"slot_id": int(slot_id), "erased": False, "detail": {}, "error": str(exc)[:180]}


def shed_idle_slots(base_url: str = "http://127.0.0.1:8080", *, timeout: float = 3.0) -> dict[str, Any]:
    """Erase all idle slots holding cached prompt tokens."""
    slots = list_slots(base_url, timeout=timeout)
    erased_ids: list[int] = []
    errors: list[str] = []
    for s in slots:
        if not s["is_processing"]:
            rep = erase_slot(s["id"], base_url=base_url, timeout=timeout)
            if rep["erased"]:
                erased_ids.append(s["id"])
            elif rep["error"]:
                errors.append(rep["error"])
    return {"total_slots": len(slots), "erased_slot_ids": erased_ids, "errors": errors}


def make_llamacpp_shed_handler(base_url: str = "http://127.0.0.1:8080"):
    """Build an `on_shed` callback for `Broker.lease(..., caps=('shed',))`."""

    def _on_shed(event: dict[str, Any]) -> int:
        try:
            shed_idle_slots(base_url, timeout=2.0)
        except Exception:
            pass
        return 0

    return _on_shed
