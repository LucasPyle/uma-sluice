"""Bounded (64 KiB) NDJSON v1 wire protocol codec and validator."""

from __future__ import annotations

import json
from typing import Any

PROTOCOL_VERSION = 1
MAX_FRAME_BYTES = 65_536  # 64 KiB hard cap, always enforced
_MIN_INT64 = -(1 << 63)
_MAX_INT64 = (1 << 63) - 1


def _validate_int64_bounds(obj: Any) -> None:
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
        elif type(cur) is int:
            if cur < _MIN_INT64 or cur > _MAX_INT64:
                raise FrameError("bad_frame", f"integer out of 64-bit range: {cur}")


class FrameError(ValueError):
    """Raised when an incoming NDJSON line violates framing or schema rules."""

    def __init__(self, code: str, message: str, *, req_id: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.req_id = req_id


def encode_frame(payload: dict[str, Any]) -> bytes:
    """Serialize a dict as a single UTF-8 NDJSON frame, enforcing MAX_FRAME_BYTES."""
    if "v" not in payload:
        payload = {"v": PROTOCOL_VERSION, **payload}
    raw = (json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    if len(raw) > MAX_FRAME_BYTES:
        raise FrameError("frame_too_large", f"encoded frame exceeds {MAX_FRAME_BYTES} bytes")
    return raw


def decode_frame(raw_line: bytes) -> dict[str, Any]:
    """Decode and validate one NDJSON frame without crashing on hostile input."""
    if len(raw_line) > MAX_FRAME_BYTES:
        raise FrameError("bad_frame", f"frame exceeds maximum {MAX_FRAME_BYTES} bytes")
    try:
        text = raw_line.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise FrameError("bad_frame", f"invalid UTF-8: {exc}") from exc
    if not text:
        raise FrameError("bad_frame", "empty frame")
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise FrameError("bad_frame", f"malformed JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise FrameError("bad_frame", "frame must be a JSON object")

    req_id = obj.get("id")
    if req_id is not None and (isinstance(req_id, bool) or not isinstance(req_id, (int, str))):
        raise FrameError("bad_frame", "id must be int or str")

    _validate_int64_bounds(obj)

    ver = obj.get("v", PROTOCOL_VERSION)
    if isinstance(ver, bool) or ver != PROTOCOL_VERSION:
        raise FrameError("bad_frame", f"unsupported protocol version: {ver!r}", req_id=req_id)

    return obj


def ok_reply(req_id: Any, **fields: Any) -> dict[str, Any]:
    return {"v": PROTOCOL_VERSION, "id": req_id, "ok": True, **fields}


def error_reply(
    req_id: Any,
    code: str,
    message: str,
    *,
    retry_after_ms: int | None = None,
    detail: dict[str, Any] | None = None,
) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if retry_after_ms is not None:
        err["retry_after_ms"] = int(retry_after_ms)
    if detail:
        err["detail"] = detail
    return {"v": PROTOCOL_VERSION, "id": req_id, "ok": False, "error": err}
