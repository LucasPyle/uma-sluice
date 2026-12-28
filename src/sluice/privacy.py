"""PrefixWall v2 — Honest, red-teamed multi-tenant KV-cache isolation.

Key design principles:
1. Strict ALLOWLISTS instead of leaky denylists (client-supplied `cache_salt`,
   `cache_control`, `n_keep`, `n_cache_reuse`, `kv_transfer_params`, `id_slot`, etc.
   are rejected before requests ever reach an upstream backend).
2. Explicit backend capability matrix: prefers native backend isolation (`vllm`
   `cache_salt`, `omlx` `X-oMLX-Cache: off`, `llamacpp` `cache_prompt: false`) and
   fails closed on backends without verified isolation (e.g. shared `ollama`).
3. HMAC-SHA256 per-principal namespace salts so authenticated principals keep their
   *own* multi-turn KV caching without cross-principal hits.
4. Tokenizer render-and-assert verification (`verify_template_nonce_position`): proves
   that an injected nonce precedes every request-derived token (system, tools, user)
   on the model's actual chat template before allowing prompt-level isolation.

Honest boundary: prevents cross-principal prefix-cache hits on verified backends and
templates. Does not eliminate all timing side channels (batching contention or
eviction Prime+Probe require per-principal LRU quotas or separate runtime processes).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from enum import StrEnum
import hashlib
import hmac
import secrets
from typing import Any, Callable


class PrivacyMode(StrEnum):
    SHARED = "shared"
    PRINCIPAL = "principal"
    STATELESS = "stateless"


@dataclass(frozen=True)
class BackendPrivacyCapabilities:
    kind: str
    supports_native_salt: bool
    native_salt_field: str | None
    supports_stateless_bypass: bool
    stateless_headers: tuple[tuple[str, str], ...] = ()
    stateless_body_overrides: tuple[tuple[str, Any], ...] = ()
    supports_prompt_nonce_fallback: bool = False
    notes: str = ""


BACKEND_CAPABILITIES: dict[str, BackendPrivacyCapabilities] = {
    "vllm": BackendPrivacyCapabilities(
        kind="vllm",
        supports_native_salt=True,
        native_salt_field="cache_salt",
        supports_stateless_bypass=True,
        supports_prompt_nonce_fallback=False,
        notes="vLLM V1 folds cache_salt into block-0 prefix hash.",
    ),
    "omlx": BackendPrivacyCapabilities(
        kind="omlx",
        supports_native_salt=False,
        native_salt_field=None,
        supports_stateless_bypass=True,
        stateless_headers=(("X-oMLX-Cache", "off"),),
        supports_prompt_nonce_fallback=True,
        notes="oMLX honors X-oMLX-Cache: off for prefix bypass; pair with render-verified nonce as defense-in-depth.",
    ),
    "llamacpp": BackendPrivacyCapabilities(
        kind="llamacpp",
        supports_native_salt=False,
        native_salt_field=None,
        supports_stateless_bypass=True,
        stateless_body_overrides=(("cache_prompt", False),),
        supports_prompt_nonce_fallback=True,
        notes="llama-server disables KV reuse with cache_prompt=false.",
    ),
    "mlx_lm": BackendPrivacyCapabilities(
        kind="mlx_lm",
        supports_native_salt=False,
        native_salt_field=None,
        supports_stateless_bypass=False,
        supports_prompt_nonce_fallback=True,
        notes="mlx_lm.server has no native cache_salt; principal mode requires render-verified nonce, strict stateless requires isolated process.",
    ),
    "ollama": BackendPrivacyCapabilities(
        kind="ollama",
        supports_native_salt=False,
        native_salt_field=None,
        supports_stateless_bypass=False,
        supports_prompt_nonce_fallback=False,
        notes="Ollama exposes no cross-principal KV isolation API; do not share across untrusted principals.",
    ),
}

# Strict top-level payload ALLOWLISTS for isolated/stateless principals.
# Anything outside these sets (including client-supplied cache_salt, cache_control,
# previous_response_id, id_slot, n_keep, n_cache_reuse, kv_transfer_params, extra_body) is rejected.
ALLOWED_OPENAI_CHAT_FIELDS: frozenset[str] = frozenset({
    "model", "messages", "temperature", "top_p", "n", "stream", "stream_options",
    "stop", "max_tokens", "max_completion_tokens", "presence_penalty", "frequency_penalty",
    "logit_bias", "logprobs", "top_logprobs", "response_format", "seed",
    "tools", "tool_choice", "parallel_tool_calls", "reasoning_effort",
})

ALLOWED_OPENAI_COMPLETIONS_FIELDS: frozenset[str] = frozenset({
    "model", "prompt", "temperature", "top_p", "n", "stream", "stop",
    "max_tokens", "presence_penalty", "frequency_penalty", "seed", "echo", "logprobs",
})

ALLOWED_ANTHROPIC_MESSAGES_FIELDS: frozenset[str] = frozenset({
    "model", "messages", "system", "max_tokens", "temperature", "top_p", "top_k",
    "stop_sequences", "stream", "tools", "tool_choice", "thinking", "metadata",
})

ALLOWED_EMBEDDINGS_FIELDS: frozenset[str] = frozenset({
    "model", "input", "encoding_format", "dimensions",
})

_FORBIDDEN_NESTED_KEYS: frozenset[str] = frozenset({
    "cache_control", "cache_salt", "cache_key", "cache_id", "prompt_cache_key",
})


@dataclass(frozen=True)
class TemplateVerification:
    passed: bool
    nonce_index: int
    earliest_user_canary_index: int
    reason: str


@dataclass(frozen=True)
class IsolationReceipt:
    mode: str
    backend_kind: str
    mechanism: str
    template_verified: bool
    caveat: str


def derive_principal_salt(server_key: bytes, principal: str, *, namespace: str = "default") -> str:
    """Derive a deterministic 128-bit hex salt per authenticated principal (preserves own caching)."""
    if not server_key or len(server_key) < 16:
        raise ValueError("server_key must be at least 16 random bytes")
    if not principal or not principal.strip():
        raise ValueError("principal must be non-empty")
    mac = hmac.new(server_key, f"{principal}\x00{namespace}".encode("utf-8"), hashlib.sha256)
    return mac.hexdigest()[:32]


def validate_allowlist(path: str, payload: dict[str, Any]) -> None:
    """Enforce strict endpoint allowlists and reject nested cache_control/salt fields."""
    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")
    if path == "/v1/chat/completions":
        allowed = ALLOWED_OPENAI_CHAT_FIELDS
    elif path == "/v1/completions":
        allowed = ALLOWED_OPENAI_COMPLETIONS_FIELDS
    elif path == "/v1/messages":
        allowed = ALLOWED_ANTHROPIC_MESSAGES_FIELDS
    elif path == "/v1/embeddings":
        allowed = ALLOWED_EMBEDDINGS_FIELDS
    else:
        raise ValueError(f"unsupported endpoint for isolated validation: {path!r}")

    disallowed = sorted(set(payload.keys()) - allowed)
    if disallowed:
        raise PermissionError(f"Fields not permitted on isolated {path}: {', '.join(disallowed)}")

    # Recursive check for nested cache_control / salt injection inside content blocks or tools
    stack: list[Any] = [payload]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            bad = _FORBIDDEN_NESTED_KEYS.intersection(cur.keys())
            if bad:
                raise PermissionError(f"Nested caching fields forbidden: {', '.join(sorted(bad))}")
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)

    if "stream" in payload and type(payload["stream"]) is not bool:
        raise ValueError("stream must be a boolean")


def verify_template_nonce_position(
    render_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], str],
) -> TemplateVerification:
    """Render-and-assert check proving a position-0 system nonce precedes all request-derived content.

    `render_fn(messages, tools)` should invoke the model's real tokenizer chat template
    and return the rendered prompt string. Catches templates that reorder system prompts
    (e.g. Mistral) or inject tool schemas before the system message (e.g. Llama 3.x tools).
    """
    nonce_sentinel = "SLUICE_NONCE_SENTINEL_7F3A"
    sys_canary = "SLUICE_CANARY_SYSTEM_91B2"
    tool_canary = "sluice_canary_tool_44c8"
    user_canary = "SLUICE_CANARY_USER_0E5D"

    messages = [
        {"role": "system", "content": f"{nonce_sentinel}\n{sys_canary}"},
        {"role": "user", "content": user_canary},
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": tool_canary,
                "description": "Canary tool for prefix ordering check",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    try:
        rendered = render_fn(messages, tools)
    except Exception as exc:
        return TemplateVerification(False, -1, -1, f"template render raised: {exc}")

    nonce_idx = rendered.find(nonce_sentinel)
    if nonce_idx < 0:
        return TemplateVerification(False, -1, -1, "nonce sentinel missing from rendered template")

    canary_indices = [idx for c in (sys_canary, tool_canary, user_canary) if (idx := rendered.find(c)) >= 0]
    if not canary_indices:
        return TemplateVerification(False, nonce_idx, -1, "canaries missing from rendered template")
    earliest = min(canary_indices)
    if nonce_idx >= earliest:
        return TemplateVerification(
            False,
            nonce_idx,
            earliest,
            f"request-derived content (offset {earliest}) precedes nonce (offset {nonce_idx}); template fails isolation check",
        )
    return TemplateVerification(True, nonce_idx, earliest, "nonce strictly precedes system, tool, and user canaries")


def _inject_bare_salt(path: str, out: dict[str, Any], salt: str) -> dict[str, Any]:
    """Prepend compact bare salt tag (avoids verbose instruction tokens that models repeat)."""
    tag = f"[{salt}]\n"
    if path == "/v1/chat/completions":
        msgs = out.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise ValueError("messages must be a non-empty list")
        first = msgs[0]
        if isinstance(first, dict) and first.get("role") == "system":
            c = first.get("content")
            if isinstance(c, str):
                first["content"] = tag + c
            elif isinstance(c, list):
                first["content"] = [{"type": "text", "text": tag}, *c]
            else:
                msgs.insert(0, {"role": "system", "content": tag})
        else:
            msgs.insert(0, {"role": "system", "content": tag})
        return out
    if path == "/v1/completions":
        if not isinstance(out.get("prompt"), str):
            raise ValueError("prompt must be a string")
        out["prompt"] = tag + out["prompt"]
        return out
    if path == "/v1/messages":
        sys_p = out.get("system", "")
        if isinstance(sys_p, str):
            out["system"] = tag + sys_p
        elif isinstance(sys_p, list):
            out["system"] = [{"type": "text", "text": tag}, *sys_p]
        else:
            raise ValueError("invalid Anthropic system prompt")
        return out
    return out


def prepare_isolated_request(
    *,
    path: str,
    payload: dict[str, Any],
    mode: PrivacyMode,
    backend_kind: str,
    principal: str = "",
    server_key: bytes | None = None,
    namespace: str = "default",
    template_verified: bool = False,
) -> tuple[dict[str, Any], dict[str, str], IsolationReceipt]:
    """Prepare a validated, cache-isolated upstream request and return `(payload, headers, receipt)`.

    Fails closed (`PermissionError`) if the requested privacy mode is not supported
    by `backend_kind` or if disallowed stateful/caching fields are present.
    """
    if mode == PrivacyMode.SHARED:
        return (
            copy.deepcopy(payload),
            {},
            IsolationReceipt(
                mode=mode.value,
                backend_kind=backend_kind,
                mechanism="none_shared",
                template_verified=False,
                caveat="Shared prefix cache explicitly authorized by caller.",
            ),
        )

    validate_allowlist(path, payload)
    caps = BACKEND_CAPABILITIES.get(backend_kind.strip().lower())
    if caps is None:
        raise PermissionError(f"Unknown backend {backend_kind!r}: refusing {mode.value} isolation without verified capability matrix")

    out = copy.deepcopy(payload)
    headers: dict[str, str] = {}
    caveat = (
        "Prevents cross-principal prefix-cache hits on verified backends/templates; "
        "does not eliminate batching contention or eviction timing channels."
    )

    if path == "/v1/embeddings":
        if mode == PrivacyMode.STATELESS and not caps.supports_stateless_bypass:
            raise PermissionError(f"Backend {caps.kind!r} lacks verified stateless embedding bypass")
        for k, v in caps.stateless_headers:
            headers[k] = v
        return out, headers, IsolationReceipt(mode.value, caps.kind, "allowlist+headers", False, caveat)

    if mode == PrivacyMode.STATELESS:
        if not caps.supports_stateless_bypass:
            raise PermissionError(f"Backend {caps.kind!r} does not support verified stateless KV bypass")
        for k, v in caps.stateless_headers:
            headers[k] = v
        for k, v in caps.stateless_body_overrides:
            out[k] = v
        if caps.supports_native_salt and caps.native_salt_field:
            out[caps.native_salt_field] = secrets.token_hex(16)
            mech = f"native_{caps.native_salt_field}+stateless_bypass"
        elif caps.supports_prompt_nonce_fallback and template_verified:
            _inject_bare_salt(path, out, secrets.token_hex(16))
            mech = "stateless_bypass+verified_ephemeral_nonce"
        else:
            mech = "stateless_bypass_only"
        return out, headers, IsolationReceipt(mode.value, caps.kind, mech, template_verified, caveat)

    # PrivacyMode.PRINCIPAL
    if server_key is None:
        raise ValueError("server_key is required for PrivacyMode.PRINCIPAL")
    salt = derive_principal_salt(server_key, principal, namespace=namespace)
    if caps.supports_native_salt and caps.native_salt_field:
        out[caps.native_salt_field] = salt
        return out, headers, IsolationReceipt(mode.value, caps.kind, f"native_{caps.native_salt_field}_hmac", True, caveat)

    if caps.supports_prompt_nonce_fallback:
        if not template_verified:
            raise PermissionError(
                f"Backend {caps.kind!r} lacks native cache_salt; pass template_verified=True only after verify_template_nonce_position() succeeds"
            )
        _inject_bare_salt(path, out, salt)
        return out, headers, IsolationReceipt(mode.value, caps.kind, "verified_hmac_prompt_salt", True, caveat)

    raise PermissionError(f"Backend {caps.kind!r} cannot isolate principals safely ({caps.notes})")
