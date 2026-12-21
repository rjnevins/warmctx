"""Session identity, token-prefix comparison, and compact token storage."""

from __future__ import annotations

import re
import sys
import zlib
from array import array
from typing import Any

from .util import canonical_json, get_header, sha256_hex

# Ordered by priority. X-WarmCtx-Session is ours; the other two are emitted by
# common agent harnesses and make WarmCtx work without extra configuration.
SESSION_HEADERS = ("X-WarmCtx-Session", "X-Session-ID", "X-Conversation-ID")

_SAFE_SESSION_ID = re.compile(r"^[A-Za-z0-9._:@+/=-]{1,128}$")


def normalize_session_id(raw: Any) -> str | None:
    """Return a safe session label, hashing unsafe values; None when empty."""
    if not isinstance(raw, str):
        return None
    raw = raw.strip()
    if not raw:
        return None
    if _SAFE_SESSION_ID.match(raw):
        return raw
    return "sid-" + sha256_hex(raw)[:20]


def session_key(session_id: str) -> str:
    return sha256_hex("sid:" + session_id)[:32]


def derive_session(headers: Any, payload: dict[str, Any]) -> tuple[str, str, str | None]:
    """Return (session_id, key, source).

    source is "header" for explicit ids, or "auto" for the stable fallback
    derived from the first user message. key is a short stable hash used for
    storage and never contains user text.
    """
    for name in SESSION_HEADERS:
        raw = get_header(headers, name)
        session_id = normalize_session_id(raw)
        if session_id is not None:
            return session_id, session_key(session_id), "header"

    messages = payload.get("messages") or []
    anchor: Any = messages
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "user":
            anchor = ["first-user", message.get("content")]
            break
    digest = sha256_hex(canonical_json(anchor))[:16]
    session_id = f"auto-{digest}"
    return session_id, sha256_hex("sid:" + session_id)[:32], "auto"


def lcp_len(a: Any, b: Any, block: int = 2048) -> int:
    """Longest common prefix length of two integer sequences.

    Compares whole blocks at C speed, then scans only the first mismatching
    block. Arrays and lists with equality and slicing both work.
    """
    if not a or not b:
        return 0
    n = min(len(a), len(b))
    i = 0
    while i + block <= n and a[i : i + block] == b[i : i + block]:
        i += block
    end = min(n, i + block)
    while i < end and a[i] == b[i]:
        i += 1
    return i


def probe_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """The subset of a chat request that affects the rendered prompt."""
    out: dict[str, Any] = {
        "messages": payload.get("messages") or [],
        "add_generation_prompt": True,
    }
    for key in (
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "chat_template_kwargs",
        "reasoning_effort",
        "continue_final_message",
    ):
        if key in payload:
            out[key] = payload[key]
    return out


def is_multimodal(payload: dict[str, Any]) -> bool:
    """True when a request carries non-text content parts (v0.1 bypasses these)."""
    for message in payload.get("messages") or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    return True
                if part.get("type") not in ("text", "input_text"):
                    return True
    return False


def pack_tokens(tokens: Any) -> bytes:
    """Pack token ids as zlib-compressed little-endian uint32."""
    a = tokens if isinstance(tokens, array) else array("I", tokens)
    if sys.byteorder != "little":
        a = array("I", a)
        a.byteswap()
    return zlib.compress(a.tobytes(), 3)


def unpack_tokens(blob: bytes) -> array:
    a = array("I")
    a.frombytes(zlib.decompress(blob))
    if sys.byteorder != "little":
        a.byteswap()
    return a
