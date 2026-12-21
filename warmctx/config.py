"""Runtime configuration and engine identity."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .util import canonical_json, sha256_hex


@dataclass
class ServeConfig:
    host: str = "127.0.0.1"
    port: int = 8737
    upstream_url: str = "http://127.0.0.1:8080"
    cache_dir: Path = field(default_factory=lambda: Path.home() / ".warmctx")
    engine_dir: Path | None = None
    max_cache_gb: float = 20.0
    min_match_tokens: int = 64
    queue_timeout: float = 600.0
    upstream_timeout: float = 3600.0
    upstream_api_key: str | None = None
    reset_slots: bool = True
    token_probe: bool = True
    max_body_bytes: int = 64 * 1024 * 1024
    quarantine_after: int = 2
    ttl_hours: float = 0.0
    max_session_gb: float = 0.0

    def resolved_engine_dir(self) -> Path:
        if self.engine_dir is not None:
            return Path(self.engine_dir).expanduser()
        return Path(self.cache_dir).expanduser() / "engine"

    @property
    def max_cache_bytes(self) -> int:
        if self.max_cache_gb <= 0:
            return 0  # unlimited
        return int(self.max_cache_gb * 1024**3)

    @property
    def max_session_bytes(self) -> int:
        if self.max_session_gb <= 0:
            return 0  # unlimited
        return int(self.max_session_gb * 1024**3)

    @property
    def ttl_seconds(self) -> float:
        if self.ttl_hours <= 0:
            return 0.0
        return float(self.ttl_hours) * 3600.0


def engine_fingerprint(props: dict[str, Any], slots: list[dict[str, Any]]) -> str:
    """Identity of everything a saved KV state depends on.

    The model file's local size/mtime is included when visible on this host,
    so replacing a GGUF at the same path invalidates old state.
    """
    info: dict[str, Any] = {
        "build_info": props.get("build_info"),
        "model_path": props.get("model_path"),
        "model_ftype": props.get("model_ftype"),
        "bos_token": props.get("bos_token"),
        "eos_token": props.get("eos_token"),
        "chat_template_sha": sha256_hex(props.get("chat_template") or ""),
        "slots": sorted(
            (int(s.get("id", -1)), int(s.get("n_ctx") or 0)) for s in slots
        ),
    }
    model_path = props.get("model_path")
    if isinstance(model_path, str) and os.path.isfile(model_path):
        try:
            st = os.stat(model_path)
            info["model_file"] = [st.st_size, st.st_mtime_ns]
        except OSError:
            pass
    return sha256_hex(canonical_json(info))
