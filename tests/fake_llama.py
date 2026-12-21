"""In-process fake llama-server used by the unit/integration tests.

It implements the subset of llama-server's HTTP API WarmCtx depends on:
/props, /slots, /slots/{id}?action=save|restore|erase, /apply-template,
/tokenize, /health and /v1/chat/completions (streaming and non-streaming).
Token ids are UTF-8 bytes, so prefix reuse is exact and easy to reason about.
"""

from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from warmctx.util import sha256_hex


def render_prompt(payload: dict[str, Any]) -> str:
    parts: list[str] = []
    if payload.get("tools"):
        parts.append("TOOLS:" + json.dumps(payload["tools"], ensure_ascii=False) + "\n")
    for message in payload.get("messages") or []:
        role = message.get("role", "")
        content = message.get("content")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        parts.append(f"<{role}>{content}</{role}>\n")
    parts.append("<assistant>")
    return "".join(parts)


def tokenize_text(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def lcp(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def reply_text(payload: dict[str, Any]) -> str:
    return "r-" + sha256_hex(json.dumps(payload.get("messages"), ensure_ascii=False))[:10]


class FakeSlot:
    def __init__(self, slot_id: int, n_ctx: int) -> None:
        self.id = slot_id
        self.n_ctx = n_ctx
        self.tokens: list[int] | None = None
        self.processing = False
        self.lock = threading.Lock()

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "n_ctx": self.n_ctx,
            "is_processing": self.processing,
            "n_prompt_tokens": len(self.tokens or []),
        }


class FakeLlama:
    def __init__(
        self,
        slots: int = 1,
        n_ctx: int = 32768,
        storage_dir: str | os.PathLike[str] = "/tmp/fake-llama-slots",
        *,
        prefill_ms_per_token: float = 0.05,
        chat_delay: float = 0.0,
        restore_mode: str = "ok",
    ) -> None:
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.build_info = "fake-b1-abc123"
        self.model_path = "/models/fake-model.gguf"
        self.model_alias = "fake-model"
        self.chat_template = "{{ fake }}"
        self.slots = [FakeSlot(i, n_ctx) for i in range(slots)]
        self.slots_lock = threading.Lock()
        self.prefill_ms_per_token = prefill_ms_per_token
        self.chat_delay = chat_delay
        self.restore_mode = restore_mode  # ok | silent_miss | fail400 | fail500
        self.fail_chat = False
        self.requests: list[dict[str, Any]] = []
        self.requests_lock = threading.Lock()
        self.calls: list[tuple[str, str]] = []
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # -- lifecycle --------------------------------------------------------

    def start(self) -> "FakeLlama":
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def _body(self) -> bytes:
                length = int(self.headers.get("Content-Length") or 0)
                return self.rfile.read(length) if length else b""

            def _json(self, payload: Any, status: int = 200, headers: dict | None = None) -> None:
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(data)

            def _err(self, status: int, message: str) -> None:
                self._json({"error": {"message": message}}, status=status)

            def do_GET(self):  # noqa: N802
                path = urlsplit(self.path).path
                fake.calls.append(("GET", path))
                if path == "/health":
                    self._json({"status": "ok"})
                elif path == "/props":
                    self._json(
                        {
                            "build_info": fake.build_info,
                            "model_path": fake.model_path,
                            "model_alias": fake.model_alias,
                            "model_ftype": "Q4_K_M",
                            "bos_token": "<s>",
                            "eos_token": "</s>",
                            "chat_template": fake.chat_template,
                            "total_slots": len(fake.slots),
                        }
                    )
                elif path == "/slots":
                    with fake.slots_lock:
                        self._json([s.public() for s in fake.slots])
                else:
                    self._err(404, f"unknown path {path}")

            def do_POST(self):  # noqa: N802
                parsed = urlsplit(self.path)
                path = parsed.path
                fake.calls.append(("POST", path))
                body = self._body()
                try:
                    payload = json.loads(body.decode("utf-8")) if body else {}
                except ValueError:
                    self._err(400, "bad json")
                    return
                if path == "/apply-template":
                    self._json({"prompt": render_prompt(payload)})
                    return
                if path == "/tokenize":
                    self._json({"tokens": tokenize_text(payload.get("content", ""))})
                    return
                if path.startswith("/slots/"):
                    self._slot_action(path, parse_qs(parsed.query), payload)
                    return
                if path == "/v1/chat/completions":
                    self._chat(payload)
                    return
                self._err(404, f"unknown path {path}")

            def _slot_action(self, path: str, query: dict, payload: dict) -> None:
                try:
                    slot_id = int(path.split("/")[-1])
                    slot = fake.slots[slot_id]
                except (ValueError, IndexError):
                    self._err(404, "bad slot")
                    return
                action = (query.get("action") or [""])[0]
                filename = payload.get("filename")
                if action == "erase":
                    with slot.lock:
                        slot.tokens = []
                    self._json({"id_slot": slot_id, "n_erased": 0})
                    return
                if not isinstance(filename, str) or os.path.basename(filename) != filename:
                    self._err(400, "bad filename")
                    return
                file_path = fake.storage_dir / filename
                if action == "save":
                    with slot.lock:
                        if not slot.tokens:
                            self._err(400, "nothing to save")
                            return
                        tokens = list(slot.tokens)
                    data = json.dumps(tokens).encode("utf-8")
                    file_path.write_bytes(data)
                    self._json(
                        {
                            "id_slot": slot_id,
                            "filename": filename,
                            "n_saved": len(tokens),
                            "n_written": len(data),
                            "timings": {"save_ms": 0.1},
                        }
                    )
                    return
                if action == "restore":
                    if not file_path.is_file():
                        self._err(404, "snapshot not found")
                        return
                    tokens = json.loads(file_path.read_text())
                    if fake.restore_mode == "fail400":
                        self._err(400, "incompatible snapshot")
                        return
                    if fake.restore_mode == "fail500":
                        self._err(500, "restore failed")
                        return
                    with slot.lock:
                        slot.tokens = [] if fake.restore_mode == "silent_miss" else tokens
                    self._json(
                        {
                            "id_slot": slot_id,
                            "filename": filename,
                            "n_restored": len(tokens),
                            "n_read": file_path.stat().st_size,
                            "timings": {"restore_ms": 0.1},
                        }
                    )
                    return
                self._err(400, f"unknown action {action}")

            def _chat(self, payload: dict[str, Any]) -> None:
                slots = fake.slots
                requested = payload.get("id_slot", -1)
                if isinstance(requested, int) and 0 <= requested < len(slots):
                    slot = slots[requested]
                else:
                    slot = slots[0]
                with slot.lock:
                    slot.processing = True
                    try:
                        if fake.chat_delay:
                            time.sleep(fake.chat_delay)
                        if fake.fail_chat:
                            self._err(500, "fake chat failure")
                            return
                        prompt = tokenize_text(render_prompt(payload))
                        prior = slot.tokens or []
                        cache_n = lcp(prompt, prior)
                        prompt_n = len(prompt) - cache_n
                        reply = reply_text(payload)
                        reply_tokens = tokenize_text(reply)
                        slot.tokens = prompt + reply_tokens
                        prompt_ms = prompt_n * fake.prefill_ms_per_token
                        timings = {
                            "cache_n": cache_n,
                            "prompt_n": prompt_n,
                            "prompt_ms": prompt_ms,
                            "predicted_n": len(reply_tokens),
                            "predicted_ms": 1.0,
                        }
                        usage = {
                            "prompt_tokens": len(prompt),
                            "completion_tokens": len(reply_tokens),
                            "total_tokens": len(prompt) + len(reply_tokens),
                            "prompt_tokens_details": {"cached_tokens": cache_n},
                        }
                        with fake.requests_lock:
                            fake.requests.append(
                                {
                                    "slot": slot.id,
                                    "cache_n": cache_n,
                                    "prompt_n": prompt_n,
                                    "prompt_tokens": len(prompt),
                                    "reply": reply,
                                    "messages": payload.get("messages"),
                                    "stream": bool(payload.get("stream")),
                                }
                            )
                        if payload.get("stream"):
                            self._stream(reply, timings, usage)
                        else:
                            self._json(
                                {
                                    "id": "chatcmpl-fake",
                                    "object": "chat.completion",
                                    "model": fake.model_alias,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "finish_reason": "stop",
                                            "message": {
                                                "role": "assistant",
                                                "content": reply,
                                            },
                                        }
                                    ],
                                    "usage": usage,
                                    "timings": timings,
                                }
                            )
                    finally:
                        slot.processing = False

            def _stream(self, reply: str, timings: dict, usage: dict) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                # Split the reply into a few deltas to exercise SSE reassembly.
                mid = max(1, len(reply) // 2)
                for piece in (reply[:mid], reply[mid:]):
                    chunk = {
                        "id": "chatcmpl-fake",
                        "object": "chat.completion.chunk",
                        "model": fake.model_alias,
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": None,
                                "delta": {"content": piece},
                            }
                        ],
                    }
                    self._sse(chunk)
                self._sse(
                    {
                        "id": "chatcmpl-fake",
                        "object": "chat.completion.chunk",
                        "model": fake.model_alias,
                        "choices": [{"index": 0, "finish_reason": "stop", "delta": {}}],
                        "timings": timings,
                        "usage": usage,
                    }
                )
                data = b"data: [DONE]\n\n"
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.write(b"0\r\n\r\n")

            def _sse(self, obj: dict) -> None:
                data = b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n"
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self._httpd = Server(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        self._thread.start()
        return self

    @property
    def url(self) -> str:
        assert self._httpd is not None
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def __enter__(self) -> "FakeLlama":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
