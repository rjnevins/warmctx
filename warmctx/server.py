"""OpenAI-compatible HTTP proxy in front of one llama-server."""

from __future__ import annotations

import http.client
import json
import logging
import time
from array import array
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import unquote, urlsplit

from . import __version__
from .config import ServeConfig, engine_fingerprint
from .metrics import Stats
from .prompt import derive_session, is_multimodal, probe_payload
from .scheduler import (
    BusyError,
    ConflictError,
    Lease,
    NotFoundError,
    QueueTimeout,
    SlotScheduler,
)
from .store import SessionStore
from .upstream import Upstream, UpstreamError

LOG = logging.getLogger("warmctx")
CHAT_PATHS = {"/v1/chat/completions", "/chat/completions"}
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "accept-encoding",
}


class ConfigError(Exception):
    """Startup configuration or upstream-compatibility problem."""


class BadRequest(Exception):
    pass


class PayloadTooLarge(Exception):
    pass


# -- response parsing helpers --------------------------------------------


def _number(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def extract_metrics(
    payload: dict[str, Any],
) -> tuple[int | None, int | None, int | None, float | None, int | None]:
    """Return (cache_n, prompt_n, prompt_tokens, prompt_ms, predicted_n)."""
    timings = payload.get("timings") if isinstance(payload.get("timings"), dict) else {}
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    details = (
        usage.get("prompt_tokens_details")
        if isinstance(usage.get("prompt_tokens_details"), dict)
        else {}
    )

    cache_n = _number(timings.get("cache_n"))
    if cache_n is None:
        cache_n = _number(details.get("cached_tokens"))
    prompt_n = _number(timings.get("prompt_n"))
    prompt_tokens = _number(usage.get("prompt_tokens"))
    prompt_ms = _number(timings.get("prompt_ms"))
    predicted_n = _number(timings.get("predicted_n"))
    if predicted_n is None:
        predicted_n = _number(usage.get("completion_tokens"))

    prompt_tokens_int = (
        int(prompt_tokens)
        if prompt_tokens is not None and prompt_tokens >= 0
        else None
    )
    if prompt_n is None and prompt_tokens_int is not None and cache_n is not None:
        prompt_n = max(0, prompt_tokens_int - int(cache_n))
    return (
        int(cache_n) if cache_n is not None else None,
        int(prompt_n) if prompt_n is not None else None,
        prompt_tokens_int,
        float(prompt_ms) if prompt_ms is not None else None,
        int(predicted_n) if predicted_n is not None else None,
    )


class SSETracker:
    """Incrementally parse llama-server SSE enough to read timings/usage."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self.timings: dict[str, Any] = {}
        self.usage: dict[str, Any] = {}
        self.error: Any = None
        self.saw_done = False
        self.first_token = False

    def feed(self, chunk: bytes, on_first=None) -> None:
        self._buf.extend(chunk)
        while True:
            idx = self._buf.find(b"\n")
            if idx < 0:
                return
            line = bytes(self._buf[:idx])
            del self._buf[: idx + 1]
            self._line(line, on_first)

    def finish(self, on_first=None) -> None:
        if self._buf:
            line = bytes(self._buf)
            self._buf.clear()
            self._line(line, on_first)

    def _line(self, raw: bytes, on_first) -> None:
        line = raw.strip()
        if not line.startswith(b"data:"):
            return
        data = line[5:].strip()
        if data == b"[DONE]":
            self.saw_done = True
            return
        try:
            obj = json.loads(data.decode("utf-8", "replace"))
        except ValueError:
            return
        if not isinstance(obj, dict):
            return
        if isinstance(obj.get("timings"), dict):
            self.timings.update(obj["timings"])
        if isinstance(obj.get("usage"), dict):
            self.usage.update(obj["usage"])
        if obj.get("error"):
            self.error = obj["error"]
        choices = obj.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta")
                if not isinstance(delta, dict):
                    continue
                if (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("tool_calls")
                ) and not self.first_token:
                    self.first_token = True
                    if on_first is not None:
                        on_first()


# -- runtime state -------------------------------------------------------


@dataclass
class WarmCtxState:
    config: ServeConfig
    upstream: Upstream
    store: SessionStore
    scheduler: SlotScheduler
    stats: Stats
    engine_fp: str
    props: dict[str, Any]
    slots_info: list[dict[str, Any]]

    def close(self) -> None:
        self.store.close()


def build_state(
    config: ServeConfig,
    logger: logging.Logger | None = None,
    *,
    expected_slots: int | None = None,
) -> WarmCtxState:
    log = logger or LOG
    upstream = Upstream(
        config.upstream_url,
        api_key=config.upstream_api_key,
        timeout=config.upstream_timeout,
    )
    try:
        props = upstream.props()
        slots_info = upstream.slots()
    except UpstreamError as exc:
        raise ConfigError(
            f"cannot talk to llama-server at {upstream.url}: {exc}\n"
            "Start llama-server with --slots and --slot-save-path, or run "
            "`warmctx serve --model <model.gguf>` (managed mode)."
        ) from exc
    if not slots_info:
        raise ConfigError("llama-server reported zero slots")
    if expected_slots is not None and expected_slots != len(slots_info):
        raise ConfigError(
            f"--slots {expected_slots} does not match llama-server total_slots={len(slots_info)}. "
            "The server's -np value determines slots; restart it to change."
        )
    slots_info = sorted(slots_info, key=lambda s: int(s.get("id", -1)))
    engine_fp = engine_fingerprint(props, slots_info)
    engine_dir = config.resolved_engine_dir()
    store = SessionStore(
        config.cache_dir,
        engine_dir,
        max_bytes=config.max_cache_bytes,
        engine_fp=engine_fp,
        logger=log,
    )
    stats = Stats()
    scheduler = SlotScheduler(
        upstream,
        store,
        stats,
        slots_info,
        min_match_tokens=config.min_match_tokens,
        queue_timeout=config.queue_timeout,
        quarantine_after=config.quarantine_after,
        ttl_seconds=config.ttl_seconds,
        max_session_bytes=config.max_session_bytes,
        logger=log,
    )
    try:
        scheduler.initialize(reset_slots=config.reset_slots)
    except Exception:
        store.close()
        raise
    log.info(
        "connected to %s | model=%s | build=%s | slots=%d | cache_dir=%s | engine_dir=%s",
        upstream.url,
        props.get("model_alias") or props.get("model_path") or "?",
        props.get("build_info") or "?",
        len(slots_info),
        store.cache_dir,
        store.engine_dir,
    )
    return WarmCtxState(
        config=config,
        upstream=upstream,
        store=store,
        scheduler=scheduler,
        stats=stats,
        engine_fp=engine_fp,
        props=props,
        slots_info=slots_info,
    )


# -- HTTP handler --------------------------------------------------------


class WarmCtxServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class WarmCtxHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 300
    state: WarmCtxState
    log: logging.Logger

    def log_message(self, fmt: str, *args: Any) -> None:
        self.log.debug("http %s " + fmt, self.address_string(), *args)

    # -- request plumbing -------------------------------------------------

    def _guard(self) -> bool:
        if self.state.config.host in LOOPBACK_HOSTS:
            host = (self.headers.get("Host") or "").strip().lower()
            if host:
                if host.startswith("["):
                    end = host.find("]")
                    host = host[1:end] if end != -1 else host
                elif host.count(":") == 1:
                    host = host.rsplit(":", 1)[0]
                if host not in LOOPBACK_HOSTS:
                    self._send_json(
                        403,
                        {
                            "error": {
                                "message": f"foreign Host header {host!r} rejected",
                                "type": "forbidden",
                            }
                        },
                    )
                    self.close_connection = True
                    return False
        return True

    def _read_body(self) -> bytes:
        transfer = (self.headers.get("Transfer-Encoding") or "").lower()
        limit = self.state.config.max_body_bytes
        if "chunked" in transfer:
            chunks: list[bytes] = []
            total = 0
            while True:
                line = self.rfile.readline(65537)
                if not line or len(line) > 65536:
                    raise BadRequest("malformed chunked body")
                size_part = line.split(b";", 1)[0].strip()
                try:
                    size = int(size_part, 16)
                except ValueError as exc:
                    raise BadRequest("malformed chunk size") from exc
                if size < 0:
                    raise BadRequest("negative chunk size")
                if size == 0:
                    while True:
                        trailer = self.rfile.readline(65537)
                        if trailer in (b"\r\n", b"\n", b""):
                            break
                    break
                total += size
                if total > limit:
                    raise PayloadTooLarge("request body too large")
                data = self.rfile.read(size)
                if len(data) != size:
                    raise BadRequest("truncated chunked body")
                chunks.append(data)
                crlf = self.rfile.read(2)
                if crlf != b"\r\n":
                    raise BadRequest("malformed chunk terminator")
            return b"".join(chunks)

        raw_length = self.headers.get("Content-Length")
        if not raw_length:
            return b""
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise BadRequest("invalid Content-Length") from exc
        if length < 0:
            raise BadRequest("negative Content-Length")
        if length > limit:
            raise PayloadTooLarge("request body too large")
        data = self.rfile.read(length)
        if len(data) != length:
            raise BadRequest("truncated request body")
        return data

    def _send_json(
        self, status: int, obj: Any, extra_headers: dict[str, str] | None = None
    ) -> bool:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        return self._send_bytes(status, data, "application/json", extra_headers)

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> bool:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            for key, value in (extra_headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True
            return False

    # -- pass-through -----------------------------------------------------

    def _passthrough(self, method: str, body: bytes | None = None) -> None:
        headers: dict[str, str] = {}
        for key, value in self.headers.items():
            if key.lower() in HOP_BY_HOP:
                continue
            headers[key] = value
        if "Authorization" not in headers and self.state.upstream.api_key:
            headers["Authorization"] = f"Bearer {self.state.upstream.api_key}"
        try:
            with self.state.upstream.open_request(
                method,
                self.path,
                body=body,
                headers=headers,
                timeout=self.state.config.upstream_timeout,
            ) as resp:
                self._relay_passthrough(resp)
        except UpstreamError as exc:
            self._send_json(
                502,
                {
                    "error": {
                        "message": f"WarmCtx: upstream error: {exc}",
                        "type": "upstream_error",
                    }
                },
            )

    def _relay_passthrough(self, resp: http.client.HTTPResponse) -> None:
        content_type = resp.getheader("Content-Type") or "application/octet-stream"
        streaming = "text/event-stream" in content_type.lower()
        extra: dict[str, str] = {}
        skip = HOP_BY_HOP | {"content-type"}
        for key, value in resp.getheaders():
            if key.lower() in skip:
                continue
            extra[key] = value
        try:
            if streaming:
                self.send_response(resp.status)
                self.send_header("Content-Type", content_type)
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Cache-Control", "no-cache")
                for key, value in extra.items():
                    self.send_header(key, value)
                self.end_headers()
                while True:
                    # read1 returns as soon as bytes arrive; read(8192) would
                    # buffer small SSE streams until 8 KiB or EOF, destroying
                    # token-by-token streaming latency.
                    chunk = resp.read1(8192)
                    if not chunk:
                        break
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.write(b"0\r\n\r\n")
            else:
                data = resp.read()
                self._send_bytes(resp.status, data, content_type, extra)
        except (BrokenPipeError, ConnectionResetError, OSError, http.client.HTTPException):
            self.close_connection = True

    # -- HTTP methods -----------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        if not self._guard():
            return
        path = urlsplit(self.path).path
        if path == "/warmctx/health":
            self._admin_health()
        elif path == "/warmctx/stats":
            self._admin_stats()
        elif path == "/warmctx/sessions":
            self._admin_sessions()
        elif path == "/warmctx/metrics":
            self._admin_metrics()
        else:
            self._passthrough("GET")

    def do_POST(self) -> None:  # noqa: N802
        if not self._guard():
            return
        path = urlsplit(self.path).path
        if path in CHAT_PATHS:
            self._handle_chat()
            return
        if path.startswith("/warmctx/sessions/") and path.endswith("/fork"):
            self._admin_fork()
            return
        try:
            body = self._read_body()
        except BadRequest as exc:
            self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            return
        except PayloadTooLarge as exc:
            self._send_json(413, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            self.close_connection = True
            return
        self._passthrough("POST", body)

    def do_DELETE(self) -> None:  # noqa: N802
        if not self._guard():
            return
        path = urlsplit(self.path).path
        if path == "/warmctx/sessions":
            try:
                result = self.state.scheduler.purge_all()
            except BusyError as exc:
                self._send_json(409, {"error": {"message": str(exc), "type": "conflict"}})
                return
            self._send_json(200, result)
            return
        prefix = "/warmctx/sessions/"
        if path.startswith(prefix):
            key = unquote(path[len(prefix) :]).strip("/")
            if not key:
                self._send_json(404, {"error": {"message": "missing session key", "type": "not_found"}})
                return
            try:
                result = self.state.scheduler.purge(key)
            except BusyError as exc:
                self._send_json(409, {"error": {"message": str(exc), "type": "conflict"}})
                return
            if not result["snapshot_removed"] and not result["live_slot_erased"]:
                self._send_json(404, {"removed": False, **result})
            else:
                self._send_json(200, result)
            return
        self._passthrough("DELETE")

    # -- admin endpoints --------------------------------------------------

    def _admin_health(self) -> None:
        st = self.state
        self._send_json(
            200,
            {
                "ok": True,
                "service": "warmctx",
                "version": __version__,
                "upstream": st.upstream.url,
                "model": st.props.get("model_alias") or st.props.get("model_path"),
                "build": st.props.get("build_info"),
                "engine_fingerprint": st.engine_fp[:16],
                "slots": len(st.slots_info),
            },
        )

    def _admin_stats(self) -> None:
        st = self.state
        report = st.stats.report()
        report["cache"] = {
            "sessions": len(st.store.list_dicts()),
            "disk_bytes": st.store.total_bytes(),
            "max_bytes": st.store.max_bytes,
            "engine_dir": str(st.store.engine_dir),
        }
        report["slots"] = st.scheduler.slots_report()
        report["upstream"] = st.upstream.url
        report["model"] = st.props.get("model_alias") or st.props.get("model_path")
        report["build"] = st.props.get("build_info")
        self._send_json(200, report)

    def _admin_sessions(self) -> None:
        st = self.state
        slots = st.scheduler.slots_report()
        live_by_key = {s["owner_key"]: s for s in slots if s.get("owner_key")}
        sessions = st.store.list_dicts()
        seen: set[str] = set()
        for item in sessions:
            seen.add(item["key"])
            live = live_by_key.get(item["key"])
            item["live_slot"] = live["id"] if live else None
            item["live_busy"] = bool(live and live["busy"])
        for key, live in live_by_key.items():
            if key in seen:
                continue
            sessions.append(
                {
                    "key": key,
                    "session_id": live.get("owner_session"),
                    "prompt_tokens": live.get("live_prompt_tokens", 0),
                    "snapshot_file": None,
                    "snapshot_bytes": 0,
                    "quarantined": False,
                    "live_slot": live["id"],
                    "live_busy": bool(live["busy"]),
                    "last_used_at": live.get("last_used_at"),
                }
            )
        sessions.sort(key=lambda s: s.get("last_used_at") or 0, reverse=True)
        self._send_json(
            200,
            {
                "sessions": sessions,
                "slots": slots,
                "disk_bytes": st.store.total_bytes(),
                "max_bytes": st.store.max_bytes,
            },
        )

    def _admin_fork(self) -> None:
        path = urlsplit(self.path).path
        prefix = "/warmctx/sessions/"
        key = unquote(path[len(prefix) : -len("/fork")]).strip("/")
        if not key:
            self._send_json(404, {"error": {"message": "missing session key", "type": "not_found"}})
            return
        try:
            body = self._read_body()
        except (BadRequest, PayloadTooLarge) as exc:
            self._send_body_error(exc)
            return
        try:
            payload = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            payload = None
        if not isinstance(payload, dict) or not isinstance(payload.get("session_id"), str):
            self._send_json(
                400,
                {
                    "error": {
                        "message": "JSON body with a non-empty 'session_id' is required",
                        "type": "invalid_request_error",
                    }
                },
            )
            return
        try:
            result = self.state.scheduler.fork_session(key, payload["session_id"])
        except NotFoundError as exc:
            self._send_json(404, {"error": {"message": str(exc), "type": "not_found"}})
        except (ConflictError, ValueError) as exc:
            self._send_json(409 if isinstance(exc, ConflictError) else 400, {"error": {"message": str(exc), "type": "conflict" if isinstance(exc, ConflictError) else "invalid_request_error"}})
        else:
            self._send_json(201, result)

    def _admin_metrics(self) -> None:
        st = self.state
        report = st.stats.report()
        sessions = st.store.list_dicts()
        slots = st.scheduler.slots_report()
        text = render_prometheus(report, sessions, slots)
        self._send_bytes(200, text.encode("utf-8"), "text/plain; version=0.0.4; charset=utf-8")

    # -- chat handling ----------------------------------------------------

    def _send_body_error(self, exc: Exception) -> None:
        if isinstance(exc, PayloadTooLarge):
            self._send_json(413, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            self.close_connection = True
        else:
            self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})

    def _handle_chat(self) -> None:
        st = self.state
        started = time.perf_counter()
        try:
            body = self._read_body()
        except (BadRequest, PayloadTooLarge) as exc:
            self._send_body_error(exc)
            return
        try:
            payload = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            payload = None
        if (
            not isinstance(payload, dict)
            or not isinstance(payload.get("messages"), list)
            or not payload["messages"]
        ):
            self._passthrough("POST", body)
            return
        if is_multimodal(payload):
            self._passthrough("POST", body)
            return

        session_id, key, _source = derive_session(self.headers, payload)
        tokens: array = array("I")
        if st.config.token_probe:
            try:
                rendered = st.upstream.apply_template(probe_payload(payload))
                tokens = array("I", st.upstream.tokenize(rendered))
            except (UpstreamError, OSError) as exc:
                st.log.debug("prompt probe failed; continuing without token-prefix matching: %s", exc)
                tokens = array("I")

        try:
            lease = st.scheduler.acquire(
                key, session_id, tokens, n_msgs=len(payload["messages"])
            )
        except QueueTimeout as exc:
            self._send_json(
                503,
                {
                    "error": {
                        "message": f"WarmCtx: {exc} (queue-timeout={st.config.queue_timeout}s)",
                        "type": "service_unavailable",
                    }
                },
            )
            return
        except Exception as exc:
            st.log.exception("scheduler acquire failed")
            self._send_json(
                500,
                {"error": {"message": f"WarmCtx scheduler error: {exc}", "type": "server_error"}},
            )
            return

        plan_headers = {
            "X-WarmCtx-Session": session_id,
            "X-WarmCtx-Plan": lease.plan,
            "X-WarmCtx-Expected-Tokens": str(lease.expected),
            "X-WarmCtx-Slot": str(lease.slot_id),
        }
        if lease.restore_attempted:
            plan_headers["X-WarmCtx-Restore-Ms"] = f"{lease.restore_ms:.1f}"

        forwarded = dict(payload)
        forwarded["id_slot"] = lease.slot_id
        forwarded["cache_prompt"] = True
        accept = self.headers.get("Accept") or "*/*"

        try:
            with st.upstream.open_chat(forwarded, accept=accept) as resp:
                self._relay_chat_response(
                    lease, resp, plan_headers, started, session_id
                )
        except UpstreamError as exc:
            if not lease._closed:
                st.scheduler.abort(
                    lease, status="error", wall_ms=(time.perf_counter() - started) * 1000
                )
                self._send_json(
                    502,
                    {
                        "error": {
                            "message": f"WarmCtx: upstream error: {exc}",
                            "type": "upstream_error",
                        }
                    },
                )
            else:
                st.log.warning("upstream error after response started: %s", exc)
                self.close_connection = True

    def _relay_chat_response(
        self,
        lease: Lease,
        resp: http.client.HTTPResponse,
        plan_headers: dict[str, str],
        started: float,
        session_id: str,
    ) -> None:
        st = self.state
        status = resp.status
        content_type = resp.getheader("Content-Type") or "application/json"
        if status >= 400:
            try:
                data = resp.read()
            except (OSError, http.client.HTTPException) as exc:
                st.log.warning("upstream error body read failed: %s", exc)
                data = b""
            st.scheduler.abort(
                lease, status="error", wall_ms=(time.perf_counter() - started) * 1000
            )
            self._send_bytes(status, data, content_type, plan_headers)
            return
        streaming = "text/event-stream" in content_type.lower()
        if streaming:
            self._relay_streaming_chat(
                lease, resp, status, content_type, plan_headers, started, session_id
            )
        else:
            try:
                data = resp.read()
            except (OSError, http.client.HTTPException) as exc:
                st.log.warning("upstream response read failed: %s", exc)
                st.scheduler.abort(
                    lease, status="error", wall_ms=(time.perf_counter() - started) * 1000
                )
                self._send_json(
                    502,
                    {
                        "error": {
                            "message": f"WarmCtx: upstream read failed: {exc}",
                            "type": "upstream_error",
                        }
                    },
                )
                return
            self._relay_regular_chat(
                lease, data, status, content_type, plan_headers, started, session_id
            )

    def _relay_regular_chat(
        self,
        lease: Lease,
        data: bytes,
        status: int,
        content_type: str,
        plan_headers: dict[str, str],
        started: float,
        session_id: str,
    ) -> None:
        st = self.state
        try:
            obj = json.loads(data.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            obj = None
        headers = dict(plan_headers)
        if not isinstance(obj, dict):
            headers["X-WarmCtx-Cache-Verified"] = "unknown"
            self._send_bytes(status, data, content_type, headers)
            outcome = st.scheduler.finish(
                lease, wall_ms=(time.perf_counter() - started) * 1000, save=True
            )
            self._log_outcome(outcome, session_id)
            return

        cache_n, prompt_n, prompt_tokens, prompt_ms, predicted_n = extract_metrics(obj)
        verified, _ineffective = st.scheduler.classify(lease, cache_n, prompt_tokens)
        headers["X-WarmCtx-Cache-Verified"] = (
            "unknown" if verified is None else ("true" if verified else "false")
        )
        if cache_n is not None:
            headers["X-WarmCtx-Cache-Reused"] = str(cache_n)
        if prompt_tokens is not None:
            headers["X-WarmCtx-Prompt-Tokens"] = str(prompt_tokens)
            prefilled = prompt_n if prompt_n is not None else max(0, prompt_tokens - (cache_n or 0))
            headers["X-WarmCtx-Prefill-Tokens"] = str(prefilled)

        self._send_bytes(status, data, content_type, headers)
        outcome = st.scheduler.finish(
            lease,
            actual_reused=cache_n,
            prompt_tokens_actual=prompt_tokens,
            computed_tokens=prompt_n,
            prefill_ms=prompt_ms,
            predicted_n=predicted_n,
            wall_ms=(time.perf_counter() - started) * 1000,
            save=True,
        )
        self._log_outcome(outcome, session_id)

    def _relay_streaming_chat(
        self,
        lease: Lease,
        resp: http.client.HTTPResponse,
        status: int,
        content_type: str,
        plan_headers: dict[str, str],
        started: float,
        session_id: str,
    ) -> None:
        st = self.state
        tracker = SSETracker()
        first_token_at: list[float | None] = [None]

        def on_first() -> None:
            if first_token_at[0] is None:
                first_token_at[0] = time.perf_counter()

        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Cache-Control", "no-cache")
            for key, value in plan_headers.items():
                self.send_header(key, value)
            self.end_headers()
            while True:
                # Must not buffer: read1 forwards each upstream chunk as it
                # arrives so clients see real token-by-token streaming.
                chunk = resp.read1(8192)
                if not chunk:
                    break
                tracker.feed(chunk, on_first)
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
            tracker.finish(on_first)
            if not tracker.error:
                self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
            st.scheduler.abort(
                lease, status="aborted", wall_ms=(time.perf_counter() - started) * 1000
            )
            return
        except (OSError, http.client.HTTPException) as exc:
            self.close_connection = True
            st.log.warning("streaming relay failed: %s", exc)
            if not tracker.error:
                # Upstream failed mid-stream; do not key partial state.
                tracker.error = str(exc)
        finally:
            try:
                resp.close()
            except Exception:
                pass

        if tracker.error:
            st.scheduler.abort(
                lease, status="error", wall_ms=(time.perf_counter() - started) * 1000
            )
            return

        cache_n, prompt_n, prompt_tokens, prompt_ms, predicted_n = extract_metrics(
            {"timings": tracker.timings, "usage": tracker.usage}
        )
        wall_ms = (time.perf_counter() - started) * 1000
        ttft_ms = (
            (first_token_at[0] - started) * 1000.0
            if first_token_at[0] is not None
            else None
        )
        outcome = st.scheduler.finish(
            lease,
            actual_reused=cache_n,
            prompt_tokens_actual=prompt_tokens,
            computed_tokens=prompt_n,
            prefill_ms=prompt_ms,
            predicted_n=predicted_n,
            wall_ms=wall_ms,
            ttft_ms=ttft_ms,
            save=True,
        )
        self._log_outcome(outcome, session_id)

    def _log_outcome(self, outcome, session_id: str) -> None:
        self.log.info(
            "session=%s plan=%s expected=%d reused=%s verified=%s prompt=%s "
            "prefill_ms=%s restore_ms=%.1f wall_ms=%.0f ttft_ms=%s",
            session_id,
            outcome.plan,
            outcome.expected_tokens,
            outcome.actual_reused,
            outcome.verified,
            outcome.prompt_tokens,
            None if outcome.prefill_ms is None else round(outcome.prefill_ms, 1),
            outcome.restore_ms,
            outcome.wall_ms,
            None if outcome.ttft_ms is None else round(outcome.ttft_ms, 1),
        )


def render_prometheus(
    report: dict[str, Any],
    sessions: list[dict[str, Any]],
    slots: list[dict[str, Any]],
) -> str:
    lines: list[str] = []

    def metric(name: str, help_text: str, kind: str, samples: list[tuple[str, Any]]) -> None:
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {kind}")
        for labels, value in samples:
            if labels:
                lines.append(f"{name}{{{labels}}} {value}")
            else:
                lines.append(f"{name} {value}")

    def seconds(ms: Any) -> float:
        return round(float(ms or 0.0) / 1000.0, 6)

    metric(
        "warmctx_requests_total",
        "Chat requests handled by WarmCtx, by status.",
        "counter",
        [
            ('status="completed"', report.get("completed", 0)),
            ('status="aborted"', report.get("aborted", 0)),
            ('status="error"', report.get("errors", 0)),
        ],
    )
    metric(
        "warmctx_verified_hits_total",
        "Requests whose restored/live reuse was verified from engine timings.",
        "counter",
        [("", report.get("verified_hits", 0))],
    )
    metric(
        "warmctx_partial_hits_total",
        "Requests with expected reuse that did not reach the verification bar.",
        "counter",
        [("", report.get("partial_hits", 0))],
    )
    metric(
        "warmctx_misses_total",
        "Completed requests with no expected prefix reuse.",
        "counter",
        [("", report.get("misses", 0))],
    )
    metric(
        "warmctx_ineffective_restores_total",
        "Restores that returned success but did not actually skip prefill.",
        "counter",
        [("", report.get("ineffective_restores", 0))],
    )
    metric(
        "warmctx_quarantines_total",
        "Sessions quarantined after repeated ineffective restores.",
        "counter",
        [("", report.get("quarantines", 0))],
    )
    metric(
        "warmctx_forks_total",
        "Snapshots forked into new sessions.",
        "counter",
        [("", report.get("forks", 0))],
    )
    metric(
        "warmctx_prompt_tokens_total",
        "Prompt tokens observed across completed requests.",
        "counter",
        [("", report.get("prompt_tokens", 0))],
    )
    metric(
        "warmctx_reused_tokens_total",
        "Prompt tokens reported as reused from cache.",
        "counter",
        [("", report.get("reused_tokens", 0))],
    )
    metric(
        "warmctx_computed_tokens_total",
        "Prompt tokens actually prefilled.",
        "counter",
        [("", report.get("computed_tokens", 0))],
    )
    metric(
        "warmctx_prefill_seconds_total",
        "Engine-reported prompt prefill time.",
        "counter",
        [("", seconds(report.get("prefill_ms")))],
    )
    metric(
        "warmctx_restore_seconds_total",
        "Time spent restoring slot snapshots.",
        "counter",
        [("", seconds(report.get("restore_ms")))],
    )
    metric(
        "warmctx_restores_total",
        "Snapshot restore attempts.",
        "counter",
        [("", report.get("restore_count", 0))],
    )
    metric(
        "warmctx_snapshots_saved_total",
        "Successful snapshot saves.",
        "counter",
        [("", report.get("snapshots_saved", 0))],
    )
    metric(
        "warmctx_snapshots_failed_total",
        "Failed snapshot saves.",
        "counter",
        [("", report.get("snapshots_failed", 0))],
    )
    metric(
        "warmctx_evictions_total",
        "Snapshots removed by the disk LRU budget.",
        "counter",
        [("", report.get("evictions", 0))],
    )
    metric(
        "warmctx_expirations_total",
        "Snapshots removed by the TTL.",
        "counter",
        [("", report.get("expirations", 0))],
    )
    metric(
        "warmctx_slot_waits_total",
        "Requests that had to wait for a slot.",
        "counter",
        [("", report.get("slot_waits", 0))],
    )
    metric(
        "warmctx_sessions",
        "Sessions currently indexed by WarmCtx, by state.",
        "gauge",
        [
            ('state="parked"', sum(1 for s in sessions if s.get("snapshot_file"))),
            ('state="quarantined"', sum(1 for s in sessions if s.get("quarantined"))),
        ],
    )
    metric(
        "warmctx_disk_bytes",
        "Bytes occupied by WarmCtx snapshots.",
        "gauge",
        [("", sum(int(s.get("snapshot_bytes") or 0) for s in sessions))],
    )
    metric(
        "warmctx_slots",
        "Inference slots known to WarmCtx, by busy state.",
        "gauge",
        [
            ('state="busy"', sum(1 for s in slots if s.get("busy"))),
            ('state="idle"', sum(1 for s in slots if not s.get("busy"))),
        ],
    )
    metric(
        "warmctx_estimated_saved_seconds",
        "Estimated prompt wait saved, derived from the cold prefill baseline.",
        "gauge",
        [("", seconds(report.get("est_ms_saved")))],
    )
    return "\n".join(lines) + "\n"


def make_server(host: str, port: int, state: WarmCtxState) -> WarmCtxServer:
    handler = type(
        "BoundWarmCtxHandler",
        (WarmCtxHandler,),
        {"state": state, "log": LOG},
    )
    return WarmCtxServer((host, port), handler)
