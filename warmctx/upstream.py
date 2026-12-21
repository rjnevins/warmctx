"""HTTP client for a stock llama-server. No third-party dependencies."""

from __future__ import annotations

import http.client
import json
from contextlib import contextmanager
from typing import Any, Iterator
from urllib.parse import urlsplit


class UpstreamError(Exception):
    """An error talking to llama-server."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        body: bytes | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.body = body
        self.retryable = retryable


class Upstream:
    def __init__(
        self,
        url: str,
        *,
        api_key: str | None = None,
        timeout: float = 3600.0,
        probe_timeout: float = 60.0,
    ) -> None:
        if "://" not in url:
            url = "http://" + url
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"invalid upstream URL: {url!r}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        base = parsed.path.rstrip("/")
        # Accept both http://host:port and http://host:port/v1.
        if base.endswith("/v1"):
            base = base[:-3]
        self.base_path = base
        self.api_key = api_key
        self.timeout = timeout
        self.probe_timeout = probe_timeout
        self.url = f"{self.scheme}://{self.host}:{self.port}{self.base_path}"

    # -- plumbing ---------------------------------------------------------

    def _new_connection(self, timeout: float) -> http.client.HTTPConnection:
        cls = (
            http.client.HTTPSConnection
            if self.scheme == "https"
            else http.client.HTTPConnection
        )
        return cls(self.host, self.port, timeout=timeout)

    def _path(self, path: str) -> str:
        if not path.startswith("/"):
            path = "/" + path
        return self.base_path + path

    def _auth_headers(self) -> dict[str, str]:
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    def request_json(
        self,
        method: str,
        path: str,
        payload: Any = None,
        *,
        timeout: float | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        conn = self._new_connection(timeout if timeout is not None else self.probe_timeout)
        try:
            body: bytes | None = None
            if payload is not None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            send_headers = {"Accept": "application/json"}
            send_headers.update(self._auth_headers())
            if body is not None:
                send_headers["Content-Type"] = "application/json"
            if headers:
                send_headers.update(headers)
            try:
                conn.request(method, self._path(path), body=body, headers=send_headers)
                resp = conn.getresponse()
                data = resp.read()
            except (OSError, http.client.HTTPException) as exc:
                raise UpstreamError(f"upstream unreachable: {exc}", retryable=True) from exc
            if resp.status >= 400:
                raise UpstreamError(
                    f"{method} {path} returned HTTP {resp.status}: "
                    f"{data[:300].decode('utf-8', 'replace')}",
                    status=resp.status,
                    body=data,
                )
            if not data:
                return {}
            try:
                return json.loads(data)
            except ValueError as exc:
                raise UpstreamError(
                    f"invalid JSON from {path}: {exc}", status=resp.status, body=data
                ) from exc
        finally:
            conn.close()

    @contextmanager
    def open_request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> Iterator[http.client.HTTPResponse]:
        """Open an upstream request and yield the live response.

        Exceptions raised by the caller's with-body are not wrapped.
        """
        conn = self._new_connection(timeout if timeout is not None else self.timeout)
        resp: http.client.HTTPResponse | None = None
        try:
            try:
                conn.request(method, self._path(path), body=body, headers=headers or {})
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException) as exc:
                raise UpstreamError(f"upstream unreachable: {exc}", retryable=True) from exc
            yield resp
        finally:
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass
            conn.close()

    @contextmanager
    def open_chat(
        self, payload: dict[str, Any], *, accept: str = "*/*"
    ) -> Iterator[http.client.HTTPResponse]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": accept or "*/*",
        }
        headers.update(self._auth_headers())
        with self.open_request(
            "POST", "/v1/chat/completions", body=body, headers=headers
        ) as resp:
            yield resp

    # -- llama-server API -------------------------------------------------

    def props(self) -> dict[str, Any]:
        data = self.request_json("GET", "/props", timeout=self.probe_timeout)
        if not isinstance(data, dict):
            raise UpstreamError("/props did not return a JSON object")
        return data

    def slots(self) -> list[dict[str, Any]]:
        data = self.request_json("GET", "/slots", timeout=self.probe_timeout)
        if not isinstance(data, list):
            raise UpstreamError("/slots did not return a JSON list")
        return data

    def apply_template(self, payload: dict[str, Any]) -> str:
        data = self.request_json(
            "POST", "/apply-template", payload, timeout=self.probe_timeout
        )
        prompt = data.get("prompt") if isinstance(data, dict) else None
        if not isinstance(prompt, str):
            raise UpstreamError("/apply-template did not return a prompt string")
        return prompt

    def tokenize(self, content: str) -> list[int]:
        data = self.request_json(
            "POST",
            "/tokenize",
            {"content": content, "with_pieces": False, "parse_special": True},
            timeout=self.probe_timeout,
        )
        tokens = data.get("tokens") if isinstance(data, dict) else None
        if not isinstance(tokens, list):
            raise UpstreamError("/tokenize did not return a token list")
        out: list[int] = []
        for token in tokens:
            if isinstance(token, dict):
                token = token.get("id")
            if not isinstance(token, int):
                raise UpstreamError("/tokenize returned a non-integer token")
            out.append(token)
        return out

    def save_slot(self, slot_id: int, filename: str) -> dict[str, Any]:
        data = self.request_json(
            "POST",
            f"/slots/{int(slot_id)}?action=save",
            {"filename": filename},
            timeout=self.timeout,
        )
        return data if isinstance(data, dict) else {}

    def restore_slot(self, slot_id: int, filename: str) -> dict[str, Any]:
        data = self.request_json(
            "POST",
            f"/slots/{int(slot_id)}?action=restore",
            {"filename": filename},
            timeout=self.timeout,
        )
        return data if isinstance(data, dict) else {}

    def erase_slot(self, slot_id: int) -> dict[str, Any]:
        data = self.request_json(
            "POST",
            f"/slots/{int(slot_id)}?action=erase",
            {},
            timeout=self.timeout,
        )
        return data if isinstance(data, dict) else {}

    def health(self) -> bool:
        try:
            self.request_json("GET", "/health", timeout=5.0)
            return True
        except UpstreamError:
            return False

    def completion_probe(self, timeout: float = 60.0) -> bool:
        """Run a one-token completion to prove the compute backend works.

        /health can report ok after a backend initialization error; this
        catches a broken GPU/Metal/CUDA context before the proxy starts.
        """
        data = self.request_json(
            "POST",
            "/v1/completions",
            {
                "prompt": "ping",
                "max_tokens": 1,
                "n_predict": 1,
                "temperature": 0,
                "cache_prompt": False,
                "stream": False,
            },
            timeout=timeout,
        )
        return (
            isinstance(data, dict)
            and isinstance(data.get("choices"), list)
            and len(data["choices"]) > 0
            and not data.get("error")
        )
