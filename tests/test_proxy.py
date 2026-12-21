import concurrent.futures
import http.client
import json
import logging
import socket
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fake_llama import FakeLlama  # noqa: E402

from warmctx.config import ServeConfig  # noqa: E402
from warmctx.server import build_state, make_server  # noqa: E402

TEST_LOG = logging.getLogger("warmctx.test")
TEST_LOG.addHandler(logging.NullHandler())
TEST_LOG.propagate = False
TEST_LOG.setLevel(logging.CRITICAL)


@dataclass
class ChatResult:
    status: int
    headers: dict[str, str]
    json: dict | None
    content: str | None
    timings: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    raw: bytes = b""


def parse_sse(raw: bytes) -> tuple[str, dict, dict]:
    parts: list[str] = []
    timings: dict = {}
    usage: dict = {}
    for line in raw.decode("utf-8", "replace").splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            continue
        obj = json.loads(data)
        if isinstance(obj.get("timings"), dict):
            timings.update(obj["timings"])
        if isinstance(obj.get("usage"), dict):
            usage.update(obj["usage"])
        for choice in obj.get("choices") or []:
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if isinstance(content, str):
                parts.append(content)
    return "".join(parts), timings, usage


def chat(
    port: int,
    messages: list[dict],
    *,
    session: str | None = None,
    stream: bool = False,
    tools: list | None = None,
    max_tokens: int = 4,
    extra_headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> ChatResult:
    payload = {
        "model": "fake-model",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": stream,
    }
    if tools is not None:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    headers = {"Content-Type": "application/json"}
    if session is not None:
        headers["X-WarmCtx-Session"] = session
    if extra_headers:
        headers.update(extra_headers)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(payload), headers)
        resp = conn.getresponse()
        raw = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        if "text/event-stream" in hdrs.get("content-type", "").lower():
            content, timings, usage = parse_sse(raw)
            return ChatResult(resp.status, hdrs, None, content, timings, usage, raw)
        obj = json.loads(raw.decode("utf-8")) if raw else None
        content = None
        if isinstance(obj, dict):
            try:
                content = obj["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                content = None
        return ChatResult(resp.status, hdrs, obj, content, raw=raw)
    finally:
        conn.close()


def admin_json(port: int, method: str, path: str) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request(method, path)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, json.loads(raw.decode("utf-8"))
    finally:
        conn.close()


def admin_post_json(port: int, path: str, payload: dict) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request(
            "POST",
            path,
            json.dumps(payload),
            {"Content-Type": "application/json", "Accept": "application/json"},
        )
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, json.loads(raw.decode("utf-8"))
    finally:
        conn.close()


def admin_text(port: int, path: str) -> tuple[int, str, str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, resp.getheader("Content-Type") or "", raw.decode("utf-8")
    finally:
        conn.close()


def wait_idle(port: int, completed: int | None = None, timeout: float = 5.0) -> dict:
    """Wait for post-response snapshot saves and stats recording to settle."""
    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        _, stats = admin_json(port, "GET", "/warmctx/stats")
        last = stats
        busy = any(s.get("busy") for s in stats.get("slots", []))
        enough = completed is None or stats.get("completed", 0) >= completed
        if not busy and enough:
            return stats
        time.sleep(0.01)
    raise AssertionError(f"proxy did not settle: {last}")


class Harness:
    def __init__(self, fake: FakeLlama, tmpdir: str, **cfg):
        self.fake = fake
        self.root = Path(tmpdir)
        cache_dir = cfg.pop("cache_dir", self.root / "cache")
        config = ServeConfig(
            upstream_url=fake.url,
            cache_dir=cache_dir,
            engine_dir=fake.storage_dir,
            min_match_tokens=cfg.pop("min_match_tokens", 64),
            queue_timeout=cfg.pop("queue_timeout", 5.0),
            upstream_timeout=cfg.pop("upstream_timeout", 15.0),
            reset_slots=cfg.pop("reset_slots", True),
            token_probe=cfg.pop("token_probe", True),
            **cfg,
        )
        self.state = build_state(config, logger=TEST_LOG)
        self.server = make_server("127.0.0.1", 0, self.state)
        self.server.RequestHandlerClass.log = TEST_LOG
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.state.close()
        self.thread.join(timeout=5)

    def __enter__(self) -> "Harness":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


SYS_A = "You are Alpha, a precise assistant. " + "alpha-context " * 8
SYS_B = "You are Bravo, a terse assistant. " + "bravo-context " * 8
SYS_C = "You are Charlie, a careful assistant. " + "charlie-context " * 8
USER_A = "Alpha task: examine module alpha and report the first anomaly in detail. " * 3
USER_B = "Bravo task: inspect module bravo and summarize its validation checks. " * 3
USER_C = "Charlie task: audit module charlie and list its remaining edge cases. " * 3


def conversation(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def followup(messages: list[dict], reply: str, text: str) -> list[dict]:
    return messages + [{"role": "assistant", "content": reply}, {"role": "user", "content": text}]


class ProxyTests(unittest.TestCase):
    def test_single_slot_switch_is_verified(self):
        with tempfile.TemporaryDirectory() as tmp, FakeLlama(slots=1, storage_dir=Path(tmp) / "engine") as fake:
            with Harness(fake, tmp) as h:
                a = conversation(SYS_A, USER_A)
                b = conversation(SYS_B, USER_B)

                ra = chat(h.port, a, session="A")
                self.assertEqual(ra.status, 200)
                self.assertEqual(ra.headers["x-warmctx-plan"], "cold")
                self.assertEqual(ra.headers["x-warmctx-cache-verified"], "false")
                self.assertEqual(ra.headers["x-warmctx-cache-reused"], "0")
                self.assertEqual(ra.headers["x-warmctx-slot"], "0")
                self.assertTrue(ra.content.startswith("r-"))
                wait_idle(h.port, 1)

                rb = chat(h.port, b, session="B")
                self.assertEqual(rb.status, 200)
                self.assertEqual(rb.headers["x-warmctx-plan"], "cold")
                self.assertEqual(rb.headers["x-warmctx-cache-verified"], "false")
                # A cold request may still pick up a few opportunistic tokens
                # (e.g. a shared "<system>You are " prefix) from the slot.
                self.assertGreaterEqual(int(rb.headers["x-warmctx-cache-reused"]), 0)
                wait_idle(h.port, 2)

                a2 = followup(a, ra.content, "Repeat the Alpha finding in one line.")
                ra2 = chat(h.port, a2, session="A")
                self.assertEqual(ra2.status, 200)
                self.assertEqual(ra2.headers["x-warmctx-plan"], "restore")
                self.assertEqual(ra2.headers["x-warmctx-cache-verified"], "true")
                self.assertGreater(int(ra2.headers["x-warmctx-expected-tokens"]), 64)
                self.assertGreaterEqual(
                    int(ra2.headers["x-warmctx-cache-reused"]),
                    int(ra2.headers["x-warmctx-expected-tokens"]),
                )
                self.assertEqual(ra2.content, chat_reply_reference(a2))
                wait_idle(h.port, 3)

                b2 = followup(b, rb.content, "Repeat the Bravo summary in one line.")
                rb2 = chat(h.port, b2, session="B")
                self.assertEqual(rb2.headers["x-warmctx-plan"], "restore")
                self.assertEqual(rb2.headers["x-warmctx-cache-verified"], "true")
                self.assertEqual(rb2.content, chat_reply_reference(b2))
                wait_idle(h.port, 4)

                status, stats = admin_json(h.port, "GET", "/warmctx/stats")
                self.assertEqual(status, 200)
                self.assertEqual(stats["completed"], 4)
                self.assertEqual(stats["verified_hits"], 2)
                self.assertEqual(stats["misses"], 2)
                self.assertEqual(stats["ineffective_restores"], 0)
                self.assertEqual(stats["plans"], {"cold": 2, "restore": 2})
                self.assertGreater(stats["verified_reused_tokens"], 0)
                self.assertGreater(stats["snapshots_saved"], 0)
                self.assertEqual(stats["cache"]["sessions"], 2)
                self.assertGreater(stats["cache"]["disk_bytes"], 0)
                self.assertEqual(stats["slots"][0]["owner_session"], "B")
                self.assertFalse(stats["slots"][0]["busy"])

                status, sess = admin_json(h.port, "GET", "/warmctx/sessions")
                self.assertEqual(status, 200)
                self.assertEqual(len(sess["sessions"]), 2)
                by_session = {s["session_id"]: s for s in sess["sessions"]}
                self.assertEqual(by_session["B"]["restores"], 1)
                self.assertEqual(by_session["B"]["live_slot"], 0)
                self.assertEqual(by_session["A"]["live_slot"], None)
                self.assertEqual(by_session["A"]["ineffective_restores"], 0)

    def test_auto_session_tools_and_cross_session_prefix_sharing(self):
        with tempfile.TemporaryDirectory() as tmp, FakeLlama(slots=1, storage_dir=Path(tmp) / "engine") as fake:
            with Harness(fake, tmp, min_match_tokens=32) as h:
                tools = [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "description": "Read a file from the workspace",
                            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                        },
                    }
                ]
                sys_shared = "You are a coding agent with a long shared harness prompt. " * 4
                a = conversation(sys_shared, "First session: fix the failing parser test in module alpha.")
                b = conversation(sys_shared, "Second session: add a retry to the uploader in module bravo.")

                ra = chat(h.port, a, tools=tools)
                self.assertEqual(ra.headers["x-warmctx-plan"], "cold")
                auto_a = ra.headers["x-warmctx-session"]
                self.assertTrue(auto_a.startswith("auto-"))
                wait_idle(h.port, 1)

                # No header, different first user message, same system + tools:
                # WarmCtx should restore A's snapshot for the shared prefix.
                rb = chat(h.port, b, tools=tools)
                self.assertEqual(rb.headers["x-warmctx-plan"], "shared")
                self.assertEqual(rb.headers["x-warmctx-cache-verified"], "true")
                self.assertGreater(int(rb.headers["x-warmctx-cache-reused"]), 32)
                auto_b = rb.headers["x-warmctx-session"]
                self.assertNotEqual(auto_a, auto_b)
                wait_idle(h.port, 2)

                # Next turn, B is the owner of the live slot and keeps its own key.
                b2 = followup(b, rb.content, "Continue with the second half of the uploader change.")
                rb2 = chat(h.port, b2, tools=tools)
                self.assertEqual(rb2.headers["x-warmctx-session"], auto_b)
                self.assertEqual(rb2.headers["x-warmctx-plan"], "live")
                self.assertEqual(rb2.headers["x-warmctx-cache-verified"], "true")
                self.assertEqual(rb2.content, chat_reply_reference(b2))
                wait_idle(h.port, 3)

                # A returns: parked snapshot restored, verified.
                a2 = followup(a, ra.content, "Continue with the parser fix.")
                ra2 = chat(h.port, a2, tools=tools)
                self.assertEqual(ra2.headers["x-warmctx-session"], auto_a)
                self.assertEqual(ra2.headers["x-warmctx-plan"], "restore")
                self.assertEqual(ra2.headers["x-warmctx-cache-verified"], "true")
                wait_idle(h.port, 4)

                _, stats = admin_json(h.port, "GET", "/warmctx/stats")
                self.assertEqual(stats["verified_hits"], 3)
                self.assertEqual(stats["misses"], 1)
                self.assertEqual(stats["plans"].get("shared"), 1)
                self.assertEqual(stats["plans"].get("live"), 1)

    def test_silent_ineffective_restore_is_not_a_hit(self):
        with tempfile.TemporaryDirectory() as tmp, FakeLlama(
            slots=1, storage_dir=Path(tmp) / "engine", restore_mode="silent_miss"
        ) as fake:
            with Harness(fake, tmp) as h:
                a = conversation(SYS_A, USER_A)
                b = conversation(SYS_B, USER_B)
                ra = chat(h.port, a, session="A")
                wait_idle(h.port, 1)
                chat(h.port, b, session="B")
                wait_idle(h.port, 2)
                a2 = followup(a, ra.content, "Follow up after the silent restore failure.")
                ra2 = chat(h.port, a2, session="A")
                self.assertEqual(ra2.status, 200)
                self.assertEqual(ra2.headers["x-warmctx-plan"], "restore")
                self.assertEqual(ra2.headers["x-warmctx-cache-verified"], "false")
                self.assertEqual(ra2.headers["x-warmctx-cache-reused"], "0")
                self.assertEqual(ra2.content, chat_reply_reference(a2))
                wait_idle(h.port, 3)

                _, stats = admin_json(h.port, "GET", "/warmctx/stats")
                self.assertEqual(stats["verified_hits"], 0)
                self.assertEqual(stats["partial_hits"], 1)
                self.assertEqual(stats["ineffective_restores"], 1)
                self.assertEqual(stats["misses"], 2)
                _, sess = admin_json(h.port, "GET", "/warmctx/sessions")
                by_session = {s["session_id"]: s for s in sess["sessions"]}
                self.assertEqual(by_session["A"]["ineffective_restores"], 1)

    def test_failed_restore_400_drops_snapshot_and_runs_cold(self):
        with tempfile.TemporaryDirectory() as tmp, FakeLlama(
            slots=1, storage_dir=Path(tmp) / "engine", restore_mode="fail400"
        ) as fake:
            with Harness(fake, tmp) as h:
                a = conversation(SYS_A, USER_A)
                b = conversation(SYS_B, USER_B)
                chat(h.port, a, session="A")
                wait_idle(h.port, 1)
                # Remember A's snapshot filename through the session index.
                a_record = next(
                    s for s in h.state.store.list_dicts() if s["session_id"] == "A"
                )
                a_file = a_record["snapshot_file"]
                self.assertTrue((fake.storage_dir / a_file).exists())
                chat(h.port, b, session="B")
                wait_idle(h.port, 2)
                a2 = followup(a, "r-whatever", "Follow up after a rejected restore.")
                ra2 = chat(h.port, a2, session="A")
                self.assertEqual(ra2.status, 200)
                self.assertEqual(ra2.headers["x-warmctx-plan"], "cold")
                self.assertEqual(ra2.headers["x-warmctx-cache-verified"], "false")
                self.assertFalse((fake.storage_dir / a_file).exists())
                wait_idle(h.port, 3)
                _, sess = admin_json(h.port, "GET", "/warmctx/sessions")
                by_session = {s["session_id"]: s for s in sess["sessions"]}
                self.assertEqual(set(by_session), {"A", "B"})
                # The rejected snapshot was dropped; the cold retry saved a fresh one.
                self.assertNotEqual(by_session["A"]["snapshot_file"], a_file)
                self.assertTrue((fake.storage_dir / by_session["A"]["snapshot_file"]).exists())

    def test_two_slot_concurrency_and_lru_eviction(self):
        with tempfile.TemporaryDirectory() as tmp, FakeLlama(
            slots=2, storage_dir=Path(tmp) / "engine", chat_delay=0.35
        ) as fake:
            with Harness(fake, tmp) as h:
                a = conversation(SYS_A, USER_A)
                b = conversation(SYS_B, USER_B)
                with concurrent.futures.ThreadPoolExecutor(2) as ex:
                    fa = ex.submit(chat, h.port, a, session="A")
                    fb = ex.submit(chat, h.port, b, session="B")
                    t0 = time.monotonic()
                    ra = fa.result()
                    rb = fb.result()
                    elapsed = time.monotonic() - t0
                self.assertEqual(ra.status, 200)
                self.assertEqual(rb.status, 200)
                self.assertEqual({ra.headers["x-warmctx-slot"], rb.headers["x-warmctx-slot"]}, {"0", "1"})
                self.assertLess(elapsed, 0.62, "two slots should decode in parallel")
                slots_used = sorted(r["slot"] for r in fake.requests)
                self.assertEqual(slots_used, [0, 1])
                wait_idle(h.port, 2)

                # Whichever session finished first is the LRU victim for C.
                recs = {s["session_id"]: s for s in h.state.store.list_dicts()}
                lru = min(recs.values(), key=lambda r: r["last_used_at"])["session_id"]
                self.assertIn(lru, {"A", "B"})

                session_slots = {
                    "A": ra.headers["x-warmctx-slot"],
                    "B": rb.headers["x-warmctx-slot"],
                }
                c = conversation(SYS_C, USER_C)
                rc = chat(h.port, c, session="C")
                self.assertEqual(rc.headers["x-warmctx-plan"], "cold")
                self.assertEqual(rc.headers["x-warmctx-slot"], session_slots[lru])
                wait_idle(h.port, 3)

                # The non-evicted session is still live; the evicted one restores.
                other = "B" if lru == "A" else "A"
                other_conv, other_reply = (b, rb.content) if other == "B" else (a, ra.content)
                ro = chat(
                    h.port,
                    followup(other_conv, other_reply, "Continue on the still-live slot."),
                    session=other,
                )
                self.assertEqual(ro.headers["x-warmctx-plan"], "live")
                self.assertEqual(ro.headers["x-warmctx-cache-verified"], "true")
                wait_idle(h.port, 4)

                lru_conv, lru_reply = (b, rb.content) if lru == "B" else (a, ra.content)
                rl = chat(
                    h.port,
                    followup(lru_conv, lru_reply, "Continue after being parked."),
                    session=lru,
                )
                self.assertEqual(rl.headers["x-warmctx-plan"], "restore")
                self.assertEqual(rl.headers["x-warmctx-cache-verified"], "true")
                wait_idle(h.port, 5)

                _, stats = admin_json(h.port, "GET", "/warmctx/stats")
                self.assertEqual(stats["verified_hits"], 2)
                self.assertEqual(stats["cache"]["sessions"], 3)

    def test_single_slot_queue_and_queue_timeout(self):
        with tempfile.TemporaryDirectory() as tmp, FakeLlama(
            slots=1, storage_dir=Path(tmp) / "engine", chat_delay=0.25
        ) as fake:
            with Harness(fake, tmp, queue_timeout=5.0) as h:
                a = conversation(SYS_A, USER_A)
                b = conversation(SYS_B, USER_B)
                t0 = time.monotonic()
                with concurrent.futures.ThreadPoolExecutor(2) as ex:
                    fa = ex.submit(chat, h.port, a, session="A")
                    fb = ex.submit(chat, h.port, b, session="B")
                    ra, rb = fa.result(), fb.result()
                elapsed = time.monotonic() - t0
                self.assertEqual(ra.status, 200)
                self.assertEqual(rb.status, 200)
                self.assertGreaterEqual(elapsed, 0.45, "one slot must serialize requests")
                wait_idle(h.port, 2)
                _, stats = admin_json(h.port, "GET", "/warmctx/stats")
                self.assertGreaterEqual(stats["slot_waits"], 1)

            with Harness(fake, tmp, queue_timeout=0.05) as h:
                # Fake still has chat_delay=0.25; second request times out waiting.
                t0 = time.monotonic()
                with concurrent.futures.ThreadPoolExecutor(2) as ex:
                    fa = ex.submit(chat, h.port, a, session="A2")
                    deadline = time.monotonic() + 1.0
                    while not fake.slots[0].processing and time.monotonic() < deadline:
                        time.sleep(0.005)
                    self.assertTrue(fake.slots[0].processing, "first request did not reach the slot")
                    fb = ex.submit(chat, h.port, b, session="B2")
                    ra = fa.result()
                    rb = fb.result()
                self.assertEqual(ra.status, 200)
                self.assertEqual(rb.status, 503)
                self.assertIn("queue-timeout", rb.json["error"]["message"])
                self.assertGreater(time.monotonic() - t0, 0.05)

    def test_streaming_restart_and_eviction_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / "engine"
            with FakeLlama(slots=1, storage_dir=engine) as fake:
                with Harness(fake, tmp) as h:
                    a = conversation(SYS_A, USER_A)
                    b = conversation(SYS_B, USER_B)
                    ra = chat(h.port, a, session="A", stream=True)
                    self.assertEqual(ra.status, 200)
                    self.assertTrue(ra.content.startswith("r-"))
                    self.assertEqual(ra.headers["x-warmctx-plan"], "cold")
                    self.assertEqual(ra.headers["x-warmctx-session"], "A")
                    self.assertIn("timings", ra.raw.decode("utf-8"))
                    first_reply = ra.content
                    wait_idle(h.port, 1)

                    a2 = followup(a, first_reply, "Continue streaming on the live slot.")
                    ra2 = chat(h.port, a2, session="A", stream=True)
                    self.assertEqual(ra2.headers["x-warmctx-plan"], "live")
                    self.assertEqual(ra2.content, chat_reply_reference(a2))
                    self.assertGreater(ra2.timings.get("cache_n", 0), 64)
                    wait_idle(h.port, 2)

                    _, stats = admin_json(h.port, "GET", "/warmctx/stats")
                    self.assertEqual(stats["verified_hits"], 1)
                    self.assertEqual(stats["misses"], 1)
                    self.assertIsNotNone(stats["average_ttft_ms"])

                # A new proxy process (slots reset, snapshots still on disk)
                # should restore A from disk and verify the hit.
                with Harness(fake, tmp) as h2:
                    a = conversation(SYS_A, USER_A)
                    # Reconstruct the same conversation using the deterministic reply.
                    reply1 = chat_reply_reference(a)
                    a2 = followup(a, reply1, "Continue streaming after a warm restore.")
                    reply2 = chat_reply_reference(a2)
                    a3 = followup(a2, reply2, "Third turn after a proxy restart.")
                    ra3 = chat(h2.port, a3, session="A")
                    self.assertEqual(ra3.headers["x-warmctx-plan"], "restore")
                    self.assertEqual(ra3.headers["x-warmctx-cache-verified"], "true")
                    wait_idle(h2.port, 1)
                    _, stats2 = admin_json(h2.port, "GET", "/warmctx/stats")
                    self.assertEqual(stats2["verified_hits"], 1)

                    # Tiny budget: saving C must evict A and B snapshots.
                    b = conversation(SYS_B, USER_B)
                    chat(h2.port, b, session="B")
                    wait_idle(h2.port, 2)
                    self.assertEqual(len(h2.state.store.list_dicts()), 2)
                    h2.state.store.max_bytes = 64
                    c = conversation(SYS_C, USER_C)
                    rc = chat(h2.port, c, session="C")
                    self.assertEqual(rc.status, 200)
                    wait_idle(h2.port, 3)
                    sessions = h2.state.store.list_dicts()
                    self.assertEqual([s["session_id"] for s in sessions], ["C"])
                    owned = list(engine.glob(h2.state.store.file_prefix + "*.bin"))
                    self.assertEqual(len(owned), 1)
                    _, stats3 = admin_json(h2.port, "GET", "/warmctx/stats")
                    self.assertGreaterEqual(stats3["evictions"], 2)
                    self.assertGreaterEqual(stats3["cache"]["disk_bytes"], 64)

    def test_admin_purge_and_multimodal_bypass(self):
        with tempfile.TemporaryDirectory() as tmp, FakeLlama(slots=1, storage_dir=Path(tmp) / "engine") as fake:
            with Harness(fake, tmp) as h:
                a = conversation(SYS_A, USER_A)
                ra = chat(h.port, a, session="A")
                self.assertEqual(ra.status, 200)
                wait_idle(h.port, 1)
                status, sess = admin_json(h.port, "GET", "/warmctx/sessions")
                self.assertEqual(status, 200)
                key = sess["sessions"][0]["key"]
                snapshot = sess["sessions"][0]["snapshot_file"]
                self.assertTrue((fake.storage_dir / snapshot).exists())
                status, result = admin_json(h.port, "DELETE", f"/warmctx/sessions/{key}")
                self.assertEqual(status, 200)
                self.assertTrue(result["snapshot_removed"])
                self.assertTrue(result["live_slot_erased"])
                self.assertFalse((fake.storage_dir / snapshot).exists())
                status, sess2 = admin_json(h.port, "GET", "/warmctx/sessions")
                self.assertEqual(sess2["sessions"], [])

                multimodal = {
                    "model": "fake-model",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "what is this?"},
                                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
                            ],
                        }
                    ],
                    "max_tokens": 4,
                }
                conn = http.client.HTTPConnection("127.0.0.1", h.port, timeout=10)
                conn.request("POST", "/v1/chat/completions", json.dumps(multimodal), {"Content-Type": "application/json"})
                resp = conn.getresponse()
                body = resp.read()
                conn.close()
                self.assertEqual(resp.status, 200)
                self.assertIn("choices", json.loads(body))
                _, stats = admin_json(h.port, "GET", "/warmctx/stats")
                self.assertEqual(stats["requests"], 1)  # only the first chat went through the scheduler
                self.assertEqual(fake.requests[-1]["slot"], 0)

    def test_host_guard_chunked_body_bad_json_and_health(self):
        with tempfile.TemporaryDirectory() as tmp, FakeLlama(slots=1, storage_dir=Path(tmp) / "engine") as fake:
            with Harness(fake, tmp) as h:
                status, health = admin_json(h.port, "GET", "/warmctx/health")
                self.assertEqual(status, 200)
                self.assertTrue(health["ok"])
                self.assertEqual(health["slots"], 1)

                # Foreign Host header is rejected (DNS-rebinding guard).
                conn = http.client.HTTPConnection("127.0.0.1", h.port, timeout=5)
                conn.putrequest("GET", "/warmctx/health", skip_host=True)
                conn.putheader("Host", "evil.example")
                conn.endheaders()
                resp = conn.getresponse()
                body = resp.read()
                conn.close()
                self.assertEqual(resp.status, 403)
                self.assertIn("foreign Host", body.decode())

                # Chunked request body is accepted and forwarded.
                payload = {
                    "model": "fake-model",
                    "messages": conversation(SYS_A, USER_A),
                    "max_tokens": 4,
                }
                raw_json = json.dumps(payload).encode()
                mid = len(raw_json) // 2
                chunked = (
                    f"{len(raw_json[:mid]):x}\r\n".encode()
                    + raw_json[:mid]
                    + b"\r\n"
                    + f"{len(raw_json[mid:]):x}\r\n".encode()
                    + raw_json[mid:]
                    + b"\r\n0\r\n\r\n"
                )
                request = (
                    b"POST /v1/chat/completions HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Transfer-Encoding: chunked\r\n"
                    b"X-WarmCtx-Session: chunked\r\n"
                    b"Connection: close\r\n\r\n"
                    + chunked
                )
                sock = socket.create_connection(("127.0.0.1", h.port), timeout=5)
                sock.sendall(request)
                chunks: list[bytes] = []
                while True:
                    data = sock.recv(65536)
                    if not data:
                        break
                    chunks.append(data)
                sock.close()
                raw_response = b"".join(chunks)
                self.assertTrue(raw_response.startswith(b"HTTP/1.1 200"))
                self.assertIn(b"x-warmctx-session", raw_response.lower())
                self.assertIn(b"chatcmpl-fake", raw_response)
                wait_idle(h.port, 1)

                # Non-chat bad JSON falls through to upstream unchanged.
                conn = http.client.HTTPConnection("127.0.0.1", h.port, timeout=5)
                conn.request("POST", "/v1/chat/completions", b"not json", {"Content-Type": "application/json"})
                resp = conn.getresponse()
                body = resp.read()
                conn.close()
                self.assertEqual(resp.status, 400)
                self.assertIn(b"bad json", body)


    def test_quarantine_after_repeated_ineffective_restores(self):
        with tempfile.TemporaryDirectory() as tmp, FakeLlama(
            slots=1, storage_dir=Path(tmp) / "engine", restore_mode="silent_miss"
        ) as fake:
            with Harness(fake, tmp, quarantine_after=2) as h:
                a = conversation(SYS_A, USER_A)
                b = conversation(SYS_B, USER_B)
                c = conversation(SYS_C, USER_C)
                d = [{"role": "system", "content": "You are Delta. " + "delta-context " * 8},
                     {"role": "user", "content": "Delta task: inspect module delta and report issues. " * 3}]
                ra = chat(h.port, a, session="A")
                wait_idle(h.port, 1)
                chat(h.port, b, session="B")
                wait_idle(h.port, 2)

                a2 = followup(a, ra.content, "Second turn after the first ineffective restore.")
                ra2 = chat(h.port, a2, session="A")
                self.assertEqual(ra2.headers["x-warmctx-plan"], "restore")
                self.assertEqual(ra2.headers["x-warmctx-cache-verified"], "false")
                wait_idle(h.port, 3)
                _, sess = admin_json(h.port, "GET", "/warmctx/sessions")
                rec_a = {s["session_id"]: s for s in sess["sessions"]}["A"]
                self.assertFalse(rec_a["quarantined"])
                self.assertEqual(rec_a["ineffective_restores"], 1)
                a_file = rec_a["snapshot_file"]
                self.assertTrue((fake.storage_dir / a_file).exists())

                # Evict A, then fail one more restore; that crosses the threshold.
                chat(h.port, c, session="C")
                wait_idle(h.port, 4)
                a3 = followup(a2, ra2.content, "Third turn after the second ineffective restore.")
                ra3 = chat(h.port, a3, session="A")
                self.assertEqual(ra3.headers["x-warmctx-plan"], "restore")
                self.assertEqual(ra3.headers["x-warmctx-cache-verified"], "false")
                wait_idle(h.port, 5)
                self.assertFalse((fake.storage_dir / a_file).exists())
                _, stats = admin_json(h.port, "GET", "/warmctx/stats")
                self.assertEqual(stats["quarantines"], 1)
                self.assertEqual(stats["ineffective_restores"], 2)
                self.assertEqual(stats["verified_hits"], 0)
                _, sess = admin_json(h.port, "GET", "/warmctx/sessions")
                rec_a = {s["session_id"]: s for s in sess["sessions"]}["A"]
                self.assertTrue(rec_a["quarantined"])
                self.assertIsNone(rec_a["snapshot_file"])
                self.assertEqual(rec_a["snapshot_bytes"], 0)

                # A quarantined session keeps working, but no longer attempts
                # restores and never persists a new snapshot.
                chat(h.port, d, session="D")
                wait_idle(h.port, 6)
                a4 = followup(a3, ra3.content, "Fourth turn while quarantined.")
                ra4 = chat(h.port, a4, session="A")
                self.assertEqual(ra4.headers["x-warmctx-plan"], "cold")
                self.assertEqual(ra4.headers["x-warmctx-cache-verified"], "false")
                wait_idle(h.port, 7)
                _, sess = admin_json(h.port, "GET", "/warmctx/sessions")
                rec_a = {s["session_id"]: s for s in sess["sessions"]}["A"]
                self.assertTrue(rec_a["quarantined"])
                self.assertIsNone(rec_a["snapshot_file"])
                _, stats = admin_json(h.port, "GET", "/warmctx/stats")
                self.assertEqual(stats["quarantines"], 1)

    def test_ttl_expires_parked_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp, FakeLlama(slots=1, storage_dir=Path(tmp) / "engine") as fake:
            with Harness(fake, tmp, ttl_hours=1.0) as h:
                a = conversation(SYS_A, USER_A)
                b = conversation(SYS_B, USER_B)
                ra = chat(h.port, a, session="A")
                wait_idle(h.port, 1)
                _, sess = admin_json(h.port, "GET", "/warmctx/sessions")
                rec_a = sess["sessions"][0]
                a_key = rec_a["key"]
                a_file = rec_a["snapshot_file"]
                # Age A beyond the one-hour TTL without waiting.
                h.state.store.touch(a_key, time.time() - 7200)

                rb = chat(h.port, b, session="B")
                self.assertEqual(rb.headers["x-warmctx-plan"], "cold")
                wait_idle(h.port, 2)
                self.assertFalse((fake.storage_dir / a_file).exists())
                _, sess = admin_json(h.port, "GET", "/warmctx/sessions")
                self.assertEqual({s["session_id"] for s in sess["sessions"]}, {"B"})
                _, stats = admin_json(h.port, "GET", "/warmctx/stats")
                self.assertGreaterEqual(stats["expirations"], 1)
                self.assertGreater(stats["expired_bytes"], 0)

                # A's state was not resurrected when its slot was reassigned.
                a2 = followup(a, ra.content, "Follow up after TTL expiration.")
                ra2 = chat(h.port, a2, session="A")
                self.assertEqual(ra2.headers["x-warmctx-plan"], "cold")
                self.assertEqual(ra2.headers["x-warmctx-cache-verified"], "false")

    def test_max_session_cap_rejects_oversize_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp, FakeLlama(slots=1, storage_dir=Path(tmp) / "engine") as fake:
            with Harness(fake, tmp, max_session_gb=1e-7) as h:
                a = conversation(SYS_A, USER_A)
                ra = chat(h.port, a, session="A")
                self.assertEqual(ra.status, 200)
                wait_idle(h.port, 1)
                _, stats = admin_json(h.port, "GET", "/warmctx/stats")
                self.assertEqual(stats["snapshots_saved"], 0)
                self.assertEqual(stats["snapshots_failed"], 1)
                self.assertEqual(stats["cache"]["sessions"], 0)
                self.assertEqual(h.state.store.list_dicts(), [])
                self.assertEqual(
                    list(fake.storage_dir.glob(h.state.store.file_prefix + "*.bin")), []
                )
                # The live slot still serves a fast follow-up, even though the
                # oversize snapshot cannot be parked.
                a2 = followup(a, ra.content, "Continue on the live slot after a rejected snapshot.")
                ra2 = chat(h.port, a2, session="A")
                self.assertEqual(ra2.headers["x-warmctx-plan"], "live")
                self.assertEqual(ra2.headers["x-warmctx-cache-verified"], "true")
                wait_idle(h.port, 2)
                _, sess = admin_json(h.port, "GET", "/warmctx/sessions")
                self.assertEqual(len(sess["sessions"]), 1)
                self.assertEqual(sess["sessions"][0]["session_id"], "A")
                self.assertIsNone(sess["sessions"][0]["snapshot_file"])
                self.assertEqual(sess["sessions"][0]["live_slot"], 0)

    def test_fork_api_and_forked_chat(self):
        with tempfile.TemporaryDirectory() as tmp, FakeLlama(slots=1, storage_dir=Path(tmp) / "engine") as fake:
            with Harness(fake, tmp) as h:
                a = conversation(SYS_A, USER_A)
                ra = chat(h.port, a, session="A")
                wait_idle(h.port, 1)
                _, sess = admin_json(h.port, "GET", "/warmctx/sessions")
                source = sess["sessions"][0]
                a_key = source["key"]
                status, result = admin_post_json(
                    h.port,
                    f"/warmctx/sessions/{a_key}/fork",
                    {"session_id": "A-fork"},
                )
                self.assertEqual(status, 201)
                self.assertEqual(result["session_id"], "A-fork")
                self.assertNotEqual(result["key"], a_key)
                self.assertEqual(result["prompt_tokens"], source["prompt_tokens"])
                self.assertGreater(result["snapshot_bytes"], 0)

                status, _ = admin_post_json(
                    h.port, f"/warmctx/sessions/{a_key}/fork", {"session_id": "A-fork"}
                )
                self.assertEqual(status, 409)
                status, _ = admin_post_json(
                    h.port, "/warmctx/sessions/does-not-exist/fork", {"session_id": "other"}
                )
                self.assertEqual(status, 404)
                status, _ = admin_post_json(
                    h.port, f"/warmctx/sessions/{a_key}/fork", {"session_id": ""}
                )
                self.assertEqual(status, 400)

                # The fork is an independent parked session: switching to it
                # evicts A and restores the forked snapshot, verified.
                a2 = followup(a, ra.content, "Continue on the forked branch.")
                rf = chat(h.port, a2, session="A-fork")
                self.assertEqual(rf.headers["x-warmctx-plan"], "restore")
                self.assertEqual(rf.headers["x-warmctx-cache-verified"], "true")
                self.assertEqual(rf.content, chat_reply_reference(a2))
                wait_idle(h.port, 2)

                _, sess = admin_json(h.port, "GET", "/warmctx/sessions")
                by_sid = {s["session_id"]: s for s in sess["sessions"]}
                self.assertIn("A", by_sid)
                self.assertIn("A-fork", by_sid)
                self.assertNotEqual(by_sid["A"]["snapshot_file"], by_sid["A-fork"]["snapshot_file"])
                self.assertTrue((fake.storage_dir / by_sid["A"]["snapshot_file"]).is_file())
                self.assertTrue((fake.storage_dir / by_sid["A-fork"]["snapshot_file"]).is_file())
                _, stats = admin_json(h.port, "GET", "/warmctx/stats")
                self.assertEqual(stats["forks"], 1)

    def test_prometheus_metrics_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp, FakeLlama(slots=1, storage_dir=Path(tmp) / "engine") as fake:
            with Harness(fake, tmp) as h:
                status, content_type, text = admin_text(h.port, "/warmctx/metrics")
                self.assertEqual(status, 200)
                self.assertIn("text/plain", content_type)
                self.assertIn("warmctx_requests_total", text)
                self.assertIn("warmctx_sessions", text)
                self.assertIn("warmctx_slots", text)

                ra = chat(h.port, conversation(SYS_A, USER_A), session="A")
                self.assertEqual(ra.status, 200)
                wait_idle(h.port, 1)
                status, _, text = admin_text(h.port, "/warmctx/metrics")
                self.assertEqual(status, 200)
                metrics: dict[str, float] = {}
                for line in text.splitlines():
                    if not line or line.startswith("#"):
                        continue
                    name, value = line.rsplit(" ", 1)
                    metrics[name] = float(value)
                self.assertEqual(metrics['warmctx_requests_total{status="completed"}'], 1.0)
                self.assertEqual(metrics['warmctx_requests_total{status="error"}'], 0.0)
                self.assertEqual(metrics["warmctx_misses_total"], 1.0)
                self.assertEqual(metrics["warmctx_verified_hits_total"], 0.0)
                self.assertEqual(metrics["warmctx_snapshots_saved_total"], 1.0)
                self.assertEqual(metrics['warmctx_sessions{state="parked"}'], 1.0)
                self.assertEqual(metrics['warmctx_sessions{state="quarantined"}'], 0.0)
                self.assertEqual(metrics['warmctx_slots{state="idle"}'], 1.0)
                self.assertEqual(metrics['warmctx_slots{state="busy"}'], 0.0)
                self.assertGreater(metrics["warmctx_disk_bytes"], 0.0)


def chat_reply_reference(messages: list[dict]) -> str:
    from warmctx.util import sha256_hex

    return "r-" + sha256_hex(json.dumps(messages, ensure_ascii=False))[:10]


if __name__ == "__main__":
    unittest.main()
