#!/usr/bin/env python3
"""Multi-session switching benchmark for WarmCtx.

Creates N long independent sessions, runs their first turns cold, then
round-robins follow-up turns so each request switches back to a parked
session (with one llama-server slot). Measures client-observed time to first
token and end-to-end wall time, plus engine-reported token reuse.

Usage:
  python3 scripts/bench_sessions.py --url http://127.0.0.1:8737 \
      --sessions 3 --chunks 120 --repeat 2
"""

from __future__ import annotations

import argparse
import http.client
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from urllib.parse import urlsplit


@dataclass
class TurnResult:
    session: str
    phase: str
    plan: str
    status: int
    wall_ms: float
    ttft_ms: float | None
    prompt_tokens: int | None
    cached_tokens: int | None
    prompt_n: int | None
    prompt_ms: float | None
    expected_tokens: int | None
    verified_header: str | None
    reply: str


def make_document(tag: str, chunks: int) -> str:
    return "\n".join(
        f"Section {i} of the {tag} handbook: the {tag} module owns component_{tag}_{i}, "
        f"validates entry_{i} against checksum_{i}, and records milestone_{i} in the {tag} ledger."
        for i in range(chunks)
    )


def normalize_base(url: str) -> tuple[str, int, str]:
    parsed = urlsplit(url if "://" in url else "http://" + url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    base = parsed.path.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    return host, port, parsed.scheme or "http"


def stream_chat(
    host: str,
    port: int,
    scheme: str,
    messages: list[dict],
    session: str,
    *,
    max_tokens: int,
    timeout: float,
) -> TurnResult:
    payload = {
        "model": "warmctx-bench",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "X-WarmCtx-Session": session,
    }
    conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout)
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    content: list[str] = []
    timings: dict = {}
    usage: dict = {}
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(payload), headers)
        resp = conn.getresponse()
        status = resp.status
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            try:
                obj = json.loads(data.decode("utf-8", "replace"))
            except ValueError:
                continue
            if isinstance(obj.get("timings"), dict):
                timings.update(obj["timings"])
            if isinstance(obj.get("usage"), dict):
                usage.update(obj["usage"])
            for choice in obj.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = delta.get("content")
                if isinstance(piece, str) and piece:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    content.append(piece)
        wall_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        conn.close()
    plan = resp_headers.get("x-warmctx-plan", "?")
    expected = resp_headers.get("x-warmctx-expected-tokens")
    cached = timings.get("cache_n")
    if cached is None:
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    prompt_total = usage.get("prompt_tokens") or timings.get("prompt_tokens")
    if prompt_total is None and cached is not None and timings.get("prompt_n") is not None:
        prompt_total = int(cached) + int(timings["prompt_n"])
    return TurnResult(
        session=session,
        phase="",
        plan=plan,
        status=status,
        wall_ms=wall_ms,
        ttft_ms=ttft_ms,
        prompt_tokens=prompt_total,
        cached_tokens=int(cached) if cached is not None else None,
        prompt_n=timings.get("prompt_n"),
        prompt_ms=timings.get("prompt_ms"),
        expected_tokens=int(expected) if expected is not None else None,
        verified_header=resp_headers.get("x-warmctx-cache-verified"),
        reply="".join(content),
    )


def median(values: list[float]) -> float | None:
    return round(statistics.median(values), 1) if values else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8737", help="WarmCtx proxy base URL")
    parser.add_argument("--sessions", type=int, default=3)
    parser.add_argument(
        "--chunks",
        default="120",
        help="paragraphs per session document: one int for all, or comma-separated per session",
    )
    parser.add_argument("--repeat", type=int, default=2, help="follow-up rounds for every session")
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--out", help="write raw results JSON here")
    args = parser.parse_args(argv)

    host, port, scheme = normalize_base(args.url)
    tags = [f"S{i + 1}" for i in range(args.sessions)]
    names = ["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT"]
    results: list[TurnResult] = []
    histories: dict[str, list[dict]] = {}

    try:
        parsed_chunks = [int(part.strip()) for part in str(args.chunks).split(",") if part.strip()]
    except ValueError:
        print("--chunks must be an integer or comma-separated integers", file=sys.stderr)
        return 2
    if len(parsed_chunks) == 1:
        chunk_list = parsed_chunks * args.sessions
    elif len(parsed_chunks) == args.sessions:
        chunk_list = parsed_chunks
    else:
        print(
            f"--chunks needs 1 value or {args.sessions} comma-separated values",
            file=sys.stderr,
        )
        return 2

    print(
        f"WarmCtx benchmark: {args.sessions} sessions, chunks={chunk_list}, "
        f"{args.repeat} follow-up round(s), max_tokens={args.max_tokens}",
        flush=True,
    )

    for idx, tag in enumerate(tags):
        name = names[idx % len(names)] + (str(idx) if idx >= len(names) else "")
        system = (
            f"You are handling the {name} workstream. Be exact and brief. "
            f"Only the {name} handbook is relevant."
        )
        user = (
            make_document(name, chunk_list[idx])
            + "\n\nQuestion: which handbook is this, and what is the module prefix? "
            "Answer with the tag and prefix only."
        )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        res = stream_chat(host, port, scheme, messages, tag, max_tokens=args.max_tokens, timeout=args.timeout)
        res.phase = "cold"
        results.append(res)
        histories[tag] = messages + [{"role": "assistant", "content": res.reply}]
        print(
            f"  [cold] {tag}: status={res.status} plan={res.plan} wall={res.wall_ms:.0f}ms "
            f"ttft={res.ttft_ms and round(res.ttft_ms)}ms prompt_tokens={res.prompt_tokens} "
            f"cached={res.cached_tokens}",
            flush=True,
        )
        if res.status != 200 or not res.reply or res.prompt_tokens is None:
            print(
                "request failed or returned an empty/error stream; aborting. "
                f"status={res.status} reply={res.reply!r} timings missing={res.prompt_n is None}. "
                "Check the proxy/llama-server logs.",
                file=sys.stderr,
            )
            return 1

    for round_idx in range(args.repeat):
        for tag in tags:
            histories[tag].append({"role": "user", "content": "Repeat the handbook name. One word only."})
            res = stream_chat(
                host, port, scheme, histories[tag], tag, max_tokens=args.max_tokens, timeout=args.timeout
            )
            res.phase = "warm"
            results.append(res)
            histories[tag].append({"role": "assistant", "content": res.reply})
            print(
                f"  [warm {round_idx + 1}] {tag}: status={res.status} plan={res.plan} wall={res.wall_ms:.0f}ms "
                f"ttft={res.ttft_ms and round(res.ttft_ms)}ms prompt_tokens={res.prompt_tokens} "
                f"cached={res.cached_tokens} expected={res.expected_tokens} verified={res.verified_header}",
                flush=True,
            )
            if res.status != 200 or not res.reply or res.prompt_tokens is None:
                print(
                    "request failed or returned an empty/error stream; aborting. "
                    f"status={res.status} reply={res.reply!r} timings missing={res.prompt_n is None}. "
                    "Check the proxy/llama-server logs.",
                    file=sys.stderr,
                )
                return 1

    cold = [r for r in results if r.phase == "cold"]
    warm = [r for r in results if r.phase == "warm"]
    cold_wall = median([r.wall_ms for r in cold])
    warm_wall = median([r.wall_ms for r in warm])
    cold_ttft = median([r.ttft_ms for r in cold if r.ttft_ms is not None])
    warm_ttft = median([r.ttft_ms for r in warm if r.ttft_ms is not None])
    cold_prompt = median([float(r.prompt_tokens or 0) for r in cold])
    warm_cached = median([float(r.cached_tokens or 0) for r in warm])
    warm_prompt = median([float(r.prompt_tokens or 0) for r in warm])
    reuse_pct = (100.0 * warm_cached / warm_prompt) if warm_cached is not None and warm_prompt else None

    summary = {
        "url": args.url,
        "sessions": args.sessions,
        "chunks": chunk_list if len(set(chunk_list)) > 1 else chunk_list[0],
        "repeat": args.repeat,
        "max_tokens": args.max_tokens,
        "cold": {
            "count": len(cold),
            "median_wall_ms": cold_wall,
            "median_ttft_ms": cold_ttft,
            "median_prompt_tokens": cold_prompt,
            "plans": {p: sum(1 for r in cold if r.plan == p) for p in sorted({r.plan for r in cold})},
        },
        "warm": {
            "count": len(warm),
            "median_wall_ms": warm_wall,
            "median_ttft_ms": warm_ttft,
            "median_prompt_tokens": warm_prompt,
            "median_cached_tokens": warm_cached,
            "median_reuse_percent": round(reuse_pct, 1) if reuse_pct is not None else None,
            "plans": {p: sum(1 for r in warm if r.plan == p) for p in sorted({r.plan for r in warm})},
            "wall_speedup": round(cold_wall / warm_wall, 1) if cold_wall and warm_wall else None,
            "ttft_speedup": round(cold_ttft / warm_ttft, 1) if cold_ttft and warm_ttft else None,
        },
        "turns": [asdict(r) for r in results],
    }
    print("\nSummary")
    print(f"  cold median: wall {cold_wall:.0f} ms | ttft {cold_ttft and round(cold_ttft)} ms | prompt {cold_prompt:.0f} tok")
    print(
        f"  warm median: wall {warm_wall:.0f} ms | ttft {warm_ttft and round(warm_ttft)} ms | "
        f"cached {warm_cached:.0f}/{warm_prompt:.0f} tok ({reuse_pct:.1f}%)"
    )
    print(
        f"  speedup: wall {summary['warm']['wall_speedup']}x | ttft {summary['warm']['ttft_speedup']}x | "
        f"plans {summary['warm']['plans']}"
    )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"  raw results: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
