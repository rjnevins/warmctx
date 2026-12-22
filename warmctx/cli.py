"""warmctx command line interface."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import secrets
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import __version__
from .config import ServeConfig
from .prompt import SESSION_HEADERS
from .server import ConfigError, build_state, extract_metrics, make_server
from .upstream import Upstream, UpstreamError
from .util import human_bytes, human_ms


def _log_level(value: str) -> int:
    return getattr(logging, value.upper(), logging.INFO)


def _upstream_api_key(args) -> str | None:
    return getattr(args, "upstream_api_key", None) or os.environ.get(
        "WARMCTX_UPSTREAM_API_KEY"
    )


def _normalize_proxy_url(url: str) -> str:
    url = url.strip().rstrip("/")
    if "://" not in url:
        url = "http://" + url
    if url.endswith("/v1"):
        url = url[:-3]
    return url


def _tail(path: Path, lines: int = 30) -> str:
    try:
        data = path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(data[-lines:])


def _terminate_child(child: subprocess.Popen, log_file) -> None:
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            child.kill()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
    if log_file is not None:
        try:
            log_file.close()
        except Exception:
            pass


def _start_managed_server(
    args, config: ServeConfig, slots: int, ctx: int
) -> tuple[subprocess.Popen, object, Path]:
    llama = args.llama_server or "llama-server"
    resolved = shutil.which(llama) if os.sep not in llama else llama
    if not resolved or not os.path.exists(resolved):
        raise ConfigError(
            f"llama-server executable not found: {llama!r}. Install llama.cpp or pass --llama-server."
        )
    model = Path(args.model).expanduser()
    if not model.is_file():
        raise ConfigError(f"model file not found: {model}")

    config.cache_dir.mkdir(parents=True, exist_ok=True)
    config.resolved_engine_dir().mkdir(parents=True, exist_ok=True)
    log_path = config.cache_dir / "llama-server.log"
    cmd = [
        resolved,
        "-m",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.upstream_port),
        "--ctx-size",
        str(ctx * slots),
        "--parallel",
        str(slots),
        "--no-kv-unified",
        "--slot-save-path",
        str(config.resolved_engine_dir()),
        "--cache-ram",
        "0",
        "--no-webui",
    ]
    extra = list(args.extra or [])
    if extra and extra[0] == "--":
        extra = extra[1:]
    cmd.extend(extra)

    log_file = open(log_path, "ab", buffering=0)
    log_file.write(("\n$ " + " ".join(cmd) + "\n").encode())
    child = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )
    probe = Upstream(f"http://127.0.0.1:{args.upstream_port}", timeout=5.0)
    deadline = time.monotonic() + args.startup_timeout
    while time.monotonic() < deadline:
        if child.poll() is not None:
            tail = _tail(log_path)
            _terminate_child(child, log_file)
            raise ConfigError(
                f"llama-server exited with code {child.returncode} during startup.\n{tail}"
            )
        if probe.health():
            # /health can be green even after a Metal/CUDA graph init failure,
            # so prove the model can actually produce one token before starting.
            last_probe_error: Exception | None = None
            for attempt in range(2):
                try:
                    if probe.completion_probe(timeout=min(120.0, max(10.0, args.startup_timeout))):
                        try:
                            probe.erase_slot(0)
                        except UpstreamError:
                            pass
                        return child, log_file, log_path
                except UpstreamError as exc:
                    last_probe_error = exc
                if attempt == 0:
                    time.sleep(1.0)
            tail = _tail(log_path)
            _terminate_child(child, log_file)
            detail = f" ({last_probe_error})" if last_probe_error else ""
            raise ConfigError(
                "llama-server is up but failed a 1-token inference probe"
                f"{detail}. This usually means the compute backend could not initialize "
                f"(for example Metal/CUDA out of memory). See {log_path}\n{tail}"
            )
        time.sleep(0.25)
    tail = _tail(log_path)
    _terminate_child(child, log_file)
    raise ConfigError(
        f"llama-server did not become healthy within {args.startup_timeout:.0f}s. See {log_path}\n{tail}"
    )


def cmd_serve(args) -> int:
    logging.basicConfig(
        level=_log_level(args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    log = logging.getLogger("warmctx")
    managed = bool(args.model)
    if managed and args.upstream:
        raise ConfigError("use either --model (managed mode) or --upstream (attach mode), not both")
    attach_url = args.upstream or os.environ.get("WARMCTX_UPSTREAM")
    if not managed and not attach_url:
        raise ConfigError("provide --model <gguf> or --upstream <url>")

    cache_dir = Path(args.cache_dir).expanduser()
    engine_dir = (
        Path(args.engine_cache_dir).expanduser()
        if args.engine_cache_dir
        else cache_dir / "engine"
    )
    slots = args.slots if args.slots is not None else (1 if managed else None)
    ctx = args.ctx if args.ctx is not None else 32768
    if managed and (slots is None or slots < 1):
        raise ConfigError("--slots must be at least 1")
    if managed and ctx < 1:
        raise ConfigError("--ctx must be at least 1")
    config = ServeConfig(
        host=args.host,
        port=args.port,
        upstream_url=(
            f"http://127.0.0.1:{args.upstream_port}" if managed else attach_url
        ),
        cache_dir=cache_dir,
        engine_dir=engine_dir,
        max_cache_gb=args.max_cache_gb,
        min_match_tokens=args.min_match_tokens,
        queue_timeout=args.queue_timeout,
        upstream_timeout=args.upstream_timeout,
        upstream_api_key=None if managed else _upstream_api_key(args),
        reset_slots=not args.no_reset_slots,
        token_probe=not args.no_token_probe,
        quarantine_after=args.quarantine_after,
        ttl_hours=args.ttl_hours,
        max_session_gb=args.max_session_gb,
    )

    child: subprocess.Popen | None = None
    log_file = None
    state = None
    server = None
    old_handlers: dict[int, object] = {}

    def _handle_signal(signum, _frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            old_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)
        except (ValueError, OSError):
            pass

    try:
        if managed:
            assert slots is not None
            child, log_file, log_path = _start_managed_server(args, config, slots, ctx)
            log.info("managed llama-server ready (log: %s)", log_path)
        else:
            if args.ctx is not None:
                log.warning("--ctx is ignored in attach mode")
            if not args.engine_cache_dir:
                log.warning(
                    "attach mode without --engine-cache-dir: assuming your llama-server's "
                    "--slot-save-path is %s",
                    engine_dir,
                )
        state = build_state(config, logger=log, expected_slots=slots)
        server = make_server(config.host, config.port, state)
        log.info(
            "WarmCtx %s listening on http://%s:%d/v1 -> %s",
            __version__,
            config.host,
            config.port,
            state.upstream.url,
        )
        log.info(
            "session headers: %s (or automatic first-user-message key)",
            ", ".join(SESSION_HEADERS),
        )
        log.info(
            "slots=%d per_slot_ctx=%s disk_cap=%s",
            len(state.slots_info),
            ",".join(str(s.get("n_ctx")) for s in state.slots_info),
            "unlimited" if config.max_cache_gb <= 0 else f"{config.max_cache_gb:g} GB",
        )
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        log.info("shutting down")
    finally:
        if server is not None:
            try:
                server.server_close()
            except Exception:
                pass
        if state is not None:
            state.close()
        if child is not None:
            _terminate_child(child, log_file)
        for sig, handler in old_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass
    return 0


def _doctor_probe_messages() -> list[dict[str, str]]:
    doc = "\n".join(
        f"Section {i} of the doctor handbook: module doctor_{i} validates entry_{i}."
        for i in range(80)
    )
    return [
        {
            "role": "system",
            "content": "You are a precise diagnostic assistant. Answer briefly.",
        },
        {
            "role": "user",
            "content": doc
            + "\n\nQuestion: which handbook is this? Answer with the tag only.",
        },
    ]


def _doctor_probe(
    upstream: Upstream,
    engine_dir: Path,
    props: dict | None,
    slots: list[dict] | None,
    timeout: float = 60.0,
) -> dict:
    """Run a save/restore verification probe against one idle slot.

    Returns a result dict, or {"skipped": reason} when no safe probe is possible.
    Raises UpstreamError when the engine cannot save/restore the snapshot.
    """
    if not slots:
        return {"skipped": "no slots reported"}
    idle = [s for s in slots if not s.get("is_processing")]
    if not idle:
        return {"skipped": "no idle slot available"}
    slot_id = int(idle[0].get("id", 0))

    messages = _doctor_probe_messages()
    rendered = upstream.apply_template(
        {"messages": messages, "add_generation_prompt": True}
    )
    token_ids = upstream.tokenize(rendered)
    expected = len(token_ids)
    if expected < 64:
        return {"skipped": f"probe prompt is only {expected} tokens (<64)"}

    model = (props or {}).get("model_alias") or (props or {}).get("model_path") or "local"
    first_payload = {
        "model": model,
        "messages": messages,
        "max_tokens": 1,
        "temperature": 0,
        "stream": False,
        "cache_prompt": True,
        "id_slot": slot_id,
    }
    first_data = upstream.request_json(
        "POST", "/v1/chat/completions", first_payload, timeout=timeout
    )
    if (
        not isinstance(first_data, dict)
        or not isinstance(first_data.get("choices"), list)
        or not first_data["choices"]
        or first_data.get("error")
    ):
        raise UpstreamError("restore probe: first completion returned no choices")
    _, _, first_prompt_tokens, _, _ = extract_metrics(first_data)
    if first_prompt_tokens and first_prompt_tokens >= 64:
        expected = int(first_prompt_tokens)

    choice = first_data["choices"][0]
    message = choice.get("message") if isinstance(choice, dict) else {}
    reply = message.get("content") if isinstance(message, dict) else None
    if not isinstance(reply, str) or not reply:
        reply = "ok"
    follow_messages = messages + [
        {"role": "assistant", "content": reply},
        {"role": "user", "content": "Repeat the handbook tag. One word only."},
    ]
    follow_payload = {
        "model": model,
        "messages": follow_messages,
        "max_tokens": 1,
        "temperature": 0,
        "stream": False,
        "cache_prompt": True,
        "id_slot": slot_id,
    }

    filename = f"wc-doctor-{os.getpid()}-{secrets.token_hex(3)}.bin"
    path = engine_dir / filename
    try:
        save_t0 = time.perf_counter()
        upstream.save_slot(slot_id, filename)
        save_ms = (time.perf_counter() - save_t0) * 1000.0
        if not path.is_file():
            raise UpstreamError(
                f"save reported success but {filename} is missing from {engine_dir}; "
                "engine --slot-save-path must equal --engine-cache-dir"
            )
        snapshot_bytes = path.stat().st_size
        restore_t0 = time.perf_counter()
        upstream.restore_slot(slot_id, filename)
        restore_ms = (time.perf_counter() - restore_t0) * 1000.0
        follow_data = upstream.request_json(
            "POST", "/v1/chat/completions", follow_payload, timeout=timeout
        )
        cache_n, prompt_n, prompt_tokens, prompt_ms, predicted_n = extract_metrics(
            follow_data if isinstance(follow_data, dict) else {}
        )
        tolerance = max(8, math.ceil(expected * 0.02))
        verified = cache_n is not None and int(cache_n) >= expected - tolerance
        ineffective = cache_n is not None and not verified
        return {
            "slot": slot_id,
            "expected": expected,
            "cache_n": cache_n,
            "prompt_n": prompt_n,
            "prompt_tokens": prompt_tokens,
            "prompt_ms": prompt_ms,
            "predicted_n": predicted_n,
            "verified": verified,
            "ineffective": ineffective,
            "save_ms": save_ms,
            "restore_ms": restore_ms,
            "snapshot_bytes": snapshot_bytes,
        }
    finally:
        try:
            upstream.erase_slot(slot_id)
        except UpstreamError:
            pass
        try:
            path.unlink()
        except OSError:
            pass


def cmd_doctor(args) -> int:
    failures = 0
    warnings = 0

    def ok(msg: str) -> None:
        print(f"[ok]   {msg}")

    def warn(msg: str) -> None:
        nonlocal warnings
        warnings += 1
        print(f"[warn] {msg}")

    def fail(msg: str) -> None:
        nonlocal failures
        failures += 1
        print(f"[fail] {msg}")

    if sys.version_info >= (3, 10):
        ok(f"Python {sys.version.split()[0]}")
    else:
        fail(f"Python 3.10+ required, found {sys.version.split()[0]}")

    upstream = Upstream(args.upstream, api_key=_upstream_api_key(args), timeout=5.0)
    props = None
    slots = None
    try:
        props = upstream.props()
        ok(f"/props reachable at {upstream.url}")
    except UpstreamError as exc:
        fail(f"/props: {exc}")
    try:
        slots = upstream.slots()
        ok(f"/slots reachable ({len(slots)} slot(s))")
    except UpstreamError as exc:
        fail(f"/slots: {exc}")

    if props:
        kind = props.get("model_alias") or props.get("model_path") or "unknown"
        ok(f"model: {kind} | build: {props.get('build_info') or 'unknown'}")
    if slots:
        for slot in sorted(slots, key=lambda s: int(s.get("id", -1))):
            print(
                f"       slot {slot.get('id')}: n_ctx={slot.get('n_ctx')} "
                f"processing={slot.get('is_processing')}"
            )
        if args.slots is not None and args.slots != len(slots):
            fail(f"--slots {args.slots} does not match server total_slots={len(slots)}")
        else:
            ok("slot count matches" if args.slots is not None else "slot count auto-detected")
        if any(s.get("is_processing") for s in slots):
            warn("a slot is currently processing; avoid starting WarmCtx against a busy server")

    cache_dir = Path(args.cache_dir).expanduser()
    engine_dir = (
        Path(args.engine_cache_dir).expanduser()
        if args.engine_cache_dir
        else cache_dir / "engine"
    )
    try:
        engine_dir.mkdir(parents=True, exist_ok=True)
        probe = engine_dir / f".warmctx-doctor-{os.getpid()}"
        probe.write_text("ok")
        probe.unlink()
        ok(f"engine cache dir is writable: {engine_dir}")
    except OSError as exc:
        fail(f"engine cache dir is not writable: {engine_dir}: {exc}")
    try:
        usage = shutil.disk_usage(engine_dir)
        ok(
            f"free disk: {human_bytes(usage.free)} on the snapshot volume "
            f"(snapshots can be large: ~50-150 KB/token for dense models)"
        )
        if usage.free < 2 * 1024**3:
            warn("less than 2 GB free for KV snapshots")
    except OSError as exc:
        warn(f"could not read disk usage: {exc}")

    if slots and not args.no_probe_restore:
        upstream.timeout = max(upstream.timeout, 60.0)
        try:
            result = _doctor_probe(upstream, engine_dir, props, slots)
        except UpstreamError as exc:
            fail(f"restore probe: {exc}")
        else:
            if result.get("skipped"):
                warn(f"restore probe skipped: {result['skipped']}")
            elif result.get("verified"):
                ok(
                    f"restore probe verified on slot {result['slot']}: "
                    f"reused {result['cache_n']} of expected {result['expected']} tokens "
                    f"(save {result['save_ms']:.0f} ms, restore {result['restore_ms']:.0f} ms, "
                    f"snapshot {human_bytes(result['snapshot_bytes'])})"
                )
            elif result.get("cache_n") is None:
                warn(
                    f"restore probe could not verify slot {result['slot']}: "
                    "engine did not report cache_n/prompt_n timings"
                )
            else:
                warn(
                    f"restore probe ineffective on slot {result['slot']}: "
                    f"engine reported cache_n={result['cache_n']} vs expected "
                    f"{result['expected']} tokens. WarmCtx will treat restores as ineffective "
                    "and quarantine after repeated failures; hybrid/SWA engines often behave "
                    "this way."
                )

    print(
        "       note: llama-server does not expose --slot-save-path over HTTP; "
        f"make sure it equals {engine_dir}"
    )
    print(
        "       recommended server flags: --slots --slot-save-path <engine_dir> "
        "--cache-ram 0 -np <N> -c <ctx*N> -no-kvu"
    )
    print(
        f"       sessions: {failures} failure(s), {warnings} warning(s)"
    )
    return 1 if failures else 0


def _get_json(url: str, timeout: float = 15.0):
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _post_json(url: str, payload: dict, timeout: float = 30.0):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def cmd_fork(args) -> int:
    base = _normalize_proxy_url(args.url)
    try:
        data = _get_json(base + "/warmctx/sessions")
    except (OSError, urllib.error.URLError, ValueError) as exc:
        print(f"warmctx: could not fetch sessions from {base}: {exc}", file=sys.stderr)
        return 1
    sessions = data.get("sessions") or []
    matches = [
        s
        for s in sessions
        if s.get("key") == args.source
        or str(s.get("key") or "").startswith(args.source)
        or s.get("session_id") == args.source
    ]
    if not matches:
        print(f"warmctx: no session matches {args.source!r}", file=sys.stderr)
        return 1
    if len({s["key"] for s in matches}) > 1:
        keys = ", ".join(str(s["key"])[:12] for s in matches[:6])
        print(f"warmctx: {args.source!r} is ambiguous; matches: {keys}", file=sys.stderr)
        return 1
    source = matches[0]
    new_session_id = args.to or f"{source.get('session_id') or 'fork'}-fork-{int(time.time())}"
    try:
        result = _post_json(
            f"{base}/warmctx/sessions/{source['key']}/fork",
            {"session_id": new_session_id},
        )
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        try:
            detail = json.loads(detail).get("error", {}).get("message", detail)
        except ValueError:
            pass
        print(f"warmctx: fork failed ({exc.code}): {detail}", file=sys.stderr)
        return 1
    except (OSError, urllib.error.URLError, ValueError) as exc:
        print(f"warmctx: fork request failed: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            f"forked {str(source['key'])[:12]} -> {str(result['key'])[:12]} "
            f"session={result['session_id']} prompt_tokens={result['prompt_tokens']}"
        )
    return 0


def cmd_stats(args) -> int:
    base = _normalize_proxy_url(args.url)
    try:
        data = _get_json(base + "/warmctx/stats")
    except (OSError, urllib.error.URLError, ValueError) as exc:
        print(f"warmctx: could not fetch stats from {base}: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(data, indent=2, sort_keys=True))
        return 0
    cache = data.get("cache") or {}
    hit_rate = data.get("hit_rate")
    print(f"WarmCtx stats — {data.get('upstream')} ({data.get('model')})")
    print(
        f"Requests: {data.get('requests', 0)} total | {data.get('completed', 0)} completed | "
        f"{data.get('aborted', 0)} aborted | {data.get('errors', 0)} errors | "
        f"{data.get('unverified', 0)} unverified"
    )
    print(
        f"Cache: {data.get('verified_hits', 0)} verified hits | {data.get('partial_hits', 0)} partial | "
        f"{data.get('misses', 0)} misses | {data.get('ineffective_restores', 0)} ineffective restores | "
        f"verified hit rate {('n/a' if hit_rate is None else f'{hit_rate * 100:.1f}%')}"
    )
    print(
        f"Tokens: {data.get('prompt_tokens', 0):,} prompt | {data.get('reused_tokens', 0):,} reused | "
        f"{data.get('computed_tokens', 0):,} computed"
    )
    print(
        f"Time: prefill {human_ms(data.get('prefill_ms'))} | restore {human_ms(data.get('restore_ms'))} "
        f"(avg {human_ms(data.get('average_restore_ms'))} over {data.get('restore_count', 0)} restores) | "
        f"save {human_ms(data.get('save_ms'))} over {data.get('save_count', 0)} saves"
    )
    if data.get("est_ms_saved") is not None:
        speedup = data.get("est_prompt_speedup")
        print(
            f"Estimated saved: {human_ms(data.get('est_ms_saved'))} of prompt wait "
            f"({speedup:.2f}x prompt speedup vs cold baseline)"
        )
    print(
        f"Disk: {cache.get('sessions', 0)} session snapshot(s), {human_bytes(cache.get('disk_bytes', 0))} "
        f"used of {'unlimited' if not cache.get('max_bytes') else human_bytes(cache.get('max_bytes', 0))}"
    )
    slots = data.get("slots") or []
    if slots:
        print("Slots:")
        for slot in slots:
            state = "busy" if slot.get("busy") else "idle"
            owner = slot.get("owner_session") or "-"
            print(
                f"  [{slot.get('id')}] {state:4s} owner={owner} "
                f"live_prompt_tokens={slot.get('live_prompt_tokens', 0)} n_ctx={slot.get('n_ctx')}"
            )
    return 0


def cmd_sessions(args) -> int:
    base = _normalize_proxy_url(args.url)
    try:
        data = _get_json(base + "/warmctx/sessions")
    except (OSError, urllib.error.URLError, ValueError) as exc:
        print(f"warmctx: could not fetch sessions from {base}: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(data, indent=2, sort_keys=True))
        return 0
    sessions = data.get("sessions") or []
    if not sessions:
        print("No parked or live sessions.")
        return 0
    now = time.time()
    print(
        f"{'KEY':12s} {'SESSION':26s} {'SLOT':>4s} {'Q':>1s} {'PROMPT':>9s} {'SNAP':>9s} "
        f"{'LAST USED':>10s} {'REST':>5s} {'INEFF':>5s}"
    )
    for item in sessions:
        key = str(item.get("key") or "")[:12]
        sid = str(item.get("session_id") or "-")
        if len(sid) > 26:
            sid = sid[:23] + "..."
        slot = item.get("live_slot")
        slot_s = "-" if slot is None else f"{slot}{'*' if item.get('live_busy') else ''}"
        ago = now - (item.get("last_used_at") or now)
        quarantined = "Q" if item.get("quarantined") else "-"
        print(
            f"{key:12s} {sid:26s} {slot_s:>4s} {quarantined:>1s} {item.get('prompt_tokens', 0):>9,d} "
            f"{human_bytes(item.get('snapshot_bytes', 0)):>9s} {f'{max(0, ago):.0f}s ago':>10s} "
            f"{item.get('restores', 0):>5d} {item.get('ineffective_restores', 0):>5d}"
        )
    print(f"\n{len(sessions)} session(s); * = processing on a slot; Q = quarantined")
    return 0


def cmd_version(_args) -> int:
    print(f"warmctx {__version__}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="warmctx",
        description="Multi-session context caching for llama-server.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the proxy and slot scheduler")
    serve.add_argument("--upstream", default=None,
                       help="existing llama-server root URL (attach mode; or WARMCTX_UPSTREAM)")
    serve.add_argument("--model", help="GGUF path; spawns and manages llama-server")
    serve.add_argument("--llama-server", default=os.environ.get("WARMCTX_LLAMA_SERVER", "llama-server"),
                       help="llama-server executable (managed mode, default: llama-server)")
    serve.add_argument("--ctx", type=int, default=None,
                       help="per-slot context window (managed mode, default: 32768)")
    serve.add_argument("--slots", type=int, default=None,
                       help="number of slots (managed default: 1; attach mode: optional check)")
    serve.add_argument("--upstream-port", type=int, default=8738,
                       help="internal llama-server port (managed mode, default: 8738)")
    serve.add_argument("--host", default="127.0.0.1", help="proxy bind address (default: loopback)")
    serve.add_argument("--port", type=int, default=8737, help="proxy port (default: 8737)")
    serve.add_argument("--cache-dir", default=os.environ.get("WARMCTX_CACHE_DIR", "~/.warmctx"),
                       help="metadata + log directory (default: ~/.warmctx)")
    serve.add_argument("--engine-cache-dir", default=None,
                       help="must equal llama-server --slot-save-path (default: <cache-dir>/engine)")
    serve.add_argument("--max-cache-gb", type=float, default=20.0,
                       help="snapshot disk cap in GB, 0 = unlimited (default: 20)")
    serve.add_argument("--max-session-gb", type=float, default=0.0,
                       help="per-session snapshot cap in GB, 0 = unlimited (default: 0)")
    serve.add_argument("--quarantine-after", type=int, default=2,
                       help="ineffective restores before quarantining a session, 0 = disabled (default: 2)")
    serve.add_argument("--ttl-hours", type=float, default=0.0,
                       help="snapshot TTL in hours, 0 = disabled (default: 0)")
    serve.add_argument("--min-match-tokens", type=int, default=64,
                       help="minimum token-prefix match before restoring (default: 64)")
    serve.add_argument("--queue-timeout", type=float, default=600.0,
                       help="seconds to wait for a free slot (default: 600)")
    serve.add_argument("--upstream-timeout", type=float, default=3600.0,
                       help="upstream request timeout seconds (default: 3600)")
    serve.add_argument("--upstream-api-key", default=None,
                       help="Bearer key for llama-server (or WARMCTX_UPSTREAM_API_KEY)")
    serve.add_argument("--no-reset-slots", action="store_true",
                       help="do not erase slots at startup (not recommended with shared servers)")
    serve.add_argument("--no-token-probe", action="store_true",
                       help="disable /apply-template + /tokenize prefix matching")
    serve.add_argument("--startup-timeout", type=float, default=300.0,
                       help="managed llama-server load timeout seconds (default: 300)")
    serve.add_argument("--log-level", default="info", help="debug|info|warning|error")
    serve.add_argument("extra", nargs=argparse.REMAINDER,
                       help="arguments after -- are passed to llama-server (managed mode)")

    doctor = sub.add_parser("doctor", help="check upstream and cache-dir compatibility")
    doctor.add_argument("--upstream", default=os.environ.get("WARMCTX_UPSTREAM", "http://127.0.0.1:8080"))
    doctor.add_argument("--slots", type=int, default=None, help="expected slot count")
    doctor.add_argument("--cache-dir", default=os.environ.get("WARMCTX_CACHE_DIR", "~/.warmctx"))
    doctor.add_argument("--engine-cache-dir", default=None)
    doctor.add_argument("--upstream-api-key", default=None)
    doctor.add_argument(
        "--no-probe-restore",
        action="store_true",
        help="skip the save/restore verification probe (probe is enabled by default)",
    )

    stats = sub.add_parser("stats", help="show live cache statistics")
    stats.add_argument("--url", default="http://127.0.0.1:8737")
    stats.add_argument("--json", action="store_true")

    sessions = sub.add_parser("sessions", help="list parked/live sessions")
    sessions.add_argument("--url", default="http://127.0.0.1:8737")
    sessions.add_argument("--json", action="store_true")

    fork = sub.add_parser("fork", help="fork a parked session's snapshot into a new session id")
    fork.add_argument("source", help="session key, unique key prefix, or session id")
    fork.add_argument("--to", default=None, help="new session id (default: <source>-fork-<timestamp>)")
    fork.add_argument("--url", default="http://127.0.0.1:8737")
    fork.add_argument("--json", action="store_true")

    sub.add_parser("version", help="print version")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            return cmd_serve(args)
        if args.command == "doctor":
            return cmd_doctor(args)
        if args.command == "stats":
            return cmd_stats(args)
        if args.command == "sessions":
            return cmd_sessions(args)
        if args.command == "fork":
            return cmd_fork(args)
        if args.command == "version":
            return cmd_version(args)
        parser.error(f"unknown command {args.command}")
        return 2
    except ConfigError as exc:
        print(f"warmctx: {exc}", file=sys.stderr)
        return 2
    except UpstreamError as exc:
        print(f"warmctx: upstream error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"warmctx: {exc}", file=sys.stderr)
        return 1
