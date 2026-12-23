# WarmCtx

**Multi-session context caching for local coding agents.**

[![CI](https://github.com/rjnevins/warmctx/actions/workflows/ci.yml/badge.svg)](https://github.com/rjnevins/warmctx/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/warmctx.svg)](https://pypi.org/project/warmctx/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> "Once multi-session context caching works properly, the same weights feel like a whole new model.
> I see an actual difference in my day to day when jumping between 200k context coding sessions
> and getting an instant reply instead of minutes of prompt reprefill."
>
> — the X post that started this project

WarmCtx is an OpenAI-compatible supervisor for stock
[`llama-server`](https://github.com/ggml-org/llama.cpp). It keeps **many long sessions one switch
apart**: active sessions stay on GPU/NPU slots, parked sessions live in disk snapshots, and a
returning session is restored by its exact token prefix. Every claimed win is checked against the
engine's own `cache_n` counter — a restore that silently re-prefills is reported as a miss, never as
a hit.

No engine fork. No client SDK. No Python dependencies. One command in front of the model you
already run.

---

## Why another KV cache project?

Local inference already has prefix caching *inside* a slot. The pain starts when you have **more
sessions than slots** — three coding agents, a long refactor, a second repo, a subagent — and
switching between them throws away or silently recomputes the context you just paid minutes to
prefill.

WarmCtx is built around four pieces that are usually missing from the single-slot story:

1. **A multi-slot scheduler.** Live sessions keep affinity to a slot. When a slot is needed, its
   session is already snapshotted on disk (WarmCtx saves after every completed turn), so parking is
   normally free. Busy slots are queued behind, never stolen; idle slots are evicted LRU.
2. **Exact token-prefix matching.** Each chat request is rendered with `/apply-template` and
   tokenized with `/tokenize` — including the `tools` array — so matching happens at the token
   level, not at message boundaries. A snapshot can be reused by a *different* session that shares
   a long system prompt or tool schema prefix.
3. **Verified hits.** After every response WarmCtx reads llama-server's `cache_n`, `prompt_n` and
   `prompt_ms`. A restore is counted as a hit only if the engine actually reused the prefix WarmCtx
   expected. If a restore "succeeds" but re-prefills everything (the classic sliding-window /
   hybrid-model trap), it is surfaced as an **ineffective restore**.
4. **No engine changes.** WarmCtx only uses llama-server's HTTP API: `/slots`,
   `/apply-template`, `/tokenize`, and `/v1/chat/completions`. It works in **managed mode** (WarmCtx
   spawns llama-server with known-good flags) or **attach mode** (point it at a server you already
   run).

### How it compares

| | Warm llama-server slot | Single-slot snapshot proxy | **WarmCtx** |
|---|---:|---:|---:|
| Reuses KV across turns | yes | yes | yes |
| Survives server restart | no | yes | yes |
| Multiple sessions / slots | limited | no | **yes, with live affinity + disk parking** |
| Object identity | message text | message-granular hashes | **exact token prefix (incl. tools)** |
| Cross-session shared prefix | partial | rarely | **yes: longest token prefix wins** |
| Detects a restore that did not actually skip prefill | no | usually no | **yes, from engine timings** |
| Tool-call conversations | yes | often misses | **yes (token-prefix keyed)** |

The closest prior work is [`hearth-llm`](https://github.com/caporalCoder/hearth-llm), a clean
single-slot persistent KV proxy. Its roadmap explicitly lists multi-slot scheduling, token-level
matching, and snapshot forking as future work; WarmCtx begins with those pieces. More prior art and
the exact differences are in [`docs/PRIOR-ART.md`](docs/PRIOR-ART.md).

---

## Benchmark (measured, not extrapolated)

![WarmCtx benchmark: 24.9x faster TTFT on warm session returns](docs/assets/benchmark.svg)

**Setup:** Apple M4, 16 GB unified memory, macOS 27.2.1, llama.cpp 1.2.0 build 13368
(`b13368-7b923e60a`), Qwen3-VL-4B-Instruct Q4_K_M (2.3 GB), one slot with a 12,288-token context,
three independent sessions of ~8,700 prompt tokens each, `max_tokens=8`, streaming.

Each "warm" turn switches back to a session that is parked on disk (one slot, three sessions), so
the proxy must restore the right KV snapshot before the request can run.

| Phase | Requests | Median prompt tokens | Median cached tokens | Median TTFT | Median wall |
|---|---:|---:|---:|---:|---:|
| Cold first turn of each session | 3 | 8,687 | 7* | 30,778 ms | 31,073 ms |
| Warm return to a parked session | 6 | 8,725 | **8,706 (99.8%)** | **1,238 ms** | **1,346 ms** |

- **23.1× faster wall time, 24.9× faster time-to-first-token** on warm returns.
- All six warm turns planned `restore`; all six were verified against the engine's `cache_n`
  counter, with 0 partial and 0 ineffective restores. The proxy's own stats reported 6 verified
  hits, 3 misses (the cold first turns), and 479 ms average restore time.
- `*` Cold turns occasionally pick up a few opportunistic shared tokens from the resident slot;
  WarmCtx does **not** count those as verified hits.
- Snapshots for this model are large: ~134 KB/token (3.5 GB for the three sessions, 3.6 GB reported
  by the store). WarmCtx's default 20 GB LRU disk budget is there for a reason; watch the size for
  large models/long contexts. Snapshot size scales with KV geometry, not with prefill compute.

Reproduce:

```bash
python3 -m warmctx serve \
  --model ~/models/Qwen3-VL-4B-Instruct-Q4_K_M.gguf \
  --ctx 12288 --slots 1 --port 8737

python3 scripts/bench_sessions.py \
  --url http://127.0.0.1:8737 --sessions 3 --chunks 180 --repeat 2
```

Full methodology, a second smaller data point, raw turn data, and the honest limits are in
[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

> **What about 200K contexts?** Not yet measured. At ~134 KB/token for this model with F16 KV, one
> 200K snapshot is ~27 GB, so three sessions would need ~80 GB of disk and restore would be
> I/O-bound rather than instant. We attempted a ~195K-token run on Mac48 with q4_0 KV, but it hit a
> Metal compute error under memory pressure while qwen4 was resident; the attempt and cleanup are
> recorded honestly in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md). Prefill compute grows much faster
> than snapshot read cost, so the gap should widen on a host with enough memory. Run
> `scripts/bench_sessions.py` on your hardware (it now supports per-session chunk counts) and post
> your numbers.

---

## Quickstart

Requires Python 3.10+ and a `llama-server` recent enough to expose `/props`, `/slots`,
`/apply-template`, `/tokenize`, and slot save/restore. Tested with llama.cpp build 13368.

### Install

```bash
pipx install warmctx        # or: uv tool install warmctx
```

From a checkout instead:

```bash
git clone https://github.com/rjnevins/warmctx.git
cd warmctx
python3 -m pip install -e .
```

### Managed mode (easiest)

```bash
warmctx serve \
  --model ~/models/Qwen3-VL-4B-Instruct-Q4_K_M.gguf \
  --ctx 8192 \
  --slots 1
```

WarmCtx spawns `llama-server` with:

```text
-m <model> -c <ctx*slots> -np <slots> -no-kvu
--slot-save-path <cache-dir>/engine --cache-ram 0 --no-webui
```

and adds `--slots`, plus a 1-token inference probe on startup so a broken Metal/CUDA context fails
loudly instead of producing hangs on the first request.

Point any OpenAI-compatible client at **`http://127.0.0.1:8737/v1`**.

### Attach mode (server you already run)

Start `llama-server` with separate per-slot KV buffers, the slots endpoint, and a snapshot
directory:

```bash
llama-server -m ~/models/model.gguf \
  -c 32768 -np 1 -no-kvu \
  --slots --slot-save-path ~/.warmctx/engine \
  --cache-ram 0
```

Then:

```bash
warmctx serve \
  --upstream http://127.0.0.1:8080 \
  --engine-cache-dir ~/.warmctx/engine
```

`--engine-cache-dir` **must be the same directory** as llama-server's `--slot-save-path`; older
llama.cpp builds do not expose that value over HTTP. If they differ, WarmCtx logs a loud save
failure and treats the snapshot as unavailable rather than silently indexing a phantom file.

Use `warmctx doctor --upstream http://127.0.0.1:8080 --engine-cache-dir ~/.warmctx/engine` to
check the server, slot count, context windows, directory writability, and restore behavior before
serving. By default `doctor` also runs a save/restore verification probe on an idle slot: it saves
a synthetic prompt, erases the slot, restores it, and checks `cache_n` on a follow-up. A low-yield
engine (hybrid/SWA models that silently re-prefill) is reported as an ineffective-restore warning.
The probe temporarily uses one idle slot and erases it afterward; pass `--no-probe-restore` to
skip it.

> **Why `--cache-ram 0`?** It disables llama-server's own cross-slot RAM prompt cache, which can
> silently restore state WarmCtx did not schedule and has had correctness bugs upstream. WarmCtx
> manages snapshots explicitly; you get deterministic ownership and honest accounting. You can
> attach with cache-ram enabled, but the hidden cache may alter `cache_n` and is outside WarmCtx's
> control.

---

## Telling WarmCtx which session is which

Send a session header with each chat request:

| Header | Notes |
|---|---|
| `X-WarmCtx-Session` | Preferred. Any stable per-conversation string (≤128 safe chars). |
| `X-Session-ID` | Common harness header; honored if present. |
| `X-Conversation-ID` | Also honored. |

```bash
curl http://127.0.0.1:8737/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-WarmCtx-Session: refactor-parser' \
  -d '{"model":"local","messages":[{"role":"user","content":"Continue."}],"stream":true}'
```

No header? WarmCtx derives a stable automatic key from the **first user message** (`auto-<hash>`),
which survives later system-prompt churn and grows as the conversation continues. If two
conversations start with identical first user messages, they share an automatic key; use an
explicit header for guaranteed separation.

Responses carry plan headers:

| Header | Meaning |
|---|---|
| `X-WarmCtx-Session` | Session id WarmCtx used. |
| `X-WarmCtx-Plan` | `cold`, `live` (already on a slot), `restore` (own parked snapshot), or `shared` (another session's snapshot matched deeper). |
| `X-WarmCtx-Expected-Tokens` | Prefix length WarmCtx expects the engine to reuse. |
| `X-WarmCtx-Slot` | Slot id used. |
| `X-WarmCtx-Restore-Ms` | Present when a restore was attempted. |
| `X-WarmCtx-Cache-Verified` | **Non-streaming only:** `true`/`false`/`unknown`, from actual engine timings. |
| `X-WarmCtx-Cache-Reused` | **Non-streaming only:** actual `cache_n` tokens reused. |
| `X-WarmCtx-Prompt-Tokens`, `X-WarmCtx-Prefill-Tokens` | **Non-streaming only:** prompt size and tokens actually prefilled. |

For streaming, the plan headers are sent before generation; actual reuse is in the final SSE
`timings` chunk, the proxy log line, and `/warmctx/stats`. WarmCtx deliberately does not delay
`[DONE]` while it writes the snapshot — saving happens after the response is delivered, and the slot
stays reserved until the save completes so a quick follow-up simply waits for it.

Verification rule: a planned hit is **verified** when
`actual_reused ≥ expected_tokens − max(8, ceil(0.02 × expected_tokens))`. A `restore`/`shared` plan
below that bar is counted as an *ineffective restore*, with `X-WarmCtx-Cache-Verified: false` on
non-streaming responses.

---

## How it works

```text
                 OpenAI-compatible client(s)
                             │  /v1/chat/completions (+ X-WarmCtx-Session)
                             ▼
┌────────────────────────────────────────────────────────────────────┐
│ WarmCtx (127.0.0.1:8737)                                           │
│                                                                    │
│  1. derive session key                                             │
│  2. /apply-template + /tokenize  ──► exact prompt token prefix      │
│  3. SlotScheduler.acquire                                          │
│       owner slot free?      → plan "live"                          │
│       own parked snapshot?  → plan "restore"                       │
│       longest other prefix? → plan "shared"                        │
│       otherwise             → plan "cold"                          │
│       (idle slots pooled; busy slots queued; LRU victims parked)   │
│  4. forward with id_slot + cache_prompt=true, stream response       │
│  5. read cache_n / prompt_n / prompt_ms, classify hit               │
│  6. POST /slots/{id}?action=save, write metadata to SQLite,         │
│     update LRU disk budget, release slot                           │
└────────────────────────────────────────────────────────────────────┘
                             │  llama-server HTTP API
                             ▼
               stock llama-server (1..N slots)
                 ├── slot 0  ← live/parked KV state
                 ├── slot 1
                 └── slot-save-path: wc-*.bin snapshots
```

- **Durability:** metadata and token prefixes live in SQLite (`<cache-dir>/warmctx.sqlite3`, WAL
  mode); KV files are written by llama-server into `--slot-save-path`. On startup WarmCtx
  reconciles orphans, drops rows whose files vanished, and purges everything if the engine
  fingerprint changed (build, model file, template, context/slot layout).
- **Disk budget:** LRU eviction under `--max-cache-gb` (default 20, `0` = unlimited). Snapshots for
  currently live slots are evicted last; if evicted, the slot is marked dirty so it is re-saved
  before reuse. In-flight restore files are reference-counted so superseded files are never deleted
  under a restore.
- **Quarantine:** after `--quarantine-after` ineffective restores (default 2), WarmCtx drops the
  session's snapshot and marks it quarantined. A quarantined session still works on its live slot,
  but WarmCtx stops attempting restores and stops persisting snapshots for it until it is purged
  (`DELETE /warmctx/sessions/<key>`); its rows survive restarts so the engine limitation is not
  rediscovered on every process start.
- **TTL and per-session caps:** `--ttl-hours` expires parked snapshots not used within the window;
  `--max-session-gb` refuses to persist a snapshot larger than the cap (the live slot still serves
  follow-ups). `--max-cache-gb` remains the global LRU budget.
- **Forking:** `POST /warmctx/sessions/<key>/fork` (or `warmctx fork <source> --to <new-id>`) creates
  an independent session from a parked snapshot. It hard-links the snapshot file when possible
  (falling back to a copy), so the fork and its source have separate lifecycle and deletion safety.
- **Prometheus metrics:** `GET /warmctx/metrics` exposes counters/gauges for requests, verified and
  partial hits, misses, ineffective restores, quarantines, forking, tokens, prefill/restore seconds,
  snapshots, evictions/expirations, sessions and slot occupancy.
- **Concurrency:** one request per slot at a time; different slots decode in parallel. Requests for
  the same session wait for that session's slot. If no slot is free within `--queue-timeout`
  (default 600 s), the proxy returns HTTP 503 instead of thrashing.
- **Pass-through:** everything except `/v1/chat/completions` is proxied unchanged. Multimodal
  requests (non-text content parts) bypass the scheduler in v0.1. Malformed chat bodies are passed
  through so the engine produces the error.
- **Safety:** loopback bind by default, foreign `Host` headers rejected (DNS-rebinding guard),
  request body size cap, no prompt text in logs. See [Security](#security).

Admin endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /warmctx/health` | Proxy liveness, upstream, model/build, slot count, engine fingerprint prefix. |
| `GET /warmctx/stats` | Verified hits/misses, tokens, timings, estimates, disk usage, slot ownership. |
| `GET /warmctx/sessions` | Parked/live sessions (keys, token counts, snapshot size, quarantine state, restore quality). |
| `POST /warmctx/sessions/<key>/fork` | Fork a parked snapshot into a new session id: `{"session_id":"new-id"}` (409 if target exists/live, 404 if source missing). |
| `GET /warmctx/metrics` | Prometheus text exposition of WarmCtx counters and gauges. |
| `DELETE /warmctx/sessions/<key>` | Purge one session's snapshot/quarantine and erase its live slot (409 if busy). |
| `DELETE /warmctx/sessions` | Purge all snapshots and erase all slots (409 if any slot is busy). |

CLI helpers:

```bash
warmctx stats --url http://127.0.0.1:8737
warmctx sessions --url http://127.0.0.1:8737
warmctx fork <session-key-or-id> --to my-new-session --url http://127.0.0.1:8737
warmctx doctor --upstream http://127.0.0.1:8080 --engine-cache-dir ~/.warmctx/engine
warmctx doctor --upstream http://127.0.0.1:8080 --engine-cache-dir ~/.warmctx/engine --no-probe-restore
```

`warmctx serve --help` lists all flags. The most useful tuning knobs: `--max-cache-gb`,
`--max-session-gb`, `--ttl-hours`, `--quarantine-after`, `--min-match-tokens` (default 64; don't
restore for a negligible prefix), `--queue-timeout`, `--upstream-timeout`, `--no-token-probe`, and
`--no-reset-slots`.

---

## Security

- **Snapshots are sensitive.** A KV snapshot is effectively the cached conversation/document
  state. WarmCtx keeps snapshot files and its SQLite metadata under your cache directory and
  snapshot directory in plaintext. Use full-disk encryption, restrict permissions, and purge
  sessions when done (`DELETE /warmctx/sessions/...`). Deleting a chat in your client does not
  delete a WarmCtx snapshot.
- **Localhost by default, no authentication.** Do not bind `--host 0.0.0.0` on an untrusted
  network. Foreign `Host` headers are rejected when bound to loopback to reduce DNS-rebinding risk.
- **Upstream API keys** can be supplied with `--upstream-api-key` or
  `WARMCTX_UPSTREAM_API_KEY` (not logged), or passed per request in attach mode.
- WarmCtx talks only to the `llama-server` URL you configure (loopback in managed mode). It does
  not contact any other service.

See [`SECURITY.md`](SECURITY.md) for reporting vulnerabilities.

---

## Limitations & non-goals (v0.2.1)

- `llama-server` only. No vLLM/SGLang/TGI adapter yet (the scheduler is written around llama.cpp's
  slot save/restore semantics). The vLLM analysis and recommended sidecar-not-connector direction
  are in [`docs/UPSTREAM-INTEGRATION.md`](docs/UPSTREAM-INTEGRATION.md).
- `/v1/chat/completions` only (streaming and non-streaming). `/v1/responses`, embeddings, and
  reranking pass through uncached. Multimodal content parts bypass the scheduler.
- Restores are **verified**, not **prevented**: if the engine silently ignores a restored state, the
  first request still pays prefill; WarmCtx flags it and stops reporting a hit. After
  `--quarantine-after` ineffective restores it quarantines the session and drops its snapshot.
  Unquarantine by purging the session (or change the engine configuration, which invalidates the
  fingerprint); there is no per-session "retry quarantine" endpoint yet.
- Snapshot size is the model's KV footprint (plus llama.cpp state). For big models and 200K
  contexts this is tens of GB per session; a faster NVMe or compressed KV types (`-ctk/-ctv q8_0`)
  may matter more than anything WarmCtx does.
- Snapshot files are not portable across machines/engine builds in v0.2.1 (engine fingerprint
  invalidation is local; cross-machine sharing is roadmap).
- No authentication/authorization and no multi-tenant isolation: it is a single-user local tool.
- Saving happens after response delivery; if a client sends the next request on the same slot
  before the previous save finishes, that request waits for the save.
- 200K-token sessions are not yet benchmarked. Our ~195K attempt on a 48 GB Mac48 failed under
  memory pressure while qwen4 was resident; see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md). The
  benchmark harness is included so you can run it on a larger host or a dedicated window.

---

## Prior art & credits

WarmCtx stands on a lot of good work:

- [`llama.cpp`](https://github.com/ggml-org/llama.cpp): slots, prompt cache, `/slots` save/restore,
  `/apply-template`, `/tokenize`, shared-prefix slot work and context checkpoints.
- [`hearth-llm`](https://github.com/caporalCoder/hearth-llm): the clearest single-slot persistent
  KV proxy; demonstrated the disk-snapshot speedup and the privacy/security framing.
- [`stillwarm`](https://github.com/vimalnakrani08/stillwarm): save/restore compatibility contract
  and silent-restore guards.
- [`narcolepsy`](https://github.com/Koreprobro/narcolepsy) and
  [`pi-llamacpp-slots`](https://github.com/tiberiuichim/pi-llamacpp-slots): harness-integrated
  parking and conversation affinity.
- [`cache-aware-vllm-proxy`](https://github.com/mgabor3141/cache-aware-vllm-proxy) and the
  CacheWise paper: scheduling/admission as a way to preserve prefix cache for coding agents.
- `mullama`, `KVMem`, `Sapwood`, and others exploring session KV state inside custom engines.

Details and the design-space comparison: [`docs/PRIOR-ART.md`](docs/PRIOR-ART.md). The December
2026 Graphify-based upstream map (llama.cpp `6a72ead`, vLLM `v0.35.0`) and build recommendations are
in [`docs/UPSTREAM-INTEGRATION.md`](docs/UPSTREAM-INTEGRATION.md).

---

## Roadmap

- [x] PyPI release via Trusted Publishing (`pipx install warmctx`, v0.1.0) — signed release
      artifacts/attestations still to add.
- [x] Auto-quarantine sessions after repeated ineffective restores (v0.2) and surface low-yield
      engines proactively in `doctor` (v0.2.1 restore probe).
- [x] Snapshot forking API + CLI (`warmctx fork <source> --to <new-id>`) — full parked snapshot;
      forking at an arbitrary token boundary is still future work.
- [x] TTL alongside LRU (`--ttl-hours`); per-session size caps (`--max-session-gb`).
- [x] Prometheus metrics endpoint (`GET /warmctx/metrics`).
- [x] 200K-class benchmark on Strix Halo (Halo1): ~198K-token session, 256.6× wall / 279.6× TTFT
      speedup, verified restore, 15.56 GB snapshot — see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).
- [ ] vLLM policy sidecar (KV events + session admission + verified reuse), not a connector — see
      [`docs/UPSTREAM-INTEGRATION.md`](docs/UPSTREAM-INTEGRATION.md). Prototype tracker/verifier
      validated live on Halo1 with ROCm vLLM 0.35.0 and Qwen3-0.6B (10 unit tests pass); still
      research-only, not part of the published WarmCtx package.
- [x] Propose llama.cpp `/props` capability discovery upstream (slot-save path/cache configuration):
      submitted as [`ggml-org/llama.cpp#35570`](https://github.com/ggml-org/llama.cpp/pull/35570).
- [ ] Benchmark WarmCtx snapshots against upstream llama.cpp `--cache-disk`.
- [ ] Cross-machine snapshot sharing with a strict engine fingerprint + model hash handshake.
- [ ] 200K-context benchmarks on unified-memory hosts.
- [ ] Optional HTTP API key and Unix-socket mode.

Have a use case or a benchmark report? Open an issue — especially heterogeneous hardware, hybrid /
sliding-window models, and large-context runs. See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

MIT. See [`LICENSE`](LICENSE).
