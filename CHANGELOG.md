# Changelog

All notable changes to WarmCtx are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.0.0/); versions use
[Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-20

### Added

- Auto-quarantine after repeated ineffective restores (`--quarantine-after`, default 2; SQLite schema
  v2 with migration; quarantine persists across restarts; no restore retries or new snapshots for a
  quarantined session until purged).
- Snapshot TTL (`--ttl-hours`) with expiry at slot acquisition; expired live-slot snapshots are not
  resurrected on eviction.
- Per-session snapshot cap (`--max-session-gb`); oversize snapshots are rejected while the live slot
  keeps serving follow-ups.
- Snapshot forking: `POST /warmctx/sessions/<key>/fork` and `warmctx fork <source> --to <new-id>`;
  hard-link with copy fallback; independent lifecycle and deletion.
- `GET /warmctx/metrics` Prometheus endpoint with request/hit/token/timing/session/slot metrics.
- `docs/UPSTREAM-INTEGRATION.md` with Graphify-based mapping of llama.cpp (`6a72ead`) and vLLM
  (`v0.35.0`), including the recommendation to build a vLLM policy sidecar rather than a connector.
- Expanded tests for quarantine, TTL, per-session caps, fork API/chat, Prometheus metrics, store
  quarantine/fork/expiry, and v1→v2 migration (31 tests total).

### Changed

- `warmctx sessions` now shows a `Q` column for quarantined sessions and adds the new counters to
  stats/metrics.

## [0.1.1] - 2026-12-20

### Changed

- Published to PyPI via Trusted Publishing; README now shows the PyPI badge and
  `pipx install warmctx` / `uv tool install warmctx` instructions.

## [0.1.0] - 2026-12-20

Initial public release. Published to PyPI via Trusted Publishing (`pip install warmctx`).

### Added

- OpenAI-compatible HTTP proxy in front of stock `llama-server`, managed mode (`--model`) and attach
  mode (`--upstream` + `--engine-cache-dir`).
- Multi-slot session scheduler with live page affinity, disk parking, busy-slot queuing, and LRU
  slot eviction; same-session requests wait on their slot.
- Exact token-prefix matching via `/apply-template` + `/tokenize`, including tool schemas, and
  cross-session shared-prefix restore (longest token prefix wins).
- Verified hit accounting from llama-server `cache_n`/`prompt_n`/`prompt_ms`: verified hits, partial
  hits, misses, and ineffective restores are reported separately; cold opportunistic reuse is not
  counted as a hit.
- Durable SQLite metadata store with compact token prefixes, engine fingerprint invalidation,
  orphan reconciliation, and in-flight-aware snapshot deletion.
- LRU snapshot disk budget (`--max-cache-gb`, with live-slot dirty marking).
- Crash-safe client streaming relay (`read1`) with incremental SSE timing/usage parsing, TTFT
  tracking, abort handling, and client-disconnect slot erasure.
- Session headers (`X-WarmCtx-Session`, `X-Session-ID`, `X-Conversation-ID`) and automatic
  first-user-message session keys.
- Admin endpoints and CLI: `warmctx stats`, `warmctx sessions`, `warmctx doctor`, session purge.
- Managed-mode lifecycle: recommended llama-server flags, log capture, 1-token inference startup
  probe after `/health`, graceful SIGINT/SIGTERM child shutdown.
- Loopback-only default, foreign `Host` rejection, request body cap, chunked request support,
  pass-through for non-chat and multimodal requests.
- `scripts/bench_sessions.py` multi-session benchmark and raw results in `docs/results/`.
- 22 unit/integration tests using an in-process fake llama-server.

### Known limitations

- llama-server only; `/v1/chat/completions` only; multimodal bypasses caching.
- No auto-quarantine after repeated ineffective restores; no TTL or snapshot forking yet.
- 200K-token sessions not yet benchmarked; snapshots are local-disk only and not portable.
