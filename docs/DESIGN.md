# WarmCtx design

This document describes how WarmCtx v0.1 works and why the pieces are arranged this way.
For terminology, a **session** is a conversation identified by a client header or an automatic
first-user-message key. A **slot** is a llama-server inference slot with its own KV/recurrent state
and context window. A **snapshot** is a slot state saved by llama-server to its
`--slot-save-path` directory.

## Goals

1. Make switching between many long local coding sessions fast without changing the engine or the
   client.
2. Use all available llama-server slots, but never let a new request silently steal a busy slot or
   discard a live session's state.
3. Make cache claims falsifiable: a "hit" means the engine actually skipped prefill, as reported by
   the engine itself.
4. Fail open on cache problems (cold prefill is always correct) and fail loudly on configuration
   mistakes (wrong snapshot directory, mismatched engine, broken compute backend).

## Non-goals for v0.1

- Multi-tenant isolation or remote/multi-user serving.
- Replacing llama.cpp's KV cache implementation or supporting hybrid-model state layouts ourselves.
- Being a general inference gateway (routing across models, embeddings, reranking).
- Exactly reproducing cold logits: like llama.cpp prompt caching itself, reused KV state can differ
  numerically from a cold prefill. WarmCtx verifies *how many tokens were reused*, not semantic
  answer equality.

## Components

| Module | Responsibility |
|---|---|
| `warmctx/upstream.py` | Minimal `http.client` wrapper for llama-server: `/props`, `/slots`, `/apply-template`, `/tokenize`, slot save/restore/erase, streaming chat. |
| `warmctx/prompt.py` | Session id derivation, exact token-prefix LCP, prompt-probe field selection, multimodal detection, compact token packing. |
| `warmctx/store.py` | SQLite metadata + disk file ownership: snapshots, token prefixes, LRU candidates, engine fingerprint, orphan reconciliation. |
| `warmctx/scheduler.py` | Slot ownership state machine, lease acquisition, restore/park decisions, verification classification, snapshot persistence, purge. |
| `warmctx/metrics.py` | Process-wide counters and estimated savings derived from observed cold prefill rates. |
| `warmctx/server.py` | Threaded HTTP proxy, chat handling, SSE/timing parsing, pass-through, admin endpoints, loopback Host guard. |
| `warmctx/cli.py` | `serve`, `doctor`, `stats`, `sessions`, `fork`; managed llama-server lifecycle and startup inference probe. |
| `warmctx/config.py` | Configuration dataclass and engine fingerprint. |

There are no third-party runtime dependencies. Tests use only the standard library.

### Doctor restore probe

`warmctx doctor` performs a save/restore verification probe by default when an idle slot is
available. It renders a synthetic prompt with `/apply-template` + `/tokenize`, runs one completion
on that slot, saves the slot state, erases the slot, restores the saved snapshot, and runs a
follow-up completion. It then compares the engine-reported `cache_n` against the expected prefix
using the same tolerance as the scheduler (`max(8, ceil(0.02 * expected))`). A restore that
returns success but re-prefills is reported as an ineffective-restore warning, which is the
proactive low-yield-engine check for hybrid/SWA models. The probe cleans up its temporary
`wc-doctor-*.bin` snapshot and erases the slot afterward. Pass `--no-probe-restore` to skip it.

## Request lifecycle

### 1. Session and token probe

For every text-only `/v1/chat/completions` request:

1. Derive a session id:
   - Priority headers: `X-WarmCtx-Session`, `X-Session-ID`, `X-Conversation-ID`.
   - Explicit ids are restricted to a safe ASCII pattern; anything else is hashed to `sid-<hash>`.
   - With no header, hash the first user message content to `auto-<hash>`. The first user message
     normally stays stable across turns, while system prompts often change (environment, MCP
     instructions, dates).
2. Render the prompt with `POST /apply-template` using the prompt-affecting subset of the request
   (`messages`, `tools`, `tool_choice`, `parallel_tool_calls`, `chat_template_kwargs`,
   `reasoning_effort`, `continue_final_message`, `add_generation_prompt=true`).
3. Tokenize the rendered prompt with `POST /tokenize`.

This produces the same leading token ids llama-server uses for chat completion (verified by length
parity against `usage.prompt_tokens` and by real `cache_n` values in tests). Render + tokenize took
26 ms for 124K tokens on the M4 test host. If probing fails, WarmCtx continues with an empty token
sequence: the request is still served, but cross-session restore is skipped for that request.

Multimodal requests (content parts other than text) bypass the scheduler in v0.1 and are proxied
unchanged.

### 2. Slot acquisition

`SlotScheduler.acquire` uses one condition variable plus explicit slot states. A lease marks a slot
busy for its entire lifetime: preparation, inference, post-response snapshot save, or abort. Other
slots can be scheduled and decode concurrently.

Decisions inside the lock:

1. **Owner live slot.** If the session key maps to a slot and the slot is idle, take it with plan
   `live` and expected reuse `LCP(request tokens, slot.owner_tokens)`.
2. **Else choose an idle slot.** Unowned slots first, then the least-recently-used idle slot. If no
   slot is idle, wait on the condition until one is released or `queue_timeout` expires (HTTP 503).
3. **Choose a snapshot.** Scan the parked-snapshot index and pick the longest token-prefix match
   against the request, requiring at least `--min-match-tokens` shared tokens. Ties prefer the
   request's own session, then most recently used.
   - Own snapshot → plan `restore`.
   - Another session's snapshot → plan `shared`.
   - No qualifying match → plan `cold` with expected 0.
4. **Reserve the slot** for the new session before releasing the lock, mark it busy, and add the
   previous owner to a `_transitioning` set so requests for that previous owner wait while its state
   is finalized.
5. **Reference-count the snapshot file** in `_in_flight` so it cannot be deleted while restore is
   reading it.

Outside the lock:

- If the victim slot's previous owner had unsaved live state (`dirty`), save it first. In normal
  operation every completed turn was already saved, so this is rare.
- Restore the chosen snapshot into the reserved slot using `POST /slots/{id}?action=restore`.
  On HTTP 400/404 the snapshot is considered incompatible or missing and is dropped with its file;
  on any error the plan falls back to `cold`. Requests are never rejected because a cache restore
  failed.
- In `finally`, decrement in-flight references, flush deferred deletions, clear transitioning, touch
  the donor snapshot's LRU time, and notify waiters.

### 3. Forwarding

The request body is copied and `id_slot` and `cache_prompt=true` are forced. Everything else
(messages, tools, sampling parameters, stream options) is unchanged. `id_slot` pinning is essential:
it prevents llama-server's automatic slot selection from placing a request on a slot WarmCtx does not
own.

Responses are relayed while parsing timings:

- Non-streaming: read full JSON, extract `timings.cache_n`, `timings.prompt_n`,
  `usage.prompt_tokens`, `timings.prompt_ms`, and predicted tokens. Actual reuse/verified headers are
  added before sending.
- Streaming: relay using `HTTPResponse.read1` (never `read(n)`), which returns as soon as bytes are
  available. `read(8192)` would buffer small SSE streams until 8 KiB or EOF and destroy token-level
  streaming latency. The SSE parser updates timings/usage from complete `data:` lines and tracks the
  first content/reasoning/tool-call delta for TTFT.
- SSE error chunks or upstream failures abort the lease, erase the slot, and skip saving.
- Client disconnects abort the lease and erase the slot; partial state is never indexed under a
  full-conversation snapshot.

### 4. Finish, verify, save

After the response is delivered (or after the upstream stream ends), `finish`:

1. Classifies the request using engine-reported `cache_n` and expected prefix:
   - If `cache_n` is missing: `verified = None`.
   - Expected 0: never a verified hit.
   - Otherwise verified when
     `cache_n >= expected - max(8, ceil(0.02 * expected))` (expected capped by actual prompt tokens).
   - A `restore`/`shared` plan below that bar sets `ineffective=True`.
2. Saves the slot with `POST /slots/{id}?action=save` to a unique filename
   `wc-<store-id>-<key12>-<ms>-<rand>.bin`, checks that the file actually exists in
   `--engine-cache-dir`, and upserts the snapshot metadata + token prefix in SQLite. The save happens
   while the slot remains busy; the client has already received the complete response.
3. Supersedes the session's previous snapshot (deferred deletion if another restore still has it in
   flight).
4. Applies the LRU disk budget. Non-live snapshots are evicted before live ones. If a live session's
   snapshot is evicted, its slot is marked `dirty`, meaning it will be saved before the slot is
   reassigned. The just-saved session is protected, so disk use can exceed the cap by at most one
   snapshot.
5. Updates slot ownership, `owner_tokens = request prompt tokens`, clears `busy`, and wakes waiters.
   The slot now holds prompt + generated reply, which is a superset of the stored prompt prefix; the
   next turn's expected reuse is therefore a lower bound, and actual engine reuse is often slightly
   higher.

If saving fails (wrong engine cache directory, engine error, disk full), the slot still keeps the
live state and is marked `dirty`; the response is unaffected.

### 5. Abort

`abort` is used for upstream HTTP errors, SSE error chunks, client disconnects, and internal
preparation errors. It calls `POST /slots/{id}?action=erase`, clears ownership, marks the slot idle,
and records the request as aborted/error. If erase fails, ownership is still cleared so the scheduler
cannot deadlock; the next request treats the slot as unowned/cold and the engine's own prefix
comparison remains the correctness backstop.

## Verification semantics

`cache_n` is llama-server's count of prompt tokens reused from cache. `expected` is WarmCtx's token
LCP against the snapshot it restored (or the live slot it reused). The tolerance of 8 tokens or 2%
handles template/endpoint edge tokens without masking real failures: on real llama.cpp runs, actual
reuse was typically equal to or slightly greater than expected (e.g. expected 5,989 → reused 5,996).

Classifications in `/warmctx/stats`:

- `verified_hits`: expected > 0 and actual meets the bar.
- `partial_hits`: expected > 0 but actual below the bar; includes `ineffective_restores` for
  `restore`/`shared` plans.
- `misses`: expected 0 (cold or live with no shared prefix). Actual opportunistic reuse still adds
  to `reused_tokens` and `opportunistic_tokens`, but is not called a hit.
- `unverified`: timings/usage absent, so no claim is made.

Estimated prompt-time savings use the observed cold prefill rate (`baseline_ms / baseline_tokens`
from requests with actual reuse 0) times verified reused tokens. It is deliberately labeled an
estimate; `prefill_ms`, `restore_ms`, and wall timings are measured.

## Storage layout

```text
<cache-dir>/
  warmctx.sqlite3        sessions, token blobs, engine fingerprint, schema version
  llama-server.log       managed mode only
  engine/                default engine cache dir (managed mode --slot-save-path)
    wc-<storeid>-<key12>-<ms>-<rand>.bin
```

Only files matching the store's private prefix (`wc-<sha256(cache_dir)[:8]>-*.bin`) are ever
deleted. Unrelated files in a shared engine directory are left alone.

`engine_fingerprint` hashes: llama-server build info, model path/type, BOS/EOS tokens, chat template
hash, per-slot `(id, n_ctx)` layout, and (when the model file is visible locally) size and mtime. A
change purges WarmCtx's own rows/files on startup.

SQLite uses WAL, `synchronous=NORMAL`, `busy_timeout=5000`. Token prefixes are little-endian uint32
arrays compressed with zlib level 3, which keeps 200K-token metadata on the order of a few hundred
KB.

## Concurrency and lock ordering

- `SlotScheduler.cv` protects slot ownership, in-flight references, transition markers, and pending
  deletes. Network calls for save/restore/erase never run while holding it.
- `SessionStore.lock` is an `RLock` around SQLite and the in-memory snapshot index. Store calls may
  happen while holding `cv`; the store never calls back into the scheduler, so there is no inversion.
- A slot stays `busy` from reservation until `finish` or `abort` completes, so a second request can
  never mutate a slot being saved or restored.
- Waiters are woken with `notify_all` and re-evaluate; there is no FIFO fairness guarantee. The
  `slot_waits` counter helps observe contention.

## Managed mode

`warmctx serve --model <gguf>` spawns llama-server with per-slot KV buffers:

```text
-m model --host 127.0.0.1 --port <upstream-port>
--ctx-size <ctx * slots> --parallel <slots> --no-kv-unified
--slot-save-path <engine-dir> --cache-ram 0 --no-webui
```

After `/health` is green, WarmCtx sends a 1-token `/v1/completions` probe and erases slot 0. This
catches a backend that reports healthy but cannot execute a graph (observed on macOS Metal when
VRAM/unified memory is exhausted by other model servers). SIGINT/SIGTERM stop the proxy, close the
store, and terminate the child.

## v0.2 additions

### Quarantine after ineffective restores

`finish` records each ineffective restore against the snapshot owner (`sessions.ineffective`). Once
the count reaches `--quarantine-after` (default 2; 0 disables), the owner is quarantined under the
scheduler lock:

- its snapshot metadata is removed and the snapshot file is deleted (deferred if in flight);
- `sessions.quarantined=1` is persisted with no snapshot file, so the state survives restarts;
- the session remains usable on a live slot, but if the quarantined key itself was the restore
  owner, `finish` skips saving a new snapshot and clears `dirty` so eviction does not re-park it;
- `best_snapshot` never selects quarantined rows, and `_persist_slot` refuses to save them.

Quarantined rows keep their keys/tokens/counters so `warmctx sessions` and `/warmctx/stats` can
explain what happened. Purging the session removes the quarantine row; a new request with the same
session id then starts a fresh record and may try caching again.

### TTL and per-session caps

- `_evict_expired_locked` runs at the start of every `acquire` (under the scheduler lock). It calls
  `SessionStore.expire_older_than(now - ttl_seconds)` and deletes returned files with
  `_safe_delete_locked`. If an expired snapshot belonged to a live slot, the slot is marked
  `dirty=False` — TTL expiry must prevent `_park_live` from resurrecting the expired state when the
  slot is reassigned. A later request on the live slot may create a fresh snapshot.
- `--max-session-gb` is enforced after llama-server writes a snapshot: if the file exceeds the cap,
  WarmCtx unlinks it, records a failed save, and lets the live slot keep serving. With the default
  `0` there is no per-session cap. Oversize snapshots are retried after later turns (there is no
  sticky oversize flag).

### Forking

`SlotScheduler.fork_session(source_key, new_session_id)` validates/normalizes the id, computes a
new session key, and calls `SessionStore.fork_snapshot`. The store creates a hard link to the
source snapshot under the new session's own `wc-*` filename (falling back to a byte copy when
`os.link` is unsupported), copies the token-prefix metadata and counters, and inserts a separate
row. Each row owns its own filename, so dropping or replacing one session never removes the other's
data even when both names reference the same inode. Forks target a parked snapshot; a live-only
session with no snapshot must finish a turn first. `POST /warmctx/sessions/<key>/fork` exposes it
and `warmctx fork` resolves source key/prefix/session id client-side.

### Prometheus metrics

`GET /warmctx/metrics` renders Prometheus text from the same `Stats.report()`, session list and
slot report used by `/warmctx/stats`. It is read-only and loopback-guarded like the other admin
endpoints. Counter names end in `_total`; milliseconds are converted to seconds. The endpoint
returns zeros before any requests, so a scrape is safe at startup.

### SQLite schema v2

Schema version 2 adds `sessions.quarantined INTEGER NOT NULL DEFAULT 0`. Opening a version-1
database runs `ALTER TABLE` and sets `PRAGMA user_version=2`; no data is rewritten. Quarantined rows
without snapshot files are kept by `_load_index_locked` (v1 deleted any file-less row), and any
stray file is removed by orphan reconciliation.

## Known design gaps

- A live session always uses its own slot even if another parked snapshot has a longer prefix match
  (e.g. after an aggressive in-place edit or branch). Because the live state is already saved, a
  future version could restore the deeper snapshot into the owner's slot.
- A slot holding a clean, current session is not synchronously re-saved on eviction; it relies on
  the post-response save. If that save failed, the slot is `dirty` and is saved on eviction.
- Snapshot token prefixes store the request prompt tokens, not generated tokens. This undercounts
  the reusable prefix slightly (never overcounts), which is the safe direction for verification.
- Probe rendering approximates the engine's chat template application for unusual fields not in the
  probe subset; verification catches a mismatch (it shows up as a partial/ineffective hit) rather
  than hiding it.
- `--min-match-tokens` is a fixed threshold; restore cost vs prefill savings is not modeled. A tiny
  match against a huge snapshot can cost more to restore than to recompute. Tune it for your model.
