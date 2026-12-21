# Prior art and where WarmCtx fits

The multi-session KV cache problem is being attacked from several directions at once. This file
records what we looked at when scoping WarmCtx (December 2026), what each project does well, and
what WarmCtx is deliberately adding. If a project below already solves your exact case, use it!
The goal is not to claim the idea is new; it is to make a useful, honest layer in a fast-moving
space.

## Upstream: llama.cpp itself

As of build 13368 (`b13368-7b923e60a`), stock `llama-server` already provides:

- Per-slot prompt caching (`--cache-prompt`, default on).
- `/slots` plus `POST /slots/{id}?action=save|restore|erase` with `--slot-save-path`.
- `--cache-ram` / `--cache-disk` (experimental disk prompt cache) and context checkpoints for hybrid
  and sliding-window models (builds ≥ b11500 persist the checkpoint chain in slot files).
- Recent shared-prefix slot work (e.g. PR #32358, merged 2026-12-17) and multi-slot
  experimentation.

WarmCtx uses these primitives rather than replacing them. Upstream's features are the *engine*
layer: how a slot computes, stores and compares KV state. WarmCtx is the *policy* layer above it:
which session should own which slot, what to park, what to restore, whether a restore actually
worked, and how to explain it to the operator.

Two upstream realities shaped the design:

1. **Silent restore failure is real.** `--cache-ram`/`--cache-idle-slots` had a reported bug
   ([#27148](https://github.com/ggml-org/llama.cpp/issues/27148)) where restored content from an
   unrelated conversation could be used and generation continued from it, with no client-visible
   signal. Managed mode disables `--cache-ram` and WarmCtx checks actual reuse from timings rather
   than trusting a successful restore response. Some model families (sliding-window / hybrid
   without usable checkpoints) can accept a restore yet still re-prefill; WarmCtx reports those as
   *ineffective*, not hits.
2. **The API is low-level and unopinionated.** `/slots` save/replace operates on raw files and slot
   numbers with no session identity, ownership, scheduling, LRU accounting, verification, or
   restart reconciliation. That is intentional upstream — and exactly the gap a supervisor fills.

## Transparent proxies and libraries for llama-server

### hearth-llm (MIT)

<https://github.com/caporalCoder/hearth-llm> — a zero-dependency Python CLI/proxy that snapshots KV
state to disk and restores the longest matching message-prefix chain. It is the closest prior
project to WarmCtx, with an excellent write-up, a Zenodo technical report, and Apple Silicon
measurements (99 s cold → 1.8 s warm at 30K tokens on an M3 Max). It also states the privacy issue
clearly: snapshots are equivalent to plaintext transcripts.

At v0.1.1 its README lists the following as future work: **multi-slot scheduling (parallel
conversations, slot affinity)**, **token-level (not message-level) prefix matching via
`/tokenize`**, snapshot forking, and TTL eviction. It currently requires `--parallel 1` and
serializes requests.

WarmCtx starts with multi-slot scheduling, token-level matching including tool schemas,
cross-session shared-prefix restore, and restore verification. It does not yet have forking or TTL,
and hearth-llm has capabilities WarmCtx does not (e.g. a one-shot `warm <file>` pre-bake command,
Ollama blob support, and a published paper). We learned a lot from its code and docs; credit is due.

### stillwarm (MIT)

<https://github.com/vimalnakrani08/stillwarm> — a Python library + CLI for save/restore with a
carefully measured compatibility contract (model, KV types, flash attention, SWA flags, etc.), a
metadata sidecar so incompatible files are refused with a reason, a "silently-ineffective guard",
and `verify` mode. It is a library/CLI for one session at a time, not a multi-session transparent
proxy.

WarmCtx's engine fingerprint (build, model path/type/size/mtime, template, slot layout, BOS/EOS) and
effective-restore classification are inspired by the same problem. We do not try to replicate
stillwarm's 480-row compatibility matrix yet; that is a useful direction for a shared contract.

### oc-prefix-cache and OpenCode slot plugins

- `oc-prefix-cache` keeps OpenCode's stable harness prefix (tool schemas + system head) resident in
  one llama-server slot and can persist it to disk; it specifically deals with OpenCode's volatile
  system-prompt sections. It targets a shared harness prefix, not arbitrary long sessions.
- [`krumpstead/opencode-llama-server-slot-save`](https://github.com/krumpstead/opencode-llama-server-slot-save)
  saves/restores slot 0 around subagent dispatches and on exit, single-slot and OpenCode-specific,
  with known upstream restore limitations documented.
- [`narcolepsy`](https://github.com/Koreprobro/narcolepsy) (MIT) is an OpenCode v2 plugin that parks
  a session's KV to disk before handing a slot over and restores it on return, plus "GPU waves" for
  handing the whole GPU pool to jobs. It requires `--parallel 1`, is tied to OpenCode, and uses
  OpenCode hooks to know the slot and provider.
- [`pi-llamacpp-slots`](https://github.com/tiberiuichim/pi-llamacpp-slots) does the same kind of
  save/restore as a `pi` extension.

WarmCtx works with any OpenAI-compatible client and any slot count, without harness hooks. On the
other hand, harness plugins have information a proxy does not (e.g. exact agent boundaries,
compaction events, job scheduling intent). They are complementary: a proxy can be the shared
substrate, a plugin can provide richer policy hints. WarmCtx's future "hints" header/API could
accept those signals.

### goldseam

<https://github.com/dollthing/goldseam> — a Rust reverse proxy that owns llama.cpp processes and
moves conversations' KV/recurrent state across model-layout swaps (e.g. offloading a model to make
room for another configuration). That is a different axis (model swapping across GPU layouts) from
switching multiple sessions on one loaded model. The process-owning supervisor pattern is similar.

## Cache-aware schedulers and research systems

- [`cache-aware-vllm-proxy`](https://github.com/mgabor3141/cache-aware-vllm-proxy) (Apache-2.0): an
  OpenAI-compatible reverse proxy that admits/queues requests so vLLM doesn't evict prefixes that
  agents are about to reuse. It mirrors vLLM's prefix cache from KV events and reports 91% cached
  prompt tokens with 10 coding agents on 4× RTX 3090s, vs 13–16% with plain slot limits. This is
  the strongest demonstration that *scheduling* matters as much as caching. It targets vLLM,
  requires one resident context per agent in the KV pool, and does not persist/reload snapshots.
- **CacheWise** (arXiv 2606.16824, June 2026): studies real coding-agent traces, combines
  prefix-aware scheduling with tool-metadata-guided eviction, implemented in vLLM. Reports 2–2.6×
  fewer KV evictions and up to 3.5× faster session completion.
- [vLLM RFC #37168](https://github.com/vllm-project/vllm/issues/37168) and
  [SGLang RFC #45189](https://github.com/sgl-project/sglang/issues/45189) propose session-aware KV
  cache orchestration in the engines themselves.

WarmCtx's scheduler shares the admission-control insight (don't admit a request that forces a
valuable slot to be thrown away if waiting is cheaper), but for llama-server the binding constraint
on consumer hardware is often total KV memory, so parked sessions live on disk rather than in a
large GPU RAM pool. WarmCtx currently uses simple LRU + busy-slot protection rather than
session-aware admission control; that is a clear next step informed by these projects.

## Custom engines and forks

These projects solve parts of the problem *inside* an engine; WarmCtx deliberately stays outside.

- **mullama 0.4.0** (Rust): named sessions, pinned pool slots, cross-turn KV reuse, durable
  content-addressed KV store, multi-session scheduling with durable-safe LRU eviction, background
  hydration.
- **KVMem** (`srjFreedom/kvmem-vllm-2080ti`): vLLM fork with a bounded GPU window, full history in
  host RAM, per-session checkpoints, NVMe spill; 200K-token cold prefill measured at ~196 s and
  repeat from archive in ~1.36 s on 2× RTX 2080 Ti 22 GB. (A custom fork, not stock llama-server.)
- **Sapwood**: network/disk KV cache for vLLM built on the KV-connector API, plus a compaction
  proxy for conversations beyond `max_model_len`.
- **hipfire** 0.4.1: engine-owned session cache for hybrid models; chunk-boundary snapshots with
  copy+delta, budgeted LRU over leaves, live continuation, 68–78% prompt tokens served from cache
  on a Radeon AI PRO R9700 with Flash-Next. Its docs are an excellent explanation of why hybrid
  recurrent state makes prefix sharing harder than linear KV caches.
- **TandemEngine** and **thaw**: stateful inference engines / fork primitives for vLLM. Thaw
  snapshots weights + KV blocks + scheduler prefix-hash table, aiming at `git branch` for
  inference.
- **llamay** and similar runtimes: context snapshots and restore with strict weight-hash refusal.

WarmCtx chose the stock-server + HTTP proxy tradeoff so users don't need to rebuild or replace
llama.cpp and so any client gets the behavior. The cost is less control than an engine fork: WarmCtx
cannot share KV blocks zero-copy across sessions or implement custom eviction inside the engine, and
restores copy state from disk rather than pinning shared blocks in GPU memory. For large-context
single-user hardware, disk snapshots are a good fit; for high-throughput multi-GPU serving, engine-
native caches and schedulers will win.

## December 2026 upstream update (Graphify pass)

The initial scoping above was followed by an AST-only Graphify pass over pinned checkouts of
llama.cpp (`6a72ead`, 2026-12-20 main) and vLLM (`v0.35.0`, commit `4cc0dd4`). The detailed
findings and build recommendations are in
[`UPSTREAM-INTEGRATION.md`](UPSTREAM-INTEGRATION.md); the short version:

- **llama.cpp** now has an in-tree prompt cache/slot scheduler (`server-slot-sched.{cpp,h}`), RAM and
  disk prompt caching (`--cache-ram`, `--cache-disk`), checkpoints for hybrid/SWA models, donor
  sharing from busy slots, and raw `/slots` save/restore. What it still lacks for external
  supervisors is capability discovery (`/props` does not expose the slot-save directory or cache
  configuration) and a session-owned park/restore contract with verification. WarmCtx should keep
  its explicit verified snapshot path and propose a small `/props` capability addition upstream.
- **vLLM** already has stable `session_id` (body, `X-Session-ID`, or `vllm_xargs`), `session_id` on
  KV-cache events, ZMQ KV events with replay, APC + `cache_salt`, per-request cached-token details,
  and built-in CPU/filesystem/GPUDirect offloading through `OffloadingConnector` /
  `TieringOffloadingSpec` / `FSOffloadingSpec`. A custom KV connector would duplicate engine
  functionality; the remaining opportunity is an **external admission/verification policy sidecar**
  (the space `cache-aware-vllm-proxy` already occupies), not another connector.

## What WarmCtx adds (v0.2)

Relative to the public projects above, WarmCtx's combination is:

1. **Multi-slot session ownership + disk parking** for stock llama-server through a transparent
   OpenAI-compatible proxy. No harness plugin, no engine fork.
2. **Exact token-prefix matching including tools**, using `/apply-template` + `/tokenize`, so tool
   schemas and prompt formatting are part of the prefix rather than an afterthought.
3. **Cross-session shared-prefix restore** — a new session can restore the deepest parked prefix
   from another session, then saves its own snapshot.
4. **Effective-restore classification from engine timings** — verified hits, partial hits, and
   ineffective restores are distinct; cold opportunistic reuse is not counted as a hit.
5. **Operational plumbing**: SQLite manifest with engine fingerprint invalidation, LRU disk budget
   with live-slot dirty marking, in-flight-aware file deletion, orphan reconciliation, queue
   timeout, admin/purge endpoints, managed-mode lifecycle and startup inference probe, zero
   runtime dependencies.
6. **v0.2 lifecycle controls**: auto-quarantine after repeated ineffective restores, TTL expiry,
   per-session size caps, snapshot forking (hard-link or copy), and a Prometheus metrics endpoint.
7. **A reproducible multi-session benchmark** (`scripts/bench_sessions.py`) with raw turn JSON
   checked into `docs/results/`.

Some of these exist individually elsewhere (e.g. token-level matching is on hearth's roadmap;
narcolepsy parks/restores per session inside OpenCode; mullama does multi-session scheduling in a
custom engine). None of the projects we reviewed combined all of them for stock llama-server through
a client-agnostic proxy at the time of writing. If that changes, update this file with a PR.

## Credits

Thanks to the authors and maintainers of every project linked above, and to the llama.cpp
contributors who built the slot APIs and shared-prefix work that make a proxy like this possible.
