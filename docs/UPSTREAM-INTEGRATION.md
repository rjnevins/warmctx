# Upstream integration map: llama.cpp and vLLM

**Question:** where should WarmCtx add value on top of what llama.cpp and vLLM already do in
December 2026, and what should it stop trying to duplicate?

**Method:** AST-only Graphify (`graphifyy 0.8.51`, no LLM/semantic backend) over pinned checkouts,
plus direct source reading for line-level evidence:

| Source | Commit | Scope graphed | Graph size |
|---|---|---|---|
| llama.cpp | `6a72ead8115d17ffe8d37bd32d49cd1135548f96` (2026-12-20, main) | `tools/server`, `common`, `src`, `include` (463 files) | 10,642 nodes, 25,191 edges, 541 communities |
| vLLM | `4cc0dd4cb95e7cbe783e2532778520cfda95b914` (tag `v0.35.0`, 2026-12-07) | `vllm/v1`, `vllm/distributed/kv_transfer`, `vllm/config`, `vllm/entrypoints/openai` (678 files) | 18,353 nodes, 44,195 edges, 479 communities |

Graph artifacts live outside the published repo at
`~/Projects/warmctx-research/{llama-graph,vllm-graph}`. REA was **not** used: both targets are
complete source repositories, and REA's routing rule says to use repository/graph tools rather than
binary reverse engineering for source-level questions. (WarmCtx's live tests already validate
runtime behavior against the installed llama-server.)

---

## 1. llama.cpp — what it now does in-tree

The server has grown a real prompt-cache/slot-scheduler subsystem. The relevant files are
`tools/server/server-slot-sched.{cpp,h}`, `tools/server/server-context.cpp`, and
`tools/server/server.cpp`.

### What upstream already provides

| Capability | Evidence (llama.cpp `6a72ead`) |
|---|---|
| Slot selection by prompt similarity, empty-slot-first, then LRU | `server_slot_sched::select` (`server-slot-sched.cpp:951`), `--slot-prompt-similarity` |
| Busy-slot donor sharing: a new task can copy a prefix from a slot that is still processing, if it gives at least 256 extra tokens | `server_slot_sched::select_donor` (`server-slot-sched.cpp:1085`), `n_donor_min = 256` in `server-slot-sched.h` |
| Prompt reuse/checkpoints for hybrid and sliding-window models | `server_prompt`, `server_prompt_reuse`, `server_prompt_data`, checkpoint list in `server-slot-sched.h` |
| RAM prompt cache with LRU and prompt movement | `server_prompt_cache` (`server-slot-sched.h`, `.cpp:641+`), `--cache-ram`, `--cache-idle-slots` |
| Experimental disk prompt cache, survives restarts, shares a directory across servers, model/config compatibility id | `--cache-disk`, `--cache-disk-max-size`, `--cache-disk-min-tokens`; `server_prompt_cache_disk` (`server-slot-sched.cpp:68-639`); README "Prompt cache on disk" |
| Explicit HTTP slot save/restore/erase by filename | `POST /slots/:id_slot` with `action=save|restore|erase` (`server-context.cpp:6290-6350`, handlers `:7140`, `:7176`), requires `--slot-save-path`; README `:1317-1366` |
| `/props`, `/slots`, `/apply-template`, `/tokenize` | routes at `server.cpp:203-245`; `post_apply_template` (`server-context.cpp:6851`) reuses `oaicompat_chat_params_parse`, so it accepts the same prompt-affecting chat fields as completions (not just `messages`); `post_tokenize` at `:6878` |
| KV pool options | `--kv-unified`, `--kv-unified-per-slot`, `--kv-unified-preempt`, `-np` |
| Per-slot timing (`cache_n`, `prompt_n`, `prompt_ms`) | standard completion/chat timings; WarmCtx verifies hits from these |

### Where llama.cpp still leaves a gap for a supervisor

1. **No capability discovery for external proxies.** `get_res_props` (`server-context.cpp:6107-6165`)
   returns `total_slots`, model identity, endpoints, templates, tokens, build info, sleep status — but
   **not** `slot_save_path`, `cache_ram`, `cache_disk_path`, `slot_prompt_similarity`, KV-unified
   mode, or per-slot context. A proxy cannot verify that its snapshot directory equals
   `--slot-save-path`; WarmCtx currently has to trust `--engine-cache-dir` and fails loudly on save
   if they differ.
2. **Slot save/restore has no session/ownership semantics.** It is a raw file + slot-number API. There
   is no lease, no session identity, no durability manifest, no restore verification, no per-session
   LRU/TTL, and no management of a fleet of parked sessions. WarmCtx supplies that policy layer.
3. **`--cache-disk` is best-effort, not a per-session contract.** It saves when a prompt falls out of
   RAM cache or at shutdown/sleep, requires `--cache-ram`, uses heuristics (≥25% match, minimum token
   gain), and writes its own compatibility format. There is no direct "park session X now and restore
   it on return" operation, no hit verification reported to the caller, and no cross-session manifest
   to inspect or purge.
4. **No cross-slot scheduling across requests from a client-agnostic proxy.** Upstream optimizes
   within its own queue; it cannot know that request B is a returning session worth waiting for, or
   reserve a slot for it.

### Recommendation for llama.cpp

- **Keep WarmCtx's explicit save/restore path as the primary implementation.** It is deterministic,
  verifiable and works on the build we test. Do not replace it with `--cache-disk` until upstream
  exposes a synchronous per-session park/restore contract and verification.
- **Adopt upstream where it is transparently better:** test `--cache-disk` as an optional backend in
  a later release and benchmark it against WarmCtx's snapshots (it may be preferable for
  long-running servers with many short prompt variants, while WarmCtx is better for explicit
  long-session switching). This is a benchmark task, not a code dependency today.
- **Worth a small upstream contribution:** add read-only capability fields to `GET /props`, e.g.
  `slot_save_path` (or a boolean + path when configured), `prompt_cache` (`ram_mib`, `disk_path`,
  `disk_max_mib`, `min_tokens`), `slot_prompt_similarity`, `kv_unified`, and per-slot `n_ctx`.
  Then `warmctx doctor` can validate the engine contract without guessing, and other proxies benefit
  too. This is a small, additive server change; it should be proposed upstream before WarmCtx
  depends on it.

  **Submitted upstream:** [`ggml-org/llama.cpp#35570`](https://github.com/ggml-org/llama.cpp/pull/35570)
  (2026-12-22) adds `slot_save_path`, `prompt_cache` (`ram_mib`, `ram_explicit`, `disk_path`,
  `disk_max_size_mib`, `disk_min_tokens`), `slot_prompt_similarity`, `kv_unified`,
  `kv_unified_per_slot`, and `cache_idle_slots` to `GET /props`, populated from effective runtime
  params. Verified locally against a built `6a72ead` server: `/props` returned the configured
  slot-save path and cache-disk settings.

**Build bet for llama.cpp:** v0.2 hardening lives in WarmCtx (see §3); the only upstream code bet is a
small `/props` capability patch, not a cache rewrite.

---

## 2. vLLM v0.35.0 — much of the engine layer is already there

vLLM's v1 architecture already covers most of what a naive WarmCtx port would try to add inside the
engine.

### What vLLM already provides

| Capability | Evidence (vLLM `v0.35.0`) |
|---|---|
| Automatic prefix caching (APC), block hashes covering all prior tokens, prefix match unit, hybrid Mamba checkpoints | `docs/features/automatic_prefix_caching.md`; `vllm/v1/core/kv_cache_manager.py`, `kv_cache_coordinator.py`, `block_pool.py`, `single_type_kv_cache_manager.py` |
| Stable session identity in request bodies, `X-Session-ID` header, or `vllm_xargs.session_id` | `session_id` fields in `entrypoints/openai/{chat_completion,completion,responses,anthropic}/protocol.py`; `GenerateBaseServing._get_session_id` (`entrypoints/generate/base/serving.py:221-241`); header constant `X-Session-ID` at `:37` |
| `session_id` propagated into KV-cache events, including cache-hit emission | `Request.session_id` (`v1/request.py:212`); `BlockStored(session_id=...)` (`v1/core/block_pool.py:374,570`); `emit_cached_block_events` comment: events let "external consumers (e.g. gateway) learn about reused blocks" |
| Per-tenant cache isolation via `cache_salt` (folded into block hashes; validation: ≤128 chars, no `@`, `/`, `\`, NUL) | `entrypoints/generate/base/protocol.py:55+`; fields in chat/completion/responses protocols; `extra_keys: cache_salt` documented on `BlockStored` (`distributed/kv_events.py:73+`) |
| KV cache event stream over ZeroMQ with replay | `vllm/config/kv_events.py` (`enable_kv_cache_events`, `publisher`, `endpoint`, `replay_endpoint`, `buffer_steps`, `topic`); `vllm/distributed/kv_events.py` (`BlockStored`, `BlockRemoved`, `AllBlocksCleared`, `ZmqEventPublisher`); example subscriber `examples/features/kv_events/kv_events_subscriber.py` |
| Block-level offloading to host RAM and filesystem/object tiers | `OffloadingConnector` + `CPUOffloadingSpec` / `TieringOffloadingSpec` / `FSOffloadingSpec`; `docs/features/kv_offloading_usage.md`; `vllm/v1/kv_offload/`; custom `OffloadingSpec` via `spec_module_path`, custom `CachePolicy` via `cache_policy_module_path`; `FSOffloadingSpec` reads/writes content-hash files on disk |
| Per-request load/store controls | `kv_transfer_params.max_load_tokens`, `max_offload_tokens`, `kv_load_tiers` (docs `kv_offloading_usage.md`) |
| Verified reuse counters | `usage.prompt_tokens_details.cached_tokens` with `--enable-prompt-tokens-details`; Prometheus `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries`; per-request split of local vs external cached tokens in `v1/metrics/stats.py` |
| Connector framework (for custom KV transport) | `KVConnectorBase_V1` (`distributed/kv_transfer/kv_connector/v1/base.py`), `example_connector.py`, `SimpleCPUOffloadConnector`, LMCache/Mooncake/NIXL/offloading connectors; APIs marked experimental |
| Sleep/wake mode | `docs/features/sleep_mode.md` (discards KV cache; connectors support sleep remap semantics) |

### Where the real vLLM gap is

The engine already has prefix caching, block-level disk/CPU offload, session IDs and KV events.
What it does **not** do is decide **which agent session should be allowed to occupy the GPU pool
next** when several long coding sessions compete for limited KV capacity. That is a scheduling and
admission problem across requests, not a block-transfer problem inside the engine.

`cache-aware-vllm-proxy` already demonstrates the proxy-side approach on vLLM: mirror prefix-cache
state from KV events, admit only what fits, hold hot contexts for returning agents. That is the
closest existing implementation of the missing layer.

### Recommendation for vLLM

- **Do not build a new vLLM KV connector or custom offloading spec.** Built-in
  `OffloadingConnector` + `TieringOffloadingSpec`/`fs` (and `FSOffloadingSpec` on GDS) already cover
  disk parking; a new connector would duplicate engine-internal block semantics and fight an
  experimental API. If a custom policy is ever needed, use an out-of-tree `CachePolicy` via
  `cache_policy_module_path`, not a fork.
- **Do not reinvent session identity or cache hashing.** Forward `X-Session-ID` / `session_id` (mapped
  from WarmCtx's `X-WarmCtx-Session` / `X-Session-ID`), preserve `cache_salt` for tenant isolation,
  and rely on vLLM's block hashes.
- **The only vLLM build worth doing is an external policy sidecar** later:
  1. subscribe to the ZMQ KV event stream (with replay) to track block residency per session
     (`session_id` is already on `BlockStored`);
  2. mirror the vLLM KV cache/admission policy (`cache-aware-vllm-proxy` is the reference);
  3. configure the engine's own `OffloadingConnector` for disk parking rather than managing files;
  4. verify reuse from `prompt_tokens_details.cached_tokens` / `vllm:prefix_cache_*` using the same
     verified-hit rules as WarmCtx's llama.cpp path;
  5. use `cache_salt` only for tenant isolation, not as a per-session key (it prevents sharing).

  This is a **v0.3+ experiment**, needs a real GPU vLLM host for validation, and should be
  positioned as complementary to `cache-aware-vllm-proxy` rather than a rewrite. WarmCtx's shared
  value would be one session-identity/verification model across llama.cpp and vLLM.

  **Prototype status (2026-12-22):** a dependency-free `SessionKVTracker` (BlockStored/BlockRemoved/
  AllBlocksCleared), WarmCtx-compatible verified-hit classifier, and simple admission policy were
  prototyped in `~/Projects/warmctx-research/vllm-sidecar/` and validated live on Halo1 with ROCm
  vLLM 0.35.0. The ROCm install needed Python 3.14 (the wheel is cp314-only), ROCm torch 2.13.0
  plus `amd-torch-device-gfx1151`/`gfx115x` device packages for Strix Halo, and `amd-quark==0.14`
  (the pinned `0.12.post1` does not support Python 3.14). Live validation used Qwen3-0.6B with
  `--enable-prompt-tokens-details` and `--kv-events-config` publishing to ZMQ port 5557:
  - Observed `BlockStored` for session `live-sidecar`: 4 blocks, 64 tokens, block_size 16.
  - Tracker snapshot: resident_tokens 64, resident_blocks 4, stores 1, removals 0, missed 0.
  - Second request reported cached_tokens 64 of 74 prompt tokens; block-aligned cacheable prefix
    was 64, so the verified-hit classifier returned verified and admission returned `fits`.
  - Prototype fixes found during live validation: multi-block events share one token_ids span
    (not one token list per block), and verification must compare cached_tokens against the
    block-aligned cacheable prefix (vLLM only caches full blocks). 10 unit tests pass.
  - Caveat: vLLM's OpenAI responses only expose `prompt_tokens_details.cached_tokens` when
    `--enable-prompt-tokens-details` is enabled (default false). The GGUF plugin did not support
    `qwen3_5` model_type in this validation, so live validation used a small HF model.
  - Raw live result: [`results/vllm-sidecar-live.json`](results/vllm-sidecar-live.json).

---

## 3. Capability matrix and decision

| Capability | llama.cpp `6a72ead` | vLLM `v0.35.0` | WarmCtx's role |
|---|---|---|---|
| Prefix-cache matching inside engine | yes (slot LCP + prompt cache + checkpoints) | yes (APC, block hashes, hybrid checkpoints) | do not duplicate |
| Cross-session session identity | no (only `id_slot` pinning) | yes (`session_id` field / `X-Session-ID`, in KV events) | map headers; own session layer for llama.cpp; pass through for vLLM |
| Explicit per-session park/restore | only raw `/slots` save/restore; `--cache-disk` is heuristic/best-effort | CPU/FS tiers via `OffloadingConnector` | **WarmCtx primary value today** (llama.cpp): manifest, tokens, verify, LRU/TTL, fork |
| Disk budget / lifecycle | `--cache-disk-max-size` LRU at server level | offload tier capacity + eviction policies | WarmCtx per-session metadata, TTL, quarantine, fork |
| Admission control across sessions | none (server queue only) | none in engine; external proxy needed | **future vLLM sidecar opportunity**; llama.cpp scheduler already central |
| Restore verification | timings only, caller must interpret | cached token counts / metrics | **WarmCtx differentiator**: verified hits vs ineffective restores |
| Capability discovery | missing (`/props` has no snapshot path/cache config) | config is in launch args/metrics | propose small `/props` upstream patch; keep doctor checks |

### Build bets (in order)

1. **Ship WarmCtx v0.2 on llama.cpp** — auto-quarantine after ineffective restores, TTL/per-session
   caps, snapshot forking, Prometheus metrics, tests. This is implemented in this repository and
   requires no engine fork.
2. **Propose llama.cpp `/props` capability fields upstream** (small additive patch) so `doctor` and
   other supervisors can stop guessing the snapshot directory and cache configuration. Submitted as
   [`ggml-org/llama.cpp#35570`](https://github.com/ggml-org/llama.cpp/pull/35570); WarmCtx's `doctor`
   restore probe works without waiting for it.
3. **Benchmark WarmCtx snapshots against upstream `--cache-disk`** on the same workload before
   deciding whether `--cache-disk` should become an optional WarmCtx backend.
4. **vLLM:** do not write a connector now. If a GPU host becomes available, prototype the external
   admission/verification sidecar using vLLM's existing `session_id`, KV events, and offloading
   connector, and compare with `cache-aware-vllm-proxy`.

---

## Appendix: Graphify reproduction

```bash
# graphifyy 0.8.51 in a throwaway venv
uv venv /tmp/graphify-venv && uv pip install --python /tmp/graphify-venv/bin/python graphifyy==0.8.51
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
git clone --depth 1 --branch v0.35.0 https://github.com/vllm-project/vllm.git
/tmp/graphify-venv/bin/python graphify_scope.py llama.cpp llama-graph tools/server common src include
/tmp/graphify-venv/bin/python graphify_scope.py vllm vllm-graph vllm/v1 vllm/distributed/kv_transfer vllm/config vllm/entrypoints/openai
```

`graphify_scope.py` is the small wrapper in `~/Projects/warmctx-research/`; it collects files with
`graphify.extract.collect_files`, runs `extract`, `build_from_json`, `cluster`, and `to_json`, and
writes `graph.json`, `raw-extraction.json`, and `stats.json`.
