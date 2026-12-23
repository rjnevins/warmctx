# Launch drafts (X / LinkedIn)

Drafts for Richard to edit and post. Numbers come from [`BENCHMARKS.md`](BENCHMARKS.md). The repo
URL is <https://github.com/rjnevins/warmctx>. Add a screenshot/GIF of `warmctx stats` or the
benchmark output if you have one; posts with a visual tend to do better.

---

## X thread

**1/6**

> "Once multi-session context caching works properly, the same weights feel like a whole new model."
>
> That line stuck with me. Jumping between long local coding sessions still means minutes of
> re-prefill.
>
> So I started building WarmCtx: multi-session context caching for stock llama-server.
>
> Open source (MIT), now on PyPI: `pipx install warmctx`
> https://github.com/rjnevins/warmctx

**2/6**

The problem isn't that local models are slow. It's that the KV cache for *this* session lives in
*this* slot. Open another agent, subagent, or repo and the context you just spent minutes prefilling
gets overwritten or silently recomputed.

Existing single-slot cache proxies help. They don't schedule multiple sessions.

**3/6**

WarmCtx is an OpenAI-compatible proxy in front of unmodified llama-server:

- active sessions stay on slots
- parked sessions live on disk
- returning sessions are restored by exact token prefix (including tool schemas)
- a new session can reuse the deepest shared prefix from another parked session
- busy slots queue; idle slots are LRU-evicted
- repeated ineffective restores auto-quarantine the session; snapshots support TTL, size caps, and forking
- `warmctx doctor` probes save/restore behavior and warns when an engine silently re-prefills (hybrid/SWA)
- Prometheus metrics expose verified hits, ineffective restores, tokens, and slot/session state

**4/6**

The part I care most about: it doesn't trust the cache.

WarmCtx reads llama-server's own `cache_n` after every response. A restore only counts as a hit if
the engine actually skipped prefill. If a restore "succeeds" but re-prefills everything, it shows up
as an *ineffective restore* — not a fake win.

**5/6**

First benchmark, measured on an M4 / 16 GB Mac:

- 3 independent sessions, ~8.7K tokens each, 1 slot
- Cold first turn: 30.8 s TTFT / 31.1 s wall (median)
- Warm return to a parked session: 1.24 s TTFT / 1.35 s wall (median)
- 24.9× faster TTFT, 23.1× faster wall
- 99.8% of prompt tokens reused; 6/6 warm restores verified; 0 ineffective

Then a 200K-class run on Strix Halo (AMD Ryzen AI Max+ 395, 125 GiB unified memory):

- One ~198K-token session + one small session, 1 slot, Qwen3-VL-8B-Instruct, q8_0 KV
- Cold ~198K session: 2,327.1 s wall / 2,326.6 s TTFT
- Warm return: 9.07 s wall / 8.32 s TTFT
- **256.6× wall / 279.6× TTFT speedup**, 99.99% prompt reuse, restore verified
- Snapshot: 15.56 GB; restore: 6.62 s

Full methodology + raw data: https://github.com/rjnevins/warmctx/blob/main/docs/BENCHMARKS.md

**6/6**

Honest limits:
- The Mac48 ~195K attempt failed under memory pressure alongside a resident 35B model; the Strix
  Halo run above is the valid 200K-class result. Don't generalize the ratio to other models/hosts.
- Hybrid and sliding-window models need their own validation; `warmctx doctor` now probes restore
  behavior and warns on low-yield engines.
- llama-server only right now; the vLLM policy sidecar is prototyped but live GPU validation is
  pending a ROCm vLLM install.

If you run local agents and want to help test, break it, or sponsor the hybrid-model + vLLM work,
reply or DM. PRs/issues welcome.

---

## LinkedIn post

I've been thinking about a line from an engineer on X:

> "Once multi-session context caching works properly, the same weights feel like a whole new model.
> I see an actual difference in my day to day when jumping between 200k context coding sessions and
> getting an instant reply instead of minutes of prompt reprefill."

That's the experience local AI should have — and it's mostly a systems problem, not a model problem.

I started **WarmCtx**, an MIT-licensed project, to solve it for stock `llama-server`.

**What it does**

WarmCtx is an OpenAI-compatible supervisor that sits in front of local inference. It keeps several
long coding sessions warm at once:

- Active sessions stay on inference slots; parked sessions are snapshotted to disk.
- Returning sessions are restored using the longest exact token-prefix match, including tool
  schemas — not just message hashes.
- A new session can borrow the deepest shared prefix from another parked session.
- Busy slots queue, idle slots are evicted least-recently-used, and snapshots are cleaned up under
  a disk budget.
- Every restore is verified against llama-server's own `cache_n` counter. A restore that silently
  re-prefills is reported as an ineffective restore, never as a cache hit.

No engine fork, no client SDK, no Python dependencies. Run it in managed mode (it launches
llama-server with known-good flags) or attach it to a server you already run.

Install from PyPI: `pipx install warmctx` (or `uv tool install warmctx`).

**Measured results**

On an Apple M4 with 16 GB unified memory, running Qwen3-VL-4B-Instruct Q4 with three independent
sessions of ~8,700 tokens each on a single slot:

- Cold session, first turn: 30.8 s median time-to-first-token (31.1 s wall)
- Warm return to a parked session: 1.24 s median TTFT (1.35 s wall)
- 24.9× faster TTFT, 23.1× faster wall
- 99.8% of prompt tokens reused; all 6 warm restores verified; 0 ineffective

On Strix Halo (AMD Ryzen AI Max+ 395, 125 GiB unified memory), one ~198K-token session plus one
small session, Qwen3-VL-8B-Instruct Q4 with q8_0 KV:

- Cold ~198K session: 2,327.1 s wall / 2,326.6 s TTFT
- Warm return: 9.07 s wall / 8.32 s TTFT
- 256.6× wall / 279.6× TTFT speedup; 99.99% prompt reuse; restore verified
- 15.56 GB snapshot restored in 6.62 s

**What I'm honest about**

The Mac48 ~195K attempt failed under memory pressure alongside a resident 35B model; the Strix
Halo run is the valid 200K-class result. Don't generalize the ratio to other models/hosts: snapshot
size, prefill speed, restore I/O, and concurrent load all change it. Hybrid and sliding-window
models need their own validation. WarmCtx is v0.2.1 and llama-server-only today; the vLLM policy
sidecar is prototyped but live GPU validation is pending a ROCm vLLM install.

**Why open source**

The repo is public because this is infrastructure other people running local agents can use,
benchmark, and tear apart. It's also a good way to show how I build: design tradeoffs, verification
before claims, tests, and reproducible benchmarks.

Repo + benchmark harness: https://github.com/rjnevins/warmctx

**How you can help**

- Run `scripts/bench_sessions.py` on your hardware (especially 128 GB+ unified memory, multi-GPU,
  or hybrid models) and share the numbers.
- Tell me what breaks with your agent harness (OpenCode, Claude Code, Codex, pi, Continue, custom).
- If your team wants local coding agents to feel instant — or you'd like to sponsor the 200K and
  vLLM work — I'd like to hear from you.

#LocalAI #LLM #OpenSource #Inference #SystemsEngineering #AI
