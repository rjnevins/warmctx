# Contributing to WarmCtx

Thanks for helping. WarmCtx is deliberately small, standard-library-only, and tested against both a
fake llama-server and a real one.

## Development setup

```bash
git clone https://github.com/rjnevins/warmctx.git
cd warmctx
python3 -m pip install -e ".[dev]"   # dev extra only adds ruff; runtime has no dependencies
python3 -m unittest discover -s tests -v
ruff check .
```

Tests need no model and no GPU. `tests/fake_llama.py` implements the llama-server endpoints WarmCtx
uses and simulates save/restore, silent restore failures, concurrency, and SSE streaming.

## Real-engine checks

Before changing scheduler, restore, or streaming code, also run against a real llama-server
(see README quickstart). Useful smoke scenarios:

1. Two sessions with different long documents on one slot → first turns cold, return turns
   `restore` with `x-warmctx-cache-verified: true`.
2. Streaming follow-up → client receives tokens incrementally (TTFT < wall), final SSE has timings,
   `/warmctx/stats` shows a verified hit.
3. Managed-mode startup with a model → `llama-server ready`; SIGTERM stops the child as well.
4. `warmctx doctor` passes.

## Guidelines

- **No runtime dependencies.** Standard library only. Dev/test tooling may be added sparingly.
- **Every cache claim must be verifiable.** If you add a new hit type or optimization, add a stat
  and a test for the case where the engine does *not* deliver the reuse.
- **Preserve invariants.** Read `docs/DESIGN.md` before touching `scheduler.py`:
  - one session key per slot, one request at a time per slot;
  - a busy slot is never evicted or restored into;
  - network calls never run while holding the scheduler condition;
  - snapshot files cannot be deleted while a restore is in flight;
  - a slot becomes idle only after its post-response save or abort finishes.
- **No prompt text in logs.** Session ids, token counts, timings, and statuses only.
- **Tests before code.** Bug fixes get a failing test first; behavior changes extend the fake server
  if needed.
- **Surgical changes.** Don't mix refactors with feature changes. Match surrounding style and keep
  user-facing text clear.
- **Commit style:** Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`), one logical
  change per commit.

## Good first contributions

- Benchmark reports from other hardware/models (keep raw JSON; add to `docs/BENCHMARKS.md` or open
  an issue).
- Auto-quarantine after repeated ineffective restores.
- Snapshot forking API / CLI.
- A vLLM adapter exploration with a written design first (open an issue).
- TTL eviction and per-session caps.
- Hybrid / sliding-window model validation and clear documentation of engine boundaries.
