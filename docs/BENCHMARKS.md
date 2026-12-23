# Benchmarks

Results 1–2 were measured on the repository author's Mac16 host on 2026-12-20 with WarmCtx v0.1.0.
Results 3–4 were measured on Halo1 (AMD Strix Halo, 125 GiB unified memory) on 2026-12-22 with
WarmCtx v0.2.1. They are single runs unless noted, not a multi-host study. Raw turn data is included
below so you can judge the variance yourself.

## Environment

| | |
|---|---|
| Host | Apple M4, 16 GB unified memory (`Mac16`) |
| OS | macOS 27.2.1 (build 26B131) |
| Engine | llama-server 1.2.0, build 13368, commit `7b923e60a` (Homebrew) |
| Model | Qwen3-VL-4B-Instruct Q4_K_M, 2.3 GB, text-only invocation (`--no-mmproj`) |
| Proxy | WarmCtx v0.1.0, zero dependencies, Python 3.12.16 |
| Mode | managed, one slot, `--cache-ram 0`, `--no-kv-unified`, `--slot-save-path <cache>/engine` |
| Generation | streaming, `max_tokens=8`, `temperature=0` |
| Load | one benchmark at a time; other unrelated llama-server processes were running on the host during the 8K run (no inference on them), and the 16K attempt described below was affected by unified-memory pressure |

## What is measured

`scripts/bench_sessions.py` creates three independent sessions with unique system prompts and
long synthetic handbooks. It runs each session's **first turn** cold, then two **follow-up rounds**
across all three sessions. With one slot, every follow-up switches away from the previous session,
so the proxy must park/restore the target session's snapshot.

- **Cold**: first turn of each session (`plan=cold`, `expected=0`).
- **Warm**: six follow-up turns (`plan=restore` for all of them in these runs).
- **TTFT**: time from sending the HTTP request to the first non-empty content delta in the SSE
  stream, as seen by the client.
- **Wall**: time until the SSE `[DONE]` marker is consumed by the client.
- **Cached** / **prompt tokens**: from llama-server's final SSE `timings` chunk (`cache_n`,
  `prompt_n`, with total = `cache_n + prompt_n` when `usage` is absent for streams).
- WarmCtx never waits for the snapshot save before sending `[DONE]`; client wall time therefore
  measures probe + restore + prefill + decode, not the post-response save (which is measured on the
  proxy side).

## Result 1 — ~8.7K-token sessions (main result)

Command:

```bash
python3 -m warmctx serve \
  --model ~/Models/Qwen3-VL-4B-Instruct-GGUF/Qwen3-VL-4B-Instruct-Q4_K_M.gguf \
  --ctx 12288 --slots 1 --port 18750 --upstream-port 18751 \
  --cache-dir /tmp/warmctx-bench4 --max-cache-gb 10

python3 scripts/bench_sessions.py \
  --url http://127.0.0.1:18750 --sessions 3 --chunks 180 --repeat 2 \
  --max-tokens 8 --out bench4-results.json
```

### Summary

| Phase | Requests | Median prompt tokens | Median cached tokens | Median TTFT | Median wall |
|---|---:|---:|---:|---:|---:|
| Cold first turn | 3 | 8,687 | 7 (opportunistic) | 30,778.5 ms | 31,073.1 ms |
| Warm return (`restore`) | 6 | 8,725 | 8,705.5 (**99.8%**) | 1,238.4 ms | 1,345.7 ms |

- **TTFT speedup: 24.9×.** **Wall speedup: 23.1×.**
- Plans: cold 3, restore 6. No `live` or `shared` plans were exercised by this sequential benchmark.
- WarmCtx `/warmctx/stats` after the run: **6 verified hits, 0 partial, 0 ineffective restores,
  3 misses**, 0 unverified, 9 completed requests.
- Tokens: 77,322 prompt, 51,519 reused, 25,803 computed.
- Timings: prefill total 91.92 s; six restores 2.87 s total (avg **479 ms**); nine saves 3.77 s
  total (post-response, not on the client's clock).
- Snapshots: 3.6 GB reported for three sessions (3.5 GiB `du`), ~134 KB/token for this model.
- The proxy's "estimated saved" metric for the whole run is 168.97 s of prompt wait (2.84×
  prompt speedup against the observed cold baseline). That aggregate includes the three cold
  requests in the denominator; the per-warm-request median speedups above are the more direct
  measure.
- Raw results: [`results/bench4-results.json`](results/bench4-results.json).

### Per-turn data

| Turn | Phase | Plan | Wall (ms) | TTFT (ms) | Prompt tokens | Cached | Expected (`cache_n` plan) | Computed (`prompt_n`) | Engine `prompt_ms` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| S1 | cold | cold | 25,955 | 25,556 | 7,785 | 0 | 0 | 7,785 | 25,540 |
| S2 | cold | cold | 31,073 | 30,778 | 8,687 | 7 | 0 | 8,680 | 30,321 |
| S3 | cold | cold | 35,852 | 35,555 | 9,229 | 7 | 0 | 9,222 | 34,887 |
| S1 | warm 1 | restore | 1,344 | 1,260 | 7,808 | 7,789 | 7,785 | 19 | 195 |
| S2 | warm 1 | restore | 1,237 | 1,106 | 8,714 | 8,694 | 8,687 | 20 | 153 |
| S3 | warm 1 | restore | 1,348 | 1,216 | 9,256 | 9,236 | 9,229 | 20 | 176 |
| S1 | warm 2 | restore | 1,299 | 1,213 | 7,829 | 7,810 | 7,808 | 19 | 199 |
| S2 | warm 2 | restore | 1,411 | 1,274 | 8,736 | 8,717 | 8,714 | 19 | 214 |
| S3 | warm 2 | restore | 1,618 | 1,480 | 9,278 | 9,259 | 9,256 | 19 | 231 |

In every warm turn, actual cached tokens exceeded the stored prompt-prefix expectation by the
generated reply tokens plus a few template tokens, as expected: `cache_n` is at least `expected`.
A warm turn computes only 19–20 prompt tokens (the new follow-up message + template tokens).

## Result 2 — ~5.6K-token sessions (earlier run)

Same host, engine, and model, but `--ctx 8192`, `--chunks 120`, `--sessions 3`, `--repeat 2`, also
through a managed one-slot proxy (with several unrelated model servers resident on the host, though
not generating). Raw values:

| Turn | Phase | Plan | Wall (ms) | TTFT (ms) | Prompt tokens | Cached | Expected | Computed |
|---|---|---|---:|---:|---:|---:|---:|---:|
| S1 | cold | cold | 15,128 | 14,960 | 5,025 | 0 | 0 | 5,025 |
| S2 | cold | cold | 18,237 | 17,968 | 5,627 | 7 | 0 | 5,620 |
| S3 | cold | cold | 20,094 | 19,828 | 5,989 | 7 | 0 | 5,982 |
| S1 | warm 1 | restore | 1,023 | 947 | 5,048 | 5,029 | 5,025 | 19 |
| S2 | warm 1 | restore | 926 | 808 | 5,653 | 5,634 | 5,627 | 19 |
| S3 | warm 1 | restore | 1,046 | 923 | 6,016 | 5,996 | 5,989 | 20 |
| S1 | warm 2 | restore | 902 | 820 | 5,069 | 5,050 | 5,048 | 19 |
| S2 | warm 2 | restore | 1,042 | 906 | 5,675 | 5,656 | 5,653 | 19 |
| S3 | warm 2 | restore | 1,029 | 915 | 6,038 | 6,019 | 6,016 | 19 |

Summary: cold median wall 18,237 ms / TTFT 17,968 ms; warm median wall 1,026 ms / TTFT 911 ms;
**17.8× wall, 19.7× TTFT, 99.7% cached**; 6 verified hits, 0 ineffective restores; 2.3 GB of
snapshots; restore avg 397 ms. This data point shows the expected scaling: warm time grows with
snapshot restore size (0.4 s → 0.48 s average) while cold prefill grows faster (18 s → 31 s
median) as context tokens increase. Raw results:
[`results/bench2-results.json`](results/bench2-results.json).

## A failed larger attempt (and the fix it produced)

An initial run with `--ctx 16384 --chunks 250` against the 16 GB host did not produce valid data.
llama-server logged a Metal graph-compute failure during warmup, yet `/health` still returned
green. The first request then produced an error stream and hung for ~300 s before returning.

Two changes came out of that:

1. Managed mode now runs a **1-token inference probe** after `/health` and fails startup with the
   llama-server log tail if compute is broken. Merely checking `/health` is not enough on Metal
   when unified memory is exhausted by other model servers.
2. `scripts/bench_sessions.py` aborts on an empty/error stream instead of recording `None` values.

The 16K-context failure is not counted as a result. If you run larger benchmarks, stop competing
model servers first and keep the llama-server log.

A separate bug was caught while validating streaming TTFT: the relay originally used
`HTTPResponse.read(8192)`, which buffers small SSE streams until 8 KiB or EOF and made clients see
TTFT ≈ full wall time. It now uses `read1(8192)`, restoring true token-by-token streaming; the TTFT
column above reflects the fixed behavior. This is why TTFT differs from wall time in the tables.

## Attempted ~195K-token run on Mac48 (did not complete)

On 2026-12-20 we tried a 200K-class run on Mac48 (`MMs-Mac-mini.local`: Apple M4 Pro, 12 cores,
51.5 GB unified memory, 33 GB free disk). Mac48's normal `qwen4-35b-q5` service was left resident
(14+ GB RSS, 245K context, q8 KV); our test added a second llama-server (build 12969) with
Qwen3-VL-4B Q4_K_M, `--ctx 204800`, `q4_0` K/V, one slot, `--cache-ram 0`. The benchmark used
`--chunks 4000,30 --sessions 2 --repeat 1` (session S1 ≈194.5K prompt tokens, S2 ≈1.2K) so one
large session could be evicted and restored.

**Result: no valid data.** At about 38.9K of S1's prompt (~20%) llama-server logged
`Compute error` and cancelled the task. Before the failure, prefill speed fell from ~488 tok/s to
~231 tok/s; Mac48's swap file grew from ~1.5 GB to 8.8 GB of 10 GB and free disk dropped from 32 GB
to 24 GB. The WarmCtx proxy held the error stream waiting on the dead upstream until the client
timeout. The client never received a completed turn, so no numbers are reported.

Cleanup and recovery:

- Stopped the WarmCtx proxy, its llama-server child, and the benchmark client; removed
  `/Users/mm/warmctx-bench` (model copy, cache, logs, source; 2.3 GB), returning disk to 33 GB.
- The test's compute failure had left qwen4's existing Metal backend in an error state: the process
  still answered `/health` with ok, but a real completion returned `Compute error.` We unloaded
  `qwen4-35b-q5` through llama-swap (`POST /api/models/unload/qwen4-35b-q5`) and reloaded it with a
  request. Verified afterwards: llama-swap `/running` reports `qwen4-35b-q5 ready`, and a fresh
  completion returned `ready` (14 completion tokens).

**Lesson:** on a 48 GB Mac with qwen4 resident, a 200K `q4_0`-KV second model does not fit reliably.
A 200K benchmark needs either a larger unified-memory host (128 GB class) or a coordinated window
with the resident service unloaded and restored afterward. The benchmark harness now supports
per-session chunk counts (`--chunks 4000,30`), so that rerun is a single command when such a window
exists.

## Result 3 — ~198K-token session on Strix Halo (Halo1)

Command:

```bash
python3 -m warmctx serve \
  --model /opt/models/Qwen3-VL-8B-Instruct-Q4_K_M/Qwen3VL-8B-Instruct-Q4_K_M.gguf \
  --llama-server /home/rj/.local/opt/llama.cpp/v0.6.0/build-vulkan/bin/llama-server \
  --ctx 204800 --slots 1 --port 18750 --upstream-port 18751 \
  --cache-dir /home/rj/warmctx-bench/cache \
  --engine-cache-dir /home/rj/warmctx-bench/cache/engine \
  --max-cache-gb 50 -- --no-mmproj -ctk q8_0 -ctv q8_0 -fa on --no-warmup

python3 scripts/bench_sessions.py \
  --url http://127.0.0.1:18750 --sessions 2 --chunks 4000,30 --repeat 1 \
  --max-tokens 8 --timeout 3600 --out results.json
```

### Environment

| | |
|---|---|
| Host | Halo1, AMD Ryzen AI Max+ 395 (Strix Halo), 125 GiB unified memory, Linux 7.3.4+rex-amd64 |
| Engine | llama-server 0.6.0-dev, build d812350 (`b1-d812350`), Vulkan/RADV |
| Model | Qwen3-VL-8B-Instruct Q4_K_M, 4.7 GB, text-only (`--no-mmproj`) |
| Proxy | WarmCtx v0.2.1, Python 3.13.5 |
| Mode | managed, one slot, `--ctx 204800`, `--cache-ram 0`, `--no-kv-unified`, `--slot-save-path`, q8_0 K/V, `-fa on`, `--no-warmup` |
| Load | production `maya-deepseek` front was resident on Halo1; GTT reached ~105 GiB during the run |

### Per-turn data

| Turn | Phase | Plan | Wall (ms) | TTFT (ms) | Prompt tokens | Cached | Expected (`cache_n` plan) | Computed (`prompt_n`) | Engine `prompt_ms` | Verified |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| S1 | cold | cold | 2,327,126.6 | 2,326,613.9 | 198,505 | 0 | 0 | 198,505 | 2,326,301.4 | n/a |
| S2 | cold | cold | 17,574.3 | 17,380.2 | 1,387 | 7 | 0 | 1,380 | 1,837.7 | n/a |
| S1 | warm | restore | 9,067.0 | 8,321.6 | 198,527 | 198,508 | 198,505 | 19 | 1,410.2 | yes |
| S2 | warm | restore | 10,739.5 | 10,657.0 | 1,413 | 1,394 | 1,387 | 19 | 117.5 | yes |

WarmCtx stats after the run: **2 verified hits, 0 partial, 0 ineffective restores, 2 misses,
0 unverified**; restore total 6.67 s (S1 restore 6.62 s, S2 restore 46.5 ms); snapshot disk
15.67 GB total (S1 15.56 GB, S2 0.11 GB); save total 26.0 s post-response.

### Summary

- **S1 (~198K tokens):** cold wall 2,327.1 s / TTFT 2,326.6 s → warm wall 9.07 s / TTFT 8.32 s;
  **256.6× wall speedup, 279.6× TTFT speedup**, **99.99% prompt reuse**, restore verified.
- **S2 (~1.4K tokens):** cold wall 17.57 s / TTFT 17.38 s → warm wall 10.74 s / TTFT 10.66 s;
  **1.64× wall speedup, 1.63× TTFT speedup**, 98.66% reuse, restore verified. The small session's
  warm wall includes waiting behind S1's post-response snapshot save.
- Benchmark summary medians for two sessions: cold median wall 1,172.4 s / TTFT 1,172.0 s; warm
  median wall 9.90 s / TTFT 9.49 s; summary speedup 118.4× wall / 123.5× TTFT. With only two
  sessions the median is the average of the two, so the per-session S1 numbers above are the
  meaningful 200K result.
- Cold prefill for S1 averaged **85.3 tok/s** and slowed from ~628 tok/s early to ~86 tok/s near
  the end as context grew. Snapshot restore for S1 took **6.62 s** for a 15.56 GB snapshot.

Raw results: [`results/bench200k-results.json`](results/bench200k-results.json); proxy log:
[`results/bench200k-serve.log`](results/bench200k-serve.log).

## Result 4 — ~8.7K-token sessions on Strix Halo (Halo1)

A repeat of Result 1's configuration on Halo1, with WarmCtx v0.2.1 in attach mode against a
Vulkan llama-server and the production `maya-deepseek` front resident.

Command:

```bash
# llama-server upstream
llama-server --model /opt/models/Qwen3-VL-8B-Instruct-Q4_K_M/Qwen3VL-8B-Instruct-Q4_K_M.gguf \
  -c 12288 --port 18751 --cache-ram 0 --no-kv-unified \
  --slot-save-path /home/rj/warmctx-test/cache/engine --parallel 1 \
  --no-mmproj -ctk q8_0 -ctv q8_0 -fa on --no-warmup

# WarmCtx attach-mode proxy
warmctx serve --upstream http://127.0.0.1:18751 --slots 1 --port 18750 \
  --cache-dir /home/rj/warmctx-test/cache \
  --engine-cache-dir /home/rj/warmctx-test/cache/engine --max-cache-gb 10

python3 scripts/bench_sessions.py --url http://127.0.0.1:18750 \
  --sessions 3 --chunks 180 --repeat 2 --max-tokens 8 --timeout 600 --out results.json
```

### Environment

| | |
|---|---|
| Host | Halo1, AMD Ryzen AI Max+ 395 (Strix Halo), 125 GiB unified memory |
| Engine | llama-server 0.6.0-dev, build d812350 (`b1-d812350`), Vulkan/RADV |
| Model | Qwen3-VL-8B-Instruct Q4_K_M, 4.7 GB, text-only (`--no-mmproj`) |
| Proxy | WarmCtx v0.2.1, Python 3.13.5, attach mode |
| Mode | one slot, `-c 12288`, `--cache-ram 0`, `--no-kv-unified`, `--slot-save-path`, q8_0 K/V, `-fa on`, `--no-warmup` |
| Load | production `maya-deepseek` front resident on Halo1 |

### Per-turn data

| Turn | Phase | Plan | Wall (ms) | TTFT (ms) | Prompt tokens | Cached | Expected (`cache_n` plan) | Computed (`prompt_n`) | Verified |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| S1 | cold | cold | 15,043.2 | 14,844.6 | 7,785 | 0 | 0 | 7,785 | n/a |
| S2 | cold | cold | 16,710.3 | 16,416.1 | 8,687 | 7 | 0 | 8,680 | n/a |
| S3 | cold | cold | 19,899.1 | 19,598.8 | 9,229 | 7 | 0 | 9,222 | n/a |
| S1 | warm 1 | restore | 1,091.2 | 1,005.9 | 7,809 | 7,790 | 7,785 | 19 | yes |
| S2 | warm 1 | restore | 2,040.8 | 1,914.8 | 8,713 | 8,694 | 8,687 | 19 | yes |
| S3 | warm 1 | restore | 775.9 | 635.2 | 9,255 | 9,236 | 9,229 | 19 | yes |
| S1 | warm 2 | restore | 508.4 | 434.7 | 7,830 | 7,811 | 7,809 | 19 | yes |
| S2 | warm 2 | restore | 466.1 | 341.0 | 8,735 | 8,716 | 8,713 | 19 | yes |
| S3 | warm 2 | restore | 1,254.5 | 1,127.2 | 9,277 | 9,258 | 9,255 | 19 | yes |

### Summary

- Cold median wall 16,710 ms / TTFT 16,416 ms; warm median wall 934 ms / TTFT 821 ms.
- **17.9× wall speedup, 20.0× TTFT speedup, 99.8% prompt reuse**; 6 restore plans, all verified.
- WarmCtx stats after the run: **6 verified hits, 0 partial, 0 ineffective restores, 3 misses,
  0 unverified**, 9 completed requests; restore total 348 ms (avg 58 ms), save total 4.85 s,
  9 snapshots saved, cache disk 2.03 GB across 3 sessions.
- Raw results: [`results/bench-halo1-8k-results.json`](results/bench-halo1-8k-results.json);
  proxy log: [`results/bench-halo1-8k-serve.log`](results/bench-halo1-8k-serve.log).

## Caveats

- **Single host, single run per configuration.** No confidence intervals; prompt processing speed
  can vary with thermal state and competing services. The runs are consistent in shape, not a
  statistical study.
- **Warm OS page cache.** Snapshot restores read recently written files, so restore time reflects
  page-cache/SSD behavior, not a cold reboot. A restore after reboot may be slower.
- **Short answers.** `max_tokens=8` makes prefill dominate wall time, which is the point. With
  500-token answers, decode time would dilute the end-to-end speedup even though prefill savings
  are unchanged.
- **This model has large KV snapshots.** ~134 KB/token is specific to Qwen3-VL-4B-Instruct with
  F16 KV. Other architectures/quantizations differ substantially. Smaller KV per token means
  cheaper restores and more sessions per GB.
- **Single slot.** These runs test explicit park/restore switching, not concurrent multi-slot
  decoding (covered by unit tests with a fake server, not benchmarked on GPU here).
- **200K-class context is now measured on Strix Halo, not on Mac48.** Result 3 above completed a
  ~198K-token session on Halo1 with Qwen3-VL-8B-Instruct and q8_0 KV. The Mac48 ~195K attempt did
  not complete (Metal compute error under memory pressure alongside a resident 35B model). Do not
  generalize the 256× S1 speedup to other models/hosts: snapshot size, prefill speed, restore I/O,
  and concurrent load all change the ratio. The S1 snapshot was 15.56 GB; restore was 6.62 s.
- **Concurrent production service.** A `maya-deepseek` front was resident on Halo1 during Result 3;
  GTT usage reached ~105 GiB and the benchmark completed. Separately, the production front's
  Halo2-part link timed out during a concurrent request because Halo2 solo and the production
  pair are mutually exclusive; that is an operational caveat, not a benchmark failure.
- **Not a correctness or quality benchmark.** Temperature is 0 and replies are checked to be
  non-empty; WarmCtx verifies token reuse counts, not answer quality. llama.cpp prompt caching can
  change logits slightly relative to a cold prefill (batch-size rounding), as documented by
  llama.cpp.

## Running your own

```bash
# Start a managed proxy (adjust model path / context / slots)
python3 -m warmctx serve --model /path/to/model.gguf --ctx 12288 --slots 1 --port 8737

# In another shell
python3 scripts/bench_sessions.py --url http://127.0.0.1:8737 \
  --sessions 3 --chunks 180 --repeat 2 --max-tokens 8 \
  --out bench-results.json

# Per-session prompt sizes (e.g. one ~195K session + one small session):
python3 scripts/bench_sessions.py --url http://127.0.0.1:8737 \
  --sessions 2 --chunks 4000,30 --repeat 1 --max-tokens 8

# Check verification and restore stats
python3 -m warmctx stats --url http://127.0.0.1:8737
```

Keep `docs` PRs coming with host, model, llama.cpp build, context size, `--slots`, snapshot sizes,
and raw results. Reports for hybrid/recurrent models, sliding-window models, and 200K-class
contexts are especially useful.
