# Benchmarking

How Mei is measured, probed, and integrated with `local-model-bench`, plus the
methodology and evidence conventions that keep numbers honest and reproducible.

## Memory measurement

Memory numbers come from MLX's allocator (`Memory.snapshot()`:
active/cache/peak bytes, plus `--memory-limit-bytes` and `--cache-limit-bytes`)
and `GPU.deviceInfo()` (architecture, physical memory, recommended working
set). The long-gone Cmlx `get_physical_memory` entry point does not exist in
this stack and is not used. `/v1/mei/status` exposes live allocator state; the
startup log prints the post-load footprint.

**The hang failure mode:** an MLX memory limit **below the model working set**
makes alloc calls *wait on scheduled tasks* rather than fail. Benchmark
configs therefore pin explicit `--memory-limit-bytes` / `--cache-limit-bytes`
above the working set. (The MLX default limit is 1.5x the Metal recommended
working set and can sit below a model's working set otherwise.)

## Acceptance probes

The black-box acceptance oracle lives in `Tests/MeiTests/MeiAcceptanceTests`:
run RED against a missing server, go green once the server behaves; enabled
via `MEI_ACCEPTANCE_BASE_URL` (default `http://127.0.0.1:8024/v1`).

Standalone drivers live in `tools/` (authoritative copies; the
`local-model-bench/runner/probe_mei.py` mirrors `tools/probe_mei.py`):

| Tool | Purpose |
|---|---|
| `tools/probe_mei.py` | acceptance/parity/tooling gate (`probe_load`, `probe_mei`, `probe_coding`) |
| `tools/probe_diverging_chat.py` | patch-0005 evidence probe: 5-turn tool-calling transcript, run A = strict growth, run B diverges at turn 5 (`place_order` → `cancel_order`); records `cached_tokens`/`prefill_ms`/TTFT per request + deterministic transcript/schema/output checks (`--self-test` validates without a server) |
| `tools/probe_long_context.py` | chunked-prefill survival at 30K/80K |
| `tools/bench_mei.py` | full benchmark rows (short, tool, 45K-loaded fresh + reuse, 40K chat) with engine-reported tok/s, TTFT/prefill ms, allocator bytes; artifact-only output under `artifacts/` |
| `tools/gguf_meta.py` | GGUF header + tensor-name reader (`--check-mtp` reports MTP/Next-N head via `nextn_predict_layers` and `blk.*.nextn.*` tensors; `--tensors [filter]` lists names; handles GGUF v2 vs v3 layout difference) |
| `tools/llama_ceiling.py` | llama.cpp hardware-ceiling driver on port 8074; `--provenance-only` verifies the binary, GGUF header (arch, context >= 64K, MTP-head presence) and sha256 against the pinned official blob digest WITHOUT launching the server (safe under contention); a digest mismatch is FATAL |
| `tools/convert_mlx_quant.py` | Mei-owned reproducible source→MLX quant wrapper (`mlx_lm.convert` 0.31.3), enforces a 20 GiB free-disk floor, writes `<name>.provenance.json` (schema v1) only after success, never claims UD/GGUF equivalence, `--dry-run` plans without downloading |
| `tools/mei_disk_guard.py` | 20 GiB free-space floor before a server/measurement cycle starts; protects weights, artifacts, and recent-model caches from auto-cleanup |

## `local-model-bench` integration

### December 17, 2026 · Mei 1.1.15

We tested all five supported models individually on a 32 GiB M1 Max using
[Mei 1.1.15](https://github.com/tijs/mei/releases/tag/v1.1.15) (`81255c9`)
and the local-model-bench v9.15.0 tasks. The four MLX models used the signed
archive. Majorana used the signed installer payload with its bundled Metal
helper and the same GGUF as before. [View the charts and recordings](https://mei.computer/#benchmarks).

| Model | Household | Python | Mean task time | Text context |
| --- | ---: | ---: | ---: | ---: |
| Gemma 4 E4B | 7/12 | 1/3 | 45.1 s | 8,192 |
| Majorana 1 | 11/12 | 1 passed in 2 attempts | 231.6 s, household only | 8,192 |
| Inkling 2 Mini Mei vocabulary Q4 | 11/12 | 3/3 | 118.8 s | 16,384 |
| Groot | 12/12 | 3/3 | 49.5 s | 16,384 |
| Qwen4 35B-A3B JANGHT3.0 | 11/12 | 3/3 | 95.2 s | 16,384 |

Each held-out task counts once, including failures and timeouts. Means exclude
startup and include all 15 text tasks except where indicated. We used seed 17,
top-p 0.95 and temperature 1, with greedy decoding for Qwen4. The MLX profiles
disabled prompt reuse for comparison with December 13. Majorana used automatic
prefix reuse. These single trials measure the stated settings on one Mac.
They do not establish performance on 16 GB hardware or a general speed ranking.

- **Gemma** failed unseen checks for CSV conversion and reminder repair. **Groot** passed all 15 text tasks.
- **Majorana** reached the ten-minute limit on multipart capture. Its CSV solution passed all six checks in 426.7 seconds. The expense task hit the 180-second turn limit before submitting a script, stopping the Python suite. A separate reminder-repair diagnostic also hit the turn limit. We excluded that diagnostic from the chart and mean.
- **Inkling** failed the check for reusing a deleted source. We repeated the December 13 text settings with a fixed 16K context and a 512 MiB allocator pool. Mean time was 118.8 seconds per task, compared with 115.8 seconds on 0.32.0. Peak sampled process memory was 20.37 GiB.
- **Qwen4** passed eight tasks before completion intent hit the 180-second turn limit. We counted that failure and ran only the remaining three household tasks in a fresh process. A separate launch ran all three Python tasks using the same sampler, deadlines and graders. The local launcher selected Python alone after household coverage was complete. The mean includes all 15 unique attempts. The earlier 72.4-second mean came from a single uninterrupted run.

#### Why the Inkling times differ

Both 16K runs selected the optimized vocabulary-Q4 kernels. An earlier
December 17 run on 1.1.15 averaged 215.7 seconds. It explicitly set `--kv-spill-dir`, which
[excludes that optimization in 1.1.15](https://github.com/tijs/mei/blob/v1.1.15/Sources/MeiCore/InklingOptimization.swift#L79-L99).
On this Mac the default launch selects the optimized kernels. A startup
test with the same model showed that naming the default temporary directory
explicitly disabled them. Setting the allocator cache to zero alone left
them enabled.

| Text run | Task requests | Prompt tokens | Generated tokens | Prompt time | Generation time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.32.0, fixed 16K | 79 | 220,214 | 18,276 | 1,102 s | 632 s |
| 1.1.15, fixed 16K | 79 | 220,216 | 18,461 | 1,129 s | 650 s |
| 1.1.15, automatic context and explicit spill path | 79 | 220,220 | 18,164 | 1,315 s | 1,918 s |

These totals exclude startup and admission probes. None of the runs reused prompt
tokens. On 1.1.15, generation averaged 28.4 tokens per second at fixed 16K
and 9.5 in the earlier run. Both passed the same 14 tasks. The logs do
not establish how much each setting contributed or whether any request
needed SSD reads. The chart uses the 1.1.15 result at 16K.

#### Inkling with default settings · December 18, 2026

Does Inkling need a fixed 16K context to reach the speed in the chart?
On the same 32 GiB M1 Max, both signed releases reached 28.9 tokens/s
with automatic context sizing. Each ran the same 15 text tasks once.

| Mei and server settings | Mean task time | Generation | Peak sampled process memory |
| --- | ---: | ---: | ---: |
| 1.1.15, fixed 16K (chart) | 118.8 s | 28.4 tokens/s | 20.37 GiB |
| 1.1.15, defaults | 117.0 s | 28.9 tokens/s | 20.23 GiB |
| [1.2.0](https://github.com/tijs/mei/releases/tag/v1.2.0), defaults | 117.2 s | 28.9 tokens/s | 20.25 GiB |

We launched `mei --model inkling-2-mini-mei-q4` in a fresh home directory
for each release, adding only a local port and request logging. The client
kept the benchmark sampling settings. Mei selected the optimized Q4 kernels,
a 512 MiB allocator pool and a 49,152-token context limit. The longest
request including its reply used 5,988 tokens. These results do not measure
generation during SSD spill.

Generation speed divides all generated task tokens by total generation time,
excluding prompt processing and admission probes. The default runs generated
18,149 tokens in 627.8 seconds and 18,129 in 627.7 seconds, respectively.
All three runs passed 11 of 12 household tasks and all three Python tasks.
In both default runs, Inkling recognized that the source had been deleted
but repeated the old pickup code while explaining why it could no longer use it.

#### GiraffeBench

One Three.js generation per model at temperature zero and default reasoning
effort. A pass requires a visible canvas, at least 400 changed pixels across
the ten-frame capture and no browser errors. Camera movement counts.

| Model | Reply tokens used / available | Seconds | Observed result |
| --- | ---: | ---: | --- |
| Gemma | 2,427 / 16,334 | 53.5 | Static disconnected shapes, zero changed pixels |
| Majorana | 8,141 / 8,141 | 956.7 | Length limit before a complete page, no render or motion test |
| Inkling | 13,483 / 49,101 | 2,342.7 | Pass, spotted giraffe with a raised leg, 15,694 changed pixels |
| Groot | 13,335 / 67,541 | 1,246.9 | Blue canvas, one browser error at `THREE.Renderer` |
| Qwen4 | 5,088 / 32,712 | 324.3 | Pass, front-facing giraffe and orbiting camera, 14,078 changed pixels |

### Earlier Majorana 1 measurements

We ran the signed [Mei 1.1.11](https://github.com/tijs/mei/releases/tag/v1.1.11) and [Mei 1.1.10](https://github.com/tijs/mei/releases/tag/v1.1.10) packages with their bundled Mach helpers and [Majorana-1.gguf](https://huggingface.co/SyzygyResearch/Majorana-1-GGUF/tree/7da69d7a02d071572d62d180af196205fa15861b). The server used one slot and an 8,192-token context. These measurements do not establish physical 16 GB fit or general tool compatibility.

- **Household on 1.1.11 — 11/12.** With the same weights, sampling settings and deadlines, grounded retrieval, isolation and completion intent now passed. Only multipart capture reached the 600-second limit. Mean time fell 43.8% to 233.8 seconds including that timeout. The helper reused 2,048 prompt tokens on 71 of 75 completed requests. All 66 replies available in both runs matched in reasoning, output, tool arguments and token counts after excluding random tool call IDs. The extra passes reflect finishing within the deadline. The other models’ means cover all 15 tasks.
- **Household on 1.1.10 — 8/12.** At temperature 1, top-p 0.95 and top-k 64, multipart capture, grounded retrieval, isolation and completion intent reached the 600-second task limit. The 416.3-second mean includes all four timeouts and excludes startup.
- **Python on 1.1.11 — incomplete.** At temperature 1, Majorana passed all six CSV checks in 464.2 seconds, including the final reply and tests on unseen inputs. The expense task hit the 180-second turn limit before submitting a script. The suite stopped before the third task. Neither task recorded a cache hit on a completed request. The script runner returned different timing, memory and sandbox metadata between versions, changing the prompts even with a fixed seed. We can’t attribute the CSV pass to the release.
- **Python on 1.1.10 — incomplete.** At temperature 1 the CSV script passed visible and hidden checks, but the final reply missed the 480-second task deadline. The expense task then reached the 180-second turn limit, stopping the suite. A separate greedy run reached the same turn limit on the first task. Neither run yielded a three-task score.
- **GiraffeBench on 1.1.10 — incomplete generation.** The 51-token prompt left 8,141 tokens for reasoning and output. Majorana used the full allowance in 959.8 seconds and stopped before returning a complete page. There was no render or motion test.

## Methodology

- **Never compare MTP against no-MTP.** `tools/gguf_meta.py --check-mtp`
  hygiene is applied before any llama.cpp/GGUF ceiling comparison: GGUF
  references (e.g. `unsloth/Qwen3.8-27B-GGUF` UD-Q5_K_M) often carry an
  MTP/Next-N head — compare without `--spec-type` and do not claim
  GGUF-UD equivalence for plain MLX 4-bit rows.
- **A/B in the same suite.** GGUF vs MLX and env-gate-on/off rows are run in
  the same suite (3 repeats where reported) before drawing a conclusion, e.g.
  `VMLX_FUSED_GATE_UP_CACHE_LIMIT_BYTES=0` lifts 30k decode (Ornith 47.5→50.3
  t/s; Gemma 4 ~7.4→21.2 t/s). The env gate is carried by the bench launcher
  env, NOT a Mei source default.
- **Explicit memory limits.** Pinned `--memory-limit-bytes` above the working
  set; record peak allocator bytes, not only t/s.
- **SSM re-derive A/B.** The ~1x-prefill-at-turn-end re-derive pass can be
  turned off with `--ssm-rederive false` for A/B rows; name the mode in the
  row.
- **Disk floor.** A measurement cycle starts only if the 20 GiB floor is met.
- **Clean Mk. 2 evidence:** every artifact note is dated, names repeats,
  names ports, names the model/checkpoint revision, and cites exact tool
  invocation.

## Evidence conventions

Evidence artifacts live under `artifacts/` and are **never rewritten** —
historical benchmark notes and rows are preserved even after a model is
removed from the active lineup (e.g. the former `Ornith-1.5-9B` proxy). Each
benchmark run:

- records the provenance block (binary, metallib, checkpoint revision, quant
  recipe, GGUF blob digest where applicable) **before** any measurement row
- notes the hardware (Sulaco = 32 GB Apple M1 Max unless stated otherwise)
- reports engine-reported tok/s plus TTFT/prefill ms and allocator peak bytes
- labels env-gated settings explicitly (which env variables are the perf
  path vs Mei source defaults)
- cites the relevant artifact file(s) next to any speed/load claim

Cached `mei-models/` and runtime state (build dir, `kv-cache`) are transient
and never part of the evidence; only the dated artifact notes and
`configs/model-lineup.json` are authoritative for what was measured.