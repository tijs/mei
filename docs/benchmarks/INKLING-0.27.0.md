# Inkling on Mei 0.27.0 vs 0.26.0

Both macOS ARM64 release archives were tested serially on one 32 GiB M1 Max. Each arrow is **0.26.0 → 0.27.0**. This measures inference, not model loading, and is not a test of a physical 16 GB machine.

## Three shipping profiles

Each row is the median across three greedy requests in one warmed server: a cold prefix, the same prefix with a changed final question, and an early edit with a different correct answer. The 2,031-token retrieval prompt asks for OAK’s code with OAKS as a distractor. Cache is off here. The 320-token output allowance is a maximum, not a requirement. First visible token excludes all reasoning; decode rate includes reasoning. Peak is the sampled process footprint across the launch and requests, not system-wide memory. These are small paired observations, not confidence intervals.

| Profile | First visible token (s) | Decode (tokens/s) | Peak (GiB) | Exact visible answers (of 3) |
|---|---:|---:|---:|---:|
| VisualInference 2-bit | 38.77 → 36.40 | 17.93 → 20.63 | 10.20 → 10.16 | 3 → 3 |
| Mei vocabulary Q4 | 15.36 → 15.45 | 24.81 → 24.82 | 19.36 → 19.36 | 3 → 3 |
| Original mixed precision | 16.96 → 16.46 | 20.97 → 20.75 | 22.08 → 21.99 | 3 → 3 |

All nine graded responses matched between packages in visible text, reasoning text, finish reason, and completion-token count. In the separate 128-token timing fixture, **none** of the nine requests returned a visible answer on either package. Those runs are not retrieval passes.

## Near-window and repeated-prefix tests

- Compact, 3,670 input tokens, cache off: median first **visible** token 66.00 → 61.80 s, with all three answers correct in both versions.
- Q4, 8,192-token context, 5,361-token input, `--cache-mode memory` on **both** packages: the shared request reused 0 → 1,024 tokens. First streamed token 31.06 → 25.63 s; first visible answer 36.67 → 31.28 s. Cold and early-edit requests reused zero tokens. Peak process memory 19.41 → 19.60 GiB. This is a cache-hit latency win, not a general Q4 decode speedup.
- The compact default and opt-in cache eligibility remain hardware-scoped. The 16 GB fit estimate reserves 4 GiB for macOS/apps and 1 GiB for uncertainty. Nothing here increases the context limit or qualifies additional defaults on a 16 GB Mac.

## Verification

- The exact package passed the compact live tool, streaming, code, prior-turn retrieval, and cancellation-recovery probes. The unrelated Qwen acceptance class passed all 10 tests, plus 13 API probes. Offline XCTest: 563 tests, 4 skipped, zero failures; Swift Testing: 15 passed. Packaging: 34 checks passed.
- Per-case input SHA-256, token counts, cache hits, correctness, first streamed and visible token times, decode rate, wall time, process peak, swap growth, and both executable identities: [paired measurements](inkling-0.27.0.json).
- No GiraffeBench, household-task, or Python-task score from 0.26.0 has been relabeled as a 0.27.0 result. The historical benchmark and this release comparison measure different workloads.

## Experiments not shipped

- A faster 24-token compact prefill chunk changed two of three greedy traces. Q4’s compiled residual showed no consistent prefill advantage.
- Relocated whole-file and sliced KV did not demonstrate reliable attribution. The raw reference also failed, so the trial cannot attribute failure solely to relocation.
- Two native GPU kernel tests passed, but the native GGUF engine matched the reference argmax at only 1/22 positions. The checksummed healed FF1024 donor emitted punctuation instead of the requested code. No conclusion about intrinsic model quality follows from a failed engine reference.
- The experimental Q4 drafter attached and accepted 231 of 287 proposed tokens on three short raw completions. Median reported decode rose from 36.57 to 47.53 tokens/s, but all three completion texts matched the non-speculative control, neither arm passed the exact-answer oracle, and the cold request took 7.93 rather than 4.33 s. This does not qualify lossless chat decoding. Compact has no qualified drafter under its 16 GB reserve.
- At 49,053 input tokens on internal SSD, 16 versus 24 selected cold pages read 576.32 versus 832.32 MiB/output token and decoded at 3.40 versus 2.60 tokens/s. Both configurations retrieved the current code on both measured repeats after warmup. This used the released 0.26.0 controller, one history and one seed; it is a useful candidate for a broader retrieval trial, not grounds to lower the shipping default of 24.
