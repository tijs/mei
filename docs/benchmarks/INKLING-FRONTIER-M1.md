# Inkling frontier: M1 Max decision record, 2026-12-06

**No release.** On the 32 GiB M1 Max, two ways of processing the same selected pages preserved the tested outputs. Neither justified changing Mei 0.27.0. All candidate changes are on isolated research branches; no public dependency pin, named profile, package, tag or Homebrew formula changed.

## What the long requests established

The vocabulary-Q4 controls used 24 cold pages or full history. Both passed the short resident and over-cap probes and all eight long requests (36K and 49K prefix fixtures). The longer entry extends a 36K prefix. It is not a cold prefill from zero.

| Test | Result | Decision |
|---|---|---|
| P1/P2: score and rank on Metal while CPU selects | 14 focused native tests; 4/4 live requests matched release. 32 first-decision and 16 periodic shadow reports; no mismatches logged. | Correct on tested histories; proceed to active A/B. The first run without diagnostic mirroring is *not* counted. |
| P3/P4: Metal returns compact ranked IDs | Same binary in CPU/Metal then Metal/CPU order. 48/48 requests matched; ten measured warm requests per mode per length. Warm wall reductions by pair: 36K **+0.11%, +0.69%**; 49K **−0.51%, +1.01%**. | Did not meet ≥5% repeatable reduction. Keep CPU. No claim about per-kernel time, first visible token, or all possible workloads. |
| P5: group selected far pages in native precision; unchanged CPU selector | Four slots, at most 16 MiB per staging slab; absolute positions and native near tail preserved. 16 focused tests passed, including fork/interrupted consumer isolation, rollover, byte ledger and M1 byte parity. Live gather activation confirmed; 4/4 matched B0. | Warm single-sample screen vs released B0: 36K **+1.04%**, 49K **−4.87%**. Stop before balanced P5 timing. Not proof of a slowdown; not a reason to promote. |

Positive percentages mean a reduction in full-request wall time at fixed output. Neither change reduces the bytes on disk; both still read roughly 0.87 GB per output token on these workloads. Compression is a separate **quality-changing** experiment, not a free extension of selector parity.

## Follow-up: cartridge decision

The [native cartridge receipt](../../scripts/experiments/inkling-frontier/cartridge-result.json) and [31-step ledger](../plans/INKLING-FRONTIER-LEDGER.md) supersede the open cartridge statuses in the initial checkpoint below. On all four prompts (87–158 saved tokens), **every same-prefix RAM and file restore** matched its split-prefill control through eight full-vocabulary logit vectors and the complete greedy continuation. Different raw chunking was *not* numerically neutral: none of the 32 compared logit vectors matched the single-chunk C1 payload bit-for-bit. The edited prompt produced a 77-ID rather than 73-ID continuation, though both ended with `coral`.

For changed-prefix reuse, matching only the printed answer would have produced five false positives. At replay lengths 64/32/16/8/4 the first-step maximum logit differences were 6.71/14.40/16.17/15.73/14.62. The greedy traces first diverged at zero-based indices 25/23/23/23/23. **Reject arbitrary splicing; use fresh prefill after edits.** On an unchanged prefix, warm file and RAM mounts saved median 1.27–2.13 seconds through the first generated ID vs raw split prefill. All 80 paired comparisons favored restore; standalone creation amortized at two uses. These are process-local microbenchmarks using 21–35 MB payloads, not cold-device or API measurements against the shipping aligned cache. Retain the normal exact-prefix policy; no changed-prefix capability enters R1.

## Follow-up: draft, weights, steering and compressed paging

- **No release candidate at this decision point.** The [execution ledger](../plans/INKLING-FRONTIER-LEDGER.md) is authoritative over the initial checkpoint below. No combination or context extension is enabled.
- **Steering:** Positive LoopCD settings did not rescue the high-budget coding case. All arms passed math and tool use. The 0.2 arm used the entire prose budget without producing a story. Retain the stock policy; no request-scoped intervention.
- **Weights and draft:** The official packed experts and a BF16 upcast are not an independent high-precision Core. Independent Python target/sidecar proposals exist; the first clean native probe stopped under memory pressure before it could be compared. A model that builds has not necessarily fit this host.
- **Paging:** Independent int8 summaries cut index bytes by at least 74.27% but changed selected pages. The [fixed-output timing admission](../../scripts/experiments/inkling-frontier/paging/timing-admission-result.json) fails on the 36K warm completion at identical output length and byte count. Both arms still retrieved the two expected numbers. This rules out the existing fixed-output comparison, **not** approximate retrieval or all possible performance gains. The cold capture, which read an extra page for diagnostics, was excluded. Four-leader sharing displaced 11 more slots across eight visits. Measured U3 files saved 40.2% vs native but only 6.7% vs Q4, with higher reconstruction error. These are warm-file measurements, not live compressed serving results.

## Other gates at the initial checkpoint

- **C1 passed:** four fresh native processes using the exact Q4 tokenizer returned `coral`, `amber`, `amber`, `coral` for whole, slice, near-twin and edited-prefix reads. Completions took 40, 57, 71 and 73 tokens. Each receipt records all 48 visit offsets, greedy IDs and the first eight vocabulary logit vectors. The first probe had an invalid test-only quantized embedding load; the next stopped inside reasoning at eight tokens. Neither failed attempt measures mount quality. **C2–C4 are open:** no cartridge mount, changed-prefix splice or amortization result.
- **Q1 blocked before the numerical oracle:** all 24 Core expert matrices of the audited publisher donor were already packed. No genuine BF16 reference logits or higher-precision Core were established. Do not generate Q2–Q4 by widening those weights.
- **D1 partial:** authenticated all 81 BF16 sidecar tensors and the target/tap/selector contract. No independent full proposal vectors, loaded proposal parity, or KV-window measurement yet. **D2–D5 are not qualified or enabled.** DSpark is not this sidecar.
- **P8/P9 partial:** four scalar codec tests cover packed far values and expansion, not actual held-out K/V quality, a persistent format or live SSD savings. **P6/P7/P10, F1–F3 and S1/S2 are open.** No new page budget, context cap, fusion, LoopCD result or steering policy is claimed.
- **R1/R2 did not run.** C1 is a test oracle, not a user-facing capability. If a later lane qualifies, cherry-pick only that lane, resolve a clean public backend pin, run the packaged multi-profile and Qwen gates, and then follow the release runbook. Do not tag this research build.

## Reproduction and receipts

See the [campaign runner and replay instructions](../../scripts/experiments/inkling-frontier/README.md) and [full gate definitions](../plans/INKLING-FRONTIER.md). Small evidence records: [release controls](../../scripts/experiments/inkling-frontier/release-control-result.json), [shadow](../../scripts/experiments/inkling-frontier/shadow-result.json), [balanced selector](../../scripts/experiments/inkling-frontier/balanced-result.json), [gather](../../scripts/experiments/inkling-frontier/gather-result.json), and [cold attribution](../../scripts/experiments/inkling-frontier/cold-result.json). These name the immutable receipt directories and SHA-256 values. Full traces, model weights and local test binaries stay outside git.
