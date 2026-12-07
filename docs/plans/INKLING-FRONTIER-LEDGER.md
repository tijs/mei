# Inkling frontier execution ledger

One row per [gate](INKLING-FRONTIER.md). Published stable remains 0.27.0; research commits and passed tests are not release approval. [First campaign evidence](../benchmarks/INKLING-FRONTIER-M1.md).

| ID | Status / next action |
|---|---|
| B0 | Passed: 0.27.0 B0 controls |
| P1 | Implemented: 14 focused tests; live CPU oracle |
| P2 | Passed: 0 logged ranking mismatches |
| P3 | Implemented, research only: active parity tested; no promotion |
| P4 | Rejected: balanced speed below threshold |
| P5 | Rejected for promotion: exact gather; single-sample screen stopped |
| P6 | Approximate. All four smoke answers correct; minimum 74.27% fewer index bytes. Not admitted to fixed-output timing: on the 36K warm request, capture/float matched release but int8 chose a different continuation at identical prompt, budget, 48 tokens, prefix reuse and SSD reads. [Timing witness](../../scripts/experiments/inkling-frontier/paging/timing-admission-result.json). [Fixed-history KL](../../scripts/experiments/inkling-frontier/paging/fixed-history-result.json): across 19 + 15 predictions at 36K/49K, no top-1 changes; max KL 0.01326/0.01736 nats. [All 105 held-out pairs completed](../../scripts/experiments/inkling-frontier/paging/heldout-result.json): 76/84 retrieval, 7/7 coding and 14/14 tool turns for **both** arms. Zero critical losses. Primary 95% lower bound −3.01 pp, dossier-cluster sensitivity −10.15 pp. Paired quality passed; matched-output timing was **not** admitted. Research only. |
| P7 | Replay on all eight global visits: 11 of 192 slots changed by sharing four leaders vs independent int8; five at visit 35. Both known fact pages survived. Replay only; do not combine this unqualified sharing policy with P6 or raise the cap. |
| P8 | Fixed-page codec reference and real eight-visit replay complete. On captured page 1, worst head attention-output RMSE vs native was 0.090 for Q4 and 0.638 for U3. This is page-local attention, not full-model KL. [Captured controls](../../scripts/experiments/inkling-frontier/paging/capture-observed.json). |
| P9 | Authenticated real-file trial: native keys and the same page IDs; 8/8 visits round-tripped. U3 files saved 40.2% vs native but only 6.7% vs Q4, below the 10% scarce-resource gate **relative to Q4**. P5 not promoted; no live SSD savings or retrieval qualification. [File-byte receipt](../../scripts/experiments/inkling-frontier/paging/far-file-result.json). |
| P10 | Capacity estimates only. No context increase before the 49K retrieval/resource gate. |
| Q1 | Blocked: pinned publisher Core is lossy; the BF16 GGUF is an upcast, not an independent oracle. See [donor audit](../../scripts/experiments/inkling-frontier/expert/README.md). |
| Q2 | Blocked by Q1: no high-precision Core donor; no pack built. |
| Q3 | Blocked by Q1/Q2: no genuine unrotated higher-precision twin. |
| Q4 | Blocked by Q2: no valid candidate/control pair to grade. |
| D1 | Independent trained-weight proposals obtained. Both native co-resident attempts stopped for sustained warning pressure (100.29 and 103.01 s). The [sequential retry](../../scripts/experiments/inkling-frontier/draft/native-sequential-pressure.json) completed target capture and ordinary forward, but did not finish loading the BF16 sidecar. No co-resident numerical or serving pass. Releasing the Core but retaining the real Q4 tables allowed the [numerical diagnostic](../../scripts/experiments/inkling-frontier/draft/native-vocab-only-result.json) to finish. Visit 5 was bit-identical; visit 23 diverged at two prompt positions. Anchor and first proposal matched, **6/7 proposals differed**. Reject native parity as well as co-resident fit; do not enable D2. |
| D2 | Stopped at D1; native transaction/next-logit parity not qualified; scalar fixture shows cursor-only rollback drops required history. Depends on D1. |
| D3 | Blocked by D2; no serving hookup or qualified dense request path. |
| D4 | Blocked by D3; no qualified mixed-precision body or verification batch. |
| D5 | Blocked by D2 and sparse-policy qualification; no draft+paging result. |
| F1 | Standalone GPU screen complete: sorted full-table native output equaled unsorted on 32/32 actual projection shapes, but sorting was faster on only 7/32. No broad sort specialization, no full-request gain established. [Metal receipt](../../scripts/experiments/inkling-frontier/expert/metal-result.json). |
| F2 | Blocked by D2: no speculative K/V+convolution parity result. |
| F3 | Blocked by D3: no uninterrupted graph result or request-level speed measurement. |
| C1 | Passed: all four native cold attributions |
| C2 | Passed for unchanged prefixes at matching chunk boundaries: all 12 RAM/file restores matched 8 logit vectors and every greedy ID. Both rejection/isolation unit tests passed. Not a guarantee across different prefill chunking. [Native receipts](../../scripts/experiments/inkling-frontier/cartridge-result.json). |
| C3 | Rejected: changed-prefix splice diverged from matched raw at **all five** tails (64/32/16/8/4); first different greedy ID at index 25 or 23, despite identical final visible answers. Re-prefill after edits. |
| C4 | Same-prefix warm economics measured: two uses to amortize standalone build, RAM and warm file, on all four short prompts. C3 failed; do not integrate arbitrary splicing or combine it with paging. Retain the shipping exact-prefix policy. |
| S1 | Calibration complete; no promotion. Stock/zero had identical choices. All four arms passed math and tool round trip, all exhausted the coding budget. Prose: stock/zero 1,071 words, 0.15 produced 854, 0.2 produced none within budget. [Four-arm receipt](../../scripts/experiments/inkling-frontier/steering/calibration-result.json). |
| S2 | Stopped by S1: no useful positive setting qualified, so no dense/draft/mount steering policy or API. |
| R1 | Not admitted. Same-prefix restore passed, but C3 failed and C4 calls for retaining existing exact-prefix serving. P6 failed the matched-output timing admission; no production backend pin. |
| R2 | Not admitted without R1. The released 0.27.0 control was exercised; no new archive, tag, or tap update. |
