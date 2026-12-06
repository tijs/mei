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
| P6 | Live smoke passed: 4/4 correct, every global visit compact, minimum 74.27% fewer index bytes; both 36K completions differed, so this is not exact. [Receipt](../../scripts/experiments/inkling-frontier/paging/smoke-result.json). Held-out, fixed-history KL and balanced timing remain separate. See [paging](../../scripts/experiments/inkling-frontier/paging/README.md). |
| P7 | Replay mapped repeated visits to four leaders. A shared leader can lose a selected page; no live accuracy or ownership gate. |
| P8 | Fixed-page codec oracle and native/key-only/value-only/joint replay implemented; measured multi-page KL and live format not qualified. |
| P9 | Versioned research file rejects wrong visit/owner/geometry and matches scalar Q4→U3 expansion. No measured live SSD savings. |
| P10 | Capacity estimates only. No context increase before the 49K retrieval/resource gate. |
| Q1 | Blocked: pinned publisher Core is lossy; the BF16 GGUF is an upcast, not an independent oracle. See [donor audit](../../scripts/experiments/inkling-frontier/expert/README.md). |
| Q2 | Blocked by Q1: no high-precision Core donor; no pack built. |
| Q3 | Blocked by Q1/Q2: no genuine unrotated higher-precision twin. |
| Q4 | Blocked by Q2: no valid candidate/control pair to grade. |
| D1 | Partial: authenticated BF16 draft, selector/window oracles and [independent full-weight target + draft result](../../scripts/experiments/inkling-frontier/draft/target-reference-result.json). The two embedding conventions produced different seven-ID proposals. Native parity is still required against the predeclared raw-table reference. See [draft](../../scripts/experiments/inkling-frontier/draft/README.md). |
| D2 | Native transaction/next-logit gate open; scalar fixture shows cursor-only rollback drops required history. Depends on D1. |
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
| S1 | Stock and zero matched choices and token counts on math, code, prose and tools (including follow-up). Both exhausted the 16,384-token coding budget. Positive-arm quality remains open. See [steering](../../scripts/experiments/inkling-frontier/steering/README.md). |
| S2 | Waiting on a useful positive S1 result for dense; D3 for draft, C2 already demonstrated same-prefix restore for mount testing. No request-scoped policy enabled. |
| R1 | Waiting: at least one capability must qualify |
| R2 | Waiting: reviewed production pin, packaged multi-model tests |
