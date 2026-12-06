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
| P6 | Assigned: paging lane; not qualified |
| P7 | Assigned: paging lane; not qualified |
| P8 | Assigned: paging lane; not qualified |
| P9 | Assigned: paging lane; not qualified |
| P10 | Assigned: paging lane; not qualified |
| Q1 | Blocked: pinned publisher Core is lossy; the BF16 GGUF is an upcast, not an independent oracle. See [donor audit](../../scripts/experiments/inkling-frontier/expert/README.md). |
| Q2 | Blocked by Q1: no high-precision Core donor; no pack built. |
| Q3 | Blocked by Q1/Q2: no genuine unrotated higher-precision twin. |
| Q4 | Blocked by Q2: no valid candidate/control pair to grade. |
| D1 | Assigned: drafter lane; not qualified |
| D2 | Assigned: drafter lane; not qualified |
| D3 | Assigned: drafter lane; not qualified |
| D4 | Assigned: drafter lane; not qualified |
| D5 | Assigned: drafter lane; not qualified |
| F1 | In progress: scalar packed/dense oracle matches on 1,280 rows; M1 projection benchmark still required. |
| F2 | Assigned: drafter lane; not qualified |
| F3 | Assigned: drafter lane; not qualified |
| C1 | Passed: all four native cold attributions |
| C2 | Implemented on research branch: integrity, immutable publish and per-visit restore. Both native integrity/cancellation tests passed; Q4 parity pending. |
| C3 | Implemented for research: changed-prefix splice against matched chunked raw control at tail lengths 64, 32, 16, 8, 4. Awaiting live comparison. |
| C4 | Implemented measurement: build, mount and alternating raw/RAM/file first-ID trials. Awaiting measurements. |
| S1 | Assigned: steering lane; not qualified |
| S2 | Assigned: steering lane; not qualified |
| R1 | Waiting: at least one capability must qualify |
| R2 | Waiting: reviewed production pin, packaged multi-model tests |
