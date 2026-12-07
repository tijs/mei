# Paging checkpoint

**Final disposition (2026-12-07).** The entries below are historical. See the [31-step ledger](../../../../docs/plans/INKLING-FRONTIER-LEDGER.md), [fixed-history KL](fixed-history-result.json), [paired held-out quality](heldout-result.json), [real file sizes](far-file-result.json) and [timing admission](timing-admission-result.json). No paging variant advanced to production.

| Gate | State |
| --- | --- |
| P6 | Private release build, scalar tests and guarded live smoke passed. Four expected answers retrieved. Release continuations diverged on both 36K requests after the required answer. Model KL and held-out gates remain open. |
| P7 | Derived four leaders from the checkpoint and tested the map and a deterministic follower-page displacement. Live activation and held-out retrieval remain open. |
| P8 | Native/rotated-key/Q4-value reference, asymmetric geometry and native byte reconciliation passed scalar checks. The guarded 36K numeric capture and replay passed. |
| P9 | Existing U3 pack and Q4 expansion fixtures passed. The reference isolates U3 loss from the Q4 and native value controls. The 36K ledger projects 548,405,248 decode bytes/token with native keys and U3 values versus 872,415,232 native. The 37.14% projection covers SSD reads. Live format and expansion cost measurements remain open. |
| P10 | The geometry worksheet covers 64K, 128K and 256K. Live tests beyond the established cap depend on standalone 49K acceptance. Combined and extended runs remain gated. |

Five paging reference tests, four existing codec tests and ten native Swift outward-summary fixtures passed. The [build receipt](build-observed.json) records the exact executable, release backend base, dependency lock and compiler log. The [B0 receipt](baseline-observed.json) separates measured native reads and bytes written from compressed-format estimates.

The guard rejected the first scalar, candidate and capture entries with `Unmanaged build or model process already owns host`. The guard denied launch before model startup. These three guard receipts are in `paging-private/{scalar,int8,capture}.log`. The guarded scalar and candidate retries passed. The guarded float capture and replay completed. The separate `*-r2.log` files retain its results. The guard reported campaign scheduling contention.

The [P6 live receipt](int8-observed.json) shows 607,104 bytes at 36K and 792,608 at 49K across all eight active visits. Both lengths reduce the tracked index bytes by 74.37% versus the release calculation. Decode SSD bytes per token matched the control on all four requests. The single warm sample at each length took 4.46% longer at 36K and 2.25% longer at 49K. Balanced measurement and held-out qualification remain open.

The [36K capture receipt](capture-observed.json) covers the first selectable query at all eight global visits. Int8 changed three of the 192 selected cold-page slots. Sharing four leaders changed eleven additional slots versus independent int8, with five changes at visit 35. Both known fact pages stayed selected in every variant and every visit. On captured page 1, the worst query-head output RMSE was 0.090 for Q4 values and 0.638 for U3 values against native values. This was page-local attention. Held-out retrieval, model KL, and live compressed SSD performance remain separate gates.
