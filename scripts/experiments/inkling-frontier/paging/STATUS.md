# Paging checkpoint

| Gate | State |
| --- | --- |
| P6 | Private release build passed. Outward encoding and score tests passed in the scalar reference. First guarded live launch was rejected under host contention. A fresh launch is queued. |
| P7 | Derived four leaders from the checkpoint and tested the map and a deterministic follower-page displacement. Actual activation and held-out retrieval have not been established. |
| P8 | Native/rotated-key/Q4-value reference, asymmetric geometry and native byte reconciliation passed scalar checks. Numeric capture is queued after the P6 live screen. |
| P9 | Existing U3 pack and Q4 expansion fixtures passed. The reference isolates U3 loss from the Q4 and native value controls. The 36K ledger projects 548,405,248 decode bytes/token with native keys and U3 values versus 872,415,232 native. The projected 37.14% reduction excludes expansion cost and is not a measured format result. |
| P10 | The geometry worksheet covers 64K, 128K and 256K. Live tests beyond the established cap depend on standalone 49K acceptance. There is no qualifying combination or context extension. |

Five paging reference tests, four existing codec tests and ten native Swift outward-summary fixtures passed. The [build receipt](build-observed.json) records the exact executable, release backend base, dependency lock and compiler log. The [B0 receipt](baseline-observed.json) separates measured native reads and bytes written from compressed-format estimates.

The guard rejected the first scalar, candidate and capture entries with `Unmanaged build or model process already owns host`. No candidate request started on that attempt. These three guard receipts are in `paging-private/{scalar,int8,capture}.log`. The guarded scalar retry passed. The guarded model retry uses the same host lock and waits for active campaign work. The separate `*-r2.log` files retain its results. This is external scheduling contention, not evidence of a candidate regression.
