# Mei 0.24.0

Mei uses selective SSD reads by default for the verified `inkling-2-mini-mei-q4` bundle on a 32 GiB M1 Max when active KV spills to the startup volume. During generation, the SSD-backed attention includes the first and recent pages and can select up to 24 other cold pages for the current query. Prompt prefill reads the full history. The automatic context cap is 49,152 total tokens.

The first eligible launch checks the model files against the curated manifest. Later launches reuse that check while the files are unchanged. The effective policy is visible as `activeKVSpill.decodeMode` and `activeKVSpill.coldPageBudget` in `/v1/mei/status`.

```sh
export VMLX_INKLING_SPILL_COLD_PAGES=0
mei --model inkling-2-mini-mei-q4
```

This explicit setting uses full-history SSD reads. The spill directory can be set with `--kv-spill-dir`.

## Qualification

- Screening at 49,152 total tokens showed 1.60× decode speed and 44.7% fewer logical SSD bytes per output token. Both modes got seven of eight keyed outcomes right.
- Both modes got 76 of 84 paired held-out retrievals right. Selective reads introduced zero misses on cases full history passed. The one-sided 95% case-level lower bound on the paired success difference was −3.5 percentage points. The retrieval scenarios used 14 shared-prefix dossiers. A sensitivity check treating each dossier as one observation gave a wider lower bound of −19.3 percentage points.

- Both modes passed all seven coding tasks and all seven two-turn tool workflows. Across all 105 observations, both got 97 right. Grouping each related tool workflow as one observation, the one-sided 95% lower bound was −3.0 percentage points against a −5-point qualification gate.

## Measured speed

These are medians from ten warm requests per mode at each context length. Two pairs of server launches reversed the order of full history and selective reads.

| Prefix tokens | Full history, tokens/s | Selective reads, tokens/s | Speedup | Logical SSD reads per output token |
|---:|---:|---:|---:|---:|
| 36,864 | 2.15 | 2.71 | 1.26× | 27.8% fewer |
| 49,024 | 1.62 | 2.59 | 1.60× | 44.7% fewer |

At the longer prefix, each request completed exactly 49,152 total tokens. Packaged streaming reached the first streamed token in a warm median of 7067 ms with full history and 5277 ms with selective reads. The resident control returned identical output and went from 680 ms to 682 ms at the median. The balanced run kept swap flat or decreasing.

The packaged binary also passed the named default and override, warm-prefix extension and fork, buffered and streamed chat, context rejection, cancellation, low disk space, and I/O recovery checks. An external spill volume kept full-history reads by default.
