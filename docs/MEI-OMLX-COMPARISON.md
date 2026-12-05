# Mei and oMLX response times

The website shows a December 2, 2026 snapshot on a Mac Studio with a
24-core M1 Max GPU and 32 GiB of unified memory. The comparison used local
Mei builds identified below and [oMLX 0.8.4](https://github.com/jundot/omlx/releases/tag/v0.8.4).

Each model was already loaded. Each engine served one raw text completion at a
time, with prompt reuse off and greedy sampling. The two launch orders were
Mei then oMLX and oMLX then Mei. Each engine served three measured requests
in each order. The chart takes the median of those six HTTP response times
per engine and model, including prefill and generation.

| Model | Input tokens | Output tokens | Mei build SHA-256 prefix | Mei median | oMLX median | Exact replies |
|---|---:|---:|---|---:|---:|---:|
| Groot 19B-A3B | 2,049 | 512 | `ef7ef3d27b0c` | 12.42 s | 22.63 s | 6/6 |
| Qwen3.6 35B-A3B, 4-bit text | 2,049 | 512 | `79da22d454df` | 9.52 s | 10.10 s | 6/6 |
| Qwen3.6 35B-A3B, 3-bit text | 2,049 | 512 | `79da22d454df` | 9.71 s | 10.30 s | 0/6 |
| Ornith 1.5 35B-A3B | 2,049 | 512 | `79da22d454df` | 9.49 s | 10.09 s | 0/6 |
| Inkling 2 Mini, original | 2,048 | 512 | `07fcca8b448e` | 24.94 s | 15.08 s | 6/6 |
| Inkling 2 Mini, vocabulary Q4 | 2,048 | 512 | `07fcca8b448e` | 20.21 s | 14.36 s | 6/6 |

Every request returned the complete requested count from 1 through 100 before
reaching the 512-token limit. The Qwen 3-bit and Ornith replies differed in the
continuation after the list. An exact reply matches the entire response,
its finish reason and token counts.

The original Inkling oMLX profile uses renamed tensor headers with the same
tensor payloads and a 256-token prefill cap. Both oMLX Inkling profiles use
DSpark. On vocabulary Q4, the Mei profile converts five BF16 attention
projections per layer to affine 8-bit at load, while oMLX retains BF16 for the
matching fused inputs. Those settings are part of the tested profiles.
