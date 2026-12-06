# Mei and oMLX response times

On December 6, 2026, we compared the published [Mei 0.27.0](https://github.com/tijs/mei/releases/tag/v0.27.0) arm64 binary and [oMLX 0.8.5](https://github.com/jundot/omlx/releases/tag/v0.8.5) CPython 3.12 wheel on a Mac Studio with a 24-core M1 Max GPU and 32 GiB of unified memory. The website plots **time to receive the full HTTP response**, including prefill and generation. Lower is faster.

| Model | Input tokens | Output tokens | Mei median | oMLX median | Exact replies |
|---|---:|---:|---:|---:|---:|
| Groot 19B-A3B | 2,049 | 512 | 12.06 s | 22.58 s | 6/6 |
| Qwen3.6 35B-A3B, 4-bit text | 2,049 | 512 | 9.48 s | 10.09 s | 6/6 |
| Qwen3.6 35B-A3B, 3-bit text | 2,049 | 512 | 9.68 s | 10.30 s | 0/6 |
| Ornith 1.5 35B-A3B | 2,049 | 512 | 9.49 s | 10.05 s | 0/6 |
| Inkling 2 Mini, original | 2,048 | 512 | 33.71 s | 13.73 s | 6/6 |
| Inkling 2 Mini, vocabulary Q4 | 2,048 | 512 | 26.67 s | 12.99 s | 6/6 |

## What was timed

- One engine and one request at a time, with an 8,192-token context cap. Each server loaded its model and served an untimed 8-token warmup before measurement. Startup, time to first token, streaming and cached-prefix performance are **not** what this chart measures.
- The same raw `/v1/completions` prompt on both engines: `" hello"` repeated 2,031 times, then `"\n\nList the integers from 1 to 100, separated by commas:\n"`. Greedy sampling (`temperature: 0`, `top_k: 1`, `top_p: 1`), neutral penalties, `max_tokens: 512`, no streaming. Mei used `--cache-mode off`; oMLX used `--no-cache`.
- For each model: launch Mei, then oMLX; repeat in the opposite order, restarting even between the two oMLX launches. Each launch served three timed requests. The plotted median is the mean of the middle two of six wall-clock times, **not** a median of launch medians.
- Every measured response contained the complete requested count from 1 through 100 and ended at the token limit. “Exact replies” compares the entire text, finish reason and token counts for corresponding requests, including the continuation after 100.

## Tested profiles

Mei used its automatic model profiles. oMLX used MLX 0.32.5 and a single-request scheduler. Groot used shard filename aliases and sequential weight loading on oMLX. Both oMLX Inkling profiles used the DSpark drafter; original Inkling used renamed tensor headers with unchanged payloads, sequential weight loading and a 256-token prefill cap. On vocabulary Q4, Mei converts five BF16 attention projections per layer to affine 8-bit at load, while oMLX retains BF16 for the corresponding fused inputs. These are comparisons of serving profiles, not identical kernels or precision. The compact Inkling checkpoint is not one of these six profiles.

[Measurements, reply hashes, prompt hash and release artifact hashes](benchmarks/mei-0.27.0-omlx-0.8.5.json).
