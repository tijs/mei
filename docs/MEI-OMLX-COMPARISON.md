# Mei and oMLX response times

On December 9, 2026, we compared [Mei 0.30.0](https://github.com/tijs/mei/releases/tag/v0.30.0) and [oMLX 0.8.5](https://github.com/jundot/omlx/releases/tag/v0.8.5) on a Mac Studio with a 24-core M1 Max GPU and 32 GiB of unified memory. The website plots time from sending the request to receiving the full HTTP response, including prefill and generation. Lower is faster. The benchmark executable and Metal library match the published archive byte for byte.

| Model | Input tokens | Output tokens | Mei median | oMLX median | Exact replies |
|---|---:|---:|---:|---:|---:|
| Groot 19B-A3B | 2,049 | 512 | 12.11 s | 22.57 s | 6/6 |
| Qwen3.6 35B-A3B, 4-bit text | 2,049 | 512 | 9.53 s | 10.10 s | 6/6 |
| Qwen3.6 35B-A3B, 3-bit text | 2,049 | 512 | 9.66 s | 10.27 s | 0/6 |
| Ornith 1.5 35B-A3B | 2,049 | 512 | 9.51 s | 10.08 s | 0/6 |
| Inkling 2 Mini, original | 2,048 | 512 | 32.70 s | 13.56 s | 6/6 |
| Inkling 2 Mini, vocabulary Q4 | 2,048 | 512 | 17.44 s | 12.87 s | 6/6 |

## What was timed

- One engine and one request at a time, with an 8,192-token context cap. Each server loaded the model and completed an untimed 8-token warmup before measurement. The timing excludes startup and measures buffered raw completions.
- Both engines received the same raw `/v1/completions` prompt: `" hello"` repeated 2,031 times, then `"\n\nList the integers from 1 to 100, separated by commas:\n"`. Requests used greedy sampling, neutral penalties, a 512-token generation budget and no prompt cache reuse.
- Each model ran in Mei–oMLX and oMLX–Mei order, with fresh server processes for each launch and three measured requests per launch. Each chart value is the median of six request times.
- Every measured response contained the complete requested count from 1 to 100 and ended at the token limit. “Exact replies” compares the entire text, finish reason and token counts for corresponding requests, including text after 100.

## Tested profiles

Mei used its automatic model profiles with `--cache-mode off`, including the 0.30.0 kernels on the qualified Inkling profiles. oMLX used MLX 0.32.5, `--no-cache` and a single-request scheduler. Groot used shard filename aliases and sequential weight loading on oMLX. oMLX used its bundled DSpark drafter for both Inkling profiles. Original Inkling on oMLX used renamed tensor headers with unchanged weight payloads, sequential weight loading and a 256-token prefill cap. Vocabulary Q4 uses affine 8-bit attention projections on Mei and the corresponding BF16 inputs on oMLX. The chart compares those serving configurations on one fixed counting workload.

[Measurements, reply hashes, prompt hash and build hashes](benchmarks/mei-0.30.0-omlx-0.8.5.json).

[Previous run with Mei 0.27.0](https://github.com/tijs/mei/blob/c05daa3461779b5e20f9155b5e07a34f34103dc7/docs/MEI-OMLX-COMPARISON.md).
