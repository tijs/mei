# Mei and oMLX response times

We compared [Mei 1.0.0](https://github.com/tijs/mei/releases/tag/v1.0.0) with [oMLX 0.8.5](https://github.com/jundot/omlx/releases/tag/v0.8.5) on a Mac Studio with a 24-core M1 Max GPU and 32 GiB of unified memory. We kept the stable oMLX build and counting prompt from the [previous comparison](https://github.com/tijs/mei/blob/baa33042429ad0609e28097965c0ee3223889a16/docs/MEI-OMLX-COMPARISON.md).

Use the [Mei 1.0.0 measurements, hashes and memory readings](benchmarks/mei-1.0.0-omlx-0.8.5.json) as a baseline for future runs. Earlier snapshots cover [Mei 0.30.0](benchmarks/mei-0.30.0-omlx-0.8.5.json) and [Mei 0.27.0](benchmarks/mei-0.27.0-omlx-0.8.5.json). Compare matching model variants, prompt lengths and output limits. Save new runs separately so the original measurements remain reproducible.

Measurement dates in Amsterdam were 2026-12-13, 2026-12-14. Two Groot launches stopped during memory pressure and were excluded in full. An overnight wait for external storage ended before the next server launched. No timed request spans that wait.

## Reading the results

Each time is the median of six buffered HTTP requests, from sending the prompt through reading and parsing the full response. Lower is faster. All timed replies used the full output budget. The measurements include wrong answers.

The count columns show how often a reply contained all integers from 1 to 100 in order, separated by commas with optional whitespace. We omit this check at 128 tokens because the list does not fit. Exact replies compare all generated text, finish reason and token counts between engines, including text after 100. Two identical answers can both be wrong.

Gemma repeated the instruction on both engines. In a separate Mei chat check with the same instruction alone and with all three prompt lengths, Gemma completed the count on 4 of four requests. The timing tables use raw completions only.

oMLX returned HTTP 409 during the untimed Qwen4 warmup. Its loader could not locate the first SSD-backed PLE shard under the names it expected in the JANGHT3.0 checkpoint. We show Mei times alone for this checkpoint. Other Qwen4 formats may work with oMLX.

## Results

### Short prompt

| Model | Input tokens | Output limit | Mei | oMLX | Mei counts | oMLX counts | Exact replies |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 E4B | 513 | 128 | 3.64 s | 2.67 s | — | — | 6/6 |
| Groot 19B-A3B | 513 | 128 | 3.19 s | 5.81 s | — | — | 6/6 |
| Inkling 2 Mini, vocabulary Q4 | 512 | 128 | 5.01 s | 3.40 s | — | — | 6/6 |
| Qwen4 35B-A3B, JANGHT3.0 | 513 | 128 | 6.11 s | Unavailable | — | — | — |
| Gemma 4 E4B | 513 | 512 | 12.17 s | 8.87 s | 0/6 | 0/6 | 6/6 |
| Groot 19B-A3B | 513 | 512 | 9.91 s | 20.63 s | 6/6 | 6/6 | 6/6 |
| Inkling 2 Mini, vocabulary Q4 | 512 | 512 | 15.75 s | 8.84 s | 6/6 | 6/6 | 6/6 |
| Qwen4 35B-A3B, JANGHT3.0 | 513 | 512 | 18.88 s | Unavailable | 6/6 | — | — |
| Gemma 4 E4B | 513 | 1,024 | 23.61 s | 17.18 s | 0/6 | 0/6 | 6/6 |
| Groot 19B-A3B | 513 | 1,024 | 18.76 s | 40.19 s | 6/6 | 6/6 | 6/6 |
| Inkling 2 Mini, vocabulary Q4 | 512 | 1,024 | 30.57 s | 15.82 s | 6/6 | 6/6 | 6/6 |
| Qwen4 35B-A3B, JANGHT3.0 | 513 | 1,024 | 36.55 s | Unavailable | 6/6 | — | — |

### 2K prompt

| Model | Input tokens | Output limit | Mei | oMLX | Mei counts | oMLX counts | Exact replies |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 E4B | 2,049 | 128 | 6.11 s | 4.51 s | — | — | 6/6 |
| Groot 19B-A3B | 2,049 | 128 | 5.45 s | 7.85 s | — | — | 6/6 |
| Inkling 2 Mini, vocabulary Q4 | 2,048 | 128 | 7.49 s | 7.25 s | — | — | 6/6 |
| Qwen4 35B-A3B, JANGHT3.0 | 2,049 | 128 | 12.17 s | Unavailable | — | — | — |
| Gemma 4 E4B | 2,049 | 512 | 14.80 s | 10.88 s | 0/6 | 0/6 | 6/6 |
| Groot 19B-A3B | 2,049 | 512 | 12.14 s | 22.64 s | 6/6 | 6/6 | 6/6 |
| Inkling 2 Mini, vocabulary Q4 | 2,048 | 512 | 17.78 s | 12.97 s | 6/6 | 6/6 | 6/6 |
| Qwen4 35B-A3B, JANGHT3.0 | 2,049 | 512 | 26.60 s | Unavailable | 6/6 | — | — |
| Gemma 4 E4B | 2,049 | 1,024 | 26.49 s | 19.48 s | 0/6 | 0/6 | 6/6 |
| Groot 19B-A3B | 2,049 | 1,024 | 21.09 s | 42.51 s | 6/6 | 6/6 | 6/6 |
| Inkling 2 Mini, vocabulary Q4 | 2,048 | 1,024 | 31.48 s | 19.93 s | 6/6 | 6/6 | 6/6 |
| Qwen4 35B-A3B, JANGHT3.0 | 2,049 | 1,024 | 47.82 s | Unavailable | 6/6 | — | — |

### 7K prompt

| Model | Input tokens | Output limit | Mei | oMLX | Mei counts | oMLX counts | Exact replies |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 E4B | 7,167 | 128 | 14.63 s | 10.85 s | — | — | 6/6 |
| Groot 19B-A3B | 7,167 | 128 | 14.39 s | 15.36 s | — | — | 6/6 |
| Inkling 2 Mini, vocabulary Q4 | 7,166 | 128 | 24.06 s | 19.81 s | — | — | 6/6 |
| Qwen4 35B-A3B, JANGHT3.0 | 7,167 | 128 | 31.31 s | Unavailable | — | — | — |
| Gemma 4 E4B | 7,167 | 512 | 23.98 s | 17.82 s | 0/6 | 0/6 | 6/6 |
| Groot 19B-A3B | 7,167 | 512 | 21.38 s | 30.83 s | 6/6 | 6/6 | 6/6 |
| Inkling 2 Mini, vocabulary Q4 | 7,166 | 512 | 36.35 s | 25.65 s | 6/6 | 6/6 | 6/6 |
| Qwen4 35B-A3B, JANGHT3.0 | 7,167 | 512 | 46.06 s | Unavailable | 6/6 | — | — |
| Gemma 4 E4B | 7,167 | 1,024 | 36.54 s | 27.22 s | 0/6 | 0/6 | 6/6 |
| Groot 19B-A3B | 7,167 | 1,024 | 30.74 s | 51.64 s | 6/6 | 6/6 | 6/6 |
| Inkling 2 Mini, vocabulary Q4 | 7,166 | 1,024 | 52.88 s | 32.89 s | 6/6 | 6/6 | 6/6 |
| Qwen4 35B-A3B, JANGHT3.0 | 7,167 | 1,024 | 67.12 s | Unavailable | 6/6 | — | — |

## Reproducing the workload

- Run one local server and one request at a time with an 8,192-token context cap. Start fresh processes in Mei, oMLX, oMLX, Mei order for each paired model. Use two Mei launches for Qwen4. On each launch, allow one untimed 8-token warmup with just the counting instruction. Exclude loading and warmup.
- Send raw `/v1/completions` requests without chat formatting. Repeat `" hello"` 495, 2,031 or 7,149 times and append `"\n\nList the integers from 1 to 100, separated by commas:\n"`. Exact prompt counts depend on the tokenizer. Use temperature 0, top_p 1, top_k 1, repetition penalty 1, presence and frequency penalties 0, and streaming off.
- Request 128, 512 or 1,024 tokens. For Gemma, Groot and Inkling we measured the original 2K-input, 512-output case separately, then the remaining eight combinations together. Qwen4 ran all nine together. Within each combined launch, cycle through the combinations three times, rotating by three positions each round and reversing the initial order for each engine’s second launch.
- Check zero cached prompt tokens in every response. Exclude launches with memory pressure warnings. Each accepted launch has its own process memory and swap readings in the JSON file.

## Engine settings

Mei used the released Apple silicon archive, named profiles, automatic settings and `--cache-mode off`. oMLX used MLX 0.32.5, `--no-cache`, one concurrent request and a 23 GiB memory guard. Both used the same Gemma files. We compared the Groot and Inkling weight shards byte for byte using SHA-256. All 30.49 GB of tensor data matched. The measurements include the hash for each shard, excluding file headers. We checked the headers separately, accounting for 145 renamed Inkling tensors. For Groot, oMLX used aliases for the shard filenames and loaded the weight tensors sequentially.

For Inkling 2 Mini vocabulary Q4, oMLX used tensor-name aliases, BF16 attention inputs and its DSpark drafter. Mei used its automatic 8-bit affine attention projections. These timings describe those serving configurations on a repetitive counting task. Speculative decoding can behave differently on less predictable text.
