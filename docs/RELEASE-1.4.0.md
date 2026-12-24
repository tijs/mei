# Native Muse Glimmer 1.5

Mei now loads Glimmer in the same Swift process that serves your requests.
It uses [PrecISIT mixed 3.61-bit weights](https://huggingface.co/precisit/Muse-Glimmer-1.5-30B-MLX-Mixed-3.61bpw/tree/5dd25b5192d01fd8bd907af1125ddefa812bd7f2)
and [a 4-bit DFlash2 draft model](https://huggingface.co/kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit/tree/5cff2e6493d8983b9d8510efc8163f3bd4696238).
Both run on MLX. The text model checks the draft tokens before emitting them.
You need an Apple silicon Mac with at least 32 GB of memory and about 15.2 GB
of free disk space for the new downloads.

## Switching from IQ3

```sh
mei pull muse-glimmer-1.5-mlx --dry-run
mei pull muse-glimmer-1.5-mlx
mei setup --model muse-glimmer-1.5-mlx
mei
```

Choose **Coding and tools** and confirm the change. Point your client at
`muse-glimmer-1.5-mlx`. To keep an existing client alias, pass it with
`--served-model-id`. A saved IQ3 selection prints migration instructions.
Upgrading leaves the old files alone. To go back, reinstall Mei 1.3.0 and
select the old profile using its [original instructions](RELEASE-1.3.0.md).

Text is the default. Start the new profile with `mei --glimmer-vision` for
inline PNG or JPEG input. See [model limits](MODELS.md#muse-glimmer-15-mlx).
Vision and structured output use ordinary decoding. A missing or invalid
drafter also leaves ordinary text decoding available. The target must pass
verification in every mode.

## What we measured

We tested one server at a time on a 32 GiB M1 Max. Each of five pairs
started fresh processes in alternating order and warmed up with arithmetic
and tool requests. The control used the released IQ3_XXS model with DFlash2
on b13660. Both used the same internal SSD, 8,192-token context, 384-token
reply limit, low effort, temperature zero, seed 42 and no prompt reuse.
The prompts asked for a Python interval merger, with unrelated records
ahead of the longer request. Each of the 20 answers passed six cases.
Times below are medians, in seconds. First visible means the first answer
text a client can show after reasoning.

| Prompt | Profile | First token | First visible | Total (range) | Decode tokens/s |
| --- | --- | ---: | ---: | ---: | ---: |
| 168 tokens | IQ3 | 2.49 | 16.27 | 19.87 (19.87–19.89) | 14.87 |
| 168 tokens | MLX | 2.59 | 6.24 | 8.86 (8.84–8.87) | 26.02 |
| 3,861 tokens | IQ3 | 39.46 | 44.22 | 47.69 (47.64–47.72) | 17.39 |
| 3,861 tokens | MLX | 35.42 | 37.49 | 40.69 (40.68–40.73) | 26.94 |

The short MLX run generated 168 tokens versus 264 on IQ3, which accounts
for part of the time saved. The long runs generated 149 and 150 respectively.
Short prefill slowed from 77.08 to 70.04 tokens/s. Long prefill improved from
98.70 to 109.85 tokens/s. Maximum sampled resident memory was 13.57 GiB
on MLX and 13.35 GiB on IQ3. The native process peaked at 14.73 GiB of
sampled physical footprint. MLX reported a peak allocation of 14.31 GiB.
Pressure stayed normal and swap stayed flat.

On each prompt, each profile produced the same answer and token count
across all five starts. The MLX target accepted 131 of 259 proposed tokens
on the short prompt and 121 of 203 on the long prompt. We also compared
every greedy token through the end of both answers with ordinary MLX
decoding. The template inserts the local date. With December 24 in both
prompts, the signed CLI produced 168 and 149 tokens with either decoder.
With December 25 in both prompts, it produced 193 and 157. Visible answers
matched within each date. The reference fixtures pin December 24, 2026.

Both profiles passed all 12 held-out household tasks and all three Python
automation tasks. Household tasks took 1,507.4 seconds on MLX and 1,749.4
on IQ3. Python tasks took 268.6 and 339.1 seconds respectively. The IQ3
control used a fresh process for the Python suite after a memory pressure
stop following the household suite. We also ran the two MLX suites in separate
processes. Native pressure stayed normal and swap stayed flat.

On Pi Coding v2, both profiles passed four out of four tasks. The frozen
Pi 1.10.0 protocol allowed 16,384 context tokens, 4,096 output tokens per
turn and 480 seconds per task. The native run took 608.5 seconds in total,
versus 765.6 for the recorded IQ3 run. We saw no capped turns or timeouts.
Each task ran once per model, so treat these times as individual observations.

| Task | IQ3 seconds | MLX seconds |
| --- | ---: | ---: |
| batch-ledger | 200.9 | 157.3 |
| build-waves | 219.4 | 176.6 |
| feed-recovery | 203.4 | 138.7 |
| temporal-overlay | 142.0 | 135.9 |

## Other models

The [vMLX revision](https://github.com/tijs/vmlx-swift/commit/dc86aa248ede6b0ee3ff69c871ddb6d77ed293e3)
incorporates upstream changes through #901. Text-only Inkling leaves unused
vision and draft weights unloaded. This reduced active memory at startup from
19.51 to 17.60 GB and let the 1,506-token request following a short generation
complete within the existing memory limits. The warmed sequence matched the
control on all 22 responses and token counts. Two SSD spill requests with
28,445 and 28,449 input tokens returned the expected codes. The second reused
28,416 tokens. Both read from SSD during decoding and released disk reservations.

A separate optimization for the compact 2-bit Inkling layout on M1 Max
avoids two copies at a prefill step of 32. Across two runs in opposite
orders, summed prefill time fell from 75.12 and 73.50 seconds to 71.29
and 71.24 seconds. Outputs and token counts matched, and peak physical and
MLX memory fell. The catalog still ships Q4, which uses the regular path.

We checked the compiler switches on the same binary in four cold launches
(explicit off, default, default, explicit off). Each cell gives median decode
tokens/s over ten measured requests after warmup. Greedy responses and token
counts matched throughout.

| Model and switch | Short off | Short default | Loaded off | Loaded default |
| --- | ---: | ---: | ---: | ---: |
| Groot, `VMLX_QWEN35_COMPILE_DECODE_REGIONS` | 55.62 | 55.79 | 55.15 | 54.85 |
| Qwen4, `VMLX_QWEN4_EXP_COMPILE_ROUTED_MOE` | 53.62 | 51.86 | 45.40 | 44.98 |

Groot disables compiled decode regions by default. In a separate check of
`VMLX_ENABLE_UNSAFE_COMPILE`, two cold starts at the Groot default and
one with the flag disabled produced identical output and token counts on
four 700-token greedy generations and the same tool call. Qwen4 used the
upstream default. Its measured short decode rate was 3.3% below explicit
off in this run.

## Long prompts

Glimmer answered the arithmetic check correctly with varied prompts of 8,192
and 15,872 tokens. A synthetic 8,192-token prompt dominated by a repeated word
exhausted the 512-token generation budget without a visible answer on both
the released IQ3 engine and native MLX, including ordinary MLX decoding.
