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
| 168 tokens | IQ3 | 2.49 | 16.27 | 19.87 (19.86–19.88) | 14.87 |
| 168 tokens | MLX | 2.59 | 5.67 | 8.08 (7.93–8.08) | 27.73 |
| 3,861 tokens | IQ3 | 39.47 | 44.22 | 47.70 (47.64–47.74) | 17.40 |
| 3,861 tokens | MLX | 35.41 | 37.66 | 41.14 (41.10–41.15) | 24.97 |

The short MLX run generated 157 tokens versus 264 on IQ3, which accounts
for part of the time saved. The long runs generated 149 and 150 respectively.
Short prefill slowed from 77.06 to 69.97 tokens/s. Long prefill improved from
98.68 to 109.93 tokens/s. Maximum sampled resident memory was 13.56 GiB
on MLX and 13.35 GiB on IQ3. Pressure stayed normal. System swap rose
0.44 MiB during one MLX launch and fell 7.56 MiB over the whole series.
We repeated all five pairs with the launch order reversed. All 20 additional
answers passed, swap stayed flat and median totals were 8.08 and 41.15
seconds on MLX versus 19.87 and 47.70 on IQ3.

Both profiles passed all 12 held-out household tasks and all three Python
automation tasks. Household tasks took 1,520.7 seconds on MLX and 1,749.4
on IQ3. Python tasks took 263.4 and 339.1 seconds respectively. The IQ3
control used a fresh process for the Python suite after a memory pressure
stop following the household suite. We also ran the two MLX suites in separate
processes. Native pressure stayed normal and swap stayed flat.

On Pi Coding v2, both profiles passed four out of four tasks. The frozen
Pi 1.10.0 protocol allowed 16,384 context tokens, 4,096 output tokens per
turn and 480 seconds per task. The native run took 612.3 seconds in total,
versus 765.6 for the recorded IQ3 run. We saw no capped turns or timeouts.
Each task ran once per model, so treat these times as individual observations.

| Task | IQ3 seconds | MLX seconds |
| --- | ---: | ---: |
| batch-ledger | 200.9 | 168.9 |
| build-waves | 219.4 | 180.3 |
| feed-recovery | 203.4 | 139.7 |
| temporal-overlay | 142.0 | 123.3 |

## Other models

The [vMLX revision](https://github.com/tijs/vmlx-swift/commit/bf27ebe1317d1041f214744a6c1c6fc1a7bd2d0b)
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
| Groot, `VMLX_QWEN35_COMPILE_DECODE_REGIONS` | 55.57 | 55.66 | 54.45 | 55.25 |
| Qwen4, `VMLX_QWEN4_EXP_COMPILE_ROUTED_MOE` | 54.57 | 54.81 | 45.55 | 45.43 |

## Long prompts

Glimmer answered the arithmetic check correctly with varied prompts of 8,192
and 15,872 tokens. A synthetic 8,192-token prompt dominated by a repeated word
exhausted the 512-token generation budget without a visible answer on both
the released IQ3 engine and native MLX, including ordinary MLX decoding.
