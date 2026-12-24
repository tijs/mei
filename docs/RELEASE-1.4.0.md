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
| 168 tokens | IQ3 | 2.49 | 16.27 | 19.87 (19.87–19.88) | 14.87 |
| 168 tokens | MLX | 2.58 | 7.82 | 10.65 (10.60–10.67) | 23.25 |
| 3,861 tokens | IQ3 | 39.47 | 44.21 | 47.69 (47.63–47.73) | 17.39 |
| 3,861 tokens | MLX | 35.67 | 38.85 | 43.37 (43.30–43.43) | 17.74 |

The short MLX run generated 192 tokens versus 264 on IQ3, which accounts
for part of the time saved. The long runs generated 149 and 150 respectively.
Short prefill slowed from 77.06 to 70.58 tokens/s. Long prefill improved from
98.71 to 110.46 tokens/s. Maximum sampled resident memory was 13.43 GiB
on MLX and 13.35 GiB on IQ3. Pressure stayed normal and swap stayed flat.

On Pi Coding v2, both profiles passed four out of four tasks. The frozen
Pi 1.10.0 protocol allowed 16,384 context tokens, 4,096 output tokens per
turn and 480 seconds per task. The native run took 729.6 seconds in total,
versus 765.6 for the recorded IQ3 run. We saw no capped turns or timeouts.
Each task ran once per model, so treat these times as individual observations.

| Task | IQ3 seconds | MLX seconds |
| --- | ---: | ---: |
| batch-ledger | 200.9 | 194.6 |
| build-waves | 219.4 | 205.6 |
| feed-recovery | 203.4 | 192.8 |
| temporal-overlay | 142.0 | 136.7 |

## Long prompts

Glimmer answered the arithmetic check correctly with varied prompts of 8,192
and 15,872 tokens. A synthetic 8,192-token prompt dominated by a repeated word
exhausted the 512-token generation budget without a visible answer on both
the released IQ3 engine and native MLX, including ordinary MLX decoding.
