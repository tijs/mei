# Mei 0.30.0

Mei chooses tuned Metal kernels when you start a qualified Inkling model.
Pass `inkling-2-mini-mei-q4`, `inkling-2-mini`, or `inkling-2-mini-2bit`
to `mei --model`, or save your model with `mei setup` and start Mei on its
own. The new defaults target the pinned checkpoints on
an M1 Max with at least 32 GiB of unified memory and macOS 26.2 or later.

The vocabulary-Q4 profile uses grouped NVFP4 and MXFP8 expert kernels,
tiled attention, fused routing, and earlier Metal submission in the
shared MLX runtime. It uses 512-token prefill chunks for eligible resident
raw completions. Chat uses 128-token chunks and the reference decode router
with the compatible fusions. Compact Inkling keeps its existing router and
uses the compatible attention, convolution, and normalization fusions. It
retains its 16-token prefill geometry and 4,096-token context. The original
bundle uses the measured relative-mask and key/value convolution fusions.

## Measured vocabulary-Q4 performance

Tests ran on a 32 GiB M1 Max with macOS 27.2.1 using the same binary and
checkpoint for both arms. Values are median end-to-end response times over
ten warmed requests per arm, all with prefix reuse off.

| Request | Input / output tokens | Earlier path | Tuned path |
| --- | ---: | ---: | ---: |
| Short raw completion | 16 / 128 | 4.43 s | 3.46 s |
| Loaded raw completion | 2,048 / 128 | 12.18 s | 7.38 s |
| Short chat | 38 / 128 | 5.13 s | 4.24 s |
| Loaded chat | 1,870 / 128 | 13.09 s | 10.57 s |

For the 2,048-token prompt, prefill rose from 276 to 510 tokens/s and
generation rose from 27.05 to 38.24 tokens/s. Greedy continuations, chat
reasoning, and token counts matched. Both sampled seeds matched, and the
streaming tool round trip and cancellation recovery passed. Peak process
memory was 22.13 GiB with the tuned kernels and 21.00 GiB with the earlier
path.

The 7.38-second raw result matches the earlier 7.39-second tuned Strata
measurement on the same input and output lengths. Mei used vocabulary Q4
and Strata used SQv2-20, so that comparison includes differences between
the two weight formats.

The packaged Q4 server also accepted 49,151 input tokens and one output
token through SSD-backed KV, released its disk reservation, and rejected a
request one token over the limit. The prefix cache reused 1,024 tokens for
both a repeated prompt and a growing chat with an eligible first turn.

## Decode on the original and compact checkpoints

The paired chat comparisons used 38 input tokens for short chat and
1,870 input tokens for loaded chat, with a 128-token output budget.
Greedy continuations, reasoning text, and token counts matched.

| Checkpoint | Short chat | Loaded chat |
| --- | ---: | ---: |
| Original publisher weights | 5.90 → 5.75 s | 14.06 → 13.80 s |
| Compact 2-bit weights | 5.47 → 4.85 s | 35.80 → 34.32 s |

Each checkpoint used ten samples per case and setting.

Gemma 4, Groot, Qwen 3.6 text and vision, Ornith, and Qwen4 retain their
existing automatic profiles. In paired short and loaded chat tests, an
allocator-cache policy shared across these models produced no material
speed gain. The Qwen 3.6 vision check also identified the color in its
image fixture.

The grouped expert shaders adapt the [Strata Metal implementation](https://github.com/Niko1221/Strata/tree/b7b6acacd3093b2e7578d3643f754e077b9595db).
The port was informed by [Chris Patil's Inkling 2 Mini tuning experiments](https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning).
