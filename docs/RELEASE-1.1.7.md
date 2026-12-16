# Mei 1.1.7

Majorana 1 now leaves more CPU time for other apps while it answers. You can keep your saved setup and existing model download. This change applies only to Majorana.

Majorana alternates work between the CPU and GPU. Previously, CPU workers kept checking for new work while waiting for the GPU. Mei now starts the same bundled runtime with those workers set to sleep until needed. It still uses four CPU threads and the same model, context window and sampling settings.

## Chat measurements

We tested the bundled Majorana runtime on a 32 GiB M1 Max. Each run had 12 requests, half streamed, using both greedy and seeded sampling. We ran each configuration twice, reversing the request order in the second run. Times below are averages of the two totals, excluding startup.

| Workload | Previous default | Sleeping workers |
| --- | ---: | ---: |
| 12 chats, elapsed time | 376 s | 299 s |
| 12 chats, process CPU time | 944 s | 107 s |
| 9 chats with visible answers, elapsed time | 220 s | 182 s |

The answers, reasoning, finish reasons and token counts matched across all four runs. Three prompts exhausted the 384-token reply budget before returning a visible answer in every run. Give Majorana enough room for reasoning, or use Gemma for quick replies under a tight limit.

Process CPU time adds up work across threads, so it can exceed elapsed time. These measurements do not show battery life or performance on a physical 16 GB Mac.

We also tested 96-token completions with 128, 512, 2,048 and 4,096 input tokens. All 384 generated token IDs matched in both orders. The four completions together took 192 seconds on average before the change and 171 seconds afterward.
