# Mei 1.1.4

Gemma 4 E4B can finish thinking requests a little sooner. Mei used to wait for the GPU after each token to check whether Gemma had finished thinking. It now checks tokens that are already available while the GPU works on the next one. At the answer cutoff, Mei checks the last two tokens before deciding whether to end the thought.

The answer budget stays the same. You can keep your existing model download and launch command. This change applies to plain chat with thinking enabled, at least 256 available reply tokens and prefix caching off. It skips tool calls and structured output.

## What we measured

We replayed the [100 seeded requests](https://github.com/tijs/mei/blob/v1.1.4/docs/gemma-answer-budget.json) on a 32 GiB M1 Max using the same Gemma weights, Metal library and vMLX revision as Mei 1.1.3. We ran the two sets in opposite server launch orders. Timings exclude loading and one warm-up per launch.

The 68 eligible requests took 517.3 seconds in total, down from 532.3 seconds (2.8% less time). The other 32 requests took 56.2 seconds versus 56.4 seconds. All 100 replies matched, including reasoning text, finish reasons and token counts.

A separate set of 16 greedy requests also matched on two runs. Each run generated 7,345 tokens and took about 159 seconds instead of 163. These measurements cover one Mac and these prompts. They do not predict a speedup for every conversation.
