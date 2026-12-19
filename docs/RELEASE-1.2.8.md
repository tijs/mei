# Mei 1.2.8

## Getting started with Majorana 1

If `mei pull majorana-1` returned a 404, run it again after upgrading. The new download points to the same verified weights at a reachable revision. Existing users can keep their download and saved setup.

Majorana needs 9 GiB of available memory to start. We recommend a Mac with at least 32 GB of unified memory. On a 16 GB Mac, try Gemma 4 E4B.

## Longer requests

Mei now checks how much context fits in available memory for each Majorana request. New setups allow up to 8,192 tokens for chat, 16,384 for coding and 32,768 for documents. The limit covers the formatted prompt and the reply together. Existing saved limits still apply. See [model settings](MODELS.md) for the status endpoint and reasoning controls.

## Faster inference

Mei keeps expert weights compressed and reuses them across tokens routed to the same expert. The later layers use matrix multiplication for larger prompt batches. Earlier layers retain the original arithmetic because small changes there can affect subsequent expert choices.

On a 32 GB M1 Max, we started each version twice with the same Majorana weights. Each server received the same four greedy requests in order, with no prompt cache hits. Both versions returned the same generated text and reasoning in every run.

| Prompt tokens | Generated tokens | Prompt tokens/s, 1.2.7 → 1.2.8 | Generated tokens/s, 1.2.7 → 1.2.8 |
| ---: | ---: | ---: | ---: |
| 93 | 512 | 35.9 → 97.5 | 12.0 → 22.0 |
| 2,053 | 128 | 41.0 → 163.1 | 11.2 → 21.3 |
| 7,683 | 128 | 41.0 → 164.7 | 10.5 → 20.9 |

The table averages the two runs after a 93-token warmup. First-request prompt speed varied from 29 to 95 tokens/s on 1.2.8. The longest request took 200 seconds overall on 1.2.7 and 53 seconds on 1.2.8. Peak sampled process footprint across the runs fell from 10.9 to 8.2 GiB. Memory pressure stayed normal and swap usage held steady.

These fixed-length requests measure speed. They do not establish quality parity with Inkling Q4. Both models remain available.

## Tool results

When parallel tools finish out of order, Mei matches their results to the original calls by ID before formatting the next Inkling or Majorana prompt.
