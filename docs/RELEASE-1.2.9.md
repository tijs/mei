# Mei 1.2.9

Majorana 1 generates replies about 7% faster on our 32 GB M1 Max. Existing downloads and saved settings work as before. Inkling Q4 remains available.

## What changed

For each generated token, Mei picks the eight experts it needs directly, preserving the original order when scores tie. It batches three attention control calculations and shares their weights with prompt processing. It also clips attention vectors in a single GPU operation per vector group.

## Measurements

We compared the published 1.2.8 CLI with an optimized build of the new code on the same Mac. Each version ran twice, reversing the order on the second pair. After a 32-token warmup, each server received three fixed-length, greedy requests with no prompt cache hits. All replies matched.

| Prompt tokens | Reply tokens | 1.2.8 generation | New generation |
| ---: | ---: | ---: | ---: |
| 93 | 512 | 22.0 tokens/s | 23.7 tokens/s |
| 2,053 | 128 | 21.3 tokens/s | 22.8 tokens/s |
| 7,683 | 128 | 20.9 tokens/s | 22.4 tokens/s |

On the longest prompt, both versions processed about 165 prompt tokens/s. Peak MLX memory was 8.05 GiB for both. The process footprint peaked near 8.2 GiB. Speedups matter most for longer replies.

A separate set of 30 requests covered arithmetic, reasoning, SQLite queries, native tools and writing. Both builds generated 15,881 tokens and returned identical messages after excluding random tool-call IDs. Total request time fell from 852 to 798 seconds. The writing tests also exposed existing limitations. A high-effort story exhausted its 4,096-token budget without a visible answer, and a Dutch message contained language errors.

These measurements compare two Mei versions serving Majorana. Quality and speed parity with Inkling Q4 remain open.
