# Mei 1.1.13

Majorana 1 now uses less memory while reading prompts. Your existing model,
context size and settings stay the same.

On Apple silicon the CPU and GPU can use the same memory. Mei used to copy
parts of each prompt into a second workspace for CPU attention. The Majorana
helper now waits until Metal has finished writing the relevant buffers, then
reads them directly. Single-token generation keeps its existing path.

## What we measured

On a 32 GiB M1 Max with an 8,192-token window, we compared two fresh launches
of signed Mei 1.1.12 with the 1.1.13 release build. We sent a short warmup, a 7,999-token prompt with 96 generated
tokens, six record lookups, an interrupted stream and an arithmetic question.

| Measurement | 1.1.12 | 1.1.13 |
| --- | ---: | ---: |
| Peak process footprint | 1,552–1,555 MiB | 1,506 MiB |
| Peak resident memory | 7,096–7,105 MiB | 7,053 MiB |
| Total request time | 479.7–480.9 s | 475.7 s |

All ten comparisons matched, including the reasoning text, cache hits and
streamed content observed before cancellation. Individual request times
varied. The short arithmetic reply took 5.8 seconds on 1.1.13 and about
5 seconds on 1.1.12. We haven't
tested on a physical 16 GB Mac.

We also checked every batch size from 1 through 65 in an isolated
attention test. All 38,411,136 sampled output scores matched byte for byte.
The [batch probe](https://github.com/tijs/mei/blob/v1.1.13/tools/probe_majorana_batches.py)
returned identical token IDs across 11 prompts on both control launches
and the release build.
