# Mei 1.2.2

Majorana 1 reads longer prompts faster with your existing model download
and saved setup. The improvement applies automatically, including when a
follow-up reuses part of the previous prompt.

Mei groups tokens that use the same expert once per layer and reuses
those groups for both expert projections. The GPU writes each result
back to its original position so the order of arithmetic stays the same.
This applies to prompt chunks of 32 through 128 tokens. Smaller chunks
and single-token generation keep their previous paths.

## Measurements

On a 32 GiB M1 Max we compared the published 1.2.1 binary and the
optimized build twice each, reversing the order for the second pair.
After a short warm-up, each server received four inventory questions
with 251, 671, 1,315 and 1,315 prompt tokens. The last request reused
512 cached tokens. We used greedy decoding with a 1,024-token reply limit.

| Mean time across four requests | 1.2.1 | 1.2.2 |
| --- | ---: | ---: |
| Prompt processing | 87.6 s | 76.6 s |
| Generation | 182.7 s | 182.8 s |
| Total wall time | 270.4 s | 259.5 s |

Prompt processing took 12.6% less time and total time fell by about 4%.
Generated text and reasoning matched on every request. Both builds
answered three questions correctly. On the longest uncached prompt,
both used the entire reply budget for reasoning without giving an answer.

Six full next-token score vectors matched bit for bit. So did 1,296
projection comparisons using synthetic inputs across all 24 layers.
These timings cover one workload on one Mac. We have no physical
16 GB measurement.
