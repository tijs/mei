# Mei 1.2.4

Majorana 1 generates replies a little faster with your existing model
and saved setup. There is nothing to configure.

Mei now appends new keys and values and the temporary zero entry needed
for attention in one operation. The cache keeps a view of the valid
history, excluding that temporary entry and expired tokens. Model
weights, precision, context limits and sampling defaults are unchanged.

## Measurements

On a 32 GiB M1 Max we compared the published 1.2.3 binary and the 1.2.4
release build twice each, reversing the order for the second pair.
After a short warm-up, each server received two 1,315-token inventory
questions. The second reused 512 cached tokens. We used greedy decoding
with a 256-token reply limit.

| Mean time for both requests | 1.2.3 | 1.2.4 |
| --- | ---: | ---: |
| Prompt processing | 53.40 s | 52.89 s |
| Generation | 35.70 s | 34.61 s |
| Total wall time | 89.12 s | 87.52 s |

Generation took 3.1% less time and total time fell by 1.8%. Both builds
produced identical reasoning and answers. The first request used all
256 tokens reasoning without giving an answer. The cached follow-up
answered correctly in 80 tokens.

In a separate comparison against the 1.2.2 implementation, all 58
next-token score vectors and 288 saved tensors matched bit for bit.
Continuations also matched after copying and reloading the cache.
The timings cover one workload on one Mac. We have no physical 16 GB
measurement.
