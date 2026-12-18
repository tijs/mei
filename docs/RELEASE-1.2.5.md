# Mei 1.2.5

Gemma 4 E4B 4-bit can start answering a little sooner. Mei used to calculate
vocabulary scores for every position in the last prompt chunk, even though
sampling only needs the final position. For chunks of 33–64 tokens, it now
scores the last 32 positions. This keeps the matrix calculation that matched
the original scores on the test Mac.

The change applies automatically to single-request generation. Shorter chunks,
full-sequence scoring and speculative verification retain their previous paths.
No new model download is needed. To compare the original path, start Mei with
`VMLX_GEMMA4_COMPACT_HEAD=0`.

## Verification

On a 32 GiB M1 Max, a controlled test of the 4-bit checkpoint compared all
retained vocabulary scores and a follow-up token at seven prompt lengths,
both cold and after 512 cached tokens. They matched exactly. An experimental
variant that shortened the final 18 transformer layers changed scores and
is excluded from this release.

With the same release binary and the switch off and on, median prompt
processing fell from 209 to 194 ms for a 59-token request and from 1,987 to
1,963 ms for a 1,139-token request. Median time to first streamed text fell
from 714 to 705 ms and from 2,537 to 2,519 ms respectively. Both prompts
used greedy generation with a 64-token budget, cache off, ten timed samples
per setting after warmup. Responses matched byte for byte.

These are small first-response gains. Median generation rates were 48.9 and
48.1 tokens/s on the short prompt and 45.4 and 45.4 on the longer one. Total
time moved from 1.524 to 1.532 seconds and from 3.407 to 3.388 seconds.
