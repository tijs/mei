# Mei 1.1.5

If your app sets `repetition_penalty`, Mei now counts the same recent prompt tokens when it reuses a cached prefix. Previously a retry could see only the last few uncached tokens and produce a different answer even at temperature zero.

The fix keeps the cache hit. Mei passes the last 20 prompt tokens, or the whole prompt if shorter, to the penalty calculation. It does not run the model over the cached prefix again. Presence and frequency penalties still count generated tokens only. There is no new setting. Requests without an active repetition penalty and the separate Majorana runtime are unchanged.

## Retry checks

On a 32 GiB M1 Max we sent each prompt three times at temperature zero. We compared both retries with the first answer from the same server, including finish reasons.

| Workload | Different retries in 1.1.4 | Different retries in 1.1.5 |
| --- | ---: | ---: |
| Gemma 4 E4B, 24 prompts selected to exercise repetition | 24 of 48 | 0 of 48 |
| Gemma 4 E4B, 20 interleaved prompts | 2 of 40 | 0 of 40 |
| Groot, 20 interleaved prompts | 2 of 40 | 0 of 40 |

The interleaved sets included short conversations, combinations of penalties, and strict JSON output. Both versions reused the same number of prompt tokens. These tests check consistency. A strong repetition penalty can still discourage a correct answer if the prompt already contains it.

Enabling a disk cache can also change how a prompt is split into batches. On Groot, three of the 20 first replies differed between cache-off and disk-cache runs on both versions. This release addresses the penalty window on retries and does not promise identical output across cache modes.
