# Mei 1.1.6

Follow-up questions in long Gemma 4 E4B chats can now start much sooner. You can switch between two conversations and come back without asking Mei to read the whole history again. Keep using your usual named or saved Gemma setup.

This works automatically on an M1 Max with at least 32 GiB of memory and the default 8K setup. Other Macs keep their previous defaults. Mei checks the actual prompt tokens, so editing an earlier message rules out any saved state that includes the edit.

## What stays in memory

Mei saves work at the same 64-token boundaries it already uses while reading a prompt. Two recent prefixes share up to 320 MiB for token IDs and attention state. They expire after five minutes without cache activity or when Mei exits. The automatic Gemma cache writes no files.

Mei checks available memory and skips reuse on prompts shorter than 768 tokens, thinking requests, tool calls, structured output and raw completions. All clients of the same server share its cache. Use `--cache-mode off` if you want to disable reuse. The [runtime guide](https://github.com/tijs/mei/blob/v1.1.6/docs/RUNTIME-POLICIES.md#gemma-chat) covers the eligibility and memory checks.

## Measured on a 32 GiB M1 Max

We ran 48 requests against each version on separate fresh servers. The test switched between two chats at a time, using the default sampling temperature and temperature 1 with fixed seeds. Times are total seconds waiting for complete responses, excluding server startup.

| Requests | Mei 1.1.5 | Mei 1.1.6 |
| --- | ---: | ---: |
| 16 initial prompts | 53.2 s | 49.7 s |
| 16 retries | 49.8 s | 23.8 s |
| 8 follow-ups | 15.9 s | 2.7 s |
| 8 short, thinking, tool or structured requests | 19.4 s | 19.4 s |

All 48 responses matched after excluding generated tool-call IDs. Peak process memory rose by about 80 MiB in this run. Initial requests can take a little longer while Mei saves a copy. The gain comes from reusing an unchanged beginning on later requests. The model still generates the answer at its usual speed.

We also ran 28 record lookups with edits, branches and prompts up to about 7,300 tokens on the same 1.1.6 binary. Two fresh runs with reuse disabled took 171 and 170 seconds. Two automatic runs took 77 seconds each. Peak process memory rose by about 240 MiB. All four runs returned the same answers, including ten incorrect lookups. Faster prompt processing does not improve the model’s ability to find a particular record.

To check matching, eviction and expiry on a fresh isolated server, run `uv run --no-project python tools/probe_gemma_reuse.py --base-url http://127.0.0.1:8024/v1 --check-expiry` from the source checkout, using the port of your test server.
