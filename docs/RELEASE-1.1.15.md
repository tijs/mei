# Mei 1.1.15

Gemma 4 E4B prepares long tool conversations faster. Your existing model
download and settings work as before.

When a tool call has several results, Gemma needs the whole group. Mei now
stops looking for more results as soon as the next message has a different
role. Previously it kept walking the rest of the history after each call.
Gemma still receives the full conversation.

## Measurements

We replayed synthetic chats with the default 8K setup on a 32 GiB M1 Max.
Each group had five questions asking for a single digit. The table shows
median client time for the four follow-ups in each of two fresh runs per
template. Both versions used the same cached token counts.

| History | Previous template | Updated template |
| --- | ---: | ---: |
| 128 tool exchanges with user messages and replies | 217 and 215 ms | 191 and 190 ms |
| 192 calls in a single sequence | 310 and 308 ms | 280 and 288 ms |
| 128 exchanges without tools | 171 and 176 ms | 177 and 176 ms |

We used the signed 1.1.14 server with each template to isolate the change.
The improvement comes before generation. Shorter histories and parallel
tool calls showed mixed client timings. Most replies were limited to four
tokens. For parallel calls we allowed 128 tokens because one request
produced a tool call that was cut off at four tokens. Both templates made
that same unwanted tool choice with the larger limit.

All 32 requests per run matched on reply content, tool arguments, finish
reasons, token counts and reused prefix lengths. We ignored generated tool
call IDs. We also compared rendered bytes across 6,164 histories including
adjacent results and changes of speaker. Only the exact supported Gemma
template is optimized. Other models and custom templates are unchanged.
