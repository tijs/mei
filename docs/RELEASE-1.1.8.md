# Mei 1.1.8

Gemma 4 E4B prepares long conversations faster. If your app sends the entire chat with each question, Mei now remembers the previous speaker as it formats each turn. This avoids repeatedly searching earlier messages. The complete history still reaches Gemma. Your existing download and settings work as before.

## What we measured

We tested the default 8K setup on a 32 GiB M1 Max. Each conversation had short user messages and assistant replies, followed by five questions asking for a single digit. The table shows median client time for the four follow-ups after the first question, with two fresh server runs per version. The reply limit was four tokens. At 64 exchanges and above, both versions reused the same cached prefix.

| Prior exchanges | Mei 1.1.7 | Mei 1.1.8 |
| --- | ---: | ---: |
| 1 | 258 and 263 ms | 260 and 264 ms |
| 16 | 625 and 630 ms | 620 and 623 ms |
| 64 | 181 and 180 ms | 175 and 176 ms |
| 128 | 204 and 204 ms | 180 and 182 ms |
| 224 | 363 and 372 ms | 288 and 280 ms |

At 224 exchanges, the server spent about 13 ms preparing the input, down from about 90 ms. We captured three preparation timings per run at this length and all four client timings. Short chats showed no clear benefit. The change saves work before generation, so the percentage improvement will usually be smaller for longer answers.

## Compatibility

Mei recognizes the exact template in the supported Gemma bundle by its SHA-256 digest. It loads a private temporary copy of the optimized template at startup and leaves the model files untouched. If the template differs or the temporary directory is unavailable, Mei uses the original loader.

We checked the original and updated token IDs in 56 combinations covering long histories, consecutive assistant messages, tool calls and responses, thinking and generation prompts. All matched. Both runs also matched the previous version’s choices, token counts and reused prefix lengths on all 33 requests, including the warm-up and prompts with up to 48 tools.
