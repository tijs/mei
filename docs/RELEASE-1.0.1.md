# Mei 1.0.1

Gemma 4 E4B can spend an entire reply thinking and leave the answer empty. You can now set a limit on the opening thought channel for plain chat.

```sh
mei --model gemma-4-e4b-4bit --enable-thinking true --cache-mode off --gemma-thinking-limit 448
```

With a 512-token reply budget, the opening marker, 448 thought tokens and closing marker leave up to 62 tokens for the answer. If Gemma finishes thinking earlier, it can use the remaining budget. For longer answers, increase the reply budget or reduce the thinking limit. A shorter reasoning phase can change the answer and reduce accuracy.

The limit is optional. It applies only when there is room for both markers and at least one answer token in the effective reply budget. It does not increase the context window or guarantee an answer. Direct answers, tool requests, structured output and raw completions bypass the limit. Omit the flag for the previous behavior.

## What we measured

On a 32 GiB M1 Max we ran [12 synthetic prompts](https://github.com/tijs/mei/blob/v1.0.1/docs/gemma-thinking-examples.json) twice each with the listed seeds. The tasks cover multilingual questions, short programs and record lookups. We used the same Mei 1.0.1 binary and Gemma 4 E4B 4-bit weights for both runs. With thinking enabled, temperature 1, an 8,192-token context and 512 reply tokens, we changed only the thinking limit.

| Thinking limit | Empty answers | Exact matches | Total request time |
| --- | ---: | ---: | ---: |
| None | 14 | 9/24 | 238.3 s |
| 448 tokens | 0 | 15/24 | 228.0 s |

We excluded startup and one warmup request. Each request contained a single user message. We trimmed surrounding whitespace for text and compared parsed JSON for arrays and objects. Markdown fences failed the JSON check. The uncapped replies matched Mei 1.0.0. We selected 448 after trying several limits on these examples, so these numbers describe this workload only.

To check the short-limit case from a source checkout, start the example server with a limit of 48 instead of 448. Run `uv run --no-project python tools/probe_gemma_thinking.py --base-url http://127.0.0.1:8024/v1` with the server's actual port. The probe checks streamed and non-streamed replies.

## Cache behavior

Gemma defaults to cache reuse off. In a separate test without a thinking limit, memory-only caching reported zero reused tokens when we extended a conversation on both 1.0.0 and 1.0.1. Disk-backed caching reused 789 tokens on 1.0.1. The thinking limit requires cache reuse off.
