# Mei 1.1.10

Apps that send long lists of tools with each question can get faster replies from Gemma 4 E4B. Mei uses spare space in its existing memory cache. Ordinary chats get priority, so a tool request can never push a regular chat out of the cache.

This works automatically with the named or saved Gemma model on an M1 Max with at least 32 GiB of memory and the usual 8K setup. Existing downloads and settings still work.

## What gets reused

Mei reuses work only when the beginning of the prompt matches exactly. That can include tool definitions and earlier results. Mei parses new calls with the current tool definitions. Your app still decides whether to run each call.

The default cache holds at most two checkpoints within 320 MiB. One ordinary chat leaves space for at most one tool prompt. Two ordinary chats take priority over all tool prompts. Mei clears the cache after five minutes without cache activity. Clients sharing a server also share that cache. See the [runtime policy](https://github.com/tijs/mei/blob/v1.1.10/docs/RUNTIME-POLICIES.md#gemma-chat) for details.

## Measurements

We sent the same requests to each version on a 32 GiB M1 Max. Each row used a fresh server and excludes startup and warm-up time.

| Workload | 1.1.9 | 1.1.10 | Correct answers on each |
| --- | ---: | ---: | ---: |
| Repeated tools, changed arguments and results | 109.6 s | 60.0 s | 32 of 32 |
| Two tool clients followed by two ordinary chats | 41.6 s | 24.6 s | 20 of 20 |
| Different tool definitions on every request | 59.1 s | 59.1 s | 12 of 12 |
| Two ordinary chats interrupted by unrelated tools | 24.0 s | 23.8 s | 6 of 14 |

The first workload included streaming, retries and a change to an argument’s type. Fifteen requests reused earlier work. With a different tool list every time, none did. Peak process memory in those two workloads rose by 175 MiB and 123 MiB respectively as Mei used previously empty cache space.

All 78 responses matched the previous version on text, reasoning, tool names, parsed arguments, finish reasons and token counts. The last workload retained all eight chat cache hits. On both versions eight requests spent their entire 64-token reply allowance on reasoning and returned no visible answer.

The [reuse probe](https://github.com/tijs/mei/blob/v1.1.10/tools/probe_gemma_reuse.py) checks tool calls, chat priority and optional expiry on a fresh isolated server.
