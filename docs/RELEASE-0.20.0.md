# Mei 0.20.0 qualification

The reference Mac was an Apple M1 Max with 32 GiB of unified memory. Each
listed run used automatic admission, reached the stated combined prompt
and reply limit, retrieved a code near the beginning of the prompt, and
released its SSD reservation. The observed cold decode rates describe
this fixture and hardware.

| Bundle | Resident ceiling | Total tokens with SSD | Cold decode tokens/s |
|---|---:|---:|---:|
| Inkling 2 Mini | 32,768 | 36,864 | 1.80 |
| Inkling 2 Mini vocabulary Q4 | 32,768 | 49,152 | 1.29 |
| Groot | 65,536 | 67,584 | 2.14 |
| Qwen3.6 text | 32,768 | 36,864 | 3.68 |
| Qwen3.6 vision | 26,624 | 28,672 | 2.07 |
| Ornith | 26,624 | 28,672 | 4.61 |

The runtime pin is `c54ee9e49b82e44a6d7bfd20fa0a57463c922334`.
Groot and Qwen text use native attention with one layer of staged KV at a time.
The six bundles produced identical greedy output in matched 8K resident and
SSD replays. Qwen vision also identified inline images through buffered
and streaming HTTP requests while using its SSD cache.

The exact remote-pin executable passed 10 live Ornith acceptance tests
and 13 HTTP probes. An exact 28,672-token request used SSD and released
the reservation. The over-limit request returned HTTP 400.

The same-binary resident-throughput gate covered Groot, Qwen text, Qwen
vision and Ornith at short and loaded contexts, with ten measurements per
arm and one routed compile switch changed at a time. Each arm produced
the same greedy output. Relative to the explicit opt-out control, median
decode changes ranged from -1.54% to +1.12%.
