# Mei 1.2.7

Majorana 1 can answer follow-up questions faster when the start of a long prompt stays the same. Mei keeps a second checkpoint in memory for up to 2,048 prompt tokens. You can use it with your existing model and settings.

On a 32 GiB M1 Max, we asked for four different codes from one 202-record table. All four answers were correct on both versions. How much time this saved depended on the length of the reply.

| Workload | Mei 1.2.6 | Mei 1.2.7 | Speedup |
| --- | ---: | ---: | ---: |
| Short completions, 2,080 prompt tokens, five generated tokens | 38.33 s | 1.37 s | 28.1× |
| Chat, 2,059 prompt tokens, 71–181 generated tokens | 48.00 s | 11.03 s | 4.35× |

Times are mean end-to-end latency over the three follow-up questions at temperature zero. The first short completion took 51.3 and 51.2 seconds respectively. The short test used the completions endpoint with three examples and stopped at a period or newline. Chat included the model’s reasoning. All response text and reasoning matched.

We also repeated a 2,073-token request to look up a record. The two warm requests averaged 42.7 seconds on 1.2.6 and 5.54 seconds on 1.2.7, **7.7× faster overall**. Processing the prompt took 38.2 seconds and 1.03 seconds respectively. Generating the 50-token tool call still took about 4.5 seconds.

With a shorter 1,143-token prompt, warm requests went from 20.1 to 7.8 seconds. Changing a record inside the longer checkpoint left 512 reusable tokens. An earlier edit forced a full rebuild. The reasoning, tool name and arguments matched across all nine requests.

The gain depends on how much text matches and where the checkpoint falls. Mei chooses the last complete prefill step before the end of the prompt, up to 2,048 tokens. The longer checkpoint requires a matching boundary and prefix. The existing 512-token checkpoint remains available if the longer one misses or does not fit. Both share the configured memory budget. At 2,048 tokens the two checkpoints held about 327 MiB of tensor data in our test. Cold prompts still need full processing.
