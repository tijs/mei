# Mei 1.1.14

Majorana 1 can answer follow-up requests faster when your app repeats
instructions or tool definitions before the first user message. This happens
automatically with the default 8K window on an M1 Max with at least 32 GiB
and enough free memory. The 16 GB setup is unchanged.

Mei already reused 2,048 tokens for long shared prompts. When the first user
message starts too early for that, Mei can now reuse 512 tokens if that whole
batch fits before the message and more than 260 prompt tokens follow it.
The second eligible request with the same starting tokens saves the state.
The third can use it. Changing the saved tokens or switching sizes discards
the previous state. Mei keeps one snapshot and drops it after five idle
minutes. Explicit cache options retain their existing behavior.

## Measurements

On a 32 GiB M1 Max, we compared 1.1.13 with the new cache policy on the same
Majorana 1 model. Each run used a fresh server.

- Six saved requests from a shopping CSV exercise took 294.1 seconds on
  1.1.13 and 265.7 seconds with the prototype. The three cache hits each
  saved about nine seconds. Peak process memory rose from 1,133 to 1,231 MiB.
  We capped each reply at 64 tokens and replayed the same inputs once per
  version to measure server time. This test did not execute Python or score
  task completion.
- Seventeen lookup requests took 514.6 and 512.6 seconds on two 1.1.13
  servers and 496.2 seconds on the 1.1.14 release build. All three runs
  answered all 17 correctly, including edits inside and beyond the saved
  tokens. The longer prompts still reused 2,048 tokens.

All 23 replies matched their controls, including reasoning, finish reasons
and tool arguments. We ignored generated tool call identifiers. Results
depend on how often an app repeats the same prefix. A one-off request gets
no speedup.

To check both sizes, run `tools/probe_majorana_prefix.py --port <port> --check-expiry`
against a fresh isolated Majorana server on the qualifying hardware.
