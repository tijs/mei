# Changelog

All notable changes to Mei are documented here.

## [1.7.1] - 2027-01-01

Mei 1.7.1 updates MLX to 0.34.0 and fixes a SwiftPM build stall. Mei now builds the tokenizer bridge directly, so the Hugging Face macro plugin no longer needs to start during compilation. The compiler sandbox stays enabled.

Restoring recurrent state from SSD now respects the same shared memory budget as storing a new state. Mei releases the memory charge when it evicts a state under pressure. Model defaults and Neutrino-2 support are unchanged.

On a 32 GB M1 Max, Inkling reused 28,416 prompt tokens and released all active spill reservations. Qwen4 restored 4,075 of 4,104 prompt tokens after restart. All 17 Glimmer replay hashes matched the control. Groot and Qwen4 matched Mei 1.7.0 across 44 short and loaded greedy completions.

## [1.7.0] - 2027-01-01

Mei now serves [Neutrino-2](docs/NEUTRINO.md) on Apple Silicon with macOS 26 or later.
Use `--enable-neutrino --model-dir DIR` for local chat, streaming and function calls.
The native Swift and Metal 4 backend runs without a vendor runtime. Existing model defaults are unchanged.

The optional `--neutrino-expand-core` trades memory for faster decoding. Across three
1,056-step runs on a 32 GB M1 Max, median warm decode reached 41.89 tokens/s
versus 37.84 for Fermion Research’s Neutrino-2 runtime with the same token IDs,
FP16 KV and speculation off. The engines agreed on 1,041 top predictions.
Compact mode reached 36.37 tokens/s. These timings exclude prompt processing and HTTP.

Powered by Neutrino, Fermion Research. Model files are separate and have their own license.

## [1.6.2] - 2026-12-31

Mei 1.6.2 fixes a potential crash when appending noncontiguous keys and values to an 8-bit KV cache. It also keeps Glimmer tool calls separate from reasoning and progress updates out of final answers.

On a 32 GiB M1 Max, all four live Juni tasks passed. Across 17 replays, visible answers, tool calls and cache reuse matched 1.6.1. Glimmer now removes stray header characters from reasoning. Model and cache defaults are unchanged.

## [1.6.1] - 2026-12-30

Mei 1.6.1 restores fused attention gating for Qwen 4. The [packed Q8 fix](https://github.com/osaurus-ai/vmlx-swift/pull/926) rounds the gate before multiplication so the verifier agrees with single-token decoding in the focused tests.

Native multi-token prediction stays off. On a 32 GiB M1 Max it took 86% longer across two eight-request runs and changed some replies. There are no new settings or model downloads.

## [1.6.0] - 2026-12-30

Mei 1.6.0 updates vMLX through [Osaurus c52ce716](https://github.com/osaurus-ai/vmlx-swift/compare/ad3fa222...c52ce716) and keeps existing model defaults.

- Prompt processing now reports progress across segments. Solo and batched requests split the same prompt at consistent boundaries, even when caching is off.
- A full memory cache no longer prevents a request from using its own recurrent state snapshot.
- On a 32 GiB M1 Max, all 28 Qwen 4 replies matched Mei 1.5.0. After an SSD cache restart, the first follow-up reused 4,075 of 4,104 prompt tokens.
- Glimmer matched all 17 replayed Juni responses and passed four live tasks. Native Qwen 4 MTP remains disabled because it was slower and changed some answers.

## [1.5.0] - 2026-12-27

- Glimmer 1.5 now reuses matching prompt tokens in memory by default with
  the verified DFlash2 drafter. Repeated tool calls and chat turns can skip
  processing up to 7,168 tokens. Use `--cache-mode off` to disable reuse.
- On a 32 GiB M1 Max, a 12-turn Juni replay took 183 seconds instead of
  655 seconds with matching output. Peak footprint rose by 0.43 GiB.
  Four live Juni tasks passed in both modes. A longer CSV task still
  exhausted its reply budget.
- Updated the vMLX fork to include upstream #911 and refreshed ten Swift
  dependencies. The underlying MLX and mlx-c revisions are unchanged.

## [1.4.1] - 2026-12-26

- Qwen 4 now processes prompts in 512-token steps. On a 32 GiB M1 Max,
  the median paired time to first visible token fell 17% across 35 first
  turns with disk caching, using 0.39–0.52 GiB more peak memory. Cached
  follow-up latency stayed about the same. Automatic cache reuse and the
  disk preset's skip-replay behavior support both 512 and the previous 128.
- Updated vMLX through #907 for direct SSD block restoration with checks
  on token counts, buffer sizes and shapes.

## [1.4.0] - 2026-12-25

- [Native Muse Glimmer 1.5](docs/RELEASE-1.4.0.md) runs in Swift and MLX with
  mixed 3.61-bit weights, DFlash2, streaming, tools and optional image input.
  The external server and `mei gguf` command have been removed.
- On a 32 GiB M1 Max, median time to a complete coding answer fell from
  19.87 to 8.86 seconds for 168 input tokens and from 47.69 to 40.69 seconds
  for 3,861. Both profiles passed all four Pi Coding v2 tasks and all 15
  household and Python tasks.
- Text-only Inkling uses about 1.9 GB less active memory at startup. This
  fixes a memory error on follow-up requests without raising safety limits.
- To switch from IQ3, run `mei pull muse-glimmer-1.5-mlx` and
  `mei setup --model muse-glimmer-1.5-mlx`. Your old download stays in place.

## [1.3.0] - 2026-12-23

- [Muse Glimmer 1.5 IQ3 in setup](docs/RELEASE-1.3.0.md). The new text
  profile enables low reasoning effort and DFlash2 by default through
  llama.cpp on Metal. On a 32 GiB M1 Max, DFlash2 raised decode throughput
  from about 13 to 17 tokens per second on two coding prompts. Glimmer
  passed all four Pi Coding v2 tasks with the tested configuration.

## [1.2.11] - 2026-12-20

- Majorana combines adjacent expert transforms and activation in one Metal
  kernel. On a 32 GB M1 Max, median generation throughput increased by
  0.7–0.8% over 1.2.10 across 93, 2,053 and 7,683-token prompts. Processing
  the longest prompt improved by 1%. Two runs per version produced identical
  greedy responses. Model files, memory limits and defaults are unchanged.

## [1.2.10] - 2026-12-20

- Gemma 4 streaming reuses safely decoded text prefixes, reducing repeated tokenizer work during long replies. The change is automatic. [vMLX #890](https://github.com/osaurus-ai/vmlx-swift/pull/890)

## [1.2.9] - 2026-12-20

- Majorana 1 generates replies about 7% faster on a 32 GB M1 Max. For a 512-token reply after a 93-token prompt, generation rose from 22.0 to 23.7 tokens/s. After a 7,683-token prompt, it rose from 20.9 to 22.4 tokens/s. Long-prompt processing stayed near 165 tokens/s and peak MLX memory stayed at 8.05 GiB.
- Majorana now selects the eight experts it needs directly and batches three attention calculations. The same model files work without another download.

## [1.2.8] - 2026-12-20

- [Faster Majorana 1 inference](docs/RELEASE-1.2.8.md). On a 32 GB M1 Max, a 7,683-token prompt with a 128-token reply took 53 seconds instead of 200. Peak process memory across the runs fell from 10.9 to 8.2 GiB.
- Fixed a 404 from an unavailable Majorana download revision. Existing weights still work. New setups can use up to 32,768 tokens as memory allows. We recommend at least 32 GB for Majorana.
- Match parallel tool results by ID before formatting Inkling and Majorana prompts so out-of-order replies stay paired with the right calls.

## [1.2.7] - 2026-12-18

- [Faster repeated Majorana 1 requests](docs/RELEASE-1.2.7.md). A second in-memory checkpoint reuses up to 2,048 prompt tokens within the existing cache budget. On a 32 GiB M1 Max, a repeated 2,073-token tool request dropped from 42.7 to 5.54 seconds overall. The 512-token checkpoint remains available for edits.

## [1.2.6] - 2026-12-18

- [Faster Majorana 1 generation](docs/RELEASE-1.2.6.md). Packed weight reads and a fused convolution raised generation from 10.8 to 12.4 tokens per second on a 32 GiB M1 Max. The final layer also skips unused expert outputs. All ten replies matched in both runs.

## [1.2.5] - 2026-12-18

- [Faster Gemma 4 E4B prompt processing](docs/RELEASE-1.2.5.md). Avoid scoring unused prompt positions in the final vocabulary projection. On a 32 GiB M1 Max, median prompt processing dropped from 209 to 194 ms for a 59-token prompt and from 1,987 to 1,963 ms for a 1,139-token prompt. All replies matched.

## [1.2.4] - 2026-12-18

- [Faster Majorana 1 generation](docs/RELEASE-1.2.4.md). Avoiding a redundant cache copy reduced generation time by 3.1% and total time by 1.8% on two inventory requests on a 32 GiB M1 Max. Replies matched 1.2.3. The change is automatic.

## [1.2.3] - 2026-12-18

- [Fixed a Gemma 4 crash with 8-bit KV caching](docs/RELEASE-1.2.3.md). Gemma now updates its quantized cache through prefill, generation and follow-up turns.
- Retain eligible affine INT8 answer and tool-call boundaries with SSD cache reuse. This backports [vMLX #888](https://github.com/osaurus-ai/vmlx-swift/pull/888).

## [1.2.2] - 2026-12-18

- [Faster Majorana 1 prompt processing](docs/RELEASE-1.2.2.md). Reusing expert groups cut prompt processing time by 12.6% and total time by about 4% across four inventory requests on a 32 GiB M1 Max. Replies matched 1.2.1. No setup changes are needed.

## [1.2.1] - 2026-12-18

- [Majorana 1 processes prompts faster](docs/RELEASE-1.2.1.md). Skipping redundant Metal work reduced prompt processing time by about 6% on four inventory requests on a 32 GiB M1 Max. Generated text matched 1.2.0. No settings or model updates are needed.

## [1.2.0] - 2026-12-17

- [Majorana 1 now runs in Mei’s Swift/MLX engine](docs/RELEASE-1.2.0.md). Keep your existing GGUF and saved setup. The installer and archive no longer need a separate model server. Three short greedy prompts decoded at 10.4 tokens per second on a 32 GiB M1 Max, down from 11.4–11.5 on the previous engine.

## [1.1.15] - 2026-12-17

- [Faster follow-ups in long Gemma tool conversations](docs/RELEASE-1.1.15.md). With 128 previous tool exchanges, median follow-up time fell from 215–217 ms to 190–191 ms on a 32 GiB M1 Max. Existing models and settings work unchanged.

## [1.1.14] - 2026-12-17

- [Faster follow-ups with shorter shared instructions on Majorana 1](docs/RELEASE-1.1.14.md). Six saved tool requests took 266 seconds instead of 294, with about 98 MiB more peak process memory. Mei chooses the prefix size automatically on an M1 Max with at least 32 GiB and the default 8K window.

## [1.1.13] - 2026-12-17

- [Lower Majorana memory use during prompt processing](docs/RELEASE-1.1.13.md). The CPU can read shared Metal buffers directly. We measured 46–49 MiB less peak process memory on a 32 GiB M1 Max during a mixed set of long and short requests.

## [1.1.12] - 2026-12-17

- [Lower memory use during Majorana startup](docs/RELEASE-1.1.12.md). Mei releases each file chunk after hashing it. In an isolated test on a 32 GiB M1 Max, the checksum process finished at about 6 MiB instead of 5.34 GiB. Mei still checks the entire model before loading it.

## [1.1.11] - 2026-12-16

- [Faster repeated lookups on Majorana 1](docs/RELEASE-1.1.11.md). With an 8K window on an M1 Max with at least 32 GiB, Mei can reuse the first 2,048 tokens of a long shared prompt. No setup changes are needed.

## [1.1.10] - 2026-12-16

- [Faster repeated tool prompts on Gemma](docs/RELEASE-1.1.10.md). On an M1 Max with at least 32 GiB and the default 8K setup, Mei can use spare cache space for long tool prompts. Ordinary chats keep priority within the existing memory limit.

## [1.1.9] - 2026-12-16

- [Lower idle CPU use for Majorana](docs/RELEASE-1.1.9.md). Mei shortens the time the helper repeatedly asks Metal to keep memory ready between requests. The server stays loaded. Existing settings and downloads still work.

## [1.1.8] - 2026-12-16

- [Faster preparation for long Gemma conversations](docs/RELEASE-1.1.8.md). Mei tracks the previous speaker while formatting the chat, saving work on each follow-up. Your existing download and settings still work.

## [1.1.7] - 2026-12-16

- [Lower CPU use during Majorana chat](docs/RELEASE-1.1.7.md). Mei lets idle CPU workers sleep while the GPU runs. This also shortened response times in our M1 Max tests. No settings change or new model download is needed.

## [1.1.6] - 2026-12-16

- [Faster follow-ups in Gemma chats](docs/RELEASE-1.1.6.md). On an M1 Max with at least 32 GiB of memory, Mei can reuse the beginning of two recent conversations automatically. It checks the prompt tokens again after every edit.

## [1.1.5] - 2026-12-15

- [Keep repetition penalties consistent on cache hits](docs/RELEASE-1.1.5.md). Mei used to count only the uncached part of some prompts. With the fix, all 128 tested retries on Gemma and Groot matched the first response, up from 100. No settings changes are needed.

## [1.1.4] - 2026-12-15

- [Faster thinking requests on Gemma 4 E4B](docs/RELEASE-1.1.4.md). Mei can check previously generated tokens while the GPU works on the next one. Across 68 eligible requests on a 32 GiB M1 Max, total response time fell from 532 to 517 seconds. All 100 tested seeded replies matched Mei 1.1.3.

## [1.1.3] - 2026-12-15

- [Reuse disk caches after restarting with a linked model directory](docs/RELEASE-1.1.3.md). Mei used to save another copy of the same conversation data each time it started through a symbolic link. In a 12-request Qwen4 replay, the restarted server took 26 seconds instead of 67 and avoided 2.09 GB of duplicate cache data. This affects explicit persistent caches on local APFS volumes.

## [1.1.2] - 2026-12-15

- [Faster follow-ups for Qwen4 with an explicit disk cache](docs/RELEASE-1.1.2.md). Mei can save the recurrent state captured during a conversation and skip a second pass over the prompt. In a 12-request test on a 32 GiB M1 Max with external storage, this cut average total response time from 301 to 66 seconds. Automatic caching already used this approach. No new settings.

## [1.1.1] - 2026-12-15

- [Gemma 4 E4B skips unused image and audio weights at startup](docs/RELEASE-1.1.1.md). On a 32 GiB M1 Max with external storage, peak MLX allocation during loading fell by 589 MiB and the server was ready 4.6 seconds sooner on average. Active memory after loading stayed the same. No settings or model downloads need to change.

## [1.1.0] - 2026-12-15

- Added [Majorana 1](docs/RELEASE-1.1.0.md) as a second expected fit for 16 GB Macs. The bundled Metal helper supports local text chat and streaming. Run `mei pull majorana-1` and `mei setup --model majorana-1` to try it.
- Updated 13 Swift dependencies, including SwiftNIO and Swift Crypto. The vMLX pin and existing defaults stay the same.

## [1.0.2] - 2026-12-15

- [Gemma now reserves answer space automatically](docs/RELEASE-1.0.2.md) for plain chat with thinking enabled. Remove `--gemma-thinking-limit` from launch scripts. Across 100 mixed requests, strict matches rose from 50 to 59 and empty replies fell from 26 to 12.

- Include the Swift compatibility library in the archive, installer and Homebrew package. This lets Mei find the library on Macs where macOS does not provide it. No model download is needed.

## [1.0.1] - 2026-12-15

- Added an optional [Gemma 4 E4B thinking limit](docs/RELEASE-1.0.1.md) for plain chat. A long reasoning phase could use up the reply budget before an answer appeared. On 12 prompts tested with two seeds each, a 448-token thinking limit reduced empty answers from 14 to zero and raised exact matches from 9 to 15 out of 24. Existing settings stay unchanged.

## [1.0.0] - 2026-12-13

- Mei now supports four text models. Setup recommends Gemma 4 E4B on 16 GB Macs and adds Groot, Inkling 2 Mini vocabulary Q4 and Qwen4 on 32 GB Macs with enough free memory.
- Run `mei setup` again if your saved model was retired. Mei keeps existing downloads and unrelated settings. Local model directories must match a supported bundle. Image inputs and retired runtime flags are no longer supported.
- The website compares household and Python tasks and shows the original GiraffeBench outputs for all four models. The measurements used Mei 0.32.0 on a 32 GiB M1 Max.

## [0.32.0] - 2026-12-13

- Mei speeds up JSON objects and strict JSON schemas automatically. It prepares the token table on the first structured request and checks groups of tokens together as the model writes. It also checks long field names and enum values more efficiently.
- Strict schemas now reject incomplete Unicode escapes that cannot lead to a valid field name or enum value. Previously, a request could reach a point where no next token was legal.

On a 32 GiB M1 Max, six JSON requests per model took 51–69% less time than in 0.31.7. All 24 replies matched, including streamed output. The comparison includes first-request setup and excludes server startup. No configuration change or model download is needed. Inkling 2 Mini still does not support structured output.

## [0.31.7] - 2026-12-13

- Compact Inkling 2 Mini now reads eligible tool prompts in 64-token chunks automatically. On a 32 GiB M1 Max, ten tool requests took 149 seconds combined with larger chunks, down from 278 seconds. Six longer calls that copied 157 IDs in order took 153 seconds, down from 215. Both settings passed all 16 tasks. Peak process memory across the test suites rose from 10.15 to 11.48 GiB. Generated text can change. See the [Inkling guide](docs/INKLING.md#visualinference-2-bit) for limits and the memory fallback.

## [0.31.6] - 2026-12-13

- Qwen4 JANGHT3.0 automatically reuses repeated chat prefixes on eligible M1 Max Macs with at least 32 GiB. On a 32 GiB M1 Max, four long tool turns averaged 15.8 seconds combined with reuse and 46.9 seconds without it across two runs per setting, excluding startup. The tool calls and answers matched after normalizing generated call IDs. Each automatic run wrote about 226 MB. Generated text can change. See the [README](README.md) for request limits and how to disable reuse.

## [0.31.5] - 2026-12-12

- Mei now cleans up its own temporary disk cache when you stop the CLI with Ctrl-C or SIGTERM. Previously the files stayed on disk until macOS reclaimed them. In a 16-request Ornith 1.5 conversation on a 32 GiB M1 Max, shutdown freed about 3 GiB of temporary cache files. The size depends on the conversation. Directories supplied with `--kv-cache-dir` remain available across restarts.

## [0.31.4] - 2026-12-12

- Compact Inkling 2 Mini automatically reads longer prompts in larger chunks on eligible M1 Max Macs with at least 32 GiB. Eight temperature-zero chat tasks took 118.2 seconds combined, down from 229.0 seconds on a 32 GiB M1 Max. All eight answers passed. Peak process memory rose from 10.19 to 11.52 GiB across the full test. Larger chunks can change generated text. See the [Inkling guide](docs/INKLING.md#visualinference-2-bit) for the request limits and memory fallback.

## [0.31.3] - 2026-12-12

- Ornith 1.5 now retains up to 1 GiB of freed MLX buffers automatically. On a 32 GB M1 Max, average peak process memory fell from 22.55 to 20.80 GiB across four pairs of 16-request conversations with automatic prefix reuse. All answers, tool calls and cache hits matched. Median session time went from 22.35 to 22.39 seconds. One slower run raised the mean from 22.34 to 23.44 seconds. Existing `--cache-limit-bytes` overrides still apply.

## [0.31.2] - 2026-12-12

- Groot now keeps up to 128 MiB of freed MLX buffers for reuse automatically. On a 32 GB M1 Max with prefix reuse off, sampled peak process memory fell from 22.37 to 12.90 GiB across a mix of prompt lengths. All 53 responses matched. The 40 short lookups took 40.84 seconds compared with 40.08 before. Savings vary with workload. Existing `--cache-limit-bytes` overrides still apply.

## [0.31.1] - 2026-12-11

- Fix HTTP 400 responses when disabling reasoning on either named Qwen4 text profile or a model directory with the same chat template. Both `reasoning_effort: "none"` and `"off"` now select the template’s off mode. Explicit `--enable-thinking` settings take precedence over conflicting effort values. The default remains high.

## [0.31.0] - 2026-12-11

- Recommend Qwen4 35B-A3B JANGHT3.0 as Mei's text Qwen for Macs with at least 32 GB of unified memory. Use `mei pull qwen4-35b-a3b-text` and `mei setup --model qwen4-35b-a3b-text` to switch an existing setup.
- The pinned text profile uses 128-token prefill chunks, up to 32K context, high reasoning, greedy decoding, and a startup warmup of the SSD-backed n-gram table. Existing Qwen3.6 and JANG_4M names are still accepted.
- On the 32 GB M1 Max, Qwen4 and Qwen3.6 each passed 22 of 25 comparable tasks. Qwen4 passed two more household tasks and two fewer native-tool tasks. Qwen4 used about 6.3 GiB less peak process memory in the supplemental runs and took about 3.45× as long across the comparable tasks.

## [0.30.1] - 2026-12-10

- Make vocabulary Q4 the standard Inkling 2 Mini download and setup choice. It uses 4-bit embedding and output weights to save memory and retains the original expert weights. The 2-bit profile remains available for lower memory use.
- If you saved the original Inkling in setup, run `mei pull inkling-2-mini-mei-q4` and `mei setup --model inkling-2-mini-mei-q4` to switch. Existing compatible checkpoints can still be opened with `--model-dir`.

## [0.30.0] - 2026-12-09

- Select tuned Metal kernels automatically for Inkling 2 Mini vocabulary Q4 on the qualified M1 Max profile. In paired tests, a 2,048-input, 128-output raw completion fell from 12.18 to 7.38 seconds. Loaded chat fell from 13.09 to 10.57 seconds. Greedy continuations and chat reasoning matched.
- Select the compatible Inkling decode fusions automatically for the original publisher checkpoint and the compact 2-bit checkpoint.

## [0.29.0] - 2026-12-07

- Add an optional text-only Qwen4-35B-A3B JANG_4M profile with SSD-backed n-gram reads for Macs with 32 GiB of unified memory or more.
- Keep owned safetensors reads page-aligned to reduce filesystem cache duplication during model load.
- Accept `reasoning_effort: "off"` without sending a conflicting thinking flag to the Qwen4 template.

## [0.28.0] - 2026-12-07

- Load native Qwen4 MoE checkpoints, including the tested JANGHT2.3 bundle with its SSD-backed n-gram table. Fix tiny Qwen image resizing and carry tokenizer, streaming stop, and tool argument ordering fixes.
- Move to the MLX 0.33 backend while preserving bounded allocator admission, M1 Max decode defaults, active KV spill, and legacy disk-prefix compatibility. The new KV growth, QSA projection, router, disk reader, and GPU sampler paths remain opt-in.
- See [release notes](docs/RELEASE-0.28.0.md) for measured Groot throughput and scope.

## [0.27.0] - 2026-12-06

- Compact Inkling uses the fused attention mask on the measured M1 Max (32 GiB or more) at up to 4,096 tokens. On the near-window retrieval fixture decode rose from 16.7 to 19.9 tokens/s with identical greedy output. Other hardware retains its existing default.
- `--cache-mode memory` can reuse a 1,024-token exact prefix for compact Inkling at 4K and for longer vocabulary-Q4 prompts on the measured host. Divergent prefixes and insufficient retained budgets fall back to prefill. Cache remains off by default for compact.
- See the [release notes](docs/RELEASE-0.27.0.md) for limits and estimated versus measured memory.

## [0.26.0] - 2026-12-05

- Run `mei setup` to choose a model, see how its prompt and reply window fits your Mac, and save it as the startup default. Run `mei` to start with those settings.
- Gemma 4 E4B 4-bit serves text chat, structured output and tool calls. On a 32 GiB M1 Max it peaked at 5.11 GiB with the tested 8,192-token window. The [release notes](docs/RELEASE-0.26.0.md) explain the expected 16 GB fit.
- Inkling 2 Mini 2-bit uses the pinned VisualInference checkpoint for text chat and native tool calls. Its 4,096-token setup window peaked at 10.37 GiB on the same host. The [Inkling guide](docs/INKLING.md#visualinference-2-bit) gives download and memory details.

## [0.25.0] - 2026-12-05

- Buffered chat, streaming chat and raw completions now use one generation lifecycle. Malformed tool output cannot end with a success frame. Each HTTP connection owns one request; stalled streaming readers have a 4 MiB outstanding-write limit.
- Persistent disk prefix caches now distinguish checkpoint installations on local APFS. The first request after upgrading uses a cold namespace. Status polling no longer advances the swap detector used for admission.
- Request logging can distinguish first response flush, final flush and slot release. Structured requests reuse their validated schema, and Inkling tool arguments are scanned incrementally. See the [release notes](docs/RELEASE-0.25.0.md) for qualification and compatibility details.

## [0.24.0] - 2026-12-05

- Selective SSD reads are automatic for the verified Inkling vocabulary-Q4 bundle on a 32 GiB M1 Max with automatic context and spill on the startup volume. Near the 49,152-token cap, median warmed decode was 1.60× faster with 44.7% fewer logical SSD reads per generated token. Use `VMLX_INKLING_SPILL_COLD_PAGES=0` for full history. See the [release notes](docs/RELEASE-0.24.0.md) for quality results and verification scope.

- Show the configured SSD decode mode and cold-page budget in `/v1/mei/status`.

## [0.23.0] - 2026-12-04

- Inkling can optionally rank cold SSD KV pages and read only the highest-scoring pages during decode. On a 32 GiB M1 Max with the vocabulary-Q4 bundle, this raised decode from 1.58 to 4.73 tokens/s at the 49,152-token boundary in a matched retrieval test. Full-history attention remains the default. See the [release notes](docs/RELEASE-0.23.0.md) for the opt-in and its accuracy trade-off.

## [0.22.0] - 2026-12-04

- Preserve model-generated whitespace in buffered chat, including indentation and the newlines before a stop string. Streaming and buffered chat return the same text.
- Select the active SSD KV volume with `--kv-spill-dir`, and see the resolved directory in `/v1/mei/status`. The reusable disk prefix cache retains its own configuration.

## [0.21.0] - 2026-12-02

- Recognize qualified Qwen3.6 text and Ornith checkpoints and select routed expert kernels automatically on a 32 GiB M1 Max. See the [release measurements and settings](docs/RELEASE-0.21.0.md).
- Use a larger prefill chunk for Groot when memory permits.
- Include the resolved dependency licenses and lockfile in the binary distribution.

## [0.20.0] - 2026-11-28

- Accept inline image parts in chat requests to vision-enabled models. Image tokens count toward the request context in both buffered and streaming chat.
- Auto context can use SSD storage for active attention on qualified model bundles on a 32 GiB M1 Max. The measured combined prompt and reply limits are 36,864 for original Inkling 2 Mini and Qwen3.6 text, 49,152 for Inkling vocabulary Q4, 28,672 for Qwen3.6 vision and Ornith, and 67,584 for Groot. Current RAM and SSD capacity still determine admission.
- At 49,101 prompt tokens, Inkling recovered the early test value and generated 48 tokens at 1.61 tokens/s in the cold run. Prefix reuse restored 49,024 tokens and cut prefill from 8m 20s to 2.8s. Both runs returned identical output with no swap growth.

## [0.19.0] - 2026-11-27

- Mei now chooses a context ceiling automatically. Chat and raw completions share the same total-token rule across models, including SenseNova. Set `--context-cap` to a number to choose an explicit ceiling.
- Mei checks available memory for the prompt and its allowed reply before starting generation. Clients can inspect the ceiling and current capacity estimate at `/v1/mei/status`.

## [0.18.0] - 2026-11-24

- On an M1 Max with at least 32 GiB and a context cap up to 26,624, Mei uses a fused attention mask for the Inkling vocabulary-Q4 bundle. At 2,048 input tokens it raised median generation speed from 20.43 to 22.68 tokens/s. A 128-token response took 13.21 seconds, down from 13.96 seconds.
- The same Q4 profile prepares eight-bit attention projections at load. With the mask already active, 2,048-token generation rose from 22.66 to 25.01 tokens/s and active model memory fell by 555 MiB. Set `VMLX_INKLING_ATTENTION_BITS=0` to use the checkpoint precision.
- Greedy raw Q4 completions on the qualified M1 Max profile use indexed KV writes when the prompt contains at least 7,936 tokens and the available output budget is at least 2,048 tokens. On the 7,936-input, 2,048-output test, the full response fell from 114.18 to 108.03 seconds. Both process pairs returned identical choices. Set `VMLX_INKLING_INDEXED_KV=0` to disable this selection.
- Greedy raw Q4 completions at the automatic 256-token prefill step share normalization across depth queries. Chat and sampled requests use the original reduction. In paired tests with eight-bit attention already enabled, 2,048-token generation rose from 25.00 to 27.12 tokens/s and short-prompt generation from 27.75 to 30.82 tokens/s. Set `VMLX_INKLING_DEPTH_MIX=0` to use the original reduction.
- Mei also selects the fused mask for the original publisher bundle on the qualifying M1 Max. Generation at 2,048 input tokens improved 8.72% with its default context cap. All 25 task grades matched the control, with 22 passes.
- Start `mei --model inkling-2-mini-mei-q4 --cache-mode memory` to reuse 1,024 prompt tokens across eligible requests. Repeated chat prefill fell from 12.02–12.04 seconds to 6.30 seconds on the 32 GiB M1 Max. See the [Inkling guide](docs/INKLING.md) for prompt lengths, memory use, and cache counters.

## [0.17.0] - 2026-11-23

Speed up greedy raw completions with the Inkling 2 Mini vocabulary Q4 bundle on an M1 Max with at least 32 GiB. At 2,048 input tokens, median prefill time fell from 8.91 to 7.51 seconds. Mei selects the larger step automatically for context caps up to 26,624. Chat, including tool calls, uses a 128-token default.

## [0.16.1] - 2026-11-23

Use a shared 26,624-token context cap for curated models on a 32 GB Mac. Both Inkling bundles fall back to 8,192 below 32 GB. The README and website show how to override the cap and select a starting value for different memory sizes.

## [0.16.0] - 2026-11-23

- Add an Inkling 2 Mini bundle with 4-bit affine vocabulary tables and the
  original mixed-precision routed experts. Its four shards carry 1.24 GiB
  less tensor data than the original bundle.
- Bound the local-attention caches to the trained 1,024-token window while
  retaining the complete global attention history. Operators can use
  `--context-cap` to select a total prompt and output budget.
- The opt-in Q4 profile peaked at 20.19–20.21 GiB on a 32 GiB M1 Max.
  The original weights peaked at 21.48–21.95 GiB. Median short decode rose
  from 23.85 to 24.52 tokens/s. Q4 scored 20/25 on the task suite compared
  with the original release’s 22/25. Both passed the two held-out coding tasks.
- The Q4 total context defaults to 26,624 tokens on machines with at least
  32 GiB. The original named profile retains its 8,192-token default.

See the [Inkling model guide](docs/INKLING.md).

## [0.15.0] - 2026-11-22

- Pull the pinned Inkling 2 Mini text bundle with `mei pull inkling-2-mini`.
- Start a downloaded model by name with `mei --model NAME`. Mei applies the
  recognized bundle’s tested defaults and uses the selected name as the API
  model ID.

See the [release notes](docs/RELEASE-0.15.0.md).

## [0.14.0] - 2026-11-22

- Add native text inference and streaming tool calls for Inkling 2 Mini NVFP4.
  Mei detects the bundle and selects the measured settings automatically.
- Evaluate every Inkling attention and convolution cache at prefill chunk
  boundaries. The decode projection reads BF16 weights directly and keeps FP32
  accumulation.

See the [Inkling guide](docs/INKLING.md) and [release notes](docs/RELEASE-0.14.0.md).

## [0.13.0] - 2026-11-20

- Return an error when inference fails in buffered chat, raw completions, or
  streaming chat. A stream that already delivered content ends with
  `stream_error` instead of a normal finish frame.

- Add a bounded Quint scheduler model and generated Swift trace replay for
  admission, priority/FIFO ordering, cancellation, timeout and cleanup ownership.
  Include a model-free check command and a scoped local PR-review policy.

See the [release notes](docs/RELEASE-0.13.0.md) for verification and research results.

## [0.12.0] - 2026-11-18

- Honor request stop strings in buffered and streaming chat completions.
- Add opt-in experimental text support for SenseNova-Loop-9B with a 4K total
  context limit, one active generation, and unquantized attention KV. Model
  selection and the existing recommended profiles continue to use their
  existing artifacts.

See the [release notes](docs/RELEASE-0.12.0.md) for setup and qualification limits.

## [0.11.2] - 2026-11-15

- Report `stop`, rather than `length`, when the final detokenizer flush reveals
  a configured stop string at the token cap. Preserve cancellation and error
  finish reasons.
- Automatically recognise supported model artifacts and load their validated
  per-model settings. Preserve explicit overrides and safe defaults for unknown
  artifacts; no manual kernel flags are needed.
- Select eligible blocked prefill for the tested Groot profile while retaining
  stock router and decode kernels. Existing prefill chunk defaults are unchanged.
  The broader kernel group regressed short requests under normal compilation
  defaults and is not automatically selected. At the same explicit 4096-token
  chunk, loaded Groot request latency fell 4.75% versus 0.11.1 in the release
  qualification; short requests remained neutral. No default-chunk speedup is
  claimed.
- Keep prompt-token caching and rejected speculative/batching experiments out
  of the release. Include the retained kernels' source and license notices.

See the [release notes](docs/RELEASE-0.11.2.md) for automatic settings,
qualification and limitations.

## [0.11.1] - 2026-11-08

- Stop structured generation from spending the remaining budget on whitespace
  after a complete JSON value. Gemma now finishes with a normal stop.
- Update the Apple MLX core and C bridge pins. Keep graph debug checks out of
  Release mode in both native C++ targets.
- Read the configured host model store when staging model weights.

See the [release notes](docs/RELEASE-0.11.1.md) for the pinned revisions and
four-model qualification.

## [0.11.0] - 2026-11-07

- Refresh the pinned runtime to Apple MLX Swift 0.33.0 / MLX core 0.32.4,
  with current compatible dependencies including Swift Crypto 5.1.1 and
  SwiftSyntax 604.0.0. Preserve Mei's cache budgeting, raw completions and
  diagnostics fixes through the upstream integration.
- Use owned weight storage and expose `--keep-model-in-memory true|false`
  for the runtime's bounded residency request (default true). Status reports
  the request separately from live allocator counters. Reject obsolete
  mmap=true and non-off MLXPress cold-tier settings with migration guidance.
- Keep native schema masks authoritative after request-local processors and
  propagate constraint failures/completion through processor composites.
- Avoid post-answer history replay when an exact prompt copy is deliberately
  omitted. Keep captured stable checkpoints and prefill-published stripped
  checkpoints usable without retaining an unused exact prompt copy.
- Adapt host-read/compiler ownership to upstream materialization and eval-lock
  APIs, retaining regression coverage for isolation, failures and lock order.

- Preserve the complete safe boundary of a shorter media-independent prefix.
  The replay-seed rule now drops a token only for a full-request probe.

- Serialize paged KV and companion materialization with background cache I/O.
  Real-Metal regressions verify both paths wait for the shared I/O gate.

- Retune byte-based command batching on roomy g13s GPUs while preserving correct
  storage accounting, operation limits and explicit environment overrides.
- Prefer an existing attention kernel on M1 Max for single-query BF16 GQA in
  the measured context band. Preserve the required threadgroup-limit fallback
  and verify the change against the preceding build and stable 0.10.0.
- Reject malformed DFlash2 NoPE layer declarations instead of silently coercing
  or dropping them. Cover valid cached-key rotation and inherited tool/cache,
  prompt-retention and width-policy behavior with synthetic execution tests.

The release passed 495 offline XCTest cases (two actual-model skips, no
failures), four Swift Testing cases, 39 native probes and 54 live API cases.
On the tested M1 Max, mean decode at 30,000 tokens was 3.7% faster for Qwen,
20.3% faster for Ornith and 5.6% faster for Groot than on 0.10.0. Qwen's mean
full request still took 1.5% longer because prefill was slower. Status replies
during cold long prefill stayed below 30 ms in this test. The
[release notes](docs/RELEASE-0.11.0.md) identify the exact artifact and
separate the measured results from earlier builds.

## [0.10.0] - 2026-11-03

- Skip prefill boundary snapshots when there is no cache coordinator or the
  request is auxiliary, since neither path stores them. Auxiliary requests
  can still restore a cached prefix. Real-model parity remains a release gate.
- Read status cache counters without waiting for the inference actor or
  calculating an unused disk-quota snapshot. A blocked-actor regression covers
  the route; real long-prefill responsiveness still requires qualification.
- Send streaming success headers only when an event produces a visible SSE
  frame, so invisible prefill progress cannot hide a later HTTP error.
- Return buffered `/v1/completions` results as `text_completion` objects with
  `choices[].text` and the existing usage counters. Reject `stream: true`
  explicitly instead of silently returning buffered JSON.
- Preserve literal raw generation text, including reasoning/tool markers,
  instead of discarding it through chat channel parsing. Forward explicit raw
  stop strings to the generation loop.
- Read phase-diagnostic flags individually instead of copying the process
  environment twice per decoder layer. Preserve live flag updates and the
  current/legacy OR behavior. Model arithmetic and sampling are unchanged;
  real-model speed and correctness qualification remain required.
- Keep bounded Metal buffer pools responsive to changing shapes: evict older
  cached entries before retaining a recent buffer, and release returned
  buffers that cannot fit the allowance. Real-Metal regressions cover shape
  changes, partial eviction, oversized returns and an explicit zero pool.
- Skip optional prefix-cache stores while the kernel reports warning or
  critical memory pressure. Log the skip reason and preserve existing byte
  budgeting under normal or unavailable pressure readings. This can cost a
  later cache hit; it does not turn a completed request into an error or
  guarantee that every prefill working set fits the host.
- Apply `--prefix-cache-limit-bytes` to one shared allowance for paged KV,
  rotating companions and separate recurrent SSM snapshots. Previously, SSM
  snapshots were only entry bounded and sat outside that byte limit. Reserve
  retained bytes before optional copies, and keep disk persistence/restoration
  usable when an entry cannot stay in RAM. Status exposes shared and SSM byte
  charges. This bounds retained prefixes, not total model or active-request RAM.
- Avoid retaining an exact-prompt cache copy when solo generation has no
  persistence consumer. Optional copies now reserve from the same prefix-byte
  allowance and respect host pressure before materialization; declining a copy
  does not trigger a replacement prefill. Independent captured boundaries remain
  usable. Status exposes `cache.promptSnapshotBytes` within `retainedBytes`.
  A real-Metal rotating-cache regression removes an unused 16 MiB copy; the
  effect on a full model's memory pressure still requires live qualification.
- List all registered named model presets in CLI help, including Groot, and
  keep current model comparisons separate from older coding-centric figures.

Semantic native probes now inherit the serving profile's advertised output
budget, including reasoning. Mechanical timing/cache/context checks retain
their explicit short budgets and do not claim completed task quality.
Release qualification and distribution identities are published with the
release. CPU lookup cost and synthetic allocator regressions are distinct from
real-model throughput and task quality; use the linked model/run evidence for
those claims.

## [0.10.0-rc.2] - 2026-11-01

- Name the automatically detected Qwen3.5-MoE architecture policy `qwen35-moe`,
  so Groot and other derivatives are not reported as Ornith. Existing named
  model profiles and all numeric execution settings are preserved; the old
  Swift `.ornith` spelling remains a compatibility alias. No new CLI option.
- Add an explicit text-only preparation tool for audited Qwen3.5-family MLX
  bundles: preserve language payloads, omit unused vision/MTP, validate mixed
  precision and record hashes. Output is deterministic across Python hash seeds;
  unsupported quantization modes and contradictory metadata are refused.

- Keep native-probe pass/fail verdicts separate from HTTP status details, and
  use the same metadata-selected tokenizer loading as the benchmark. Expected
  errors cannot overwrite a probe verdict; tool-history replay coverage remains.

- Add `groot-19b-a3b-text` to the existing pull/profile registry, pinned to
  the public prepared artifact. It selects the tested prefill/anchor/token-cap
  settings and preserves explicit overrides. Sampling remains independent.
- Checkpoint native-probe results after each completed gate, keeping partial
  runs marked running. Refuse existing output paths before making requests.
- Preserve failed tool-probe API envelopes, finish reason, usage and streamed
  reasoning. Give direct-tool probes the same 1024-token reasoning-inclusive
  budget as the plain probe; exhausted generations still fail the call contract.

## [0.10.0-rc.1] - 2026-10-29

Preview release for bounded prefix storage, explicit runtime policies and gated
Flint/JANGH2 support. Stable remains 0.9.0 pending contender qualification.

- Bound retained prefix storage and isolate rotating-cache restores; restore
  safe replay boundaries for hybrid models.
- Separate requested cache/weight policies from resolved settings in status.
  Re-resolving a configuration does not turn defaults into explicit requests.
- Refuse unsupported VLM metadata before loading weights; avoid a duplicate
  Qwen text-only materialization and preserve the measured load peak.
- Add default-off Flint standard-affine and JANGH2 loading plus an opt-in
  fixed-token runtime comparison tool. No model-quality or speed claim follows.
- Preserve absent versus explicit-zero allocator limits in both launchers;
  forward cache mode and Flint JANGH2 options without conflicting defaults.
- Include third-party notices and current runtime policy/model documentation in
  downloadable binary and source bundles.

Qwen3.6-35B-A3B is still resource-blocked on the current 32 GiB host. Its latest
low-buffer admission reached sustained warning pressure before scoring. This
preview is not a stable throughput qualification or a completed Qwen benchmark.
See [release notes](https://github.com/tijs/mei/blob/main/docs/RELEASE-0.10.0-rc.1.md).

## [0.9.0] - 2026-10-13

Opt-in bounded-overlap concurrency — the stage 5+ slice of the
inference-scheduling plan for Peixinho (Kiem plan `820814e1`). Mei keeps
strict single-flight execution as the default: `--max-active-generations`
defaults to **1** and a process started without the flag behaves exactly as
0.8.0 did. `--max-active-generations 2` is the explicit opt-in bounded
overlap mode: at most two generations run at once — never more, no
continuous batching, no preemption — with the same bounded queue, priority
ordering, and cancellation contract as before. Values outside 1...2 are
rejected at parse time.

With overlap enabled, a second arriving request is admitted immediately
while one generation runs; further arrivals queue as before, and every slot
release hands free capacity to the best queued request (interactive before
background, FIFO within a class). Cancelling one of two active requests
releases exactly its own slot — the surviving generation is untouched.
`GET /v1/mei/status` gains `activeGenerations`, `maxActiveGenerations`, and
`peakActiveGenerations` (the audit trail that the configured maximum was
never exceeded), and `running` keeps its 0.8.0 meaning
(`activeGenerations > 0`).

The first throughput-oriented experiment used the original strict gates
(isolation, ≥20% aggregate throughput over a serialized pair, TTFT, memory,
cancellation). That specific benchmark missed +20% on both profiles (ratios
0.899 on Qwen3.6-35B-A3B text-only and 1.088 on Qwen3-4B), and the 35B also
missed its TTFT and memory gates. These remain measurements, not hard gates for
the revised Peix task-overlap objective.

The Peix-like stand-in (`--mode peix-like`) runs independent tasks against one
Mei process, verifies a four-task burst queues two tasks before any slot release,
checks task/result isolation, tools/structured output and cancellation-peer
isolation, then compares against one-slot serial mode. On Qwen3-4B-4bit the
functional/resource gates passed in **10/10 paired runs**: interactive TTFT p95
was 1.486 s over 30 samples (serial 3.552 s), with at least 12.25 GiB
reclaimable memory, no pressure warnings or swap growth; burst makespan was a
median 1.42× faster than serial. Qwen3.6-35B-A3B text-only failed the 4-GiB
memory reserve in the base, named-profile, and 25-GiB memory-cap trials (3.32,
3.43, and 3.37 GiB respectively), despite no pressure warnings or swap growth.
It is not accepted for this workload on the tested device. Memory pressure is
not established as the cause of the 35B result. Peix's actual durable
orchestration is still unverified because its agent harness does not yet exist.
Full evidence: `artifacts/concurrent-generations-rlog.md`.

The pinned vmlx revision also produced an intermittent SIGTRAP when an
experimental path constructed two prompt prefills concurrently; that path was
reverted, and this candidate keeps prefill serialized on the engine actor.
**One slot remains the default, overlap remains opt-in and capped at two, and
the 4B result does not generalize to other models/devices.**

## [0.8.0] - 2026-10-12

Bounded admission and a cancellable lifecycle in front of the strict
single-flight execution slot — the first implementation slice of the
inference-scheduling plan for Peixinho (Kiem plan `820814e1`, stages 3–4).
Execution stays one generation at a time; overlapping generation is still not
enabled. Requests may now carry the Mei-local `mei_priority` field
(`"interactive"` default, `"background"`; the unqualified `priority` field
used by other OpenAI-compatible servers, e.g. vLLM's integer scheduling
priority, is ignored): queued interactive requests
outrank queued background requests, FIFO within a class, and priority never
preempts a running generation. A queued background request can be overtaken
indefinitely by continual interactive arrivals; the only bound is the finite
`--queue-wait-ms` budget (with `--queue-wait-ms 0` there is none). The
waiting queue is bounded by
`--max-queue-depth` (default 32; 0 = no queue) — an over-limit arrival gets
HTTP 429 `rate_limit_error` / `queue_full` without being enqueued — and the
wait budget is `--queue-wait-ms` (default 600000; 0 = unlimited) — an
expired wait gets HTTP 503 / `queue_timeout` without ever starting. Both
defaults are provisional until the plan's benchmark stage measures the
interactive latency ceiling.

Cancellation now propagates end to end: a client disconnect removes a queued
request without running it, and stops a running generation (the pinned vmlx
`generateTask` checks cancellation per decode token and its chunked prefill
per chunk) with the slot released exactly once, after the generation's own
drain and cache store. A cancelled streaming run terminates without a
`.finish` event, so no client ever sees `finish_reason: "stop"` for a
truncated answer, and the request log records `finish: "cancelled"` — for
structured requests too, whose incomplete root is the expected result of the
stop and is never surfaced as a structured-generation failure.
Streaming responses no longer send their SSE headers before the engine
produces its first event, so any failure before that first event (an
admission refusal, a pre-generation error, a structured-constraint failure
with no event) is delivered as a real HTTP status instead of an empty 200;
clients whose header timeout is shorter than queue wait + time-to-first-token
must allow for that. `GET /v1/mei/status` gains a
`scheduler` block (queue depth and priority mix, overload/cancellation
counters, slot releases, queue-wait and cancellation-to-slot-release
timings), and the `--request-log` JSONL gains `priority` and `queue_wait_ms`
per run. Full contract: `docs/INFERENCE-SCHEDULING.md`. Verified by
model-free tests (`RequestSchedulerTests`, `CancellableStreamTests`,
`AdmissionContractTests`, scheduling-flag cases in
`ServerConfigParsingTests`) and a 10-check live HTTP integration run against
the packaged Mei 0.8.0 binary with `mlx-community/Qwen3-4B-4bit`. The live run
covered real 429-before-SSE refusal, `mei_priority`/standard `priority`
handling, disconnect cancellation, and interactive-before-background order;
it is scheduler/HTTP lifecycle evidence, not a model-quality claim or evidence
for overlapping generation.

## [0.7.1] - 2026-10-05

Strict structured output now passes the exact buffered and streaming CoCore
canaries on Qwen3.6 text-only, Qwen3.6 vision (text-only requests), and aligned
Ornith. The previous tokenizer grammar could admit an escape prefix that no
schema-valid key/value could complete, leaving no legal next token; repeated
JSON-whitespace tokens could also consume the entire token budget without
starting a value. The grammar now rejects infeasible escape/surrogate prefixes,
and the token mask bounds consecutive whitespace-only tokens while a value is
incomplete. Both changes preserve token-level enforcement and fail-closed
responses; no prompt-only JSON instruction or output repair is used.

The runtime fix at commit `ea5a67a` passed the live 9-test Mei acceptance
suite on all three checkpoints; that commit is included in 0.7.1, with the
version constant as the only later product-source change. CoCore's
attached-engine canary separately read back `structured_output=true` for all
three. Its tool-call canary passed on aligned Ornith, but not on the two
Qwen3.6 profiles; tool-call support is a separate capability. The Qwen3.6
vision test used text input only; image-conditioned structured output was not
exercised. CoCore's LaunchAgent/provider record is not automatically
reconfigured by this release.

## [0.7.0] - 2026-10-02

Strict structured output is now available through token-level constrained
JSON generation. The supported `json_object` and strict `json_schema` subset
includes recursive objects and arrays, item-count limits, nullable scalar
unions, scalar enums, and exact-decimal numeric bounds and `multipleOf`.
Unsupported or unsatisfiable schemas fail before generation; invalid token
continuations are masked or fail closed. Structured-output compatibility is
model-specific: live CoCore canaries and the 9-test acceptance suite passed
with `mlx-community/Qwen3-4B-4bit`; the live canaries failed closed on
Qwen3.6 and Ornith, so those models must not be advertised for structured
jobs until their canaries pass.

The numeric grammar fixes integer satisfiability for fractional `multipleOf`
and the first-item bypass at `maxItems: 0`. It also computes feasible
integer-prefix windows directly instead of scanning every intervening decade.
In a reproducible synthetic 20k-token adversarial scan, the `1e300`-bound
prefix case fell from 17.84 s to 73.56 ms; this is a focused grammar benchmark,
not a model throughput claim. The full 337-test suite passed.

## [0.6.1] - 2026-09-26

A hardening patch on top of 0.6.0, with no dependency change — the vmlx pin
stays `fef563a5`. Metallib provisioning and release packaging stop reusing a
Metal library built for a different MLX version and prefer the binary's own
source-built Cmlx kernels; streaming answers leave the post-token
finalization tail off the client's critical path; the vmlx decode-policy
switches are visible in the startup log; and the reference launcher script
starts a server again. No inference, admission, or quality behaviour is
claimed to change.

### Fixed

- **Streaming answers no longer wait for post-token finalization.** vmlx
  yields `.info` as soon as generation completes and then keeps working — the
  GPU drain, the cache store and the advisor drain run before the stream
  ends. Mei answered only on stream termination, so every streaming turn paid
  that tail before the client saw its finish frame and usage. The finish
  frame is now emitted at `.info` while the single-flight lock is still held
  through producer end — the next request still cannot race the cache store —
  and the no-`.info` fallback keeps the previous behaviour. The run log gains
  `finalize_ms` (from `.info` to producer end); on a truncated 12-layer proxy
  (self-comparison only — not a product benchmark) the client-visible
  completion point moved 27-35 ms earlier, with byte-identical generated
  text, `finish_reason` and usage. The completion blocks in the streaming,
  non-streaming chat and `/v1/completions` paths are consolidated into one
  helper (commit `8529b37`).
- **The reference launcher could not start a server at all.**
  `scripts/start_mei_server.sh` passed the removed
  `--optimization-profile auto|generic|ornith` flag, which both shipped
  binaries reject outright, so every launch through the script exited 2
  before loading a model. `MEI_MODEL_PROFILE=<name>` now feeds
  `--model-profile` (omitted when unset, so the server runs on architecture
  defaults and says so at startup), and the obsolete
  `MEI_OPTIMIZATION_PROFILE` fails fast naming its replacement. The benchmark
  path never noticed — local-model-bench keeps its own (correct) copy of this
  launch logic. New `scripts/test_start_mei_server_flags.sh` checks the
  removed flag is gone, the guard fires, and every flag the script hands the
  binary is accepted by that binary (commit `0abbc5a`).
- **Stale `mlx.metallib` reuse across MLX version changes.** Build
  directories are reused across vmlx pins, and a colocated library was
  re-accepted on a structural check alone — even when its provenance named a
  different vendored MLX (e.g. a 0.31.1-era library under the 0.32.2
  runtime). Provisioning now reads the `vendored_mlx` recorded in the
  provenance sidecar and re-provisions when it disagrees with the derived
  runtime version (commit `25478fe`).

### Changed

- **Metallib provisioning and packaging prefer the source-built Cmlx
  kernels.** With Xcode's Metal Toolchain installed, SwiftPM's build emits the
  pinned checkout's own `mlx-swift_Cmlx.bundle`; provisioning copies that
  build product ahead of any cached or wheel library. An explicit
  `MEI_METALLIB_BUILD_DIR` makes a missing bundle fatal instead of silently
  selecting a wheel, and packaging sets it automatically to the selected
  binary's build directory — release packaging is source-first and
  fail-closed, never an unrelated wheel discovered on the packaging machine.
  The provenance sidecar records the source path, SHA-256, selected checkout
  revision (`vmlx_checkout_revision`) and vendored MLX version (commit
  `83087c3`).
- **Decode-policy switch values are logged at startup.** A vmlx re-pin can
  turn an upstream default on under a model family while every local setting
  stays silent — exactly how the 0.6.0 regression hid (upstream #455 made
  compiled routed-MoE decode the default for text-only `qwen3_5_moe`, an
  experiment this repo had already measured at -9.7% short decode and
  rejected). Startup now reports every decode-policy switch with its
  effective value and source (`operator`, `mei-profile`, or
  `upstream-default`); the operator's environment is snapshotted before any
  `setenv`, so the two sources stay distinguishable. The release runbook
  gains the matching re-pin step: a throughput gate, not only a correctness
  gate (commit `0772ba3`).

### Docs

- The source-first provisioning path is documented in `docs/DEVELOPMENT.md`
  and the release runbook (Metal Toolchain prerequisite, strict packaging)
  (commit `83087c3`), and the active docs that still used the removed
  `--optimization-profile` spelling are fixed: `docs/ARCHITECTURE.md`'s
  "Optimization profiles" section and the Qwen3.6/Nemotron launch examples in
  `docs/MODELS.md`. Historical release notes keep their original text
  (commit `0abbc5a`).

## [0.6.0] - 2026-09-25

The CoCore attached-engine integration is fixed, every model gets the
alignment warning, the release tooling stopped packaging stale binaries, and
the vmlx engine advances to the pushed fork `main`.

### Fixed

- **Nested OpenAI `tool_choice` function names are honored.** The OpenAI
  forced form `{"type": "function", "function": {"name": ...}}` puts the name
  inside `function`; Mei only read a top-level `name`, so a client forcing a
  tool that way — CoCore's attached-engine canary included — never pinned the
  call (`tool_choice` became `required` with no name to bind to), and the
  model was not advertised for tool-calling jobs. The nested `function.name`
  is now read when no top-level `name` is present, so the forced canary is
  actually pinned to `report_status` and passes (commit `2be7975`, covered by
  `OpenAITypesTests.testCoCoreForcedToolCanaryPinsReportStatus`).
  `response_format` remains **unsupported**: the structured-output canary
  still fails by design, and CoCore does not advertise schema jobs for Mei.
- **Alignment warnings for every model, not only declared profiles.** The
  misaligned-weights warning was gated behind a per-profile
  `requiresAlignedWeights` flag that not every profile set, so a community
  quant crashed with no explanation when realignment would not fit — measured
  up to a hard Metal OOM on a 32 GB machine (18.2 GB of realignment on top of
  20 GB of weights). Startup now checks alignment for every model and, for
  profiles that declare it, still says which repack the settings were
  measured on (commit `50fd9ab`).

### Changed

- **vmlx-swift re-pinned** `44461ffd` -> `fef563a5`, the pushed `main` of
  [`tijs/vmlx-swift`](https://github.com/tijs/vmlx-swift). The fork `main`
  integrated two upstream syncs plus the Bonsai 2 Prism-Hadamard work
  (default-off gated, integrated by `f1c428d1`) and the `quantization_config`
  alias — 151 commits past the old pin (133 upstream, 18 fork-side), with the
  MLX C++ submodule at 0.32.2 (was 0.31.1 at the 0.4.2-era pin). The upstream
  side brings Spark 2.5 prefill fusion, rotating-cache boundary snapshot
  reuse, MiMo V2.6, ModernBERT and Linux CI builds. That is
  **upstream-integrated, not Mei-validated**: no model Mei serves has a
  profile for those additions, and Mei's acceptance matrix is unchanged. This
  is a different line than the sync `23551729` prepared and held back during
  0.5.0 (that commit is not an ancestor of the new pin). Every
  Mei-maintained fork commit — including the former local-only `318a4e68` —
  is now in the pushed fork `main`, so a pure source build of this tag needs
  no local SwiftPM edit.

### Release tooling

- `scripts/package_release.sh` refuses to package a binary older than the
  sources it ships (commit `a860630`): during 0.5.0, `--skip-build` packaged
  a previous-day binary that contained none of the release and printed
  "packaging OK".
- The release runbook now asserts instead of observing (commit `68decd5`):
  `git merge-base --is-ancestor v<tag> main` finishes the merge-back step,
  because `git checkout main` can fail inside a release worktree and the
  subsequent merge reports "Already up to date" while pushing an untouched
  ref — three false successes 0.5.0 hit.

### Docs

- README rewritten around the models actually served: it names the model to
  take (Qwen3.6 35B-A3B text-only), stops calling Ornith the default, and
  cuts stale history (commits `5d5ab55`, `b766dad`, `fd39794`).
- The OpenAI-compatible Chat Completions contract is frozen in
  `docs/OPENAI-COMPATIBILITY.md` and the CoCore attached-engine integration
  documented in `docs/COCORE.md` (commits `e795592`, `2be7975`, `bdf99d8`).
- `AGENTS.md` is trimmed to a project guide (commit `950e8c2`).

## [0.5.0] - 2026-09-12

Pick your model by name and get the settings we measured for it.

### `--model-profile` — one flag selects everything for a supported model

```
mei --model-dir DIR --model-profile qwen3.6-35b-a3b-text
```

The profile carries the chunked-prefill step, cross-conversation anchor
boundaries, the generation cap and the architecture handling together, because
those have different optima per model. Every value is traceable to a
measurement recorded in the profile's own `provenance` string.

Profiles also pin the HuggingFace repo and an exact revision — not `main` —
because the settings are calibrated to one artifact, and an upstream re-export
that silently invalidates them would be miserable to debug later.

### Anchors ship on for one model of three

Cross-conversation prefix anchors cut the cold prefill of the shared
system+tools preamble. Measured on every supported model, same protocol:

| model | prefill/turn | quality cost | anchors |
|---|---|---|---|
| Qwen3.6 text-only | 5.20 → 3.04 s (−42%) | none, across all 25 tasks | **on** |
| Ornith 1.5 | 4.64 → 2.82 s (−39%) | 2 stable tasks | off |
| Qwen3.6 vision | 4.36 → 3.40 s (−22%) | 1 stable task, both pairs | off |

Every figure above is measured cold, with each arm on its own cleared KV cache,
and scored against a noise floor derived from repeats of the *same* config.

An earlier version of this table said anchors were free on both Qwen3.6
variants. That came from A/Bs whose two arms shared one never-cleared cache —
which is precisely the defect that produces "no difference between the arms".
Re-measured, the vision variant costs `hermes_ops-targeted-edit` in two
independent pairs, deterministically: 272 completion tokens and a successful
`patch` call without anchors, 2401 tokens and an empty tool-call list with them.
Its prefill benefit is also less than half what was claimed.

Where anchors hurt, they do not produce a worse answer — they stop the model
calling tools at all. Ornith and Qwen3.6 vision both fail that way. The
text-only build of the same checkpoint, with the vision tower removed, shows no
cost on any task, and has the largest benefit of the three.

All three change what the model writes — chunked prefill is not bit-reproducible
on a GPU, so splitting it to capture a boundary shifts the last bits. Only
Ornith pays a task for it, which is why this is a per-model setting and not a
global default.

### Prefill step, for real this time

0.4.1's notes described choosing the prefill step from the device's recommended
working set. That never shipped (see the correction under 0.4.1). It ships now,
in a different shape.

A profile states the step it was **measured** at, so naming a model gives the
same answers on every machine that can afford it. Where a device cannot, the
step is reduced to 512 **and the reduction is printed**, naming what was given
up and how to override it:

```
mei: WARNING prefill step reduced 1024 -> 512. This device reports a
recommended working set below 26000000000 bytes, so the 1024-token step this
model profile was measured at does not fit.
```

Announcing it matters more than it might look. Chunked prefill is not
answer-invariant on this architecture, so the two steps are two different
configurations, not a fast one and a slow one — an operator comparing output
against our published numbers needs to know which they are running. 0.4.1's
design chose silently.

`ornith-1.5-35b-a3b` also now pins its step explicitly at 1024. It had been left
unset, which meant it inherited the architecture default of 512 — while every
Ornith measurement this project publishes, including the ones quoted in that
profile's own description, was taken at 1024.

### Why you name the model instead of Mei detecting it

The supported models are not distinguishable from their metadata. Ornith 1.5
and Qwen3.6 text-only report the same `model_type`, the same architecture and
the same layer topology. Telling them apart would mean keying behaviour off
incidental fields like `transformers_version`, which breaks the moment an
upstream re-export changes them.

Mei still detects the *architecture*, which is what keeps an unnamed or unknown
model safe — it simply will not guess which specific model you have, and says
so at startup when it is serving an architecture it has profiles for.

### Ornith now points at a published aligned repack

`ornith-1.5-35b-a3b` pins
[`Tostibrown/Ornith-1.5-35B-A3B-MLX-4bit-aligned`](https://huggingface.co/Tostibrown/Ornith-1.5-35B-A3B-MLX-4bit-aligned):
the official weights, bit-identical, repacked so every tensor starts at a
naturally aligned offset. The published checkpoint leaves 1,421 of 1,757
tensors unable to be mmap'd, so MLX copies them into anonymous RAM at load —
**24.28 GB resident instead of 19.55, and 117.6 s instead of 36.7 s for a fresh
80k-context prefill**. The entire difference is a few bytes of padding per
shard's JSON header, and none of it is visible from the outside.

### The upstream vmlx sync is NOT in this release

0.5.0 stays on `44461ffd`, the same engine revision 0.4.2 shipped.

The sync (`23551729` — that same capture work plus 30 upstream commits) was
prepared for this release and pulled back out of it. On the coding and tool
suites it costs `hermes_ops-multi-step-chain`, a task that does not otherwise
vary: two independent runs on that pin, from different configs on different
days, produced **byte-identical** failing trajectories — the same 15 tool calls
in the same order. Scored against this model's measured noise floor that is
18/19 stable tasks against 17/19, and 8 of the 10 tasks whose output is recorded
generate differently under it.

Nothing was given up by holding it back. `44461ffd` is the tip of the
prefix-capture work and a strict ancestor of the sync, so every cache fix
`--ssm-anchor-boundaries` depends on is present. The 30 upstream commits are
MTP, Flash-attention, Spark2.5 and MiniCPM5 work that no model Mei has a profile
for uses.

It will land when the regression is understood, not before.

### Removed

- **`--optimization-profile`.** Naming the model selects its architecture too,
  and two flags to keep in sync was the confusion this replaces.
  Migrate: `--optimization-profile ornith` → `--model-profile ornith-1.5-35b-a3b`.
  Omitting it entirely is also fine — you get architecture defaults.
- **Gemma 4 special-casing.** That model was discarded as a candidate, so its
  prefill-256 rule and disk-KV entries went with it. No compatibility shim.

## [0.4.2] - 2026-09-12

Out-of-the-box prefix reuse, and instrumentation to prove where a turn's time
actually goes.

### `mei --model-dir DIR` now reuses its cache without being told to

The qwen3_5_moe hybrid cannot restore from the paged in-memory tier, so a bare
server re-read the whole conversation on every turn while reporting cache
reuse as enabled. It now gets a disposable disk KV tier by default, like the
other topologies that need one. Measured bare, four turns of a growing
conversation: **246 s -> 66 s**. The acceptance probe reaches 13/13 on a bare
server where it previously needed an explicit `--kv-cache-dir`.

### `--request-log` — one JSON line per generation run

Records prompt and cached token counts, prefill and generate milliseconds,
peak memory and the finish reason. `runner/analyze_request_log.py` in the
benchmark repo turns it into a per-turn decomposition of prefill, generation,
server gap and the interval between turns.

This is what made the per-turn overhead question answerable rather than
arguable. On the shipped configuration it showed prefill at 4.64 s/turn against
a server gap of 0.26 s — the gap was never the problem — and that eight cold
prefills of the ~20k system+tools preamble accounted for 46% of all prefill
time, 18.6% of the suite's wall clock, in eight requests.

### Fixed

- A restored cache no longer freezes its stored boundary at the SSM anchor.
- The advancing boundary costs one template render per turn instead of the
  full canonical set (~4.4 s/turn on a long transcript).
- `testOrnithMoeModelKeepsKVCacheDirEmptyDefault` asserted the exact contract
  this release reverses; it was never updated and `swift test` was red on the
  branch. No gate ran unit tests, so it would have shipped.

## [0.4.1] - 2026-09-11

A correctness fix to prefix reuse, and an end to needing flags to get good
behaviour.

### Prefix reuse restores faithfully now

0.4.0 shipped cross-conversation prefix reuse, but the prefill boundary capture
almost never produced a usable snapshot, so the post-answer store fell back to
`cacheSnapshotForBoundary` — which replays the prefix through the model for any
topology it cannot trim. Restoring that re-derived state **changes greedy
output**. Three linked defects, all fixed in vmlx `4a1069a4`:

- the capture asked `boundarySplit` for a boundary that helper rebases itself,
  so every capture landed `promptCount - headCount` tokens short (5 on Ornith,
  this template's generation-prompt suffix) and the store was correctly refused
  for an offset mismatch;
- captured snapshots were keyed by the head's *local* length, which equals the
  absolute boundary only when the cache started empty;
- the inner capture filtered stable boundaries against that same local length,
  so after a restore every boundary beyond the remaining slice was skipped.

**Measured.** A restored prefix now reproduces cold output byte-for-byte — 5 of
5 prompts identical in text, tool calls and completion tokens, with the cold leg
asserted at `cached_tokens` 0 and the restored leg at 20,375, fresh server and
KV directory per leg. It stays exact with 422 tokens of tail.

A restoring request also no longer pays a post-answer re-derive: on a 20k shared
prefix the first restoring conversation goes **53.4 s → 1.7 s**, and eight
conversations sharing a system prompt go 117.7 s → 65.4 s. That cost is paid
once per stored boundary, so it is a one-time saving per cache rather than per
turn.

### `mei --model-dir DIR` is now a complete command

The operator should not have to know a flag exists to get good behaviour.

- `--served-model-id` is optional, defaulting to the bundle's directory name and
  reporting it at startup.
- The `ornith` profile applies the settings this project measured as best:
  `VMLX_ENABLE_UNSAFE_COMPILE=1` (+9.0% short decode on Ornith, +9.8% on Qwen3.6
  text-only, gated on token equality because that flag fails silently rather
  than loudly) and a `--max-tokens` of 8192 (the 32768 default let one
  degenerate request generate 32,768 tokens over 1,156 s, burning 19.3 of a
  run's 40.1 minutes).
- `--ssm-anchor-boundaries` implies a durable KV tier. It previously did nothing
  at all on `qwen3_5_moe` bundles unless `--kv-cache-dir` was also passed —
  silently, with the startup line still reporting the cache as enabled.
- Startup names any setting that will not apply to the loaded topology:
  `--kv-bits` on recurrent topologies, anchors without a durable tier.

Explicit settings always win; every automatic choice is printed.

### Prefill step is chosen from available memory

> **Correction (2026-09-12): this did not ship in 0.4.1, and did not ship in
> 0.4.2 either.** The implementing commit reached a release-candidate branch and
> no tag — `git show v0.4.1:Sources/MeiCore/ModelOptimizationProfile.swift`
> contains no working-set logic at all, while this section is present in
> `v0.4.1:CHANGELOG.md`. In both releases the `ornith` profile took a flat 512.
> The device check is real as of 0.5.0, in the clamped form described in that
> release's notes. The section is corrected rather than deleted, because the
> published notes claimed it and readers of those tags deserve to find out why
> their prefill step never changed.

The `ornith` profile took 512 while 1024 was measured faster. Now it picks from
the device's recommended working set. Measured at 54,016 tokens: 512 gives
311 tok/s prefill at 22.72 GB peak, 1024 gives 337 tok/s (+8.4%) at 23.77 GB. At
the full 65,536-token cap that lands near 26.2 GB against a 26.8 GB recommended
set — it fits a 32 GB machine with about 0.6 GB to spare and nothing smaller,
so it is a device check rather than an unconditional default.

## [0.4.0] - 2026-09-08

Prefix reuse across conversations, Laguna XS 2.1 support, and the end of a
per-turn re-derive that was costing ~60 s on every warm request.

### Cross-conversation prefix reuse (opt-in, `--ssm-anchor-boundaries K`)

An agent harness sends the same large system prompt and tool schemas on every
turn of every conversation. That shared prefix was re-prefilled from cold every
single time: measured 60.7 s for a 20,394-token Hermes prompt, on every request,
in every session. Three defects, all fixed here:

- **The anchor offsets were always empty.** `SSMAnchorBoundaries.compute`
  requires a prefix-additive chat template — rendering `messages[0..<i]` must
  produce a token prefix of the full render. Qwen 3.5/3.6 violates this at the
  system boundary: the system message rendered alone *with tools* is 21,834
  tokens against 20,394 for the full system+user render. The additivity
  self-check therefore returned `[]` (correctly, given its contract) and the
  feature was inert on exactly the prompt shape it was built for. Added
  `SSMAnchorBoundaries.computeByDivergence`, which renders the full template with
  one message substituted and takes the longest common token prefix. It assumes
  nothing about the template. `compute` remains the fallback.
- **Mei never declared the boundary reusable.** vmlx's post-answer store loop
  iterates `LMInput.cachePrefixTokenCounts` and, for a hybrid cache, persists
  only boundaries also listed in `cacheStablePrefixTokenCounts` — the field
  documented as "deliberately persisted for reuse by unrelated new chat
  sessions". Mei passed neither, so the only stored boundary was the
  generation-stripped one, which already contains the current turn's user
  tokens; its content key never matched another conversation.
- **Every warm turn re-derived a boundary already on disk.** See below.

Measured on both production targets, real 20k-token Hermes prompt:

| | Ornith 1.5 35B-A3B | Qwen 3.6 35B-A3B text-only |
|---|---|---|
| cold, first ever | 122.9 s | 120.3 s |
| second conversation | **1.75 s** | **1.78 s** |
| new process, same KV dir | **1.79 s** | **1.82 s** |

The cold request is a one-time cost per unique prefix and is amortised across
every later conversation, including across process restarts.

**Correctness gated.** Restored output is byte-identical to cold on content,
`reasoning_content` and `tool_calls`, on every restoring row — after a
determinism baseline proved two identical cold servers agree byte-for-byte.

Default-off. `--ssm-anchor-boundaries 0` (the default) is unchanged behaviour.

### `hasDurableDiskEntry` no longer demands a companion that is never written

For disk-only MambaCache hybrids (Ornith, Qwen 3.5/3.6 GDN MoE, Qwen 3.8-27B)
the recurrent state round-trips inside the v2 payload as `mamba_{i}_state0/1`.
`storeAfterGeneration` deliberately writes no separate SSM sidecar for them, and
`hasRequiredHybridSSM` accepts a fetched entry without one for the same reason —
but `hasDurableDiskEntry` demanded a *validated* sidecar regardless. The check
was therefore permanently false on those models, and the post-answer store loop
re-derived every boundary on every warm turn, replaying the whole prefix through
the model after the answer had already streamed. The disk write that followed
was then correctly skipped as already-validated, so the work produced nothing.
Measured ~60 s per turn on a 20k prefix. Now gated on the same flag the store
and fetch paths use. (vmlx `654eb455`.)

### Laguna XS 2.1 MLX support

- Unwrap a leading `language_model.` prefix in sanitize.
- Normalize the routed gate layout before load dequantization, fixing
  `Unhandled keys [e_score_correction_bias, proj]`.
- Compile the routed SwitchGLU separated decode for the exact affine S-2.1 XS
  MoE topology only; other model families are unaffected. Focused regression
  coverage added.

### Diagnostics

- `MEI_ANCHOR_TRACE=1` prints the anchor computation: message roles, per-prefix
  token counts, and the resulting offsets or the reason they were rejected.

### vmlx

Re-pinned to `654eb455` (`mei/0.4.0` = the 0.3.0 pin plus the three Laguna fixes
and the durability fix above). The C3 checkpoint-fused `gate_up_proj` experiment
is deliberately **not** included: it loads at zero memory cost and is
token-identical, but measured -2.9% short decode and neutral prefill, so one
wider gather loses to two narrower ones on this hardware.


## [0.3.0] - 2026-09-07

Re-pins vmlx-swift onto the Mei fork synced with 37 upstream commits, and makes
the MLXPress cold-weight tier reachable. Measured on the two active
`qwen3_5_moe` targets (Ornith 1.5 35B-A3B, Qwen 3.6 35B-A3B).

### Changed

- **vmlx-swift re-pinned** `91fed8be` -> `e37d1d59`: the fork's `main` merged
  with 37 upstream commits (clean, zero conflicts, all six fork commits
  preserved). Measured against the old pin on Ornith: short decode neutral
  (66.59 -> 66.28 tok/s), **30k decode +3.0%** (40.40 -> 41.63), peak +0.30 GB;
  four 700-token greedy temp-0 generations token-for-token identical.
  Taken primarily for the correctness fixes it carries, not the speed:
  - `a6252bc1` cache restore fails closed when attention and recurrent offsets
    disagree with the matched boundary — the upstream fix for **Ornith loops**
  - `2c036567` / `45bcb1de` DiskCache publishes rows atomically, fails closed on
    a short file, and never stores or restores NaN/Inf — our KV disk tier
  - `36b7396f` the safetensors healer is opt-in and no longer rewrites a user's
    original model files by default (it had been mutating staged checkpoints)
  - `5a63b9be` / `97676e19` wire a loaded model's weights so big bundles stop
    swapping, but only when the model fits a safe physical-RAM reserve

### Added

- `Engine` now passes `jangPress: .default` to `LoadConfiguration`, making
  MLXPress axis E (the routed cold-weight tier) reachable. `LoadConfiguration`
  defaults `jangPress` to `.disabled`, which short-circuits before any
  environment lookup, so **`MLXPRESS=N` was silently inert on every previous
  Mei build**. Verified engaged: `MLXPRESS=70` advises 10.5 GiB cold, `95`
  advises 14.2 GiB, and the mmap tier indexes 10,240 experts across 40 layers.
  No throughput cost (64.0-67.4 tok/s short, 40.4-40.6 at 30k across settings).

  It reclaims **nothing** on this configuration, and that is worth stating: a
  19.5 GB mmap'd model shows only ~150 MB `phys_footprint` and ~1.1 GB RSS, so
  the weights are clean file-backed pages macOS already evicts without any
  `madvise` help. RSS is flat across `MLXPRESS=0` vs `95` in both soft and force
  modes. Shipped because it makes the tier reachable at all — for a future model
  or host where weights are not mmap-clean — not because it helps here.

### Notes for operators

- `VMLX_ENABLE_UNSAFE_COMPILE=1` measures **+9%** short decode on both targets
  (Ornith 66.36 -> 72.32, Qwen 3.6 66.65 -> 73.21) with token-for-token
  identical greedy output, and is re-verified against this pin. It is **not**
  enabled by Mei; it is set per-deployment. Mei's one-model-per-server-process
  design makes the Osaurus #1173 model-switch corruption that gates it off
  structurally unreachable, but the macOS Tahoe Metal JIT bug
  (MLX #3329/#3201/#3256) is a separate live risk — **re-verify token equality
  after any vmlx re-pin before relying on it**.
- Two optimizations were implemented, measured, and **rejected**: enabling the
  compiled routed-MoE region on the LLM path (`compileSeparatedDecode: true`)
  costs **-9.7%** short decode and -4.9% at 30k, and graph-traced compiled
  decode fails a greedy token-equality gate outright. Neither is in this
  release.

## [0.2.0] - 2026-09-06

First **stable** Apple Silicon release: the prebuilt CLI/runtime bundle + a
Homebrew formula, promoting the `0.2.0-alpha.1` runtime work to a downloadable,
easy-to-install release. Tagged `v0.2.0` at `6a53cb0` (2026-09-06), on top of
the streaming tool-call fix `67e897e`.

### Added

- Reproducible packaging (`scripts/package_release.sh`): builds the release
  binary, provisions the version-matched `mlx.metallib` (mlx 0.31.1) via
  `scripts/prepare_metallib.sh`, assembles a `dist/mei-<version>-macos-arm64/`
  CLI/runtime bundle (`bin/mei` + `bin/mlx.metallib` + provenance + docs), tars
  it with a stable member order, and emits the SHA-256 checksum. Verifies the
  binary is arm64 and reports exactly `mei <version>` before packaging.
- Packaging smoke checks (`scripts/test_package_release.sh`): validates the
  tarball + checksum round-trip, extracted structure, `bin/mei --version ==
  "mei 0.2.0"` (the offline API/version identity proxy), Metal-library
  presence, and that no weight blobs (`*.safetensors`/`*.gguf`/`*.bin`) are
  bundled.
- Homebrew formula `tijs/tap/mei` (`brew install tijs/tap/mei`): installs the
  packaged `mei` binary + colocated Metal libraries from the anonymous GitHub
  release-download URL, with a `test` block asserting version + Metal-library
  presence.
- Stable release notes: `docs/RELEASE-0.2.0.md` documents install paths
  (Homebrew + manual download), the weight-separation boundary, and the
  reproducible build path.

### Changed

- `ServerConfig.version`: `0.2.0-alpha.1` → `0.2.0` (`mei --version` now prints
  `mei 0.2.0`).
- `README.md`: install section now leads with the Homebrew formula and the
  downloadable binary bundle.
- This stable release is the `0.2.0-alpha.1` runtime plus the streaming
  tool-call fix (commit `67e897e`, distinct SSE indexes for multiple tool
  calls) — see `CHANGELOG.md` `[0.2.0-alpha.1]` for the full inherited runtime
  work.

### Removed

- `ornith-ai/Ornith-1.5-9B-MLX-4bit` removed from the active model lineup
  (`configs/model-lineup.json`): the upstream repository became unavailable
  (2026-09-04), so the fallback option could never stage. Historical 9B
  artifacts and benchmark rows are preserved in `artifacts/` and remain
  untouched. The `mei-ornith9` worker option was dropped from
  `docs/WORKER-MODEL-OPTIONS.md` (port 8028 is no longer a Mei backend port);
  stale profile entries, if any, fail closed by connection refusal.

### Docs

- `README.md` Models section reconciled to the measured four-model state:
  Ornith-35B 30k decode 47.5-50.3 t/s (3 repeats) with the fitted env-gated
  config, Qwen3.8 30 t/s hardware-ceiling record, Gemma4 fuse-gate lever and
  GGUF A/B result, Heretic 30k 3-repeat and GGUF A/B results — each citing
  its committed artifact under `artifacts/` (see also the consolidated
  `artifacts/four-model-gate-matrix-20260904.md`).

### Release status

Published. Tagged `v0.2.0` at `6a53cb0` (2026-09-06) and released as a public,
non-preview GitHub release. The Homebrew formula `tijs/tap/mei` is live
(`brew install tijs/tap/mei`) and the prebuilt Apple Silicon bundle is
downloadable from the release assets. Model weights are never bundled (see the
weight-separation boundary in `docs/RELEASE-0.2.0.md`).

## [0.2.0-alpha.1] - 2026-09-03

Source-first preview release candidate, tagged `v0.2.0-alpha.1` at `23811db`
and published as a GitHub prerelease on 2026-09-03. Ships the verified Qwen3.8
/ Gemma 4 / Qwen3.8-Heretic runtime work on top of the 0.1.0 Ornith release
and bumps the runtime version metadata. Its runtime work was subsequently
promoted into the `0.2.0` stable release.

### Added

- Qwen3.8-27B, Gemma 4 26B-A4B and Qwen3.8-Uncensored (Heretic) MLX
  loadability/acceptance evidence on the generic profile; the staged
  `mlx-community/Qwen3.8-27B-4bit`, `mlx-community/gemma-4-26b-a4b-it-4bit`
  and `orcarouter/Qwen3.8-27B-Uncensored-MLX` 4-bit checkpoints are loadable
  and acceptance-gated (see `configs/model-lineup.json` for per-model status,
  exact revisions, digests, quant settings and measured results).
- Model-aware disposable on-disk KV default extended to Gemma 4 bundles
  (`model_type` `gemma4`/`gemma4_text`): exact-repeat prefixes never restore on
  the in-memory-only paged tier for this family, so with `--cache-reuse` on and
  no explicit `--kv-cache-dir` they now default to a disposable on-disk cache
  under the OS temp directory, matching the existing dense
  qwen3_5/qwen3_8 default. Explicit `--kv-cache-dir` always wins;
  `--cache-reuse false` keeps caching fully disabled; the MoE/Ornith
  `qwen3_5_moe` family is untouched. `needsDiskKVTier` /
  `diskKVRequiredModelTypes` replace the former
  `denseQwen35NeedsDiskKVTier` / `denseQwen35KVUnsafeModelTypes` (deprecated
  aliases kept).
- Reader-facing release metadata: README logo (`assets/mei-logo.png`),
  `mei --version` now reports `0.2.0-alpha.1`, an explicit staging allowlist
  and script (`configs/release-allowlist.json`,
  `scripts/stage_release_candidate.sh`) and this release-notes file
  (`docs/RELEASE-0.2.0-alpha.1.md`).
- Gemma 4 chunked-prefill default 64 → 256, arch-scoped
  (`ModelOptimizationProfile.prefill256ModelTypes` = `gemma4`/`gemma4_text`;
  Ornith stays 512, all other models stay 64, explicit `--prefill-step-size`
  always wins, malformed metadata stays 64). Measured 2026-09-03 on
  `mlx-community/gemma-4-26b-a4b-it-4bit`: 30k fresh fill 266.5/265.3/266.2
  pps (3 cold repeats) vs ~139 baseline (+91%), peak 27.23 GB unchanged,
  30k loaded decode unchanged (~7.4 t/s), acceptance pass-set identical to
  the 64 baseline (at that time the only gate not yet passed was the
  pre-existing user-gated Gemma string-args tool schema, since cleared by the
  `ba1e9df`/`00418a5` argument-typing work). The 30k-decode row closes the
  (GGUF 37.08 t/s, MLX 5.0x slower — dense/rotating-attention cost, recorded
  as a measured constraint). Note: this change postdates the staged
  v0.2.0-alpha.1 snapshot (2026-09-03T14:27Z); any future staging refresh
  must re-run `scripts/stage_release_candidate.sh`. Evidence:
  `artifacts/gemma4-prefill-step-sweep-20260903.md`.
- Safe user-local CLI installer (commit `9593126`): `scripts/install_mei.sh`
  copies an already-built `mei` executable (and any colocated `mlx.metallib` /
  `default.metallib` / `*.provenance`) into a single user-local destination
  dir, defaulting to `$HOME/.local/bin`. Source resolution order: `--binary`,
  `$MEI_BINARY`, repo `.build/release/mei`, or `bin/mei` beside the installer.
  Refuses system / package-manager prefixes (`/usr`, `/usr/local`, `/opt`,
  `/opt/homebrew`, `/bin`, `/sbin`, `/Library`) unless `--force`; preserves an
  existing differing file unless `--force`; idempotent rerun is a no-op;
  supports `--prefix`, `--dry-run`, `--help`, `--version`; never builds or
  downloads. `scripts/test_install_mei.sh` is a deterministic, weight-free,
  server-free suite (31 checks) covering help, unknown-option exit-2,
  missing-binary failure, dry-run, install + executable bit, idempotent rerun,
  `--force` overwrite, colocated Metal companions, and the system-prefix
  guard. Documented in `docs/INSTALL.md`; README Build section points at it.
  Verified against the final release binary at `00418a5`: installed to
  `/Users/tijs/.local/bin/mei` reporting `mei 0.2.0-alpha.1`, SHA-256 matching
  the final release binary, with `mlx.metallib` / `default.metallib` /
  provenance installed alongside.

### Fixed

- Raw `/v1/completions` crash on the VLM-routed Qwen3.8-27B-4bit checkpoint
  (deterministic `SmallVector out of range`, vmlx `mlx/c/array.cpp:335`, at ANY
  length): `MLXVLM.Qwen35.prepare` requires batch-first tokens; the raw
  completions path delivered a 1-D token array. Raw and chat `LMInput` sites
  now emit `[1,T]` via `expandedDimensions(axis: 0)` — safe for both the VLM
  prepare and the rank-safe LLM default prepare. The 4-bit raw path re-gated
  PASS on the full matrix (acceptance/streaming/tool/coding/KV/long-context).
- Gemma 4 fresh chat-prefill SIGTRAP (rank-3 embedding slice in
  `Gemma4.prepare`, any prompt length): chat `LMInput` built 1-D `[T]` tokens
  and the VLM prepare embedded them directly; chat sites now emit batch-first
  `[1,T]` like the raw path and the vmlx cache-restore rebuild.
- Gemma 4 growing-transcript prefix-extension reuse (cached_tokens 0 →
  786/824 tokens restored on the disk tier; cache-ON == cache-OFF
  byte-identical outputs): vmlx fork commit `318a4e68` admits standalone
  rotating-window cache topologies to the gen-suffix-stripped boundary store.
  **This fork commit is NOT yet pushed** — it is consumed via a local SwiftPM
  edit; `Package.swift`/`Package.resolved` stay pinned to the remote revision
  `91fed8be`. Pure-source builds therefore lack this fix until the fork
  `main` advances (blocker, user action).
- Gemma 4 tool-call argument typing + explicit /v1 usage contract
  (commit `ba1e9df`): a schema-aware `ToolArgumentNormalizer` coerces fields
  whose request tool JSON-Schema type is number/integer to JSON numbers
  (string→number only when the emitted value is fully numeric), so Gemma-4's
  literal `{"a":"15","b":"27"}` spelling now reaches the API as integer
  `{"a":15,"b":27}` — matching the GGUF path — while string/boolean/nested
  fields pass through untouched. One shared `Router.usage(run:)` defines
  prompt/completion/total tokens across non-streaming chat, raw
  `/v1/completions`, and the streaming finish; streaming honors
  `stream_options.include_usage` (final usage chunk emitted only when true).
  Verified live against the final release binary: Gemma tool args integer
  non-streaming and streaming; `include_usage` true→emitted / false→omitted;
  raw `/v1/completions` integer usage with `total = prompt + completion`
  (final usage tuples (prompt, completion, total, cached_tokens), all
  integer, total arithmetic valid: `(168,22,190,0)` chat non-streaming,
  `(168,22,190,167)` chat streaming `include_usage=true` — prefix reused —
  and `(5,16,21,4)` raw `/v1/completions`). Canonical `MEIAcceptanceTests`
  vs the Ornith release binary
  (`ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit`) 5/5 PASS. Focused suites against
  the release binary: `ToolArgumentNormalizerTests` 16/16, `OpenAITypesTests`
  12/12, `ServerConfigParsingTests` 28/28, `SSMAnchorBoundariesTests` 9/9,
  `CacheRestoreTrackerTests` 6/6, `QuantizedRotatingKVCacheTests` 6/6.
  Evidence: `artifacts/gemma4-tool-api-contract-20260903.md`.

### Hardening

- Tool-argument normalization hardening (commit `00418a5`, the final head for
  this candidate): the schema-aware `ToolArgumentNormalizer` now recurses
  **every** array element against its `items` schema, so primitive numeric
  arrays (`items: {type: integer|number}`) coerce numeric strings exactly like
  object numeric properties, while string-typed items and properties pass
  through untouched; moreover numeric parsing now **rejects non-finite
  conversions** (NaN / ±infinity / overflow-to-infinity stay strings) so JSON
  serialization can never throw and silently fall back to `{}` — which would
  drop every argument. `ToolArgumentNormalizerTests` grew 9/9 → 16/16
  (strict TDD). Verified against the final release binary: exact integer
  tool args `{"a":15,"b":27}` non-streaming and streaming; all count fields
  integer with total arithmetic valid. Final binary SHA-256
  `e998782c9f2019449a73ccbeb348e91a8cb568a73a392a8ab792be7bb90aa60a`.
  Evidence: `artifacts/gemma4-tool-api-contract-20260903.md`.

### Known blockers

Full list with measured evidence in `docs/RELEASE-0.2.0-alpha.1.md`; summary:

- Fork commit `318a4e68` (Gemma4 reuse fix + cache-fetch diagnostics) is
  un-pushed; external/source-only builds resolve `91fed8be` without it.
- Qwen3.8-27B decode is below the 30 t/s primary target: 4-bit 15.66 t/s
  (sd 0.060, 3 cold repeats, peak 18.9 GB), 5-bit parity artifact 13.11 t/s —
  hardware ceiling accepted and recorded in the plan (2026-09-02); 4-bit raw
  path is fixed and re-gated.
- Ornith-1.5-35B reaches >= 30 t/s only with the env-gated fused gate/up cache
  disabled (`VMLX_FUSED_GATE_UP_CACHE_LIMIT_BYTES=0`, user-gated); MTP /
  speculative decode stays out of scope.

### Release status

Source-first prerelease, tagged `v0.2.0-alpha.1` at `23811db` and published on
GitHub as a prerelease on 2026-09-03. The validated runtime target is macOS 15+
on Apple Silicon with local MLX/Metal. Model weights are never bundled (see
`docs/RELEASE-0.2.0-alpha.1.md` for the weight-separation boundary).

## [0.1.0] - 2026-09-02

Initial public release for Apple Silicon.

### Added

- Native Swift/MLX OpenAI-compatible server for one local model per process.
- Automatic `auto|generic|ornith` runtime profile selection from model metadata.
- Validated Ornith profile: aligned checkpoint support, prefill step 512, and
  Ornith-only fused gate/up cache disablement.
- Conservative generic profile with experimental compiled decode, rotating KV
  quantization, bounded windows, and SSM anchors disabled by default.
- In-process and optional disk-tier KV/prefix reuse.
- Scoped disposable-cache cleanup and a 20 GiB free-space launch guard.
- Local vMLX patch queue pinned to an immutable upstream revision.
- Focused unit tests and release provenance.

### Changed

- Generic-profile safety default: dense Qwen3.5/Qwen3.8-lineage checkpoints
  (`model_type` `qwen3_5`/`qwen3_5_text`) crash the in-memory-only paged KV
  cache tier (vmlx `array.cpp:335`, crash trigger isolated by a bounded 2x2
  on 2026-09-02), so with `--cache-reuse` on and no explicit `--kv-cache-dir`
  they now default to a disposable on-disk cache under the OS temp
  directory. Explicit `--kv-cache-dir` always wins; `--cache-reuse false`
  keeps caching fully disabled; the MoE/Ornith `qwen3_5_moe` family is
  untouched.

### Release status

This is an initial public, source-first release. The validated runtime target
is macOS 15+ on Apple Silicon with the aligned Ornith 1.5 35B checkpoint. The
model is not bundled. Full model/GPU acceptance requires the local MLX/Metal
runtime and is not reproduced by every CI runner.

[0.2.0]: https://github.com/tijs/mei/releases/tag/v0.2.0
[0.2.0-alpha.1]: https://github.com/tijs/mei/releases/tag/v0.2.0-alpha.1
[0.1.0]: https://github.com/tijs/mei/releases/tag/v0.1.0
