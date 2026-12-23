# Choosing a model

Run `mei setup` to see which models fit your Mac right now. Mei saves your choice after confirmation. Run `mei` to start the server. All profiles accept text.

| Model | Setup tier | Use it for | Profile |
| --- | --- | --- | --- |
| Gemma 4 E4B | 16 GB | Short drafts and everyday chat | `gemma-4-e4b-4bit` |
| Majorana 1 | 32 GB | Reasoning and code questions | `majorana-1` |
| Groot | 32 GB | Local assistants and tool workflows with room for other apps | `groot-19b-a3b-text` |
| Inkling 2 Mini | 32 GB | Writing and tool calls with the [vocabulary Q4 bundle](INKLING.md) | `inkling-2-mini-mei-q4` |
| Qwen4 | 32 GB | Reasoning and code with an SSD-backed lookup table | `qwen4-35b-a3b-text` |
| Muse Glimmer 1.5 IQ3 | 32 GB | Coding and tools with DFlash2 | `muse-glimmer-1.5-iq3` |

For strict JSON schemas, use Gemma, Groot or Qwen4. See [the comparison](https://mei.computer/#benchmarks) for task results and sample animations.

Use `mei pull <profile> --dry-run` to inspect the exact download. The [model manifest](../configs/model-lineup.json) lists pinned revisions. A local `--model-dir` must contain one of the supported bundles. If an earlier saved model is unavailable, run `mei setup` to select a replacement. Existing downloads stay on disk.

## Muse Glimmer 1.5 IQ3

Glimmer uses the Magnitude IQ3_XXS text GGUF and the matching Meta INT4
DFlash2 drafter. Together they download about 12.3 GiB. Put a Metal build of
`llama-server` on PATH. The profile was tested with
[llama.cpp b13660](https://github.com/ggml-org/llama.cpp/releases/tag/b13660).

```sh
mei pull muse-glimmer-1.5-iq3
mei setup --model muse-glimmer-1.5-iq3
mei
```

Choose **Coding and tools** for a 16,384-token window including a 4,096-token
reply allowance. The profile uses low reasoning effort and enables DFlash2
with up to eight draft tokens. It serves one slot on loopback. Use
`muse-glimmer-1.5-iq3` with Chat Completions, including streaming and tools.
`/health` and `/v1/models` are available through llama-server.

## Majorana 1

[Majorana 1](https://huggingface.co/SyzygyResearch/Majorana-1) is a lossy compression
of Inkling 2 Mini. Try it for reasoning and code questions when you can wait for an
answer. Gemma leaves more memory for other apps. Mei requires 9 GiB of available
memory before starting Majorana. We recommend 32 GB or more for Majorana.
On a 16 GB Mac, start with Gemma.

```sh
mei pull majorana-1
mei setup --model majorana-1
mei
```

Mei downloads only [Majorana-1.gguf](https://huggingface.co/SyzygyResearch/Majorana-1-GGUF/tree/f095a0ed9367811a7e8aa705a7956d3563746369)
(5.71 GB) and verifies its SHA-256 before loading. Mei reads the packed weights,
tokenizer and chat template directly from this file. Swift and MLX run the
model in the same process as the HTTP server. No conversion is needed.

Majorana defaults to high reasoning effort. For short lookups, try
`mei --model majorana-1 --reasoning-effort low`. A chat request can override
that setting with `"reasoning_effort": "high"` for a harder question.

Lower effort can shorten replies and may affect accuracy. Even `none` allows
reasoning. Leave enough room in the reply for the answer, especially for
longer writing tasks. Majorana can use the entire token allowance before it
returns visible text.

Use `majorana-1` with local chat or streaming at `http://127.0.0.1:8024/v1`.
The automatic window allows up to 32,768 tokens including the reply. Mei checks
memory before each request. Check `availableContextTokens` at `/v1/mei/status`
for the current estimate. If the estimate is unavailable, the fallback is 8,192
tokens or your smaller limit. Memory pressure can prevent new requests.

New setups cap chat at 8,192 tokens, coding at 16,384 and documents at 32,768.
These limits include chat formatting and the reply. For example, the coding
preset leaves 12,288 formatted input tokens for a 4,096-token reply. A longer
prompt reduces the reply allowance. Mei rejects a prompt that fills the whole
window. If the combined request exceeds current memory headroom, reduce the
prompt or request fewer output tokens.

When memory is tight, setup shows a shorter estimate and saves the preset
maximum. Mei can use more of that window as memory becomes available.
Earlier versions saved a fixed limit. Run `mei setup --model majorana-1` again
to save a memory-aware preset. Use `mei --model majorana-1 --context-cap auto` to override
a saved limit for one launch, or pass a number from 512 to 32,768.
This profile supports one active chat on loopback.
Majorana can return native tool calls. Your client runs the function and
sends the result back in a tool message so the model can finish its answer.
See [API scope](OPENAI-COMPATIBILITY.md).

## Gemma 4 E4B 4-bit

Gemma is a good starting point for everyday questions, emails and short drafts.
This profile accepts text, streams answers, supports structured output and
returns native tool calls.

```sh
mei pull gemma-4-e4b-4bit
mei setup --model gemma-4-e4b-4bit
mei
```

When an app sends a long conversation, Mei tracks the previous speaker as
it reads each message. This saves work on chats with many turns, even
with prefix caching off. The complete history still goes to Gemma.
See the [long conversation tests](RELEASE-1.1.8.md).

When an app requests thinking in plain chat, Mei automatically leaves room
for the answer if at least 256 reply tokens are available. This check runs
with prefix caching off or with the [Gemma memory cache](RUNTIME-POLICIES.md#gemma-chat).
It skips tool calls and structured output. It does not enable thinking.
See the [timing and output checks](RELEASE-1.1.4.md).

For ordinary follow-ups the default 8K setup can reuse the beginning of two
recent chats on an M1 Max with at least 32 GiB. You can edit earlier messages
or switch chats. Mei compares the actual prompt tokens before reusing work.
Apps that send long lists of tools can also benefit when the beginning of
the prompt repeats. Ordinary conversations get priority within the same
memory limit. See the [follow-up checks](RELEASE-1.1.6.md) and
[tool measurements](RELEASE-1.1.10.md).

The [pinned MLX Community bundle](https://huggingface.co/mlx-community/gemma-4-e4b-it-4bit/tree/475b9088d29754a3379866cf5aeb6b41acd313c2)
downloads 5,179,241,512 bytes (4.82 GiB) and is governed by the
[Gemma terms](https://ai.google.dev/gemma/terms). Mei loads the language model.
The download includes image and audio weights. Mei recognizes the bundled
layout and skips those weights at startup. Your existing download still works.
After load, the MLX allocator reported 4.02 GiB active on the tested host.

**Expected fit on 16 GB.** Runs on a 32 GiB M1 Max with macOS 27.2.1
peaked at 5.11 GiB of process memory across 4,096- and 8,192-token windows.
An 8,192-token sensitivity run started with an 8 GiB MLX scheduling limit.
MLX can adjust this limit as live state grows. The estimate
reserves 4 GiB for macOS and other apps and another 1 GiB for uncertainty,
leaving about 5.89 GiB of margin below the 11 GiB process budget. Your Mac’s
Metal working set and available memory inform startup and request admission.

At 8,192 total tokens, short requests started replying in 0.17–0.26 seconds
after load and a 120-token reply ran at about 49 tokens per second. Near-window
retrieval took about 13–14 seconds to start replying. Setup offers a 4,096-token
window for everyday chat and an 8,192-token window for coding or documents.

The [earlier catalog and qualification results](https://github.com/tijs/mei/blob/v0.32.0/docs/MODELS.md) document previous versions.
