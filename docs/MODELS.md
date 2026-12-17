# Choosing a model

Run `mei setup` to see which models fit your Mac right now. Mei saves your choice after confirmation. Run `mei` to start the server. All five models accept text. Choose a model other than Majorana if you need tool calls.

| Model | Setup tier | Use it for | Profile |
| --- | --- | --- | --- |
| Gemma 4 E4B | 16 GB | Short drafts and everyday chat | `gemma-4-e4b-4bit` |
| Majorana 1 | 16 GB | Reasoning and code questions | `majorana-1` |
| Groot | 32 GB | Local assistants and tool workflows with room for other apps | `groot-19b-a3b-text` |
| Inkling 2 Mini | 32 GB | Writing and tool calls with the [vocabulary Q4 bundle](INKLING.md) | `inkling-2-mini-mei-q4` |
| Qwen4 | 32 GB | Reasoning and code with an SSD-backed lookup table | `qwen4-35b-a3b-text` |

For strict JSON schemas, use Gemma, Groot or Qwen4. See [the comparison](https://mei.computer/#benchmarks) for task results and sample animations.

Use `mei pull <profile> --dry-run` to inspect the exact download. The [model manifest](../configs/model-lineup.json) lists pinned revisions. A local `--model-dir` must contain one of the supported bundles. If an earlier saved model is unavailable, run `mei setup` to select a replacement. Existing downloads stay on disk.

## Majorana 1

[Majorana 1](https://huggingface.co/SyzygyResearch/Majorana-1) is a lossy compression
of Inkling 2 Mini. Try it for reasoning and code questions when you can wait for an
answer. Gemma leaves more memory for other apps. Both 16 GB recommendations are
estimates from a 32 GiB M1 Max. Mei checks for 9 GiB available before starting Majorana.

```sh
mei pull majorana-1
mei setup --model majorana-1
mei
```

Mei downloads only [Majorana-1.gguf](https://huggingface.co/SyzygyResearch/Majorana-1-GGUF/tree/7da69d7a02d071572d62d180af196205fa15861b)
(5.71 GB) and verifies its SHA-256 before launching. The separate
[Metal runtime](https://github.com/SyzygyResearch/llama.cpp-mach/tree/1973ce52845b01bedf0d21e7c077dba7580daeba)
ships with Mei. No model conversion or extra service is required.
Mei lets the helper’s CPU workers sleep between jobs while the GPU works.
After a reply, the helper stops asking Metal to keep memory ready sooner.
The server stays loaded. See the [chat](RELEASE-1.1.7.md) and
[idle CPU measurements](RELEASE-1.1.9.md).

When an app sends the same long instructions or reference material repeatedly,
Majorana can [reuse the first 512 or 2,048 tokens](RELEASE-1.1.14.md) from the third
matching request onward. This is automatic with the 8K window on an M1 Max
with at least 32 GiB and enough free memory. The 16 GB setup is unchanged.

Allow room in the reply for reasoning. With a short output limit, Majorana can
use the entire allowance before it returns visible text. For quick replies
under a tight limit, start with Gemma.

Use `majorana-1` with local chat or streaming at `http://127.0.0.1:8024/v1`.
The maximum window is 8,192 tokens including the reply. Saved setup can select a
smaller window. This profile supports one active chat, loopback only. The MLX
cache options, scheduler, and request logging do not apply. Use one of the
other profiles for tool calls. See [API scope](OPENAI-COMPATIBILITY.md).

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
