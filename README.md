<p align="center">
  <img src="assets/mei-logo.png" alt="Mei logo" width="300" height="300">
</p>

# Mei

**Run language models locally on your Apple Silicon Mac and connect them to your apps.**

Mei is a native Swift/MLX inference server with an OpenAI-compatible API. Use it
as a local backend for a chat app, coding agent, or your own software. Model
inference runs on your Mac; Mei serves one model per process.

[Website](https://mei.computer/) · [Releases](https://github.com/tijs/mei/releases/latest) · [API compatibility](docs/OPENAI-COMPATIBILITY.md)

[Mei 1.7.1](https://github.com/tijs/mei/releases/tag/v1.7.1) · [Task scores and GiraffeBench videos](https://mei.computer/#benchmarks)
See the [changelog](CHANGELOG.md) for recent releases.

**New in 1.7.0** · [Run Neutrino-2](docs/NEUTRINO.md) with native Metal 4
on macOS 26 or later. Bring your own Mac checkpoint, tokenizer and chat
template. Powered by Neutrino, Fermion Research.

## What you need

- An **Apple Silicon Mac** running **macOS 15 or later**.
- Enough unified memory for the model, its context, and your other apps. The
  larger models below have been tested on a **32 GB Mac**; memory needs vary
  with the model and request size.
- Disk space for model weights, which are downloaded separately. Check the
  model repository for download size before fetching a bundle.
- The [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) for downloading models with `mei pull`.

## Get started

### 1. Install Mei and the model downloader

**Without Homebrew**, [download the signed Mei 1.7.1 installer](https://github.com/tijs/mei/releases/download/v1.7.1/mei-1.7.1-macos-arm64.pkg).
Open the package, follow the prompts and run `mei --version` in a new Terminal
window. For model downloads, follow the
[standalone hf installation guide](https://huggingface.co/docs/huggingface_hub/en/guides/cli).
To update, open the installer from the [latest release](https://github.com/tijs/mei/releases/latest).

**With Homebrew**, run these commands.

```sh
brew install tijs/tap/mei
mei --version

# Skip these if uv and the Hugging Face CLI are already installed.
brew install uv
uv tool install --upgrade huggingface_hub
hf --version
```

Already using Homebrew for Mei? Run `brew update && brew upgrade mei` to update it. You can
also download a prebuilt bundle from the [latest release](https://github.com/tijs/mei/releases/latest):
verify its accompanying SHA-256 checksum, unpack it, and run `bin/mei`. Keep
`mlx.metallib` beside the executable. No Xcode or source build is needed for
these installations.

### 2. Choose a model and start Mei

Run `mei setup`. Pick a model and tell Mei what you’ll use it for. If the
model needs downloading, setup prints the command. Mei saves your choices.
Start it any time by running `mei`.

```sh
mei setup
mei
```

The example below uses Gemma. Run `mei pull gemma-4-e4b-4bit` and
`mei setup --model gemma-4-e4b-4bit` to select it. Use the selected model ID shown by
setup in your client and in the example below.

Leave this terminal running. Wait for Mei to print
`listening on http://127.0.0.1:8024` before sending a request. Model loading can
take a while. Stop the server with **Ctrl-C**.

To inspect the download location and pinned revision first, use
`mei pull gemma-4-e4b-4bit --dry-run`. To choose a download directory, use
`mei pull gemma-4-e4b-4bit --dest /path/to/model`, then pass that directory
to `--model-dir`.

### 3. Send a message

In another terminal:

```sh
curl -fsS http://127.0.0.1:8024/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "gemma-4-e4b-4bit",
    "messages": [{"role": "user", "content": "Explain unified memory in two sentences."}],
    "max_tokens": 256
  }'
```

The response is JSON; the reply is in `choices[0].message.content`. Add
`"stream": true` to the request and `-N` to curl for server-sent events.

## Connect an app

Choose your app's OpenAI-compatible Chat Completions provider and set:

| Setting | Value for the quickstart |
|---|---|
| Base URL | `http://127.0.0.1:8024/v1` |
| Model ID | `gemma-4-e4b-4bit` |
| API key | No key required by Mei; use `local` if your app requires a value |

The model ID must match the one Mei serves. `--served-model-id` gives it a
custom name. By default, Mei uses the selected model name or the bundle
directory name and prints it at startup.
Check it at any time with:

```sh
curl -fsS http://127.0.0.1:8024/v1/models
```

Mei supports chat completions, streaming, native tool calls, and structured
JSON output. Support depends on the model and chat template; the
[compatibility guide](docs/OPENAI-COMPATIBILITY.md) describes the supported
request fields and schema subset. Apps must support the Chat Completions API.

Mei listens on loopback by default and has no built-in API authentication.
Keep the default for apps on the same Mac. An app connected to Mei may still
make its own network requests or execute tools locally.

## Choose a model

Run `mei setup` to see which models fit your Mac. All profiles take text input. If you're upgrading from a retired model, run setup again to choose a replacement. Mei leaves your previous downloads on disk.

| Model | Memory | Good for | Profile |
|---|---|---|---|
| Gemma 4 E4B 4-bit | 16 GB | Short drafts and everyday chat | `gemma-4-e4b-4bit` |
| Majorana 1 | 32 GB | Reasoning and code questions in text chat | `majorana-1` |
| Groot 19B-A3B | 32 GB | Local assistants and tool workflows | `groot-19b-a3b-text` |
| Inkling 2 Mini vocabulary Q4 | 32 GB | Writing and tool calls | `inkling-2-mini-mei-q4` |
| Qwen4 35B-A3B JANGHT3.0 | 32 GB | Reasoning and code | `qwen4-35b-a3b-text` |
| Muse Glimmer 1.5 MLX | 32 GB | Coding and tool workflows | `muse-glimmer-1.5-mlx` |

Use the same profile with `mei pull <profile>` and `mei setup --model <profile>`.
Setup shows the model ID, context window and reply allowance for your client.
To run a downloaded model directly, use `mei --model <profile>`.

Glimmer runs in Mei using Swift and MLX. If you have the older IQ3 profile,
install the new weights with `mei pull muse-glimmer-1.5-mlx`, then run
`mei setup --model muse-glimmer-1.5-mlx`. Your old download stays in place.
Update the model ID in your client after switching.

For a 16 GB Mac, start with Gemma. Majorana is a compressed Inkling 2 Mini
alternative for reasoning. Mei needs 9 GiB of available memory to start
Majorana. We recommend 32 GB or more for Majorana. See [model details](docs/MODELS.md)
and [compare task scores and animations](https://mei.computer/#benchmarks).

Gemma now tracks speaker changes without repeatedly scanning the chat
history. This helps most when your app sends many short exchanges with
each request. It also [handles long tool histories faster](docs/RELEASE-1.1.15.md)
by stopping when it reaches the end of each group of tool results.

Majorana runs in Mei’s Swift/MLX engine using its original packed GGUF.
You can keep your existing download and saved setup.

On an M1 Max with at least 32 GiB of memory, Mei can speed up follow-up
questions in two recent Gemma chats. With the default 8K setup it keeps
[matching parts of long prompts in memory](docs/RELEASE-1.1.6.md) for reuse.
If your app repeatedly sends the same [tool definitions](docs/RELEASE-1.1.10.md),
Mei can reuse that work in spare cache space. Ordinary chats get priority.
You can switch between conversations without choosing a cache setting.

When a chat client asks Gemma to think, Mei [leaves room for an answer](docs/RELEASE-1.0.2.md)
based on that reply’s budget. No extra setup is needed.

For Qwen4 JANGHT3.0, allow about 25 GiB of disk space for the pinned download.
Mei warms its SSD-backed n-gram table before accepting connections. A direct
named launch uses a 32K context cap, high reasoning, and greedy decoding.

On an M1 Max with at least 32 GiB of memory, the CLI can reuse the beginning
of a Qwen4 JANGHT3.0 conversation across turns. This works with the named or
saved model and default settings. It applies to temperature-zero chat prompts
of 1,024–8,448 tokens, including tool calls. Structured output and raw
completions bypass reuse. Mei checks for at least 8 GiB free on the temporary
volume and limits the disk cache to 1 GiB. Total writes can exceed that limit.
Mei removes its temporary files on normal shutdown, Ctrl-C or SIGTERM.
Reuse can change generated text. Use `--cache-mode off` to disable reuse.

If you already use a disk cache with the Qwen4 preset, Mei now saves the
state it captured during the turn instead of processing the prompt again.
The [automatic cache](docs/RUNTIME-POLICIES.md) already does this.
You can keep your usual launch command.

You can also point Mei at an existing compatible MLX model directory containing
its configuration, tokenizer, chat template, and safetensors weights. Support is
specific to the architecture and weight format. Check [the model guide](docs/MODELS.md)
for artifact requirements, preparation steps, and limitations before downloading
an arbitrary checkpoint. Weights are not included with Mei and have their own
licenses.

For **Inkling 2 Mini**, the supported profile is Mei vocabulary Q4. It
compresses the embedding and output weights while retaining the expert weights.
Across two fresh processes on the tested 32 GiB M1 Max, the Q4 model peaked at
about 20.2 GiB of physical footprint. See the [Inkling guide](docs/INKLING.md)
for measured workloads and context limits.

The [Mei 0.26.0 model benchmark](https://github.com/tijs/local-model-bench/blob/main/results/MEI_026_COHORT.md)
reports model comparisons and task results from a 32 GiB M1 Max.
The [benchmark archive](https://github.com/tijs/local-model-bench/blob/main/results/AGENT_SUMMARY.md)
links earlier comparisons.

## Use Mei with Pi

[Pi](https://pi.dev/) can connect to Mei through its built-in OpenAI Chat
Completions provider. This example uses Inkling 2 Mini vocabulary Q4 with
streaming tool calls. Follow the [install guide](docs/INSTALL.md) to install
Mei and the `hf` CLI. Set Pi’s context window to the limit reported by Mei.
The example below uses 26,624 tokens.

```sh
mei pull inkling-2-mini-mei-q4
mei --model inkling-2-mini-mei-q4
```

Add the `mei` provider under `providers` in `~/.pi/agent/models.json`, or
create the file with the following contents. The `apiKey` is a placeholder for
Pi's credential check. The local Mei server requires no API key.

```json
{
  "providers": {
    "mei": {
      "baseUrl": "http://127.0.0.1:8024/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "compat": { "maxTokensField": "max_tokens" },
      "models": [
        { "id": "inkling-2-mini-mei-q4", "contextWindow": 26624, "maxTokens": 2048 }
      ]
    }
  }
}
```

For a different server cap, change Pi’s `contextWindow` to match. Set Pi’s compaction budgets by merging this override into
the project's `.pi/settings.json`.

```json
{
  "compaction": {
    "modelOverrides": {
      "mei/inkling-2-mini-mei-q4": { "reserveTokens": 2048, "keepRecentTokens": 4096 }
    }
  }
}
```

Check text generation from a second terminal, then start Pi in the project
you want to work on.

```sh
pi --model mei/inkling-2-mini-mei-q4 --no-tools --no-session -p "Reply with OK."
pi --model mei/inkling-2-mini-mei-q4
```

For a different model, use the ID returned by
`curl -fsS http://127.0.0.1:8024/v1/models`. Set Pi's `contextWindow` to
fit the model and Mei's configured context cap, and `maxTokens` to the desired
reply budget. Pi runs tools locally and sends their results back to Mei
for the next turn. Tool use depends on the model and its chat template.
See [Pi's model configuration reference](https://docs.pi.dev/latest/models-configuration)
and [compaction settings](https://docs.pi.dev/latest/compaction#settings).

## Running Mei

Use `mei --help` for the full list of options. Common settings are:

| Option | Purpose |
|---|---|
| `--model NAME` | Model previously downloaded with `mei pull` |
| `--model-dir DIR` | Local copy of a supported model bundle |
| `--config FILE` | Read saved startup settings from another file |
| `--served-model-id ID` | Model name clients send in requests |
| `--port PORT` | Listen on another port; default `8024` |
| `--context-cap auto\|TOKENS` | Choose automatic sizing or a fixed total at launch. See [Advanced context settings](docs/RUNTIME-POLICIES.md#choose-a-context-limit). |
| `--max-tokens TOKENS` | Set the server's maximum reply length |
| `--kv-cache-dir DIR` | Keep a private disk cache across restarts, including [linked model directories](docs/RUNTIME-POLICIES.md) on local APFS |
| `--kv-spill-dir DIR` | Place active SSD KV pages in an existing writable directory |

Run separate Mei processes on different ports to serve multiple models. By
default, each process executes one generation at a time with a bounded queue.
The experimental `--max-active-generations 2` option allows two overlapping
generations and needs additional memory. See [inference scheduling](docs/INFERENCE-SCHEDULING.md)
before enabling it.

To check a running server:

```sh
curl -fsS http://127.0.0.1:8024/healthz
curl -fsS http://127.0.0.1:8024/v1/mei/status
```

If a client cannot connect, check that model loading has finished and that the
host and port match. If it reports an unknown model, use the ID from
`/v1/models`. If loading or generation runs out of memory, free memory, choose
a smaller model, or lower the context and reply budgets.

## Build

Mei uses SwiftPM and a pinned [vmlx-swift](https://github.com/tijs/vmlx-swift)
runtime. Source builds require Xcode and its Metal toolchain.
See the
[development guide](docs/DEVELOPMENT.md) for build, test, and Metal resource
setup, and the [installer guide](docs/INSTALL.md) for installing a built binary.

## Further reading

- [Models](docs/MODELS.md) — compatible bundles, provenance, and preparation.
- [API compatibility](docs/OPENAI-COMPATIBILITY.md) — endpoints, tool calls, and structured output.
- [Runtime policies](docs/RUNTIME-POLICIES.md) — cache and memory controls.
- [Architecture](docs/ARCHITECTURE.md) — inference, chunked prefill, and prefix reuse.
- [Benchmarking](docs/BENCHMARKING.md) — measurement and qualification methods.
- [Changelog](CHANGELOG.md) — release history.

Mei is named after [*Mei long*](https://en.wikipedia.org/wiki/Mei_long), the
“sleeping dragon” dinosaur. Licensed under [MIT](LICENSE); see [NOTICE.md](NOTICE.md)
for third-party notices.
