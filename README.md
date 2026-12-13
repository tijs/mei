<p align="center">
  <img src="assets/mei-logo.png" alt="Mei logo" width="300" height="300">
</p>

# Mei

**Run language models locally on your Apple Silicon Mac and connect them to your apps.**

Mei is a native Swift/MLX inference server with an OpenAI-compatible API. Use it
as a local backend for a chat app, coding agent, or your own software. Model
inference runs on your Mac; Mei serves one model per process.

[Website](https://mei.computer/) · [Releases](https://github.com/tijs/mei/releases/latest) · [API compatibility](docs/OPENAI-COMPATIBILITY.md)

Current stable release: [Mei 0.31.7](https://github.com/tijs/mei/releases/tag/v0.31.7).
See the [changelog](CHANGELOG.md) for recent releases.

## What you need

- An **Apple Silicon Mac** running **macOS 15 or later**.
- Enough unified memory for the model, its context, and your other apps. The
  larger models below have been tested on a **32 GB Mac**; memory needs vary
  with the model and request size.
- Disk space for model weights, which are downloaded separately. Check the
  model repository for download size before fetching a bundle.
- [Homebrew](https://brew.sh/) for the installation steps below.

## Get started

### 1. Install Mei and the model downloader

```sh
brew install tijs/tap/mei
mei --version

# Skip these if uv and the Hugging Face CLI are already installed.
brew install uv
uv tool install --upgrade huggingface_hub
hf --version
```

Already have Mei? Run `brew update && brew upgrade mei` to update it. You can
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

These named profiles can be downloaded with `mei pull <profile>`:

| Model | Profile | Input |
|---|---|---|
| Gemma 4 E4B 4-bit | `gemma-4-e4b-4bit` | Text |
| Inkling 2 Mini, Mei vocabulary Q4 | `inkling-2-mini-mei-q4` | Text |
| Inkling 2 Mini 2-bit | `inkling-2-mini-2bit` | Text |
| Groot 19B-A3B | `groot-19b-a3b-text` | Text |
| Qwen4 35B-A3B, JANGHT3.0 | `qwen4-35b-a3b-text` | Text |
| Ornith 1.5 35B-A3B | `ornith-1.5-35b-a3b` | Text |
| Qwen3.6 35B-A3B, vision bundle | `qwen3.6-35b-a3b` | Text and images; see model-specific limits |

Use the same name with `mei pull <model>` and `mei setup --model <model>`.
Setup shows the model ID, context window and reply allowance for your client.
`mei --model <model>` also starts a named model directly. Startup logs show
the selected settings. Explicit server flags take precedence.

On a 32 GB or larger Mac, the recommended text Qwen is Qwen4 JANGHT3.0.
The pinned download needs about 25 GiB of disk space. Mei warms its SSD-backed
n-gram table before accepting connections. A direct named launch uses a 32K
context cap, high reasoning, and greedy decoding. Setup saves a window and reply
allowance for the use you choose.

On an M1 Max with at least 32 GiB of memory, the CLI can reuse the beginning
of a Qwen4 JANGHT3.0 conversation across turns. This works with the named or
saved model and default settings. It applies to temperature-zero chat prompts
of 1,024–8,448 tokens, including tool calls. Structured output and raw
completions bypass reuse. Mei checks for at least 8 GiB free on the temporary
volume and limits the disk cache to 1 GiB. Total writes can exceed that limit.
Mei removes its temporary files on normal shutdown, Ctrl-C or SIGTERM.
Reuse can change generated text. Use `--cache-mode off` for the previous behavior.

To switch a saved Qwen3.6 setup to Qwen4, stop Mei and run:

```sh
mei pull qwen4-35b-a3b-text
mei setup --model qwen4-35b-a3b-text
mei
```

Set your client's model ID to `qwen4-35b-a3b-text`. Existing Qwen3.6 text
profiles can still be started with `mei --model qwen3.6-35b-a3b-text`.

On a 16 GB Mac, start with Gemma. It peaked at 5.11 GiB of process memory
with an 8,192-token window on a 32 GiB M1 Max. On a 32 GB or larger Mac,
choose Inkling 2-bit if you want Inkling with more memory left for other apps.
On the same Mac, it peaked at 11.52 GiB during a long-chat test with a
4,096-token window. See the
[Gemma guide](docs/MODELS.md#gemma-4-e4b-4-bit) and
[Inkling guide](docs/INKLING.md#visualinference-2-bit) for the tested workloads.

For the Qwen3.6 vision bundle, send images to `POST /v1/chat/completions` as
`image_url` parts in a user message's `content` array. Set `image_url.url`
to an inline base64 PNG, JPEG, or WebP data URL. Text and image parts can be
interleaved. The request limit is 24 megapixels across all images. Both
buffered and streaming chat count the expanded image tokens toward context.

You can also point Mei at an existing compatible MLX model directory containing
its configuration, tokenizer, chat template, and safetensors weights. Support is
specific to the architecture and weight format. Check [the model guide](docs/MODELS.md)
for artifact requirements, preparation steps, and limitations before downloading
an arbitrary checkpoint. Weights are not included with Mei and have their own
licenses.

For **Inkling 2 Mini**, start with vocabulary Q4. It compresses the embedding
and output weights to save memory while retaining the expert weights. Choose
2-bit if you need more memory for other apps. See the [Inkling guide](docs/INKLING.md)
for setup and context limits.

The [Mei 0.26.0 model benchmark](https://github.com/tijs/local-model-bench/blob/main/results/MEI_026_COHORT.md)
reports household, Python and visual task results from a 32 GiB M1 Max.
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
| `--model-dir DIR` | Local model bundle to load |
| `--config FILE` | Read saved startup settings from another file |
| `--served-model-id ID` | Model name clients send in requests |
| `--port PORT` | Listen on another port; default `8024` |
| `--context-cap auto\|TOKENS` | Choose automatic sizing or a fixed total at launch. See [Advanced context settings](docs/RUNTIME-POLICIES.md#choose-a-context-limit). |
| `--max-tokens TOKENS` | Set the server's maximum reply length |
| `--kv-cache-dir DIR` | Configure an on-disk KV cache; support varies by model |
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
runtime. Source builds require Xcode and its Metal toolchain. See the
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
