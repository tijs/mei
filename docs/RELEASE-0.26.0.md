# Mei 0.26.0

## Set up Mei once

Run `mei setup`, choose a model and tell Mei what you’ll use it for. Setup
shows the model ID, window and default reply allowance for your client. If the
model needs downloading, setup prints the command. Confirm to save your
choices and run `mei` to start.

```sh
mei pull gemma-4-e4b-4bit
mei setup --model gemma-4-e4b-4bit
mei
```

Server flags take precedence over matching saved settings. Use `--config FILE`
to select another config or `--model-dir DIR` to launch a local bundle directly.

## Gemma 4 E4B 4-bit

This smaller model handles everyday text chat, structured output and native
tool calls. On the 32 GiB M1 Max, Mei passed both 4,096- and 8,192-token
requests with normal memory pressure and flat swap. The worst observed
physical footprint was 5.11 GiB. At 8,192 tokens, short prompts started replying in
0.17–0.26 seconds and the tested 120-token reply ran at about 49 tokens per
second.

**Expected fit on 16 GB.** Mei bases the estimate on the 32 GiB measurements.
The 16 GiB estimate reserves 4 GiB for macOS and apps and 1 GiB for uncertainty.
Setup checks the available memory on the Mac and recommends a window.

See the [model guide](https://github.com/tijs/mei/blob/v0.26.0/docs/MODELS.md#gemma-4-e4b-4-bit) for artifact provenance,
the exact download size and tested inputs.

## Inkling 2 Mini 2-bit

Run `mei pull inkling-2-mini-2bit` and select Inkling in setup for text chat
and native tool calls. The pinned VisualInference model downloads 9.09 GiB
of text weights and related files. Setup offers up to 4,096 tokens for the
prompt and reply combined.

**Expected fit on 16 GB.** The 4,096-token profile peaked at 10.36 GiB of
process memory on the 32 GiB M1 Max with normal memory pressure and flat swap.
With the same 5 GiB total reserve, that leaves 0.64 GiB of margin. Compared
with Gemma, Inkling uses more memory and takes longer to read a full prompt.
See the [Inkling guide](https://github.com/tijs/mei/blob/v0.26.0/docs/INKLING.md#visualinference-2-bit) for exact weights,
runtime settings, timings and API capabilities.
