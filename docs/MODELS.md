# Models

The runtime's named presets and immutable download revisions live in
[`ModelTuningRegistry`](https://github.com/tijs/mei/blob/main/Sources/MeiCore/ModelTuning.swift); inspect one with
`mei pull <profile> --dry-run`. The active Qwen3.6/Ornith/Groot text-profile
comparison is linked from the [README](../README.md#supported-models), with
exact evaluated packs, runtime pins and gate scope in
[local-model-bench](https://github.com/tijs/local-model-bench/blob/main/docs/FOUR_MODEL_COMPARISON.md).

The earlier research catalog [`configs/model-lineup.json`](https://github.com/tijs/mei/blob/main/configs/model-lineup.json)
retains its own candidate roles and provenance. It is not the CLI preset registry
or the current household/Python ranking. The historical catalog and prior-release
proof below remain useful for reproducing those experiments; a new runtime or
checkpoint requires its own admission and performance evidence.

## Gemma 4 E4B 4-bit

Gemma is a good starting point for everyday questions, emails and short drafts.
This profile accepts text, streams answers, supports structured output and
returns native tool calls.

```sh
mei pull gemma-4-e4b-4bit
mei setup --model gemma-4-e4b-4bit
mei
```

The [pinned MLX Community bundle](https://huggingface.co/mlx-community/gemma-4-e4b-it-4bit/tree/475b9088d29754a3379866cf5aeb6b41acd313c2)
downloads 5,179,241,512 bytes (4.82 GiB) and is governed by the
[Gemma terms](https://ai.google.dev/gemma/terms). Mei loads the language model.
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

## Inkling 2 Mini 2-bit

The [VisualInference 2-bit profile](INKLING.md#visualinference-2-bit) serves
text chat and native tool calls with a 4,096-token setup window. Its estimated
16 GB fit comes from a 10.37 GiB peak on a 32 GiB M1 Max with a 4 GiB reserve
for macOS and apps and a 1 GiB reserve for uncertainty. The same guide covers
the [Mei vocabulary Q4](INKLING.md#mei-vocabulary-q4) and original NVFP4 profiles.

## Earlier catalog status (historical)

| Model | Repo (download) | Served id | Status |
|---|---|---|---|
| Ornith 1.5 35B A3B | `ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit` | `ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit` | **Primary — validated** (loadable, acceptance-passed, fits 32 GB env-gated) |
| Qwen3.6 35B A3B | `mlx-community/Qwen3.6-35B-A3B-4bit` | `mlx-community/Qwen3.6-35B-A3B-4bit` | **Exploratory** — bounded Mei gate passed (text/tool-only path); admission/provenance reconciliation still a separate work item |
| Nemotron 3.5 Lightning 30B A3B | `mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit` | `mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit` | **Experimental — pending gate**, not staged or validated |

None of Qwen3.6 or Nemotron are (yet) rows in `configs/model-lineup.json`;
they are separate evaluation candidates documented here for tracking. Do not
claim they are in the lineup.

Status above describes **normal serving** (load, plain text, tools, context).
Structured output (`response_format`) shipped in Mei 0.7.0 and has a separate
per-checkpoint boundary: the runtime fix at commit `ea5a67a`, included in
Mei 0.7.1 and carried into 0.8.0 and 0.9.0, passed the live strict canary on
`mlx-community/Qwen3-4B-4bit`, Qwen3.6 text-only, Qwen3.6 vision (text-only
requests), and aligned Ornith.
The packaged 0.7.1 binary was not model-loaded during the release run. CoCore's
attached engine read back `structured_output=true` for the three newly tested
checkpoints; its tool canary passed only for Ornith. CoCore's installed
provider advertisement is not verified. Nemotron is untested, and
image-conditioned structured output on Qwen3.6 vision remains unverified.
Normal-serving lineup status is unaffected. Per-model evidence:
[docs/OPENAI-COMPATIBILITY.md](https://github.com/tijs/mei/blob/main/docs/OPENAI-COMPATIBILITY.md) §8.

## Provenance and quantization policy

- Prefer **first-party or established `mlx-community` checkpoints** optimized
  for Apple/MLX, pinned by immutable revision. Where no suitable MLX
  checkpoint exists, convert from the **original model source** (never GGUF)
  with a reproducible, Mei-owned command recording bits, group size,
  calibration choices, and revision.
- Choose per-model bit depth by **weight size, long-context/KV headroom, tool
  reliability, and measured speed**; start memory-safe at 4-bit
  (affine / group-64) for 26–35B models and test 5-bit+ only when the memory
  gate leaves headroom. Do not force one recipe across architectures.
- A model is not Mei-ready until it loads, generates, passes the
  acceptance/tool-call checks, survives the long-context checks, and has
  reproducible provenance.
- **Weight separation:** Mei ships source + binary only. Each checkpoint's
  `.safetensors` are a separately staged, user-downloaded artifact (see
  [`NOTICE.md`](../NOTICE.md)).

## Quickstarts (Homebrew-installed `mei`)

The validation and speeds below describe Mei 0.10.0 and earlier. The upstream
refresh candidate uses owned weight storage and bounded residency leases;
previous mmap/alignment performance claims need fresh qualification for it.
See [runtime policies](RUNTIME-POLICIES.md) for the new settings and migration.

General rules for all three: weights go into a user-local
`$HOME/.cache/mei/models/...` directory (never a system path), the server
in these examples listens on **port 8024** with an explicit **context cap of 65,536** (see the [current defaults](../README.md#choose-a-context-limit)), and only **one** server
should run at a time — press **Ctrl-C** in the server terminal to stop it.
Each block is standalone copy-paste. **These 30–35B presets target 32 GB Apple
Silicon; 16 GB machines likely cannot fit them.**

### Ornith — validated primary

The validated primary is `ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit`, pinned at
revision `19504d9`. The measured path runs the **aligned repack** (byte-identical
weights, naturally aligned for vmlx's zero-copy mmap loader); `hf download`
alone gives the **raw** checkpoint, which is correctness-capable but **not**
the measured >=30 tok/s path.

**M1 / 32 GB launch settings (validated):** env
`VMLX_FUSED_GATE_UP_CACHE_LIMIT_BYTES=0`, `--model-profile ornith-1.5-35b-a3b`,
`--context-cap 65536`, `--prefill-step-size 512`,
`--memory-limit-bytes 30000000000` (explicitly above the ~22.4 GB MLX default,
which can hang the 35B working set), user-local `--kv-cache-dir`,
`--max-tokens 32768`, sampling `0.6/0.95/20`,
`--emit-reasoning true --cache-reuse true --compiled-decode false`. Aligned
repack 30k decode measured 47.5–50.3 t/s; long-context 80k/90k passed with peak
<30 GB on the same memory/prefill/env/disk-KV settings.

```bash
export MODEL_ID="ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit"
export MODEL_REVISION="19504d912fa8fc7622bf6b1de3db5d5d890b1f02"
RAW_DIR="$HOME/.cache/mei/models/Ornith-1.5-35B-A3B-MLX-4bit-raw"
ALIGNED_DIR="$HOME/.cache/mei/models/Ornith-1.5-35B-A3B-MLX-4bit-aligned"

# 1) One-time: download the official pinned checkpoint to a -raw directory (~19 GB)
hf download "$MODEL_ID" --revision "$MODEL_REVISION" --local-dir "$RAW_DIR"

# 2) One-time: fetch the pure-stdlib alignment helper and build the -aligned repack
mkdir -p "$HOME/.cache/mei/tools"
curl -fsSL -o "$HOME/.cache/mei/tools/align_safetensors.py" \
  https://raw.githubusercontent.com/tijs/mei/v0.2.0/tools/align_safetensors.py
python3 "$HOME/.cache/mei/tools/align_safetensors.py" "$RAW_DIR" "$ALIGNED_DIR"

# 3) Start the server from the ALIGNED directory (blocking; Ctrl-C stops it). Port 8024.
mkdir -p "$HOME/.cache/mei/runtime/kv"
VMLX_FUSED_GATE_UP_CACHE_LIMIT_BYTES=0 mei \
  --model-dir        "$ALIGNED_DIR" \
  --served-model-id  "$MODEL_ID" \
  --model-profile ornith-1.5-35b-a3b \
  --port 8024 \
  --context-cap 65536 \
  --prefill-step-size 512 \
  --memory-limit-bytes 30000000000 \
  --kv-cache-dir "$HOME/.cache/mei/runtime/kv" \
  --max-tokens 32768 \
  --temperature 0.6 --top-p 0.95 --top-k 20 \
  --emit-reasoning true --cache-reuse true --compiled-decode false
```

Smoke test (second terminal, no `jq`):

```bash
export MODEL_ID="ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit"
curl -s http://127.0.0.1:8024/v1/models
curl -s http://127.0.0.1:8024/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly one word: pong\"}],\"max_tokens\":16}" \
  | grep -o '"content":"[^"]*"' | head -1
```

**Raw vs aligned:** the raw checkpoint that `hf download` pulls is the plain
4-bit MLX quant (4-bit affine, group-64; gate + shared-expert gate at 8-bit,
~19.5 GB). It runs **correctly** (right output, tool-calling) but vmlx's mmap
loader force-copies ~20 GB of the payload into anonymous RAM because tensor
offsets aren't naturally aligned — so raw is **not** the measured performance
path. The `-aligned` repack (a one-time step, needs extra disk) is
byte-identical on the payload and is the validated >=30 tok/s path.
Omitted experimental knobs (`--max-kv-window`, `--ssm-anchor-boundaries`, KV
quantization) are **not** part of this preset and remain off/unvalidated.

> **Structured output (`response_format`, Mei 0.7.1):** The aligned checkpoint
> passed the exact buffered and SSE CoCore canaries on runtime source commit
> `ea5a67a`, included in 0.7.1 and carried into 0.8.0 and 0.9.0. CoCore's `AttachedEngine`
> also read back `structured_output=true` and `tool_calls=true`. The packaged
> 0.7.1 binary was
> not model-loaded during the release run; normal-serving lineup and performance
> claims above are separate. Evidence: [docs/OPENAI-COMPATIBILITY.md](https://github.com/tijs/mei/blob/main/docs/OPENAI-COMPATIBILITY.md) §8.

### Qwen3.6 — exploratory candidate

**M1 / 32 GB launch settings (measured candidate path):** env
`VMLX_FUSED_GATE_UP_CACHE_LIMIT_BYTES=0`, `--model-profile qwen3.6-35b-a3b`,
`--prefill-step-size 512`, explicit `--memory-limit-bytes 30000000000` for the
32 GB target, user-local `--kv-cache-dir`, `--max-tokens 32768`, sampling
`0.6/0.95/20`, `--emit-reasoning true --cache-reuse true
--compiled-decode false`. Pinned revision `38740b8`.

```bash
export MODEL_ID="mlx-community/Qwen3.6-35B-A3B-4bit"
export MODEL_REVISION="38740b847e4cb78f352aba30aa41c76e08e6eb46"
MODEL_DIR="$HOME/.cache/mei/models/Qwen3.6-35B-A3B-4bit"

hf download "$MODEL_ID" --revision "$MODEL_REVISION" --local-dir "$MODEL_DIR"

mkdir -p "$HOME/.cache/mei/runtime/kv"
VMLX_FUSED_GATE_UP_CACHE_LIMIT_BYTES=0 mei \
  --model-dir        "$MODEL_DIR" \
  --served-model-id  "$MODEL_ID" \
  --model-profile qwen3.6-35b-a3b \
  --port 8024 \
  --context-cap 65536 \
  --prefill-step-size 512 \
  --memory-limit-bytes 30000000000 \
  --kv-cache-dir "$HOME/.cache/mei/runtime/kv" \
  --max-tokens 32768 \
  --temperature 0.6 --top-p 0.95 --top-k 20 \
  --emit-reasoning true --cache-reuse true --compiled-decode false
```

> **Status caveat.** This is an **exploratory** candidate. The bounded Mei gate
> passed for the **text/tool-only path**: native streaming/non-streaming tool
> calls, KV reuse, and the exact 65536 context boundary. A full
> `local-model-bench` run is recorded. But Mei lineup admission and provenance
> reconciliation are still a **separate work item**, and only the text/tool
> path is covered — **no multimodal or stable-lineup admission claim is made**.
> Omitted experimental knobs remain off/unvalidated.
>
> **Structured output (`response_format`, Mei 0.7.1): live canary passed on
> runtime source commit `ea5a67a`, included in 0.7.1 and carried into 0.8.0 and 0.9.0.**
> Both the text-only
> and vision checkpoints passed the exact buffered and SSE CoCore canaries in
> Mei's 9/9 live acceptance suite. CoCore's attached engine read
> `structured_output=true`, but the forced-tool canary failed on both profiles;
> do not infer tool support from structured-output support. The vision request
> contained text only, so image-conditioned structured output is unverified.
> The packaged 0.7.1 binary was not model-loaded during the release run; only
> the version constant changed after the tested source. Provider Register/PDS
> advertisement is not verified. Evidence:
> [docs/OPENAI-COMPATIBILITY.md](https://github.com/tijs/mei/blob/main/docs/OPENAI-COMPATIBILITY.md) §8.

### Nemotron — experimental, pending gate

**M1 / 32 GB launch settings (conservative gate baseline — NOT optimized or
validated):** architecture defaults (no named model profile is registered
for Nemotron), `--prefill-step-size 256`,
user-local `--kv-cache-dir`, an explicit
`--memory-limit-bytes 30000000000` allocator ceiling as a **guardrail**,
`--max-tokens 32768`, sampling `0.6/0.95/20`, and
`--emit-reasoning true --cache-reuse true --compiled-decode false`. No
validated Mei run or optimal profile exists yet; these are starting guardrails
pending the gate. Pinned revision `55ac8c8`.

```bash
export MODEL_ID="mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit"
export MODEL_REVISION="55ac8c89261109b36c04371cd3f479a4594208c8"
MODEL_DIR="$HOME/.cache/mei/models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit"

hf download "$MODEL_ID" --revision "$MODEL_REVISION" --local-dir "$MODEL_DIR"

mkdir -p "$HOME/.cache/mei/runtime/kv"
mei \
  --model-dir        "$MODEL_DIR" \
  --served-model-id  "$MODEL_ID" \
  --port 8024 \
  --context-cap 65536 \
  --prefill-step-size 256 \
  --memory-limit-bytes 30000000000 \
  --kv-cache-dir "$HOME/.cache/mei/runtime/kv" \
  --max-tokens 32768 \
  --temperature 0.6 --top-p 0.95 --top-k 20 \
  --emit-reasoning true --cache-reuse true --compiled-decode false
```

> **Status caveat.** **Experimental and pending its gate**: this is the
> *next* experimental evaluation, **not yet staged or validated under Mei's
> acceptance/long-context checks**. It uses conservative architecture defaults
> with a modest prefill step of 256, disk KV, and an explicit 30 GB allocator
> ceiling as a guardrail. **No validation claim is made** for this model —
> treat any run as exploratory. Omitted experimental knobs remain
> off/unvalidated.

## Historical: the four-model comparator lineup

The four established comparator rows below are the validated lineup that
shipped in 0.2.0 (see `docs/RELEASE-0.2.0.md` / `docs/RELEASE-0.2.0-alpha.1.md`
and `artifacts/*` for evidence). Their pinned revisions, digests, quant
settings, staged paths, and status are the source of truth in
`configs/model-lineup.json`. This is **historical** status as of the 0.2.0
release — do not update these rows here; update the lineup.

- **Primary — Ornith 1.5 35B A3B** (`ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit`,
  `qwen3_5_moe`). Plain 4-bit aff/g64 MLX quant (gate + shared-expert gate at
  8-bit), ~19.5 GB, staged at
  `mei-models/Ornith-1.5-35B-A3B-MLX-4bit-aligned`. 30k loaded decode
  47.5–50.3 t/s (3 repeats), short decode 55.0–55.9 t/s, peak 25.73 GB @ 65k
  cap — with the aligned repack + fuse-gate-up env + disk KV + 512 prefill.
  The former `Ornith-1.5-9B-MLX-4bit` proxy fallback is **NOT** in the lineup:
  its upstream repo became unavailable (2026-09-04) and the entry was removed
  so staging can never silently substitute it.
- **Secondary comparator — Qwen3.8 27B** (`mlx-community/Qwen3.8-27B-4bit`,
  dense `qwen3_5`). Regular 4-bit, pinned `3e6447f`. Loadable: `probe_load`
  3x PASS (15.66 t/s short-decode mean, peak 18.87 GB), `probe_mei` 12/12,
  `probe_coding` 4/4. The 30 t/s decode target for this dense model is a
  documented HARDWARE CEILING (~19–20 t/s pure-stream floor; 4-bit is the
  fastest safe recipe). GGUF reference `unsloth/Qwen3.8-27B-GGUF` UD-Q5_K_M is
  cached but carries an MTP/Next-N head — compare without `--spec-type`; the
  MLX 4-bit is **not** UD-Q5/GGUF-equivalent.
- **Secondary comparator — Gemma 4 26B-A4B** (`mlx-community/gemma-4-26b-a4b-it-4bit`,
  `gemma4`, pinned `0d77464`). Tool strict-schema gate cleared (integer args,
  `{"a":15,"b":27}`). `VMLX_FUSED_GATE_UP_CACHE_LIMIT_BYTES=0` env gate lifts
  30k decode ~7.4 → 21.2 t/s mean (18.76 GB peak). Same-suite GGUF A/B
  (`APEX-I-Quality`) reaches 37.08 t/s — the residual ~1.6x gap is a vmlx
  long-KV SDPA kernel-efficiency blocker. Separate architecture from qwen3_5.
- **Secondary comparator — Qwen3.8 Heretic/Uncensored** (`orcarouter/Qwen3.8-27B-Uncensored-MLX`,
  pinned `14963e70`). Native 4-bit aff/g64 under `4-bit/`, 3 shards ~16.05 GB.
  `probe_load` 15.07/15.72 t/s, `probe_mei` 10/10 (incl. tool stream+non-stream
  parity and KV reuse), 30k long-context fresh 11.896 / reuse 11.842 t/s, peak
  24.71 GB. Same-suite GGUF Q5_K_M A/B: MLX +1.55x @ 30k.
- **Deferred — Ling 3.0 tiny** (`rapid-mlx/Ling-3.0-tiny-MLX-4bit`,
  `experimental-post-four-model`, status
  `post-four-model-experimental-loadability-pending-not-staged`). Recorded in
  the lineup as a deferred setup; loadability still pending.

Mei-produced public artifacts (e.g. the Qwen3.8-27B-5bit-affine-g64
comparator at `Tostibrown/Qwen3.8-27B-5bit-affine-g64`) live in their own
Hugging Face model repos with model cards + `conversion-provenance.json`;
they are published comparators, not replacements for the primary Ornith
model. `scripts/stage_model.sh` stages an explicitly selected HF repository
with `--model-id` (never run it for cached GGUF files, which need llama.cpp
rather than Mei's MLX loader).

## Serving one model at a time

Mei is a one-model-per-process server. If you switch models, stop the current
server (**Ctrl-C**) before starting the next on port 8024. To run more than
one model concurrently, give each instance its own `--port` and its own
`--kv-cache-dir` (in-process prefix reuse happens per process).
