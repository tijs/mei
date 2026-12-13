# Architecture

How Mei runs: the runtime flow, optimization profiles, memory / KV / prefill
behavior, and the design rationale. This document assembles the detail that
used to live in the README so the README can stay a front door.

## Runtime flow

`mei` is a single native Swift/MLX process. It loads one checkpoint into the
pinned `vmlx-swift` fork engine and serves the OpenAI `chat/completions`
surface. The high-level flow:

1. **Startup** — the CLI parses `--model-dir`, `--served-model-id`,
   `--model-profile`, and the context/memory/cache options; loads the
   model's `config.json` and `.safetensors`; provisions the Metal kernel
   library (`mlx.metallib`, vmlx loads it from the executable's directory
   first); prints the post-load footprint.
2. **Identity** — `GET /v1/models` returns exactly the `--served-model-id`
   string. The model id must be byte-identical to the served id (the
   acceptance suite enforces this).
3. **Chat** — `POST /v1/chat/completions` runs chunked prefill, then decode,
   with in-process KV/prefix reuse across turns. Streaming and non-streaming
   shapes are both supported; `tool_calls` are mapped from the engine's
   Qwen-style `<tool_call>{json}` envelopes.
4. **Reasoning** — thinking-model thought text is exposed as
   `reasoning_content` (opt-out via `--emit-reasoning false`); the
   thinking/visible streams are kept separate.
5. **Fail-closed boundaries** — no fallback model substitution, an explicit
   context-cap rejection beyond `--context-cap`, and a 20 GiB free-disk floor
   enforced by `tools/mei_disk_guard.py` before a server/measurement cycle
   starts.

The launch scripts (`scripts/start_mei_server.sh`, `stop_mei_server.sh`) run an
isolated runtime: dedicated port 8024, own logs/build/model staging under
`~/.local/share/local-model-bench/mei-*`.

## Model selection and prefill

`SetupProfile.all` lists the four [supported models](MODELS.md) and their measured memory envelopes. Setup filters this list against current headroom. The download command uses the same names. `ModelPull` pins each artifact and `Engine.load` checks the local bundle before allocating weights.

`ServerConfig` applies model defaults and explicit overrides before `ResolvedServingPlan` installs process-wide kernel settings. Groot uses the Qwen3.5 MoE architecture. Its measured prefill step is 1,024 tokens with a 256-token fallback on constrained devices. Qwen4 uses 128 and warms its SSD lookup table on eligible Macs. Inkling has a separate greedy completion path. A manual prefill override can change generated tokens.

## Admission and scheduling

By default Mei executes generations strictly single-flight: one generation at a time,
with the slot released only after the generation's post-answer GPU drain and
cache store. In front of that slot sits a bounded admission queue
(`RequestScheduler`): requests wait in a queue bounded by
`--max-queue-depth`, ordered interactive-before-background and FIFO within a
class, with a `--queue-wait-ms` budget. Over-limit arrivals get HTTP 429
`queue_full`; over-budget waits get HTTP 503 `queue_timeout`. The optional
request field `mei_priority` (`"interactive"` default,
`"background"`; the unqualified `priority` field used by other
OpenAI-compatible servers is ignored) selects
the class. A cancelled request — client disconnect — is removed from the
queue, or has its generation cancelled and cleaned up, without ever emitting
a success finish; `GET /v1/mei/status` exposes the queue, counters, and
cancellation-to-slot-release timing. Bounded overlap is an explicit experiment for supported configurations,
not the default. Keep correctness, memory and latency gates separate from
the ordinary single-flight contract. Full contract:
[`docs/INFERENCE-SCHEDULING.md`](INFERENCE-SCHEDULING.md).

## KV / prefix reuse

- In-process (and cross-restart, via an on-disk tier) prefix reuse is owned by
  `vmlx-swift`'s `CacheCoordinator` — hash-chained KV blocks plus hybrid
  companion state.
- Hybrid families (Groot’s `qwen3_5_moe`) are **disk-backed-restore only**,
  so the disk KV tier must be enabled for reuse: `--kv-cache-dir DIR` or
  `MEI_KV_CACHE_DIR`. Without it every request full-prefills (correct, just
  slower).
- Dense `qwen3_5`/`qwen3_8` checkpoints crash the in-memory-only paged tier
  (`SmallVector out of range`, vmlx `mlx/c/array.cpp:335`), and gemma4 bundles
  never restore exact-repeat prefixes on it. With cache reuse on and no
  `--kv-cache-dir`, both families default to a disposable cache under the OS
  temp dir; an explicit `--kv-cache-dir` always wins.
- The chat template's generation-prompt suffix is stripped at store time so
  the standard agentic pattern (identical system prompt, growing transcript)
  hits. `usage.prompt_tokens_details.cached_tokens` reports the reused prefix;
  `/v1/mei/status` exposes live paged/disk/SSM counters.
- Any divergence or missing companion state falls back to a full prefill —
  always correct.
- The SSM re-derive pass after each chat turn costs ~1x prefill at turn end
  (upstream default on; can be disabled for A/B rows — name the mode in the
  row).
  `--ssm-anchor-boundaries K` (vMLX fork commit `91fed8be`, default off) stores
  extra SSM companion anchors at the first K chat role-turn boundaries so a
  mid-transcript diverging agentic edit restores from a retained boundary
  instead of full-prefilling — a TTFT/latency lever, not a decode tok/s lever
  (see `artifacts/design-anchor-ssm-0005.md`).
- `--max-kv-window N` (EXPERIMENTAL): cap the rotating-KV ring at N tokens
  (attention scans at most the ring). Correctness-bounded only; 0 = default
  ring.

## Memory behavior

Memory numbers come from MLX's allocator (`Memory.snapshot()`:
active/cache/peak bytes, plus `--memory-limit-bytes` and `--cache-limit-bytes`)
and `GPU.deviceInfo()` (architecture, physical memory, recommended working
set). The long-gone Cmlx `get_physical_memory` entry point does not exist in
this stack and is not used. `/v1/mei/status` exposes live allocator state, and
the startup log prints the post-load footprint.

**The hang failure mode:** an MLX memory limit below the model working set
makes alloc calls *wait on scheduled tasks* instead of failing. So
`--memory-limit-bytes` must be set **above** the model's working set — the MLX
default limit can otherwise sit below it and hang. Benchmark configs pin
explicit limits (see [`docs/BENCHMARKING.md`](BENCHMARKING.md)).

## Design notes

- **One model per process.** Each server serves exactly one checkpoint by its
  exact served id. Run other models as separate instances on their own ports
  with their own `--kv-cache-dir`.
- **No MTP / speculative decode** — explicitly out of scope (the benchmark's
  own data shows no MTP/speculative win on this hardware).
- **Disk safety.** `tools/mei_disk_guard.py` enforces a 20 GiB free-space floor
  before a server or measurement cycle starts. Disposable per-experiment
  caches (`kv-cache-sweep`, `kv-cache-cell-*`, `kv-cache-anchors-*`,
  `kv-cache-exp-*`) are removed on completion or interruption; pass
  `MEI_RETAIN_KV_CACHE=true` only for a named reuse experiment. Model weights,
  repository artifacts, historical evidence, and protected recent-model caches
  are never auto-cleaned. Decisions are appended to `mei-disk-guard.log` under
  the runtime root.
- **Quantization of the engine's cache** (`--kv-bits 4|8`, `--kv-group-size`,
  `--quantized-kv-start`) is available for rotating-KV quantization but stays
  default-off by convention.

## Scope

Mei targets a compact machine: an M1 Mac with 32 GB of unified memory, with
the primary goal of >=30 decode tok/s, correct tool-calling, and no
long-context collapse on an earlier checkpoint. This narrow scope (one
model per process, a single API surface) is deliberate.

## Generation ownership

One HTTP/1 connection serves one request; responses advertise `Connection: close`.
The channel owns cancellation until the answer is committed. Chat, streamed chat
and raw completions use the same backend event loop. A valid completion record
is the client-visible finish. Missing completion information, a malformed tool
envelope or a backend failure is not success: return an HTTP error before any
SSE frame, or an in-band error without `[DONE]` after visible output. The slot
and RAM/disk reservation remain owned until the backend producer drains.

The HTTP event sink reserves serialized frame bytes before submitting NIO writes
and refunds them on write completion. If one connection would queue more than
4 MiB (including a single oversized frame), terminate that response rather than
silently dropping deltas or stalling the generation slot on a slow client.

An explicitly persistent disk prefix cache can reuse the same flat checkpoint
installation on local APFS. Its key covers the volume UUID, inode, birth,
change and modification times, generation and size of each visible file,
along with context, KV geometry and kernel policy. Mei checks the installation
before and after load; it does **not** reread the weight payload. A copy or
replacement can intentionally miss even when the bytes are identical. Unknown
filesystems, unsupported layouts and changing bundles get an instance-only
namespace. Old alias-only entries are never restored. As with the model
loader itself, do not modify an active bundle.

With `--request-log PATH`, `PATH.lifecycle.jsonl` supplements the existing run
metrics. Join on `request_id`. Each HTTP inference row reports millisecond
offsets from receipt of the request head, using a monotonic clock: `granted`,
`prepared`, `firstBodyFlushed`, `responseFlushed`, and `released` (return from
scheduler submission after slot release). Missing phases were not observed;
a server-side flush is not a client acknowledgement. Streaming response flush
and slot release can occur in either order. `wall_ms` retains its existing
iterator-to-drain meaning.
