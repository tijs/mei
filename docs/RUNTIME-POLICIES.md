# Runtime policies

Mei resolves prefix-cache and weight-residency settings before loading. The
same resolver runs for the CLI and `Engine.load(config:)`. Parsing does not
create cache directories or load weights.

```sh
mei --model-dir /models/qwen --cache-mode auto
mei --model-dir /models/qwen --cache-mode off --mlxpress off
mei --model-dir /models/qwen --cache-mode disk --kv-cache-dir /cache/qwen
```

`--cache-mode auto` retains model-aware prefix reuse: ordinary models use memory;
models whose hybrid state needs disk restoration use a temporary disk tier.
Startup states the effective mode and why. Temporary directories are unique to
each configuration instance, including two servers with the same served ID.
The CLI creates a private directory under the OS temporary directory. On
Ctrl-C or SIGTERM it attempts to remove that session’s cache files. It leaves
unknown files, symlinks, other sessions and previous runs alone. A crash,
SIGKILL or interrupted write can leave temporary files for macOS to reclaim.
Applications embedding Mei manage their own shutdown and cache lifecycle.

## Gemma chat

With the named or saved Gemma 4 E4B model, the CLI can automatically keep
the beginning of two recent prompts in memory. This applies on an M1 Max
with at least 32 GiB, the standard 8,192-token context, 64-token prefill
steps, a single generation slot and the usual unquantized native KV state.
Explicit memory mode on this configuration can use the same path. A smaller
explicit prefix budget in memory mode still applies. Disk mode is separate.
Use `--cache-mode off` to disable reuse.

Mei checks for at least 3 GiB of headroom after memory reserves. It skips
short prompts below 768 tokens, raw completions, thinking and structured
output. A thinking request still gets the usual automatic answer reserve.
Each eligible chat can reuse the longest matching saved prefix. A checkpoint
ends at a complete prefill step and always leaves the last chunk to generate
the answer. Only an exact token match qualifies, regardless of the app or
conversation ID. The memory belongs to the server process, so clients sharing
that server also share the cache. Use a separate process for each trust boundary.

Requests with tool definitions use spare capacity. With two ordinary chat
checkpoints, tool requests bypass reuse. With one chat checkpoint, a tool
prompt can use the second slot if it fits. With no chat checkpoints, two
tool prompts can share the cache. Mei replaces tool checkpoints first when
a chat needs room. A tool request never evicts a plain chat. The two kinds
of request match only their own kind. Mei uses the current request’s schemas
to parse the reply. A matching prefix can include tool definitions and
earlier results. Each new tool call still needs to run in the client.

The two checkpoints share a 320 MiB limit on token IDs and stored tensors.
This is separate from the model, active generation and allocator buffers.
Mei drops the checkpoints after five minutes without cache activity, on a
new request when headroom is low, or at shutdown. It writes no cache files.
`/v1/mei/status` reports `alignedPrefixHits`, `alignedPrefixMisses` and
`retainedBytes`. The paged cache remains disabled. Prompt throughput counts
the full prompt, including the tokens reported in `cached_tokens`.

## Qwen4 chat

The CLI can turn on temporary reuse for the named or saved Qwen4 JANGHT3.0
preset after parsing. It requires an M1 Max with at least 32 GiB of memory,
8 GiB free on the temporary volume, a single generation slot and either the default
512-token step or the previous 128-token step. If the private directory is unavailable, the CLI
continues without reuse. Embedded callers retain the uncached preset.
The eligibility rules below apply only to automatic reuse.

Only temperature-zero chat prompts of 1,024–8,448 tokens without structured
output are eligible. Mei checks disk space again for each request. After two
misses in two minutes, Mei reserves one more attempt for a chat with assistant
history. A match or the end of the window resets the count. If a verified
prefix ends within 512 tokens of the prompt end, Mei can reuse it without
saving another snapshot. The 1 GiB disk budget limits retained cache data.
Temporary writes can be larger and generated text can differ.

With an explicit disk cache, the named or saved Qwen4 preset normally saves
the recurrent state it captured at each checkpoint. It skips an extra pass
over the prompt after generation. A request that shares only part of a
checkpoint may need to process that part again. Automatic reuse already
saves the captured state. Neither path requires a new setting.

The explicit disk optimization requires a prefill step of 512 or 128 tokens,
a single generation slot, unquantized KV, no sliding window, no active spill
directory, no SSM anchors and compiled decode off. Explicit cache slot or
prefix budget tuning and `--ssm-rederive` overrides retain their prior behavior.
These defaults do not apply to a custom model directory.

Pass `--kv-cache-dir DIR` for intentional persistence and ensure only one
server owns it. The CLI skips shutdown cleanup for explicit directories.
A symbolic link to a whole model directory on local APFS can reuse the same
cache as the original path. Mei checks the resolved directory and its file
identities before and after loading. Replacing files or pointing the link at
a different copy causes a miss. If Mei cannot establish a stable identity,
it limits reuse to the current process. Link the whole directory because
some formats require regular files inside the bundle. Protect the cache
directory like the conversations it contains.

`off` disables prefix reuse. `memory` explicitly forbids a disk tier and fails
early if the model/SSM anchors cannot support that choice. `disk` uses an explicit
or temporary directory. Contradictory combinations of `--cache-mode` with legacy
`--cache-reuse`/`--kv-cache-dir` flags fail regardless of flag order. Existing configurations without the new
selector retain legacy selection rules, except an explicit empty directory is
rejected when it would break required disk reuse. Use `--cache-mode off` to opt
out. Library users can set `ServerConfig.cacheMode` and `mlxPressPolicy` directly.

Inkling vocabulary Q4 supports an opt-in memory cache on qualified M1 Max
configurations. It retains one recurrent state snapshot for repeated text
prefixes. `GET /v1/mei/status` reports `cache.alignedPrefixHits`,
`cache.alignedPrefixMisses`, and `cache.promptSnapshotBytes` in this mode.
[Inkling configuration and prompt limits](INKLING.md#reuse-a-repeated-prompt-prefix-in-memory)

Weights now use owned storage. The upstream loader removed cold-tier MLXPress
advice and no longer uses mmap weight storage. Remove `--load-mmap true` and
non-off `--mlxpress`/`MLXPRESS`/`JANGPRESS` settings when upgrading; Mei rejects
these requests before loading instead of silently changing their meaning.
Explicit legacy `--load-mmap false` and `--mlxpress off` remain accepted.
An explicit `--mlxpress off` overrides stale legacy environment values.
Programmatic configuration does not read those environment variables.

`--keep-model-in-memory true|false` requests the upstream bounded weight-residency
lease (default `true`, matching the upstream loader). It is independent of prefix
reuse and allocator buffer caching. The loader can reduce or decline the lease
based on device and system headroom; a true request does not prove that all
weights are wired. Setting it to `false` opts out of that lease, while weights
still use owned storage. `MEI_KEEP_MODEL_IN_MEMORY` forwards the same choice in
`scripts/start_mei_server.sh`. Omitting it preserves the server default.

The former mmap/cold-percentage performance and footprint measurements describe
older releases. They do not qualify this owned-storage path. Fresh model loading,
unloading, memory-pressure, context, cache and speed checks are required.

There are three distinct memory controls:

- `--prefix-cache-limit-bytes`: one shared retained budget for paged KV, rotating
  companions, separate recurrent SSM snapshots and optional solo exact-prompt
  copies, default 512 MiB. It is separate from disk storage and the live
  generation cache/workspace. Status's `promptSnapshotBytes` is a component of
  the shared `retainedBytes`, not an additional allowance.
  In-flight boundary snapshots for eligible cache stores are generation
  workspace and are not counted in that retained budget. With no coordinator
  or for auxiliary requests, Mei skips those snapshots; auxiliary requests
  may still restore a previously cached prefix.
- `--cache-limit-bytes`: freed MLX allocator buffers. Omitted uses the backend
  default on other models. Inkling uses 128 MiB with memory prefix reuse and
  512 MiB with reuse off. Passing `0` disables the buffer pool. Nonnegative explicit
  values are passed to model loading and reapplied for inference. Returned
  buffers that fit displace older cached entries as needed; a single buffer
  larger than the allowance is released. This lets decode-sized buffers replace
  unused prefill shapes. The separate prefix cache stores model state.
- `--memory-limit-bytes`: MLX allocation budget, with `0`/omitted selecting the
  backend default. A budget below the working set can stall allocations.

Cache checkpoints are optional. When the kernel reports warning or critical
host memory pressure, Mei skips nonempty prefix-cache stores before making
their materialization copy and logs the reason. The completed answer stays
successful; a later request may need to prefill again. Normal or unavailable
pressure readings retain the existing byte-budget policy. This snapshot does
not reserve RAM or guarantee that a later prefill working set will fit.
Solo generation skips exact-prompt copies without a usable persistence consumer.
Optional copies reserve shared bytes before materialization and respect that same
pressure check; a decline does not trigger a replacement prefill. Live iterator
copies retain their charge until the final owner releases the snapshot.

None is a total process/GPU/host memory ceiling. Disk usage, physical footprint,
pressure and swap still need independent measurement. Model-specific backend
policies may adjust limits; compare requests with live values rather than assume
requested values are effective throughout every internal operation.

`GET /v1/mei/status` adds `runtimePolicies` with requested/effective cache mode,
selection reason, actual directory and temporary-directory flag, prefix budget,
explicit allocator requests, `weightStorage: "owned"`, and
`keepModelInMemoryRequested`. The latter reports intent, not a per-model grant.
Existing `memory.memoryLimitBytes` and `memory.cacheLimitBytes` report live
allocator settings. Existing OpenAI request/response formats are unchanged.

The unit regressions validate policy selection, loader handoff and allocator
application without loading a model. They do not prove lower Qwen residency,
model accuracy or a completed benchmark. A fresh pinned, supervised admission
is required before any new production-memory or performance claim.

Startup/loadMemory records the measured load peak before resetting the counter
for inference. Live allocator status remains the current inference epoch.

## Choose a context limit

For a launch with built-in settings, `--context-cap auto` gives each request room for its formatted prompt and reply according to the model’s supported window and the Mac’s available memory. Mei counts cached history once. Use a number for repeatable runs:

```sh
mei --model groot-19b-a3b-text --context-cap 65536
curl -s http://127.0.0.1:8024/v1/mei/status | jq '{contextMode, contextCap, availableContextTokens}'
```

`contextCap` is the stable server ceiling. Auto uses the supported ceiling for the model profile. On a Mac with more memory you can request a higher numeric ceiling within the model’s positional limit. Set the client's context window to that value. `availableContextTokens` is an estimate for a new request at the instant you check. The sum of input and output must fit the server ceiling. A 26,000-token formatted prompt at a fixed 26,624 cap leaves at most 624 tokens for output. A smaller requested reply limit still wins; when omitted, Mei uses its configured `--max-tokens` default.

For Majorana, setup saves an automatic ceiling of 8,192, 16,384 or 32,768 tokens
depending on the selected use. The memory estimate at setup time can be lower.
Explicit `--context-cap auto` uses the full 32,768-token ceiling for that launch.
Numeric limits range from 512 to 32,768. Memory checks apply in both modes.

On the qualified 32 GiB M1 Max, automatic SSD spill extends the combined window to 67,584 tokens for Groot and 49,152 for Inkling vocabulary Q4. Mei uses RAM when it fits. Full-attention layers read their spilled history from disk during decode. With the verified Inkling vocabulary-Q4 bundle and spill on the startup volume, Mei can read a subset of the cold pages during decode. See the [0.20.0 qualification](RELEASE-0.20.0.md) for measured rates and tested configurations.

Use `--kv-spill-dir /path/to/directory` to place active KV pages on another
volume. Mei checks free space on the selected volume before admitting a spill
request and reports the resolved directory in `activeKVSpill.directory` at
`/v1/mei/status`. The directory must already exist and be writable.

| Mac unified memory | Example fixed cap | Evidence and trade-off |
|---|---:|---|
| 24 GB | 8,192 | A starting point for a model that fits alongside macOS. |
| 32 GB | 26,624 | Latency-oriented Inkling baseline on the M1 Max. Coding runs also exercised 32,768 total with up to 16,384 output. |
| 64 GB or more | 65,536 | Try a representative long prompt. Memory usage varies with attention architecture, weight size, and other apps. |

Reserve reply space within the window or explicitly raise the cap. A full prompt receives HTTP 400. Temporary memory pressure before generation receives HTTP 503; compact the conversation, request a shorter reply or retry after memory is available. In a stream, discard unfinished output or tool calls if a terminal error frame arrives.
