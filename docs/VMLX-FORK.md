# Mei vMLX fork

Mei consumes the public fork [`tijs/vmlx-swift`](https://github.com/tijs/vmlx-swift)
through SwiftPM. The fork keeps [`osaurus-ai/vmlx-swift`](https://github.com/osaurus-ai/vmlx-swift)
as its `upstream` parent; the local checkout lives at
`~/projects/vmlx-swift` and has:

```text
origin   https://github.com/tijs/vmlx-swift.git
upstream https://github.com/osaurus-ai/vmlx-swift.git
```

Mei's `Package.swift` and `Package.resolved` pin an exact published fork
revision. A fresh Mei build retrieves the fork through SwiftPM. There is no
normal build-time patch application and no dependency on a local SwiftPM
repository cache being pre-populated.

## Mei 1.7.1

[vMLX c7d04e31](https://github.com/tijs/vmlx-swift/commit/c7d04e31394b7f20c8d2677300b07a7ac03ffe33)
incorporates Osaurus through [#961](https://github.com/osaurus-ai/vmlx-swift/pull/961).
The fork pins [MLX 0.34.0](https://github.com/tijs/mlx/commit/b1c226a58ad29e87ce9f8239d7f48e8adc9bf29a)
and [mlx-c](https://github.com/osaurus-ai/mlx-c/commit/71f3695ff4ebc6cca6ada09041f1b9b0fc5b0ee4).
It carries forward Mei's Metal allocator safeguards, M1 Max tuning and Inkling kernels.
Disk hydration now applies the same headroom check and shared memory budget
as new recurrent states. Pressure eviction releases the corresponding charges.

Mei and its tests use the fork's pre-expanded VMLXTokenizerBridge. This
avoids starting the Hugging Face macro plugin during a sandboxed build.
The upstream macro API remains available to other clients. When updating
the fork, run `python3 scripts/generate_tokenizer_bridge.py --check` from
its root. If the templates changed, review their new structure, regenerate
without `--check`, and retest tokenizer and chat-template parity.

### 1.7.1 M1 Max checks

The 32 GB M1 Max ran two cold launches at the shipping defaults, a 1.7.0
control and a switch comparison. After one warmup, each median covers ten
48-token greedy completions per prompt length. All 22 outputs per model
matched across runs. Rates are decode tokens per second, short / loaded.

| Model | 1.7.0 | 1.7.1 | Repeat | Alternate |
| --- | --- | --- | --- | --- |
| Groot | 55.78 / 54.91 | 57.84 / 56.02 | 57.91 / 56.08 | 57.82 / 56.11 |
| Qwen4 | 53.04 / 52.44 | 54.58 / 54.23 | 54.37 / 53.92 | 54.50 / 54.08 |

The alternate Groot run enabled Qwen35 decode regions with routed compilation
off. The alternate Qwen4 run disabled both switches. Keep the existing defaults.
These measurements cover these prompts only.

## Mei 1.6.2

[vMLX b02e5578](https://github.com/tijs/vmlx-swift/commit/b02e557812496f29cecc3c1701ad291e84b1e989)
backports the Q8 append fix from [#960](https://github.com/osaurus-ai/vmlx-swift/pull/960).
Separate temporary storage keeps a copied key valid when the value also
needs a contiguous copy. The regression covers BF16 and FP16 at group
sizes 32 and 64.

From [#959](https://github.com/osaurus-ai/vmlx-swift/pull/959) we took
Glimmer recipient parsing, ATEM tool isolation and tool schema forwarding.
Mei selects the fork's `muse_glimmer_mei` parser to keep intermediate
commentary on the reasoning channel. With the upstream parser, Juni
concatenated progress and answers, failing two of four tasks. The Mei
parser passed all four. Keep that distinction when syncing the fork.

On the M1 Max all 17 Glimmer replays matched 1.6.1 for visible text, tool
names and arguments, and cache reuse. Both runs reused 52,736 of 63,064
prompt tokens in the first 12 turns. Raw stream hashes changed because
the parser stripped stray spaces and closing brackets from reasoning.
MLX, mlx-c and SSD cache accounting are unchanged.

## Mei 1.6.1

[vMLX 3da2dbb1](https://github.com/tijs/vmlx-swift/commit/3da2dbb1a4905002c738f46081a2f9bd1596076e)
replaces the 1.6.0 unfused gating workaround with the packed Q8 fix from
[Osaurus #926](https://github.com/osaurus-ai/vmlx-swift/pull/926). The fused
kernel uses a precise sigmoid and rounds the gate to the input dtype before
multiplication. Keep the two snapshot adjustments described below.

On a 32 GiB M1 Max, all 11 focused verifier and packed-cache tests passed.
Mei passed 596 offline tests with 12 skipped. Native MTP stays off. In a
diagnostic build with cache reuse off, two rounds of eight warmed Qwen 4
requests took 271.5 and 214.7 seconds with adaptive MTP versus 134.5 and
127.0 seconds with plain decoding. At temperature zero, the prose and Chinese
answers differed between modes in both rounds. The production build matched
plain decoding on visible text and tool calls for all eight requests.

On the 1.6.1 release binary, 24 greedy retrieval responses matched the
recorded 1.6.0 default responses byte for byte across two cold starts,
including one unwanted bold number per launch. Disabling fused gating
produced a second bold number per launch. With ten warm samples per setting
and prompt length in ABBA order, median short and loaded decode rates were
32.2 and 26.2 tokens/s with fusion, versus 30.8 and 26.2 without it. This
comparison covers retrieval only. Longer free-form answers can change.

## Mei 1.6.0

[vMLX d775f68d](https://github.com/tijs/vmlx-swift/commit/d775f68d91fdb3f2e0989410ae564c4d135206d9)
includes the entire [Osaurus batch](https://github.com/osaurus-ai/vmlx-swift/compare/ad3fa222...c52ce716)
after the 1.5.0 upstream base. This covers #909, #910, #912 and #915 through
#921. The rest of the SwiftPM graph is unchanged.

Preserve three fork adjustments when syncing again.

- A declined RAM reservation still returns an independent SSM snapshot to the
  current caller. The shared cache must not retain it.
- Solo, batch and MTP prefill use the same stable prompt boundaries. Solo
  requests without a store and auxiliary requests skip the snapshot copies.
- Qwen 4 configurations with MTP layers use unfused attention gating throughout.
  On M1 Max the fused path caused five packed verifier comparisons to differ
  from plain decoding by 0.00390625. The eight verifier tests pass after the
  change. This does not enable native MTP in Mei.

The 32 GiB M1 Max passed 596 offline Mei tests (12 more skipped), 56 upstream
cache tests and 15 focused retention, progress, logits and verifier tests.
Gemma passed 10 live tests and 13 API probes on each of two launches. With
the first server stopped and its disk cache copied, the second restored
1,350 of 1,353 prompt tokens and returned the expected answer.

After memory became available, the release candidate matched all 28 Qwen 4
responses from 1.5.0, including two with unwanted bold formatting. Median
decode rates for short and loaded prompts were 34.2 and 29.3 tokens/s
(1.5.0 measured 20.9 and 23.5). These brief replies are sensitive to timing.
Each median uses ten warm samples across two launches per build in ABBA
order. The cache-off native MTP diagnostic took 149.7 seconds for eight
requests versus 105.6 seconds for plain decoding and changed visible text.

On the versioned 1.6.0 binary, changing only
`VMLX_QWEN4_EXP_COMPILE_ROUTED_MOE` from its default to zero gave the same
48 replies across four launches. Ten warm samples per setting and length
gave median short and loaded rates of 35.1 and 29.2 tokens/s at default,
and 34.0 and 29.0 with the switch disabled.

Glimmer matched all 17 normalized replay hashes and passed four live Juni
tasks on both builds. Both reused 52,736 of 63,064 tokens in the first
12 turns. Candidate prefill took 109.7 seconds versus 108.2 on 1.5.0.

The separate Ling KDA fused decode and rollback tests hit a Metal limit
(512 threads requested, 448 allowed). Only BailingMoeV3 calls that kernel
in this revision. None of Mei's supported profiles exercise it.
The fork's follow-up [ea00aa93](https://github.com/tijs/vmlx-swift/commit/ea00aa9351ae80a788e95f27001177759f1344ee)
updates source tests only. Mei pins the runtime revision tested above.

## Mei 1.5.0

[vMLX 75b239c6](https://github.com/tijs/vmlx-swift/commit/75b239c6fa3cc4290d725be9b2f9860ddbbddab8)
adds a bounded solo DFlash2 checkpoint to the #911 base below. Mei enables
it for Glimmer text with the verified drafter. Preserve the typed local
window layers on restore, keep the final token for fresh logits and publish
only after successful generation. The ordinary coordinator remains separate.

On the 32 GiB M1 Max, a release build replayed 12 consecutive Juni requests
at an 8,192-token context and low effort. Prefix reuse restored 52,736 of
63,064 prompt tokens. Prefill fell from 580.7 to 106.5 seconds, with matching
streamed output after removing generated tool IDs. Including five repeat and
invalidation probes, peak process footprint rose from 14.97 to 15.41 GiB.
Live Juni passed copy, amend, compare and revision in both modes. The orders
CSV task still exhausted its reply allowance.

### Earlier #911 base

[vMLX 0f45994b](https://github.com/tijs/vmlx-swift/commit/0f45994b680a1d38e7ec650b5b77e47dc225f669)
merges [#911](https://github.com/osaurus-ai/vmlx-swift/pull/911) at
`ad3fa222`, following #870 and the fork's six-site draft cache ownership
test correction. MLX stays at `c1bbd0c7` and mlx-c at `f7f0454b`.
The #912 changes are outside this comparison.

On a 32 GiB M1 Max, two Qwen 4 launches per binary in opposite orders
matched the published 1.4.1 replies, including a bold numeral on one
digits-only case. Median prefill for 2,354 tokens was 5.283 s on the
release and 5.287 s on this pin (ten warmed requests each). Both reused
4,560 tokens on the default chat follow-up. The ten live Swift checks
and thirteen API probes passed with an 8,192-token context.

With experimental SSM anchors, removing the 1,730-token root from a
copy of a stopped server's cache still allowed both binaries to restore
the 4,075-token checkpoint after restart. Warm cache stores still took
about 27 seconds. Keep anchors off by default. These checks cover Qwen 4
and do not qualify the new Hunyuan or Ling paths.

A second resolution with the same vMLX pin updates SwiftNIO to 2.106.1
and nine related Swift packages within their existing version ranges.
The offline tests and both live Qwen 4 suites also passed with this lock.
Swift Crypto stays on 4.5.2 and SwiftSyntax on 600.0.1 to satisfy vMLX.

## Mei 1.4.1 dependency provenance

[vMLX 3fb91db5](https://github.com/tijs/vmlx-swift/commit/3fb91db5fe85cae8e015674c4d47497205c75707)
merges the released fork with Osaurus through
[#906](https://github.com/osaurus-ai/vmlx-swift/pull/906) and
[#907](https://github.com/osaurus-ai/vmlx-swift/pull/907).
It retains the 1.4.0 MLX and mlx-c gitlinks and every other SwiftPM selection.
The merge preserves throwing SSD spill, Gemma shared affine attention, Inkling
tool envelopes and the guard against replay after declining a prompt snapshot.
Block-backed disk restores validate token counts, allocation sizes and tail
shapes before copying. This path is separate from active KV spill.

The named Qwen 4 text preset uses 512-token prefill steps. Both 512 and
the previous 128 qualify for automatic disk reuse on supported machines
and skip SSM re-derivation under the standard disk policy. The upstream
2,048-token recommendation would exceed our additional memory budget.

## Mei 1.4.0 dependency provenance

Mei pins [vMLX dc86aa24](https://github.com/tijs/vmlx-swift/commit/dc86aa248ede6b0ee3ff69c871ddb6d77ed293e3).
It combines the upstream changes through #901 with native Glimmer 1.5,
active SSD KV spill, bounded prompt snapshots, serialized paged cache reads,
processor validation before loading weights and Inkling tool streaming.
The text-only Inkling target skips the unused vision tower and draft model.
For 32-token compact Inkling prefill on M1 Max, the fork indexes the original
token rows and writes the down projection in routing order. The current Q4
profile uses different expert weights and does not select this optimization.
The archived compact model remains outside Mei's catalog.

The MLX submodule keeps the released [c1bbd0c7](https://github.com/tijs/mlx/commit/c1bbd0c7d362b566ceb291de061c64918149ca88).
That revision includes upstream 4394aed0 plus three Mei commits for Metal
buffer reuse, attention and expert projections. The SwiftPM graph selects
Swift Crypto 4.5.2 and Swift Syntax 600.0.1 to satisfy the fork's constraints.
The other package revisions are unchanged from 1.3.0.

## Mei 1.2.10 dependency provenance

Mei 1.2.10 pins [vMLX `766170d135334391a30e739e700c6d9b45a98142`](https://github.com/tijs/vmlx-swift/commit/766170d135334391a30e739e700c6d9b45a98142), a backport of [the ByteFallback streaming fix](https://github.com/osaurus-ai/vmlx-swift/pull/890) onto the 1.2.9 pin `802f7395`. The transitive package selections and MLX and mlx-c submodule revisions are unchanged.

## Mei 1.2.3 dependency provenance

Mei 1.2.3 pins [vMLX `e38d381e30a6e01943ed915c69638788fb5b317a`](https://github.com/tijs/vmlx-swift/commit/e38d381e30a6e01943ed915c69638788fb5b317a).
The two fork commits backport vMLX #888 and fix Gemma's affine cache updates.
The MLX core and C bridge gitlinks are the same as in Mei 1.2.2, as are the
other exact selections in [the bundled lockfile](../Package.resolved).

## Mei 1.2.0 and 1.2.1 dependency provenance

[Mei 1.2.0](https://github.com/tijs/mei/releases/tag/v1.2.0) was built from
`92340d67452f21e11aebcd104620846e54d5e5f6`.
[Mei 1.2.1](https://github.com/tijs/mei/releases/tag/v1.2.1) was built from
`aa29fed64d7ce165c186db6bf5c7511ce51f13a5`. Both release manifests and lockfiles
pin [vMLX `fdbdf1667469c4974ca7e5d129591eb57e87ddea`](https://github.com/tijs/vmlx-swift/commit/fdbdf1667469c4974ca7e5d129591eb57e87ddea).
That revision records these submodule gitlinks:

- MLX core (`tijs/mlx`) at `c1bbd0c7d362b566ceb291de061c64918149ca88`.
- C bridge (`osaurus-ai/mlx-c`) at `f7f0454bbed5ab691576e5be133985db1af0b05e`.

The [1.2.0 lockfile](https://github.com/tijs/mei/blob/92340d67452f21e11aebcd104620846e54d5e5f6/Package.resolved)
records the full SwiftPM graph, including SwiftNIO 2.106.0, Swift Crypto 5.2.0
and SwiftSyntax 604.0.0.

## Published dependency pin: 0.28.0

The fork pin is `d0b6e02b264135dbb8527c08797ac8bf1413f33e`. Its MLX and mlx-c gitlinks are `81695ed76fc36b0241e517eea5355446479c1ad9` and `f7f0454bbed5ab691576e5be133985db1af0b05e`, respectively. This is a selective integration reviewed through upstream `c7e01ca1`, not a whole-tree merge. The previous rollback pin is `fa6b65e4c331480aabc2267b7beb6e82145be6eb` (Mei 0.27.0). See [release notes](RELEASE-0.28.0.md) for runtime coverage, opt-ins and exclusions. `scripts/integration/upstream_ab.py --help` describes the bounded HTTP smoke on a staged Groot model.

## Published dependency pin: 0.11.1

Mei 0.11.1 pins vMLX to `e280bd2b87dff614991cb6f9213adaf797eb2db4`.
It includes Apple MLX core main through `fc344c98` via the pinned fork
revision `b06cc4dc5af50e281b1b6309b2f7b79719fa9427`, with the C bridge
at `1169bf6796e05e5857f8d40af5a66b361df3ae5b`. These immutable revisions
keep the qualified M1 Max attention selector and disable graph debug checks
in both C++ targets in Release mode. See [the release notes](RELEASE-0.11.1.md)
for model coverage.

## Previous dependency pin: 0.11.0

[Mei 0.11.0](https://github.com/tijs/mei/releases/tag/v0.11.0) pins vMLX
`3cb7240a39d92475345c6c1d0c9057da31a2f289`. That revision includes Osaurus
vMLX through `1bcd74ad` and Apple MLX Swift through `5f117a2e` (0.33.0
plus three commits). Its MLX core pin is
`49631e976f01ba148abf4b041ca61ff2f1d5bfdd`, based on Osaurus core
`3b39b5e7` and Apple MLX 0.32.4. The core pin also carries the
qualified M1 Max attention selector. These are release pins; they do not
track the moving upstream branches at build time.

The release preserves Mei's bounded prefix storage, raw-text generation and
request-local constrained decoding while adapting to upstream materialization,
host-read and eval-lock ownership.

Upstream's owned weight storage replaces the earlier mmap path. Mei exposes a
bounded residency request with explicit CLI/library/status behavior; see
[runtime policies](RUNTIME-POLICIES.md) for migration and limits. Existing
performance claims for mmap/aligned loading describe earlier releases.

Qwen tool-prefix fixes apply to Qwen/Ornith/Groot. Gemma template, quoted-XML
tool parsing and activation-dtype updates are inherited for future qualification
of the queued text-only Gemma pack. Source support does not establish admission
of a new checkpoint or image-conditioned behavior.

On macOS, backend `RuntimeDiagnostics` uses the private unified log by default.
For terminal or owned benchmark capture, set `VMLX_DIAGNOSTICS_STDERR=1` alongside
the selected trace flag, for example `MLXPRESS_GENERATION_PROFILE=1`. The first
flag selects the output destination; the second enables phase counters. Earlier
versions wrote those counters directly to stderr. The default preserves
best-effort logging for hosts with disconnected stderr; explicit capture uses
the existing supported opt-in. Profiled timings remain diagnostic observations.

Several upstream features need a separate integration gate:

- Mei retains its own tested strict schema compiler and token mask. Upstream's
  native schema path has different tokenizer, reasoning/tool and completion
  contracts; switching implementations requires contract and real-model parity.
- Concurrent checkpoint loading and byte-level load progress do not yet preserve
  Mei's complete key-filtering, owned-storage and residency accounting contracts.
  They are not advertised as active Mei features.
- MTP/DFlash and newly registered model families require exact checkpoint/head
  provenance, greedy correctness and measured short/long-context benefit before
  enabling a serving profile.

The [qualification and contribution index](../artifacts/upstream-refresh-20261106/README.md)
records exact artifacts, negative/positive regressions and fourteen small issue-first
upstream PRs. The overlap audit excluded snapshot guards and quantization aliases
already upstream. Fork-specific ownership policy remains separate where an
independent upstream benefit has not been established. PR publication does not
mean upstream acceptance.

## Published dependency pin: 0.10

Mei 0.10 pins vmlx **`9db62ce10416db4a33ff0108dca6fc00bdadfff7`**,
which retains the phase-flag lookup optimization and pins MLX core
**`bbdcd4d1431e64a4ae44f353cea6ec0be72f4bee`** from
[`tijs/mlx`](https://github.com/tijs/mlx), based on `osaurus-ai/mlx` at
`c0a51a085b9252dc6469afe1aed772b1f538c9b0`.

The core change admits recent buffer shapes within a bounded allocator pool
and releases oversized returns. Four real-Metal regressions reproduce the old
behavior and pass through the new published dependency chain. They do not
establish a model speed improvement; native/context/numerical and unprofiled
throughput qualification remain required before release. Exact application,
dependency, binary and Metal identities belong in the release evidence.

The shared optional cache-store guard also vetoes nonempty stores when the
kernel reports warning or critical host pressure. It preserves normal-pressure
byte budgeting and reclaimed-mmap footprint accounting, adds no operator
setting, and logs why a checkpoint was skipped. A pressure sample is not a RAM
reservation; this guard does not establish the cause of a prefill peak or
replace real-model qualification.

The earlier pins and fork history below are preserved as historical evidence.

## Historical pins: 0.6.1 and 0.7.0

The released Mei 0.6.1 build pinned **`fef563a5`**
(`fef563a55b4f22d4530b3439c1edb233cfc44a8f`). Mei 0.7.0 pins
**`633fe166`** (`633fe166630ef04310aea7d5a1795555ab32970d`), the pushed
`main` of `tijs/vmlx-swift`. The new commit adds the public request
logit-processor seam used by Mei's token-level structured-output decoding. The
fork `main` integrates upstream history through `e07bd67b` (upstream `main` at
the last sync) plus the fork-side commits below.

Since the previous Mei pin (`44461ffd`, the 0.4.2-era revision), the fork
`main` advanced 152 commits: **133 upstream commits** (integrated by two sync
merges, `d38d3c50` and `fef563a5`) and **19 fork-side commits**.
The pinned MLX C++ submodule (`Source/Cmlx/mlx`) moved from the 0.31.1-era
revision to **0.32.2** (`c0a51a08`).

## The 19 fork-side commits since the 0.4.2-era pin

All pushed, each with a focused message, each independently cherry-pickable.
They are Mei-maintained changes; none is represented as an upstream-accepted
change.

| Commit | Scope |
|---|---|
| `a6694f8e` | `BaseConfiguration` accepts `quantization_config` as an alias for `quantization` |
| `78c0b454` | gate `prism_hadamard_qwen35` behind a default-off portability flag |
| `fb0b80eb` | Prism-Hadamard transform modules + `Load.swift` `bonsaiTransform:` seam |
| `47f838a4` | harden Prism-Hadamard manifest/sign/shape validation + install-path tests |
| `04b8959f` | validate both packed dims against the leaf; consume keys transactionally |
| `82f420f4` | later-entry transactional-consumption test fails in-loop, not during resolve |
| `379d529b` | pinned-runtime FWHT parity gate for the block-1024 Prism-Hadamard seam |
| `54f017ea` | wire the validated Prism-Hadamard plan into the LLM factory/load path |
| `f29587fb` | decode the pinned pack's nested `text_config` in the factory/load handoff |
| `6a81ca32` | flatten `language_model` wrapper; drop vision sidecar for the text-only Bonsai load |
| `12121099` | break chained cache/store-boundary trace interpolation into lets |
| `46933d60` | fail closed on integer packed scales/biases dtype |
| `559b6ee6` | pin mlx submodule to the default-off head_dim-256 full-SDPA admission experiment |
| `746d1c47` | exclude SDPA admission doctest from the Cmlx target; pin the bd=256 full kernel source |
| `8c7df5bd` | pin mlx default-off bd=256 remedy tile; mirror steel kernels |
| `d38d3c50` | merge: upstream sync into `integrate/main-upstream-sync` |
| `f1c428d1` | integrate: merge the validated Bonsai 2 Prism-Hadamard work into fork `main` |
| `fef563a5` | merge: upstream sync into `integrate/main-upstream-sync` (fork `main` tip at the 0.6.1 release) |
| `633fe166` | add request-scoped logit-processor composition to `TokenIterator`, with focused ordering/copy/default-path tests |

The `bonsai2`-prefixed commits (14 of the 19) are the Bonsai 2 Prism-Hadamard
work: a default-off `prism_hadamard_qwen35` portability gate plus the
transform modules, validation, load-path wiring and mlx-submodule pins that
make it reproducible. They ship gated off by default, unchanged from Mei
0.6.0; nothing changes for the models Mei serves unless the flag is
explicitly enabled.

## Earlier Mei-maintained commits (also in the fork)

The 13 fork-side commits predating the 0.4.2-era pin remain in the fork's
history:

- **The six former patch-queue commits:** `ae1783be` (quantized rotating KV
  cache), `1326d803` (quantized rotating disk store), `ab09d363` (long-prompt
  compiled-decode guard), `9b8e93b1` (bounded KV-window probe),
  `91fed8be` (explicit SSM anchor boundaries), `318a4e68`
  (gen-suffix-stripped cross-turn boundary for rotating/companion topologies,
  formerly local-only — **now pushed**; a pure source build needs no local
  SwiftPM edit).
- **The three Laguna model fixes:** `1cd53409` (unwrap `language_model.`
  prefix in sanitize), `b9dd75f4` (normalize routed gate layout before load
  dequantization), `f2a7dc0f` (compile routed SwitchGLU separated decode for
  the affine S-2.1 XS topology).
- **The three cache boundary-capture fixes:** `654eb455` (stop re-deriving
  durable boundaries on MambaCache hybrids), `4a1069a4` (capture prefix
  boundaries correctly, including after a restore), `44461ffd` (warn when a
  restore matches a stable boundary instead of its seed).
- **The 2026-09-07 upstream sync merge** `e37d1d59`.

## Upstream history

The 133 upstream commits integrated since the 0.4.2-era pin are the
upstream-accepted history of `osaurus-ai/vmlx-swift` — notably Spark 2.5
prefill fusion, rotating-cache boundary snapshot reuse, MiMo V2.6,
ModernBERT and Linux CI builds. They are **not** Mei-validated: no model Mei
serves has a profile for those additions, and Mei's acceptance matrix is
unchanged. A future re-pin must re-run Mei's acceptance probes against the
new pin before release.

## Normal workflow

For Mei work:

```bash
cd ~/projects/mei
git pull --ff-only origin main
swift package resolve
swift test
```

For vMLX work:

```bash
cd ~/projects/vmlx-swift
git fetch origin upstream --prune
git switch main
git pull --ff-only origin main
# Make and test a focused change.
git push origin main
```

Keep `upstream` available for comparison and future synchronization. Do not
rewrite fork history or force-push `main` as a shortcut.

## Preparing upstream PRs

Before proposing a change upstream, compare the fork with the latest parent:

```bash
cd ~/projects/vmlx-swift
git fetch upstream --prune
git log --oneline upstream/main..main
git diff --check upstream/main...main
```

The commits can be offered separately, in dependency order. The former
patch-queue commits `ae1783be`/`1326d803` form the rotating-KV/storage pair;
`ab09d363` is independent; `9b8e93b1` depends on the generation parameter
additions from `ab09d363`; `91fed8be` adds the SSM boundary path
independently of the bounded-window probe. The `bonsai2` Prism-Hadamard
series is a self-contained, default-off feature set. Any upstream PR must
include focused regression tests and re-run Mei's acceptance matrix before
Mei advances its pin.

## Updating Mei's pin

After a verified fork change:

1. Push the fork commit to `tijs/vmlx-swift`.
2. Update the revision in `Package.swift`.
3. Run `swift package resolve` so `Package.resolved` records the fork URL and revision.
4. Run the focused tests, release build, and relevant long-context/agentic acceptance probes.
5. Commit the Mei pin update separately from unrelated source changes.

The old `patches/` directory is intentionally not part of the normal workflow;
the fork commit history is now the source of truth for these engine changes.
