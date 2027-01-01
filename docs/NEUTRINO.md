# Neutrino-2 on Apple Silicon

Powered by Neutrino, Fermion Research

Mei’s MIT license covers its independent implementation. Neutrino-2 requires
a separately acquired local checkpoint. Keep the weights, tokenizer, speculative
head, converted tensors and Fermion binaries outside the repository, test fixtures
and release archive. No model is downloaded by the reader.

Review the [Fermion Community License 1.1](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md)
that accompanies the model before use. Downloading, installing or using the
materials constitutes acceptance. Conversion does not remove these terms.

- Personal noncommercial use and qualifying research or education are free.
  Any organization may evaluate for up to 30 days.
- For free commercial use an organization including affiliates must have both
  under US$1 million in prior fiscal year gross revenue and under US$1 million
  in total funding raised. [Register before commercial use](https://fermionresearch.com/phonon/register).
  Other business use outside the exemptions requires a commercial license.
- Keep the attribution above visible for products or services using the model.
  Name Neutrino-2 and Fermion Research in benchmark publications.
- Redistribution requires the license, binding recipients to its terms, preserving
  notices, describing changes and giving attribution. Check the upstream NOTICE
  too. Separately licensed SDKs and runtimes have their own terms.
- Model text belongs to the user. The materials, derivatives, outputs and internal
  activations may not be used to train, distill or improve a language model outside
  the license's derivative family. Review acceptable use and export rules as well.

Before distributing an application, review its deployment and asset delivery against the
version accompanying the download. Keeping assets separate does not waive use
restrictions.

## Start the server

Use macOS 26 or later. Review the model terms above and obtain these three
files from the [pinned model revision](https://huggingface.co/FermionResearch/Neutrino-2/tree/1c3d929300a9c4629a469b33ca6c247f81939990).
Mei verifies all three checksums at startup. Keep them together outside the checkout.

```sh
hf download FermionResearch/Neutrino-2 \
  --revision 1c3d929300a9c4629a469b33ca6c247f81939990 \
  neutrino-2-mac.weights tokenizer.json chat_template.jinja \
  --local-dir "$HOME/Models/neutrino-2"
mei --enable-neutrino --model-dir "$HOME/Models/neutrino-2"
```

For faster decode on a 32 GB M1 Max with ample free memory, append
`--neutrino-expand-core`. The expanded graph uses about 16 GB before
other apps and temporary loading buffers. Compact loading is the default.

```sh
curl -sS http://127.0.0.1:8024/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"neutrino-2","messages":[{"role":"user","content":"Name two moons of Mars."}],"reasoning_effort":"low","temperature":0,"max_tokens":256}'
```

Send text messages and OpenAI function definitions in `tools`. Use `tool_choice`
`auto`, `none`, `required` or an explicit function selection. For a follow-up, include the assistant message with its
tool calls and one tool message per result with the matching `tool_call_id`.
Use `stream: true` for SSE. Tool calls are emitted after validation.
Reasoning is returned separately from content.

This backend processes one request at a time, with an 8192-token total
context, FP16 KV and a default reply limit of 2048 tokens. Prompt processing
advances one token per step. Long histories can take time because each turn
starts fresh. Prefix reuse, speculation, images and
constrained JSON generation are unsupported.

## Measurements on a 32 GB M1 Max

With `--neutrino-expand-core`, the 1.7.0 server generated three identical
256-token story continuations at a median of 41.21 tokens/s. This uses
the generation time reported in API usage, excluding prompt processing
and the first output token. A fresh request reprocesses its full history.

For a separate comparison, we replayed the same 1,056 input tokens through
Mei and Fermion Research’s Neutrino-2 runtime three times with FP16 KV,
8192 context and speculation off. The first step was excluded from throughput.
Median warm decode reached 41.89 tokens/s in expanded mode and 37.84 for
Fermion. Peak process memory while retaining all logits was 16.47 GB and
6.22 GB respectively. Compact mode reached 36.37 tokens/s at 6.20 GB.
Mei’s top prediction matched Fermion’s at 1,041 positions. At the other
15 positions Mei selected Fermion’s second choice. This comparison measures
forward passes on fixed inputs. Free-running responses may diverge.

## Local verification

On an idle Apple Silicon Mac with macOS 26 or newer and Xcode selected, run

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
swift test --filter Neutrino
MEI_NEUTRINO_WEIGHTS=/path/to/neutrino-2-mac.weights \
  MEI_NEUTRINO_METAL4=1 swift test --no-parallel --filter Neutrino
```

Without either variable, Swift Testing runs the synthetic cases. Set only
`MEI_NEUTRINO_WEIGHTS` for the CPU checkpoint tests. The Metal opt-in also
checks packed projections against scalar decoding, exercises same-expert
batches of 1, 64 and 413 tokens, and runs two incremental forward steps. These
batch checks cover a projection only. Full-prompt prefill, generation quality,
cache reuse and timing require separate qualification. The tests exercise both
the Swift reference path and the GPU graph. Run with `--no-parallel` to avoid
holding multiple copies of the packed model on the GPU at once.

The tokenizer vocabulary matches Inkling-2-Mini byte for byte for this release.
The chat template differs. Preserve the Neutrino template separately and verify
rendered token IDs, tool calls and stop handling before serving requests.

For a local numerical regression check, also set `MEI_NEUTRINO_REFERENCE` to
a private directory with `reference-0.f32` and `reference-1.f32`. Each holds the
200,058 unpadded FP32 logits in little-endian token order from the reference
engine after feeding token 42, then 314 in the same 8K FP16 KV session with
speculation off. The test checks identical top choices, equal top-ten sets and
logit RMSE below 0.02 on this specific smoke test. Keep these files outside git.

## Decode benchmark

Build a standalone optimized probe from the checkout root. Run only on an
idle GPU with the checkpoint environment variable above set.

```sh
swiftc -O -whole-module-optimization -target arm64-apple-macos26.0 \
  Sources/MeiCore/Neutrino/*.swift tools/neutrino-decode/main.swift \
  -o /tmp/mei-neutrino-decode
/usr/bin/time -l /tmp/mei-neutrino-decode
```

The default probe feeds the same eight token IDs four times. Optional positional
token IDs replace that sequence. Throughput divides the number of steps after
the first by their total forward time. Compare identical inputs and FP16 KV
settings. This isolates short-context decode. It does not time prompt prefill,
token sampling, streaming or a Juni task. Always report the first step separately
and report startup independently. Graph construction uploads the packed
weights and records the indirect commands before timing starts.

For the high-memory research path, run
`MEI_NEUTRINO_EXPAND_CORE=1 /usr/bin/time -l /tmp/mei-neutrino-decode`.
The compact path remains the default. On the M1 Max the expanded probe peaked
at about 15.6 GB versus 5.35 GB for compact, before retaining a long sequence
of logits. Allow additional headroom for the mapped checkpoint, temporary
buffers and other applications. Record swap activity during each run.

Expansion runs on Metal 4 during graph construction. It decodes the routed
experts in layers 6 through 17 and the vocabulary tail into signed bytes,
and converts five-bit attention weights to pairs of half-precision centroids.
The GPU still applies the original scales in float. Each upload waits for
one matrix to finish so temporary allocations can be released. Decode keeps
one host wait per token. No expanded tensors are written to disk. Setting
the same flag for the serial Metal tests adds a 65-step comparison of all
expanded and compact logits on fresh graphs.

`NeutrinoDecodeGraph` owns the buffers and visit histories for one sequence.
Swift records the compute pipelines, buffer offsets and dispatch sizes once
in an indirect command buffer. The residency set includes every referenced
pipeline, allocation and the indirect command buffer itself. A barrier starts
each new dependency level. Each step supplies a token ID and position, then
replays the recorded commands in one Metal 4 submission. The only host wait is for
completion before returning the final scores. A timed-out graph must be
discarded. Cancellation leaves the committed position unchanged. Local KV
rings keep one spare slot, and each convolution writes only the current
position in its four-slot history, so a retry can overwrite the same slots.
Drop the graph to release the sequence and its weights.

The attention input kernel normalizes each vector and computes its rotation
in the same dispatch. The expert activation feeds directly into the down
rotation. One SIMD group selects all eight routes using registers. It breaks
ties by expert ID, normalizes in selection order and writes the descriptors in
ascending ID order. The post-attention and post-MLP kernels combine convolution
and residual addition while retaining the rounding step between them.

Both layouts repack four-bit projection weights during upload. Each GPU
lane reads one word containing its weights from two consecutive groups.
This keeps the payload the same size and preserves the accumulation order.
The same upload places the scale factors in row order after the codes.
Each lane loads at most one half-precision scale, then broadcasts it to the
SIMD group when needed. Multiplication stays in float.
Three-bit projections keep the checkpoint layout.

For packed experts the upload groups each 16-bit word across 32 rows
within a plane. Adjacent lanes read consecutive words, including the seed
from the preceding plane. This keeps the original bit rates, byte offsets
and payload size. Compact mode applies it to all routed experts. Expanded
mode uses it for the outer layers only.

For the expanded experts and vocabulary tail, each step reads nine
planes of 32 rows together. Interleaving the planes lets one threadgroup
read 288 consecutive four-byte vectors. The conversion and decode kernels
use the same layout, leaving the checkpoint untouched.

Each query and output projection in the repeated core has a rank-32
correction. Eight lanes compute each row of the final correction projection
and add it directly to the base result. This removes one intermediate
vector and one dispatch per corrected projection, or 72 dispatches per token.

Long dense projections use 128 threads per output row. Each of four SIMD
groups computes four partial sums, preserving the original 16-way reduction.
For a message gate the middle stripe spans two 2304-element inputs. The last
stripe reads the remaining values from the second input.

In the repeated core, each message gate needs a raw depth mix and a
normalized copy. One threadgroup computes both, keeping the intermediate
values in shared memory. Local query, key and value projections reuse the
same pair. The gate’s down projection reads the two normalized inputs
directly from their separate buffers.

During repeated core passes, the message gate computes its forget and gain
projections in the same dispatch. Both use the same 64 inputs. Each SIMD
group handles two rows and applies both gates directly to the residual and
message vectors. This saves two dispatches per gate, or 192 per token.

The single-token decoder duplicates each four-byte expert and vocabulary
codebook entry in GPU memory. A four-byte read starting at offsets 0 through
3 then gives the requested cyclic shift. Each expanded table occupies 8 KiB.
The graph uploads these once. Embedding and batched projections still read
the original codebooks, and the checkpoint stays unchanged.

The FP16 cache stores each head's keys and values together in a ring. On
upload, Swift transposes the relative position matrix so adjacent GPU lanes
read the same history position. Each KV head serves three query heads.
Eight threadgroups per KV head partition the history by age. Each SIMD group
loads a key and value once and updates three independent softmax accumulators.
The kernel rounds the rescaled history before adding the new weighted value
with a fused multiply-add. This preserves the previous rounding order once
a partition contains multiple entries. Three SIMD groups reduce the local
partitions, one per query head. A second dispatch merges the eight blocks.
Only the first partition counts the attention sink. The wrap test checks
all 24 query heads and verifies that the expired slot contributes nothing.
The replay test feeds 65 tokens through two fresh
graphs to exercise empty partitions and a second entry in the first partition.
For longer checks, cross position 1024 to exercise the local history ring.

For matched decode runs, alternate the engine order across at least three
pairs. Feed identical forced token streams, including a varied prompt, with
8192 context, FP16 KV and speculation off. Record first-step latency, warm
throughput, peak process footprint and whether each engine repeats its own
outputs. Compare all 200,058 logits per position before sampling. Report
top-choice disagreements and median and worst logit RMSE. The speed goal is
to beat Fermion Research's Neutrino-2 on the same M1 Max, aiming for 20%
above the paired control. Recalculate that target for each stream.
