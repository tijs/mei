# Mei 1.2.0

Majorana 1 now runs in the same Swift/MLX process as Mei’s other models.
Keep your existing download and saved setup. Start Mei as usual with `mei`
or choose the model with `mei --model majorana-1`. The archive, installer and
Homebrew formula no longer include the separate Mach server.

Mei verifies the original 5.71 GB GGUF and reads its tokenizer and chat
template. Metal kernels read the packed weights directly. The 24 physical
layers share weights across 48 visits, each with its own attention and
convolution history. The context limit remains 8,192 tokens including the reply.

## What changes for clients

Use `/v1/chat/completions` on loopback. Responses now use Mei’s shared error,
streaming and usage formats. Reasoning appears in `reasoning_content` separately
from the answer. Allow enough tokens for both. The old server’s private
endpoints and launch options are unavailable. A failed integrity check stops
startup. There is no automatic engine fallback.

Mei keeps one 512-token prefix in memory. An exact match on the next longer
request can reuse it. Editing the first 512 tokens invalidates the snapshot.
This replaces the previous helper’s 512- or 2,048-token reuse policy.

## Measurements and limitations

The comparison used a 32 GiB M1 Max and the same pinned Majorana 1 checkpoint
in both engines. The 16 GB tier is a memory estimate. We have not run this
release on a physical 16 GB Mac.

On three short greedy prompts, the native engine decoded 10.4 tokens per
second. The previous engine decoded 11.4–11.5. Both returned the same visible
answers to the arithmetic, geography and Python questions. The Python reasoning
differed. Sampling and longer replies can differ too.

In five lookup requests, both repeated prefixes reused 512 tokens and took
about 18 seconds each. The three cold lookups took 33–34 seconds. These
measurements describe this fixture, including generation time.

For the previous runtime, use the [Mei 1.1.15 release](https://github.com/tijs/mei/releases/tag/v1.1.15)
with the same GGUF. Keep each release’s executable and Metal library together.
