# Mei 0.28.0 — native Qwen4 and an updated MLX backend

Mei can now load `qwen4_moe` checkpoints. On a 32 GiB M1 Max we ran `OsaurusAI/Qwen4-35B-A3B-JANGHT2.3` (revision `26b3713969517837c488bb97258882c2bf409dc3`) with its n-gram table on SSD. The model answered a short arithmetic question and retrieved the final item in a 2,245-token prompt. This is not a qualification of the model's full advertised context window or its optional speculative decoders.

## What changed

- The backend uses MLX 0.33.0 and regenerated Metal kernels. Mei retains its bounded allocator pool, M1 Max decode routing, and per-lane paged attention state. Oversized returns do not displace the useful pool.
- Prefix-cache fixes preserve legacy reads. Active KV spill continues to return the same answer as resident KV; completion and cancellation both release the reservation and files. Live Qwen3.5 vision requests correctly distinguished red and blue images.
- Streaming stop matching, tokenizer handling, Jinja templates, and XML tool argument ordering incorporate upstream fixes. Bounded KV growth, short QSA key-only projection, single-token router dispatch, the contiguous disk reader, and the fast GPU sampler are **opt-in**. No GDN fusion was enabled: a local half-precision comparison was not exact.

## Performance and limits

In an alternating 0.27.0/control comparison on Groot text with warm-up and ten retained measurements per arm, median short decode was **60.60 vs 60.47 tokens/s** and loaded decode was **58.54 vs 58.78 tokens/s** (new vs old). Median loaded wall time was 5.72 vs 5.69 seconds; greedy outputs and token counts matched. These are compatibility results, not a general speedup claim. The 35B Qwen3.6 vision control exceeded the host memory guard; the successful vision check used Qwen3.5-0.8B instead.

Mei remains a one-model-per-process server. This release does not install model weights, switch the shared service, or enable unrelated upstream batching and speculative-decoding experiments.

## Release verification

A clean SwiftPM checkout resolved the published vMLX revision `d0b6e02b264135dbb8527c08797ac8bf1413f33e` and its MLX/ mlx-c gitlinks. Offline and live tests passed (four external fixtures skipped), as did all 13 native probes, including exact-cap acceptance, over-cap rejection, and repeated-prefix reuse. The full Qwen4 checkpoint passed at short and sparse contexts with the candidate switches both off and on. Compact Inkling returned the same code and completion count as 0.27.0.

On the clean binary, interleaved Groot decode medians with default vs explicit routed-compile opt-out were 60.49 vs 60.52 tokens/s (short) and 58.44 vs 58.5 (loaded); ten warm samples per arm and context. Greedy responses and tool arguments also matched with the micro-fusion compile switch enabled and explicitly disabled.

Release executable SHA-256: `be125944da376417e22a33e73af25063d572dbc231992ed1085398f3503c27e0`. Metal library SHA-256: `4f8372e63fa14c916327403ada658ced6a0e85e889fe26bd81b0da10c887c094`.
