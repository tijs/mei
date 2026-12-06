# Mei 0.27.0 — faster compact Inkling and exact prefix reuse

On the tested 32 GiB M1 Max, `inkling-2-mini-2bit` now uses a fused attention mask for contexts up to 4,096 tokens. On three near-window retrieval requests the first streamed token arrived in 54.7–54.9 seconds instead of 57.6–57.7. Decode rose from 16.7–16.8 to 19.9–20.0 tokens/s. First streamed token includes reasoning; all three runs also returned the correct **visible** code, including after an early edit, and matched the control's greedy traces. Sampled process peak was 10.28 GiB versus 10.33 GiB in this comparison. Setting `VMLX_INKLING_FUSED_MASK=0` before launch restores the previous kernel.

## Repeated prompts

On the same hardware, use `--cache-mode memory` to retain one 1,024-token aligned prefix snapshot. Compact requires the 16-token prefill step, a context no larger than 4,096 and a positive prefix budget no larger than 512 MiB. The snapshot is discarded rather than retained if it doesn't fit. Cold prompts and changes inside the prefix get no credit. This is not a cache for files inserted after a changed conversation prefix.

For compact, the first streamed token on a repeated 2K retrieval prompt arrived in 16.4 seconds instead of 31.3; an early edit again took about 31 seconds. Retention cost about 0.18 GiB of process peak. For vocabulary Q4, the memory lane also admits prompts above 4K and up to 8K at steps 128 or 256; longer prompts keep existing behavior. Reuse helps time to first token, not necessarily total response time. Neither model requires enabling cache for normal use.

The original mixed-precision profile is unchanged. No new weights are required. No file KV, speculative decoder, FF1024 checkpoint or change to the default SSD page budget is enabled. These are native MLX model profiles, not GGUF support.

## Memory limits

The physical test machine had 32 GiB, **not 16 GB**. The previously released compact estimate reserves 4 GiB for macOS/apps and 1 GiB for uncertainty. It does not qualify retaining additional snapshots, a larger context, or new kernel defaults on an actual 16 GB Mac. Those defaults remain unchanged there.
