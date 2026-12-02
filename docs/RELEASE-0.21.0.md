# Mei 0.21.0

Mei automatically selects faster text inference paths for the recognized Qwen3.6 and Ornith checkpoints on an Apple M1 Max with 32 GiB of unified memory. The Q4 preset uses 1,024-token prefill chunks and specialized routed expert projections. The Qwen3.6 3-bit preset applies to single-request, cache-off serving with a context cap of at most 8,192 tokens. Explicit kernel settings take precedence.

Groot now uses 1,024-token prefill chunks when the working-set budget permits and 256 on constrained devices. In a 2K-prompt, 512-output-token comparison, the larger chunk took 12.07 seconds versus 12.57 seconds. Both settings passed 13 of 15 workflow checks.

In the Qwen3.6 4-bit qualification on the same Mac, Mei completed the 17-prompt-token, 384-output-token request in 4.66 seconds. With 2,049 prompt tokens and 512 output tokens it took 9.44 seconds. The automatic preset retained every passing workflow from Mei 0.20.0. These measurements cover the tested checkpoints, hardware, and request sizes.

The release bundle includes notices from its resolved dependencies and the dependency lockfile.
