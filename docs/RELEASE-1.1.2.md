# Mei 1.1.2

If you use the Qwen4 preset with an explicit disk cache, Mei can spend less time preparing for your next turn. Keep your existing launch command. The automatic cache already works this way, so there is no reason to enable disk caching to get this improvement.

Qwen4 needs both attention data and recurrent state to resume a conversation. Mei previously processed the prompt again after generation to reconstruct intermediate states. With standard settings it now saves the state captured at each checkpoint. A partial match can require more work if it falls between checkpoints. Custom cache tuning and other models keep their existing behavior. See [runtime policies](RUNTIME-POLICIES.md) for the scope.

## What we measured

We ran each policy twice, first on the signed 1.1.1 binary and then in reverse order on 1.1.2. Both versions ran on the same M1 Max with 32 GiB of memory, macOS 27.2.1 and an external USB drive. We used the [pinned Qwen4 text model](https://huggingface.co/OsaurusAI/Qwen4-35B-A3B-JANGHT3.0/tree/1a8f8703c3521f279381a54e679d8980d7b04d27), a 32,768-token context, temperature zero and a separate empty disk cache per run. We used the existing `--ssm-rederive` override to test both policies on each binary. Only the new policy skipped recurrent state recomputation.

| Twelve requests after warm-up | Previous policy | New policy |
| --- | ---: | ---: |
| Total client time on 1.1.1 | 302.0 s | 62.5 s |
| Total client time on 1.1.2 | 299.3 s | 69.7 s |
| Peak process footprint across runs | 18.1–18.2 GiB | 12.4 GiB |
| Correct answers | 24 of 24 | 24 of 24 |

The requests included an exact retry, a conversation branch, edits near the beginning, middle and end of a record list, and two turns with default reasoning. All four runs matched the uncached answers, reasoning and token counts. They reused the same number of tokens on each request. We excluded server startup and one warm-up request from client time and sampled process footprint once a second from launch.

We also restarted 1.1.2 with a copy of the cache written under the previous policy. It reused 1,565 of 1,570 input tokens on the first request. All 12 answers matched the uncached control.

These are results for one workload and storage device. The model weights, context size and generation settings are unchanged. Cache reuse can still change generated text.
