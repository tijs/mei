# Run Inkling 2 Mini with Mei

## Mei vocabulary Q4

Vocabulary Q4 is the standard Inkling option. Install the latest Mei release
and the Hugging Face `hf` CLI using the [install guide](INSTALL.md).

```sh
mei pull inkling-2-mini-mei-q4
mei setup --model inkling-2-mini-mei-q4
mei
```

Setup sizes the context for your Mac. Input, conversation history, tool
results and generated output share that budget.

Point your OpenAI-compatible client at `http://127.0.0.1:8024/v1`, or try:

```bash
curl http://127.0.0.1:8024/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini-mei-q4","messages":[{"role":"user","content":"Write a Python function that groups strings by their first letter."}]}'
```

The short name `inkling-2-mini` also selects vocabulary Q4. If you previously
saved the original Inkling in setup, use the commands above to download Q4
and save settings for that checkpoint. You can load an existing compatible
local bundle with `mei --model-dir /path/to/bundle`.

Use `inkling-2-mini-mei-q4` as the model ID in API requests. The four shards
contain 18.19 GB of tensor data. The embedding and output projection use
4-bit affine weights in groups of 64. The routed experts retain their original
NVFP4 and MXFP8 weights and scales. Mei keeps 1,024 tokens in the local
attention caches and full history in the global attention caches.

On the M1 Max profile with at least 32 GiB of unified memory and macOS 26.2
or later, Mei automatically uses the tuned Metal kernels for the pinned
vocabulary-Q4 checkpoint. For eligible resident raw completions, it
chooses 512-token prefill chunks. On the 32 GiB test Mac, a raw request with
2,048 input tokens and 128 output tokens took 7.38 seconds, down from 12.18
seconds. Greedy continuations matched. Chat sessions keep the 128-token
prefill geometry and use the reference decode router with the compatible
Metal fusions. Loaded chat fell from 13.09 to 10.57 seconds with matching
greedy replies and reasoning.

Use the status endpoint to see the configured ceiling and current headroom. To set a different limit
on a machine with more headroom, pass it explicitly, for example:

```sh
mei --model inkling-2-mini-mei-q4 --context-cap 65536
```

The maximum configurable value is the model's 1,048,576-token architectural
limit. Available memory and prefill latency determine the practical limit.
Set the client's context window to the server's configured value.

On the 32 GiB M1 Max, a vocabulary-Q4 server with prefix reuse off crossed
24 GiB of process memory when a 26,368-token request followed two 2,048-token
requests. With `--cache-limit-bytes 134217728`, Mei 0.17.0 completed the same
requests and the 26,623-input plus one-output boundary at 23.89 GiB peak.

The original publisher bundle also uses the fused attention mask on the qualified M1 Max. At its named 26,624-token context cap, 2,048-token generation improved 8.72%. Both settings scored 22/25. Both maximum-context answers matched. Use `VMLX_INKLING_FUSED_MASK=0` to run with the original mask implementation.

### Reuse a repeated prompt prefix in memory

On an M1 Max with at least 32 GiB of memory and a context cap up to 26,624,
start the vocabulary-Q4 model with the memory cache to speed up repeated chat
turns or raw completions.

```sh
mei --model inkling-2-mini-mei-q4 --cache-mode memory
```

Mei can retain the state after the first 1,024 input tokens. A subsequent
request can reuse it when its first 1,024 tokens and effective prefill step
match. Eligible prompts have 1,025 through 4,096 tokens and use a prefill step
of 128 or 256. The common prefix includes any chat template, system message,
and tool definitions. Edits later in the prompt can still reuse that prefix.

The server keeps one entry in RAM. A different eligible prefix replaces it,
and an ineligible prompt clears it. The measured entry used about 200 MiB.
In this mode, Mei defaults to 128 MiB of reusable allocator buffers. An explicit
`--cache-limit-bytes` takes precedence.
If the entry exceeds `--prefix-cache-limit-bytes`, Mei processes the whole
prompt. Prefix reuse is off by default. To see what a request reused, read
`usage.prompt_tokens_details.cached_tokens` in the response.

### Performance and quality on the M1 Max

On an M1 Max with at least 32 GiB and a context cap up to 26,624, the
vocabulary-Q4 profile converts the query, key, value, output and gate
projection weights of each attention layer to eight-bit affine groups at
model load. The model bundle on disk retains its original weights. To use
the original attention precision, launch with
`VMLX_INKLING_ATTENTION_BITS=0 mei --model inkling-2-mini-mei-q4`.

Greedy raw Q4 completions on the qualified M1 Max profile use indexed KV writes when the prompt contains at least 7,936 tokens and the available output budget is at least 2,048 tokens. On the 7,936-input, 2,048-output test, the full response fell from 114.18 to 108.03 seconds. Both process pairs returned identical choices. Set `VMLX_INKLING_INDEXED_KV=0` to disable this selection.

For greedy raw completions at the automatic 256-token prefill step, the same Q4 profile shares each depth state’s normalization across its learned queries. With the eight-bit projections already enabled, this increased median generation from 25.00 to 27.12 tokens/s for a 2,048-token prompt. Set `VMLX_INKLING_DEPTH_MIX=0` to use the original reduction order. Both the reduction order and the weight precision can change a generated continuation.

The earlier Q4 prefill defaults still apply when Mei cannot select the tuned
512-token prefill. On the qualified M1 Max profile, temperature-zero raw
`/v1/completions` requests use a 256-token step and chat and sampled requests
use a 128-token step. In the 256-token qualification, median prefill time for a
2,048-token prompt fell from 8.91 to 7.51 seconds over ten measurements per
setting. All measured greedy completions matched. The status endpoint reports
the raw greedy override as `greedyCompletionPrefillStepSize`.

Across two fresh processes per bundle, peak physical footprint was 20.19–20.21 GiB with Q4 and 21.48–21.95 GiB with the original weights. Median decode across ten measurements per prompt rose from 23.85 to 24.52 tokens/s for short input and from 20.21 to 20.44 tokens/s for 2,048 input tokens.

The 0.17.0 Q4 control scored **20/25** on the task suite. The original historical release scored **22/25**. Q4 passed 7/10 model-only cases, 10/12 household cases and all three Python automation cases. The additional misses relative to that release were tool-error recovery and handling an uncertain outcome after an outage. Both bundles passed the two separate coding exercises with executable tests. A fresh run of the original weights on the experimental bounded-cache backend scored 21/25.

The 26,624-token window allows room for both the prompt and response. A greedy raw completion retrieved an early value from a 26,368-token prompt in 134 seconds of uncached prefill. The same process accepted 26,623 input tokens and returned one output token at the exact cap. Peak footprint across both requests and cancellation recovery was 23.21 GiB. In earlier tests with the 128-token prefill step, near-full retrieval took 173 seconds at the default cap. At 28,672 tokens it took 189 seconds, exceeding the three-minute target. The 32,768-token boundary also worked, with near-full recall taking 222 seconds. A 65,536-token test stopped at the experiment’s 24 GiB process budget. A 200,000-token window remains unverified on this Mac.

### Selective reads during SSD-backed decode

Starting with Mei 0.24.0, selective reads are automatic for the verified vocabulary-Q4 bundle on a 32 GiB M1 Max with automatic context and active spill on the startup volume. During SSD-backed decode, Inkling ranks cold KV pages using the current attention query and can read up to 24 selected cold pages alongside the first and recent pages. Prompt prefill uses the full history.

Check `activeKVSpill.decodeMode` and `activeKVSpill.coldPageBudget` in `/v1/mei/status`. To use full-history decode on an eligible setup, start Mei with `VMLX_INKLING_SPILL_COLD_PAGES=0 mei --model inkling-2-mini-mei-q4`. See the [release notes](RELEASE-0.24.0.md) for the qualification results.

## VisualInference 2-bit

This profile uses 2-bit expert weights and supports text chat, streaming and
native tool calls. Choose Gemma if your client needs schema-constrained output.

```sh
mei pull inkling-2-mini-2bit
mei setup --model inkling-2-mini-2bit
mei
```

The [pinned VisualInference bundle](https://huggingface.co/VisualInference/Inkling-2-Mini-MLX-2bit/tree/7c24e179b60b7fbf2834ec09b6ffbe64765b754d)
downloads 9,758,112,295 bytes (9.09 GiB) under the
[Apache 2.0 license](https://huggingface.co/VisualInference/Inkling-2-Mini-MLX-2bit/blob/7c24e179b60b7fbf2834ec09b6ffbe64765b754d/LICENSE).
Mei downloads the text weights and
tokenizer. Inference normally uses a 16-token prefill step and a 128 MiB MLX allocator
cache. Setup offers up to 4,096 tokens for input and reply combined.

On an M1 Max with at least 32 GiB and macOS 26.2 or later, Mei can use
64-token chunks for temperature-zero chats, including tool calls. The automatic
path covers 1,024–2,048 prompt tokens and a reply budget of 1–768 tokens.
It requires the recognized compact profile, a single active generation slot,
no prefix reuse, no KV quantization and at least 3 GiB of available headroom
after host reserves. When memory is tight, Mei keeps the smaller step.
A different chunk size can change rounding and generated text, even at
temperature zero. Use `--prefill-step-size 16` to keep the smaller step.

**Lower-memory option for 32 GB and larger Macs.** The faster path peaked at
11.52 GiB in a long-chat test. With the smaller step, Mei peaked at 10.37 GiB
of process memory on a 32 GiB M1 Max with macOS 27.2.1 using the 4,096-token
profile. Setup checks the Mac’s Metal working set and current headroom before
offering this profile. Choose Gemma on a 16 GB Mac.

In the tested 4,096-token window, short requests began streaming in
0.69–0.80 seconds and a 128-token completion ran at about 25 tokens per
second after prefill. The 3,750-token retrieval prompt took 58 seconds to
start streaming. The smaller weights can affect answer quality.

### Compact kernels and opt-in memory reuse

On an M1 Max with at least 32 GiB, the recognized compact checkpoint uses the fused mask up to 4,096 tokens. The default cache remains off. Use `--cache-mode memory` for exact reuse of a shared 1,024-token prefix on the 16-token prefill path. The Q4 memory tier also recognizes prefixes on prompts through 8,192 tokens. See the [release measurements and limits](RELEASE-0.27.0.md); these are not physical 16 GB qualifications.
