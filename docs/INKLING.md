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

The short name `inkling-2-mini` also selects vocabulary Q4. You can load an
existing compatible local bundle with `mei --model-dir /path/to/bundle`.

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

Across two fresh processes, peak physical footprint was 20.19–20.21 GiB for Q4. Median decode across ten measurements per prompt was 24.52 tokens/s for short input and 20.44 tokens/s for 2,048 input tokens.

The 0.17.0 Q4 control scored **20/25** on the task suite, passing 7/10 model-only cases, 10/12 household cases and all three Python automation cases. It also passed two separate coding exercises with executable tests.

The 26,624-token window allows room for both the prompt and response. A greedy raw completion retrieved an early value from a 26,368-token prompt in 134 seconds of uncached prefill. The same process accepted 26,623 input tokens and returned one output token at the exact cap. Peak footprint across both requests and cancellation recovery was 23.21 GiB. In earlier tests with the 128-token prefill step, near-full retrieval took 173 seconds at the default cap. At 28,672 tokens it took 189 seconds, exceeding the three-minute target. The 32,768-token boundary also worked, with near-full recall taking 222 seconds. A 65,536-token test stopped at the experiment’s 24 GiB process budget. A 200,000-token window remains unverified on this Mac.

### Selective reads during SSD-backed decode

Starting with Mei 0.24.0, selective reads are automatic for the verified vocabulary-Q4 bundle on a 32 GiB M1 Max with automatic context and active spill on the startup volume. During SSD-backed decode, Inkling ranks cold KV pages using the current attention query and can read up to 24 selected cold pages alongside the first and recent pages. Prompt prefill uses the full history.

Check `activeKVSpill.decodeMode` and `activeKVSpill.coldPageBudget` in `/v1/mei/status`. To use full-history decode on an eligible setup, start Mei with `VMLX_INKLING_SPILL_COLD_PAGES=0 mei --model inkling-2-mini-mei-q4`. See the [release notes](RELEASE-0.24.0.md) for the qualification results.
