# Mei 1.1.0

Mei now offers [Majorana 1](https://huggingface.co/SyzygyResearch/Majorana-1) alongside Gemma on Macs with 16 GB of unified memory. Gemma remains the starting point for everyday chat. Try Majorana for reasoning or code questions when you can give it more time and memory.

```sh
mei pull majorana-1
mei setup --model majorana-1
mei
```

Majorana is a compressed derivative of Inkling 2 Mini. Mei verifies the [5.71 GB GGUF](https://huggingface.co/SyzygyResearch/Majorana-1-GGUF/tree/7da69d7a02d071572d62d180af196205fa15861b) and starts a bundled [Mach Metal server](https://github.com/SyzygyResearch/llama.cpp-mach/tree/1973ce52845b01bedf0d21e7c077dba7580daeba) in the same process. Your existing model and settings stay in place until you choose a new default.

Use `majorana-1` for text chat and streaming on `http://127.0.0.1:8024/v1`. Its window holds up to 8,192 tokens including the reply. The helper accepts local connections only. For tool calls, structured output or Mei’s MLX cache features, see the [model guide](https://github.com/tijs/mei/blob/v1.1.0/docs/MODELS.md).

## Compatibility

This release updates 13 Swift packages, including SwiftNIO 2.106.0, Swift Crypto 5.2.0 and SwiftNIO SSL 2.38.1. Mei keeps its [vMLX revision](https://github.com/tijs/vmlx-swift/tree/fdbdf1667469c4974ca7e5d129591eb57e87ddea) for Inkling tools and disk-backed context. Live Gemma checks covered chat, streaming, tool calls, context limits, automatic answer reservation and disk cache reuse.

For manual installations, keep the extracted `bin` directory together. The Majorana helper is included in the download. Model weights are separate.

## What we verified

On a 32 GiB M1 Max running macOS 27.2.1, the release build loaded the saved profile and returned correct plain and streamed replies. A 6,536-token prompt asking for a code near the beginning returned the correct code in 166 seconds. A 9,116-token request was rejected with HTTP 400. All three successful replies ended with `stop`. The runtime warns that it added the model’s end-of-sequence token to the set of stopping tokens.

Peak sampled resident memory was 6.50 GiB, including mapped pages. This is an expected fit on 16 GB, subject to available memory. We have not tested a physical 16 GB Mac or macOS 15.
