# Mei 1.2.3

Gemma 4 can generate with the existing `--kv-bits 8` setting. Previously
it could crash on the first token after prefill. Both Gemma attention paths
now read quantized cache state safely, including when a prompt crosses
the sliding window.

For models that store native affine INT8 KV, Mei can reuse more eligible
answer and tool-call boundaries from SSD. Gemma's rotating cache uses its
existing disk format. Thanks to [jjang-ai](https://github.com/jjang-ai)
for the [upstream cache work](https://github.com/osaurus-ai/vmlx-swift/pull/888).

On a 32 GiB M1 Max, Gemma E4B restored 39 and 1,359 cached tokens on
two follow-up requests. Both replies matched two cold runs. The live
acceptance suite and all 13 server probes passed, including streaming,
tool calls, and the 8,192-token context boundary.

See the [dependency provenance](https://github.com/tijs/mei/blob/v1.2.3/docs/VMLX-FORK.md).
