# Mei 0.29.0

Mei adds a text-only Qwen4-35B-A3B JANG_4M preset for Macs with at least 32 GiB of unified memory.

```sh
mei pull qwen4-35b-a3b-jang4m-text
mei --model qwen4-35b-a3b-jang4m-text
```

The client model ID is `qwen4-35b-a3b-jang4m-text`. The pull selects the published [Osaurus JANG_4M checkpoint](https://huggingface.co/OsaurusAI/Qwen4-35B-A3B-JANG_4M/tree/47b7d57d6f04aa05bb1113034962e064a2caa16c) and downloads about 33.3 GiB. The 11.9 GiB n-gram table stays on disk and is read as needed. The preset uses 64-token prefill chunks, a 4,096-token window for formatted input plus reply, and leaves prefix retention off. It accepts text and native tools.

On a 32 GiB M1 Max with the model on an external SSD, a 3,895-token retrieval prompt took 31.2 seconds and returned both requested facts. Decode was about 4 tokens per second on the short retrieval and tool examples. The native tool call and tool-result continuation succeeded, and measured process footprint peaked at about 20.9 GiB during the guarded application probes. An additional resident-KV run retrieved both facts from 7,990 and 16,180 input tokens in 49 and 87 seconds, respectively. Mei refused the 32K probe before generation under its normal memory admission policy. The full vision bundle and an attempt with disk prefix retention exceeded the practical memory envelope on that host. The preset covers text generation with resident KV. It makes no claim about Qwen4 live KV spill, vision, speculation, or the model's advertised maximum context.

The loader now keeps both ends of a bulk read aligned for uncached I/O when placing tensors in owned storage. This prevents an unaligned tensor offset from turning a large uncached read into filesystem cache pressure. Mei also recognizes `reasoning_effort: "off"` as disabling reasoning, so the Qwen4 template receives compatible flags.
