# Mei 1.1.1

Gemma 4 E4B starts with less memory. Its download includes image and audio weights that Mei used to load and then discard. Mei now skips them when it recognizes the original bundle layout. Update Mei and start it as usual. Your model download and settings stay in place.

Mei checks the file layout before taking this shortcut. If the header differs, the regular loader handles the file. The text weights, quantization, context window and generation settings stay the same.

## Startup measurements

On a 32 GiB M1 Max running macOS 27.2.1, the server was ready **4.6 seconds sooner on average**. Peak MLX allocation during loading fell by **589 MiB**. After startup, active MLX memory was the same at 4.02 GiB. You still need the same disk space for the model.

| Gemma 4 E4B, 4-bit | Mei 1.1.0 | Mei 1.1.1 |
| --- | ---: | ---: |
| Seconds until ready, two launches | 34.70 and 33.69 | 29.08 and 30.07 |
| Peak MLX allocation at startup | 4.80 GiB | 4.22 GiB |
| Seconds for eight fresh requests | 83.38 and 84.39 | 83.55 and 83.88 |

We ran the two builds in opposite orders on an external USB drive, using the [same Gemma revision](https://huggingface.co/mlx-community/gemma-4-e4b-it-4bit/tree/475b9088d29754a3379866cf5aeb6b41acd313c2). Each launch started from a separate APFS clone with zero model file pages resident. We polled the model list every half second, then sent a warm-up, eight prompts totaling 49,488 input tokens and one repeat. The context limit was 8,192 tokens, temperature was zero and prompt reuse was off. All 20 responses matched the corresponding 1.1.0 choices and token counts.

Startup times depend on storage and file caching. We saw no consistent change in response speed. These measurements cover the 32 GiB test Mac only.
