# Mei 1.3.0

Mei setup adds Muse Glimmer 1.5 IQ3 for text coding and tool use on Apple
silicon Macs with at least 32 GiB of unified memory. Install
[llama.cpp for macOS arm64](https://github.com/ggml-org/llama.cpp/releases/tag/b13660)
and put its `llama-server` on your PATH. Mei tested build b13660.

```sh
mei pull muse-glimmer-1.5-iq3
mei setup --model muse-glimmer-1.5-iq3
mei
```

Mei verifies the Magnitude IQ3_XXS checkpoint and Meta INT4 DFlash2 drafter.
Choose **Coding and tools** for a 16,384-token window including a 4,096-token
reply allowance. The profile defaults to low reasoning and enables DFlash2
with up to eight draft tokens. Requests can select another reasoning effort.
The loopback server supports streaming and tool calls through the
Chat Completions API.

On the 32 GiB M1 Max, decode rose from 12.9 to 17.3 tokens per second on a
168-token coding prompt and from 12.7 to 17.3 on a 3,861-token prompt.
Total response time was 22.5 to 13.0 seconds and 50.9 to 47.7 seconds,
respectively. Both modes returned the same visible code for each prompt.
DFlash2 passed all four Pi Coding v2 tasks in one run at low effort, with
no observed swap growth. The coding results cover the four local fixtures
under the tested context and output budgets.

See [model setup and backend details](MODELS.md#muse-glimmer-15-iq3).
