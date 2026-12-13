# Mei 1.0.0

Mei now has four text models. Run `mei setup` to see which fit your Mac and save your choice. Start the server with `mei`.

- **Gemma 4 E4B** is the starting point for 16 GB Macs.
- **Groot** is a good fit for local assistants and tool workflows.
- **Inkling 2 Mini** uses Mei’s vocabulary Q4 bundle for writing and tools.
- **Qwen4** uses the JANGHT3.0 bundle for reasoning and coding.

Setup offers the last three on Macs with 32 GB or more when enough memory is free. Mei selects the model’s runtime settings automatically.

## Upgrading from 0.x

If you used Ornith, Qwen3.6, 2-bit Inkling or another retired bundle, run `mei setup` again and update the model ID in your client. Mei leaves existing downloads on disk. The short `inkling-2-mini` name still selects vocabulary Q4. A local `--model-dir` must match a supported bundle. Image input and the experimental Flint and SenseNova options have been removed.

## Compare the four models

[See the household and Python scores and play the GiraffeBench videos](https://mei.computer/#benchmarks). We measured the four models on Mei 0.32.0 with a 32 GiB M1 Max. Each task ran once. Groot passed all 15 household and Python tasks, but its animation failed before drawing the giraffe. Inkling and Qwen4 passed the automated animation check. The videos show what each model actually produced.
