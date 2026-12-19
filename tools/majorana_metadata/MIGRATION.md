# Testing offline migration on macOS

This research tool converts a verified Majorana 1 download into the native bundle used by the experimental Swift loader. Run it from the repository root with Python 3.11 or later. It uses only the standard library. The source must be the exact GGUF checkpoint accepted by Mei. The destination directory must be new, with a writable parent on a local volume and at least 6.4 GiB available.

```sh
python3 -B tools/migrate_majorana.py \
  "$HOME/.cache/mei/models/majorana-1/Majorana-1.gguf" \
  "$HOME/.cache/mei/models/majorana-1-native"
```

The importer verifies the input SHA-256, copies the compressed payloads without dequantizing and reconstructs the tokenizer files. It checks the entire output against five pinned hashes before renaming the staged bundle into place. Publication fails if the destination already exists. The original bundle and saved setup remain unchanged. Keep both until inference qualification is complete.

Use the experimental build with `--model-dir` pointing to the new directory and `--served-model-id majorana-1` for comparison. To return to the original download, start with `--model majorana-1`. Released versions may lack the native loader.

An interrupted import can be retried with a fresh destination. An uncatchable termination or power loss can leave a private `.mei-import-*` directory in the destination parent. Do not treat staging directories as installed models.

## Building from the original safetensors

For a fresh build without GGUF, use the [pinned upstream snapshot](https://huggingface.co/SyzygyResearch/Majorana-1/tree/04bde688d5eefb9ae5cb61a2a470c7c6336b436c).
Use a local directory containing regular files, preserving the upstream paths.
The required inputs are the 30 weight files listed in `upstream.json` plus
`config.json`, `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja`.
A cache of symlinks or Git LFS pointers will fail validation.

From the repository root on macOS, with Python 3.11 or later, substitute your local paths.

```sh
python3 -B tools/pack_majorana.py /path/to/snapshot /path/to/new-bundle
```

Allow 6.4 GiB of free space on the output volume in addition to the snapshot.
The packer verifies the input hashes before reading tensor metadata. It reorders
compressed expert blocks and reconstructs the lookup tables, gains and small
control tensors without expanding the full model. Both import paths enforce
the same five output hashes and installation checks. Neither changes Mei's
default download. Use separate new directories to compare both paths.
