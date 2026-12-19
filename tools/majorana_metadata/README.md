These metadata files come from [SyzygyResearch/Majorana-1](https://huggingface.co/SyzygyResearch/Majorana-1/tree/04bde688d5eefb9ae5cb61a2a470c7c6336b436c), under the [Apache 2.0 license](LICENSE.txt).

The model config is unchanged. The two tokenizer templates omit the vocabulary, merge table and added tokens. The offline converter fills these fields from the verified local download and checks the resulting files against the original hashes.

Mei's `upstream.json` records the upstream weight lengths and SHA-256 digests
and the normalized tensor names, types, shapes and layer indices for
`majorana-1-v1`. The output header is pinned by a regression test and the
whole bundle by `majorana_bundle.py`. See [offline conversion](MIGRATION.md).
