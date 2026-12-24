# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mlx==0.33.0", "mlx-vlm==0.8.6", "transformers==5.27.1"]
# ///
"""Regenerate the optional Swift parity fixture from a verified local Glimmer bundle.

Run with exclusive access to the GPU on a 32 GiB or larger Mac.
The output contains sampled final-prompt activations, never model weights.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import mlx.core as mx
from mlx import nn
from mlx_vlm.models.muse_glimmer.config import ModelConfig
from mlx_vlm.models.muse_glimmer.language import LanguageModel
from transformers import PreTrainedTokenizerFast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.bundle
    raw = (root / "config.json").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "5755999b4db4e9ba6fad11b7f285fad008037b8f2e75d8323e50510a6188976c"
    ):
        parser.error("Use the PrecISIT 3.61 bpw checkpoint pinned in Mei")
    mx.set_cache_limit(256 << 20)
    quantization = json.loads(raw)["quantization"]
    config = ModelConfig.from_dict(json.loads(raw))
    model = LanguageModel(config.text_config)
    weights = {}
    for shard in sorted(root.glob("*.safetensors")):
        for key, tensor in mx.load(str(shard)).items():
            if key.startswith("language_model."):
                name = key.removeprefix("language_model.")
                if name in weights:
                    raise ValueError(f"Duplicate parameter {key}")
                weights[name] = tensor

    def layer_config(path, _):
        return (
            quantization["language_model." + path]
            if path + ".scales" in weights
            else False
        )

    nn.quantize(model, class_predicate=layer_config)
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    settings = json.loads((root / "tokenizer_config.json").read_text())
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(root / "tokenizer.json"),
        chat_template=(root / "chat_template.jinja").read_text(),
        **{
            k: settings[k]
            for k in ("bos_token", "eos_token", "pad_token")
            if k in settings
        },
    )
    tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Answer with only the result of 23 + 19."}],
        add_generation_prompt=True,
        reasoning_effort="low",
        current_date="2026-12-24",  # Match the Swift fixture across local midnights.
        return_dict=False,
    )
    taps = [1, 13, 25, 37, 49]
    cache = model.make_cache()
    model(mx.array([tokens[:-1]]), cache=cache, logits_to_keep=1)
    mx.eval([layer.state for layer in cache])
    result = model(
        mx.array([tokens[-1:]]), cache=cache, logits_to_keep=1, capture_layer_ids=taps
    )
    # Sample the full channel range instead of comparing adjacent coordinates.
    values = [tap[0, -1, ::52].tolist() for tap in result.hidden_states]
    assert len(values) == len(taps) and all(len(row) == 128 for row in values)
    args.output.write_text(json.dumps(values, indent=2) + "\n")


if __name__ == "__main__":
    main()
