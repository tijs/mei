"""Copy source experts per projection, preserving the original packed bytes."""
import json
import struct
import sys
from pathlib import Path

source, dest = map(Path, sys.argv[1:3])
count = int(sys.argv[3]) if len(sys.argv) > 3 else 16
assert count in (16, 128)
index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
for layer in (6, 20):
    header = {}
    payload = bytearray()
    for projection in ("gate", "down"):
        prefix = f"language_model.model.layers.{layer}.mlp.switch_mlp.{projection}_proj."
        for key, shard in sorted(index.items()):
            if not key.startswith(prefix):
                continue
            with (source / shard).open("rb") as stream:
                size, = struct.unpack("<Q", stream.read(8))
                meta = json.loads(stream.read(size))[key]
                start, end = meta["data_offsets"]
                experts = meta["shape"][0]
                assert experts == 128 and (end - start) % experts == 0
                stream.seek(8 + size + start)
                length = (end - start) // experts * count
                data = stream.read(length)
                assert len(data) == length
                offsets = [len(payload), len(payload) + length]
                header[projection + "." + key.removeprefix(prefix)] = {
                    "dtype": meta["dtype"], "shape": [count, *meta["shape"][1:]],
                    "data_offsets": offsets,
                }
                payload.extend(data)
    packed = json.dumps(header).encode()
    packed += b" " * (-len(packed) % 8)
    with (dest / f"layer-{layer}.safetensors").open("xb") as stream:
        stream.write(struct.pack("<Q", len(packed)))
        stream.write(packed)
        stream.write(payload)
