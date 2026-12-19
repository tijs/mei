"""Offline, one-time import of a verified Majorana 1 GGUF on macOS.

Run with Python 3.11+ and a new destination on a local volume. Never changes
the existing download. The output must match the pinned native bundle exactly.
"""

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import signal
import stat
import struct
from pathlib import Path

from gguf_meta import _read_meta
from majorana_bundle import header, staging, terminate

ASSETS = Path(__file__).with_name("majorana_metadata")
HEADER_BYTES = 12_050_080
HEADER_SHA = "ae6b6094a0f908182d514d8a880b055cdccad57452a52285eccfd8286f7dc07c"
SOURCE_SHA = "8dd84ba41d4c79b6f022b61d35b27aed83d567324eeb1d096718cc6a3fac878e"
TYPES = {
    0: ("F32", 4),
    1: ("F16", 2),
    24: ("U8", 1),
    25: ("U16", 2),
    26: ("U32", 4),
    30: ("BF16", 2),
}


def read_layout(header):
    # Bound and authenticate the header before following any counts or offsets.
    if hashlib.sha256(header).hexdigest() != HEADER_SHA:
        raise ValueError("Unexpected Majorana header")
    stream, _, count, fields, string, value = _read_meta(io.BytesIO(header))
    metadata = {}
    for _ in range(fields):
        key = string()
        item = value()
        if key in (
            "tokenizer.ggml.tokens",
            "tokenizer.ggml.merges",
            "tokenizer.chat_template",
        ):
            metadata[key] = item
    tensors = {}
    for _ in range(count):
        name = string()
        (rank,) = struct.unpack("<I", stream.read(4))
        shape = struct.unpack(f"<{rank}Q", stream.read(rank * 8))[::-1]
        kind, offset = struct.unpack("<IQ", stream.read(12))
        dtype, width = TYPES[kind]
        tensors[name] = (dtype, shape, width * math.prod(shape), HEADER_BYTES + offset)
    return metadata, tensors


def sidecars(stage, meta):
    shutil.copyfile(ASSETS / "config.json", stage / "config.json")
    (stage / "chat_template.jinja").write_bytes(
        meta["tokenizer.chat_template"].encode()
    )
    tokens = meta["tokenizer.ggml.tokens"]
    tok = json.loads((ASSETS / "tokenizer.template.json").read_bytes())
    cfg = json.loads((ASSETS / "tokenizer_config.template.json").read_bytes())
    for i, content in enumerate(tokens[199998:], 199998):
        token = {
            "content": content,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        tok["added_tokens"].append({"id": i, **token})
        cfg["added_tokens_decoder"][str(i)] = token
    tok["model"]["vocab"] = {s: i for i, s in enumerate(tokens[:199998])}
    tok["model"]["merges"] = [s.split(" ", 1) for s in meta["tokenizer.ggml.merges"]]
    for name, obj, suffix in [("tokenizer", tok, ""), ("tokenizer_config", cfg, "\n")]:
        (stage / f"{name}.json").write_text(
            json.dumps(obj, ensure_ascii=False, indent=2) + suffix, encoding="utf-8"
        )


def weights(stage, source, tensors):
    data, layout = header(tensors)
    with (stage / "model.safetensors").open("xb") as out:
        out.write(data)
        for name in (key for key in layout if key != "__metadata__"):
            _, _, remaining, offset = tensors[name]
            source.seek(offset)
            while remaining:
                chunk = source.read(min(remaining, 4 << 20))
                if not chunk:
                    raise ValueError("Source truncated during import")
                out.write(chunk)
                remaining -= len(chunk)
        out.flush()
        os.fsync(out.fileno())


def migrate(path, destination):
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("Expected a regular file")
    with staging(destination) as stage, path.open("rb") as source:
        if os.fstat(source.fileno()).st_size != 5_708_831_072:
            raise ValueError("Wrong source length")
        if hashlib.file_digest(source, "sha256").hexdigest() != SOURCE_SHA:
            raise ValueError("Wrong source checksum")
        source.seek(0)
        metadata, tensors = read_layout(source.read(HEADER_BYTES))
        sidecars(stage, metadata)
        del metadata
        weights(stage, source, tensors)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        migrate(args.source, args.destination)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Import failed: {exc}\n")
    print(f"Verified Majorana bundle at {args.destination}")
