"""Canonical layout and atomic installation for both Majorana import paths."""

import ctypes
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

REVISION = "04bde688d5eefb9ae5cb61a2a470c7c6336b436c"
FILES = {
    "chat_template.jinja": (
        6868,
        "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
    ),
    "config.json": (
        2722,
        "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
    ),
    "model.safetensors": (
        5696947332,
        "4fccbd6ab9dea54b158edd10875f5a1d0532f50bfe0b1929f274ae9e4e23ad06",
    ),
    "tokenizer.json": (
        26178678,
        "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    ),
    "tokenizer_config.json": (
        13235,
        "bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636",
    ),
}


def header(tensors):
    layout = {
        "__metadata__": {
            "format": "mlx",
            "mei_layout": "majorana-1-v1",
            "revision": REVISION,
        }
    }
    # V1 puts 4-byte aligned ranges first, then the remaining halfwords.
    order = sorted(tensors, key=lambda k: (-tensors[k][2] % 4, k))
    pos = 0
    for name in order:
        dtype, shape, size, *_ = tensors[name]
        layout[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [pos, pos + size],
        }
        pos += size
    header = json.dumps(layout, separators=(",", ":")).encode()
    header += b" " * (-(len(header) + 8) % 4096)
    return struct.pack("<Q", len(header)) + header, layout


def verify(stage):
    for name, (size, digest) in FILES.items():
        path = stage / name
        with path.open("rb") as f:
            if (
                os.fstat(f.fileno()).st_size != size
                or hashlib.file_digest(f, "sha256").hexdigest() != digest
            ):
                raise ValueError(f"Native bundle mismatch for {name}")


def publish(stage, destination):
    # A racy exists()/rename() pair could replace an empty destination directory.
    rename = ctypes.CDLL(None, use_errno=True).renamex_np
    rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(os.fsencode(stage), os.fsencode(destination), 4):  # RENAME_EXCL
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), destination)


@contextmanager
def staging(destination):
    if sys.platform != "darwin":
        raise RuntimeError("Requires macOS for exclusive directory publication")
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    required = sum(size for size, _ in FILES.values())
    if shutil.disk_usage(destination.parent).free < required + (1 << 30):
        raise OSError("Insufficient space on destination volume")
    with tempfile.TemporaryDirectory(
        prefix=".mei-import-", dir=destination.parent
    ) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir(mode=0o700)
        yield stage
        verify(stage)
        publish(stage, destination)


def terminate(signum, _frame):
    raise SystemExit(128 + signum)
