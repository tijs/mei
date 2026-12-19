"""Pack the pinned SyzygyResearch/Majorana-1 safetensors directly for Mei.

Requires Python 3.11+ on macOS, a local snapshot with regular files and a
new destination. Uses no GGUF input, external Python packages or model code.
"""

import argparse
import hashlib
import json
import math
import mmap
import os
import shutil
import signal
import stat
import struct
from pathlib import Path

from majorana_bundle import FILES, REVISION, header, staging, terminate

MANIFEST = Path(__file__).with_name("majorana_metadata") / "upstream.json"


def layout(spec):
    tensors = {}

    def add(name, dtype, shape):
        if name in tensors:
            raise ValueError(f"Duplicate tensor {name}")
        width = {"U8": 1, "U16": 2, "BF16": 2, "F16": 2, "U32": 4, "F32": 4}[dtype]
        tensors[name] = (dtype, shape, math.prod(shape) * width)

    for name, (dtype, shape) in spec["fixed"].items():
        add(name, dtype, shape)
    for suffix, dtype, shape, layers in spec["layers"]:
        for index in layers:
            add(f"blk.{index}.{suffix}", dtype, shape)
    return tensors


def authenticate(root, weights):
    for name, (size, digest) in weights.items():
        path = root / name
        if not stat.S_ISREG(path.lstat().st_mode) or path.stat().st_size != size:
            raise ValueError(f"Wrong source type or length for {name}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Wrong source checksum for {name}")


def safe(p):
    with p.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n >= 16 << 20:
            raise ValueError("Invalid packed Majorana tensor layout")
        h = json.loads(f.read(n))
        meta = h.pop("__metadata__", {})
        pieces = {}
        off = 0
        for k, v in sorted(h.items(), key=lambda z: z[1]["data_offsets"][0]):
            lo, hi = v["data_offsets"]
            if not (lo == off and lo <= hi):
                raise ValueError("Invalid packed Majorana tensor layout")
            off = hi
            pieces[k] = (v["dtype"], v["shape"], 8 + n + lo, hi - lo)
        if off + 8 + n != p.stat().st_size:
            raise ValueError("Invalid packed Majorana tensor layout")
        return meta, pieces


def piece(file, fields, name):
    _typ, _shape, off, n = fields[name]
    file.seek(off)
    data = file.read(n)
    if len(data) != n:
        raise ValueError("Invalid packed Majorana tensor layout")
    return data


def float32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def cv(q, lo, hi):
    # The trained per-channel gains require rounding both operations to FP32.
    return lo + float32(float32(q / 255) * (hi - lo))


def gain(h, f, src):
    def gain_field(k):
        return piece(f, h, src + k)

    out = bytearray()
    for typ in ["c", "r"]:
        lo, hi = (
            struct.unpack("<e", gain_field(typ + "_" + key))[0] for key in ["lo", "hi"]
        )
        for b in gain_field(typ + "_u8"):
            out.extend(struct.pack("<f", cv(b, lo, hi)) * (16 if typ == "c" else 1))
    return out


COEFFICIENTS = {
    1: (0x9097, 0x97AE),
    2: (0x7AE6, 0xC8B3),
    3: (0x7474, 0xAB1D),
    4: (0x6A78, 0x85CF),
}


# Expert codes are already compressed. Interleave gate/up by expert ID and
# record offsets in 16-bit words. FP4 shares the table with trellis experts.
def experts(native, index, emit):
    p = native / f"packed/experts/L{index:02}.safetensors"
    m, h = safe(p)
    if not (
        json.loads(m["rot_blocks"])
        == {"gate": [768, 384], "up": [768, 384], "down": [384, 768]}
    ):
        raise ValueError("Invalid packed Majorana tensor layout")
    with p.open("rb") as fp:
        data = memoryview(mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ))

    def field(name):
        _, _, off, n = h[name]
        return data[off : off + n]

    parts = {}
    for entry in json.loads(m["groups"]):
        proj, code = entry["proj"], entry["code"]
        tag = proj + "." + code + "."
        eids = field(tag + "e_ids")
        for pos, e in enumerate(eids):
            if (proj, e) in parts:
                raise ValueError("Invalid packed Majorana tensor layout")

            def block(key, tag=tag, eids=eids, pos=pos):
                v = field(tag + key)
                n, r = divmod(len(v), len(eids))
                if r:
                    raise ValueError("Invalid packed Majorana tensor layout")
                return v[n * pos : n * (pos + 1)]

            bits = int(code[3:]) // (25 if code.startswith("v4") else 100)
            desc = (
                (3, bits, 0, 0x9E3779B1, 0x85EBCA6B)
                if code.startswith("v4")
                else (0, bits, 256 + (bits - 1) * 254, *COEFFICIENTS[bits])
            )
            parts[proj, e] = (
                desc,
                block("trellis"),
                block("wave_gamma"),
                bytes(block("su_bits")) + bytes(block("sv_bits")),
                block("wscale"),
            )
    raw = json.loads(m["fp4"])
    for entry in raw:
        proj, e = entry["proj"], entry["e"]
        tag = f"fp4.{proj}.{e}."
        if (proj, e) in parts:
            raise ValueError("Invalid packed Majorana tensor layout")
        sc = struct.unpack("<f", field(tag + "amax"))[0] / 2688
        if tag + "mult" in h:
            sc = (
                struct.unpack("<f", struct.pack("<f", sc))[0]
                * struct.unpack("<f", field(tag + "mult"))[0]
            )
        parts[proj, e] = (
            (2, 0, 0, 0, 0),
            bytes(field(tag + "codes")) + bytes(field(tag + "scales")),
            b"\x00\x3c" * 216,
            bytes(432),
            struct.pack("<f", sc),
        )
    if len(parts) != 384:
        raise ValueError("Invalid packed Majorana tensor layout")

    for name, order in [("down", ["down"]), ("gate_up", ["gate", "up"])]:
        prefix = f"blk.{index}.ffn_{name}_exps.trellis_"
        buffers = {k: [] for k in ["desc", "codes", "gamma", "signs", "scale"]}
        word = 0
        for e in range(128):
            for proj in order:
                (kind, bits, table, c1, c2), codes, gamma, signs, scale = parts[proj, e]
                desc = struct.pack("<8I", kind, bits, word, table, c1, c2, 0, 0)
                word += len(codes) // 2
                for buf, v in zip(
                    buffers.values(), (desc, codes, gamma, signs, scale), strict=True
                ):
                    buf.append(v)
        for suffix, segments in buffers.items():
            key = prefix + suffix
            emit(key, segments)


def nonexpert(native, check, stream):
    def f32(b):
        return struct.unpack("<f", b)[0]

    def asfloat(x):
        return struct.pack("<f", x)

    def half(x):
        return struct.unpack("<e", struct.pack("<e", x))[0]

    p = native / "packed/ne/embed.safetensors"
    meta, h = safe(p)
    with p.open("rb") as f:
        for key, source in [("signs", "signs_bits"), ("scale", "row_scale")]:
            check("token_embd.trellis_" + key, piece(f, h, source))

        stream(
            "token_embd.trellis_codes", (piece(f, h, f"pk.k{i}") for i in range(1, 5))
        )

    p = native / "packed/head/unembed.safetensors"
    meta, h = safe(p)
    with p.open("rb") as f:
        for i in range(3):
            check(f"output.trellis_codes_{i}", piece(f, h, f"pk.k{i + 2}"))

    for name, tag in [("attn", "entries"), ("spine", "trellis")]:
        p = native / f"packed/ne/{name}.safetensors"
        meta, h = safe(p)
        with p.open("rb") as f:
            for row in json.loads(meta[tag]):
                _, _, _, layer, _, proj, _ending = row["key"].split(".")
                k = {
                    "gate_attn": "gate",
                    "wk_dv": "k",
                    "wo_ud": "output",
                    "wq_du": "q",
                    "wr_du": "rel",
                    "wv_dv": "v",
                    "k_sconv": "k_conv_proj",
                    "v_sconv": "v_conv_proj",
                }[proj]
                prefix = f"blk.{layer}.attn_{k}.trellis_"
                src = row["pfx"] + "."
                check(prefix + "scale", asfloat(half(f32(piece(f, h, src + "wscale")))))
                check(
                    prefix + "desc",
                    struct.pack("<8I", 0, 4, 0, 1145, *COEFFICIENTS[4], 0, 0),
                )
                if name == "attn":
                    check(prefix + "io_scale", gain(h, f, src))
                for suf, key in [("trellis", "codes"), ("wave_gamma", "gamma")]:
                    check(prefix + key, piece(f, h, src + suf))
                check(
                    prefix + "signs",
                    piece(f, h, src + "su_bits") + piece(f, h, src + "sv_bits"),
                )


def derived(native, check):
    def table(x):
        sign = -1 if x & 128 else 1
        e = (x >> 5) & 3
        m = x & 31
        return sign * (m / 32 if e == 0 else (1 + m / 32) * 2 ** (e - 1)) / 2

    def lut(b):
        vals = list(map(table, b))
        return struct.pack("<127e", *(vals + [-x for x in vals[-2::-1]]))

    p = native / "packed/experts/codebook.safetensors"
    _meta, h = safe(p)
    with p.open("rb") as f:
        check(
            "output.trellis_lut",
            piece(f, h, "v4cc.t256")
            + b"".join(
                lut(piece(f, h, f"v1.{key}.k{i}"))
                for i in range(1, 5)
                for key in ["e", "s"]
            ),
        )
        check(
            "token_embd.trellis_lut",
            b"".join(lut(piece(f, h, f"v1.s.k{i}")) for i in range(1, 5)),
        )
    p = native / "packed/ne/embed.safetensors"
    _meta, h = safe(p)
    with p.open("rb") as f:
        offsets = [0]
        for i in range(1, 5):
            offsets.append(offsets[-1] + h[f"pk.k{i}"][3] // 2)
        rows = bytearray()
        for bit in piece(f, h, "row_format"):
            rows.extend(struct.pack("<II", offsets[bit - 1], bit - 1))
            offsets[bit - 1] += bit * 144
        check("token_embd.trellis_rows", rows)
        check(
            "token_embd.trellis_desc",
            b"".join(
                struct.pack("<8I", 0, i, 0, 127 * (i - 1), *COEFFICIENTS[i], 0, 0)
                for i in range(1, 5)
            ),
        )
    p = native / "packed/head/unembed.safetensors"
    _meta, h = safe(p)
    with p.open("rb") as f:
        for i in range(3):
            pre = "output.trellis_"
            check(
                pre + "desc_" + str(i),
                struct.pack(
                    "<8I", 0, i + 2, 0, 637 + 254 * i, *COEFFICIENTS[i + 2], 1, 0
                ),
            )
            check(pre + "scale_" + str(i), struct.pack("<f", 1.0))
            n = h[f"pk.k{i + 2}"][1][0]
            check(
                pre + "gamma_" + str(i),
                piece(f, h, f"col_gammas.k{i + 2}") + bytes(2 * n),
            )
            check(
                pre + "signs_" + str(i),
                piece(f, h, "signs_bits") + bytes([255]) * n * 2,
            )
        check(
            "output.trellis_dense",
            b"".join(
                b"\x00\x00" + x
                for (x,) in struct.iter_unpack("<2s", piece(f, h, "chat_bf16"))
            ),
        )


# Restore the vocabulary lookup after grouping 16-row banks by bit width.
def head(native, check):
    p = native / "packed/head/unembed.safetensors"
    _meta, h = safe(p)
    with p.open("rb") as f:
        ids = struct.unpack("<200000i", piece(f, h, "active_order"))
        banks = piece(f, h, "k_grp")
        rows = struct.unpack("<200000e", piece(f, h, "sv_f16"))
        order = sorted(range(len(ids)), key=lambda i: banks[i // 16])
        inverse = list(range(200058)) + [200058] * 966
        for j, i in enumerate(order):
            inverse[ids[i]] = j
        check("output.trellis_idx", struct.pack("<201024I", *inverse))
        check("output.trellis_rs", struct.pack("<200000f", *(rows[i] for i in order)))
        lo, hi = [
            struct.unpack("<200058e", piece(f, h, "hgs_" + k)) for k in ("lo", "hi")
        ]
        q = piece(f, h, "hgs_u8")
        for bank in range(2, 5):
            buf = bytearray()
            for i in order:
                if banks[i // 16] != bank:
                    continue
                r = ids[i]
                buf.extend(
                    struct.pack(
                        "<9f", *(cv(x, lo[r], hi[r]) for x in q[9 * r : 9 * r + 9])
                    )
                )
            check("output.trellis_rbs_" + str(bank - 2), buf)


# Expand the small loop controllers from block-scaled MXFP8 to FP32.
def control(native, check):
    p = native / "packed/ne/spine.safetensors"
    meta, h = safe(p)

    def fp8(i):
        e = (i >> 3) & 15
        return (-1 if i & 128 else 1) * math.ldexp(
            (1 if e else 0) + (i & 7) / 8, max(e, 1) - 7
        )

    def lut(e):
        return [struct.pack("<f", math.ldexp(fp8(i), e - 127)) for i in range(256)]

    tables = {}
    with p.open("rb") as f:
        for row in json.loads(meta["mxfp8"]):
            _, _, _, layer, _, ctrl, kind = row["key"].split(".")
            ctrl = {"attn": "q", "mlp": "ffn"}.get(ctrl, ctrl)
            key = f"blk.{layer}.loop_{ctrl}_ctrl_{kind.split('_')[0]}.weight"
            v, s = [piece(f, h, row["pfx"] + "." + k) for k in ("v", "s")]
            if len(v) != 32 * len(s):
                raise ValueError("Invalid packed Majorana tensor layout")
            buf = bytearray()
            for i, e in enumerate(s):
                if e not in tables:
                    tables[e] = lut(e)
                rowlut = tables[e]
                buf.extend(b"".join(map(rowlut.__getitem__, v[32 * i : 32 * i + 32])))
            check(key, buf)


def extra(native, check, schema):
    p = native / "extras.safetensors"
    _meta, h = safe(p)

    def widen(b):
        a = bytearray(len(b) * 2)
        a[2::4] = b[::2]
        a[3::4] = b[1::2]
        return a

    with p.open("rb") as f:
        candidates = {}
        for k, (dtype, shape, off, n) in h.items():
            b = piece(f, h, k)
            if k.endswith("static_w"):
                b = b"".join(
                    b[i : i + 2]
                    for j in range(1024)
                    for i in range(6144 + 2 * j, -1, -2048)
                )
            if k.endswith("rel_logits_proj.proj"):
                b = b"".join(
                    b[i : i + 2]
                    for j in range(1024)
                    for i in range(2 * j, len(b), 2048)
                )
            if dtype == "BF16" and "sink_proj" not in k:
                b = widen(b)
            if "middle_cycle" in k:
                for j in range(24):
                    candidates[f"{k}.{j}"] = b[j * 9216 : (j + 1) * 9216]
            else:
                candidates[k] = b

        def src(k):
            return candidates["model.llm." + k]

        for target, source in [
            ("output_res_query", "attn_res.output_query"),
            ("token_embd_norm", "embed_norm.weight"),
            ("output_norm", "norm.weight"),
        ]:
            check(target + ".weight", src(source))
        for i in range(24):
            pre = f"blk.{i}."
            for target, source in [("attn", "attn"), ("ffn", "mlp")]:
                if pre + target + "_res_query.weight" in schema:
                    check(
                        pre + target + "_res_query.weight",
                        src(f"attn_res.{source}_queries.{i - int(target == 'attn')}"),
                    )

            def layer(k, i=i):
                return src(f"layers.{i}." + k)

            for target, source in [
                ("attn_sink_proj", "attn.attn_sink_proj.weight"),
                ("attn_q_clip", "attn.q_l2_clip.scale"),
                ("attn_rel_clip", "attn.rel_l2_clip.scale"),
                ("attn_rel_bias", "attn.rel_logits_proj.proj"),
                ("attn_norm", "attn_norm.weight"),
                ("attn_post_conv", "attn_sconv.weight"),
                ("ffn_gate_inp", "mlp.gate.weight"),
                ("ffn_norm", "mlp_norm.weight"),
                ("ffn_post_conv", "mlp_sconv.weight"),
            ]:
                if pre + target + ".weight" in schema:
                    check(pre + target + ".weight", layer(source))
            check(pre + "exp_probs_b.bias", layer("mlp.gate.bias"))
            for k in "kv":
                check(
                    pre + f"attn_{k}_conv.weight",
                    layer(
                        f"attn.{k}_sconv." + ("static_w" if i % 6 == 5 else "weight")
                    ),
                )
            if i % 6 == 5:
                for k in "qkv":
                    check(
                        pre + f"attn_{k}_inp_norm.weight",
                        layer(f"{k}_input_norm.weight"),
                    )
            if 6 <= i <= 17:
                j = (i - 6) * 2
                check(
                    pre + "loop_msg_query.weight",
                    b"".join(
                        src(f"middle_cycle_cross_pass{kv}_queries.{idx}")
                        for kv, idx in [
                            ("", j),
                            ("_kv", j),
                            ("_kv", j + 1),
                            ("", j + 1),
                        ]
                    ),
                )


def pack(root, destination):
    spec = json.loads(MANIFEST.read_bytes())
    tensors = layout(spec)
    encoded, ranges = header(tensors)
    sidecars = {
        name: info for name, info in FILES.items() if name != "model.safetensors"
    }
    with staging(destination) as stage:
        authenticate(root, sidecars | spec["weights"])
        for name in sidecars:
            shutil.copyfile(root / name, stage / name)
        with (stage / "model.safetensors").open("xb") as out:
            out.write(encoded)
            pending = set(tensors)

            def emit(name, parts):
                if name not in pending:
                    raise ValueError(f"Duplicate or unexpected tensor {name}")
                start, end = ranges[name]["data_offsets"]
                out.seek(len(encoded) + start)
                for part in parts:
                    out.write(part)
                if out.tell() != len(encoded) + end:
                    raise ValueError(f"Wrong size for {name}")
                pending.remove(name)

            def single(name, data):
                emit(name, [data])

            for index in range(24):
                experts(root, index, emit)
            nonexpert(root, single, emit)
            derived(root, single)
            head(root, single)
            control(root, single)
            extra(root, single, tensors)
            if pending:
                raise ValueError(f"Missing {len(pending)} tensors")
            out.flush()
            os.fsync(out.fileno())


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "snapshot", type=Path, help=f"SyzygyResearch/Majorana-1 at {REVISION}"
    )
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        pack(args.snapshot, args.destination)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Packing failed: {exc}\n")
    print(f"Verified Majorana bundle at {args.destination}")
