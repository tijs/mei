"""Scalar far-page lab reference. Not a Mei cache format; never used by serving.

One row is one real Inkling head (128 channels); padding/truncated input is
rejected rather than silently quantizing the wrong geometry. The caller keeps
keys, the selected page IDs, and the near tail untouched for the u3 comparison.
"""
import math
import struct


def head(values):
    if len(values) != 128 or not all(map(math.isfinite, values)):
        raise ValueError('expected 128 finite channels')
    return tuple(values)


def half(x):
    return struct.unpack('<e', struct.pack('<e', x))[0]


def q4(values):
    """Four Q4_0 blocks. Each signed absmax maps to nibble 0 (value -8*d)."""
    xs = head(values)
    out = bytearray()
    for i in range(0, 128, 32):
        block = xs[i:i + 32]
        d = max(block, key=abs) / -8
        # Like quantize_row_q4_0_ref: quantize with the unrounded scale,
        # store the scale as binary16, interleave the low and high halves.
        codes = [min(15, max(0, math.floor(x / d + 8.5))) if d else 8 for x in block]
        out.extend(struct.pack('<e', d))
        out.extend(lo | hi << 4 for lo, hi in zip(codes[:16], codes[16:]))
    return bytes(out)


def unpack_q4(data):
    if len(data) != 72:
        raise ValueError('expected four complete Q4_0 blocks')
    xs = []
    for off in range(0, 72, 18):
        d, = struct.unpack_from('<e', data, off)
        if not math.isfinite(d):
            raise ValueError('nonfinite Q4 scale')
        qs = data[off + 2:off + 18]
        xs.extend(d * ((v & 15) - 8) for v in qs)
        xs.extend(d * ((v >> 4) - 8) for v in qs)
    return xs


def pack_u3(source_q4):
    """Second quantization of already-decoded far Q4 values, not from BF16."""
    values = unpack_q4(source_q4)
    d = half(0.88 * max(map(abs, values)) / 3.5)
    codes = [max(0, min(7, math.floor(x / d + 4))) if d else 4 for x in values]
    bits = sum(code << (3 * i) for i, code in enumerate(codes))
    return struct.pack('<e', d) + bits.to_bytes(48, 'little')


def expand_u3(data):
    """Rebuild Q4 blocks. Reject a scale if halving it is not exact in FP16."""
    if len(data) != 50:
        raise ValueError('expected one complete u3 head')
    d, = struct.unpack_from('<e', data)
    if not math.isfinite(d) or d < 0 or half(d / 2) * 2 != d:
        raise ValueError('unrepresentable u3 scale')
    bits = int.from_bytes(data[2:], 'little')
    q = [2 * ((bits >> (3*i)) & 7) + 1 for i in range(128)]
    out = bytearray()
    for i in range(0,128,32):
        out.extend(struct.pack('<e', d/2))
        out.extend(q[i+j] | q[i+j+16] << 4 for j in range(16))
    return bytes(out)
