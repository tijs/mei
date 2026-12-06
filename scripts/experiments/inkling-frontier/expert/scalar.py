"""Compare groupwise packed dot products to elementwise decoded weights on CPU."""
import json
import math
import struct
import sys
from pathlib import Path


def e4m3(code):
    exponent = (code >> 3) & 15
    fraction = code & 7
    if exponent == 15 and fraction == 7:
        return math.nan
    mantissa = fraction / 8 if exponent == 0 else 1 + fraction / 8
    return math.copysign(math.ldexp(mantissa, max(1, exponent) - 7), -1 if code & 128 else 1)


def e2m1(code):
    magnitude = (0, 0.5, 1, 1.5, 2, 3, 4, 6)[code & 7]
    return -magnitude if code & 8 else magnitude


def bf16(value):
    bits, = struct.unpack("<I", struct.pack("<f", value))
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def probe(path, layer, projection, inner, output):
    with path.open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(size))

        def read(name, offset, length):
            start, end = header[f"{projection}.{name}"]["data_offsets"]
            assert start + offset + length <= end
            stream.seek(8 + size + start + offset)
            return stream.read(length)

        group = 16 if layer == 6 else 32
        row_bytes = inner // 2 if layer == 6 else inner
        max_error = 0.0
        rounded_mismatches = 0
        for width in range(1, 9):
            token = width - 1
            x = [bf16(math.sin((token * inner + i) * 0.013) * 0.25) for i in range(inner)]
            for route in range(8):
                expert = (5 * token + 3 * route) % 16
                outer = struct.unpack("<f", read("weight_scale_2", expert * 4, 4))[0] if layer == 6 else 1
                for row in (0, 31, 32, output - 2, output - 1):
                    position = expert * output + row
                    packed = read("weight", position * row_bytes, row_bytes)
                    scales = read("scales", position * (inner // group), inner // group)
                    if layer == 6:
                        weights = [e2m1(nibble) for byte in packed for nibble in (byte & 15, byte >> 4)]
                        scales = [e4m3(code) * outer for code in scales]
                    else:
                        weights = [e4m3(byte) for byte in packed]
                        scales = [math.ldexp(1.0, code - 127) if code != 255 else math.nan for code in scales]
                    dense = math.fsum(value * (weight * scales[i // group])
                                      for i, (value, weight) in enumerate(zip(x, weights)))
                    grouped = math.fsum(scale * math.fsum(x[i] * weights[i]
                                        for i in range(start, start + group))
                                        for start, scale in zip(range(0, inner, group), scales))
                    assert math.isfinite(grouped) and math.isfinite(dense)
                    max_error = max(max_error, abs(grouped - dense))
                    rounded_mismatches += bf16(grouped) != bf16(dense)
        assert max_error < 1e-10 and rounded_mismatches == 0
        return dict(layer=layer, projection=projection, inner=inner, output=output,
                    rows_checked=320, max_absolute_error=max_error,
                    bf16_mismatches=rounded_mismatches)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    print(json.dumps([
        probe(directory / f"layer-{layer}.safetensors", layer, name, inner, output)
        for layer in (6, 20)
        for name, inner, output in (("gate", 2304, 1152), ("down", 1152, 2304))
    ], indent=2))
