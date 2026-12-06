"""Independent scalar scoring with the released BF16 selector tensors.

Stimuli are synthetic and deterministic so a score discrepancy is attributable
to the selector. No target or draft-backbone parity is implied.
"""
import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    with args.weights.open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        tensors = json.loads(stream.read(size))

    def bf16(name):
        entry = tensors["candidate_selector." + name]
        assert entry["dtype"] == "BF16"
        return np.memmap(args.weights, mode="r", dtype="<u2",
                         offset=8 + size + entry["data_offsets"][0], shape=tuple(entry["shape"]))

    def expand(words):
        return (words.astype(np.uint32) << 16).view(np.float32)

    projection = expand(bf16("hidden_projection.weight"))
    predecessors = bf16("predecessor_codebook")
    successors = bf16("successor_codebook")
    rng = np.random.default_rng(20261206)
    hidden = rng.standard_normal((7, 2304), dtype=np.float32)
    raw = rng.uniform(-5, 0, (7, 201024)).astype(np.float32)
    ids = np.array([3, 10, 30, 79, 212, 777, 987, 1002, 2222, 3009, 8009,
                    18241, 72110, 150001, 199998, 200057])
    raw[:, ids] = 50 + rng.uniform(-0.15, 0.15, (7, 16))
    raw[:, 200058:] = 60
    projected = projection.astype(np.float64) @ hidden.astype(np.float64).T
    cap = 30.0

    def trace(after, limit):
        rows = []
        previous = 13
        for position, row in enumerate(raw):
            candidates = sorted(range(limit), key=lambda token: (-float(row[token]), token))[:16]
            pred = expand(predecessors[previous])
            scores = []
            for token in candidates:
                succ = expand(successors[token])
                edge = math.fsum(float(a) * float(b) * float(c)
                                 for a, b, c in zip(pred, projected[:, position], succ, strict=True))
                unary = float(row[token])
                score = cap * math.tanh((unary + edge) / cap) if after else (
                    cap * math.tanh(unary / cap) + edge)
                scores.append([token, unary, edge, score])
            ordered = sorted(scores, key=lambda score: (-score[3], score[0]))
            winner = ordered[0][0]
            rows.append({"predecessor": previous, "winner": winner, "candidates": scores,
                         "margin": ordered[0][3] - ordered[1][3]})
            previous = winner
        return rows

    correct = trace(True, 200058)
    legacy_order = trace(False, 200058)
    unmasked = trace(True, 201024)
    diverge = next(i for i, (a, b) in enumerate(zip(correct, legacy_order, strict=True))
                   if a["winner"] != b["winner"])
    assert all(r["winner"] < 200058 for r in correct)
    assert all(r["winner"] >= 200058 for r in unmasked)
    print(json.dumps({"numpy": np.__version__, "seed": 20261206, "anchor": 13,
                      "softcap_first_divergence": diverge,
                      "post_correction": correct, "pre_correction": legacy_order,
                      "unmasked_proposals": [r["winner"] for r in unmasked]}, indent=2))


if __name__ == "__main__":
    main()
