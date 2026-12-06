"""Offline selector and codec replay of the bounded backend capture."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from geometry import visit_leaders

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import far_codec


def scores(bounds, query, group):
    lower, upper = np.asarray(bounds, dtype=np.float32).transpose(1, 0, 2)
    query = np.asarray(query, dtype=np.float32).reshape(-1, 128)
    lower = lower.reshape(len(lower), -1, 128).repeat(group, axis=1)
    upper = upper.reshape(len(upper), -1, 128).repeat(group, axis=1)
    terms = query * np.where(query >= 0, upper, lower)
    magnitude = np.add.accumulate(np.abs(query), axis=-1)[..., -1]
    dots = np.add.accumulate(terms, axis=-1)[..., -1]
    quotients = np.full_like(dots, -np.inf)
    np.divide(dots, magnitude, out=quotients, where=magnitude > 0)
    return quotients.max(axis=1)


def outward(bounds):
    bounds = np.array(bounds, dtype=np.float32)
    scale = np.nextafter(np.max(np.abs(bounds), axis=(1, 2)) / np.float32(127),
                         np.float32(np.inf))[:, None, None]
    lower = np.floor(bounds[:, :1] / scale)
    upper = np.ceil(bounds[:, 1:] / scale)
    lower -= lower * scale > bounds[:, :1]
    upper += upper * scale < bounds[:, 1:]
    return np.concatenate([lower, upper], axis=1) * scale


def rank(values, budget):
    return sorted(range(1, len(values)), key=lambda p: (-values[p], p))[:budget]


def rotation(rows):
    result = rows.copy()
    for width in (1, 2, 4, 8, 16, 32, 64):
        pairs = result.reshape(*result.shape[:-1], -1, 2, width)
        left, right = pairs[..., 0, :].copy(), pairs[..., 1, :].copy()
        pairs[..., 0, :], pairs[..., 1, :] = left + right, left - right
    return result / np.sqrt(128)


def attention(k, v, query):
    logits = k @ query / np.sqrt(k.shape[-1])
    weights = np.exp(logits - max(logits))
    return weights @ v / sum(weights)


def codec(path, receipt):
    raw = np.fromfile(path, dtype="<f4").reshape(2, receipt["heads"], 1024, 128)
    # Use all query heads and one entire captured page per visit.
    queries = np.reshape(receipt["query"], (-1, 128))
    summary = {}
    for h, (k, v) in enumerate(zip(*raw)):
        encoded = [far_codec.q4(row) for row in v]
        v4 = np.array([far_codec.unpack_q4(row) for row in encoded])
        v3 = np.array([far_codec.unpack_q4(far_codec.expand_u3(far_codec.pack_u3(row)))
                       for row in encoded])
        k4 = np.array([far_codec.unpack_q4(far_codec.q4(row)) for row in rotation(k)])
        for qi in range(h * receipt["group"], (h + 1) * receipt["group"]):
            q = queries[qi]
            native = attention(k, v, q)
            q4_attention = attention(k, v4, q)
            for mode, keys, values, query, control in (
                ("rotated-keys-only", k4, v, rotation(q), native),
                ("q4-values-only", k, v4, q, native),
                ("rotated-keys-plus-q4-values", k4, v4, rotation(q), native),
                ("u3-values-only", k, v3, q, native),
                ("u3-values-vs-q4", k, v3, q, q4_attention),
            ):
                delta = attention(keys, values, query) - control
                row = {"rmse": float(np.sqrt(np.mean(delta ** 2))), "query_head": qi}
                if mode not in summary or row["rmse"] > summary[mode]["rmse"]:
                    summary[mode] = row
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--fact-page", type=int, action="append", default=[])
    args = parser.parse_args()
    leaders = visit_leaders(json.loads(args.config.read_text()))
    groups = {}
    for path in sorted(args.capture.glob("*.json")):
        record = json.loads(path.read_text())
        group = groups.setdefault(record["count"], {})
        if record["visit"] in group:
            raise ValueError("duplicate visit at same position")
        group[record["visit"]] = (record, path)
    if not groups:
        raise ValueError("empty capture")
    for count, group in sorted(groups.items()):
        if group.keys() != leaders.keys():
            raise ValueError(f"incomplete visit schedule at position {count}")
        for visit, (r, path) in sorted(group.items()):
            leader = group[leaders[visit]][0]
            key = r["bounds"]
            reference = scores(key, r["query"], r["group"])
            np.testing.assert_allclose(reference[1:], r["scores"], atol=2e-6, rtol=2e-6)
            float_ids = rank(reference, r["budget"])
            if set(float_ids) != {p for p in r["selected"] if 0 < p < r["firstRecent"]}:
                raise ValueError("reproduced float ranking does not match capture")
            int8 = scores(outward(key), r["query"], r["group"])
            shared = scores(outward(leader["bounds"]), r["query"], r["group"])
            int8_ids, shared_ids = (rank(s, r["budget"]) for s in (int8, shared))
            print(json.dumps({
                "count": count, "visit": visit, "leader": leaders[visit],
                "float_to_int8_replaced": len(set(float_ids) - set(int8_ids)),
                "int8_to_shared_replaced": len(set(int8_ids) - set(shared_ids)),
                "int8_max_score_delta": float(max(abs(int8[1:] - reference[1:]))),
                "shared_max_score_delta": float(max(abs(shared[1:] - int8[1:]))),
                "fact_page_selected": [
                    {"page": page, "float": page in float_ids, "int8": page in int8_ids,
                     "shared": page in shared_ids}
                    for page in args.fact_page
                ],
                "page_1_worst_query_output": codec(path.with_suffix(".f32"), r),
            }))


if __name__ == "__main__":
    main()
