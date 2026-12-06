"""Generate modeled byte counts from the frozen prompt lengths."""
import argparse
import json
from pathlib import Path

from geometry import PageGeometry, visit_leaders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("control", type=Path)
    a = parser.parse_args()
    control = json.loads(a.control.read_text())
    leaders = visit_leaders(json.loads(a.config.read_text()))
    geometry = PageGeometry()
    report = {
        "geometry": vars(geometry) | {"visits": len(leaders)},
        "leader_map": leaders,
        "workload": "B0 observed prompt lengths followed by modeled rungs",
        "scope": "Full spilled pages only, native resident tail reported separately; "
                 "no format headers or disk allocation overhead.",
        "ledgers": {},
    }
    for length in (*[row["prompt_tokens"] for row in control["cases"].values()],
                   65536, 131072, 262144):
        pages, tail = divmod(length, geometry.tokens)
        first_recent = max(1, (length - 1025) // geometry.tokens)
        far = first_recent - 1
        modes = [
            ("native", None, False),
            ("rotated_keys_only", None, True),
            ("native_keys_q4_values", 4, False),
            ("rotated_keys_q4_values", 4, True),
            ("native_keys_u3_values", 3, False),
        ]
        report["ledgers"][length] = {
            name: geometry.ledger(far, pages - far, bits, rotated_keys=rotated,
                                  tail_tokens=tail, visits=len(leaders))
            for name, bits, rotated in modes
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
