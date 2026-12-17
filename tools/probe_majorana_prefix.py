"""Check short and long lookup histories on a fresh isolated Majorana server.

Use the default 8K window on an M1 Max with at least 32 GiB of RAM and normal
memory pressure. Use --baseline on 1.1.10 to verify cold answers first.
"""

import argparse
import json
import random
import time

from probe_mei import request_json


def lookup(codes, target, edit, cached):
    records = codes.copy()
    if edit:
        records[target] = (codes[target] - 1000 + 27) % 9000 + 1000
    system = "Desk A. Reply only with the four digits from the matching record.\n"
    system += "".join(f"Record {i:03d} has code {c}.\n" for i, c in enumerate(records))
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Code for record {target:03d}?"},
    ]
    return messages, str(records[target]), cached


def questions():
    for seed in (87811, 98791):
        codes = random.Random(seed).sample(range(1000, 10000), 260)
        for index, target in enumerate((11, 130, 4, 242, 20)):
            yield lookup(codes, target, target == 242, 2048 if index >= 2 else 0)


def short_questions():
    """Switch to a smaller snapshot and edit either side of the boundary."""
    codes = random.Random(87811).sample(range(1000, 10000), 260)[:88]
    for target, edit, cached in (
        (11, False, 0),
        (4, False, 0),
        (77, True, 512),
        (4, True, 0),
        (4, False, 0),
        (20, False, 0),
        (11, False, 512),
    ):
        yield lookup(codes, target, edit, cached)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", default="majorana-1")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--check-expiry", action="store_true")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}/v1"
    if [m["id"] for m in request_json(base + "/models")[0]["data"]] != [args.model]:
        raise RuntimeError("Unexpected server identity")

    def check(case, *, opt_out=False):
        messages, expected, hit = case
        reply, elapsed = request_json(
            base + "/chat/completions",
            {
                "model": args.model,
                "messages": messages,
                "temperature": 0,
                "max_tokens": 512,
                "stream": False,
                **({"cache_prompt": False} if opt_out else {}),
            },
        )
        answer = reply["choices"][0]["message"]["content"].strip()
        cached = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
        want = 0 if args.baseline or opt_out else hit
        if answer != expected or cached != want:
            raise RuntimeError(
                f"Expected {expected} and {want} cached tokens, got {answer!r} and {cached}"
            )
        print(
            json.dumps({"answer": answer, "cached": cached, "seconds": elapsed}),
            flush=True,
        )

    cases = list(questions())
    for case in cases:
        check(case)
    if args.check_expiry:
        time.sleep(312)
        messages, expected, _ = cases[-1]
        check((messages, expected, 0))
    short = list(short_questions())
    for case in short:
        check(case)
    check(short[-1], opt_out=True)
    check(short[0])


if __name__ == "__main__":
    main()
