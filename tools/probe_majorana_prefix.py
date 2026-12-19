"""Check native MLX visit snapshots and edits on either side of the prefix."""

import argparse
import json
import random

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
    codes = random.Random(87811).sample(range(1000, 10000), 88)
    for target, edit, cached in (
        (11, False, 0),
        (65, True, 512),
        (4, True, 0),
        (4, False, 0),
        (11, False, "extended"),
    ):
        yield lookup(codes, target, edit, cached)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", default="majorana-1")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}/v1"
    if [m["id"] for m in request_json(base + "/models")[0]["data"]] != [args.model]:
        raise RuntimeError("Unexpected server identity")

    step = request_json(base + "/mei/status")[0]["prefillStepSize"]
    if not isinstance(step, int) or step <= 0:
        raise RuntimeError(f"Invalid prefill step {step!r}")

    def check(case):
        messages, expected, hit = case
        reply, elapsed = request_json(
            base + "/chat/completions",
            {
                "model": args.model,
                "messages": messages,
                "temperature": 0,
                "max_tokens": 512,
                "stream": False,
            },
        )
        answer = reply["choices"][0]["message"]["content"].strip()
        cached = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
        want = hit
        if hit == "extended":
            tokens = reply["usage"]["prompt_tokens"]
            want = min(2048, ((tokens - 1) // step) * step)
            if want <= 512:
                raise RuntimeError("The test prompt did not reach the second checkpoint")
        if answer != expected or cached != want:
            raise RuntimeError(
                f"Expected {expected} and {want} cached tokens, got {answer!r} and {cached}"
            )
        print(
            json.dumps({"answer": answer, "cached": cached, "seconds": elapsed}),
            flush=True,
        )

    for case in questions():
        check(case)


if __name__ == "__main__":
    main()
