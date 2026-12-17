"""Check native MLX prompt boundaries on a fresh isolated Majorana server."""

import argparse
import hashlib
import json

from probe_mei import request_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--full", action="store_true", help="Include 7,999 tokens")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}/v1"
    models = request_json(base + "/models")[0]["data"]
    if [m["id"] for m in models] != ["majorana-1"]:
        raise RuntimeError("Unexpected server identity")

    # Each word including the leading space is one token in this vocabulary.
    # Every request begins with a different token to exclude a prefix hit.
    lengths = [5, 6, 7, 127, 128, 129, 255, 256, 257, 1025]
    if args.full:
        lengths.append(7999)
    for index, length in enumerate(lengths):
        prompt = chr(65 + index) + " blue" * (length - 1)
        response, elapsed = request_json(
            base + "/completions",
            {
                "model": "majorana-1",
                "prompt": prompt,
                "max_tokens": 4,
                "temperature": 0,
            },
            timeout=1800,
        )
        usage = response["usage"]
        if (
            usage["prompt_tokens"] != length
            or usage["prompt_tokens_details"]["cached_tokens"]
            or not 1 <= usage["completion_tokens"] <= 4
        ):
            raise RuntimeError(f"Unexpected token counts at {length}: {usage}")
        text = response["choices"][0]["text"]
        digest = hashlib.sha256(text.encode()).hexdigest()
        print(
            json.dumps({"tokens": length, "sha256": digest, "seconds": elapsed}),
            flush=True,
        )


if __name__ == "__main__":
    main()
