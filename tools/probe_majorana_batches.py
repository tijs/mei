"""Compare exact inputs and greedy output IDs across fresh Majorana servers.

Use an isolated 8K server. Save stdout from two cold controls and a candidate
to separate files and compare with cmp. The output excludes timing and IDs
assigned by the server.
"""

import argparse
import hashlib
import json

from probe_mei import request_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--full", action="store_true", help="Include 7,999 tokens")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    models = request_json(base + "/v1/models")[0]["data"]
    if [m["id"] for m in models] != ["majorana-1"]:
        raise RuntimeError("Unexpected server identity")

    text = "".join(f"Item {i} has code {i * 17 % 997}.\n" for i in range(1200))
    tokens = request_json(base + "/tokenize", {"content": text, "add_special": True})[0]["tokens"]
    # The pinned server can separate the last four tokens from the prompt.
    # Cover tiny remainders, a full 256-token batch and the sliding window.
    lengths = [5, 6, 7, 63, 64, 65, 259, 260, 261, 1087]
    if args.full:
        lengths.append(7999)
    if len(tokens) < max(lengths):
        raise RuntimeError("Token fixture too short")

    for length in lengths:
        prompt = tokens[:length]
        response, _ = request_json(
            base + "/completion",
            dict(
                prompt=prompt,
                n_predict=12,
                temperature=0,
                top_k=1,
                repeat_penalty=1,
                seed=551,
                cache_prompt=False,
                return_tokens=True,
                ignore_eos=True,
                stream=False,
            ),
        )
        timings = response["timings"]
        ids = response["tokens"]
        if timings["prompt_n"] != length or timings["cache_n"] or len(ids) != 12:
            raise RuntimeError(f"Unexpected token counts at {length}")
        digest = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
        print(json.dumps([length, digest, ids]), flush=True)


if __name__ == "__main__":
    main()
