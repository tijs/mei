"""Check two alternating chats on a fresh isolated Gemma 4 E4B server.

Requires the automatic memory cache and normal memory pressure. The optional
expiry check leaves the server idle for just over five minutes.
"""

import argparse
import json
import time

from probe_mei import request_json, request_stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="Isolated server URL ending in /v1")
    parser.add_argument("--model", default="gemma-4-e4b-4bit")
    parser.add_argument("--check-expiry", action="store_true")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    def status():
        return request_json(base + "/mei/status")[0]

    initial = status()
    if initial["runtimePolicies"]["cacheDecision"] != "automatic Gemma chat reuse":
        raise RuntimeError("Start a supported Gemma preset with the default cache policy")
    if initial["scheduler"]["admitted"]:
        raise RuntimeError("This probe needs a fresh isolated server")

    def ask(color, hit, stream=False):
        prompt = f"Use this project color: {color}.\n" + " x" * 1200 + f"\nColor: {color}."
        payload = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": "Return just the color."},
            ],
            "temperature": 0,
            "max_tokens": 20,
        }
        request = request_stream if stream else request_json
        response = request(base + "/chat/completions", payload)[0]
        answer = response["choices"][0]["message"]["content"].strip().lower()
        if answer != color:
            raise ValueError(f"Expected {color}, got {answer!r}")
        usage = response["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        expected = ((usage["prompt_tokens"] - 1) // 64) * 64 if hit else 0
        if cached != expected:
            raise ValueError(f"Expected {expected} cached tokens, got {cached}")

    def lookup(hit, stream=False):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": f"green_{i:02d}",
                    "description": f"Look up the current status for a record in the green archive number {i:02d}.",
                    "parameters": {
                        "type": "object",
                        "properties": {"number": {"type": "integer", "description": "Unique record identifier"}},
                        "required": ["number"],
                    },
                },
            }
            for i in range(20)
        ]
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": "Use green_03 to look up number 714."}],
            "tools": tools,
            "temperature": 0,
            "max_tokens": 64,
        }
        request = request_stream if stream else request_json
        response = request(base + "/chat/completions", payload)[0]
        choice = response["choices"][0]
        call, = choice["message"]["tool_calls"]
        fn = call["function"]
        if choice["finish_reason"] != "tool_calls" or fn["name"] != "green_03" or json.loads(fn["arguments"]) != {"number": 714}:
            raise ValueError(f"Unexpected tool call {choice!r}")
        cached = response["usage"]["prompt_tokens_details"]["cached_tokens"]
        if bool(cached) != hit:
            raise ValueError(f"Expected tool hit={hit}, got {cached} cached tokens")

    lookup(False)
    lookup(True, stream=True)
    ask("red", False)
    lookup(True)
    ask("green", False)
    lookup(False)
    lookup(False, stream=True)
    ask("green", True, stream=True)
    ask("red", True)
    ask("blue", False)
    ask("green", False)
    cache = status()["cache"]
    if cache["alignedPrefixHits"] != 4 or cache["alignedPrefixMisses"] != 5:
        raise ValueError("Unexpected hit or miss count")
    if not 0 < cache["retainedBytes"] <= cache["maxRetainedBytes"] <= 320 << 20:
        raise ValueError("Unexpected memory charge")
    if args.check_expiry:
        time.sleep(305)
        if status()["cache"]["retainedBytes"]:
            raise ValueError("Idle checkpoints still retained")
        ask("green", False)
    print("Gemma reuse checks passed")


if __name__ == "__main__":
    main()
