"""Regression probe for a Gemma 4 E4B server started with
--enable-thinking true --cache-mode off --gemma-thinking-limit 48.
"""

import argparse
import json

from probe_mei import request_json, request_stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8024/v1")
    parser.add_argument("--model", default="gemma-4-e4b-4bit")
    args = parser.parse_args()
    url = args.base_url.rstrip("/") + "/chat/completions"
    for prompt, expected, temperature in [
        ("Return only [1,2,3]", [1, 2, 3], 1.0),
        ("What is the capital of Italy? Reply in one word.", "Rome", 0.0),
    ]:
        replies = []
        for streaming in (False, True):
            payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "seed": 530,
                "max_tokens": 96,
                "stream": streaming,
            }
            call = request_stream if streaming else request_json
            choice = call(url, payload)[0]["choices"][0]
            message = choice["message"]
            answer = (message.get("content") or "").strip()
            if isinstance(expected, list):
                if (
                    not message.get("reasoning_content")
                    or json.loads(answer) != expected
                ):
                    raise ValueError(
                        "Expected a reasoning channel followed by the JSON array"
                    )
            elif answer != expected:
                raise ValueError("Direct answer changed")
            replies.append(
                (answer, message.get("reasoning_content"), choice["finish_reason"])
            )
        if replies[0] != replies[1]:
            raise ValueError("Streamed and non-streamed answers differ")
    print("Gemma thought limit and direct answer checks passed")


if __name__ == "__main__":
    main()
