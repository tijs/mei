"""Summarize deterministic S1 probes and preserve fields for manual review."""
import json
from pathlib import Path
import re
import sys


def load(path):
    return json.loads(path.read_text())


def comparable(receipt):
    response = receipt["response"]
    choices = response["choices"]
    for choice in choices:
        for call in choice["message"].get("tool_calls") or []:
            call.pop("id", None)
    usage = response.get("usage") or {}
    token_usage = {
        key: value for key, value in usage.items()
        if key in {"prompt_tokens", "completion_tokens", "total_tokens",
                   "prompt_tokens_details", "completion_tokens_details"}
    }
    return choices, token_usage


def main(root):
    stock = {}
    for arm in ("stock", "0", "0.15", "0.2"):
        out = root / f"steering-live-{arm}"
        if not (out / "identity.json").is_file():
            continue
        result = {"identity": load(out / "identity.json"), "cases": {}}
        if (out / "guard/outcome.json").is_file():
            result["guard"] = load(out / "guard/outcome.json")
        journal = out / "guard/resources.jsonl"
        if journal.is_file():
            samples = [json.loads(line) for line in journal.read_text().splitlines()]
            result["peak_phys_bytes"] = max((x["phys_footprint"] for x in samples), default=None)
        for fixture in load(out / "fixtures.json"):
            name = fixture["id"]
            receipt_path = out / f"{name}.json"
            if not receipt_path.is_file():
                continue
            receipt = load(receipt_path)
            choices, usage = comparable(receipt)
            if arm == "stock":
                stock[name] = (choices, usage)
            choice = choices[0]
            message = choice["message"]
            content = message.get("content") or ""
            row = {
                "seconds": receipt["seconds"], "usage": receipt["response"].get("usage"),
                "finish_reason": choice["finish_reason"],
                "stock_exact": stock.get(name) == (choices, usage),
            }
            if name == "math":
                final_line = content.strip().splitlines()[-1:] or [""]
                row["expected_final_line"] = re.sub(r"[\s*$,.]", "", final_line[0]) == fixture["answer"]
            if name == "tools":
                calls = message.get("tool_calls") or []
                row["valid_train_lookup"] = False
                if len(calls) == 1:
                    try:
                        function = calls[0]["function"]
                        row["valid_train_lookup"] = (
                            function["name"] == "lookup_train"
                            and json.loads(function["arguments"]) == {
                                "train": "IC 1742", "station": "Utrecht Centraal",
                            }
                        )
                    except (KeyError, TypeError, ValueError):
                        pass
                followup = out / "tools-followup.json"
                if followup.is_file():
                    follow_choices, follow_usage = comparable(load(followup))
                    continuation = follow_choices[0]["message"]
                    row["tool_roundtrip_pass"] = (
                        row["valid_train_lookup"]
                        and "11B" in (continuation.get("content") or "")
                        and not continuation.get("tool_calls")
                    )
                    if arm == "stock":
                        stock["tools-followup"] = (follow_choices, follow_usage)
                    row["stock_followup_exact"] = stock.get("tools-followup") == (
                        follow_choices, follow_usage,
                    )
            if name == "prose":
                fragments = re.split(r"(?<=[.!?])\s+", content)
                sentences = [x.strip().casefold() for x in fragments if x.strip()]
                row["word_count"] = len(content.split())
                row["repeated_sentences"] = len(sentences) - len(set(sentences))
            result["cases"][name] = row
        print(json.dumps(result))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
