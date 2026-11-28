#!/usr/bin/env python3
"""Black-box acceptance and performance probes for one isolated Mei model.

Uses the shared local-model-bench acceptance contract so the same
validation logic gates Mei: exact /v1/models identity, plain completion,
structured add-numbers tool calls (non-streaming AND streaming), cache reuse
reporting, and the total context boundary (cap minus one prompt plus one reply).

Mei-specific additions on top of the oMLX probe:
  - `usage.prompt_tokens_details.cached_tokens` on repeated prefixes
    (the in-process KV slot)
  - engine decode tok/s surfaced from the run (tokens_per_second where the
    engine reports it via usage, plus client-side wall measurements)

Output artifact is JSON; exit code 0 only when every probe passed.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from http.client import HTTPException
from pathlib import Path
from typing import Any


def request_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 900) -> tuple[dict[str, Any], float]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            response_payload = json.loads(response.read())
            if isinstance(response_payload, dict) and response_payload.get("error"):
                raise RuntimeError(
                    f"HTTP {response.status} error payload: {json.dumps(response_payload, sort_keys=True)}"
                )
            return response_payload, time.monotonic() - started
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc


def request_stream(url: str, payload: dict[str, Any], timeout: float = 900) -> tuple[dict[str, Any], float, float | None]:
    body = dict(payload, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    first_delta = None
    content: list[str] = []
    reasoning: list[str] = []
    tool_calls: dict[int, dict[str, Any]] = {}
    finish_reason = None
    usage: dict[str, Any] = {}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                encoded = line[5:].strip()
                if encoded == "[DONE]":
                    break
                event = json.loads(encoded)
                if event.get("usage"):
                    usage = event["usage"]
                choices = event.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                delta = choice.get("delta") or {}
                if (delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls")) and first_delta is None:
                    first_delta = time.monotonic() - started
                if delta.get("content"):
                    content.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
                for part in delta.get("tool_calls") or []:
                    index = int(part.get("index", 0))
                    call = tool_calls.setdefault(
                        index,
                        {"id": None, "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if part.get("id"):
                        call["id"] = part["id"]
                    function = part.get("function") or {}
                    call["function"]["name"] += function.get("name") or ""
                    call["function"]["arguments"] += function.get("arguments") or ""
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
    message: dict[str, Any] = {"role": "assistant", "content": "".join(content) or None}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    if tool_calls:
        message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
    return {
        "choices": [{"message": message, "finish_reason": finish_reason}],
        "usage": usage,
    }, time.monotonic() - started, first_delta


def validate_add_call(response: dict[str, Any]) -> dict[str, Any]:
    choices = response.get("choices") or []
    message = (choices[0].get("message") or {}) if choices else {}
    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        raise AssertionError(f"expected one structured tool call, got {calls!r}")
    function = calls[0].get("function") or {}
    if function.get("name") != "add_numbers":
        raise AssertionError(f"unexpected tool name: {function.get('name')!r}")
    arguments = json.loads(function.get("arguments") or "{}")
    if arguments != {"a": 15, "b": 27}:
        raise AssertionError(f"schema/argument mismatch: {arguments!r}")
    finish_reason = choices[0].get("finish_reason")
    if finish_reason != "tool_calls":
        raise AssertionError(f"unexpected finish_reason: {finish_reason!r}")
    return {"name": function["name"], "arguments": arguments, "finish_reason": finish_reason}


class ProbeValidationError(AssertionError):
    """A failed contract check with its original API evidence attached."""

    def __init__(self, error: Exception, detail: dict[str, Any]):
        super().__init__(f"{type(error).__name__}: {error}")
        self.detail = detail


def tool_probe_detail(response: dict[str, Any], elapsed: float, *, streaming: bool = False,
                      ttft: float | None = None) -> dict[str, Any]:
    detail = {
        "assembled_response" if streaming else "raw_response": response,
        "request_seconds": elapsed,
    }
    if streaming:
        detail["client_ttft_seconds"] = ttft
    try:
        detail["validated_call"] = validate_add_call(response)
    except (AssertionError, ValueError, TypeError, KeyError) as exc:
        raise ProbeValidationError(exc, detail) from exc
    return detail


def _read_json_object(path: Path) -> dict[str, Any] | None:
    """Read a JSON file as a dict; None on missing/corrupt/type mismatch."""
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# The staged Bonsai tokenizer declares a custom model type (unknown to
# transformers) but the real Qwen2 tokenizer contract. Detection is
# metadata-based — never a model-name substring — and the override stays
# default-off for every other directory.
PRISM_QWEN35_MODEL_TYPE = "prism_hadamard_qwen35"
PRISM_QWEN35_TOKENIZER_CLASS = "Qwen2Tokenizer"


def tokenizer_override_kwargs(tokenizer_path: Path) -> dict[str, Any] | None:
    """Explicit-load kwargs for one narrowly scoped custom tokenizer.

    Only a directory whose own metadata carries both halves of the staged
    Bonsai fingerprint — config.json `model_type` ``prism_hadamard_qwen35``
    AND tokenizer_config.json `tokenizer_class` ``Qwen2Tokenizer`` — gets
    the override. transformers' `fix_mistral_regex=True` is the supported
    correction for the Mistral-derived pre-tokenizer regex these
    Qwen2-lineage tokenizer.json files ship with; it silences the
    incorrect-regex warning without touching the staged files. Any other
    directory (or unreadable metadata) returns None so the generic
    AutoTokenizer path stays exactly as before.
    """
    config = _read_json_object(Path(tokenizer_path) / "config.json")
    tokenizer_config = _read_json_object(Path(tokenizer_path) / "tokenizer_config.json")
    if (
        config is not None
        and tokenizer_config is not None
        and config.get("model_type") == PRISM_QWEN35_MODEL_TYPE
        and tokenizer_config.get("tokenizer_class") == PRISM_QWEN35_TOKENIZER_CLASS
    ):
        return {"fix_mistral_regex": True}
    return None


def load_exact_prompt_tokenizer(tokenizer_path: Path):
    """Load the probe tokenizer, warning-free where the custom model type allows it.

    AutoTokenizer resolves the custom `prism_hadamard_qwen35` model type as
    unknown (model-type warning) and, because the staged config.json carries
    no transformers_version, additionally flags a false Mistral-regex
    warning. For that exact metadata fingerprint only, load the real Qwen2
    tokenizer class directly with fix_mistral_regex=True. A failure of that
    explicit load is surfaced as a RuntimeError chaining the original
    exception, never silently routed to AutoTokenizer — the fallback would
    reintroduce the model-type warning while the probe appears to work.
    Every other directory loads AutoTokenizer with trust_remote_code=False
    and fix_mistral_regex=True, mirroring the authoritative mei-openai-p0
    probe so the incorrect-regex warning stays silenced for Qwen2-lineage
    tokenizer.json directories without any metadata fingerprint.
    """
    override = tokenizer_override_kwargs(tokenizer_path)
    if override is not None:
        try:
            from transformers import Qwen2Tokenizer  # type: ignore[import-not-found]

            return Qwen2Tokenizer.from_pretrained(tokenizer_path, **override)
        except Exception as exc:
            raise RuntimeError(
                f"matched Bonsai tokenizer {tokenizer_path} failed its explicit "
                f"Qwen2Tokenizer load (model_type={PRISM_QWEN35_MODEL_TYPE!r}, "
                f"tokenizer_class={PRISM_QWEN35_TOKENIZER_CLASS!r}, "
                f"kwargs={override!r}); refusing to silently fall back to "
                "AutoTokenizer because that would reintroduce the model-type "
                "warning while the probe appears to work"
            ) from exc
    from transformers import AutoTokenizer  # type: ignore[import-not-found]

    return AutoTokenizer.from_pretrained(
        tokenizer_path, trust_remote_code=False, fix_mistral_regex=True
    )


def exact_prompt(tokenizer_path: Path, target: int) -> str:
    tokenizer = load_exact_prompt_tokenizer(tokenizer_path)
    unit = " hello"
    if len(tokenizer.encode(unit, add_special_tokens=False)) != 1:
        raise RuntimeError("the exact-token prompt unit is not one token for this tokenizer")
    prompt = unit * target
    measured = len(tokenizer.encode(prompt, add_special_tokens=False))
    if measured != target:
        raise RuntimeError(f"exact-token prompt measured {measured}, expected {target}")
    return prompt


def probe(name: str, output: dict[str, Any], fn) -> None:
    started = time.monotonic()
    try:
        detail = fn()
        # Collision-safe merge: `status` and `elapsed_seconds` are reserved
        # per-probe schema keys owned by this wrapper, so probe detail can
        # never clobber the pass/fail verdict or the timing. A numeric HTTP
        # status code an expected-rejection probe carries in detail (e.g.
        # {"status": 400}) is preserved as `http_status`, distinct from the
        # per-probe `status` verdict.
        entry = dict(detail) if isinstance(detail, dict) else {"detail": detail}
        raw_status = entry.pop("status", None)
        if isinstance(raw_status, int) and "http_status" not in entry:
            entry["http_status"] = raw_status
        entry["status"] = "passed"
        entry["elapsed_seconds"] = time.monotonic() - started
        output["probes"][name] = entry
    except (AssertionError, OSError, ValueError, RuntimeError, TypeError, KeyError, HTTPException) as exc:
        output["probes"][name] = {
            **(exc.detail if isinstance(exc, ProbeValidationError) else {}),
            "status": "failed",
            "elapsed_seconds": time.monotonic() - started,
            "error": f"{type(exc).__name__}: {exc}",
        }


def aggregate_status(probes: dict[str, dict[str, Any]]) -> str:
    """Aggregate verdict: 'passed' only when every recorded probe passed."""
    if not probes:
        return "failed"
    return "passed" if all(p.get("status") == "passed" for p in probes.values()) else "failed"


def write_probe_result(path: Path, result: dict[str, Any]) -> None:
    """Keep the last completed check readable if a later check is interrupted."""
    temporary = path.with_name(path.name + ".incomplete")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def checkpointed_probe(name: str, output: dict[str, Any], fn, path: Path) -> None:
    probe(name, output, fn)
    output["status"] = "running"
    write_probe_result(path, output)


def normal_output_budget(status: dict[str, Any]) -> int:
    value = status.get("maxTokens")
    if type(value) is not int or value <= 0:
        raise ValueError("Mei status must advertise a positive integer maxTokens budget")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8024/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context-cap", type=int, default=65536)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--skip-context", action="store_true")
    parser.add_argument("--skip-cache", action="store_true")
    parser.add_argument(
        "--require-active-kv-spill", action="store_true",
        help="Require the exact-cap request to use and release active SSD KV storage.",
    )
    args = parser.parse_args()
    if args.require_active_kv_spill and (args.skip_context or args.tokenizer is None):
        parser.error("--require-active-kv-spill requires the context probe and --tokenizer")

    result: dict[str, Any] = {
        "engine": "mei",
        "model": args.model,
        "base_url": args.base_url,
        "context_cap": args.context_cap,
        "started_epoch": time.time(),
        "probes": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError("choose a fresh native probe output path")

    def record_probe(name: str, output: dict[str, Any], fn) -> None:
        checkpointed_probe(name, output, fn, args.output)

    chat_url = f"{args.base_url.rstrip('/')}/chat/completions"
    models_url = f"{args.base_url.rstrip('/')}/models"
    status_url = f"{args.base_url.rstrip('/')}/mei/status"
    completions_url = f"{args.base_url.rstrip('/')}/completions"

    def identity() -> dict[str, Any]:
        response, elapsed = request_json(models_url, timeout=30)
        ids = [entry.get("id") for entry in response.get("data", [])]
        if args.model not in ids:
            raise AssertionError(f"exact model ID {args.model!r} absent from {ids!r}")
        return {"served_ids": ids, "request_seconds": elapsed}

    record_probe("models_identity", result, identity)

    def status() -> dict[str, Any]:
        response, elapsed = request_json(status_url, timeout=30)
        if response.get("status") != "ok":
            raise AssertionError(f"unexpected mei status response: {response!r}")
        spill = response.get("activeKVSpill")
        if args.require_active_kv_spill:
            resident_cap = (spill or {}).get("residentContextCap")
            if response.get("contextCap") != args.context_cap:
                raise AssertionError(f"server context cap differs from --context-cap {args.context_cap}")
            if type(resident_cap) is not int or resident_cap >= args.context_cap:
                raise AssertionError(f"exact cap is outside the SSD-only window: {spill!r}")
        evidence = {
            "memory": response.get("memory"),
            "device": (response.get("memory") or {}).get("device"),
            "context_cap": response.get("contextCap"),
            "prefill_step_size": response.get("prefillStepSize"),
            "generation_budget": normal_output_budget(response),
            "request_seconds": elapsed,
        }
        if args.require_active_kv_spill:
            evidence["active_kv_spill"] = spill
        return evidence

    record_probe("mei_status", result, status)
    generation_budget = result["probes"]["mei_status"].get("generation_budget")
    if type(generation_budget) is not int:
        result.update(status="failed", finished_epoch=time.time())
        write_probe_result(args.output, result)
        return 1
    result["generation_budget"] = generation_budget
    write_probe_result(args.output, result)

    def plain() -> dict[str, Any]:
        response, elapsed = request_json(chat_url, {
            "model": args.model,
            "messages": [{"role": "user", "content": "Reply with exactly: ready"}],
            "temperature": 0,
            # Semantic admission uses the serving profile's normal budget,
            # including reasoning; small timing caps cannot qualify an answer.
            "max_tokens": generation_budget,
            "stream": False,
        }, timeout=args.timeout)
        choices = response.get("choices") or []
        content = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
        if not content.strip():
            raise AssertionError("plain completion returned empty content")
        return {"content": content, "usage": response.get("usage"), "request_seconds": elapsed}

    record_probe("plain_completion", result, plain)

    tools = [{
        "type": "function",
        "function": {
            "name": "add_numbers",
            "description": "Adds two numbers and returns the sum.",
            "parameters": {
                "type": "object",
                "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        },
    }]
    tool_payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant with access to one tool."},
            {"role": "user", "content": "What is 15 + 27? You must use add_numbers to compute it."},
        ],
        "tools": tools,
        "tool_choice": {"type": "function", "function": {"name": "add_numbers"}},
        "temperature": 0,
        # Includes reasoning as well as the emitted call, like the plain probe.
        # Keep the call contract strict; token exhaustion still fails admission.
        "max_tokens": generation_budget,
        "stream": False,
    }

    def nonstream_tool() -> dict[str, Any]:
        response, elapsed = request_json(chat_url, tool_payload, timeout=args.timeout)
        return tool_probe_detail(response, elapsed)

    record_probe("tool_nonstreaming", result, nonstream_tool)

    def stream_tool() -> dict[str, Any]:
        response, elapsed, ttft = request_stream(chat_url, tool_payload, timeout=args.timeout)
        return tool_probe_detail(response, elapsed, streaming=True, ttft=ttft)

    record_probe("tool_streaming", result, stream_tool)

    # A prior assistant tool_call REPLAYED IN HISTORY, which is what every
    # multi-turn agent turn actually sends. The two probes above only test the
    # model EMITTING a call; neither ever feeds one back, and that blind spot
    # let a model through the gate 10/10 and then score 2/8 on hermes_ops.
    #
    # Laguna XS 2.1 (2026-09-09): its chat template throws
    # "Runtime error: Cannot iterate over non-iterable value" on ANY request
    # whose history contains an assistant message carrying tool_calls — with or
    # without a following tool result. Every task needing a second turn
    # therefore returned an empty response and was graded as a model failure.
    # Ornith on the same build handles 19-message tool-call histories fine, so
    # this is a per-model template defect that only a history-replay probe can
    # see. Cheap to run, and it fails loudly instead of silently costing a
    # whole benchmark.
    history_payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant with access to one tool."},
            {"role": "user", "content": "What is 15 + 27? You must use add_numbers to compute it."},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_probe_0001", "type": "function",
                "function": {"name": "add_numbers", "arguments": "{\"a\": 15, \"b\": 27}"},
            }]},
            {"role": "tool", "tool_call_id": "call_probe_0001", "name": "add_numbers", "content": "42"},
        ],
        "tools": tools,
        "temperature": 0,
        "max_tokens": generation_budget,
        "stream": False,
    }

    def tool_history_replay() -> dict[str, Any]:
        response, elapsed = request_json(chat_url, history_payload, timeout=args.timeout)
        choice = (response.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = (message.get("content") or "").strip()
        if not content:
            raise AssertionError(
                "empty response to a replayed tool_call history "
                f"(finish_reason={choice.get('finish_reason')!r}, usage={response.get('usage')!r}) — "
                "the model produced nothing when its own prior tool call was sent back")
        if "42" not in content:
            raise AssertionError(f"tool result was not used in the answer: {content[:200]!r}")
        return {"content": content[:300], "usage": response.get("usage"), "request_seconds": elapsed}

    record_probe("tool_call_history_replay", result, tool_history_replay)

    # Streaming/non-streaming parity on plain text: same request both ways,
    # both must produce non-empty identical content and identical usage.
    parity_payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": "Reply with exactly: parity-ok"}],
        "temperature": 0,
        "max_tokens": generation_budget,
    }

    def parity() -> dict[str, Any]:
        nonstream_response, _ = request_json(chat_url, parity_payload, timeout=args.timeout)
        stream_response, _, _ = request_stream(chat_url, parity_payload, timeout=args.timeout)
        ns_content = (nonstream_response["choices"][0]["message"].get("content") or "").strip()
        s_content = (stream_response["choices"][0]["message"].get("content") or "").strip()
        if not ns_content or not s_content:
            raise AssertionError(f"parity content empty: ns={ns_content!r} stream={s_content!r}")
        if ns_content != s_content:
            raise AssertionError(f"streaming/non-streaming content mismatch: {ns_content!r} != {s_content!r}")
        ns_usage = nonstream_response.get("usage") or {}
        s_usage = stream_response.get("usage") or {}
        if int(ns_usage.get("prompt_tokens", -1)) != int(s_usage.get("prompt_tokens", -2)):
            raise AssertionError(f"prompt token counts differ: {ns_usage!r} vs {s_usage!r}")
        return {
            "content": ns_content,
            "nonstream_usage": ns_usage,
            "stream_usage": s_usage,
        }

    record_probe("parity_stream_vs_nonstream", result, parity)

    cache_prompt = "Summarize the final instruction only. " + ("stable prefix text " * 2048) + " Final instruction: reply cache-ready."
    if not args.skip_cache:
        for repetition in (1, 2):
            def cache_request(repetition=repetition) -> dict[str, Any]:
                response, elapsed = request_json(chat_url, {
                    "model": args.model,
                    "messages": [{"role": "user", "content": cache_prompt}],
                    "temperature": 0,
                    "max_tokens": 16,
                    "stream": False,
                }, timeout=args.timeout)
                return {"usage": response.get("usage"), "request_seconds": elapsed}
            record_probe(f"cache_repeat_{repetition}", result, cache_request)

        # The agentic pattern the slot is built for: identical system prompt,
        # growing transcript. Turn 2 must reuse the turn-1 prefix (strict
        # extension => cached_tokens ≈ turn-1 prompt tokens).
        system_cache_prompt = ("system stability marker " * 256)

        def growing_turn(messages: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
            response, elapsed = request_json(chat_url, {
                "model": args.model,
                "messages": messages,
                "temperature": 0,
                "max_tokens": 16,
                "stream": False,
            }, timeout=args.timeout)
            usage = response.get("usage") or {}
            choices = response.get("choices") or []
            assistant_content = ""
            if choices:
                assistant_content = ((choices[0].get("message") or {}).get("content") or "")
            return {
                "usage": usage,
                "cached_tokens": ((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
                "request_seconds": elapsed,
            }, assistant_content

        turn1 = [{"role": "system", "content": system_cache_prompt},
                 {"role": "user", "content": "First instruction: answer nothing yet."}]
        turn1_replies: dict[str, str] = {}

        def cache_growing_turn1() -> dict[str, Any]:
            detail, reply = growing_turn(turn1)
            turn1_replies["assistant_content"] = reply
            return detail

        record_probe("cache_growing_turn1", result, cache_growing_turn1)

        def cache_growing_turn2() -> dict[str, Any]:
            # The agentic pattern: turn 2 = turn 1 + assistant reply + next
            # user turn. The coordinator strips the generation-prompt suffix
            # at store time, so the re-rendered turn 2 strictly extends the
            # stored turn-1 prefix and the whole turn-1 prefix must be
            # restored from the KV cache (cached_tokens ≈ turn-1 tokens).
            detail, _ = growing_turn(turn1 + [
                {"role": "assistant", "content": turn1_replies.get("assistant_content", "")},
                {"role": "user", "content": "Second instruction: reply cache-reuse-ok."},
            ])
            expected_cache = (detail["usage"].get("prompt_tokens") or 0) >= 260
            slot_cached = detail["cached_tokens"] >= 250
            if not (expected_cache and slot_cached):
                raise AssertionError(
                    f"growing-transcript reuse failed: cached_tokens={detail['cached_tokens']} usage={detail['usage']!r}")
            return detail

        record_probe("cache_growing_turn2_reuses_slot", result, cache_growing_turn2)

    if not args.skip_context:
        if args.tokenizer is None:
            result["probes"]["context_exact_cap"] = {
                "status": "skipped",
                "elapsed_seconds": 0,
                "error": "no --tokenizer path provided",
            }
            result["probes"]["context_over_cap_rejected"] = {
                "status": "skipped",
                "elapsed_seconds": 0,
                "error": "no --tokenizer path provided",
            }
        else:
            prompt_at_cap = exact_prompt(args.tokenizer, args.context_cap - 1)

            def context_at_cap() -> dict[str, Any]:
                response, elapsed = request_json(completions_url, {
                    "model": args.model,
                    "prompt": prompt_at_cap,
                    "temperature": 0,
                    "max_tokens": 1,
                    "stream": False,
                }, timeout=args.timeout)
                usage = response.get("usage") or {}
                if int(usage.get("prompt_tokens", -1)) != args.context_cap - 1:
                    raise AssertionError(f"usage did not confirm {args.context_cap - 1} prompt tokens: {usage!r}")
                if int(usage.get("completion_tokens", 0)) != 1:
                    raise AssertionError(f"exact context cap requires one completion token: {usage!r}")
                evidence = {"usage": usage, "request_seconds": elapsed}
                if args.require_active_kv_spill:
                    current, _ = request_json(status_url, timeout=30)
                    spill = current.get("activeKVSpill") or {}
                    for field in ("lastBytesRead", "lastBytesWritten"):
                        if type(spill.get(field)) is not int or spill[field] <= 0:
                            raise AssertionError(f"exact-cap request did not report SSD I/O: {spill!r}")
                    if spill.get("reservedDiskBytes") != 0:
                        raise AssertionError(f"exact-cap request held an SSD reservation: {spill!r}")
                    evidence["active_kv_spill"] = spill
                return evidence

            record_probe("context_exact_cap", result, context_at_cap)

            def context_over_cap() -> dict[str, Any]:
                over = exact_prompt(args.tokenizer, args.context_cap)
                try:
                    response, elapsed = request_json(completions_url, {
                        "model": args.model,
                        "prompt": over,
                        "temperature": 0,
                        "max_tokens": 1,
                        "stream": False,
                    }, timeout=args.timeout)
                except RuntimeError as exc:
                    if "HTTP 400" not in str(exc):
                        raise
                    return {"rejected_as_expected": True, "error": str(exc)}
                raise AssertionError(f"{args.context_cap}-token prompt unexpectedly succeeded in {elapsed:.3f}s: {response!r}")

            record_probe("context_over_cap_rejected", result, context_over_cap)

    result["finished_epoch"] = time.time()
    result["status"] = aggregate_status(result["probes"])
    write_probe_result(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
