"""Run one LoopCD arm with pinned model inputs and a physical-footprint guard."""
import argparse
import hashlib
import json
import socket
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request


def verify_model(model, manifest):
    expected = dict((name, digest) for digest, name in map(str.split, manifest.splitlines()))
    weights = {str(path.relative_to(model)) for path in model.rglob("*.safetensors")}
    if weights != {name for name in expected if name.endswith(".safetensors")}:
        raise ValueError("Unexpected checkpoint shards")
    for name, digest in expected.items():
        with (model / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"Checkpoint SHA-256 mismatch for {name}")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("stock", "0", "0.15", "0.2"))
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=18672)
    args = parser.parse_args()
    prior = Path("/Volumes/Expansion/mei-inkling-campaign-20261206")
    model = Path("/Volumes/Expansion/mei-inkling-custom/pulled-q4")
    lane = Path(__file__).parent
    verify_model(model, (lane / "model.sha256").read_text())
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", args.port))
    def sha(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    binary_hash = sha(args.binary)
    metal_hash = sha(args.binary.with_name("mlx.metallib"))
    control = json.loads((lane.parent / "control.json").read_text())
    if metal_hash != control["package"]["mlx.metallib"]:
        raise ValueError("Metal library differs from B0")
    if args.arm == "stock" and binary_hash != control["package"]["mei"]:
        raise ValueError("Stock binary differs from B0")
    if args.arm != "stock":
        artifacts = dict((name, digest) for digest, name in map(str.split,
            args.binary.with_name("artifacts.sha256").read_text().splitlines()))
        if binary_hash != artifacts["mei"]:
            raise ValueError("Candidate binary differs from build receipt")
    args.output.mkdir(mode=0o700)
    fixture_bytes = (lane / "fixtures.json").read_bytes()
    (args.output / "fixtures.json").write_bytes(fixture_bytes)
    (args.output / "identity.json").write_text(json.dumps({
        "arm": args.arm, "fixture_sha256": hashlib.sha256(fixture_bytes).hexdigest(),
        "binary_sha256": binary_hash,
        "metal_sha256": metal_hash,
    }))
    guard_script = prior / "guard_native.py"
    if sha(guard_script) != "7388f00df9880e464aa4efbed8db218ec88b6755251adb2507578ec15ce8ac2b":
        raise ValueError("Host guard differs from the frozen campaign guard")
    command = [
        sys.executable, lane / "guard_entry.py", guard_script,
        "--out", args.output / "guard",
        "--deadline", "7800", "--", args.binary, "--model-dir", model,
        "--served-model-id", "inkling-2-mini-mei-q4", "--host", "127.0.0.1",
        "--port", str(args.port), "--context-cap", "32768", "--max-tokens", "16384",
        "--cache-mode", "off", "--max-active-generations", "1",
    ]
    env = {"HOME": str(Path.home()), "PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "MEI_GUARD_GIB": "24"}
    if args.arm != "stock":
        env["MEI_EXPERIMENT_INKLING_LOOPCD"] = args.arm

    def request(endpoint, body=None, timeout=5):
        req = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/v1/{endpoint}",
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)

    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    guard = subprocess.Popen(command, env=env)
    try:
        for _ in range(300):
            if guard.poll() is not None:
                raise RuntimeError(f"Guard exited during startup ({guard.returncode})")
            try:
                status = request("mei/status")
                break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError("Mei readiness")
        (args.output / "status.json").write_text(json.dumps(status))
        for fixture in json.loads(fixture_bytes):
            body = {
                "model": "inkling-2-mini-mei-q4", "temperature": 0, "seed": 42,
                "max_tokens": fixture["budget"],
                "messages": [{"role": "user", "content": fixture["prompt"]}],
            }
            if fixture["id"] == "code":
                body["reasoning_effort"] = "high"
            if "tools" in fixture:
                body["tools"] = fixture["tools"]
            start = time.monotonic()
            result = request("chat/completions", body, timeout=7000)
            (args.output / (fixture["id"] + ".json")).write_text(json.dumps({
                "request": body, "seconds": time.monotonic() - start, "response": result,
            }, indent=2))
            if "tools" in fixture:
                assistant = result["choices"][0]["message"]
                calls = assistant.get("tool_calls") or []
                if len(calls) == 1 and calls[0]["function"]["name"] == "lookup_train":
                    continuation = {**body, "messages": [
                        *body["messages"],
                        {key: assistant[key] for key in ("role", "content", "tool_calls")
                         if key in assistant},
                        {"role": "tool", "tool_call_id": calls[0]["id"],
                         "content": '{"platform":"11B","fixture":true}'},
                    ]}
                    start = time.monotonic()
                    followup = request("chat/completions", continuation, timeout=7000)
                    (args.output / "tools-followup.json").write_text(json.dumps({
                        "request": continuation, "seconds": time.monotonic() - start,
                        "response": followup,
                    }, indent=2))
    finally:
        if guard.poll() is None:
            guard.terminate()
            guard.wait(timeout=45)
    outcome = json.loads((args.output / "guard/outcome.json").read_text())
    if outcome["guard_stop"]:
        raise RuntimeError(outcome["guard_stop"])
    if outcome["returncode"] not in (0, -signal.SIGTERM):
        raise RuntimeError(f'Unexpected server exit: {outcome["returncode"]}')


if __name__ == "__main__":
    main()
