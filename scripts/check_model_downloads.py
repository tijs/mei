"""Probe every public file selected by the built Mei CLI, without using HF credentials."""

import argparse
import concurrent.futures
import json
import shlex
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path


def check_file(repo, revision, name, size):
    path = urllib.parse.quote(name)
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{path}"
    request = urllib.request.Request(
        url, headers={"Range": "bytes=0-0"} if size else {}
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status == 206:
                if response.headers.get("Content-Range") != f"bytes 0-0/{size}":
                    raise ValueError("unexpected file range")
            elif response.status == 200:
                # A server may ignore Range for small Git blobs. Never accept
                # an arbitrary success page or stream an entire weight shard.
                length = response.headers.get("Content-Length")
                if length is None and size <= 65536:
                    if len(response.read(size + 1)) != size:
                        raise ValueError("unexpected body size")
                    return
                if length is None or int(length) != size:
                    raise ValueError("unexpected response size")
            else:
                raise ValueError(f"unexpected HTTP status {response.status}")
            if size and not response.read(1):
                raise ValueError("empty response")
    except (OSError, ValueError) as error:
        raise ValueError(f"{name}: {error}") from error


def check_model(binary, model):
    name = model["id"]
    result = subprocess.check_output([binary, "pull", name, "--dry-run"], text=True)
    commands = [
        shlex.split(line.removeprefix("mei: $ "))
        for line in result.splitlines()
        if line.startswith("mei: $ ")
    ]
    artifacts = [model, *model.get("companion_downloads", [])]
    if len(commands) != len(artifacts):
        raise ValueError("CLI download count differs from model-lineup.json")
    for args, artifact in zip(commands, artifacts, strict=True):
        repo, revision = artifact["hf_repository"], artifact["hf_revision"]
        index = args.index("--revision")
        if args[:3] != ["hf", "download", repo] or args[index + 1] != revision:
            raise ValueError("CLI repository or revision differs from model-lineup.json")
        if "hf_files" in artifact and args[3:index] != artifact["hf_files"]:
            raise ValueError("CLI file selection differs from model-lineup.json")
    for args, artifact in zip(commands, artifacts, strict=True):
        check_download(name, artifact, args[3:args.index("--revision")])


def check_download(name, artifact, selected):
    repo, revision = artifact["hf_repository"], artifact["hf_revision"]
    url = f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
    with urllib.request.urlopen(url, timeout=60) as response:
        metadata = json.load(response)
    if metadata["sha"] != revision:
        raise ValueError("unexpected resolved revision")
    files = {item["rfilename"]: item["size"] for item in metadata["siblings"]}
    selected = selected or list(files)
    missing = set(selected) - files.keys()
    if missing:
        raise ValueError(f"missing pinned files: {', '.join(sorted(missing))}")
    if not selected:
        raise ValueError("empty repository")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        checks = [
            pool.submit(check_file, repo, revision, file, files[file])
            for file in selected
        ]
        for check in checks:
            check.result()
    print(f"{name}: {len(selected)} file(s) reachable at {revision}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    binary = parser.parse_args().binary.resolve()
    lineup = Path(__file__).resolve().parents[1] / "configs/model-lineup.json"
    models = json.loads(lineup.read_text())["models"]
    usage = subprocess.run(
        [binary, "pull"], check=False, capture_output=True, text=True
    )
    profiles = [
        line[10:] for line in usage.stderr.splitlines() if line.startswith("profiles: ")
    ]
    if len(profiles) != 1 or set(profiles[0].split(", ")) != {m["id"] for m in models}:
        sys.exit("Mei's pull profiles differ from configs/model-lineup.json")
    failed = False
    for model in models:
        try:
            check_model(binary, model)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
            print(f"{model['id']}: {error}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
