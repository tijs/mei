"""Run fresh opt-in P6 smoke and independent float tensor capture processes."""
import argparse
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selector_trial import PLAN, digest, require, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "checkpoint", "harness", "baseline", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--mode", choices=("int8", "capture"), required=True)
    a = parser.parse_args()
    require(shutil.disk_usage("/private/tmp").free > 55 * 2**30, "Startup SSD space")
    verify(a.harness, PLAN["driver"])
    verify(a.checkpoint, PLAN["checkpoint"])
    a.output.mkdir()
    bindir = a.output / "bin"
    bindir.mkdir()
    flags = {"MEI_PAGING_INT8_SUMMARIES": "1"} if a.mode == "int8" else {}
    if a.mode == "capture":
        directory = a.output / "numeric"
        directory.mkdir(mode=0o700)
        flags["MEI_PAGING_CAPTURE_DIR"] = str(directory.resolve())
    # SIGTERM does not promise to flush stdout to the file-based guard.
    command = ["env", *(f"{k}={v}" for k, v in flags.items()), "/usr/bin/stdbuf", "-oL", str(a.binary.resolve())]
    shim = bindir / "mei"
    shim.write_text("#!/bin/sh\nexec " + shlex.join(command) + ' "$@"\n')
    shim.chmod(0o755)
    (bindir / "mlx.metallib").symlink_to(a.binary.resolve().parent / "mlx.metallib")
    out = a.output / "run"
    with tempfile.TemporaryDirectory(dir="/private/tmp", prefix="mei-paging-") as spill:
        cmd = [sys.executable, a.harness / "qualify_nested.py", "--binary", shim,
               "--checkpoint", a.checkpoint, "--out", out, "--named", "--seed", str(PLAN["seed"]),
               "--pages", "24", "--spill-base", spill, "--resident-repetitions", "2",
               "--repetitions", "1"]
        # The independent capture uses a single boundary fixture.
        for case in PLAN["cases"] if a.mode == "int8" else ["36864-page_boundary"]:
            cmd.extend(["--case", case])
        subprocess.run(cmd, check=True)
    if a.mode == "capture":
        receipt = {str(path.relative_to(a.output)): digest(path)
                   for path in sorted(directory.iterdir())}
        require(any(name.endswith(".f32") for name in receipt), "No native tensor capture")
        (a.output / "numeric-sha256.json").write_text(json.dumps(receipt, indent=2) + "\n")
        return

    def rows(directory):
        return {r["case"]: r for line in (directory / "requests.jsonl").read_text().splitlines()
                if (r := json.loads(line))}
    ref, trial = rows(a.baseline), rows(out)
    require(ref.keys() == trial.keys(), "Unpaired smoke")
    activation = re.findall(r"paging-int8 visit=(\d+) pages=(\d+) compact=(\d+) indexBytes=(\d+)",
                            (out / "server.log").read_text())
    require({int(row[0]) for row in activation} == {5, 11, 17, 23, 29, 35, 41, 47},
            "Incomplete activation")
    require(all(int(compact) == int(pages) for _, pages, compact, _ in activation),
            "Native summary fallback activated")
    host = json.loads((out / "host-end.json").read_text())
    require(0 < host["peak_footprint"] <= 24 * 2**30, "Footprint budget")
    probes = json.loads((out / "probes.json").read_text())
    require(probes["over_cap"]["http"] == 400 and
            probes["over_cap"]["error"]["error"]["code"] == "context_length_exceeded",
            "Context guard failed")
    report = {
        "mode": a.mode, "binary_sha256": digest(a.binary),
        "metallib_sha256": digest(a.binary.parent / "mlx.metallib"),
        "requests_sha256": digest(out / "requests.jsonl"),
        "activation": [[int(x) for x in row] for row in activation],
        "pairs": {
            name: {"prompt_matched": r["prompt_sha256"] == ref[name]["prompt_sha256"],
                   "passed": r["passed"], "same_choice": r["choice"] == ref[name]["choice"],
                   "baseline_read_per_token": ref[name]["decode_bytes_per_output_token"],
                   "int8_read_per_token": r["decode_bytes_per_output_token"],
                   "wall_s": [ref[name]["wall_s"], r["wall_s"]]}
            for name, r in trial.items()
        },
    }
    (a.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
