#!/bin/bash
# Finish a previously prepared private build; distinguish compiler, device, and reference gates.
set -euo pipefail
lane=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$lane/../../../../.." && pwd)
scratch=$(cd "${1:?pass an existing draft-native scratch directory}" && pwd)
[[ $scratch == "$root"/draft-native.* && -d "$scratch/build/checkouts" ]]
if [[ ${DRAFT_RESUME_RESERVED:-0} != 1 ]]; then
  exec python3 "$lane/../exclusive_host.py" timeout 1800 env DRAFT_RESUME_RESERVED=1 bash "$0" "$scratch"
fi
umask 077
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
model=/Volumes/Expansion/mei-inkling-custom/pulled-q4
prior=/Volumes/Expansion/mei-inkling-campaign-20261206
bash "$lane/prepare-libraries.sh" "$scratch"
cd "$scratch/backend"
cmp "$lane/InklingDFlashProbeTests.swift" Tests/Inkling2FocusedTests/InklingDFlashProbeTests.swift
patch -R -p1 --dry-run < "$lane/backend.patch" >/dev/null
out=$(mktemp -d "$scratch/resumed.XXXXXXXX"); echo "Evidence: $out"
swift build --build-tests -c release -j 2 -Xswiftc -enable-testing --scratch-path "$scratch/build" > "$out/build.log" 2>&1 || { tail -100 "$out/build.log"; exit 1; }
export VMLX_DFLASH2_NO_DRAFT_QUANT=1 DRAFT_PROBE_MODEL="$model" DRAFT_PROBE_SIDECAR="$scratch/sidecar" DRAFT_PROBE_OUTPUT="$out/proposal.safetensors"
export BENCH_ADMITTED_CONFIG_SHA256=$(shasum -a 256 "$model/config.json" | cut -d' ' -f1)
python3 "$prior/guard_native.py" --out "$out/guard" --deadline 600 -- "$(xcrun -f xctest)" -XCTest Inkling2FocusedTests.InklingDFlashProbeTests/testRealProposal "$scratch/build/release/Inkling2FocusedTests.xctest"
grep -q 'testRealProposal.*passed' "$out/guard/stdout.log"; test -s "$out/proposal.safetensors"
shasum -a 256 "$out/proposal.safetensors"
# Cross-runtime grade: same pinned real weights and prompt, independent Python
# reference. Never substitute a self-comparison if that reference is missing.
ref="$root/d1-ref/reference.safetensors"
expected=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["sha256"])' "$lane/target-reference-result.json")
[[ -f "$ref" && $(shasum -a 256 "$ref" | cut -d' ' -f1) == "$expected" ]] || { echo 'Missing or changed independent proposal reference' >&2; exit 1; }
"$HOME/projects/local-model-bench/.venv/bin/python" -B "$lane/compare_proposal.py" "$out/proposal.safetensors" "$ref" "$out/native-vs-reference.json"
