#!/bin/bash
# Standalone same-source product; never replace the frozen smoke/timing executable.
set -euo pipefail
umask 077
lane=$(cd "$(dirname "$0")" && pwd); root=$(cd "$lane/../../../../.." && pwd); work=$root/paging-private
model=/Volumes/Expansion/mei-inkling-custom/pulled-q4; py=$HOME/projects/local-model-bench/.venv/bin/python
guard=/Volumes/Expansion/mei-inkling-campaign-20261206/guard_native.py
out=${1:?fresh evidence directory}; mkdir "$out"; out=$(cd "$out" && pwd)
"$py" -B "$lane/smoke_gate.py" "$work/int8" > "$out/admission.json"
"$py" -B "$lane/fixed_history.py" prepare "$root" "$model" "$out/inputs"
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
# The private release archive contains the compiled, patched MLXLLM and dependencies.
# Direct linking does not recompile the model or alter any release archive.
compiled=$work/build/release
shasum -a 256 "$compiled/libMeiCore.a" "$compiled/mei" "$compiled/mlx.metallib" "$lane/FixedHistory.swift" > "$out/build-inputs.sha256"
cp "$compiled/mlx.metallib" "$out/mlx.metallib"
includes=(-I "$compiled" -I "$work/vmlx-swift/Source/Cmlx/include")
includes+=(-I "$work/vmlx-swift/Libraries/MLXCXGrammar/include" -Xcc "-fmodule-map-file=$work/build/out/Intermediates.noindex/GeneratedModuleMaps/CmlxGraphShim.modulemap")
while IFS= read -r -d '' dir; do includes+=(-I "${dir%/module.modulemap}"); done < <(find "$work/build/checkouts" -name module.modulemap -print0)
xcrun swiftc -O -target arm64-apple-macosx15.0 -module-cache-path "$out/module-cache" "${includes[@]}" "$lane/FixedHistory.swift" "$compiled/libMeiCore.a" -lc++ -framework Metal -framework Foundation -framework Accelerate -o "$out/probe"
for fixture in "$out"/inputs/*.json; do
  case_name=$(basename "$fixture" .json)
  for mode in float int8; do
    trial=$out/$mode-$case_name; mkdir "$trial"; spill=$(mktemp -d /private/tmp/mei-fixed-history.XXXXXXXX)
    trap 'rm -rf -- "$spill"' EXIT
    value=0; if [[ $mode == int8 ]]; then value=1; fi
    MEI_PAGING_INT8_SUMMARIES=$value "$py" -B "$guard" --out "$trial/guard" --deadline 1800 -- "$out/probe" "$model" "$fixture" "$spill" "$trial/logits.safetensors"
    rm -rf -- "$spill"; trap - EXIT
  done
done
"$py" -B "$lane/fixed_history.py" report "$out" > "$out/fixed-history.json"
