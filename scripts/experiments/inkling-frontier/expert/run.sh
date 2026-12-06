#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../../.." && pwd)
lane="$root/mei/scripts/experiments/inkling-frontier/expert"
checkpoint=/Volumes/Expansion/mei-inkling-custom/pulled-q4
scratch=$(mktemp -d "$root/expert-run.XXXXXX")
compiled="$root/expert-deps"
if [[ ! -f "$compiled/libMLXLLM.a" ]]; then
    compiled="$root/test-build/release"
fi
archive_hash=$(shasum -a 256 "$compiled/libMLXLLM.a" | cut -d ' ' -f1)
[[ "$archive_hash" == 59887c0c4b38d2fd788e7929cc10150097b908e2db81634d6f3612f736b3a401 ]] || {
    echo "Unexpected compiled test archive SHA-256 $archive_hash" >&2
    exit 1
}
echo "Scratch directory $scratch" >&2
cd "$scratch"
export TMPDIR="$scratch"
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
python3 "$lane/extract.py" "$checkpoint" "$scratch" 128
cp /Volumes/Expansion/mei-inkling-custom/binary/mlx.metallib .
xcrun swiftc -O -target arm64-apple-macosx14.0 -module-cache-path "$scratch/module-cache" -I "$compiled" \
    -I "$root/test-build/checkouts/swift-numerics/Sources/_NumericsShims/include" \
    -I "$root/test-backend/Source/Cmlx/include" \
    "$lane/Projection.swift" "$compiled/libMLXLLM.a" -lc++ \
    -framework Metal -framework Foundation -framework Accelerate -o "$scratch/projection"
echo 'physical_layer,projection,width,finite,max_scaled_error,max_scaled_sorted_delta,max_scaled_compact_delta,unsorted_us,sorted_us'
guard=/Volumes/Expansion/mei-inkling-campaign-20261206/guard_native.py
status=0
MEI_GUARD_GIB=4 python3 "$guard" --out "$scratch/guard" --deadline 60 -- "$scratch/projection" || status=$?
cat "$scratch/guard/stdout.log"
cat "$scratch/guard/outcome.json" >&2
exit "$status"
