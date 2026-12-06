#!/bin/bash
set -euo pipefail
umask 077
lane="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$lane/../../../../.." && pwd)"
prior=/Volumes/Expansion/mei-inkling-campaign-20261206
scratch="$root/steering-build"
mkdir "$scratch"
mkdir "$scratch/source"
git -C "$root/mei" archive c05daa3461779b5e20f9155b5e07a34f34103dc7 | tar -xf - -C "$scratch/source"
release_backend="$prior/release-build/checkouts/vmlx-swift"
test "$(git -C "$release_backend" rev-parse HEAD)" = fa6b65e4c331480aabc2267b7beb6e82145be6eb
test -z "$(git -C "$release_backend" status --porcelain)"
rsync -a --exclude=.git "$release_backend/" "$scratch/vmlx-swift/"
cd "$scratch/vmlx-swift"
git apply "$lane/release-loopcd.patch"
python3 - "$scratch/source/Package.swift" <<'PY'
import re,sys
from pathlib import Path
p=Path(sys.argv[1])
s,n=re.subn(r'\.package\(url: "https://github.com/tijs/vmlx-swift.git",\s+revision: "fa6b65e4c331480aabc2267b7beb6e82145be6eb"\)', '.package(path: "../vmlx-swift")', p.read_text())
assert n==1
p.write_text(s)
PY
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cp "$scratch/source/Package.resolved" "$scratch/release.resolved"
options=(--package-path "$scratch/source" --scratch-path "$scratch/swift" --cache-path "$scratch/cache")
swift package "${options[@]}" resolve
python3 - "$scratch" <<'PIN'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
def pins(path):
    return {p["identity"]: p["state"] for p in json.loads(path.read_text())["pins"]
            if p["identity"] != "vmlx-swift"}
assert pins(root/"release.resolved") == pins(root/"source/Package.resolved"), "Dependency graph drift"
PIN
swift build "${options[@]}" --disable-automatic-resolution -c release -j 2 --product mei
cp "$scratch/swift/release/mei" "$scratch/mei"
cp "$prior/published/mei-0.27.0-macos-arm64/bin/mlx.metallib" "$scratch/"
(cd "$scratch" && shasum -a 256 mei mlx.metallib > artifacts.sha256)
