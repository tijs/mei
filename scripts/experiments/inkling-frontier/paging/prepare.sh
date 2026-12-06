#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../../../.."
backend_revision=fa6b65e4c331480aabc2267b7beb6e82145be6eb
mei_revision=c05daa3
mkdir paging-private
mkdir paging-private/vmlx-swift paging-private/mei
git -C backend archive "$backend_revision" | tar -xf - -C paging-private/vmlx-swift
git -C mei archive "$mei_revision" | tar -xf - -C paging-private/mei
# Submodule objects are already present in the campaign host checkout.
for module in Source/Cmlx/mlx Source/Cmlx/mlx-c; do
    pinned=$(git -C backend rev-parse "$backend_revision:$module")
    mkdir -p "paging-private/vmlx-swift/$module"
    git -C "backend/$module" archive "$pinned" | tar -xf - -C "paging-private/vmlx-swift/$module"
done
(cd paging-private/vmlx-swift && patch -p1 < "$here/P6.patch")
python3 -B - <<'PY'
from pathlib import Path
import re
manifest = Path("paging-private/mei/Package.swift")
updated, count = re.subn(
    r'\.package\(url: "https://github.com/tijs/vmlx-swift.git",\s+revision: "[0-9a-f]{40}"\)',
    '.package(path: "../vmlx-swift")',
    manifest.read_text(),
)
if count != 1:
    raise SystemExit("Expected one pinned vmlx-swift declaration")
manifest.write_text(updated)
PY
