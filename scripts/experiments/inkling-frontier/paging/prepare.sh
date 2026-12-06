#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../../../.."
base=fa6b65e4c331480aabc2267b7beb6e82145be6eb
mkdir paging-private
rsync -a --exclude=.git backend/ paging-private/vmlx-swift/
# Restore all campaign changes to the exact release base while retaining the
# already populated submodule sources. Refuse changed submodule pins.
if [[ -n $(git -C backend diff --submodule=short "$base" HEAD -- Source/Cmlx/mlx Source/Cmlx/mlx-c) ]]; then
    echo 'Backend submodule pins differ from the release' >&2
    exit 1
fi
git -C backend diff --no-renames --name-only -z "$base" HEAD | while IFS= read -r -d '' name; do
    if git -C backend cat-file -e "$base:$name" 2>/dev/null; then
        mkdir -p "$(dirname "paging-private/vmlx-swift/$name")"
        git -C backend show "$base:$name" > "paging-private/vmlx-swift/$name"
    else
        rm -f "paging-private/vmlx-swift/$name"
    fi
done
(cd paging-private/vmlx-swift && patch -p1 < "$here/P6.patch")
rsync -a --exclude=.git --exclude=.build candidate-source/ paging-private/mei/
sed -i '' 's|../candidate-deps/vmlx-swift|../vmlx-swift|' paging-private/mei/Package.swift
