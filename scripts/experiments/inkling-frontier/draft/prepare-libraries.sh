#!/bin/bash
# The focused test scaffold can contain research files absent at the release pin.
# Materialize the exact model libraries; retain build products for the retry.
set -euo pipefail
lane=$(cd "$(dirname "$0")" && pwd); root=$(cd "$lane/../../../../.." && pwd)
scratch=$(cd "${1:?private native directory}" && pwd)
[[ $scratch == "$root"/draft-native.* && -d "$scratch/backend/Libraries" && ! -e "$scratch/backend/.git" ]]
tmp=$(mktemp -d "$scratch/libs.XXXXXXXX"); trap 'rm -rf -- "$tmp"' EXIT
pin=fa6b65e4c331480aabc2267b7beb6e82145be6eb
git -C "$root/backend" archive "$pin" Libraries | tar xf - -C "$tmp"
(cd "$tmp" && patch -s -p1 < "$lane/backend.patch")
rsync -ac --delete "$tmp/Libraries/" "$scratch/backend/Libraries/"
