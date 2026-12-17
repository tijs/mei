#!/bin/bash
# Build the pinned Mach server beside the Swift release executable.
set -euo pipefail
cd "$(dirname "$0")/.."
revision=1973ce52845b01bedf0d21e7c077dba7580daeba
origin=https://github.com/SyzygyResearch/llama.cpp-mach.git
root="$PWD/.build/majorana-$revision"
src="$root/source"
out="$PWD/.build/release"
test -x "$out/mei" || { echo "Build mei in release mode first." >&2; exit 1; }
if [[ ! -d "$src" ]]; then
    git init -q "$src"
    git -C "$src" fetch --no-tags --depth=1 "$origin" "$revision"
    git -C "$src" checkout --detach "$revision"
fi
[[ "$(git -C "$src" rev-parse HEAD)" == "$revision" ]]
[[ -z "$(git -C "$src" status --porcelain --ignored)" ]]
# Keep upstream pristine. A changed patch gets a fresh source and build
# directory. Check both the staged tree and working copy before every build.
patch="$PWD/scripts/majorana-prefix.patch"
digest=$(shasum -a 256 "$patch" | cut -d' ' -f1)
base="$src"
root="$root-$digest"
src="$root/source"
if [[ ! -d "$src" ]]; then
    git clone -q --no-hardlinks --no-checkout "$base" "$src"
    git -C "$src" checkout -q --detach "$revision"
    git -C "$src" apply --index "$patch"
fi
expected=$(
    tmp=$(mktemp -d)
    trap 'rm -f "$tmp/index" "$tmp/index.lock"; rmdir "$tmp"' EXIT
    export GIT_INDEX_FILE="$tmp/index"
    git -C "$src" read-tree "$revision"
    git -C "$src" apply --cached "$patch"
    git -C "$src" write-tree
)
[[ "$(git -C "$src" rev-parse HEAD)" == "$revision" ]]
[[ "$(git -C "$src" write-tree)" == "$expected" ]]
git -C "$src" diff --quiet
[[ -z "$(git -C "$src" ls-files --others)" ]]
cmake -G Ninja -S "$src" -B "$root/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DGGML_NATIVE=OFF -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
    -DGGML_CCACHE=OFF -DGGML_OPENMP=OFF -DGGML_RPC=OFF -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_LLGUIDANCE=OFF \
    -DBUILD_SHARED_LIBS=OFF
cmake --build "$root/build" --parallel 3 --target llama-server
server="$root/build/bin/llama-server"
lipo -verify_arch arm64 "$server"
otool -L "$server" | awk 'NR > 1 && $1 !~ /^\/(System\/Library|usr\/lib)\// {print; exit 1}'
xcrun vtool -show-build "$server" | grep -Eq 'minos 15\.0$'
{
    printf '\n\n## Majorana runtime\n\n%s @ %s\n' "$origin" "$revision"
    printf '\nMei modifies the helper for bounded prompt reuse and shared Metal reads. Patch SHA-256 %s\n' "$digest"
    for file in LICENSE licenses/LICENSE-jsonhpp vendor/cpp-httplib/LICENSE \
        vendor/hash/rotate-bits/LICENSE.md vendor/hash/sha256/LICENSE vendor/hash/xxhash/LICENSE; do
        printf '\n### %s\n\n' "$file"
        git -C "$src" show "$revision:$file"
    done
} > "$root/NOTICE.md"
install -m 755 "$server" "$out/mei-majorana"
install -m 644 "$root/NOTICE.md" "$out/mei-majorana.NOTICE.md"
(cd "$out" && shasum -a 256 mei-majorana mei-majorana.NOTICE.md > mei-majorana.sha256)
