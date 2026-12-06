#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../../../.."
root=$PWD
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cd paging-private/mei
swift build -c release -j 2 --scratch-path "$root/paging-private/build"
MEI_VMLX_CHECKOUT="$root/paging-private/vmlx-swift" \
MEI_METALLIB_BUILD_DIR="$root/paging-private/build/release" \
bash scripts/prepare_metallib.sh "$root/paging-private/build/release"
