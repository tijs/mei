#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../../../.."
mkdir -p paging-private/scalar
cat "$here/OutwardInt8Bounds.swift" "$here/outward-tests.swift" > paging-private/scalar/main.swift
exec python3 -B "$here/../exclusive_host.py" python3 -B "$here/deadline.py" 120 \
    env DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
    /usr/bin/swift paging-private/scalar/main.swift
