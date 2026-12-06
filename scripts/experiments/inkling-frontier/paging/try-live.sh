#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../../../.."
root=$PWD
mode=${1:?int8 or capture}
label=${2:-$mode}
[[ $label =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]
py=$HOME/projects/local-model-bench/.venv/bin/python
exec python3 -B "$here/../exclusive_host.py" python3 -B "$here/deadline.py" 1800 \
    "$py" -B "$here/live.py" --mode "$mode" \
    --binary "$root/paging-private/build/release/mei" \
    --checkpoint /Volumes/Expansion/mei-inkling-custom/pulled-q4 \
    --harness /Volumes/Expansion/mei-inkling-ssd-default-evidence \
    --baseline "$root/b0-live/pages-24" --output "$root/paging-private/$label"
