#!/bin/bash
set -euo pipefail
umask 077
lane="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$lane/../../../../.." && pwd)"
published=/Volumes/Expansion/mei-inkling-campaign-20261206/published/mei-0.27.0-macos-arm64/bin
python="$HOME/projects/local-model-bench/.venv/bin/python"
port=18672
for arm in stock 0 0.15 0.2; do
    binary="$root/steering-build/mei"
    if [[ "$arm" = stock ]]; then binary="$published/mei"; fi
    if ! /usr/bin/timeout -k 60 8000 python3 "$lane/../exclusive_host.py" \
      "$python" -B "$lane/trial.py" "$arm" "$binary" "$root/steering-live-${arm}" --port "$port"; then
        echo "LoopCD arm failed: $arm" >&2
    fi
    port=$((port + 1))
done
