#!/usr/bin/env bash
# Stage one of the supported bundles through the same pinned download as mei setup.
#
# Use the host's benchmark model store when configured. Otherwise retain the
# isolated per-user default.
# Never uses the benchmark ports, logs, or venvs of other engines.
set -euo pipefail

MODEL_ID="${MEI_MODEL_ID:-Tostibrown/Groot-19B-A3B-261023-rco-role-4.5bpw-textonly}"
MODEL_ROOT="${MEI_MODEL_ROOT:-}"
HOST_STORE="${LOCAL_MODEL_BENCH_MODEL_ROOT-}"
FALLBACK_ROOT="$HOME/.cache/mei/models"
DEFAULT_ROOT="${MODEL_ROOT:-$FALLBACK_ROOT}"
HF_TOKEN_SOURCE="${MEI_HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat <<EOF
Usage: stage_model.sh [--model-id ID] [--model-root DIR]

Downloads the model (default $MODEL_ID) into the isolated Mei model root
(default ${DEFAULT_ROOT:-$FALLBACK_ROOT}) using the Hugging Face credentials.
ID may be a Mei profile or its repository name. Set MEI_BINARY to use a specific Mei build.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-id) MODEL_ID="${2:?}"; shift 2 ;;
    --model-root) MODEL_ROOT="${2:?}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "FATAL: unknown option $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$MODEL_ROOT" ]]; then
  if [[ -n "${LOCAL_MODEL_BENCH_MODEL_ROOT+x}" ]]; then
    [[ "$HOST_STORE" == /* && "$HOST_STORE" != *$'\n'* && -d "$HOST_STORE/mei-models" ]] || {
      echo "FATAL: configured Mei model store is unavailable: $HOST_STORE/mei-models" >&2
      exit 1
    }
    if [[ "$HOST_STORE" == /Volumes/* ]]; then
      VOLUME_NAME="${HOST_STORE#/Volumes/}"
      MOUNT_DIR="/Volumes/${VOLUME_NAME%%/*}"
      [[ "$MOUNT_DIR" != /Volumes/ && "$(stat -f %d "$MOUNT_DIR")" != "$(stat -f %d /Volumes)" ]] || {
        echo "FATAL: configured model volume is not mounted: $MOUNT_DIR" >&2
        exit 1
      }
    fi
    MODEL_ROOT="$HOST_STORE/mei-models"
  else
    MODEL_ROOT="$FALLBACK_ROOT"
  fi
fi
# Resolve the directory using the release manifest. Delegate revision,
# file selection and verification to Mei, including text-only Qwen4.
selection="$(python3 - "$REPO/configs/model-lineup.json" "$MODEL_ID" <<'PYEOF'
import json
import sys
from pathlib import Path

for model in json.loads(Path(sys.argv[1]).read_text())["models"]:
    if sys.argv[2] in (model["id"], model["hf_repository"]):
        print(model["id"], Path(model["local_staged_path"]).name)
        break
else:
    sys.exit("Unknown Mei model. Run mei setup to see supported models.")
PYEOF
)"
read -r profile folder <<< "$selection"
binary="${MEI_BINARY:-$REPO/.build/release/mei}"
if [[ -z "${MEI_BINARY:-}" && ! -x "$binary" ]]; then binary=mei; fi
if [[ -n "${MEI_HF_TOKEN_FILE:-}" ]]; then
  HF_TOKEN="$(cat "$HF_TOKEN_SOURCE")"
  export HF_TOKEN
fi
exec "$binary" pull "$profile" --dest "$MODEL_ROOT/$folder"
