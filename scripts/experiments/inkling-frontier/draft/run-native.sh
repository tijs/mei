#!/bin/bash
set -euo pipefail

lane=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$lane/../../../../.." && pwd)
model=${1:?pass the vocabulary-Q4 checkpoint path}
if [[ ${DRAFT_EXCLUSIVE_HOST:-} != 1 ]]; then
    exec /usr/bin/timeout -k 15 1800 python3 "$lane/../exclusive_host.py" \
        env DRAFT_EXCLUSIVE_HOST=1 bash "$0" "$model"
fi
umask 077
scratch=$(mktemp -d "$root/draft-native.XXXXXXXX")
echo "Native receipt directory $scratch"
mkdir "$scratch/backend" "$scratch/sidecar"
rsync -a --exclude=.git "$root/test-backend/" "$scratch/backend/"
pin=fa6b65e4c331480aabc2267b7beb6e82145be6eb
for file in Libraries/MLXLMCommon/KVCache.swift \
    Libraries/MLXLMCommon/SpecDec/DFlash2DraftModel.swift \
    Libraries/MLXLLM/Models/Inkling2Loop.swift; do
    git -C "$root/backend" show "$pin:$file" > "$scratch/backend/$file"
done
cp "$lane/InklingDFlashProbeTests.swift" "$scratch/backend/Tests/Inkling2FocusedTests/"
cp "$root/sidecar-config.json" "$scratch/sidecar/config.json"
ln "$root/sidecar.safetensors" "$scratch/sidecar/model.safetensors"
cd "$scratch/backend"
patch -s -p1 < "$lane/backend.patch"
python3 - <<'PY'
from pathlib import Path
import re
p = Path("Package.swift")
s, n = re.subn(r'test.sources = \[[^\n]*?\]', 'test.sources = ["InklingDFlashProbeTests.swift"]', p.read_text())
assert n == 1
p.write_text(s)
PY
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
export VMLX_DFLASH2_NO_DRAFT_QUANT=1 DRAFT_PROBE_MODEL="$model"
export DRAFT_PROBE_SIDECAR="$scratch/sidecar" DRAFT_PROBE_OUTPUT="$scratch/proposal.safetensors"
swift test -c release -j 2 -Xswiftc -enable-testing --scratch-path "$scratch/build" \
    --filter InklingDFlashProbeTests 2>&1 | tee "$scratch/native.log"
