#!/bin/bash
# Continue the live campaign, not just its build. A failed gate never enables a model.
set -euo pipefail
umask 077
lane=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$lane/../../../../.." && pwd)
work=$root/paging-private
py=$HOME/projects/local-model-bench/.venv/bin/python
[[ ! -e "$work/followup" ]] || { echo 'Existing followup: inspect it rather than overwriting receipts' >&2; exit 1; }
mkdir "$work/followup"
# Independent lanes: a failed file capture must not cancel an eligible index trial.
status=0
if [[ -s "$work/capture/numeric-sha256.json" ]]; then
  python3 -B "$lane/../exclusive_host.py" "$py" -B "$lane/file_trial.py" "$work/capture" "$work/followup/far-file.json" || status=1
else
  echo 'P8/P9: no authenticated numeric capture' >&2; status=1
fi
if [[ -s "$work/int8/summary.json" ]] && "$py" -B "$lane/smoke_gate.py" "$work/int8" > "$work/followup/smoke.json"; then
  if bash "$lane/paired-holdout.sh" > "$work/followup/holdout.log" 2>&1; then
    python3 -B "$lane/../exclusive_host.py" "$py" -B "$lane/index_timing.py" "$root" "$work/followup/timing" > "$work/followup/timing.log" 2>&1 || status=1
  else
    echo 'P6: holdout stopped; timing not admitted' >&2; status=1
  fi
else
  echo 'P6: smoke not accepted; holdout unopened' >&2; status=1
fi
printf 'Followup exit %s. These are research gates, not release approval.\n' "$status"
exit "$status"
