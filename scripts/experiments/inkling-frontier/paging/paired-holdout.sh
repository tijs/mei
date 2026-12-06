#!/bin/bash
# Keep the released 24-page selection as the comparison arm in every cohort.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../../../.."
root=$PWD
harness=/Volumes/Expansion/mei-inkling-ssd-default-evidence
checkpoint=/Volumes/Expansion/mei-inkling-custom/pulled-q4
released=/Volumes/Expansion/mei-inkling-campaign-20261206/published/mei-0.27.0-macos-arm64/bin/mei
py=$HOME/projects/local-model-bench/.venv/bin/python
out=$root/paging-private/holdout
python3 -B "$here/smoke_gate.py" "$root/paging-private/int8"
# Never overwrite evidence or continue a previous partial cohort by accident.
mkdir "$out"
mkdir "$out/bin"
PYTHONPATH="$here" "$py" -B -c 'from index_timing import launcher; from pathlib import Path; import sys; print(launcher(Path(sys.argv[1]), "int8"), end="")' \
    "$root/paging-private/build/release/mei" > "$out/bin/mei"
chmod 755 "$out/bin/mei"
ln -sf "$root/paging-private/build/release/mlx.metallib" "$out/bin/mlx.metallib"
"$py" -B "$here/holdout_gate.py" verify "$root" "$released" "$harness" "$checkpoint"
control=()
candidate=()
for cohort in 1 2 3 workflows; do
    arms=(control candidate)
    evidence=requests.jsonl
    case "$cohort" in
        1) fixtures=(--holdout-dossiers "$harness"/holdout-fixtures-v2/dossier-0{0,1,2,3}.json) ;;
        2) arms=(candidate control)
           fixtures=(--holdout-dossiers "$harness"/holdout-fixtures-v2/dossier-0{4,5,6,7,8}.json) ;;
        3) fixtures=(--holdout-dossiers "$harness"/holdout-fixtures-v2/dossier-{09,10,11,12,13}.json) ;;
        workflows) arms=(candidate control)
                   fixtures=(--workflows "$harness"/workflow-fixtures-v3/*.json)
                   evidence=workflows.jsonl ;;
    esac
    for arm in "${arms[@]}"; do
        binary=$released
        if [[ $arm = candidate ]]; then binary=$out/bin/mei; fi
        spill=$(mktemp -d /private/tmp/mei-paging-holdout.XXXXXXXX)
        trap 'rmdir "$spill"' EXIT
        python3 -B "$here/../exclusive_host.py" python3 -B "$here/deadline.py" 10800 \
            "$py" -B "$harness/qualify_nested.py" --pages 24 --named \
            --binary "$binary" --checkpoint "$checkpoint" --spill-base "$spill" \
            --policy-receipt "$harness/frozen-policy-24.json" \
            "${fixtures[@]}" --out "$out/$cohort-$arm"
        "$py" -B "$here/holdout_gate.py" check "$out/$cohort-$arm" "$arm" > "$out/$cohort-$arm/activation.json"
        rmdir "$spill"
        trap - EXIT
    done
    control+=("$out/$cohort-control/$evidence")
    candidate+=("$out/$cohort-candidate/$evidence")
    "$py" -B "$harness/compare_pairs.py" --holdout --control "${control[@]}" \
        --candidate "${candidate[@]}" > "$out/paired-$cohort.json"
    jq -e '(.critical_losses | length) == 0' "$out/paired-$cohort.json" >/dev/null
done
jq -e '.baseline_passing_retrieval_units >= 60 and .unit_lower_bound > -0.05' \
    "$out/paired-workflows.json" >/dev/null
