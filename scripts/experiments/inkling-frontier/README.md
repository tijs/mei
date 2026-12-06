# Inkling frontier qualification (research, no serving defaults)

## Release control

`control.py` uses Python 3.11+ and the tokenizers dependency of the reference Mac's benchmark venv. Start with no Mei, build, download or CoCore job. `--output` must not exist. The cold spill directory is private on the startup disk, cleaned per arm. Replay the pinned 0.24 nested-history harness with the **0.27.0** package:

```bash
~/projects/local-model-bench/.venv/bin/python control.py \
  --binary /Volumes/Expansion/mei-inkling-campaign-20261206/published/mei-0.27.0-macos-arm64/bin/mei \
  --checkpoint /Volumes/Expansion/mei-inkling-custom/pulled-q4 \
  --harness /Volumes/Expansion/mei-inkling-ssd-default-evidence \
  --output /Volumes/Expansion/mei-frontier-20261206/b0-live
```

This is the guard/control smoke (two resident requests, over-cap rejection, two nested long prompts with cold entry and one warm repetition each), **not** promotion timing. `requests.jsonl`, `resources.jsonl`, `probes.json`, `run.json`, `startup.json` and `host-end.json` are per-arm receipts. `control.json` freezes the prompt hashes and the historical driver hashes actually used. Do not mix pregenerated 0.24 results with 0.27 samples. Later speed trials need balanced launches, ten warm measurements, activation and the full held-out evaluation in the plan.

## Q1: published checkpoint is not a BF16 Core donor

`python3 audit_donor.py PUBLISHER_SAFETENSORS CONVERTED_CONFIG --inventory NEW_JSON` inventories all tensor payloads without loading the model. The checked-in `publisher-audit.json` was obtained from `thinkingmachines/Inkling-2-Mini@6e7c8248f75265bdd4fbab5273304243b5d8c2cb` (Apache-2.0, staged conversion records source SHA-256 `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`). All 24 Core expert matrices are packed U8 with separate FP8 scales. The vocab and attention BF16 arrays don't make the expert matrices BF16. **No Q2/Q3 build from this donor.** A verified higher-precision source, tokenizer-matched oracle logits and separate calibration/holdout IDs are still required. This is a result about the inspected donor, not a claim that no other donor exists.
