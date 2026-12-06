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

## Far-value codec oracle (P8/P9 preliminary fixture only)

`python3 -B -m unittest -v test_far_codec` tests scalar Q4_0, packing a 50-byte u3 far head **from** the 72-byte Q4_0 far value, and expanding it back to Q4_0. Based on the [published formula](https://github.com/godspede/inkling-llama-hive/blob/6feb01bb0d63895b46fc85c0540e3a177820a7c5/results/asym-far-v.md). With native BF16 keys a 128-channel far K+V head costs 256+72 vs 256+50 bytes; with Q4_0 keys it costs 72+72 vs 72+50. Neither estimate includes index, slab or near tail. These are unit tests, not evidence that compressing actual Inkling values preserves retrieval. No spill reader, key rotation, file-format compatibility, throughput or held-out claim.

## Exact selector (P2–P4)

After B0 and the focused backend tests, invoke `selector_trial.py --stage shadow` with
`--baseline` pointing to B0, `--binary` to the actual candidate, and the same
`--harness`, `--checkpoint` and a new `--output`. The runner hashes the real
executable and library separately from the launch shim. It requires activation,
no logged ranking mismatch and the same completion, finish, cache and byte
accounting as released CPU. A passing run emits `shadow-pass.json`. Only then use
`--stage balanced --shadow <shadow-output>` with a new output directory. It
compares CPU/Metal then Metal/CPU on the **same** candidate executable. Cold
rows are retained but excluded from the warm speed calculation. A positive
screen alone is not R1/R2 qualification.

## D1 sidecar preflight (metadata only)

`python3 -B draft_preflight.py TARGET_DIR SIDECAR_CONFIG SAFETENSORS` checks the released target/tokenizer and the pinned BF16 donor’s entire tensor layout; `SAFETENSORS` can also be its decoded header JSON. `draft-preflight.json` is the actual **header-only** result. It does not authenticate tensor contents or execute any downloaded code. The fork’s `sglang_inkling_dflash2.py` at the pinned revision specifies post-residual target visits 5, 23, 41, **post-final-norm** 48, and softcapping **after** selector correction. The target has 201024 storage rows but only 200058 valid IDs. A loader that accepts the shapes while silently applying before-correction softcap or proposing padded IDs is not compatible. D1 still requires weight identity and independent numeric vectors, loaded-proposal parity and measured draft KV rollover. Do not enable this sidecar on the basis of metadata.

## C1 cold cartridge oracle

With `transformers`, `jinja2`, and the B0 tokenizer installed, run `python cartridge_oracle.py prepare TARGET_DIR NEW_DIR`. The four real-Q4-tokenizer prompt hashes and lengths are in `cartridge-prompts.json`. For each generated directory run the backend `InklingFullWeightProbeTests/testPinnedFullWeightLogitDump` in its **own cold, supervised process**, with `VMLX_INKLING_FULL_PROBE=1`, `VMLX_INKLING_PROBE_MODEL=TARGET_DIR`, `VMLX_INKLING_PROBE_TOKENS=<case>/ids.json`, `VMLX_INKLING_PROBE_OUTPUT=<case>/raw`, and `BENCH_ADMITTED_CONFIG_SHA256` set to the verified config hash. No prefix snapshot. `python cartridge_oracle.py grade TARGET_DIR NEW_DIR` requires the self-contained raw answer, completion IDs, all 48 visit offsets and eight numeric dumps for every case. The token fixture alone is not a pass. If any raw answer fails, do not interpret a mounted run as a relocation result.

### B0 result (0.27.0, M1 Max)

`release-control-result.json` records the immutable receipt hashes, observed page modes, resident/over-cap probe receipts, one entry and one measured request per length and policy. Both modes passed all four long requests. The 49K entry *extends a cached 36K prefix*; it is not raw cold ingestion from zero. These paired artifacts qualify replay of the release control, not a candidate or a speed claim. Candidate promotion requires the separate tests, shadow and balanced trials above.

Full-weight D1 intake: `draft-weight-identity.json` verifies the 989,975,616-byte file against the pinned donor LFS SHA-256, unlike the header-only receipt. No model code is executed; this does not establish numerical parity.

`cold_probe.py --checkpoint Q4 --bundle Inkling2FocusedTests.xctest --guard guard_native.py --output NEW_DIR` automates C1. Use a bundle built with `InklingFullWeightProbeTests.swift`, not the selector-only test bundle. It rehashes the complete checkpoint before admitting it, clears unrelated runtime switches, requires one executed native test per fresh process and leaves raw logits and resource journals alongside the grade. A guard interruption stops the arm; it is not an attribution verdict.

### Follow-up results

For P5, run `selector_trial.py --stage gather-smoke` with the same arguments as shadow and a fresh output directory. It requires a real slab activation, CPU page selection and control parity. `gather-balanced` requires a successful `gather-pass.json` for the same binary and library. This campaign stopped at the warm screening gate: the balanced gather trial was **not run**. See [the decision record](../../../docs/benchmarks/INKLING-FRONTIER-M1.md).

C1 now keeps all greedy IDs up to the pinned end-sampling token or a 256-token ceiling, and the first eight logit vectors. Only a **completed visible text message** is graded. Do not count a word seen in hidden reasoning, a tool message or a truncated answer.
