# S1 and S2 · Inkling LoopCD-Hidden

The historical Mei 0.18.0 launcher built source `56a654d54dbf8cae29325c725a2e75572e308dda` with backend `c2d0cfa9725d4bdd77d83f48815bd4ff65a288b2`. Its patch and full model manifest are copied here byte for byte. Historical raw-logit zero parity covered 16 vectors. At 0.2, the old short executable and factual holdouts showed no gain. A subsequent four-task high-budget Pi cohort passed 3/4 at 0.2 and 2/4 stock. Temporal overlay reproduced in reverse order, and stock was faster on the two shared successes. The archived reports are at `/Volumes/Expansion/mei-loopcd-gYnk6wpe/evidence/report.md` and `/Volumes/Expansion/pi-coding-runs/v2-high-budget-fixed-20261126-b5034285`. These measurements precede 0.27.0.

The release-local patch targets backend `fa6b65e4c331480aabc2267b7beb6e82145be6eb` and keeps the release model's throwing layer calls and visit indexing. It retains the pass-1 residual and computes `h3 + ω * (h3 - h1)` in FP32 before the first exit layer, then restores the original dtype. Zero does not retain pass 1 or perform guidance arithmetic. The strength is fixed per experimental process. The published baseline is identified by the campaign B0 hashes and comes from the source snapshot `c05daa3461779b5e20f9155b5e07a34f34103dc7`.

From the campaign root, use a fresh scratch directory for each build and fresh output directories for each trial.

```sh
lane=mei/scripts/experiments/inkling-frontier/steering
/usr/bin/timeout 7200 python3 "$lane/../exclusive_host.py" bash "$lane/build.sh" > steering-build.log 2>&1
bash "$lane/run.sh" > steering-run.log 2>&1
python3 "$lane/report.py" "$PWD"
```

All arms use the same verified checkpoint at 32,768 context, greedy sampling, one active generation and cache mode off. The held-out screen covers one problem per category. Coding permits 16,384 output tokens with high reasoning effort. Run `grade_code.py` with the benchmark venv Python and a private campaign `TMPDIR` against each `steering-live-*/code.json`. Its assertions cover overlap, boundaries, generators and large coordinates. Grade prose for consistent viewpoint, distinct schedules and evidence for the resolution alongside the reported word count and sentence repetition. Verify the math derivation as well as the expected final line. The native tool probe checks arguments and sends a synthetic platform result for the completion. For parity compare choices and usage after dropping generated tool-call IDs. API equality does not establish exact logits. The fixed-order screen's single latency per prompt and full-process peak footprint are descriptive. A performance claim needs warm repetitions and reversed order.

S1 requires usable current-release evidence across strengths before S2. Request-scoped steering, draft acceptance, rollback and mounting remain gated by that result and the respective draft and cartridge dependencies.
