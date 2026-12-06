# Steering lane decision record

## S1 · Release port built

SwiftPM release build completed in 606.23 seconds. The candidate binary SHA-256 is `fa6d43336d4d53b513b1d4c235147f1c3d66fb9b5e077b364f39b0a7037ed6b4`. Its Metal library matched the B0 package SHA-256. Full build log and checksums are in `steering-build.log` and `steering-build/artifacts.sha256` under the campaign root. The archived 0.18.0 stock and zero logits were independently verified byte-identical across 16 vectors, and positive 0.1 changed all 16. See `historical-parity.json`.

The first stock attempt verified the entire checkpoint and the B0 binary and library, then exited before model launch when the guard could not find `sysctl`. Its preserved directory is `steering-live-stock-guard-path-error`. The launcher now includes the macOS administrative binary directories. Subsequent initial admission attempts encountered a compiler process and produced no quality measurements. The runner retries that specific host rejection with a bounded delay. Code-grader smoke receipts under `steering-grader-smoke` distinguish a correct reference solution from an intentionally incorrect solution.

## S2 · Gate pending

Request-scoped steering is deferred pending S1 and the independent draft and mount dependencies. The release port exposes only a per-process experiment setting.

## S1 · Published stock control

The guarded stock retry verified the four weight shards, ran all probes and exited cleanly on harness termination. The stock math result was correct (640 in 33.2 s). The coding request reached the 16,384-token ceiling in 950.7 s with empty answer text and failed. The 1,071-word prose probe completed in 140.3 s with a consistent first-person viewpoint, three distinct schedules and an evidence-based choice. The native tool emitted the expected station and train arguments and used the synthetic platform result successfully. Peak sampled physical footprint was 19.29 GiB, with normal pressure and stable swap. Raw receipts are under `steering-live-stock` in the campaign root.

## S1 · Strength-zero parity in progress

The rebuilt binary with strength 0 matched the published stock math response exactly after comparing the response choices and token counts. The zero arm took 33.1 s versus 33.2 s stock. The other zero fixtures and both positive strengths must finish before assessing the calibration. The active runner serializes them under the campaign host lock. It writes `steering-live-0`, `steering-live-0.15`, and `steering-live-0.2`, plus `steering-run-final.log`.
