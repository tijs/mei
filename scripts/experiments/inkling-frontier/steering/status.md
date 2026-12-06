# Steering lane decision record

## S1 · Release port built

SwiftPM release build completed in 606.23 seconds. The candidate binary SHA-256 is `fa6d43336d4d53b513b1d4c235147f1c3d66fb9b5e077b364f39b0a7037ed6b4`. Its Metal library matched the B0 package SHA-256. Full build log and checksums are in `steering-build.log` and `steering-build/artifacts.sha256` under the campaign root. The archived 0.18.0 stock and zero logits were independently verified byte-identical across 16 vectors, and positive 0.1 changed all 16. See `historical-parity.json`.

The first stock attempt verified the entire checkpoint and the B0 binary and library, then exited before model launch when the guard could not find `sysctl`. Its preserved directory is `steering-live-stock-guard-path-error`. The launcher now includes the macOS administrative binary directories. Subsequent initial admission attempts encountered a compiler process and produced no quality measurements. The runner retries that specific host rejection with a bounded delay. Code-grader smoke receipts under `steering-grader-smoke` distinguish a correct reference solution from an intentionally incorrect solution.

## S2 · Gate pending

Request-scoped steering is deferred pending S1 and the independent draft and mount dependencies. The release port exposes only a per-process experiment setting.
