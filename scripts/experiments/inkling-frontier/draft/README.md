# Inkling DFlash2 research receipt

Backend patch base is the Mei 0.27 campaign pin `fa6b65e4c331480aabc2267b7beb6e82145be6eb`. The loader input is the campaign copy of `incoai/Inkling-2-Mini-DFlash2@4f9088ea66c21f2b99ed657d1941c306b03e84d2`, SHA-256 `217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee`, with 81 BF16 tensors and 989,966,848 payload bytes. The parent campaign's weight identity receipt pins those bytes.

| ID | Evidence and decision |
| --- | --- |
| D1 | **Partial.** The patch adds an explicit capture path for post-residual visits 5, 23 and 41 and the final norm at 48. It exposes the raw draft head cropped to 200,058 IDs, honors the declared selector softcap order, and bounds retained context at 2,047 rows for a 2,048-token SWA. Independent CPU vectors use the actual three sidecar selector tensors with controlled synthetic hidden states and unary logits. A guarded native attempt timed out waiting for the host reservation. Loaded backbone, target tap parity, native proposal parity, timing and physical allocation measurements remain open. |
| D2 | **Blocked at the D1 gate.** The scalar wrap fixture computes a concrete loss under cursor-only rollback. Rejection restores offset 2,047 and cursor 0 with row 2,047 still occupying slot 0, where row 0 is required. Native transaction and next-logit fixtures remain open. |
| D3 | **Blocked by D2 and the reviewed backend pin.** The capture method has no serving hookup. |
| D4 | **Blocked by D3.** BF16 selector tensor arithmetic is measured on synthetic inputs only. No Q4-body or microbatch timing result. |
| D5 | **Blocked by D2 and selector qualification.** No sparse-policy parity result. |
| F2 | **Blocked by D2.** No fused speculative K/V convolution result. |
| F3 | **Blocked by D3.** No Metal submission or request-latency result. |

The first selector divergence is at zero-based proposal position 2 with predecessor 30. Post-correction scores are 27.955003 for token 30 and 27.951985 for token 3. Pre-correction scores are 28.023666 and 28.189885, respectively. All seven unmasked choices land in the padded vocabulary. The fixture isolates arithmetic order and candidate eligibility. Its values do not predict the real checkpoint's acceptance rate.

The scalar window receipt compares effective context positions at all eight proposal queries across six appends, including full wrap and truncation of a 2,048-token input chunk. The five-layer BF16 K/V shape reaches 41,922,560 logical payload bytes. Generic intermediate cache widths reach 2,054 for an eight-row append and 4,093 for the long chunk. Contiguous retained tensors in the patch enforce a shape bound. Peak native allocator use still needs measurement.

## Reproduction

Run from the campaign root. The selector receipt used NumPy 2.5.2 in the existing benchmark environment. Both Python oracles are CPU-only.

```bash
lane=mei/scripts/experiments/inkling-frontier/draft
/Users/tijs/projects/local-model-bench/.venv/bin/python -B "$lane/selector_oracle.py" sidecar.safetensors
python3 -B "$lane/window_oracle.py"
git -C backend apply --check "../$lane/backend.patch"
bash "$lane/run-native.sh" /Volumes/Expansion/mei-inkling-custom/pulled-q4
```

The native runner uses a private campaign directory and a time limit that includes host reservation. Its XCTest would verify native capture parity against ordinary forward, assert capped vocabulary geometry and export a real proposal with intermediate tensors. Independent end-to-end proposal and tap vectors from the reference runtime are still required for D1. The patch passed applicability checking. It has no completed Swift compiler or native execution receipt.

### Independent real-weight reference

[The guarded Python MLX result](target-reference-result.json) records the Q4 target anchor, seven trained-sidecar proposals in each embedding convention, and the digest of the full incoming/outgoing visit taps, draft hidden states and unary logits. Peak MLX memory was 18,685,952,140 bytes. This replaces the earlier synthetic-only reference limitation. The contract chosen **before** the trial is the raw embedding table and outgoing visits; using normalized inputs produced different proposals. Compare the native probe with `compare_proposal.py NATIVE.safetensors reference.safetensors output.json`. One reference block is not serving or rollback qualification.

### Guarded native build and pressure stop

The clean release-based native XCTest **built** and entered `testRealProposal`. After 100.29 seconds the unchanged host guard killed it for sustained warning pressure. No proposal file was produced: this is a resource stop, **not** a numerical mismatch. See [guard receipt](native-pressure-result.json). For diagnosis the next probe materializes target capture, checks the ordinary forward and releases its cache **before** loading the BF16 sidecar. It retains the full target, same weights, same reference and same pressure/swap limits. A diagnostic retry cannot qualify real serving.

### Final native disposition

The [sequential co-resident retry](native-sequential-pressure.json) passed ordinary target-forward comparison but stopped under pressure during sidecar loading. Separately, `DRAFT_PROBE_VOCAB_ONLY=1` retains the *actual* Q4 input and output modules and asserts that they agree with the intact model before releasing the Core and evaluating the BF16 sidecar. This [real proposal comparison](native-vocab-only-result.json) failed the frozen contract: the first proposal matched; six of seven did not. The frozen raw-table reference and tolerance did not change. The earliest measured discrepant visit was 23; visit 5 was bit-identical. Do not treat either split execution or a passed XCTest tensor-export check as a deployable co-resident drafter.
