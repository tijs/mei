# Inkling frontier expert projection and donor

## Q1–Q4

The [publisher's pinned Mini card](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/README.md) describes one ~20 GB mixed NVFP4/MXFP8 checkpoint. The publisher catalog and Mini refs are captured alongside this note. The Small and Small-MXFP8 artifacts use the separate Inkling 2 Small architecture. The campaign's publisher-header audit found 24 U8 packed expert matrices across Core layers 6–17. The publisher links to [ggml-org's GGUF export](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF), whose card explicitly says its BF16 expert weights are upcasts of the shipped NVFP4/MXFP8 weights.

The publisher catalog identifies the Mini release as Apache-2.0. The pinned tree lists one main weights file (19,526,019,168 bytes) and one MTP file (635,801,416 bytes). The main weights' LFS SHA-256 `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1` matches the source recorded in the release Q4 conversion manifest at its older source revision `6e7c8248f75265bdd4fbab5273304243b5d8c2cb`. The current publisher tokenizer LFS hash and locally hashed release tokenizer also match, at `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6`. The publisher tree is saved in `publisher-tree.json`.

Q1 remains blocked on a genuine compatible higher-precision Core checkpoint and an independently verified logit oracle. Q2, Q3 and Q4 remain gated by Q1. The released Q4 vocabulary bundle retains the publisher's packed expert layouts. Its vocabulary quantization cannot establish a higher-precision donor.

Catalog and refs can be reproduced with:

```bash
curl -fsS 'https://huggingface.co/api/models?author=thinkingmachines&search=Inkling-2&full=true' |
  jq '[.[]|{id,sha,safetensors,tags}]'
curl -fsS 'https://huggingface.co/api/models/thinkingmachines/Inkling-2-Mini/refs'
```

## F1

This probe compares the existing native gather and sort/gather/unsort paths. It takes packed experts from the released vocabulary-Q4 bundle, using gate and down projection at physical layer 6 (NVFP4, group 16, per-expert outer scale) and layer 20 (MXFP8, group 32). Input and output widths are 2304 and 1152, in both directions. Each token routes to eight distinct experts. Across widths 1–8, the route groups have varying lengths and overlap. The fixtures are synthetic activations on actual packed weights.

The release MLX submodule is `74a2cd5251769f134010909cc41c0cc05f8c38db`. Its Metal gather dispatcher already specializes fast aligned qmv with an 8-row output group and a packed K alignment of 512 for 4 bit and 256 for 8 bit. NVFP4 therefore uses tail-capable qmv in both directions, and MXFP8 uses the aligned path for K=2304 and the tail path for K=1152. Right-sorted grouped qmm additionally requires at least 16 routes and integer routes/experts ≥4. A compact 16-expert fixture reaches that gate at width 8. The actual 128-expert table cannot reach it at widths 1–8 with eight routes per token. This limits the applicability of the compact fixture's timings.

The CPU scalar probe uses the first 16 experts. It compares FP64 groupwise packed dot products to elementwise decoded FP64 dot products. It evaluated 1,280 rows, including the first and last output rows and the 31/32 boundary. Both routes through the arithmetic agreed exactly and rounded identically to BF16. Extracted fixture SHA-256 values are `314367fa700bff2a971bbcbb604847b8f4ecaa4b4120f56ad7a1741b88609112` (layer 6) and `266fa651bfb40e618b218fe289910cda83ddba7f10ce81a948cb776d33f685d8` (layer 20).

From the campaign root:

```bash
lane=mei/scripts/experiments/inkling-frontier/expert
scratch=$(mktemp -d "$PWD/expert-scalar.XXXXXX")
python3 "$lane/extract.py" /Volumes/Expansion/mei-inkling-custom/pulled-q4 "$scratch"
python3 "$lane/scalar.py" "$scratch"
timeout 1200 python3 "$(dirname "$lane")/exclusive_host.py" timeout 180 bash "$lane/run.sh"
```

The Metal probe links the campaign test archive and uses the release metallib with SHA-256 `56289ad54445d717bce56d7b964927dc092b5face4428db7881ab8f1ad5269cc`. It compares the full 128-expert dispatcher shape and a secondary 16-expert grouped-path probe against dequantized FP32 gather matmul rounded to BF16. It times end-to-end projection evaluation with a host clock, pre-warms both paths and alternates their timing order. Full-request speed and capability gating require separate qualification before any integration.

### Admission result

Two attempts ended with exit 124 while the exclusive host lock was held by other campaign work. The runner prints its scratch directory immediately after admission. Neither attempt produced that line, compiler output or any GPU sample. The CPU evidence stands. F1 remains open for Metal parity and timings, with full-request profiling pending standalone results.

The later admitted [M1 Max receipt](metal-result.json) supersedes the admission-only result. On the full 128-expert table all 32 projection/width cases were finite and the sorted outputs equaled the unsorted outputs on these inputs. Sorting was faster in 7/32 cases, with median time reduction -2.57% (negative means slower). This does not justify a blanket dispatch change; timings do not establish end-to-end benefit. The compact 16-expert width-eight control reached a different dispatch path and did not have exact parity.
