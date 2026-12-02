# Third-party notices

## Flint architecture reference (mlx-vlm)

`Sources/MeiCore/FlintModel.swift` adapts the Flint architecture from
[Blaizzy/mlx-vlm](https://github.com/Blaizzy/mlx-vlm), v0.7.10,
commit `8c061ef516e7f8b584c0d5b64f26b50d5806303b`, principally
`mlx_vlm/models/flint/language.py` and `config.py`. The full Flint directory
(including its wrapper, processor, and README) and repository license were
reviewed before adaptation. Mei uses its own text-only registration, config
validation and bundle/tokenizer loader; it does not execute remote Python.

The reference repository's license at that commit is:

> MIT License
>
> Copyright © 2025 Prince Canuma
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

This notice covers reference source, not model weights. Model artifacts have
separate licenses and admission requirements; no weights are distributed here.

## JANGH projection/Hadamard reference

The JANGHProjectionKernel in Sources/MeiCore is adapted from osaurus-ai/vmlx-swift
commit 1a084b45d2496002673c11a8d849627a212db03d,
Libraries/MLXLMCommon/JANGHProjectionKernel.swift (MIT).

MIT License

Copyright (c) 2023 ml-explore

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Retained Rapid-MLX kernel adaptations

The pinned vmlx-swift dependency retains selected gated kernels adapted from
[Rapid-MLX commit 7d2b20c](https://github.com/raullenchai/Rapid-MLX/tree/7d2b20c7f7fe4707f0690d3dd720be0b7b4f7725),
under Apache-2.0.

- `ExperimentalBlockedGDN.swift` adapts Rapid-MLX’s [GDN prefill](https://github.com/raullenchai/Rapid-MLX/blob/7d2b20c7f7fe4707f0690d3dd720be0b7b4f7725/rapid_mlx/gdn_prefill.py) and credits oMLX for the blocked-prefill design.
- `ExperimentalFusedGDN.swift` adapts Rapid-MLX’s [fused GDN decode](https://github.com/raullenchai/Rapid-MLX/blob/7d2b20c7f7fe4707f0690d3dd720be0b7b4f7725/rapid_mlx/kernels/qwen4_fused_gdn_decode.py). Its reduction order and precision handling also credit
  [mlx-vlm PR #2105](https://github.com/Neywa-Labs/mlx-vlm/pull/2105),
  Copyright 2025 Prince Canuma, MIT.
- `ExperimentalRouterTail.swift` adapts Rapid-MLX’s [Qwen MoE router](https://github.com/raullenchai/Rapid-MLX/blob/7d2b20c7f7fe4707f0690d3dd720be0b7b4f7725/rapid_mlx/qwen35_moe_router.py).

The blocked recurrence follows vmlx-swift's MIT-licensed `GatedDelta.swift`
(commit `e280bd2b`), whose source comment identifies the MIT-licensed
[mlx-lm gated-delta implementation](https://github.com/ml-explore/mlx-lm/blob/3f9d179fd1c917d4b5bc6ed98a95780bb769a40a/mlx_lm/models/gated_delta.py)
as its reference. This is a historical source link, not a claim that it is the
exact port revision. Source notices are retained in the dependency; the full
Rapid-MLX Apache-2.0 and applicable MIT license texts appear below. This
subset does not incorporate other Rapid-MLX subsystems.


### LICENSE-RAPID-MLX

```text
Rapid-MLX
Copyright 2025-2026 the Rapid-MLX contributors

Licensed under the Apache License, Version 2.0 (the "License"); you may not
use this software except in compliance with the License. The full license
text follows; you may also obtain a copy at
http://www.apache.org/licenses/LICENSE-2.0

Portions of this software originate in other Apache-2.0 and MIT licensed
projects. See the NOTICE file in the root of this repository for the
attribution required by section 4 of the License.

                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.

```

### LICENSE-MLX-VLM-MIT

```text
MIT License

Copyright © 2025 Prince Canuma

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

```

### LICENSE-VMLX-MIT

```text
MIT License

Copyright (c) 2023 ml-explore

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

```


## SenseNova Loop architecture reference

The Mei-pinned `vmlx-swift` dependency contains an experimental Swift/MLX
SenseNova Loop adapter based on OpenSenseNova's
[`modeling_sensenova_loop.py`](https://huggingface.co/sensenova/SenseNova-Loop-9B/blob/329a65f701ba8c48b73c30d0cbaa6f0449733673/modeling_sensenova_loop.py)
(Apache-2.0). The adapter
and Mei's model admission gate are distinct work; no checkpoint weights are
included. The project's [Apache-2.0 license](https://github.com/OpenSenseNova/SenseNova-Loop/blob/7e5f7cd97fc975fef27e9696be9128e386c0dff3/LICENSE)
applies to the referenced source.

## Inkling 2 Mini text port

The vmlx-swift dependency includes the Inkling 2 Mini Swift text port. Its provenance
notes credit the Hugging Face Team (Copyright 2026) for the Apache-2.0 [MLX-VLM Inkling2 source at
`392052b`](https://github.com/Blaizzy/mlx-vlm/tree/392052b4439cf027ab42674d9977f62bb3dfa056/mlx_vlm/models/inkling2)
and the published Apache-2.0 [nativ-community Mini conversion patch at
`26f71ee`](https://huggingface.co/nativ-community/Inkling-2-Mini-nvfp4/blob/26f71eef259a1dd7fc476778d67020351e0dfb8c/runtime/inkling2-mini.patch).
The dependency's [pinned source notes](https://github.com/tijs/vmlx-swift/blob/7dbbd1e79b6a36b50ea77c1a0df8e7ba7f1fcb64/docs/INKLING2_SOURCE.md)
record additional implementation boundaries and fixtures. Its mixed-storage
vocabulary projection follows the reduction layout of Apple's MIT-licensed MLX GEMV kernel, which carries
Copyright © 2023–2024 Apple Inc. See the [pinned kernel](https://github.com/osaurus-ai/mlx/blob/b06cc4dc5af50e281b1b6309b2f7b79719fa9427/mlx/backend/metal/kernels/gemv.h)
and [MLX license](https://github.com/osaurus-ai/mlx/blob/b06cc4dc5af50e281b1b6309b2f7b79719fa9427/LICENSE). Model weights remain separately
licensed by their publisher and are not distributed here.

## Bonsai 2 Prism-Hadamard portability

The dependency's `PrismBonsaiHadamard.swift` implements a clean-room
Swift/MLX portability layer for the artifact contract documented by the
[Bonsai 2 model pack](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-mlx-2bit/tree/3f926b415992eaa2ae9dd7b573706494d6bbf787),
whose [license](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-mlx-2bit/blob/3f926b415992eaa2ae9dd7b573706494d6bbf787/LICENSE)
and [notice](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-mlx-2bit/blob/3f926b415992eaa2ae9dd7b573706494d6bbf787/NOTICE.txt)
identify Apache-2.0 terms. The Swift implementation
credits the pack's Python `runtime/runtime.py` and `runtime/artifact.py` as
behavioral references and states that it copies no Python runtime source. This
feature remains gated off by default; the cited artifact is a format/runtime
reference, not included model weights.

## Research and prototype references

The following projects informed Mei experiments and design studies.

- Mei’s Qwen vision attention experiment follows MLX-VLM’s approach of padding
  72-feature heads to 80 lanes while retaining the trained attention scale.
  The oMLX comparison used MLX-VLM 0.8.1 at `36494b4`, distributed under the MIT
  License, copyright © 2025 Prince Canuma. [Attention helper](https://github.com/Neywa-Labs/mlx-vlm/blob/36494b42c7676081aa3c14878b3175b90c2fedf4/mlx_vlm/models/base.py#L635-L646)
  · [Qwen vision call site](https://github.com/Neywa-Labs/mlx-vlm/blob/36494b42c7676081aa3c14878b3175b90c2fedf4/mlx_vlm/models/qwen3_vl/vision.py#L144-L155).
- Mei's [GGUF benchmark harness](tools/llama_ceiling.py) uses
  [llama.cpp](https://github.com/ggml-org/llama.cpp) as an independent inference
  baseline and records the version of `llama-server` used for each measurement.
- An Inkling 2 expert-decode prototype adapts oMLX 0.8.4's Apache-2.0
  [`verify_experts.py`](https://github.com/jundot/omlx/blob/v0.8.4/omlx/patches/inkling2/verify_experts.py),
  with an M1/M2 decode table and an NVFP4 scale adjustment.
  The expert-order benchmark uses the stable pair ranking function in
  [oMLX’s MoE verifier](https://github.com/jundot/omlx/blob/v0.8.4/omlx/patches/moe_verify_gather.py).
  The attention and verifier prototypes also adapt oMLX’s
  [Inkling kernels](https://github.com/jundot/omlx/blob/v0.8.4/omlx/patches/inkling2/kernels.py)
  and [row-exact GEMV](https://github.com/jundot/omlx/blob/v0.8.4/omlx/patches/row_exact_gemv.py).
  An experimental attention benchmark adapts oMLX's two-pass verifier to
  accumulate the zero-value sink at Mei's ordinary decode position.
  [Upstream verifier source](https://github.com/jundot/omlx/blob/v0.8.4/omlx/patches/inkling2/verify_attention.py).
  The compact convolution-history experiment follows oMLX’s observation that
  retaining a slice can keep an entire prefill chunk in memory. Mei gathers or
  converts only the retained rows. The same oMLX implementation inspired Mei’s
  experiment submitting each verifier layer to the GPU while the CPU prepares
  the next layer. Its separate compiled traces for row-exact verification also
  inspired Mei’s experiment compiling the router’s per-token projections and
  expert selection together. [oMLX Inkling model](https://github.com/jundot/omlx/blob/v0.8.4/omlx/patches/inkling2/model.py).
  The short-history experiment adapts the single-pass reduction in Apple’s
  MIT-licensed MLX `sdpa_vector.h` to share key and value storage across
  verifier rows. [Apple MLX](https://github.com/ml-explore/mlx).
  The experimental Inkling message-gate projection shares weights across two
  verifier tokens and follows Apple MLX’s eight-SIMD-group accumulation order.
  [GEMV implementation](https://github.com/osaurus-ai/mlx/blob/b06cc4dc5af50e281b1b6309b2f7b79719fa9427/mlx/backend/metal/kernels/gemv.h)
  and [dispatch selection](https://github.com/osaurus-ai/mlx/blob/b06cc4dc5af50e281b1b6309b2f7b79719fa9427/mlx/backend/metal/matmul.cpp).
- Qwen 3.5 routed gate/up and down prototypes adapt the accumulation and
  dispatch approach described in oMLX 0.8.4's
  [`qwen35_moe_routed_decode.py`](https://github.com/jundot/omlx/blob/v0.8.4/omlx/patches/qwen35_moe_routed_decode.py)
  and Apple's MLX `qmv_fast` kernel. A staged Gated Delta prefill prototype
  cites oMLX's Apache-2.0
  [`gated_delta.py`](https://github.com/jundot/omlx/blob/v0.8.4/omlx/custom_kernels/attention/gated_delta.py).
  The applicable oMLX license is [Apache-2.0](https://github.com/jundot/omlx/blob/v0.8.4/LICENSE).
- Mei's Inkling throughput research also reviewed oMLX's per-request KV rollback
  for batched speculative decoding. Its authors measured simultaneous requests
  that accept different numbers of draft tokens. [oMLX PR 5680](https://github.com/jundot/omlx/pull/5680)
- oMLX's short-call FP4 routing work inspired an Inkling benchmark prototype.
  Mei pairs routes that select the same expert and reuses that pairing across
  the gate, up and down projections. [oMLX implementation](https://github.com/jundot/omlx/commit/6852f0180559a29e6dcaf2393b16a1beb9751d3d)
- The cache and context research reviewed Meta's
  [Context Language Models](https://github.com/facebookresearch/context-language-models/tree/18dc11115f50f261233c5bba7937834491e307e8),
  including suffix-cache reuse, and DeepSeek's papers on
  [V4](https://arxiv.org/abs/2606.19348) and
  [V4.1-Flash](https://arxiv.org/abs/2609.19969). These informed design
  review of model-managed context, disk-backed KV, and bounded replay; they are
  research references, not copied Mei code or shipped features.
- Strata's [design notes](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)
  informed evaluation of K8V4 compression, cache recovery, and prompt lookup.
  K8V4 and prompt lookup were not retained as Mei serving features; the cache
  recovery work remained an incomplete prototype without an integrated guard.
- Chris Patil’s Inkling 2 Mini experiments on Strata v0.2.21 informed Mei’s
  local-attention tiles, sliding-window correctness checks, and experiments
  grouping prompt tokens by expert before the gate and up projections.
  [Patch series and measurements](https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning/tree/66456c826f2dd7ee8d237f7c736068d414622bb3)
  The [Q8_ROW output-head check](https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning/tree/161ded64575d2f27b19c2cee0cc7e6880bbecceb/tools/strata-q8row-check)
  also prompted a review of stored and exposed vocabulary sizes in both Mei Inkling checkpoints.
  Patil’s [v1.1.0 measurements](https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning/blob/27edc16b6fed38147d68ac89902a5a6176597158/docs/measurement.md) informed the long-context and expert-routing checks planned for Mei.
- The Groot and Inkling prefill experiments explored scheduling work across the GPU and Apple Neural Engine using
  [Anemll's hybrid ANE/GPU prefill report](https://huggingface.co/blog/anemll/hybrid-ane-gpu-m6),
  its [published measurements](https://github.com/Anemll/anemll-forge/blob/v8-gpu-ane-prefill/research/v8_prefill/results/19nov/splash170_cool/sec14_tables.md),
  and Apple's [Core ML performance analysis guide](https://developer.apple.com/documentation/coreml/analyzing-a-core-ml-model-s-performance-in-xcode).
  Mei’s Inkling experiment compared grouped GPU loop-message calculations with a hybrid implementation.
- [ErisInky](https://github.com/Eriskii/erisinky) and
  [inky](https://github.com/robotgamedevelopers/inky) were consulted as
  references for single-stream dispatch and multi-lane execution. The first review
  used [inky v1.0.1](https://github.com/robotgamedevelopers/inky/blob/v1.0.1/docs/PERFORMANCE.md).
  The [v2.0.0 follow-up](https://github.com/robotgamedevelopers/inky/blob/v2.0.0/docs/releases/v2.0.0.md)
  covered four-bit KV storage, sparse attention and reuse of precomputed KV spans.
  The expert-grid experiment in the local benchmark backend draws on the
  row-first scheduling described in the [inky v2.0.4 release notes](https://github.com/robotgamedevelopers/inky/blob/v2.0.4/docs/releases/v2.0.4.md).
  Mei’s verifier experiments also drew on inky’s work on
  [small-batch Metal 3 projections](https://github.com/robotgamedevelopers/inky/commit/3d33885ef05a1b6289c2d3c811a42da830666328) and
  [specialized expert groups and vocabulary reads](https://github.com/robotgamedevelopers/inky/commit/9dd9aeb915889345d814128df80e072a687eb6ec).
  Both projects publish their source under GPL-3.0.
