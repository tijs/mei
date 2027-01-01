# Notices and provenance

## Mei

The Mei source in this repository is Copyright (c) 2026 Tijs Teulings and is
licensed under the MIT License. See `LICENSE`.

## vmlx-swift

Mei depends on the public Mei-maintained fork
[`tijs/vmlx-swift`](https://github.com/tijs/vmlx-swift), whose parent is
[`osaurus-ai/vmlx-swift`](https://github.com/osaurus-ai/vmlx-swift). The
authoritative pin for this checkout or build is the `vmlx-swift` entry in
[`Package.resolved`](Package.resolved). The `v0.18.0` tag resolves to
`c2d0cfa9725d4bdd77d83f48815bd4ff65a288b2`. The `v0.20.0` tag resolves to
`c54ee9e49b82e44a6d7bfd20fa0a57463c922334`.

The Mei `v0.6.1` tag used pinned revision
`fef563a55b4f22d4530b3439c1edb233cfc44a8f`. Mei 0.7.0 through 0.9.0 used
`633fe166630ef04310aea7d5a1795555ab32970d`, which added the request-logit
processor seam. The `v0.10.0` tag resolves to
`9db62ce10416db4a33ff0108dca6fc00bdadfff7`; `v0.11.2` resolves to
`3aa7b086b22c67f5e36db29128f9f251b7227c63`; and `v0.14.0` and `v0.15.0`
resolve to
[`23fa28dd26aad9222ec2efe9bfdb19c3b75cb5d3`](https://github.com/tijs/vmlx-swift/tree/23fa28dd26aad9222ec2efe9bfdb19c3b75cb5d3).
The [third-party notices](THIRD-PARTY-NOTICES.md) credit the model adapters and kernels.

The 0.20.0 pinned fork revision contains Mei-maintained commits including
`318a4e68` (rotating/companion stripped-boundary reuse for Gemma 4), the Laguna
model fixes, cache boundary-capture fixes, Bonsai 2 Prism-Hadamard support
(default-off gated), and the `quantization_config` alias. These changes are
available at the resolved public fork revision; they are Mei-maintained and
are not represented as upstream-accepted changes. See
[`docs/VMLX-FORK.md`](docs/VMLX-FORK.md) for the commit mapping
and upstream PR workflow.

The upstream vmlx-swift project is MIT-licensed; the fork retains that license
and provenance. Mei also depends on Apple’s [MLX](https://github.com/ml-explore/mlx) components and [SwiftNIO](https://github.com/apple/swift-nio). The release packager appends the detailed Mei attributions and license and notice files from the pinned dependencies to this notice. The BoringSSL license supplement covers the revisions vendored by Swift Crypto and SwiftNIO SSL.

## Mei 0.11.2 retained kernel adaptations

The pinned release branch `mei/0.11.2` starts at the 0.11.1 runtime pin and
adds the stop-tail correction and explicit opt-in precise kernels. The kernel
adaptations credit Rapid-MLX, oMLX, mlx-vlm and vmlx-swift. Full copied-code
license texts and attribution are in `THIRD-PARTY-NOTICES.md`, which is shipped
in the binary bundle. No model weights or Python runtime are incorporated.

## Model checkpoints

Model weights and tokenizer files are not included in this repository. Users
must obtain each checkpoint directly from its publisher and comply with that
checkpoint's license and usage terms. A repacked aligned checkpoint is a
separate model artifact, not a Mei source distribution.

### Neutrino-2

Powered by Neutrino, Fermion Research

Mei's independently written checkpoint reader is MIT-licensed. Mei ships
neither Fermion's model assets nor its runtime. The [Fermion Community
License 1.1](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md)
covers the Neutrino-2 release, including its weights, tokenizer, speculative
decoding head and derivatives. Check the terms supplied with your download.

[Fermion's NOTICE](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/NOTICE)
identifies [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
by Thinking Machines Lab as the upstream model. Apache 2.0 continues to apply
to the original Inkling-2-Mini release.
