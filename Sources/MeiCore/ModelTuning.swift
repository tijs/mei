import Foundation

/// A curated settings bundle for one specific supported model.
///
/// The distinction that matters: `ModelOptimizationProfile` detects the
/// ARCHITECTURE from `config.json`'s `model_type` — a declared field that
/// determines topology, and the thing that keeps an unknown model safe. This
/// type is different. It carries the per-MODEL numbers we measured. Known
/// artifact revisions can be recognized by the complete curated metadata
/// fingerprint in ModelTuningIdentity, never by model_type or topology:
/// Ornith and Qwen3.6 text-only share those architecture fields. Changed or
/// unknown re-exports safely remain on architecture defaults.
///
/// Explicit --model-profile names still override recognition. There are only
/// a handful of supported artifacts, which makes this curation viable.
public struct ModelTuning: Sendable, Equatable {
    /// The name passed to `--model-profile`.
    public let name: String
    /// Architecture family. Carried here rather than exposed as a second flag:
    /// naming the model should select everything about how it is served.
    public let optimizationProfile: ModelOptimizationProfile
    /// Which model this is for, as a human would say it.
    public let model: String
    /// Chunked-prefill step. Different optimum per model; see `provenance`.
    public let prefillStepSize: Int?
    /// Prefill step for devices below the working-set threshold.
    public let constrainedPrefillStepSize: Int
    /// Cross-conversation anchor boundaries. 0 disables.
    public let ssmAnchorBoundaries: Int?
    /// Server-side generation cap when a request sends none.
    public let maxTokens: Int?
    /// Why these values. Every number here should be traceable to a measurement.
    public let provenance: String
    /// Settings were measured on a repacked, naturally-aligned copy of the
    /// weights. The published checkpoint is not that copy.
    public let requiresAlignedWeights: Bool

    /// HuggingFace repo these settings were measured on.
    public let repo: String
    /// Pinned revision. Not `main`: the settings are calibrated to a specific
    /// artifact, and an upstream re-export that silently invalidates them is
    /// miserable to debug months later.
    public let revision: String

    public init(name: String, model: String,
                optimizationProfile: ModelOptimizationProfile,
                prefillStepSize: Int?, constrainedPrefillStepSize: Int = 512,
                ssmAnchorBoundaries: Int?, maxTokens: Int?, provenance: String,
                repo: String, revision: String,
                requiresAlignedWeights: Bool = false) {
        self.name = name
        self.model = model
        self.optimizationProfile = optimizationProfile
        self.prefillStepSize = prefillStepSize
        self.constrainedPrefillStepSize = constrainedPrefillStepSize
        self.ssmAnchorBoundaries = ssmAnchorBoundaries
        self.maxTokens = maxTokens
        self.provenance = provenance
        self.repo = repo
        self.revision = revision
        self.requiresAlignedWeights = requiresAlignedWeights
    }
}

public enum ModelTuningRegistry {
    public static let all: [ModelTuning] = [
        ModelTuning(
            name: "ornith-1.5-35b-a3b",
            model: "ornith-ai/Ornith-1.5-35B-A3B (MLX 4-bit)",
            optimizationProfile: .qwen35MoE,
            prefillStepSize: 1024,
            ssmAnchorBoundaries: 0,
            maxTokens: 8192,
            provenance: """
                Anchors OFF. They cut prefill 4.64 -> 2.82 s/turn (verified \
                from this pair's own request logs), but cost TWO stable tasks \
                on that pair -- hermes_ops-multi-step-chain, where the model \
                stops calling search_files/read_file/patch, and \
                hearth_mini-testwrite. The same tool-calling collapse the \
                vision variant shows. Prefill step 1024: on the real \
                20k system+tools prompt 512 prefills at 340 tok/s, 1024 at \
                389, and 1024 survived the 65k context gate. It is also what \
                every measurement behind these numbers ran at, which matters \
                because chunked prefill is NOT answer-invariant on this \
                architecture (step 1024 and step 32 emit different token \
                counts from the same 43-token prompt at temperature 0). \
                max-tokens 8192 \
                bounds a runaway turn that once burned 19.3 of a run's 40.1 \
                generating minutes. The pinned repo is the naturally-aligned
                repack: the published checkpoint is 97% misaligned, which costs
                4.7 GB of memory and 3.2x on an 80k prefill, and these settings
                were measured on the aligned copy.
                """,
            repo: "Tostibrown/Ornith-1.5-35B-A3B-MLX-4bit-aligned",
            revision: "ddce5cd6e3d8bc720a5bac5a68c22f406f90403d",
            requiresAlignedWeights: true),
        ModelTuning(
            name: "qwen3.6-35b-a3b-text",
            model: "Tostibrown/Qwen3.6-35B-A3B-4bit-textonly",
            optimizationProfile: .qwen35MoE,
            prefillStepSize: 1024,
            ssmAnchorBoundaries: 2,
            maxTokens: 8192,
            provenance: """
                Anchors ON -- the only profile that keeps them. Re-measured \
                cold after the shared-cache defect invalidated the original \
                A/B: prefill 5.20 -> 3.04 s/turn (-42%), and zero differences \
                across ALL 25 tasks, with nothing excluded, including the \
                tasks that anchors break on Ornith and on the vision variant \
                of this same checkpoint. The largest benefit of the three \
                models and the only one with no measured cost.
                """,
            repo: "Tostibrown/Qwen3.6-35B-A3B-4bit-textonly",
            revision: "693d7a0f4d0c1feb97d8e885ceb2c67d3eb98a56"),
        ModelTuning(
            name: "qwen3.6-35b-a3b",
            model: "mlx-community/Qwen3.6-35B-A3B-4bit (with vision tower)",
            optimizationProfile: .qwen35MoE,
            prefillStepSize: 1024,
            ssmAnchorBoundaries: 0,
            maxTokens: 8192,
            provenance: """
                Anchors OFF, reversed on cold measurement. The earlier "zero \
                cost" result came from an A/B whose two arms shared one \
                never-cleared KV cache, which is the defect that manufactures \
                exactly that result. Re-measured with each arm on its own cold \
                cache, two independent pairs: anchors cost \
                hermes_ops-targeted-edit in BOTH, and the failure is \
                deterministic rather than statistical -- 272 completion tokens \
                and a passing `patch` call without them, 2401 tokens and an \
                EMPTY tool-call list with them, identical across repeats. The \
                benefit is also smaller than first reported: prefill \
                4.36 -> 3.40 s/turn (-22%), not -53%. Scored against a noise \
                floor measured from clean same-config repeats (4 tasks, not \
                the 8 the contaminated runs implied). Same tool-calling \
                collapse Ornith shows; the text-only sibling, with the vision \
                tower stripped, shows neither.
                """,
            repo: "mlx-community/Qwen3.6-35B-A3B-4bit",
            revision: "38740b847e4cb78f352aba30aa41c76e08e6eb46"),
        ModelTuning(
            name: "groot-19b-a3b-text",
            model: "Groot 19B/A3B (RCO role 4.5 bpw, text-only)",
            optimizationProfile: .qwen35MoE,
            prefillStepSize: 1024, constrainedPrefillStepSize: 256,
            ssmAnchorBoundaries: 0,
            maxTokens: 8192,
            provenance: """
                The text-only export retains the language tensor payloads and \
                normalizes mixed-precision metadata. On a 32 GiB M1 Max, \
                prefill 1024 completed the 2K-prompt, 512-output-token test in \
                12.07 s versus 12.57 s at 256 on the same released binary. \
                Both settings passed 13 of 15 tool, coding and sampled cases. \
                The 256 setting also passed 12 household and 3 isolated Python \
                tasks in local-model-bench v9 with anchors off and an 8192-token cap.
                """,
            repo: "Tostibrown/Groot-19B-A3B-261023-rco-role-4.5bpw-textonly",
            revision: "53f52e0eb8d67d2941010688b2a6b8807d9a3bea"),
    ]

    public static func named(_ name: String) -> ModelTuning? {
        let key = name.lowercased()
        return all.first { $0.name == key }
    }

    public static var names: [String] { all.map(\.name) }
}
