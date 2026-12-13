import Foundation

/// A curated settings bundle for one specific supported model.
///
/// The distinction that matters: `ModelOptimizationProfile` detects the
/// ARCHITECTURE from `config.json`'s `model_type` — a declared field that
/// determines topology, and the thing that keeps an unknown model safe. This
/// type is different. It carries the per-MODEL numbers we measured. Known
/// artifact revisions can be recognized by the complete curated metadata
/// fingerprint in ModelTuningIdentity.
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
                repo: String, revision: String) {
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
    }
}

public enum ModelTuningRegistry {
    public static let all: [ModelTuning] = [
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
