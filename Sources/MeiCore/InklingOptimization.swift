/// Metal defaults for the supported Inkling checkpoint and device combinations.
enum InklingOptimization: CaseIterable, Equatable, Sendable {
    case vocabularyQ4
    case compactDecode
    case originalDecode

    static let step = 512

    private static let metadataFiles = ["config.json", "model.safetensors.index.json"]

    // The index covers the curated packing layout. Runtime kernels also check
    // tensor shapes and types before dispatch.
    private var artifactMetadata: [String: String] {
        switch self {
        case .vocabularyQ4: [
            "config.json": "fef4075bfc16b99df7c5464c175ecf9a019c194fae462d4de3c6d9796b712e76",
            "model.safetensors.index.json": "650f76924885218c2fe0007b7642476c164ac0d527b665223985bb9a931038c3",
        ]
        case .compactDecode: [
            "config.json": CompactModel.inkling.configHash,
            "model.safetensors.index.json": "efc10b3d74e1813936781e94525213ecb8abefe9cf4be1b84722e8770acb198e",
        ]
        case .originalDecode: [
            "config.json": "b7be690b1c064bb26aa13ce96dde6189aec8b9d434d20de89d115b0011d01487",
            "model.safetensors.index.json": "e4084c6853a5e4d574a65f628e8ce5b85b7d6e5417882a2a123ee02b0f8fa989",
        ]
        }
    }

    var description: String {
        switch self {
        case .vocabularyQ4: "vocabulary-Q4"
        case .compactDecode: "2-bit decode"
        case .originalDecode: "original decode"
        }
    }

    private static let originalDecodeDefaults = [
        "VMLX_INKLING_FUSED_DECODE_RELATIVE_MASK": "1",
        "VMLX_INKLING_FUSED_KV_CONV": "1",
    ]

    private static let compactDecodeDefaults = originalDecodeDefaults.merging([
        "VMLX_INKLING_FUSED_KV_CONV_NORM": "1",
        "VMLX_INKLING_FUSED_L2_CLIP": "1",
    ]) { current, _ in current }

    private static let vocabularyDecodeDefaults = compactDecodeDefaults.merging([
        "VMLX_INKLING_FUSED_DECODE_ROUTER": "1",
        "VMLX_INKLING_MIXED_DECODE_ROUTER": "1",
    ]) { current, _ in current }

    private static let requiredQ4Defaults = [
        "VMLX_INKLING_ATTENTION_BITS": "8",
        "VMLX_INKLING_BOUNDED_LOCAL_KV": "1",
        "VMLX_INKLING_COMPILE_PRIMITIVES": "1",
        "VMLX_INKLING_DEPTH_MIX": "step256",
        "VMLX_INKLING_FUSED_MASK": "1",
        "VMLX_INKLING_FUSED_SHORT_CONV": "1",
        "VMLX_INKLING_INDEXED_KV": "1",
        "VMLX_INKLING_MIXED_HEAD": "1",
        "VMLX_INKLING_SORT_EXPERT_PREFILL": "1",
    ]

    private static let vocabularyDefaults = [
        "MLX_INKLING_FP_PREFILL_TILE_ROWS": "adaptive",
        "MLX_INKLING_FP_PREFILL_NATIVE_FRAGMENTS": "1",
        "MLX_INKLING_FP_PREFILL_TILE_PLAN": "1",
        "MLX_INKLING_MPP_HALF_DEQUANT": "1",
        "MLX_INKLING_RELATIVE_BAND_64": "1",
        "VMLX_INKLING_DIRECT_DEPTH_MIX": "1",
        "VMLX_INKLING_DENSE_PREFILL_QGO": "all-mpp",
        "VMLX_INKLING_DENSE_PREFILL_KV": "1",
        "VMLX_INKLING_FUSED_CONV_RESIDUAL": "1",
        "VMLX_INKLING_FUSED_EXPERT_DOWN": "1",
        "VMLX_INKLING_FUSED_EXPERT_TAIL": "1",
        "VMLX_INKLING_FUSED_PREFILL_CONTROLLER": "1",
        "VMLX_INKLING_FUSED_PREFILL_DEPTH": "1",
        "VMLX_INKLING_FUSED_PREFILL_EXPERT_TAIL": "1",
        "VMLX_INKLING_FUSED_PREFILL_ROUTER": "1",
        "VMLX_INKLING_MIXED_Q4_HEAD": "1",
        "VMLX_INKLING_MPP_PREFILL_EXPERTS": "chain-hist",
        "VMLX_INKLING_OVERLAP_FINAL_PREFILL": "1",
        "VMLX_INKLING_OVERLAP_PREFILL": "1",
        "VMLX_INKLING_OVERLAP_SUBMIT_HEAD": "all",
        "VMLX_INKLING_PAIRED_CONTROLLER": "1",
        "VMLX_INKLING_PAIRED_EXPERT": "1",
        "VMLX_INKLING_PREFILL_DEPTH_REUSE": "1",
        "VMLX_INKLING_RELATIVE_BAND_LOCAL": "1",
        "VMLX_INKLING_RELATIVE_BAND_PREFILL": "1",
        "VMLX_INKLING_RESERVED_KV_SINK": "1",
        "VMLX_INKLING_RESIDENT_ROUTER": "1",
        "VMLX_INKLING_RETAIN_PREFILL_ALLOCATOR_CACHE": "1",
        "VMLX_INKLING_REUSE_LOCAL_QKV_NORM": "1",
        "VMLX_INKLING_SKIP_UNIT_LOG_SCALE": "1",
        "VMLX_INKLING_SUBMIT_PREFILL_HEAD": "1",
        "VMLX_INKLING_TRIM_PREFILL_CACHE_TAIL": "1",
        "VMLX_INKLING_TRIM_PREFILL_FINAL_VISIT": "1",
        "VMLX_INKLING_TRIM_PREFILL_HEAD": "1",
    ]

    var kernelDefaults: [String: String] {
        switch self {
        case .vocabularyQ4: Self.vocabularyDecodeDefaults.merging(Self.vocabularyDefaults) { current, _ in current }
        case .compactDecode: Self.compactDecodeDefaults
        case .originalDecode: Self.originalDecodeDefaults
        }
    }

    static func select(
        _ config: ServerConfig, cpuBrand: String, memory: UInt64,
        environment: [String: String], supportsMPP: Bool
    ) -> Self? {
        guard supportsMPP, cpuBrand == "Apple M1 Max", memory >= 32 << 30,
              config.isInklingMini, !config.cacheReuse,
              config.activeKVSpillDirectory == nil, config.memoryLimitBytes == 0,
              environment["MEI_DISABLE_INKLING_OPTIMIZATION"] != "1",
              let hashes = ModelTuningIdentity.metadataHashes(
                modelDirectory: config.modelDirectory, files: metadataFiles),
              let profile = allCases.first(where: { $0.artifactMetadata == hashes }),
              profile.kernelDefaults.allSatisfy({ environment[$0.key, default: $0.value] == $0.value })
        else { return nil }

        switch profile {
        case .vocabularyQ4:
            guard InklingSupport.supportsQualifiedQ4(profile: .vocabularyQ4, cpuBrand: cpuBrand,
                      memory: memory, cap: InklingSupport.runtimeContextCap(config)),
                  config.prefillStepSize == 128,
                  requiredQ4Defaults.allSatisfy({ environment[$0.key, default: $0.value] == $0.value })
            else { return nil }
        case .compactDecode, .originalDecode:
            let step = profile == .compactDecode ? 16 : 128
            let cap = profile == .compactDecode ? 4096 : 36_864
            guard config.prefillStepSize == step, (1...cap).contains(config.contextCap),
                  environment["VMLX_INKLING_ATTENTION_BITS", default: "0"] == "0",
                  environment["VMLX_INKLING_DEPTH_MIX", default: "0"] == "0",
                  environment["VMLX_INKLING_FUSED_MASK", default: "1"] == "1"
            else { return nil }
        }
        return profile
    }

    /// Larger chunks change numerical rounding. Keep short tasks and sampling
    /// on the original route, and only widen within the measured chat window.
    static func chatPrefillStep(
        _ config: ServerConfig, promptTokens: Int, replyTokens: Int,
        temperature: Float, hasTools: Bool, headroom: @autoclosure () -> ContextHeadroom
    ) -> Int {
        guard config.inklingOptimization == .compactDecode,
              config.automaticCompactChatPrefill, config.automaticInklingPrefill,
              config.prefillStepSize == 16, !config.cacheReuse,
              temperature == 0, !hasTools, config.kvBits == nil,
              (1024...2048).contains(promptTokens), (1...768).contains(replyTokens)
        else { return config.prefillStepSize }
        // A 64-row prefill reached 11.52 GiB with roughly 9 GiB of weights.
        // Leave 3 GiB beyond resident weights and the host safety reserve.
        guard config.maxActiveGenerations == 1 else { return config.prefillStepSize }
        let room = headroom()
        guard room.pressure < 2, let bytes = room.bytes, bytes >= 3 << 30
        else { return config.prefillStepSize }
        return 64
    }

    static func usesFastPrefill(
        _ config: ServerConfig, promptTokens: Int, replyTokens: Int, step: Int, raw: Bool
    ) -> Bool {
        raw && config.inklingOptimization == .vocabularyQ4 && config.automaticInklingPrefill
            && (513...2048).contains(promptTokens) && (0...(8192 - promptTokens)).contains(replyTokens)
            && (step == 128 || step == 256)
    }
}
