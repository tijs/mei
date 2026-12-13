/// Metal defaults for the supported Inkling checkpoint and device combinations.
enum InklingOptimization: Equatable, Sendable {
    case vocabularyQ4

    static let step = 512

    private static let metadataFiles = ["config.json", "model.safetensors.index.json"]

    // The index covers the curated packing layout. Runtime kernels also check
    // tensor shapes and types before dispatch.
    private static let artifactMetadata: [String: String] = [
            "config.json": ModelPull.inklingConfigHash,
            "model.safetensors.index.json": "650f76924885218c2fe0007b7642476c164ac0d527b665223985bb9a931038c3",
    ]

    var description: String {
        "vocabulary-Q4"
    }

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
        "VMLX_INKLING_FUSED_DECODE_RELATIVE_MASK": "1",
        "VMLX_INKLING_FUSED_KV_CONV": "1",
        "VMLX_INKLING_FUSED_KV_CONV_NORM": "1",
        "VMLX_INKLING_FUSED_L2_CLIP": "1",
        "VMLX_INKLING_FUSED_DECODE_ROUTER": "1",
        "VMLX_INKLING_MIXED_DECODE_ROUTER": "1",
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
        Self.vocabularyDefaults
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
              artifactMetadata == hashes,
              Self.vocabularyQ4.kernelDefaults.allSatisfy({ environment[$0.key, default: $0.value] == $0.value })
        else { return nil }

        guard InklingSupport.supportsQualifiedQ4(profile: .vocabularyQ4, cpuBrand: cpuBrand,
                  memory: memory, cap: InklingSupport.runtimeContextCap(config)),
              config.prefillStepSize == 128,
              requiredQ4Defaults.allSatisfy({ environment[$0.key, default: $0.value] == $0.value })
        else { return nil }

        return .vocabularyQ4
    }

    static func usesFastPrefill(
        _ config: ServerConfig, promptTokens: Int, replyTokens: Int, step: Int, raw: Bool
    ) -> Bool {
        raw && config.inklingOptimization == .vocabularyQ4 && config.automaticInklingPrefill
            && (513...2048).contains(promptTokens) && (0...(8192 - promptTokens)).contains(replyTokens)
            && (step == 128 || step == 256)
    }
}
