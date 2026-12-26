import Foundation

struct QwenCachePolicy {
    static let defaultPrefillStepSize = 512

    private static func supportsPrefill(_ step: Int) -> Bool {
        step == defaultPrefillStepSize || step == 128
    }

    // The pinned Qwen4 text preset stores the exact recurrent state with
    // each disk checkpoint. Replaying a whole prompt to populate intermediate
    // paged blocks delays the next turn and consumes the retained cache budget.
    static func applyDiskDefaults(to config: inout ServerConfig, cacheTuningExplicit: Bool) {
        guard config.effectiveCacheMode == .disk, !cacheTuningExplicit,
              config.ssmAnchorBoundaryCount == 0, supportsPrefill(config.prefillStepSize),
              config.kvBits == nil, config.maxKVWindowSize == 0,
              config.activeKVSpillDirectory == nil, !config.enableCompiledDecode,
              config.maxActiveGenerations == 1 else { return }
        config.enableSSMReDerive = false
    }

    static func availableBytes() -> Int? {
        try? FileManager.default.temporaryDirectory.resourceValues(
            forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity
    }

    static func hasSpace(_ bytes: Int?) -> Bool {
        guard let bytes else { return false }
        return bytes >= 8 << 30
    }

    static func eligible(
        tokens: Int, temperature: Float, raw: Bool, structured: Bool, available: Int?
    ) -> Bool {
        !raw && !structured && temperature == 0 && (1024...8448).contains(tokens) && hasSpace(available)
    }

    static func supports(_ config: ServerConfig, cpu: String, memory: UInt64, available: Int?) -> Bool {
        cpu == "Apple M1 Max" && memory >= 32 << 30 && hasSpace(available)
            && supportsPrefill(config.prefillStepSize) && config.kvBits == nil && config.maxKVWindowSize == 0
            && config.maxActiveGenerations == 1 && config.memoryLimitBytes == 0
            && config.activeKVSpillDirectory == nil
    }

    // After two unrelated prompts, reserve a third opportunity for an existing chat.
    // Reuse or expiration allows new conversations to seed the cache again.
    private var misses = 0
    private var windowStart: TimeInterval = 0

    mutating func admit(match: Bool, history: Bool, now: TimeInterval) -> Bool {
        if match || now - windowStart >= 120 { misses = 0 }
        if match { return true }
        guard misses < (history ? 3 : 2) else { return false }
        if misses == 0 { windowStart = now }
        misses += 1
        return true
    }
}
