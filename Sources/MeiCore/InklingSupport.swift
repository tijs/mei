import Foundation

/// Mei vocabulary-Q4 Inkling profile and its measured runtime settings.
/// Unsupported cache/speculation/media paths fail before loading or sampling.
public enum InklingSupport {
    static let maximumContext = 1_048_576

    enum Profile {
        case vocabularyQ4

        func defaultContext(physicalMemory: UInt64) -> Int {
            if physicalMemory >= 32 * 1024 * 1024 * 1024 {
                return ServerConfig.defaultContextCap
            }
            return 8192
        }
    }

    static var cpuBrand: String {
        var size = 0
        guard sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0) == 0, size > 0 else { return "" }
        var bytes = [CChar](repeating: 0, count: size)
        guard sysctlbyname("machdep.cpu.brand_string", &bytes, &size, nil, 0) == 0 else { return "" }
        return bytes.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
    }

    static func greedyCompletionStep(profile: Profile, cpuBrand: String, memory: UInt64, cap: Int) -> Int? {
        supportsQualifiedQ4(profile: profile, cpuBrand: cpuBrand, memory: memory, cap: cap) ? 256 : nil
    }

    private static let indexedHistoryDisabled = ProcessInfo.processInfo.environment["VMLX_INKLING_INDEXED_KV"] == "0"

    static func useIndexedHistory(promptTokens: Int, outputBudget: Int) -> Bool {
        !indexedHistoryDisabled && promptTokens >= 7936 && outputBudget >= 2048
    }

    static func supportsQualifiedQ4(profile: Profile, cpuBrand: String, memory: UInt64, cap: Int) -> Bool {
        profile == .vocabularyQ4 && supportsMeasuredHardware(cpuBrand: cpuBrand, memory: memory, cap: cap)
    }

    private static func supportsMeasuredHardware(cpuBrand: String, memory: UInt64, cap: Int) -> Bool {
        cpuBrand == "Apple M1 Max" && memory >= 32 << 30 && (1...ServerConfig.defaultContextCap).contains(cap)
    }

    static func profile(directory: String) -> Profile? {
        struct Quant: Decodable {
            let bits: Int
            let group_size: Int
            let mode: String
            var matchesAffineQ4: Bool { bits == 4 && group_size == 64 && mode == "affine" }
        }
        struct Vocabulary: Decodable {
            let embedding: Quant?
            let head: Quant?
            enum CodingKeys: String, CodingKey {
                case embedding = "language_model.model.embed_tokens"
                case head = "language_model.lm_head"
            }
        }
        struct Architecture: Decodable { let model_type: String }
        struct Precision: Decodable {
            let quantization: Vocabulary?
            let mei_affine_vocabulary_range: [String: Int]?
        }
        let url = URL(fileURLWithPath: directory).appendingPathComponent("config.json")
        let decoder = JSONDecoder()
        decoder.allowsJSON5 = true
        guard let data = try? Data(contentsOf: url),
              let config = try? decoder.decode(Architecture.self, from: data),
              config.model_type == "inkling2_loop" else { return nil }
        let precision = try? decoder.decode(Precision.self, from: data)
        if precision?.mei_affine_vocabulary_range == nil,
           precision?.quantization?.embedding?.matchesAffineQ4 == true,
           precision?.quantization?.head?.matchesAffineQ4 == true {
            return .vocabularyQ4
        }
        return nil
    }

    public static func isModel(directory: String) -> Bool {
        profile(directory: directory) != nil
    }

    /// Resident visit snapshots have their own qualified window. A larger
    /// configured context can only use the disk-backed active generation lane.
    static func residentPrefixContextCap(_ contextCap: Int) -> Int {
        min(contextCap, ServerConfig.defaultContextCap)
    }

    /// Select the kernel policy from the resident window when a larger spill window is allowed.
    public static func runtimeContextCap(_ config: ServerConfig) -> Int {
        if config.automaticContext || config.cacheMode == .memory {
            return residentPrefixContextCap(config.contextCap)
        }
        return config.contextCap
    }

    static func validateLoad(_ config: ServerConfig) throws -> Bool {
        guard let profile = profile(directory: config.modelDirectory) else {
            if config.enableInklingMini { throw ConfigError.invalidValue("--enable-inkling-mini requires the Mei vocabulary-Q4 Inkling bundle") }
            return false
        }
        guard config.enableInklingMini else {
            throw ConfigError.invalidValue("Inkling Mini support is disabled")
        }
        guard (1...maximumContext).contains(config.contextCap), (1...128).contains(config.prefillStepSize),
              config.maxActiveGenerations == 1, !config.enableCompiledDecode,
              config.maxKVWindowSize == 0, config.kvBits == nil, config.modelTuning == nil else {
            throw ConfigError.invalidValue("Inkling Mini requires context within 1...\(maximumContext), prefill <=128, one generation, native unquantized KV, no compile/window override or unrelated model tuning")
        }
        let alignedMemory = config.cacheMode == .memory
            && supportsQualifiedQ4(profile: profile, cpuBrand: cpuBrand,
                                   memory: ProcessInfo.processInfo.physicalMemory,
                                   cap: residentPrefixContextCap(config.contextCap))
        guard config.cacheMode == .off || alignedMemory, config.kvCacheDir.isEmpty,
              !config.kvCacheDirExplicit, alignedMemory || config.cacheReuseRequested != true,
              config.ssmAnchorBoundaryCount == 0 else {
            throw ConfigError.invalidValue("Inkling supports cache mode off, or memory for qualified M1 Max vocabulary-Q4, with no cache directory or anchors")
        }
        return true
    }

    /// Apply before the CLI initializes Metal. These are defaults for the
    /// single-model process, with explicit operator environment taking precedence.
    public static func applyRuntimeEnvironment(modelDirectory: String? = nil, contextCap: Int = ServerConfig.defaultContextCap) {
        if let modelDirectory, profile(directory: modelDirectory) != nil {
            if supportsMeasuredHardware(cpuBrand: cpuBrand, memory: ProcessInfo.processInfo.physicalMemory,
                                        cap: contextCap) {
                setenv("VMLX_INKLING_FUSED_MASK", "1", 0)
                setenv("VMLX_INKLING_ATTENTION_BITS", "8", 0)
                setenv("VMLX_INKLING_DEPTH_MIX", "step256", 0)
            }
            setenv("VMLX_INKLING_BOUNDED_LOCAL_KV", "1", 0)
        }
        let defaults = [
            "VMLX_INKLING_FUSED_SHORT_CONV": "1",
            "VMLX_INKLING_SORT_EXPERT_PREFILL": "1",
            "VMLX_INKLING_COMPILE_PRIMITIVES": "1",
            "VMLX_INKLING_MIXED_HEAD": "1",
            "MLX_MAX_MB_PER_BUFFER": "1024",
            "MLX_MAX_OPS_PER_BUFFER": "500",
            "MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS": "500",
        ]
        for (name, value) in defaults { setenv(name, value, 0) }
    }

    public enum InputError: LocalizedError, Sendable {
        case textOnly, structuredUnsupported
        public var errorDescription: String? {
            switch self {
            case .textOnly: "This model currently supports text input only"
            case .structuredUnsupported: "Structured response constraints require a channel-aware grammar and are not yet supported"
            }
        }
    }

    /// The Inkling template renders function names but omits call IDs. Restore
    /// call order before rendering so repeated invocations stay distinguishable.
    /// Leave incomplete or ambiguous result groups in their original order.
    static func orderedToolResults(_ messages: [APIMessage]) -> [APIMessage] {
        var ordered = messages
        for (index, message) in messages.enumerated() where message.role == "assistant" {
            guard let calls = message.toolCalls, calls.count > 1 else { continue }
            let start = index + 1
            let results = messages[start...].prefix { $0.role == "tool" }
            guard results.count == calls.count,
                  !zip(calls, results).allSatisfy({ $0.id == $1.toolCallID }) else { continue }

            var byID: [String: APIMessage] = [:]
            for result in results {
                guard let id = result.toolCallID, !id.isEmpty else { break }
                byID[id] = result
            }
            guard byID.count == calls.count else { continue }
            let matched = calls.compactMap { call in
                call.id.flatMap { byID.removeValue(forKey: $0) }
            }
            guard matched.count == calls.count else { continue }
            ordered.replaceSubrange(results.indices, with: matched)
        }
        return ordered
    }

    public static func validateInput(_ request: ChatRequest, enabled: Bool) throws {
        guard enabled else { return }
        if request.containsUnsupportedContent { throw InputError.textOnly }
        if request.responseFormat != .text { throw InputError.structuredUnsupported }
    }

}
