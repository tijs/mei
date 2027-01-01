import Foundation
import MLX
import MLXLMCommon

/// Immutable server configuration, resolved from CLI flags with the same
/// shape the local-model-bench start scripts use for the other engines.
public struct ServerConfig: Sendable {
    public static let version = "1.7.0"
    public var modelDirectory: String
    public var servedModelID: String
    public var enableNeutrino = false
    public var neutrinoExpandCore = false
    public var enableInklingMini: Bool = false
    public internal(set) var isInklingMini: Bool = false
    internal var majoranaFormat: Majorana.Format?
    internal var isNativeGlimmer = false
    internal var glimmerVision = false
    internal var isMajorana: Bool { majoranaFormat != nil }
    internal var isGemma = false
    /// Set when --served-model-id was omitted so startup can report the ID
    /// derived from the selected model or bundle directory.
    public var servedModelIDWasDefaulted: Bool = false
    /// Requested profile from the operator. `auto` is resolved from config.json.
    public var requestedOptimizationProfile: ModelOptimizationProfile = .auto
    /// Effective profile used by this process after model metadata detection.
    public private(set) var optimizationProfile: ModelOptimizationProfile = .generic
    public var host: String = "127.0.0.1"
    public var port: Int = 8024
    public static let defaultContextCap = 26_624
    public var contextCap: Int = ServerConfig.defaultContextCap
    public var automaticContext = true
    public var maxTokensDefault: Int = 32_768
    /// Set when --max-tokens was given, so a profile default never
    /// overrides an explicit operator choice.
    public var maxTokensExplicit: Bool = false
    public private(set) var setupNotice: String?

    /// Measured settings, selected explicitly or recognized from exact curated
    /// metadata. Unknown artifacts retain architecture defaults.
    public private(set) var modelTuning: ModelTuning?
    internal private(set) var selectedQwen4JANGHTPreset = false
    public private(set) var modelTuningWasDetected: Bool = false
    public var prefillStepSize: Int = 64
    var inklingOptimization: InklingOptimization?
    var automaticInklingPrefill = true
    public internal(set) var greedyCompletionPrefillStepSize: Int?

    func completionPrefillStep(temperature: Float) -> Int {
        temperature == 0 ? greedyCompletionPrefillStepSize ?? prefillStepSize : prefillStepSize
    }
    /// Set when a named profile's prefill step did not fit this device's
    /// recommended working set and was reduced. Carries the ORIGINAL value so
    /// startup can name what was given up.
    public var prefillStepClampedFrom: Int?
    /// Attention KV quantization: nil preserves the model's cache dtype;
    /// otherwise symmetric affine bits (4 or 8). Recurrent state is separate.
    public var kvBits: Int? = nil
    public var kvGroupSize: Int = 64
    public var quantizedKVStart: Int = 0
    public var temperature: Float = 0.6 { didSet { temperatureExplicit = true } }
    public var topP: Float = 0.95 { didSet { topPExplicit = true } }
    public var topK: Int = 20 { didSet { topKExplicit = true } }
    private var temperatureExplicit = false
    private var topPExplicit = false
    private var topKExplicit = false
    public var minP: Float = 0.0
    public var repetitionPenalty: Float? = nil
    public var presencePenalty: Float? = nil
    public var frequencyPenalty: Float? = nil
    /// Emit reasoning_content for models that return a reasoning channel.
    public var emitReasoning: Bool = true
    /// nil = template default (Qwen3.5 templates default to thinking ON).
    public var enableThinking: Bool? = nil
    public var reasoningEffort: String? = nil
    public var maxCacheSlotTokens: Int = 131_072
    /// Legacy caller override is distinct from the resolver's effective value.
    public var cacheReuse: Bool {
        get { cacheReuseValue }
        set { cacheReuseRequested = newValue; cacheReuseValue = newValue }
    }
    var cacheReuseRequested: Bool?
    var cacheReuseValue = true
    public var cacheMode: CacheMode = .auto
    // Only the CLI owns a disposable cache and its cleanup. Keep the normal
    // parsed configuration uncached until that owner claims a private directory.
    private(set) var qwenCacheCandidate = false
    var automaticQwenCache = false
    private(set) var gemmaCacheCandidate = false
    var useGemmaPromptCache = false
    public internal(set) var cacheDecision = "unresolved"
    public internal(set) var disposableKVCache = false
    public var mlxPressPolicy: WeightAdvicePolicy = .off {
        didSet { mlxPressPolicySource = "programmatic" }
    }
    public internal(set) var mlxPressPolicySource = "default"
    public var logRequests: Bool = false
    /// Path for the per-request JSONL log (`--request-log`). Empty disables it.
    public var requestLogPath: String = ""
    /// MLX allocation budget: 0/omitted selects the backend default. This
    /// is not a process RAM ceiling; an undersized budget can stall allocation.
    public var memoryLimitBytes: Int = 0
    public var cacheLimitBytes: Int = 0 { didSet { cacheLimitExplicit = true } }
    public private(set) var cacheLimitExplicit = false
    /// Retained prefix KV/rotating-companion budget, distinct from freed
    /// allocator buffers. No prompt or inference-memory cap is implied.
    public var prefixCacheLimitBytes: Int = 536_870_912
    /// Directory for the coordinator's on-disk L2 KV tier (hybrid models
    /// like mamba/GatedDelta layers are disk-backed-restore only,
    /// so in-process prefix reuse for them needs this tier; paged-in-memory
    /// alone covers non-hybrid topologies). Empty means no directory has
    /// been selected yet. cacheMode resolves whether a disk tier is needed.
    public var kvCacheDir: String = "" { didSet { disposableKVCache = false } }
    /// Active request pages, independent of the reusable prefix cache.
    public var activeKVSpillDirectory: URL?
    var resolvedActiveKVSpillDirectory: URL {
        (activeKVSpillDirectory ?? FileManager.default.temporaryDirectory).resolvingSymlinksInPath()
    }

    func validateActiveKVSpillDirectory() throws {
        guard activeKVSpillDirectory != nil else { return }
        let directory = resolvedActiveKVSpillDirectory
        let values = try? directory.resourceValues(forKeys: [.isDirectoryKey, .isWritableKey])
        guard values?.isDirectory == true, values?.isWritable == true else {
            throw ConfigError.invalidValue("--kv-spill-dir requires an existing writable directory: \(directory.path)")
        }
    }
    /// Set when `--ssm-anchor-boundaries` caused a disposable KV directory to
    /// be created that the operator did not ask for, so startup can say so.
    public var autoEnabledAnchorKVCacheDir: Bool = false
    /// True when the operator passed `--kv-cache-dir` (even an empty value):
    /// empty explicit paths fail if the model requires disk-backed reuse.
    public private(set) var kvCacheDirExplicit = false
    /// Recompute intermediate recurrent states for paged reuse. The named
    /// Qwen4 disk preset can instead reuse its captured boundary snapshots.
    public var enableSSMReDerive: Bool = true
    /// vmlx-swift compiled (graph-traced + replayed) decode. Trace once,
    /// replay per token; an evidence-based decode lever for long-context
    /// workloads.
    public var enableCompiledDecode: Bool = false
    /// Skip the compiled promote+trace setup when the prefill offset already
    /// exceeds this many tokens (nil = no threshold; the upstream default
    /// traces a buffer sized promptOffset + maxTokens, a multi-minute
    /// prefill tax at 45K on hybrid models). 0 = never compile.
    public var compiledDecodeMaxPromptOffset: Int? = nil
    /// EXPERIMENTAL bounded-window probe: caps the rotating-KV ring size;
    /// decode attention scans at most the ring (sink + recent window).
    /// Correctness-bounded only (a full-attention model loses context
    /// beyond the window). 0/nil = ring sized to maxKVSize (default).
    public var maxKVWindowSize: Int = 0
    /// Mei patch 0005 (default OFF): store SSM companion anchors at the
    /// first K chat role-turn boundaries (early structural offsets), so a
    /// mid-transcript diverging agentic edit can restore from a retained
    /// boundary instead of full-prefilling. 0 = upstream behavior exactly.
    /// TTFT/latency lever only; never a decode tok/s lever.
    public var ssmAnchorBoundaryCount: Int = 0
    /// Legacy request, rejected when true because the runtime uses owned weights.
    public var useMmapSafetensors: Bool = false
    /// Request the runtime's bounded GPU residency lease. The runtime may decline
    /// a request that does not fit the device/system budget.
    public var keepModelInMemory: Bool = true

    /// Bounded admission queue length: how many requests may wait for an
    /// execution slot (0 = no queue: reject whenever every slot is busy).
    /// Over-limit arrivals get HTTP 429 `queue_full`. Provisional default;
    /// the plan's stage-7 benchmark sets the final values (see
    /// docs/INFERENCE-SCHEDULING.md).
    public var maxQueueDepth: Int = 32
    /// Queue wait budget in milliseconds before a waiting request is refused
    /// with HTTP 503 `queue_timeout` (0 = wait forever). Provisional default
    /// like `maxQueueDepth`.
    public var queueWaitTimeoutMilliseconds: Int = 600_000
    /// Maximum number of generations that may run at once. **1 is the
    /// default strict single-flight mode** — byte-compatible with 0.8.0,
    /// including when this flag is absent. 2 is shipped as the explicit
    /// opt-in bounded-overlap mode (stage 5+ of the plan), for operators
    /// who accept the measured trade-offs; values outside 1...2 are
    /// rejected at parse time. The overlap mode never changes the default
    /// behavior of a process started without this flag.
    public var maxActiveGenerations: Int = 1

    public init(modelDirectory: String, servedModelID: String) {
        self.modelDirectory = modelDirectory
        self.servedModelID = servedModelID
    }

    /// KV capacity bound: the cache must hold the full context plus a
    /// generation headroom window.
    public var maxKVSize: Int { contextCap }

    mutating func applyMajoranaDefaults() {
        if !temperatureExplicit { temperature = 1; temperatureExplicit = false }
        if !topPExplicit { topP = 0.95; topPExplicit = false }
        if !topKExplicit { topK = 64; topKExplicit = false }
    }

    /// Apply the selected Inkling bundle's sampler unless the operator set an override.
    mutating func applyInklingGenerationDefaults() throws {
        if isInklingMini {
            struct InklingDefaults: Decodable {
                let temperature: Float
                let top_p: Float?
                let top_k: Int?
            }
            let url = URL(fileURLWithPath: modelDirectory).appendingPathComponent("generation_config.json")
            let defaults = try JSONDecoder().decode(InklingDefaults.self, from: Data(contentsOf: url))
            guard defaults.temperature.isFinite, defaults.temperature >= 0,
                  (0...1).contains(defaults.top_p ?? 1), (defaults.top_k ?? 0) >= 0 else {
                throw ConfigError.invalidValue("Inkling bundle has invalid sampling defaults")
            }
            if !temperatureExplicit { temperature = defaults.temperature; temperatureExplicit = false }
            if !topPExplicit { topP = defaults.top_p ?? 1; topPExplicit = false }
            if !topKExplicit { topK = defaults.top_k ?? 0; topKExplicit = false }
        }
    }

    /// Instance-specific disposable KV cache location for the model-aware safe
    /// default. Lives under the OS temp directory: OS-reclaimed, never
    /// pollutes a project directory. A random instance component prevents
    /// two servers with the same served ID sharing mutable cache storage.
    /// Explicit --kv-cache-dir is required for intentional persistence.
    public static func defaultDisposableKVCacheDir(servedModelID: String) -> String {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("mei-kv-cache", isDirectory: true)
        return root
            .appendingPathComponent(sanitizedModelKey(servedModelID), isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
            .path
    }

    /// Model IDs contain '/' (org/repo) and often spaces (quant labels);
    /// collapse everything non-safe into a single path component.
    private static func sanitizedModelKey(_ servedModelID: String) -> String {
        let key = String(servedModelID.map { ch in
            ch.isLetter || ch.isNumber || ch == "-" || ch == "_" || ch == "." ? ch : "-"
        })
        return ["", ".", ".."].contains(key) ? "model" : key
    }
}

public enum ConfigError: LocalizedError, CustomStringConvertible {
    case missingRequired(String)
    case invalidValue(String)

    public var errorDescription: String? { description }

    public var description: String {
        switch self {
        case .missingRequired(let field):
            "missing required flag: \(field)"
        case .invalidValue(let message):
            "invalid flag value: \(message)"
        }
    }
}

public extension ServerConfig {
    /// - Parameter recommendedWorkingSetBytes: the device's Metal recommended
    ///   working set, injected so tests can exercise both sides of the
    ///   affordability check. Defaults to asking the GPU.
    /// - Parameter modelCache: Override the default model cache for isolated tests.
    static func parse(
        arguments: [String] = Array(CommandLine.arguments.dropFirst()),
        recommendedWorkingSetBytes: @autoclosure () -> Int? = GPU.maxRecommendedWorkingSetBytes().map { Int($0) },
        environment: [String: String] = ProcessInfo.processInfo.environment,
        modelCache: URL? = nil,
        defaultConfigURL: URL? = nil,
        useSavedConfig: Bool = true
    ) throws -> ServerConfig {
        try parse(arguments: arguments, recommendedWorkingSetBytes: recommendedWorkingSetBytes(),
                  environment: environment, modelCache: modelCache, defaultConfigURL: defaultConfigURL,
                  useSavedConfig: useSavedConfig, setupHardware: SetupHardware.scan())
    }

    // Scan only when restoring a saved setup. Tests can supply the hardware
    // used to create their fixture, independent of other apps on this Mac.
    internal static func parse(
        arguments: [String], recommendedWorkingSetBytes: @autoclosure () -> Int?,
        environment: [String: String], modelCache: URL?, defaultConfigURL: URL?,
        useSavedConfig: Bool = true, setupHardware: @autoclosure () -> SetupHardware
    ) throws -> ServerConfig {
        var selectedModel: String?
        var modelDirectory: String?
        var savedConfigURL: URL?
        var servedModelID: String?
        var requestedOptimizationProfile: ModelOptimizationProfile = .auto
        var prefillStepSizeExplicit = false
        var contextCapExplicit = false
        var contextOptionExplicit = false
        var inklingOptIn: Bool?
        var modelProfileExplicit = false
        var ssmAnchorBoundariesExplicit = false
        var mlxPressExplicit = false
        var cacheTuningExplicit = false
        var config = ServerConfig(modelDirectory: "", servedModelID: "")

        var index = 0
        while index < arguments.count {
            let flag = arguments[index]
            func value() throws -> String {
                index += 1
                guard index < arguments.count else {
                    throw ConfigError.invalidValue("\(flag) requires a value")
                }
                return arguments[index]
            }
            switch flag {
            case "--model": selectedModel = try value()
            case "--enable-neutrino": config.enableNeutrino = true
            case "--neutrino-expand-core": config.neutrinoExpandCore = true
            case "--model-dir": modelDirectory = try value()
            case "--config": savedConfigURL = URL(fileURLWithPath: try value())
            case "--served-model-id": servedModelID = try value()
            case "--enable-inkling-mini": inklingOptIn = try parseBool(flag, value())
            case "--host": config.host = try value()
            case "--port":
                config.port = try parseInt(flag, value())
            case "--context-cap":
                let argument = try value()
                contextOptionExplicit = true
                config.automaticContext = argument == "auto"
                contextCapExplicit = !config.automaticContext
                config.contextCap = config.automaticContext ? Self.defaultContextCap : try parseInt(flag, argument)
            case "--max-tokens":
                config.maxTokensDefault = try parseInt(flag, value())
                config.maxTokensExplicit = true
            case "--prefill-step-size":
                config.prefillStepSize = try parseInt(flag, value())
                prefillStepSizeExplicit = true
                config.automaticInklingPrefill = false
            case "--kv-bits":
                config.kvBits = try parseInt(flag, value())
            case "--kv-group-size":
                config.kvGroupSize = try parseInt(flag, value())
            case "--quantized-kv-start":
                config.quantizedKVStart = try parseInt(flag, value())
            case "--temperature":
                config.temperature = try parseFloat(flag, value())
            case "--top-p":
                config.topP = try parseFloat(flag, value())
            case "--top-k":
                config.topK = try parseInt(flag, value())
            case "--min-p":
                config.minP = try parseFloat(flag, value())
            case "--repetition-penalty":
                config.repetitionPenalty = try parseFloat(flag, value())
            case "--presence-penalty":
                config.presencePenalty = try parseFloat(flag, value())
            case "--frequency-penalty":
                config.frequencyPenalty = try parseFloat(flag, value())
            case "--emit-reasoning":
                config.emitReasoning = try parseBool(flag, value())
            case "--gemma-thinking-limit":
                // Old launch scripts can keep running, but no longer set policy for every request.
                _ = try parseInt(flag, value())
                FileHandle.standardError.write(Data("mei: remove --gemma-thinking-limit. Gemma now reserves answer space automatically.\n".utf8))
            case "--enable-thinking":
                config.enableThinking = try parseBool(flag, value())
            case "--glimmer-vision":
                config.glimmerVision = true
            case "--reasoning-effort":
                config.reasoningEffort = try value()
            case "--max-cache-slot-tokens":
                cacheTuningExplicit = true
                config.maxCacheSlotTokens = try parseInt(flag, value())
            case "--cache-reuse":
                config.cacheReuse = try parseBool(flag, value())
            case "--cache-mode":
                guard let mode = CacheMode(rawValue: try value()) else {
                    throw ConfigError.invalidValue("--cache-mode expects auto, off, memory, or disk")
                }
                config.cacheMode = mode
            case "--mlxpress":
                config.mlxPressPolicy = try WeightAdvicePolicy(value())
                config.mlxPressPolicySource = "cli"
                mlxPressExplicit = true
            case "--log-requests":
                config.logRequests = try parseBool(flag, value())
            case "--request-log":
                config.requestLogPath = try value()
            case "--memory-limit-bytes":
                config.memoryLimitBytes = try parseInt(flag, value())
            case "--cache-limit-bytes":
                config.cacheLimitBytes = try parseInt(flag, value())
            case "--prefix-cache-limit-bytes":
                cacheTuningExplicit = true
                config.prefixCacheLimitBytes = try parseInt(flag, value())
            case "--kv-cache-dir":
                config.kvCacheDir = try value()
                config.kvCacheDirExplicit = true
            case "--kv-spill-dir":
                let path = try value()
                guard !path.isEmpty else {
                    throw ConfigError.invalidValue("--kv-spill-dir requires a directory path")
                }
                config.activeKVSpillDirectory = URL(fileURLWithPath: path, isDirectory: true)
            case "--ssm-rederive":
                cacheTuningExplicit = true
                config.enableSSMReDerive = try parseBool(flag, value())
            case "--compiled-decode":
                config.enableCompiledDecode = try parseBool(flag, value())
            case "--compiled-decode-threshold":
                config.compiledDecodeMaxPromptOffset = try parseInt(flag, value())
            case "--max-kv-window":
                config.maxKVWindowSize = try parseInt(flag, value())
            case "--model-profile":
                let raw = try value()
                modelProfileExplicit = true
                if raw.lowercased() == "none" {
                    config.modelTuning = nil
                    break
                }
                guard let tuning = ModelTuningRegistry.named(raw) else {
                    throw ConfigError.invalidValue(
                        "--model-profile '\(raw)' is not a supported model. "
                        + "Known profiles: "
                        + ModelTuningRegistry.names.joined(separator: ", ")
                        + ". Omit the flag for automatic selection, or use none for architecture defaults.")
                }
                config.modelTuning = tuning
            case "--ssm-anchor-boundaries":
                config.ssmAnchorBoundaryCount = try parseInt(flag, value())
                ssmAnchorBoundariesExplicit = true
            case "--load-mmap":
                config.useMmapSafetensors = try parseBool(flag, value())
            case "--keep-model-in-memory":
                config.keepModelInMemory = try parseBool(flag, value())
            case "--max-queue-depth":
                config.maxQueueDepth = try parseInt(flag, value())
            case "--queue-wait-ms":
                config.queueWaitTimeoutMilliseconds = try parseInt(flag, value())
            case "--max-active-generations":
                // Explicit opt-in bounded overlap. The settled plan caps the
                // experiment at two active generations and keeps one as the
                // default; anything else is a configuration error, not a
                // silently-clamped request.
                let requested = try parseInt(flag, value())
                guard (1...2).contains(requested) else {
                    throw ConfigError.invalidValue(
                        "--max-active-generations must be 1 (strict single-flight, default) "
                        + "or 2 (opt-in bounded overlap); got \(requested). Values above 2 are "
                        + "not supported: Mei has no continuous batching and no preemption.")
                }
                config.maxActiveGenerations = requested
            case "-h", "--help":
                print(usage)
                exit(0)
            default:
                throw ConfigError.invalidValue("unknown option \(flag)")
            }
            index += 1
        }

        let saved: SavedServerConfig?
        if let savedConfigURL {
            saved = try SavedServerConfig.read(from: savedConfigURL, required: true)
        } else if useSavedConfig, modelDirectory == nil {
            let url = defaultConfigURL ?? SavedServerConfig.defaultURL
            // An explicit model launch can proceed even when the automatic
            // config is invalid. With no model selector, surface the repair.
            if selectedModel == nil {
                saved = try SavedServerConfig.read(from: url, required: false)
            } else {
                saved = try? SavedServerConfig.read(from: url, required: false)
            }
        } else {
            saved = nil
        }
        let explicitModel = selectedModel != nil
        if selectedModel == nil, modelDirectory == nil {
            selectedModel = saved?.defaultModel
        }

        if let selectedModel {
            guard modelDirectory == nil else {
                throw ConfigError.invalidValue("use either --model or --model-dir")
            }
            if selectedModel == NativeGlimmer.retiredName {
                throw ConfigError.invalidValue(NativeGlimmer.migration)
            }
            guard let artifact = ModelPull.Artifact.named(selectedModel) else {
                throw ConfigError.invalidValue("unknown model '\(selectedModel)'; run mei setup or choose from \(ModelPull.names.joined(separator: ", "))")
            }
            let directory = artifact.destination(in: modelCache ?? ModelPull.modelCache)
            let marker = artifact.name == Majorana.name ? Majorana.marker(in: URL(fileURLWithPath: directory)) : "config.json"
            let configPath = URL(fileURLWithPath: directory).appendingPathComponent(marker).path
            guard FileManager.default.isReadableFile(atPath: configPath) else {
                throw ConfigError.invalidValue("model '\(selectedModel)' is missing from \(directory); run mei pull \(artifact.name)")
            }
            modelDirectory = directory
        }
        guard let modelDirectory else {
            throw ConfigError.missingRequired("--model or --model-dir")
        }
        // The served ID is a contract with clients, not a tuning knob: it is
        // whatever they will put in the "model" field. When the operator does
        // not state one, default to the selected model name or the bundle's
        // directory name and say so at startup.
        //
        // Deliberately NOT inferred from the bundle: config.json carries no
        // name or path field, and a README's front-matter names the base model
        // rather than the artifact — checked across every model in the bench
        // repo, where served IDs are HF-style org/name while directories carry
        // only the name (and one has `-aligned` appended). Guessing the org
        // would produce confidently wrong IDs.
        let resolvedServedModelID = servedModelID ?? selectedModel
            ?? URL(fileURLWithPath: modelDirectory).lastPathComponent
        config.servedModelIDWasDefaulted = (servedModelID == nil)
        config.modelDirectory = modelDirectory
        config.servedModelID = resolvedServedModelID

        let modelURL = URL(fileURLWithPath: modelDirectory)
        if config.neutrinoExpandCore && !config.enableNeutrino {
            throw ConfigError.invalidValue("--neutrino-expand-core requires --enable-neutrino")
        }
        if config.enableNeutrino {
            guard selectedModel == nil, !config.glimmerVision, inklingOptIn == nil,
                  !modelProfileExplicit, config.maxActiveGenerations == 1, !config.enableCompiledDecode,
                  config.kvBits == nil, config.maxKVWindowSize == 0, config.ssmAnchorBoundaryCount == 0,
                  !config.kvCacheDirExplicit, config.cacheReuseRequested != true,
                  config.cacheMode == .auto || config.cacheMode == .off,
                  !prefillStepSizeExplicit || config.prefillStepSize == 1,
                  config.memoryLimitBytes == 0, !config.cacheLimitExplicit,
                  config.maxQueueDepth >= 0, config.queueWaitTimeoutMilliseconds >= 0 else {
                throw ConfigError.invalidValue("Neutrino-2 requires --model-dir, one slot, prefill step 1, FP16 KV and no MLX or cache overrides")
            }
            if !contextCapExplicit { config.contextCap = 8192 }
            guard (2...8192).contains(config.contextCap), config.maxTokensDefault > 0 else {
                throw ConfigError.invalidValue("Neutrino-2 requires 2...8192 context tokens and a positive reply limit")
            }
            config.automaticContext = false
            config.servedModelID = servedModelID ?? "neutrino-2"
            config.prefillStepSize = 1
            if !config.maxTokensExplicit { config.maxTokensDefault = min(2048, config.contextCap - 1) }
            config.cacheMode = .off
            config.cacheReuse = false
            if !config.temperatureExplicit { config.temperature = 0 }
            try config.resolveRuntimePolicies()
            return config
        }
        if config.glimmerVision && !NativeGlimmer.matchesConfig(modelURL) {
            throw ConfigError.invalidValue("--glimmer-vision requires the native Glimmer 1.5 bundle")
        }
        if selectedModel == Majorana.name || (selectedModel == nil && Majorana.isBundle(modelURL)) {
            let selection = selectedModel == Majorana.name && saved?.defaultModel == Majorana.name ? saved?.setup : nil
            try Majorana.configure(&config, arguments: arguments, saved: selection,
                                   explicitContext: contextOptionExplicit)
            try config.resolveRuntimePolicies()
            return config
        }
        if selectedModel == NativeGlimmer.name || (selectedModel == nil && NativeGlimmer.matchesConfig(modelURL)) {
            try NativeGlimmer.configure(&config, explicitContext: contextCapExplicit,
                                         explicitStep: prefillStepSizeExplicit)
            prefillStepSizeExplicit = true
        }
        config.isGemma = GemmaProfile.recognized(directory: modelURL)
        if selectedModel == GemmaProfile.name, !GemmaProfile.isComplete(directory: modelURL) {
            throw ConfigError.invalidValue("Incomplete Gemma checkpoint. Run mei pull \(GemmaProfile.name)")
        }

        if selectedModel == Qwen4JANGHTProfile.name {
            guard Qwen4JANGHTProfile.isComplete(directory: modelURL) else {
                throw ConfigError.invalidValue("model '\(Qwen4JANGHTProfile.name)' is incomplete or does not match the pinned text checkpoint; run mei pull \(Qwen4JANGHTProfile.name)")
            }
            config.selectedQwen4JANGHTPreset = true
            if !contextOptionExplicit {
                config.contextCap = Qwen4JANGHTProfile.context
                config.automaticContext = false
            }
            if !prefillStepSizeExplicit {
                config.prefillStepSize = QwenCachePolicy.defaultPrefillStepSize
                prefillStepSizeExplicit = true
            }
            if !config.maxTokensExplicit { config.maxTokensDefault = 8192 }
            if !config.temperatureExplicit { config.temperature = 0 }
            if config.reasoningEffort == nil { config.reasoningEffort = "high" }
            if config.cacheMode == .auto, config.cacheReuseRequested == nil, !config.kvCacheDirExplicit,
               config.ssmAnchorBoundaryCount == 0 {
                config.qwenCacheCandidate = !cacheTuningExplicit && !ssmAnchorBoundariesExplicit
                    && !modelProfileExplicit
                config.cacheMode = .off
            }
            if !config.cacheLimitExplicit { config.cacheLimitBytes = 0 }
        }

        var savedReply: Int?
        if let saved, let setup = saved.setup, selectedModel == saved.defaultModel,
           !contextOptionExplicit || !config.maxTokensExplicit {
            let directory = modelURL.resolvingSymlinksInPath()
            let fingerprint = try? PrefixCacheNamespace.fingerprint(directory)
            let hardware = setupHardware()
            let context = ContextProfile.resolve(directory: modelDirectory, fallback: Self.defaultContextCap)
            if let profile = SetupProfile.named(saved.defaultModel),
               fingerprint == setup.checkpoint, profile.recognizes(directory),
               let window = profile.window(on: hardware),
               setup.context <= profile.context, setup.context <= (context.maximum ?? Int.max) {
                let selected = SetupLimits(context: setup.context, reply: setup.reply).bounded(by: window.context)
                if !contextOptionExplicit {
                    config.automaticContext = false
                    contextCapExplicit = true
                    config.contextCap = selected.context
                    if selected.context < setup.context {
                        config.setupNotice = "using a shorter \(selected.context)-token window because less memory is available right now"
                    }
                }
                if !config.maxTokensExplicit {
                    savedReply = contextOptionExplicit ? setup.reply : selected.reply
                    config.maxTokensExplicit = true
                }
            } else if explicitModel, savedConfigURL == nil {
                config.setupNotice = "saved settings could not be applied to \(saved.defaultModel); using this launch’s model defaults. Run mei setup to choose new settings."
            } else {
                throw ConfigError.invalidValue(
                    "saved settings for \(saved.defaultModel) no longer match the checkpoint or available memory. "
                    + "Run mei setup again after restoring the model or freeing memory.")
            }
        }

        // Exact curated artifact metadata can select the same profile as an
        // explicit name. Unknown exports and an explicit opt-out do not
        // inherit guessed per-model settings.
        let hashes = modelProfileExplicit ? nil : ModelTuningIdentity.metadataHashes(modelDirectory: modelDirectory)
        if let hashes, let tuning = ModelTuningIdentity.detect(hashes: hashes) {
            config.modelTuning = tuning
            config.modelTuningWasDetected = true
        }

        // A named model profile supplies the numbers we MEASURED for that
        // model. An explicit flag still wins — the operator asked for it.
        if let tuning = config.modelTuning {
            // Naming the model selects its architecture handling too, so there
            // is no separate --optimization-profile to keep in sync.
            requestedOptimizationProfile = tuning.optimizationProfile
            // Bound freed Metal buffers independently of prefix storage.
            if !config.cacheLimitExplicit {
                config.cacheLimitBytes = 128 << 20
            }
            if !prefillStepSizeExplicit, let step = tuning.prefillStepSize {
                // A profile states the step it was MEASURED at, so naming a
                // model gives the same answers on every machine that can
                // afford it. Where the device cannot, a thin working-set
                // margin is not worth defending: clamp down and say so, rather
                // than run out of working set mid-prefill. 0.4.1 made this
                // choice silently and invisibly; the operator is told now,
                // because prefill chunking changes what the model writes.
                if step > 512,
                   !ModelOptimizationProfile.canAffordPrefill1024(
                       recommendedWorkingSetBytes: recommendedWorkingSetBytes()) {
                    config.prefillStepClampedFrom = step
                    config.prefillStepSize = tuning.constrainedPrefillStepSize
                } else {
                    config.prefillStepSize = step
                }
                prefillStepSizeExplicit = true   // keep detection from re-deriving
            }
            if !ssmAnchorBoundariesExplicit, let anchors = tuning.ssmAnchorBoundaries {
                config.ssmAnchorBoundaryCount = anchors
            }
            if !config.maxTokensExplicit, let cap = tuning.maxTokens {
                config.maxTokensDefault = cap
                config.maxTokensExplicit = true
            }
        }
        config.requestedOptimizationProfile = requestedOptimizationProfile
        config.optimizationProfile = ModelOptimizationProfile.resolve(
            requested: requestedOptimizationProfile,
            modelDirectory: modelDirectory)
        let inklingProfile = InklingSupport.profile(directory: modelDirectory)
        let isInkling = inklingProfile != nil
        config.enableInklingMini = inklingOptIn ?? isInkling
        if let inklingProfile {
            if !contextCapExplicit {
                config.contextCap = inklingProfile.defaultContext(physicalMemory: ProcessInfo.processInfo.physicalMemory)
            }
            if !prefillStepSizeExplicit {
                config.prefillStepSize = 128
                config.greedyCompletionPrefillStepSize = InklingSupport.greedyCompletionStep(
                    profile: inklingProfile, cpuBrand: InklingSupport.cpuBrand,
                    memory: ProcessInfo.processInfo.physicalMemory, cap: InklingSupport.runtimeContextCap(config))
            }
            if !config.maxTokensExplicit { config.maxTokensDefault = 4096 }
            if config.cacheMode == .auto { config.cacheMode = .off }
            if !config.cacheLimitExplicit {
                // Leave room for a long prompt after serving a prefix hit.
                config.cacheLimitBytes = config.cacheMode == .memory
                    ? 128 << 20 : 512 << 20
            }
        }
        if config.isGemma {
            if !contextCapExplicit { config.contextCap = GemmaProfile.defaultContext }
            if !config.maxTokensExplicit {
                config.maxTokensDefault = 1024
                config.maxTokensExplicit = true
            }
            if config.cacheMode == .auto, config.cacheReuseRequested == nil, !config.kvCacheDirExplicit,
               config.ssmAnchorBoundaryCount == 0 {
                config.gemmaCacheCandidate = selectedModel == GemmaProfile.name
                    && !cacheTuningExplicit && !ssmAnchorBoundariesExplicit && !modelProfileExplicit
                config.cacheMode = .off
            }
            if !config.cacheLimitExplicit { config.cacheLimitBytes = 128 << 20 }
        }
        let contextProfile = ContextProfile.resolve(directory: modelDirectory, fallback: config.contextCap)
        if config.automaticContext {
            config.contextCap = isInkling && config.cacheMode == .memory
                ? min(contextProfile.autoLimit, config.contextCap) : contextProfile.autoLimit
        } else if let maximum = contextProfile.maximum, config.contextCap > maximum {
            throw ConfigError.invalidValue("--context-cap exceeds the model maximum of \(maximum)")
        }
        if let savedReply {
            config.maxTokensDefault = min(savedReply, config.contextCap > 1 ? config.contextCap - 1 : 1)
        }
        if !prefillStepSizeExplicit, !isInkling {
            config.prefillStepSize = ModelOptimizationProfile.prefillStepSize(
                modelDirectory: config.modelDirectory,
                profile: config.optimizationProfile,
                recommendedWorkingSetBytes: recommendedWorkingSetBytes())
        }

        if !config.maxTokensExplicit, !isInkling,
           let profileMax = config.optimizationProfile.defaultMaxTokens {
            config.maxTokensDefault = profileMax
        }

        if config.isNativeGlimmer {
            try NativeGlimmer.validate(&config)
        }
        if !mlxPressExplicit,
           let key = ["MLXPRESS", "JANGPRESS"].first(where: { environment[$0] != nil }) {
            config.mlxPressPolicy = try WeightAdvicePolicy(environment[key]!)
            config.mlxPressPolicySource = "environment:" + key
        }
        try config.resolveRuntimePolicies()
        if config.selectedQwen4JANGHTPreset {
            QwenCachePolicy.applyDiskDefaults(to: &config, cacheTuningExplicit: cacheTuningExplicit)
        }

        guard config.prefillStepSize > 0 else {
            throw ConfigError.invalidValue("--prefill-step-size must be > 0")
        }
        guard config.contextCap > 0 else {
            throw ConfigError.invalidValue("--context-cap must be > 0")
        }
        guard config.maxQueueDepth >= 0 else {
            throw ConfigError.invalidValue("--max-queue-depth must be >= 0 (0 = no queue)")
        }
        guard config.queueWaitTimeoutMilliseconds >= 0 else {
            throw ConfigError.invalidValue("--queue-wait-ms must be >= 0 (0 = wait forever)")
        }
        guard config.prefixCacheLimitBytes > 0 else {
            throw ConfigError.invalidValue("--prefix-cache-limit-bytes must be > 0")
        }
        try config.applyInklingGenerationDefaults()
        return config
    }

    static let usage = """
    mei — native Swift/MLX OpenAI-compatible inference server

    Usage: mei [--model NAME | --model-dir DIR] [--config FILE] [options]

    Model selection:
      --model NAME           Use a named model downloaded with mei pull
      --model-dir DIR        Local copy of a supported model bundle.
      --config FILE          Read the default model from FILE (default: ~/.config/mei/config.json)
      --served-model-id ID   Exact model ID served by GET /v1/models
    Setup:
      mei setup [--model NAME]  Choose a model and save its startup settings.
    Fetching a model:
      mei pull <model> [--dest DIR] [--dry-run]
                             Download the exact repo and revision Mei uses for
                             the named model and verify its files. Uses the `hf` CLI.

    Neutrino-2 (macOS 26+, Apple Silicon):
      --enable-neutrino      Use a local --model-dir with the Mac weights, tokenizer and chat template.
      --neutrino-expand-core Use more unified memory for faster decode. See docs/NEUTRINO.md.
      Powered by Neutrino, Fermion Research

    Majorana 1:
      Local text chat only. Runs in Mei’s MLX engine on 127.0.0.1.
      Supports model selection, --port, --context-cap (auto or 512–32768) and
      --max-tokens (default reply length).

      --model-profile NAME   Override automatic measured model settings (none disables):
                             \(ModelTuningRegistry.names.joined(separator: " | "))
                             Selects architecture handling, prefill step, anchor
                             boundaries and max-tokens together. Omit it for
                             automatic selection from supported bundle metadata.
                             Explicit flags always win over the profile.
      --version               Print the Mei release version

    Network:
      --host HOST            (default 127.0.0.1)
      --port PORT            (default 8024)

    Context / capacity:
      --context-cap TOKENS   Total prompt + reply tokens (default auto; numeric override)
      --max-tokens TOKENS    Server-side per-request generation cap (default 32768)
      --prefill-step-size N  Override the model’s automatic prefill chunk size.
      --kv-bits N            Quantized KV cache bits (4 or 8; nil = fp16)
      --kv-group-size N      KV quantization group size (default 64)
      --quantized-kv-start N First layer index to quantize (default 0)

    Sampling defaults (per-request override wins):
      --temperature F --top-p F --top-k N --min-p F
      --repetition-penalty F --presence-penalty F --frequency-penalty F

    Reasoning:
      --emit-reasoning BOOL     Expose reasoning_content (default true)
      --enable-thinking BOOL    Force template enable_thinking (nil = template default)
      --reasoning-effort LEVEL  Model-specific level. Qwen4 accepts off (or none), low, high, xhigh.
                                Majorana accepts none, minimal, low, medium, high (default), xhigh, max.
                                Glimmer accepts low (default), medium, high and xhigh.
                                Lower effort may shorten replies but does not disable reasoning.
      --glimmer-vision          Load Glimmer's image encoder and disable draft decoding.

    Caching:
      --cache-reuse BOOL        In-process KV/prefix reuse across turns (default true)
      --max-cache-slot-tokens N Reset the reused slot above this size (default 131072)

    Scheduling (strict single-flight execution with bounded admission;
    see docs/INFERENCE-SCHEDULING.md):
      --max-queue-depth N    How many requests may wait for the execution slot
                             (default 32; 0 = no queue, refuse immediately
                             whenever the slot is busy). Over-limit requests
                             get HTTP 429 queue_full.
      --queue-wait-ms N      Queue wait budget in milliseconds before a
                             waiting request gets HTTP 503 queue_timeout
                             (default 600000; 0 = wait forever). Requests
                             cancelled while queued or running are removed
                             without a success finish; a request body may
                             carry the Mei-local \"mei_priority\" field
                             (\"interactive\" default, or \"background\";
                             the standard \"priority\" field is ignored).
      --max-active-generations N
                             How many generations may run at once: 1
                             (default) = strict single-flight; 2 = explicit
                             opt-in bounded overlap. The overlap mode is an
                             experiment with measured trade-offs; the default
                             never changes without this flag.

    Memory:
      --memory-limit-bytes N    Explicit MLX allocator limit (0/omitted = backend
                                default, reported by /v1/mei/status;
                                set this when the default limit is below the
                                model working set, which otherwise hangs)
      --cache-mode MODE         Prefix reuse: auto (default), off, memory, disk.
                                Auto selects disk when required by the model.
                                Explicit memory refuses unsupported topologies.
      --keep-model-in-memory BOOL
                                Request bounded GPU residency (default true).
                                False leaves residency to the OS/runtime.
                                Weights use owned storage. Old --load-mmap true
                                and non-off --mlxpress settings are rejected.
      --cache-limit-bytes N     Freed allocator buffer cache. Use 0 to disable.
                                Groot and Gemma default to 128 MiB.
                                Inkling Q4 uses 128 MiB with prefix memory
                                reuse and 512 MiB otherwise.
      --prefix-cache-limit-bytes N Retained prefix KV/companion budget
                                (default 536870912; separate from buffer pool)
      --kv-cache-dir DIR        Explicit disk-cache directory. Omit for an
                                instance-specific temporary path when disk is
                                selected. The CLI cleans its temporary cache on
                                Ctrl-C or SIGTERM. Conflicts with memory/off modes.
                                Legacy --cache-reuse remains supported; prefer
                                --cache-mode for new configurations.
      --kv-spill-dir DIR        Existing writable directory for active SSD KV.
                                Defaults to the system temporary directory.

    Misc:
      --log-requests BOOL  Log each request's token counts (default false)
      --request-log PATH   Append one JSON line per generation run to PATH:
                              prompt/cached/completion tokens, prefill_ms,
                              generate_ms, wall_ms and tok/s. Covers every
                              response path, including streaming turns that
                              never ask for a usage block.
      --compiled-decode BOOL  Graph-traced compiled decode (default false)
      --compiled-decode-threshold N  Skip compiled promote+trace when the
                              prefill offset exceeds N tokens (nil = no
                              threshold; 0 = never compile). The upstream
                              default traces a promptOffset-sized buffer,
                              which is a multi-minute prefill tax at 45K.
      --max-kv-window N          EXPERIMENTAL: cap the rotating-KV ring at
                              N tokens (attention scans at most the ring).
                              Correctness-bounded only; 0 = default ring.
      --ssm-anchor-boundaries K  EXPERIMENTAL (patch 0005, default off):
                              store SSM companion anchors at the first K
                              chat role-turn boundaries so a diverging
                              agentic edit restores from a boundary instead
                              of full-prefilling (TTFT lever; 0 = upstream).
      -h, --help
    """

    private static func parseInt(_ flag: String, _ raw: String) throws -> Int {
        guard let value = Int(raw) else {
            throw ConfigError.invalidValue("\(flag) expects an integer, got '\(raw)'")
        }
        return value
    }

    private static func parseFloat(_ flag: String, _ raw: String) throws -> Float {
        guard let value = Float(raw) else {
            throw ConfigError.invalidValue("\(flag) expects a number, got '\(raw)'")
        }
        return value
    }

    private static func parseBool(_ flag: String, _ raw: String) throws -> Bool {
        switch raw.lowercased() {
        case "1", "true", "yes", "on": return true
        case "0", "false", "no", "off": return false
        default:
            throw ConfigError.invalidValue("\(flag) expects true/false, got '\(raw)'")
        }
    }
}
