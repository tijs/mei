import Foundation

/// Validated startup settings. Parsing already applies artifact, hardware and
/// explicit CLI precedence. Programmatic callers start with requested settings;
/// both paths freeze the result before touching process-wide kernel switches.
public struct ResolvedServingPlan: Sendable {
    public let config: ServerConfig

    public static func parse(arguments: [String]) throws -> Self {
        try Self(resolved: ServerConfig.parse(arguments: arguments))
    }

    public init(requested: ServerConfig) throws {
        var config = requested
        if NativeGlimmer.matchesConfig(URL(fileURLWithPath: config.modelDirectory)) {
            if !config.isNativeGlimmer {
                let defaults = ServerConfig(modelDirectory: config.modelDirectory, servedModelID: config.servedModelID)
                if config.maxTokensDefault != defaults.maxTokensDefault { config.maxTokensExplicit = true }
                try NativeGlimmer.configure(&config,
                    explicitContext: !config.automaticContext || config.contextCap != defaults.contextCap,
                    explicitStep: config.prefillStepSize != defaults.prefillStepSize)
            }
            try NativeGlimmer.validate(&config)
        }
        if !config.isMajorana, Majorana.isBundle(URL(fileURLWithPath: config.modelDirectory)) {
            let explicit = !config.automaticContext || config.contextCap != ServerConfig.defaultContextCap
            if explicit { config.automaticContext = false }
            try Majorana.configure(&config, arguments: [], saved: nil, explicitContext: explicit)
        }
        try config.resolveRuntimePolicies()
        try config.applyInklingGenerationDefaults()
        try self.init(resolved: config)
    }

    private init(resolved requested: ServerConfig) throws {
        var config = requested
        try config.validateActiveKVSpillDirectory()
        if #available(macOS 26.2, *) {
            config.inklingOptimization = InklingOptimization.select(
                config, cpuBrand: InklingSupport.cpuBrand, memory: ProcessInfo.processInfo.physicalMemory,
                environment: ProcessInfo.processInfo.environment, supportsMPP: true)
        }
        self.config = config
    }

    /// Optional automatic reuse must never make an otherwise valid launch fail.
    /// Explicit directory requests retain their normal error handling.
    package func prepareCLI() throws -> (Self, DisposableCache?) {
        if config.gemmaCacheCandidate || (config.isGemma && config.cacheMode == .memory),
           GemmaPromptCache.supports(config, cpu: InklingSupport.cpuBrand,
                                     memory: ProcessInfo.processInfo.physicalMemory) {
            var candidate = config
            if candidate.gemmaCacheCandidate { candidate.cacheMode = .auto }
            candidate.prefixCacheLimitBytes = min(candidate.prefixCacheLimitBytes, GemmaPromptCache.ceiling)
            candidate.useGemmaPromptCache = true
            try candidate.resolveRuntimePolicies()
            return (try Self(resolved: candidate), nil)
        }
        guard config.qwenCacheCandidate,
              QwenCachePolicy.supports(config, cpu: InklingSupport.cpuBrand,
                  memory: ProcessInfo.processInfo.physicalMemory,
                  available: QwenCachePolicy.availableBytes()) else {
            return (self, try DisposableCache(config))
        }
        return try claimingQwenCache(using: DisposableCache.init)
    }

    func claimingQwenCache(
        using claim: (ServerConfig) throws -> DisposableCache?
    ) throws -> (Self, DisposableCache?) {
        var candidate = config
        candidate.automaticQwenCache = true
        candidate.cacheMode = .auto
        candidate.enableSSMReDerive = false
        try candidate.resolveRuntimePolicies()
        let plan = try Self(resolved: candidate)
        do {
            guard let cache = try claim(plan.config) else { return (self, nil) }
            return (plan, cache)
        } catch {
            print("mei: temporary Qwen4 cache unavailable (\(error)), continuing without prefix reuse")
            return (self, nil)
        }
    }

    /// Loader-only: the same switches must govern CLI and library launches.
    func applyRuntimeEnvironment() {
        if config.isInklingMini {
            if let optimization = config.inklingOptimization {
                for (name, value) in optimization.kernelDefaults { setenv(name, value, 0) }
                print("mei: automatic Inkling \(optimization.description) optimization selected")
            }
            let kernelCap = InklingSupport.runtimeContextCap(config)
            InklingSupport.applyRuntimeEnvironment(modelDirectory: config.modelDirectory, contextCap: kernelCap)
            print("mei: Inkling 2 Mini text profile selected")
        }
        config.optimizationProfile.applyRuntimeEnvironment(
            force: config.requestedOptimizationProfile.isQwen35MoE && !config.modelTuningWasDetected,
            modelDirectory: config.modelDirectory)
        if let tuning = config.modelTuning {
            let kernelEnvironment = tuning.retainedKernelEnvironment(
                prefillStepSize: config.prefillStepSize,
                compiledDecode: config.enableCompiledDecode,
                environment: ProcessInfo.processInfo.environment)
            for (name, value) in kernelEnvironment {
                setenv(name, value, 0)
            }
            if !kernelEnvironment.isEmpty {
                print("mei: model profile selected eligible Groot blocked prefill with stock decode (prefill \(config.prefillStepSize))")
            }
        }
        print("mei: optimization profile \(config.optimizationProfile.rawValue) (requested \(config.requestedOptimizationProfile.rawValue), prefill \(config.prefillStepSize), compiled-decode \(config.enableCompiledDecode), kv-window \(config.maxKVWindowSize), ssm-anchors \(config.ssmAnchorBoundaryCount))")
        // If the operator sets no flags, the profile is choosing for them — so
        // say what it chose. Silent auto-tuning is only an improvement if it is
        // visible when something looks wrong.
        if config.optimizationProfile.isQwen35MoE {
            let compile = ProcessInfo.processInfo.environment["VMLX_ENABLE_UNSAFE_COMPILE"] ?? "unset"
            let fused = ProcessInfo.processInfo.environment["VMLX_FUSED_GATE_UP_CACHE_LIMIT_BYTES"] ?? "unset"
            print("mei: profile applied max-tokens \(config.maxTokensDefault)"
                + ", unsafe-compile \(compile), fused-gate-up-limit \(fused)")
        }
        if config.modelTuning == nil, config.optimizationProfile.isQwen35MoE {
            // Architecture fields alone cannot identify these models. If no
            // curated fingerprint matches, explain the safe fallback and the
            // available explicit profiles.
            print("mei: no supported artifact profile recognized; serving on architecture "
                + "defaults, which are safe but not tuned. If this is a "
                + "supported model, naming it loads its measured settings: "
                + ModelTuningRegistry.names.joined(separator: ", "))
        }
        if let tuning = config.modelTuning {
            print("mei: model profile \(tuning.name) (\(config.modelTuningWasDetected ? "automatic" : "explicit")) — \(tuning.model)")
            if let clamped = config.prefillStepClampedFrom {
                print(ModelOptimizationProfile.prefillClampMessage(
                    from: clamped, to: config.prefillStepSize))
            }
        }
    }
}
