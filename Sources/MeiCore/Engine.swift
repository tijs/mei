import Foundation
import MLX
import MLXLMCommon
import MLXLLM
import MLXVLM
import VMLXTokenizerBridge
import VMLXTokenizers
import os

/// Minimal unchecked box for crossing non-Sendable model references out of
/// the container actor, mirroring vmlx-swift's own `SendableBox` idiom.
final class MeiBox<Value>: @unchecked Sendable {
    var value: Value
    init(_ value: Value) { self.value = value }
}

public enum EngineError: LocalizedError, Sendable {
    case modelDirectoryMissing(String)
    case overContextCap(promptTokens: Int, cap: Int)
    case memoryCapacity(required: Int, available: Int)
    case criticalMemoryPressure
    case invalidOutputLimit
    case emptyPrompt
    case generationFailed(String)
    case modelNotLoaded

    public var errorDescription: String? {
        switch self {
        case .modelDirectoryMissing(let path):
            "model directory does not exist: \(path)"
        case .overContextCap(let promptTokens, let cap):
            "request exceeded context cap: \(promptTokens) prompt tokens leave no space for a reply within \(cap) total tokens"
        case .memoryCapacity(let required, let available):
            "request needs \(required) total tokens; current memory headroom allows \(available). Retry later or shorten the request."
        case .invalidOutputLimit:
            "max_tokens must be positive"
        case .criticalMemoryPressure:
            "generation interrupted by critical memory pressure; discard incomplete output"
        case .emptyPrompt:
            "request prompt was empty after tokenization"
        case .generationFailed(let message):
            "generation failed: \(message)"
        case .modelNotLoaded:
            "model is not loaded"
        }
    }
}

/// One generation event, exposed by the streaming path and consumed by the
/// router's SSE mapper. The non-streaming path assembles these internally.
public enum StreamEvent: Sendable {
    case chunk(String)
    case reasoning(String)
    case prefill(completed: Int, total: Int)
    case toolCall(index: Int, call: GenerationRun.ToolCallEmitting)
    case toolCallDelta(SSEChatChunk.DeltaToolCall)
    case finish(GenerationRun)
}

/// Engine is an inference actor: generations are admitted through a
/// bounded, priority-ordered queue (`RequestScheduler`) that preserves the
/// serialization guarantees and adds deterministic overload refusals plus a
/// cancellable lifecycle. The default remains strict single-flight — one
/// generation at a time — matching the benchmark's "never launch two
/// servers concurrently" discipline and keeping KV-reuse semantics
/// deterministic. Explicit opt-in bounded overlap
/// (`--max-active-generations 2`) allows at most two concurrent
/// generations; it is an experiment with its own correctness, latency, and
/// memory gates (see docs/INFERENCE-SCHEDULING.md), never the default.
/// Prompt prefill stays on the engine actor in every mode: the pinned vmlx
/// revision's model forward path is not proven safe for two concurrent
/// prefills (see artifacts/concurrent-generations-rlog.md, R4).
public actor Engine {
    private nonisolated let reservations = OSAllocatedUnfairLock(initialState: ContextReservations())
    private let contextProfile: ContextProfile
    private var gemmaPrompts = GemmaPromptCache()
    private var gemmaExpiry: Task<Void, Never>?
    private nonisolated let gemmaStats = OSAllocatedUnfairLock<MeiCacheStatus?>(initialState: nil)

    private func discardGemmaPrompts() {
        gemmaExpiry?.cancel()
        gemmaExpiry = nil
        gemmaPrompts.clear()
        let status = gemmaPrompts.status(limit: config.prefixCacheLimitBytes)
        gemmaStats.withLock { $0 = status }
    }

    private func refreshGemmaStatus() {
        let status = gemmaPrompts.status(limit: config.prefixCacheLimitBytes)
        gemmaStats.withLock { $0 = status }
        gemmaExpiry?.cancel()
        guard !gemmaPrompts.isEmpty else { return }
        gemmaExpiry = Task { [weak self] in
            do { try await Task.sleep(for: .seconds(300)) } catch { return }
            await self?.expireGemmaPrompts()
        }
    }

    private func expireGemmaPrompts() {
        if !Task.isCancelled { discardGemmaPrompts() }
    }
    private let spillGeometry: ActiveKVSpillGeometry?
    private let spillContextCap: Int?
    private nonisolated let spillColdPageBudget: Int
    private let spillWorkspaceBytes: Int
    private let spillPrefixCache: ActiveKVSpillPrefixCache?
    private nonisolated let lastSpillUsage = OSAllocatedUnfairLock<ActiveKVSpillUsage?>(initialState: nil)
    public nonisolated let contextCap: Int
    private let residentContextCap: Int

    private nonisolated let spillDirectory: URL

    private struct ContextPlacement {
        let reply: Int
        var spillBytes: Int? = nil
    }

    private nonisolated func diskHeadroom() -> Int {
        guard let available = try? spillDirectory.resourceValues(
            forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity else { return 0 }
        // Leave room for the OS, other processes and the independent prefix cache.
        return max(0, available - (4 << 30))
    }

    public nonisolated func availableContextTokens() -> Int {
        let headroom = ContextHeadroom.sample(allocatorLimit: config.memoryLimitBytes, observingOnly: true)
        let disk = spillGeometry.map { _ in diskHeadroom() } ?? 0
        return reservations.withLock { budget in
            let resident = budget.available(cap: residentContextCap, profile: contextProfile, headroom: headroom)
            guard let spillGeometry, let spillContextCap else { return resident }
            let spill = budget.availableSpill(
                cap: spillContextCap, geometry: spillGeometry, workspace: spillWorkspaceBytes,
                headroom: headroom, diskHeadroom: disk)
            return max(resident, spill)
        }
    }

    public nonisolated func activeKVSpillStatus() -> MeiActiveKVSpillStatus? {
        guard spillGeometry != nil else { return nil }
        let last = lastSpillUsage.withLock { $0 }
        return MeiActiveKVSpillStatus(
            residentContextCap: residentContextCap,
            reservedDiskBytes: reservations.withLock { $0.reservedDisk },
            lastBytesRead: last?.bytesRead, lastBytesWritten: last?.bytesWritten,
            lastPrefillBytesRead: last?.prefillBytesRead, directory: spillDirectory.path,
            decodeMode: spillColdPageBudget > 0 ? .selectedColdPages : .fullHistory,
            coldPageBudget: spillColdPageBudget)
    }

    private func reserve(_ id: UUID, prompt: Int, maxTokens: Int?) async throws -> ContextPlacement {
        let reply = try ContextReservations.replyLimit(
            prompt: prompt, requested: maxTokens ?? config.maxTokensDefault, cap: contextCap)
        let total = prompt + reply
        if !gemmaPrompts.isEmpty, !GemmaPromptCache.hasRoom(.sample(allocatorLimit: 0, observingOnly: true)) {
            discardGemmaPrompts()
        }
        if total <= residentContextCap {
            func attempt() throws -> Int {
                try reservations.withLock { budget in
                    try budget.admit(
                        id: id, cap: residentContextCap, prompt: prompt, requested: reply,
                        profile: contextProfile, headroom: .sample(allocatorLimit: config.memoryLimitBytes))
                }
            }
            do {
                let residentReply = try await admitAfterReclaim(attempt: attempt) { required, available in
                    reservations.withLock { budget in
                        let room = ContextHeadroom.sample(allocatorLimit: config.memoryLimitBytes)
                        guard budget.isIdle, room.pressure < 2,
                              required - available <= Memory.cacheMemory / contextProfile.bytesPerToken else {
                            return false
                        }
                        Memory.clearCache()
                        return true
                    }
                }
                return ContextPlacement(reply: residentReply)
            } catch EngineError.memoryCapacity where spillContextCap.map({ total <= $0 }) == true {
                // The same total may fit when active KV is disk-backed.
            }
        }
        if let spillGeometry, let spillContextCap, total <= spillContextCap,
           let liveBytes = spillGeometry.residentBytes(forTokens: total),
           let diskBytes = spillGeometry.diskBytes(forTokens: total) {
            let (ramBytes, overflow) = liveBytes.addingReportingOverflow(spillWorkspaceBytes)
            let diskRoom = diskHeadroom()
            if !overflow, reservations.withLock({ budget in
                budget.reserveSpill(
                    id: id, residentBytes: ramBytes, diskBytes: diskBytes,
                    headroom: .sample(allocatorLimit: config.memoryLimitBytes), diskHeadroom: diskRoom)
            }) {
                return ContextPlacement(reply: reply, spillBytes: diskBytes)
            }
        }
        throw EngineError.memoryCapacity(required: total, available: availableContextTokens())
    }

    private func spillCache(
        for placement: ContextPlacement, model: any LanguageModel, parameters: inout GenerateParameters
    ) throws -> [KVCache]? {
        guard let bytes = placement.spillBytes else { return nil }
        guard let model = model as? any ActiveKVSpillModel, let geometry = spillGeometry else {
            throw EngineError.generationFailed("The loaded model cannot create an active SSD KV cache")
        }
        parameters.prefillStepSize = min(parameters.prefillStepSize, geometry.prefillStepSize)
        parameters.maxKVSize = contextCap
        do {
            return try model.newSpillCache(
                parameters: parameters, directory: spillDirectory,
                pageTokens: geometry.pageTokens, byteLimit: bytes)
        } catch {
            throw spillPreparationError(error, placement: placement)
        }
    }

    private func spillPreparationError(_ error: any Error, placement: ContextPlacement) -> any Error {
        guard placement.spillBytes != nil, !(error is CancellationError) else { return error }
        spillPrefixCache?.discard()
        return EngineError.generationFailed(error.localizedDescription)
    }

    private func recordSpillUsage(_ info: GenerateCompletionInfo?) {
        let usage = info?.activeKVSpillUsage
        lastSpillUsage.withLock { $0 = usage }
        guard let usage else { return }
        if info?.generationFailure != nil { spillPrefixCache?.discard() }
        logger.info("live SSD KV read=\(usage.bytesRead) written=\(usage.bytesWritten)")
    }

    private let container: ModelContainer
    private let glimmerPrefix: DFlash2PromptCache?
    private let glimmerDrafter: DFlash2DraftModel?
    public nonisolated let config: ServerConfig
    private let usesQwen4Template: Bool
    private let logger = Logger(subsystem: "mei.engine", category: "engine")

    /// Bounded admission in front of the execution slot(s).
    /// `nonisolated let` so the status surface can read scheduling state
    /// while the actor itself is busy inside a long generation.
    private nonisolated let scheduler: RequestScheduler

    // In-process prefix reuse is owned by the container's CacheCoordinator
    // (see Engine.load): hash-chained paged KV blocks plus hybrid companion
    // state (GatedDelta), with the chat template's generation-prompt
    // suffix stripped at store time so growing transcripts hit.
    /// The tokens this chat template appends after the history to open the
    /// assistant turn, learned from the first request that renders both forms.
    /// Lets every later turn find its history boundary with array work instead
    /// of a second full render. See `historyBoundary`.
    private var generationPromptSuffix: [Int] = []
    /// Memo for `ssmAnchorOffsets`, keyed by the token prefix the offsets were
    /// derived from, so a continuing conversation never recomputes them.
    private var anchorMemo: (prefixLength: Int, hash: Int, offsets: [Int])?

    /// Immutable per-model token-fragment table for structured generation,
    /// built on the first structured request and reused for the process
    /// lifetime. The table depends only on
    /// the tokenizer and the declared vocabulary size, never on a request.
    /// The grammar state itself is per request (a fresh processor).
    private var fragmentTableCache: (any TokenFragmentTable)?
    private let usePinnedTokenProbes: Bool

    public init(
        container: ModelContainer, config: ServerConfig, loadMemory: Memory.Snapshot? = nil,
        spillGeometry: ActiveKVSpillGeometry? = nil, spillColdPageBudget: Int = 0
    ) {
        // An externally provided container may use a custom tokenizer.
        self.init(container: container, config: config, loadMemory: loadMemory,
            spillGeometry: spillGeometry, spillColdPageBudget: spillColdPageBudget,
            usePinnedTokenProbes: false)
    }

    private init(
        container: ModelContainer, config: ServerConfig, loadMemory: Memory.Snapshot?,
        spillGeometry: ActiveKVSpillGeometry?, spillColdPageBudget: Int,
        glimmerDrafter: DFlash2DraftModel? = nil, usePinnedTokenProbes: Bool
    ) {
        self.glimmerDrafter = glimmerDrafter
        // 52 layers × 2 KV heads × 128 × K/V × 2 bytes. Reserve room for draft taps.
        self.glimmerPrefix = glimmerDrafter != nil && config.cacheReuse
            ? DFlash2PromptCache(byteLimit: config.prefixCacheLimitBytes,
                                tokenLimit: min(7168, config.prefixCacheLimitBytes / (52 * 1024))) : nil
        self.usePinnedTokenProbes = usePinnedTokenProbes
        let profile = config.isMajorana ? ContextProfile.majorana : ContextProfile.resolve(
            directory: config.modelDirectory, fallback: min(config.contextCap, ServerConfig.defaultContextCap))
        self.contextProfile = profile
        let qualifiedSpillCap = spillGeometry != nil && config.kvBits == nil && config.maxKVWindowSize == 0
            ? SpillContextLimits.qualifiedCap(
                directory: config.modelDirectory, cpuBrand: InklingSupport.cpuBrand,
                memory: ProcessInfo.processInfo.physicalMemory)
            : nil
        let residentCap = config.isInklingMini && config.cacheMode == .memory
            ? InklingSupport.residentPrefixContextCap(config.contextCap) : config.contextCap
        let limits = SpillContextLimits(
            configured: config.contextCap, automatic: config.automaticContext,
            resident: residentCap, qualified: qualifiedSpillCap, modelMaximum: profile.maximum)
        let supportedSpill = limits.spill == nil ? nil : spillGeometry
        self.contextCap = limits.request
        self.spillContextCap = limits.spill
        self.residentContextCap = limits.resident
        self.spillGeometry = supportedSpill
        self.spillColdPageBudget = spillColdPageBudget
        self.spillDirectory = config.resolvedActiveKVSpillDirectory
        let prefixCapacity = supportedSpill != nil && config.cacheReuse ? config.prefixCacheLimitBytes : 0
        self.spillPrefixCache = prefixCapacity > 0
            ? ActiveKVSpillPrefixCache(maxResidentBytes: prefixCapacity) : nil
        let (workspace, overflow) = profile.workspace.addingReportingOverflow(prefixCapacity)
        self.spillWorkspaceBytes = overflow ? Int.max : workspace
        self.container = container
        self.config = config
        self.usesQwen4Template = config.selectedQwen4JANGHTPreset
            || Qwen4JANGHTProfile.usesPinnedTemplate(directory: config.modelDirectory)
        self.loadMemory = loadMemory
        self.scheduler = RequestScheduler(limits: .init(
            maxQueueDepth: config.maxQueueDepth,
            queueWaitTimeoutMilliseconds: config.queueWaitTimeoutMilliseconds,
            maxActiveGenerations: config.maxActiveGenerations))
    }

    /// Load a model from a local directory (config.json + safetensors +
    /// tokenizer files), using the pinned vmlx-swift stack.
    public static func load(config: ServerConfig) async throws -> Engine {
        try await load(plan: ResolvedServingPlan(requested: config))
    }

    public static func load(plan: ResolvedServingPlan) async throws -> Engine {
        let config = plan.config
        let configuredDirectory = URL(fileURLWithPath: config.modelDirectory, isDirectory: true)
        let persistent = config.effectiveCacheMode == .disk && !config.disposableKVCache
        let directory = config.isGemma || persistent
            ? configuredDirectory.resolvingSymlinksInPath() : configuredDirectory
        guard FileManager.default.fileExists(atPath: directory.path) else {
            throw EngineError.modelDirectoryMissing(config.modelDirectory)
        }
        // Majorana verifies the very file descriptor it maps, before any
        // packed offset reaches Metal. Other bundles use catalog recognition.
        let selected = config.isNativeGlimmer ? SetupProfile.nativeGlimmer
            : config.isMajorana ? SetupProfile.named(Majorana.name)
            : SetupProfile.all.first(where: { $0.recognizes(directory) })
        guard let profile = selected else {
            throw ConfigError.invalidValue("Unsupported or incomplete model bundle. Run mei setup to choose a supported model.")
        }
        if config.isNativeGlimmer && !NativeGlimmer.verify(directory) {
            throw ConfigError.invalidValue("Glimmer MLX verification failed. Run mei pull \(NativeGlimmer.name).")
        }
        if (profile.name == GemmaProfile.name || config.isNativeGlimmer), profile.window(on: .scan()) == nil {
            throw ConfigError.invalidValue("there is too little available memory to start \(profile.name). Close other apps and try again.")
        }
        var modelConfiguration = ModelConfiguration(directory: directory)
        if config.isInklingMini || config.isMajorana {
            modelConfiguration = ModelConfiguration(directory: directory, toolCallFormat: .inkling2,
                reasoningParserName: "inkling2")
        }
        if config.isNativeGlimmer {
            modelConfiguration = ModelConfiguration(directory: directory, toolCallFormat: .atem,
                reasoningParserName: NativeGlimmer.parserName)
        }
        plan.applyRuntimeEnvironment()
        let verifiedInklingBundle = InklingSpillQualification.verifiedBundle(
            config, cpuBrand: InklingSupport.cpuBrand, memory: ProcessInfo.processInfo.physicalMemory)
        print("mei: cache mode \(config.effectiveCacheMode.rawValue) (requested \(config.cacheMode.rawValue); \(config.cacheDecision))")
        print("mei: weight storage owned; bounded model residency requested=\(config.keepModelInMemory)")
        // A reported memory limit below the model's working set makes MLX
        // alloc calls wait on scheduled tasks instead of failing — the
        // "hang" failure mode. If the operator configured an explicit limit
        // (bytes), apply it before the allocator starts seeing load traffic.
        applyExplicitMemoryLimits(config)
        let cacheIdentity = PrefixCacheNamespace.persistentKey(for: config, loadingFrom: directory)
        let textOnly = profile.name == GemmaProfile.name && GemmaTextLoad.canSkipMedia(in: directory)
        let baseLoader = huggingFaceTokenizerLoader()
        let loader: any TokenizerLoader
        if config.isNativeGlimmer {
            loader = GlimmerTokenizerLoader(base: baseLoader)
        } else if profile.name == GemmaProfile.name {
            loader = GemmaHistory(base: baseLoader)
        } else {
            loader = baseLoader
        }
        let container = try await GemmaTextLoad.$skipMedia.withValue(textOnly) {
            if let format = config.majoranaFormat {
                guard profile.name == Majorana.name, profile.window(on: .scan()) != nil else {
                    throw ConfigError.invalidValue("Majorana requires a verified bundle and sufficient available memory")
                }
                return try await Majorana.container(directory, format: format, loader: loader,
                                                    configuration: modelConfiguration)
            }
            if config.glimmerVision {
                return try await loadModelContainer(
                    from: directory, using: loader, configuration: modelConfiguration,
                    loadConfiguration: config.modelLoadConfiguration, factory: VLMModelFactory.shared)
            }
            return try await Inkling2LoopConfiguration.$textTargetOnly.withValue(config.isInklingMini) {
                return try await NativeGlimmer.$textOnly.withValue(config.isNativeGlimmer) {
                    try await loadModelContainer(
                        from: directory,
                        using: loader,
                        configuration: modelConfiguration,
                        loadConfiguration: config.modelLoadConfiguration,
                        factory: profile.name == GemmaProfile.name || config.isNativeGlimmer ? LLMModelFactory.shared : nil
                    )
                }
            }
        }
        let environment = ProcessInfo.processInfo.environment
        if config.selectedQwen4JANGHTPreset, ProcessInfo.processInfo.physicalMemory >= 32 << 30,
           environment["VMLX_QWEN4_PLE_WARM"] == nil, environment["VMLX_QWEN4_PLE_NOCACHE"] == nil {
            print("mei: warming the Qwen4 SSD table before accepting requests")
            fflush(stdout)
            if try Qwen4JANGHTProfile.warmPLE(directory: directory) {
                print("mei: Qwen4 SSD table warmup complete")
            } else {
                print("mei: stopped Qwen4 SSD table warmup under memory pressure; rows will load on demand")
            }
        }
        // In-process multi-tier KV reuse (the benchmark's growing-transcript
        // pattern): the coordinator owns prefix matching, block hashing, and
        // hybrid companion-state (GatedDelta/SSM) restore across requests —
        // the machinery the hand-rolled exact-extension slot could not
        // provide for hybrid models. The resolved cache policy selects the
        // disk tier when required. pagedBlockSize 16 follows upstream hybrid
        // guidance (short system-only prefixes still store blocks).
        if config.isNativeGlimmer && config.cacheReuse {
            print("mei: Glimmer prompt reuse requires the verified DFlash2 draft")
        } else if config.cacheReuse && !config.useGemmaPromptCache {
            let diskEnabled = !config.kvCacheDir.isEmpty
            let diskCacheDir: URL? = diskEnabled
                ? URL(fileURLWithPath: config.kvCacheDir, isDirectory: true)
                : nil
            if diskEnabled {
                try? FileManager.default.createDirectory(
                    at: diskCacheDir!, withIntermediateDirectories: true)
            }
            // If anything was replaced while weights were being loaded, do
            // not restore or publish persistent state under either revision.
            let stableIdentity = cacheIdentity.flatMap {
                $0 == PrefixCacheNamespace.persistentKey(for: config, loadingFrom: directory) ? $0 : nil
            }
            var cacheConfig = CacheCoordinatorConfig(
                usePagedCache: !config.isInklingMini && !config.isMajorana,
                enableDiskCache: diskEnabled,
                pagedBlockSize: 16,
                maxCacheBlocks: 8192,
                maxCacheBytes: config.prefixCacheLimitBytes,
                diskCacheDir: diskCacheDir,
                enableSSMReDerive: config.enableSSMReDerive,
                modelKey: stableIdentity ?? PrefixCacheNamespace.instanceKey())
            if config.automaticQwenCache { cacheConfig.diskCacheMaxGB = 1 }
            cacheConfig.useAlignedVisitSnapshots = config.isInklingMini || config.isMajorana
            if config.isInklingMini || config.isMajorana {
                cacheConfig.visitPrefixPolicy = .vocabularyQ4At8K
            }
            await container.enableCachingAsync(config: cacheConfig)
            let topology = await container.cacheTopologySnapshot()
            let memoryTier = cacheConfig.useAlignedVisitSnapshots ? "aligned visit snapshot" : "paged in-memory"
            let tier = diskEnabled ? "disk at \(config.kvCacheDir)" : "no disk"
            print("mei: prefix cache enabled (\(memoryTier) + \(tier), retained budget \(config.prefixCacheLimitBytes) bytes); topology \(topology.topologyTags.joined(separator: " "))")

            // Recurrent state is distinct from the attention KV cache. The
            // pinned runtime can quantize supported attention layers in a
            // hybrid topology, while recurrent state remains unquantized.
            // Cross-conversation anchors still require a durable tier.
            let tags = topology.topologyTags.joined(separator: " ")
            let hasRecurrentLayers = tags.contains("mambaLayers")
                && !tags.contains("mambaLayers=0")
            if hasRecurrentLayers, config.kvBits != nil {
                print("mei: NOTE --kv-bits may quantize supported attention "
                    + "caches; recurrent state is not KV-quantized")
            }
            if !diskEnabled, config.ssmAnchorBoundaryCount > 0, hasRecurrentLayers {
                print("mei: NOTE --ssm-anchor-boundaries cannot take effect "
                    + "without a durable KV tier on this topology; pass "
                    + "--kv-cache-dir")
            }
        } else {
            print("mei: prefix cache disabled (--cache-reuse false)")
        }
        fflush(stdout)
        // loadModelContainer's LoadConfiguration applies its own memoryLimit
        // (default .fraction(0.70) of physical RAM, ~22.4GB here) over any
        // limit set before load. Re-assert the operator's explicit limit so
        // an explicit --memory-limit-bytes >= working set actually governs
        // inference (otherwise the 35B at 24GB active would hang alloca on
        // the 22.4GB default).
        applyExplicitMemoryLimits(config)
        let useQualifiedInklingSpill = verifiedInklingBundle?.isCurrent == true
        let (spillGeometry, spillColdPageBudget) = await container.perform { context in
            let inkling = context.model as? Inkling2LoopModel
            if useQualifiedInklingSpill {
                inkling?.setDefaultActiveKVSpillColdPageBudget(InklingSpillQualification.qualifiedColdPageBudget)
            }
            return ((context.model as? any ActiveKVSpillModel)?.activeKVSpillGeometry,
                    inkling?.activeKVSpillColdPageBudget ?? 0)
        }
        if spillColdPageBudget > 0 {
            print("mei: Inkling SSD decode will consider up to \(spillColdPageBudget) optional cold pages")
        }
        let draft = config.isNativeGlimmer && !config.glimmerVision
            ? NativeGlimmer.loadDraft(beside: directory) : nil
        return Engine(
            container: container, config: config, loadMemory: captureLoadMemorySnapshot(),
            spillGeometry: spillGeometry, spillColdPageBudget: spillColdPageBudget,
            glimmerDrafter: draft, usePinnedTokenProbes: config.isGemma || config.selectedQwen4JANGHTPreset
                || (config.modelTuningWasDetected &&
                    config.modelTuning?.name == "groot-19b-a3b-text"))
    }

    /// Preserve the actual load peak before starting the inference peak epoch.
    /// Resetting first made startup/loadMemory report an impossible zero peak.
    static func captureLoadMemorySnapshot() -> Memory.Snapshot {
        let snapshot = Memory.snapshot()
        Memory.peakMemory = 0
        return snapshot
    }

    /// Model loading can reset allocator policy. Reapply each operator limit
    /// independently; a cache-only cap must not require a memory-limit override.
    static func applyExplicitMemoryLimits(_ config: ServerConfig) {
        if config.memoryLimitBytes > 0 { Memory.memoryLimit = config.memoryLimitBytes }
        if config.cacheLimitExplicit { Memory.cacheLimit = config.cacheLimitBytes }
    }

    public nonisolated func runtimePolicyStatus() -> MeiRuntimePolicies {
        config.runtimePolicies()
    }

    public var servedModelID: String { config.servedModelID }

    /// MLX allocator snapshot immediately after the weights are resident.
    public private(set) var loadMemory: Memory.Snapshot?

    /// Current allocator + device report for /v1/mei/status. Uses the MLX
    /// `Memory`/`GPU` APIs (the nonexistent `get_physical_memory` Cmlx entry
    /// is NOT used).
    /// Nonisolated: reads are cheap thread-safe globals, and routing this
    /// through the actor would starve during a long generation (the actor
    /// spends long synchronous stretches inside MLX eval calls).
    public nonisolated static func liveMemoryReport() -> MeiMemoryReport {
        let snapshot = Memory.snapshot()
        let info = GPU.deviceInfo()
        return MeiMemoryReport(
            activeBytes: snapshot.activeMemory,
            cacheBytes: snapshot.cacheMemory,
            peakBytes: snapshot.peakMemory,
            memoryLimitBytes: Memory.memoryLimit,
            cacheLimitBytes: Memory.cacheLimit,
            recommendedWorkingSetBytes: GPU.maxRecommendedWorkingSetBytes(),
            device: .init(architecture: info.architecture, memoryBytes: info.memorySize))
    }

    // MARK: - Admission and the execution slot

    /// Live admission/scheduling counters for /v1/mei/status. Nonisolated:
    /// like `liveMemoryReport`, it must answer while the actor is busy inside
    /// a long generation.
    public nonisolated func schedulerSnapshot() async -> RequestScheduler.Snapshot {
        await scheduler.snapshot()
    }

    /// Live coordinator counters for /v1/mei/status (nil when cache reuse is
    /// disabled): paged hit/miss/eviction and SSM companion stats. The
    /// container protects coordinator access, and the coordinator exposes a
    /// thread-safe snapshot. Avoid waiting for the inference actor while it
    /// is running a synchronous prefill.
    public nonisolated func cacheStats() -> CacheCoordinatorStatsSnapshot? {
        container.cacheCoordinator?.snapshotStats()
    }

    /// Status only exposes paged and recurrent counters. Avoid computing the
    /// disk-quota snapshot, which can take the shared quota lock and query the
    /// disk index even though the endpoint does not return those figures.
    nonisolated func cacheStatus() -> MeiCacheStatus? {
        if config.useGemmaPromptCache {
            return gemmaStats.withLock { $0 } ?? GemmaPromptCache().status(limit: config.prefixCacheLimitBytes)
        }
        return Self.cacheStatus(container.cacheCoordinator)
    }

    static func cacheStatus(_ coordinator: CacheCoordinator?) -> MeiCacheStatus? {
        guard let coordinator else { return nil }
        let pagedEnabled = coordinator.pagedCache != nil && !coordinator.isPagedIncompatible
        let paged = pagedEnabled ? coordinator.pagedCache?.snapshotStats() : nil
        let ssm = coordinator.ssmStateCache.snapshotStats()
        let aligned = coordinator.alignedVisitStats
        return MeiCacheStatus(
            pagedEnabled: pagedEnabled,
            pagedHits: paged?.cacheHits ?? 0,
            pagedMisses: paged?.cacheMisses ?? 0,
            pagedEvictions: paged?.evictions ?? 0,
            pagedResidentBytes: paged?.residentBytes,
            pagedCompanionBytes: paged?.companionBytes,
            pagedMaxResidentBytes: paged?.maxResidentBytes,
            retainedBytes: coordinator.retainedCacheBytes,
            maxRetainedBytes: ssm.maxResidentBytes,
            promptSnapshotBytes: coordinator.promptSnapshotBytes,
            alignedPrefixHits: aligned?.hits,
            alignedPrefixMisses: aligned?.misses,
            ssmHits: ssm.hits,
            ssmMisses: ssm.misses,
            ssmResidentBytes: ssm.residentBytes,
            ssmMaxResidentBytes: ssm.maxResidentBytes,
            isHybrid: coordinator.isHybrid)
    }

    // MARK: - Chat completion

    public func chatRun(request: ChatRequest) async throws -> GenerationRun {
        try await admitted(priority: request.priority) { grant in
            try await self.chatRunLocked(request: request, grant: grant, emit: nil)
        }
    }

    public typealias EventSink = @Sendable (StreamEvent) throws -> Void

    // HTTP supplies a bounded wire sink directly. The public stream remains
    // available for clients that own their own buffering and cancellation.
    public func deliverChat(request: ChatRequest, emit: @escaping EventSink) async throws {
        _ = try await admitted(priority: request.priority) { grant in
            try await self.chatRunLocked(request: request, grant: grant, emit: emit)
        }
    }

    public func chatRunStreaming(request: ChatRequest) -> AsyncThrowingStream<StreamEvent, Error> {
        makeCancellableStream { continuation in
            try await self.deliverChat(request: request) { event in
                if case .terminated = continuation.yield(event) { throw CancellationError() }
                if case .finish = event { continuation.finish() }
            }
        }
    }

    private func admitted<T: Sendable>(priority: RequestPriority,
        operation: @escaping @Sendable (SlotGrant) async throws -> T) async throws -> T {
        defer { RequestTimeline.current?.mark(.released) }
        return try await scheduler.submit(priority: priority) { grant in
            RequestTimeline.current?.mark(.granted)
            return try await withContextPressureGuard { try await operation(grant) }
        }
    }

    private func chatRunLocked(request: ChatRequest, grant: SlotGrant, emit: EventSink?) async throws -> GenerationRun {
        try Task.checkCancellation()
        try InklingSupport.validateInput(request, enabled: config.isInklingMini || config.isMajorana)
        // Structured requests: compile + build the constraint processor
        // BEFORE any tokenization work, and force thinking off (the grammar
        // constrains the first sampled token to start a JSON value).
        let structuredPlan = try await makeStructuredPlan(for: request)
        let thinking = requestEnableThinking(request)
        let (template, tokens, context, media) = try await prepareChatInput(
            messages: request.messages, containsUnsupportedContent: request.containsUnsupportedContent,
            tools: request.tools,
            enableThinking: thinking,
            reasoningEffort: request.reasoningEffort,
            toolChoice: request.toolChoice,
            structured: structuredPlan != nil)
        let reservation = UUID()
        let placement = try await reserve(reservation, prompt: tokens.count, maxTokens: request.maxTokens)
        defer { reservations.withLock { $0.release(reservation) } }
        let anchors = try await ssmAnchorOffsets(
                template: template, tools: request.tools, context: context, tokens: tokens)
        let parameters = try await makeParameters(
            reply: placement.reply, tokens: tokens, request: request, templateCount: template.count,
            context: context, anchorOffsets: anchors)
        let prefixCounts = await canonicalPrefixBoundaries(
                template: template, tools: request.tools, context: context,
                tokens: tokens, anchors: parameters.ssmAnchorBoundaries)
        if config.logRequests {
            print("mei: chat request tokens \(tokens.count)")
            fflush(stdout)
        }
        let input = media ?? LMInput(
            tokens: MLXArray(tokens).expandedDimensions(axis: 0), tokenIds: tokens,
            cachePrefixTokenCounts: prefixCounts,
            cacheStablePrefixTokenCounts: parameters.ssmAnchorBoundaries,
            toolSchemas: MessageMapping.templateTools(request.tools))
        return try await generate(input: input, tokens: tokens, parameters: parameters, placement: placement,
            tools: request.tools, structuredPlan: structuredPlan, grant: grant, raw: false,
            history: request.messages.contains { $0.role == "assistant" }, thinking: thinking == true, emit: emit)
    }

    private func requestEnableThinking(_ request: ChatRequest) -> Bool? {
        StructuredGeneration.enableThinking(
            request: request, configEnableThinking: config.enableThinking)
    }

    /// The structured-generation plan for one chat request, or nil for
    /// ordinary text (the byte-compatible default path: no processor is
    /// built and no tokenizer work happens).
    ///
    /// Model-free construction lives in `StructuredGeneration`; the Engine
    /// supplies the real tokenizer, the model's vocabulary size from
    /// config.json, and the model configuration's declared EOS ids. The
    /// immutable fragment table is cached per vocabulary size. Structured
    /// requests never take a speculative path: Mei constructs no
    /// `DraftStrategy` anywhere, and the vmlx seam documents that an
    /// additional processor must not be paired with one.
    private func makeStructuredPlan(for request: ChatRequest) async throws -> StructuredGeneration.Plan? {
        guard request.responseFormat != .text else { return nil }
        if let tools = request.tools, !tools.isEmpty {
            // The router rejects this combination before generation; the
            // engine keeps the fail-closed check for direct callers.
            throw ResponseFormatError.structuredToolsUnsupported
        }
        let format = try request.compiledFormat ?? JSONSchemaCompiler.compile(request.responseFormat)
        let table: any TokenFragmentTable
        if let cached = fragmentTableCache { table = cached }
        else {
            let vocabularySize = try StructuredGeneration.modelVocabularySize(modelDirectory: config.modelDirectory)
            table = try TokenizerFragmentTable(tokenizer: await container.tokenizer, vocabularySize: vocabularySize,
                additionalEndOfSequenceTokenIds: await container.configuration.eosTokenIds,
                pinnedProbes: usePinnedTokenProbes)
            if config.logRequests { print("mei: structured tokenizer pinned probes=\(usePinnedTokenProbes)") }
            fragmentTableCache = table
        }
        return try StructuredGeneration.Plan(format: format, processor: JSONGrammarLogitProcessor(format: format, table: table))
    }


    /// Serialize a parsed vmlx ToolCall's arguments to a compact JSON string,
    /// applying schema-aware normalization so `number`/`integer` fields are
    /// reported as JSON numbers even when the model emitted them as numeric
    /// strings (Gemma-4). Builds from the parser's typed dictionary rather than
    /// the verbatim raw bytes so numeric typing is deterministic across model
    /// paths, and falls back to the raw protocol text only when the parser
    /// produced no dict.
    private static func toolArgumentsJSON(
        _ call: ToolCall,
        tools: [MeiJSONValue]?
    ) -> String {
        var parsed: MeiJSONValue
        if !call.function.arguments.isEmpty {
            let arguments = call.function.arguments.mapValues { MeiJSONValue.from($0.anyValue) }
            parsed = .object(arguments)
        } else if let raw = call.function.rawArgumentsJSON, !raw.isEmpty,
            let rawParsed = MeiJSONValue.parseObject(from: raw) {
            parsed = rawParsed
        } else {
            return "{}"
        }
        let schema = Self.toolParametersSchema(for: call.function.name, tools: tools)
        let normalized = ToolArgumentNormalizer.normalize(
            arguments: parsed, parametersSchema: schema)
        return (try? normalized.jsonString()) ?? "{}"
    }

    /// Look up a tool's `parameters` schema object by function name in the
    /// request's `tools` array, so argument normalization is schema-driven.
    private static func toolParametersSchema(
        for name: String,
        tools: [MeiJSONValue]?
    ) -> MeiJSONValue? {
        guard let tools else { return nil }
        for tool in tools {
            guard case .object(let toolObject) = tool,
                case .object(let function)? = toolObject["function"],
                case .string(let functionName)? = function["name"]
            else { continue }
            if functionName == name {
                return function["parameters"]
            }
        }
        return nil
    }

    private func prepareChatInput(
        messages: [APIMessage], containsUnsupportedContent: Bool,
        tools: [MeiJSONValue]?,
        enableThinking: Bool?,
        reasoningEffort: String?,
        toolChoice: MeiJSONValue?,
        structured: Bool = false
    ) async throws -> (template: [[String: any Sendable]], tokens: [Int],
                       context: [String: any Sendable]?, media: LMInput?) {
        guard !containsUnsupportedContent || config.glimmerVision else {
            throw RequestFieldError.invalidMessageContent("Mei accepts text content only")
        }
        if config.isNativeGlimmer, let reasoningEffort, !NativeGlimmer.efforts.contains(reasoningEffort) {
            throw RequestFieldError.invalidReasoningEffort
        }
        let history = config.isInklingMini || config.isMajorana
            ? InklingSupport.orderedToolResults(messages) : messages
        let template = history.map { MessageMapping.templateDictionary(from: $0) }
        let templateTools = MessageMapping.templateTools(tools)
        let thinking = enableThinking ?? config.enableThinking
        let context = MessageMapping.additionalContext(
            enableThinking: thinking,
            // Structured requests force thinking off: no `reasoning_effort`
            // may re-enable a think prefill the JSON grammar cannot start
            // from, including the operator's server-side default.
            reasoningEffort: config.isNativeGlimmer ? (reasoningEffort ?? config.reasoningEffort) :
                MessageMapping.templateReasoningEffort(
                reasoningEffort ?? config.reasoningEffort, enableThinking: thinking,
                structured: structured,
                qwen4: usesQwen4Template),
            toolChoice: toolChoice)
        let tokenizer = await container.tokenizer
        // The Glimmer template ends at "<|start|>assistant". A JSON grammar
        // forbids the model from sampling its recipient header, so supply
        // the final channel before applying the grammar to the first token.
        let finalHeader = config.isNativeGlimmer && structured
            ? tokenizer.encode(text: " to=user<|message|>", addSpecialTokens: false) : []
        if containsUnsupportedContent {
            let input = try GlimmerImages.input(history, tools: templateTools, context: context)
            let prepared = try await container.prepare(input: input)
            guard let ids = prepared.text.tokenIds, prepared.image != nil else {
                throw RequestFieldError.invalidMessageContent("Glimmer could not prepare the image")
            }
            if finalHeader.isEmpty { return (template, ids, context, prepared) }
            let tokens = ids + finalHeader
            let array = MLXArray(tokens).expandedDimensions(axis: 0)
            let media = LMInput(
                text: .init(tokens: array, mask: ones(like: array).asType(.int8), tokenIds: tokens),
                image: prepared.image, mediaTokenIds: prepared.mediaTokenIds,
                cacheScopeSalt: prepared.cacheScopeSalt)
            return (template, tokens, context, media)
        }
        let tokens = try tokenizer.applyChatTemplate(
            messages: template, tools: templateTools, additionalContext: context) + finalHeader
        return (template, tokens, context, nil)
    }

    private var qwenCachePolicy = QwenCachePolicy()

    /// Reuse a nearby verified snapshot without saving a second large payload.
    /// The index supplies candidate lengths only. The runtime validates each restore.
    private func cacheRoute(
        _ input: LMInput, tokens: [Int], coordinator: CacheCoordinator?,
        parameters: GenerateParameters, model: any LanguageModel, raw: Bool, structured: Bool, history: Bool
    ) -> (LMInput, CacheCoordinator?) {
        guard config.automaticQwenCache else { return (input, coordinator) }
        guard let coordinator, let disk = coordinator.diskCache,
              QwenCachePolicy.eligible(tokens: tokens.count, temperature: parameters.temperature,
                  raw: raw, structured: structured, available: QwenCachePolicy.availableBytes())
        else { return (input, nil) }
        let lengths = disk.candidateTokenCounts(maxTokens: tokens.count - 1, limit: 16)
        let salt = computeCacheSalt(for: input, parameters: parameters, model: model)
        let matched = lengths.first { length in
            length > 0 && length < tokens.count &&
                coordinator.hasDurableDiskEntry(tokens: Array(tokens.prefix(length)), mediaSalt: salt)
        }
        guard qwenCachePolicy.admit(match: matched != nil, history: history,
                                    now: ProcessInfo.processInfo.systemUptime) else { return (input, nil) }
        if let matched, tokens.count - matched <= 512 {
            return (input.withCachePromptIntent(.auxiliary), coordinator)
        }
        return (input, coordinator)
    }

    /// The caller holds its scheduler slot and reservation across this entire
    /// method. A successful answer can be delivered at .info; the backend
    /// task must always drain, including after cancellation or delivery error.
    private func generate(input: LMInput, tokens: [Int], parameters original: GenerateParameters,
        placement: ContextPlacement, tools: [MeiJSONValue]?, structuredPlan: StructuredGeneration.Plan?,
        grant: SlotGrant, raw: Bool, history: Bool = false, thinking: Bool = false, emit: EventSink?) async throws -> GenerationRun {
        RequestTimeline.current?.mark(.prepared)
        var parameters = original
        let modelBox: MeiBox<any LanguageModel> = await container.perform { context in
            MeiBox(context.model)
        }
        let model = modelBox.value
        let spilledCache = try spillCache(for: placement, model: model, parameters: &parameters)
        var cache: [any KVCache]
        if let spilledCache {
            cache = spilledCache
        } else if let inkling = model as? Inkling2LoopModel,
                  InklingOptimization.usesFastPrefill(
                    config, promptTokens: tokens.count, replyTokens: placement.reply,
                    step: parameters.prefillStepSize, raw: raw) {
            parameters.prefillStepSize = InklingOptimization.step
            cache = inkling.newIndexedPrefillCache()
            if config.logRequests {
                print("mei: automatic Inkling indexed prefill uses \(InklingOptimization.step) rows")
            }
        } else if raw, config.greedyCompletionPrefillStepSize == 256,
           parameters.prefillStepSize == 256,
           InklingSupport.useIndexedHistory(promptTokens: tokens.count, outputBudget: parameters.maxTokens ?? 0),
           let inkling = model as? Inkling2LoopModel {
            cache = inkling.newCache(parameters: parameters, indexedHistory: true)
            if config.logRequests {
                print("mei: Inkling indexed KV enabled for \(tokens.count) prompt tokens and output budget \(parameters.maxTokens ?? 0)")
            }
        } else {
            cache = model.newCache(parameters: parameters)
        }
        if !raw, config.inklingOptimization == .vocabularyQ4 {
            // The singleton router changes score rounding on some chat prompts.
            // Keep the reference route for chat and the qualified fast route for completions.
            for case let visit as Inkling2VisitCache in cache {
                visit.useReferenceDecodeRouting()
            }
        }
        let restoreBox = RestoreBox()
        var publishPrompt = false
        defer { glimmerPrefix?.finish(success: publishPrompt) }
        let logProgress = self.config.logRequests
        let iterationStart = Date()
        var processor: (any LogitProcessor)? = structuredPlan?.processor
        if config.isGemma, thinking, !config.cacheReuse || config.useGemmaPromptCache, !raw, tools == nil, structuredPlan == nil,
           let limit = GemmaThinkingLimit.threshold(reply: placement.reply) {
            let tokenizer = await container.tokenizer
            if tokenizer.convertTokenToId("<|channel>") == GemmaThinkingLimit.open,
               tokenizer.convertTokenToId("<channel|>") == GemmaThinkingLimit.close {
                processor = GemmaThinkingLimit(limit: limit)
            }
        }
        let iterator: any TokenIteratorProtocol
        var gemmaRestore: Int?
        var extraPrefill = 0.0
        do {
            let (route, coordinator) = cacheRoute(
                input, tokens: tokens, coordinator: container.cacheCoordinator,
                parameters: parameters, model: model, raw: raw, structured: structuredPlan != nil,
                history: history)
            var routed = route
            if config.useGemmaPromptCache, let gemma = model as? Gemma4TextModel,
               tools == nil || (input.toolSchemas != nil && gemmaPrompts.hasToolSlot),
               GemmaPromptCache.eligible(tokens: tokens.count, raw: raw, thinking: thinking,
                                         structured: structuredPlan != nil),
               GemmaPromptCache.hasRoom(.sample(allocatorLimit: 0, observingOnly: true)) {
                let start = ProcessInfo.processInfo.systemUptime
                defer { refreshGemmaStatus() }
                (routed, gemmaRestore) = try gemmaPrompts.prepare(
                    input, model: gemma, tokens: tokens, cache: &cache, limit: config.prefixCacheLimitBytes)
                extraPrefill = ProcessInfo.processInfo.systemUptime - start
            }
            if coordinator != nil || gemmaRestore != nil {
                processor = PromptPenaltyWindow.attach(
                    to: &parameters, tokens: tokens, constraint: processor)
            }
            let observe: @Sendable (PrefillProgress) -> Void = { progress in
                if logProgress {
                    print("mei: pp stage=\(progress.stage.rawValue) completed=\(progress.completedUnitCount) total=\(progress.totalUnitCount)")
                    fflush(stdout)
                }
                restoreBox.observe(progress)
            }
            if config.isNativeGlimmer, !raw, processor == nil, structuredPlan == nil,
               coordinator == nil, spilledCache == nil, let target = model as? MuseGlimmerTextModel,
               let draft = glimmerDrafter,
               let speculative = try MuseGlimmerTextModel.$fastPrompt.withValue(true, operation: {
                   try makeDFlash2Iterator(
                       input: routed, target: target, drafter: draft, blockSize: 8,
                       parameters: parameters, soloPrefixCache: glimmerPrefix, prefillProgressHandler: observe)
               }) {
                iterator = speculative
            } else {
                // The ordinary text fallback must use the same prompt arithmetic
                // and sliding-window layout as its speculative counterpart.
                let solo = config.isNativeGlimmer && !raw && processor == nil
                    && structuredPlan == nil && coordinator == nil && spilledCache == nil
                    && model is MuseGlimmerTextModel
                if solo, let target = model as? MuseGlimmerTextModel,
                   let aligned = makeSoloTargetCache(target: target, parameters: parameters) {
                    cache = aligned
                }
                iterator = try MuseGlimmerTextModel.$fastPrompt.withValue(solo) {
                    try TokenIterator(
                        input: routed,
                        model: model,
                        cache: cache,
                        parameters: parameters,
                        cacheCoordinator: coordinator,
                        prefillProgressHandler: observe,
                        additionalProcessor: processor,
                        activeSpillPrefixCache: spillPrefixCache)
                }
            }
        } catch {
            throw spillPreparationError(error, placement: placement)
        }
        let (stream, task) = MLXLMCommon.generateTask(
            promptTokenCount: tokens.count,
            modelConfiguration: await container.configuration,
            tokenizer: await container.tokenizer,
            iterator: iterator,
            extraStopStrings: parameters.extraStopStrings,
            toolSchemas: MessageMapping.templateTools(tools),
            parseChatMarkup: !raw && !(config.isNativeGlimmer && structuredPlan != nil))

        var run = GenerationRun()
        run.priority = grant.priority.rawValue
        run.queueWaitMilliseconds = grant.queueWaitMilliseconds
        var arguments = InklingToolArgumentStream(tools: emit != nil && (config.isInklingMini || config.isMajorana) ? tools : nil)
        var info: GenerateCompletionInfo?
        var answerAt: Date?
        var deliveryError: Error?
        await withTaskCancellationHandler {
            do {
                for await item in stream {
                    switch item {
                    case .chunk(let text):
                        run.text += text
                        try emit?(.chunk(text))
                    case .reasoning(let text):
                        run.reasoning += text
                        try emit?(.reasoning(text))
                    case .toolCallProgress(let text):
                        if emit != nil, let delta = arguments.feed(text, index: run.toolCalls.count) {
                            try emit?(.toolCallDelta(delta))
                        }
                    case .toolCall(let call):
                        var result = GenerationRun.ToolCallEmitting(
                            id: call.id ?? "call_\(UUID().uuidString.lowercased().prefix(12))",
                            name: call.function.name, argumentsJSON: Self.toolArgumentsJSON(call, tools: tools))
                        let index = run.toolCalls.count
                        if let emit {
                            do {
                                if let id = try arguments.finish(name: result.name, argumentsJSON: result.argumentsJSON) {
                                    result.id = id
                                } else { try emit(.toolCall(index: index, call: result)) }
                            } catch is InklingToolArgumentStream.StreamError {
                                throw EngineError.generationFailed("streamed tool arguments did not match the validated invocation")
                            }
                        }
                        run.toolCalls.append(result)
                    case .prefillProgress(let progress):
                        try emit?(.prefill(completed: progress.completedUnitCount, total: progress.totalUnitCount))
                    case .info(let terminal):
                        if let draft = terminal.dflash2Stats {
                            print("mei: DFlash2 verified=\(draft.verifyCalls) accepted=\(draft.acceptedTokens)/\(draft.draftedTokens) fallback=\(draft.autoregressiveFallbackTokens)")
                            fflush(stdout)
                        }
                        info = terminal
                        try Task.checkCancellation()
                        if let error = Self.terminalGenerationError(terminal, structuredPlan: structuredPlan,
                                                                  toolCallCount: run.toolCalls.count) { throw error }
                        Self.completeRunForClient(&run, info: terminal,
                            restoreTracker: restoreBox.tracker, iterationStart: iterationStart)
                        if let gemmaRestore {
                            run.cachedTokenCount = gemmaRestore
                            run.cacheHit = gemmaRestore > 0
                            run.prefillMilliseconds = (terminal.promptTime + extraPrefill) * 1000
                            if run.prefillMilliseconds > 0 {
                                run.promptTokensPerSecond = Double(tokens.count) * 1000 / run.prefillMilliseconds
                            }
                        }
                        if let emit {
                            answerAt = Date()
                            try emit(.finish(run))
                        }
                    }
                }
            } catch {
                deliveryError = error
                // .info is followed by cache persistence; do not interrupt it
                // for a validation failure after the backend finished decoding.
                if info == nil { task.cancel() }
            }
        } onCancel: { task.cancel() }
        await task.value
        recordSpillUsage(info)
        if Task.isCancelled {
            run.promptTokenCount = info?.promptTokenCount ?? tokens.count
            run.completionTokenCount = info?.generationTokenCount ?? 0
            run.finishReason = "cancelled"
        } else if let deliveryError {
            throw deliveryError
        } else if info == nil {
            throw EngineError.generationFailed("backend ended without completion information")
        }
        run.wallMilliseconds = Date().timeIntervalSince(iterationStart) * 1000
        run.finalizeMilliseconds = answerAt.map { Date().timeIntervalSince($0) * 1000 } ?? 0
        captureRunMemory(&run)
        RequestLog.record(run, kind: raw ? "completion" : (emit == nil ? "chat" : "chat_stream"))
        try Task.checkCancellation()
        publishPrompt = true
        return run
    }

    static func terminalGenerationError(
        _ info: GenerateCompletionInfo?, structuredPlan: StructuredGeneration.Plan? = nil,
        toolCallCount: Int = 0
    ) -> EngineError? {
        if let failure = structuredPlan?.runRecord.failure {
            return StructuredGeneration.generationFailure(failure)
        }
        guard let info else { return .generationFailed("backend ended without completion information") }
        if let failure = info.generationFailure { return .generationFailed(failure.cause) }
        if info.toolCallProtocolFailure != nil { return .generationFailed("model emitted a malformed tool-call envelope") }
        if info.stopReason == .cancelled { return .generationFailed("backend interrupted generation") }
        return StructuredGeneration.postGenerationError(
            plan: structuredPlan, stopReason: info.stopReason, toolCallCount: toolCallCount)
    }

    // MARK: - Text completion (/v1/completions)

    public func completionRun(request: CompletionRequest) async throws -> GenerationRun {
        try await admitted(priority: request.priority) { grant in
            try await self.completionRunLocked(request: request, grant: grant)
        }
    }

    private func completionRunLocked(request: CompletionRequest, grant: SlotGrant) async throws -> GenerationRun {
        try Task.checkCancellation()
        let tokenizer = await container.tokenizer
        let tokens = tokenizer.encode(text: request.prompt)
        guard !tokens.isEmpty else { throw EngineError.emptyPrompt }
        let reservation = UUID()
        let placement = try await reserve(reservation, prompt: tokens.count, maxTokens: request.maxTokens)
        defer { reservations.withLock { $0.release(reservation) } }
        let parameters = try await makeCompletionParameters(reply: placement.reply, tokens: tokens, request: request)

        // Raw completions participate in the same paged prefix cache as chat:
        // any request whose token stream extends a stored prefix resumes from
        // the coordinator's KV and only the new tokens are prefilled.
        //
        // Match the batch-first [1, T] shape used on cache restore.
        let input = LMInput(
            tokens: MLXArray(tokens).expandedDimensions(axis: 0),
            tokenIds: tokens)

        return try await generate(input: input, tokens: tokens, parameters: parameters, placement: placement,
            tools: nil, structuredPlan: nil, grant: grant, raw: true, emit: nil)
    }

    // MARK: - Parameters

    /// Deterministic early role-turn anchor offsets for the SSM companion
    /// store (patch 0005; default [] = upstream behavior). Computed from
    /// the request's OWN rendering path: same tokenizer, same tool schema,
    /// same additional context — so the additivity self-check inside
    /// `SSMAnchorBoundaries.compute` reproduces the request tokens
    /// exactly. Non-additive transcripts fall back to [] (always correct).
    /// The advancing per-turn history boundary, merged with the fixed SSM
    /// anchors, for `LMInput.cachePrefixTokenCounts`.
    ///
    /// vmlx documents two distinct lists. `cacheStablePrefixTokenCounts` is the
    /// FIXED system+tools prefix a different conversation can reuse. The other,
    /// `cachePrefixTokenCounts`, must contain the canonical no-generation-prompt
    /// history boundary of THIS turn, because `hybridStripBoundaryIndex` takes
    /// its maximum as the boundary to store after the answer.
    ///
    /// Mei passed the anchor list to both. The anchor never moves, so from the
    /// second turn on the stored boundary froze at the anchor and every
    /// subsequent turn re-prefilled the whole growing tail: measured on a
    /// 40k-token conversation, prefill 5.4 s, 10.0 s, 15.0 s, 20.1 s, 25.1 s,
    /// 30.7 s on turns 2-7, against a flat 5.4 s with anchors off. That is the
    /// multi-turn regression that kept `--ssm-anchor-boundaries` from being
    /// adopted, and it was never a trade-off — just this contract violation.
    ///
    /// Every boundary vmlx returns here is proven by token equality to be a
    /// real prefix of the active prompt, so a template that reorders or
    /// rewrites its history fails closed and contributes nothing.
    private func canonicalPrefixBoundaries(
        template: [[String: any Sendable]],
        tools: [MeiJSONValue]?,
        context: [String: any Sendable]?,
        tokens: [Int],
        anchors: [Int]
    ) async -> [Int] {
        guard !anchors.isEmpty else { return [] }
        let tokenizer = await container.tokenizer
        // Deliberately NOT canonicalChatCacheBoundaries(): that helper derives
        // several boundaries (static-system hints, trailing-continuation and
        // assistant-continuation probes) and renders the whole transcript four
        // or more times to do it. Measured on a 40k-token conversation, calling
        // it added 4.4 s to every turn -- the per-turn interval went from 1.45 s
        // to 5.8 s. Only ONE of its boundaries is needed here: the canonical
        // no-generation-prompt history boundary, which is a single render plus
        // the same exact-token-prefix proof the helper applies.
        let boundaries = historyBoundary(
            tokenizer: tokenizer,
            messages: template,
            tools: MessageMapping.templateTools(tools),
            additionalContext: context,
            promptTokens: tokens)
        if boundaries.isEmpty {
            // No advancing boundary available: the tokenizer cannot render
            // without a generation prompt, or the template is not
            // prefix-additive. Anchors alone would freeze the stored boundary,
            // so say so rather than silently regressing every later turn.
            print("mei: no canonical history boundary for this transcript; "
                + "anchors will not advance across turns")
            fflush(stdout)
            return anchors
        }
        return Set(anchors + boundaries).sorted()
    }

    /// The canonical no-generation-prompt history boundary, or `[]`.
    ///
    /// The boundary is the prompt minus whatever the template appends to open
    /// the assistant turn. The obvious way to find it is to render the
    /// transcript a second time with that rail suppressed, and that is what
    /// this did at first — but a render plus tokenize of a growing transcript
    /// is not cheap. Measured on a 40k-token conversation, the interval between
    /// one answer and the next request reaching the engine scaled almost
    /// exactly linearly with the number of full renders per turn: 0.49 s with
    /// none, 1.95 s with one, 5.75 s with four, i.e. ~1.45 s per render.
    ///
    /// So render only ONCE, on the first request, and learn the suffix from the
    /// difference. Every later turn just checks whether the prompt ends with
    /// that same suffix and subtracts its length.
    ///
    /// The tail check is the proof, and it is re-done on every turn: a template
    /// that renders a different rail for some turn shape simply fails it and
    /// falls back to rendering. Nothing is assumed about the template, and a
    /// wrong boundary could at worst cost a cache miss, never a bad restore —
    /// the stored KV state is a snapshot taken at that position of THIS prompt
    /// and is keyed by exactly those tokens, so it always describes itself.
    private func historyBoundary(
        tokenizer: any MLXLMCommon.Tokenizer,
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?,
        promptTokens: [Int]
    ) -> [Int] {
        if !generationPromptSuffix.isEmpty,
            promptTokens.count > generationPromptSuffix.count,
            promptTokens.suffix(generationPromptSuffix.count)
                .elementsEqual(generationPromptSuffix)
        {
            return [promptTokens.count - generationPromptSuffix.count]
        }
        guard let controllable = tokenizer as? any GenerationPromptControllableTokenizer,
            let rendered = try? controllable.applyChatTemplate(
                messages: messages,
                tools: tools,
                additionalContext: additionalContext,
                addGenerationPrompt: false),
            !rendered.isEmpty,
            rendered.count < promptTokens.count,
            promptTokens.prefix(rendered.count).elementsEqual(rendered)
        else { return [] }
        generationPromptSuffix = Array(promptTokens.suffix(promptTokens.count - rendered.count))
        return [rendered.count]
    }

    private func ssmAnchorOffsets(
        template: [[String: any Sendable]],
        tools: [MeiJSONValue]?,
        context: [String: any Sendable]?,
        tokens: [Int]
    ) async throws -> [Int] {
        let anchorCount = config.ssmAnchorBoundaryCount
        guard anchorCount > 0 else { return [] }

        // Reuse the offsets when this prompt still begins with the exact token
        // prefix they were derived from.
        //
        // Anchors mark the shared system+tools prefix, which cannot move while
        // a conversation grows -- but computing them renders the whole chat
        // template once per anchor, and that is not free on a long transcript.
        // Measured on a 40k-token conversation, the interval between one answer
        // and the next request reaching the engine was 0.50 s with anchors off,
        // 1.00 s at k=1 and 1.49 s at k=2: about 0.49 s per render, paid again
        // on every single turn.
        //
        // The key is the token prefix itself, not a message count or a session
        // id, so an unrelated conversation with a different system prompt
        // cannot collide with it -- it simply fails the comparison and
        // recomputes. Hashing 40k integers costs microseconds against ~0.5 s
        // per render.
        //
        // A side effect worth stating: the declared list stops growing when a
        // second user message appears (k=2 used to publish a second anchor
        // then). That anchor sat after the first user turn of THIS
        // conversation, so no other conversation could ever match it -- it was
        // cost without benefit. Keeping the list stable across a conversation
        // is also what the store path wants.
        func prefixHash(_ length: Int) -> Int {
            var hasher = Hasher()
            for token in tokens.prefix(length) { hasher.combine(token) }
            return hasher.finalize()
        }
        if let memo = anchorMemo, tokens.count > memo.prefixLength,
            prefixHash(memo.prefixLength) == memo.hash
        {
            return memo.offsets
        }

        let fullTokenCount = tokens.count
        let tokenizer = await container.tokenizer
        let templateTools = MessageMapping.templateTools(tools)
        // Divergence method first: exact, template-agnostic (see
        // SSMAnchorBoundaries.computeByDivergence). The additive method
        // below stays as the fallback and as the self-checked reference.
        let divergent = try SSMAnchorBoundaries.computeByDivergence(
            template: template, fullTokens: tokens, k: anchorCount
        ) { variant in
            try tokenizer.applyChatTemplate(
                messages: variant, tools: templateTools, additionalContext: context)
        }
        if !divergent.offsets.isEmpty {
            print("mei: ssm anchor boundaries (k=\(anchorCount), divergence): \(divergent.offsets)")
            fflush(stdout)
            if let longest = divergent.offsets.max(), longest > 0, longest < tokens.count {
                anchorMemo = (longest, prefixHash(longest), divergent.offsets)
            }
            return divergent.offsets
        }
        let trace = ProcessInfo.processInfo.environment["MEI_ANCHOR_TRACE"] == "1"
        if trace {
            let roles = template.map { ($0["role"] as? String) ?? "<\(type(of: $0["role"] as Any))>" }
            print("mei: [anchor-trace] k=\(anchorCount) full=\(fullTokenCount) roles=\(roles) tools=\(templateTools?.count ?? -1)")
            fflush(stdout)
        }
        let result = try SSMAnchorBoundaries.compute(
            template: template,
            fullTokenCount: fullTokenCount,
            k: anchorCount
        ) { prefixCount in
            let renderedCount = try tokenizer.applyChatTemplate(
                messages: Array(template.prefix(prefixCount)),
                tools: templateTools,
                additionalContext: context
            ).count
            if trace {
                print("mei: [anchor-trace] prefix(\(prefixCount)) -> \(renderedCount) tokens")
                fflush(stdout)
            }
            return renderedCount
        }
        if trace {
            print("mei: [anchor-trace] result offsets=\(result.offsets) warning=\(result.warning ?? "nil")")
            fflush(stdout)
        }
        if let warning = result.warning {
            print("mei: ssm-anchor-boundaries disabled for this transcript: \(warning)")
        } else if !result.offsets.isEmpty {
            print("mei: ssm anchor boundaries (k=\(anchorCount)): \(result.offsets)")
        }
        fflush(stdout)
        return result.offsets
    }

    private func makeParameters(
        reply: Int,
        tokens: [Int],
        request: ChatRequest,
        templateCount: Int,
        context: [String: any Sendable]?,
        anchorOffsets: [Int] = []
    ) async throws -> GenerateParameters {
        var parameters = GenerateParameters()
        parameters.maxKVSize = config.contextCap
        // Structured requests stay off the compiled decode path (the plan's
        // decode-path gate): an operator's --compiled-decode applies to text
        // requests only until constrained-processor replay is proven safe.
        parameters.enableCompiledDecode = StructuredGeneration.enableCompiledDecode(
            request: request, configEnabled: config.enableCompiledDecode)
        parameters.compiledDecodeMaxPromptOffset = config.compiledDecodeMaxPromptOffset
        if config.maxKVWindowSize > 0 {
            parameters.maxKVWindowSize = config.maxKVWindowSize
        }
        if !anchorOffsets.isEmpty {
            parameters.ssmAnchorBoundaries = anchorOffsets
        }
        if let kvBits = config.kvBits {
            parameters.kvBits = kvBits
            parameters.kvGroupSize = config.kvGroupSize
            parameters.quantizedKVStart = config.quantizedKVStart
        }
        parameters.temperature = Float(request.temperature ?? Double(config.temperature))
        parameters.prefillStepSize = config.prefillStepSize
        parameters.topP = Float(request.topP ?? Double(config.topP))
        parameters.topK = request.topK ?? config.topK
        parameters.minP = Float(request.minP ?? Double(config.minP))
        if let penalty = request.repetitionPenalty ?? config.repetitionPenalty.map(Double.init) {
            parameters.repetitionPenalty = Float(penalty)
        }
        if let penalty = request.presencePenalty ?? config.presencePenalty.map(Double.init) {
            parameters.presencePenalty = Float(penalty)
        }
        if let penalty = request.frequencyPenalty ?? config.frequencyPenalty.map(Double.init) {
            parameters.frequencyPenalty = Float(penalty)
        }
        if let seed = request.seed {
            parameters.randomSeed = seed
        }
        if let stop = request.stop, !stop.isEmpty {
            parameters.extraStopStrings = stop
        }
        parameters.maxTokens = reply
        return parameters
    }

    private func makeCompletionParameters(
        reply: Int,
        tokens: [Int],
        request: CompletionRequest
    ) async throws -> GenerateParameters {
        var parameters = GenerateParameters()
        parameters.maxKVSize = config.contextCap
        parameters.enableCompiledDecode = config.enableCompiledDecode
        parameters.compiledDecodeMaxPromptOffset = config.compiledDecodeMaxPromptOffset
        if config.maxKVWindowSize > 0 {
            parameters.maxKVWindowSize = config.maxKVWindowSize
        }
        if let kvBits = config.kvBits {
            parameters.kvBits = kvBits
            parameters.kvGroupSize = config.kvGroupSize
            parameters.quantizedKVStart = config.quantizedKVStart
        }
        parameters.temperature = Float(request.temperature ?? Double(config.temperature))
        parameters.prefillStepSize = config.completionPrefillStep(temperature: parameters.temperature)
        parameters.topP = Float(request.topP ?? Double(config.topP))
        parameters.topK = request.topK ?? config.topK
        parameters.minP = Float(request.minP ?? Double(config.minP))
        if let penalty = request.repetitionPenalty ?? config.repetitionPenalty.map(Double.init) {
            parameters.repetitionPenalty = Float(penalty)
        }
        if let penalty = request.presencePenalty ?? config.presencePenalty.map(Double.init) {
            parameters.presencePenalty = Float(penalty)
        }
        if let penalty = request.frequencyPenalty ?? config.frequencyPenalty.map(Double.init) {
            parameters.frequencyPenalty = Float(penalty)
        }
        if let seed = request.seed {
            parameters.randomSeed = seed
        }
        if let stop = request.stop, !stop.isEmpty {
            parameters.extraStopStrings = stop
        }
        parameters.maxTokens = reply
        return parameters
    }

    // MARK: - Stop reason mapping

    /// Patch a run with the MLX allocator snapshot captured at completion.
    private func captureRunMemory(_ run: inout GenerationRun) {
        let snapshot = Memory.snapshot()
        run.memoryActiveBytes = snapshot.activeMemory
        run.memoryCacheBytes = snapshot.cacheMemory
        run.memoryPeakBytes = snapshot.peakMemory
    }

    /// One authoritative usage record for buffered and streaming clients.
    private static func completeRunForClient(
        _ run: inout GenerationRun, info: GenerateCompletionInfo,
        restoreTracker: CacheRestoreTracker, iterationStart: Date
    ) {
        run.promptTokenCount = info.promptTokenCount
        run.completionTokenCount = info.generationTokenCount
        run.decodeTokensPerSecond = info.tokensPerSecond
        run.promptTokensPerSecond = info.promptTokensPerSecond
        run.prefillMilliseconds = info.promptTime * 1000
        run.generateMilliseconds = info.generateTime * 1000
        run.finishReason = Self.mapStopReason(info.stopReason, toolCallCount: run.toolCalls.count)
        run.cachedTokenCount = restoreTracker.restoredTokens
        run.cacheHit = restoreTracker.isCacheHit
        if run.prefillMilliseconds == 0 { run.prefillMilliseconds = Date().timeIntervalSince(iterationStart) * 1000 }
    }

    public static func mapStopReason(_ reason: GenerateStopReason, toolCallCount: Int) -> String {
        if toolCallCount > 0 { return "tool_calls" }
        switch reason {
        case .stop: return "stop"
        case .length: return "length"
        case .cancelled: return "stop"
        @unknown default: return "stop"
        }
    }
}

/// Thread-safe box for the per-request cache-restore tracker, driven by
/// `TokenIterator`'s prefillProgressHandler (the solo generate path emits
/// no `.prefillProgress` stream events; the handler receives them directly).
final class RestoreBox: Sendable {
    private let state = OSAllocatedUnfairLock(initialState: CacheRestoreTracker())
    var tracker: CacheRestoreTracker { state.withLock { $0 } }
    func observe(_ progress: PrefillProgress) { state.withLock { $0.observe(progress) } }
}

/// Tracks how many prompt tokens were restored from the coordinator's prefix
/// cache during one generation, from the `.prefillProgress` event stream.
/// Pure logic, kept out of the actor for direct unit testing.
///
/// The coordinator emits a `.cacheRestore`-stage frame carrying the matched
/// prefix length, then `.prefill` frames, then `.complete`. On a full
/// (uncached) prefill the first `.prefill` frame reports 0 completed tokens,
/// so no hit is inferred.
public struct CacheRestoreTracker: Sendable {
    public private(set) var restoredTokens = 0
    private var firstPrefillFrameSeen = false

    public mutating func observe(_ progress: PrefillProgress) {
        switch progress.stage {
        case .cacheRestore:
            restoredTokens = max(restoredTokens, progress.completedUnitCount)
        case .prefill:
            if !firstPrefillFrameSeen {
                firstPrefillFrameSeen = true
                if progress.completedUnitCount > 0 {
                    restoredTokens = max(restoredTokens, progress.completedUnitCount)
                }
            }
        default:
            break
        }
    }

    /// Drive the tracker from plain stage names (used by unit tests; the
    /// server path calls `observe(_ progress: PrefillProgress)`).
    public mutating func observe(stage: String, completed: Int) {
        switch stage {
        case "cacheRestore":
            restoredTokens = max(restoredTokens, completed)
        case "prefill":
            if !firstPrefillFrameSeen {
                firstPrefillFrameSeen = true
                if completed > 0 {
                    restoredTokens = max(restoredTokens, completed)
                }
            }
        default:
            break
        }
    }

    public var isCacheHit: Bool { restoredTokens > 0 }
}
