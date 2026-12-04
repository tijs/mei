import Foundation
import MLX
import MLXLMCommon
import MLXLLM
import MLXHuggingFace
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
        let headroom = ContextHeadroom.sample(allocatorLimit: config.memoryLimitBytes)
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
    public let config: ServerConfig
    private let logger = Logger(subsystem: "mei.engine", category: "engine")

    /// Bounded admission in front of the execution slot(s).
    /// `nonisolated let` so the status surface can read scheduling state
    /// while the actor itself is busy inside a long generation.
    private nonisolated let scheduler: RequestScheduler

    // In-process prefix reuse is owned by the container's CacheCoordinator
    // (see Engine.load): hash-chained paged KV blocks plus hybrid companion
    // state (Ornith GatedDelta), with the chat template's generation-prompt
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
    /// built on the first structured request (one decode per vocabulary
    /// entry) and reused for the process lifetime: the table depends only on
    /// the tokenizer and the declared vocabulary size, never on a request.
    /// The grammar state itself is per request (a fresh processor).
    private var fragmentTableCache: (vocabularySize: Int, table: any TokenFragmentTable)?

    public init(
        container: ModelContainer, config: ServerConfig, loadMemory: Memory.Snapshot? = nil,
        spillGeometry: ActiveKVSpillGeometry? = nil, spillColdPageBudget: Int = 0
    ) {
        let profile = ContextProfile.resolve(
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
        self.loadMemory = loadMemory
        self.scheduler = RequestScheduler(limits: .init(
            maxQueueDepth: config.maxQueueDepth,
            queueWaitTimeoutMilliseconds: config.queueWaitTimeoutMilliseconds,
            maxActiveGenerations: config.maxActiveGenerations))
    }

    /// Load a model from a local directory (config.json + safetensors +
    /// tokenizer files), using the pinned vmlx-swift stack.
    public static func load(config: ServerConfig) async throws -> Engine {
        var config = config
        let directory = URL(fileURLWithPath: config.modelDirectory, isDirectory: true)
        guard FileManager.default.fileExists(atPath: directory.path) else {
            throw EngineError.modelDirectoryMissing(config.modelDirectory)
        }
        try config.resolveRuntimePolicies()
        try config.validateActiveKVSpillDirectory()
        var modelConfiguration = try await FlintSupport.prepare(
            directory: directory, enabled: config.enableFlint, janghEnabled: config.enableFlintJANGH)
        if config.isSenseNovaLoop {
            // The root architecture name is distinct from Qwen3.5. Select
            // the parsers for the pinned release template's XML envelopes.
            modelConfiguration = ModelConfiguration(
                directory: directory, toolCallFormat: .xmlFunction,
                reasoningParserName: "think_xml")
        }
        if config.isInklingMini {
            modelConfiguration = ModelConfiguration(directory: directory, toolCallFormat: .inkling2,
                reasoningParserName: "inkling2")
        }
        try config.applyFlintGenerationDefaults()
        let verifiedInklingBundle = InklingSpillQualification.verifiedBundle(
            config, cpuBrand: InklingSupport.cpuBrand, memory: ProcessInfo.processInfo.physicalMemory)
        print("mei: cache mode \(config.effectiveCacheMode.rawValue) (requested \(config.cacheMode.rawValue); \(config.cacheDecision))")
        print("mei: weight storage owned; bounded model residency requested=\(config.keepModelInMemory)")
        // A reported memory limit below the model's working set makes MLX
        // alloc calls wait on scheduled tasks instead of failing — the
        // "hang" failure mode. If the operator configured an explicit limit
        // (bytes), apply it before the allocator starts seeing load traffic.
        applyExplicitMemoryLimits(config)
        let container = try await loadModelContainer(
            from: directory,
            using: #huggingFaceTokenizerLoader(),
            configuration: modelConfiguration,
            loadConfiguration: config.modelLoadConfiguration
        )
        // In-process multi-tier KV reuse (the benchmark's growing-transcript
        // pattern): the coordinator owns prefix matching, block hashing, and
        // hybrid companion-state (GatedDelta/SSM) restore across requests —
        // the machinery the hand-rolled exact-extension slot could not
        // provide for hybrid models. The resolved cache policy selects the
        // disk tier when required. pagedBlockSize 16 follows upstream hybrid
        // guidance (short system-only prefixes still store blocks).
        if config.cacheReuse {
            let diskEnabled = !config.kvCacheDir.isEmpty
            let diskCacheDir: URL? = diskEnabled
                ? URL(fileURLWithPath: config.kvCacheDir, isDirectory: true)
                : nil
            if diskEnabled {
                try? FileManager.default.createDirectory(
                    at: diskCacheDir!, withIntermediateDirectories: true)
            }
            var cacheConfig = CacheCoordinatorConfig(
                usePagedCache: !config.isInklingMini,
                enableDiskCache: diskEnabled,
                pagedBlockSize: 16,
                maxCacheBlocks: 8192,
                maxCacheBytes: config.prefixCacheLimitBytes,
                diskCacheDir: diskCacheDir,
                enableSSMReDerive: config.enableSSMReDerive,
                modelKey: "\(config.servedModelID)-total-\(config.contextCap)")
            cacheConfig.useAlignedVisitSnapshots = config.isInklingMini
            await container.enableCachingAsync(config: cacheConfig)
            let topology = await container.cacheTopologySnapshot()
            let memoryTier = config.isInklingMini ? "aligned visit snapshot" : "paged in-memory"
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
        return Engine(
            container: container, config: config, loadMemory: captureLoadMemorySnapshot(),
            spillGeometry: spillGeometry, spillColdPageBudget: spillColdPageBudget)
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
        Self.cacheStatus(container.cacheCoordinator)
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
        try await scheduler.submit(priority: request.priority) { grant in
            try await withContextPressureGuard {
                try await self.chatRunLocked(request: request, grant: grant)
            }
        }
    }

    public func chatRunStreaming(request: ChatRequest) -> AsyncThrowingStream<StreamEvent, Error> {
        // The producer task is cancelled when the stream's consuming task is
        // cancelled (a client disconnect). That cancellation reaches the
        // generation through `runStreamingLocked`, which stops the vmlx
        // producer and suppresses the success finish frame for a cancelled
        // run.
        makeCancellableStream { continuation in
            try await self.scheduler.submit(priority: request.priority) { grant in
                try await withContextPressureGuard {
                    try await self.runStreamingLocked(
                        request: request, grant: grant, continuation: continuation)
                }
            }
        }
    }

    private func chatRunLocked(request: ChatRequest, grant: SlotGrant) async throws -> GenerationRun {
        try Task.checkCancellation()
        try SenseNovaSupport.validateInput(request, textOnly: config.isSenseNovaLoop)
        try InklingSupport.validateInput(request, enabled: config.isInklingMini)
        // Structured requests: compile + build the constraint processor
        // BEFORE any tokenization work, and force thinking off (the grammar
        // constrains the first sampled token to start a JSON value).
        let structuredPlan = try await makeStructuredPlan(for: request)
        let (template, tokens, context, preparedInput) = try await prepareChatInput(
            messages: request.messages, containsUnknownContent: request.containsUnknownContent,
            tools: request.tools,
            enableThinking: requestEnableThinking(request),
            reasoningEffort: request.reasoningEffort,
            toolChoice: request.toolChoice,
            structured: structuredPlan != nil)
        let anchors = preparedInput == nil
            ? try await ssmAnchorOffsets(
                template: template, tools: request.tools, context: context, tokens: tokens)
            : []
        let reservation = UUID()
        let placement = try await reserve(reservation, prompt: tokens.count, maxTokens: request.maxTokens)
        defer { reservations.withLock { $0.release(reservation) } }
        let parameters = try await makeParameters(
            reply: placement.reply, tokens: tokens, request: request, templateCount: template.count,
            context: context, anchorOffsets: anchors)
        let prefixCounts = preparedInput == nil
            ? await canonicalPrefixBoundaries(
                template: template, tools: request.tools, context: context,
                tokens: tokens, anchors: parameters.ssmAnchorBoundaries)
            : nil
        if config.logRequests {
            print("mei: chat request tokens \(tokens.count)")
            fflush(stdout)
        }
        let run = try await generateLocked(
            tokens: tokens,
            parameters: parameters,
            placement: placement,
            tools: request.tools,
            cachePrefixCounts: prefixCounts,
            preparedInput: preparedInput,
            structuredPlan: structuredPlan,
            grant: grant)
        return run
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
        let vocabularySize = try StructuredGeneration.modelVocabularySize(
            modelDirectory: config.modelDirectory)
        let table: any TokenFragmentTable
        if let cached = fragmentTableCache, cached.vocabularySize == vocabularySize {
            table = cached.table
        } else {
            table = try TokenizerFragmentTable(
                tokenizer: await container.tokenizer,
                vocabularySize: vocabularySize,
                additionalEndOfSequenceTokenIds: await container.configuration.eosTokenIds)
            fragmentTableCache = (vocabularySize, table)
        }
        return try StructuredGeneration.plan(for: request.responseFormat, table: table)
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
        messages: [APIMessage], containsUnknownContent: Bool,
        tools: [MeiJSONValue]?,
        enableThinking: Bool?,
        reasoningEffort: String?,
        toolChoice: MeiJSONValue?,
        structured: Bool = false
    ) async throws -> (template: [[String: any Sendable]], tokens: [Int],
                       context: [String: any Sendable]?, input: LMInput?) {
        guard !containsUnknownContent else {
            throw RequestFieldError.invalidMessageContent("unsupported message content part")
        }
        let template = messages.map { MessageMapping.templateDictionary(from: $0) }
        let templateTools = MessageMapping.templateTools(tools)
        let context = MessageMapping.additionalContext(
            enableThinking: enableThinking ?? config.enableThinking,
            // Structured requests force thinking off: no `reasoning_effort`
            // may re-enable a think prefill the JSON grammar cannot start
            // from, including the operator's server-side default.
            reasoningEffort: structured ? nil : (reasoningEffort ?? config.reasoningEffort),
            toolChoice: toolChoice)
        if messages.contains(where: { $0.contentParts.containsImage }) {
            let input = try await VisionChatInput.prepare(
                messages: messages, template: template, tools: templateTools,
                context: context, container: container)
            let tokens = input.text.tokenIds ?? input.text.tokens.asArray(Int.self)
            return (template, tokens, context, input)
        }
        let tokenizer = await container.tokenizer
        let tokens = try tokenizer.applyChatTemplate(
            messages: template, tools: templateTools, additionalContext: context)
        return (template, tokens, context, nil)
    }

    private func generateLocked(
        tokens: [Int],
        parameters: GenerateParameters,
        placement: ContextPlacement,
        tools: [MeiJSONValue]?,
        cachePrefixCounts: [Int]? = nil,
        preparedInput: LMInput? = nil,
        structuredPlan: StructuredGeneration.Plan? = nil,
        grant: SlotGrant
    ) async throws -> GenerationRun {
        // Emit the token array as `[1, T]` (batch-first), matching the raw
        // completions path and the vmlx cache-restore rebuild. A multimodal
        // bundle routed through the loader's VLM-first registry (Gemma4 with a
        // bundled vision tower, Qwen3.5/3.8 with vision_config) runs its VLM
        // `prepare`, which embeds `tokens` directly; a 1-D array yields a 2-D
        // embedding whose `dim(1)` is the hidden size and chunked prefill then
        // slices out of rank -> precondition crash (Gemma4.prepare measured
        // 2026-09-03, 19-token chat prompt). Text-only models take the
        // rank-safe LLM default prepare, which flattens [1, T] and only
        // rejects batch > 1, so [1, T] is safe for every model class.
        // SSM anchor offsets are the stable system+tools prefix boundaries
        // (see ssmAnchorOffsets). vmlx's post-answer boundary store loop
        // iterates `cachePrefixTokenCounts`, and for a hybrid cache it stores
        // ONLY boundaries also listed in `cacheStablePrefixTokenCounts` — the
        // field documented as "deliberately persisted for reuse by unrelated
        // new chat sessions". Passing neither is why every new conversation
        // re-prefilled the whole shared prefix: the only stored boundary was
        // the generation-stripped one, which already contains this turn's own
        // user tokens, so its key never matched another conversation.
        let input = preparedInput ?? LMInput(
            tokens: MLXArray(tokens).expandedDimensions(axis: 0),
            tokenIds: tokens,
            cachePrefixTokenCounts: cachePrefixCounts ?? parameters.ssmAnchorBoundaries,
            cacheStablePrefixTokenCounts: parameters.ssmAnchorBoundaries,
            toolSchemas: MessageMapping.templateTools(tools))

        let modelBox: MeiBox<any LanguageModel> = await container.perform { context in
            MeiBox(context.model)
        }
        let model = modelBox.value
        var parameters = parameters
        let spilledCache = try spillCache(for: placement, model: model, parameters: &parameters)
        let restoreBox = RestoreBox()
        let logProgress = self.config.logRequests
        let iterationStart = Date()
        let iterator: TokenIterator
        do {
            iterator = try TokenIterator(
                input: input,
                model: model,
                cache: spilledCache ?? model.newCache(parameters: parameters),
                parameters: parameters,
                cacheCoordinator: container.cacheCoordinator,
                prefillProgressHandler: { progress in
                    if logProgress {
                        print("mei: pp stage=\(progress.stage.rawValue) completed=\(progress.completedUnitCount) total=\(progress.totalUnitCount)")
                        fflush(stdout)
                    }
                    restoreBox.tracker.observe(progress)
                },
                additionalProcessor: structuredPlan?.processor,
                activeSpillPrefixCache: spillPrefixCache)
        } catch {
            throw spillPreparationError(error, placement: placement)
        }
        let (stream, task) = MLXLMCommon.generateTask(
            promptTokenCount: tokens.count,
            modelConfiguration: await container.configuration,
            tokenizer: await container.tokenizer,
            iterator: iterator,
            extraStopStrings: parameters.extraStopStrings,
            toolSchemas: MessageMapping.templateTools(tools))

        var run = GenerationRun()
        run.priority = grant.priority.rawValue
        run.queueWaitMilliseconds = grant.queueWaitMilliseconds
        var restoreTracker = restoreBox.tracker
        var info: GenerateCompletionInfo?
        // Cancellation reaches the engine through the caller's task. Stop
        // vmlx's producer task: its decode loop checks `Task.isCancelled`
        // between tokens (and the chunked prefill between chunks) and still
        // runs its post-answer drain and cache store before the stream ends,
        // so the execution slot is not released until that cleanup is done.
        await withTaskCancellationHandler {
            for await item in stream {
                switch item {
                case .chunk(let chunk):
                    run.text += chunk
                case .reasoning(let reason):
                    run.reasoning += reason
                case .toolCall(let call):
                    run.toolCalls.append(.init(
                        id: call.id ?? "call_\(UUID().uuidString.lowercased().prefix(12))",
                        name: call.function.name,
                        argumentsJSON: Self.toolArgumentsJSON(call, tools: tools)))
                case .toolCallProgress:
                    break  // assembled into .toolCall on envelope close
                case .prefillProgress(let progress):
                    if config.logRequests {
                        logger.info("prefill \(progress.stage.rawValue, privacy: .public) \(progress.completedUnitCount)/\(progress.totalUnitCount)")
                    }
                case .info(let completionInfo):
                    info = completionInfo
                }
            }
        } onCancel: {
            task.cancel()
        }
        await task.value
        recordSpillUsage(info)
        let cancelled = Task.isCancelled

        // A captured constraint failure — or a stop that contradicts the
        // constraint (no complete root value while the response would report
        // `stop`) — means the answer cannot be trusted to satisfy the
        // request: fail it instead of returning an unconstrained answer.
        // A cancelled run is exempt: the client is gone, stopping the
        // generation leaves an incomplete root by design, and the run is
        // recorded once as `cancelled` below — never as a structured-output
        // failure.
        if !cancelled, let error = Self.terminalGenerationError(
            info, structuredPlan: structuredPlan, toolCallCount: run.toolCalls.count) {
            throw error
        }

        Self.completeRunForClient(
            &run, info: info, fallbackPromptTokens: tokens.count,
            restoreTracker: restoreTracker, iterationStart: iterationStart)
        run.wallMilliseconds = Date().timeIntervalSince(iterationStart) * 1000
        if cancelled {
            // The client went away: this run is not an answer. The request
            // log records it as `cancelled` (the one place a cancelled run
            // is recorded) and the request fails instead of reporting
            // success to a caller that is no longer listening.
            run.finishReason = "cancelled"
        }
        captureRunMemory(&run)
        RequestLog.record(run, kind: "chat")
        if cancelled {
            throw CancellationError()
        }

        if config.logRequests {
            print("mei: run tokens \(run.promptTokenCount) cached \(run.cachedTokenCount) decode \(String(format: "%.1f", run.decodeTokensPerSecond)) tok/s")
            fflush(stdout)
        }
        return run
    }

    private func runStreamingLocked(
        request: ChatRequest,
        grant: SlotGrant,
        continuation: AsyncThrowingStream<StreamEvent, Error>.Continuation
    ) async throws {
        try Task.checkCancellation()
        try SenseNovaSupport.validateInput(request, textOnly: config.isSenseNovaLoop)
        try InklingSupport.validateInput(request, enabled: config.isInklingMini)
        // Structured requests: same pre-generation plan as the buffered path.
        let structuredPlan = try await makeStructuredPlan(for: request)
        let (template, tokens, context, preparedInput) = try await prepareChatInput(
            messages: request.messages, containsUnknownContent: request.containsUnknownContent,
            tools: request.tools,
            enableThinking: requestEnableThinking(request),
            reasoningEffort: request.reasoningEffort,
            toolChoice: request.toolChoice,
            structured: structuredPlan != nil)
        let anchors = preparedInput == nil
            ? try await ssmAnchorOffsets(
                template: template, tools: request.tools, context: context, tokens: tokens)
            : []
        let reservation = UUID()
        let placement = try await reserve(reservation, prompt: tokens.count, maxTokens: request.maxTokens)
        defer { reservations.withLock { $0.release(reservation) } }
        var parameters = try await makeParameters(
            reply: placement.reply, tokens: tokens, request: request, templateCount: template.count,
            context: context, anchorOffsets: anchors)
        // Batch-first `[1, T]` tokens like generateLocked and the raw path — see
        // the comment there; Gemma4's VLM prepare crashed on 1-D chat tokens.
        // See the note in generateLocked: these two fields are what let the
        // shared system+tools prefix be stored for other conversations.
        let streamPrefixCounts = preparedInput == nil
            ? await canonicalPrefixBoundaries(
                template: template, tools: request.tools, context: context,
                tokens: tokens, anchors: parameters.ssmAnchorBoundaries)
            : []
        let input = preparedInput ?? LMInput(
            tokens: MLXArray(tokens).expandedDimensions(axis: 0),
            tokenIds: tokens,
            cachePrefixTokenCounts: streamPrefixCounts,
            cacheStablePrefixTokenCounts: parameters.ssmAnchorBoundaries,
            toolSchemas: MessageMapping.templateTools(request.tools))

        let modelBox: MeiBox<any LanguageModel> = await container.perform { context in
            MeiBox(context.model)
        }
        let model = modelBox.value
        let spilledCache = try spillCache(for: placement, model: model, parameters: &parameters)
        let restoreBox = RestoreBox()
        let logProgress = self.config.logRequests
        let iterationStart = Date()
        let iterator: TokenIterator
        do {
            iterator = try TokenIterator(
                input: input,
                model: model,
                cache: spilledCache ?? model.newCache(parameters: parameters),
                parameters: parameters,
                cacheCoordinator: container.cacheCoordinator,
                prefillProgressHandler: { progress in
                    if logProgress {
                        print("mei: pp stage=\(progress.stage.rawValue) completed=\(progress.completedUnitCount) total=\(progress.totalUnitCount)")
                        fflush(stdout)
                    }
                    restoreBox.tracker.observe(progress)
                },
                additionalProcessor: structuredPlan?.processor,
                activeSpillPrefixCache: spillPrefixCache)
        } catch {
            throw spillPreparationError(error, placement: placement)
        }
        let (stream, task) = MLXLMCommon.generateTask(
            promptTokenCount: tokens.count,
            modelConfiguration: await container.configuration,
            tokenizer: await container.tokenizer,
            iterator: iterator,
            extraStopStrings: parameters.extraStopStrings,
            toolSchemas: MessageMapping.templateTools(request.tools))

        var run = GenerationRun()
        run.priority = grant.priority.rawValue
        run.queueWaitMilliseconds = grant.queueWaitMilliseconds
        // Set when vmlx's `.info` lands; the producer keeps working after it.
        var infoObservedAt: Date?
        var finished = false
        var argumentStream = InklingToolArgumentStream(tools: config.isInklingMini ? request.tools : nil)
        var argumentStreamFailure = false
        var restoreTracker = restoreBox.tracker
        var info: GenerateCompletionInfo?
        // True when the terminal frame was withheld because the request was
        // cancelled (client disconnect): a cancelled run must never look like
        // a completed one, in the stream or in the request log.
        var terminalCancelled = false
        // Cancellation reaches the engine through the producer task. Stop
        // vmlx's producer: its decode loop checks `Task.isCancelled` between
        // tokens (and the chunked prefill between chunks) and still runs its
        // post-answer drain and cache store before the stream ends, so the
        // execution slot is not released until that cleanup is done.
        await withTaskCancellationHandler {
            streamLoop: for await item in stream {
                switch item {
                case .chunk(let chunk):
                    run.text += chunk
                    continuation.yield(.chunk(chunk))
                case .reasoning(let reason):
                    run.reasoning += reason
                    continuation.yield(.reasoning(reason))
                case .toolCall(let call):
                    var emitting = GenerationRun.ToolCallEmitting(
                        id: call.id ?? "call_\(UUID().uuidString.lowercased().prefix(12))",
                        name: call.function.name,
                        argumentsJSON: Self.toolArgumentsJSON(call, tools: request.tools))
                    let streamedID: String?
                    do {
                        streamedID = try argumentStream.finish(
                            name: emitting.name, argumentsJSON: emitting.argumentsJSON)
                    } catch {
                        argumentStreamFailure = true
                        task.cancel()
                        break streamLoop
                    }
                    if let streamedID { emitting.id = streamedID }
                    // Distinct tool calls must stream under distinct OpenAI indexes;
                    // clients merge deltas keyed by index, so two calls at index 0
                    // would otherwise concatenate name/arguments.
                    let index = run.toolCalls.count
                    run.toolCalls.append(emitting)
                    if streamedID == nil { continuation.yield(.toolCall(index: index, call: emitting)) }
                case .toolCallProgress(let text):
                    if let delta = argumentStream.feed(text, index: run.toolCalls.count) {
                        continuation.yield(.toolCallDelta(delta))
                    }
                case .prefillProgress(let progress):
                    if config.logRequests {
                        logger.info("prefill \(progress.stage.rawValue, privacy: .public) \(progress.completedUnitCount)/\(progress.totalUnitCount)")
                    }
                    continuation.yield(.prefill(completed: progress.completedUnitCount, total: progress.totalUnitCount))
                case .info(let completionInfo):
                    // The constraint already failed, or the stop contradicts it
                    // (no complete root value while the finish would say `stop`):
                    // never emit a success finish frame. Stop consuming; the
                    // check after `task.value` fails the stream instead.
                    info = completionInfo
                    if Self.terminalGenerationError(
                        completionInfo, structuredPlan: structuredPlan,
                        toolCallCount: run.toolCalls.count) != nil {
                        break streamLoop
                    }
                    // vmlx yields `.info` as soon as generation is complete and
                    // BEFORE the post-answer GPU drain, cache store and advisor
                    // drain; only the STREAM END covers those. Its generate loop
                    // states the contract explicitly: "Safety is preserved by the
                    // STREAM END, not by `.info` ordering ... Consumers acting on
                    // `.info` alone get exactly the intended early spinner-off;
                    // they cannot reach the model without the lease." Mei's lease
                    // is the scheduler slot held by this function, so handing
                    // the client its finish frame and usage here is safe: the
                    // slot is still held until `task.value` returns
                    // below, and the cache store still cannot race the next
                    // request.
                    infoObservedAt = Date()
                    Self.completeRunForClient(
                        &run, info: completionInfo, fallbackPromptTokens: tokens.count,
                        restoreTracker: restoreTracker, iterationStart: iterationStart)
                    terminalCancelled = Task.isCancelled
                    if !terminalCancelled {
                        continuation.yield(.finish(run))
                        continuation.finish()
                    }
                    finished = true
                }
            }
        } onCancel: {
            task.cancel()
        }
        await task.value
        recordSpillUsage(info)
        if argumentStreamFailure {
            throw EngineError.generationFailed("streamed tool arguments did not match the validated invocation")
        }
        // A captured constraint failure — or a stop that contradicts the
        // constraint (no complete root value while the finish would say
        // `stop`) — fails the stream (the SSE handler turns the thrown error
        // into a stream error frame): the client never receives a finish
        // frame for an unconstrained answer. A cancelled run is exempt: the
        // client is gone, stopping the generation leaves an incomplete root
        // by design, and the run is recorded once as `cancelled` below —
        // never as a structured-output failure or success.
        let cancelled = Task.isCancelled
        if !cancelled, let error = Self.terminalGenerationError(
            info, structuredPlan: structuredPlan, toolCallCount: run.toolCalls.count) {
            throw error
        }
        if !finished {
            Self.completeRunForClient(
                &run, info: info, fallbackPromptTokens: tokens.count,
                restoreTracker: restoreTracker, iterationStart: iterationStart)
            terminalCancelled = Task.isCancelled
            if !terminalCancelled {
                // No `.info` at all and not cancelled (failed producer): the
                // client still needs a terminal frame, so finish here exactly
                // as before.
                continuation.yield(.finish(run))
                continuation.finish()
            }
        }

        // Logged after the producer ends: `wall_ms` still covers the whole run,
        // and `finalize_ms` is the post-token tail (drain + cache store +
        // advisor) the client no longer waits for before its finish frame.
        run.finalizeMilliseconds = infoObservedAt.map { Date().timeIntervalSince($0) * 1000 } ?? 0
        run.wallMilliseconds = Date().timeIntervalSince(iterationStart) * 1000
        if terminalCancelled {
            run.finishReason = "cancelled"
        }
        captureRunMemory(&run)
        RequestLog.record(run, kind: "chat_stream")
        // Let the outer pressure guard distinguish a critical interruption
        // from a disconnect before the producer closes the HTTP stream.
        try Task.checkCancellation()
    }

    private static func terminalGenerationError(
        _ info: GenerateCompletionInfo?, structuredPlan: StructuredGeneration.Plan? = nil,
        toolCallCount: Int = 0
    ) -> EngineError? {
        if let failure = structuredPlan?.runRecord.failure {
            return StructuredGeneration.generationFailure(failure)
        }
        if let failure = info?.generationFailure {
            return .generationFailed(failure.cause)
        }
        return StructuredGeneration.postGenerationError(
            plan: structuredPlan, stopReason: info?.stopReason, toolCallCount: toolCallCount)
    }

    // MARK: - Text completion (/v1/completions)

    public func completionRun(request: CompletionRequest) async throws -> GenerationRun {
        try await scheduler.submit(priority: request.priority) { grant in
            try await withContextPressureGuard {
                try await self.completionRunLocked(request: request, grant: grant)
            }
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
        var parameters = try await makeCompletionParameters(reply: placement.reply, tokens: tokens, request: request)

        // Raw completions participate in the same paged prefix cache as chat:
        // any request whose token stream extends a stored prefix resumes from
        // the coordinator's KV and only the new tokens are prefilled.
        //
        // Emit the token array as `[1, T]` (batch-first), matching the shape
        // the cache-restore path already rebuilds for VLM-routed bundles
        // (vmlx Evaluate.swift "Rebuild inputForPrepare with tokens shaped as
        // [1, T]"). A multimodal bundle such as mlx-community/Qwen3.8-27B-4bit
        // (vision_config + processor files) routes to MLXVLM.Qwen35 through
        // the loader's VLM-first factory registry, and its `prepare` reads
        // `tokens.dim(1)` unconditionally — a 1-D token array dies there with
        // `Fatal error: SmallVector out of range` (mlx/c/array.cpp:335) at ANY
        // prompt length (measured 11/60/30k/65k tokens). Text-only bundles
        // (Mei-produced 5-bit) load the rank-safe MLXLLM default prepare,
        // which flattens and only rejects batch > 1, so [1, T] is safe for
        // both model classes.
        let input = LMInput(
            tokens: MLXArray(tokens).expandedDimensions(axis: 0),
            tokenIds: tokens)

        let modelBox: MeiBox<any LanguageModel> = await container.perform { context in
            MeiBox(context.model)
        }
        let model = modelBox.value
        let spilledCache = try spillCache(for: placement, model: model, parameters: &parameters)
        let cache: [any KVCache]
        if let spilledCache {
            cache = spilledCache
        } else if config.greedyCompletionPrefillStepSize == 256,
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
        let restoreBox = RestoreBox()
        let logProgress = self.config.logRequests
        let iterationStart = Date()
        let iterator: TokenIterator
        do {
            iterator = try TokenIterator(
                input: input,
                model: model,
                cache: cache,
                parameters: parameters,
                cacheCoordinator: container.cacheCoordinator,
                prefillProgressHandler: { progress in
                    if logProgress {
                        print("mei: pp stage=\(progress.stage.rawValue) completed=\(progress.completedUnitCount) total=\(progress.totalUnitCount)")
                        fflush(stdout)
                    }
                    restoreBox.tracker.observe(progress)
                },
                activeSpillPrefixCache: spillPrefixCache)
        } catch {
            throw spillPreparationError(error, placement: placement)
        }
        let (stream, task) = MLXLMCommon.generateTask(
            promptTokenCount: tokens.count,
            modelConfiguration: await container.configuration,
            tokenizer: await container.tokenizer,
            iterator: iterator,
            extraStopStrings: request.stop ?? [],
            toolSchemas: nil,
            parseChatMarkup: false)

        var run = GenerationRun()
        run.priority = grant.priority.rawValue
        run.queueWaitMilliseconds = grant.queueWaitMilliseconds
        var restoreTracker = restoreBox.tracker
        var info: GenerateCompletionInfo?
        // Same cancellation contract as generateLocked: stop vmlx's producer
        // task and wait for its drain/cache-store cleanup before the slot is
        // released; a cancelled run is never reported as a success.
        await withTaskCancellationHandler {
            for await item in stream {
                switch item {
                case .chunk(let chunk): run.text += chunk
                case .toolCall(let call):
                    run.toolCalls.append(.init(
                        id: call.id ?? "call_\(UUID().uuidString.lowercased().prefix(12))",
                        name: call.function.name,
                        argumentsJSON: Self.toolArgumentsJSON(call, tools: nil)))
                case .prefillProgress(let progress):
                    if config.logRequests {
                        logger.info("prefill \(progress.stage.rawValue, privacy: .public) \(progress.completedUnitCount)/\(progress.totalUnitCount)")
                    }
                case .info(let completionInfo): info = completionInfo
                default: break
                }
            }
        } onCancel: {
            task.cancel()
        }
        await task.value
        recordSpillUsage(info)
        let cancelled = Task.isCancelled
        if !cancelled, let error = Self.terminalGenerationError(info) { throw error }
        Self.completeRunForClient(
            &run, info: info, fallbackPromptTokens: tokens.count,
            restoreTracker: restoreTracker, iterationStart: iterationStart)
        run.wallMilliseconds = Date().timeIntervalSince(iterationStart) * 1000
        if cancelled {
            run.finishReason = "cancelled"
        }
        captureRunMemory(&run)
        RequestLog.record(run, kind: "completion")
        if cancelled {
            throw CancellationError()
        }
        return run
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
        parameters.prefillStepSize = config.prefillStepSize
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

    /// Applies vmlx's completion info plus the cache-restore counters, leaving
    /// a run ready to answer a client. The streaming path calls this the moment
    /// `.info` lands (to answer early) and again on its no-`.info` fallback, so
    /// both derive the emitted usage and the logged metrics identically.
    private static func completeRunForClient(
        _ run: inout GenerationRun,
        info: GenerateCompletionInfo?,
        fallbackPromptTokens: Int,
        restoreTracker: CacheRestoreTracker,
        iterationStart: Date
    ) {
        if let info {
            run.promptTokenCount = info.promptTokenCount
            run.completionTokenCount = info.generationTokenCount
            run.decodeTokensPerSecond = info.tokensPerSecond
            run.promptTokensPerSecond = info.promptTokensPerSecond
            run.prefillMilliseconds = info.promptTime * 1000
            run.generateMilliseconds = info.generateTime * 1000
            run.finishReason = Self.mapStopReason(info.stopReason, toolCallCount: run.toolCalls.count)
        } else {
            run.promptTokenCount = fallbackPromptTokens
            run.completionTokenCount = run.text.isEmpty ? 0 : 1
        }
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
final class RestoreBox: @unchecked Sendable {
    var tracker = CacheRestoreTracker()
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
