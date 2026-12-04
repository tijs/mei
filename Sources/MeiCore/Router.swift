import Foundation
import NIOCore
import NIOHTTP1

/// JSON + SSE response assembly shared by the HTTP handlers.
public final class ResponseSerializer: @unchecked Sendable {
    private let encoder: JSONEncoder

    public init() {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        self.encoder = encoder
    }

    public func json<T: Encodable>(_ value: T) -> String {
        guard let data = try? encoder.encode(value),
            let string = String(data: data, encoding: .utf8)
        else {
            return #"{"error":{"message":"encoding failure","type":"internal_error"}}"#
        }
        return string
    }

    public func errorPayload(_ message: String, type: String = "invalid_request_error", code: String? = nil, param: String? = nil) -> String {
        json(APIErrorEnvelope(error: .init(message: message, type: type, code: code, param: param)))
    }
}

public protocol InferenceService: Sendable {
    var config: ServerConfig { get }
    func chatRun(request: ChatRequest) async throws -> GenerationRun
    func completionRun(request: CompletionRequest) async throws -> GenerationRun
    /// Emit events serially. A successful finish can precede method return;
    /// the operation is not complete until backend cleanup has drained.
    func deliverChat(request: ChatRequest, emit: @escaping @Sendable (StreamEvent) throws -> Void) async throws
    func statusResponse(startedAt: Date) async -> MeiStatusResponse
}

extension Engine: InferenceService {
    public nonisolated func statusResponse(startedAt: Date) async -> MeiStatusResponse {
        let report = Engine.liveMemoryReport()
        let cache = cacheStatus()
        let scheduler = Router.schedulerStatus(await schedulerSnapshot())
        return MeiStatusResponse(
            runtimePolicies: runtimePolicyStatus(),
            status: "ok",
            model: config.servedModelID,
            contextCap: contextCap, contextMode: config.automaticContext ? "auto" : "fixed",
            availableContextTokens: availableContextTokens(),
            activeKVSpill: activeKVSpillStatus(),
            prefillStepSize: config.prefillStepSize,
            greedyCompletionPrefillStepSize: config.greedyCompletionPrefillStepSize,
            maxTokens: config.maxTokensDefault,
            kvBits: config.kvBits,
            cacheReuse: config.cacheReuse,
            uptimeSeconds: Int(Date().timeIntervalSince(startedAt)),
            memory: report,
            cache: cache,
            scheduler: scheduler)
    }
}

/// OpenAI-shape API router. Pure request→response mapping; the engine owns
/// all inference state.
public final class Router: @unchecked Sendable {
    public let engine: any InferenceService
    public var config: ServerConfig { engine.config }
    public let serializer = ResponseSerializer()
    public let startedAt: Date

    public init(engine: any InferenceService) {
        self.engine = engine
        self.startedAt = Date()
    }

    @available(*, deprecated, message: "The loaded engine owns the effective serving configuration")
    public convenience init(engine: Engine, config: ServerConfig) { self.init(engine: engine) }

    public enum RouteResult {
        case plain(status: HTTPResponseStatus, contentType: String, body: String)
        case stream(request: ChatRequest)
        case notFound
    }

    /// Synchronous dispatch for non-streaming routes. Streaming routes
    /// return `.stream` immediately; the HTTP handler feeds them.
    public func route(method: HTTPMethod, uri: String, body: Data) async -> RouteResult {
        switch (method, uri) {
        case (.GET, "/v1/models"), (.GET, "/v1/models/"):
            return models()
        case (.GET, "/healthz"), (.GET, "/health"):
            return .plain(status: .ok, contentType: "application/json", body: #"{"status":"ok"}"#)
        case (.GET, "/v1/mei/status"):
            return await status()
        case (.POST, "/v1/chat/completions"):
            return await chat(body: body)
        case (.POST, "/v1/completions"):
            return await completion(body: body)
        default:
            return .notFound
        }
    }

    private func models() -> RouteResult {
        let response = ModelsResponse(data: [
            .init(id: config.servedModelID, created: Int(startedAt.timeIntervalSince1970))
        ])
        return .plain(status: .ok, contentType: "application/json", body: serializer.json(response))
    }

    private func status() async -> RouteResult {
        let response = await engine.statusResponse(startedAt: startedAt)
        return .plain(status: .ok, contentType: "application/json", body: serializer.json(response))
    }

    /// Map the scheduler's live snapshot onto the wire shape of
    /// /v1/mei/status. Pure and static so the shape is unit-testable without
    /// an Engine.
    public static func schedulerStatus(_ snapshot: RequestScheduler.Snapshot) -> MeiSchedulerStatus {
        MeiSchedulerStatus(
            running: snapshot.running,
            activeGenerations: snapshot.activeGenerations,
            maxActiveGenerations: snapshot.limits.maxActiveGenerations,
            peakActiveGenerations: snapshot.counters.peakActiveGenerations,
            queueDepth: snapshot.queueDepth,
            queuedInteractive: snapshot.queuedInteractive,
            queuedBackground: snapshot.queuedBackground,
            maxQueueDepth: snapshot.limits.maxQueueDepth,
            queueWaitTimeoutMs: snapshot.limits.queueWaitTimeoutMilliseconds,
            admitted: snapshot.counters.admitted,
            completed: snapshot.counters.completed,
            failed: snapshot.counters.failed,
            cancelledQueued: snapshot.counters.cancelledQueued,
            cancelledActive: snapshot.counters.cancelledActive,
            rejectedQueueFull: snapshot.counters.rejectedQueueFull,
            rejectedTimeout: snapshot.counters.rejectedTimeout,
            slotReleases: snapshot.counters.slotReleases,
            lastQueueWaitMs: snapshot.counters.lastQueueWaitMilliseconds,
            maxQueueWaitMs: snapshot.counters.maxQueueWaitMilliseconds,
            lastCancelToReleaseMs: snapshot.counters.lastCancelToReleaseMilliseconds,
            maxCancelToReleaseMs: snapshot.counters.maxCancelToReleaseMilliseconds)
    }

    private func chat(body: Data) async -> RouteResult {
        do {
            var request = try ChatRequest(json: body)
            try SenseNovaSupport.validateInput(request, textOnly: engine.config.isSenseNovaLoop)
            try InklingSupport.validateInput(request, enabled: engine.config.isInklingMini)
            // Structured requests are validated and compiled BEFORE
            // generation: compiler rejections and unsupported combinations
            // are HTTP 400, including for streaming requests (the response
            // has not started yet). Ordinary text requests skip this.
            request.compiledFormat = try Self.validateStructuredRequest(request)
            if request.stream {
                return .stream(request: request)
            }
            let run = try await engine.chatRun(request: request)
            return .plain(
                status: .ok, contentType: "application/json",
                body: serializer.json(Self.completionResponse(run: run, model: config.servedModelID, emitReasoning: config.emitReasoning)))
        } catch {
            return Self.errorResult(error, serializer: serializer)
        }
    }

    private func completion(body: Data) async -> RouteResult {
        do {
            let request = try CompletionRequest(json: body)
            guard !request.stream else {
                return .plain(status: .badRequest, contentType: "application/json",
                    body: serializer.errorPayload(
                        "Streaming text completions are not supported; use /v1/chat/completions for streaming.",
                        code: "unsupported_stream", param: "stream"))
            }
            let run = try await engine.completionRun(request: request)
            return .plain(
                status: .ok, contentType: "application/json",
                body: serializer.json(Self.textCompletionResponse(run: run, model: config.servedModelID)))
        } catch {
            return Self.errorResult(error, serializer: serializer)
        }
    }

    /// Map a thrown request/engine error onto the HTTP response the client
    /// sees. Pure and static so the error contract is unit-testable without
    /// an Engine; the existing 400/500 shapes stay byte-compatible.
    public static func errorResult(_ error: Error, serializer: ResponseSerializer) -> RouteResult {
        let plain = errorPlain(error, serializer: serializer)
        return .plain(status: plain.status, contentType: plain.contentType, body: plain.body)
    }

    /// The non-streaming error response for a thrown request/engine error, as
    /// a plain tuple so the streaming handler's pre-header failure path
    /// (admission refusals, pre-generation engine failures) shares exactly
    /// the same mapping as `errorResult`.
    public static func errorPlain(
        _ error: Error, serializer: ResponseSerializer
    ) -> (status: HTTPResponseStatus, contentType: String, body: String) {
        if let inputError = error as? InklingSupport.InputError {
            return (.badRequest, "application/json", serializer.errorPayload(inputError.localizedDescription, code: "inkling_input_unsupported", param: "messages"))
        }
        if let formatError = error as? ResponseFormatError {
            return (
                .badRequest, "application/json",
                serializer.errorPayload(formatError.message, code: formatError.code, param: formatError.param)
            )
        }
        if let compileError = error as? JSONSchemaCompileError {
            // A well-formed request whose schema uses a construct outside the
            // supported strict subset. The compiler message names the precise
            // offending keyword; the HTTP shape names the request field.
            return (
                .badRequest, "application/json",
                serializer.errorPayload(
                    "response_format.json_schema.schema: \(compileError.message)",
                    code: "response_format_unsupported", param: "response_format")
            )
        }
        if let fieldError = error as? RequestFieldError {
            return (
                .badRequest, "application/json",
                serializer.errorPayload(
                    fieldError.localizedDescription, code: fieldError.code, param: fieldError.param)
            )
        }
        if let admissionError = error as? AdmissionError {
            // Overload refusals: retryable, never the request's fault. The
            // 429 mirrors OpenAI's rate-limit semantics; the 503 marks the
            // bounded-wait expiry. Both name their exact condition so a
            // scheduler (Peix) can tell queue-full from queue-timeout.
            switch admissionError {
            case .queueFull:
                return (
                    .tooManyRequests, "application/json",
                    serializer.errorPayload(
                        admissionError.localizedDescription, type: "rate_limit_error",
                        code: admissionError.code)
                )
            case .queueWaitTimeout:
                return (
                    .serviceUnavailable, "application/json",
                    serializer.errorPayload(
                        admissionError.localizedDescription, type: "server_error",
                        code: admissionError.code)
                )
            }
        }
        if let engineError = error as? EngineError {
            let code: String
            switch engineError {
            case .overContextCap: code = "context_length_exceeded"
            case .memoryCapacity: code = "insufficient_memory"
            case .criticalMemoryPressure: code = "generation_interrupted"
            case .invalidOutputLimit: code = "invalid_max_tokens"
            default: code = "engine_error"
            }
            let status = errorStatus(engineError)
            return (
                status, "application/json",
                serializer.errorPayload(engineError.localizedDescription,
                    type: status == .serviceUnavailable ? "server_error" : "invalid_request_error", code: code)
            )
        }
        // Structured-generation construction failures (unreadable model
        // config, no identifiable EOS, mismatched vocabulary) are server-side:
        // the request itself is well-formed and cannot be fixed by the client.
        if let structuredError = error as? StructuredGenerationError {
            return (
                .internalServerError, "application/json",
                serializer.errorPayload(structuredError.message, code: "engine_error")
            )
        }
        if let tableError = error as? TokenizerFragmentTableError {
            return (
                .internalServerError, "application/json",
                serializer.errorPayload(tableError.message, code: "engine_error")
            )
        }
        return (
            .badRequest, "application/json",
            serializer.errorPayload(error.localizedDescription)
        )
    }

    /// Pre-generation validation for structured requests, replacing the
    /// temporary fail-closed gate now that the constrained-decoding
    /// processor is wired into the engine:
    /// - malformed/unsupported `response_format` payloads were already
    ///   rejected during request decoding (`ResponseFormat.decode`);
    /// - the strict subset is compiled here so compiler rejections are HTTP
    ///   400 BEFORE generation (and before a streaming response starts);
    /// - structured output combined with `tools` is rejected until the two
    ///   are separately proven compatible.
    /// `text` (and an absent field) keeps the ordinary path untouched.
    /// Pure and static so the contract is unit-testable without an Engine.
    @discardableResult
    public static func validateStructuredRequest(_ request: ChatRequest) throws -> CompiledResponseFormat? {
        guard request.responseFormat != .text else { return nil }
        if let tools = request.tools, !tools.isEmpty {
            throw ResponseFormatError.structuredToolsUnsupported
        }
        return try JSONSchemaCompiler.compile(request.responseFormat)
    }

    public static func errorStatus(_ error: EngineError) -> HTTPResponseStatus {
        switch error {
        case .overContextCap, .invalidOutputLimit: return .badRequest
        case .memoryCapacity, .criticalMemoryPressure: return .serviceUnavailable
        case .modelDirectoryMissing, .modelNotLoaded, .generationFailed: return .internalServerError
        case .emptyPrompt: return .badRequest
        }
    }

    /// Usage block shared by chat/completions, chat/completions streaming
    /// finish, and /v1/completions — carries engine-reported tok/s and the
    /// MLX allocator footprint so the benchmark never has to guess.
    public static func usage(run: GenerationRun) -> ChatCompletionResponse.Usage {
        ChatCompletionResponse.Usage(
            promptTokens: run.promptTokenCount,
            completionTokens: run.completionTokenCount,
            totalTokens: run.promptTokenCount + run.completionTokenCount,
            promptTokensDetails: .init(cachedTokens: run.cachedTokenCount),
            tokensPerSecond: run.decodeTokensPerSecond > 0 ? run.decodeTokensPerSecond : nil,
            promptTokensPerSecond: run.promptTokensPerSecond > 0 ? run.promptTokensPerSecond : nil,
            prefillMilliseconds: run.prefillMilliseconds > 0 ? run.prefillMilliseconds : nil,
            generateMilliseconds: run.generateMilliseconds > 0 ? run.generateMilliseconds : nil,
            memoryActiveBytes: run.memoryActiveBytes > 0 ? run.memoryActiveBytes : nil,
            memoryCacheBytes: run.memoryCacheBytes > 0 ? run.memoryCacheBytes : nil,
            memoryPeakBytes: run.memoryPeakBytes > 0 ? run.memoryPeakBytes : nil)
    }

    public static func textCompletionResponse(run: GenerationRun, model: String) -> TextCompletionResponse {
        TextCompletionResponse(
            id: "cmpl-\(UUID().uuidString.lowercased().prefix(24))",
            created: Int(Date().timeIntervalSince1970), model: model,
            choices: [.init(text: run.text, finishReason: run.finishReason)],
            usage: Self.usage(run: run))
    }

    public static func completionResponse(run: GenerationRun, model: String, emitReasoning: Bool) -> ChatCompletionResponse {
        let message = ChatCompletionResponse.ResponseMessage(
            content: run.text.isEmpty && !run.toolCalls.isEmpty ? nil : run.text,
            toolCalls: run.toolCalls.isEmpty ? nil : run.toolCalls.map { call in
                .init(id: call.id ?? "call_unknown", function: .init(name: call.name, arguments: call.argumentsJSON))
            },
            reasoningContent: emitReasoning && !run.reasoning.isEmpty ? run.reasoning : nil)
        let usage = Self.usage(run: run)
        let id = "chatcmpl-\(UUID().uuidString.lowercased().prefix(24))"
        return ChatCompletionResponse(
            id: id,
            created: Int(Date().timeIntervalSince1970),
            model: model,
            choices: [.init(message: message, finishReason: run.finishReason)],
            usage: usage)
    }

    /// The JSON payloads for a streaming run's terminal frames: a
    /// `finish_reason` chunk, then a usage chunk iff `includeUsage` (the
    /// OpenAI `stream_options.include_usage` contract), then `[DONE]`.
    /// Pure/static so unit tests can pin usage presence/absence and count
    /// parity without a live engine.
    public static func finishSSEData(
        id: String,
        run: GenerationRun,
        model: String,
        created: Int,
        includeUsage: Bool
    ) -> [String] {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let finishChunk = SSEChatChunk(
            id: id, created: created, model: model,
            choices: [.init(delta: .init(), finishReason: run.finishReason)],
            usage: nil)
        var frames: [String] = []
        if let json = try? encoder.encode(finishChunk), let string = String(data: json, encoding: .utf8) {
            frames.append(string)
        }
        if includeUsage {
            let usageChunk = SSEChatChunk(
                id: id, created: created, model: model,
                choices: [], usage: Self.usage(run: run))
            if let json = try? encoder.encode(usageChunk), let string = String(data: json, encoding: .utf8) {
                frames.append(string)
            }
        }
        frames.append("[DONE]")
        return frames
    }

    /// Serialize one tool-call StreamEvent into a single SSE `data: {...}\n\n`
    /// frame, exactly as the streaming handler ships over the wire. Static and
    /// pure so it can be unit-tested without loading a model: the streaming
    /// `.toolCall` case in `sseFrame` delegates here with the call's index.
    public static func toolCallSSEData(
        call: GenerationRun.ToolCallEmitting,
        index: Int,
        id: String,
        model: String,
        created: Int
    ) -> String {
        let chunk = SSEChatChunk(
            id: id, created: created, model: model,
            choices: [.init(delta: .init(toolCalls: [
                .init(
                    index: index,
                    id: call.id,
                    type: "function",
                    function: .init(name: call.name, arguments: call.argumentsJSON))
            ]))],
            usage: nil)
        return "data: \(ResponseSerializer().json(chunk))\n\n"
    }

    public static func toolCallDeltaSSEData(
        delta: SSEChatChunk.DeltaToolCall, id: String, model: String, created: Int
    ) -> String {
        let chunk = SSEChatChunk(
            id: id, created: created, model: model,
            choices: [.init(delta: .init(toolCalls: [delta]))], usage: nil)
        return "data: \(ResponseSerializer().json(chunk))\n\n"
    }

    /// Serialize one content-delta StreamEvent into a single SSE `data:
    /// {...}\n\n` frame, exactly as the streaming handler ships it. Static and
    /// pure so streaming structured-output tests can assemble a stream (and
    /// split JSON chunks) without an Engine; `sseFrame`'s `.chunk` case
    /// delegates here.
    public static func chunkSSEData(
        text: String,
        id: String,
        model: String,
        created: Int
    ) -> String {
        let chunk = SSEChatChunk(
            id: id, created: created, model: model,
            choices: [.init(delta: .init(role: nil, content: text))],
            usage: nil)
        return "data: \(ResponseSerializer().json(chunk))\n\n"
    }

    /// One SSE error frame, exactly as `ResponseWriter.streamSSE` ships it
    /// when the engine throws after headers are sent (the HTTP status stays
    /// 200; the error travels in-band with `code: "stream_error"`). Static and
    /// pure so the structured-generation failure mapping is unit-testable
    /// without a channel, matching `toolCallSSEData`/`chunkSSEData`.
    public static func streamErrorSSEData(_ error: Error) -> String {
        let code: String
        if let failure = error as? EngineError, case .criticalMemoryPressure = failure {
            code = "generation_interrupted"
        } else {
            code = "stream_error"
        }
        let type = code == "generation_interrupted" ? "server_error" : "invalid_request_error"
        return "data: \(ResponseSerializer().errorPayload(error.localizedDescription, type: type, code: code))\n\n"
    }

    /// SSE frame for one stream event. Returns "" for events that should not
    /// produce visible frames.
    public func sseFrame(
        id: String,
        event: StreamEvent,
        model: String,
        emitReasoning: Bool,
        includeUsage: Bool
    ) -> String {
        switch event {
        case .chunk(let text):
            return Self.chunkSSEData(
                text: text, id: id, model: model,
                created: Int(Date().timeIntervalSince1970))
        case .reasoning(let reason):
            guard emitReasoning else { return "" }
            let chunk = SSEChatChunk(
                id: id, created: Int(Date().timeIntervalSince1970), model: model,
                choices: [.init(delta: .init(reasoningContent: reason))],
                usage: nil)
            return "data: \(serializer.json(chunk))\n\n"
        case .toolCall(let index, let call):
            return Self.toolCallSSEData(
                call: call, index: index, id: id, model: model,
                created: Int(Date().timeIntervalSince1970))
        case .toolCallDelta(let delta):
            return Self.toolCallDeltaSSEData(
                delta: delta, id: id, model: model,
                created: Int(Date().timeIntervalSince1970))
        case .prefill:
            return ""
        case .finish(let run):
            let frames = Self.finishSSEData(
                id: id, run: run, model: model,
                created: Int(Date().timeIntervalSince1970),
                includeUsage: includeUsage)
            return frames.map { "data: \($0)\n\n" }.joined()
        }
    }

    public func sseHeaders() -> HTTPHeaders {
        var headers = HTTPHeaders()
        headers.add(name: "content-type", value: "text/event-stream")
        headers.add(name: "cache-control", value: "no-cache")
        headers.add(name: "connection", value: "close")
        headers.add(name: "x-accel-buffering", value: "no")
        return headers
    }
}
