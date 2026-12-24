import Foundation

// MARK: - Flexible JSON value (tool_choice, tool arguments)

public enum MeiJSONValue: Sendable, Equatable {
    case string(String)
    case number(Double)
    case bool(Bool)
    case object([String: MeiJSONValue])
    case array([MeiJSONValue])
    case null

    public var anyValue: Any {
        switch self {
        case .string(let text): return text
        case .number(let number): return number
        case .bool(let flag): return flag
        case .object(let object): return object.mapValues { $0.anyValue }
        case .array(let array): return array.map { $0.anyValue }
        case .null: return NSNull()
        }
    }

    /// Compact JSON string of this value (used for tool arguments output).
    /// `.sortedKeys` keeps tool-call arguments byte-deterministic across runs
    /// (same request → identical arguments JSON, regardless of dictionary
    /// hashing).
    public func jsonString() throws -> String {
        let data = try JSONSerialization.data(withJSONObject: anyValue, options: [.sortedKeys])
        guard let string = String(data: data, encoding: .utf8) else {
            throw MeiJSONValueError.notSerializable
        }
        return string
    }

    public enum MeiJSONValueError: Error {
        case notSerializable
    }

    /// Decode a JSON object string into this enum (tool arguments, etc.).
    public static func parseObject(from string: String) -> MeiJSONValue? {
        guard let data = string.data(using: .utf8),
            let raw = try? JSONSerialization.jsonObject(with: data),
            let dict = raw as? [String: Any]
        else { return nil }
        return MeiJSONValue.from(dict)
    }

    public static func from(_ value: Any) -> MeiJSONValue {
        switch value {
        case let string as String: return .string(string)
        case let number as NSNumber:
            if CFGetTypeID(number) == CFBooleanGetTypeID() {
                return .bool(number.boolValue)
            }
            return .number(number.doubleValue)
        case let bool as Bool: return .bool(bool)
        case let dict as [String: Any]: return .object(dict.mapValues { from($0) })
        case let array as [Any]: return .array(array.map { from($0) })
        case is NSNull: return .null
        default: return .null
        }
    }

    /// Convert a nested MeiJSONValue tree into `[String: any Sendable]` for
    /// chat-template consumption (applyChatTemplate wants Sendable dicts).
    public static func templateSendable(_ value: MeiJSONValue) -> any Sendable {
        switch value {
        case .string(let text): return text
        case .number(let number): return number
        case .bool(let flag): return flag
        case .null: return NSNull()
        case .object(let object):
            return object.mapValues { templateSendable($0) as any Sendable }
        case .array(let array):
            return array.map { templateSendable($0) as any Sendable }
        }
    }
}

extension MeiJSONValue: Decodable {
    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let bool = try? container.decode(Bool.self) {
            self = .bool(bool)
        } else if let number = try? container.decode(Double.self) {
            self = .number(number)
        } else if let string = try? container.decode(String.self) {
            self = .string(string)
        } else if let array = try? container.decode([MeiJSONValue].self) {
            self = .array(array)
        } else if let object = try? container.decode([String: MeiJSONValue].self) {
            self = .object(object)
        } else {
            throw DecodingError.dataCorruptedError(
                in: container, debugDescription: "invalid JSON value")
        }
    }
}

// MARK: - Request DTOs

public struct ChatRequest: Sendable {
    public var containsUnsupportedContent: Bool = false
    public var model: String
    public var messages: [APIMessage]
    public var temperature: Double?
    public var topP: Double?
    public var topK: Int?
    public var minP: Double?
    public var maxTokens: Int?
    public var stream: Bool
    public var stop: [String]?
    public var tools: [MeiJSONValue]?
    public var toolChoice: MeiJSONValue?
    public var repetitionPenalty: Double?
    public var presencePenalty: Double?
    public var frequencyPenalty: Double?
    public var seed: UInt64?
    public var includeUsage: Bool
    public var reasoningEffort: String?
    /// Decoded `response_format` (`.text` when the field is absent or null).
    /// Structured formats are contract-decoded here; whether they can be
    /// honored is decided by the model-free compiler before generation and by
    /// token-level constrained decoding in the engine
    /// (`StructuredGeneration`, `JSONGrammarLogitProcessor`).
    public var responseFormat: ResponseFormat { didSet { compiledFormat = nil } }
    var compiledFormat: CompiledResponseFormat?
    /// Mei-local scheduling extension (absent in the OpenAI reference):
    /// generic queue class for this request, decoded from the `mei_priority`
    /// request field (namespaced so the standard `priority` field used by
    /// other OpenAI-compatible servers is ignored). Absent → `.interactive`.
    public var priority: RequestPriority
}

public struct APIMessage: Sendable {
    public var role: String
    public var content: String?
    public var toolCallID: String?
    /// Parsed tool_calls entries: id, name, arguments (JSON object string).
    public var toolCalls: [APIToolCall]?
    public var reasoningContent: String?
    var contentParts: [APIContentPart] = []

    public struct APIToolCall: Sendable {
        public var id: String?
        public var name: String
        public var argumentsJSON: String
    }
}

public struct CompletionRequest: Sendable {
    public var model: String
    public var prompt: String
    public var temperature: Double?
    public var topP: Double?
    public var topK: Int?
    public var minP: Double?
    public var maxTokens: Int?
    public var stream: Bool
    public var stop: [String]?
    public var repetitionPenalty: Double?
    public var presencePenalty: Double?
    public var frequencyPenalty: Double?
    public var seed: UInt64?
    public var includeUsage: Bool
    /// Mei-local scheduling extension; see `ChatRequest.priority`.
    public var priority: RequestPriority
}

// MARK: - Decoding

enum APIContentPart: Sendable, Equatable, Decodable {
    case text(String)
    case imageURL(String)
    case unsupported

    init(from decoder: Decoder) throws {
        guard let part = try? decoder.container(keyedBy: CodingKeys.self) else {
            self = .unsupported
            return
        }
        let type = try? part.decode(String.self, forKey: .type)
        if (!part.contains(.type) || type == "text"),
           let text = try? part.decode(String.self, forKey: .text) {
            self = .text(text)
        } else if type == "image_url",
                  let image = try? part.nestedContainer(keyedBy: CodingKeys.self, forKey: .imageURL),
                  let url = try? image.decode(String.self, forKey: .url) {
            self = .imageURL(url)
        } else {
            self = .unsupported
        }
    }

    private enum CodingKeys: String, CodingKey {
        case text, type, url
        case imageURL = "image_url"
    }
}

private struct FlexibleString: Decodable {
    let value: String?
    let parts: [APIContentPart]
    var unsupported: Bool {
        parts.contains { if case .text = $0 { return false }; return true }
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let string = try? container.decode(String.self) {
            value = string
            parts = []
        } else if let array = try? container.decode([APIContentPart].self) {
            value = array.compactMap {
                if case .text(let text) = $0 { return text }
                return nil
            }.joined(separator: "\n")
            parts = array
        } else {
            value = nil
            parts = container.decodeNil() ? [] : [.unsupported]
        }
    }
}

private struct FlexibleInt: Decodable {
    let value: Int?
    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let int = try? container.decode(Int.self) {
            value = int
        } else if let double = try? container.decode(Double.self) {
            value = Int(double)
        } else {
            value = nil
        }
    }
}

private struct FlexibleStop: Decodable {
    let strings: [String]?
    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let single = try? container.decode(String.self) {
            strings = [single]
        } else if let array = try? container.decode([String].self) {
            strings = array
        } else {
            strings = nil
        }
    }
}

private extension KeyedDecodingContainer {
    func optional<T: Decodable>(_ key: KeyedDecodingContainer.Key) -> T? {
        (try? decodeIfPresent(T.self, forKey: key)) ?? nil
    }
}

// MARK: - Mei-local extension fields

/// Validation failures for Mei-local request extension fields, mapped to
/// HTTP 400 with the offending field named (`Router.errorPlain`).
public enum RequestFieldError: LocalizedError, Sendable, Equatable {
    /// `mei_priority` was present but not one of the supported classes.
    case invalidPriority(String)
    case invalidMessageContent(String)
    case invalidReasoningEffort

    public var errorDescription: String? {
        switch self {
        case .invalidMessageContent(let message): message
        case .invalidReasoningEffort: "Glimmer expects low, medium, high or xhigh reasoning effort"
        case .invalidPriority(let raw):
            "invalid value for 'mei_priority': \(raw); expected \"interactive\" or \"background\""
        }
    }

    /// OpenAI-style `param` naming the offending request field.
    public var param: String {
        switch self {
        case .invalidPriority: "mei_priority"
        case .invalidMessageContent: "messages"
        case .invalidReasoningEffort: "reasoning_effort"
        }
    }

    /// Stable machine-readable code for the error envelope.
    public var code: String {
        switch self {
        case .invalidPriority: "invalid_priority"
        case .invalidMessageContent: "invalid_message_content"
        case .invalidReasoningEffort: "invalid_reasoning_effort"
        }
    }
}

extension RequestPriority {
    /// Decode the Mei-local `mei_priority` extension field from a request
    /// body's raw JSON object. Absent or null → `.interactive`, which is
    /// exactly the pre-extension behavior for every existing client. A
    /// present value must be a known class: silently mis-scheduling a
    /// request is worse than a 400 that names the field.
    ///
    /// The field is namespaced deliberately: an unqualified top-level
    /// `priority` already means something else in other OpenAI-compatible
    /// servers (vLLM reads it as an integer scheduling priority), so Mei
    /// never reads it — a standard `priority` is ignored like any other
    /// unknown field, and only `mei_priority` selects the class.
    static func decode(from root: [String: Any]) throws -> RequestPriority {
        guard let raw = root["mei_priority"], !(raw is NSNull) else { return .interactive }
        guard let string = raw as? String, let priority = RequestPriority(rawValue: string) else {
            throw RequestFieldError.invalidPriority(describe(raw))
        }
        return priority
    }

    private static func describe(_ raw: Any) -> String {
        if let string = raw as? String { return "\"\(string)\"" }
        return String(describing: raw)
    }
}

extension ChatRequest {
    public init(json: Data) throws {
        let decoder = JSONDecoder()
        struct Raw: Decodable {
            let model: String
            let messages: [RawMessage]
            let temperature: Double?
            let topP: Double?
            let topK: FlexibleInt?
            let minP: Double?
            let maxTokens: FlexibleInt?
            let stream: Bool?
            let stop: FlexibleStop?
            let tools: [MeiJSONValue]?
            let toolChoice: MeiJSONValue?
            let repetitionPenalty: Double?
            let presencePenalty: Double?
            let frequencyPenalty: Double?
            let seed: UInt64?
            let reasoningEffort: String?
            let responseFormat: MeiJSONValue?

            enum CodingKeys: String, CodingKey {
                case model, messages, temperature, stop, tools, seed, stream
                case topP = "top_p"
                case topK = "top_k"
                case minP = "min_p"
                case maxTokens = "max_tokens"
                case toolChoice = "tool_choice"
                case repetitionPenalty = "repetition_penalty"
                case presencePenalty = "presence_penalty"
                case frequencyPenalty = "frequency_penalty"
                case reasoningEffort = "reasoning_effort"
                case responseFormat = "response_format"
            }
        }
        struct RawMessage: Decodable {
            let role: String
            let content: FlexibleString?
            let toolCallID: String?
            let toolCalls: [RawToolCall]?
            let reasoningContent: String?

            enum CodingKeys: String, CodingKey {
                case role, content
                case toolCallID = "tool_call_id"
                case toolCalls = "tool_calls"
                case reasoningContent = "reasoning_content"
            }
        }
        struct RawToolCall: Decodable {
            let id: String?
            let function: RawFunction?

            struct RawFunction: Decodable {
                let name: String?
                let arguments: String?
            }
        }

        let raw = try decoder.decode(Raw.self, from: json)
        self.containsUnsupportedContent = raw.messages.contains { $0.content?.unsupported == true }
        self.model = raw.model
        self.messages = raw.messages.map { message in
            let toolCalls = message.toolCalls?.compactMap { call -> APIMessage.APIToolCall? in
                guard let name = call.function?.name else { return nil }
                return APIMessage.APIToolCall(
                    id: call.id,
                    name: name,
                    argumentsJSON: call.function?.arguments ?? "{}"
                )
            }
            return APIMessage(
                role: message.role,
                content: message.content?.value,
                toolCallID: message.toolCallID,
                toolCalls: (toolCalls?.isEmpty == false) ? toolCalls : nil,
                reasoningContent: message.reasoningContent, contentParts: message.content?.parts ?? []
            )
        }
        self.temperature = raw.temperature
        self.topP = raw.topP
        self.topK = raw.topK?.value
        self.minP = raw.minP
        self.maxTokens = raw.maxTokens?.value
        self.stream = raw.stream ?? false
        self.stop = raw.stop?.strings
        self.tools = raw.tools
        self.toolChoice = raw.toolChoice
        self.repetitionPenalty = raw.repetitionPenalty
        self.presencePenalty = raw.presencePenalty
        self.frequencyPenalty = raw.frequencyPenalty
        self.seed = raw.seed
        self.reasoningEffort = raw.reasoningEffort
        if let rawFormat = raw.responseFormat {
            self.responseFormat = try ResponseFormat.decode(from: rawFormat)
        } else {
            self.responseFormat = .text
        }
        // stream_options.include_usage lives at the top level of the payload,
        // not inside messages; pull it via a raw JSON probe. The Mei-local
        // `mei_priority` extension is read from the same probe.
        let root = try JSONSerialization.jsonObject(with: json) as? [String: Any]
        let options = root?["stream_options"] as? [String: Any]
        self.includeUsage = (options?["include_usage"] as? Bool) ?? false
        self.priority = try RequestPriority.decode(from: root ?? [:])
    }
}

extension CompletionRequest {
    public init(json: Data) throws {
        let decoder = JSONDecoder()
        struct Raw: Decodable {
            let model: String
            let prompt: String
            let temperature: Double?
            let topP: Double?
            let topK: FlexibleInt?
            let minP: Double?
            let maxTokens: FlexibleInt?
            let stream: Bool?
            let stop: FlexibleStop?
            let repetitionPenalty: Double?
            let presencePenalty: Double?
            let frequencyPenalty: Double?
            let seed: UInt64?

            enum CodingKeys: String, CodingKey {
                case model, prompt, temperature, stream, stop, seed
                case topP = "top_p"
                case topK = "top_k"
                case minP = "min_p"
                case maxTokens = "max_tokens"
                case repetitionPenalty = "repetition_penalty"
                case presencePenalty = "presence_penalty"
                case frequencyPenalty = "frequency_penalty"
            }
        }
        let raw = try decoder.decode(Raw.self, from: json)
        self.model = raw.model
        self.prompt = raw.prompt
        self.temperature = raw.temperature
        self.topP = raw.topP
        self.topK = raw.topK?.value
        self.minP = raw.minP
        self.maxTokens = raw.maxTokens?.value
        self.stream = raw.stream ?? false
        self.stop = raw.stop?.strings
        self.repetitionPenalty = raw.repetitionPenalty
        self.presencePenalty = raw.presencePenalty
        self.frequencyPenalty = raw.frequencyPenalty
        self.seed = raw.seed
        let root = try JSONSerialization.jsonObject(with: json) as? [String: Any]
        let options = root?["stream_options"] as? [String: Any]
        self.includeUsage = (options?["include_usage"] as? Bool) ?? false
        self.priority = try RequestPriority.decode(from: root ?? [:])
    }
}

// MARK: - Response DTOs

/// Buffered legacy text completion. Raw prompts return raw text rather than
/// the chat endpoint's assistant-message envelope.
public struct TextCompletionResponse: Encodable, Sendable {
    public var id: String
    public var object = "text_completion"
    public var created: Int
    public var model: String
    public var choices: [Choice]
    public var usage: ChatCompletionResponse.Usage

    public struct Choice: Encodable, Sendable {
        public var index = 0
        public var text: String
        public var finishReason: String?
        public var logprobs: Int? = nil

        public enum CodingKeys: String, CodingKey {
            case index, text, logprobs
            case finishReason = "finish_reason"
        }
    }
}

public struct ChatCompletionResponse: Encodable, Sendable {
    public var id: String
    public var object = "chat.completion"
    public var created: Int
    public var model: String
    public var choices: [Choice]
    public var usage: Usage?

    public struct Choice: Encodable, Sendable {
        public var index = 0
        public var message: ResponseMessage
        public var finishReason: String?
        public var logprobs: Int? = nil

        public enum CodingKeys: String, CodingKey {
            case index, message, logprobs
            case finishReason = "finish_reason"
        }
    }

    public struct ResponseMessage: Encodable, Sendable {
        public var role = "assistant"
        public var content: String?
        public var toolCalls: [ResponseToolCall]?
        public var reasoningContent: String?

        public enum CodingKeys: String, CodingKey {
            case role, content
            case toolCalls = "tool_calls"
            case reasoningContent = "reasoning_content"
        }
    }

    public struct ResponseToolCall: Encodable, Sendable {
        public var id: String
        public var type = "function"
        public var function: ResponseFunction

        public struct ResponseFunction: Encodable, Sendable {
            public var name: String
            public var arguments: String
        }
    }

    public struct Usage: Encodable, Sendable {
        public var promptTokens: Int
        public var completionTokens: Int
        public var totalTokens: Int
        public var promptTokensDetails: PromptTokensDetails?
        // Mei engine extensions (optional; absent for streaming chunks when
        // not finalized). These are how the benchmark harness reads the
        // engine's own decode/prompt tok/s and allocator footprint — no
        // proxy-side timing guesses.
        public var tokensPerSecond: Double?
        public var promptTokensPerSecond: Double?
        public var prefillMilliseconds: Double?
        public var generateMilliseconds: Double?
        public var memoryActiveBytes: Int?
        public var memoryCacheBytes: Int?
        public var memoryPeakBytes: Int?

        public struct PromptTokensDetails: Encodable, Sendable {
            public var cachedTokens: Int

            public enum CodingKeys: String, CodingKey {
                case cachedTokens = "cached_tokens"
            }
        }

        public enum CodingKeys: String, CodingKey {
            case promptTokens = "prompt_tokens"
            case completionTokens = "completion_tokens"
            case totalTokens = "total_tokens"
            case promptTokensDetails = "prompt_tokens_details"
            case tokensPerSecond = "tokens_per_second"
            case promptTokensPerSecond = "prompt_tokens_per_second"
            case prefillMilliseconds = "prefill_ms"
            case generateMilliseconds = "generate_ms"
            case memoryActiveBytes = "mei_memory_active_bytes"
            case memoryCacheBytes = "mei_memory_cache_bytes"
            case memoryPeakBytes = "mei_memory_peak_bytes"
        }
    }

    public enum CodingKeys: String, CodingKey {
        case id, object, created, model, choices, usage
    }
}

public struct SSEChatChunk: Encodable, Sendable {
    public var id: String
    public var object = "chat.completion.chunk"
    public var created: Int
    public var model: String
    public var choices: [Choice]
    public var usage: ChatCompletionResponse.Usage?

    public struct Choice: Encodable, Sendable {
        public var index = 0
        public var delta: Delta
        public var finishReason: String?

        public enum CodingKeys: String, CodingKey {
            case index, delta
            case finishReason = "finish_reason"
        }
    }

    public struct Delta: Encodable, Sendable {
        public var role: String?
        public var content: String?
        public var reasoningContent: String?
        public var toolCalls: [DeltaToolCall]?

        public enum CodingKeys: String, CodingKey {
            case role, content
            case reasoningContent = "reasoning_content"
            case toolCalls = "tool_calls"
        }
    }

    public struct DeltaToolCall: Encodable, Sendable {
        public var index: Int
        public var id: String?
        public var type: String?
        public var function: Function?

        public struct Function: Encodable, Sendable {
            public var name: String?
            public var arguments: String?
        }
    }

    public enum CodingKeys: String, CodingKey {
        case id, object, created, model, choices, usage
    }
}

public struct ModelsResponse: Encodable, Sendable {
    public var object = "list"
    public var data: [ModelEntry]

    public struct ModelEntry: Encodable, Sendable {
        public var id: String
        public var object = "model"
        public var created: Int
        public var ownedBy = "mei"

        public enum CodingKeys: String, CodingKey {
            case id, object, created
            case ownedBy = "owned_by"
        }
    }
}

public struct APIErrorEnvelope: Encodable, Sendable {
    public var error: APIErrorDetail

    public struct APIErrorDetail: Encodable, Sendable {
        public var message: String
        public var type: String
        public var code: String?
        /// OpenAI-style `param` naming the offending request field; omitted
        /// unless an error actually names one (keeps older errors
        /// byte-compatible).
        public var param: String?
    }
}

/// The assembled result of one generation run, shared by the streaming and
/// non-streaming paths so both report identical content/usage.
public struct GenerationRun: Sendable {
    public var text = ""
    public var reasoning = ""
    public var toolCalls: [ToolCallEmitting] = []
    public var finishReason: String = "stop"
    public var promptTokenCount = 0
    public var completionTokenCount = 0
    public var cachedTokenCount = 0
    public var decodeTokensPerSecond: Double = 0
    public var promptTokensPerSecond: Double = 0
    public var prefillMilliseconds: Double = 0
    public var generateMilliseconds: Double = 0
    public var wallMilliseconds: Double = 0
    /// Post-token tail: from vmlx's `.info` (generation complete) to the
    /// producer's stream end, covering the post-answer GPU drain, cache store
    /// and advisor drain. Streaming responses are completed at `.info`, so this
    /// is no longer on the client's critical path; it stays logged so the
    /// remaining tail is measurable. 0 = not measured on this path.
    public var finalizeMilliseconds: Double = 0
    public var cacheHit = false
    /// MLX allocator snapshot captured when the run finished: active (live
    /// arrays), cache (recyclable buffer pool), and program peak so far.
    /// All bytes; 0 until the first run (the engine patches these before the
    /// run leaves the actor).
    public var memoryActiveBytes = 0
    public var memoryCacheBytes = 0
    public var memoryPeakBytes = 0
    /// Scheduling class this run was admitted under (Mei-local extension;
    /// see `RequestPriority`).
    public var priority: String = RequestPriority.interactive.rawValue
    /// Time this request spent waiting for the single execution slot before
    /// its generation started (0 when the slot was idle on arrival).
    public var queueWaitMilliseconds: Double = 0

    public struct ToolCallEmitting: Sendable {
        public var id: String?
        public var name: String
        public var argumentsJSON: String
    }
}

/// Runtime memory + device report for /v1/mei/status. Replacement for the
/// nonexistent `get_physical_memory` Cmlx API: MLX's allocator exposes
/// active/cache/peak via `Memory.snapshot()` and the Metal device carries
/// the working-set budget.
public struct MeiMemoryReport: Sendable, Codable {
    public var activeBytes: Int
    public var cacheBytes: Int
    public var peakBytes: Int
    public var memoryLimitBytes: Int
    public var cacheLimitBytes: Int
    public var recommendedWorkingSetBytes: Int?

    /// Snapshot of GPU/device facts (architecture, physical memory).
    public struct Device: Sendable, Codable {
        public var architecture: String
        public var memoryBytes: Int
    }

    public var device: Device?
}

/// Shape of GET /v1/mei/status — convenience status surface for the
/// benchmark harness (probe records it; OpenAI-compat surface stays clean).
public struct MeiStatusResponse: Sendable, Codable {
    public var runtimePolicies: MeiRuntimePolicies? = nil
    public var status: String
    public var model: String
    public var contextCap: Int
    public var contextMode: String? = nil
    public var availableContextTokens: Int? = nil
    public var activeKVSpill: MeiActiveKVSpillStatus? = nil
    public var prefillStepSize: Int
    public var greedyCompletionPrefillStepSize: Int? = nil
    public var maxTokens: Int
    public var kvBits: Int?
    public var cacheReuse: Bool
    public var uptimeSeconds: Int
    public var memory: MeiMemoryReport

    /// Live prefix-cache counters when the coordinator is enabled (nil when
    /// --cache-reuse false or before the first request).
    public var cache: MeiCacheStatus?

    /// Admission/scheduling state: queue depth, priority mix, and the
    /// overload/cancellation counters of the bounded single-flight
    /// scheduler (see `docs/INFERENCE-SCHEDULING.md`).
    public var scheduler: MeiSchedulerStatus?
}

public struct MeiActiveKVSpillStatus: Sendable, Codable {
    public enum DecodeMode: String, Sendable, Codable {
        case fullHistory
        case selectedColdPages
    }

    public var residentContextCap: Int
    public var reservedDiskBytes: Int
    public var lastBytesRead: UInt64?
    public var lastBytesWritten: UInt64?
    public var lastPrefillBytesRead: UInt64?
    public var directory: String? = nil
    public var decodeMode: DecodeMode? = nil
    public var coldPageBudget: Int? = nil
}

/// Admission/scheduling counters surfaced by /v1/mei/status (translated from
/// `RequestScheduler.Snapshot` so the JSON shape stays stable).
public struct MeiSchedulerStatus: Sendable, Codable {
    /// True while at least one generation holds an execution slot.
    public var running: Bool
    /// Generations currently active (0, 1, or 2 in opt-in overlap mode).
    public var activeGenerations: Int
    /// Configured maximum concurrent generations (1 = strict single-flight).
    public var maxActiveGenerations: Int
    /// Highest simultaneous active count observed since startup.
    public var peakActiveGenerations: Int
    /// Requests currently waiting for a slot.
    public var queueDepth: Int
    public var queuedInteractive: Int
    public var queuedBackground: Int
    /// Bounded admission limits this process started with.
    public var maxQueueDepth: Int
    /// Queue wait budget in milliseconds (0 = unlimited).
    public var queueWaitTimeoutMs: Int
    public var admitted: Int
    public var completed: Int
    public var failed: Int
    public var cancelledQueued: Int
    public var cancelledActive: Int
    public var rejectedQueueFull: Int
    public var rejectedTimeout: Int
    /// Every release of the execution slot — the slot-release signal.
    public var slotReleases: Int
    public var lastQueueWaitMs: Double
    public var maxQueueWaitMs: Double
    /// Time from first observed cancellation of an active request to the
    /// slot release; nil until the first active cancellation.
    public var lastCancelToReleaseMs: Double?
    public var maxCancelToReleaseMs: Double?
}

/// Prefix-cache counters surfaced by /v1/mei/status (translated from the
/// coordinator's stats snapshot so the JSON shape stays stable across
/// vmlx-swift versions).
public struct MeiCacheStatus: Sendable, Codable {
    public var pagedEnabled: Bool
    public var pagedHits: Int
    public var pagedMisses: Int
    public var pagedEvictions: Int
    /// Conservative retained compact KV + companion storage charge.
    public var pagedResidentBytes: Int? = nil
    public var pagedCompanionBytes: Int? = nil
    /// Shared tier ceiling; not an additional paged allocation.
    public var pagedMaxResidentBytes: Int? = nil
    /// Shared retained charge across paged KV/rotating, separate SSM state,
    /// and optional exact-prompt snapshots.
    /// Includes reservations for optional copies currently being materialized.
    public var retainedBytes: Int? = nil
    public var maxRetainedBytes: Int? = nil
    /// Component of retainedBytes under maxRetainedBytes, not a separate pool.
    public var promptSnapshotBytes: Int? = nil
    public var alignedPrefixHits: Int? = nil
    public var alignedPrefixMisses: Int? = nil
    public var ssmHits: Int
    public var ssmMisses: Int
    public var ssmResidentBytes: Int? = nil
    /// Shared tier ceiling; not an additional SSM allocation.
    public var ssmMaxResidentBytes: Int? = nil
    public var isHybrid: Bool
}
