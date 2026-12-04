import XCTest
import Foundation

/// Black-box acceptance oracle for the Mei server (Phase 1, ported from
/// local-model-bench's runner/probe_omlx.py semantics).
///
/// These tests were written and run RED before the server existed. They hit a
/// live server at MEI_ACCEPTANCE_BASE_URL (default http://127.0.0.1:8024/v1).
/// Without a server, every probe fails with a connection error — that IS the
/// red state; the suite goes green only once the server behaves correctly.
final class MeiAcceptanceTests: XCTestCase {
    var baseURL: String {
        ProcessInfo.processInfo.environment["MEI_ACCEPTANCE_BASE_URL"] ?? "http://127.0.0.1:8024/v1"
    }

    var modelID: String {
        ProcessInfo.processInfo.environment["MEI_SERVED_MODEL_ID"] ?? "ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit"
    }

    var timeout: TimeInterval {
        TimeInterval(ProcessInfo.processInfo.environment["MEI_ACCEPTANCE_TIMEOUT"] ?? "1800") ?? 1800
    }

    private struct StatusBudget: Decodable {
        let maxTokens: Int
    }

    func normalOutputBudget() throws -> Int {
        let budget: Int
        if let raw = ProcessInfo.processInfo.environment["MEI_ACCEPTANCE_MAX_TOKENS"] {
            budget = try XCTUnwrap(Int(raw), "invalid configured native output budget")
        } else {
            let (data, response) = try get("/mei/status", timeout: 30)
            XCTAssertEqual(response.statusCode, 200)
            budget = try decode(StatusBudget.self, from: data).maxTokens
        }
        guard budget > 0 else {
            throw NSError(domain: "MeiAcceptanceBudget", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "native output budget must be positive"])
        }
        return budget
    }

    // MARK: - Helpers

    /// Concatenate the base URL and a route, tolerating a leading slash on
    /// the route (a naive "\(baseURL)/\(route)" would double the slash and
    /// 404 against the router's exact-match URI table).
    func resolve(_ route: String) -> URL {
        let trimmed = route.hasPrefix("/") ? String(route.dropFirst()) : route
        return URL(string: "\(baseURL)/\(trimmed)")!
    }

    func post(_ route: String, json: [String: Any], timeout: TimeInterval? = nil) throws -> (Data, HTTPURLResponse) {
        var request = URLRequest(url: resolve(route))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: json)
        return try send(request, timeout: timeout)
    }

    func get(_ route: String, timeout: TimeInterval? = nil) throws -> (Data, HTTPURLResponse) {
        var request = URLRequest(url: resolve(route))
        request.httpMethod = "GET"
        return try send(request, timeout: timeout)
    }

    func send(_ request: URLRequest, timeout: TimeInterval?) throws -> (Data, HTTPURLResponse) {
        let (data, response) = try URLSession.shared.synchronousData(for: request, timeout: timeout ?? self.timeout)
        guard let http = response as? HTTPURLResponse else {
            throw XCTSkip("non-HTTP response")
        }
        if let path = ProcessInfo.processInfo.environment["MEI_ACCEPTANCE_JOURNAL"] {
            let entry: [String: Any] = [
                "method": request.httpMethod ?? "GET",
                "url": request.url?.absoluteString ?? "",
                "request_body": String(data: request.httpBody ?? Data(), encoding: .utf8) ?? "",
                "http_status": http.statusCode,
                "response_body": String(data: data, encoding: .utf8) ?? "",
            ]
            var line = try JSONSerialization.data(withJSONObject: entry, options: [.sortedKeys])
            line.append(0x0a)
            if !FileManager.default.fileExists(atPath: path) {
                guard FileManager.default.createFile(atPath: path, contents: nil) else {
                    throw CocoaError(.fileWriteUnknown)
                }
            }
            let handle = try FileHandle(forWritingTo: URL(fileURLWithPath: path))
            defer { try? handle.close() }
            try handle.seekToEnd()
            try handle.write(contentsOf: line)
        }
        return (data, http)
    }

    func decode<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        try JSONDecoder().decode(T.self, from: data)
    }

    func dict(_ data: Data) throws -> [String: Any] {
        (try JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
    }

    // MARK: - Probes

    func testModelsIdentity() throws {
        let (data, response) = try get("/models", timeout: 30)
        XCTAssertEqual(response.statusCode, 200, String(data: data, encoding: .utf8) ?? "")
        let body = try dict(data)
        let ids = (body["data"] as? [[String: Any]])?.compactMap { $0["id"] as? String } ?? []
        XCTAssertTrue(ids.contains(modelID), "exact model ID \(modelID) absent from \(ids)")
    }

    func testPlainCompletionNonStreaming() throws {
        let (data, response) = try post("/chat/completions", json: [
            "model": modelID,
            "messages": [["role": "user", "content": "Reply with exactly: ready"]],
            "temperature": 0,
            "max_tokens": try normalOutputBudget(),
            "stream": false,
        ])
        XCTAssertEqual(response.statusCode, 200, String(data: data, encoding: .utf8) ?? "")
        let body = try dict(data)
        let content = (((body["choices"] as? [[String: Any]])?.first?["message"] as? [String: Any])?["content"] as? String) ?? ""
        XCTAssertFalse(content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, "plain completion returned empty content")
    }

    func testRequestStopStringReachesBufferedAndStreamingChat() throws {
        var payload: [String: Any] = [
            "model": modelID,
            "messages": [["role": "user", "content": "Reply with exactly: ready"]],
            "temperature": 0,
            "seed": 17,
            "max_tokens": try normalOutputBudget(),
        ]
        func choice(_ body: [String: Any]) throws -> [String: Any] {
            try XCTUnwrap((body["choices"] as? [[String: Any]])?.first)
        }
        func content(_ choice: [String: Any]) -> String {
            (choice["message"] as? [String: Any])?["content"] as? String ?? ""
        }

        let (control, response) = try post("/chat/completions", json: payload)
        XCTAssertEqual(response.statusCode, 200)
        let text = content(try choice(dict(control)))
        payload["stream"] = true
        let (streamedControl, streamedResponse) = try post("/chat/completions", json: payload)
        XCTAssertEqual(streamedResponse.statusCode, 200)
        XCTAssertEqual(content(try choice(assembleSSE(streamedControl))), text)
        let stop = String(text.trimmingCharacters(in: .whitespacesAndNewlines).suffix(1))
        guard !stop.isEmpty else {
            XCTFail("The unstopped control returned no visible text")
            return
        }
        let boundary = try XCTUnwrap(text.range(of: stop)).lowerBound
        payload["stop"] = [stop]

        for stream in [false, true] {
            payload["stream"] = stream
            let (data, response) = try post("/chat/completions", json: payload)
            XCTAssertEqual(response.statusCode, 200)
            if stream {
                XCTAssertTrue(String(decoding: data, as: UTF8.self).contains("data: [DONE]"))
            }
            let stopped = try choice(stream ? assembleSSE(data) : dict(data))
            XCTAssertEqual(content(stopped), String(text[..<boundary]))
            XCTAssertEqual(stopped["finish_reason"] as? String, "stop")
        }
    }

    func testToolCallNonStreaming() throws {
        let toolPayload: [String: Any] = [
            "model": modelID,
            "messages": [
                ["role": "system", "content": "You are a helpful assistant with access to one tool."],
                ["role": "user", "content": "What is 15 + 27? You must use add_numbers to compute it."],
            ],
            "tools": [[
                "type": "function",
                "function": [
                    "name": "add_numbers",
                    "description": "Adds two numbers and returns the sum.",
                    "parameters": [
                        "type": "object",
                        "properties": ["a": ["type": "number"], "b": ["type": "number"]],
                        "required": ["a", "b"],
                        "additionalProperties": false,
                    ],
                ],
            ]],
            "tool_choice": ["type": "function", "function": ["name": "add_numbers"]],
            "temperature": 0,
            "max_tokens": try normalOutputBudget(),
            "stream": false,
        ]
        let (data, response) = try post("/chat/completions", json: toolPayload)
        XCTAssertEqual(response.statusCode, 200, String(data: data, encoding: .utf8) ?? "")
        let body = try dict(data)
        try validateAddCall(body)
    }

    func testToolCallStreaming() throws {
        var toolPayload: [String: Any] = [
            "model": modelID,
            "messages": [
                ["role": "system", "content": "You are a helpful assistant with access to one tool."],
                ["role": "user", "content": "What is 15 + 27? You must use add_numbers to compute it."],
            ],
            "tools": [[
                "type": "function",
                "function": [
                    "name": "add_numbers",
                    "description": "Adds two numbers and returns the sum.",
                    "parameters": [
                        "type": "object",
                        "properties": ["a": ["type": "number"], "b": ["type": "number"]],
                        "required": ["a", "b"],
                        "additionalProperties": false,
                    ],
                ],
            ]],
            "tool_choice": ["type": "function", "function": ["name": "add_numbers"]],
            "temperature": 0,
            "max_tokens": try normalOutputBudget(),
            "stream": true,
        ]
        toolPayload["stream_options"] = ["include_usage": true]
        let url = URL(string: "\(baseURL)/chat/completions")!
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: toolPayload)
        let (data, response) = try send(request, timeout: nil)
        XCTAssertEqual(response.statusCode, 200, String(data: data, encoding: .utf8) ?? "")
        let assembled = try assembleSSE(data)
        try validateAddCall(assembled)
    }

    func validateAddCall(_ body: [String: Any]) throws {
        let choices = body["choices"] as? [[String: Any]] ?? []
        let message = choices.first?["message"] as? [String: Any] ?? [:]
        let calls = message["tool_calls"] as? [[String: Any]] ?? []
        XCTAssertEqual(calls.count, 1, "expected one structured tool call, got \(calls)")
        let function = calls.first?["function"] as? [String: Any] ?? [:]
        XCTAssertEqual(function["name"] as? String, "add_numbers")
        let arguments = try XCTUnwrap(function["arguments"] as? String)
        let parsed = (try? JSONSerialization.jsonObject(with: Data(arguments.utf8)) as? [String: Any]) ?? [:]
        func num(_ value: Any?) -> Double {
            (value as? NSNumber)?.doubleValue ?? -1
        }
        XCTAssertEqual(num(parsed["a"]), 15)
        XCTAssertEqual(num(parsed["b"]), 27)
        XCTAssertEqual(choices.first?["finish_reason"] as? String, "tool_calls")
    }

    /// Reassemble an SSE body into a single completion-shaped dictionary.
    func assembleSSE(_ data: Data) throws -> [String: Any] {
        let text = String(data: data, encoding: .utf8) ?? ""
        var content = ""
        var toolCalls: [Int: [String: Any]] = [:]
        var finishReason: String?
        var usage: [String: Any]?
        for rawLine in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            guard line.hasPrefix("data:") else { continue }
            let encoded = line.dropFirst(5).trimmingCharacters(in: .whitespacesAndNewlines)
            guard encoded != "[DONE]", let event = try? JSONSerialization.jsonObject(with: Data(encoded.utf8)) as? [String: Any] else {
                continue
            }
            if let u = event["usage"] as? [String: Any] { usage = u }
            for choice in event["choices"] as? [[String: Any]] ?? [] {
                let delta = choice["delta"] as? [String: Any] ?? [:]
                if let c = delta["content"] as? String { content += c }
                for part in delta["tool_calls"] as? [[String: Any]] ?? [] {
                    let index = part["index"] as? Int ?? 0
                    var call: [String: Any]
                    if let existing = toolCalls[index] {
                        call = existing
                    } else {
                        call = ["type": "function", "function": ["name": "", "arguments": ""]]
                        if let id = part["id"] as? String { call["id"] = id }
                    }
                    let function = (call["function"] as? [String: Any]) ?? [:]
                    var name = function["name"] as? String ?? ""
                    var arguments = function["arguments"] as? String ?? ""
                    let partFunction = part["function"] as? [String: Any] ?? [:]
                    name += partFunction["name"] as? String ?? ""
                    arguments += partFunction["arguments"] as? String ?? ""
                    call["function"] = ["name": name, "arguments": arguments]
                    toolCalls[index] = call
                }
                if let fr = choice["finish_reason"] as? String { finishReason = fr }
            }
        }
        var message: [String: Any] = ["role": "assistant"]
        if !content.isEmpty { message["content"] = content }
        if !toolCalls.isEmpty {
            message["tool_calls"] = toolCalls.sorted { $0.key < $1.key }.map { $0.value }
        }
        var body: [String: Any] = ["choices": [["message": message, "finish_reason": finishReason ?? "stop"]]]
        if let usage { body["usage"] = usage }
        return body
    }

    func testHealthEndpoint() throws {
        // /healthz is a root-level route (not under /v1); derive the server
        // root from the configured base URL.
        let base = baseURL.hasSuffix("/v1") ? String(baseURL.dropLast(3)) : baseURL
        let url = URL(string: "\(base)/healthz")!
        var request = URLRequest(url: url)
        request.httpMethod = "GET"
        let (data, response) = try send(request, timeout: 30)
        XCTAssertEqual(response.statusCode, 200, String(data: data, encoding: .utf8) ?? "")
        let body = try dict(data)
        XCTAssertEqual(body["status"] as? String, "ok")
    }

    // MARK: - CoCore structured-output canary (live)

    /// The exact CoCore startup canary (`structured_output_canary_body`,
    /// graze-social/cocore PR #237): a strict `json_schema` request whose
    /// prompt deliberately begs for prose, so a server that silently drops
    /// `response_format` answers in sentences and fails instead of passing by
    /// luck. Non-streaming, exactly as CoCore sends it (no `stream` key).
    ///
    /// Passing this test is what lets CoCore advertise the model in
    /// `structured_output_models`; the request fixture and the pass condition
    /// are the Rust oracle mirrored in `CoCoreCanary`.
    func testCoCoreStructuredOutputCanaryNonStreaming() throws {
        let (data, response) = try post(
            "/chat/completions", json: CoCoreCanary.structuredOutputBody(model: modelID))
        let raw = String(data: data, encoding: .utf8) ?? ""
        XCTAssertEqual(response.statusCode, 200, raw)
        let body = try dict(data)
        let choices = body["choices"] as? [[String: Any]] ?? []
        XCTAssertEqual(choices.count, 1, raw)
        XCTAssertEqual(choices.first?["finish_reason"] as? String, "stop", raw)
        XCTAssertTrue(
            CoCoreCanary.structuredOutputPassed(responseBody: body),
            "the canary content must be exactly {\"status\":\"ok\"}: \(raw)")
    }

    /// The same canary through the streaming shape CoCore uses for proxied
    /// jobs (`stream: true`, `stream_options.include_usage: true`): the
    /// assembled deltas must satisfy the same exact condition, finish with
    /// `stop`, and carry the server's own usage counts.
    func testCoCoreStructuredOutputCanaryStreaming() throws {
        var payload = CoCoreCanary.structuredOutputBody(model: modelID)
        payload["stream"] = true
        payload["stream_options"] = ["include_usage": true]
        let url = URL(string: "\(baseURL)/chat/completions")!
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: payload)
        let (data, response) = try send(request, timeout: nil)
        let raw = String(data: data, encoding: .utf8) ?? ""
        XCTAssertEqual(response.statusCode, 200, raw)
        XCTAssertTrue(
            raw.contains("\"finish_reason\":\"stop\""),
            "the stream must carry a stop finish frame: \(raw)")
        let assembled = try assembleSSE(data)
        XCTAssertTrue(
            CoCoreCanary.structuredOutputPassed(responseBody: assembled),
            "the assembled stream must be exactly {\"status\":\"ok\"}: \(raw)")
        let usage = assembled["usage"] as? [String: Any] ?? [:]
        let prompt = usage["prompt_tokens"] as? Int ?? -1
        let completion = usage["completion_tokens"] as? Int ?? -1
        XCTAssertGreaterThan(prompt, 0, "include_usage must carry prompt tokens: \(raw)")
        XCTAssertGreaterThan(completion, 0, "include_usage must carry completion tokens: \(raw)")
        XCTAssertEqual(usage["total_tokens"] as? Int, prompt + completion, raw)
    }

    // MARK: - Structured truncation: fail-closed error transport (live)

    /// The exact CoCore canary body with the token budget cut to 3: the
    /// grammar forces JSON, and three tokens cannot finish `{"status":"ok"}`,
    /// so the run always truncates. This pins the fail-closed transport
    /// (HTTP 500, `engine_error`, no choices) rather than a generation
    /// outcome, so it is model-independent in expectation.
    func testStructuredTruncationNonStreamingReturnsEngineError() throws {
        var payload = CoCoreCanary.structuredOutputBody(model: modelID)
        payload["max_tokens"] = 3
        let (data, response) = try post("/chat/completions", json: payload)
        let raw = String(data: data, encoding: .utf8) ?? ""
        XCTAssertEqual(response.statusCode, 500, raw)
        let body = try dict(data)
        let error = body["error"] as? [String: Any] ?? [:]
        XCTAssertEqual(error["code"] as? String, "engine_error", raw)
        XCTAssertNil(body["choices"], "a fail-closed structured response must not carry choices: \(raw)")
    }

    /// The streaming transport for the same truncated run: the response head
    /// has already been sent, so the failure must travel in-band as a
    /// `stream_error` frame — and the stream must fail closed: no success
    /// finish frame and no `[DONE]` sentinel after the error.
    func testStructuredTruncationStreamingEmitsTerminalStreamError() throws {
        var payload = CoCoreCanary.structuredOutputBody(model: modelID)
        payload["max_tokens"] = 3
        payload["stream"] = true
        payload["stream_options"] = ["include_usage": true]
        let (data, response) = try post("/chat/completions", json: payload)
        let raw = String(data: data, encoding: .utf8) ?? ""
        XCTAssertEqual(response.statusCode, 200, raw)

        let payloads = sseDataPayloads(data)
        let errorIndex = try XCTUnwrap(
            payloads.firstIndex { sseErrorCode($0) == "stream_error" },
            "the stream must carry an in-band stream_error frame: \(raw)")
        let afterError = payloads.dropFirst(errorIndex + 1)
        XCTAssertFalse(
            afterError.contains { $0.contains("\"finish_reason\":") },
            "no success finish frame may follow the stream_error: \(raw)")
        XCTAssertFalse(
            afterError.contains("[DONE]"),
            "no [DONE] may follow the stream_error: \(raw)")
    }

    /// The `data:` payloads of an SSE body in wire order (`[DONE]` included).
    /// `assembleSSE` deliberately assembles only success-path frames, so the
    /// transport tests read the raw payloads instead.
    func sseDataPayloads(_ data: Data) -> [String] {
        let text = String(data: data, encoding: .utf8) ?? ""
        return text.split(separator: "\n", omittingEmptySubsequences: false).compactMap { rawLine in
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            guard line.hasPrefix("data:") else { return nil }
            return line.dropFirst(5).trimmingCharacters(in: .whitespaces)
        }
    }

    /// The `error.code` of one SSE payload, or nil when the payload is not an
    /// error envelope.
    func sseErrorCode(_ payload: String) -> String? {
        guard let object = try? JSONSerialization.jsonObject(with: Data(payload.utf8)) as? [String: Any],
            let error = object["error"] as? [String: Any]
        else {
            return nil
        }
        return error["code"] as? String
    }
}

extension URLSession {
    func synchronousData(for request: URLRequest, timeout: TimeInterval) throws -> (Data, URLResponse) {
        let semaphore = DispatchSemaphore(value: 0)
        var result: Result<(Data, URLResponse), Error>?
        let task = self.dataTask(with: request) { data, response, error in
            if let error {
                result = .failure(error)
            } else if let data, let response {
                result = .success((data, response))
            } else {
                result = .failure(URLError(.badServerResponse))
            }
            semaphore.signal()
        }
        task.resume()
        _ = semaphore.wait(timeout: .now() + timeout)
        task.cancel()
        return try result!.get()
    }
}
