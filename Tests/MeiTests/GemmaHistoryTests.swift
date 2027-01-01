import CryptoKit
import Foundation
import VMLXTokenizerBridge
import MLXLMCommon
import VMLXTokenizers
import XCTest
@testable import MeiCore

final class GemmaHistoryTests: XCTestCase {
    func testOtherTemplatesAreNeverRewritten() {
        for text in ["", "namespace(prev_message_type=None)",
                     "    {%- set prev_nt = namespace(role=None) -%}\n    {%- if not continue_same_model_turn -%}"] {
            XCTAssertNil(GemmaHistory.linearized(Data(text.utf8)))
        }
    }

    func testPinnedHistoryMatchesOriginalTokenIDs() async throws {
        guard let path = ProcessInfo.processInfo.environment["GEMMA_HISTORY_MODEL_DIR"] else {
            throw XCTSkip("Set GEMMA_HISTORY_MODEL_DIR to the pinned Gemma E4B bundle")
        }
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        let file = directory.appendingPathComponent("chat_template.jinja")
        let bytes = try Data(contentsOf: file)
        let optimized = try XCTUnwrap(GemmaHistory.linearized(bytes))
        XCTAssertEqual(SHA256.hash(data: Data(optimized.utf8)).map { String(format: "%02x", $0) }.joined(),
                       "2f73ed3ac40960dba61e83ad91aebe026ae219c9c30edb803865c6d84c877c2d")
        XCTAssertNil(GemmaHistory.linearized(bytes + Data([10])))
        let loader = huggingFaceTokenizerLoader()
        let original = try await loader.load(from: directory)
        let fast = try await GemmaHistory(base: loader).load(from: directory)
        let a = try XCTUnwrap(original as? any MLXLMCommon.GenerationPromptControllableTokenizer)
        let b = try XCTUnwrap(fast as? any MLXLMCommon.GenerationPromptControllableTokenizer)
        typealias Message = [String: any Sendable]
        let user: Message = ["role": "user", "content": "Zoek de prijs op voor café 🫖."]
        let answer: Message = ["role": "assistant", "content": "€42"]
        let function: Message = ["name": "lookup", "arguments": ["id": 13]]
        let call: Message = ["id": "call_1", "type": "function", "function": function]
        let query: Message = ["role": "assistant", "content": "", "tool_calls": [call], "reasoning": "search"]
        let result: Message = ["role": "tool", "content": "42", "tool_call_id": "call_1", "name": "lookup"]
        let schema: Message = ["type": "object", "properties": ["id": ["type": "integer"]], "required": ["id"]]
        let spec: Message = ["name": "lookup", "description": "Look up a price", "parameters": schema]
        let tool: Message = ["type": "function", "function": spec]
        let long = Array(repeating: [user, answer], count: 224).flatMap { $0 } + [user]
        let secondCall: Message = ["id": "call_2", "type": "function", "function": function]
        let parallel: Message = ["role": "assistant", "content": "", "tool_calls": [call, secondCall]]
        let secondResult: Message = ["role": "tool", "content": "99", "tool_call_id": "call_2", "name": "lookup"]
        let repeated = Array(repeating: [user, query, result, answer], count: 64).flatMap { $0 } + [user]
        let cases: [[Message]] = [[user], [user, answer, answer], [user, query, result, answer],
                                  [user, query, result, result, answer, user], [user, query, result, query, result],
                                  [["role": "system", "content": "Keep it short."], user, answer, user], long]
        let toolCases = [[user, parallel, secondResult, result, answer, user, query, result],
                         [user, query, answer, user, query, result, answer],
                         [user, query, result, answer, secondResult, user], repeated]
        for messages in cases + toolCases {
            for generation in [false, true] {
                for thinking in [false, true] {
                    for tools in [nil, [tool]] as [[Message]?] {
                        let context = ["enable_thinking": thinking]
                        let expected = try a.applyChatTemplate(messages: messages, tools: tools,
                            additionalContext: context, addGenerationPrompt: generation)
                        let actual = try b.applyChatTemplate(messages: messages, tools: tools,
                            additionalContext: context, addGenerationPrompt: generation)
                        XCTAssertEqual(actual, expected)
                    }
                }
            }
        }
        XCTAssertEqual(try Data(contentsOf: file), bytes)
    }
}
