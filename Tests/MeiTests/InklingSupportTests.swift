import Foundation
import MLXLLM
import XCTest
@testable import MeiCore

final class InklingSupportTests: XCTestCase {
    func testInklingTextTargetSelectionIsScopedToLoad() throws {
        let data = Data(#"{"model_type":"inkling2_loop","vision_config":{},"mtp_config":{}}"#.utf8)
        func decode() throws -> Inkling2LoopConfiguration {
            try JSONDecoder().decode(Inkling2LoopConfiguration.self, from: data)
        }
        let original = try decode().vision != nil
        try Inkling2LoopConfiguration.$textTargetOnly.withValue(true) {
            XCTAssertNil(try decode().vision)
        }
        XCTAssertEqual(try decode().vision != nil, original)
        XCTAssertFalse(Inkling2LoopConfiguration.textTargetOnly)
    }

    private func config() throws -> ServerConfig {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        let q: [String: Any] = ["mode": "affine", "bits": 4, "group_size": 64]
        let metadata: [String: Any] = [
            "model_type": "inkling2_loop",
            "quantization": ["language_model.model.embed_tokens": q, "language_model.lm_head": q],
        ]
        try JSONSerialization.data(withJSONObject: metadata).write(to: root.appendingPathComponent("config.json"))
        try Data(#"{"temperature":1.0}"#.utf8)
            .write(to: root.appendingPathComponent("generation_config.json"))
        var config = ServerConfig(modelDirectory: root.path, servedModelID: "test")
        config.enableInklingMini = true; config.contextCap = 4096; config.cacheMode = .off
        return config
    }

    func testGreedyCompletionPrefillEligibility() throws {
        func step(_ profile: InklingSupport.Profile = .vocabularyQ4, _ cpu: String = "Apple M1 Max",
                  _ memory: UInt64 = 32 << 30, _ cap: Int = 26_624) -> Int? {
            InklingSupport.greedyCompletionStep(profile: profile, cpuBrand: cpu, memory: memory, cap: cap)
        }
        XCTAssertEqual(step(), 256)
        XCTAssertNil(step(.vocabularyQ4, "Apple M5"))
        XCTAssertNil(step(.vocabularyQ4, "Apple M1 Max", 16 << 30))
        XCTAssertNil(step(.vocabularyQ4, "Apple M1 Max", 32 << 30, 26_625))
        var fixture = try config()
        fixture.prefillStepSize = 128
        fixture.greedyCompletionPrefillStepSize = step()
        XCTAssertEqual(fixture.completionPrefillStep(temperature: 0), 256)
        XCTAssertEqual(fixture.completionPrefillStep(temperature: 0.1), 128)
        XCTAssertFalse(InklingSupport.useIndexedHistory(promptTokens: 7935, outputBudget: 2048))
        XCTAssertFalse(InklingSupport.useIndexedHistory(promptTokens: 7936, outputBudget: 2047))
        XCTAssertEqual(InklingSupport.useIndexedHistory(promptTokens: 7936, outputBudget: 2048),
                       ProcessInfo.processInfo.environment["VMLX_INKLING_INDEXED_KV"] != "0")
    }

    func testCLISelectsInklingDefaultsWithoutInitializingMetal() throws {
        let fixture = try config()
        let directory = URL(fileURLWithPath: fixture.modelDirectory)
        func workingSet() -> Int? {
            XCTFail("Inkling profile resolution must run before Metal initialization")
            return nil
        }
        let args = ["--model-dir", fixture.modelDirectory]
        let c = try ServerConfig.parse(arguments: args, recommendedWorkingSetBytes: workingSet(), environment: [:])
        XCTAssertTrue(c.isInklingMini)
        XCTAssertEqual(c.contextCap, ProcessInfo.processInfo.physicalMemory >= 32 << 30 ? 26_624 : 8192)
        XCTAssertEqual(c.prefillStepSize, 128)
        XCTAssertEqual(c.maxTokensDefault, 4096)
        XCTAssertEqual(c.cacheLimitBytes, 536_870_912)
        XCTAssertTrue(c.cacheLimitExplicit)
        XCTAssertEqual(c.effectiveCacheMode, .off)
        XCTAssertEqual(c.temperature, 1)
        XCTAssertEqual(c.topP, 1)
        XCTAssertEqual(c.topK, 0)
        let cache = directory.deletingLastPathComponent().appendingPathComponent(UUID().uuidString)
        let namedDirectory = cache.appendingPathComponent("inkling-2-mini-mei-q4")
        try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: cache) }
        try FileManager.default.copyItem(at: directory, to: namedDirectory)
        let named = try ServerConfig.parse(
            arguments: ["--model", "inkling-2-mini"], recommendedWorkingSetBytes: workingSet(),
            environment: [:], modelCache: cache, useSavedConfig: false)
        XCTAssertEqual(named.modelDirectory, namedDirectory.path)
        XCTAssertEqual(named.servedModelID, "inkling-2-mini")
        let canonical = try ServerConfig.parse(
            arguments: ["--model", "inkling-2-mini-mei-q4"], recommendedWorkingSetBytes: workingSet(),
            environment: [:], modelCache: cache, useSavedConfig: false)
        XCTAssertEqual(canonical.modelDirectory, namedDirectory.path)
        XCTAssertEqual(canonical.servedModelID, "inkling-2-mini-mei-q4")
        XCTAssertTrue(named.isInklingMini)
        XCTAssertEqual(named.contextCap, c.contextCap)
        XCTAssertEqual(named.prefillStepSize, c.prefillStepSize)
        XCTAssertEqual(named.maxTokensDefault, c.maxTokensDefault)
        XCTAssertEqual(named.effectiveCacheMode, c.effectiveCacheMode)

        let limited = try ServerConfig.parse(
            arguments: args + ["--context-cap", "4096", "--temperature", "0", "--prefill-step-size", "64"],
            recommendedWorkingSetBytes: workingSet(), environment: [:])
        XCTAssertEqual(limited.contextCap, 4096)
        XCTAssertEqual(limited.temperature, 0)
        XCTAssertEqual(limited.prefillStepSize, 64)
        XCTAssertThrowsError(try ServerConfig.parse(
            arguments: args + ["--cache-mode", "disk"],
            recommendedWorkingSetBytes: workingSet(), environment: [:]))
    }

    func testVocabularyQuantSelectsMeasuredContextAndPermitsExplicitOverride() throws {
        let fixture = try config()
        let url = URL(fileURLWithPath: fixture.modelDirectory).appendingPathComponent("config.json")
        let q: [String: Any] = ["mode": "affine", "bits": 4, "group_size": 64]
        let header: [String: Any] = [
            "model_type": "inkling2_loop",
            "quantization": ["language_model.model.embed_tokens": q, "language_model.lm_head": q],
        ]
        try JSONSerialization.data(withJSONObject: header).write(to: url)
        let profile = try XCTUnwrap(InklingSupport.profile(directory: fixture.modelDirectory))
        XCTAssertEqual(profile, .vocabularyQ4)
        XCTAssertEqual(profile.defaultContext(physicalMemory: 32 << 30), 26_624)
        XCTAssertEqual(profile.defaultContext(physicalMemory: 24 << 30), 8192)
        let args = ["--model-dir", fixture.modelDirectory]
        let parsed = try ServerConfig.parse(arguments: args, recommendedWorkingSetBytes: nil)
        XCTAssertEqual(parsed.contextCap, profile.defaultContext(physicalMemory: ProcessInfo.processInfo.physicalMemory))
        let override = try ServerConfig.parse(arguments: args + ["--context-cap", "200000"],
                                               recommendedWorkingSetBytes: nil)
        let explicit = try ServerConfig.parse(arguments: args + ["--prefill-step-size", "64"],
                                              recommendedWorkingSetBytes: nil)
        XCTAssertEqual(parsed.effectiveCacheMode, .off)
        if InklingSupport.supportsQualifiedQ4(profile: profile, cpuBrand: InklingSupport.cpuBrand,
                                              memory: ProcessInfo.processInfo.physicalMemory, cap: parsed.contextCap) {
            let memory = try ServerConfig.parse(arguments: args + ["--cache-mode", "memory"],
                                                recommendedWorkingSetBytes: nil)
            XCTAssertEqual(memory.effectiveCacheMode, .memory)
            XCTAssertTrue(try InklingSupport.validateLoad(memory))
            XCTAssertEqual(memory.cacheLimitBytes, 128 << 20)
            XCTAssertEqual(parsed.cacheLimitBytes, 512 << 20)
            let custom = try ServerConfig.parse(
                arguments: args + ["--cache-mode", "memory", "--cache-limit-bytes", "0"],
                recommendedWorkingSetBytes: nil)
            XCTAssertEqual(custom.cacheLimitBytes, 0)
        }
        XCTAssertThrowsError(try ServerConfig.parse(arguments: args + ["--cache-mode", "disk"],
                                                     recommendedWorkingSetBytes: nil))
        XCTAssertNil(explicit.greedyCompletionPrefillStepSize)
        XCTAssertEqual(explicit.completionPrefillStep(temperature: 0), 64)
        XCTAssertNil(override.greedyCompletionPrefillStepSize)
        XCTAssertEqual(override.contextCap, 200_000)
        XCTAssertTrue(try InklingSupport.validateLoad(override))

        var tiered = header
        tiered["mei_affine_vocabulary_range"] = ["lower": 24_576, "upper": 199_936]
        try JSONSerialization.data(withJSONObject: tiered).write(to: url)
        XCTAssertNil(InklingSupport.profile(directory: fixture.modelDirectory))
        try Data(#"{"model_type":"inkling2_loop","quantization":false}"#.utf8).write(to: url)
        XCTAssertNil(InklingSupport.profile(directory: fixture.modelDirectory))
    }

    func testSpillAndResidentPrefixCeilingsAreIndependent() throws {
        let qualifiedResident = ServerConfig.defaultContextCap
        XCTAssertEqual(InklingSupport.residentPrefixContextCap(8192), 8192)
        XCTAssertEqual(InklingSupport.residentPrefixContextCap(49_152), qualifiedResident)
        var fixture = try config()
        fixture.contextCap = 49_152
        fixture.automaticContext = false
        fixture.cacheMode = .memory
        XCTAssertEqual(InklingSupport.runtimeContextCap(fixture), qualifiedResident)
        fixture.cacheMode = .off
        XCTAssertEqual(InklingSupport.runtimeContextCap(fixture), 49_152)
        fixture.automaticContext = true
        XCTAssertEqual(InklingSupport.runtimeContextCap(fixture), qualifiedResident)
        XCTAssertNil(SpillContextLimits.qualifiedCap(
            directory: fixture.modelDirectory, cpuBrand: "Apple M1 Max", memory: 32 << 30))
    }

    func testAdmissionAndUnsupportedModes() throws {
        let base = try config()
        XCTAssertTrue(try InklingSupport.validateLoad(base))
        for index in 0..<8 {
            var c = base
            switch index {
            case 0: c.enableInklingMini = false
            case 1: c.contextCap = InklingSupport.maximumContext + 1
            case 2: c.kvBits = 8
            case 3: c.enableCompiledDecode = true
            case 4: c.maxActiveGenerations = 2
            case 5: c.cacheMode = .disk
            case 6: c.cacheMode = .memory; c.ssmAnchorBoundaryCount = 1
            default: c.maxKVWindowSize = 512
            }
            XCTAssertThrowsError(try InklingSupport.validateLoad(c))
        }
    }
    func testCapacityAndHTTPRejection() throws {
        var c = try config(); c.isInklingMini = true
        XCTAssertNoThrow(try ContextReservations.replyLimit(prompt: 4095, requested: 1, cap: c.contextCap))
        XCTAssertThrowsError(try ContextReservations.replyLimit(prompt: 4096, requested: 1, cap: c.contextCap))
        let text = try ChatRequest(json: Data(#"{"model":"test","messages":[{"role":"user","content":"hello"}]}"#.utf8))
        XCTAssertNoThrow(try InklingSupport.validateInput(text, enabled: true))
        let format = try ChatRequest(json: Data(#"{"model":"test","messages":[{"role":"user","content":"hello"}],"response_format":{"type":"json_object"}}"#.utf8))
        XCTAssertThrowsError(try InklingSupport.validateInput(format, enabled: true))
    }
    func testJSON5CannotBypassExperimentalAdmission() throws {
        var c = try config()
        let path = URL(fileURLWithPath: c.modelDirectory).appendingPathComponent("config.json")
        try Data("// authored JSON5\n{model_type:'inkling2_loop', quantization:{'language_model.model.embed_tokens':{mode:'affine',bits:4,group_size:64}, 'language_model.lm_head':{mode:'affine',bits:4,group_size:64}}}".utf8).write(to: path)
        XCTAssertTrue(InklingSupport.isModel(directory: c.modelDirectory))
        c.enableInklingMini = false
        XCTAssertThrowsError(try InklingSupport.validateLoad(c))
    }

    func testEightKAdmissionKeepsOneOutputTokenReserved() throws {
        var c = try config()
        c.contextCap = 8192; c.isInklingMini = true
        XCTAssertTrue(try InklingSupport.validateLoad(c))
        XCTAssertNoThrow(try ContextReservations.replyLimit(prompt: 4179, requested: 1, cap: c.contextCap))
        XCTAssertNoThrow(try ContextReservations.replyLimit(prompt: 8191, requested: 1, cap: c.contextCap))
        XCTAssertThrowsError(try ContextReservations.replyLimit(prompt: 8192, requested: 1, cap: c.contextCap))
        XCTAssertThrowsError(try ContextReservations.replyLimit(prompt: 8193, requested: 1, cap: c.contextCap))
        let larger = try ServerConfig.parse(
            arguments: ["--model-dir", c.modelDirectory, "--context-cap", "200000"],
            recommendedWorkingSetBytes: nil, environment: [:])
        XCTAssertEqual(larger.contextCap, 200_000)
        XCTAssertTrue(try InklingSupport.validateLoad(larger))
        XCTAssertEqual(try ContextReservations.replyLimit(prompt: 199_999, requested: 10, cap: larger.contextCap), 1)
        XCTAssertThrowsError(try ContextReservations.replyLimit(prompt: 200_000, requested: 1, cap: larger.contextCap))
    }

}

final class InklingToolResultOrderTests: XCTestCase {
    private func assistant(_ ids: [String?]) -> APIMessage {
        APIMessage(role: "assistant", toolCalls: ids.map {
            .init(id: $0, name: "stock", argumentsJSON: "{}")
        })
    }

    private func result(_ id: String?, _ text: String) -> APIMessage {
        APIMessage(role: "tool", content: text, toolCallID: id)
    }

    func testRestoresIndependentGroupsByCallID() {
        let messages = [
            assistant(["z", "a"]), result("a", "east"), result("z", "west"),
            APIMessage(role: "user", content: "Again"),
            assistant(["b", "c", "d"]), result("d", "3"), result("b", "1"), result("c", "2")
        ]
        let ordered = InklingSupport.orderedToolResults(messages)
        XCTAssertEqual(ordered.compactMap { $0.content }, ["west", "east", "Again", "1", "2", "3"])
        XCTAssertEqual(ordered.compactMap { $0.toolCallID }, ["z", "a", "b", "c", "d"])
        XCTAssertEqual(messages[1].content, "east")
        XCTAssertEqual(InklingSupport.orderedToolResults(ordered).compactMap { $0.content },
                       ordered.compactMap { $0.content })
    }

    func testLeavesAmbiguousAndInterruptedGroupsUntouched() {
        let a = result("a", "first")
        let b = result("b", "second")
        let pair = assistant(["b", "a"])
        let groups: [[APIMessage]] = [
            [pair], [pair, a], [pair, a, b, result("c", "extra")],
            [pair, a, result("a", "duplicate")], [pair, a, result(nil, "missing")],
            [pair, a, result("c", "unknown")], [assistant(["b", "b"]), a, b],
            [assistant([nil, "b"]), a, b], [assistant(["", "a"]), a, result("", "empty")],
            [pair, a, APIMessage(role: "user", content: "Wait"), b],
            [assistant(["a"]), a], [a, b]
        ]
        for group in groups {
            let ordered = InklingSupport.orderedToolResults(group)
            XCTAssertEqual(ordered.map { $0.content }, group.map { $0.content })
            XCTAssertEqual(ordered.map { $0.toolCallID }, group.map { $0.toolCallID })
        }
    }
}
