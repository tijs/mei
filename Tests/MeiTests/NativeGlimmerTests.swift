import MLX
import MLXLLM
import CryptoKit
import Foundation
import VMLXTokenizerBridge
import MLXLMCommon
import VMLXTokenizers
import XCTest
@testable import MeiCore

final class NativeGlimmerTests: XCTestCase {
    func testProgressStaysOutOfAnswersAndToolCallsLeaveReasoning() throws {
        let tool = "<atem:function_calls>payload</atem:function_calls>"
        let transcript = "<|start|>assistant to=self<|message|>plan<|eom|>"
            + "<|start|>assistant to=commentary<|message|>Checking.<|eom|>"
            + "<|start|>assistant to=read_file<|message|>" + tool + "<|eom|>"
            + "<|start|>assistant to=user<|message|>Oak 310"
        for size in [1, 7, 1000] {
            var parser = try XCTUnwrap(ReasoningParser.forPrompt(
                stampName: NativeGlimmer.parserName, promptTail: "<|start|>assistant"))
            var reasoning = ""
            var content = ""
            var remaining = transcript[...]
            while !remaining.isEmpty {
                let piece = remaining.prefix(size)
                remaining = remaining.dropFirst(piece.count)
                var segments = parser.feed(String(piece))
                if remaining.isEmpty { segments += parser.flush() }
                for segment in segments {
                    switch segment {
                    case .reasoning(let text): reasoning += text
                    case .content(let text): content += text
                    }
                }
            }
            XCTAssertEqual(reasoning, "planChecking.")
            XCTAssertEqual(content, tool + "Oak 310")
        }
    }

    func testPinnedPayloadAndScopedMediaFilter() throws {
        let artifact = try XCTUnwrap(ModelPull.Artifact.named(NativeGlimmer.name))
        XCTAssertEqual(artifact.revision, "5dd25b5192d01fd8bd907af1125ddefa812bd7f2")
        XCTAssertEqual(artifact.includedFiles.filter { $0.hasSuffix(".safetensors") }.count, 3)
        XCTAssertTrue(artifact.includedFiles.contains("chat_template.jinja"))
        XCTAssertEqual(SetupUsage.coding.requested(for: .nativeGlimmer),
                       SetupLimits(context: 16_384, reply: 4096))
        XCTAssertFalse(NativeGlimmer.excludes("vision_tower.patch.weight"))
        NativeGlimmer.$textOnly.withValue(true) {
            for prefix in ["vision_tower", "vision_projection", "vision_adapter"] {
                XCTAssertTrue(NativeGlimmer.excludes(prefix + ".weight"))
            }
            XCTAssertFalse(NativeGlimmer.excludes("language_model.model.norm.weight"))
            XCTAssertFalse(NativeGlimmer.excludes("vision_unknown.weight"))
        }
        XCTAssertFalse(NativeGlimmer.excludes("vision_tower.patch.weight"))
    }

    func testNestedShardsAreRejected() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let child = root.appendingPathComponent("extra")
        try FileManager.default.createDirectory(at: child, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data().write(to: root.appendingPathComponent("model.safetensors"))
        XCTAssertTrue(NativeGlimmer.hasOnlyRootShards(root))
        try Data().write(to: child.appendingPathComponent("model.safetensors"))
        XCTAssertFalse(NativeGlimmer.hasOnlyRootShards(root))
    }

    func testIncompleteNativeBundleRejected() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = root.appendingPathComponent(NativeGlimmer.name)
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(#"{"model_type":"muse_glimmer"}"#.utf8).write(to: model.appendingPathComponent("config.json"))
        XCTAssertFalse(NativeGlimmer.verify(model))
        XCTAssertThrowsError(try ServerConfig.parse(arguments: ["--model", NativeGlimmer.name],
            recommendedWorkingSetBytes: nil, modelCache: root, useSavedConfig: false)) {
            XCTAssertTrue($0.localizedDescription.contains("mei pull " + NativeGlimmer.name))
        }
    }

    func testStagedTemplateParity() async throws {
        guard let path = ProcessInfo.processInfo.environment["MEI_GLIMMER_MODEL"] else {
            throw XCTSkip("Set MEI_GLIMMER_MODEL to the pinned mixed-bit directory")
        }
        let directory = URL(fileURLWithPath: path)
        XCTAssertTrue(NativeGlimmer.matchesConfig(directory))
        let loader = GlimmerTokenizerLoader(base: huggingFaceTokenizerLoader())
        let tokenizer = try await loader.load(from: directory)
        for text in ["value = ' '.join(words)", "a != b", "Keep . , ? !", #"{"code":"x = ' '.join(a)"}"#] {
            let ids = tokenizer.encode(text: text, addSpecialTokens: false)
            XCTAssertEqual(tokenizer.decode(tokenIds: ids, skipSpecialTokens: false), text)
        }
        XCTAssertTrue(NativeGlimmer.verify(directory))
        // The template otherwise reads the local date, changing token IDs at midnight.
        // Transformers 5.27.1 apply_chat_template(add_generation_prompt=True).
        // Each digest covers little-endian UInt32 IDs, including the assistant prefix.
        let expected = [
            "low": "516936ae4277a832e4e358f71bd76614aa50ffac09c574fb276001155dc511e7",
            "medium": "8a46e1016bb7971854254d3382df1a99c656305e0b9c8fb24ec57e0e13917698",
            "high": "05354df63f7d5818ae902c65ae366317a1f5585fff44c90a6aef83cdc01200d5",
            "xhigh": "6399f78007b2f738333950218388a8b55816fc31423136daac52f6348c063c5d",
        ]
        for effort in NativeGlimmer.efforts {
            let ids = try tokenizer.applyChatTemplate(
                messages: [["role": "user", "content": "Answer with only the result of 23 + 19."]],
                tools: nil, additionalContext: ["reasoning_effort": effort, "current_date": "2026-12-24"])
            let bytes = ids.map { UInt32($0).littleEndian }.withUnsafeBytes { Data($0) }
            XCTAssertEqual(SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined(),
                           expected[effort], effort)
        }
    }
}

extension NativeGlimmerTests {
    func testSavedIQ3ExplainsMigrationWithoutChangingSettings() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("config.json")
        let bytes = Data(#"{"version":1,"defaultModel":"muse-glimmer-1.5-iq3"}"#.utf8)
        try bytes.write(to: url)
        XCTAssertThrowsError(try ServerConfig.parse(arguments: [], recommendedWorkingSetBytes: nil,
                                                    modelCache: root, defaultConfigURL: url)) {
            XCTAssertTrue($0.localizedDescription.contains("mei pull " + NativeGlimmer.name))
            XCTAssertTrue($0.localizedDescription.contains("mei setup --model " + NativeGlimmer.name))
        }
        XCTAssertEqual(try Data(contentsOf: url), bytes)
        XCTAssertNil(ModelPull.Artifact.named("muse-glimmer-1.5-iq3"))
    }

    func testStagedDefaultsAndBounds() throws {
        guard let path = ProcessInfo.processInfo.environment["MEI_GLIMMER_MODEL"] else {
            throw XCTSkip("Set MEI_GLIMMER_MODEL to the pinned mixed-bit directory")
        }
        func parse(_ options: [String]) throws -> ServerConfig {
            try ServerConfig.parse(arguments: ["--model-dir", path] + options,
                                   recommendedWorkingSetBytes: nil, environment: [:], useSavedConfig: false)
        }
        let config = try parse([])
        var requested = ServerConfig(modelDirectory: path, servedModelID: "test")
        let plan = try ResolvedServingPlan(requested: requested)
        XCTAssertTrue(plan.config.isNativeGlimmer)
        XCTAssertEqual(plan.config.contextCap, config.contextCap)
        XCTAssertEqual(plan.config.maxTokensDefault, config.maxTokensDefault)
        let draft = NativeGlimmer.draftDirectory(beside: URL(fileURLWithPath: path))
        let expected: CacheMode = FileManager.default.fileExists(
            atPath: draft.appendingPathComponent("model.safetensors").path) ? .memory : .off
        XCTAssertEqual(plan.config.effectiveCacheMode, expected)
        requested.maxActiveGenerations = 2
        XCTAssertThrowsError(try ResolvedServingPlan(requested: requested))
        XCTAssertTrue(config.isNativeGlimmer)
        XCTAssertEqual(config.contextCap, 16_384)
        XCTAssertEqual(config.maxTokensDefault, 4096)
        XCTAssertEqual(config.reasoningEffort, "low")
        XCTAssertEqual(config.effectiveCacheMode, expected)
        XCTAssertFalse(try parse(["--cache-mode", "off"]).cacheReuse)
        XCTAssertFalse(try parse(["--cache-reuse", "false"]).cacheReuse)
        XCTAssertTrue(try parse(["--cache-mode", "memory"]).cacheReuse)
        for effort in NativeGlimmer.efforts {
            XCTAssertEqual(try parse(["--reasoning-effort", effort]).reasoningEffort, effort)
        }
        for options in [["--reasoning-effort", "off"], ["--context-cap", "16385"],
                        ["--max-tokens", "16384"], ["--max-active-generations", "2"],
                        ["--cache-mode", "disk"], ["--kv-bits", "4"], ["--prefill-step-size", "2049"]] {
            XCTAssertThrowsError(try parse(options), options.joined(separator: " "))
        }
    }
}

extension NativeGlimmerTests {
    func testRealTargetGreedyParity() async throws {
        guard let path = ProcessInfo.processInfo.environment["MEI_GLIMMER_PARITY"] else {
            throw XCTSkip("Set MEI_GLIMMER_PARITY only with exclusive inference access")
        }
        let directory = URL(fileURLWithPath: path)
        guard NativeGlimmer.verify(directory) else { return XCTFail("Invalid reference weights") }
        let config = try ServerConfig.parse(arguments: ["--model-dir", path],
                                             recommendedWorkingSetBytes: nil, useSavedConfig: false)
        let container = try await NativeGlimmer.$textOnly.withValue(true) {
            try await loadModelContainer(from: directory, using: GlimmerTokenizerLoader(base: huggingFaceTokenizerLoader()),
                configuration: ModelConfiguration(directory: directory),
                loadConfiguration: config.modelLoadConfiguration, factory: LLMModelFactory.shared)
        }
        let tokenizer = await container.tokenizer
        let prompt = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": "Answer with only the result of 23 + 19."]],
            tools: nil, additionalContext: ["reasoning_effort": "low", "current_date": "2026-12-24"])
        // mlx-vlm 0.8.6, MLX 0.33.0, same pinned tensors and template.
        let expected = [328, 19669, 200023, 4984, 517, 1809, 290, 1289, 323, 220, 1504, 584, 220, 656, 1574,
                        2991, 1657, 3725, 1809, 1289, 26, 220, 1504, 23, 656, 41, 3763, 368, 180574, 1910, 392,
                        3763, 4407, 40290, 38, 10505, 517, 1809, 290, 1289, 368, 6829, 3725, 220, 3763, 200007,
                        200022, 140680, 328, 76976, 200023, 3763, 200008]
        try await container.perform { context in
            let model = try XCTUnwrap(context.model as? MuseGlimmerTextModel)
            // The drafter prefills all but the last token, then computes
            // the first distribution from one row. Compare that exact split
            // with mlx-vlm, including one sample from every conditioning tap.
            let ids = [1, 13, 25, 37, 49]
            let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
                .appendingPathComponent("Fixtures/Glimmer/low.json")
            let reference = try JSONDecoder().decode([[Float]].self, from: Data(contentsOf: fixture))
            XCTAssertEqual(reference.count, ids.count)
            let split = model.newCache()
            let result = try MuseGlimmerTextModel.$fastPrompt.withValue(true) {
                _ = model(MLXArray(Array(prompt.dropLast())).expandedDimensions(axis: 0), cache: split)
                MLX.eval(split)
                return model(MLXArray([try XCTUnwrap(prompt.last)]).reshaped(1, 1), cache: split, captureLayerIDs: Set(ids))
            }
            for (id, values) in zip(ids, reference) {
                let tap = try XCTUnwrap(result.capturedHiddenStates[id])
                let channels = tap[0, 0].asType(.float32).asArray(Float.self)
                XCTAssertEqual(channels.count, 6656)
                let actual = stride(from: 0, to: channels.count, by: 52).map { channels[$0] }
                // Compare 128 evenly spaced channels per tap. MLXFast folds
                // gains in BF16 while mlx-vlm centers in FP32. Relative L2
                // error must stay below 10%, and greedy IDs must match exactly.
                XCTAssertEqual(actual.count, values.count)
                let delta = zip(actual, values).map { $0 - $1 }
                let squaredError = delta.reduce(Float.zero) { $0 + $1 * $1 }
                let energy = values.reduce(Float.zero) { $0 + $1 * $1 }
                let relativeError = sqrt(squaredError / energy)
                XCTAssertLessThan(relativeError, 0.1, "Layer \(id)")
            }
            // Bound drift to two BF16 ULPs at the top logit's magnitude
            // (19), and require the first three ranks in reference order.
            let logits = result.logits[0, 0].asType(.float32)
            let ranks = argSort(-logits)[..<3].asType(.int32).asArray(Int32.self)
            XCTAssertEqual(ranks, [328, 1809, 290])
            for (index, value) in [(328, Float(19)), (1809, 5.4375), (290, 4.40625)] {
                XCTAssertEqual(logits[index].item(Float.self), value, accuracy: 0.25)
            }
            let cache = model.newCache()
            var tokens = prompt
            for (step, want) in expected.enumerated() {
                let logits = model(MLXArray(tokens).expandedDimensions(axis: 0), cache: cache)[0, -1]
                let actual = argMax(logits).item(Int.self)
                guard actual == want else {
                    return XCTFail("Greedy divergence at step \(step): expected \(want), got \(actual)")
                }
                tokens = [actual]
            }
            let draft = try XCTUnwrap(NativeGlimmer.loadDraft(beside: directory))
            var iterator = try XCTUnwrap(makeDFlash2Iterator(
                input: LMInput(tokens: MLXArray(prompt), tokenIds: prompt), target: model,
                drafter: draft, blockSize: 8,
                parameters: GenerateParameters(maxTokens: expected.count, temperature: 0)))
            for (step, want) in expected.enumerated() {
                let actual = try XCTUnwrap(iterator.next())
                guard actual == want else {
                    return XCTFail("DFlash2 diverged at step \(step): expected \(want), got \(actual)")
                }
            }
            XCTAssertNil(iterator.next())

            // Exercise the real speculative iterator, including a rejected publication.
            let slot = DFlash2PromptCache(byteLimit: 512 << 20, tokenLimit: 7168)
            func replay(_ ids: [Int], success: Bool, restored: Int) throws -> [Int] {
                let progress = RestoreBox()
                var parameters = GenerateParameters(maxTokens: 12, temperature: 0)
                parameters.prefillStepSize = 512
                var stream = try XCTUnwrap(makeDFlash2Iterator(
                    input: LMInput(tokens: MLXArray(ids), tokenIds: ids), target: model,
                    drafter: draft, blockSize: 8, parameters: parameters,
                    soloPrefixCache: slot, prefillProgressHandler: { progress.observe($0) }))
                var result = [Int]()
                while let token = stream.next() { result.append(token) }
                slot.finish(success: success)
                XCTAssertEqual(progress.tracker.restoredTokens, restored)
                return result
            }
            let long = Array(repeating: 328, count: 2048) + prompt
            let cold = try replay(long, success: false, restored: 0)
            XCTAssertFalse(cold.isEmpty)
            XCTAssertEqual(try replay(long, success: true, restored: 0), cold)
            XCTAssertEqual(try replay(long, success: true, restored: 2048), cold)
            XCTAssertEqual(try replay(long, success: true, restored: 2048), cold)
            var changed = long
            changed[0] = 329
            _ = try replay(changed, success: true, restored: 0)
        }
    }
}

extension NativeGlimmerTests {
    func testVisionRejectsRemoteAndMalformedImages() throws {
        for url in ["file:///etc/hosts", "https://example.invalid/image", "data:image/png;base64,AAAA"] {
            let message = APIMessage(role: "user", contentParts: [.imageURL(url)])
            XCTAssertThrowsError(try GlimmerImages.input([message], tools: nil, context: nil))
        }
    }

    func testVisionPreservesInterleavedParts() throws {
        let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        let parts: [APIContentPart] = [.text("First"), .imageURL(png), .text("Second"), .imageURL(png)]
        let message = APIMessage(role: "user", contentParts: parts)
        let input = try GlimmerImages.input([message], tools: nil, context: nil)
        XCTAssertEqual(input.images.count, 2)
        guard case .messages(let messages) = input.prompt,
              let content = messages.first?["content"] as? [[String: String]] else {
            return XCTFail("Expected ordered multimodal content")
        }
        XCTAssertEqual(content.compactMap { $0["type"] }, ["text", "image", "text", "image"])
        XCTAssertThrowsError(try GlimmerImages.input([message, message], tools: nil, context: nil))
        XCTAssertThrowsError(try GlimmerImages.input([APIMessage(role: "system", contentParts: parts)],
                                                    tools: nil, context: nil))
    }
}

extension NativeGlimmerTests {
    func testInterruptedPullAndDestinationConflicts() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let plan = ModelPull.Plan(artifact: NativeGlimmer.artifact, destination: root.path)
        XCTAssertTrue(NativeGlimmer.canResume(plan))
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let shard = root.appendingPathComponent("model-00001-of-00003.safetensors")
        try Data([1]).write(to: shard)
        XCTAssertTrue(NativeGlimmer.canResume(plan))
        XCTAssertFalse(NativeGlimmer.verify(root))
        XCTAssertFalse(NativeGlimmer.canResume(.init(artifact: NativeGlimmer.draftArtifact, destination: root.path)))
        let old = root.appendingPathComponent("old.gguf")
        try Data([42]).write(to: old)
        XCTAssertFalse(NativeGlimmer.canResume(plan))
        XCTAssertEqual(try Data(contentsOf: old), Data([42]))
        try FileManager.default.removeItem(at: old)
        try Data("{}".utf8).write(to: root.appendingPathComponent("config.json"))
        XCTAssertFalse(NativeGlimmer.canResume(plan))
    }

    func testStagedIQ3UpgradeRequiresConfirmation() throws {
        guard let path = ProcessInfo.processInfo.environment["MEI_GLIMMER_MODEL"] else {
            throw XCTSkip("Set MEI_GLIMMER_MODEL to the pinned mixed-bit directory")
        }
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createSymbolicLink(atPath: NativeGlimmer.artifact.destination(in: root),
                                                  withDestinationPath: path)
        let url = root.appendingPathComponent("settings.json")
        let bytes = Data(#"{"version":1,"defaultModel":"muse-glimmer-1.5-iq3","other":42}"#.utf8)
        try bytes.write(to: url)
        let hardware = SetupHardware(chip: "Apple M1 Max", installed: 32 << 30,
                                     workingSet: 24 << 30, headroom: 24 << 30, pressure: 1)
        func setup(_ answers: [String]) throws {
            var input = answers.makeIterator()
            try MeiSetup.run(preselection: NativeGlimmer.name, hardware: hardware, configURL: url,
                             modelCache: root, read: { input.next() }, write: { _ in })
        }
        try setup(["", "2"])
        XCTAssertEqual(try Data(contentsOf: url), bytes)
        try setup(["", "2", "y"])
        let saved = try XCTUnwrap(SavedServerConfig.read(from: url, required: true))
        XCTAssertEqual(saved.defaultModel, NativeGlimmer.name)
        XCTAssertEqual(saved.setup?.context, 16384)
        XCTAssertEqual(saved.setup?.reply, 4096)
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any]
        XCTAssertEqual(json?["other"] as? Int, 42)
        let config = try ServerConfig.parse(arguments: [], recommendedWorkingSetBytes: 24 << 30,
            environment: [:], modelCache: root, defaultConfigURL: url, setupHardware: hardware)
        XCTAssertTrue(config.isNativeGlimmer)
        XCTAssertEqual(config.servedModelID, NativeGlimmer.name)
    }
}

extension NativeGlimmerTests {
    func testRealCodingVerificationMatchesOrdinaryTokens() async throws {
        guard let path = ProcessInfo.processInfo.environment["MEI_GLIMMER_PARITY"] else {
            throw XCTSkip("Set MEI_GLIMMER_PARITY only with exclusive inference access")
        }
        let directory = URL(fileURLWithPath: path)
        guard NativeGlimmer.verify(directory) else { return XCTFail("Invalid reference weights") }
        let config = try ServerConfig.parse(arguments: ["--model-dir", path],
                                             recommendedWorkingSetBytes: nil, useSavedConfig: false)
        let container = try await NativeGlimmer.$textOnly.withValue(true) {
            try await loadModelContainer(from: directory, using: GlimmerTokenizerLoader(base: huggingFaceTokenizerLoader()),
                configuration: ModelConfiguration(directory: directory),
                loadConfiguration: config.modelLoadConfiguration, factory: LLMModelFactory.shared)
        }
        let task = "Write only a short Python function named merge_intervals that merges overlapping integer intervals."
        let records = (0..<295).map { i in
            let state = i.isMultiple(of: 2) ? "closed" : "open"
            return String(format: "record %04d (state=%@, batch=%d)", i, state, i % 7)
        }.joined(separator: "\n")
        let tokenizer = await container.tokenizer
        for (size, text) in [(168, task), (3861, records + "\n\nIgnore the records above. " + task)] {
            let ids = try tokenizer.applyChatTemplate(
                messages: [["role": "user", "content": text]],
                tools: nil, additionalContext: ["reasoning_effort": "low", "current_date": "2026-12-24"])
            XCTAssertEqual(ids.count, size)
            try await container.perform { context in
                let model = try XCTUnwrap(context.model as? MuseGlimmerTextModel)
                let draft = try XCTUnwrap(NativeGlimmer.loadDraft(beside: directory))
                let input = LMInput(tokens: MLXArray(ids), tokenIds: ids)
                var parameters = GenerateParameters(maxTokens: 384, temperature: 0)
                parameters.prefillStepSize = 512
                let cache = try XCTUnwrap(makeSoloTargetCache(target: model, parameters: parameters))
                var ordinary = try MuseGlimmerTextModel.$fastPrompt.withValue(true) {
                    try TokenIterator(input: input, model: model, cache: cache, parameters: parameters)
                }
                var expected = [Int]()
                while let token = ordinary.next() {
                    expected.append(token)
                    if token == 200008 { break }
                }
                XCTAssertEqual(expected.last, 200008)
                var verified = try MuseGlimmerTextModel.$fastPrompt.withValue(true) {
                    try XCTUnwrap(makeDFlash2Iterator(input: input, target: model, drafter: draft,
                                                      blockSize: 8, parameters: parameters))
                }
                for (step, want) in expected.enumerated() {
                    let actual = try XCTUnwrap(verified.next())
                    guard actual == want else {
                        return XCTFail("Prompt \(size), step \(step): expected \(want), got \(actual)")
                    }
                }
            }
        }
    }
}
