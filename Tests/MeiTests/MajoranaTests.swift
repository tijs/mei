import CryptoKit
import Foundation
import XCTest
@testable import MeiCore

final class MajoranaTests: XCTestCase {
    func testChecksumIncludesPartialLastChunkAndPropagatesReadErrors() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let data = Data(repeating: 0x37, count: 4 << 20) + Data([0, 1, 255])
        try data.write(to: url, options: .withoutOverwriting)
        defer { try? FileManager.default.removeItem(at: url) }
        let input = try FileHandle(forReadingFrom: url)
        let expected = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        XCTAssertEqual(try ModelArtifactCheck.checksum(input), expected)
        try input.close()
        XCTAssertThrowsError(try ModelArtifactCheck.checksum(input))
    }

    func testPinnedDownloadAndMemoryAdmission() throws {
        let artifact = try XCTUnwrap(ModelPull.Artifact.named("majorana-1"))
        XCTAssertEqual(artifact.includedFiles, ["Majorana-1.gguf"])
        XCTAssertEqual(artifact.revision, "f095a0ed9367811a7e8aa705a7956d3563746369")
        let profile = try XCTUnwrap(SetupProfile.named(artifact.name))
        for (installed, free, pressure, fits) in [(16, 9, 1, true), (32, 9, 1, true), (32, 8, 1, false), (8, 8, 1, false),
                                                  (16, 8, 1, false), (16, 11, 2, false)] {
            let hardware = SetupHardware(chip: "Apple M1", installed: UInt64(installed) << 30,
                workingSet: 11 << 30, headroom: free << 30, pressure: Int32(pressure))
            XCTAssertEqual(profile.window(on: hardware) != nil, fits)
            XCTAssertEqual(profile.recommendedWindow(on: hardware) != nil, installed >= 32 && fits)
        }
    }

    func testRejectsTruncatedDirectoryAndInvalidEmbeddingOffsets() {
        XCTAssertThrowsError(try Directory(Data("GGUF".utf8)))
        XCTAssertThrowsError(try Embedding.validate(word: 57_668_400, index: 0, bits: 1, table: 0))
        XCTAssertThrowsError(try Embedding.validate(word: 0, index: 3, bits: 2, table: 381))
    }

    func testSetupAndAdmissionUseMeasuredWindows() throws {
        let profile = try XCTUnwrap(SetupProfile.named(Majorana.name))
        func ceiling(_ installed: Int, _ free: Int) -> Int? {
            profile.window(on: SetupHardware(chip: "Apple M1 Max", installed: UInt64(installed) << 30,
                workingSet: 24 << 30, headroom: free << 30, pressure: 1))?.context
        }
        XCTAssertEqual(ceiling(16, 11), 8192)
        XCTAssertEqual(ceiling(32, 9), 8192)
        XCTAssertEqual(ceiling(32, 10), 32_768)
        XCTAssertEqual(SetupUsage.chat.requested(for: profile).context, 8192)
        XCTAssertEqual(SetupUsage.coding.requested(for: profile).context, 16_384)
        XCTAssertEqual(SetupUsage.documents.requested(for: profile).context, 32_768)

        let budget = ContextProfile.majorana
        var reservations = ContextReservations()
        let id = UUID()
        let room = ContextHeadroom(bytes: budget.workspace + budget.bytesPerToken * 16_384, pressure: 1)
        func available(_ sample: ContextHeadroom) -> Int {
            reservations.available(cap: budget.autoLimit, profile: budget, headroom: sample)
        }
        XCTAssertEqual(available(room), 16_384)
        XCTAssertEqual(available(.init(bytes: nil, pressure: 1)), 8192)
        XCTAssertEqual(available(.init(bytes: nil, pressure: 2)), 0)
        XCTAssertThrowsError(try reservations.admit(id: id, cap: budget.autoLimit,
            prompt: 16_000, requested: 385, profile: budget, headroom: room))
        XCTAssertTrue(reservations.isIdle)
        XCTAssertEqual(try reservations.admit(id: id, cap: budget.autoLimit,
            prompt: 16_000, requested: 384, profile: budget, headroom: room), 384)
        XCTAssertEqual(available(room), 0)
        reservations.release(id)
        XCTAssertEqual(available(room), 16_384)
        XCTAssertEqual(try ContextReservations.replyLimit(prompt: 32_767, requested: 100, cap: 32_768), 1)
        XCTAssertThrowsError(try ContextReservations.replyLimit(prompt: 32_768, requested: 1, cap: 32_768))
    }

    func testSetupKeepsAutomaticCeilingAcrossTemporaryMemoryShortage() throws {
        guard let path = ProcessInfo.processInfo.environment["MAJORANA_MODEL_DIR"] else {
            throw XCTSkip("Set MAJORANA_MODEL_DIR to the pinned Majorana 1 bundle")
        }
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("config.json")
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent(Majorana.name),
                                                   withDestinationURL: URL(fileURLWithPath: path))
        try SavedServerConfig.save(model: Majorana.name, selection: .init(
            usage: .documents, context: 8192, reply: 1024,
            checkpoint: Majorana.checkpoint(in: URL(fileURLWithPath: path))), to: url) {}
        let hardware = SetupHardware(chip: "Apple M1 Max", installed: 32 << 30,
                                     workingSet: 24 << 30, headroom: 9 << 30, pressure: 1)
        var answers = ["", "", "y"].makeIterator()
        var output = [String]()
        try MeiSetup.run(preselection: nil, hardware: hardware, configURL: url, modelCache: root,
                         read: { answers.next() }, write: { output.append($0) })
        let config = try ServerConfig.parse(arguments: [], modelCache: root, defaultConfigURL: url)
        XCTAssertTrue(config.automaticContext)
        XCTAssertEqual(config.contextCap, 32_768)
        XCTAssertEqual(config.maxTokensDefault, 2048)
        XCTAssertTrue(output.contains { $0.contains("8192") && $0.contains("right now") })
        XCTAssertTrue(output.contains { $0.contains("Total window: 32768") })
    }

    func testSavedAndExplicitLaunch() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = root.appendingPathComponent(Majorana.name)
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("config.json")
        func parse(_ args: [String]) throws -> ServerConfig {
            try ServerConfig.parse(arguments: args, modelCache: root, defaultConfigURL: url)
        }
        XCTAssertThrowsError(try parse(["--model", Majorana.name]))
        try Data("truncated".utf8).write(to: model.appendingPathComponent(Majorana.file))
        XCTAssertFalse(Majorana.recognizes(model))
        XCTAssertFalse(Majorana.artifact.hasDownloadPayload(in: model))
        var request = ServerConfig(modelDirectory: model.path, servedModelID: Majorana.name)
        request.temperature = 0
        let plan = try ResolvedServingPlan(requested: request)
        XCTAssertTrue(plan.config.isMajorana)
        XCTAssertTrue(plan.config.automaticContext)
        XCTAssertEqual(plan.config.contextCap, 32_768)
        request.contextCap = 16_384
        let fixed = try ResolvedServingPlan(requested: request)
        XCTAssertFalse(fixed.config.automaticContext)
        XCTAssertEqual(fixed.config.contextCap, 16_384)
        XCTAssertEqual(plan.config.temperature, 0)
        XCTAssertEqual(plan.config.topK, 64)
        try SavedServerConfig.save(model: Majorana.name, selection: .init(usage: .chat,
            context: 4096, reply: 1024, checkpoint: Majorana.digest), to: url) {}
        let saved = try parse([])
        XCTAssertTrue(saved.isMajorana)
        let uncached = try parse(["--cache-mode", "off"])
        XCTAssertFalse(uncached.cacheReuse)
        XCTAssertEqual(uncached.effectiveCacheMode, .off)
        XCTAssertEqual(try ResolvedServingPlan(requested: uncached).config.effectiveCacheMode, .off)
        XCTAssertEqual(try parse(["--cache-mode", "memory"]).effectiveCacheMode, .memory)
        XCTAssertThrowsError(try parse(["--cache-mode", "disk"]))
        XCTAssertThrowsError(try parse(["--cache-mode"]))
        XCTAssertEqual(saved.contextCap, 4096)
        XCTAssertEqual(saved.servedModelID, Majorana.name)
        let explicit = try parse(["--model-dir", model.path, "--port", "8031", "--max-tokens", "700"])
        XCTAssertTrue(explicit.automaticContext)
        XCTAssertEqual(explicit.contextCap, 32_768)
        XCTAssertFalse(saved.automaticContext)
        let auto = try parse(["--context-cap", "auto"])
        XCTAssertTrue(auto.automaticContext)
        XCTAssertEqual(auto.contextCap, 32_768)
        let numeric = try parse(["--context-cap", "16384"])
        XCTAssertFalse(numeric.automaticContext)
        XCTAssertEqual(numeric.contextCap, 16_384)
        XCTAssertEqual(explicit.maxTokensDefault, 700)
        for config in [saved, explicit] {
            XCTAssertTrue(config.isMajorana)
            XCTAssertEqual(config.effectiveCacheMode, .memory)
            XCTAssertEqual(config.prefillStepSize, 256)
            XCTAssertTrue(config.cacheLimitExplicit)
            XCTAssertEqual(config.cacheLimitBytes, 64 << 20)
        }
        try SavedServerConfig.save(model: Majorana.name, selection: .init(usage: .coding,
            context: 16_384, reply: 4096, checkpoint: Majorana.digest, automaticContext: true), to: url) {}
        let coding = try parse([])
        XCTAssertTrue(coding.automaticContext)
        XCTAssertEqual(coding.contextCap, 16_384)
        XCTAssertEqual(coding.maxTokensDefault, 4096)
        XCTAssertEqual(try parse(["--context-cap", "auto"]).contextCap, 32_768)
        try SavedServerConfig.save(model: Majorana.name, selection: .init(usage: .chat,
            context: 4096, reply: 1024, checkpoint: Majorana.digest), to: url) {}
        XCTAssertFalse(try parse([]).automaticContext)
        XCTAssertNil(saved.reasoningEffort)
        XCTAssertNil(explicit.reasoningEffort)
        for level in ["none", "minimal", "low", "medium", "high", "xhigh", "max"] {
            XCTAssertEqual(try parse(["--reasoning-effort", level]).reasoningEffort, level)
        }
        let low = try parse(["--model-dir", model.path, "--reasoning-effort", "low"])
        XCTAssertEqual(try ResolvedServingPlan(requested: low).config.reasoningEffort, "low")
        XCTAssertThrowsError(try parse(["--reasoning-effort", "off"]))
        XCTAssertEqual(explicit.port, 8031)
        XCTAssertThrowsError(try parse(["--model", Majorana.name, "--poll", "50"]))
        for args in [["--host", "0.0.0.0"], ["--port", "0"], ["--context-cap", "32769"],
                     ["--max-tokens", "4096"], ["--cache-mode", "auto"], ["--served-model-id", "a,b"]] {
            XCTAssertThrowsError(try parse(args))
        }
    }
}

extension MajoranaTests {
    func testNativeMarkerRoutesButCannotAdmitPartialOrMixedBundles() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = root.appendingPathComponent(Majorana.name)
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("config")
        let weights = model.appendingPathComponent(MajoranaBundle.file)
        try Data("{}".utf8).write(to: model.appendingPathComponent("config.json"))
        try Data("unrelated safetensors".utf8).write(to: weights)
        XCTAssertFalse(Majorana.isBundle(model))
        let truncated = Data(repeating: 0, count: 8) + Data(MajoranaBundle.prefix.utf8)
        try truncated.write(to: weights)
        XCTAssertTrue(Majorana.isBundle(model))
        XCTAssertFalse(Majorana.recognizes(model))
        XCTAssertFalse(Majorana.artifact.hasDownloadPayload(in: model))
        XCTAssertThrowsError(try Directory(safetensors: truncated))
        XCTAssertThrowsError(try MajoranaBundle.open(model))
        for args in [["--model", Majorana.name], ["--model-dir", model.path]] {
            let config = try ServerConfig.parse(arguments: args, modelCache: root, defaultConfigURL: url)
            XCTAssertTrue(config.isMajorana)
        }
        try SavedServerConfig.save(model: Majorana.name, selection: .init(usage: .chat,
            context: 4096, reply: 1024, checkpoint: Majorana.digest), to: url) {}
        XCTAssertThrowsError(try ServerConfig.parse(arguments: [], modelCache: root, defaultConfigURL: url))
    }
}

extension MajoranaTests {
    func testPullSeparatesFormatsEvenBeforeTheNativeHeaderIsComplete() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = root.appendingPathComponent(Majorana.name)
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        func conflicts(_ profile: String) -> Bool {
            ModelPull.conflictsWithMajorana(profile: profile, directory: model)
        }
        let legacy = model.appendingPathComponent(Majorana.file)
        let weights = model.appendingPathComponent(MajoranaBundle.file)
        let config = model.appendingPathComponent("config.json")
        XCTAssertFalse(conflicts(Majorana.name))
        try Data("{}".utf8).write(to: config)
        XCTAssertTrue(conflicts(Majorana.name))
        XCTAssertFalse(conflicts(ModelPull.inklingQ4Name))
        try FileManager.default.removeItem(at: config)
        try Data([0]).write(to: weights)
        XCTAssertFalse(MajoranaBundle.hasMarker(model))
        XCTAssertTrue(conflicts(Majorana.name))
        try (Data(repeating: 0, count: 8) + Data(MajoranaBundle.prefix.utf8)).write(to: weights)
        for profile in ModelPull.names { XCTAssertTrue(conflicts(profile)) }
        try Data("partial".utf8).write(to: legacy)
        XCTAssertTrue(Majorana.hasMixedFormats(model))
        XCTAssertFalse(Majorana.recognizes(model))
        for args in [["--model", Majorana.name], ["--model-dir", model.path]] {
            XCTAssertThrowsError(try ServerConfig.parse(arguments: args, modelCache: root,
                defaultConfigURL: root.appendingPathComponent("unused")))
        }
        try FileManager.default.removeItem(at: weights)
        XCTAssertFalse(conflicts(Majorana.name))
        XCTAssertTrue(Majorana.isBundle(model))
        for profile in ModelPull.names where profile != Majorana.name {
            XCTAssertTrue(conflicts(profile))
        }
    }
}

extension MajoranaTests {
    func testSetupDefersChecksumButRejectsSameSizeDamageBeforeSaving() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = root.appendingPathComponent(Majorana.name)
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        guard try root.resourceValues(forKeys: [.volumeSupportsSparseFilesKey]).volumeSupportsSparseFiles == true else {
            throw XCTSkip("This test needs sparse files")
        }
        let weights = model.appendingPathComponent(MajoranaBundle.file)
        try (Data(repeating: 0, count: 8) + Data(MajoranaBundle.prefix.utf8)).write(to: weights)
        func resize(_ url: URL, to size: Int) throws {
            let handle = try FileHandle(forWritingTo: url)
            defer { try? handle.close() }
            try handle.truncate(atOffset: UInt64(size))
        }
        try resize(weights, to: MajoranaBundle.length)
        XCTAssertFalse(Majorana.hasSetupFiles(model))
        for (name, size, _) in MajoranaBundle.sidecars {
            let sidecar = model.appendingPathComponent(name)
            try Data().write(to: sidecar)
            try resize(sidecar, to: size)
        }
        XCTAssertTrue(Majorana.hasSetupFiles(model))
        let config = root.appendingPathComponent("settings.json")
        try SavedServerConfig.save(model: ModelPull.inklingQ4Name, selection: .init(
            usage: .chat, context: 4096, reply: 1024, checkpoint: "existing"), to: config) {}
        let original = try Data(contentsOf: config)
        let hardware = SetupHardware(chip: "Apple M1 Max", installed: 32 << 30,
                                     workingSet: 24 << 30, headroom: 9 << 30, pressure: 1)
        var output = [String]()
        func run(_ responses: [String]) throws {
            var answers = responses.makeIterator()
            try MeiSetup.run(preselection: Majorana.name, hardware: hardware, configURL: config,
                             modelCache: root, read: { answers.next() }, write: { output.append($0) })
        }
        try run(["", "", "q"])
        XCTAssertTrue(output.contains { $0.contains("Save these settings?") })
        XCTAssertFalse(output.contains { $0.contains("Checking the Majorana") })
        XCTAssertEqual(try Data(contentsOf: config), original)
        output.removeAll()
        XCTAssertThrowsError(try run(["", "", "b", "", "", "y"])) { error in
            XCTAssertTrue(String(describing: error).contains("Majorana verification failed"))
        }
        XCTAssertEqual(output.filter { $0.contains("Checking the Majorana") }.count, 1)
        XCTAssertEqual(try Data(contentsOf: config), original)
    }
}

extension MajoranaTests {
    func testSavedFormatSurvivesExplicitMigrationPreviewAndRejectsReplacement() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let legacy = root.appendingPathComponent("original")
        let native = root.appendingPathComponent("converted")
        let selected = root.appendingPathComponent(Majorana.name)
        let settings = root.appendingPathComponent("settings.json")
        try fm.createDirectory(at: legacy, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }
        try fm.createDirectory(at: native, withIntermediateDirectories: false)
        try Data("partial".utf8).write(to: legacy.appendingPathComponent(Majorana.file))
        let header = Data(repeating: 0, count: 8) + Data(MajoranaBundle.prefix.utf8)
        try header.write(to: native.appendingPathComponent(MajoranaBundle.file))
        func parse(_ args: [String] = []) throws -> ServerConfig {
            try ServerConfig.parse(arguments: args, modelCache: root, defaultConfigURL: settings)
        }
        try fm.createSymbolicLink(at: selected, withDestinationURL: legacy)
        try SavedServerConfig.save(model: Majorana.name, selection: .init(
            usage: .chat, context: 8192, reply: 1024, checkpoint: Majorana.digest), to: settings) {}
        let original = try Data(contentsOf: settings)
        let initial = try ResolvedServingPlan(requested: parse()).config
        let pinned = try XCTUnwrap(initial.majoranaFormat)
        XCTAssertEqual(pinned, .legacy)
        let preview = try parse(["--model-dir", native.path, "--served-model-id", Majorana.name])
        XCTAssertEqual(preview.majoranaFormat, .native)
        XCTAssertEqual(preview.servedModelID, Majorana.name)
        try fm.removeItem(at: selected)
        try fm.createSymbolicLink(at: selected, withDestinationURL: native)
        XCTAssertThrowsError(try pinned.validateSelection(in: selected))
        XCTAssertThrowsError(try parse())
        try fm.removeItem(at: selected)
        try fm.createSymbolicLink(at: selected, withDestinationURL: legacy)
        XCTAssertNoThrow(try pinned.validateSelection(in: selected))
        XCTAssertThrowsError(try Majorana.Format.native.validateSelection(in: selected))
        XCTAssertEqual(try parse().contextCap, 8192)
        XCTAssertEqual(try Data(contentsOf: settings), original)
    }
}
