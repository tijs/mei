import Foundation
import XCTest
@testable import MeiCore

final class SavedServerConfigTests: XCTestCase {
    func testStandardLineupRejectsRetiredSelections() throws {
        let standard = SetupProfile.all.map(\.name)
        XCTAssertEqual(standard, [
            "groot-19b-a3b-text", "gemma-4-e4b-4bit", "inkling-2-mini-mei-q4",
            "qwen4-35b-a3b-text", "majorana-1", "muse-glimmer-1.5-iq3",
        ])
        XCTAssertEqual(ModelPull.names, standard)
        for name in standard { XCTAssertNotNil(ModelPull.Artifact.named(name)) }
        for name in ["inkling-2-mini-2bit", "qwen4-35b-a3b-jang4m-text", "ornith-1.5-35b-a3b", "qwen3.6-35b-a3b", "qwen3.6-35b-a3b-text"] {
            XCTAssertNil(SetupProfile.named(name))
            XCTAssertNil(ModelPull.Artifact.named(name))
            XCTAssertNil(ModelTuningRegistry.named(name))
            try withFixture { root, url in
                try JSONSerialization.data(withJSONObject: ["version": 1, "defaultModel": name]).write(to: url)
                XCTAssertThrowsError(try parse([], root: root, configURL: url)) {
                    XCTAssertTrue($0.localizedDescription.contains("mei setup"))
                }
            }
        }
    }

    func testRecommendationUsesInstalledMemoryAndCurrentHeadroomIndependently() throws {
        let gemma = try XCTUnwrap(SetupProfile.all.first { $0.name == "gemma-4-e4b-4bit" })
        let inkling = try XCTUnwrap(SetupProfile.all.first { $0.name == ModelPull.inklingQ4Name })
        let groot = try XCTUnwrap(SetupProfile.all.first { $0.name == "groot-19b-a3b-text" })
        let sixteen = SetupHardware(chip: "Apple M1", installed: 16 << 30,
                                    workingSet: 10 << 30, headroom: 8 << 30, pressure: 1)
        XCTAssertEqual(gemma.window(on: sixteen)?.context, 8192)
        XCTAssertNil(inkling.window(on: sixteen))
        XCTAssertNil(groot.window(on: sixteen))
        let sufficient = SetupHardware(chip: "Apple M1", installed: 16 << 30,
                                        workingSet: 11 << 30, headroom: 11 << 30, pressure: 1)
        XCTAssertEqual(SetupProfile.all.filter { $0.recommendedWindow(on: sufficient) != nil }.map(\.name), [gemma.name])
        let busy = SetupHardware(chip: "Apple M1", installed: 16 << 30,
                                 workingSet: 10 << 30, headroom: 5 << 30, pressure: 1)
        XCTAssertNil(gemma.window(on: busy))
        let alternate = SetupProfile(name: gemma.name, description: "", memoryTier: 16 << 30,
            context: 8192, measuredFootprint: 6 << 30, shorter: .init(context: 4096, footprint: 4 << 30))
        XCTAssertEqual(alternate.window(on: busy)?.context, 4096)
        XCTAssertNil(alternate.window(on: SetupHardware(chip: "Apple M1", installed: 16 << 30,
                                                        workingSet: 10 << 30, headroom: 8 << 30, pressure: 2)))
    }

    func testMajoranaSetupExplainsRecommendationOnSixteenGB() throws {
        try withFixture { root, configURL in
            let original = try Data(contentsOf: configURL)
            for free in [5, 11] {
                let hardware = SetupHardware(chip: "Apple M4", installed: 16 << 30,
                                             workingSet: 11 << 30, headroom: free << 30, pressure: 1)
                var output = [String]()
                try MeiSetup.run(preselection: Majorana.name, hardware: hardware, configURL: configURL,
                                 modelCache: root, read: { "q" }, write: { output.append($0) })
                XCTAssertTrue(output.contains { $0.contains("32 GB or more for Majorana") })
                XCTAssertFalse(output.contains { $0.contains(Majorana.name) })
                XCTAssertEqual(try Data(contentsOf: configURL), original)
            }
        }
    }

    func testSetupConfirmationPersistsSelectionAndUnrelatedKeys() throws {
        try withFixture { root, configURL in
            let artifact = try XCTUnwrap(ModelPull.Artifact.named("groot-19b-a3b-text"))
            let directory = URL(fileURLWithPath: artifact.destination(in: root))
            let metadata = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
                .appendingPathComponent("Fixtures/AutomaticModelSettings/groot-19b-a3b-text")
            for name in ModelTuningIdentity.files {
                try Data(contentsOf: metadata.appendingPathComponent(name))
                    .write(to: directory.appendingPathComponent(name))
            }
            let shard = directory.appendingPathComponent("model.safetensors")
            try Data(repeating: 0, count: 16).write(to: shard)
            let original = Data(#"{"version":1,"defaultModel":"qwen3.6-35b-a3b-text","other":{"keep":true}}"#.utf8)
            try original.write(to: configURL)
            let hardware = SetupHardware(chip: "Apple M1 Max", installed: 32 << 30,
                                         workingSet: 24 << 30, headroom: 24 << 30, pressure: 1)

            var answers = ["", "2"].makeIterator()
            try MeiSetup.run(preselection: artifact.name, hardware: hardware, configURL: configURL,
                             modelCache: root, read: { answers.next() }, write: { _ in })
            XCTAssertEqual(try Data(contentsOf: configURL), original)

            answers = ["", "2", "y"].makeIterator()
            try MeiSetup.run(preselection: artifact.name, hardware: hardware, configURL: configURL,
                             modelCache: root, read: { answers.next() }, write: { _ in })
            let saved = try XCTUnwrap(SavedServerConfig.read(from: configURL, required: true))
            XCTAssertEqual(saved.defaultModel, artifact.name)
            XCTAssertEqual(saved.setup?.usage, .coding)
            XCTAssertEqual(saved.setup?.context, 8192)
            XCTAssertEqual(saved.setup?.reply, 2048)
            for args in [[], ["--model", artifact.name]] {
                let launch = try ServerConfig.parse(arguments: args, recommendedWorkingSetBytes: 24 << 30,
                    environment: [:], modelCache: root, defaultConfigURL: configURL, setupHardware: hardware)
                XCTAssertEqual(launch.modelTuning?.name, artifact.name)
                XCTAssertTrue(launch.cacheLimitExplicit)
                XCTAssertEqual(launch.cacheLimitBytes, 128 << 20)
            }
            let busy = SetupHardware(chip: hardware.chip, installed: hardware.installed,
                                     workingSet: hardware.workingSet, headroom: 15 << 30, pressure: 1)
            XCTAssertThrowsError(try ServerConfig.parse(arguments: [], recommendedWorkingSetBytes: 24 << 30,
                environment: [:], modelCache: root, defaultConfigURL: configURL, setupHardware: busy)) { error in
                XCTAssertTrue(String(describing: error).contains("available memory"))
            }
            let object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: configURL)) as? [String: Any])
            XCTAssertEqual((object["other"] as? [String: Bool])?["keep"], true)

            let prior = try Data(contentsOf: configURL)
            answers = ["", "2", "y"].makeIterator()
            var promptCount = 0
            XCTAssertThrowsError(try MeiSetup.run(preselection: artifact.name, hardware: hardware, configURL: configURL,
                modelCache: root, read: {
                    promptCount += 1
                    if promptCount == 3 { try? Data(repeating: 1, count: 16).write(to: shard, options: .atomic) }
                    return answers.next()
                }, write: { _ in })) {
                XCTAssertTrue($0.localizedDescription.contains("model files changed"))
            }
            XCTAssertEqual(try Data(contentsOf: configURL), prior)
        }
    }

    func testSetupPreselectsQ4ForSavedOriginalInkling() throws {
        try withFixture { root, configURL in
            try Data(#"{"version":1,"defaultModel":"inkling-2-mini"}"#.utf8).write(to: configURL)
            let hardware = SetupHardware(chip: "Apple M1 Max", installed: 32 << 30,
                                         workingSet: 24 << 30, headroom: 24 << 30, pressure: 1)
            var output: [String] = []
            try MeiSetup.run(preselection: nil, hardware: hardware, configURL: configURL,
                             modelCache: root, read: { "q" }, write: { output.append($0) })
            let q4 = try XCTUnwrap(output.first { $0.contains(". inkling-2-mini-mei-q4") })
            let number = String(q4.prefix { $0.isNumber })
            XCTAssertTrue(output.contains("Enter a number [\(number)] or q to quit."))
            XCTAssertFalse(output.contains { $0.contains(". inkling-2-mini\n") })
        }
    }

    func testSavedDefaultUsesNamedLaunchAndExplicitFlags() throws {
        try withFixture { root, configURL in
            let config = try parse([], root: root, configURL: configURL)
            XCTAssertEqual(config.servedModelID, "groot-19b-a3b-text")
            XCTAssertEqual(config.modelDirectory,
                           ModelPull.Artifact.named("groot-19b-a3b-text")?.destination(in: root))

            let override = try parse(["--port", "9012", "--context-cap", "4096"],
                                     root: root, configURL: configURL)
            XCTAssertEqual(override.servedModelID, config.servedModelID)
            XCTAssertEqual(override.port, 9012)
            XCTAssertEqual(override.contextCap, 4096)

            try Data(#"{"version":1,"defaultModel":"retired"}"#.utf8).write(to: configURL)
            let explicit = try parse(
                ["--config", configURL.path, "--model", "groot-19b-a3b-text"],
                root: root, configURL: root.appendingPathComponent("unused.json"))
            XCTAssertEqual(explicit.servedModelID, "groot-19b-a3b-text")
        }
    }

    func testAbsentInvalidAndMissingCheckpointConfig() throws {
        try withFixture { root, configURL in
            let absent = root.appendingPathComponent("absent.json")
            XCTAssertThrowsError(try parse([], root: root, configURL: absent)) {
                guard case ConfigError.missingRequired = $0 else { return XCTFail("\($0)") }
            }
            XCTAssertThrowsError(try parse(["--config", absent.path], root: root, configURL: configURL)) {
                XCTAssertTrue($0.localizedDescription.contains(absent.path))
            }
            try Data(#"{"version":2,"defaultModel":"groot-19b-a3b-text"}"#.utf8).write(to: configURL)
            XCTAssertThrowsError(try parse([], root: root, configURL: configURL)) {
                XCTAssertTrue($0.localizedDescription.contains("unsupported Mei config version 2"))
            }
            try Data(#"{"version":1,"defaultModel":"inkling-2-mini"}"#.utf8).write(to: configURL)
            XCTAssertThrowsError(try parse([], root: root, configURL: configURL)) {
                XCTAssertTrue($0.localizedDescription.contains("mei pull inkling-2-mini-mei-q4"))
            }
            try Data("{".utf8).write(to: configURL)
            XCTAssertThrowsError(try parse([], root: root, configURL: configURL))
            let local = try parse(["--model-dir", root.path], root: root, configURL: configURL)
            XCTAssertEqual(local.modelDirectory, root.path)
        }
    }

    private func parse(_ args: [String], root: URL, configURL: URL) throws -> ServerConfig {
        try ServerConfig.parse(arguments: args, recommendedWorkingSetBytes: nil,
                               environment: [:], modelCache: root, defaultConfigURL: configURL)
    }

    private func withFixture(_ body: (URL, URL) throws -> Void) throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: root) }
        let configURL = root.appendingPathComponent("mei.json")
        try Data(#"{"version":1,"defaultModel":"groot-19b-a3b-text"}"#.utf8).write(to: configURL)
        do {
            let name = "groot-19b-a3b-text"
            let artifact = try XCTUnwrap(ModelPull.Artifact.named(name))
            let directory = URL(fileURLWithPath: artifact.destination(in: root))
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
            try Data("{}".utf8).write(to: directory.appendingPathComponent("config.json"))
        }
        try body(root, configURL)
    }
}
