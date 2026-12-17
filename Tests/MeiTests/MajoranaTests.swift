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
        XCTAssertEqual(try Majorana.checksum(input), expected)
        try input.close()
        XCTAssertThrowsError(try Majorana.checksum(input))
    }

    func testPinnedDownloadAndMemoryAdmission() throws {
        let artifact = try XCTUnwrap(ModelPull.Artifact.named("majorana-1"))
        XCTAssertEqual(artifact.includedFiles, ["Majorana-1.gguf"])
        XCTAssertEqual(artifact.revision, "7da69d7a02d071572d62d180af196205fa15861b")
        let profile = try XCTUnwrap(SetupProfile.named(artifact.name))
        for (installed, free, pressure, fits) in [(16, 9, 1, true), (8, 8, 1, false),
                                                  (16, 8, 1, false), (16, 11, 2, false)] {
            let hardware = SetupHardware(chip: "Apple M1", installed: UInt64(installed) << 30,
                workingSet: 11 << 30, headroom: free << 30, pressure: Int32(pressure))
            XCTAssertEqual(profile.window(on: hardware) != nil, fits)
        }
    }

    func testHelperHasShortResidencyWindowAndOnlyInheritsAllowedValues() {
        let setting = "GGML_METAL_RESIDENCY_KEEP_ALIVE_S"
        XCTAssertEqual(Majorana.environment([:]), [setting + "=5"])
        let parent = ["LANG": "nl_NL.UTF-8", "HOME": "/tmp/test home", "TMPDIR": "/tmp/work",
                      "HF_TOKEN": "unused", "GGML_METAL_NO_RESIDENCY": "1", setting: "180"]
        XCTAssertEqual(Majorana.environment(parent),
                       ["HOME=/tmp/test home", "TMPDIR=/tmp/work", "LANG=nl_NL.UTF-8", setting + "=5"])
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
        try SavedServerConfig.save(model: Majorana.name, selection: .init(usage: .chat,
            context: 4096, reply: 1024, checkpoint: Majorana.digest), to: url) {}
        let saved = try parse([])
        XCTAssertTrue(saved.isMajorana)
        XCTAssertEqual(saved.contextCap, 4096)
        XCTAssertEqual(saved.servedModelID, Majorana.name)
        let explicit = try parse(["--model-dir", model.path, "--port", "8031", "--max-tokens", "700"])
        XCTAssertEqual(explicit.contextCap, 8192)
        XCTAssertEqual(explicit.maxTokensDefault, 700)
        for config in [saved, explicit] {
            let launch = Majorana.arguments(config)
            let index = try XCTUnwrap(launch.firstIndex(of: "--poll"))
            XCTAssertEqual(launch.dropFirst(index + 1).first, "0")
            XCTAssertEqual(launch.filter { $0 == "--poll" }.count, 1)
            XCTAssertFalse(launch.contains("--threads-batch"))
        }
        XCTAssertThrowsError(try parse(["--model", Majorana.name, "--poll", "50"]))
        let args = Majorana.arguments(explicit)
        for option in ["--offline", "--no-webui", "--no-slots", "--no-cache-prompt",
                       "--cors-origins", "localhost", "--no-ui-mcp-proxy", "8031", "700"] {
            XCTAssertTrue(args.contains(option))
        }
        for args in [["--host", "0.0.0.0"], ["--port", "0"], ["--context-cap", "8193"],
                     ["--max-tokens", "4096"], ["--cache-mode", "auto"], ["--served-model-id", "a,b"]] {
            XCTAssertThrowsError(try parse(args))
        }
    }
}
