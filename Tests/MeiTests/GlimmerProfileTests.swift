import Foundation
import XCTest
@testable import MeiCore

final class GlimmerProfileTests: XCTestCase {
    func testSavedGlimmerLaunchUsesBothFilesAndDFlash2() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let modelCache = root.appendingPathComponent("models")
        let configURL = root.appendingPathComponent("config.json")
        let directory = URL(fileURLWithPath: GlimmerProfile.artifact.destination(in: modelCache))
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        guard try root.resourceValues(forKeys: [.volumeSupportsSparseFilesKey]).volumeSupportsSparseFiles == true else {
            throw XCTSkip("This test needs sparse files")
        }

        let target = directory.appendingPathComponent(GlimmerProfile.target)
        let draft = directory.appendingPathComponent(GlimmerProfile.drafter)
        try makeSparseFile(target, bytes: 11_285_113_248)
        try makeSparseFile(draft, bytes: 1_883_980_192)
        let checkpoint = try XCTUnwrap(GlimmerProfile.checkpoint(in: directory))
        // Unit fixture for the saved launch. Setup's SHA verification uses
        // the pinned weights, not these sparse stand-ins.
        try SavedServerConfig.save(model: GlimmerProfile.name,
            selection: .init(usage: .coding, context: 16_384, reply: 4096, checkpoint: checkpoint),
            to: configURL) {}

        func launch(_ arguments: [String], backend: Bool = true) throws -> [String]? {
            try GlimmerProfile.launchArguments(arguments, modelCache: modelCache, configURL: configURL,
                physicalMemory: 32 << 30, backendAvailable: { backend })
        }

        let options = try XCTUnwrap(launch(["--port", "18026"]))
        func value(_ option: String) throws -> String {
            options[try XCTUnwrap(options.firstIndex(of: option)) + 1]
        }
        XCTAssertEqual(try value("--model"), target.resolvingSymlinksInPath().path)
        XCTAssertEqual(try value("--spec-draft-model"), draft.resolvingSymlinksInPath().path)
        XCTAssertEqual(try value("--spec-type"), "draft-dflash2")
        XCTAssertEqual(try value("--spec-draft-n-max"), "8")
        XCTAssertEqual(try value("--reasoning-effort"), "low")
        XCTAssertEqual(try value("--ctx-size"), "16384")
        XCTAssertEqual(try value("--n-predict"), "4096")
        XCTAssertEqual(try value("--port"), "18026")
        XCTAssertNil(try launch(["--model-dir", "/tmp/native"]))
        XCTAssertNil(try launch(["--model", Majorana.name]))
        XCTAssertThrowsError(try launch([], backend: false))
        try FileManager.default.removeItem(at: draft)
        XCTAssertThrowsError(try launch([]))
    }

    func testGlimmerSetupUsesQualifiedMemoryAndCodingWindow() throws {
        let profile = try XCTUnwrap(SetupProfile.named(GlimmerProfile.name))
        let memory = 32 << 30
        let host = SetupHardware(chip: "Apple M1 Max", installed: UInt64(memory),
                                 workingSet: 24 << 30, headroom: 18 << 30, pressure: 1)
        XCTAssertEqual(profile.recommendedWindow(on: host)?.context, 16_384)
        XCTAssertEqual(SetupUsage.coding.requested(for: profile), SetupLimits(context: 16_384, reply: 4096))
        let smallHost = SetupHardware(chip: "Apple M1", installed: 16 << 30,
                                      workingSet: 12 << 30, headroom: 12 << 30, pressure: 1)
        XCTAssertNil(profile.recommendedWindow(on: smallHost))
    }

    private func makeSparseFile(_ url: URL, bytes: UInt64) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data().write(to: url)
        let file = try FileHandle(forWritingTo: url)
        defer { try? file.close() }
        try file.truncate(atOffset: bytes)
    }
}
