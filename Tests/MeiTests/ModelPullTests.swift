import Foundation
import XCTest
@testable import MeiCore

final class ModelPullTests: XCTestCase {
    private func tuning(_ name: String) throws -> ModelTuning {
        try XCTUnwrap(ModelTuningRegistry.named(name))
    }

    func testPartialDownloadsDoNotPassOnAlignmentAlone() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        for (name, count) in [(ModelPull.inklingQ4Name, 4), ("groot-19b-a3b-text", 6)] {
            let artifact = try XCTUnwrap(ModelPull.Artifact.named(name))
            let file = root.appendingPathComponent("model-00001-of-0000\(count).safetensors")
            try Data(repeating: 0, count: 16).write(to: file)
            XCTAssertEqual(ModelArtifactCheck.alignment(ofModelDirectory: root.path), .aligned)
            XCTAssertFalse(artifact.hasDownloadPayload(in: root))
            try FileManager.default.removeItem(at: file)
        }
    }

    func testShardChecksRejectTruncationAndUnexpectedNames() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let sizes = ["first.safetensors": 8, "second.safetensors": 16]
        let second = root.appendingPathComponent("second.safetensors")
        try Data(count: 8).write(to: root.appendingPathComponent("first.safetensors"))
        XCTAssertFalse(ModelArtifactCheck.hasShards(sizes, directory: root))
        try Data(count: 15).write(to: second)
        XCTAssertFalse(ModelArtifactCheck.hasShards(sizes, directory: root))
        try Data(count: 16).write(to: second)
        XCTAssertTrue(ModelArtifactCheck.hasShards(sizes, directory: root))
        try FileManager.default.moveItem(at: second, to: root.appendingPathComponent("wrong.safetensors"))
        XCTAssertFalse(ModelArtifactCheck.hasShards(sizes, directory: root))
    }

    func testGrootPullPinsTheReadyTextArtifact() throws {
        let profile = try tuning("groot-19b-a3b-text")
        XCTAssertEqual(profile.repo, "Tostibrown/Groot-19B-A3B-261023-rco-role-4.5bpw-textonly")
        XCTAssertEqual(profile.revision, "53f52e0eb8d67d2941010688b2a6b8807d9a3bea")
        let command = ModelPull.downloadCommand(ModelPull.Plan(tuning: profile, destination: "/tmp/groot"))
        XCTAssertTrue(command.contains(profile.repo))
        XCTAssertTrue(command.contains(profile.revision))
        XCTAssertFalse(command.contains("hermitdave/"))
    }

    func testPullTargetsTheProfilesPinnedRepoAndRevision() throws {
        let t = try tuning("groot-19b-a3b-text")
        let plan = ModelPull.Plan(tuning: t, destination: "/tmp/x")
        let cmd = ModelPull.downloadCommand(plan)
        // The whole point of pull is fetching the artifact the settings were
        // measured on, so the pinned revision must appear in the command.
        XCTAssertTrue(cmd.contains(t.repo), cmd)
        XCTAssertTrue(cmd.contains(t.revision), cmd)
        XCTAssertTrue(cmd.contains("/tmp/x"), cmd)
        XCTAssertFalse(cmd.contains("main"), "must pin a revision, not a branch")
    }

    func testDefaultDestinationIsUserLocalAndNamedAfterTheRepo() throws {
        let t = try tuning("groot-19b-a3b-text")
        let dest = ModelPull.defaultDestination(for: t)
        XCTAssertTrue(dest.hasPrefix(NSHomeDirectory()), dest)
        XCTAssertTrue(dest.hasSuffix("Groot-19B-A3B-261023-rco-role-4.5bpw-textonly"), dest)
    }

    func testInklingPullUsesThePinnedQ4BundleForBothNames() throws {
        let name = "inkling-2-mini-mei-q4"
        let artifact = try XCTUnwrap(ModelPull.Artifact.named(name))
        let alias = try XCTUnwrap(ModelPull.Artifact.named("inkling-2-mini"))
        XCTAssertEqual(alias.name, name)
        XCTAssertEqual(alias.repo, artifact.repo)
        XCTAssertEqual(alias.revision, artifact.revision)
        XCTAssertEqual(alias.directoryName, artifact.directoryName)
        XCTAssertFalse(ModelPull.names.contains("inkling-2-mini"))
        let destination = artifact.destination(in: URL(fileURLWithPath: "/tmp"))
        let plan = ModelPull.Plan(artifact: artifact, destination: destination)
        XCTAssertEqual(destination, "/tmp/" + name)
        XCTAssertTrue(ModelPull.names.contains(name))
        XCTAssertEqual(plan.arguments, [
            "download", "Tostibrown/Inkling-2-Mini-Mei-Vocab-Q4",
            "--revision", "ab7a0a95072f7822cd47ee0eba93f7d7c1f770a7", "--local-dir", destination,
        ])
    }

    func testNamedQwen4LaunchRejectsAnIncompleteBundle() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        for name in [Qwen4JANGHTProfile.name] {
            let model = root.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
            try Data("{}".utf8).write(to: model.appendingPathComponent("config.json"))
            XCTAssertThrowsError(try ServerConfig.parse(
                arguments: ["--model", name], modelCache: root, useSavedConfig: false
            )) { error in
                XCTAssertTrue(error.localizedDescription.contains("incomplete"), error.localizedDescription)
            }
        }
    }

    func testRecommendedQwenUsesPinnedJANGHTTextFiles() throws {
        let artifact = try XCTUnwrap(ModelPull.Artifact.named("qwen4-35b-a3b-text"))
        XCTAssertEqual(artifact.repo, "OsaurusAI/Qwen4-35B-A3B-JANGHT3.0")
        XCTAssertEqual(artifact.revision, "1a8f8703c3521f279381a54e679d8980d7b04d27")
        XCTAssertEqual(artifact.includedFiles.filter { $0.hasSuffix(".safetensors") }.count, 7)
        XCTAssertFalse(artifact.includedFiles.contains { $0.contains("processor") || $0.contains("/") })
        let profile = try XCTUnwrap(SetupProfile.all.first { $0.name == artifact.name })
        XCTAssertEqual(profile.context, 32_768)
        XCTAssertEqual(SetupUsage.coding.requested(for: profile), SetupLimits(context: 16_384, reply: 4096))
    }

    func testUnknownProfileFailsWithoutTouchingTheNetwork() {
        XCTAssertEqual(ModelPull.run(profileName: "not-a-model",
                                     destination: "/tmp/should-not-appear"), 2)
        XCTAssertFalse(FileManager.default.fileExists(atPath: "/tmp/should-not-appear"))
    }

    func testDryRunDownloadsNothing() throws {
        let dest = NSTemporaryDirectory() + "mei-pull-dryrun-\(UUID().uuidString)"
        XCTAssertEqual(ModelPull.run(profileName: "groot-19b-a3b-text",
                                     destination: dest, dryRun: true), 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: dest),
                       "a dry run must not create the destination")
    }
}

final class ModelArtifactCheckTests: XCTestCase {
    /// safetensors: 8-byte little-endian header length, then the JSON header,
    /// then the data segment. Alignment is a property of `8 + headerLength`.
    private func makeShard(inDirectory dir: URL, headerLength: Int) throws {
        let header = Data(String(repeating: " ", count: headerLength).utf8)
        var out = Data()
        withUnsafeBytes(of: UInt64(headerLength).littleEndian) { out.append(contentsOf: $0) }
        out.append(header)
        out.append(Data([0, 1, 2, 3]))
        try out.write(to: dir.appendingPathComponent("model-00001-of-00001.safetensors"))
    }

    func testAlignedShardIsRecognised() throws {
        let dir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("align-ok-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try makeShard(inDirectory: dir, headerLength: 56)   // 8 + 56 = 64
        XCTAssertEqual(ModelArtifactCheck.alignment(ofModelDirectory: dir.path), .aligned)
    }

    func testUnalignedShardIsCaught() throws {
        let dir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("align-bad-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try makeShard(inDirectory: dir, headerLength: 53)   // 8 + 53 = 61, not 8-aligned
        XCTAssertEqual(ModelArtifactCheck.alignment(ofModelDirectory: dir.path),
                       .unaligned(unalignedShards: 1, totalShards: 1))
    }

    func testManifestShortCircuitsTheCheck() throws {
        // Our repack ships a manifest; trust it rather than re-reading shards.
        let dir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("align-man-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data("{}".utf8).write(to: dir.appendingPathComponent("MEI_ALIGN_MANIFEST.json"))
        XCTAssertEqual(ModelArtifactCheck.alignment(ofModelDirectory: dir.path), .aligned)
    }

    func testEmptyDirectoryIsUnknownNotAligned() throws {
        let dir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("align-empty-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        if case .unknown = ModelArtifactCheck.alignment(ofModelDirectory: dir.path) {} else {
            XCTFail("an empty directory must not report as aligned")
        }
    }
}
