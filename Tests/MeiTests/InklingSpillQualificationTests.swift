import Foundation
import XCTest
@testable import MeiCore

final class InklingSpillQualificationTests: XCTestCase {
    func testBundleFileRequiresExactBytesAndSize() throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: file) }
        let expected = InklingSpillQualification.FileDigest(
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", size: 3)

        try Data("abc".utf8).write(to: file)
        XCTAssertTrue(InklingSpillQualification.matchesFile(file, expected: expected))

        try Data("abd".utf8).write(to: file)
        XCTAssertFalse(InklingSpillQualification.matchesFile(file, expected: expected))

        try Data("abcd".utf8).write(to: file)
        XCTAssertFalse(InklingSpillQualification.matchesFile(file, expected: expected))
    }

    func testBundleProofRejectsSameSizeReplacement() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appendingPathComponent("weights.safetensors")
        try Data("abc".utf8).write(to: file)
        let files = [directory, file]
        let receipt = directory.deletingLastPathComponent().appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: receipt) }
        let proof = try XCTUnwrap(InklingSpillQualification.VerifiedBundle(files: files))
        try proof.writeReceipt(to: receipt)
        XCTAssertTrue(proof.isCurrent)
        XCTAssertNotNil(InklingSpillQualification.VerifiedBundle.readReceipt(from: receipt, covering: files))
        XCTAssertNil(InklingSpillQualification.VerifiedBundle.readReceipt(from: receipt, covering: [file]))

        try Data("abd".utf8).write(to: file, options: .atomic)
        XCTAssertFalse(proof.isCurrent)
        XCTAssertNil(InklingSpillQualification.VerifiedBundle.readReceipt(from: receipt, covering: files))
    }

}
