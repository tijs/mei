import Foundation
import XCTest
@testable import MeiCore

final class DisposableCacheTests: XCTestCase {
    private let fm = FileManager.default
    private let payload = String(repeating: "a", count: 32) + ".safetensors"
    private let sentinel = Data("must remain".utf8)

    private func plan(_ flags: [String] = [], id: String = UUID().uuidString) throws -> ServerConfig {
        try ServerConfig.parse(arguments: ["--model-dir", "/nonexistent/model", "--served-model-id", id] + flags,
                               recommendedWorkingSetBytes: nil, environment: [:])
    }

    private func fixture() throws -> (ServerConfig, URL) {
        let config = try plan(["--cache-mode", "disk"])
        let url = URL(fileURLWithPath: config.kvCacheDir)
        let parent = url.deletingLastPathComponent()
        XCTAssertFalse(fm.fileExists(atPath: parent.path))
        addTeardownBlock { try? FileManager.default.removeItem(at: parent) }
        return (config, url)
    }

    func testOnlyFreshDisposableSessionsAreClaimed() throws {
        let (config, url) = try fixture()
        XCTAssertNil(try DisposableCache(plan(["--cache-mode", "memory"])))
        XCTAssertNil(try DisposableCache(plan(["--cache-mode", "off"])))
        XCTAssertNil(try DisposableCache(plan(["--kv-cache-dir", url.path])))
        XCTAssertFalse(fm.fileExists(atPath: url.path))
        try fm.createDirectory(at: url, withIntermediateDirectories: true)
        let file = url.appendingPathComponent(payload)
        try sentinel.write(to: file)
        XCTAssertThrowsError(try DisposableCache(config))
        XCTAssertEqual(try Data(contentsOf: file), sentinel)
    }

    func testCleanupKeepsOtherInstanceAndExplicitDirectories() throws {
        let (config, url) = try fixture()
        let other = try plan(["--cache-mode", "disk"], id: config.servedModelID)
        let a = try XCTUnwrap(DisposableCache(config))
        let b = try XCTUnwrap(DisposableCache(other))
        let bURL = URL(fileURLWithPath: other.kvCacheDir)
        let file = bURL.appendingPathComponent(payload)
        try sentinel.write(to: file)
        let hash = String(repeating: "f", count: 64)
        for name in [payload, "cache_index.db", "cache_index.db-shm", "cache_index.db-wal",
                     String(repeating: "9", count: 32) + ".partial-ACDE1234.safetensors",
                     "ssm_companion/ssm-\(hash).safetensors", "ssm_companion/ssm-\(hash).json"] {
            try sentinel.write(to: url.appendingPathComponent(name))
        }
        let attrs = try fm.attributesOfItem(atPath: url.path)
        XCTAssertEqual(attrs[.posixPermissions] as? Int, 0o700)
        a.cleanup()
        a.cleanup()
        XCTAssertFalse(fm.fileExists(atPath: url.path))
        XCTAssertEqual(try Data(contentsOf: file), sentinel)
        XCTAssertNil(try DisposableCache(plan(["--kv-cache-dir", bURL.path])))
        XCTAssertEqual(try Data(contentsOf: file), sentinel)
        b.cleanup()
        XCTAssertFalse(fm.fileExists(atPath: bURL.path))
    }

    func testReplacedSessionIsNeverCleaned() throws {
        let (config, url) = try fixture()
        let cache = try XCTUnwrap(DisposableCache(config))
        let moved = url.appendingPathExtension("moved")
        try fm.moveItem(at: url, to: moved)
        try fm.createDirectory(at: url, withIntermediateDirectories: false)
        for dir in [url, moved] { try sentinel.write(to: dir.appendingPathComponent(payload)) }
        cache.cleanup()
        for dir in [url, moved] { XCTAssertEqual(try Data(contentsOf: dir.appendingPathComponent(payload)), sentinel) }
    }

    func testUnknownFilesAndLinksSurvive() throws {
        let (config, url) = try fixture()
        let cache = try XCTUnwrap(DisposableCache(config))
        let file = url.appendingPathComponent("notes.safetensors")
        try sentinel.write(to: file)
        let link = url.appendingPathComponent(payload)
        try fm.createSymbolicLink(at: link, withDestinationURL: file)
        let sub = url.appendingPathComponent("ssm_companion")
        try fm.removeItem(at: sub)
        let outside = url.deletingLastPathComponent()
        let external = outside.appendingPathComponent("ssm-" + String(repeating: "b", count: 64) + ".json")
        try sentinel.write(to: external)
        try fm.createSymbolicLink(at: sub, withDestinationURL: outside)
        cache.cleanup()
        XCTAssertEqual(try Data(contentsOf: external), sentinel)
        XCTAssertEqual(try Data(contentsOf: file), sentinel)
        XCTAssertEqual(try fm.destinationOfSymbolicLink(atPath: link.path), file.path)
        XCTAssertEqual(try fm.destinationOfSymbolicLink(atPath: sub.path), outside.path)
    }

    func testDotComponentsRemainBelowCacheRoot() {
        for id in ["", ".", ".."] {
            let path = ServerConfig.defaultDisposableKVCacheDir(servedModelID: id)
            let parent = URL(fileURLWithPath: path).deletingLastPathComponent()
            XCTAssertEqual(parent.lastPathComponent, "model")
            XCTAssertEqual(parent.deletingLastPathComponent().lastPathComponent, "mei-kv-cache")
        }
    }
}
