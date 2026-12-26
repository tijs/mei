import Foundation
import MLX
import MLXLMCommon
import XCTest

final class BlockRestoreTests: XCTestCase {
    func testColdBlockRestoreAndTruncation() throws {
        for count in [512, 599] {
            let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            func coldCache() -> DiskCache {
                let cache = DiskCache(cacheDir: directory, modelKey: "mei-block-restore")
                cache.blockDeduplicationTokens = 256
                return cache
            }

            let tokens = Array(0..<count)
            let keys = MLXArray((0..<(count * 16)).map { Float($0) }).reshaped(1, 2, count, 8)
            let payload = ["kv_0_keys": keys, "kv_0_values": keys + 1,
                           "kv_0_indexer_keys": keys.reshaped(1, count, 16)]
            let writer = coldCache()
            writer.store(tokens: tokens, arrays: payload)
            XCTAssertEqual(writer.blockStoreWrites, 2)
            let restored = try XCTUnwrap(coldCache().fetch(tokens: tokens))
            for (name, expected) in payload {
                let actual = try XCTUnwrap(restored[name])
                XCTAssertEqual(actual.shape, expected.shape)
                XCTAssertEqual(actual.asArray(Float.self), expected.asArray(Float.self))
            }

            let blocks = try FileManager.default.contentsOfDirectory(
                at: directory.appendingPathComponent("blocks"), includingPropertiesForKeys: nil)
            let file = try FileHandle(forWritingTo: XCTUnwrap(blocks.first { $0.pathExtension == "safetensors" }))
            let length = try file.seekToEnd()
            try file.truncate(atOffset: length - 1)
            try file.close()
            XCTAssertNil(coldCache().fetch(tokens: tokens))
        }
    }
}
