import XCTest
@testable import MeiCore

final class GemmaPromptCacheTests: XCTestCase {
    func testAlwaysLeavesTheLastModelChunkForLogits() {
        for count in 768..<8192 {
            let boundary = GemmaPromptCache.boundary(count)
            XCTAssertTrue((1...64).contains(count - boundary))
            XCTAssertEqual(boundary % 64, 0)
        }
        XCTAssertEqual(GemmaPromptCache.boundary(8128), 8064)
        XCTAssertEqual(GemmaPromptCache.boundary(8129), 8128)
        XCTAssertEqual(GemmaPromptCache.boundary(8191), 8128)
    }

    func testRequestScope() {
        func allowed(_ tokens: Int, raw: Bool = false, thinking: Bool = false,
                     structured: Bool = false) -> Bool {
            GemmaPromptCache.eligible(tokens: tokens, raw: raw, thinking: thinking,
                                      structured: structured)
        }
        XCTAssertFalse(allowed(767))
        XCTAssertTrue(allowed(768))
        XCTAssertTrue(allowed(8191))
        XCTAssertFalse(allowed(8192))
        XCTAssertFalse(allowed(2048, raw: true))
        XCTAssertFalse(allowed(2048, thinking: true))
        XCTAssertFalse(allowed(2048, structured: true))
    }

    func testToolSnapshotsCannotDisplaceChatsEvenUnderATighterByteLimit() {
        let fits = GemmaPromptCache.canStoreTools
        XCTAssertTrue(fits([], 100, 100))
        XCTAssertFalse(fits([], 101, 100))
        XCTAssertTrue(fits([40], 60, 100))
        XCTAssertFalse(fits([40], 61, 100))
        XCTAssertFalse(fits([20, 20], 1, 100))
        XCTAssertFalse(fits([100], 1, 100))
    }

    func testUnknownAndTightMemoryBypassReuse() {
        let floor = 3 << 30
        XCTAssertTrue(GemmaPromptCache.hasRoom(.init(bytes: floor, pressure: 1)))
        XCTAssertFalse(GemmaPromptCache.hasRoom(.init(bytes: nil, pressure: 1)))
        XCTAssertFalse(GemmaPromptCache.hasRoom(.init(bytes: floor - 1, pressure: 1)))
        for pressure: Int32 in [0, 2, 4] {
            XCTAssertFalse(GemmaPromptCache.hasRoom(.init(bytes: floor, pressure: pressure)))
        }
    }

    func testQualifiedTopology() {
        var config = ServerConfig(modelDirectory: "", servedModelID: "test")
        config.contextCap = 8192
        config.isGemma = true
        func supported(cpu: String = "Apple M1 Max", memory: UInt64 = 32 << 30,
                       _ mutate: (inout ServerConfig) -> Void = { _ in }) -> Bool {
            var c = config
            mutate(&c)
            return GemmaPromptCache.supports(c, cpu: cpu, memory: memory)
        }
        XCTAssertTrue(supported())
        XCTAssertFalse(supported(cpu: "unmeasured"))
        XCTAssertFalse(supported(memory: 16 << 30))
        XCTAssertFalse(supported { $0.isGemma = false })
        XCTAssertFalse(supported { $0.contextCap = 16384 })
        XCTAssertFalse(supported { $0.prefillStepSize = 128 })
        XCTAssertFalse(supported { $0.kvBits = 8 })
        XCTAssertFalse(supported { $0.maxKVWindowSize = 1024 })
        XCTAssertFalse(supported { $0.maxActiveGenerations = 2 })
        XCTAssertFalse(supported { $0.memoryLimitBytes = 1 << 30 })
        XCTAssertFalse(supported { $0.ssmAnchorBoundaryCount = 1 })
        XCTAssertFalse(supported { $0.enableCompiledDecode = true })
        XCTAssertFalse(supported { $0.activeKVSpillDirectory = URL(fileURLWithPath: "/unused") })
    }
}
