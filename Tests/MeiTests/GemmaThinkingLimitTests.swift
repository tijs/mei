import MLX
import XCTest
@testable import MeiCore

final class GemmaThinkingLimitTests: XCTestCase {
    func testReserveUsesTheCurrentReplyAndIsBounded() {
        XCTAssertNil(GemmaThinkingLimit.threshold(reply: 63))
        XCTAssertNil(GemmaThinkingLimit.threshold(reply: 128))
        XCTAssertNil(GemmaThinkingLimit.threshold(reply: 255))
        XCTAssertEqual(GemmaThinkingLimit.threshold(reply: 256), 224)
        XCTAssertEqual(GemmaThinkingLimit.threshold(reply: 512), 448)
        XCTAssertEqual(GemmaThinkingLimit.threshold(reply: 1024), 960)
        XCTAssertEqual(GemmaThinkingLimit.threshold(reply: 4096), 4032)
    }

    func testCountsOnlyInsideInitialChannel() {
        var limit = GemmaThinkingLimit(limit: 2)
        for id in [100, 42] {
            limit.observe(id)
            XCTAssertFalse(limit.shouldClose)
        }
        limit.observe(43)
        XCTAssertTrue(limit.shouldClose)
        for id in [101, 100, 42, 43] {
            limit.observe(id)
            XCTAssertFalse(limit.shouldClose)
        }
    }

    func testNaturalCloseAndDirectAnswersDisarm() {
        for sequence in [[100, 101, 100, 9], [42, 100, 9]] {
            var limit = GemmaThinkingLimit(limit: 1)
            for id in sequence {
                limit.observe(id)
                XCTAssertFalse(limit.shouldClose)
            }
        }
    }

    func testPipelinedSamplesMatchImmediateDecisionsAtEveryPosition() {
        let open = GemmaThinkingLimit.open
        let close = GemmaThinkingLimit.close
        let ordinary = 42
        for limit in [1, 2, 3, 224, 448, 960] {
            for closeAt in Set([1, 2, max(1, limit - 1), limit, limit + 1, limit + 2]) {
                var ids = [open] + Array(repeating: ordinary, count: limit + 2)
                ids[closeAt] = close
                ids += [open, ordinary, close]
                checkDecisions(limit: limit, ids: ids)
            }
        }
        checkDecisions(limit: 3, ids: [ordinary, open, ordinary, ordinary, ordinary, close])
    }

    private func checkDecisions(limit: Int, ids: [Int]) {
        var immediate = GemmaThinkingLimit(limit: limit)
        var pipelined = immediate
        for (index, id) in ids.enumerated() {
            immediate.observe(id)
            pipelined.didSample(token: MLXArray([Int32(id)]))
            XCTAssertEqual(pipelined.shouldClose, immediate.shouldClose,
                           "limit \(limit), sample \(index)")
        }
    }

    func testPendingSamplesStayLocalToEachProcessorCopy() {
        var natural = GemmaThinkingLimit(limit: 2)
        natural.didSample(token: MLXArray([Int32(GemmaThinkingLimit.open)]))
        natural.didSample(token: MLXArray([Int32(42)]))
        var forced = natural
        natural.didSample(token: MLXArray([Int32(GemmaThinkingLimit.close)]))
        forced.didSample(token: MLXArray([Int32(42)]))
        XCTAssertFalse(natural.shouldClose)
        XCTAssertTrue(forced.shouldClose)
        forced.didSample(token: MLXArray([Int32(GemmaThinkingLimit.close)]))
        XCTAssertFalse(forced.shouldClose)
    }
}
