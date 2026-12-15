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
}
