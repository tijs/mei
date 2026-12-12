import XCTest
@testable import MeiCore

final class InklingOptimizationTests: XCTestCase {
    func testFastPrefillRespectsTheMeasuredRequestWindow() {
        var config = ServerConfig(modelDirectory: "", servedModelID: "test")
        config.inklingOptimization = .vocabularyQ4

        func usesFastPrefill(_ tokens: Int, _ reply: Int, _ step: Int = 128, raw: Bool = true) -> Bool {
            InklingOptimization.usesFastPrefill(
                config, promptTokens: tokens, replyTokens: reply, step: step, raw: raw)
        }

        XCTAssertTrue(usesFastPrefill(513, 128))
        XCTAssertTrue(usesFastPrefill(2048, 6144, 256))
        XCTAssertFalse(usesFastPrefill(512, 128))
        XCTAssertFalse(usesFastPrefill(2049, 128))
        XCTAssertFalse(usesFastPrefill(2048, 6145))
        XCTAssertFalse(usesFastPrefill(2048, 128, 16))
        XCTAssertFalse(usesFastPrefill(2048, 128, raw: false))
        config.automaticInklingPrefill = false
        XCTAssertFalse(usesFastPrefill(2048, 128))
        config.automaticInklingPrefill = true
        for profile in [InklingOptimization.compactDecode, .originalDecode] {
            config.inklingOptimization = profile
            XCTAssertFalse(usesFastPrefill(2048, 128))
        }
    }

    func testCompactChatPrefillWindow() {
        var config = ServerConfig(modelDirectory: "", servedModelID: "test")
        config.prefillStepSize = 16
        config.cacheReuse = false
        config.inklingOptimization = .compactDecode
        var room = ContextHeadroom(bytes: 3 << 30, pressure: 1)
        func step(_ tokens: Int = 1500, _ reply: Int = 512, temperature: Float = 0, tools: Bool = false) -> Int {
            InklingOptimization.chatPrefillStep(config, promptTokens: tokens, replyTokens: reply,
                temperature: temperature, hasTools: tools, headroom: room)
        }
        XCTAssertEqual(step(), 16)
        config.automaticCompactChatPrefill = true
        XCTAssertEqual(step(1024, 1), 64)
        XCTAssertEqual(step(2048, 768), 64)
        room = ContextHeadroom(bytes: (3 << 30) - 1, pressure: 1)
        XCTAssertEqual(step(), 16)
        room = ContextHeadroom(bytes: nil, pressure: 1)
        XCTAssertEqual(step(), 16)
        room = ContextHeadroom(bytes: 4 << 30, pressure: 2)
        XCTAssertEqual(step(), 16)
        room = ContextHeadroom(bytes: 4 << 30, pressure: 1)
        config.maxActiveGenerations = 2
        XCTAssertEqual(step(), 16)
        config.maxActiveGenerations = 1
        XCTAssertEqual(step(), 64)
        XCTAssertEqual(step(1023), 16)
        XCTAssertEqual(step(2049), 16)
        XCTAssertEqual(step(1500, 0), 16)
        XCTAssertEqual(step(1500, 769), 16)
        XCTAssertEqual(step(temperature: 0.6), 16)
        XCTAssertEqual(step(tools: true), 16)
        config.cacheReuse = true
        XCTAssertEqual(step(), 16)
        config.cacheReuse = false
        config.kvBits = 8
        XCTAssertEqual(step(), 16)
        config.kvBits = nil
        config.automaticInklingPrefill = false
        XCTAssertEqual(step(), 16)
        config.automaticInklingPrefill = true
        config.prefillStepSize = 32
        XCTAssertEqual(step(), 32)
        config.prefillStepSize = 16
        config.inklingOptimization = .vocabularyQ4
        XCTAssertEqual(step(), 16)
        config.inklingOptimization = nil
        XCTAssertEqual(step(), 16)
    }

    func testUnrecognizedBundleDoesNotSelectTheAutomaticStack() {
        var config = ServerConfig(modelDirectory: "", servedModelID: "test")
        config.isInklingMini = true
        config.prefillStepSize = 128
        XCTAssertNil(InklingOptimization.select(
            config, cpuBrand: "Apple M1 Max", memory: 32 << 30,
            environment: [:], supportsMPP: true))
    }

    func testCompactDecodeKeepsTheQualifiedRouter() {
        let defaults = InklingOptimization.compactDecode.kernelDefaults
        XCTAssertEqual(defaults["VMLX_INKLING_FUSED_KV_CONV_NORM"], "1")
        XCTAssertNil(defaults["VMLX_INKLING_FUSED_DECODE_ROUTER"])
        XCTAssertNil(defaults["VMLX_INKLING_MIXED_DECODE_ROUTER"])
    }
}
