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
