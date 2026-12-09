import XCTest
@testable import MeiCore

final class InklingOptimizationTests: XCTestCase {
    func testFastPrefillRespectsTheMeasuredRequestWindow() {
        var config = ServerConfig(modelDirectory: "", servedModelID: "test")
        config.inklingOptimization = .vocabularyQ4

        func usesFastPrefill(_ tokens: Int, _ reply: Int, _ step: Int = 128) -> Bool {
            InklingOptimization.usesFastPrefill(
                config, promptTokens: tokens, replyTokens: reply, step: step)
        }

        XCTAssertTrue(usesFastPrefill(513, 128))
        XCTAssertTrue(usesFastPrefill(2048, 6144, 256))
        XCTAssertFalse(usesFastPrefill(512, 128))
        XCTAssertFalse(usesFastPrefill(2049, 128))
        XCTAssertFalse(usesFastPrefill(2048, 6145))
        XCTAssertFalse(usesFastPrefill(2048, 128, 16))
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
}
