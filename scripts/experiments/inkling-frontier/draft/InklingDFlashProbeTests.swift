import Foundation
import MLX
import MLXLMCommon
import XCTest
@testable import MLXLLM

final class InklingDFlashProbeTests: XCTestCase {
    func testRealProposal() throws {
        let env = ProcessInfo.processInfo.environment
        guard let modelPath = env["DRAFT_PROBE_MODEL"],
            let sidecarPath = env["DRAFT_PROBE_SIDECAR"],
            let outputPath = env["DRAFT_PROBE_OUTPUT"]
        else { throw XCTSkip("Requires supervised checkpoint probe") }
        try Device.withDefaultDevice(.gpu) {
            Memory.cacheLimit = 536_870_912
            Memory.memoryLimit = 24_051_816_857
            let directory = URL(fileURLWithPath: modelPath)
            let configData = try Data(contentsOf: directory.appendingPathComponent("config.json"))
            let config = try JSONDecoder().decode(Inkling2LoopConfiguration.self, from: configData)
            let base = try JSONDecoder().decode(BaseConfiguration.self, from: configData)
            let target = Inkling2LoopModel(config)
            try loadWeights(modelDirectory: directory, model: target,
                            perLayerQuantization: base.perLayerQuantization)
            eval(target)
            let sidecar = try DFlash2Loader.load(from: URL(fileURLWithPath: sidecarPath))
            XCTAssertEqual(sidecar.config.dflash.targetLayerIds, [5, 23, 41, 48])
            XCTAssertEqual(sidecar.config.slidingWindow, 2048)
            XCTAssertTrue(sidecar.config.dflash.selectorAfterCorrection)
            let prompt = MLXArray([Int32(1), 2, 3], [1, 3])
            let targetCache = target.newCache(parameters: nil)
            let capture = try target.captureInklingDFlash2(prompt, cache: targetCache)
            let regular = try target.generationForward(.init(tokens: prompt),
                cache: target.newCache(parameters: nil), state: nil).logits
            XCTAssertEqual(capture.features.shape, [1, 3, 9216])
            XCTAssertEqual(targetCache.map(\.offset), Array(repeating: 3, count: 48))
            XCTAssertEqual(max(abs(capture.logits - regular)).item(Float.self), 0)
            let anchor = argMax(capture.logits[0, -1], axis: -1).item(Int32.self)
            let block = MLXArray([anchor] + Array(repeating: 200056, count: 7), [1, 8])
            let hidden = sidecar.hiddenStates(inputs: block, targetHidden: capture.features,
                cache: sidecar.makeCache(), embedder: target, logitsStart: 1)
            let logits = sidecar.computeLogits(hidden, embedder: target)
            let proposal = sidecar.propose(inputs: block, targetHidden: capture.features,
                cache: sidecar.makeCache(), embedder: target, temperature: 0)
            XCTAssertEqual(logits.shape, [1, 7, 200058])
            XCTAssertEqual(proposal.tokens.shape, [1, 7])
            XCTAssertTrue(all(isFinite(logits)).item(Bool.self))
            XCTAssertTrue(proposal.tokens.asArray(Int32.self).allSatisfy { (0..<200058).contains($0) })
            try save(arrays: ["features": capture.features, "unary": logits,
                "hidden": hidden, "block": block, "proposal": proposal.tokens],
                url: URL(fileURLWithPath: outputPath))
        }
    }
}
