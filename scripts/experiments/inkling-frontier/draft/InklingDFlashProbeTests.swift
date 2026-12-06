import Foundation
import MLX
import MLXNN
import MLXLMCommon
import XCTest
@testable import MLXLLM

// Diagnostic hand-off only: retain the *actual* Q4 tables, not a second model
// or independently re-quantized substitute. No target verification with this view.
private final class DraftVocabulary: Module, TokenEmbedderModel {
    let embedding: QuantizedEmbedding
    let projection: QuantizedLinear
    let dtype: DType
    let count: Int

    init(_ target: Inkling2LoopModel) throws {
        embedding = try XCTUnwrap(target.language.model.embed as? QuantizedEmbedding)
        projection = try XCTUnwrap(target.language.head as? QuantizedLinear)
        dtype = target.language.model.embedNorm.weight.dtype
        count = target.vocabularySize
        super.init()
    }
    func embed(_ ids: MLXArray) -> MLXArray { embedding(ids).asType(dtype) }
    func projectToLogits(_ hidden: MLXArray) -> MLXArray {
        projection(hidden.asType(.float32)).asType(.float32)[.ellipsis, 0..<count]
    }
    func newCache(parameters: GenerateParameters?) -> [KVCache] { preconditionFailure("No target Core") }
    func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        preconditionFailure("No target Core")
    }
}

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
            func stage(_ label: String) {
                FileHandle.standardError.write(Data("native draft probe: \(label)\n".utf8))
            }
            let separate = env["DRAFT_PROBE_VOCAB_ONLY"] == "1"
            weak var original: Inkling2LoopModel?
            func captureTarget() throws -> (any TokenEmbedderModel, MLXArray, MLXArray) {
                let target = Inkling2LoopModel(config)
                original = target
                try loadWeights(modelDirectory: directory, model: target,
                                perLayerQuantization: base.perLayerQuantization)
                eval(target)
                // Evaluate each target graph before constructing the next. Neither the
                // replay cache nor the BF16 sidecar is needed for target-only parity.
                stage("loaded target")
                let prompt = MLXArray([Int32(1), 2, 3], [1, 3])
                let capture = try { () throws -> (logits: MLXArray, features: MLXArray) in
                    let cache = target.newCache(parameters: nil)
                    let output = try target.captureInklingDFlash2(prompt, cache: cache)
                    eval(output.logits, output.features)
                    XCTAssertEqual(output.features.shape, [1, 3, 9216])
                    XCTAssertEqual(cache.map(\.offset), Array(repeating: 3, count: 48))
                    return output
                }()
                stage("captured target")
                let anchor = argMax(capture.logits[0, -1], axis: -1).item(Int32.self)
                do {
                    let regular = try target.generationForward(.init(tokens: prompt),
                        cache: target.newCache(parameters: nil), state: nil).logits
                    XCTAssertEqual(max(abs(capture.logits - regular)).item(Float.self), 0)
                }
                Memory.clearCache()
                stage("checked ordinary forward")
                let block = MLXArray([anchor] + Array(repeating: 200056, count: 7), [1, 8])
                if separate {
                    let vocab = try DraftVocabulary(target)
                    let embedded = target.embed(block)
                    XCTAssertEqual(max(abs(vocab.embed(block) - embedded)).item(Float.self), 0)
                    let first = embedded[0..., 0..<1, 0...]
                    XCTAssertEqual(max(abs(vocab.projectToLogits(first) - target.projectToLogits(first))).item(Float.self), 0)
                    return (vocab, capture.features, block)
                }
                return (target, capture.features, block)
            }
            let (embedder, features, block) = try captureTarget()
            if separate {
                XCTAssertNil(original, "Target Core still resident during split diagnostic")
                Memory.clearCache()
                stage("released target Core; vocab-only numerical diagnostic")
            }
            let sidecar = try DFlash2Loader.load(from: URL(fileURLWithPath: sidecarPath))
            XCTAssertEqual(sidecar.config.dflash.targetLayerIds, [5, 23, 41, 48])
            XCTAssertEqual(sidecar.config.slidingWindow, 2048)
            XCTAssertTrue(sidecar.config.dflash.selectorAfterCorrection)
            stage("loaded BF16 sidecar")
            let hidden = sidecar.hiddenStates(inputs: block, targetHidden: features,
                cache: sidecar.makeCache(), embedder: embedder, logitsStart: 1)
            let logits = sidecar.computeLogits(hidden, embedder: embedder)
            eval(hidden, logits)
            let proposal = sidecar.propose(inputs: block, targetHidden: features,
                cache: sidecar.makeCache(), embedder: embedder, temperature: 0)
            XCTAssertEqual(logits.shape, [1, 7, 200058])
            XCTAssertEqual(proposal.tokens.shape, [1, 7])
            XCTAssertTrue(all(isFinite(logits)).item(Bool.self))
            XCTAssertTrue(proposal.tokens.asArray(Int32.self).allSatisfy { (0..<200058).contains($0) })
            try save(arrays: ["features": features, "unary": logits,
                "hidden": hidden, "block": block, "proposal": proposal.tokens],
                url: URL(fileURLWithPath: outputPath))
        }
    }
}
