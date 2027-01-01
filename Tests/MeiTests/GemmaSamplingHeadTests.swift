import Foundation
import MLX
import VMLXTokenizerBridge
import MLXLLM
import MLXLMCommon
import VMLXTokenizers
import XCTest

@testable import MeiCore

final class GemmaSamplingHeadTests: XCTestCase {
  func testReal() async throws {
    guard let path = ProcessInfo.processInfo.environment["GEMMA_PATH_TEST"] else {
      throw XCTSkip("Set GEMMA_PATH_TEST to the E4B 4-bit checkpoint")
    }
    let dir = URL(fileURLWithPath: path, isDirectory: true)
    let context = try await GemmaTextLoad.$skipMedia.withValue(true) {
      try await loadModel(
        from: dir, using: huggingFaceTokenizerLoader(),
        configuration: .init(directory: dir), loadConfiguration: .init(),
        factory: LLMModelFactory.shared)
    }
    let model = try XCTUnwrap(context.model as? Gemma4TextModel)
    let enabled = ProcessInfo.processInfo.environment["VMLX_GEMMA4_COMPACT_HEAD"] != "0"
    let text = String(repeating: "Which city is larger, London or Paris? ", count: 100)
    let ids = context.tokenizer.encode(text: text, addSpecialTokens: true)
    func input(_ start: Int, _ n: Int) -> MLXArray {
      MLXArray(Array(ids[start..<(start + n)])).reshaped(1, n)
    }
    let prefix = model.newCache(parameters: nil)
    for past in [0, 512] {
      for i in stride(from: 0, to: past, by: 64) {
        _ = model(input(i, 64), cache: prefix)
        MLX.eval(prefix)
      }
      for n in [1, 32, 33, 47, 63, 64, 65] {
        let x = input(past, n)
        let a = past == 0 ? model.newCache(parameters: nil) : prefix.map { $0.copy() }
        let b = past == 0 ? model.newCache(parameters: nil) : prefix.map { $0.copy() }
        let full = model(x, cache: a)
        let sampled = try context.model.generationForward(.init(tokens: x), cache: b, state: nil)
          .logits
        XCTAssertEqual(full.dim(1), n)
        let rows = enabled && (33...64).contains(n) ? 32 : n
        XCTAssertEqual(sampled.dim(1), rows)
        XCTAssertEqual(abs(full[0..., (n - rows)..., 0...] - sampled).max().item(Float.self), 0)
        XCTAssertEqual(a.map(\.offset), b.map(\.offset))
        let followup = input(past + n, 1)
        XCTAssertEqual(
          abs(model(followup, cache: a) - model(followup, cache: b)).max().item(Float.self), 0)
      }
    }
  }
}
