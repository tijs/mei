import Foundation
import Metal
import Testing
@testable import MeiCore

@Suite("Neutrino composed projections")
struct NeutrinoProjectionTests {
  @Test func biasSelectsButDoesNotReweight() throws {
    let zeros = [Float](repeating: 0, count: 128)
    var bias = zeros
    bias[127] = 4
    let routed = try NeutrinoRoute.select(logits: zeros, bias: bias)
    #expect(routed.map(\.expert) == [127, 0, 1, 2, 3, 4, 5, 6])
    #expect(routed.allSatisfy { $0.weight == 1 })
    var scores = zeros
    scores[8] = 2
    let selected = try NeutrinoRoute.select(logits: scores, bias: bias)
    #expect(selected[1].expert == 8 && selected[1].weight > selected[0].weight)
    #expect(abs(selected.reduce(0) { $0 + $1.weight } - 8) < 0.00001)
    scores[5] = .nan
    #expect(throws: NeutrinoFormatError.self) { try NeutrinoRoute.select(logits: scores, bias: bias) }
  }

  @Test func dense() throws {
    let matrix: [Float] = [1, 2, 3, 4, 5, 6]
    let half = matrix.map(Float16.init).withUnsafeBytes { Data($0) }
    let full = matrix.withUnsafeBytes { Data($0) }
    let x: [Float] = [1, 2, -1]
    #expect(try NeutrinoDense.multiply(half, x, half: true) == [2, 8])
    #expect(try NeutrinoDense.multiply(full, x) == [2, 8])
    #expect(throws: NeutrinoFormatError.self) { try NeutrinoDense.multiply(full, []) }
  }

  @Test func denseVectorLanes() throws {
    let weights = (0..<48).map { Float($0 - 20) / 4 }
    let input = (0..<16).map { Float(8 - $0) / 2 }
    let expected = (0..<3).map { row in
      input.indices.reduce(Float.zero) { $0 + input[$1] * weights[row * 16 + $1] }
    }
    let fp16 = weights.map(Float16.init).withUnsafeBytes { Data($0) }
    let fp32 = weights.withUnsafeBytes { Data($0) }
    #expect(try NeutrinoDense.multiply(fp16, input, half: true) == expected)
    #expect(try NeutrinoDense.multiply(fp32, input) == expected)
  }

  @available(macOS 26, *)
  @Test(.enabled(if: ProcessInfo.processInfo.environment["MEI_NEUTRINO_METAL4"] == "1"))
  func composed() throws {
    let model = try NeutrinoWeights(NeutrinoTestFixture.checkpoint.get())
    let gpu = try NeutrinoMetal(device: #require(MTLCreateSystemDefaultDevice()))
    let hidden = try model.embedding(42)
    let layer = model.layers[6]
    for name in NeutrinoAttentionWeights.Projection.allCases {
      let x = name == .o ? hidden + Array(hidden.prefix(768)) : hidden
      let y = try gpu.attentionProjection(layer, name, input: Array(x))
      #expect(y.count == name.rows && y.allSatisfy(\.isFinite))
    }
    let mixed = try gpu.mixture(model, layer: 6, input: [hidden, hidden])
    try #require(mixed.count == 2 && mixed[0].count == 2304)
    #expect(mixed[0] == mixed[1] && mixed[0].allSatisfy(\.isFinite) && mixed[0].contains { $0 != 0 })
    let single = try gpu.mixture(model, layer: 6, input: [hidden])
    let peak = mixed[0].map { abs($0) }.max() ?? 0
    let error = zip(single[0], mixed[0]).map { abs($0 - $1) }.max() ?? .infinity
    #expect(error < 0.0001 * max(1, peak))
    let scores = try gpu.logits(model, hidden: hidden)
    #expect(scores.count == 200058 && scores.allSatisfy { abs($0) <= 30 })
    #expect(scores.max() != scores.min())
  }
}
