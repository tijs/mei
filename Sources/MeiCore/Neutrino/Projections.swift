import Foundation

/// Small dense matrices in the forward reference path. These tensors are
/// uncompressed and stored row-major, including the two rank-32 corrections.
enum NeutrinoDense {
  static func multiply(_ matrix: Data, _ input: [Float], half: Bool = false) throws -> [Float] {
    guard !input.isEmpty, !matrix.isEmpty,
          matrix.count.isMultiple(of: input.count * (half ? 2 : 4)) else {
      throw NeutrinoFormatError("Incompatible dense projection dimensions")
    }
    if input.count.isMultiple(of: 8) {
      // The dense side tensors use multiples of eight columns. Use unaligned
      // loads because both Float16 and Float matrices are mapped Data slices.
      return matrix.withUnsafeBytes { bytes in
        input.withUnsafeBytes { vector in
          let rowBytes = input.count * (half ? 2 : 4)
          var result = [Float](repeating: 0, count: bytes.count / rowBytes)
          for row in result.indices {
            var sum = SIMD8<Float>.zero
            for i in stride(from: 0, to: input.count, by: 8) {
              let x = vector.loadUnaligned(fromByteOffset: i * 4, as: SIMD8<Float>.self)
              let base = row * rowBytes
              let w: SIMD8<Float>
              if half {
                let v = bytes.loadUnaligned(fromByteOffset: base + i * 2, as: SIMD8<Float16>.self)
                // Explicit lanes avoid Swift's per-vector OS availability check.
                w = SIMD8(Float(v[0]), Float(v[1]), Float(v[2]), Float(v[3]),
                          Float(v[4]), Float(v[5]), Float(v[6]), Float(v[7]))
              } else {
                w = bytes.loadUnaligned(fromByteOffset: base + i * 4, as: SIMD8<Float>.self)
              }
              sum.addProduct(x, w)
            }
            result[row] = sum.sum()
          }
          return result
        }
      }
    }
    func project<T: BinaryFloatingPoint>(_ type: T.Type) -> [Float] {
      matrix.withUnsafeBytes { bytes in
        let weights = bytes.bindMemory(to: type)
        var output = [Float](repeating: 0, count: weights.count / input.count)
        for row in output.indices {
          var sum: Float = 0
          let base = row * input.count
          for i in input.indices { sum = sum.addingProduct(input[i], Float(weights[base + i])) }
          output[row] = sum
        }
        return output
      }
    }
    return half ? project(Float16.self) : project(Float.self)
  }
}

@available(macOS 26, *)
extension NeutrinoMetal {
  func attentionProjection(_ layer: NeutrinoLayer, _ name: NeutrinoAttentionWeights.Projection,
                           input: [Float]) throws -> [Float] {
    try attentionBatch(layer, [(name, input)])[0]
  }

  func attentionBatch(_ layer: NeutrinoLayer,
                      _ inputs: [(NeutrinoAttentionWeights.Projection, [Float])]) throws -> [[Float]] {
    let jobs = try inputs.map { name, input in
      guard let weights = layer.attention[name] else { throw NeutrinoFormatError("Missing attention projection") }
      let rotation = name == .o ? layer.outputRotation : layer.inputRotation
      return (weights, try rotation.apply(input))
    }
    let packed = try groupedBatch(jobs.map { ($0.0.packed, $0.1) })
    return try jobs.indices.map { i in
      guard let correction = jobs[i].0.correction else { return packed[i] }
      let lowRank = try NeutrinoDense.multiply(correction.b, inputs[i].1, half: true)
      let residual = try NeutrinoDense.multiply(correction.a, lowRank, half: true)
      return zip(packed[i], residual).map(+)
    }
  }

  /// Last-token output projection, in tokenizer order. The 58 special rows
  /// use the original input.
  func logits(_ weights: NeutrinoWeights, hidden: [Float]) throws -> [Float] {
    let vocab = weights.vocabulary
    let rotated = try weights.headRotation.apply(hidden)
    let frequent = try groupedBatch([(vocab.head4, rotated), (vocab.head3, rotated)])
    var scores = frequent[0] + frequent[1]
    scores.reserveCapacity(NeutrinoVocabulary.count)
    scores += try project(vocab.headBlock(group: 0, groups: 3178), input: rotated)
    scores += try NeutrinoDense.multiply(vocab.headSpecial, hidden, half: true)
    guard scores.count == NeutrinoVocabulary.count, scores.allSatisfy(\.isFinite) else {
      throw NeutrinoFormatError("Invalid vocabulary scores")
    }
    return try vocab.orderedScores(scores)
  }
}

struct NeutrinoRoute: Equatable {
  let expert: Int
  let weight: Float

  /// Bias affects selection only. As in the looped model the eight mixture
  /// weights sum to eight. Resolve equal scores by ascending expert index.
  static func select(logits: [Float], bias: [Float]) throws -> [Self] {
    guard logits.count == 128, bias.count == 128, logits.allSatisfy(\.isFinite),
          bias.allSatisfy(\.isFinite) else { throw NeutrinoFormatError("Invalid router input") }
    let scores = logits.map { 1 / (1 + exp(-$0)) }
    let ranked = zip(scores, bias).map(+)
    let ids = ranked.indices.sorted { a, b in
      ranked[a] == ranked[b] ? a < b : ranked[a] > ranked[b]
    }.prefix(8)
    let total = ids.reduce(Float.zero) { $0 + scores[$1] }
    guard total > 0 else { throw NeutrinoFormatError("Zero routing mass") }
    return ids.map { Self(expert: $0, weight: 8 * scores[$0] / total) }
  }
}

@available(macOS 26, *)
extension NeutrinoMetal {
  /// Group routes across tokens before dispatching. Restore token order while
  /// accumulating each weighted contribution, without a [tokens,8,2304] array.
  func mixture(_ weights: NeutrinoWeights, layer index: Int, input: [[Float]]) throws -> [[Float]] {
    guard weights.layers.indices.contains(index), (1...8192).contains(input.count),
          input.allSatisfy({ $0.count == 2304 }) else {
      throw NeutrinoFormatError("Invalid mixture dimensions")
    }
    let layer = weights.layers[index]
    guard let router = layer.side["mlp.gate.weight"] else { throw NeutrinoFormatError("Missing router") }
    let bias = weights.routerBias.withUnsafeBytes { bytes in
      Array(bytes.bindMemory(to: Float.self)[(index * 128)..<((index + 1) * 128)])
    }
    if input.count == 1 {
      let logits = try NeutrinoDense.multiply(router, input[0], half: true)
      let routes = try NeutrinoRoute.select(logits: logits, bias: bias).sorted { $0.expert < $1.expert }
      return [try decodeExperts(layer, levels: weights.expertLevels, hidden: input[0], routes: routes)]
    }
    var groups = Array(repeating: [(token: Int, weight: Float)](), count: 128)
    for (token, vector) in input.enumerated() {
      let logits = try NeutrinoDense.multiply(router, vector, half: true)
      for route in try NeutrinoRoute.select(logits: logits, bias: bias) {
        groups[route.expert].append((token, route.weight))
      }
    }
    var result = Array(repeating: [Float](repeating: 0, count: 2304), count: input.count)
    for (expert, routes) in groups.enumerated() where !routes.isEmpty {
      let rows = try feedForward(layer, expert: expert, levels: weights.expertLevels,
                                 hidden: routes.map { input[$0.token] })
      for (route, row) in zip(routes, rows) {
        for i in row.indices { result[route.token][i] += route.weight * row[i] }
      }
    }
    return result
  }
}
