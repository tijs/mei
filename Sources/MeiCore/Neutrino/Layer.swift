import Foundation

/// Sign vector followed by a normalized Walsh-Hadamard transform within
/// each block and a small orthogonal mixing matrix between blocks.
struct NeutrinoRotation {
  let signs: [Float]
  let mixing: [Float]
  let blocks: Int

  init(_ directory: NeutrinoDirectory, prefix: String, suffix: String = "",
       columns: Int = 2304) throws {
    guard [1152, 2304, 3072].contains(columns) else { throw NeutrinoFormatError("Invalid rotation") }
    blocks = columns == 3072 ? 3 : 9
    func floats(_ name: String, _ shape: [Int]) throws -> [Float] {
      let bytes = try directory.bytes(prefix + "." + name + suffix, dtype: "<f4", shape: shape)
      return bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
    signs = try floats("sg", [columns])
    mixing = try floats("Q", [blocks, blocks])
  }

  /// Scalar reference used before projecting, or inverted after embedding lookup.
  func apply(_ vector: [Float], inverse: Bool = false) throws -> [Float] {
    guard vector.count == signs.count else { throw NeutrinoFormatError("Invalid rotation input") }
    let width = signs.count / blocks
    var x = inverse ? vector : zip(vector, signs).map(*)
    var step = 1
    while step < width {
      for start in stride(from: 0, to: x.count, by: 2 * step) {
        for i in start..<(start + step) {
          let a = x[i], b = x[i + step]
          x[i] = a + b
          x[i + step] = a - b
        }
      }
      step *= 2
    }
    var out = [Float](repeating: 0, count: x.count)
    let factor = 1 / Float(width).squareRoot()
    for i in 0..<blocks {
      for j in 0..<blocks {
        let q = mixing[inverse ? j * blocks + i : i * blocks + j] * factor
        for k in 0..<width { out[i * width + k] += q * x[j * width + k] }
      }
    }
    return inverse ? zip(out, signs).map(*) : out
  }
}

/// Data slices retain the mapped checkpoint. No dense expert tensor is materialized.
struct NeutrinoLayer {
  let attention: [NeutrinoAttentionWeights.Projection: NeutrinoAttentionWeights]
  let gateUp, down: NeutrinoExpertWeights
  let inputRotation, outputRotation, gateRotation, downRotation: NeutrinoRotation
  let side: [String: Data]

  init(_ directory: NeutrinoDirectory, index: Int) throws {
    guard (0..<24).contains(index) else { throw NeutrinoFormatError("Invalid layer index") }
    let prefix = String(format: "L%02d", index)
    inputRotation = try NeutrinoRotation(directory, prefix: prefix, suffix: ".attn_in")
    outputRotation = try NeutrinoRotation(directory, prefix: prefix, suffix: ".o_in", columns: 3072)
    gateRotation = try NeutrinoRotation(directory, prefix: prefix, suffix: ".gu")
    downRotation = try NeutrinoRotation(directory, prefix: prefix, suffix: ".dn", columns: 1152)
    gateUp = try NeutrinoExpertWeights(directory, layer: index, matrix: .gateUp)
    down = try NeutrinoExpertWeights(directory, layer: index, matrix: .down)
    attention = try Dictionary(uniqueKeysWithValues: NeutrinoAttentionWeights.Projection.allCases.map {
      ($0, try NeutrinoAttentionWeights(directory, layer: index, projection: $0))
    })

    let full = index % 6 == 5
    var tensors = [String: Data]()
    func read(_ name: String, _ shape: [Int], _ dtype: String = "<f4") throws {
      tensors[name] = try directory.bytes("side.layers.\(index)." + name, dtype: dtype, shape: shape)
    }
    try read("mlp.gate.weight", [128, 2304], "<f2")
    try read("mlp_input.query", [2304])
    try read("post_attention_convolution.conv1d.weight", [2304, 1, 4])
    try read("post_mlp_convolution.conv1d.weight", [2304, 1, 4])
    try read("post_attention_layernorm.weight", [2304])
    try read("self_attn.q_proj.norm.scale", [24, 128])
    try read("self_attn.relative_position_bias.norm.scale", [24, 16])
    try read("self_attn.relative_position_bias.proj", [16, 1024])
    try read("self_attn.sink_proj.weight", [24, 2304])
    if index > 0 { try read("attention_input.query", full ? [3, 2304] : [2304]) }
    if full {
      for key in ["q", "k", "v"] { try read(key + "_input_layernorm.weight", [2304]) }
    } else {
      try read("input_layernorm.weight", [2304])
    }
    for key in ["k", "v"] {
      let base = "self_attn." + key + "_proj.sconv."
      if full {
        try read(base + "static_weight", [4, 1024])
        try read(base + "weight_proj.weight", [32, 2304])
      } else {
        try read(base + "conv1d.weight", [1024, 1, 4])
      }
    }
    if (6..<18).contains(index) {
      for key in ["q", "k", "v", "mlp"] {
        let base = key + "_message_gate."
        try read(base + "down_proj.weight", [64, 4608], "<f2")
        try read(base + "forget_gate_proj.weight", [2304, 64], "<f2")
        try read(base + "message_gate_proj.weight", [2304, 64], "<f2")
      }
    }
    side = tensors
  }
}

struct NeutrinoWeights {
  let layers: [NeutrinoLayer]
  let vocabulary: NeutrinoVocabulary
  let embedRotation, headRotation: NeutrinoRotation
  let routerBias, messages, embeddingNorm, finalQuery, norm, expertLevels: Data

  init(_ checkpoint: NeutrinoContainer) throws {
    let directory = checkpoint.directory
    vocabulary = try NeutrinoVocabulary(directory)
    embedRotation = try NeutrinoRotation(directory, prefix: "embed")
    headRotation = try NeutrinoRotation(directory, prefix: "head")
    routerBias = try directory.bytes("router_bias", dtype: "<f4", shape: [24, 128])
    messages = try directory.bytes("side.message_input.query", dtype: "<f4", shape: [12, 4, 2304])
    embeddingNorm = try directory.bytes("side.embed_tokens.embed_norm.weight", dtype: "<f4", shape: [2304])
    finalQuery = try directory.bytes("side.final_input.query", dtype: "<f4", shape: [2304])
    norm = try directory.bytes("side.norm.weight", dtype: "<f4", shape: [2304])
    expertLevels = try directory.bytes("exp_lut_i8", dtype: "|i1", shape: [1024, 4])
    layers = try (0..<24).map { try NeutrinoLayer(directory, index: $0) }
  }

  func embedding(_ token: Int) throws -> [Float] {
    let row = try vocabulary.embedding(token)
    return row.needsRotation ? try embedRotation.apply(row.values, inverse: true) : row.values
  }
}
