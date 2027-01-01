import Foundation

private extension Data {
  var floats: [Float] { withUnsafeBytes { Array($0.bindMemory(to: Float.self)) } }
}

/// Single-token correctness path. Keep the weights separate from the 48
/// visit histories so a failed step cannot publish a partially updated cache.
@available(macOS 26, *)
struct NeutrinoForward {
  let model: NeutrinoWeights
  let gpu: NeutrinoMetal
  private(set) var visits = Array(repeating: NeutrinoVisit(), count: 48)

  init(model: NeutrinoWeights, gpu: NeutrinoMetal) {
    self.model = model
    self.gpu = gpu
  }

  mutating func step(_ token: Int) throws -> [Float] {
    guard visits[0].position < 8192 else { throw NeutrinoFormatError("Context limit reached") }
    var next = visits
    var x = NeutrinoMath.normalize(try model.embedding(token), weight: model.embeddingNorm.floats)
    var blocks: [[Float]] = []
    var cursor = 0
    func run(_ range: Range<Int>, messages: [[Float]] = []) throws {
      for index in range {
        try Task.checkCancellation()
        x = try layerStep(index, x, blocks: &blocks, bank: messages, visit: &next[cursor])
        cursor += 1
      }
    }
    try run(0..<6)
    let start = x
    let initial = blocks
    try run(6..<18)
    for _ in 1..<3 {
      let bank = Array(blocks.dropFirst(initial.count + 1)) + [x]
      x = start
      blocks = initial
      try run(6..<18, messages: bank)
    }
    try run(18..<24)
    let final = try NeutrinoMath.mix(blocks + [x], query: model.finalQuery.floats[...])
    let logits = try gpu.logits(model, hidden: NeutrinoMath.normalize(final, weight: model.norm.floats))
    try Task.checkCancellation()
    visits = next
    return logits
  }

  private func layerStep(_ index: Int, _ x: [Float], blocks: inout [[Float]],
                         bank: [[Float]], visit: inout NeutrinoVisit) throws -> [Float] {
    let layer = model.layers[index]
    let local = index % 6 != 5
    func tensor(_ name: String) throws -> Data {
      guard let data = layer.side[name] else { throw NeutrinoFormatError("Missing tensor " + name) }
      return data
    }
    let messageQueries = bank.isEmpty ? [] : model.messages.floats
    func control(_ raw: [Float], _ key: String, _ slot: Int) throws -> [Float] {
      guard !bank.isEmpty else { return raw }
      let start = ((index - 6) * 4 + slot) * 2304
      let message = try NeutrinoMath.mix(bank, query: messageQueries[start..<(start + 2304)])
      let prefix = key + "_message_gate."
      let combined = NeutrinoMath.normalize(raw) + NeutrinoMath.normalize(message)
      func dense(_ name: String, _ vector: [Float]) throws -> [Float] {
        try NeutrinoDense.multiply(tensor(prefix + name + ".weight"), vector, half: true)
      }
      let gate = try dense("down_proj", combined)
      let forget = try dense("forget_gate_proj", gate)
      let gain = try dense("message_gate_proj", gate)
      return raw.indices.map { raw[$0] - raw[$0] * tanh(forget[$0]) + message[$0] * tanh(gain[$0]) }
    }

    var inputs = [[Float]]()
    for (slot, key) in ["q", "k", "v"].enumerated() {
      var raw = x
      if local && slot > 0 && bank.isEmpty {
        inputs.append(inputs[0])
        continue
      }
      if index > 0 {
        let start = local ? 0 : slot * 2304
        let query = try tensor("attention_input.query").floats
        raw = try NeutrinoMath.mix(blocks + [x], query: query[start..<(start + 2304)])
      }
      let norm = try tensor(local ? "input_layernorm.weight" : key + "_input_layernorm.weight")
      inputs.append(try NeutrinoMath.normalize(control(raw, key, slot), weight: norm.floats))
    }

    func project(_ name: NeutrinoAttentionWeights.Projection, _ vector: [Float]) throws -> [Float] {
      try gpu.attentionProjection(layer, name, input: vector)
    }
    let projected = try gpu.attentionBatch(layer, [
      (.k, inputs[1]), (.v, inputs[2]), (.q, inputs[0]), (.rel, inputs[0]), (.og, inputs[0])
    ])
    func kv(_ name: NeutrinoAttentionWeights.Projection, slot: Int) throws -> [Float] {
      let input = inputs[slot + 1]
      let prefix = "self_attn." + name.rawValue + "_proj.sconv."
      let taps = try tensor(prefix + (local ? "conv1d.weight" : "static_weight"))
      let extra = local ? nil : try NeutrinoDense.multiply(tensor(prefix + "weight_proj.weight"), input)
      return try visit.convolve(projected[slot], taps: taps.floats, slot: slot, dynamic: extra)
    }
    let keys = try NeutrinoMath.clip(kv(.k, slot: 0), width: 128, limit: 22.627417)
    let rawValues = try kv(.v, slot: 1)
    let values = (0..<8).flatMap { head in
      NeutrinoMath.normalize(Array(rawValues[(head * 128)..<((head + 1) * 128)]))
    }
    let q = try zip(projected[2], tensor("self_attn.q_proj.norm.scale").floats).map(*)
    let rel = try zip(projected[3], tensor("self_attn.relative_position_bias.norm.scale").floats).map(*)
    let relative = NeutrinoMath.clip(rel, width: 16, limit: 8)
    let matrix = try tensor("self_attn.relative_position_bias.proj").floats
    var bias = [Float](repeating: 0, count: 24 * 1024)
    for head in 0..<24 {
      for i in 0..<16 {
        let value = relative[head * 16 + i]
        for j in 0..<1024 { bias[head * 1024 + j] += matrix[i * 1024 + j] * value }
      }
    }
    let sink = try NeutrinoDense.multiply(tensor("self_attn.sink_proj.weight"), inputs[0])
    let attended = try visit.attend(query: NeutrinoMath.clip(q, width: 128, limit: 22.627417),
                                    key: keys, value: values, bias: bias, sink: sink, local: local)
    let gated = zip(attended, projected[4]).map { $0 / (1 + exp(-$1)) }
    var y = try visit.convolve(project(.o, gated),
      taps: tensor("post_attention_convolution.conv1d.weight").floats, slot: 2)
    if index % 6 == 0 { blocks.append(x) } else { y = zip(y, x).map(+) }
    let mixed = try NeutrinoMath.mix(blocks + [y], query: tensor("mlp_input.query").floats[...])
    let hidden = try NeutrinoMath.normalize(control(mixed, "mlp", 3),
                                            weight: tensor("post_attention_layernorm.weight").floats)
    let routed = try gpu.mixture(model, layer: index, input: [hidden])
    let post = try visit.convolve(routed[0], taps: tensor("post_mlp_convolution.conv1d.weight").floats, slot: 3)
    return zip(y, post).map(+)
  }
}
