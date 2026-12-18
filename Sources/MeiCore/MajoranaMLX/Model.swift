import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

/// Repeated layers share weights but never temporal state. A snapshot includes
/// all four causal convolutions as well as the (possibly windowed) KV pair.
final class MajoranaVisit: BaseKVCache {
  var history = [MLXArray?](repeating: nil, count: 4)
  var kv = [MLXArray]()
  override func innerState() -> [MLXArray] { kv + history.compactMap { $0 } }
  override var state: [MLXArray] {
    get { innerState() }
    set {
      precondition(newValue.isEmpty || newValue.count == 6)
      kv = Array(newValue.prefix(2))
      history = newValue.isEmpty ? Array(repeating: nil, count: 4) : Array(newValue.dropFirst(2))
    }
  }
  override var metaState: [String] {
    get { [String(offset)] }
    set { offset = newValue.first.flatMap(Int.init) ?? 0 }
  }
  override func copy() -> any KVCache {
    let visit = MajoranaVisit()
    visit.offset = offset
    // append and convolve replace arrays, never mutate shared storage.
    visit.kv = kv
    visit.history = history
    return visit
  }

  func append(_ key: MLXArray, _ value: MLXArray, local: Bool) -> (MLXArray, MLXArray) {
    let incoming = [key, value].map { $0.asType(.float16) }
    // Include the attention sink in the same allocation as the new tokens.
    // The persistent view excludes the sink and any expired local tokens.
    let sink = MLXArray.zeros([1, 8, 1, 128], dtype: .float16)
    let padded = kv.isEmpty
      ? incoming.map { concatenated([$0, sink], axis: 2) }
      : zip(kv, incoming).map { concatenated([$0, $1, sink], axis: 2) }
    offset += key.dim(2)
    let end = padded[0].dim(2) - 1
    let start = local ? max(0, end - 1023) : 0
    kv = padded.map { $0[0..., 0..., start..<end, 0...] }
    return (padded[0], padded[1])
  }

  // Decode only. Keep the four taps in order, with a rounded product
  // before each addition, just like the separate MLX operations below.
  private static let decodeConvolution = MLXFast.metalKernel(
    name: "mei_majorana_decode_conv",
    inputNames: ["rows", "weight", "dynamic", "cfg"], outputNames: ["result"],
    source: """
      uint i=thread_position_in_grid.x, channels=uint(cfg[0]);
      float y=rows[3*channels+i];
      for(uint k=0;k<4;k++) {
        float z=rows[k*channels+i];
        volatile float product=z*float(weight[4*i+k]);
        y+=product;
        if(cfg[1]>0) {
          volatile float correction=z*float(dynamic[(i/128)*4+3-k]);
          y+=correction;
        }
      }
      result[i]=y*cfg[2];
      """)

  func convolve(_ x: MLXArray, _ weight: MLXArray, _ index: Int, dynamic: MLXArray? = nil)
    -> MLXArray
  {
    let n = x.dim(0)
    let c = x.dim(1)
    let all = concatenated([history[index] ?? MLXArray.zeros([3, c]), x])
    history[index] = all[n...].contiguous()
    let scale = 1 / sqrt(Float(dynamic == nil ? 5 : 9))
    if n == 1 {
      let cfg = MLXArray([Float(c), dynamic == nil ? 0 : 1, scale])
      return Self.decodeConvolution(
        [all, weight, dynamic ?? cfg, cfg], grid: (c, 1, 1), threadGroup: (128, 1, 1),
        outputShapes: [[1, c]], outputDTypes: [.float32])[0]
    }
    var y = x
    for tap in 0..<4 {
      let window = all[tap..<(tap + n)]
      y = y + window * weight[0..., tap]
      if let dynamic {
        let factor = dynamic.reshaped(n, 8, 4)[0..., 0..., 3 - tap].expandedDimensions(axis: -1)
        y = y + (window.reshaped(n, 8, 128) * factor).reshaped(n, c)
      }
    }
    return y * scale
  }
}

private func normalized(_ x: MLXArray, _ weight: MLXArray? = nil) -> MLXArray {
  MLXFast.rmsNorm(x, weight: weight ?? MLXArray.ones([x.dim(-1)]), eps: 1e-6)
}

private func mixDepth(_ blocks: [MLXArray], _ current: MLXArray, _ query: MLXArray) -> MLXArray {
  let states = normalized(stacked(blocks + [current], axis: 1))
  let scores = matmul(query.reshaped(-1, 2304), states.transposed(0, 2, 1)) / Float(48)
  return matmul(softmax(scores, axis: -1), states)
}

private struct MajoranaLayer {
  let local: Bool
  let index: Int
  let tensors: [String: MLXArray]
  let projections: [String: MajoranaProjection]

  init(_ weights: MajoranaWeights, index: Int) throws {
    self.index = index
    local = index % 6 != 5
    let prefix = "blk.\(index)."
    var dense = [String: MLXArray]()
    var packed = [String: MajoranaProjection]()
    for key in weights.directory.tensors.keys where key.hasPrefix(prefix) {
      let short = String(key.dropFirst(prefix.count))
      let name = String(short.prefix { $0 != "." })
      if short.hasSuffix(".trellis_desc") {
        packed[name] = try MajoranaProjection(weights, prefix + name)
      } else if !short.contains(".trellis_") {
        dense[name] = try weights.read(key)
      }
    }
    tensors = dense
    projections = packed
  }

  private func linear(_ name: String, _ x: MLXArray) -> MLXArray {
    matmul(x, tensors[name]!.T)
  }

  private func control(_ x: MLXArray, _ messages: MLXArray?, _ j: Int) -> MLXArray {
    guard let messages else { return x }
    let message = messages[0..., j, 0...]
    let prefix = "loop_" + ["q", "k", "v", "ffn"][j] + "_ctrl_"
    let gate = linear(prefix + "down", concatenated([normalized(x), normalized(message)], axis: 1))
    return x - x * tanh(linear(prefix + "forget", gate)) + message
      * tanh(linear(prefix + "gain", gate))
  }

  private func clipped(_ x: MLXArray, _ limit: Float) -> MLXArray {
    x * (limit / maximum(sqrt(sum(x * x, axis: -1, keepDims: true)), limit))
  }

  private func attention(_ inputs: [MLXArray], _ visit: MajoranaVisit) -> MLXArray {
    let n = inputs[0].dim(0)
    func kv(_ key: String, _ i: Int) -> MLXArray {
      let x = inputs[i + 1]
      let y = visit.convolve(
        projections[key]!(x), tensors[key + "_conv"]!, i,
        dynamic: projections[key + "_conv_proj"]?(x))
      return y.reshaped(1, n, 8, 128).transposed(0, 2, 1, 3)
    }
    let (keys, values) = visit.append(
      clipped(kv("attn_k", 0), 22.627417), normalized(kv("attn_v", 1)), local: local)
    let count = keys.dim(2) - 1
    // The global position multiplier is one throughout the admitted 8192 tokens.
    let x = inputs[0]
    let q = clipped(
      projections["attn_q"]!(x).reshaped(n, 24, 128) * tensors["attn_q_clip"]!, 22.627417)
    let rel = clipped(
      projections["attn_rel"]!(x).reshaped(n, 24, 16) * tensors["attn_rel_clip"]!, 8)
    let projected = linear("attn_rel_bias", rel).transposed(1, 0, 2)
    let pos = MLXArray(Int32(count - n)..<Int32(count)).expandedDimensions(axis: 1)
    let distance = pos - MLXArray(Int32(0)..<Int32(count))
    let indices = broadcast(clip(distance, min: 0, max: 1023), to: [24, n, count])
    let bias = takeAlong(projected, indices, axis: -1)
    let valid = local ? (distance .>= 0) & (distance .< 1024) : (distance .>= 0)
    let mask = which(
      valid, which(distance .>= 1024, MLXArray(Float(0)), bias), MLXArray(-Float.infinity))
    let sink = linear("attn_sink_proj", x).T.expandedDimensions(axis: 2)
    let y = MLXFast.scaledDotProductAttention(
      queries: q.reshaped(1, n, 24, 128).transposed(0, 2, 1, 3).asType(.float16),
      keys: keys, values: values,
      scale: 1 / sqrt(Float(128)),
      mask: .array(
        concatenated([mask, sink], axis: 2).expandedDimensions(axis: 0).asType(.float16)))
    let gated =
      y.transposed(0, 2, 1, 3).reshaped(n, 3072).asType(.float32)
      * sigmoid(projections["attn_gate"]!(x))
    return visit.convolve(projections["attn_output"]!(gated), tensors["attn_post_conv"]!, 2)
  }

  private func experts(_ x: MLXArray) -> MLXArray {
    let scores = sigmoid(linear("ffn_gate_inp", x))
    let ids = argPartition(-(scores + tensors["exp_probs_b"]!), kth: 7, axis: -1)[0..., 0..<8]
      .asType(.uint32)
    let selected = takeAlong(scores, ids, axis: -1)
    let weights = selected * (8 / sum(selected, axis: -1, keepDims: true))
    // Only the last visit can discard rows. Its four-tap convolution
    // needs four expert outputs, three of which become history. Keep
    // routing at full size to preserve the original matrix reduction.
    if index == 23 && x.dim(0) > 4 {
      return dispatch(x[(-4)...], ids[(-4)...], weights[(-4)...])
    }
    return dispatch(x, ids, weights)
  }

  private func dispatch(_ x: MLXArray, _ ids: MLXArray, _ weights: MLXArray) -> MLXArray {
    let runs = MajoranaProjection.expertRuns(ids)
    let pair = projections["ffn_gate_up_exps"]!(x, ids, runs: runs)
    let gate = pair[0..., 0..., 0..<1152]
    let up = pair[0..., 0..., 1152...]
    let act = (4 * tanh(gate / 4) * sigmoid(gate)) * (25 * tanh(up / 25))
    return sum(
      projections["ffn_down_exps"]!(act, ids, runs: runs) * weights.expandedDimensions(axis: 2), axis: 1)
  }

  func forward(
    _ x: MLXArray, _ blocks: inout [MLXArray], _ visit: MajoranaVisit,
    bank: [MLXArray] = []
  ) -> MLXArray {
    let messages =
      bank.isEmpty ? nil : mixDepth(Array(bank.dropLast()), bank.last!, tensors["loop_msg_query"]!)
    let mixed = tensors["attn_res_query"].map { mixDepth(blocks, x, $0) }
    let inputs = (0..<3).map { i in
      let raw = mixed?[0..., local ? 0 : i, 0...] ?? x
      return normalized(
        control(raw, messages, i),
        tensors[
          local ? "attn_norm" : ["attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"][i]]!)
    }
    var y = attention(inputs, visit)
    if index % 6 == 0 { blocks.append(x) } else { y = y + x }
    let ff = mixDepth(blocks, y, tensors["ffn_res_query"]!).squeezed(axis: 1)
    let routed = experts(normalized(control(ff, messages, 3), tensors["ffn_norm"]!))
    if routed.dim(0) < y.dim(0) {
      let start = y.dim(0) - routed.dim(0)
      y = y[start...]
      blocks = blocks.map { $0[start...] }
    }
    return y + visit.convolve(routed, tensors["ffn_post_conv"]!, 3)
  }
}

final class MajoranaModel: Module, LLMModel, AlignedVisitPrefixModel {
  let alignedVisitPrefixIdentity = UUID()
  let alignedVisitPrefixLength = 512
  // Keep the short edit fallback. Both checkpoints share the retained-byte budget.
  let extendedVisitPrefixLimit = 2048
  private let embedding: PackedGather
  private let layers: [MajoranaLayer]
  private let banks: [MajoranaProjection]
  private let tokNorm, query, norm, rowScale, indices, dense: MLXArray
  var loraLayers: [Module] { [] }
  var maximumSupportedDecodeBatchSize: Int? { 1 }
  var recommendedPrefillStepSize: Int? { 128 }
  var supportsWholeForwardCompilation: Bool { false }

  init(_ weights: MajoranaWeights) throws {
    embedding = try PackedGather(
      Embedding(weights.data, weights.directory), directory: weights.directory)
    layers = try (0..<24).map { try MajoranaLayer(weights, index: $0) }
    banks = try (0..<3).map { try MajoranaProjection(weights, "output", bank: $0) }
    tokNorm = try weights.read("token_embd_norm.weight")
    query = try weights.read("output_res_query.weight")
    norm = try weights.read("output_norm.weight")
    rowScale = try weights.read("output.trellis_rs")
    indices = try weights.read("output.trellis_idx")[0..<200058]
    dense = try weights.read("output.trellis_dense")
    super.init()
  }

  func newCache(parameters: GenerateParameters?) -> [KVCache] {
    (0..<48).map { _ in MajoranaVisit() }
  }

  func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
    let visits = (cache ?? newCache(parameters: nil)) as! [MajoranaVisit]
    var cursor = 0
    var x = normalized(embedding(inputs), tokNorm)
    var blocks = [MLXArray]()
    func run(_ range: Range<Int>, _ bank: [MLXArray] = []) {
      for i in range {
        x = layers[i].forward(x, &blocks, visits[cursor], bank: bank)
        cursor += 1
      }
    }
    run(0..<6)
    let prelude = x
    let initial = blocks
    run(6..<18)
    for _ in 1..<3 {
      let bank = Array(blocks.dropFirst(initial.count + 1)) + [x]
      x = prelude
      blocks = initial
      run(6..<18, bank)
    }
    run(18..<24)
    let last = mixDepth(blocks, x, query)[(-1)..., 0, 0...]
    let hidden = normalized(last, norm)
    let packed = concatenated(banks.map { $0(hidden) }, axis: 1) * rowScale
    let logits = take(concatenated([packed, matmul(hidden, dense.T)], axis: 1), indices, axis: 1)
    return (30 * tanh(logits / 30)).reshaped(1, 1, 200058)
  }
}
