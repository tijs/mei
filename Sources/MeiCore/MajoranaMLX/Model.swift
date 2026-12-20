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
  // Only this visit owns these mutable Swift handles. Expose slices for state
  // and attention so copied visits and in-flight work retain immutable views.
  private var globalStorage = [MLXArray]()
  // The attention window can be a slice of a larger allocation. vMLX
  // budgets retained snapshots using the larger of innerState and state.
  // Expose the backing arrays here, but serialize only the logical window.
  private var windowStorage: [MLXArray]?
  override func innerState() -> [MLXArray] {
    (windowStorage ?? kv) + history.compactMap { $0 }
  }
  override var state: [MLXArray] {
    get { kv + history.compactMap { $0 } }
    set {
      precondition(newValue.isEmpty || newValue.count == 6)
      windowStorage = nil
      globalStorage.removeAll()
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
    visit.windowStorage = windowStorage
    visit.kv = kv
    visit.history = history
    return visit
  }

  private static let relativeMask = MLXFast.metalKernel(
    name: "mei_majorana_relative_mask",
    inputNames: ["bias", "sink", "cfg"], outputNames: ["result"],
    source: """
      uint c=thread_position_in_grid.x, row=thread_position_in_grid.y;
      uint count=cfg[0], n=cfg[1], h=row/n, j=row%n, i=j*24+h;
      int distance=int(count-n+j)-int(c);
      float v;
      if(c==count) v=sink[i];
      else if(distance<0) v=-INFINITY;
      else if(distance>=1024) v=cfg[2] ? -INFINITY : 0.f;
      else v=bias[i*cfg[3]+uint(distance)];
      result[row*(count+1)+c]=half(v);
      """)

  // The last column belongs to the attention sink. Beyond the learned
  // 1024 relative positions, global layers have zero bias and local layers
  // exclude the key. Compute the final half mask without a distance matrix.
  static func attentionMask(
    bias: MLXArray, sink: MLXArray, count: Int, local: Bool
  ) -> MLXArray {
    let n = bias.dim(0)
    let cfg = MLXArray([count, n, local ? 1 : 0, bias.dim(-1)].map(UInt32.init))
    return relativeMask(
      [bias, sink, cfg], grid: (count + 1, n * 24, 1),
      threadGroup: (min(128, count + 1), 1, 1),
      outputShapes: [[1, 24, n, count + 1]], outputDTypes: [.float16])[0]
  }

  func append(_ key: MLXArray, _ value: MLXArray, local: Bool) -> (MLXArray, MLXArray) {
    let incoming = [key, value].map { $0.asType(.float16) }
    // Keep all prefix snapshots through extendedVisitPrefixLimit tightly packed.
    if !local, offset >= 2048, key.dim(2) <= 128, kv.count == 2,
       kv[0].dim(2) == offset, kv[1].dim(2) == offset {
      let end = offset + key.dim(2)
      if globalStorage.isEmpty || globalStorage[0].dim(2) <= end {
        // Fresh zero tail leaves one unused row for the attention sink.
        let step = key.dim(2) == 1 ? 128 : 512
        let capacity = ((end + step - 1) / step) * step + 1
        let tail = MLXArray.zeros([1, 8, capacity - end, 128], dtype: .float16)
        globalStorage = zip(kv, incoming).map { concatenated([$0, $1, tail], axis: 2) }
      } else {
        kv.removeAll(keepingCapacity: true)
        for i in 0..<2 {
          globalStorage[i][0..., 0..., offset..<end, 0...] = incoming[i]
        }
      }
      offset = end
      kv = globalStorage.map { $0[0..., 0..., 0..<end, 0...] }
      return (globalStorage[0][0..., 0..., 0...end, 0...],
              globalStorage[1][0..., 0..., 0...end, 0...])
    }
    globalStorage.removeAll()
    // Include the attention sink in the same allocation as the new tokens.
    // The persistent view excludes the sink and any expired local tokens.
    let sink = MLXArray.zeros([1, 8, 1, 128], dtype: .float16)
    let padded = kv.isEmpty
      ? incoming.map { concatenated([$0, sink], axis: 2) }
      : zip(kv, incoming).map { concatenated([$0, $1, sink], axis: 2) }
    offset += key.dim(2)
    let end = padded[0].dim(2) - 1
    let start = local ? max(0, end - 1023) : 0
    windowStorage = start > 0 ? padded : nil
    kv = padded.map { $0[0..., 0..., start..<end, 0...] }
    return (padded[0], padded[1])
  }

  // Decode only. Keep the four taps in order, with a rounded product
  // before each addition, just like the separate MLX operations below.
  private static let stepConvolution = MLXFast.metalKernel(
    name: "mei_majorana_step_conv",
    inputNames: ["rows", "current", "weight", "dynamic"], outputNames: ["result", "nextRows"],
    source: """
      uint i=thread_position_in_grid.x, channels=threads_per_grid.x;
      float y=current[i];
      nextRows[i]=rows[channels+i];
      nextRows[channels+i]=rows[2*channels+i];
      nextRows[2*channels+i]=current[i];
      for(uint k=0;k<4;k++) {
        float z=k==3 ? current[i] : rows[k*channels+i];
        volatile float product=z*float(weight[4*i+k]);
        y+=product;
        if(Dynamic) {
          volatile float correction=z*float(dynamic[(i/128)*4+3-k]);
          y+=correction;
        }
      }
      result[i]=y*as_type<float>(uint(Scale));
      """)

  func convolve(_ x: MLXArray, _ weight: MLXArray, _ index: Int, dynamic: MLXArray? = nil)
    -> MLXArray
  {
    let n = x.dim(0)
    let c = x.dim(1)
    let rows = history[index] ?? MLXArray.zeros([3, c])
    let scale = 1 / sqrt(Float(dynamic == nil ? 5 : 9))
    if n == 1 {
      // Write the next history alongside the output. A snapshot can still
      // refer to the previous rows, so never shift them in place.
      let pair = Self.stepConvolution(
        [rows, x, weight, dynamic ?? x],
        template: [("Dynamic", dynamic != nil), ("Scale", Int(scale.bitPattern))],
        grid: (c, 1, 1), threadGroup: (128, 1, 1),
        outputShapes: [[1, c], [3, c]], outputDTypes: [.float32, .float32])
      history[index] = pair[1]
      return pair[0]
    }
    let all = concatenated([rows, x])
    history[index] = all[n...].contiguous()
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
  mixStates(normalized(stacked(blocks + [current], axis: 1)), query)
}

private func mixStates(_ states: MLXArray, _ query: MLXArray) -> MLXArray {
  let scores = matmul(query.reshaped(-1, 2304), states.transposed(0, 2, 1)) / Float(48)
  return matmul(softmax(scores, axis: -1), states)
}

enum MajoranaAttentionClip {
  // Match MLX's FP32 sum order for one token. A SIMD group reduces a
  // 128-wide head, while one thread reduces a 16-wide relative head.
  // Round each square separately and use the same precise sqrt as MLX.
  private static let stepClip = MLXFast.metalKernel(
    name: "mei_majorana_step_clip", inputNames: ["x"], outputNames: ["result"],
    source: """
      uint i=thread_position_in_grid.x;
      if(Wide) {
        float4 v=reinterpret_cast<const device float4 *>(x)[i];
        volatile float4 sq=v*v;
        float total=simd_sum(((sq.x+sq.y)+sq.z)+sq.w);
        float factor=22.627417f/max(metal::precise::sqrt(total),22.627417f);
        reinterpret_cast<device float4 *>(result)[i]=v*factor;
      } else {
        float total=0;
        for(uint j=0;j<16;j++) {
          float v=x[i*16+j];
          volatile float sq=v*v;
          total+=sq;
        }
        float factor=8.0f/max(metal::precise::sqrt(total),8.0f);
        for(uint j=0;j<16;j++) result[i*16+j]=x[i*16+j]*factor;
      }
      """)

  static func apply(_ x: MLXArray, _ limit: Float) -> MLXArray {
    let wide = x.shape == [1, 24, 128] || x.shape == [1, 8, 1, 128]
    let relative = x.shape == [1, 24, 16]
    if x.dtype == .float32 && ((wide && limit == 22.627417) || (relative && limit == 8)) {
      return Self.stepClip([x], template: [("Wide", wide)],
        grid: (x.size / (wide ? 4 : 16), 1, 1), threadGroup: (128, 1, 1),
        outputShapes: [x.shape], outputDTypes: [.float32])[0]
    }
    return x * (limit / maximum(sqrt(sum(x * x, axis: -1, keepDims: true)), limit))
  }
}

enum MajoranaRouting {
  // MLX partitions by stable sorting. Select only the eight winners in
  // one SIMD group, breaking ties by original index. Bias affects rank
  // only. Reproduce the sequential FP32 sum over the [1, 8] scores.
  private static let selectExperts = MLXFast.metalKernel(
    name: "mei_route_step", inputNames: ["raw","bias"],outputNames:["ids","weights"],
    source: """
      uint lane=thread_position_in_grid.x;
      float4 s,rank;
      for(uint k=0;k<4;k++) {
        uint j=4*lane+k;
        float z=raw[j], y=1.0f/(1.0f+metal::precise::exp(abs(z)));
        s[k]=z<0 ? y : 1.0f-y;
        rank[k]=s[k]+bias[j];
      }
      float selected[8];
      for(uint r=0;r<8;r++) {
        float best=simd_max(max(max(rank.x,rank.y),max(rank.z,rank.w)));
        uint j=128;
        for(uint k=0;k<4;k++) if(rank[k]==best) j=min(j,4*lane+k);
        uint pick=min(127u,simd_min(j));
        selected[r]=simd_shuffle(s[pick%4],ushort(pick/4));
        if(lane==pick/4) rank[pick%4]=-INFINITY;
        if(lane==r) ids[r]=pick;
      }
      float total=0;
      for(uint k=0;k<8;k++) total+=selected[k];
      if(lane<8) weights[lane]=selected[lane]*(8.0f/total);
      """)

  static func singleToken(_ logits: MLXArray, bias: MLXArray) -> (MLXArray, MLXArray) {
    precondition(logits.shape == [1, 128] && bias.size == 128)
    let pair = selectExperts(
      [logits, bias], grid: (32, 1, 1), threadGroup: (32, 1, 1),
      outputShapes: [[1, 8], [1, 8]], outputDTypes: [.uint32, .float32])
    return (pair[0], pair[1])
  }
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
    // Forget and gain consume the same low-rank gate. Pack them once
    // and keep only the combined matrix for each loop control.
    for key in ["q", "k", "v", "ffn"] {
      let base = "loop_" + key + "_ctrl_"
      if let forget = dense[base + "forget"], let gain = dense[base + "gain"] {
        let pair = concatenated([forget, gain], axis: 0)
        MLX.eval(pair)
        dense[base + "pair"] = pair
        dense[base + "forget"] = nil
        dense[base + "gain"] = nil
      }
    }
    // A single batched GEMV per stage handles the three attention controls
    // during decode. Keep views for the original prefill reductions.
    for suffix in ["down", "pair"] {
      let keys = ["q", "k", "v"].map { "loop_" + $0 + "_ctrl_" + suffix }
      if dense[keys[0]] != nil {
        let stack = stacked(keys.map { dense[$0]! })
        MLX.eval(stack)
        dense["qkv_" + suffix] = stack
        // Integer indexing uses take and would retain a second 81 MiB.
        for (i, key) in keys.enumerated() {
          dense[key] = stack[i..<(i + 1)].squeezed(axis: 0)
        }
      }
    }
    tensors = dense
    projections = packed
  }

  private func linear(_ name: String, _ x: MLXArray) -> MLXArray {
    // Larger GEMMs round differently. Keep the original reduction
    // geometry for both router scores and loop-control messages.
    let rows = name == "ffn_gate_inp" ? 128 : 256
    if x.dim(0) > rows {
      return concatenated(stride(from: 0, to: x.dim(0), by: rows).map { start in
        matmul(x[start..<min(start + rows, x.dim(0))], tensors[name]!.T)
      }, axis: 0)
    }
    return matmul(x, tensors[name]!.T)
  }

  // Preserve rounding of the two products and subtraction before adding gain.
  private static let applyControl = MLXFast.metalKernel(
    name: "mei_majorana_control", inputNames: ["x", "msg", "pair"], outputNames: ["result"],
    source: """
      uint i=thread_position_in_grid.x, j=i+(i/2304)*2304;
      volatile float forget=x[i]*metal::precise::tanh(pair[j]);
      volatile float gain=msg[i]*metal::precise::tanh(pair[j+2304]);
      volatile float remaining=x[i]-forget;
      result[i]=remaining+gain;
      """)

  private func control(_ x: MLXArray, _ messages: MLXArray?, _ j: Int) -> MLXArray {
    guard let messages else { return x }
    let message = messages[0..., j, 0...]
    let prefix = "loop_" + ["q", "k", "v", "ffn"][j] + "_ctrl_"
    let gate = linear(prefix + "down", concatenated([normalized(x), normalized(message)], axis: 1))
    let pair = linear(prefix + "pair", gate)
    return Self.applyControl(
      [x, message, pair], grid: (x.size, 1, 1), threadGroup: (128, 1, 1),
      outputShapes: [x.shape], outputDTypes: [.float32])[0]
  }

  private func controlledInputs(_ raw: MLXArray, _ messages: MLXArray) -> [MLXArray] {
    // Local attention shares one residual across Q/K/V. Global attention
    // provides three distinct rows. Both have separate message gates.
    let source = raw.reshaped(-1, 2304)
    let x = broadcast(source, to: [3, 2304])
    let msg = messages[0, 0..<3, 0...]
    let streams = concatenated(
      [broadcast(normalized(source), to: [3, 2304]), normalized(msg)], axis: 1)
    let gate = matmul(streams.reshaped(3, 1, 4608), tensors["qkv_down"]!.transposed(0, 2, 1))
    let pair = matmul(gate, tensors["qkv_pair"]!.transposed(0, 2, 1))
    let y = Self.applyControl(
      [x, msg, pair], grid: (3 * 2304, 1, 1), threadGroup: (128, 1, 1),
      outputShapes: [[3, 2304]], outputDTypes: [.float32])[0]
    if local {
      let result = normalized(y, tensors["attn_norm"]!)
      return (0..<3).map { result[$0..<($0 + 1)] }
    }
    let names = ["attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"]
    return (0..<3).map { i in normalized(y[i..<(i + 1)], tensors[names[i]]!) }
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
    let k = MajoranaAttentionClip.apply(kv("attn_k", 0), 22.627417)
    let v = normalized(kv("attn_v", 1))
    let x = inputs[0]
    let q = MajoranaAttentionClip.apply(
      projections["attn_q"]!(x).reshaped(n, 24, 128) * tensors["attn_q_clip"]!, 22.627417)
    let rel = MajoranaAttentionClip.apply(
      projections["attn_rel"]!(x).reshaped(n, 24, 16) * tensors["attn_rel_clip"]!, 8)
    func attend(_ k: MLXArray, _ v: MLXArray, _ q: MLXArray, _ rel: MLXArray, _ x: MLXArray) -> MLXArray {
      let (keys, values) = visit.append(k, v, local: local)
      let mask = MajoranaVisit.attentionMask(
        bias: linear("attn_rel_bias", rel), sink: linear("attn_sink_proj", x),
        count: keys.dim(2) - 1, local: local)
      return MLXFast.scaledDotProductAttention(
        queries: q.reshaped(1, x.dim(0), 24, 128).transposed(0, 2, 1, 3).asType(.float16),
        keys: keys, values: values,
        scale: 1 / sqrt(Float(128)),
        mask: .array(mask))
    }
    let y: MLXArray
    if n > 128 {
      func part(_ r: Range<Int>) -> MLXArray {
        attend(k[0..., 0..., r, 0...], v[0..., 0..., r, 0...], q[r], rel[r], x[r])
      }
      y = concatenated(stride(from: 0, to: n, by: 128).map { part($0..<min(n, $0 + 128)) }, axis: 2)
    } else {
      y = attend(k, v, q, rel, x)
    }
    let gated =
      y.transposed(0, 2, 1, 3).reshaped(n, 3072).asType(.float32)
      * sigmoid(projections["attn_gate"]!(x))
    return visit.convolve(projections["attn_output"]!(gated), tensors["attn_post_conv"]!, 2)
  }

  private func experts(_ x: MLXArray, visitIndex: Int) -> MLXArray {
    if x.dim(0) == 1 {
      let (ids, weights) = MajoranaRouting.singleToken(
        linear("ffn_gate_inp", x), bias: tensors["exp_probs_b"]!)
      return dispatch(x, ids, weights, visitIndex: visitIndex)
    }
    let scores = sigmoid(linear("ffn_gate_inp", x))
    let ids = argPartition(-(scores + tensors["exp_probs_b"]!), kth: 7, axis: -1)[0..., 0..<8]
      .asType(.uint32)
    let selected = takeAlong(scores, ids, axis: -1)
    let weights = selected * (8 / sum(selected, axis: -1, keepDims: true))
    // Only the last visit can discard rows. Its four-tap convolution
    // needs four expert outputs, three of which become history. Keep
    // routing at full size to preserve the original matrix reduction.
    if index == 23 && x.dim(0) > 4 {
      return dispatch(x[(-4)...], ids[(-4)...], weights[(-4)...], visitIndex: visitIndex)
    }
    return dispatch(x, ids, weights, visitIndex: visitIndex)
  }

  private func dispatch(_ x: MLXArray, _ ids: MLXArray, _ weights: MLXArray, visitIndex: Int) -> MLXArray {
    let runs = MajoranaProjection.expertRuns(ids, visitIndex: visitIndex)
    let pair = projections["ffn_gate_up_exps"]!(x, ids, runs: runs)
    let down = projections["ffn_down_exps"]!(pair, ids, runs: runs, activatePair: true)
    return sum(down * weights.expandedDimensions(axis: 2), axis: 1)
  }

  func forward(
    _ x: MLXArray, _ blocks: inout [MLXArray], _ visit: MajoranaVisit,
    messageStates: MLXArray?, visitIndex: Int
  ) -> MLXArray {
    let messages = messageStates.map { mixStates($0, tensors["loop_msg_query"]!) }
    let mixed = tensors["attn_res_query"].map { mixDepth(blocks, x, $0) }
    let inputs: [MLXArray]
    if let messages, x.dim(0) == 1 {
      inputs = controlledInputs(mixed ?? x, messages)
    } else {
      inputs = (0..<3).map { i in
        let raw = mixed?[0..., local ? 0 : i, 0...] ?? x
        return normalized(
          control(raw, messages, i),
          tensors[
            local ? "attn_norm" : ["attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"][i]]!)
      }
    }
    var y = attention(inputs, visit)
    if index % 6 == 0 { blocks.append(x) } else { y = y + x }
    let ff = mixDepth(blocks, y, tensors["ffn_res_query"]!).squeezed(axis: 1)
    let routed = experts(normalized(control(ff, messages, 3), tensors["ffn_norm"]!), visitIndex: visitIndex)
    if routed.dim(0) < y.dim(0) {
      let start = y.dim(0) - routed.dim(0)
      y = y[start...]
      blocks = blocks.map { $0[start...] }
    }
    return y + visit.convolve(routed, tensors["ffn_post_conv"]!, 3)
  }
}

final class MajoranaModel: Module, LLMModel, AlignedVisitPrefixModel {
  // Keep the coordinator's 256-token checkpoint geometry. Only combine
  // adjacent whole chunks inside each independently prepared segment.
  private final class Prefiller: Module, LLMModel {
    let owner: MajoranaModel
    init(_ owner: MajoranaModel) { self.owner = owner }
    var loraLayers: [Module] { [] }
    func newCache(parameters: GenerateParameters?) -> [KVCache] {
      owner.newCache(parameters: parameters)
    }
    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
      owner(inputs, cache: cache)
    }
  }

  func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
    try Prefiller(self).prepare(input, cache: cache, windowSize: windowSize == 256 ? 512 : windowSize)
  }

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
  var recommendedPrefillStepSize: Int? { 256 }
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
    // Keep the original tail geometry, especially for single-token decode.
    let length = inputs.dim(1)
    if length > 256 && length < 512 {
      _ = self(inputs[0..., 0..<256], cache: visits)
      return self(inputs[0..., 256...], cache: visits)
    }
    if 128 < length && length < 256 {
      _ = self(inputs[0..., 0..<128], cache: visits)
      return self(inputs[0..., 128...], cache: visits)
    }
    // During decode, overlap GPU work with construction of the next
    // visits. Short prompt tails keep a single submission.
    let interval = length == 1 ? 3 : (length > 256 ? 2 : 6)
    var cursor = 0
    var x = normalized(embedding(inputs), tokNorm)
    var blocks = [MLXArray]()
    func run(_ range: Range<Int>, _ bank: [MLXArray] = []) {
      // Each layer has its own query but reads the same normalized
      // states from the preceding pass through the loop.
      let messageStates = bank.isEmpty ? nil : normalized(stacked(bank, axis: 1))
      for i in range {
        x = layers[i].forward(x, &blocks, visits[cursor], messageStates: messageStates, visitIndex: cursor)
        cursor += 1
        // Submit wider batches more frequently to bound
        // temporary storage while the CPU builds the next block.
        if (length == 1 || length >= 256) && cursor < visits.count && cursor.isMultiple(of: interval) {
          MLX.asyncEval([x] + visits[(cursor - interval)..<cursor].flatMap { $0.state })
        }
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
