import Foundation
import Metal
import Synchronization

/// One graph owns one sequence. The CPU binds the checkpoint once. During
/// decode only the token/position pair and the final scores cross the boundary.
@available(macOS 26, *)
final class NeutrinoDecodeGraph {
  private typealias Address = UInt64
  private struct Job {
    let pipeline: MTLComputePipelineState
    let args: [Address]
    let grid, group: MTLSize
    let depth: Int
  }
  private let device: MTLDevice
  private let queue: MTL4CommandQueue
  private let library: MTLLibrary
  private let allocator: MTL4CommandAllocator
  private let residency: MTLResidencySet
  private let stepInfo, output: MTLBuffer
  private var pipelines = [String: MTLComputePipelineState]()
  private var recorded: MTLIndirectCommandBuffer?
  private var commandCount = 0
  private var jobs = [Job]()
  private var ready = [Address: Int]()
  private var buffers = [MTLBuffer]()
  private var page: MTLBuffer?
  private var used = 0
  private var weights = [Int: Address]()
  private var constants = [Data: Address]()
  private var tiers: Address = 0
  private var position = 0
  private var poisoned = false
  private let lock = NSLock()

  private let expandCore: Bool
  private var uploadPipelines = [String: MTLComputePipelineState]()

  init(model: NeutrinoWeights, device: MTLDevice, expandCore: Bool = false) throws {
    self.expandCore = expandCore
    guard device.supportsFamily(.metal4), let q = device.makeMTL4CommandQueue(),
      let allocator = device.makeCommandAllocator(),
      let info = device.makeBuffer(length: 8, options: .storageModeShared),
      let output = device.makeBuffer(length: 200058 * 4, options: .storageModeShared)
    else {
      throw NeutrinoFormatError("Metal 4 decode resources unavailable")
    }
    self.device = device
    self.queue = q
    self.allocator = allocator
    self.stepInfo = info
    self.output = output
    residency = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
    let options = MTLCompileOptions()
    options.languageVersion = .version4_0
    library = try device.makeLibrary(
      source: NeutrinoMetal.source + "\n" + NeutrinoDecodeKernels.source,
      options: options)
    try build(model)
    uploadPipelines.removeAll()
    jobs.sort { $0.depth < $1.depth }
    ready.removeAll()
    for buffer in buffers + [info, output] { residency.addAllocation(buffer) }
    try recordCommands()
    residency.commit()
  }

  /// Encode the static bindings once. Only stepInfo changes between submissions.
  private func recordCommands() throws {
    let descriptor = MTLIndirectCommandBufferDescriptor()
    descriptor.commandTypes = .concurrentDispatchThreads
    descriptor.inheritPipelineState = false
    descriptor.inheritBuffers = false
    descriptor.maxKernelBufferBindCount = jobs.map { $0.args.count }.max() ?? 0
    guard let icb = device.makeIndirectCommandBuffer(
      descriptor: descriptor, maxCommandCount: jobs.count, options: .storageModeShared
    ) else {
      throw NeutrinoFormatError("Indirect dispatch unavailable")
    }
    // A tensor can be a slice of a page or a full allocation.
    let allocations = (buffers + [stepInfo, output]).sorted { $0.gpuAddress < $1.gpuAddress }
    func binding(_ address: Address) throws -> (MTLBuffer, Int) {
      var low = 0, high = allocations.count
      while low < high {
        let middle = (low + high) / 2
        let buffer = allocations[middle]
        if address < buffer.gpuAddress {
          high = middle
        } else if address - buffer.gpuAddress >= buffer.length {
          low = middle + 1
        } else {
          return (buffer, Int(address - buffer.gpuAddress))
        }
      }
      throw NeutrinoFormatError("Missing indirect buffer")
    }
    var depth = 0
    for (index, job) in jobs.enumerated() {
      let command = icb.indirectComputeCommandAt(index)
      if depth != job.depth {
        command.setBarrier()
        depth = job.depth
      }
      command.setComputePipelineState(job.pipeline)
      for (slot, address) in job.args.enumerated() {
        let (buffer, offset) = try binding(address)
        command.setKernelBuffer(buffer, offset: offset, at: slot)
      }
      command.concurrentDispatchThreads(job.grid, threadsPerThreadgroup: job.group)
    }
    commandCount = jobs.count
    jobs.removeAll()
    recorded = icb
    // Metal 4 requires explicit residency for indirect pipelines as well as data.
    residency.addAllocation(icb)
    for pipeline in pipelines.values { residency.addAllocation(pipeline) }
  }

  /// Pack small tensors and temporaries into aligned pages. Large tensors
  /// use their own buffers, all owned until the final feedback callback.
  private func allocate(_ bytes: Int, source: Data? = nil) throws -> Address {
    let size = (bytes + 255) & ~255
    if size > 1 << 20 {
      guard let buffer = device.makeBuffer(length: size, options: .storageModeShared) else {
        throw NeutrinoFormatError("Cannot allocate decode tensor")
      }
      if let source {
        source.copyBytes(to: buffer.contents().assumingMemoryBound(to: UInt8.self), count: bytes)
      }
      buffers.append(buffer)
      return buffer.gpuAddress
    }
    if used + size > (page?.length ?? 0) {
      guard let next = device.makeBuffer(length: 8 << 20, options: .storageModeShared) else {
        throw NeutrinoFormatError("Cannot allocate decode arena")
      }
      buffers.append(next)
      page = next
      used = 0
    }
    guard let page else { throw NeutrinoFormatError("Empty tensor") }
    if let source {
      source.copyBytes(
        to: page.contents().advanced(by: used).assumingMemoryBound(to: UInt8.self), count: bytes)
    }
    defer { used += size }
    return page.gpuAddress + UInt64(used)
  }

  // Every checkpoint slice uses absolute offsets into the same validated file.
  private func w(_ data: Data) throws -> Address {
    if let address = weights[data.startIndex] { return address }
    let address = try allocate(data.count, source: data)
    weights[data.startIndex] = address
    return address
  }

  // Transpose once on upload so adjacent lanes read the same position.
  // The repeated core visits share the transformed matrix.
  private func biasColumns(_ data: Data) throws -> Address {
    if let address = weights[data.startIndex] { return address }
    let values = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    var columns = [Float](repeating: 0, count: 16384)
    for j in 0..<1024 {
      for t in 0..<16 { columns[j * 16 + t] = values[t * 1024 + j] }
    }
    let address = try constant(columns)
    weights[data.startIndex] = address
    return address
  }

  // Convert one matrix at a time during graph construction. Keep only the
  // result resident, even when the recurrent core revisits this layer.
  private func convert(
    _ name: String, _ payload: Data, _ arguments: [Data], bytes: Int, threads: Int
  ) throws -> Address {
    if let hit = weights[payload.startIndex] { return hit }
    try Task.checkCancellation()
    if uploadPipelines[name] == nil, let function = library.makeFunction(name: name) {
      uploadPipelines[name] = try device.makeComputePipelineState(function: function)
    }
    guard let pipeline = uploadPipelines[name],
      let result = device.makeBuffer(length: bytes, options: .storageModeShared),
      let command = device.makeCommandBuffer()
    else { throw NeutrinoFormatError("Matrix expansion unavailable") }
    let inputs = try ([payload] + arguments).map { data in
      try data.withUnsafeBytes { raw -> MTLBuffer in
        guard let base = raw.baseAddress,
          let buffer = device.makeBuffer(bytes: base, length: raw.count, options: .storageModeShared)
        else { throw NeutrinoFormatError("Cannot upload expansion input") }
        return buffer
      }
    }
    let temporary = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
    let descriptor = MTL4ArgumentTableDescriptor()
    descriptor.maxBufferBindCount = inputs.count + 1
    let table = try device.makeArgumentTable(descriptor: descriptor)
    for (index, buffer) in ([result] + inputs).enumerated() {
      temporary.addAllocation(buffer)
      table.setAddress(buffer.gpuAddress, index: index)
    }
    temporary.commit()
    allocator.reset()
    command.beginCommandBuffer(allocator: allocator)
    command.useResidencySet(temporary)
    guard let encoder = command.makeComputeCommandEncoder() else {
      throw NeutrinoFormatError("Missing expansion encoder")
    }
    encoder.setComputePipelineState(pipeline)
    encoder.setArgumentTable(table)
    encoder.dispatchThreads(
      threadsPerGrid: MTLSize(width: threads, height: 1, depth: 1),
      threadsPerThreadgroup: MTLSize(width: min(256, pipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
    encoder.endEncoding()
    command.endCommandBuffer()
    try submit(command, resources: [temporary, table, pipeline, result] + inputs.map { $0 as AnyObject })
    buffers.append(result)
    weights[payload.startIndex] = result.gpuAddress
    return result.gpuAddress
  }

  private func expand(
    _ payload: Data, _ descriptors: [UInt32], _ levels: Data, rows: Int, columns: Int
  ) throws -> Address {
    // Negating -128 would overflow the signed byte representation.
    guard !levels.contains(128) else { throw NeutrinoFormatError("Cannot expand asymmetric codebook") }
    let tiles = UInt32(rows / 32 * (columns / 576))
    let arguments = [
      descriptors.withUnsafeBytes { Data($0) }, Data(try wrappedNeutrinoLevels(levels)),
      withUnsafeBytes(of: tiles) { Data($0) },
    ]
    let bytes = descriptors.count / 2 * rows * columns
    return try convert("expandTiles", payload, arguments, bytes: bytes, threads: bytes / 64)
  }

  private func constant<T>(_ values: [T]) throws -> Address {
    let data = values.withUnsafeBytes { Data($0) }
    if let address = constants[data] { return address }
    let address = try allocate(data.count, source: data)
    constants[data] = address
    return address
  }

  private func cfg(_ values: Int...) throws -> Address { try constant(values.map(UInt32.init)) }

  private func emit(
    _ name: String, _ args: [Address], _ width: Int,
    _ threads: Int = 128, height: Int = 1
  ) throws {
    if pipelines[name] == nil {
      guard let fn = library.makeFunction(name: name) else { throw NeutrinoFormatError(name) }
      let descriptor = MTLComputePipelineDescriptor()
      descriptor.computeFunction = fn
      descriptor.supportIndirectCommandBuffers = true
      pipelines[name] = try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
    }
    guard let pipeline = pipelines[name], pipeline.threadExecutionWidth == 32,
      threads * height <= pipeline.maxTotalThreadsPerThreadgroup
    else {
      throw NeutrinoFormatError("Unsupported decode pipeline " + name)
    }
    // Scratch tensors have a single producer. Dispatch independent branches
    // together, with one device barrier per dependency level.
    let depth = args.compactMap { ready[$0] }.max() ?? 0
    switch name {
    case "transform", "pairedNF4", "decodeGrouped", "decodeBlock", "stripedBlock": ready[args[4]] = depth + 1
    case "normRotate", "mixNorm":
      for output in args.suffix(2) { ready[output] = depth + 1 }
    case "selectRoutes":
      for output in args.suffix(3) { ready[output] = depth + 1 }
    default: ready[args[args.count - 1]] = depth + 1
    }
    jobs.append(
      Job(
        pipeline: pipeline, args: args,
        grid: MTLSize(width: width, height: height, depth: 1),
        group: MTLSize(width: threads, height: height, depth: 1), depth: depth))
  }

  private func row(_ name: String, _ inputs: [Address], _ n: Int = 2304) throws -> Address {
    let y = try allocate(n * 4)
    try emit(name, inputs + [y], n)
    return y
  }

  private func rotate(
    _ x: Address, _ r: NeutrinoRotation, inverse: Bool = false,
    count: Int = 1
  ) throws -> Address {
    guard [1152, 2304, 3072].contains(r.signs.count) else {
      throw NeutrinoFormatError("Unsupported rotation width")
    }
    let y = try allocate(r.signs.count * count * 4)
    try emit(
      "transform",
      [
        x, constant(r.signs), constant(r.mixing), cfg(r.signs.count, inverse ? 1 : 0),
        y, stepInfo.gpuAddress, tiers,
      ], count * 256, 256)
    return y
  }

  private func dense(_ matrix: Data, _ x: Address, _ n: Int, half: Bool = true) throws -> Address {
    guard n == 32 || n == 64 || n.isMultiple(of: 128) && n > 0 else {
      throw NeutrinoFormatError("Unsupported dense row width")
    }
    let rows = matrix.count / n / (half ? 2 : 4)
    let y = try allocate(rows * 4)
    let weights = try w(matrix)
    let configuration = try cfg(n, half ? 1 : 0)
    if (n == 2304 || n == 3072) && rows <= 128 {
      // Few output rows would leave most SIMD groups idle. Split each row
      // over a full threadgroup, matching the 16 partial sums in longDense.
      try emit("longDense", [weights, x, configuration, x, y], rows * 128, 128)
    } else {
      try emit("dense", [weights, x, configuration, y], rows * min(32, n / 4), 128)
    }
    return y
  }

  private func norm(_ x: Address, _ scale: Data) throws -> Address {
    let y = try allocate(2304 * 4)
    try emit("normalizeRows", [x, w(scale), y], 256, 256)
    return y
  }

  private func mix(_ states: [Address], _ query: Address) throws -> Address {
    guard (1...5).contains(states.count) else { throw NeutrinoFormatError("Invalid depth bank") }
    let y = try allocate(2304 * 4)
    let padded = states + Array(repeating: states[0], count: 5 - states.count)
    let threads = states.count * 64
    try emit("mixRows", padded + [query, cfg(states.count), y], threads, threads)
    return y
  }

  private func grouped(_ matrix: NeutrinoGroupedWeights, _ x: Address) throws -> Address {
    let y = try allocate(matrix.rows * 4)
    if matrix.format == .nf4 && matrix.columns.isMultiple(of: 256) {
      let groups = UInt32(matrix.columns / 128)
      let count = matrix.rows * matrix.columns / 8
      // Transpose scales into the same allocation after the paired codes.
      // One lane per group is sufficient for all supported projection widths.
      guard groups <= 32 else { throw NeutrinoFormatError("Too many NF4 groups") }
      let layout = [groups, UInt32(count)].withUnsafeBytes { Data($0) }
      let values = try convert(
        "pairNF4", matrix.payload, [layout, matrix.scales],
        bytes: matrix.payload.count + matrix.scales.count, threads: count)
      let scales = values + UInt64(matrix.payload.count)
      try emit(
        "pairedNF4", [values, scales, constant(matrix.format.pairedLevels), x, y, constant([groups])],
        matrix.rows * 32, 256)
      return y
    }
    if expandCore && matrix.format == .nf5 {
      let groups = UInt32(matrix.columns / 64)
      let args = [
        matrix.format.pairedLevels.withUnsafeBytes { Data($0) },
        withUnsafeBytes(of: groups) { Data($0) },
      ]
      let count = matrix.rows * matrix.columns
      let values = try convert("expandNF5", matrix.payload, args, bytes: count * 2, threads: count / 2)
      try emit("expandedNF5", [values, w(matrix.scales), constant([groups]), x, y],
               matrix.rows * 32, 256)
      return y
    }
    try emit(
      "decodeGrouped",
      [
        w(matrix.payload), w(matrix.scales), constant(matrix.format.pairedLevels),
        x, y, cfg(matrix.format.rawValue, matrix.columns, 1, matrix.rows),
      ],
      matrix.rows * 32, 256)
    return y
  }

  private func build(_ model: NeutrinoWeights) throws {
    let expertTable = try constant(wrappedNeutrinoLevels(model.expertLevels))
    let v = model.vocabulary
    tiers = try w(v.tiers)
    let embedding = try row(
      "embedding",
      [
        stepInfo.gpuAddress, tiers, w(v.rows), w(v.q4), w(v.sc4),
        w(v.q3), w(v.sc3), w(v.tail), w(v.tailScale), w(v.special), w(v.levels),
        constant(NeutrinoNF.nf4.levels), constant(NeutrinoNF.nf3.levels),
      ])
    var x = try norm(rotate(embedding, model.embedRotation, inverse: true), model.embeddingNorm)
    var blocks = [Address]()
    func run(_ range: Range<Int>, bank: [Address] = []) throws {
      for index in range {
        x = try visit(model, index, x, &blocks, bank, expertTable)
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
      try run(6..<18, bank: bank)
    }
    try run(18..<24)
    let hidden = try norm(mix(blocks + [x], w(model.finalQuery)), model.norm)
    let rotated = try rotate(hidden, model.headRotation)
    let a = try grouped(v.head4, rotated)
    let b = try grouped(v.head3, rotated)
    let c = try allocate(101696 * 4)
    if expandCore {
      let tail = try expand(v.headTail, [8, 0], v.levels, rows: 101696, columns: 2304)
      try emit("expandedBlock", [tail, w(v.headScale), cfg(8, 2304, 1, 101696, 0), rotated, c],
               101696, 32, height: 9)
    } else {
      try emit(
        "decodeBlock",
        [
          w(v.headTail), w(v.headScale), constant(wrappedNeutrinoLevels(v.levels)), rotated, c,
          cfg(8, 2304, 1, 101696, 0),
        ], 101696, 32, height: 9)
    }
    let d = try dense(v.headSpecial, hidden, 2304)
    try emit("finishRows", [a, b, c, d, w(v.permutation), output.gpuAddress], 200058)
  }

  private func visit(
    _ model: NeutrinoWeights, _ index: Int, _ x: Address,
    _ blocks: inout [Address], _ bank: [Address], _ expertTable: Address
  ) throws -> Address {
    let l = model.layers[index]
    let local = index % 6 != 5
    func tensor(_ key: String) throws -> Data {
      guard let data = l.side[key] else { throw NeutrinoFormatError(key) }
      return data
    }
    // A message gate needs both the original and the normalized mix.
    // Local Q, K and V share the same pair within this visit.
    var normalized = [Address: Address]()
    func inputMix(_ states: [Address], _ query: Address) throws -> Address {
      if bank.isEmpty { return try mix(states, query) }
      guard (1...4).contains(states.count) else { throw NeutrinoFormatError("Invalid core mix") }
      let raw = try allocate(2304 * 4)
      let scaled = try allocate(2304 * 4)
      let padded = states + Array(repeating: states[0], count: 5 - states.count)
      try emit("mixNorm", padded + [query, cfg(states.count), raw, scaled], 256, 256)
      normalized[raw] = scaled
      return raw
    }
    func control(_ raw: Address, _ key: String, _ slot: Int) throws -> Address {
      if bank.isEmpty { return raw }
      let offset = ((index - 6) * 4 + slot) * 2304 * 4
      let message = try inputMix(bank, w(model.messages) + UInt64(offset))
      guard let first = normalized[raw], let second = normalized[message] else {
        throw NeutrinoFormatError("Missing message gate input")
      }
      let prefix = key + "_message_gate."
      let low = try allocate(64 * 4)
      try emit(
        "longDense",
        [w(tensor(prefix + "down_proj.weight")), first, cfg(4608, 1), second, low],
        64 * 128, 128)
      let result = try allocate(2304 * 4)
      try emit(
        "controlRows",
        [
          raw, message, low, w(tensor(prefix + "forget_gate_proj.weight")),
          w(tensor(prefix + "message_gate_proj.weight")), result,
        ], 2304 * 16, 256)
      return result
    }
    var localMix: Address?
    var inputs = [Address]()
    var rotated = [Address]()
    for (slot, key) in ["q", "k", "v"].enumerated() {
      if local && bank.isEmpty && slot > 0 {
        inputs.append(inputs[0])
        rotated.append(rotated[0])
        continue
      }
      var raw = x
      if let localMix {
        raw = localMix
      } else if index > 0 {
        let q = try w(tensor("attention_input.query")) + UInt64((local ? 0 : slot) * 2304 * 4)
        raw = try inputMix(blocks + [x], q)
        if local { localMix = raw }
      }
      let input = try allocate(2304 * 4)
      let transformed = try allocate(2304 * 4)
      try emit(
        "normRotate",
        [
          control(raw, key, slot),
          w(tensor(local ? "input_layernorm.weight" : key + "_input_layernorm.weight")),
          constant(l.inputRotation.signs), constant(l.inputRotation.mixing), input, transformed,
        ], 256, 256)
      inputs.append(input)
      rotated.append(transformed)
    }
    func projection(_ name: NeutrinoAttentionWeights.Projection, _ slot: Int = 0) throws -> Address
    {
      guard let matrix = l.attention[name] else { throw NeutrinoFormatError(name.rawValue) }
      let result = try grouped(matrix.packed, rotated[slot])
      guard let correction = matrix.correction else { return result }
      let low = try dense(correction.b, inputs[slot], matrix.packed.columns)
      let corrected = try allocate(matrix.packed.rows * 4)
      try emit(
        "correctRows", [w(correction.a), low, result, corrected], matrix.packed.rows * 8, 128)
      return corrected
    }
    func conv(_ input: Address, _ taps: Data, _ n: Int = 2304, dynamic: Address? = nil) throws
      -> Address
    {
      try row(
        "convolution",
        [
          input, w(taps), dynamic ?? input, cfg(n, dynamic == nil ? 0 : 1),
          stepInfo.gpuAddress, allocate(4 * n * 4),
        ], n)
    }
    func kv(_ name: NeutrinoAttentionWeights.Projection, _ slot: Int) throws -> Address {
      let prefix = "self_attn." + name.rawValue + "_proj.sconv."
      let extra =
        local
        ? nil : try dense(tensor(prefix + "weight_proj.weight"), inputs[slot], 2304, half: false)
      return try conv(
        projection(name, slot), tensor(prefix + (local ? "conv1d.weight" : "static_weight")),
        1024, dynamic: extra)
    }
    let capacity = local ? 1025 : 8192
    let history = try allocate(capacity * 4096)
    try emit(
      "appendKV", [kv(.k, 1), kv(.v, 2), stepInfo.gpuAddress, cfg(capacity), history], 8 * 32, 32)
    func clip(_ name: NeutrinoAttentionWeights.Projection, _ scale: String, _ width: Int) throws
      -> Address
    {
      let out = try allocate(24 * width * 4)
      try emit("clipRows", [projection(name), w(tensor(scale)), cfg(width), out], 24 * 32, 32)
      return out
    }
    let q = try clip(.q, "self_attn.q_proj.norm.scale", 128)
    let rel = try clip(.rel, "self_attn.relative_position_bias.norm.scale", 16)
    let sink = try dense(tensor("self_attn.sink_proj.weight"), inputs[0], 2304, half: false)
    let attended = try allocate(3072 * 4)
    // Each of eight blocks per head writes 128 sums, a maximum and a
    // denominator. Two padding floats keep every block float4-aligned.
    let partial = try allocate(24 * 8 * 132 * 4)
    let gate = try projection(.og)
    try emit(
      "attention",
      [
        q, rel, biasColumns(tensor("self_attn.relative_position_bias.proj")), sink,
        history, stepInfo.gpuAddress, cfg(capacity), partial,
      ], 8 * 8 * 256, 256)
    try emit("mergeAttention", [partial, gate, attended], 24 * 32, 32)
    inputs.append(attended)
    rotated.append(try rotate(attended, l.outputRotation))
    let projected = try projection(.o, 3)
    let taps = try tensor("post_attention_convolution.conv1d.weight")
    let y: Address
    if index % 6 == 0 {
      blocks.append(x)
      y = try conv(projected, taps)
    } else {
      y = try row(
        "postAttention", [projected, w(taps), x, stepInfo.gpuAddress, allocate(4 * 2304 * 4)])
    }
    let mixed = try inputMix(blocks + [y], w(tensor("mlp_input.query")))
    let hidden = try norm(control(mixed, "mlp", 3), tensor("post_attention_layernorm.weight"))
    let router = try dense(tensor("mlp.gate.weight"), hidden, 2304)
    let gu = try allocate(29 * 4)
    let dn = try allocate(29 * 4)
    let scores = try allocate(8 * 4)
    try emit(
      "selectRoutes",
      [
        router, w(model.routerBias) + UInt64(index * 512), constant(l.gateUp.descriptors),
        constant(l.down.descriptors), gu, dn, scores,
      ], 32, 32)
    func experts(_ matrix: NeutrinoExpertWeights, _ input: Address, _ params: Address) throws
      -> Address
    {
      let out = try allocate(18432 * 4)
      if expandCore && (6..<18).contains(index) {
        let payload = try expand(matrix.payload, matrix.descriptors, model.expertLevels,
                                 rows: NeutrinoExpertWeights.rows, columns: matrix.columns)
        try emit("expandedBlock", [payload, w(matrix.scales), params, input, out],
                 18432, 32, height: 9)
        return out
      }
      let tiles = UInt32(NeutrinoExpertWeights.rows / 32 * (matrix.columns / 576))
      let arguments = [
        matrix.descriptors.withUnsafeBytes { Data($0) },
        withUnsafeBytes(of: tiles) { Data($0) },
      ]
      let striped = try convert(
        "stripeTiles", matrix.payload, arguments, bytes: matrix.payload.count,
        threads: Int(tiles) * NeutrinoExpertWeights.expertCount * 288)
      try emit(
        "stripedBlock", [striped, w(matrix.scales), expertTable, input, out, params],
        18432, 32, height: 9)
      return out
    }
    let pair = try experts(l.gateUp, rotate(hidden, l.gateRotation), gu)
    let rotatedDown = try allocate(8 * 1152 * 4)
    try emit(
      "actRotate",
      [pair, constant(l.downRotation.signs), constant(l.downRotation.mixing), rotatedDown],
      8 * 256, 256)
    let down = try experts(l.down, rotatedDown, dn)
    return try row(
      "postMLP",
      [
        down, scores, w(tensor("post_mlp_convolution.conv1d.weight")), y,
        stepInfo.gpuAddress, allocate(4 * 2304 * 4),
      ])
  }

  // Feedback retains all resources, including after a timeout. No Metal
  // objects are mutated by the callback.
  private struct Lifetime: @unchecked Sendable {
    let graph: NeutrinoDecodeGraph
    let command: MTL4CommandBuffer
    let resources: [AnyObject]
  }

  private func submit(_ command: MTL4CommandBuffer, resources: [AnyObject] = []) throws {
    let done = DispatchSemaphore(value: 0)
    let failure = Mutex<String?>(nil)
    let options = MTL4CommitOptions()
    let lifetime = Lifetime(graph: self, command: command, resources: resources)
    options.addFeedbackHandler { feedback in
      withExtendedLifetime(lifetime) {
        failure.withLock { $0 = feedback.error?.localizedDescription }
        done.signal()
      }
    }
    queue.commit([command], options: options)
    guard done.wait(timeout: .now() + 30) == .success else {
      poisoned = true
      throw NeutrinoFormatError("GPU decode timeout")
    }
    if let error = failure.withLock({ $0 }) {
      poisoned = true
      throw NeutrinoFormatError(error)
    }
  }

  // History kernels read at most position previous entries, and attention
  // overwrites the current KV slot before reading it. A new request can
  // reuse the allocations. Keep any device failure latched.
  func resetSequence() {
    lock.lock()
    defer { lock.unlock() }
    position = 0
  }


  func step(_ token: Int) throws -> [Float] {
    lock.lock()
    defer { lock.unlock() }
    try Task.checkCancellation()
    guard !poisoned, (0..<200058).contains(token), position < 8192,
      let recorded, let command = device.makeCommandBuffer()
    else {
      throw NeutrinoFormatError("Invalid token, exhausted context or unavailable decode graph")
    }
    let info = stepInfo.contents().assumingMemoryBound(to: UInt32.self)
    info[0] = UInt32(token)
    info[1] = UInt32(position)
    allocator.reset()
    command.beginCommandBuffer(allocator: allocator)
    command.useResidencySet(residency)
    guard let encoder = command.makeComputeCommandEncoder() else {
      throw NeutrinoFormatError("No encoder")
    }
    encoder.executeCommands(buffer: recorded, range: 0..<commandCount)
    encoder.endEncoding()
    command.endCommandBuffer()
    try submit(command)
    try Task.checkCancellation()
    let scores = Array(
      UnsafeBufferPointer(
        start: output.contents().assumingMemoryBound(to: Float.self), count: 200058))
    guard scores.allSatisfy(\.isFinite) else { throw NeutrinoFormatError("Nonfinite logits") }
    position += 1
    return scores
  }
}
