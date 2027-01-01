import Foundation
import Metal
import Synchronization

/// One or more contiguous groups of 32 rows of one expert. Inputs have already undergone
/// the sign and orthogonal transforms. Each 576-column tile has nine planes.
struct NeutrinoExpertBlock {
  let rate: Int
  let columns: Int
  var rows: Int { scales.count / 2 }
  let packed: Data
  let scales: Data
  let levels: Data

  init(_ weights: NeutrinoExpertWeights, expert: Int, group: Int = 0, groups: Int = 1, levels: Data) throws {
    guard (0..<NeutrinoExpertWeights.expertCount).contains(expert),
          (0..<NeutrinoExpertWeights.rows / 32).contains(group),
          (1...(NeutrinoExpertWeights.rows / 32 - group)).contains(groups) else {
      throw NeutrinoFormatError("Expert or row group out of range")
    }
    let rate = Int(weights.descriptors[expert * 2])
    let bytes = weights.columns * rate
    let start = weights.payload.startIndex + Int(weights.descriptors[expert * 2 + 1]) + group * bytes
    let scale = weights.scales.startIndex + (expert * NeutrinoExpertWeights.rows + group * 32) * 2
    try self.init(rate: rate, columns: weights.columns,
                  packed: weights.payload[start..<(start + bytes * groups)],
                  scales: weights.scales[scale..<(scale + 64 * groups)], levels: levels)
  }

  init(rate: Int, columns: Int, packed: Data, scales: Data, levels: Data) throws {
    guard (4...8).contains(rate), [1152, 2304].contains(columns),
          (64...203392).contains(scales.count), scales.count.isMultiple(of: 64),
          packed.count == columns * rate * (scales.count / 64), levels.count == 4096 else {
      throw NeutrinoFormatError("Invalid packed expert block")
    }
    self.rate = rate
    self.columns = columns
    self.packed = packed
    self.scales = scales
    self.levels = levels
  }
}

/// The decoder can read all four cyclic shifts with one unaligned packed
/// load. Keep the checkpoint layout for the scalar and batched paths.
func wrappedNeutrinoLevels(_ data: Data) throws -> [UInt8] {
  guard data.count == 4096 else { throw NeutrinoFormatError("Invalid trellis codebook") }
  var result = [UInt8]()
  result.reserveCapacity(1024 * 8)
  for row in stride(from: data.startIndex, to: data.endIndex, by: 4) {
    for j in 0..<8 { result.append(data[row + j % 4]) }
  }
  return result
}

/// One SIMD group processes four tokens routed to the same expert, sharing
/// the stream decode. A short final batch masks unused accumulators.
@available(macOS 26, *)
final class NeutrinoMetal {
  static let source = """
  #include <metal_stdlib>
  using namespace metal;

  inline uint planeWord(device const ushort *p, uint lane, uint rate, uint w) {
    if (rate == 8 || w < 4) return p[lane * (rate == 8 ? 8 : 4) + (w ^ 1)];
    if (rate == 5) return p[128 + lane];
    if (w == 6) return p[192 + lane];
    return p[128 + lane * 2 + ((w - 4) ^ 1)];
  }

  kernel void expertBlock(device const ushort *packedRows [[buffer(0)]],
                          device const half *scales [[buffer(1)]],
                          device const char4 *levels [[buffer(2)]],
                          device const float4 *input [[buffer(3)]],
                          device float *output [[buffer(4)]],
                          constant uint *params [[buffer(5)]],
                          uint2 pos [[thread_position_in_grid]]) {
    uint lane = pos.x % 32, first = pos.y * 4;
    uint rate = params[0], columns = params[1], count = params[2];
    uint row = pos.x;
    if (params[4]) {
      // Each route has a different rate and byte offset. The gate/up
      // projection shares one input, down has a separate vector per route.
      uint slot = pos.x / 2304;
      row %= 2304;
      rate = params[5 + slot * 3];
      packedRows += params[6 + slot * 3] / 2;
      scales += params[7 + slot * 3] * 2304;
      if (columns == 1152) input += slot * (1152 / 4);
    }
    packedRows += (row / 32) * columns * rate / 2;
    float4 sums = 0;
    for (uint tile = 0; tile < columns / 576; ++tile) {
      device const ushort *base = packedRows + tile * 288 * rate;
      uint stream = planeWord(base + 256 * rate, lane, rate, rate - 1);
      for (uint plane = 0; plane < 9; ++plane) {
        uint available = 0, next = 0;
        for (uint step = 0; step < 16; ++step) {
          if (available < rate) {
            stream = (stream << 16) | planeWord(base + plane * 32 * rate, lane, rate, next++);
            available += 16;
          }
          available -= rate;
          ushort x = ushort(stream >> available);
          x = ushort(uint(x ^ (x >> 8)) * 0x88b5u);
          x = ushort(uint(x ^ (x >> 7)) * 0xdb2du);
          uint code = x ^ (x >> 9);
          float4 v = float4(levels[code & 1023]);
          float4 w;
          for (uint i = 0; i < 4; ++i) {
            float a = v[(i + (code >> 14)) & 3];
            w[i] = (code & (1024u << i)) ? -a : a;
          }
          uint k = tile * 144 + plane * 16 + step;
          for (uint t = 0; t < 4 && first + t < count; ++t)
            sums[t] += dot(w, input[(first + t) * (columns / 4) + k]);
        }
      }
    }
    for (uint t = 0; t < 4 && first + t < count; ++t)
      output[(first + t) * params[3] + pos.x] = sums[t] * (float(scales[row]) / 36.0f);
  }

  kernel void groupedRows(device const uchar *packedRows [[buffer(0)]],
                          device const half *scales [[buffer(1)]],
                          device const float *levels [[buffer(2)]],
                          device const float *input [[buffer(3)]],
                          device float *output [[buffer(4)]],
                          constant uint *params [[buffer(5)]],
                          uint2 pos [[thread_position_in_grid]]) {
    uint bits = params[0], columns = params[1], count = params[2], rows = params[3];
    uint first = pos.y * 4, lane = pos.x % 32;
    uint size = bits == 5 ? 64 : 128;
    uint low = bits == 3 ? 2 : 4;
    float4 sums = 0;
    for (uint group = 0; group < columns / size; ++group) {
      uint block = (pos.x / 32) * (columns / size) + group;
      device const uchar *base = packedRows + block * 32 * size * bits / 8;
      float scale = float(scales[block * 32 + lane]);
      for (uint k = 0; k < size; ++k) {
        uint byte = k * low / 8;
        uint word = base[(byte / 16) * 512 + lane * 16 + byte % 16];
        uint code = (word >> (k * low % 8)) & ((1u << low) - 1);
        if (bits != low) {
          uint high = base[32 * size * low / 8 + (lane * size + k) / 8];
          code |= ((high >> (k % 8)) & 1u) << low;
        }
        float weight = levels[code] * scale;
        for (uint t = 0; t < 4 && first + t < count; ++t)
          sums[t] = fma(input[(first + t) * columns + group * size + k], weight, sums[t]);
      }
    }
    for (uint t = 0; t < 4 && first + t < count; ++t)
      output[(first + t) * rows + pos.x] = sums[t];
  }
  // Each plane spans 16 trellis steps. Seed it with the previous plane's
  // final word and specialize the bit windows so shifts are compile-time constants.
  template<uint rate, bool striped = false>
  inline vec<ushort, 16> planeCodes(device const ushort *base, uint lane, uint plane) {
    uint words[rate + 1];
    if (striped) {
      words[0] = base[(((plane + 8) % 9 + 1) * rate - 1) * 32 + lane];
      #pragma unroll
      for (uint i = 0; i < rate; ++i) words[i + 1] = base[(plane * rate + i) * 32 + lane];
    } else {
      words[0] = planeWord(base + ((plane + 8) % 9) * 32 * rate, lane, rate, rate - 1);
      #pragma unroll
      for (uint i = 0; i < rate; ++i)
        words[i + 1] = planeWord(base + plane * 32 * rate, lane, rate, i);
    }
    // Expose all 16 independent state lookups before accumulating the plane.
    vec<ushort, 16> state;
    #pragma unroll
    for (uint j = 0; j < 16; ++j) {
      uint end = rate * (j + 1), w = (end - 1) / 16;
      state[j] = ushort(((words[w] << 16) | words[w + 1]) >> (16 * (w + 1) - end));
    }
    vec<ushort, 16> x = (state ^ (state >> 8)) * ushort(0x88b5);
    x = (x ^ (x >> 7)) * ushort(0xdb2d);
    return x ^ (x >> 9);
  }
  template<uint rate, bool striped>
  inline float planeDot(device const ushort *base, uint lane, uint plane,
                        device const float4 *input, device const char4 *levels, float sum) {
    vec<ushort, 16> codes = planeCodes<rate, striped>(base, lane, plane);
    #pragma unroll
    for (uint j = 0; j < 16; ++j) {
      ushort code = codes[j];
      uint offset = (code & 1023) * 8 + (code >> 14);
      device const char *entry = (device const char*)levels + offset;
      half4 weights = half4(*((device const packed_char4*)entry));
      weights = select(weights, -weights, (code & ushort4(1024, 2048, 4096, 8192)) != 0);
      sum += dot(float4(weights), input[plane * 16 + j]);
    }
    return sum;
  }
  // All tiles in an expert share the same packing rate. Select the
  // specialization once and retain the original accumulation order.
  template<uint rate, bool striped>
  inline float rowDot(device const ushort *base, uint lane, uint plane, uint columns,
                      device const float4 *input, device const char4 *levels) {
    float sum = 0;
    for (uint tile = 0; tile < columns / 576; ++tile) {
      sum = planeDot<rate, striped>(base + tile * 288 * rate, lane, plane, input + tile * 144, levels, sum);
    }
    return sum;
  }
  template<bool striped>
  inline void blockDot(device const ushort *packedRows, device const half *scales,
                       device const char4 *levels, device const float4 *input,
                       device float *output, constant uint *params, uint2 pos,
                       threadgroup float (*partial)[32]) {
    uint lane = pos.x % 32, plane = pos.y;
    uint rate = params[0], columns = params[1];
    uint row = pos.x;
    if (params[4]) {
      // Each route has a different rate and byte offset. The gate/up
      // projection shares one input, down has a separate vector per route.
      uint slot = pos.x / 2304;
      row %= 2304;
      rate = params[5 + slot * 3];
      packedRows += params[6 + slot * 3] / 2;
      scales += params[7 + slot * 3] * 2304;
      if (columns == 1152) input += slot * (1152 / 4);
    }
    packedRows += (row / 32) * columns * rate / 2;
    // Each SIMD group consumes a contiguous plane across all 32 rows.
    float sum = 0;
    switch (rate) {
      case 4: sum = rowDot<4, striped>(packedRows, lane, plane, columns, input, levels); break;
      case 5: sum = rowDot<5, striped>(packedRows, lane, plane, columns, input, levels); break;
      case 6: sum = rowDot<6, striped>(packedRows, lane, plane, columns, input, levels); break;
      case 7: sum = rowDot<7, striped>(packedRows, lane, plane, columns, input, levels); break;
      case 8: sum = rowDot<8, striped>(packedRows, lane, plane, columns, input, levels); break;
    }
    partial[plane][lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (plane == 0) {
      for (uint i = 1; i < 9; ++i) sum += partial[i][lane];
      output[pos.x] = sum * (float(scales[row]) / 36.0f);
    }
  }

  kernel void decodeBlock(device const ushort *packedRows [[buffer(0)]],
                          device const half *scales [[buffer(1)]],
                          device const char4 *levels [[buffer(2)]],
                          device const float4 *input [[buffer(3)]],
                          device float *output [[buffer(4)]],
                          constant uint *params [[buffer(5)]],
                          uint2 pos [[thread_position_in_grid]]) {
    threadgroup float partial[9][32];
    blockDot<false>(packedRows, scales, levels, input, output, params, pos, partial);
  }

  kernel void stripedBlock(device const ushort *packedRows [[buffer(0)]],
                          device const half *scales [[buffer(1)]],
                          device const char4 *levels [[buffer(2)]],
                          device const float4 *input [[buffer(3)]],
                          device float *output [[buffer(4)]],
                          constant uint *params [[buffer(5)]],
                          uint2 pos [[thread_position_in_grid]]) {
    threadgroup float partial[9][32];
    blockDot<true>(packedRows, scales, levels, input, output, params, pos, partial);
  }

  template<uint bits>
  inline float groupDot(device const uchar *packedRows, device const half *scales,
                        device const half2 *levels, device const float *input,
                        uint row, uint tid, uint columns) {
    constexpr uint size = bits == 5 ? 64 : 128;
    uint lane = row % 32, groups = columns / size;
    if (bits == 4) {
      float4 accum = 0;
      for (uint group = 0; group < groups; ++group) {
        uint block = (row / 32) * groups + group;
        uint offset = block * 2048 + lane * 16 + (tid / 8) * 512 + (tid % 8) * 2;
        uint w = *((device const ushort*)(packedRows + offset));
        float4 v = float4(float2(levels[w & 255]), float2(levels[w >> 8]));
        float scale = float(scales[block * 32 + lane]);
        accum = fma(((device const float4*)input)[group * 32 + tid], v * scale, accum);
      }
      return dot(accum, float4(1));
    }
    if (bits == 3) {
      float4 accum = 0;
      for (uint group = 0; group < groups; ++group) {
        uint block = (row / 32) * groups + group;
        device const uchar *base = packedRows + block * 1536;
        uint w = base[(tid / 16) * 512 + lane * 16 + tid % 16];
        uint high = base[1024 + lane * 16 + tid / 2] >> ((tid % 2) * 4);
        uint a = (w & 15) | ((high & 3) << 4);
        uint b = (w >> 4) | ((high & 12) << 2);
        float4 v = float4(float2(levels[a]), float2(levels[b]));
        float scale = float(scales[block * 32 + lane]);
        accum = fma(((device const float4*)input)[group * 32 + tid], v * scale, accum);
      }
      return dot(accum, float4(1));
    }
    float2 accum = 0;
    for (uint group = 0; group < groups; ++group) {
      uint block = (row / 32) * groups + group;
      device const uchar *base = packedRows + block * 1280;
      uint w = base[(tid / 16) * 512 + lane * 16 + tid % 16];
      uint high = base[1024 + lane * 8 + tid / 4] >> ((tid % 4) * 2);
      float2 v = float2(levels[w | ((high & 3) << 8)]);
      float scale = float(scales[block * 32 + lane]);
      accum = fma(((device const float2*)input)[group * 32 + tid], v * scale, accum);
    }
    return accum.x + accum.y;
  }
  kernel void decodeGrouped(device const uchar *packedRows [[buffer(0)]],
                          device const half *scales [[buffer(1)]],
                          device const half2 *levels [[buffer(2)]],
                          device const float *input [[buffer(3)]],
                          device float *output [[buffer(4)]],
                          constant uint *params [[buffer(5)]],
                          uint index [[thread_position_in_grid]], uint tid [[thread_index_in_simdgroup]]) {
    uint row = index / 32;
    float sum;
    switch (params[0]) {
      case 3: sum = groupDot<3>(packedRows, scales, levels, input, row, tid, params[1]); break;
      case 4: sum = groupDot<4>(packedRows, scales, levels, input, row, tid, params[1]); break;
      default: sum = groupDot<5>(packedRows, scales, levels, input, row, tid, params[1]); break;
    }
    float result = simd_sum(sum);
    if (tid == 0) output[row] = result;
  }
  """

  // The callback only retains this immutable snapshot. It never uses the
  // underlying Metal objects, which remain confined to the submitting thread.
  private struct InFlight: @unchecked Sendable {
    let jobs: [Job]
    let tables: [MTL4ArgumentTable]
    let objects: [AnyObject]
  }

  // One instance per loaded model. Only checkpoint slices are cached. Retaining the source keeps its mapped
  // storage alive and prevents an address being reused by another checkpoint.
  private struct Slice: Hashable {
    let address: UInt
    let size: Int
  }
  private var resident: [Slice: (Data, MTLBuffer)] = [:]
  private let device: MTLDevice
  private let queue: MTL4CommandQueue
  private let decodeBlock, decodeGrouped: MTLComputePipelineState
  private let expertPipeline, groupedPipeline: MTLComputePipelineState

  init(device: MTLDevice) throws {
    guard device.supportsFamily(.metal4), let queue = device.makeMTL4CommandQueue() else {
      throw NeutrinoFormatError("Metal 4 is unavailable")
    }
    self.device = device
    self.queue = queue
    let options = MTLCompileOptions()
    options.languageVersion = .version4_0
    let library = try device.makeLibrary(source: Self.source, options: options)
    func makePipeline(_ name: String) throws -> MTLComputePipelineState {
      guard let function = library.makeFunction(name: name) else {
        throw NeutrinoFormatError("Missing projection kernel " + name)
      }
      return try device.makeComputePipelineState(function: function)
    }
    decodeBlock = try makePipeline("decodeBlock")
    decodeGrouped = try makePipeline("decodeGrouped")
    guard decodeGrouped.threadExecutionWidth == 32, decodeBlock.threadExecutionWidth == 32,
          decodeBlock.maxTotalThreadsPerThreadgroup >= 288 else {
      throw NeutrinoFormatError("Unsupported Metal decode threadgroup dimensions")
    }
    expertPipeline = try makePipeline("expertBlock")
    groupedPipeline = try makePipeline("groupedRows")
  }

  func project(_ block: NeutrinoExpertBlock, input: [Float]) throws -> [Float] {
    try dispatch(expertPipeline, packed: block.packed, scales: block.scales, levels: block.levels,
                 rate: block.rate, rows: block.rows, columns: block.columns, input: input)
  }

  // Single-token shaders index pairs of half values. Batched projection
  // keeps scalar float centroids for the multi-token accumulation loop.
  private func centroids(_ weights: NeutrinoGroupedWeights, inputCount: Int) -> Data {
    if inputCount == weights.columns {
      return weights.format.pairedLevels.withUnsafeBytes { Data($0) }
    }
    return weights.format.levels.withUnsafeBytes { Data($0) }
  }

  func project(_ weights: NeutrinoGroupedWeights, input: [Float]) throws -> [Float] {
    try dispatch(groupedPipeline, packed: weights.payload, scales: weights.scales,
                 levels: centroids(weights, inputCount: input.count),
                 rate: weights.format.rawValue, rows: weights.rows, columns: weights.columns, input: input)
  }

  private func dispatch(_ pipeline: MTLComputePipelineState, packed: Data, scales: Data,
                        levels: Data, rate: Int, rows: Int, columns: Int, input: [Float],
                        routes: [UInt32] = []) throws -> [Float] {
    let job = try prepare(pipeline, packed: packed, scales: scales, levels: levels, rate: rate,
                          rows: rows, columns: columns, input: input, routes: routes)
    return try submit([job])[0]
  }

  /// Each job reads only its own inputs and writes a disjoint output. This
  /// allows independent projections to share a single command and wait.
  private struct Job {
    let pipeline: MTLComputePipelineState
    let buffers: [MTLBuffer]
    let grid, group: MTLSize
  }

  func groupedBatch(_ inputs: [(NeutrinoGroupedWeights, [Float])]) throws -> [[Float]] {
    let jobs = try inputs.map { w, x in
      try prepare(groupedPipeline, packed: w.payload, scales: w.scales,
                  levels: centroids(w, inputCount: x.count),
                  rate: w.format.rawValue, rows: w.rows, columns: w.columns, input: x, routes: [])
    }
    return try submit(jobs)
  }

  private func prepare(_ pipeline: MTLComputePipelineState, packed: Data, scales: Data,
                       levels: Data, rate: Int, rows: Int, columns: Int, input: [Float],
                       routes: [UInt32]) throws -> Job {
    let vectors = routes.isEmpty || columns == 2304 ? 1 : 8
    let count = input.count / (columns * vectors)
    guard (1...8192).contains(count), count * rows <= 8192 * 3072, input.count == count * columns * vectors else {
      throw NeutrinoFormatError("Invalid projection input dimensions")
    }
    func upload(_ source: UnsafeRawBufferPointer) throws -> MTLBuffer {
      guard let address = source.baseAddress,
            let buffer = device.makeBuffer(bytes: address, length: source.count, options: .storageModeShared)
      else { throw NeutrinoFormatError("Cannot allocate projection input") }
      return buffer
    }
    guard let output = device.makeBuffer(length: count * rows * 4, options: .storageModeShared) else {
      throw NeutrinoFormatError("Cannot allocate projection dispatch resources")
    }
    func immutable(_ data: Data) throws -> MTLBuffer {
      try data.withUnsafeBytes { source in
        guard source.count >= 4096, let start = source.baseAddress else { return try upload(source) }
        let key = Slice(address: UInt(bitPattern: start), size: source.count)
        if let hit = resident[key] { return hit.1 }
        let buffer = try upload(source)
        resident[key] = (data, buffer)
        return buffer
      }
    }
    let params: [UInt32] = [UInt32(rate), UInt32(columns), UInt32(count), UInt32(rows),
                            routes.isEmpty ? 0 : 1] + routes
    // Individual expert slices used by the multi-token reference path
    // overlap the full layer buffers. Avoid retaining both copies.
    let cache = pipeline === groupedPipeline || !routes.isEmpty || rows > 2304
    let single = count == 1
    let grouped = pipeline === groupedPipeline
    let table = try single && !grouped
      ? wrappedNeutrinoLevels(levels).withUnsafeBytes(upload) : levels.withUnsafeBytes(upload)
    let buffers = try [cache ? immutable(packed) : packed.withUnsafeBytes(upload),
                       cache ? immutable(scales) : scales.withUnsafeBytes(upload),
                       table,
                       input.withUnsafeBytes(upload), output,
                       params.withUnsafeBytes(upload)]
    let selected = single ? (grouped ? decodeGrouped : decodeBlock) : pipeline
    let height = single && !grouped ? 9 : 1
    let width = single && grouped ? rows * 32 : rows
    return Job(pipeline: selected, buffers: buffers,
               grid: MTLSize(width: width, height: height * ((count + 3) / 4), depth: 1),
               group: MTLSize(width: 32, height: height, depth: 1))
  }

  private func submit(_ jobs: [Job]) throws -> [[Float]] {
    guard !jobs.isEmpty, let allocator = device.makeCommandAllocator(),
          let command = device.makeCommandBuffer() else {
      throw NeutrinoFormatError("Cannot create projection command")
    }
    let residency = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
    let tables = try jobs.map { job in
      let descriptor = MTL4ArgumentTableDescriptor()
      descriptor.maxBufferBindCount = job.buffers.count
      let table = try device.makeArgumentTable(descriptor: descriptor)
      for (index, buffer) in job.buffers.enumerated() {
        residency.addAllocation(buffer)
        table.setAddress(buffer.gpuAddress, index: index)
      }
      return table
    }
    residency.commit()
    command.beginCommandBuffer(allocator: allocator)
    command.useResidencySet(residency)
    guard let encoder = command.makeComputeCommandEncoder() else {
      throw NeutrinoFormatError("Cannot encode projection")
    }
    for (job, table) in zip(jobs, tables) {
      encoder.setComputePipelineState(job.pipeline)
      encoder.setArgumentTable(table)
      encoder.dispatchThreads(threadsPerGrid: job.grid, threadsPerThreadgroup: job.group)
    }
    encoder.endEncoding()
    command.endCommandBuffer()
    let done = DispatchSemaphore(value: 0)
    let failure = Mutex<String?>(nil)
    let options = MTL4CommitOptions()
    // Metal 4 references addresses directly. Keep allocations alive even when
    // the caller times out and unwinds before the GPU completes.
    let resources = InFlight(jobs: jobs, tables: tables, objects: [allocator, residency, command, queue])
    options.addFeedbackHandler { feedback in
      withExtendedLifetime(resources) {
        failure.withLock { $0 = feedback.error?.localizedDescription }
        done.signal()
      }
    }
    queue.commit([command], options: options)
    guard done.wait(timeout: .now() + 10) == .success else {
      throw NeutrinoFormatError("Projection timeout")
    }
    if let error = failure.withLock({ $0 }) { throw NeutrinoFormatError(error) }
    return jobs.map { job in
      let output = job.buffers[4]
      return Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: Float.self),
                                       count: output.length / 4))
    }
  }
}

@available(macOS 26, *)
extension NeutrinoMetal {
  /// Decode all eight selected experts in two dispatches. Expert order
  /// matches the scalar accumulation path to avoid changing rounding.
  func decodeExperts(_ layer: NeutrinoLayer, levels: Data, hidden: [Float],
                     routes: [NeutrinoRoute]) throws -> [Float] {
    guard routes.count == 8, routes.allSatisfy({ (0..<128).contains($0.expert) }),
          levels.count == 4096 else { throw NeutrinoFormatError("Invalid decode routes") }
    func projectRoutes(_ matrix: NeutrinoExpertWeights, _ x: [Float]) throws -> [Float] {
      var descriptors = [UInt32]()
      for route in routes {
        let i = route.expert * 2
        descriptors += [matrix.descriptors[i], matrix.descriptors[i + 1], UInt32(route.expert)]
      }
      return try dispatch(expertPipeline, packed: matrix.payload, scales: matrix.scales, levels: levels,
                          rate: 0, rows: 8 * 2304, columns: matrix.columns, input: x, routes: descriptors)
    }
    let pair = try projectRoutes(layer.gateUp, layer.gateRotation.apply(hidden))
    var activated = [Float]()
    activated.reserveCapacity(8 * 1152)
    for slot in routes.indices {
      let start = slot * 2304
      let vector = (0..<1152).map { i in
        let gate = pair[start + i]
        let up = pair[start + 1152 + i]
        let sigmoid = 1 / (1 + exp(-gate))
        return 4 * tanh(gate / 4) * sigmoid * (25 * tanh(up / 25))
      }
      activated += try layer.downRotation.apply(vector)
    }
    let down = try projectRoutes(layer.down, activated)
    var output = [Float](repeating: 0, count: 2304)
    for slot in routes.indices {
      for i in output.indices { output[i] += routes[slot].weight * down[slot * 2304 + i] }
    }
    return output
  }

  /// One batch of tokens routed to the same expert. This reference path keeps
  /// the activation and rotations on the CPU until projection parity is proven.
  func feedForward(_ layer: NeutrinoLayer, expert: Int, levels: Data,
                   hidden: [[Float]]) throws -> [[Float]] {
    guard (1...8192).contains(hidden.count) else { throw NeutrinoFormatError("Invalid batch size") }
    let gateUp = try NeutrinoExpertBlock(layer.gateUp, expert: expert, groups: 72, levels: levels)
    let down = try NeutrinoExpertBlock(layer.down, expert: expert, groups: 72, levels: levels)
    let rotated = try hidden.flatMap { try layer.gateRotation.apply($0) }
    let pair = try project(gateUp, input: rotated)
    var activated = [Float]()
    activated.reserveCapacity(hidden.count * 1152)
    for token in hidden.indices {
      let start = token * 2304
      let vector = (0..<1152).map { i in
        let gate = pair[start + i]
        let up = pair[start + 1152 + i]
        let sigmoid = 1 / (1 + exp(-gate))
        return 4 * tanh(gate / 4) * sigmoid * (25 * tanh(up / 25))
      }
      activated += try layer.downRotation.apply(vector)
    }
    let output = try project(down, input: activated)
    return hidden.indices.map { Array(output[($0 * 2304)..<(($0 + 1) * 2304)]) }
  }
}
