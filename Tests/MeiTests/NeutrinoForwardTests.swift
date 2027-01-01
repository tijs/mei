import Foundation
import Metal
import Testing

@testable import MeiCore

@Suite("Neutrino forward")
struct NeutrinoForwardTests {
  @Test func attentionSinkAndSnapshot() throws {
    var visit = NeutrinoVisit()
    let query = [Float](repeating: 0, count: 3072)
    let key = [Float](repeating: 0, count: 1024)
    let value = [Float](repeating: 3, count: 1024)
    let bias = [Float](repeating: 0, count: 24 * 1024)
    let sink = [Float](repeating: 0, count: 24)
    let first = try visit.attend(
      query: query, key: key, value: value, bias: bias, sink: sink, local: true)
    #expect(first.count == 3072 && first.allSatisfy { $0 == 1.5 })
    let snapshot = visit
    let second = try visit.attend(
      query: query, key: key, value: value, bias: bias, sink: sink, local: true)
    #expect(second.allSatisfy { $0 == 2 })
    #expect(snapshot.position == 1 && snapshot.retained == 1)
    #expect(visit.position == 2 && visit.retained == 2)
  }

  @Test func convolutionOrder() throws {
    var visit = NeutrinoVisit()
    let taps: [Float] = [1, 2, 3, 4]
    _ = try visit.convolve([1], taps: taps, slot: 2)
    _ = try visit.convolve([2], taps: taps, slot: 2)
    _ = try visit.convolve([3], taps: taps, slot: 2)
    let fourth = try visit.convolve([4], taps: taps, slot: 2)
    #expect(abs(fourth[0] - 34 / sqrt(Float(5))) < 0.00001)
    let independent = try visit.convolve([4], taps: taps, slot: 3)
    #expect(abs(independent[0] - 20 / sqrt(Float(5))) < 0.00001)
    var dynamic = [Float](repeating: 0, count: 32)
    dynamic[0] = 2
    let result = try visit.convolve(
      [Float](repeating: 3, count: 1024),
      taps: [Float](repeating: 0, count: 4096), slot: 0, dynamic: dynamic)
    #expect(result[0] == 3 && result[127] == 3 && result[128] == 1)
  }

  @available(macOS 26, *)
  @Test(.enabled(if: ProcessInfo.processInfo.environment["MEI_NEUTRINO_METAL4"] == "1"))
  func sharedKVAfterWrap() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let options = MTLCompileOptions()
    options.languageVersion = .version4_0
    let library = try device.makeLibrary(
      source: NeutrinoMetal.source + "\n" + NeutrinoDecodeKernels.source, options: options)
    let function = try #require(library.makeFunction(name: "attention"))
    let pipeline = try device.makeComputePipelineState(function: function)
    try #require(pipeline.threadExecutionWidth == 32)
    let queue = try #require(device.makeCommandQueue())
    func buffer<T>(_ values: [T]) throws -> MTLBuffer {
      try values.withUnsafeBytes { bytes in
        let start = try #require(bytes.baseAddress)
        return try #require(device.makeBuffer(bytes: start, length: bytes.count, options: .storageModeShared))
      }
    }
    // At position 1055, slot 30 is newest and slot 31 is outside the window.
    // Only the newest entry has a nonzero bias. Each head sees its own score.
    let capacity = 1025
    var kv = [Float16](repeating: 0, count: 8 * capacity * 256)
    for group in 0..<8 {
      for lane in 0..<128 {
        let base = (group * capacity + 30) * 256 + 128 + lane
        kv[base] = Float16(group + 1)
        kv[base + 256] = 100
      }
    }
    var rel = [Float](repeating: 0, count: 24 * 16)
    for head in 0..<24 { rel[head * 16] = Float(head % 3) }
    var matrix = [Float](repeating: 0, count: 1024 * 16)
    matrix[0] = 1
    let partial = try buffer([Float](repeating: .nan, count: 24 * 8 * 132))
    let inputs = try [
      buffer([Float](repeating: 0, count: 3072)), buffer(rel), buffer(matrix),
      buffer([Float](repeating: 0, count: 24)), buffer(kv),
      buffer([UInt32(0), 1055]), buffer([UInt32(capacity)]), partial,
    ]
    let command = try #require(queue.makeCommandBuffer())
    let encoder = try #require(command.makeComputeCommandEncoder())
    encoder.setComputePipelineState(pipeline)
    for (slot, value) in inputs.enumerated() { encoder.setBuffer(value, offset: 0, index: slot) }
    encoder.dispatchThreadgroups(
      MTLSize(width: 64, height: 1, depth: 1),
      threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    try #require(command.status == .completed)
    let values = partial.contents().assumingMemoryBound(to: Float.self)
    for head in 0..<24 {
      let score = Float(head % 3)
      for block in 0..<8 {
        let start = (head * 8 + block) * 132
        let peak = block == 0 ? score : 0
        // Block zero also includes one zero-logit attention sink.
        let denominator: Float = block == 0 ? 1 + 128 * exp(-score) : 128
        let expected = block == 0 ? Float(head / 3 + 1) : 0
        #expect(values[start + 128] == peak)
        #expect(abs(values[start + 129] - denominator) < 0.001)
        #expect((0..<128).allSatisfy { values[start + $0] == expected })
      }
    }
  }

  @available(macOS 26, *)
  @Test(.enabled(if: ProcessInfo.processInfo.environment["MEI_NEUTRINO_METAL4"] == "1"))
  func stripedExpertPlanes() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let options = MTLCompileOptions()
    options.languageVersion = .version4_0
    let library = try device.makeLibrary(
      source: NeutrinoMetal.source + "\n" + NeutrinoDecodeKernels.source, options: options)
    let function = try #require(library.makeFunction(name: "stripeTiles"))
    let pipeline = try device.makeComputePipelineState(function: function)
    try #require(pipeline.threadExecutionWidth == 32)
    let queue = try #require(device.makeCommandQueue())
    func buffer<T>(_ values: [T]) throws -> MTLBuffer {
      try values.withUnsafeBytes { bytes in
        let start = try #require(bytes.baseAddress)
        return try #require(device.makeBuffer(bytes: start, length: bytes.count, options: .storageModeShared))
      }
    }
    // Two tiles per expert. Label each word by its destination, then
    // construct the original paired halfwords and odd tails in file order.
    var payload = [UInt16]()
    var descriptors = [UInt32]()
    for rate in 4...8 {
      descriptors += [UInt32(rate), UInt32(payload.count * 2)]
      for _ in 0..<18 {
        let start = payload.count
        var first = 0
        for width in (rate == 8 ? [8] : [4, 2, 1]) where first + width <= rate {
          for lane in 0..<32 {
            for j in 0..<width {
              let word = first + (width == 1 ? j : j ^ 1)
              payload.append(UInt16(start + word * 32 + lane))
            }
          }
          first += width
        }
      }
    }
    let output = try buffer([UInt16](repeating: .max, count: payload.count))
    let arguments = try [output, buffer(payload), buffer(descriptors), buffer([UInt32(2)])]
    let command = try #require(queue.makeCommandBuffer())
    let encoder = try #require(command.makeComputeCommandEncoder())
    encoder.setComputePipelineState(pipeline)
    for (slot, value) in arguments.enumerated() { encoder.setBuffer(value, offset: 0, index: slot) }
    encoder.dispatchThreads(
      MTLSize(width: 5 * 2 * 288, height: 1, depth: 1),
      threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    try #require(command.status == .completed)
    let actual = output.contents().assumingMemoryBound(to: UInt16.self)
    #expect(payload.indices.allSatisfy { actual[$0] == UInt16($0) })
  }

  @available(macOS 26, *)
  @Test(.enabled(if: ProcessInfo.processInfo.environment["MEI_NEUTRINO_METAL4"] == "1"))
  func normalizedCoreMix() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let options = MTLCompileOptions()
    options.languageVersion = .version4_0
    let library = try device.makeLibrary(
      source: NeutrinoMetal.source + "\n" + NeutrinoDecodeKernels.source, options: options)
    let function = try #require(library.makeFunction(name: "mixNorm"))
    let pipeline = try device.makeComputePipelineState(function: function)
    try #require(pipeline.threadExecutionWidth == 32)
    let queue = try #require(device.makeCommandQueue())
    func buffer<T>(_ values: [T]) throws -> MTLBuffer {
      try values.withUnsafeBytes { bytes in
        let start = try #require(bytes.baseAddress)
        return try #require(device.makeBuffer(bytes: start, length: bytes.count, options: .storageModeShared))
      }
    }
    let query = (0..<2304).map { Float($0 % 17 - 8) / 32 }
    var states = [[Float]]()
    for count in 1...4 {
      let row = (0..<2304).map { Float(($0 * count) % 31 - 15) / 16 }
      states.append(row)
      let mixed = try NeutrinoMath.mix(states, query: query[...])
      let raw = try buffer([Float](repeating: .nan, count: 2304))
      let scaled = try buffer([Float](repeating: .nan, count: 2304))
      var args = try states.map { try buffer($0) }
      while args.count < 5 { args.append(args[0]) }
      args += try [buffer(query), buffer([UInt32(count)]), raw, scaled]
      let command = try #require(queue.makeCommandBuffer())
      let encoder = try #require(command.makeComputeCommandEncoder())
      encoder.setComputePipelineState(pipeline)
      for (slot, value) in args.enumerated() { encoder.setBuffer(value, offset: 0, index: slot) }
      encoder.dispatchThreadgroups(
        MTLSize(width: 1, height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
      encoder.endEncoding()
      command.commit()
      command.waitUntilCompleted()
      try #require(command.status == .completed)
      for (result, expected) in [(raw, mixed), (scaled, NeutrinoMath.normalize(mixed))] {
        let actual = result.contents().assumingMemoryBound(to: Float.self)
        #expect(expected.indices.allSatisfy { abs(actual[$0] - expected[$0]) < 1e-4 })
      }
    }
  }

  @available(macOS 26, *)
  private func runProjection(_ name: String, _ inputs: [Data], rows: Int, lanes: Int) throws -> [Float] {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let options = MTLCompileOptions()
    options.languageVersion = .version4_0
    let library = try device.makeLibrary(
      source: NeutrinoMetal.source + "\n" + NeutrinoDecodeKernels.source, options: options)
    let function = try #require(library.makeFunction(name: name))
    let pipeline = try device.makeComputePipelineState(function: function)
    try #require(pipeline.threadExecutionWidth == 32)
    let queue = try #require(device.makeCommandQueue())
    let buffers = try inputs.map { values in
      try values.withUnsafeBytes { bytes in
        let start = try #require(bytes.baseAddress)
        return try #require(device.makeBuffer(bytes: start, length: bytes.count, options: .storageModeShared))
      }
    }
    let output = try #require(device.makeBuffer(length: rows * 4, options: .storageModeShared))
    output.contents().initializeMemory(as: Float.self, repeating: .nan, count: rows)
    let command = try #require(queue.makeCommandBuffer())
    let encoder = try #require(command.makeComputeCommandEncoder())
    encoder.setComputePipelineState(pipeline)
    for (slot, input) in (buffers + [output]).enumerated() {
      encoder.setBuffer(input, offset: 0, index: slot)
    }
    encoder.dispatchThreads(
      MTLSize(width: rows * lanes, height: 1, depth: 1),
      threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    try #require(command.status == .completed)
    let actual = output.contents().assumingMemoryBound(to: Float.self)
    return Array(UnsafeBufferPointer(start: actual, count: rows))
  }

  private func bytes<T>(_ values: [T]) -> Data {
    values.withUnsafeBytes { Data($0) }
  }

  @available(macOS 26, *)
  @Test(.enabled(if: ProcessInfo.processInfo.environment["MEI_NEUTRINO_METAL4"] == "1"))
  func longProjections() throws {
    // The 4608-column gate spans two buffers. Use distinct values on
    // either side of the split and exercise the last partial stripe.
    for (width, half) in [(2304, false), (2304, true), (3072, true), (4608, true)] {
      let rows = 3
      let split = width == 4608 ? 2304 : width
      let vector = (0..<width).map { Float($0 % 29 - 14) / 32 }
      let matrix = (0..<(rows * width)).map { Float($0 % 19 - 9) / 16 }
      let first = bytes(Array(vector.prefix(split)))
      let second = split == width ? first : bytes(Array(vector.dropFirst(split)))
      let weights = half ? bytes(matrix.map { Float16($0) }) : bytes(matrix)
      let config = bytes([UInt32(width), half ? 1 : 0])
      let actual = try runProjection("longDense", [weights, first, config, second], rows: rows, lanes: 128)
      for row in 0..<rows {
        var expected: Float = 0
        for col in vector.indices { expected += vector[col] * matrix[row * width + col] }
        #expect(actual[row] == expected)
      }
    }
  }

  @available(macOS 26, *)
  @Test(.enabled(if: ProcessInfo.processInfo.environment["MEI_NEUTRINO_METAL4"] == "1"))
  func rankCorrection() throws {
    // Exact binary fractions exercise all four rows per SIMD group and
    // both sides of the threadgroup boundary without tolerance for drift.
    let rows = 32
    let base = (0..<rows).map { Float($0 - 8) / 8 }
    let low = (0..<32).map { Float($0 % 13 - 6) / 16 }
    let matrix = (0..<(rows * 32)).map { Float16($0 % 17 - 8) / 32 }
    let actual = try runProjection(
      "correctRows", [bytes(matrix), bytes(low), bytes(base)], rows: rows, lanes: 8)
    for row in 0..<rows {
      var expected = base[row]
      for column in low.indices {
        expected += Float(matrix[row * 32 + column]) * low[column]
      }
      #expect(actual[row] == expected)
    }
  }

  @available(macOS 26, *)
  @Test(.enabled(if: ProcessInfo.processInfo.environment["MEI_NEUTRINO_METAL4"] == "1"))
  func messageGate() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let options = MTLCompileOptions()
    options.languageVersion = .version4_0
    let library = try device.makeLibrary(
      source: NeutrinoMetal.source + "\n" + NeutrinoDecodeKernels.source, options: options)
    let function = try #require(library.makeFunction(name: "controlRows"))
    let pipeline = try device.makeComputePipelineState(function: function)
    try #require(pipeline.threadExecutionWidth == 32)
    let queue = try #require(device.makeCommandQueue())
    // Two different output rows share each SIMD group. Exercise all 64
    // columns and the boundary between consecutive threadgroups.
    let rows = 128
    let raw = (0..<rows).map { Float($0 % 7) / 8 }
    let message = (0..<rows).map { Float($0 % 11 - 5) / 8 }
    let low = (0..<64).map { Float($0 % 13 - 6) / 16 }
    let forget = (0..<(rows * 64)).map { Float16($0 % 17 - 8) / 32 }
    let gate = (0..<(rows * 64)).map { Float16($0 % 19 - 9) / 32 }
    func buffer<T>(_ values: [T]) throws -> MTLBuffer {
      try values.withUnsafeBytes { bytes in
        let start = try #require(bytes.baseAddress)
        return try #require(device.makeBuffer(bytes: start, length: bytes.count, options: .storageModeShared))
      }
    }
    let output = try buffer([Float](repeating: .nan, count: rows))
    let inputs = try [buffer(raw), buffer(message), buffer(low), buffer(forget), buffer(gate), output]
    let command = try #require(queue.makeCommandBuffer())
    let encoder = try #require(command.makeComputeCommandEncoder())
    encoder.setComputePipelineState(pipeline)
    for (slot, input) in inputs.enumerated() {
      encoder.setBuffer(input, offset: 0, index: slot)
    }
    encoder.dispatchThreads(
      MTLSize(width: rows * 16, height: 1, depth: 1),
      threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    try #require(command.status == .completed)
    let actual = output.contents().assumingMemoryBound(to: Float.self)
    for row in 0..<rows {
      var f: Float = 0
      var h: Float = 0
      for column in low.indices {
        f += Float(forget[row * 64 + column]) * low[column]
        h += Float(gate[row * 64 + column]) * low[column]
      }
      let expected = raw[row] - raw[row] * tanh(f) + message[row] * tanh(h)
      #expect(abs(actual[row] - expected) < 1e-5)
    }
  }

  @available(macOS 26, *)
  @Test(.enabled(if: ProcessInfo.processInfo.environment["MEI_NEUTRINO_METAL4"] == "1"))
  func routeSelection() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let options = MTLCompileOptions()
    options.languageVersion = .version4_0
    let library = try device.makeLibrary(
      source: NeutrinoMetal.source + "\n" + NeutrinoDecodeKernels.source, options: options)
    let function = try #require(library.makeFunction(name: "selectRoutes"))
    let pipeline = try device.makeComputePipelineState(function: function)
    let queue = try #require(device.makeCommandQueue())
    let buffers = try (0..<7).map { _ in
      try #require(device.makeBuffer(length: 1024, options: .storageModeShared))
    }
    for i in 0..<256 {
      buffers[2].contents().assumingMemoryBound(to: UInt32.self)[i] = UInt32(i)
      buffers[3].contents().assumingMemoryBound(to: UInt32.self)[i] = UInt32(i + 256)
    }
    // Ties across lanes, multiple winners in one lane, and an invalid score.
    for mode in 0...3 {
      var logits = [Float](repeating: 0, count: 128)
      var bias = logits
      if mode == 1 {
        for id in [127, 95, 63, 31, 32, 0, 98, 7] {
          logits[id] = Float(id % 7) - 3
          bias[id] = 2
        }
      } else if mode == 2 {
        logits[110] = .infinity
      } else if mode == 3 {
        logits = [Float](repeating: -1000, count: 128)
      }
      for i in logits.indices {
        buffers[0].contents().assumingMemoryBound(to: Float.self)[i] = logits[i]
        buffers[1].contents().assumingMemoryBound(to: Float.self)[i] = bias[i]
      }
      let command = try #require(queue.makeCommandBuffer())
      let encoder = try #require(command.makeComputeCommandEncoder())
      encoder.setComputePipelineState(pipeline)
      for (slot, buffer) in buffers.enumerated() {
        encoder.setBuffer(buffer, offset: 0, index: slot)
      }
      let size = MTLSize(width: 32, height: 1, depth: 1)
      encoder.dispatchThreads(size, threadsPerThreadgroup: size)
      encoder.endEncoding()
      command.commit()
      command.waitUntilCompleted()
      try #require(command.status == .completed)
      let scores = buffers[6].contents().assumingMemoryBound(to: Float.self)
      if mode >= 2 {
        for slot in 0..<8 { #expect(!scores[slot].isFinite) }
        continue
      }
      let routes = try NeutrinoRoute.select(logits: logits, bias: bias)
        .sorted { $0.expert < $1.expert }
      for (slot, route) in routes.enumerated() {
        #expect(abs(scores[slot] - route.weight) < 1e-5)
        for i in 0...1 {
          let row = buffers[4 + i].contents().assumingMemoryBound(to: UInt32.self)
          let offset = slot * 3 + 5
          #expect(row[offset] == UInt32(route.expert * 2 + i * 256))
          #expect(row[offset + 1] == row[offset] + 1)
          #expect(row[offset + 2] == UInt32(route.expert))
        }
      }
    }
  }

  @available(macOS 26, *)
  @Test(.enabled(if: ProcessInfo.processInfo.environment["MEI_NEUTRINO_METAL4"] == "1"))
  func incrementalDecode() throws {
    let weights = try NeutrinoWeights(NeutrinoTestFixture.checkpoint.get())
    let gpu = try NeutrinoMetal(device: #require(MTLCreateSystemDefaultDevice()))
    var forward = NeutrinoForward(model: weights, gpu: gpu)
    #expect(throws: NeutrinoFormatError.self) { try forward.step(-1) }
    #expect(forward.visits.allSatisfy { $0.position == 0 })
    for (index, token) in [42, 314].enumerated() {
      let snapshot = forward.visits
      let logits = try forward.step(token)
      #expect(logits.count == 200058 && logits.allSatisfy(\.isFinite))
      #expect(logits.max() != logits.min())
      #expect(snapshot.allSatisfy { $0.position == index })
      #expect(forward.visits.count == 48 && forward.visits.allSatisfy { $0.position == index + 1 })
      try compareReference(logits, index: index)
    }
  }

  @available(macOS 26, *)
  @Test(.enabled(if: ProcessInfo.processInfo.environment["MEI_NEUTRINO_METAL4"] == "1"))
  func gpuDecode() throws {
    let weights = try NeutrinoWeights(NeutrinoTestFixture.checkpoint.get())
    let graph = try NeutrinoDecodeGraph(
      model: weights, device: #require(MTLCreateSystemDefaultDevice()))
    for (index, token) in [42, 314].enumerated() {
      // Invalid requests must leave the preceding token's cache untouched.
      #expect(throws: NeutrinoFormatError.self) { try graph.step(200058) }
      let logits = try graph.step(token)
      #expect(logits.count == 200058 && logits.allSatisfy(\.isFinite))
      #expect(logits.max() != logits.min())
      try compareReference(logits, index: index)
    }
  }

  @available(macOS 26, *)
  @Test(.enabled(if: ProcessInfo.processInfo.environment["MEI_NEUTRINO_METAL4"] == "1"))
  func replayAcrossAttentionPartitions() throws {
    let weights = try NeutrinoWeights(NeutrinoTestFixture.checkpoint.get())
    let device = try #require(MTLCreateSystemDefaultDevice())
    // After 64 steps all eight blocks have used every SIMD partition.
    // Repeat the initial token when the first partition gets a second entry.
    let pattern = [42, 314, 220, 1234, 890, 15, 104, 121]
    func replay(expanded: Bool = false) throws -> [[Float]] {
      try autoreleasepool {
        let graph = try NeutrinoDecodeGraph(model: weights, device: device, expandCore: expanded)
        let rows = try (0...64).map { try graph.step(pattern[$0 % pattern.count]) }
        graph.resetSequence()
        for i in 0..<4 {
          let replayed = try graph.step(pattern[i])
          #expect(replayed.elementsEqual(rows[i]))
        }
        return rows
      }
    }
    let first = try replay()
    #expect(!first[0].elementsEqual(first[64]))
    let second = try replay()
    if ProcessInfo.processInfo.environment["MEI_NEUTRINO_EXPAND_CORE"] == "1" {
      let expanded = try replay(expanded: true)
      for i in first.indices {
        #expect(first[i].elementsEqual(expanded[i]), "Expanded mismatch at position \(i)")
      }
    }
    for i in first.indices {
      #expect(first[i].elementsEqual(second[i]), "Replay mismatch at position \(i)")
    }
  }

  private func compareReference(_ logits: [Float], index: Int) throws {
    if let folder = ProcessInfo.processInfo.environment["MEI_NEUTRINO_REFERENCE"] {
      let path = URL(fileURLWithPath: folder).appendingPathComponent("reference-\(index).f32")
      let bytes = try Data(contentsOf: path)
      try #require(bytes.count == logits.count * MemoryLayout<Float>.stride)
      let reference = bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
      let finite = reference.allSatisfy(\.isFinite)
      try #require(finite)
      let top = logits.indices.sorted { logits[$0] > logits[$1] }.prefix(10)
      let expected = reference.indices.sorted { reference[$0] > reference[$1] }.prefix(10)
      #expect(top.first == expected.first)
      #expect(Set(top) == Set(expected))
      let mse =
        zip(logits, reference).reduce(0.0) { partial, pair in
          let delta = Double(pair.0) - Double(pair.1)
          return partial + delta * delta
        } / Double(logits.count)
      #expect(sqrt(mse) < 0.02)
    }
  }
}
