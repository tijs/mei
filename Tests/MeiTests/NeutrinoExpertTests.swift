import Foundation
import Metal
import Testing
@testable import MeiCore

/// Slow scalar oracle. Reconstruct the circular bitstream in logical order
/// before reading any state, independently of the shader's rolling window.
private func decode(_ block: NeutrinoExpertBlock, lane: Int) -> [Float] {
  let rate = block.rate
  let scale = block.scales.withUnsafeBytes {
    Float($0.loadUnaligned(fromByteOffset: 2 * lane, as: Float16.self)) / 36
  }
  var row: [Float] = []
  for tile in 0..<(block.columns / 576) {
    var bits: [UInt16] = []
    for plane in 0..<9 {
      let start = block.packed.startIndex + (tile * 9 + plane) * rate * 64
      func appendWords(_ offset: Int, _ count: Int) {
        for byte in (offset..<(offset + count)).reversed() {
          let value = block.packed[start + byte]
          for bit in (0..<8).reversed() { bits.append(UInt16((value >> bit) & 1)) }
        }
      }
      let stride = rate == 8 ? 16 : 8
      for byte in Swift.stride(from: 0, to: stride, by: 4) {
        appendWords(lane * stride + byte, 4)
      }
      if rate == 5 { appendWords(256 + 2 * lane, 2) }
      if rate == 6 || rate == 7 { appendWords(256 + 4 * lane, 4) }
      if rate == 7 { appendWords(384 + 2 * lane, 2) }
    }
    var state = bits.suffix(16).reduce(UInt16.zero) { ($0 << 1) | $1 }
    for (index, bit) in bits.enumerated() {
      state = (state << 1) | bit
      guard (index + 1).isMultiple(of: rate) else { continue }
      var x = (state ^ (state >> 8)) &* 0x88b5
      x = (x ^ (x >> 7)) &* 0xdb2d
      let code = Int(x ^ (x >> 9))
      for i in 0..<4 {
        let address = block.levels.startIndex + (code % 1024) * 4 + (i + code / 16384) % 4
        let value = Float(Int8(bitPattern: block.levels[address]))
        row.append((code & (1024 << i) == 0 ? value : -value) * scale)
      }
    }
  }
  return row
}

@Suite("Neutrino packed experts")
struct NeutrinoExpertTests {
  @Test
  func cyclicCodebook() throws {
    let source = Data((0..<4101).map { UInt8(truncatingIfNeeded: $0 * 37) }).dropFirst(5)
    let table = try wrappedNeutrinoLevels(source)
    try #require(table.count == 1024 * 8)
    for row in 0..<1024 {
      for shift in 0..<4 {
        let start = row * 8 + shift
        let expected = (0..<4).map { source[source.startIndex + row * 4 + ($0 + shift) % 4] }
        try #require(table[start..<(start + 4)].elementsEqual(expected))
      }
    }
    #expect(throws: NeutrinoFormatError.self) { try wrappedNeutrinoLevels(source.dropLast()) }
  }

  @Test(arguments: [NeutrinoNF.nf3, .nf4, .nf5])
  func pairedCentroids(format: NeutrinoNF) throws {
    let v = format.levels
    let pairs = format.pairedLevels
    try #require(pairs.count == 2 * v.count * v.count)
    let lowCount = format == .nf3 ? 4 : 16
    for first in v.indices {
      for second in v.indices {
        let low = first % lowCount + lowCount * (second % lowCount)
        let high = first / lowCount + 2 * (second / lowCount)
        let offset = 2 * (low + high * lowCount * lowCount)
        try #require(Float(pairs[offset]) == v[first])
        try #require(Float(pairs[offset + 1]) == v[second])
      }
    }
  }

  @Test(arguments: 4...8)
  func synthetic(rate: Int) throws {
    let columns = 1152
    let scales = [Float16](repeating: 36, count: 32).withUnsafeBytes { Data($0) }
    let levels = Data([1, 2, 255, 254]) + Data(count: 4092)
    let block = try NeutrinoExpertBlock(rate: rate, columns: columns,
      packed: Data(count: rate * columns), scales: scales, levels: levels)
    let expected = Array(repeating: [1, 2, -1, -2] as [Float], count: columns / 4).flatMap { $0 }
    #expect(decode(block, lane: 31) == expected)
    #expect(throws: NeutrinoFormatError.self) {
      try NeutrinoExpertBlock(rate: rate, columns: columns, packed: block.packed.dropLast(),
                              scales: scales, levels: levels)
    }
  }

  @Test(.enabled(if: ProcessInfo.processInfo.environment["MEI_NEUTRINO_WEIGHTS"] != nil))
  func realBlocks() throws {
    let directory = try NeutrinoTestFixture.checkpoint.get().directory
    let levels = try directory.bytes("exp_lut_i8", dtype: "|i1", shape: [1024, 4])
    if #available(macOS 26, *) {
      let useGPU = ProcessInfo.processInfo.environment["MEI_NEUTRINO_METAL4"] == "1"
      let gpu = try useGPU ? NeutrinoMetal(device: #require(MTLCreateSystemDefaultDevice())) : nil
      if let gpu {
        let layer = try NeutrinoLayer(directory, index: 6)
        let vocabulary = try NeutrinoVocabulary(directory)
        try compareGrouped(gpu, vocabulary.head3)
        try compareGrouped(gpu, vocabulary.head4)
        for weights in layer.attention.values { try compareGrouped(gpu, weights.packed) }
        let headBlock = try vocabulary.headBlock(group: 3177)
        try compare(gpu, headBlock, rows: (0..<32).map { decode(headBlock, lane: $0) })
        let x = (0..<2304).map { Float($0 % 13 - 6) / 16 }
        let batch = try gpu.feedForward(layer, expert: 0, levels: levels, hidden: [x, x, x, x, x])
        try #require(batch.count == 5 && batch[0].count == 2304)
        #expect(batch[0].allSatisfy(\.isFinite) && batch[0].contains { $0 != 0 })
        #expect(batch.allSatisfy { $0 == batch[0] })
      }
      for matrix in [NeutrinoExpertWeights.Matrix.gateUp, .down] {
        var seen = Set<Int>()
        for layer in 0..<24 where seen.count < 5 {
          let weights = try NeutrinoExpertWeights(directory, layer: layer, matrix: matrix)
          for expert in 0..<128 {
            let rate = Int(weights.descriptors[expert * 2])
            guard seen.insert(rate).inserted else { continue }
            let block = try NeutrinoExpertBlock(weights, expert: expert, group: 71, levels: levels)
            let rows = (0..<32).map { decode(block, lane: $0) }
            try #require(rows.allSatisfy { $0.count == block.columns && $0.allSatisfy(\.isFinite) })
            try #require(rows.contains { $0.contains { $0 != 0 } })
            let full = try NeutrinoExpertBlock(weights, expert: expert, groups: 72, levels: levels)
            #expect(full.rows == 2304 && full.packed.suffix(block.packed.count) == block.packed)
            if let gpu {
              try compare(gpu, block, rows: rows)
              let x = (0..<block.columns).map { Float($0 % 19 - 9) / 16 }
              let projected = try gpu.project(full, input: x)
              let last = try gpu.project(block, input: x)
              #expect(projected.count == 2304 && projected.suffix(32).elementsEqual(last))
            }
          }
        }
        #expect(seen == Set(4...8))
      }
    }
  }

  @available(macOS 26, *)
  private func compareGrouped(_ gpu: NeutrinoMetal, _ weights: NeutrinoGroupedWeights) throws {
    let count = 5
    let x = (0..<(count * weights.columns)).map { Float(($0 * 13 + $0 / 11) % 31 - 15) / 16 }
    let output = try gpu.project(weights, input: x)
    try #require(output.count == count * weights.rows && output.allSatisfy(\.isFinite))
    let single = try gpu.project(weights, input: Array(x.prefix(weights.columns)))
    let peak = output.prefix(weights.rows).map { abs($0) }.max() ?? 0
    let error = zip(single, output).map { abs($0 - $1) }.max() ?? .infinity
    #expect(error < 0.0001 * max(1, peak))
    for row in [0, 31, 32, weights.rows - 1] {
      let unpacked = try weights.unpack(row: row)
      for token in 0..<count {
        let start = token * weights.columns
        var expected: Float = 0
        for i in unpacked.indices { expected = expected.addingProduct(unpacked[i], x[start + i]) }
        let actual = output[token * weights.rows + row]
        try #require(abs(actual - expected) < 0.00005 * max(1, abs(expected)),
                     "NF\(weights.format.rawValue) row \(row), token \(token): \(actual) vs \(expected)")
      }
    }
  }

  @available(macOS 26, *)
  private func compare(_ gpu: NeutrinoMetal, _ block: NeutrinoExpertBlock,
                       rows: [[Float]]) throws {
    // Exact dyadic inputs keep integer dot products representable before scaling.
    for count in [1, 64, 413] {
      let input = (0..<(count * block.columns)).map { Float(($0 * 37 + $0 / 19) % 127 - 63) / 64 }
      let output = try gpu.project(block, input: input)
      try #require(output.count == count * 32 && output.allSatisfy(\.isFinite))
      for token in Set([0, min(3, count - 1), count / 2, count - 1]) {
        let vector = input[(token * block.columns)..<((token + 1) * block.columns)]
        for lane in 0..<32 {
          let expected = zip(vector, rows[lane]).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
          let actual = Double(output[token * 32 + lane])
          try #require(abs(actual - expected) < 0.00002 * max(1, abs(expected)),
                       "rate \(block.rate), token \(token), lane \(lane): \(actual) vs \(expected)")
        }
      }
    }
  }
}
