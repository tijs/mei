import Foundation

/// The input and output vocabularies have different tier sizes and independent
/// permutations. Only the special rows bypass the orthogonal transforms.
struct NeutrinoVocabulary {
  static let count = 200058
  let tiers, rows, permutation: Data
  let q4, sc4, q3, sc3, tail, tailScale, special: Data
  let levels, headTail, headScale: Data
  let head4, head3: NeutrinoGroupedWeights
  let headSpecial: Data

  init(_ directory: NeutrinoDirectory) throws {
    let count = Self.count
    tiers = try directory.bytes("embed.tier_of_tok", dtype: "|u1", shape: [count])
    rows = try directory.bytes("embed.row_of_tok", dtype: "<u4", shape: [count])
    permutation = try directory.bytes("head.inv_perm", dtype: "<u4", shape: [count])
    q4 = try directory.bytes("embed.q4_q", dtype: "|u1", shape: [16384, 1152])
    sc4 = try directory.bytes("embed.q4_sc", dtype: "<f2", shape: [16384, 18])
    q3 = try directory.bytes("embed.q3_q", dtype: "|u1", shape: [32768, 864])
    sc3 = try directory.bytes("embed.q3_sc", dtype: "<f2", shape: [32768, 18])
    tail = try directory.bytes("embed.tail_p", dtype: "|u1", shape: [150848, 4, 126])
    tailScale = try directory.bytes("embed.tail_al", dtype: "<f2", shape: [150848])
    special = try directory.bytes("embed.t0_w", dtype: "<f4", shape: [58, 2304])
    levels = try directory.bytes("vocab_lut_i8", dtype: "|i1", shape: [1024, 4])
    head4 = try NeutrinoGroupedWeights(directory, payload: "head.t1_pay", scales: "head.t1_sc",
                                      format: .nf4, rows: 32768, columns: 2304)
    head3 = try NeutrinoGroupedWeights(directory, payload: "head.t2_pay", scales: "head.t2_sc",
                                      format: .nf3, rows: 65536, columns: 2304)
    headTail = try directory.bytes("head.t3_pay", dtype: "|u1", shape: [101696 * 2304 / 4])
    headScale = try directory.bytes("head.t3_al", dtype: "<f2", shape: [101696])
    headSpecial = try directory.bytes("head.t0_w", dtype: "<f2", shape: [58, 2304])
    let starts = [0, 16384, 49152, 200000, count]
    var inputs = Array(repeating: false, count: count)
    var outputs = inputs
    for id in 0..<count {
      let (tier, row) = location(id)
      let head = try outputIndex(id)
      guard tier < 4, row < starts[tier + 1] - starts[tier], head < count,
            !inputs[starts[tier] + row], !outputs[head] else {
        throw NeutrinoFormatError("Invalid vocabulary permutation at token \(id)")
      }
      inputs[starts[tier] + row] = true
      outputs[head] = true
    }
  }

  private func location(_ id: Int) -> (Int, Int) {
    let row = rows.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: id * 4, as: UInt32.self) }
    return (Int(tiers[tiers.startIndex + id]), Int(row))
  }

  func orderedScores(_ scores: [Float]) throws -> [Float] {
    guard scores.count == Self.count else { throw NeutrinoFormatError("Invalid vocabulary size") }
    return permutation.withUnsafeBytes { bytes in
      bytes.bindMemory(to: UInt32.self).map { 30 * tanh(scores[Int($0)] / 30) }
    }
  }

  func outputIndex(_ id: Int) throws -> Int {
    guard (0..<Self.count).contains(id) else { throw NeutrinoFormatError("Invalid token") }
    return permutation.withUnsafeBytes { Int($0.loadUnaligned(fromByteOffset: id * 4, as: UInt32.self)) }
  }

  func headBlock(group: Int, groups: Int = 1) throws -> NeutrinoExpertBlock {
    guard (0..<(101696 / 32)).contains(group), (1...(3178 - group)).contains(groups) else { throw NeutrinoFormatError("Invalid head group") }
    let bytes = 2304 * 8
    let start = headTail.startIndex + group * bytes
    let scale = headScale.startIndex + group * 64
    return try NeutrinoExpertBlock(rate: 8, columns: 2304, packed: headTail[start..<(start + bytes * groups)],
                                   scales: headScale[scale..<(scale + 64 * groups)], levels: levels)
  }

  func embedding(_ id: Int) throws -> (values: [Float], needsRotation: Bool) {
    guard (0..<Self.count).contains(id) else { throw NeutrinoFormatError("Invalid token") }
    let (tier, row) = location(id)
    if tier == 3 {
      return (special.withUnsafeBytes { bytes in
        (0..<2304).map { bytes.loadUnaligned(fromByteOffset: (row * 2304 + $0) * 4, as: Float.self) }
      }, false)
    }
    if tier == 2 { return (tailRow(row), true) }
    let format: NeutrinoNF = tier == 0 ? .nf4 : .nf3
    let payload = tier == 0 ? q4 : q3
    let scales = tier == 0 ? sc4 : sc3
    let bits = format.rawValue
    let centroids = format.levels
    let values = scales.withUnsafeBytes { bytes in
      (0..<2304).map { column in
        let bit = (row * 2304 + column) * bits
        let index = payload.startIndex + bit / 8
        var word = Int(payload[index])
        if bit % 8 + bits > 8 { word |= Int(payload[index + 1]) << 8 }
        let code = (word >> (bit % 8)) & ((1 << bits) - 1)
        let offset = (row * 18 + column / 128) * 2
        return centroids[code] * Float(bytes.loadUnaligned(fromByteOffset: offset, as: Float16.self))
      }
    }
    return (values, true)
  }

  private func tailRow(_ row: Int) -> [Float] {
    let scale = tailScale.withUnsafeBytes {
      Float($0.loadUnaligned(fromByteOffset: row * 2, as: Float16.self)) / 36
    }
    var result = [Float]()
    result.reserveCapacity(2304)
    for tile in 0..<4 {
      let base = tail.startIndex + (row * 4 + tile) * 126
      var state = UInt16(tail[base + 124]) << 8 | UInt16(tail[base + 125])
      for bit in 0..<1008 {
        state = (state << 1) | UInt16((tail[base + bit / 8] >> (7 - bit % 8)) & 1)
        if bit % 7 != 6 { continue }
        var x = (state ^ (state >> 8)) &* 0x88b5
        x = (x ^ (x >> 7)) &* 0xdb2d
        let code = Int(x ^ (x >> 9))
        for i in 0..<4 {
          let index = levels.startIndex + (code & 1023) * 4 + ((i + (code >> 14)) & 3)
          let value = Float(Int8(bitPattern: levels[index]))
          result.append((code & (1024 << i) == 0 ? value : -value) * scale)
        }
      }
    }
    return result
  }
}
