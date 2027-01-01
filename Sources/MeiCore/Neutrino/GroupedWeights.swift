import Foundation

/// Symmetric normal-float centroids stored as half-precision bit patterns.
enum NeutrinoNF: Int {
  case nf3 = 3, nf4, nf5

  var groupSize: Int { self == .nf5 ? 64 : 128 }

  // One lookup returns two consecutive centroids. The low fields share
  // a byte or nibble. NF3 and NF5 append two bits from the high plane.
  private func makePairs() -> [Float16] {
    let v = levels.map { Float16($0) }
    let low = self == .nf3 ? 2 : 4
    let mask = (1 << low) - 1
    var values = [Float16]()
    for index in 0..<(v.count * v.count) {
      let high = index >> (2 * low)
      values.append(v[(index & mask) | ((high & 1) << low)])
      values.append(v[((index >> low) & mask) | ((high >> 1) << low)])
    }
    return values
  }

  private static let pairs3 = nf3.makePairs()
  private static let pairs4 = nf4.makePairs()
  private static let pairs5 = nf5.makePairs()

  var pairedLevels: [Float16] {
    switch self {
    case .nf3: Self.pairs3
    case .nf4: Self.pairs4
    case .nf5: Self.pairs5
    }
  }

  var levels: [Float] {
    let positive: [UInt16]
    switch self {
    case .nf3: positive = [0x33D8, 0x3A0C, 0x3D60, 0x404E]
    case .nf4: positive = [0x301C, 0x3635, 0x3941, 0x3B8A, 0x3D06, 0x3E79, 0x4023, 0x4177]
    case .nf5:
      positive = [
        0x2C39, 0x3259, 0x354F, 0x377A, 0x38D8, 0x39FC, 0x3B2A, 0x3C33,
        0x3CDA, 0x3D8D, 0x3E4F, 0x3F27, 0x400F, 0x40A3, 0x4162, 0x4286
      ]
    }
    let half = positive.map { Float(Float16(bitPattern: $0)) }
    return half.reversed().map { -$0 } + half
  }
}

/// Attention and the two most frequent output tiers use 32 interleaved rows.
/// The checkpoint stores scales flattened in [row group, input group, lane] order.
struct NeutrinoGroupedWeights {
  let payload: Data
  let scales: Data
  let format: NeutrinoNF
  let rows: Int
  let columns: Int

  init(_ directory: NeutrinoDirectory, payload: String, scales: String,
       format: NeutrinoNF, rows: Int, columns: Int) throws {
    guard rows > 0, rows <= 65536, rows.isMultiple(of: 32),
          columns > 0, columns <= 3072, columns.isMultiple(of: format.groupSize) else {
      throw NeutrinoFormatError("Invalid grouped projection dimensions")
    }
    self.payload = try directory.bytes(payload, dtype: "|u1", shape: [rows * columns * format.rawValue / 8])
    self.scales = try directory.bytes(scales, dtype: "<f2", shape: [rows * columns / format.groupSize])
    self.format = format
    self.rows = rows
    self.columns = columns
  }

  func unpack(row: Int) throws -> [Float] {
    guard (0..<rows).contains(row) else { throw NeutrinoFormatError("Invalid grouped row") }
    let lane = row % 32
    let size = format.groupSize
    let low = format == .nf3 ? 2 : 4
    let levels = format.levels
    return scales.withUnsafeBytes { values in
      (0..<columns).map { col in
        let group = (row / 32) * (columns / size) + col / size
        let base = payload.startIndex + group * 32 * size * format.rawValue / 8
        let k = col % size
        let byte = k * low / 8
        let index = base + (byte / 16) * 512 + lane * 16 + byte % 16
        var code = (Int(payload[index]) >> (k * low % 8)) & ((1 << low) - 1)
        if low != format.rawValue {
          let high = base + 32 * size * low / 8 + (lane * size + k) / 8
          code |= ((Int(payload[high]) >> (k % 8)) & 1) << low
        }
        let offset = (group * 32 + lane) * 2
        let scale = values.loadUnaligned(fromByteOffset: offset, as: Float16.self)
        return levels[code] * Float(scale)
      }
    }
  }
}

struct NeutrinoAttentionWeights {
  enum Projection: String, CaseIterable {
    case q, k, v, o, og, rel

    var rows: Int {
      switch self {
      case .q, .og: 3072
      case .k, .v: 1024
      case .o: 2304
      case .rel: 384
      }
    }
  }

  let packed: NeutrinoGroupedWeights
  let correction: (a: Data, b: Data)?

  init(_ directory: NeutrinoDirectory, layer: Int, projection: Projection) throws {
    guard (0..<24).contains(layer) else { throw NeutrinoFormatError("Invalid layer") }
    let id = String(format: "L%02d", layer)
    let name = id + ".attn." + projection.rawValue
    let core = (6..<18).contains(layer)
    let format: NeutrinoNF = core && (projection == .k || projection == .v) ? .nf5 : .nf4
    guard directory.attentionBits[id + "." + projection.rawValue] == format.rawValue else {
      throw NeutrinoFormatError("Unexpected attention width for " + name)
    }
    let columns = projection == .o ? 3072 : 2304
    packed = try NeutrinoGroupedWeights(directory, payload: name + ".pay", scales: name + ".sc",
                                          format: format, rows: projection.rows, columns: columns)
    if core && (projection == .q || projection == .o) {
      correction = try (directory.bytes(name + ".eora_A", dtype: "<f2", shape: [projection.rows, 32]),
                        directory.bytes(name + ".eora_B", dtype: "<f2", shape: [32, columns]))
    } else {
      correction = nil
    }
  }
}
