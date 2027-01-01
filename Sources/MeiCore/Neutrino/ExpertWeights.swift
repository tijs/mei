import Foundation

/// A layer stores gate and up as one matrix and down as a second matrix.
struct NeutrinoExpertWeights {
  enum Matrix: String {
    case gateUp = "gu"
    case down = "dn"

    var columns: Int { self == .gateUp ? 2304 : 1152 }
  }

  static let rows = 2304
  static let expertCount = 128

  let descriptors: [UInt32]
  let payload: Data
  let scales: Data
  let columns: Int

  init(_ container: NeutrinoDirectory, layer: Int, matrix: Matrix) throws {
    let prefix = String(format: "L%02d.moe.", layer)
    let meta = try container.bytes(prefix + "meta", dtype: "<u4", shape: [Self.expertCount, 4])
    let suffix = matrix.rawValue
    payload = try container.bytes(prefix + suffix + "_pay", dtype: "|u1")
    scales = try container.bytes(prefix + suffix + "_al", dtype: "<f2",
                                shape: [Self.expertCount, Self.rows])
    columns = matrix.columns
    let field = matrix == .gateUp ? 0 : 1
    let pairs = meta.withUnsafeBytes { bytes in
      (0..<Self.expertCount).map { expert -> (UInt32, UInt32) in
        let base = expert * 16 + field * 4
        let rate = bytes.loadUnaligned(fromByteOffset: base, as: UInt32.self)
        let offset = bytes.loadUnaligned(fromByteOffset: base + 8, as: UInt32.self)
        return (UInt32(littleEndian: rate), UInt32(littleEndian: offset))
      }
    }
    var expectedOffset = 0
    for (rate, offset) in pairs {
      guard (4...8).contains(rate),
            Int(offset) == expectedOffset,
            Int(offset) <= payload.count - Self.rows * columns * Int(rate) / 32 else {
        throw NeutrinoFormatError("Invalid FV51MAC1 expert descriptor: \(prefix)\(suffix)")
      }
      expectedOffset += Self.rows * columns * Int(rate) / 32
    }
    guard expectedOffset == payload.count else {
      throw NeutrinoFormatError("Invalid expert payload size")
    }
    descriptors = pairs.flatMap { [$0.0, $0.1] }
  }
}
