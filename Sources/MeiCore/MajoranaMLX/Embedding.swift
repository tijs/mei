import Foundation

/// Offsets and orthonormal inverse DCT basis for the packed token table.
struct Embedding {
  static let count = 201024
  static let width = 2304
  let data: Data
  let codes, rows, desc, scale, signs, lut: Range<Int>
  static let basis: [Float] = (0..<81).map { index in
    let k = Double(index / 9)
    let j = Double(index % 9)
    return Float(sqrt((k == 0 ? 1.0 : 2.0) / 9.0) * cos(Double.pi * k * (j + 0.5) / 9.0))
  }

  init(_ data: Data, _ dir: Directory) throws {
    self.data = data
    codes = try dir.range("codes", 25, [57_668_400])
    rows = try dir.range("rows", 26, [2, Self.count])
    desc = try dir.range("desc", 26, [8, 4])
    scale = try dir.range("scale", 1, [Self.count])
    signs = try dir.range("signs", 24, [288])
    lut = try dir.range("lut", 1, [508])
    try require(
      [codes, rows, desc, scale, signs, lut].allSatisfy { $0.upperBound <= data.count },
      "truncated embedding")
  }

  static func validate(word: Int, index: Int, bits: Int, table: Int) throws {
    try require(
      (0..<4).contains(index) && bits == index + 1 && table == 127 * index,
      "bad embedding descriptor")
    try require(word >= 0 && word <= 57_668_400 - 144 * bits, "row exceeds code storage")
  }

}
