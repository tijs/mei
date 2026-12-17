import Foundation

extension Embedding {
  /// Check every index before handing packed offsets to an unchecked GPU kernel.
  func inventory(_ dir: Directory) throws {
    try data.withUnsafeBytes { (p: UnsafeRawBufferPointer) in
      func u32(_ i: Int) -> Int { Int(p.loadUnaligned(fromByteOffset: i, as: UInt32.self)) }
      var widths = [Int](repeating: 0, count: 4)
      for id in 0..<Self.count {
        let r = rows.lowerBound + 8 * id
        let index = u32(r + 4)
        try require(index < 4, "bad selector")
        let d = desc.lowerBound + 32 * index
        try require(u32(d) == 0, "unexpected embedding kind")
        try Self.validate(word: u32(r), index: index, bits: u32(d + 4), table: u32(d + 12))
        widths[index] += 1
      }
      try require(widths == [49571, 121690, 11528, 18235], "unexpected width mix")
      for (name, t) in dir.tensors where name.contains(".trellis_desc") {
        try require(
          t.type == 26 && t.shape.count == 2 && t.shape[0] == 8,
          "bad descriptor tensor")
        for d in stride(
          from: dir.base + t.bytes.lowerBound, to: dir.base + t.bytes.upperBound, by: 32)
        {
          let kind = u32(d)
          try require([0, 2, 3].contains(kind), "unknown codec")
        }
      }
    }
  }
}
