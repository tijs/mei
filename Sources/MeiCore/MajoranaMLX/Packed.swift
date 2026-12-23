import Darwin
import Foundation

struct Invalid: Error, CustomStringConvertible {
  let description: String
  init(_ message: String) { description = message }
}

func require(_ condition: Bool, _ message: String) throws {
  if !condition { throw Invalid(message) }
}

// Never make a 5.7 GB heap copy on volumes where Foundation declines mapping.
func mapped(_ path: String, length: Int = Majorana.length, digest: String = Majorana.digest) throws -> Data {
  let file = try FileHandle(forReadingFrom: URL(fileURLWithPath: path))
  defer { try? file.close() }
  let size = try file.seekToEnd()
  try require(size == length, "unexpected Majorana 1 file length")
  try file.seek(toOffset: 0)
  try require(try ModelArtifactCheck.checksum(file) == digest, "Majorana 1 checksum mismatch")
  guard let p = mmap(nil, Int(size), PROT_READ, MAP_PRIVATE, file.fileDescriptor, 0),
    p != MAP_FAILED
  else { throw Invalid("read-only mmap failed") }
  return Data(bytesNoCopy: p, count: Int(size), deallocator: .unmap)
}

// Narrow GGUF v3 reader for this pinned artifact. Never allocate from a file count.
struct Directory {
  struct Tensor {
    let type: Int
    let shape: [Int]
    let bytes: Range<Int>
  }
  let tensors: [String: Tensor]
  let base: Int
  private(set) var tokens = [String]()
  private(set) var merges = [String]()
  private(set) var template = ""

  private struct Cursor {
    let data: Data
    var position = 0
    mutating func take(_ n: Int) throws -> Int {
      let limit = min(data.count, 16 << 20)
      try require(n >= 0 && n <= limit - position, "truncated or oversized header")
      defer { position += n }
      return position
    }
    mutating func read<T: FixedWidthInteger>(_ type: T.Type) throws -> Int {
      let p = try take(MemoryLayout<T>.size)
      let x = data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: p, as: T.self) }
      guard let value = Int(exactly: T(littleEndian: x)) else { throw Invalid("integer overflow") }
      return value
    }
    mutating func name(limit: Int = 256) throws -> String {
      let n = try read(UInt64.self)
      try require((1...limit).contains(n), "bad name size")
      let p = try take(n)
      guard let s = String(data: data[p..<p + n], encoding: .utf8) else {
        throw Invalid("bad name")
      }
      return s
    }
    mutating func skip(_ type: Int, count: Int = 1) throws {
      try require(count <= 1_000_000, "oversized metadata array")
      switch type {
      case 8:
        for _ in 0..<count {
          let n = try read(UInt64.self)
          _ = try take(n)
        }
      case 0, 1, 7: _ = try take(count)
      case 2, 3: _ = try take(count * 2)
      case 4, 5, 6: _ = try take(count * 4)
      case 10, 11, 12: _ = try take(count * 8)
      default: throw Invalid("unsupported metadata type")
      }
    }
  }

  init(_ data: Data) throws {
    var c = Cursor(data: data)
    try require(try c.read(UInt32.self) == 0x4655_4747, "bad magic")
    try require(try c.read(UInt32.self) == 3, "bad GGUF version")
    let n = try c.read(UInt64.self)
    let m = try c.read(UInt64.self)
    try require(n == 1674 && m == 64, "unexpected header counts")
    var keys = Set<String>()
    for _ in 0..<m {
      let key = try c.name()
      let type = try c.read(UInt32.self)
      try require(keys.insert(key).inserted, "duplicate key")
      if key == "general.architecture" {
        try require(type == 8, "bad architecture type")
        try require(try c.name() == "inkling2_loop", "wrong architecture")
      } else if key == "general.alignment" {
        try require(type == 4, "bad alignment type")
        try require(try c.read(UInt32.self) == 32, "unsupported alignment")
      } else if key == "tokenizer.chat_template" {
        try require(type == 8, "bad template")
        template = try c.name(limit: 262144)
      } else if type == 9 {
        let element = try c.read(UInt32.self)
        let count = try c.read(UInt64.self)
        if key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges" {
          let vocab = key.hasSuffix(".tokens")
          try require(element == 8 && count == (vocab ? 200058 : 424413), "invalid vocabulary")
          let strings = try (0..<count).map { _ in try c.name(limit: 4096) }
          if vocab { tokens = strings } else { merges = strings }
        } else {
          try c.skip(element, count: count)
        }
      } else {
        try c.skip(type)
      }
    }
    try require(keys.contains("general.architecture"), "missing architecture")
    var entries = [String: Tensor]()
    for _ in 0..<n {
      let name = try c.name()
      let rank = try c.read(UInt32.self)
      try require((1...4).contains(rank) && entries[name] == nil, "bad tensor record")
      let shape = try (0..<rank).map { _ in try c.read(UInt64.self) }
      let type = try c.read(UInt32.self)
      let offset = try c.read(UInt64.self)
      guard var size = [0: 4, 1: 2, 24: 1, 25: 2, 26: 4, 30: 2][type] else {
        throw Invalid("unsupported type")
      }
      for d in shape {
        try require(d > 0 && d <= data.count / size, "bad dimension")
        size *= d
      }
      try require(offset % 32 == 0 && offset <= data.count - size, "bad offset")
      entries[name] = Tensor(type: type, shape: shape, bytes: offset..<offset + size)
    }
    base = (c.position + 31) & ~31
    var end = 0
    for t in entries.values.sorted(by: { $0.bytes.lowerBound < $1.bytes.lowerBound }) {
      try require(
        t.bytes.lowerBound >= end && t.bytes.upperBound <= data.count - base,
        "overlap or truncated payload")
      end = t.bytes.upperBound
    }
    tensors = entries
  }

  func range(_ key: String, _ type: Int, _ shape: [Int]) throws -> Range<Int> {
    guard let t = tensors["token_embd.trellis_" + key], t.type == type, t.shape == shape
    else { throw Invalid("bad embedding component: " + key) }
    return base + t.bytes.lowerBound..<base + t.bytes.upperBound
  }
}
