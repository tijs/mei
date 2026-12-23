import Foundation

/// Pinned, normalized layout of the compressed Majorana weights. The header
/// prefix is only a routing hint. Admission requires all five file digests.
enum MajoranaBundle {
  static let file = "model.safetensors"
  static let length = 5_696_947_332
  static let digest = "4fccbd6ab9dea54b158edd10875f5a1d0532f50bfe0b1929f274ae9e4e23ad06"
  static let prefix = #"{"__metadata__":{"format":"mlx","mei_layout":"majorana-1-v1","#
  static let sidecars: [(String, Int, String)] = [
    ("config.json", 2722, "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2"),
    ("tokenizer.json", 26178678, "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"),
    ("tokenizer_config.json", 13235, "bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636"),
    ("chat_template.jinja", 6868, "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc"),
  ]

  static func hasMarker(_ directory: URL) -> Bool {
    let url = directory.appendingPathComponent(file)
    guard (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true,
          let handle = try? FileHandle(forReadingFrom: url) else { return false }
    defer { try? handle.close() }
    let count = prefix.utf8.count
    guard let bytes = try? handle.read(upToCount: 8 + count) else { return false }
    return bytes.dropFirst(8).elementsEqual(prefix.utf8)
  }

  static func open(_ directory: URL) throws -> Data {
    for (name, length, digest) in sidecars {
      let url = directory.appendingPathComponent(name)
      let info = try url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
      try require(info.isRegularFile == true && info.fileSize == length, "Invalid Majorana \(name)")
      let handle = try FileHandle(forReadingFrom: url)
      defer { try? handle.close() }
      try require(try ModelArtifactCheck.checksum(handle) == digest, "Majorana checksum mismatch for \(name)")
    }
    return try mapped(directory.appendingPathComponent(file).path, length: length, digest: digest)
  }
}

extension Directory {
  /// Only called after checking the whole-file digest. Convert row-major
  /// safetensors dimensions to the existing packed kernels' innermost-first order.
  init(safetensors data: Data) throws {
    let headerSize = 172_032
    try require(data.count == MajoranaBundle.length, "Unexpected packed model size")
    let length = data.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
    try require(length == headerSize - 8, "Unexpected safetensors header size")
    let header = data.subdata(in: 8..<headerSize)
    guard var fields = try JSONSerialization.jsonObject(with: header) as? [String: Any],
          let metadata = fields.removeValue(forKey: "__metadata__") as? [String: String],
          metadata["mei_layout"] == "majorana-1-v1", fields.count == 1674 else {
      throw Invalid("Unexpected packed model schema")
    }
    let types = ["F32": (0, 4), "F16": (1, 2), "U8": (24, 1), "U16": (25, 2),
                 "U32": (26, 4), "BF16": (30, 2)]
    var entries = [String: Tensor]()
    let payload = data.count - headerSize
    for (name, value) in fields {
      guard let record = value as? [String: Any], let dtype = record["dtype"] as? String,
            let (type, width) = types[dtype], let shape = record["shape"] as? [Int],
            !shape.isEmpty, let offsets = record["data_offsets"] as? [Int],
            offsets.count == 2, offsets[0] >= 0, offsets[0] % width == 0,
            offsets[1] <= payload, offsets[0] < offsets[1] else {
        throw Invalid("Invalid packed tensor \(name)")
      }
      var size = width
      for dimension in shape {
        try require(dimension > 0 && dimension <= payload / size, "Invalid packed dimension")
        size *= dimension
      }
      try require(offsets[1] - offsets[0] == size, "Invalid packed tensor size")
      entries[name] = Tensor(type: type, shape: shape.reversed(), bytes: offsets[0]..<offsets[1])
    }
    var end = 0
    for tensor in entries.values.sorted(by: { $0.bytes.lowerBound < $1.bytes.lowerBound }) {
      try require(tensor.bytes.lowerBound == end, "Noncontiguous packed weights")
      end = tensor.bytes.upperBound
    }
    try require(end == payload, "Incomplete packed weights")
    base = headerSize
    tensors = entries
  }
}
