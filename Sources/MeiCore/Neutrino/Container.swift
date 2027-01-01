import CryptoKit
import Foundation

struct NeutrinoFormatError: LocalizedError, CustomStringConvertible {
  let description: String
  var errorDescription: String? { description }

  init(_ description: String) {
    self.description = description
  }
}

/// Only expose a directory to inference after checking the exact supported revision.
struct NeutrinoContainer {
  let directory: NeutrinoDirectory

  init(url: URL) throws {
    let mapped = try Data(contentsOf: url, options: .alwaysMapped)
    let directory = try NeutrinoDirectory(data: mapped)
    guard mapped.count == 4_841_920_896, directory.entries.count == 1149, directory.attentionBits.count == 144,
          directory.entries["exp_cb128k"]?.shape == [16384, 4],
          directory.entries["vocab_cb128k"]?.shape == [16384, 4] else {
      throw NeutrinoFormatError("Unsupported Neutrino-2 checkpoint layout")
    }
    var hash = SHA256()
    let chunk = 4 * 1024 * 1024
    for start in stride(from: 0, to: mapped.count, by: chunk) {
      hash.update(data: mapped[start..<min(start + chunk, mapped.count)])
    }
    let digest = hash.finalize().map { String(format: "%02x", $0) }.joined()
    guard digest == "08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2" else {
      throw NeutrinoFormatError("Neutrino-2 checkpoint checksum mismatch")
    }
    self.directory = directory
  }
}

/// Directory for the little-endian FV51MAC1 text weights.
struct NeutrinoDirectory {
  struct Entry: Decodable {
    let name: String
    let offset: Int
    let nbytes: Int
    let dtype: String
    let shape: [Int]
  }

  private struct Header: Decodable {
    let format: String
    let entries: [Entry]
    let attn_bits: [String: Int]
  }

  private let data: Data
  let entries: [String: Entry]
  let attentionBits: [String: Int]

  init(data: Data) throws {
    guard data.count >= 16, data.prefix(8).elementsEqual("FV51MAC1".utf8) else {
      throw NeutrinoFormatError("Expected an FV51MAC1 weight file")
    }
    let length = data.withUnsafeBytes {
      UInt64(littleEndian: $0.loadUnaligned(fromByteOffset: 8, as: UInt64.self))
    }
    guard length <= min(UInt64(data.count - 16), 16 * 1024 * 1024) else {
      throw NeutrinoFormatError("Invalid FV51MAC1 header length")
    }
    let end = 16 + Int(length)
    let header = try JSONDecoder().decode(Header.self, from: data.prefix(end).dropFirst(16))
    guard header.format == "fermion_v51_mac_v1" else {
      throw NeutrinoFormatError("Unsupported FV51MAC1 version")
    }

    var entries: [String: Entry] = [:]
    var previousEnd = end
    for entry in header.entries.sorted(by: { $0.offset < $1.offset }) {
      let widths = ["<f4": 4, "<f2": 2, "<u4": 4, "<i4": 4, "|u1": 1, "|i1": 1]
      guard let width = widths[entry.dtype],
            entry.offset >= previousEnd, entry.offset <= data.count,
            entry.nbytes > 0, entry.nbytes <= data.count - entry.offset,
            !entry.name.isEmpty, entries[entry.name] == nil else {
        throw NeutrinoFormatError("Invalid FV51MAC1 tensor: \(entry.name)")
      }
      var size = width
      for dimension in entry.shape {
        guard dimension > 0, size <= entry.nbytes / dimension else {
          throw NeutrinoFormatError("Invalid FV51MAC1 shape: \(entry.name)")
        }
        size *= dimension
      }
      guard size == entry.nbytes else {
        throw NeutrinoFormatError("Invalid FV51MAC1 tensor size: \(entry.name)")
      }
      previousEnd = entry.offset + entry.nbytes
      entries[entry.name] = entry
    }
    guard !entries.isEmpty else { throw NeutrinoFormatError("Empty FV51MAC1 directory") }
    self.entries = entries
    self.data = data
    attentionBits = header.attn_bits
  }

  func bytes(_ name: String, dtype: String, shape: [Int]? = nil) throws -> Data {
    guard let entry = entries[name], entry.dtype == dtype, shape == nil || entry.shape == shape else {
      throw NeutrinoFormatError("Missing or incompatible FV51MAC1 tensor: \(name)")
    }
    let start = data.startIndex + entry.offset
    return data[start..<(start + entry.nbytes)]
  }
}
