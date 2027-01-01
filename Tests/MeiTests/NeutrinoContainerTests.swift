import Foundation
import Testing
@testable import MeiCore

// Swift initializes a static property once, including when suites run in parallel.
enum NeutrinoTestFixture {
  static let checkpoint = Result {
    let path = try #require(ProcessInfo.processInfo.environment["MEI_NEUTRINO_WEIGHTS"])
    return try NeutrinoContainer(url: URL(fileURLWithPath: path))
  }
}

@Suite("Neutrino checkpoint")
struct NeutrinoContainerTests {
  private func file(_ entries: [[String: Any]]) throws -> Data {
    let json = try JSONSerialization.data(withJSONObject: [
      "format": "fermion_v51_mac_v1", "entries": entries, "attn_bits": [:] as [String: Int]
    ])
    var data = Data("FV51MAC1".utf8)
    withUnsafeBytes(of: UInt64(json.count).littleEndian) { data.append(contentsOf: $0) }
    data.append(json)
    data.append(Data(count: 512 - data.count))
    data.append(contentsOf: [1, 2, 3, 4])
    return data
  }

  private func tensor(_ name: String = "a", offset: Int = 512, size: Int = 2) -> [String: Any] {
    ["name": name, "offset": offset, "dtype": "|u1", "shape": [size], "nbytes": 2]
  }

  @Test func slices() throws {
    let data = try file([tensor("b", offset: 514), tensor()])
    let directory = try NeutrinoDirectory(data: data)
    #expect(try directory.bytes("b", dtype: "|u1", shape: [2]) == Data([3, 4]))
    #expect(throws: NeutrinoFormatError.self) { try directory.bytes("a", dtype: "<f2") }
    #expect(throws: NeutrinoFormatError.self) { try directory.bytes("a", dtype: "|u1", shape: [1]) }
  }

  @Test func invalidDirectory() throws {
    for entries in [[], [tensor(), tensor(offset: 514)], [tensor(), tensor("b", offset: 513)],
                    [tensor(offset: 10)], [tensor(offset: 515)], [tensor(size: Int.max)],
                    [tensor(size: 1)], [tensor(size: 0)]] {
      let data = try file(entries)
      #expect(throws: NeutrinoFormatError.self) { try NeutrinoDirectory(data: data) }
    }
    let truncated = Data("FV51MAC1".utf8) + Data(repeating: 255, count: 8)
    #expect(throws: NeutrinoFormatError.self) { try NeutrinoDirectory(data: truncated) }
  }

  @Test(.enabled(if: ProcessInfo.processInfo.environment["MEI_NEUTRINO_WEIGHTS"] != nil))
  func checkpoint() throws {
    let model = try NeutrinoTestFixture.checkpoint.get()
    for prefix in ["exp", "vocab"] {
      try verifyTable(model.directory, prefix: prefix)
    }
    let checkpoint = try NeutrinoWeights(model)
    let vocab = checkpoint.vocabulary
    let first = try #require(checkpoint.layers.first)
    for (rotation, width) in [(checkpoint.embedRotation, 2304), (checkpoint.headRotation, 2304),
                              (first.inputRotation, 2304), (first.outputRotation, 3072),
                              (first.gateRotation, 2304), (first.downRotation, 1152)] {
      let x = (0..<width).map { Float($0 % 17 - 8) / 8 }
      let restored = try rotation.apply(rotation.apply(x), inverse: true)
      #expect(zip(x, restored).allSatisfy { abs($0 - $1) < 0.00001 })
    }
    let tiers = try model.directory.bytes("embed.tier_of_tok", dtype: "|u1")
    for tier in UInt8(0)...3 {
      let index = try #require(tiers.firstIndex(of: tier))
      let embedding = try vocab.embedding(index - tiers.startIndex)
      #expect(embedding.needsRotation == (tier != 3))
      #expect(embedding.values.count == 2304 && embedding.values.allSatisfy(\.isFinite))
    }
    #expect(throws: NeutrinoFormatError.self) { try vocab.embedding(200058) }
    #expect(throws: NeutrinoFormatError.self) { try vocab.outputIndex(-1) }
    for head in [vocab.head3, vocab.head4] {
      let row = try head.unpack(row: head.rows - 1)
      #expect(row.count == 2304 && row.allSatisfy(\.isFinite))
    }
    #expect(try vocab.headBlock(group: 3177).rate == 8)
    #expect(throws: NeutrinoFormatError.self) { try vocab.headBlock(group: 3178) }
    for layer in checkpoint.layers {
      #expect(layer.attention.count == 6)
      for weights in layer.attention.values {
        let values = try weights.packed.unpack(row: weights.packed.rows - 1)
        #expect(values.count == weights.packed.columns && values.allSatisfy(\.isFinite))
      }
      for weights in [layer.gateUp, layer.down] {
        #expect(weights.descriptors.count == 256)
      }
    }
  }

  // The expanded table stores four rotations and two output sign bits.
  // This checks the table representation, not the packed stream decoder.
  private func verifyTable(_ directory: NeutrinoDirectory, prefix: String) throws {
    let lut = try directory.bytes(prefix + "_lut_i8", dtype: "|i1", shape: [1024, 4])
    let table = try directory.bytes(prefix + "_cb128k", dtype: "<f2", shape: [16384, 4])
    table.withUnsafeBytes { bytes in
      for row in 0..<16384 {
        for lane in 0..<4 {
          let source = (row & 1023) * 4 + ((lane + (row >> 12)) & 3)
          let level = Int8(bitPattern: lut[lut.startIndex + source])
          let negative = lane < 2 && row & (1024 << lane) != 0
          let expected = Float16(level) / (negative ? -32 : 32)
          let actual = bytes.loadUnaligned(fromByteOffset: 2 * (row * 4 + lane), as: Float16.self)
          if actual != expected {
            Issue.record("Mismatch in \(prefix) row \(row) lane \(lane)")
            return
          }
        }
      }
    }
  }
}
