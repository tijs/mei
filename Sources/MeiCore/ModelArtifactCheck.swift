import Foundation

/// Is the model on disk the artifact a profile's settings were measured on?
///
public enum ModelArtifactCheck {
    public enum Alignment: Equatable {
        case aligned
        case unaligned(unalignedShards: Int, totalShards: Int)
        case unknown(String)
    }

    /// safetensors layout: 8-byte little-endian header length, then that many
    /// bytes of JSON, then the data segment. `data_offsets` are RELATIVE to the
    /// data segment start, so the whole payload is naturally aligned exactly
    /// when the segment start — 8 + headerLength — is 8-byte aligned.
    public static func alignment(ofModelDirectory dir: String) -> Alignment {
        let fm = FileManager.default
        if fm.fileExists(atPath: (dir as NSString)
            .appendingPathComponent("MEI_ALIGN_MANIFEST.json")) {
            return .aligned   // produced by tools/align_safetensors.py
        }
        guard let entries = try? fm.contentsOfDirectory(atPath: dir) else {
            return .unknown("cannot read \(dir)")
        }
        let shards = entries.filter { $0.hasSuffix(".safetensors") }.sorted()
        guard !shards.isEmpty else { return .unknown("no .safetensors in \(dir)") }

        var unaligned = 0
        for shard in shards {
            let path = (dir as NSString).appendingPathComponent(shard)
            guard let h = FileHandle(forReadingAtPath: path) else {
                return .unknown("cannot open \(shard)")
            }
            defer { try? h.close() }
            guard let head = try? h.read(upToCount: 8), head.count == 8 else {
                return .unknown("short read on \(shard)")
            }
            let headerLength = head.withUnsafeBytes {
                $0.loadUnaligned(as: UInt64.self).littleEndian
            }
            if (8 &+ headerLength) % 8 != 0 { unaligned += 1 }
        }
        return unaligned == 0
            ? .aligned
            : .unaligned(unalignedShards: unaligned, totalShards: shards.count)
    }
}
