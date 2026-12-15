import CryptoKit
import Foundation
import MLXLLM
import MLXLMCommon

/// The pinned Gemma text sanitizer discards these weights after loading them.
/// Scope early exclusion to its known mixed shard. vMLX can skip validation
/// of an entire shard if every key is excluded, so never opt in by name alone.
enum GemmaTextLoad {
    @TaskLocal static var skipMedia = false

    static func canSkipMedia(in directory: URL) -> Bool {
        guard GemmaProfile.isComplete(directory: directory),
              let file = try? FileHandle(forReadingFrom: directory.appendingPathComponent("model.safetensors"))
        else { return false }
        defer { try? file.close() }
        return matchesHeader(file)
    }

    static func matchesHeader(_ file: FileHandle) -> Bool {
        let headerSize = 352_186
        guard let prefix = try? file.read(upToCount: 8), prefix.count == 8,
              prefix.withUnsafeBytes({ UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }) == headerSize,
              let header = try? file.read(upToCount: headerSize), header.count == headerSize else { return false }
        return SHA256.hash(data: header).map { String(format: "%02x", $0) }.joined()
            == "5ee7251b0a2bb611b13f8b326e281da2e54b85cc95a5be3edcf2cdbdd6790f9f"
    }

    static func excludes(_ key: String) -> Bool {
        skipMedia && (key.hasPrefix("vision_tower.") || key.hasPrefix("audio_tower.")
            || key.hasPrefix("embed_vision.") || key.hasPrefix("embed_audio."))
    }
}

extension Gemma4TextModel: @retroactive SafetensorsLoadKeyExcluding {
    public func excludeFromGenericSafetensorsLoad(key: String) -> Bool {
        GemmaTextLoad.excludes(key)
    }
}
