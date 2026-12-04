import CryptoKit
import Darwin
import Foundation

/// The initial selective-read profile is scoped to the hardware, SSD volume,
/// and exact vocabulary-Q4 bundle that ran through qualification.
enum InklingSpillQualification {
    struct FileDigest: Decodable {
        let sha256: String
        let size: UInt64
    }

    struct VerifiedBundle: Codable, Sendable {
        private let versions: [URL: FileVersion]

        init?(files: [URL]) {
            var versions: [URL: FileVersion] = [:]
            for file in files {
                guard let version = FileVersion(file) else { return nil }
                versions[file] = version
            }
            self.versions = versions
        }

        var isCurrent: Bool {
            versions.allSatisfy { FileVersion($0.key) == $0.value }
        }

        static func readReceipt(from url: URL, covering files: [URL]) -> VerifiedBundle? {
            guard let file = try? FileHandle(forReadingFrom: url) else { return nil }
            defer { try? file.close() }
            guard let data = try? file.read(upToCount: 32_769), data.count <= 32_768,
                  let receipt = try? JSONDecoder().decode(Self.self, from: data),
                  Set(receipt.versions.keys) == Set(files), receipt.isCurrent else { return nil }
            return receipt
        }

        func writeReceipt(to url: URL) throws {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(),
                withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            try JSONEncoder().encode(self).write(to: url, options: .atomic)
        }
    }

    private struct FileVersion: Codable, Equatable, Sendable {
        let device: dev_t
        let inode: ino_t
        let size: off_t
        let modifiedSeconds: Int
        let modifiedNanoseconds: Int
        let changedSeconds: Int
        let changedNanoseconds: Int

        init?(_ file: URL) {
            var info = stat()
            guard stat(file.path, &info) == 0 else { return nil }
            device = info.st_dev
            inode = info.st_ino
            size = info.st_size
            modifiedSeconds = info.st_mtimespec.tv_sec
            modifiedNanoseconds = info.st_mtimespec.tv_nsec
            changedSeconds = info.st_ctimespec.tv_sec
            changedNanoseconds = info.st_ctimespec.tv_nsec
        }
    }

    static let qualifiedColdPageBudget = 24

    private static let qualifiedKernelSettings = [
        "VMLX_INKLING_ATTENTION_BITS": "8",
        "VMLX_INKLING_BOUNDED_LOCAL_KV": "1",
        "VMLX_INKLING_COMPILE_PRIMITIVES": "1",
        "VMLX_INKLING_DEPTH_MIX": "step256",
        "VMLX_INKLING_FUSED_MASK": "1",
        "VMLX_INKLING_FUSED_SHORT_CONV": "1",
        "VMLX_INKLING_MIXED_HEAD": "1",
        "VMLX_INKLING_SORT_EXPERT_PREFILL": "1",
    ]
    private static let manifestHash = "431a796eee9eb1f9df682c88c1d697ec9cef0823230ce2936be0344fabd0841b"
    private static let requiredMetadata = [
        "chat_template.jinja", "config.json", "generation_config.json",
        "model.safetensors.index.json", "processor_config.json", "special_tokens_map.json",
        "tokenizer.json", "tokenizer_config.json",
    ]

    static func verifiedBundle(_ config: ServerConfig, cpuBrand: String, memory: UInt64) -> VerifiedBundle? {
        let environment = ProcessInfo.processInfo.environment
        guard config.isInklingMini, config.automaticContext, config.kvBits == nil,
              config.prefillStepSize == 128, config.maxKVWindowSize == 0,
              cpuBrand == "Apple M1 Max", memory == 32 << 30,
              environment["VMLX_INKLING_SPILL_COLD_PAGES"] == nil,
              environment["VMLX_INKLING_COMPILE_ATTENTION_RESIDUAL"] != "1",
              qualifiedKernelSettings.allSatisfy({ environment[$0.key] == $0.value }),
              isStartupVolume(config.resolvedActiveKVSpillDirectory) else { return nil }
        let directory = URL(fileURLWithPath: config.modelDirectory, isDirectory: true).resolvingSymlinksInPath()
        return verifiedCuratedBundle(directory)
    }

    static func isStartupVolume(_ directory: URL) -> Bool {
        let keys: Set<URLResourceKey> = [.volumeIsInternalKey, .volumeIdentifierKey]
        guard let volume = try? directory.resourceValues(forKeys: keys), volume.volumeIsInternal == true,
              let identifier = volume.volumeIdentifier,
              let startup = try? URL(fileURLWithPath: "/private/var").resourceValues(forKeys: keys),
              let startupIdentifier = startup.volumeIdentifier else { return false }
        return identifier.isEqual(startupIdentifier)
    }

    private static func verifiedCuratedBundle(_ directory: URL) -> VerifiedBundle? {
        let manifest = directory.appendingPathComponent("checksums.json")
        guard let initial = VerifiedBundle(files: [directory, manifest]),
              let file = try? FileHandle(forReadingFrom: manifest) else { return nil }
        defer { try? file.close() }
        guard let data = try? file.read(upToCount: 4096), digestHex(SHA256.hash(data: data)) == manifestHash,
              let artifacts = try? JSONDecoder().decode([String: FileDigest].self, from: data),
              let names = try? FileManager.default.contentsOfDirectory(atPath: directory.path) else { return nil }
        let shards = artifacts.keys.filter { $0.hasSuffix(".safetensors") }.sorted()
        guard Set(names.filter { $0.hasSuffix(".safetensors") }) == Set(shards) else { return nil }
        let required = requiredMetadata + shards
        let payloads = required.map { directory.appendingPathComponent($0) }
        let files = [directory, manifest] + payloads
        let receiptURL = receiptLocation(for: directory)
        if let receiptURL, let receipt = VerifiedBundle.readReceipt(from: receiptURL, covering: files), initial.isCurrent {
            return receipt
        }
        guard let complete = VerifiedBundle(files: files), initial.isCurrent else { return nil }
        print("mei: verifying the Inkling bundle for selective SSD reads")
        guard zip(required, payloads).allSatisfy({ name, path in
                  guard let expected = artifacts[name] else { return false }
                  return matchesFile(path, expected: expected)
              }), complete.isCurrent else { return nil }
        if let receiptURL { try? complete.writeReceipt(to: receiptURL) }
        return complete
    }

    private static func receiptLocation(for directory: URL) -> URL? {
        let cache = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
        let key = digestHex(SHA256.hash(data: Data((manifestHash + directory.path).utf8)))
        return cache?.appendingPathComponent("mei/inkling-bundle-verification-v1", isDirectory: true)
            .appendingPathComponent(key + ".json")
    }

    /// Check the exact payload incrementally to keep model startup memory bounded.
    static func matchesFile(_ url: URL, expected: FileDigest) -> Bool {
        guard let file = try? FileHandle(forReadingFrom: url) else { return false }
        defer { try? file.close() }
        do {
            guard try file.seekToEnd() == expected.size else { return false }
            try file.seek(toOffset: 0)
            let descriptor = file.fileDescriptor
            if expected.size >= 64 << 20, fcntl(descriptor, F_NOCACHE, 1) != 0 { return false }
            let capacity = Int(min(max(expected.size, 1), 4 << 20))
            let buffer = UnsafeMutableRawPointer.allocate(byteCount: capacity, alignment: Int(getpagesize()))
            defer { buffer.deallocate() }
            var digest = SHA256()
            var remaining = expected.size
            while remaining > 0 {
                let size = read(descriptor, buffer, Int(min(remaining, UInt64(capacity))))
                if size < 0 && errno == EINTR { continue }
                guard size > 0 else { return false }
                digest.update(bufferPointer: UnsafeRawBufferPointer(start: buffer, count: size))
                remaining -= UInt64(size)
            }
            return digestHex(digest.finalize()) == expected.sha256
        } catch {
            return false
        }
    }

    private static func digestHex(_ digest: SHA256Digest) -> String {
        digest.map { String(format: "%02x", $0) }.joined()
    }
}
