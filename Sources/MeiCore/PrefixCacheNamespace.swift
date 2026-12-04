import CryptoKit
import Foundation

/// Persistent KV is valid for one computation, not one public model name.
/// Only an explicitly shared disk tier needs a repeatable identity. Hash the
/// actual flat bundle (including weight bytes), not its path or profile name.
/// Unknown layouts fall back to process-local reuse. Bundles must remain
/// unchanged while loaded, as the loader itself requires.
enum PrefixCacheNamespace {
    static func key(for config: ServerConfig) -> String {
        guard config.effectiveCacheMode == .disk, !config.disposableKVCache,
              let artifact = try? fingerprint(URL(fileURLWithPath: config.modelDirectory))
        else { return "mei-instance-\(UUID().uuidString)" }
        // A custom kernel policy must not recover state from a different
        // computation. Extra misses for diagnostics-only switches are safe.
        let switches = ProcessInfo.processInfo.environment.filter { key, _ in
            key.hasPrefix("VMLX_") || key.hasPrefix("MLX_") || key.hasPrefix("MEI_EXPERIMENTAL_")
        }
        var scope = SHA256()
        for (key, value) in switches.sorted(by: { $0.key < $1.key }) {
            scope.update(data: Data(key.utf8) + Data([0]) + Data(value.utf8) + Data([0]))
        }
        let policy = scope.finalize().map { String(format: "%02x", $0) }.joined()
        // Bump the epoch when the backend's persisted state changes.
        return "mei-kv1-\(artifact)-\(policy)-ctx\(config.contextCap)-win\(config.maxKVWindowSize)"
            + "-bits\(config.kvBits ?? 0)-group\(config.kvGroupSize)-start\(config.quantizedKVStart)"
    }

    private static func fingerprint(_ directory: URL) throws -> String? {
        let files = try FileManager.default.contentsOfDirectory(at: directory,
            includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles])
        for url in files {
            // Do not guess whether an uninspected nested model contributes to KV.
            let resolved = url.resolvingSymlinksInPath()
            if try resolved.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true { return nil }
        }
        let inputs = files.filter { ["json", "json5", "safetensors", "jinja", "model", "txt"].contains($0.pathExtension) }
        guard inputs.contains(where: { $0.pathExtension == "safetensors" }),
              inputs.contains(where: { $0.lastPathComponent == "config.json" }) else { return nil }
        // Do not claim a stable identity for an index pointing outside the
        // set of shards actually read below.
        let names = Set(inputs.map(\.lastPathComponent))
        for index in inputs where index.lastPathComponent.hasSuffix(".safetensors.index.json") {
            struct Index: Decodable { let weight_map: [String: String] }
            let map = try JSONDecoder().decode(Index.self, from: Data(contentsOf: index))
            guard map.weight_map.values.allSatisfy(names.contains) else { return nil }
        }
        var manifest = SHA256()
        for url in inputs.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            let file = try FileHandle(forReadingFrom: url)
            defer { try? file.close() }
            var digest = SHA256()
            while let chunk = try file.read(upToCount: 1 << 20), !chunk.isEmpty { digest.update(data: chunk) }
            manifest.update(data: Data(url.lastPathComponent.utf8) + Data([0]) + Data(digest.finalize()))
        }
        return manifest.finalize().map { String(format: "%02x", $0) }.joined()
    }
}
