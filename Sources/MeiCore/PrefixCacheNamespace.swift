import CryptoKit
import Foundation
import Darwin

/// Persistent KV is valid for one computation, not one public model name.
/// Persistent reuse is deliberately host-local: bind to the installed file
/// versions on local APFS. This is not a portable content digest. An identical
/// copy may miss; reading gigabytes of resident weights a second time is worse.
/// Unknown storage/layouts get an instance-only namespace.
enum PrefixCacheNamespace {
    static func instanceKey() -> String { "mei-instance-\(UUID().uuidString)" }

    static func persistentKey(for config: ServerConfig, loadingFrom directory: URL) -> String? {
        guard config.effectiveCacheMode == .disk, !config.disposableKVCache else { return nil }
        // Directory enumeration can refuse a symlink even when the loader
        // can read its files. Fingerprint the actual load root. If the link
        // has moved since we selected that root, keep the cache private.
        let current = URL(fileURLWithPath: config.modelDirectory, isDirectory: true)
            .resolvingSymlinksInPath()
        guard current.path.utf8.elementsEqual(directory.path.utf8),
              let artifact = try? fingerprint(directory) else { return nil }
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
        return "mei-kv2-\(artifact)-\(policy)-ctx\(config.contextCap)-win\(config.maxKVWindowSize)"
            + "-bits\(config.kvBits ?? 0)-group\(config.kvGroupSize)-start\(config.quantizedKVStart)"
    }

    static func fingerprint(_ directory: URL) throws -> String? {
        let files = try FileManager.default.contentsOfDirectory(at: directory,
            includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles])
        for url in files {
            // Do not guess whether an uninspected nested model contributes to KV.
            let resolved = url.resolvingSymlinksInPath()
            if try resolved.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true { return nil }
        }
        // Include all visible regular payloads, not just known extensions.
        guard files.contains(where: { $0.pathExtension == "safetensors" }),
              files.contains(where: { $0.lastPathComponent == "config.json" }) else { return nil }
        let shards = Set(files.filter { $0.pathExtension == "safetensors" }.map(\.lastPathComponent))
        for index in files where index.lastPathComponent.hasSuffix(".safetensors.index.json") {
            struct Index: Decodable { let weight_map: [String: String] }
            // Flat indexes only. Never read unbounded metadata to decide reuse.
            let handle = try FileHandle(forReadingFrom: index)
            defer { try? handle.close() }
            let maxIndexSize = 8 << 20
            guard let data = try handle.read(upToCount: maxIndexSize + 1), data.count <= maxIndexSize else { return nil }
            let map = try JSONDecoder().decode(Index.self, from: data)
            guard !map.weight_map.isEmpty, map.weight_map.values.allSatisfy(shards.contains) else { return nil }
        }
        var manifest = SHA256()
        for url in files.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            // Resolve symlinks before checking filesystem guarantees: a flat
            // bundle may point at shards on another volume (e.g. HF snapshots).
            let target = url.resolvingSymlinksInPath()
            let volume = try target.resourceValues(forKeys: [.volumeTypeNameKey, .volumeIsLocalKey,
                                                            .volumeUUIDStringKey, .volumeSupportsPersistentIDsKey])
            guard volume.volumeTypeName == "apfs", volume.volumeIsLocal == true,
                  volume.volumeSupportsPersistentIDs == true, let uuid = volume.volumeUUIDString else { return nil }
            var st = stat()
            guard stat(target.path, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else { return nil }
            // User-set mtime and size alone do not identify a revision. ctime
            // changes even if the old mtime is restored; inode + birth time
            // separate replacements, and the volume UUID scopes inode IDs.
            let fields = [url.lastPathComponent, uuid, String(st.st_ino), String(st.st_gen), String(st.st_size),
                          timestamp(st.st_birthtimespec), timestamp(st.st_mtimespec), timestamp(st.st_ctimespec)]
            for field in fields { manifest.update(data: Data(field.utf8) + Data([0])) }
        }
        return manifest.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func timestamp(_ t: timespec) -> String { "\(t.tv_sec):\(t.tv_nsec)" }
}
