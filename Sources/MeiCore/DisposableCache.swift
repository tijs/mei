import Darwin
import Foundation

/// Only the CLI claims a directory. Parsing a plan or embedding Mei must
/// neither create directories nor install process-wide signal handlers.
package final class DisposableCache: Sendable {
    private final class Directory: Sendable {
        let fd: Int32
        init(parent: Int32, name: String, exclusive: Bool) throws {
            if mkdirat(parent, name, 0o700) != 0 && (exclusive || errno != EEXIST) {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            fd = openat(parent, name, O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC | O_RDONLY)
            guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        }
        deinit { close(fd) }

        func matches(parent: Directory, name: String) -> Bool {
            var held = stat(), current = stat()
            return fstat(fd, &held) == 0
                && fstatat(parent.fd, name, &current, AT_SYMLINK_NOFOLLOW) == 0
                && held.st_dev == current.st_dev && held.st_ino == current.st_ino
        }

        // Stay relative to an open directory. Never follow links, recurse into
        // arbitrary subdirectories or remove unknown files on a failed cleanup.
        func clear(companion: Bool) {
            let copy = dup(fd)
            guard copy >= 0 else { return }
            guard let stream = fdopendir(copy) else { close(copy); return }
            defer { closedir(stream) }
            var names: [String] = []
            while let entry = readdir(stream) {
                let name = withUnsafeBytes(of: entry.pointee.d_name) {
                    String(decoding: $0.prefix(Int(entry.pointee.d_namlen)), as: UTF8.self)
                }
                if companion {
                    guard name.wholeMatch(of: /ssm-[0-9a-f]{64}(\.json|(\.partial-[0-9A-Fa-f]{8})?\.safetensors)/) != nil else { continue }
                } else {
                    guard name.wholeMatch(of: /cache_index\.db(-wal|-shm|-journal)?|[0-9a-f]{32}(\.partial-[0-9A-Fa-f]{8})?\.safetensors/) != nil else { continue }
                }
                names.append(name)
            }
            for name in names {
                var info = stat()
                if fstatat(fd, name, &info, AT_SYMLINK_NOFOLLOW) == 0,
                   info.st_mode & S_IFMT == S_IFREG {
                    unlinkat(fd, name, 0)
                }
            }
        }
    }

    private let parent: Directory
    private let session: Directory
    private let companion: Directory
    private let name: String
    private let lock = NSLock()

    package init?(_ config: ServerConfig) throws {
        guard config.disposableKVCache, config.effectiveCacheMode == .disk else { return nil }
        let url = URL(fileURLWithPath: config.kvCacheDir)
        let model = url.deletingLastPathComponent()
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("mei-kv-cache")
        name = url.lastPathComponent
        guard UUID(uuidString: name)?.uuidString == name,
              model.deletingLastPathComponent().path == root.path,
              !["", ".", ".."].contains(model.lastPathComponent)
        else { throw POSIXError(.EINVAL) }
        let base = try Directory(parent: AT_FDCWD, name: root.path, exclusive: false)
        parent = try Directory(parent: base.fd, name: model.lastPathComponent, exclusive: false)
        session = try Directory(parent: parent.fd, name: name, exclusive: true)
        companion = try Directory(parent: session.fd, name: "ssm_companion", exclusive: true)
    }

    package func cleanup() {
        lock.lock()
        defer { lock.unlock() }
        guard session.matches(parent: parent, name: name) else { return }
        if companion.matches(parent: session, name: "ssm_companion") {
            companion.clear(companion: true)
            unlinkat(session.fd, "ssm_companion", AT_REMOVEDIR)
        }
        session.clear(companion: false)
        unlinkat(parent.fd, name, AT_REMOVEDIR)
    }
}
