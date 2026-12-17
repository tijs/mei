import CryptoKit
import Foundation

/// Admission and serving defaults for the pinned Majorana 1 GGUF.
enum Majorana {
    static let name = "majorana-1"
    static let file = "Majorana-1.gguf"
    static let digest = "8dd84ba41d4c79b6f022b61d35b27aed83d567324eeb1d096718cc6a3fac878e"
    static let context = 8192
    static let artifact = ModelPull.Artifact(name: name, repo: "SyzygyResearch/Majorana-1-GGUF",
        revision: "7da69d7a02d071572d62d180af196205fa15861b", directoryName: name, includedFiles: [file])

    static func isBundle(_ directory: URL) -> Bool {
        FileManager.default.fileExists(atPath: directory.appendingPathComponent(file).path)
            && !FileManager.default.fileExists(atPath: directory.appendingPathComponent("config.json").path)
    }

    static func recognizes(_ directory: URL) -> Bool {
        let url = directory.appendingPathComponent(file).resolvingSymlinksInPath()
        guard let info = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
              info.isRegularFile == true, info.fileSize == 5_708_831_072,
              let handle = try? FileHandle(forReadingFrom: url) else { return false }
        defer { try? handle.close() }
        return (try? checksum(handle)) == digest
    }

    static func checksum(_ handle: FileHandle) throws -> String {
        var hash = SHA256()
        // Foundation can retain autoreleased chunks until the whole file has
        // been read. Drain each chunk before asking for the next one.
        while try autoreleasepool(invoking: { () throws -> Bool in
            guard let data = try handle.read(upToCount: 4 << 20), !data.isEmpty else { return false }
            hash.update(data: data)
            return true
        }) {}
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    static func configure(_ config: inout ServerConfig, arguments: [String],
                          saved: SavedServerConfig.Selection?, explicitContext: Bool) throws {
        let supported = ["--model", "--model-dir", "--config", "--served-model-id",
                         "--host", "--port", "--context-cap", "--max-tokens"]
        for index in stride(from: 0, to: arguments.count, by: 2) {
            guard supported.contains(arguments[index]) else {
                throw ConfigError.invalidValue("Majorana does not support \(arguments[index])")
            }
        }
        guard config.host == "127.0.0.1", (1...65535).contains(config.port) else {
            throw ConfigError.invalidValue("Majorana requires 127.0.0.1 and a port from 1 to 65535")
        }
        guard !config.servedModelID.isEmpty, !config.servedModelID.hasPrefix("-"),
              !config.servedModelID.contains(",") else {
            throw ConfigError.invalidValue("Majorana requires a single model ID")
        }
        if let saved, saved.checkpoint != digest {
            throw ConfigError.invalidValue("Majorana checkpoint changed. Run mei setup again")
        }
        if !explicitContext { config.contextCap = saved?.context ?? context }
        config.automaticContext = false
        if !config.maxTokensExplicit { config.maxTokensDefault = min(saved?.reply ?? 1024, config.contextCap / 2) }
        guard (512...context).contains(config.contextCap),
              (1..<config.contextCap).contains(config.maxTokensDefault) else {
            throw ConfigError.invalidValue("Majorana requires 512–8192 context tokens and a positive reply shorter than the window")
        }
        config.isMajorana = true
        config.cacheMode = .memory
        config.cacheDecision = "Majorana visit snapshots"
        config.prefillStepSize = 128
        config.applyMajoranaDefaults()
    }
}
