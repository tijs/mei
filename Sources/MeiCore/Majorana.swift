import CryptoKit
import Foundation

/// Admission and serving defaults for the pinned Majorana 1 bundles.
enum Majorana {
    static let name = "majorana-1"
    static let file = "Majorana-1.gguf"
    static let length = 5_708_831_072
    static let digest = "8dd84ba41d4c79b6f022b61d35b27aed83d567324eeb1d096718cc6a3fac878e"
    static let artifact = ModelPull.Artifact(name: name, repo: "SyzygyResearch/Majorana-1-GGUF",
        revision: "f095a0ed9367811a7e8aa705a7956d3563746369", directoryName: name, includedFiles: [file])

    enum Format: Sendable {
        case legacy, native

        init(directory: URL) {
            self = MajoranaBundle.hasMarker(directory) ? .native : .legacy
        }

        var marker: String { self == .native ? MajoranaBundle.file : Majorana.file }
        var checkpoint: String { self == .native ? MajoranaBundle.digest : Majorana.digest }

        // A saved selection can outlive a change to the model directory.
        // Never switch formats between configuration and opening the weights.
        func validateSelection(in directory: URL) throws {
            guard !Majorana.hasMixedFormats(directory) else {
                throw ConfigError.invalidValue("Keep Majorana GGUF and safetensors in separate directories")
            }
            guard self == Format(directory: directory) else {
                throw ConfigError.invalidValue("Majorana checkpoint changed. Run mei setup again")
            }
        }
    }

    static func marker(in directory: URL) -> String { Format(directory: directory).marker }
    static func checkpoint(in directory: URL) -> String { Format(directory: directory).checkpoint }

    static func isBundle(_ directory: URL) -> Bool {
        if MajoranaBundle.hasMarker(directory) { return true }
        return hasLegacyWeights(directory) && !hasSeparateModelFiles(directory)
    }

    static func hasLegacyWeights(_ directory: URL) -> Bool {
        FileManager.default.fileExists(atPath: directory.appendingPathComponent(file).path)
    }

    // The single-file download never supplies either of these files. Even
    // incomplete safetensors bundles must not be repaired by adding a GGUF.
    static func hasSeparateModelFiles(_ directory: URL) -> Bool {
        ["config.json", MajoranaBundle.file].contains {
            FileManager.default.fileExists(atPath: directory.appendingPathComponent($0).path)
        }
    }

    static func hasMixedFormats(_ directory: URL) -> Bool {
        hasLegacyWeights(directory) && hasSeparateModelFiles(directory)
    }

    // Setup can display limits before reading the entire checkpoint. This
    // metadata check must never authorize a save, download or model load.
    static func hasSetupFiles(_ directory: URL) -> Bool {
        guard !hasMixedFormats(directory) else { return false }
        if MajoranaBundle.hasMarker(directory) {
            var files = [MajoranaBundle.file: MajoranaBundle.length]
            for (name, size, _) in MajoranaBundle.sidecars { files[name] = size }
            return ModelArtifactCheck.hasFiles(files, directory: directory)
        }
        return ModelArtifactCheck.hasFiles([file: length], directory: directory)
    }

    static func recognizes(_ directory: URL) -> Bool {
        guard !hasMixedFormats(directory) else { return false }
        if MajoranaBundle.hasMarker(directory) {
            return (try? MajoranaBundle.open(directory)) != nil
        }
        let url = directory.appendingPathComponent(file).resolvingSymlinksInPath()
        guard let info = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
              info.isRegularFile == true, info.fileSize == length,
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
                         "--host", "--port", "--context-cap", "--max-tokens", "--reasoning-effort", "--cache-mode"]
        var explicitCacheMode = false
        for index in stride(from: 0, to: arguments.count, by: 2) {
            if arguments[index] == "--cache-mode" { explicitCacheMode = true }
            guard supported.contains(arguments[index]) else {
                throw ConfigError.invalidValue("Majorana does not support \(arguments[index])")
            }
        }
        // Match the effort_map in the checksum-pinned chat template.
        if let effort = config.reasoningEffort,
           !["none", "minimal", "low", "medium", "high", "xhigh", "max"].contains(effort) {
            throw ConfigError.invalidValue("Majorana reasoning effort must be none, minimal, low, medium, high, xhigh or max")
        }
        guard config.host == "127.0.0.1", (1...65535).contains(config.port) else {
            throw ConfigError.invalidValue("Majorana requires 127.0.0.1 and a port from 1 to 65535")
        }
        guard !config.servedModelID.isEmpty, !config.servedModelID.hasPrefix("-"),
              !config.servedModelID.contains(",") else {
            throw ConfigError.invalidValue("Majorana requires a single model ID")
        }
        let directory = URL(fileURLWithPath: config.modelDirectory)
        let format = Format(directory: directory)
        try format.validateSelection(in: directory)
        if let saved, saved.checkpoint != format.checkpoint {
            throw ConfigError.invalidValue("Majorana checkpoint changed. Run mei setup again")
        }
        let ceiling = ContextProfile.majorana.autoLimit
        if !explicitContext, let saved {
            // Previous setup versions only stored a fixed numeric limit.
            config.contextCap = saved.context
            config.automaticContext = saved.automaticContext == true
        } else if config.automaticContext {
            config.contextCap = ceiling
        }
        if !config.maxTokensExplicit { config.maxTokensDefault = min(saved?.reply ?? 1024, config.contextCap / 2) }
        guard (512...ceiling).contains(config.contextCap),
              (1..<config.contextCap).contains(config.maxTokensDefault) else {
            throw ConfigError.invalidValue("Majorana requires 512–\(ceiling) context tokens and a positive reply shorter than the window")
        }
        config.majoranaFormat = format
        if !explicitCacheMode, config.cacheMode == .auto { config.cacheMode = .memory }
        guard config.cacheMode == .memory || config.cacheMode == .off else {
            throw ConfigError.invalidValue("Majorana supports --cache-mode off or memory")
        }
        config.prefillStepSize = 256
        // Bound reusable Metal buffers separately from the retained prefix snapshots.
        if !config.cacheLimitExplicit { config.cacheLimitBytes = 64 << 20 }
        config.applyMajoranaDefaults()
    }
}
