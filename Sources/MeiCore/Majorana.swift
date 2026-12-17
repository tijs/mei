import CryptoKit
import Darwin
import Foundation

/// Majorana's Mach architecture requires a separate, pinned Metal runtime.
/// Keep the GGUF admission and launch contract independent of MLX policies.
enum Majorana {
    static let name = "majorana-1"
    static let file = "Majorana-1.gguf"
    static let digest = "8dd84ba41d4c79b6f022b61d35b27aed83d567324eeb1d096718cc6a3fac878e"
    static let context = 8192
    static let artifact = ModelPull.Artifact(name: name, repo: "SyzygyResearch/Majorana-1-GGUF",
        revision: "7da69d7a02d071572d62d180af196205fa15861b", directoryName: name, includedFiles: [file])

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
    }

    static func environment(_ parent: [String: String]) -> [String] {
        let inherited = ["HOME", "TMPDIR", "LANG"].compactMap { key in
            parent[key].map { key + "=" + $0 }
        }
        // Mach renews Metal residency every few milliseconds and resets
        // its countdown on GPU work. Shorten the idle tail from 180 seconds.
        return inherited + ["GGML_METAL_RESIDENCY_KEEP_ALIVE_S=5"]
    }

    static func arguments(_ config: ServerConfig) -> [String] {
        let model = URL(fileURLWithPath: config.modelDirectory).appendingPathComponent(file)
        return ["-m", model.path, "--host", "127.0.0.1", "--port", String(config.port),
                "--alias", config.servedModelID, "-ngl", "99", "-fa", "on",
                "-c", String(config.contextCap), "-n", String(config.maxTokensDefault),
                "-np", "1", "-b", "512", "-ub", "256", "--threads", "4",
                // The pinned helper alternates CPU and Metal work. Let its CPU
                // workers sleep between jobs. The batch pool inherits this too.
                "--poll", "0",
                "--offline", "--no-webui", "--no-slots", "--no-context-shift",
                "--cors-origins", "localhost", "--no-ui-mcp-proxy", "--no-cache-idle-slots",
                "--no-cache-prompt", "--cache-ram", "0", "--jinja", "-lv", "2"]
    }
}

extension ServerConfig {
    package func launchMajoranaIfNeeded() throws {
        guard isMajorana else { return }
        guard let executable = Bundle.main.executableURL?.resolvingSymlinksInPath() else {
            throw ConfigError.invalidValue("cannot locate the Mei executable")
        }
        let helper = executable.deletingLastPathComponent().appendingPathComponent("mei-majorana")
        guard FileManager.default.isExecutableFile(atPath: helper.path) else {
            throw ConfigError.invalidValue("missing mei-majorana beside mei. Install the complete Mei release")
        }
        FileHandle.standardError.write(Data("mei: verifying Majorana before starting on 127.0.0.1:\(port)\n".utf8))
        guard Majorana.recognizes(URL(fileURLWithPath: modelDirectory)) else {
            throw ConfigError.invalidValue("Majorana checksum failed. Run mei pull majorana-1")
        }
        guard SetupProfile.named(Majorana.name)?.window(on: .scan()) != nil else {
            throw ConfigError.invalidValue("Majorana needs an Apple Silicon Mac with 16 GB and 9 GiB available")
        }
        // Replace the process so signals still reach the sole server. Pass no
        // inherited runtime options, proxy settings or download credentials.
        let args = [helper.path] + Majorana.arguments(self)
        let environment = Majorana.environment(ProcessInfo.processInfo.environment)
        var argv = args.map { strdup($0) } + [nil]
        var envp = environment.map { strdup($0) } + [nil]
        defer { for pointer in argv + envp { free(pointer) } }
        guard !argv.dropLast().contains(nil), !envp.dropLast().contains(nil) else { throw POSIXError(.ENOMEM) }
        execve(helper.path, &argv, &envp)
        throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
    }
}
