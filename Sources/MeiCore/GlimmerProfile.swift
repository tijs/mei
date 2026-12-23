import Darwin
import Foundation

/// The text-only Magnitude IQ3_XXS checkpoint and matching Meta drafter.
public enum GlimmerProfile {
    static let name = "muse-glimmer-1.5-iq3"
    static let context = 16_384
    static let memory: UInt64 = 32 << 30
    static let footprint = 16 << 30
    static let target = "IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf"
    static let drafter = "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"

    static let artifact = ModelPull.Artifact(name: name,
        repo: "magnitudedev/Muse-Glimmer-1.5-30B-GGUF",
        revision: "a0b873f58bfa56735dbf948ca50f84178e1c7754", directoryName: name,
        includedFiles: [target])
    static let draftArtifact = ModelPull.Artifact(name: name,
        repo: "meta-models/Muse-Glimmer-1.5-30B-GGUF",
        revision: "916bf4e6737f6e99751310a7d4c569f21da516aa", directoryName: name,
        includedFiles: [drafter])

    private static let files = [
        (target, 11_285_113_248, "f2e16f3fdda411b990fb04526c3515382f00a2fe6e30a0e3bfeeebdb2afc8f98"),
        (drafter, 1_883_980_192, "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2"),
    ]

    // Inode and change time invalidate a setup's verification when either
    // file is replaced or modified. A cold explicit launch hashes both files.
    static func checkpoint(in directory: URL) -> String? {
        var stamps: [String] = []
        for (name, size, hash) in files {
            let path = directory.appendingPathComponent(name).path
            var info = stat()
            guard stat(path, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG,
                  info.st_size == size, FileManager.default.isReadableFile(atPath: path) else { return nil }
            let changed = info.st_ctimespec
            stamps.append("\(hash):\(info.st_dev):\(info.st_ino):\(changed.tv_sec):\(changed.tv_nsec)")
        }
        return stamps.joined(separator: "/")
    }

    static func recognizes(_ directory: URL) -> Bool {
        guard let before = checkpoint(in: directory) else { return false }
        for (name, _, hash) in files {
            guard let file = try? FileHandle(forReadingFrom: directory.appendingPathComponent(name)) else { return false }
            defer { try? file.close() }
            guard (try? ModelArtifactCheck.checksum(file)) == hash else { return false }
        }
        return checkpoint(in: directory) == before
    }

    static let backendRequirement = "Glimmer needs llama-server on PATH (tested with llama.cpp build b13660)."

    /// Return a complete llama-server invocation only for a named or saved
    /// Glimmer launch. Explicit native model selectors still use Mei's parser.
    public static func launchArguments(_ arguments: [String]) throws -> [String]? {
        try launchArguments(arguments, modelCache: ModelPull.modelCache, configURL: SavedServerConfig.defaultURL,
                            physicalMemory: ProcessInfo.processInfo.physicalMemory,
                            backendAvailable: { ModelPull.which("llama-server") != nil })
    }

    static func launchArguments(_ arguments: [String], modelCache: URL, configURL: URL,
                                physicalMemory: UInt64, backendAvailable: () -> Bool) throws -> [String]? {
        guard !arguments.contains("--help"), !arguments.contains("-h") else { return nil }
        var options: [String: String] = [:]
        for index in stride(from: 0, to: arguments.count - (arguments.count % 2), by: 2) {
            options[arguments[index]] = arguments[index + 1]
        }
        let explicit = options["--model"]
        guard explicit == name || (explicit == nil && options["--model-dir"] == nil) else { return nil }
        let saved: SavedServerConfig?
        if let path = options["--config"] {
            saved = try SavedServerConfig.read(from: URL(fileURLWithPath: path), required: true)
        } else if explicit == nil {
            saved = try SavedServerConfig.read(from: configURL, required: false)
        } else {
            saved = try? SavedServerConfig.read(from: configURL, required: false)
        }
        guard explicit == name || saved?.defaultModel == name else { return nil }

        let supported = Set(["--model", "--config", "--port", "--host", "--served-model-id",
                             "--context-cap", "--max-tokens", "--reasoning-effort"])
        for index in stride(from: 0, to: arguments.count, by: 2) {
            guard supported.contains(arguments[index]), index + 1 < arguments.count else {
                throw ConfigError.invalidValue("Glimmer cannot use \(arguments[index]) in this launch. See mei --help.")
            }
        }
        guard physicalMemory >= memory else {
            throw ConfigError.invalidValue("This Glimmer profile requires 32 GiB of unified memory.")
        }
        guard backendAvailable() else { throw ConfigError.invalidValue(backendRequirement) }
        let selection = saved?.defaultModel == name ? saved?.setup : nil
        let host = options["--host"] ?? "127.0.0.1"
        let id = options["--served-model-id"] ?? name
        let effort = options["--reasoning-effort"] ?? "low"
        guard host == "127.0.0.1", !id.isEmpty, !id.hasPrefix("-"), !id.contains(","),
              ["low", "medium", "high", "xhigh"].contains(effort),
              let port = Int(options["--port"] ?? "8024"), (1...65535).contains(port),
              let window = Int(options["--context-cap"] ?? String(selection?.context ?? context)),
              (2...context).contains(window),
              let reply = Int(options["--max-tokens"] ?? String(min(selection?.reply ?? 4096, window / 2))),
              (1..<window).contains(reply) else {
            throw ConfigError.invalidValue("Glimmer requires a loopback port, one model ID, a context up to 16384, a reply smaller than context, and low, medium, high or xhigh effort.")
        }

        let directory = URL(fileURLWithPath: artifact.destination(in: modelCache)).resolvingSymlinksInPath()
        guard let current = checkpoint(in: directory) else {
            throw ConfigError.invalidValue("Glimmer or its DFlash2 drafter is missing or incomplete. Run mei pull \(name).")
        }
        if selection?.checkpoint != current && !recognizes(directory) {
            throw ConfigError.invalidValue("Glimmer checkpoint verification failed. Run mei pull \(name).")
        }
        return [
            "--model", directory.appendingPathComponent(target).path, "--alias", id,
            "--host", host, "--port", String(port), "--ctx-size", String(window),
            "--n-predict", String(reply), "--parallel", "1", "--gpu-layers", "auto",
            "--flash-attn", "on", "--reasoning-effort", effort, "--no-mmproj", "--no-cache-prompt",
            "--spec-type", "draft-dflash2", "--spec-draft-model", directory.appendingPathComponent(drafter).path,
            "--spec-draft-ngl", "all", "--spec-draft-n-max", "8",
        ]
    }
}
