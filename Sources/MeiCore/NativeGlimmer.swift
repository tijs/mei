import Foundation
import MLXLLM
import MLXLMCommon

enum NativeGlimmer {
    static let parserName = "muse_glimmer_mei"
    static let name = "muse-glimmer-1.5-mlx"
    static let retiredName = "muse-glimmer-1.5-iq3"
    static let migration = "Glimmer now runs natively. Run mei pull \(name), then mei setup --model \(name). Your previous files are unchanged."
    static let context = 16_384
    static let efforts = ["low", "medium", "high", "xhigh"]
    static let artifact = ModelPull.Artifact(name: name,
        repo: "precisit/Muse-Glimmer-1.5-30B-MLX-Mixed-3.61bpw",
        revision: "5dd25b5192d01fd8bd907af1125ddefa812bd7f2", directoryName: name,
        includedFiles: files.keys.sorted())

    // The pinned download includes the original vision tower. Keep the files
    // intact so text and multimodal loads can share the same installation.
    static let files: [String: (bytes: Int, sha256: String)] = [
        "GETTING_STARTED.md": (7707,
            "72dd5157704a9face1ceb07de48c77264b283911b7d73aed3705e9391d5cf278"),
        "LICENSE": (11358,
            "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
        "USAGE_POLICY.md": (5238,
            "d04f6dc1bba1bdef906c089b0e1b773dbdcc2189165f8ee776ba8f54081056af"),
        "chat_template.jinja": (17034,
            "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"),
        "config.json": (180263,
            "5755999b4db4e9ba6fad11b7f285fad008037b8f2e75d8323e50510a6188976c"),
        "generation_config.json": (178,
            "2d4f50d0d337945659503d0f6398e624cb38b7d43f9efb61272dac9851c6cff9"),
        "model-00001-of-00003.safetensors": (4798869584,
            "2286a51491f9c56e7c972ada09ccb722fdfcf752e91abf1c8a446f97d86996d9"),
        "model-00002-of-00003.safetensors": (4788417320,
            "1f8a72d8dd4449b2ccdf3b60a6ba4ebb7e26be41231ced225f2cb8bee2b9ebb9"),
        "model-00003-of-00003.safetensors": (3833322112,
            "1935d6e83984a16697fe9d1a4d2d4496e4a9a05132ddce9fecb16feb5051e418"),
        "model.safetensors.index.json": (257774,
            "a64d8d96657b3f65f54471cf2a6be7b0321dabe8b01facfc9b4ef3d2d8d9466e"),
        "processor_config.json": (1119,
            "784f0c92dc2a04ba1656d5b7f76be180d3d53a28eb20be83d1b11f8bee6849f8"),
        "tokenizer.json": (28129897,
            "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"),
        "tokenizer_config.json": (79967,
            "69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f"),
    ]

    static func configure(_ config: inout ServerConfig, explicitContext: Bool, explicitStep: Bool) throws {
        let directory = URL(fileURLWithPath: config.modelDirectory)
        guard matchesConfig(directory), hasPayload(directory) else {
            throw ConfigError.invalidValue("Incomplete native Glimmer checkpoint. Run mei pull \(name)")
        }
        config.isNativeGlimmer = true
        if !explicitStep { config.prefillStepSize = 512 }
        if !config.cacheLimitExplicit { config.cacheLimitBytes = 256 << 20 }
        if !explicitContext { config.contextCap = context }
        config.automaticContext = false
        if config.reasoningEffort == nil { config.reasoningEffort = "low" }
        if config.cacheMode == .auto {
            let hasDraft = FileManager.default.fileExists(
                atPath: draftDirectory(beside: directory).appendingPathComponent("model.safetensors").path)
            config.cacheMode = hasDraft && !config.glimmerVision && config.cacheReuseRequested != false
                ? .memory : .off
        }
    }

    static func validate(_ config: inout ServerConfig) throws {
        if !config.maxTokensExplicit { config.maxTokensDefault = min(4096, config.contextCap / 2) }
        guard (2...NativeGlimmer.context).contains(config.contextCap),
              (1..<config.contextCap).contains(config.maxTokensDefault),
              NativeGlimmer.efforts.contains(config.reasoningEffort ?? ""),
              config.cacheMode == .off || (config.cacheMode == .memory && !config.glimmerVision),
              config.maxActiveGenerations == 1, config.kvBits == nil,
              (1...2048).contains(config.prefillStepSize) else {
            throw ConfigError.invalidValue("Native Glimmer needs one slot, cache off or text-only memory reuse, unquantized KV, prefill steps of 1–2048, at most 16384 context tokens, a smaller positive reply and low, medium, high or xhigh effort.")
        }
    }

    static func matchesConfig(_ directory: URL) -> Bool {
        ModelArtifactCheck.digest(directory.appendingPathComponent("config.json")) == files["config.json"]?.sha256
    }

    // The MLX loaders recurse, so validating the top-level list alone
    // would allow an extra shard to replace verified tensors.
    static func hasOnlyRootShards(_ directory: URL) -> Bool {
        let root = directory.resolvingSymlinksInPath()
        guard let entries = FileManager.default.enumerator(atPath: root.path)
        else { return false }
        for case let path as String in entries where path.hasSuffix(".safetensors") {
            if path.contains("/") { return false }
        }
        return true
    }

    static func hasPayload(_ directory: URL) -> Bool {
        let sizes = files.mapValues { $0.bytes }
        return hasOnlyRootShards(directory) && ModelArtifactCheck.hasShards(sizes.filter { $0.key.hasSuffix(".safetensors") }, directory: directory)
            && ModelArtifactCheck.hasFiles(sizes, directory: directory)
    }

    static func verify(_ directory: URL) -> Bool {
        guard matchesConfig(directory), hasPayload(directory) else { return false }
        return files.allSatisfy { name, expected in
            guard let file = try? FileHandle(forReadingFrom: directory.appendingPathComponent(name)) else { return false }
            defer { try? file.close() }
            return (try? ModelArtifactCheck.checksum(file)) == expected.sha256
        }
    }

    @TaskLocal static var textOnly = false

    static func excludes(_ key: String) -> Bool {
        textOnly && (key.hasPrefix("vision_tower.") || key.hasPrefix("vision_adapter.")
            || key.hasPrefix("vision_projection."))
    }
}

extension MuseGlimmerTextModel: @retroactive SafetensorsLoadKeyExcluding {
    public func excludeFromGenericSafetensorsLoad(key: String) -> Bool {
        NativeGlimmer.excludes(key)
    }
}

extension NativeGlimmer {
    static let draftArtifact = ModelPull.Artifact(name: name,
        repo: "kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit",
        revision: "5cff2e6493d8983b9d8510efc8163f3bd4696238", directoryName: name + "-draft",
        includedFiles: ["config.json", "model.safetensors", "LICENSE", "USAGE_POLICY.md"])

    static func draftDirectory(beside target: URL) -> URL {
        target.deletingLastPathComponent().appendingPathComponent(target.lastPathComponent + "-draft")
    }

    static func loadDraft(beside target: URL) -> DFlash2DraftModel? {
        let directory = draftDirectory(beside: target)
        guard verifyDrafter(directory) else {
            print("mei: Glimmer draft missing or incomplete, using ordinary decoding")
            return nil
        }
        do {
            let model = try DFlash2Loader.load(from: directory)
            print("mei: Glimmer DFlash2 loaded")
            return model
        } catch {
            print("mei: Glimmer draft unavailable (\(error)), using ordinary decoding")
            return nil
        }
    }

    static func canResume(_ plan: ModelPull.Plan) -> Bool {
        let directory = URL(fileURLWithPath: plan.destination)
        guard FileManager.default.fileExists(atPath: directory.path) else { return true }
        guard let paths = try? FileManager.default.contentsOfDirectory(atPath: directory.path),
              !paths.contains("IQ3_XXS"), !paths.contains(where: { $0.hasSuffix(".gguf") }),
              paths.filter({ $0.hasSuffix(".safetensors") }).allSatisfy(plan.artifact.includedFiles.contains)
        else { return false }
        guard paths.contains("config.json") else { return true }
        let expected = plan.artifact.repo == draftArtifact.repo ? draftConfigHash : files["config.json"]?.sha256
        return ModelArtifactCheck.digest(directory.appendingPathComponent("config.json")) == expected
    }

    private static let draftConfigHash = "59591917d6a73c24404342c1813a7a1920f15c244a60c0aa6d4eb710a89c9256"

    static func verifyDrafter(_ directory: URL) -> Bool {
        guard ModelArtifactCheck.digest(directory.appendingPathComponent("config.json"))
                == draftConfigHash,
              ["LICENSE", "USAGE_POLICY.md"].allSatisfy({
                  ModelArtifactCheck.digest(directory.appendingPathComponent($0)) == files[$0]?.sha256
              }),
              hasOnlyRootShards(directory),
              ModelArtifactCheck.hasShards(["model.safetensors": 1_711_014_953], directory: directory),
              let file = try? FileHandle(forReadingFrom: directory.appendingPathComponent("model.safetensors"))
        else { return false }
        defer { try? file.close() }
        return (try? ModelArtifactCheck.checksum(file))
            == "5cc2579db6d4b047b6e58df2cc68715a5915dcf0e57646cc1121639c89997297"
    }
}

/// Glimmer's ByteLevel tokenizer omits the cleanup flag. The Swift loader
/// otherwise applies English punctuation rules to code and tool arguments,
/// including removing the space in a quoted single-space separator.
struct GlimmerTokenizerLoader: TokenizerLoader {
    let base: any TokenizerLoader

    func load(from directory: URL) async throws -> any Tokenizer {
        let fm = FileManager.default
        let config = directory.appendingPathComponent("tokenizer_config.json")
        guard var settings = try JSONSerialization.jsonObject(with: Data(contentsOf: config)) as? [String: Any] else {
            throw ConfigError.invalidValue("Invalid Glimmer tokenizer configuration")
        }
        settings["clean_up_tokenization_spaces"] = false
        // Keep the verified on-disk bundle immutable. The loader reads all
        // tokenizer files eagerly and the temporary view is private to this load.
        let view = fm.temporaryDirectory.appendingPathComponent("mei-glimmer-" + UUID().uuidString)
        try fm.createDirectory(at: view, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        defer { try? fm.removeItem(at: view) }
        for name in ["config.json", "tokenizer.json", "chat_template.jinja"] {
            try fm.createSymbolicLink(at: view.appendingPathComponent(name),
                                      withDestinationURL: directory.appendingPathComponent(name))
        }
        try JSONSerialization.data(withJSONObject: settings).write(to: view.appendingPathComponent("tokenizer_config.json"))
        return try await base.load(from: view)
    }
}
