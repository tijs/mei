import CryptoKit
import Foundation

/// `mei pull <profile>` — fetch the exact artifact a profile's settings were
/// measured on, then verify it.
///
/// The download itself is delegated to the `hf` CLI rather than reimplemented.
/// HuggingFace's transfer path involves LFS, content-addressed dedup and
/// resumable chunking; a hand-rolled URLSession downloader would be a worse
/// version of a tool the install guide already requires.
public enum ModelPull {
    static let inklingConfigHash = "fef4075bfc16b99df7c5464c175ecf9a019c194fae462d4de3c6d9796b712e76"
    static let inklingQ4Name = "inkling-2-mini-mei-q4"

    struct Artifact: Sendable {
        let name: String
        let repo: String
        let revision: String
        let directoryName: String
        var includedFiles: [String] = []

        static func named(_ name: String) -> Self? {
            if name == NativeGlimmer.name { return NativeGlimmer.artifact }
            if name == Majorana.name { return Majorana.artifact }
            if name == GemmaProfile.name { return GemmaProfile.artifact }
            if name == Qwen4JANGHTProfile.name { return Qwen4JANGHTProfile.artifact }
            if name == inklingQ4Name || name == "inkling-2-mini" {
                return Self(name: inklingQ4Name, repo: "Tostibrown/Inkling-2-Mini-Mei-Vocab-Q4",
                            revision: "ab7a0a95072f7822cd47ee0eba93f7d7c1f770a7",
                            directoryName: inklingQ4Name)
            }
            return ModelTuningRegistry.named(name).map(fromTuning)
        }

        static func fromTuning(_ tuning: ModelTuning) -> Self {
            Self(name: tuning.name, repo: tuning.repo, revision: tuning.revision,
                 directoryName: tuning.repo.split(separator: "/").last.map(String.init) ?? tuning.name)
        }

        // A tuning fingerprint identifies metadata, not a complete download.
        // Check the original pinned layout only on pull. Local repacks can have
        // different shard boundaries and remain valid for serving.
        func hasDownloadPayload(in directory: URL) -> Bool {
            let required: [String: Int]
            let shards: [String: Int]
            switch name {
            case NativeGlimmer.name:
                return NativeGlimmer.hasPayload(directory)
            case ModelPull.inklingQ4Name:
                required = ["tokenizer.json": 26_178_678, "tokenizer_config.json": 2_923,
                            "chat_template.jinja": 6_868, "generation_config.json": 98,
                            "model.safetensors.index.json": 122_918]
                shards = ["model-00001-of-00004.safetensors": 4_699_772_376,
                          "model-00002-of-00004.safetensors": 5_266_582_000,
                          "model-00003-of-00004.safetensors": 5_173_559_856,
                          "model-00004-of-00004.safetensors": 3_054_547_720]
            case "groot-19b-a3b-text":
                required = ["tokenizer.json": 12_807_982, "chat_template.jinja": 7_536,
                            "merges.txt": 3_353_259, "vocab.json": 6_722_759]
                // The text-only export retains the original six-part filenames.
                shards = ["model-00001-of-00006.safetensors": 2_815_714_688,
                          "model-00002-of-00006.safetensors": 2_480_459_864,
                          "model-00003-of-00006.safetensors": 2_381_551_032,
                          "model-00004-of-00006.safetensors": 2_491_732_192,
                          "model-00005-of-00006.safetensors": 2_124_610_872]
            case GemmaProfile.name:
                return ModelArtifactCheck.hasFiles(["tokenizer.json": 32_169_626], directory: directory)
            case Qwen4JANGHTProfile.name:
                return ModelArtifactCheck.hasFiles(["tokenizer.json": 13_305_274], directory: directory)
            default:
                // Majorana verifies the entire file in SetupProfile.recognizes.
                return name == Majorana.name && !Majorana.hasSeparateModelFiles(directory)
                    && ModelArtifactCheck.hasFiles([Majorana.file: Majorana.length], directory: directory)
            }
            return ModelArtifactCheck.hasShards(shards, directory: directory)
                && ModelArtifactCheck.hasFiles(required, directory: directory)
        }

        func destination(in root: URL) -> String {
            root.appendingPathComponent(directoryName, isDirectory: true).path
        }
    }

    static var modelCache: URL {
        URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent(".cache/mei/models", isDirectory: true)
    }

    public static var names: [String] {
        SetupProfile.all.map(\.name)
    }

    public struct Plan: Sendable {
        let artifact: Artifact
        public let destination: String

        init(artifact: Artifact, destination: String) {
            self.artifact = artifact
            self.destination = destination
        }

        init(tuning: ModelTuning, destination: String) {
            self.init(artifact: .fromTuning(tuning), destination: destination)
        }

        var arguments: [String] {
            let args = ["download", artifact.repo] + artifact.includedFiles + ["--revision", artifact.revision]
            return args + ["--local-dir", destination]
        }
    }

    public static func defaultDestination(for tuning: ModelTuning) -> String {
        Artifact.fromTuning(tuning).destination(in: modelCache)
    }

    /// Display the same arguments passed to the Hugging Face CLI.
    public static func downloadCommand(_ plan: Plan) -> String {
        let args = plan.arguments.map { arg in
            if arg.range(of: #"^[A-Za-z0-9_./-]+$"#, options: .regularExpression) != nil {
                return arg
            }
            return "'" + arg.replacingOccurrences(of: "'", with: "'\\''") + "'"
        }
        return (["hf"] + args).joined(separator: " ")
    }

    static func conflictsWithMajorana(profile: String, directory: URL) -> Bool {
        if profile == Majorana.name { return Majorana.hasSeparateModelFiles(directory) }
        return Majorana.hasLegacyWeights(directory) || MajoranaBundle.hasMarker(directory)
    }

    public static func run(profileName: String, destination: String?,
                           dryRun: Bool = false) -> Int32 {
        if profileName == NativeGlimmer.retiredName {
            FileHandle.standardError.write(Data("mei: \(NativeGlimmer.migration)\n".utf8))
            return 2
        }
        guard let artifact = Artifact.named(profileName) else {
            FileHandle.standardError.write(Data((
                "mei: '\(profileName)' is not a supported model. Known models: "
                + names.joined(separator: ", ") + "\n").utf8))
            return 2
        }
        let plan = Plan(artifact: artifact,
                        destination: destination ?? artifact.destination(in: modelCache))
        var downloads = [plan]
        if artifact.name == NativeGlimmer.name {
            let target = URL(fileURLWithPath: plan.destination)
            downloads.append(Plan(artifact: NativeGlimmer.draftArtifact,
                                  destination: NativeGlimmer.draftDirectory(beside: target).path))
        }
        print("mei: \(artifact.name)")
        print("mei: repo \(artifact.repo) @ \(artifact.revision)")
        print("mei: destination \(plan.destination)")
        for download in downloads { print("mei: $ \(downloadCommand(download))") }

        if dryRun {
            // Inspecting the plan must not cost a 19 GB download. Found by
            // running `mei pull` to check its output and watching it start one.
            print("mei: dry run — nothing downloaded")
            if artifact.name == Majorana.name { return 0 }
            switch ModelArtifactCheck.alignment(ofModelDirectory: plan.destination) {
            case .aligned: print("mei: destination already holds aligned weights")
            case .unaligned(let bad, let total):
                print("mei: destination holds \(bad)/\(total) unaligned shards")
            case .unknown: print("mei: destination is empty or unreadable")
            }
            return 0
        }
        if (artifact.name == NativeGlimmer.name && !downloads.allSatisfy(NativeGlimmer.canResume))
            || conflictsWithMajorana(profile: artifact.name, directory: URL(fileURLWithPath: plan.destination)) {
            FileHandle.standardError.write(Data(
                "mei: destination contains incompatible model files. Use --dest with a clean directory.\n".utf8))
            return 4
        }
        guard let hf = which("hf") else {
            FileHandle.standardError.write(Data((
                "mei: the `hf` CLI is not on PATH. Install it with "
                + "`uv tool install --upgrade huggingface_hub`, or run the "
                + "command above yourself.\n").utf8))
            return 3
        }

        for download in downloads {
            let status = spawn(hf, download.arguments)
            guard status == 0 else {
                FileHandle.standardError.write(Data(
                    "mei: download failed (hf exited \(status))\n".utf8))
                return status
            }
        }
        return verify(plan)
    }

    /// Downloading the right repo is not the same as having the right bytes.
    private static func verify(_ plan: Plan) -> Int32 {
        let directory = URL(fileURLWithPath: plan.destination)
        guard SetupProfile.named(plan.artifact.name)?.recognizes(directory) == true,
              plan.artifact.hasDownloadPayload(in: directory) else {
            FileHandle.standardError.write(Data(
                "mei: the download is incomplete or contains files from a different checkpoint; check \(directory.path) or retry with --dest in a clean directory\n".utf8))
            return 4
        }
        if plan.artifact.name == NativeGlimmer.name {
            guard NativeGlimmer.verifyDrafter(NativeGlimmer.draftDirectory(beside: directory)) else {
                FileHandle.standardError.write(Data("mei: Glimmer drafter failed verification. Retry mei pull.\n".utf8))
                return 4
            }
            print("mei: verified Glimmer MLX mixed weights and DFlash2 SHA-256")
            return 0
        }
        if plan.artifact.name == Majorana.name {
            print("mei: verified Majorana GGUF SHA-256")
            return 0
        }
        switch ModelArtifactCheck.alignment(ofModelDirectory: plan.destination) {
        case .aligned:
            print("mei: verified — tensors are naturally aligned")
            return 0
        case .unaligned(let bad, let total):
            print("mei: downloaded with \(bad)/\(total) unaligned shards")
            return 0
        case .unknown(let why):
            FileHandle.standardError.write(Data(
                "mei: could not verify alignment (\(why))\n".utf8))
            return 0   // do not fail a download over an unreadable check
        }
    }

    static func which(_ tool: String) -> String? {
        let path = ProcessInfo.processInfo.environment["PATH"] ?? ""
        for dir in path.split(separator: ":") {
            let candidate = (String(dir) as NSString).appendingPathComponent(tool)
            if FileManager.default.isExecutableFile(atPath: candidate) { return candidate }
        }
        return nil
    }

    private static func spawn(_ launchPath: String, _ args: [String]) -> Int32 {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: launchPath)
        p.arguments = args
        do { try p.run() } catch { return 127 }
        p.waitUntilExit()
        return p.terminationStatus
    }
}

enum GemmaProfile {
    static let templateHash = "2f1b4d75d067bae3fe44e676721c7f077d243bc007156cb9c2f8b5836613d082"
    static let name = "gemma-4-e4b-4bit"
    static let defaultContext = 8192
    static let artifact = ModelPull.Artifact(name: name, repo: "mlx-community/gemma-4-e4b-it-4bit",
                revision: "475b9088d29754a3379866cf5aeb6b41acd313c2",
                directoryName: name)
    static let configHash = "780ccb3a514a5f1ced161d383f948fc22eca9b84b752ca19494f625bd9bad7a6"
    private static let shards = ["model.safetensors": 5_146_800_534]
    private static let metadataHashes =
            ["generation_config.json": "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de",
             "model.safetensors.index.json": "f8accac59ee7efe87e0c298c854610b262c3cadd477407503147c71209ff0093",
             "chat_template.jinja": templateHash,
             "tokenizer_config.json": "080d9e1aff284e2f6043889cd05367966f7c7b80e025fbc0b06745e218158656"]

    static func recognized(directory: URL) -> Bool {
        ModelArtifactCheck.digest(directory.appendingPathComponent("config.json")) == configHash
    }

    static func isComplete(directory: URL) -> Bool {
        recognized(directory: directory) && ModelArtifactCheck.hasShards(shards, directory: directory)
            && FileManager.default.isReadableFile(atPath: directory.appendingPathComponent("tokenizer.json").path)
            && metadataHashes.allSatisfy { filename, hash in
                ModelArtifactCheck.digest(directory.appendingPathComponent(filename)) == hash
            }
    }
}

enum Qwen4JANGHTProfile {
    static let templateHash = "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0"

    // Match the exact template even for --model-dir and library callers.
    static func usesPinnedTemplate(directory: String) -> Bool {
        let template = URL(fileURLWithPath: directory).appendingPathComponent("chat_template.jinja")
        return ModelArtifactCheck.digest(template) == templateHash
    }

    static let name = "qwen4-35b-a3b-text"
    static let context = 32_768
    private static let processors = ["preprocessor_config.json", "processor_config.json",
                                     "video_preprocessor_config.json"]
    private static let sizes = [
        4_256_602_496, 4_259_482_248, 4_294_578_872, 846_005_608,
        4_220_112_216, 4_290_113_816, 4_290_113_896,
    ]
    private static let shards = Dictionary(uniqueKeysWithValues: sizes.enumerated().map { index, size in
        (String(format: "model-%05d-of-00007.safetensors", index + 1), size)
    })
    static let artifact = ModelPull.Artifact(name: name, repo: "OsaurusAI/Qwen4-35B-A3B-JANGHT3.0",
        revision: "1a8f8703c3521f279381a54e679d8980d7b04d27", directoryName: name,
        includedFiles: shards.keys.sorted() + [
            "LICENSE", "README.md", "chat_template.jinja", "config.json", "configuration.json",
            "generation_config.json", "jang_config.json", "merges.txt", "model.safetensors.index.json",
            "osaurus.json", "tiktoken.model", "tokenizer.json", "tokenizer_config.json",
            "vmlx_mtp_proposal_head.json", "vocab.json",
        ])

    static func isComplete(directory: URL) -> Bool {
        let files = FileManager.default
        guard (processors + ["audio_preprocessor/preprocessor_config.json"]).allSatisfy({
            !files.fileExists(atPath: directory.appendingPathComponent($0).path)
        }), ModelArtifactCheck.hasShards(shards, directory: directory),
           files.isReadableFile(atPath: directory.appendingPathComponent("tokenizer.json").path)
        else { return false }
        let hashes = [
            "config.json": "675c0e9be6f2941b809c9380c0d76358013ded0b5110f13d14e99b879fae2eee",
            "model.safetensors.index.json": "c871a1fac4cc9c1b37ef7cb90baaeff460edd56d08b67f44254fa58f9be2708c",
            "chat_template.jinja": templateHash,
            "tokenizer_config.json": "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9",
            "generation_config.json": "de6fc43e85148089ac8039609c1f5a00f5fc9e9b3e03830551efde55370e640f",
            "jang_config.json": "92f7a9b371d018540c46fb161b22a9f602a30f9f745bd93aea9274ddd5b1a4be",
        ]
        return hashes.allSatisfy { filename, hash in
            ModelArtifactCheck.digest(directory.appendingPathComponent(filename)) == hash
        }
    }

    /// These three pinned shards contain the SSD PLE table. Reading them before
    /// listening warms reclaimable filesystem pages without keeping a second copy.
    static func warmPLE(directory: URL) throws -> Bool {
        let chunk = 32 << 20
        let buffer = UnsafeMutableRawPointer.allocate(byteCount: chunk, alignment: 16_384)
        defer { buffer.deallocate() }
        for index in 5...7 {
            let filename = String(format: "model-%05d-of-00007.safetensors", index)
            let shard = try FileHandle(forReadingFrom: directory.appendingPathComponent(filename))
            defer { try? shard.close() }
            var remaining = sizes[index - 1]
            while remaining > 0 {
                try Task.checkCancellation()
                guard ContextHeadroom.sample(allocatorLimit: 0, observingOnly: true).pressure == 1 else {
                    return false
                }
                let count = read(shard.fileDescriptor, buffer, min(chunk, remaining))
                if count < 0 && errno == EINTR { continue }
                if count < 0 { throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno)) }
                guard count > 0 else { throw CocoaError(.fileReadCorruptFile) }
                remaining -= count
            }
        }
        return true
    }
}

extension ModelArtifactCheck {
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

    static func digest(_ url: URL) -> String? {
        guard let file = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? file.close() }
        let maximumMetadata = 256 << 10
        guard let data = try? file.read(upToCount: maximumMetadata + 1), data.count <= maximumMetadata else {
            return nil
        }
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    static func hasFiles(_ files: [String: Int], directory: URL) -> Bool {
        files.allSatisfy { name, size in
            let url = directory.appendingPathComponent(name).resolvingSymlinksInPath()
            guard let values = try? url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]) else { return false }
            return values.isRegularFile == true && values.fileSize == size
        }
    }

    static func hasShards(_ shards: [String: Int], directory: URL) -> Bool {
        guard let entries = try? FileManager.default.contentsOfDirectory(at: directory.resolvingSymlinksInPath(),
                                                                         includingPropertiesForKeys: [.fileSizeKey])
        else { return false }
        let local = entries.filter { $0.pathExtension == "safetensors" }
        return Set(local.map(\.lastPathComponent)) == Set(shards.keys)
            && hasFiles(shards, directory: directory)
    }
}
