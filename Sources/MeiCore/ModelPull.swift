import CryptoKit
import Foundation

/// `mei pull <profile>` — fetch the exact artifact a profile's settings were
/// measured on, then verify it.
///
/// This exists because the gap between "downloaded a model" and "serving it
/// well" is invisible. Ornith's profile pins an aligned repack; pull the
/// official checkpoint instead and you get a server 4.7 GB fatter and 3.2x
/// slower on an 80k prefill, with no symptom to search for. Naming the model
/// should get you the right bytes, not just the right flags.
///
/// The download itself is delegated to the `hf` CLI rather than reimplemented.
/// HuggingFace's transfer path involves LFS, content-addressed dedup and
/// resumable chunking; a hand-rolled URLSession downloader would be a worse
/// version of a tool the install guide already requires.
public enum ModelPull {
    struct Artifact: Sendable {
        let name: String
        let repo: String
        let revision: String
        let directoryName: String
        let requiresAlignedWeights: Bool
        var excludedFile: String? = nil
        var includedFiles: [String] = []

        static func named(_ name: String) -> Self? {
            if let profile = CompactModel(rawValue: name) { return profile.artifact }
            if name == "inkling-2-mini-mei-q4" {
                return Self(name: name, repo: "Tostibrown/Inkling-2-Mini-Mei-Vocab-Q4",
                            revision: "ab7a0a95072f7822cd47ee0eba93f7d7c1f770a7",
                            directoryName: name, requiresAlignedWeights: false)
            }
            if name == "inkling-2-mini" {
                return Self(name: name, repo: "nativ-community/Inkling-2-Mini-nvfp4",
                            revision: "26f71eef259a1dd7fc476778d67020351e0dfb8c",
                            directoryName: name, requiresAlignedWeights: false,
                            excludedFile: "mtp.safetensors")
            }
            return ModelTuningRegistry.named(name).map(fromTuning)
        }

        static func fromTuning(_ tuning: ModelTuning) -> Self {
            Self(name: tuning.name, repo: tuning.repo, revision: tuning.revision,
                 directoryName: tuning.repo.split(separator: "/").last.map(String.init) ?? tuning.name,
                 requiresAlignedWeights: tuning.requiresAlignedWeights)
        }

        func destination(in root: URL) -> String {
            root.appendingPathComponent(directoryName, isDirectory: true).path
        }
    }

    static var modelCache: URL {
        URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent(".cache/mei/models", isDirectory: true)
    }

    public static var names: [String] {
        ModelTuningRegistry.names + ["inkling-2-mini", "inkling-2-mini-mei-q4"]
            + CompactModel.allCases.map(\.rawValue)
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
            var args = ["download", artifact.repo] + artifact.includedFiles + ["--revision", artifact.revision]
            if let excludedFile = artifact.excludedFile {
                args += ["--exclude", excludedFile]
            }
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

    public static func run(profileName: String, destination: String?,
                           dryRun: Bool = false) -> Int32 {
        guard let artifact = Artifact.named(profileName) else {
            FileHandle.standardError.write(Data((
                "mei: '\(profileName)' is not a supported model. Known models: "
                + names.joined(separator: ", ") + "\n").utf8))
            return 2
        }
        let plan = Plan(artifact: artifact,
                        destination: destination ?? artifact.destination(in: modelCache))
        print("mei: \(artifact.name)")
        print("mei: repo \(artifact.repo) @ \(artifact.revision)")
        print("mei: destination \(plan.destination)")
        print("mei: $ \(downloadCommand(plan))")

        if dryRun {
            // Inspecting the plan must not cost a 19 GB download. Found by
            // running `mei pull` to check its output and watching it start one.
            print("mei: dry run — nothing downloaded")
            switch ModelArtifactCheck.alignment(ofModelDirectory: plan.destination) {
            case .aligned: print("mei: destination already holds aligned weights")
            case .unaligned(let bad, let total):
                print("mei: destination holds \(bad)/\(total) unaligned shards")
            case .unknown: print("mei: destination is empty or unreadable")
            }
            return 0
        }
        guard let hf = which("hf") else {
            FileHandle.standardError.write(Data((
                "mei: the `hf` CLI is not on PATH. Install it with "
                + "`uv tool install --upgrade huggingface_hub`, or run the "
                + "command above yourself.\n").utf8))
            return 3
        }

        let status = spawn(hf, plan.arguments)
        guard status == 0 else {
            FileHandle.standardError.write(Data(
                "mei: download failed (hf exited \(status))\n".utf8))
            return status
        }
        return verify(plan)
    }

    /// Downloading the right repo is not the same as having the right bytes.
    private static func verify(_ plan: Plan) -> Int32 {
        if let compact = CompactModel(rawValue: plan.artifact.name) {
            let directory = URL(fileURLWithPath: plan.destination)
            guard CompactModel.recognized(directory: directory) == compact,
                  compact.isComplete(directory: directory) else {
                FileHandle.standardError.write(Data(
                    "mei: the download is incomplete or contains files from a different checkpoint; check \(directory.path) or retry with --dest in a clean directory\n".utf8))
                return 4
            }
        }
        switch ModelArtifactCheck.alignment(ofModelDirectory: plan.destination) {
        case .aligned:
            print("mei: verified — tensors are naturally aligned")
            return 0
        case .unaligned(let bad, let total):
            if !plan.artifact.requiresAlignedWeights {
                print("mei: downloaded — alignment is optional for this profile (\(bad)/\(total) unaligned shards)")
                return 0
            }
            FileHandle.standardError.write(Data((
                "mei: WARNING \(bad) of \(total) shards are not naturally "
                + "aligned. This profile's settings were measured on an aligned "
                + "artifact; serving this one costs memory and long-context "
                + "prefill speed.\n").utf8))
            return 4
        case .unknown(let why):
            FileHandle.standardError.write(Data(
                "mei: could not verify alignment (\(why))\n".utf8))
            return 0   // do not fail a download over an unreadable check
        }
    }

    private static func which(_ tool: String) -> String? {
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

enum CompactModel: String, CaseIterable {
    case inkling = "inkling-2-mini-2bit"
    case gemma = "gemma-4-e4b-4bit"

    var defaultContext: Int { self == .gemma ? 8192 : 4096 }

    var artifact: ModelPull.Artifact {
        switch self {
        case .inkling:
            ModelPull.Artifact(name: rawValue, repo: "VisualInference/Inkling-2-Mini-MLX-2bit",
                revision: "7c24e179b60b7fbf2834ec09b6ffbe64765b754d",
                directoryName: rawValue, requiresAlignedWeights: false,
                includedFiles: ["LICENSE", "chat_template.jinja", "config.json", "generation_config.json",
                                "model.safetensors.index.json", "model-00001-of-00002.safetensors",
                                "model-00002-of-00002.safetensors", "special_tokens_map.json",
                                "tokenizer.json", "tokenizer_config.json"])
        case .gemma:
            ModelPull.Artifact(name: rawValue, repo: "mlx-community/gemma-4-e4b-it-4bit",
                revision: "475b9088d29754a3379866cf5aeb6b41acd313c2",
                directoryName: rawValue, requiresAlignedWeights: false)
        }
    }

    var configHash: String {
        switch self {
        case .inkling: "4c35288a83e917d377c4d7649da6e2063448c03b52a5129198d5e949d9829585"
        case .gemma: "780ccb3a514a5f1ced161d383f948fc22eca9b84b752ca19494f625bd9bad7a6"
        }
    }

    private var shards: [String: Int] {
        switch self {
        case .inkling: ["model-00001-of-00002.safetensors": 5_289_421_132,
                        "model-00002-of-00002.safetensors": 4_442_186_755]
        case .gemma: ["model.safetensors": 5_146_800_534]
        }
    }

    private var metadataHashes: [String: String] {
        switch self {
        case .inkling:
            ["generation_config.json": "a08737c07a65a8fdf69f7cf086576210e5aad4b241437090b26d7b0c4f7905f7",
             "model.safetensors.index.json": "efc10b3d74e1813936781e94525213ecb8abefe9cf4be1b84722e8770acb198e",
             "chat_template.jinja": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
             "tokenizer_config.json": "bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636"]
        case .gemma:
            ["generation_config.json": "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de",
             "model.safetensors.index.json": "f8accac59ee7efe87e0c298c854610b262c3cadd477407503147c71209ff0093",
             "chat_template.jinja": "2f1b4d75d067bae3fe44e676721c7f077d243bc007156cb9c2f8b5836613d082",
             "tokenizer_config.json": "080d9e1aff284e2f6043889cd05367966f7c7b80e025fbc0b06745e218158656"]
        }
    }

    static func recognized(directory: URL) -> Self? {
        guard let digest = digest(directory.appendingPathComponent("config.json")) else { return nil }
        return allCases.first { $0.configHash == digest }
    }

    private static func digest(_ url: URL) -> String? {
        guard let file = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? file.close() }
        let maximumMetadata = 256 << 10
        guard let data = try? file.read(upToCount: maximumMetadata + 1), data.count <= maximumMetadata else {
            return nil
        }
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    func isComplete(directory: URL) -> Bool {
        guard let entries = try? FileManager.default.contentsOfDirectory(at: directory.resolvingSymlinksInPath(),
                                                                         includingPropertiesForKeys: [.fileSizeKey])
        else { return false }
        let local = entries.filter { $0.pathExtension == "safetensors" }
        return local.count == shards.count && local.allSatisfy {
            guard let size = shards[$0.lastPathComponent] else { return false }
            return (try? $0.resolvingSymlinksInPath().resourceValues(forKeys: [.fileSizeKey]).fileSize) == size
        } && FileManager.default.isReadableFile(atPath: directory.appendingPathComponent("tokenizer.json").path)
            && metadataHashes.allSatisfy { filename, hash in
                Self.digest(directory.appendingPathComponent(filename)) == hash
            }
    }
}
