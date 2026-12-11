import Foundation
import MLX

enum SetupUsage: String, CaseIterable, Codable {
    case chat, coding, documents

    var title: String {
        switch self {
        case .chat: "Everyday chat"
        case .coding: "Coding and tools"
        case .documents: "Long documents"
        }
    }

    var description: String {
        switch self {
        case .chat: "For questions, emails, and short drafts. A smaller window uses less memory and leaves room for a typical reply."
        case .coding: "For code, logs, or a coding assistant. Keep more recent tool results and leave room for longer replies."
        case .documents: "For summarizing or asking about long text. Give the document more room and keep the reply shorter."
        }
    }

    var requested: SetupLimits {
        switch self {
        case .chat: SetupLimits(context: 4096, reply: 1024)
        case .coding: SetupLimits(context: 8192, reply: 2048)
        case .documents: SetupLimits(context: 16_384, reply: 1024)
        }
    }

    func requested(for profile: SetupProfile) -> SetupLimits {
        guard profile.name == Qwen4JANGHTProfile.name else { return requested }
        switch self {
        case .chat: return SetupLimits(context: 8192, reply: 2048)
        case .coding: return SetupLimits(context: 16_384, reply: 4096)
        case .documents: return SetupLimits(context: 32_768, reply: 2048)
        }
    }
}

struct SetupLimits: Equatable {
    let context: Int
    let reply: Int
    var input: Int { context - reply }

    func bounded(by ceiling: Int) -> Self {
        let context = min(context, ceiling)
        return Self(context: context, reply: min(reply, context / 2))
    }
}

struct SetupHardware {
    let chip: String
    let installed: UInt64
    let workingSet: Int?
    let headroom: Int?
    let pressure: Int32

    static func scan() -> Self {
        let headroom = ContextHeadroom.sample(allocatorLimit: 0, observingOnly: true)
        return Self(chip: InklingSupport.cpuBrand, installed: ProcessInfo.processInfo.physicalMemory,
                    workingSet: GPU.maxRecommendedWorkingSetBytes(), headroom: headroom.bytes,
                    pressure: headroom.pressure)
    }

    static func gib(_ bytes: Int) -> String {
        String(format: "%.1f GiB", Double(bytes) / Double(1 << 30))
    }
}

struct SetupProfile {
    let name: String
    let description: String
    let memoryTier: UInt64
    let context: Int
    let measuredFootprint: Int
    // A lower rung enters the recommendations only after its own qualification.
    var shorter: Window? = nil
    var testedResponse: String? = nil

    struct Window {
        let context: Int
        let footprint: Int
    }

    var fullWindow: Window { .init(context: context, footprint: measuredFootprint) }

    // Conservative bounds from the measured M1 Max workloads in the release
    // notes and Inkling guide. The setup windows below are resident.
    static let all: [Self] = [
        Self(name: "groot-19b-a3b-text",
             description: "Text only. Start here for everyday questions and local assistants. Groot left more memory free than the larger models in the M1 Max tests.",
             memoryTier: 32 << 30, context: 16_384, measuredFootprint: 17 << 30),
        Self(name: "gemma-4-e4b-4bit",
             description: "Text only. For everyday questions and short drafts when you want to leave more memory for other apps. Its setup window is smaller than Groot’s.",
             memoryTier: 16 << 30, context: 8192, measuredFootprint: 6 << 30,
             testedResponse: "On the M1 Max, short prompts started in under 0.3 seconds and a test reply ran at about 49 tokens per second."),
        Self(name: ModelPull.inklingQ4Name,
             description: "Text only. The standard Inkling choice for writing and tool calls on Macs with room for it.",
             memoryTier: 32 << 30, context: 16_384, measuredFootprint: 23_800 << 20),
        Self(name: "inkling-2-mini-2bit",
             description: "Text only. For running Inkling on a Mac with less memory. Its smaller weights can trade some answer quality for room to run.",
             memoryTier: 16 << 30, context: 4096, measuredFootprint: 10_752 << 20,
             testedResponse: "On the M1 Max, short prompts started in under a second and a test reply ran at about 25 tokens per second. A nearly full window took about a minute to read."),
        Self(name: Qwen4JANGHTProfile.name,
             description: "Text only. Use this Qwen profile for reasoning, coding, and tools. It streams its n-gram table from SSD to leave more room in unified memory.",
             memoryTier: 32 << 30, context: Qwen4JANGHTProfile.context, measuredFootprint: 16 << 30),
        Self(name: "ornith-1.5-35b-a3b",
             description: "Text only in this setup. Choose Ornith for longer text. It uses more memory than Groot at the tested settings.",
             memoryTier: 32 << 30, context: 16_384, measuredFootprint: 24_500 << 20),
        Self(name: "qwen3.6-35b-a3b",
             description: "Text and images. Choose this Qwen3.6 profile to ask about a screenshot.",
             memoryTier: 32 << 30, context: 16_384, measuredFootprint: 24_575 << 20),
    ]

    static let legacyQwenText = Self(name: "qwen3.6-35b-a3b-text",
        description: "Text only. Retained for existing Qwen3.6 setups.",
        memoryTier: 32 << 30, context: 16_384, measuredFootprint: 23 << 30)

    static func named(_ name: String) -> Self? {
        name == legacyQwenText.name ? legacyQwenText : all.first { $0.name == name }
    }

    func window(on hardware: SetupHardware) -> Window? {
        guard hardware.chip.hasPrefix("Apple "), hardware.installed >= memoryTier,
              hardware.pressure < 2 else { return nil }
        let limits = [hardware.workingSet, hardware.headroom].compactMap { $0 }
        guard !limits.isEmpty else { return nil }
        return [fullWindow, shorter].compactMap { $0 }.first { window in
            limits.allSatisfy { $0 >= window.footprint }
        }
    }

    func recognizes(_ directory: URL) -> Bool {
        if name == Qwen4JANGHTProfile.name { return Qwen4JANGHTProfile.isComplete(directory: directory) }
        if let compact = CompactModel(rawValue: name) {
            return CompactModel.recognized(directory: directory) == compact
                && compact.isComplete(directory: directory)
        }
        if name == ModelPull.inklingQ4Name {
            return SpillContextLimits.qualifiedCap(directory: directory.path, cpuBrand: "Apple M1 Max",
                                                   memory: 32 << 30) == 49_152
        }
        return ModelTuningIdentity.detect(modelDirectory: directory.path)?.name == name
    }
}

public enum MeiSetup {
    public static let usage = "Usage: mei setup [--model NAME]"

    public static func run(arguments: [String]) throws {
        if arguments == ["--help"] || arguments == ["-h"] {
            print(usage)
            return
        }
        let preselection: String?
        if arguments.isEmpty {
            preselection = nil
        } else if arguments.count == 2, arguments[0] == "--model",
                  let name = ModelPull.Artifact.named(arguments[1])?.name,
                  SetupProfile.named(name) != nil {
            preselection = name
        } else {
            throw ConfigError.invalidValue(usage)
        }
        guard isatty(STDIN_FILENO) == 1, isatty(STDOUT_FILENO) == 1 else {
            throw ConfigError.invalidValue("mei setup needs an interactive terminal")
        }
        try run(preselection: preselection, hardware: .scan(), configURL: SavedServerConfig.defaultURL,
                modelCache: ModelPull.modelCache, read: { readLine() }, write: { print($0) })
    }

    static func run(preselection: String?, hardware: SetupHardware, configURL: URL, modelCache: URL,
                    read: () -> String?, write: (String) -> Void) throws {
        guard hardware.chip.hasPrefix("Apple ") else {
            write("Mei setup needs a Mac with Apple silicon.")
            return
        }
        let profiles = preselection == SetupProfile.legacyQwenText.name
            ? SetupProfile.all + [SetupProfile.legacyQwenText] : SetupProfile.all
        let choices = profiles.compactMap { profile in
            profile.window(on: hardware).map { (profile: profile, window: $0) }
        }
        write("\(hardware.chip) with \(SetupHardware.gib(Int(hardware.installed))) unified memory")
        write(hardware.headroom.map { "Available for Mei right now: about \(SetupHardware.gib($0))." }
              ?? "Mei could not read current memory headroom.")
        if hardware.workingSet == nil { write("Mei could not read the GPU working-set recommendation.") }
        guard !choices.isEmpty else {
            write(hardware.installed >= (16 << 30)
              ? "There is too little memory free for a qualified model right now. Close other apps and try again."
              : "This Mac has less memory than the profiles currently qualified for setup.")
            return
        }

        func choose(_ count: Int, default fallback: Int) -> Int? {
            while let answer = read()?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
                if answer == "q" { return nil }
                if answer.isEmpty { return fallback }
                if let index = Int(answer), (1...count).contains(index) { return index - 1 }
                write("Enter a number from 1 to \(count), or q to quit.")
            }
            return nil
        }

        let existing = try SavedServerConfig.read(from: configURL, required: false)
        if let preselection, !choices.contains(where: { $0.profile.name == preselection }) {
            write("\(preselection) needs more memory than is available on this Mac right now.")
        }
        let savedName = existing.flatMap { ModelPull.Artifact.named($0.defaultModel)?.name }
        var defaultModel = choices.firstIndex { $0.profile.name == (preselection ?? savedName) } ?? 0
        var defaultUsage = SetupUsage.allCases.firstIndex { $0 == existing?.setup?.usage } ?? 0
        choicesLoop: while true {
            write("Which model do you want to use?")
            for (index, choice) in choices.enumerated() {
                let profile = choice.profile
                let label = index == 0 ? " (recommended)" : ""
                write("\(index + 1). \(profile.name)\(label)\n   \(profile.description)")
                if let response = profile.testedResponse { write("   \(response)") }
                write("   Memory to leave for Mei: about \(SetupHardware.gib(choice.window.footprint)), based on 32 GiB M1 Max tests.")
                if profile.memoryTier == (16 << 30) {
                    write("   Expected fit on 16 GB with 4 GiB reserved for macOS and apps and 1 GiB for uncertainty.")
                }
            }
            write("Enter a number [\(defaultModel + 1)] or q to quit.")
            guard let index = choose(choices.count, default: defaultModel) else { return }
            let (profile, window) = choices[index]
            guard let artifact = ModelPull.Artifact.named(profile.name) else {
                throw ConfigError.invalidValue("unknown setup profile \(profile.name)")
            }
            let directory = artifact.destination(in: modelCache)
            let modelURL = URL(fileURLWithPath: directory).resolvingSymlinksInPath()
            guard FileManager.default.isReadableFile(atPath: modelURL.appendingPathComponent("config.json").path) else {
                write("To install this model, run mei pull \(profile.name), then run mei setup again.")
                return
            }
            guard profile.recognizes(modelURL) else {
                write("The files at \(directory) differ from the qualified checkpoint. Install it with mei pull \(profile.name) and run setup again.")
                return
            }
            guard let checkpoint = try? PrefixCacheNamespace.fingerprint(modelURL) else {
                write("Mei couldn’t verify the installed checkpoint at \(directory). Setup needs a complete, flat bundle on a local APFS volume.")
                return
            }
            let baseline = try ServerConfig.parse(arguments: ["--model", profile.name],
                recommendedWorkingSetBytes: hardware.workingSet, modelCache: modelCache,
                useSavedConfig: false)
            let ceiling = min(window.context, baseline.contextCap)
            guard ceiling >= 2 else { throw ConfigError.invalidValue("the model has no usable prompt and reply window") }

            write("What will you mostly use Mei for?")
            for (position, usage) in SetupUsage.allCases.enumerated() {
                write("\(position + 1). \(usage.title)\(position == 0 ? " (default)" : "")\n   \(usage.description)")
            }
            write("Enter a number [\(defaultUsage + 1)] or q to quit.")
            guard let usageIndex = choose(SetupUsage.allCases.count, default: defaultUsage) else { return }
            let usage = SetupUsage.allCases[usageIndex]
            let requested = usage.requested(for: profile)
            let limits = requested.bounded(by: ceiling)
            let balance: String
            switch usage {
            case .chat: balance = "uses a smaller window for short messages and everyday replies"
            case .coding: balance = "keeps room for code or tool results and a longer reply"
            case .documents: balance = "gives more of the window to the document and keeps the reply shorter"
            }
            write("\(profile.name) \(balance).")
            if limits != requested { write("This model’s setup window limits the room available for your input.") }
            let equivalent = SetupUsage.allCases.filter {
                $0 != usage && $0.requested(for: profile).bounded(by: ceiling) == limits
            }
            if !equivalent.isEmpty { write("These settings also match \(equivalent.map(\.title).joined(separator: ", ")).") }
            write("Client model ID: \(profile.name)")
            write("Total window: \(limits.context) tokens. Formatted input allowance: \(limits.input) tokens. Default reply: \(limits.reply) tokens.")
            write("Save these settings? Enter y to save, b to change your choices, or q to quit.")
            while let answer = read()?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
                switch answer {
                case "y", "yes":
                    try SavedServerConfig.save(model: profile.name,
                        selection: .init(usage: usage, context: limits.context, reply: limits.reply, checkpoint: checkpoint),
                        to: configURL) {
                            let current = URL(fileURLWithPath: directory).resolvingSymlinksInPath()
                            guard (try? PrefixCacheNamespace.fingerprint(current)) == checkpoint else {
                                throw ConfigError.invalidValue("the model files changed during setup; run mei setup again")
                            }
                        }
                    write("Saved. Run mei to start.")
                    return
                case "b":
                    defaultModel = index
                    defaultUsage = usageIndex
                    continue choicesLoop
                case "", "n", "no", "q":
                    return
                default:
                    write("Enter y to save, b to change your choices, or q to quit.")
                    continue
                }
            }
            return
        }
    }
}
