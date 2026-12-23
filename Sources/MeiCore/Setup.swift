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
        if profile.name == GlimmerProfile.name, self == .coding {
            return SetupLimits(context: GlimmerProfile.context, reply: 4096)
        }
        guard profile.name == Qwen4JANGHTProfile.name || profile.name == Majorana.name else { return requested }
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
                    read: () -> String?, write: (String) -> Void,
                    glimmerBackendAvailable: () -> Bool = { ModelPull.which("llama-server") != nil }) throws {
        guard hardware.chip.hasPrefix("Apple ") else {
            write("Mei setup needs a Mac with Apple silicon.")
            return
        }
        let existing = try SavedServerConfig.read(from: configURL, required: false)
        if let name = existing?.defaultModel, ModelPull.Artifact.named(name) == nil {
            write("Your saved model \(name) is no longer supported. Choose a replacement below.")
        }
        let choices = SetupProfile.all.compactMap { profile in
            profile.recommendedWindow(on: hardware).map { (profile: profile, window: $0) }
        }
        write("\(hardware.chip) with \(SetupHardware.gib(Int(hardware.installed))) unified memory")
        write(hardware.headroom.map { "Available for Mei right now: about \(SetupHardware.gib($0))." }
              ?? "Mei could not read current memory headroom.")
        if hardware.workingSet == nil { write("Mei could not read the GPU working-set recommendation.") }
        let belowTier = preselection.flatMap { SetupProfile.named($0)?.recommendedMemory }
            .map { hardware.installed < $0 } ?? false
        if belowTier {
            let model = preselection == GlimmerProfile.name ? "Glimmer" : "Majorana"
            write("Mei recommends 32 GB or more for \(model). On a 16 GB Mac, try Gemma.")
        }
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

        if let preselection, !belowTier, !choices.contains(where: { $0.profile.name == preselection }) {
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
                if (profile.recommendedMemory ?? profile.memoryTier) == (16 << 30) {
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
            let isGlimmer = profile.name == GlimmerProfile.name
            let isMajorana = profile.name == Majorana.name
            let marker = isGlimmer ? GlimmerProfile.target : (isMajorana ? Majorana.marker(in: modelURL) : "config.json")
            guard FileManager.default.isReadableFile(atPath: modelURL.appendingPathComponent(marker).path) else {
                write("To install this model, run mei pull \(profile.name), then run mei setup again.")
                return
            }
            let glimmerCheckpoint = isGlimmer ? GlimmerProfile.checkpoint(in: modelURL) : nil
            let ready = isGlimmer ? glimmerCheckpoint != nil :
                (isMajorana ? Majorana.hasSetupFiles(modelURL) : profile.recognizes(modelURL))
            guard ready else {
                write("The files at \(directory) differ from the qualified checkpoint. Install it with mei pull \(profile.name) and run setup again.")
                return
            }
            if isGlimmer, !glimmerBackendAvailable() {
                write(GlimmerProfile.backendRequirement)
                return
            }
            guard let checkpoint = isGlimmer ? glimmerCheckpoint :
                (isMajorana ? Majorana.checkpoint(in: modelURL) : (try? PrefixCacheNamespace.fingerprint(modelURL))) else {
                write("Mei couldn’t verify the installed checkpoint at \(directory). Setup needs a complete, flat bundle on a local APFS volume.")
                return
            }
            let baselineContext = isGlimmer ? GlimmerProfile.context :
                try ServerConfig.parse(arguments: ["--model", profile.name],
                    recommendedWorkingSetBytes: hardware.workingSet, modelCache: modelCache,
                    useSavedConfig: false).contextCap
            // Automatic admission resamples memory for each request. Saving today's
            // smaller window here would prevent recovery when other apps quit.
            let automatic = isMajorana
            let ceiling = min(automatic ? profile.context : window.context, baselineContext)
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
            if isGlimmer { write("DFlash2 is enabled. Glimmer serves through llama-server.") }
            if automatic {
                if window.context < limits.context {
                    write("Based on available memory right now, plan for about \(window.context) tokens. Mei will save the larger maximum.")
                }
                write("Mei checks available memory for each request. These are maximums, including your reply.")
            }
            write("Total window: \(limits.context) tokens. Formatted input allowance: \(limits.input) tokens. Default reply: \(limits.reply) tokens.")
            write("Save these settings? Enter y to save, b to change your choices, or q to quit.")
            while let answer = read()?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
                switch answer {
                case "y", "yes":
                    if isMajorana { write("Checking the Majorana download…") }
                    if isGlimmer { write("Checking the Glimmer model and DFlash2 drafter…") }
                    try SavedServerConfig.save(model: profile.name,
                        selection: .init(usage: usage, context: limits.context, reply: limits.reply,
                                         checkpoint: checkpoint, automaticContext: automatic ? true : nil),
                        to: configURL) {
                            let current = URL(fileURLWithPath: directory).resolvingSymlinksInPath()
                            if isGlimmer {
                                guard GlimmerProfile.checkpoint(in: current) == checkpoint,
                                      GlimmerProfile.recognizes(current),
                                      GlimmerProfile.checkpoint(in: current) == checkpoint else {
                                    throw ConfigError.invalidValue("Glimmer verification failed. Run mei pull \(profile.name) and run setup again.")
                                }
                            } else if isMajorana {
                                guard Majorana.checkpoint(in: current) == checkpoint,
                                      Majorana.recognizes(current) else {
                                    throw ConfigError.invalidValue("Majorana verification failed. Check the model files at \(directory) and run mei setup again.")
                                }
                            } else if (try? PrefixCacheNamespace.fingerprint(current)) != checkpoint {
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
