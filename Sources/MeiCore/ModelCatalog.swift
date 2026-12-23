import Foundation

/// Shared by setup, download verification and runtime admission.
struct SetupProfile {
    let name: String
    let description: String
    let memoryTier: UInt64
    let context: Int
    let measuredFootprint: Int
    // A lower rung enters the recommendations only after its own qualification.
    var shorter: Window? = nil
    var recommendedMemory: UInt64? = nil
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
        Self(name: GemmaProfile.name,
             description: "Text only. For everyday questions and short drafts when you want to leave more memory for other apps. Its setup window is smaller than Groot’s.",
             memoryTier: 16 << 30, context: GemmaProfile.defaultContext, measuredFootprint: 6 << 30,
             testedResponse: "On the M1 Max, short prompts started in under 0.3 seconds and a test reply ran at about 49 tokens per second."),
        Self(name: ModelPull.inklingQ4Name,
             description: "Text only. The standard Inkling choice for writing and tool calls on Macs with room for it.",
             memoryTier: 32 << 30, context: 16_384, measuredFootprint: 23_800 << 20),
        Self(name: Qwen4JANGHTProfile.name,
             description: "Text only. Use this Qwen profile for reasoning, coding, and tools. It streams its n-gram table from SSD to leave more room in unified memory.",
             memoryTier: 32 << 30, context: Qwen4JANGHTProfile.context, measuredFootprint: 16 << 30),
        Self(name: Majorana.name,
             description: "Text only. Try Majorana for reasoning and code questions. It needs 9 GiB available to start.",
             memoryTier: 16 << 30, context: ContextProfile.majorana.autoLimit, measuredFootprint: 10 << 30,
             shorter: .init(context: ContextProfile.majorana.fallback, footprint: 9 << 30),
             recommendedMemory: 32 << 30),
        Self(name: GlimmerProfile.name,
             description: "Text only. For coding and tools. Uses llama-server with the matching DFlash2 drafter.",
             memoryTier: GlimmerProfile.memory, context: GlimmerProfile.context,
             measuredFootprint: GlimmerProfile.footprint, recommendedMemory: GlimmerProfile.memory),
    ]

    static func named(_ name: String) -> Self? {
        all.first { $0.name == name }
    }

    // A recommendation can change without revoking an existing installation.
    func recommendedWindow(on hardware: SetupHardware) -> Window? {
        guard hardware.installed >= (recommendedMemory ?? memoryTier) else { return nil }
        return window(on: hardware)
    }

    func window(on hardware: SetupHardware) -> Window? {
        guard hardware.chip.hasPrefix("Apple "), hardware.installed >= memoryTier,
              hardware.pressure < 2 else { return nil }
        let limits = [hardware.workingSet, hardware.headroom].compactMap { $0 }
        guard !limits.isEmpty else { return nil }
        let full = hardware.installed >= (recommendedMemory ?? memoryTier) ? fullWindow : nil
        return [full, shorter].compactMap { $0 }.first { window in
            limits.allSatisfy { $0 >= window.footprint }
        }
    }

    func recognizes(_ directory: URL) -> Bool {
        if name == GlimmerProfile.name { return GlimmerProfile.recognizes(directory) }
        if name == Majorana.name { return Majorana.recognizes(directory) }
        if name == Qwen4JANGHTProfile.name { return Qwen4JANGHTProfile.isComplete(directory: directory) }
        if name == GemmaProfile.name { return GemmaProfile.isComplete(directory: directory) }
        if name == ModelPull.inklingQ4Name {
            return ModelArtifactCheck.digest(directory.appendingPathComponent("config.json")) == ModelPull.inklingConfigHash
        }
        return ModelTuningIdentity.detect(modelDirectory: directory.path)?.name == name
    }
}
