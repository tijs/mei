import CryptoKit
import Foundation
import Testing
@testable import MeiCore

@Suite("Automatic model settings")
struct AutomaticModelSettingsTests {
    private var fixtures: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/AutomaticModelSettings")
    }

    private func parse(_ profile: String, extra: [String] = [], workingSet: Int? = 28_000_000_000) throws -> ServerConfig {
        try ServerConfig.parse(arguments: [
            "--model-dir", fixtures.appendingPathComponent(profile).path,
            "--served-model-id", "test/model", "--cache-mode", "off",
        ] + extra, recommendedWorkingSetBytes: workingSet, environment: [:])
    }

    private func temporaryCopy(_ profile: String) throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("mei-model-identity-\(UUID().uuidString)")
        try FileManager.default.copyItem(at: fixtures.appendingPathComponent(profile), to: root)
        return root
    }

    @Test func routedTextKernelsRespectArtifactHardwareAndOperatorOverrides() throws {
        for tuning in ModelTuningRegistry.all {
            let config = try parse(tuning.name)
            let enabled = config.routedTextEnvironment(environment: [:], cpuBrand: "Apple M1 Max", memory: 32 << 30)
            #expect(enabled.count == (ServerConfig.routedTextPresets.contains(tuning.name) ? 6 : 0))
            #expect(enabled.values.allSatisfy { $0 == "1" })
            #expect(config.routedTextEnvironment(environment: [:], cpuBrand: "Apple M5 Max", memory: 32 << 30).isEmpty)
            #expect(config.routedTextEnvironment(environment: [:], cpuBrand: "Apple M1 Max", memory: 16 << 30).isEmpty)
            if ServerConfig.routedTextPresets.contains(tuning.name) {
                let cache = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
                try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
                defer { try? FileManager.default.removeItem(at: cache) }
                let artifact = ModelPull.Artifact.fromTuning(tuning)
                try FileManager.default.createSymbolicLink(
                    at: URL(fileURLWithPath: artifact.destination(in: cache)),
                    withDestinationURL: fixtures.appendingPathComponent(tuning.name))
                let named = try ServerConfig.parse(arguments: ["--model", tuning.name],
                    recommendedWorkingSetBytes: 28_000_000_000, environment: [:], modelCache: cache,
                    useSavedConfig: false)
                #expect(named.servedModelID == tuning.name)
                #expect(named.modelTuningWasDetected)
                #expect(named.routedTextEnvironment(environment: [:], cpuBrand: "Apple M1 Max", memory: 32 << 30) == enabled)
                let forced = try parse(tuning.name, extra: ["--model-profile", tuning.name])
                #expect(forced.routedTextEnvironment(environment: [:], cpuBrand: "Apple M1 Max", memory: 32 << 30) == enabled)
                let wrongArtifact = try parse("qwen3.6-35b-a3b", extra: ["--model-profile", tuning.name])
                #expect(wrongArtifact.routedTextEnvironment(environment: [:], cpuBrand: "Apple M1 Max", memory: 32 << 30).isEmpty)
                for key in ModelOptimizationProfile.compiledRoutedMoEDecodeOptOutSwitches.keys {
                    #expect(config.routedTextEnvironment(environment: [key: "1"], cpuBrand: "Apple M1 Max", memory: 32 << 30).isEmpty)
                }
                for arguments in [["--prefill-step-size", "512"], ["--compiled-decode", "true"], ["--model-profile", "none"]] {
                    let override = try parse(tuning.name, extra: arguments)
                    #expect(override.routedTextEnvironment(environment: [:], cpuBrand: "Apple M1 Max", memory: 32 << 30).isEmpty)
                }
            }
            for key in ServerConfig.routedTextSwitches {
                #expect(config.routedTextEnvironment(environment: [key: "0"], cpuBrand: "Apple M1 Max", memory: 32 << 30).isEmpty)
            }
        }
    }

    @Test func qwen3BitPresetRespectsServingModeAndOperatorOverrides() throws {
        var config = try parse("qwen3.6-35b-a3b-text", extra: ["--model-profile", "none", "--context-cap", "8192"])
        func eligible(_ environment: [String: String] = [:]) -> Bool {
            config.canSelectQwen3Bit(environment: environment, cpuBrand: "Apple M1 Max", memory: 32 << 30)
        }
        #expect(eligible())
        #expect(!config.selectedQwen3BitPreset)
        for key in ServerConfig.qwen3BitEnvironment.keys {
            #expect(!eligible([key: "0"]))
        }
        #expect(!config.canSelectQwen3Bit(environment: [:], cpuBrand: "Apple M2 Max", memory: 32 << 30))
        config.contextCap = 16384
        #expect(!eligible())
        config.contextCap = 8192
        config.cacheMode = .auto
        #expect(!eligible())
        config.cacheMode = .off
        config.maxActiveGenerations = 2
        #expect(!eligible())
    }

    @Test func everyCuratedArtifactAutomaticallySelectsItsOwnMeasuredSettings() throws {
        for tuning in ModelTuningRegistry.all {
            let config = try parse(tuning.name)
            #expect(config.modelTuning == tuning)
            #expect(config.modelTuningWasDetected)
            #expect(config.prefillStepSize == tuning.prefillStepSize)
            #expect(config.ssmAnchorBoundaryCount == tuning.ssmAnchorBoundaries)
            #expect(config.maxTokensDefault == tuning.maxTokens)
        }
        // Shared architecture/tokenizer settings do not conflate these models.
        #expect(try parse("ornith-1.5-35b-a3b").ssmAnchorBoundaryCount == 0)
        #expect(try parse("qwen3.6-35b-a3b-text").ssmAnchorBoundaryCount == 2)
        #expect(try parse("groot-19b-a3b-text").prefillStepSize == 1024)
    }

    @Test func freedBufferDefaultsAreIndependentOfPrefixReuse() throws {
        for (profile, bytes) in [("groot-19b-a3b-text", 128 << 20), ("ornith-1.5-35b-a3b", 1 << 30)] {
            for mode in ["off", "auto", "disk"] {
                let config = try parse(profile, extra: ["--cache-mode", mode])
                #expect(config.cacheLimitExplicit)
                #expect(config.cacheLimitBytes == bytes)
                #expect(config.cacheReuse == (mode != "off"))
            }
            for limit in [0, 536870912] {
                let config = try parse(profile, extra: ["--cache-limit-bytes", String(limit)])
                #expect(config.cacheLimitExplicit)
                #expect(config.cacheLimitBytes == limit)
            }
            #expect(try !parse(profile, extra: ["--model-profile", "none"]).cacheLimitExplicit)
        }
        #expect(try !parse("qwen3.6-35b-a3b-text").cacheLimitExplicit)
    }

    @Test func constrainedDevicesKeepGrootsMeasured256Step() throws {
        for bytes: Int? in [nil, ModelOptimizationProfile.prefill1024MinimumWorkingSetBytes - 1] {
            let groot = try parse("groot-19b-a3b-text", workingSet: bytes)
            #expect(groot.prefillStepSize == 256)
            #expect(groot.prefillStepClampedFrom == 1024)
            #expect(try parse("ornith-1.5-35b-a3b", workingSet: bytes).prefillStepSize == 512)
            #expect(try parse("groot-19b-a3b-text", extra: ["--prefill-step-size", "128"], workingSet: bytes).prefillStepSize == 128)
        }
    }

    @Test func recognitionDoesNotDependOnDirectoryNameAndRejectsChangedMetadata() throws {
        let directory = try temporaryCopy("groot-19b-a3b-text")
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(ModelTuningIdentity.detect(modelDirectory: directory.path)?.name == "groot-19b-a3b-text")
        let file = directory.appendingPathComponent("generation_config.json")
        var data = try Data(contentsOf: file)
        data.append(contentsOf: "\n".utf8)
        try data.write(to: file)
        #expect(ModelTuningIdentity.detect(modelDirectory: directory.path) == nil, "even a valid re-export is not silently treated as the pinned artifact")
    }

    @Test func ambiguousAndStaleRegistryFingerprintsFailClosed() throws {
        let profile = "groot-19b-a3b-text"
        let fingerprint = try #require(ModelTuningIdentity.fingerprints.first { $0.profile == profile })
        let directory = fixtures.appendingPathComponent(profile).path
        #expect(ModelTuningIdentity.detect(modelDirectory: directory,
                                                candidates: [fingerprint, fingerprint]) == nil)
        let stale = ModelTuningIdentity.Fingerprint(profile: profile,
            revision: String(repeating: "0", count: 40), hashes: fingerprint.hashes)
        #expect(ModelTuningIdentity.detect(modelDirectory: directory, candidates: [stale]) == nil)
    }

    @Test func missingMalformedAndOversizedMetadataFailClosed() throws {
        let directory = try temporaryCopy("groot-19b-a3b-text")
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appendingPathComponent("config.json")
        let malformed = Data("[1,2]".utf8)
        try malformed.write(to: file)
        var hashes = try #require(ModelTuningIdentity.fingerprints.last).hashes
        hashes["config.json"] = SHA256.hash(data: malformed).map { String(format: "%02x", $0) }.joined()
        let candidate = ModelTuningIdentity.Fingerprint(profile: "groot-19b-a3b-text",
            revision: "53f52e0eb8d67d2941010688b2a6b8807d9a3bea", hashes: hashes)
        #expect(ModelTuningIdentity.detect(modelDirectory: directory.path, candidates: [candidate]) == nil)
        try Data(repeating: 32, count: 1_048_577).write(to: file)
        #expect(ModelTuningIdentity.detect(modelDirectory: directory.path) == nil)
        try FileManager.default.removeItem(at: file)
        #expect(ModelTuningIdentity.detect(modelDirectory: directory.path) == nil)
        #expect(ModelTuningIdentity.detect(modelDirectory: "/missing/mei/model") == nil)
    }

    @Test func explicitModelAndIndividualFlagsBeatAutomaticSelection() throws {
        let explicit = try parse("groot-19b-a3b-text", extra: [
            "--model-profile", "ornith-1.5-35b-a3b",
        ])
        #expect(explicit.modelTuning?.name == "ornith-1.5-35b-a3b")
        #expect(!explicit.modelTuningWasDetected)
        let configured = try parse("groot-19b-a3b-text", extra: [
            "--prefill-step-size", "128", "--ssm-anchor-boundaries", "1",
            "--max-tokens", "512", "--compiled-decode", "true",
        ])
        #expect(configured.modelTuning?.name == "groot-19b-a3b-text")
        #expect(configured.prefillStepSize == 128)
        #expect(configured.ssmAnchorBoundaryCount == 1)
        #expect(configured.maxTokensDefault == 512)
        #expect(configured.enableCompiledDecode)
    }

    @Test func explicitModelNoneOptsOutOfAutomaticSettings() throws {
        let none = try parse("groot-19b-a3b-text", extra: ["--model-profile", "none"])
        #expect(none.modelTuning == nil)
        #expect(!none.modelTuningWasDetected)
        #expect(none.optimizationProfile == .qwen35MoE)
    }

    @Test func onlyKnownGrootAndQualifiedChunksSelectBlockedPrefillWithStockDecode() throws {
        let expected = ["MEI_EXPERIMENTAL_ROUTER_TAIL": "0",
                        "MEI_EXPERIMENTAL_GDN": "0",
                        "MEI_EXPERIMENTAL_BLOCKED_GDN": "1"]
        for tuning in ModelTuningRegistry.all {
            for chunk in [256, 4096] {
                #expect(tuning.retainedKernelEnvironment(prefillStepSize: chunk,
                    compiledDecode: false, environment: [:]) == (tuning.name == "groot-19b-a3b-text" ? expected : [:]))
            }
        }
        let groot = try #require(ModelTuningRegistry.named("groot-19b-a3b-text"))
        #expect(groot.retainedKernelEnvironment(prefillStepSize: 1024,
            compiledDecode: false, environment: [:]).isEmpty)
        #expect(groot.retainedKernelEnvironment(prefillStepSize: 256,
            compiledDecode: true, environment: [:]).isEmpty)
    }

    @Test func explicitKernelOrRegionOverrideStandsDownWholeAutomaticGroup() throws {
        let groot = try #require(ModelTuningRegistry.named("groot-19b-a3b-text"))
        for key in ModelTuning.retainedGrootKernelSwitches {
            for value in ["0", "1", "invalid"] {
                #expect(groot.retainedKernelEnvironment(prefillStepSize: 256,
                    compiledDecode: false, environment: [key: value]).isEmpty)
            }
        }
        for key in ModelOptimizationProfile.compiledRoutedMoEDecodeOptOutSwitches.keys {
            #expect(groot.retainedKernelEnvironment(prefillStepSize: 256,
                compiledDecode: false, environment: [key: "1"]).isEmpty)
        }
        // The automatic group never changes the existing unsafe/micro-fusion
        // policy, whether it was explicitly enabled or disabled.
        for value in ["0", "1"] {
            let changes = groot.retainedKernelEnvironment(prefillStepSize: 256,
                compiledDecode: false, environment: ["VMLX_ENABLE_UNSAFE_COMPILE": value])
            #expect(changes.count == 3)
            #expect(changes["VMLX_ENABLE_UNSAFE_COMPILE"] == nil)
        }
    }
}
