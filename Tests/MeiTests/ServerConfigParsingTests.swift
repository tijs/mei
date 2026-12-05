import Foundation
import XCTest
@testable import MeiCore

/// Non-Metal unit tests for the Mei CLI surface — including the fork
/// patches' flags (0001 kv-bits / 0002 nothing new / 0003
/// compiled-decode-threshold / 0004 max-kv-window) — so flag plumbing is
/// verified by `swift test` without touching the GPU (the full matrix's
/// Metal-touching cells stay gated on an uncontended window).
final class ServerConfigParsingTests: XCTestCase {
    func testArchitecturePolicyNamesTheFamilyAndPreservesLegacySemantics() throws {
        let canonical = ModelOptimizationProfile.qwen35MoE
        let legacy = ModelOptimizationProfile.ornith
        XCTAssertEqual(ModelOptimizationProfile.resolve(requested: legacy, modelDirectory: "/missing"), canonical)
        XCTAssertEqual(canonical.rawValue, "qwen35-moe")
        XCTAssertEqual(canonical.defaultPrefillStepSize, legacy.defaultPrefillStepSize)
        XCTAssertEqual(canonical.defaultMaxTokens, legacy.defaultMaxTokens)
        XCTAssertTrue(canonical.isQwen35MoE)
        XCTAssertTrue(legacy.isQwen35MoE)
        for tuning in ModelTuningRegistry.all {
            XCTAssertEqual(tuning.optimizationProfile, canonical)
        }
        // Existing CLI names still select the same measured model settings.
        XCTAssertEqual(try parse(["--model-profile", "ornith-1.5-35b-a3b"]).prefillStepSize, 1024)
    }

    func testGrootMetadataSelectsArchitecturePolicyWithoutPretendingToIdentifyOrnith() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data("{\"model_type\":\"qwen3_5_moe\",\"text_config\":{\"num_experts\":128}}".utf8)
            .write(to: directory.appendingPathComponent("config.json"))
        let config = try ServerConfig.parse(arguments: ["--model-dir", directory.path,
            "--served-model-id", "groot/test", "--prefill-step-size", "256"],
            recommendedWorkingSetBytes: Self.measuredWorkingSetBytes)
        XCTAssertEqual(config.optimizationProfile, .qwen35MoE)
        XCTAssertNil(config.modelTuning)
        XCTAssertEqual(config.prefillStepSize, 256)
    }

    let base = ["--model-dir", "/tmp/model", "--served-model-id", "mei/model"]

    func testActiveSpillDirectoryIsIndependentOfPrefixCache() throws {
        let directory = FileManager.default.temporaryDirectory
        let config = try parse(["--kv-cache-dir", "/tmp/prefix", "--kv-spill-dir", directory.path])
        XCTAssertEqual(config.kvCacheDir, "/tmp/prefix")
        XCTAssertEqual(config.resolvedActiveKVSpillDirectory.path, directory.resolvingSymlinksInPath().path)
        XCTAssertNoThrow(try config.validateActiveKVSpillDirectory())
        XCTAssertThrowsError(try parse(["--kv-spill-dir", ""]))
        let missing = try parse(["--kv-spill-dir", directory.appendingPathComponent(UUID().uuidString).path])
        XCTAssertThrowsError(try missing.validateActiveKVSpillDirectory())
    }

    /// Machines this project has measured on report ~26.8 GB recommended
    /// working set. Tests pin it rather than asking the GPU, so a result does
    /// not depend on which machine runs the suite.
    static let measuredWorkingSetBytes = 26_800_603_136

    private func parse(_ extra: [String],
                       workingSet: Int? = measuredWorkingSetBytes) throws -> ServerConfig {
        try ServerConfig.parse(arguments: base + extra,
                               recommendedWorkingSetBytes: workingSet)
    }

    func testEveryProfilePinsARevisionAndNamesItsRepo() {
        for tuning in ModelTuningRegistry.all {
            XCTAssertFalse(tuning.repo.isEmpty, "\(tuning.name) has no repo")
            // 40-char commit, never a branch: settings are calibrated to one
            // artifact, and an upstream re-export must not silently apply.
            XCTAssertEqual(tuning.revision.count, 40,
                           "\(tuning.name) revision must be a full commit sha")
            XCTAssertNotEqual(tuning.revision, "main")
        }
    }

    func testCuratedProfilesUseSharedContextAndAcceptOverrides() throws {
        for profile in ModelTuningRegistry.names {
            let flags = ["--model-profile", profile]
            XCTAssertEqual(try parse(flags).contextCap, 26_624, profile)
            XCTAssertEqual(try parse(flags + ["--context-cap", "65536"]).contextCap, 65_536, profile)
        }
    }

    func testGrootProfileKeepsMeasuredSettingsAndExplicitOverrides() throws {
        let configured = try parse(["--model-profile", "groot-19b-a3b-text"])
        XCTAssertEqual(configured.optimizationProfile, .qwen35MoE)
        XCTAssertEqual(configured.prefillStepSize, 1024)
        XCTAssertEqual(configured.ssmAnchorBoundaryCount, 0)
        XCTAssertEqual(configured.maxTokensDefault, 8192)
        let explicit = try parse(["--model-profile", "groot-19b-a3b-text",
                                  "--prefill-step-size", "128", "--max-tokens", "4096"])
        XCTAssertEqual(explicit.prefillStepSize, 128)
        XCTAssertEqual(explicit.maxTokensDefault, 4096)
    }

    func testModelProfileSelectsTheMeasuredSettingsForThatModel() throws {
        let ornith = try parse(["--model-profile", "ornith-1.5-35b-a3b"])
        XCTAssertEqual(ornith.optimizationProfile, .qwen35MoE)
        // Anchors OFF on Ornith: they cost hermes_ops-multi-step-chain 0/3.
        XCTAssertEqual(ornith.ssmAnchorBoundaryCount, 0)
        XCTAssertEqual(ornith.maxTokensDefault, 8192)
        // 1024, not the .ornith architecture default of 512: every Ornith
        // number we quote was measured at 1024, and chunked prefill changes
        // what this architecture writes, so the two are not interchangeable.
        XCTAssertEqual(ornith.prefillStepSize, 1024)

        // The vision variant ships anchors OFF. Its original "zero cost"
        // A/B had both arms sharing one never-cleared KV cache, which is the
        // defect that manufactures exactly that result. Re-measured cold, two
        // independent pairs, anchors cost hermes_ops-targeted-edit in both --
        // deterministically: 272 completion tokens and a successful `patch`
        // call without them, 2401 tokens and an empty tool-call list with.
        let vision = try parse(["--model-profile", "qwen3.6-35b-a3b"])
        XCTAssertEqual(vision.ssmAnchorBoundaryCount, 0)

        let text = try parse(["--model-profile", "qwen3.6-35b-a3b-text"])
        XCTAssertEqual(text.optimizationProfile, .qwen35MoE)
        // The ONLY profile that keeps anchors: -42% prefill and zero
        // differences across all 25 tasks, on two cold pairs.
        XCTAssertEqual(text.ssmAnchorBoundaryCount, 2)
        XCTAssertEqual(text.prefillStepSize, 1024)
    }

    /// A profile with no prefill step falls through to the ARCHITECTURE
    /// default, which is a different number chosen for a different reason.
    /// That is how `ornith-1.5-35b-a3b` silently resolved to 512 while every
    /// measurement behind it ran at 1024. Curated profiles state their step.
    func testEveryProfilePinsItsPrefillStepRatherThanInheritingOne() {
        for tuning in ModelTuningRegistry.all {
            XCTAssertNotNil(tuning.prefillStepSize,
                            "\(tuning.name) leaves prefillStepSize nil, so it "
                            + "inherits the architecture default instead of the "
                            + "step it was measured at")
        }
    }

    /// 0.4.1's CHANGELOG describes choosing the prefill step from available
    /// memory. The commit that implemented it (93f9588) reached no tag: the
    /// threshold constant appears zero times in `v0.4.1:ModelOptimizationProfile
    /// .swift` while the section appears in `v0.4.1:CHANGELOG.md`. So the check
    /// below is new behaviour wearing an old release note.
    ///
    /// It is also a different SHAPE than 0.4.1 proposed. A profile states the
    /// step it was measured at, so naming a model gives the same answers
    /// everywhere it fits; where it does not fit, the step is reduced and the
    /// reduction is announced. Silently picking between two answer-distinct
    /// configurations is the wrong shape for a setting that changes generated
    /// output.
    func testProfilePrefillStepIsClampedOnDevicesThatCannotAffordIt() throws {
        let roomy = try parse(["--model-profile", "ornith-1.5-35b-a3b"])
        XCTAssertEqual(roomy.prefillStepSize, 1024)
        XCTAssertNil(roomy.prefillStepClampedFrom,
                     "a device above the threshold gets the measured step")

        let cramped = try parse(["--model-profile", "ornith-1.5-35b-a3b"],
                                workingSet: 16_000_000_000)
        XCTAssertEqual(cramped.prefillStepSize, 512)
        XCTAssertEqual(cramped.prefillStepClampedFrom, 1024,
                       "the original is kept so startup can name what was lost")

        // Unknown is not treated as generous: we cannot ask every device.
        let unknown = try parse(["--model-profile", "ornith-1.5-35b-a3b"],
                                workingSet: nil)
        XCTAssertEqual(unknown.prefillStepSize, 512)
        XCTAssertEqual(unknown.prefillStepClampedFrom, 1024)

        // An explicit flag still wins, clamp or no clamp — the operator asked.
        let forced = try parse(
            ["--model-profile", "ornith-1.5-35b-a3b", "--prefill-step-size", "1024"],
            workingSet: 16_000_000_000)
        XCTAssertEqual(forced.prefillStepSize, 1024)
        XCTAssertNil(forced.prefillStepClampedFrom)
    }

    /// The same device check with no profile named — the path 0.4.1 documented.
    func testArchitectureDefaultPrefillIsDeviceAwareWithoutAProfile() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("mei-devaware-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data("{\"model_type\":\"qwen3_5_moe\"}".utf8)
            .write(to: directory.appendingPathComponent("config.json"))
        let args = ["--model-dir", directory.path, "--served-model-id", "ornith/test"]

        let roomy = try ServerConfig.parse(
            arguments: args,
            recommendedWorkingSetBytes: Self.measuredWorkingSetBytes)
        XCTAssertEqual(roomy.prefillStepSize, 1024)

        let cramped = try ServerConfig.parse(
            arguments: args, recommendedWorkingSetBytes: 16_000_000_000)
        XCTAssertEqual(cramped.prefillStepSize, 512)
    }

    /// No machine this project owns can reach the clamp branch, so the one
    /// thing that can go wrong in its message — the two step sizes swapped —
    /// is checked here rather than discovered by whoever first runs Mei on a
    /// smaller device.
    func testClampMessageNamesTheStepGivenUpAndTheOneInUse() {
        let message = ModelOptimizationProfile.prefillClampMessage(from: 1024, to: 512)
        XCTAssertTrue(message.contains("reduced 1024 -> 512"), message)
        // The override hint must offer the step that was LOST, not the one
        // already in effect, which would be advice to change nothing.
        XCTAssertTrue(message.contains("--prefill-step-size 1024"), message)
        XCTAssertTrue(message.contains("answer-invariant"), message)
    }

    /// Anchors are a measured per-model exception, not a default. They cost a
    /// stable task on Ornith and on Qwen3.6 vision — both by tool-calling
    /// collapse, not by a worse answer — and only the vision-stripped
    /// text-only build pays nothing. If this count ever rises, a cold A/B with
    /// per-arm KV caches has to justify it.
    func testExactlyOneProfileShipsAnchorsOn() {
        let on = ModelTuningRegistry.all.filter { ($0.ssmAnchorBoundaries ?? 0) > 0 }
        XCTAssertEqual(on.map(\.name), ["qwen3.6-35b-a3b-text"])
    }

    func testModelProfileIsCaseInsensitiveAndNamesAreStable() throws {
        XCTAssertEqual(try parse(["--model-profile", "Ornith-1.5-35B-A3B"])
                        .modelTuning?.name, "ornith-1.5-35b-a3b")
        // These names are a documented lookup key in the README; renaming one
        // silently breaks every operator command line that uses it.
        XCTAssertEqual(ModelTuningRegistry.names,
                       ["ornith-1.5-35b-a3b", "qwen3.6-35b-a3b-text",
                        "qwen3.6-35b-a3b", "groot-19b-a3b-text"])
    }

    func testUnknownModelProfileIsRejectedAndListsTheKnownOnes() {
        XCTAssertThrowsError(try parse(["--model-profile", "llama-3"])) { error in
            let text = "\(error)"
            XCTAssertTrue(text.contains("ornith-1.5-35b-a3b"),
                          "the error must list what IS supported, got: \(text)")
        }
    }

    func testExplicitFlagsStillBeatTheProfile() throws {
        // Naming a model supplies measured defaults; it must not override an
        // operator who asked for something specific.
        let c = try parse(["--model-profile", "qwen3.6-35b-a3b-text",
                           "--ssm-anchor-boundaries", "0",
                           "--prefill-step-size", "256"])
        XCTAssertEqual(c.ssmAnchorBoundaryCount, 0)
        XCTAssertEqual(c.prefillStepSize, 256)
    }

    func testNoProfileLeavesPerModelTuningUnapplied() throws {
        let c = try parse([])
        XCTAssertNil(c.modelTuning)
        XCTAssertEqual(c.ssmAnchorBoundaryCount, 0)
    }

    func testForkFlagDefaultsMatchRollbackConfiguration() throws {
        let config = try parse([])
        XCTAssertNil(config.kvBits)
        XCTAssertEqual(config.kvGroupSize, 64)
        XCTAssertEqual(config.quantizedKVStart, 0)
        XCTAssertFalse(config.enableCompiledDecode)
        XCTAssertNil(config.compiledDecodeMaxPromptOffset)
        XCTAssertEqual(config.maxKVWindowSize, 0)
        XCTAssertEqual(config.ssmAnchorBoundaryCount, 0)
        XCTAssertTrue(config.enableSSMReDerive)
        XCTAssertEqual(config.prefillStepSize, 64)
        XCTAssertEqual(config.requestedOptimizationProfile, .auto)
        XCTAssertEqual(config.optimizationProfile, .generic)
        XCTAssertEqual(config.contextCap, 26_624)
        XCTAssertFalse(config.useMmapSafetensors)
        XCTAssertTrue(config.keepModelInMemory)
    }

    func testKVBitsParses4And8() throws {
        XCTAssertEqual(try parse(["--kv-bits", "4"]).kvBits, 4)
        XCTAssertEqual(try parse(["--kv-bits", "8"]).kvBits, 8)
        XCTAssertEqual(try parse(["--kv-bits", "8", "--kv-group-size", "128"]).kvGroupSize, 128)
        XCTAssertEqual(try parse(["--kv-bits", "8", "--quantized-kv-start", "4"]).quantizedKVStart, 4)
    }

    func testCompiledDecodeThresholdParses() throws {
        let config = try parse(["--compiled-decode", "true", "--compiled-decode-threshold", "16384"])
        XCTAssertTrue(config.enableCompiledDecode)
        XCTAssertEqual(config.compiledDecodeMaxPromptOffset, 16_384)
        // 0 = never compile (explicit opt-out).
        let never = try parse(["--compiled-decode", "true", "--compiled-decode-threshold", "0"])
        XCTAssertEqual(never.compiledDecodeMaxPromptOffset, 0)
    }

    func testMaxKVWindowParses() throws {
        XCTAssertEqual(try parse(["--max-kv-window", "16384"]).maxKVWindowSize, 16_384)
        XCTAssertEqual(try parse(["--max-kv-window", "0"]).maxKVWindowSize, 0)
    }

    func testSSMAnchorBoundariesParses() throws {
        XCTAssertEqual(try parse(["--ssm-anchor-boundaries", "8"]).ssmAnchorBoundaryCount, 8)
        XCTAssertEqual(try parse(["--ssm-anchor-boundaries", "0"]).ssmAnchorBoundaryCount, 0)
        XCTAssertThrowsError(try parse(["--ssm-anchor-boundaries", "abc"])) { error in
            XCTAssertTrue(error is ConfigError)
        }
    }

    func testSSMReDeriveAndCacheFlags() throws {
        XCTAssertFalse(try parse(["--ssm-rederive", "false"]).enableSSMReDerive)
        let config = try parse(["--ssm-rederive", "true", "--kv-cache-dir", "/tmp/kv"])
        XCTAssertTrue(config.enableSSMReDerive)
        XCTAssertEqual(config.kvCacheDir, "/tmp/kv")
        XCTAssertTrue(try parse(["--cache-reuse", "false"]).cacheReuse == false)
    }

    func testMemoryLimitsParse() throws {
        let config = try parse(["--memory-limit-bytes", "26843545600", "--cache-limit-bytes", "8589934592"])
        XCTAssertEqual(config.memoryLimitBytes, 26_843_545_600)
        XCTAssertEqual(config.cacheLimitBytes, 8_589_934_592)
    }

    func testSchedulingFlagsParseWithProvisionalDefaults() throws {
        // Defaults: bounded queue of 32 waiting requests, 10-minute wait
        // budget. Both are provisional until the plan's benchmark stage sets
        // them (docs/INFERENCE-SCHEDULING.md).
        let defaults = try parse([])
        XCTAssertEqual(defaults.maxQueueDepth, 32)
        XCTAssertEqual(defaults.queueWaitTimeoutMilliseconds, 600_000)

        let configured = try parse(["--max-queue-depth", "4", "--queue-wait-ms", "1500"])
        XCTAssertEqual(configured.maxQueueDepth, 4)
        XCTAssertEqual(configured.queueWaitTimeoutMilliseconds, 1_500)

        // 0 is a meaningful value on both flags: no queue / unlimited wait.
        let zeroes = try parse(["--max-queue-depth", "0", "--queue-wait-ms", "0"])
        XCTAssertEqual(zeroes.maxQueueDepth, 0)
        XCTAssertEqual(zeroes.queueWaitTimeoutMilliseconds, 0)

        XCTAssertThrowsError(try parse(["--max-queue-depth", "-1"]))
        XCTAssertThrowsError(try parse(["--queue-wait-ms", "-1"]))
        XCTAssertThrowsError(try parse(["--max-queue-depth", "many"]))
    }

    func testMaxActiveGenerationsDefaultsToStrictSingleFlight() throws {
        // One active generation is the default mode; two is shipped as the
        // explicit opt-in mode (overlap requires the flag).
        XCTAssertEqual(try parse([]).maxActiveGenerations, 1)
        XCTAssertEqual(try parse(["--max-active-generations", "1"]).maxActiveGenerations, 1)
        XCTAssertEqual(try parse(["--max-active-generations", "2"]).maxActiveGenerations, 2)
    }

    func testMaxActiveGenerationsRejectsAnythingOutsideOneOrTwo() throws {
        // The settled plan caps the experiment at two slots; >2 is a
        // configuration error, never silently clamped, and 0/negative would
        // deadlock every request.
        for bad in ["0", "-1", "3", "8", "two", "2.5"] {
            XCTAssertThrowsError(
                try parse(["--max-active-generations", bad]),
                "expected --max-active-generations \(bad) to be rejected"
            ) { error in
                guard case ConfigError.invalidValue = error else {
                    return XCTFail("expected ConfigError.invalidValue, got \(error)")
                }
            }
        }
    }

    func testPrefillStepAndContextValidation() throws {
        XCTAssertEqual(try parse(["--prefill-step-size", "2048"]).prefillStepSize, 2048)
        XCTAssertThrowsError(try parse(["--prefill-step-size", "0"])) { error in
            XCTAssertTrue(error is ConfigError)
        }
        XCTAssertThrowsError(try parse(["--context-cap", "0"])) { error in
            XCTAssertTrue(error is ConfigError)
        }
    }

    func testAutoDetectsNestedOrnithModelFromTextConfigMetadata() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("mei-profile-ornith-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let metadata = "{\"model_type\":\"qwen3_5_moe\",\"text_config\":{\"model_type\":\"qwen3_5_moe_text\"}}"
        try Data(metadata.utf8).write(to: directory.appendingPathComponent("config.json"))

        let config = try ServerConfig.parse(
            arguments: ["--model-dir", directory.path, "--served-model-id", "ornith/test"],
            recommendedWorkingSetBytes: 16_000_000_000)
        XCTAssertEqual(config.optimizationProfile, .qwen35MoE)
        // Pinned below the 1024 threshold so this asserts DETECTION, not which
        // machine ran the suite. The device-aware step has its own test.
        XCTAssertEqual(config.prefillStepSize, 512)
    }

    func testMalformedOrUnknownMetadataFallsBackToGeneric() throws {
        let malformed = FileManager.default.temporaryDirectory
            .appendingPathComponent("mei-profile-malformed-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: malformed, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: malformed) }
        try Data("not-json".utf8).write(to: malformed.appendingPathComponent("config.json"))
        XCTAssertEqual(ModelOptimizationProfile.detect(modelDirectory: malformed.path), .generic)

        let unknown = FileManager.default.temporaryDirectory
            .appendingPathComponent("mei-profile-unknown-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: unknown, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: unknown) }
        try Data("{\"model_type\":\"llama\"}".utf8)
            .write(to: unknown.appendingPathComponent("config.json"))
        XCTAssertEqual(ModelOptimizationProfile.detect(modelDirectory: unknown.path), .generic)
    }

    func testNamedProfileOverridesArchitectureDetection() throws {
        // The base model dir carries generic metadata, so detection alone would
        // say .generic. Naming a model must win — that is the point of selecting
        // by name rather than inferring.
        let ornith = try parse(["--model-profile", "ornith-1.5-35b-a3b"])
        XCTAssertEqual(ornith.requestedOptimizationProfile, .qwen35MoE)
        XCTAssertEqual(ornith.optimizationProfile, .qwen35MoE)
        // The profile's own step, not the .ornith architecture default of 512.
        XCTAssertEqual(ornith.prefillStepSize, 1024)

        // An explicit flag still beats the profile's own prefill.
        let pinned = try parse([
            "--model-profile", "ornith-1.5-35b-a3b", "--prefill-step-size", "128"
        ])
        XCTAssertEqual(pinned.prefillStepSize, 128)
    }

    func testExplicitPrefillWinsOverOrnithProfile() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("mei-profile-explicit-step-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data("{\"model_type\":\"qwen3_5_moe\"}".utf8)
            .write(to: directory.appendingPathComponent("config.json"))
        let config = try ServerConfig.parse(arguments: [
            "--model-dir", directory.path, "--served-model-id", "ornith/test",
            "--prefill-step-size", "256"
        ])
        XCTAssertEqual(config.optimizationProfile, .qwen35MoE)
        XCTAssertEqual(config.prefillStepSize, 256)
    }



    func testDenseQwen35ProfileStaysAt64Prefill() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("mei-profile-qwen35-step-\\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(#"{"model_type":"qwen3_5"}"#.utf8)
            .write(to: directory.appendingPathComponent("config.json"))
        let config = try ServerConfig.parse(arguments: [
            "--model-dir", directory.path, "--served-model-id", "mlx/qwen35"
        ])
        XCTAssertEqual(config.optimizationProfile, .generic)
        XCTAssertEqual(config.prefillStepSize, 64)
    }

    func testUnknownModelProfileRejected() {
        XCTAssertThrowsError(try parse(["--model-profile", "qwen"])) { error in
            guard case ConfigError.invalidValue(let message) = error else {
                return XCTFail("expected invalidValue, got \(error)")
            }
            XCTAssertTrue(message.contains("model-profile"))
        }
    }

    func testUnknownOptionRejected() {
        XCTAssertThrowsError(try parse(["--not-a-real-flag", "1"])) { error in
            guard case ConfigError.invalidValue(let message) = error else {
                return XCTFail("expected invalidValue, got \(error)")
            }
            XCTAssertTrue(message.contains("not-a-real-flag"))
        }
    }

    func testMissingRequiredFlagsRejected() {
        let absentConfig = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        XCTAssertThrowsError(try ServerConfig.parse(arguments: ["--port", "8024"],
                                                    defaultConfigURL: absentConfig)) { error in
            guard case ConfigError.missingRequired(let field) = error else {
                return XCTFail("expected missingRequired, got \(error)")
            }
            XCTAssertEqual(field, "--model or --model-dir")
        }
    }

    func testInvalidIntegerRejected() {
        XCTAssertThrowsError(try parse(["--kv-bits", "many"])) { error in
            guard case ConfigError.invalidValue(let message) = error else {
                return XCTFail("expected invalidValue, got \(error)")
            }
            XCTAssertTrue(message.contains("kv-bits"))
        }
    }

    // MARK: - Disk-KV safety default (0.1.0 release fix)
    // Dense qwen3_5/qwen3_8-style checkpoints crash the in-memory-only paged
    // KV tier (vmlx array.cpp:335 SmallVector crash; trigger isolated
    // 2026-09-02 by the 2x2 evidence: cells A/C (in-memory) crash, cells
    // prefixes on it (cached=0; disk tier restores 6173/6174, 2026-09-03
    // evidence) — so cache-reuse on without an explicit --kv-cache-dir must
    // default both families to a disposable on-disk cache.
    //
    // Fan-out: qwen3_5 / qwen3_5_text are the dense Qwen3.5/Qwen3.8 MLX
    // model_type values (verified on Qwen3.8-27B-4bit and the Heretic
    // (root + nested text_config of mlx-community/some-unknown-model).
    // The MoE/hybrid qwen3_5_moe family keeps operator-controlled cache
    // configuration (Ornith behavior preserved).

    private func makeModelDir(modelType: String) throws -> URL {
        try makeModelDir(config: ["model_type": modelType])
    }

    /// Variant for nested metadata (model_type under text_config/...).
    private func makeModelDir(config: [String: Any]) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("mei-profile-kv-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: config)
            .write(to: directory.appendingPathComponent("config.json"))
        return directory
    }

    private func assertDisposableDiskKVDefault(
        modelDir: URL, servedModelID: String, file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let config = try ServerConfig.parse(arguments: [
            "--model-dir", modelDir.path,
            "--served-model-id", servedModelID,
        ])
        XCTAssertEqual(config.optimizationProfile, .generic, file: file, line: line)
        XCTAssertTrue(config.cacheReuse, file: file, line: line)
        XCTAssertFalse(config.kvCacheDirExplicit, file: file, line: line)
        XCTAssertTrue(config.disposableKVCache, file: file, line: line)
        XCTAssertTrue(config.kvCacheDir.contains("mei-kv-cache"), file: file, line: line)
        XCTAssertTrue(config.kvCacheDir.contains(servedModelID.replacingOccurrences(of: "/", with: "-")), file: file, line: line)
    }

    func testDenseQwen35DefaultsDisposableDiskKVWhenReuseOnAndNoExplicitDir() throws {
        let dir = try makeModelDir(modelType: "qwen3_5")
        defer { try? FileManager.default.removeItem(at: dir) }
        try assertDisposableDiskKVDefault(
            modelDir: dir, servedModelID: "mlx-community/Qwen3.8-27B-4bit")
    }

    func testDenseQwen35GetsDiskDefaultWithoutAnyNamedProfile() throws {
        // Architecture detection still protects a model nobody named: this
        // topology cannot restore from the paged tier, so it needs a disk KV
        // dir whether or not the operator knew to ask.
        let dir = try makeModelDir(modelType: "qwen3_5_text")
        defer { try? FileManager.default.removeItem(at: dir) }
        let config = try ServerConfig.parse(arguments: [
            "--model-dir", dir.path,
            "--served-model-id", "mlx-community/Qwen3.8-27B-4bit",
        ])
        XCTAssertNil(config.modelTuning, "no profile was named")
        XCTAssertTrue(config.disposableKVCache)
        XCTAssertTrue(config.kvCacheDir.contains("mei-kv-cache"))
    }



    func testExplicitKVCacheDirWinsOverDenseQwen35Default() throws {
        let dir = try makeModelDir(modelType: "qwen3_5")
        defer { try? FileManager.default.removeItem(at: dir) }
        let config = try ServerConfig.parse(arguments: [
            "--model-dir", dir.path,
            "--served-model-id", "mlx-community/Qwen3.8-27B-4bit",
            "--kv-cache-dir", "/custom/kv",
        ])
        XCTAssertEqual(config.optimizationProfile, .generic)
        XCTAssertTrue(config.kvCacheDirExplicit)
        XCTAssertEqual(config.kvCacheDir, "/custom/kv")
    }

    func testCacheReuseFalseKeepsKVCacheDirEmptyForDenseQwen35() throws {
        let dir = try makeModelDir(modelType: "qwen3_5")
        defer { try? FileManager.default.removeItem(at: dir) }
        let config = try ServerConfig.parse(arguments: [
            "--model-dir", dir.path,
            "--served-model-id", "mlx-community/Qwen3.8-27B-4bit",
            "--cache-reuse", "false",
        ])
        XCTAssertFalse(config.cacheReuse)
        XCTAssertEqual(config.kvCacheDir, "")
        XCTAssertFalse(config.kvCacheDirExplicit)
    }

    func testOrnithMoeModelGetsDisposableDiskKVDefault() throws {
        let dir = try makeModelDir(modelType: "qwen3_5_moe")
        defer { try? FileManager.default.removeItem(at: dir) }
        let config = try ServerConfig.parse(
            arguments: ["--model-dir", dir.path,
                        "--served-model-id", "ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit"],
            recommendedWorkingSetBytes: 16_000_000_000)
        XCTAssertEqual(config.optimizationProfile, .qwen35MoE)
        XCTAssertEqual(config.prefillStepSize, 512)   // device-pinned; see above
        // 0.4.2 (f1ba4af) deliberately reversed the old "no implicit disk-KV
        // default" contract for this family: the qwen3_5_moe hybrid cannot
        // restore from the paged in-memory tier, so without a disk tier every
        // turn of a bare `mei --model-dir X` cold-prefills. Measured bare over
        // four turns: 246 s -> 66 s. The default must therefore be a real
        // disposable directory, not "".
        XCTAssertFalse(config.kvCacheDir.isEmpty,
                       "qwen3_5_moe needs a disk KV tier for ordinary reuse")
        XCTAssertTrue(config.kvCacheDir.contains("mei-kv-cache"),
                      "expected a disposable cache dir, got \(config.kvCacheDir)")
    }

    func testUnrelatedGenericModelKeepsKVCacheDirEmptyDefault() throws {
        let dir = try makeModelDir(modelType: "llama")
        defer { try? FileManager.default.removeItem(at: dir) }
        let config = try ServerConfig.parse(arguments: [
            "--model-dir", dir.path,
            "--served-model-id", "mlx-community/Llama-3.3-70B-4bit",
        ])
        XCTAssertEqual(config.optimizationProfile, .generic)
        XCTAssertEqual(config.kvCacheDir, "")
    }

    func testMissingModelDirNeverDefaulted() throws {
        let config = try parse([])
        XCTAssertEqual(config.modelDirectory, "/tmp/model")
        XCTAssertFalse(ModelOptimizationProfile.needsDiskKVTier(modelDirectory: "/tmp/model"))
        XCTAssertEqual(config.kvCacheDir, "")
    }
}
