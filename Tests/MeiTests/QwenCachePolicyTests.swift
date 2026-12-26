import Foundation
import XCTest
@testable import MeiCore

final class QwenCachePolicyTests: XCTestCase {
    func testQwenDiskDefaultsPreserveTuningAndOtherCacheModes() {
        var baseline = ServerConfig(modelDirectory: "", servedModelID: "test")
        baseline.prefillStepSize = 128
        baseline.kvCacheDir = "/unused"
        func resolved(explicit: Bool = false, _ change: (inout ServerConfig) -> Void = { _ in }) -> Bool {
            var config = baseline
            change(&config)
            QwenCachePolicy.applyDiskDefaults(to: &config, cacheTuningExplicit: explicit)
            return config.enableSSMReDerive
        }
        XCTAssertFalse(resolved())
        XCTAssertFalse(resolved { $0.prefillStepSize = 512 })
        XCTAssertTrue(resolved(explicit: true) { $0.prefillStepSize = 512 })
        XCTAssertTrue(resolved { $0.prefillStepSize = 1024 })
        XCTAssertTrue(resolved(explicit: true))
        XCTAssertFalse(resolved(explicit: true) { $0.enableSSMReDerive = false })
        XCTAssertTrue(resolved { $0.cacheReuse = false })
        XCTAssertTrue(resolved { $0.kvCacheDir = "" })
        XCTAssertTrue(resolved { $0.ssmAnchorBoundaryCount = 1 })
        XCTAssertTrue(resolved { $0.kvBits = 4 })
        XCTAssertTrue(resolved { $0.maxKVWindowSize = 4096 })
        XCTAssertTrue(resolved { $0.prefillStepSize = 256 })
        XCTAssertTrue(resolved { $0.enableCompiledDecode = true })
        XCTAssertTrue(resolved { $0.activeKVSpillDirectory = URL(fileURLWithPath: "/unused") })
        XCTAssertTrue(resolved { $0.maxActiveGenerations = 2 })
    }

    func testBurstAndRecovery() {
        var policy = QwenCachePolicy()
        XCTAssertTrue(policy.admit(match: false, history: false, now: 870))
        XCTAssertTrue(policy.admit(match: false, history: false, now: 871))
        XCTAssertFalse(policy.admit(match: false, history: false, now: 872))
        XCTAssertTrue(policy.admit(match: false, history: true, now: 873))
        XCTAssertFalse(policy.admit(match: false, history: true, now: 989))
        XCTAssertTrue(policy.admit(match: false, history: false, now: 990))
        XCTAssertTrue(policy.admit(match: false, history: false, now: 991))
        XCTAssertFalse(policy.admit(match: false, history: false, now: 992))
        XCTAssertTrue(policy.admit(match: true, history: false, now: 993))
        XCTAssertTrue(policy.admit(match: false, history: false, now: 994))
    }

    func testDiskAndMachine() {
        var c = ServerConfig(modelDirectory: "", servedModelID: "")
        c.prefillStepSize = 128
        func enabled(_ free: Int?, cpu: String = "Apple M1 Max", memory: UInt64 = 32 << 30) -> Bool {
            QwenCachePolicy.supports(c, cpu: cpu, memory: memory, available: free)
        }
        let floor = 8 << 30
        XCTAssertTrue(enabled(floor))
        c.prefillStepSize = 1024
        XCTAssertFalse(enabled(floor))
        c.prefillStepSize = QwenCachePolicy.defaultPrefillStepSize
        XCTAssertEqual(c.prefillStepSize, 512)
        XCTAssertTrue(enabled(floor))
        XCTAssertFalse(enabled(floor - 1))
        XCTAssertFalse(enabled(nil))
        XCTAssertFalse(enabled(0))
        XCTAssertFalse(enabled(floor, cpu: "Apple M2 Max"))
        XCTAssertFalse(enabled(floor, memory: 16 << 30))
        c.maxActiveGenerations = 2
        XCTAssertFalse(enabled(floor))
        c.maxActiveGenerations = 1
        c.kvBits = 4
        XCTAssertFalse(enabled(floor))
    }

    func testEligibleChatRequests() {
        func allowed(_ count: Int, temperature: Float = 0, raw: Bool = false,
                     structured: Bool = false, free: Int? = 8 << 30) -> Bool {
            QwenCachePolicy.eligible(tokens: count, temperature: temperature, raw: raw,
                                     structured: structured, available: free)
        }
        XCTAssertFalse(allowed(1023))
        XCTAssertTrue(allowed(1024))
        XCTAssertTrue(allowed(8448))
        XCTAssertFalse(allowed(8449))
        XCTAssertFalse(allowed(2048, temperature: 0.1))
        XCTAssertFalse(allowed(2048, raw: true))
        XCTAssertFalse(allowed(2048, structured: true))
        XCTAssertFalse(allowed(2048, free: nil))
        XCTAssertFalse(allowed(2048, free: (8 << 30) - 1))
    }

    func testTemporaryDirectoryClaimAndFallback() throws {
        var config = ServerConfig(modelDirectory: "", servedModelID: "test-qwen")
        config.cacheMode = .off
        let parsed = try ResolvedServingPlan(requested: config)
        let (fallback, missing) = try parsed.claimingQwenCache { _ in throw POSIXError(.ENOSPC) }
        XCTAssertNil(missing)
        XCTAssertFalse(fallback.config.automaticQwenCache)
        XCTAssertEqual(fallback.config.effectiveCacheMode, .off)
        XCTAssertTrue(fallback.config.kvCacheDir.isEmpty)

        let (plan, owner) = try parsed.claimingQwenCache(using: DisposableCache.init)
        let cache = try XCTUnwrap(owner)
        defer { cache.cleanup() }
        XCTAssertTrue(plan.config.automaticQwenCache)
        XCTAssertFalse(plan.config.enableSSMReDerive)
        XCTAssertEqual(plan.config.effectiveCacheMode, .disk)
        XCTAssertTrue(plan.config.disposableKVCache)
        let path = plan.config.kvCacheDir
        XCTAssertTrue(FileManager.default.fileExists(atPath: path))
        var resolved = plan.config
        try resolved.resolveRuntimePolicies()
        XCTAssertEqual(resolved.kvCacheDir, path)
        XCTAssertEqual(parsed.config.effectiveCacheMode, .off)
        cache.cleanup()
        XCTAssertFalse(FileManager.default.fileExists(atPath: path))
    }

    func testGenericLaunchKeepsRequestedMode() throws {
        for mode: CacheMode in [.off, .memory, .disk] {
            var config = ServerConfig(modelDirectory: "", servedModelID: "test-qwen")
            config.cacheMode = mode
            config.prefillStepSize = 128
            let (plan, cache) = try ResolvedServingPlan(requested: config).prepareCLI()
            defer { cache?.cleanup() }
            XCTAssertEqual(plan.config.effectiveCacheMode, mode)
            XCTAssertFalse(plan.config.automaticQwenCache)
            XCTAssertEqual(cache != nil, mode == .disk)
        }
    }
}
