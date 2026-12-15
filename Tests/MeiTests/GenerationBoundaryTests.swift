import Foundation
import MLXLMCommon
import NIOCore
import NIOEmbedded
import NIOHTTP1
import XCTest
@testable import MeiCore

private struct ScriptedService: InferenceService {
    let config = ServerConfig(modelDirectory: "unused", servedModelID: "fixture")
    let script: @Sendable (@escaping Engine.EventSink) async throws -> Void
    func deliverChat(request: ChatRequest, emit: @escaping Engine.EventSink) async throws { try await script(emit) }
    func chatRun(request: ChatRequest) async throws -> GenerationRun { throw EngineError.modelNotLoaded }
    func completionRun(request: CompletionRequest) async throws -> GenerationRun { throw EngineError.modelNotLoaded }
    func statusResponse(startedAt: Date) async -> MeiStatusResponse { fatalError("unexpected status request") }
}

final class GenerationBoundaryTests: XCTestCase {
    private let request = #"{"model":"fixture","messages":[{"role":"user","content":"hello"}],"stream":true}"#

    func testMalformedToolInfoCannotCommitSuccess() async throws {
        let info = GenerateCompletionInfo(promptTokenCount: 1, generationTokenCount: 3,
            promptTime: 0, generationTime: 0, toolCallProtocolFailure: .malformedEnvelope)
        let error = try XCTUnwrap(Engine.terminalGenerationError(info))
        XCTAssertNotNil(Engine.terminalGenerationError(nil))
        for visible in [false, true] {
            let service = ScriptedService { emit in
                try emit(.prefill(completed: 1, total: 1))
                if visible {
                    try emit(.toolCallDelta(.init(index: 0, id: "call", type: "function",
                        function: .init(name: "write", arguments: "{"))))
                }
                throw error
            }
            let channel = await NIOAsyncTestingChannel(handlers: [])
            let writer = ResponseWriter(channel: channel, router: Router(engine: service))
            await writer.streamSSE(request: try ChatRequest(json: Data(request.utf8)))
            await channel.testingEventLoop.run()
            guard case .head(let head)? = try await channel.readOutbound(as: HTTPServerResponsePart.self) else {
                return XCTFail("missing response")
            }
            XCTAssertEqual(head.status, visible ? .ok : .internalServerError)
            XCTAssertEqual(head.headers.first(name: "connection"), "close")
            var body = ""
            while let part = try await channel.readOutbound(as: HTTPServerResponsePart.self) {
                if case .body(.byteBuffer(let bytes)) = part { body += String(buffer: bytes) }
            }
            XCTAssertTrue(body.contains("malformed tool-call envelope"))
            XCTAssertEqual(body.contains("stream_error"), visible)
            XCTAssertFalse(body.contains("[DONE]"))
        }
    }

    func testPipeliningCannotReplaceOwnerOnDisconnect() async throws {
        let events = TestRecorder()
        let service = ScriptedService { _ in
            events.record("started")
            do { try await Task.sleep(for: .seconds(20)) }
            catch { events.record("cancelled"); throw error }
        }
        let channel = await NIOAsyncTestingChannel(handler: MeiHTTPHandler(router: Router(engine: service)))
        for _ in 0..<2 {
            try await channel.writeInbound(HTTPServerRequestPart.head(.init(version: .http1_1,
                method: .POST, uri: "/v1/chat/completions")))
            try await channel.writeInbound(HTTPServerRequestPart.body(ByteBuffer(string: request)))
            try await channel.writeInbound(HTTPServerRequestPart.end(nil))
        }
        await waitUntil("one owner entered") { events.contains("started") }
        _ = try await channel.finish()
        await waitUntil("owner cancelled") { events.contains("cancelled") }
        XCTAssertEqual(events.recorded, ["started", "cancelled"])
    }

    func testFinalResponseClosesWhileProducerStillOwnsCleanup() async throws {
        let drain = TestLatch()
        let events = TestRecorder()
        let service = ScriptedService { emit in
            try emit(.finish(GenerationRun()))
            await drain.wait()
            events.record(Task.isCancelled ? "cancelled" : "drained")
        }
        let channel = await NIOAsyncTestingChannel(handler: MeiHTTPHandler(router: Router(engine: service)))
        try await channel.writeInbound(HTTPServerRequestPart.head(.init(version: .http1_1,
            method: .POST, uri: "/v1/chat/completions")))
        try await channel.writeInbound(HTTPServerRequestPart.body(ByteBuffer(string: request)))
        try await channel.writeInbound(HTTPServerRequestPart.end(nil))
        let closed = TestRecorder()
        channel.closeFuture.whenComplete { _ in closed.record("closed") }
        await waitUntil("response finished without waiting for drain") { closed.contains("closed") }
        drain.open()
        await waitUntil("cleanup completed") { !events.recorded.isEmpty }
        XCTAssertEqual(events.recorded, ["drained"])
        _ = try await channel.finish(acceptAlreadyClosed: true)
    }

    func testWireByteBudgetRecoversOnlyAfterFlush() {
        var budget = OutboundBudget(limit: 100)
        XCTAssertTrue(budget.reserve(80)); XCTAssertFalse(budget.reserve(21))
        XCTAssertTrue(budget.reserve(20)); XCTAssertFalse(budget.reserve(1))
        budget.release(80); XCTAssertTrue(budget.reserve(80))
        XCTAssertEqual(budget.outstanding, 100)
    }

    func testPersistentCacheFollowsLoadedBundleAndRejectsRetargetedLink() throws {
        let fm = FileManager.default
        let base = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: base, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: base) }
        let link = base.appendingPathComponent("selected")
        let first = base.appendingPathComponent("first")
        let second = base.appendingPathComponent("second")
        for root in [first, second] {
            try fm.createDirectory(at: root, withIntermediateDirectories: false)
            try Data("{}".utf8).write(to: root.appendingPathComponent("config.json"))
            try Data([1]).write(to: root.appendingPathComponent("model.safetensors"))
        }
        try fm.createSymbolicLink(at: link, withDestinationURL: first)
        var config = ServerConfig(modelDirectory: link.path, servedModelID: "test")
        config.kvCacheDir = base.path
        let loaded = link.resolvingSymlinksInPath()
        let key = try XCTUnwrap(PrefixCacheNamespace.persistentKey(for: config, loadingFrom: loaded))
        var direct = config
        direct.modelDirectory = first.path
        XCTAssertEqual(key, PrefixCacheNamespace.persistentKey(for: direct, loadingFrom: loaded))
        try fm.removeItem(at: link)
        XCTAssertNil(PrefixCacheNamespace.persistentKey(for: config, loadingFrom: loaded))
        try fm.createSymbolicLink(at: link, withDestinationURL: second)
        XCTAssertNil(PrefixCacheNamespace.persistentKey(for: config, loadingFrom: loaded))
        let replacement = link.resolvingSymlinksInPath()
        let other = try XCTUnwrap(PrefixCacheNamespace.persistentKey(for: config, loadingFrom: replacement))
        XCTAssertNotEqual(key, other)
        try fm.createDirectory(at: second.appendingPathComponent("nested"), withIntermediateDirectories: false)
        XCTAssertNil(PrefixCacheNamespace.persistentKey(for: config, loadingFrom: replacement))
    }

    func testPersistentCacheKeysDependOnContentsAndGeometry() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        var config = ServerConfig(modelDirectory: root.path, servedModelID: "unchanged")
        config.kvCacheDir = root.path
        let loaded = root.resolvingSymlinksInPath()
        let weights = root.appendingPathComponent("model.safetensors")
        try Data("{}".utf8).write(to: root.appendingPathComponent("config.json"))
        XCTAssertNil(PrefixCacheNamespace.persistentKey(for: config, loadingFrom: loaded))
        try Data([1, 2]).write(to: weights)
        let first = try XCTUnwrap(PrefixCacheNamespace.persistentKey(for: config, loadingFrom: loaded))
        XCTAssertEqual(first, PrefixCacheNamespace.persistentKey(for: config, loadingFrom: loaded))
        let attrs = try FileManager.default.attributesOfItem(atPath: weights.path)
        let handle = try FileHandle(forWritingTo: weights)
        try handle.write(contentsOf: Data([2, 1])); try handle.close()
        let originalDate = try XCTUnwrap(attrs[.modificationDate] as? Date)
        try FileManager.default.setAttributes([.modificationDate: originalDate], ofItemAtPath: weights.path)
        let second = try XCTUnwrap(PrefixCacheNamespace.persistentKey(for: config, loadingFrom: loaded))
        XCTAssertNotEqual(first, second)
        try Data([2, 1]).write(to: weights, options: .atomic)
        let replacement = try XCTUnwrap(PrefixCacheNamespace.persistentKey(for: config, loadingFrom: loaded))
        XCTAssertNotEqual(second, replacement, "copied or replaced artifacts must conservatively miss")
        config.maxKVWindowSize = 512
        XCTAssertNotEqual(replacement, PrefixCacheNamespace.persistentKey(for: config, loadingFrom: loaded))
    }

    func testSwapWindowIsIndependentOfIntermediateReads() {
        func busy(_ seconds: [Int]) -> Bool {
            var swap = SwapActivity()
            return seconds.map { second in
                swap.isBusy(pages: UInt64(5_000 + second * 512), pageSize: 16_384, now: Double(second))
            }.last!
        }
        XCTAssertTrue(busy([0, 5])); XCTAssertTrue(busy(Array(0...5)))
    }
}
