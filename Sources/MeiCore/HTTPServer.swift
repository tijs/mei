import Foundation
import os
import NIOCore
import NIOHTTP1
import NIOPosix

/// One response, one serial producer. NIO accepts writes from that producer;
/// the event loop owns completion callbacks and disconnect notification.
final class ResponseWriter: @unchecked Sendable {
    private let channel: Channel
    private let router: Router
    private let chunkID: String
    private let backlog = OSAllocatedUnfairLock(initialState: OutboundBudget())
    private let answerCommitted = OSAllocatedUnfairLock(initialState: false)
    var hasAnswered: Bool { answerCommitted.withLock { $0 } }
    // Serialized by deliverChat: one producer until it returns, then its caller.
    private var started = false

    init(channel: Channel, router: Router) {
        self.channel = channel
        self.router = router
        self.chunkID = "chatcmpl-\(UUID().uuidString.lowercased().prefix(24))"
    }

    private func write(_ part: HTTPServerResponsePart) {
        channel.writeAndFlush(NIOAny(part), promise: nil)
    }

    func begin(_ status: HTTPResponseStatus, headers: HTTPHeaders) {
        var headers = headers
        headers.replaceOrAdd(name: "connection", value: "close")
        write(.head(.init(version: .http1_1, status: status, headers: headers)))
    }

    func body(_ string: String) {
        var buffer = channel.allocator.buffer(capacity: string.utf8.count)
        buffer.writeString(string)
        if let timeline = RequestTimeline.current {
            let promise = channel.eventLoop.makePromise(of: Void.self)
            promise.futureResult.whenSuccess { timeline.mark(.firstBodyFlushed) }
            channel.writeAndFlush(NIOAny(HTTPServerResponsePart.body(.byteBuffer(buffer))), promise: promise)
        } else { write(.body(.byteBuffer(buffer))) }
    }

    func end() {
        answerCommitted.withLock { $0 = true }
        let promise = channel.eventLoop.makePromise(of: Void.self)
        let timeline = RequestTimeline.current
        promise.futureResult.whenComplete { [channel] result in
            if case .success = result { timeline?.mark(.responseFlushed) }
            channel.close(promise: nil)
        }
        channel.writeAndFlush(NIOAny(HTTPServerResponsePart.end(nil)), promise: promise)
    }

    func close() {
        channel.close(promise: nil)
    }

    func jsonResponse(status: HTTPResponseStatus, contentType: String, body: String) {
        var headers = HTTPHeaders()
        headers.add(name: "content-type", value: contentType)
        headers.add(name: "content-length", value: String(body.utf8.count))
        begin(status, headers: headers)
        self.body(body)
        end()
    }

    /// Deliver directly from the serial event sink. Reserve bytes *before*
    /// enqueueing a write onto NIO, and keep them charged until it flushes.
    /// A stalled reader cannot retain a second unbounded AsyncStream queue.
    func streamSSE(request: ChatRequest) async {
        do {
            try await router.engine.deliverChat(request: request) { [self] event in
                let frame = router.sseFrame(id: chunkID, event: event, model: router.config.servedModelID,
                    emitReasoning: router.config.emitReasoning, includeUsage: request.includeUsage)
                guard !frame.isEmpty else { return }
                let size = frame.utf8.count
                guard backlog.withLock({ $0.reserve(size) }) else { throw OutboundBudget.Exhausted() }
                let first = !started
                if first {
                    begin(.ok, headers: router.sseHeaders())
                    started = true
                }
                let promise = channel.eventLoop.makePromise(of: Void.self)
                let timeline = first ? RequestTimeline.current : nil
                promise.futureResult.whenComplete { [self] result in
                    if case .success = result { timeline?.mark(.firstBodyFlushed) }
                    backlog.withLock { $0.release(size) }
                    if case .failure = result { close() }
                }
                var buffer = channel.allocator.buffer(capacity: size)
                buffer.writeString(frame)
                channel.writeAndFlush(NIOAny(HTTPServerResponsePart.body(.byteBuffer(buffer))), promise: promise)
                if case .finish = event { end() }
            }
        } catch is OutboundBudget.Exhausted {
            // No room to enqueue even an error frame. Disconnect; never drop
            // a delta and then label the truncated response successful.
            close()
        } catch {
            guard !hasAnswered else { return }
            switch Self.failureResponse(for: error, streamStarted: started, serializer: router.serializer) {
            case .httpError(let status, let type, let payload):
                jsonResponse(status: status, contentType: type, body: payload)
            case .sseErrorFrame(let frame): body(frame); end()
            case .noResponse: close()
            }
        }
    }
}

struct OutboundBudget {
    struct Exhausted: Error {}
    var limit = 4 << 20
    private(set) var outstanding = 0
    mutating func reserve(_ count: Int) -> Bool {
        guard count <= limit - outstanding else { return false }
        outstanding += count
        return true
    }
    mutating func release(_ count: Int) { outstanding -= count }
}

/// How a failed streaming request is answered. The decision is pure
/// (`ResponseWriter.failureResponse`) so the pre-header/post-start split is
/// unit-testable without a channel; `streamSSE` uses exactly this.
enum StreamingFailureResponse: Equatable {
    /// No response bytes have been written yet: the failure is delivered as a
    /// real HTTP status, exactly as it would be for a non-streaming request.
    case httpError(status: HTTPResponseStatus, contentType: String, body: String)
    /// The 200 SSE head is already committed: the failure travels in-band as
    /// a `stream_error` frame.
    case sseErrorFrame(String)
    /// The client is gone (the request was cancelled): no response is owed.
    case noResponse
}

extension ResponseWriter {
    /// The response for a failed `streamSSE` iteration, given whether the SSE
    /// head has already been written. Cancellation is always answered with
    /// nothing — the client is gone — and is checked first so a cancelled
    /// request can never be reported as an HTTP error or an error frame.
    static func failureResponse(
        for error: Error,
        streamStarted: Bool,
        serializer: ResponseSerializer
    ) -> StreamingFailureResponse {
        if error is CancellationError { return .noResponse }
        if streamStarted { return .sseErrorFrame(Router.streamErrorSSEData(error)) }
        let plain = Router.errorPlain(error, serializer: serializer)
        return .httpError(status: plain.status, contentType: plain.contentType, body: plain.body)
    }
}

/// One per-connection NIO handler: parses HTTP/1.1 requests, dispatches to
/// the router, and writes responses (including SSE) without blocking the
/// event loop.
public final class MeiHTTPHandler: ChannelInboundHandler, @unchecked Sendable {
    public typealias InboundIn = HTTPServerRequestPart
    public typealias OutboundOut = HTTPServerResponsePart

    private let router: Router
    private var writer: ResponseWriter?
    private var timeline: RequestTimeline?
    private var requestHead: HTTPRequestHead?
    private var requestBody: ByteBuffer?
    // Event-loop confined. Once claimed, even an already-buffered pipelined
    // request cannot replace the task that owns this channel.
    private var claimed = false
    private var pendingTask: Task<Void, Never>?

    public init(router: Router) { self.router = router }

    @available(*, deprecated, message: "The router owns the serving configuration")
    public convenience init(router: Router, config: ServerConfig) { self.init(router: router) }

    public func channelRead(context: ChannelHandlerContext, data: NIOAny) {
        guard !claimed else { return }
        switch unwrapInboundIn(data) {
        case .head(let head):
            if router.config.isMajorana, let origin = head.headers.first(name: "origin"),
               !["http://127.0.0.1:\(router.config.port)", "http://localhost:\(router.config.port)"].contains(origin) {
                claimed = true
                let writer = ResponseWriter(channel: context.channel, router: router)
                writer.jsonResponse(status: .forbidden, contentType: "application/json",
                    body: router.serializer.errorPayload("Cross-origin request rejected", code: "forbidden"))
                return
            }
            if head.method == .POST && ["/v1/completions", "/v1/chat/completions"].contains(head.uri), RequestLog.isEnabled {
                timeline = RequestTimeline()
            }
            requestHead = head
            requestBody = context.channel.allocator.buffer(capacity: 0)
        case .body(var part):
            guard let buffered = requestBody?.readableBytes else { return }
            guard part.readableBytes <= HTTPRequestLimiter.maxBodyBytes - buffered else {
                claimed = true
                requestHead = nil
                requestBody = nil
                let writer = ResponseWriter(channel: context.channel, router: router)
                let error = HTTPRequestLimiter.LimitError.bodyTooLarge(buffered + part.readableBytes)
                writer.jsonResponse(
                    status: .payloadTooLarge, contentType: "application/json",
                    body: router.serializer.errorPayload(error.localizedDescription, code: "payload_too_large"))
                return
            }
            requestBody?.writeBuffer(&part)
        case .end:
            guard let head = requestHead, let body = requestBody else { return }
            claimed = true
            requestHead = nil
            requestBody = nil
            let writer = ResponseWriter(channel: context.channel, router: router)
            self.writer = writer
            let timeline = self.timeline
            self.timeline = nil
            let task = Task { [weak self] in
                if let self {
                    await RequestTimeline.$current.withValue(timeline) {
                        await self.respond(writer: writer, head: head, body: body)
                    }
                }
            }
            pendingTask = task
        }
    }

    public func channelInactive(context: ChannelHandlerContext) {
        if writer?.hasAnswered != true { pendingTask?.cancel() }
        writer = nil
        pendingTask = nil
    }

    private func respond(writer: ResponseWriter, head: HTTPRequestHead, body: ByteBuffer) async {
        let data = body.getData(at: body.readerIndex, length: body.readableBytes) ?? Data()
        switch await router.route(method: head.method, uri: head.uri, body: data) {
        case .plain(let status, let contentType, let body):
            writer.jsonResponse(status: status, contentType: contentType, body: body)
        case .stream(let request):
            await writer.streamSSE(request: request)
        case .notFound:
            writer.jsonResponse(
                status: .notFound, contentType: "application/json",
                body: router.serializer.errorPayload("no such route: \(head.method) \(head.uri)", code: "not_found"))
        }
    }

    public func errorCaught(context: ChannelHandlerContext, error: Error) {
        guard !claimed else { return } // an earlier request owns the response
        claimed = true
        let writer = ResponseWriter(channel: context.channel, router: router)
        writer.jsonResponse(
            status: .internalServerError, contentType: "application/json",
            body: router.serializer.errorPayload(error.localizedDescription, code: "internal_error"))
    }
}

/// Bounded request size guard so a malformed client cannot feed an unbounded
/// body into the decoder's memory.
public enum HTTPRequestLimiter {
    public static let maxBodyBytes = 64 * 1024 * 1024

    public enum LimitError: LocalizedError {
        case bodyTooLarge(Int)
        public var errorDescription: String? {
            switch self {
            case .bodyTooLarge(let size):
                "request body too large: \(size) bytes (limit \(maxBodyBytes))"
            }
        }
    }

    public static func ensure(uri: String, body: Data) throws {
        guard body.count <= maxBodyBytes else {
            throw LimitError.bodyTooLarge(body.count)
        }
    }
}

/// Lightweight HTTP/1.1 server on NIO.
public final class MeiHTTPServer: @unchecked Sendable {
    private let group: MultiThreadedEventLoopGroup
    private let channel: Channel?

    public var boundPort: Int? {
        channel?.localAddress?.port
    }

    public init(router: Router, config: ServerConfig) throws {
        let group = MultiThreadedEventLoopGroup(numberOfThreads: 2)
        self.group = group
        let bootstrap = ServerBootstrap(group: group)
            .serverChannelOption(ChannelOptions.backlog, value: 256)
            .serverChannelOption(ChannelOptions.socketOption(.so_reuseaddr), value: 1)
            .childChannelInitializer { channel in
                channel.pipeline.addHandler(ByteToMessageHandler(HTTPRequestDecoder())).flatMap {
                    channel.pipeline.addHandler(HTTPResponseEncoder())
                }.flatMap {
                    channel.pipeline.addHandler(MeiHTTPHandler(router: router))
                }
            }
            .childChannelOption(ChannelOptions.socketOption(.so_reuseaddr), value: 1)
            .childChannelOption(ChannelOptions.maxMessagesPerRead, value: 16)
            .childChannelOption(ChannelOptions.recvAllocator, value: AdaptiveRecvByteBufferAllocator())
        self.channel = try bootstrap.bind(host: config.host, port: config.port).wait()
    }

    public func run() async throws {
        guard let channel else { return }
        try await channel.closeFuture.get()
    }

    public func shutdown() {
        channel?.close(promise: nil)
        try? group.syncShutdownGracefully()
    }
}
