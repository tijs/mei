import Foundation
import os

/// Allocated only for logged inference requests. The producer, HTTP task and
/// NIO flush callbacks can finish in any order. The last owner writes a single
/// sidecar row without delaying the response to wait for the GPU (or vice versa).
final class RequestTimeline: Sendable {
    @TaskLocal static var current: RequestTimeline?
    enum Phase: String { case granted, prepared, firstBodyFlushed, responseFlushed, released }
    let id = UUID().uuidString
    private let received = DispatchTime.now().uptimeNanoseconds
    private let marks = OSAllocatedUnfairLock(initialState: [String: Double]())

    func mark(_ phase: Phase) {
        let elapsed = Double(DispatchTime.now().uptimeNanoseconds - received) / 1e6
        marks.withLock { values in
            if phase == .released && values[Phase.granted.rawValue] == nil { return }
            if values[phase.rawValue] == nil { values[phase.rawValue] = elapsed }
        }
    }

    deinit { RequestLog.recordTimeline(id: id, milliseconds: marks.withLock { $0 }) }
}
