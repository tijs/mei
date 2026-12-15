import MLX
import MLXLMCommon

/// One sequence. Only a leading Gemma thought channel can arm the limit.
/// Leave plain answers and naturally closed channels alone permanently.
struct GemmaThinkingLimit: LogitProcessor {
    private enum Phase { case first, thought, finished }
    private var phase = Phase.first
    private var remaining: Int
    static let open = 100
    static let close = 101

    /// The effective reply can be shorter than the client asked for. Keep
    /// room for both channel markers inside this allowance. Tiny budgets
    /// cannot reliably fit both a thought and a final answer.
    static func threshold(reply: Int) -> Int? {
        guard reply >= 256 else { return nil }
        return reply - min(64, reply / 8)
    }

    init(limit: Int) { remaining = limit }

    var shouldClose: Bool { phase == .thought && remaining == 0 }

    mutating func observe(_ id: Int) {
        switch phase {
        case .first: phase = id == Self.open ? .thought : .finished
        case .thought:
            if id == Self.close { phase = .finished }
            else if remaining > 0 { remaining -= 1 }
        case .finished: break
        }
    }

    mutating func prompt(_ prompt: MLXArray) {}

    func process(logits: MLXArray) -> MLXArray {
        guard shouldClose else { return logits }
        let ids = MLXArray(Int32(0)..<Int32(logits.dim(-1)))
        // Preserve the batch axis and dtype even when only one token is legal.
        return MLX.where(ids .== MLXArray(Int32(Self.close)), logits, MLXArray(-Float.infinity))
    }

    // TokenIterator queues one decode step before returning the preceding
    // token. Reading the newest sample here would serialize every step.
    // Inspect the already returned sample two positions behind instead.
    private var older: MLXArray?
    private var newer: MLXArray?

    mutating func didSample(token: MLXArray) {
        guard phase != .finished else { return }
        if shouldClose {
            observe(token.item(Int.self))
            return
        }
        if let prior = older { observe(prior.item(Int.self)) }
        older = newer
        newer = token

        // Count pending samples against the same deadline, including the
        // open marker if we haven't inspected it yet. Resolve both before
        // masking so a natural close at the last position always wins.
        let pending = older == nil ? 1 : 2
        if phase != .finished && remaining + (phase == .first ? 1 : 0) <= pending {
            if let prior = older { observe(prior.item(Int.self)) }
            if phase != .finished { observe(token.item(Int.self)) }
        }
        if phase == .finished || shouldClose {
            older = nil
            newer = nil
        }
    }
}
