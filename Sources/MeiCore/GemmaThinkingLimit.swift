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

    mutating func didSample(token: MLXArray) {
        guard phase != .finished else { return }
        observe(token.reshaped(-1)[0].item(Int.self))
    }
}
