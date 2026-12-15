import MLX
import MLXLMCommon

/// A prefix hit can leave only the uncached suffix for TokenIterator.prompt.
/// Seed repetition from the same recent tokens that a full prefill would see.
/// Keep the three penalties together so vMLX applies them once, in its usual
/// order, before any structured output constraint.
struct PromptPenaltyWindow: LogitProcessor {
    private var base: any LogitProcessor
    private let tail: [Int]

    static func attach(
        to parameters: inout GenerateParameters, tokens: [Int],
        constraint: (any LogitProcessor)?
    ) -> (any LogitProcessor)? {
        guard let factor = parameters.repetitionPenalty, factor != 0, factor != 1,
              parameters.repetitionContextSize > 0 else { return constraint }

        let penalties = GenerateParameters(
            repetitionPenalty: factor,
            repetitionContextSize: parameters.repetitionContextSize,
            presencePenalty: parameters.presencePenalty,
            presenceContextSize: parameters.presenceContextSize,
            frequencyPenalty: parameters.frequencyPenalty,
            frequencyContextSize: parameters.frequencyContextSize)
        guard let base = penalties.processor() else { return constraint }
        let window = Self(base: base, tail: Array(tokens.suffix(parameters.repetitionContextSize)))
        parameters.repetitionPenalty = nil
        parameters.presencePenalty = nil
        parameters.frequencyPenalty = nil
        if let constraint {
            return CompositeLogitProcessor(base: window, additional: constraint)
        }
        return window
    }

    mutating func prompt(_ prompt: MLXArray) {
        base.prompt(MLXArray(tail.map(Int32.init)))
    }

    func process(logits: MLXArray) -> MLXArray { base.process(logits: logits) }

    mutating func didSample(token: MLXArray) { base.didSample(token: token) }

    func independentCopy() -> Self {
        Self(base: base.independentCopy(), tail: tail)
    }
}
