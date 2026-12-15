import MLX
import MLXLMCommon
import XCTest

@testable import MeiCore

final class PromptPenaltyWindowTests: XCTestCase {
    func testSuffixRestoreMatchesFullPromptAndPreservesPenaltyOrder() throws {
        for size in [1, 3, 5, 20] {
            var params = GenerateParameters(
                repetitionPenalty: 1.25, repetitionContextSize: size,
                presencePenalty: 0.3, frequencyPenalty: 0.5)
            let ids = [1, 4, 1, 3, 2]
            var reference = try XCTUnwrap(params.processor())
            var restored = try XCTUnwrap(PromptPenaltyWindow.attach(
                to: &params, tokens: ids, constraint: nil))
            XCTAssertNil(params.processor())
            reference.prompt(MLXArray(ids.map(Int32.init)))
            restored.prompt(MLXArray([Int32(2)]))
            for next in [1, 1, 4, 2, 0, 3] {
                func scores() -> MLXArray {
                    MLXArray([Float(0), 2, -3, 1, -1]).reshaped(1, 5)
                }
                XCTAssertEqual(restored.process(logits: scores()).asArray(Float.self),
                               reference.process(logits: scores()).asArray(Float.self))
                let token = MLXArray([Int32(next)])
                restored.didSample(token: token)
                reference.didSample(token: token)
            }
        }
    }

    func testInactiveRepetitionLeavesOtherPenaltiesInIterator() {
        for factor: Float? in [nil, 0, 1] {
            var params = GenerateParameters(repetitionPenalty: factor, presencePenalty: 0.5)
            XCTAssertNil(PromptPenaltyWindow.attach(to: &params, tokens: [1], constraint: nil))
            XCTAssertEqual(params.presencePenalty, 0.5)
            XCTAssertEqual(params.repetitionPenalty, factor)
        }
    }

    func testExplicitConstraintRunsLast() throws {
        struct Force: LogitProcessor {
            mutating func prompt(_ prompt: MLXArray) {}
            mutating func didSample(token: MLXArray) {}
            func process(logits: MLXArray) -> MLXArray {
                MLXArray([Float(7), -Float.infinity]).reshaped(1, 2)
            }
        }
        var params = GenerateParameters(repetitionPenalty: 2)
        var processor = try XCTUnwrap(PromptPenaltyWindow.attach(
            to: &params, tokens: [0, 1], constraint: Force()))
        processor.prompt(MLXArray([Int32(1)]))
        let output = processor.process(logits: MLXArray.ones([1, 2]))
        XCTAssertEqual(output.asArray(Float.self), [7, -Float.infinity])
    }
}
