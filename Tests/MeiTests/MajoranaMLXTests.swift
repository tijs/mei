import Foundation
import MLX
import MLXHuggingFace
import MLXLMCommon
import VMLXTokenizers
import XCTest
@testable import MeiCore

final class MajoranaMLXTests: XCTestCase {
    // Captured with the pinned Mach tokenizer, including its default effort.
    private let prompt = [200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010,
                          200000, 200004, 1775, 149884, 220, 68107, 196986, 220, 68105, 30, 164896,
                          149899, 149876, 150107, 150130, 13, 200010]

    // A one-row invocation uses the decode loop. Cross-check every column
    // against the grouped prefill loop, including each packed tile's wrap.
    private func checkSingleRowProducts(_ weights: MajoranaWeights) throws {
        let values = (0..<2304).map { Float(($0 * 71) % 509 - 254) / 255 }
        let row = MLXArray(values).reshaped(1, 2304)
        let batch = concatenated(Array(repeating: row, count: 8))
        for (name, bank) in [("blk.6.attn_q", nil), ("output", 0), ("output", 1), ("output", 2)] {
            let projection = try MajoranaProjection(weights, name, bank: bank)
            let reference = projection(batch)[0..<1]
            XCTAssertEqual(abs(projection(row) - reference).max().item(Float.self), 0, name)
        }

        let gate = try MajoranaProjection(weights, "blk.6.ffn_gate_up_exps")
        let down = try MajoranaProjection(weights, "blk.6.ffn_down_exps")
        let ids = MLXArray([UInt32(0), 1, 17, 47, 64, 95, 126, 127]).reshaped(1, 8)
        let repeated = concatenated(Array(repeating: ids, count: 8))
        let pair = gate(row, ids)
        let grouped = gate(batch, repeated)
        XCTAssertEqual(abs(pair - grouped[0..<1]).max().item(Float.self), 0)
        let reference = down(grouped[0..., 0..., 0..<1152], repeated)
        let actual = down(pair[0..., 0..., 0..<1152], ids)
        XCTAssertEqual(abs(actual - reference[0..<1]).max().item(Float.self), 0)
    }

    // Adding one trailing row forces the general grid. Earlier rows must
    // be identical to the compact grid, including the last eight-row group.
    private func checkDensePrefill(_ weights: MajoranaWeights) throws {
        for (key, width) in [("attn_q", 2304), ("attn_output", 3072)] {
            let projection = try MajoranaProjection(weights, "blk.0." + key)
            for count in [8, 16, 128] {
                let values = (0..<((count + 1) * width)).map { Float(($0 * 71) % 509 - 254) / 255 }
                let input = MLXArray(values).reshaped(count + 1, width)
                let compact = projection(input[0..<count])
                let reference = projection(input)[0..<count]
                XCTAssertEqual(compact.shape, reference.shape)
                XCTAssertEqual(abs(compact - reference).max().item(Float.self), 0, "\(key), \(count) rows")
            }
        }
    }

    private func checkRoutedPrefill(_ weights: MajoranaWeights) throws {
        let gate = try MajoranaProjection(weights, "blk.0.ffn_gate_up_exps")
        let down = try MajoranaProjection(weights, "blk.0.ffn_down_exps")
        for count in [31, 32, 33, 128, 129] {
            // Eight unique experts per row. Combine hot experts with sparse
            // ones to exercise runs crossing an eight-slot boundary.
            let choices = (0..<(count * 8)).map { i in
                UInt32(i % 8 < 4 ? i % 8 : 4 + (i * 37) % 124)
            }
            let ids = MLXArray(choices).reshaped(count, 8)
            let plan = MajoranaProjection.expertRuns(ids)
            guard (32...128).contains(count) else {
                XCTAssertNil(plan)
                continue
            }
            let runs = try XCTUnwrap(plan)
            let values = (0..<(count * 2304)).map { Float(($0 * 41) % 251 - 125) / 125 }
            let x = MLXArray(values).reshaped(count, 2304)
            let pair = gate(x, ids)
            let packed = gate(x, ids, runs: runs)
            XCTAssertEqual(abs(pair - packed).max().item(Float.self), 0)
            let hidden = pair[0..., 0..., 0..<1152]
            let reference = down(hidden, ids)
            let output = down(hidden, ids, runs: runs)
            XCTAssertEqual(abs(reference - output).max().item(Float.self), 0)
        }
    }

    func testDecodeConvolutionMatchesBatchedHistory() {
        for channels in [1024, 2304] {
            for dynamic in [false, true] where !dynamic || channels == 1024 {
                let values = (0..<(7 * channels)).map { Float(($0 * 97) % 521 - 260) / 257 }
                let rows = MLXArray(values).reshaped(7, channels)
                let weight = rows[0..<4].T
                let factors = dynamic ? rows[0..., 0..<32] : nil
                let batch = MajoranaVisit()
                let expected = batch.convolve(rows, weight, 0, dynamic: factors)
                let serial = MajoranaVisit()
                let actual = concatenated((0..<7).map { i in
                    serial.convolve(rows[i..<(i + 1)], weight, 0, dynamic: factors?[i..<(i + 1)])
                })
                XCTAssertEqual(abs(actual - expected).max().item(Float.self), 0)
                XCTAssertEqual(abs(batch.history[0]! - serial.history[0]!).max().item(Float.self), 0)
            }
        }
    }

    func testAttentionSinkStaysOutOfCachedKeysAndValues() throws {
        for local in [true, false] {
            let visit = MajoranaVisit()
            let prefix = MLXArray(0..<1023).asType(.float16).reshaped(1, 1, 1023, 1)
            let keys = broadcast(prefix, to: [1, 8, 1023, 128])
            _ = visit.append(keys, -keys, local: local)
            let preserved = try XCTUnwrap(visit.copy() as? MajoranaVisit)
            let incoming = MLXArray.ones([1, 8, 2, 128]) * 1023
            let (k, v) = visit.append(incoming, -incoming, local: local)
            XCTAssertEqual(k.dim(2), 1026)
            XCTAssertEqual(v.dim(2), 1026)
            XCTAssertEqual(k[0, 7, 1025, 0].item(Float.self), 0)
            XCTAssertEqual(v[0, 7, 1025, 0].item(Float.self), 0)
            XCTAssertEqual(visit.offset, 1025)
            XCTAssertEqual(visit.kv[0].dim(2), local ? 1023 : 1025)
            XCTAssertEqual(visit.kv[0][0, 7, 0, 0].item(Float.self), local ? 2 : 0)
            XCTAssertEqual(visit.kv[1][0, 7, -1, 0].item(Float.self), -1023)
            XCTAssertEqual(preserved.offset, 1023)
            XCTAssertEqual(preserved.kv[0][0, 7, -1, 0].item(Float.self), 1022)
            let (next, _) = visit.append(incoming, -incoming, local: local)
            XCTAssertEqual(next[0, 7, -4, 0].item(Float.self), 1023)
        }
    }

    func testRealTokenizerAndVisitSnapshots() async throws {
        guard let path = ProcessInfo.processInfo.environment["MAJORANA_MODEL_DIR"] else {
            throw XCTSkip("Set MAJORANA_MODEL_DIR to the pinned Majorana 1 bundle")
        }
        let dir = URL(fileURLWithPath: path)
        guard Majorana.recognizes(dir) else { return XCTFail("Unexpected Majorana artifact") }
        let weights = try MajoranaWeights(mapped(dir.appendingPathComponent(Majorana.file).path))
        try checkSingleRowProducts(weights)
        try checkDensePrefill(weights)
        try checkRoutedPrefill(weights)
        let tokenizer = try await weights.directory.loadTokenizer(#huggingFaceTokenizerLoader())
        let ids = try tokenizer.applyChatTemplate(messages: [
            ["role": "user", "content": "What is 17 + 25? Reply with the number only."]
        ], tools: nil, additionalContext: nil)
        XCTAssertEqual(ids, prompt)
        XCTAssertEqual(tokenizer.eosTokenId, 200006)
        let model = try MajoranaModel(weights)
        let policy: any AlignedVisitPrefixModel = model
        XCTAssertEqual(policy.alignedVisitPrefixLength, 512)
        XCTAssertEqual(policy.extendedVisitPrefixLimit, 2048)
        let visits = model.newCache(parameters: nil)
        XCTAssertEqual(Set(visits.map { ObjectIdentifier($0 as AnyObject) }).count, 48)
        func forward(_ tokens: [Int], _ cache: [KVCache]) -> MLXArray {
            let logits = model(MLXArray(tokens.map(Int32.init)).reshaped(1,-1), cache: cache)
            eval(logits)
            return logits
        }
        let direct = forward(ids, model.newCache(parameters: nil))
        XCTAssertEqual(direct.shape, [1,1,200058])
        XCTAssertEqual(argMax(direct).item(Int.self), tokenizer.convertTokenToId("<|message_model|>"))
        _ = forward(Array(ids.prefix(16)), visits)
        let snapshot = visits.map { $0.copy() }
        XCTAssertTrue(snapshot.allSatisfy { $0.offset == 16 && $0.state.count == 6 })
        let suffix = Array(ids.dropFirst(16))
        let branched = forward(suffix, visits)
        XCTAssertTrue(snapshot.allSatisfy { $0.offset == 16 })
        let restored = forward(suffix, snapshot)
        XCTAssertEqual(abs(restored - branched).max().item(Float.self), 0)
        XCTAssertEqual(argMax(branched).item(Int.self), argMax(direct).item(Int.self))
        XCTAssertTrue(visits.allSatisfy { $0.offset == ids.count })
    }
}
