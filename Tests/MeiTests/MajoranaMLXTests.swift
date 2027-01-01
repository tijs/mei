import Foundation
import MLX
import VMLXTokenizerBridge
import MLXLMCommon
import VMLXTokenizers
import XCTest
@testable import MeiCore

final class MajoranaMLXTests: XCTestCase {
    // Captured with the pinned Mach tokenizer, including its default effort.
    private let prompt = [200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010,
                          200000, 200004, 1775, 149884, 220, 68107, 196986, 220, 68105, 30, 164896,
                          149899, 149876, 150107, 150130, 13, 200010]

    func testSingleTokenRoutingPreservesOrderAndUnbiasedWeights() {
        for seed in 0..<32 {
            let values = (0..<128).map { Float(sin(Double($0 * 17 + seed * 37))) * 7 }
            let zero = [Float](repeating: 0, count: 128)
            let repeated = (0..<128).map { Float(($0 + seed) % 9) }
            let cases: [([Float], [Float])] = [
                (values, values.map { $0 / 131 }), (zero, zero), (repeated, zero),
                (values.map { $0 * 100 }, zero), (values.map { $0 / 10_000_000 }, zero),
                (values, Array(values.reversed())),
            ]
            for (input, offsets) in cases {
                let x = MLXArray(input).reshaped(1, 128)
                let bias = MLXArray(offsets)
                let scores = sigmoid(x)
                let ids = argPartition(-(scores + bias), kth: 7, axis: -1)[0..., 0..<8]
                    .asType(.uint32)
                let selected = takeAlong(scores, ids, axis: -1)
                let weights = selected * (8 / sum(selected, axis: -1, keepDims: true))
                let (actualIDs, actualWeights) = MajoranaRouting.singleToken(x, bias: bias)
                XCTAssertEqual(actualIDs.asArray(UInt32.self), ids.asArray(UInt32.self))
                XCTAssertEqual(actualWeights.asArray(Float.self).map { $0.bitPattern },
                               weights.asArray(Float.self).map { $0.bitPattern })
            }
        }
    }

    func testDecodeAttentionClipMatchesMLXBitForBit() {
        let cases: [([Int], Float)] = [
            ([1, 24, 128], 22.627417), ([1, 8, 1, 128], 22.627417), ([1, 24, 16], 8),
            ([2, 24, 128], 22.627417), ([1, 24, 16], 5),
        ]
        for (shape, limit) in cases {
            let width = shape.last!
            for seed in 0..<8 {
                var values = [Float]()
                for i in 0..<shape.reduce(1, *) {
                    let scale: Float = [0, 0.125, 2, 8][(i / width) % 4]
                    let phase = Double(i * 193 + seed * 31)
                    values.append(Float(sin(phase)) * scale)
                }
                let x = MLXArray(values).reshaped(shape)
                let norm = sqrt(sum(x * x, axis: -1, keepDims: true))
                let expected = x * (limit / maximum(norm, limit))
                let actual = MajoranaAttentionClip.apply(x, limit)
                XCTAssertEqual(actual.shape, shape)
                let lhs = actual.asArray(Float.self).map { $0.bitPattern }
                let rhs = expected.asArray(Float.self).map { $0.bitPattern }
                XCTAssertTrue(lhs == rhs, "Shape \(shape), limit \(limit), seed \(seed)")
            }
        }
    }

    // A one-row invocation uses the decode loop. Cross-check every column
    // against the grouped prefill loop, including each packed tile's wrap.
    private func checkSingleRowProducts(_ weights: MajoranaWeights) throws {
        let values = (0..<2304).map { Float(($0 * 71) % 509 - 254) / 255 }
        let row = MLXArray(values).reshaped(1, 2304)
        let batch = concatenated(Array(repeating: row, count: 8))
        for (name, bank) in [("blk.6.attn_q", nil), ("output", 0), ("output", 1), ("output", 2)] {
            let projection = try MajoranaProjection(weights, name, bank: bank)
            let reference = projection(batch)[0..<1]
            if let bank {
                let packed = try MajoranaProjection(weights, name, bank: bank, expandIndices: false)
                XCTAssertEqual(abs(projection(row) - packed(row)).max().item(Float.self), 0,
                               "Vocabulary scales must match in bank \(bank)")
            }
            XCTAssertEqual(abs(projection(row) - reference).max().item(Float.self), 0, name)
        }

        let gate = try MajoranaProjection(weights, "blk.6.ffn_gate_up_exps")
        let down = try MajoranaProjection(weights, "blk.6.ffn_down_exps")
        // This layer mixes descriptor kinds and bit widths. Exercise every
        // expert in both projections, with nonconsecutive IDs in each group.
        for first in stride(from: 0, to: 128, by: 8) {
            let choices = (first..<(first + 8)).map { UInt32(($0 * 37) % 128) }
            let ids = MLXArray(choices).reshaped(1, 8)
            let repeated = concatenated(Array(repeating: ids, count: 8))
            let pair = gate(row, ids)
            let grouped = gate(batch, repeated)
            XCTAssertEqual(abs(pair - grouped[0..<1]).max().item(Float.self), 0, "\(choices)")
            let reference = down(grouped[0..., 0..., 0..<1152], repeated)
            let g = pair[0..., 0..., 0..<1152]
            let u = pair[0..., 0..., 1152...]
            let act = (4 * tanh(g / 4) * sigmoid(g)) * (25 * tanh(u / 25))
            let fused = down(pair, ids, activatePair: true)
            let combined = gate.expertPair(row, ids: ids, runs: nil, down: down)
            XCTAssertEqual(abs(combined - fused).max().item(Float.self), 0)
            XCTAssertEqual(abs(fused - down(act, ids)).max().item(Float.self), 0)
            let actual = down(pair[0..., 0..., 0..<1152], ids)
            XCTAssertEqual(abs(actual - reference[0..<1]).max().item(Float.self), 0, "\(choices)")
        }
    }

    // Layer 9 also contains a raw expert. Compare all expert IDs so the
    // specialized decode grid exercises both raw and trellis products.
    private func checkMixedDecodeRows(_ weights: MajoranaWeights) throws {
        let down = try MajoranaProjection(weights, "blk.9.ffn_down_exps")
        let values = (0..<(8 * 1152)).map { Float(($0 * 41) % 251 - 125) / 125 }
        let row = MLXArray(values).reshaped(1, 8, 1152)
        let batch = concatenated(Array(repeating: row, count: 8))
        for first in stride(from: 0, to: 128, by: 8) {
            let ids = MLXArray((first..<(first + 8)).map(UInt32.init)).reshaped(1, 8)
            let repeated = concatenated(Array(repeating: ids, count: 8))
            let expected = down(batch, repeated)[0..<1]
            XCTAssertEqual(abs(down(row, ids) - expected).max().item(Float.self), 0, "group \(first)")
        }
    }

    // Adding one trailing row forces the general grid. Earlier rows must
    // match the four-output-row kernel, including tails of a 32-token batch.
    private func checkDensePrefill(_ weights: MajoranaWeights) throws {
        for (key, width) in [("attn_q", 2304), ("attn_output", 3072)] {
            let projection = try MajoranaProjection(weights, "blk.0." + key)
            let packed = try MajoranaProjection(weights, "blk.0." + key, expandIndices: false)
            for count in [8, 16, 24, 32, 40, 64, 72, 96, 120, 128, 256] {
                let values = (0..<((count + 1) * width)).map { Float(($0 * 71) % 509 - 254) / 255 }
                let input = MLXArray(values).reshaped(count + 1, width)
                let compact = projection(input[0..<count])
                let reference = packed(input)[0..<count]
                XCTAssertEqual(compact.shape, reference.shape)
                XCTAssertEqual(abs(compact - reference).max().item(Float.self), 0, "\(key), \(count) rows")
            }
        }
    }

    func testMatrixPrefillStartsAtThirdLoopPassAndRequiresFullChunk() {
        for visit in [0, 17, 29, 30, 41, 47] {
            for tokens in [32, 127, 128, 256, 511, 512] {
                let width = MajoranaProjection.expertRunWidth(tokens: tokens, visitIndex: visit)
                let expected = visit < 30 || tokens < 128
                    ? (tokens == 512 ? 8 : 7) : (tokens == 512 ? 24 : 16)
                XCTAssertEqual(width, expected, "visit \(visit), tokens \(tokens)")
            }
        }
    }

    func testRoutedPrefillCoversEverySlotAtMaximumBatch() throws {
        for (count, visit, width) in [(256, 29, 7), (512, 29, 8), (128, 30, 16),
                                      (256, 41, 16), (512, 46, 24)] {
            let choices = (0..<(count * 8)).map { UInt32($0 % 128) }
            let ids = MLXArray(choices).reshaped(count, 8)
            let runs = try XCTUnwrap(MajoranaProjection.expertRuns(ids, visitIndex: visit))
            XCTAssertEqual(runs.dim(1), width + 1)
            let words = runs.asArray(UInt32.self)
            let hits = choices.count / 128
            let groups = (hits + width - 1) / width
            var slots = [Int]()
            for row in 0..<runs.dim(0) {
                let start = row * (width + 1)
                let header = words[start]
                if row >= 128 * groups {
                    XCTAssertEqual(header, 0)
                    continue
                }
                let expert = row / groups
                let length = min(width, hits - (row % groups) * width)
                XCTAssertEqual(header, UInt32((expert << 8) | length))
                for j in 0..<length {
                    let slot = Int(words[start + 1 + j])
                    XCTAssertEqual(slot % 128, expert)
                    slots.append(slot)
                }
            }
            XCTAssertEqual(slots.sorted(), Array(choices.indices))
        }
    }

    private func checkRoutedPrefill(_ weights: MajoranaWeights) throws {
        let gate = try MajoranaProjection(weights, "blk.0.ffn_gate_up_exps")
        let down = try MajoranaProjection(weights, "blk.0.ffn_down_exps")
        for count in [8, 9, 15, 31, 32, 33, 35, 36, 37, 38, 39, 127, 128, 129, 255, 256, 257, 512, 513] {
            // Counts 36 through 39 leave one to four slots on the hot
            // experts, straddling the short-run kernel boundary.
            // Eight unique experts per row. Combine hot experts with sparse
            // ones to exercise runs crossing a seven-slot boundary.
            let choices = (0..<(count * 8)).map { i in
                UInt32(i % 8 < 4 ? i % 8 : 4 + (i * 37) % 124)
            }
            let ids = MLXArray(choices).reshaped(count, 8)
            let plan = MajoranaProjection.expertRuns(ids)
            guard (32...512).contains(count) else {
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
            let up = pair[0..., 0..., 1152...]
            let act = (4 * tanh(hidden / 4) * sigmoid(hidden)) * (25 * tanh(up / 25))
            let fused = down(packed, ids, runs: runs, activatePair: true)
            let combined = gate.expertPair(x, ids: ids, runs: runs, down: down)
            XCTAssertEqual(abs(combined - fused).max().item(Float.self), 0)
            XCTAssertEqual(abs(fused - down(act, ids)).max().item(Float.self), 0)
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

                // Switch from prefill to single-token updates while a
                // snapshot still owns the original three rows.
                let mixed = MajoranaVisit()
                _ = mixed.convolve(rows[0..<6], weight, 0, dynamic: factors?[0..<6])
                let saved = mixed.history[0]!
                let last = mixed.convolve(rows[6..<7], weight, 0, dynamic: factors?[6..<7])
                XCTAssertEqual(abs(last - expected[6..<7]).max().item(Float.self), 0)
                XCTAssertEqual(abs(saved - rows[3..<6]).max().item(Float.self), 0)
                XCTAssertEqual(abs(mixed.history[0]! - rows[4..<7]).max().item(Float.self), 0)
            }
        }
    }

    func testAttentionMaskAcrossLocalWindowAndSink() {
        for (n, count) in [(1, 1), (3, 1026), (1, 8192)] {
            let bias = MLXArray((0..<(n * 24 * 1024)).map { Float($0 % 2027) / 17 })
                .reshaped(n, 24, 1024)
            let sink = MLXArray((0..<(n * 24)).map { -Float($0 + 1) }).reshaped(n, 24)
            for local in [false, true] {
                let mask = MajoranaVisit.attentionMask(bias: bias, sink: sink, count: count, local: local)
                XCTAssertEqual(mask.shape, [1, 24, n, count + 1])
                XCTAssertEqual(mask.dtype, .float16)
                let values = mask.asArray(Float16.self)
                for head in 0..<24 {
                    for row in 0..<n {
                        let source = row * 24 + head
                        let start = (head * n + row) * (count + 1)
                        for col in 0..<count {
                            let distance = count - n + row - col
                            let expected: Float16
                            if distance < 0 || (local && distance >= 1024) { expected = -.infinity }
                            else if distance >= 1024 { expected = 0 }
                            else { expected = Float16(Float((source * 1024 + distance) % 2027) / 17) }
                            if values[start + col] != expected {
                                XCTFail("Incorrect mask at head \(head), row \(row), column \(col)")
                                return
                            }
                        }
                        XCTAssertEqual(values[start + count], -Float16(source + 1))
                    }
                }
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
        let (weights, tokenizer) = try await Majorana.load(dir, format: .init(directory: dir),
                                                          loader: huggingFaceTokenizerLoader())
        try checkSingleRowProducts(weights)
        try checkMixedDecodeRows(weights)
        try checkDensePrefill(weights)
        try checkRoutedPrefill(weights)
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
        // A single wider routing GEMM or attention step can change scores
        // while leaving the first few greedy tokens unchanged.
        let batch = (0..<512).map { ids[$0 % ids.count] }
        let reference = model.newCache(parameters: nil)
        let candidate = model.newCache(parameters: nil)
        for start in stride(from: 0, to: 384, by: 128) {
            _ = forward(Array(batch[start..<(start + 128)]), reference)
        }
        let expected = forward(Array(batch.suffix(128)), reference)
        let actual = forward(batch, candidate)
        XCTAssertEqual(abs(expected - actual).max().item(Float.self), 0)
        let before = reference.flatMap { $0.state }
        let after = candidate.flatMap { $0.state }
        XCTAssertEqual(before.count, after.count)
        let differences = zip(before, after).map { left, right in
            abs(left.asType(.float32) - right.asType(.float32)).max()
        }
        XCTAssertEqual(stacked(differences).max().item(Float.self), 0)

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

        // Queue two single-token steps without waiting for the first.
        // Every visit must retain the right KV and convolution history.
        let token = argMax(branched).item(Int.self)
        let first = forward([token], visits)
        let next = argMax(first).item(Int.self)
        let second = forward([next], visits)
        let queued = model(MLXArray([Int32(token)]).reshaped(1, 1), cache: snapshot)
        MLX.asyncEval([queued])
        let continued = forward([next], snapshot)
        XCTAssertEqual(abs(first - queued).max().item(Float.self), 0)
        XCTAssertEqual(abs(second - continued).max().item(Float.self), 0)
        XCTAssertTrue(snapshot.allSatisfy { $0.offset == ids.count + 2 && $0.state.count == 6 })
        let deltas = zip(visits.flatMap { $0.state }, snapshot.flatMap { $0.state }).map { a, b in
            abs(a.asType(.float32) - b.asType(.float32)).max()
        }
        XCTAssertEqual(stacked(deltas).max().item(Float.self), 0)
    }
}

final class MajoranaWindowStorageTests: XCTestCase {
    func testSnapshotChargesBackingButRestoresOnlyLiveRows() throws {
        try Device.withDefaultDevice(.cpu) {
            let visit = MajoranaVisit()
            visit.history = [1024, 1024, 2304, 2304].map { MLXArray.zeros([3, $0]) }
            func append(_ start: Int, to cache: MajoranaVisit) -> (MLXArray, MLXArray) {
                let rows = MLXArray(start..<(start + 128)).asType(.float16).reshaped(1, 1, 128, 1)
                let keys = broadcast(rows, to: [1, 8, 128, 128])
                return cache.append(keys, -keys, local: true)
            }
            for start in stride(from: 0, to: 1024, by: 128) {
                _ = append(start, to: visit)
                eval(visit.state)
            }
            let (keys, values) = append(1024, to: visit)
            let snapshot = try XCTUnwrap(visit.copy() as? MajoranaVisit)
            eval(snapshot.innerState())
            XCTAssertTrue(snapshot.innerState()[0] === keys)
            XCTAssertTrue(snapshot.innerState()[1] === values)
            XCTAssertEqual(snapshot.innerState()[0].dim(2), 1152)
            XCTAssertEqual(snapshot.state.count, 6)
            XCTAssertEqual(snapshot.state[0].dim(2), 1023)
            XCTAssertEqual(snapshot.state[0][0, 0, 0, 0].item(Float.self), 129)
            XCTAssertEqual(snapshot.state[1][0, 7, -1, 0].item(Float.self), -1151)
            let (continued, _) = append(1152, to: visit)
            XCTAssertEqual(snapshot.offset, 1152)
            let (restored, _) = append(1152, to: snapshot)
            XCTAssertTrue(continued.asArray(Float16.self) == restored.asArray(Float16.self))
            snapshot.state = []
            XCTAssertTrue(snapshot.innerState().isEmpty)
            XCTAssertEqual(visit.offset, 1280)
        }
    }
}

final class MajoranaSharedProjectionTests: XCTestCase {
    func testInputSharingExaminesOnlyInputSignsAcrossAllExperts() {
        var signs = [UInt8](repeating: 0, count: 432 * 256)
        func shared() -> Bool {
            MajoranaProjection.commonGateInput(signs, width: 2304, height: 1152)
        }
        signs[288] = 1
        XCTAssertTrue(shared())
        signs[255 * 432 + 287] = 1
        XCTAssertFalse(shared())
        signs.removeLast()
        XCTAssertFalse(shared())
    }

    func testGlobalAppendPreservesSnapshotAndAttentionSink() throws {
        try Device.withDefaultDevice(.cpu) {
            let visit = MajoranaVisit()
            visit.history = Array(repeating: MLXArray.zeros([3, 1024]), count: 4)
            func append(_ target: MajoranaVisit, _ n: Int, _ value: Float) -> MLXArray {
                let x = MLXArray.ones([1, 8, n, 128]) * value
                let (keys, values) = target.append(x, -x, local: false)
                XCTAssertEqual(keys.dim(2), target.offset + 1)
                XCTAssertEqual(values[0, 7, -2, 127].item(Float.self), -value)
                XCTAssertEqual(values[0, 7, -1, 127].item(Float.self), 0)
                return keys
            }
            _ = append(visit, 2048, 1)
            let previous = append(visit, 128, 2)
            let branch = try XCTUnwrap(visit.copy() as? MajoranaVisit)
            let first = append(visit, 1, 3)
            let second = append(branch, 1, 4)
            XCTAssertEqual(previous[0, 0, -1, 0].item(Float.self), 0)
            XCTAssertEqual(first[0, 0, -2, 0].item(Float.self), 3)
            XCTAssertEqual(second[0, 0, -2, 0].item(Float.self), 4)
            visit.state = branch.state
            visit.metaState = branch.metaState
            let restored = append(visit, 1, 5)
            XCTAssertEqual(restored[0, 0, -3, 0].item(Float.self), 4)
            XCTAssertEqual(restored[0, 0, -1, 0].item(Float.self), 0)
            XCTAssertEqual(branch.offset, 2177)
        }
    }
}
