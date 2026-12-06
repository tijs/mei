import Foundation
import MLX

Device.withDefaultDevice(.gpu) {
    Memory.cacheLimit = 64 << 20
    Memory.memoryLimit = 2 << 30
    for layer in [6, 20] {
        let arrays = try! loadArrays(url: URL(fileURLWithPath: "layer-\(layer).safetensors"))
        let mode: QuantizationMode = layer == 6 ? .nvfp4 : .mxfp8
        let bits = layer == 6 ? 4 : 8
        let group = layer == 6 ? 16 : 32
        for (name, inner) in [("gate", 2304), ("down", 1152)] {
            let weight = arrays[name + ".weight"]!
            let scales = arrays[name + ".scales"]!
            let outer = arrays[name + ".weight_scale_2"]
            precondition(weight.dim(0) == 128)
            // Decode in FP32, apply the per-expert scale before output rounding.
            var dense = dequantized(weight[0..<16], scales: scales[0..<16], biases: nil,
                groupSize: group, bits: bits, mode: mode, dtype: .float32)
            if let outer { dense = dense * outer[0..<16].reshaped(16, 1, 1) }
            dense = dense.swappedAxes(-1, -2)
            eval(dense)
            for width in 1...8 {
                let indices = MLXArray((0..<(width * 8)).map {
                    UInt32((5 * ($0 / 8) + 3 * ($0 % 8)) % 16)
                }).reshaped(1, width, 8)
                let input = MLXArray((0..<(width * inner)).map {
                    Float(sin(Double($0) * 0.013) * 0.25)
                }).reshaped(1, width, 1, 1, inner).asType(.bfloat16)
                let global = outer.map { $0 * 2688 }
                let compactWeight = weight[0..<16]
                let compactScales = scales[0..<16]
                let compactGlobal = global.map { $0[0..<16] }
                func run(_ sorted: Bool, compact: Bool = false) -> MLXArray {
                    // Match gatherSort/scatterUnsort for eight routes.
                    let flatIndices = indices.flattened()
                    let order = sorted ? argSort(flatIndices) : nil
                    let x = order.map {
                        input.flattened(start: 0, end: -3)[rightShift($0, MLXArray(UInt32(3)).asType($0.dtype))]
                    } ?? input
                    let selected = order.map { flatIndices[$0] } ?? indices
                    let result = gatherQuantizedMM(x, compact ? compactWeight : weight,
                        scales: compact ? compactScales : scales, biases: nil,
                        rhsIndices: selected, transpose: true, groupSize: group,
                        bits: bits, mode: mode, globalScale: compact ? compactGlobal : global, sortedIndices: sorted)
                    if let order { return unflatten(result[argSort(order)], axis: 0, shape: indices.shape) }
                    return result
                }
                let reference = gatherMM(input.asType(.float32), dense, rhsIndices: indices)
                    .asType(.bfloat16).asType(.float32)
                let baseline = run(false).asType(.float32)
                let candidate = run(true).asType(.float32)
                let compact = run(true, compact: true).asType(.float32)
                precondition(baseline.shape == reference.shape && candidate.shape == reference.shape)
                let magnitude = maximum(abs(reference), MLXArray(Float(0.125)))
                let error = max(abs(baseline - reference) / magnitude).item(Float.self)
                let delta = max(abs(candidate - baseline) / magnitude).item(Float.self)
                let compactDelta = max(abs(compact - baseline) / magnitude).item(Float.self)
                let finite = [baseline, candidate, compact, reference].allSatisfy {
                    all(isFinite($0)).item(Bool.self)
                }
                var samples = [[Double](), [Double]()]
                for iteration in 0..<24 {
                    for arm in [iteration % 2, 1 - iteration % 2] {
                        let start = DispatchTime.now()
                        eval(run(arm == 1))
                        let elapsed = DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds
                        if iteration >= 4 { samples[arm].append(Double(elapsed) / 1000) }
                    }
                }
                print("\(layer),\(name),\(width),\(finite),\(error),\(delta),\(compactDelta),\(samples[0].sorted()[10]),\(samples[1].sorted()[10])")
            }
        }
    }
}
