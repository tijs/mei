/// Symmetric signed codes, with a separate Float scale per page.
/// The final comparison uses the same Float multiplication as scoring.
struct OutwardInt8Bounds {
    let lower: [Int8]
    let upper: [Int8]
    let scale: Float

    init?(lower: [Float], upper: [Float]) {
        guard lower.count == upper.count, !lower.isEmpty else { return nil }
        var maximum: Float = 0
        for (lo, hi) in zip(lower, upper) {
            guard lo.isFinite, hi.isFinite, lo <= hi else { return nil }
            maximum = max(maximum, abs(lo), abs(hi))
        }
        let step = max(Float.leastNonzeroMagnitude, (maximum / 127).nextUp)
        guard (127 * step).isFinite else { return nil }
        scale = step
        self.lower = lower.map {
            var code = Int(($0 / step).rounded(.down))
            while Float(code) * step > $0 { code -= 1 }
            return Int8(code)
        }
        self.upper = upper.map {
            var code = Int(($0 / step).rounded(.up))
            while Float(code) * step < $0 { code += 1 }
            return Int8(code)
        }
    }

    var payloadBytes: Int { lower.count + upper.count + MemoryLayout<Float>.size }

    func component(_ index: Int, positive: Bool) -> Float {
        Float(positive ? upper[index] : lower[index]) * scale
    }
}
