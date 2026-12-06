let samples: [(Float, Float)] = [
    (-1, 1), (-0.9, -0.8), (0.008, 0.1), (0, 0),
    (-Float.leastNonzeroMagnitude, Float.leastNonzeroMagnitude),
    (-100_000, 99_999),
]
for (lo, hi) in samples {
    let code = OutwardInt8Bounds(lower: [lo], upper: [hi])!
    precondition(code.component(0, positive: false) <= lo)
    precondition(code.component(0, positive: true) >= hi)
    precondition(code.payloadBytes == 6)
}
precondition(OutwardInt8Bounds(lower: [.nan], upper: [1]) == nil)
precondition(OutwardInt8Bounds(lower: [1], upper: [0]) == nil)
precondition(OutwardInt8Bounds(lower: [], upper: []) == nil)
precondition(OutwardInt8Bounds(lower: [0], upper: [1, 2]) == nil)
print("10 outward-summary fixtures passed")
