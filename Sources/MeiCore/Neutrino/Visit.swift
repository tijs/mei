import Foundation

/// A visit is one occurrence of a layer. Repeated passes share weights but
/// require independent histories. Value semantics allow transactional decode.
struct NeutrinoVisit {
  private struct Pair {
    let key, value: [Float16]
  }
  private var kv = [Pair]()
  private var history = [[Float]](repeating: [], count: 4)
  private(set) var position = 0
  var retained: Int { kv.count }

  mutating func convolve(_ x: [Float], taps: [Float], slot: Int,
                         dynamic: [Float]? = nil) throws -> [Float] {
    guard history.indices.contains(slot), taps.count == x.count * 4,
          dynamic == nil || (dynamic?.count == 32 && x.count == 1024) else {
      throw NeutrinoFormatError("Invalid convolution dimensions")
    }
    let width = x.count
    if history[slot].isEmpty { history[slot] = [Float](repeating: 0, count: 3 * width) }
    guard history[slot].count == 3 * width else { throw NeutrinoFormatError("Invalid history") }
    var y = x
    let scale = 1 / sqrt(Float(dynamic == nil ? 5 : 9))
    for i in x.indices {
      for t in 0..<4 {
        let v = t == 3 ? x[i] : history[slot][t * width + i]
        if let dynamic {
          // Dynamic global layers store taps newest-first in [4,1024].
          y[i] += v * taps[(3 - t) * width + i]
          y[i] += v * dynamic[(i / 128) * 4 + 3 - t]
        } else {
          y[i] += v * taps[i * 4 + t]
        }
      }
      y[i] *= scale
    }
    history[slot] = Array(history[slot].dropFirst(width)) + x
    return y
  }

  /// Reference attention, one causal token at a time. The sink has zero
  /// value, so it only contributes to the normalization denominator.
  mutating func attend(query: [Float], key: [Float], value: [Float], bias: [Float],
                       sink: [Float], local: Bool) throws -> [Float] {
    guard query.count == 3072, key.count == 1024, value.count == 1024,
          bias.count == 24 * 1024, sink.count == 24, position < 8192 else {
      throw NeutrinoFormatError("Invalid attention input or exhausted context")
    }
    kv.append(Pair(key: key.map(Float16.init), value: value.map(Float16.init)))
    if local && kv.count > 1024 { kv.removeFirst() }
    position += 1
    let q = query.map { Float(Float16($0)) }
    var output = [Float](repeating: 0, count: 3072)
    for head in 0..<24 {
      let qStart = head * 128
      let kStart = (head / 3) * 128
      var logits = [Float]()
      logits.reserveCapacity(kv.count + 1)
      for (distance, pair) in kv.reversed().enumerated() {
        var score: Float = 0
        for i in 0..<128 {
          score = score.addingProduct(q[qStart + i], Float(pair.key[kStart + i]))
        }
        let relative = distance < 1024 ? Float(Float16(bias[head * 1024 + distance])) : 0
        logits.append(score / sqrt(Float(128)) + relative)
      }
      logits.append(Float(Float16(sink[head])))
      let weights = try NeutrinoMath.softmax(logits)
      for (j, pair) in kv.reversed().enumerated() {
        for i in 0..<128 { output[qStart + i] += weights[j] * Float(pair.value[kStart + i]) }
      }
    }
    return output.map { Float(Float16($0)) }
  }
}

enum NeutrinoMath {
  static func softmax(_ scores: [Float]) throws -> [Float] {
    guard let peak = scores.max(), peak.isFinite else { throw NeutrinoFormatError("Invalid attention scores") }
    let e = scores.map { exp($0 - peak) }
    let total = e.reduce(0, +)
    guard total.isFinite, total > 0 else { throw NeutrinoFormatError("Invalid attention normalization") }
    return e.map { $0 / total }
  }

  static func normalize(_ vector: [Float], weight: [Float]? = nil) -> [Float] {
    let sum = vector.reduce(Float.zero) { $0.addingProduct($1, $1) }
    let scale = 1 / sqrt(sum / Float(vector.count) + 1e-6)
    return vector.indices.map { vector[$0] * scale * (weight?[$0] ?? 1) }
  }

  static func clip(_ x: [Float], width: Int, limit: Float) -> [Float] {
    var values = x
    for start in stride(from: 0, to: x.count, by: width) {
      let range = start..<(start + width)
      let norm = sqrt(x[range].reduce(Float.zero) { $0.addingProduct($1, $1) })
      if norm > limit {
        for i in range { values[i] *= limit / norm }
      }
    }
    return values
  }

  static func mix(_ states: [[Float]], query: ArraySlice<Float>) throws -> [Float] {
    let normalized = states.map { normalize($0) }
    let scores = normalized.map { row in
      zip(row, query).reduce(Float.zero) { $0.addingProduct($1.0, $1.1) } / 48
    }
    let weights = try softmax(scores)
    var output = [Float](repeating: 0, count: 2304)
    for (row, weight) in zip(normalized, weights) {
      for i in output.indices { output[i] += row[i] * weight }
    }
    return output
  }
}
