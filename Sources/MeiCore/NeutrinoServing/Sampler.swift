import Foundation

struct NeutrinoSampler {
  private let temperature: Double
  private let topP: Double
  private let topK: Int
  private let minP: Double
  private let repetition: Double
  private let presence: Double
  private let frequency: Double
  private var state: UInt64

  init(temperature: Double, topP: Double?, topK: Int?, minP: Double?, repetitionPenalty: Double?,
       presencePenalty: Double?, frequencyPenalty: Double?, seed: UInt64?) throws {
    self.temperature = temperature
    self.topP = topP ?? 1
    self.topK = topK ?? 0
    self.minP = minP ?? 0
    repetition = repetitionPenalty ?? 1
    presence = presencePenalty ?? 0
    frequency = frequencyPenalty ?? 0
    state = seed ?? UInt64.random(in: .min ... .max)
    guard temperature.isFinite, temperature >= 0, (0...1).contains(self.topP),
          (0...1).contains(self.minP), self.topK >= 0, repetition.isFinite, repetition > 0,
          (-2...2).contains(presence), (-2...2).contains(frequency)
    else { throw ConfigError.invalidValue("Invalid Neutrino-2 sampling parameters") }
  }

  mutating func sample(_ logits: [Float], history: [Int]) throws -> Int {
    guard !logits.isEmpty else { throw EngineError.generationFailed("No logits") }
    var scores = logits
    if repetition != 1 || presence != 0 || frequency != 0 {
      var counts = [Int: Int]()
      for id in history.suffix(20) where scores.indices.contains(id) { counts[id, default: 0] += 1 }
      for (id, count) in counts {
        let v = Double(scores[id])
        scores[id] = Float((v < 0 ? v * repetition : v / repetition) - presence - frequency * Double(count))
        guard scores[id].isFinite else { throw EngineError.generationFailed("Invalid penalized score") }
      }
    }
    var best = 0
    for i in scores.indices where scores[i] > scores[best] { best = i }
    if temperature == 0 || topK == 1 || topP == 0 { return best }
    // Sort only candidates surviving the minimum relative probability.
    let peak = Double(scores[best])
    let cutoff = minP > 0 ? peak + temperature * log(minP) : -.infinity
    var candidates = scores.indices.filter { Double(scores[$0]) >= cutoff }
    candidates.sort { scores[$0] == scores[$1] ? $0 < $1 : scores[$0] > scores[$1] }
    let n = topK == 0 ? candidates.count : min(topK, candidates.count)
    var total = 0.0
    let cumulative = candidates.prefix(n).map { id in
      total += exp((Double(scores[id]) - peak) / temperature)
      return total
    }
    let end = cumulative.firstIndex { $0 >= total * topP } ?? (n - 1)
    // SplitMix64 for repeatable per-request sampling, including seed zero.
    state &+= 0x9e3779b97f4a7c15
    var z = state
    z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
    z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
    let draw = Double((z ^ (z >> 31)) >> 11) * 0x1p-53 * cumulative[end]
    return candidates[cumulative.firstIndex { $0 > draw } ?? end]
  }
}
