import Foundation

/// Parse control IDs before decoding text. Never send partial tool payloads
/// or private reasoning on the assistant content channel.
struct NeutrinoChannels {
  enum Channel { case header, text, reasoning, tool, between, raw }
  var channel: Channel
  let allowed: Set<String>
  let stops: [String]
  var run = GenerationRun()
  private var pending = ""
  private var name = ""
  private var arguments = ""

  init(channel: Channel, allowed: Set<String>, stops: [String]) {
    self.channel = channel
    self.allowed = allowed
    self.stops = stops.filter { !$0.isEmpty }
  }

  mutating func text(_ piece: String, emit: Engine.EventSink?) throws -> Bool {
    switch channel {
    case .header: name += piece
    case .tool: arguments += piece
    case .reasoning:
      run.reasoning += piece
      try emit?(.reasoning(piece))
    case .between:
      if !piece.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { throw malformed }
    case .text, .raw:
      pending += piece
      if let end = stops.compactMap({ pending.range(of: $0)?.lowerBound }).min() {
        pending = String(pending[..<end])
        try flush(emit)
        return true
      }
      let hold = stops.map { stop -> Int in
        let n = min(pending.count, stop.count - 1)
        return stride(from: n, through: 1, by: -1).first { pending.hasSuffix(stop.prefix($0)) } ?? 0
      }.max() ?? 0
      let visible = String(pending.dropLast(hold))
      pending = String(pending.suffix(hold))
      if !visible.isEmpty { run.text += visible; try emit?(.chunk(visible)) }
    }
    return false
  }

  private var malformed: EngineError { .generationFailed("Malformed Neutrino-2 response channel") }

  mutating func flush(_ emit: Engine.EventSink?) throws {
    if !pending.isEmpty {
      run.text += pending
      try emit?(.chunk(pending))
      pending = ""
    }
  }

  mutating func control(_ id: Int, emit: Engine.EventSink?) throws -> Bool {
    try flush(emit)
    if id == 200006 || id == 199999 {
      guard channel != .tool else { throw malformed }
      return true
    }
    switch id {
    case 200001:
      guard channel == .between || (channel == .header && name.isEmpty) else { throw malformed }
      channel = .header
    case 200004, 200008:
      guard channel == .header && name.isEmpty else { throw malformed }
      channel = id == 200004 ? .text : .reasoning
    case 200049:
      guard channel == .header && allowed.contains(name) else { throw malformed }
      channel = .tool
    case 200010:
      if channel == .tool {
        guard let object = try? JSONSerialization.jsonObject(with: Data(arguments.utf8)) as? [String: Any],
              object["name"] as? String == name, let args = object["args"] as? [String: Any]
        else { throw malformed }
        let bytes = try JSONSerialization.data(withJSONObject: args, options: [.sortedKeys, .withoutEscapingSlashes])
        let call = GenerationRun.ToolCallEmitting(
          id: "call_" + UUID().uuidString, name: name, argumentsJSON: String(decoding: bytes, as: UTF8.self))
        try emit?(.toolCall(index: run.toolCalls.count, call: call))
        run.toolCalls.append(call)
      } else if channel != .text && channel != .reasoning { throw malformed }
      arguments = ""
      name = ""
      channel = .between
    default: throw malformed
    }
    return false
  }
}
