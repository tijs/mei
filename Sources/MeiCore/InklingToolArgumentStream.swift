import Foundation

/// Streams authored argument bytes for text-only tools. Numeric schemas keep
/// the completed-call path because their arguments may require schema coercion.
/// A partial call is never a completed call: finish validates the whole parsed
/// invocation before the engine can emit its successful terminal frame.
struct InklingToolArgumentStream {
    private let eligibleNames: Set<String>
    private enum Phase { case marker, name, header, object, keyStart, key, colon, value, skipString, comma, args, done, ignored }
    private static let marker = Array("<|message_model|>".utf8)
    private static let header = Array("<|content_invoke_tool_json|>".utf8)
    private var phase = Phase.marker
    private var offset = 0
    private var scratch: [UInt8] = []
    private var escaped = false, inString = false, isArgs = false
    private var depth = 0
    private var recipient = ""
    private var streamedID: String?
    private var argumentBytes: [UInt8] = []

    init(tools: [MeiJSONValue]?) {
        eligibleNames = Set((tools ?? []).compactMap { tool in
            guard case .object(let object) = tool,
                case .object(let function)? = object["function"],
                case .string(let name)? = function["name"],
                case .object(let schema)? = function["parameters"],
                case .bool(false)? = schema["additionalProperties"],
                case .object(let properties)? = schema["properties"],
                properties.values.allSatisfy({ property in
                    guard case .object(let value) = property else { return false }
                    return value["type"] == .string("string")
                })
            else { return nil }
            return name
        })
    }

    mutating func feed(_ text: String, index: Int) -> SSEChatChunk.DeltaToolCall? {
        guard !eligibleNames.isEmpty, phase != .done, phase != .ignored else { return nil }
        let start = argumentBytes.count
        for byte in text.utf8 {
            switch phase {
            case .marker, .header:
                let expected = phase == .marker ? Self.marker : Self.header
                guard expected[offset] == byte else { phase = .ignored; break }
                offset += 1
                if offset == expected.count { phase = phase == .marker ? .name : .object; offset = 0 }
            case .name:
                if byte == 60 { // '<' begins the header
                    recipient = String(decoding: scratch, as: UTF8.self); scratch.removeAll()
                    phase = eligibleNames.contains(recipient) ? .header : .ignored; offset = 1
                } else { scratch.append(byte) }
            case .object, .keyStart, .colon, .value, .comma:
                if byte == 32 || byte == 10 || byte == 13 || byte == 9 { continue }
                switch (phase, byte) {
                case (.object, 123): phase = .keyStart
                case (.keyStart, 34): scratch = [34]; escaped = false; phase = .key
                case (.colon, 58): phase = .value
                case (.value, 123) where isArgs:
                    argumentBytes.append(byte); depth = 1; inString = false; escaped = false; phase = .args
                case (.value, 34) where !isArgs: escaped = false; phase = .skipString
                case (.comma, 44): phase = .keyStart
                default: phase = .ignored
                }
            case .key, .skipString:
                if phase == .key { scratch.append(byte) }
                if escaped { escaped = false }
                else if byte == 92 { escaped = true }
                else if byte == 34 {
                    if phase == .key {
                        isArgs = (try? JSONDecoder().decode(String.self, from: Data(scratch))) == "args"
                        scratch.removeAll(); phase = .colon
                    } else { phase = .comma }
                }
            case .args:
                argumentBytes.append(byte)
                if inString {
                    if escaped { escaped = false }
                    else if byte == 92 { escaped = true }
                    else if byte == 34 { inString = false }
                } else if byte == 34 { inString = true }
                else if byte == 123 { depth += 1 }
                else if byte == 125 { depth -= 1; if depth == 0 { phase = .done } }
            case .done, .ignored: break
            }
        }
        guard argumentBytes.count > start else { return nil }
        let first = streamedID == nil
        if first { streamedID = "call_" + UUID().uuidString.lowercased() }
        return .init(index: index, id: first ? streamedID : nil, type: first ? "function" : nil,
                     function: .init(name: first ? recipient : nil,
                                     arguments: String(decoding: argumentBytes[start...], as: UTF8.self)))
    }

    enum StreamError: Error { case completedCallMismatch }

    mutating func finish(name: String, argumentsJSON: String) throws -> String? {
        defer {
            phase = .marker; offset = 0; scratch.removeAll(); argumentBytes.removeAll()
            recipient = ""; streamedID = nil
        }
        guard let streamedID else { return nil }
        guard phase == .done, recipient == name,
              let streamed = MeiJSONValue.parseObject(from: String(decoding: argumentBytes, as: UTF8.self)),
              let completed = MeiJSONValue.parseObject(from: argumentsJSON), streamed == completed
        else { throw StreamError.completedCallMismatch }
        return streamedID
    }
}
