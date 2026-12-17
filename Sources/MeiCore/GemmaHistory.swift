import CryptoKit
import Foundation
import MLXLMCommon

/// The pinned Gemma template walks every prior position to find the last
/// non-tool speaker on every turn. Carry that role in the existing namespace.
/// Tool messages skip the entire block, so they cannot overwrite the role.
struct GemmaHistory: TokenizerLoader {
    let base: any TokenizerLoader

    static func linearized(_ data: Data) -> String? {
        guard SHA256.hash(data: data).map({ String(format: "%02x", $0) }).joined() == GemmaProfile.templateHash,
              var text = String(data: data, encoding: .utf8),
              let start = text.range(of: "    {%- set prev_nt = namespace"),
              let end = text.range(of: "    {%- if not continue_same_model_turn", range: start.upperBound..<text.endIndex)
        else { return nil }
        text.replaceSubrange(start.lowerBound..<end.lowerBound, with: """
            {%- set continue_same_model_turn = (role == 'model' and ns.prior == 'assistant') -%}
            {%- set ns.prior = message['role'] -%}

        """)
        // Tool results belong to a call only while their roles are consecutive.
        // The original loop sets a flag at the first other role and then walks
        // the entire remaining conversation without emitting anything.
        guard let scan = text.range(of: "                {%- set ns_tool_scan = namespace"),
              let body = text.range(of: "                    {%- else -%}", range: scan.upperBound..<text.endIndex)
        else { return nil }
        text.replaceSubrange(scan.lowerBound..<body.lowerBound, with: """
                        {%- for k in range(loop.index0 + 1, loop_messages | length) -%}
                            {%- if loop_messages[k]['role'] != 'tool' -%}
                                {%- break -%}

        """)
        return text.replacingOccurrences(of: "namespace(prev_message_type=None)",
                                        with: "namespace(prev_message_type=None, prior=None)")
    }

    func load(from directory: URL) async throws -> any Tokenizer {
        let path = directory.appendingPathComponent("chat_template.jinja")
        guard let file = try? FileHandle(forReadingFrom: path) else { return try await base.load(from: directory) }
        defer { try? file.close() }
        guard let data = try? file.read(upToCount: 256 << 10), let text = Self.linearized(data) else {
            return try await base.load(from: directory)
        }

        // Keep the upstream loader, including its vocabulary and schema handling.
        // It reads these files eagerly. Only this private template copy is new.
        let fm = FileManager.default
        let view = fm.temporaryDirectory.appendingPathComponent("mei-tokenizer-" + UUID().uuidString)
        do {
            try fm.createDirectory(at: view, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        } catch { return try await base.load(from: directory) }
        defer { try? fm.removeItem(at: view) }
        do {
            for name in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
                try fm.createSymbolicLink(at: view.appendingPathComponent(name),
                                          withDestinationURL: directory.appendingPathComponent(name))
            }
            try text.write(to: view.appendingPathComponent("chat_template.jinja"), atomically: false, encoding: .utf8)
            return try await base.load(from: view)
        } catch {
            try Task.checkCancellation()
            return try await base.load(from: directory)
        }
    }
}
