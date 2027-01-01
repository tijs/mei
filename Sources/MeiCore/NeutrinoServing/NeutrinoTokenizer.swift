import CryptoKit
import Foundation
import VMLXTokenizers

enum NeutrinoTokenizer {
  static func load(_ directory: URL) async throws -> any VMLXTokenizers.Tokenizer {
    let fm = FileManager.default
    let temp = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(at: temp, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    defer { try? fm.removeItem(at: temp) }
    // Only the pinned files are visible to the loader. Never execute a template
    // from a neighboring tokenizer_config.json or modify the user's bundle.
    for (name, digest) in [
      ("tokenizer.json", "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"),
      ("chat_template.jinja", "49a498565f6e2b8c8a168380b581dbbc65aac52d18413abaa33942b887374dc6"),
    ] {
      let data = try Data(contentsOf: directory.appendingPathComponent(name))
      guard SHA256.hash(data: data).map({ String(format: "%02x", $0) }).joined() == digest else {
        throw ConfigError.invalidValue("Neutrino-2 checksum mismatch for \(name)")
      }
      try data.write(to: temp.appendingPathComponent(name))
    }
    let config: [String: Any] = [
      "tokenizer_class": "PreTrainedTokenizerFast",
      "eos_token": "<|content_model_end_sampling|>", "pad_token": "<|endoftext|>",
      "clean_up_tokenization_spaces": false,
    ]
    try JSONSerialization.data(withJSONObject: config).write(to: temp.appendingPathComponent("tokenizer_config.json"))
    let tokenizer = try await VMLXTokenizers.AutoTokenizer.from(modelFolder: temp)
    guard tokenizer.encode(text: "<|message_model|><|content_text|>", addSpecialTokens: false) == [200001, 200004]
    else { throw ConfigError.invalidValue("Invalid Neutrino-2 tokenizer") }
    return tokenizer
  }
}
