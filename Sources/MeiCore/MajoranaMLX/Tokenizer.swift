import Foundation
import MLXLMCommon

extension Majorana {
  static func load(
    _ directory: URL, format: Format, loader: any TokenizerLoader
  ) async throws -> (MajoranaWeights, any Tokenizer) {
    let directory = directory.resolvingSymlinksInPath()
    try format.validateSelection(in: directory)
    let weights: MajoranaWeights
    let tokenizer: any Tokenizer
    if format == .native {
      weights = try MajoranaWeights(MajoranaBundle.open(directory), native: true)
      tokenizer = try await loader.load(from: directory)
    } else {
      weights = try MajoranaWeights(mapped(directory.appendingPathComponent(file).path))
      tokenizer = try await weights.directory.loadTokenizer(loader)
    }
    return (weights, tokenizer)
  }

  static func container(
    _ directory: URL, format: Format, loader: any TokenizerLoader,
    configuration: ModelConfiguration
  ) async throws -> ModelContainer {
    let (weights, tokenizer) = try await load(directory, format: format, loader: loader)
    var configuration = configuration
    configuration.eosTokenIds = [200006]
    let model = try MajoranaModel(weights)
    return ModelContainer(
      context: ModelContext(
        configuration: configuration, model: model,
        processor: StandInUserInputProcessor(), tokenizer: tokenizer))
  }
}

extension Directory {
  /// Materialize a private, short-lived view for the same eager loader as other
  /// models. Vocabulary, merge order and chat template all come from the GGUF.
  func loadTokenizer(_ loader: any TokenizerLoader) async throws -> any Tokenizer {
    let fm = FileManager.default
    let dir = fm.temporaryDirectory.appendingPathComponent("mei-majorana-" + UUID().uuidString)
    try fm.createDirectory(
      at: dir, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    defer { try? fm.removeItem(at: dir) }
    try require(
      tokens.count == 200058 && tokens[200006] == "<|content_model_end_sampling|>"
        && merges.count == 424413 && !template.isEmpty, "Invalid Majorana tokenizer")
    let added: [[String: Any]] = (199998..<tokens.count).map { id in
      [
        "id": id, "content": tokens[id], "single_word": false, "lstrip": false,
        "rstrip": false, "normalized": false, "special": true,
      ]
    }
    let split: [String: Any] = [
      "type": "Split", "behavior": "Isolated", "invert": false,
      "pattern": [
        "Regex":
          #"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
      ],
    ]
    let byte: [String: Any] = [
      "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false,
    ]
    let tokenizer: [String: Any] = [
      "version": "1.0", "added_tokens": added,
      "pre_tokenizer": ["type": "Sequence", "pretokenizers": [split, byte]] as [String: Any],
      "decoder": [
        "type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true,
      ] as [String: Any],
      "model": [
        "type": "BPE",
        "vocab": Dictionary(
          uniqueKeysWithValues: tokens.prefix(199998).enumerated().map { ($1, $0) }),
        "merges": merges,
      ] as [String: Any],
    ]
    let config: [String: Any] = [
      "tokenizer_class": "PreTrainedTokenizerFast",
      "eos_token": tokens[200006], "pad_token": tokens[199999],
      "clean_up_tokenization_spaces": false,
      "added_tokens_decoder": Dictionary(
        uniqueKeysWithValues: added.enumerated().map { (String($0 + 199998), $1) }),
      "chat_template": template,
    ]
    try JSONSerialization.data(withJSONObject: tokenizer).write(
      to: dir.appendingPathComponent("tokenizer.json"))
    try JSONSerialization.data(withJSONObject: config).write(
      to: dir.appendingPathComponent("tokenizer_config.json"))
    try template.write(
      to: dir.appendingPathComponent("chat_template.jinja"), atomically: true, encoding: .utf8)
    return try await loader.load(from: dir)
  }
}
