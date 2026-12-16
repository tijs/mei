import Foundation
import MLX
import MLXLLM
import MLXLMCommon

/// The pinned E4B model uses rotating state in every layer. Reuse an entire
/// native checkpoint, including the sliding layers' cursors, without needing
/// a paged layer or a disk tier. The owning Engine serializes all access.
struct GemmaPromptCache {
    static let step = 64
    static let ceiling = 320 << 20

    static func supports(_ config: ServerConfig, cpu: String, memory: UInt64) -> Bool {
        config.isGemma && config.contextCap == GemmaProfile.defaultContext
            && cpu == "Apple M1 Max" && memory >= 32 << 30
            && config.prefillStepSize == step && config.kvBits == nil && config.maxKVWindowSize == 0
            && config.maxActiveGenerations == 1 && config.memoryLimitBytes == 0
            && config.ssmAnchorBoundaryCount == 0 && !config.enableCompiledDecode
            && config.activeKVSpillDirectory == nil
    }

    static func hasRoom(_ headroom: ContextHeadroom) -> Bool {
        // Leave the entire 8K reservation, scratch space and another copy
        // available, even when the previous pair of conversations is live.
        headroom.pressure == 1 && (headroom.bytes ?? 0) >= 3 << 30
    }

    static func eligible(tokens: Int, raw: Bool, thinking: Bool, structured: Bool) -> Bool {
        !raw && !thinking && !structured && (768..<8192).contains(tokens)
    }

    /// The stock LLM prefill loop runs while remaining > step, so an exact
    /// multiple needs a full final chunk for logits, not an empty suffix.
    static func boundary(_ count: Int) -> Int { max(0, count - 1) / step * step }

    private struct Entry {
        let tokens: [Int]
        let cache: [any KVCache]
        let bytes: Int
        let tools: Bool
    }
    private var entries: [Entry] = []
    private var hits = 0
    private var misses = 0
    private var retained: Int { entries.reduce(0) { $0 + $1.bytes } }

    // Retain tool prompts only in the space left by ordinary chats.
    private var chatBytes: [Int] { entries.compactMap { $0.tools ? nil : $0.bytes } }

    static func canStoreTools(chatBytes: [Int], charge: Int, limit: Int) -> Bool {
        chatBytes.count < 2 && charge <= limit && chatBytes.reduce(0, +) <= limit - charge
    }

    var hasToolSlot: Bool { chatBytes.count < 2 }
    var isEmpty: Bool { entries.isEmpty }
    mutating func clear() { entries.removeAll() }

    func status(limit: Int) -> MeiCacheStatus {
        MeiCacheStatus(pagedEnabled: false, pagedHits: 0, pagedMisses: 0, pagedEvictions: 0,
            retainedBytes: retained, maxRetainedBytes: limit, promptSnapshotBytes: retained,
            alignedPrefixHits: hits, alignedPrefixMisses: misses, ssmHits: 0, ssmMisses: 0, isHybrid: false)
    }

    /// Move the matching state into the running request. Only the copy made
    /// before the reply can be used again. The active cache is never shared.
    mutating func prepare(_ input: LMInput, model: Gemma4TextModel, tokens: [Int],
                          cache: inout [any KVCache], limit: Int) throws -> (LMInput, Int) {
        let end = Self.boundary(tokens.count)
        let tools = input.toolSchemas != nil
        var restored = 0
        if let i = entries.indices.filter({
            let entry = entries[$0]
            return entry.tools == tools && entry.tokens.count <= end && tokens.starts(with: entry.tokens)
        })
            .max(by: { entries[$0].tokens.count < entries[$1].tokens.count }) {
            let item = entries.remove(at: i)
            restored = item.tokens.count
            cache = item.cache
            hits += 1
        } else {
            misses += 1
        }
        func suffix(_ from: Int) -> LMInput {
            let ids = Array(tokens.dropFirst(from))
            return LMInput(tokens: MLXArray(ids).expandedDimensions(axis: 0), tokenIds: ids, toolSchemas: input.toolSchemas)
        }
        if restored < end {
            let result = try model.prepare(restored == 0 ? input : suffix(restored), cache: cache, windowSize: Self.step)
            guard case .tokens(let remainder) = result, remainder.tokens.size == tokens.count - end else {
                throw EngineError.generationFailed("unexpected Gemma prompt remainder")
            }
        }
        guard cache.count == 24, cache.allSatisfy({ $0 is RotatingKVCache && $0.offset == end }) else {
            throw EngineError.generationFailed("unexpected Gemma cache geometry after prefill")
        }
        try Task.checkCancellation()
        let charge = cache.flatMap { $0.state }.reduce(0) { $0 + $1.nbytes } + end * MemoryLayout<Int>.stride
        if charge <= limit && Self.hasRoom(.sample(allocatorLimit: 0, observingOnly: true)) {
            if tools, !Self.canStoreTools(chatBytes: chatBytes, charge: charge, limit: limit) {
                return (suffix(end), restored)
            }
            while entries.count >= 2 || retained + charge > limit {
                entries.remove(at: entries.firstIndex(where: { $0.tools }) ?? 0)
            }
            let copy = try withError { () -> [any KVCache] in
                let layers = cache.map { $0.copy() }
                MLX.eval(layers)
                return layers
            }
            entries.append(Entry(tokens: Array(tokens.prefix(end)), cache: copy, bytes: charge, tools: tools))
        }
        return (suffix(end), restored)
    }
}
