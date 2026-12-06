// Standalone research target. No server API or sampling: both arms consume identical IDs.
import Foundation
import MLX
import MLXLLM
import MLXLMCommon

struct Fixture: Decodable { let prompt: [Int32]; let forced: [Int32] }
struct BadInput: Error {}

func run() throws {
    let args = CommandLine.arguments
    guard args.count == 5 else { throw BadInput() }
    let modelDir = URL(fileURLWithPath: args[1]), spill = URL(fileURLWithPath: args[3])
    let data = try Data(contentsOf: modelDir.appendingPathComponent("config.json"))
    let f = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: URL(fileURLWithPath: args[2])))
    guard [36892, 49053].contains(f.prompt.count), (8...48).contains(f.forced.count),
          (f.prompt + f.forced).allSatisfy({ (0..<200058).contains($0) }),
          try FileManager.default.contentsOfDirectory(atPath: spill.path).isEmpty,
          !FileManager.default.fileExists(atPath: args[4]) else { throw BadInput() }
    Memory.cacheLimit = 128 << 20; Memory.memoryLimit = 24_051_816_857
    let cfg = try JSONDecoder().decode(Inkling2LoopConfiguration.self, from: data)
    let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
    let model = Inkling2LoopModel(cfg)
    try loadWeights(modelDirectory: modelDir, model: model, perLayerQuantization: base.perLayerQuantization)
    eval(model); model.setDefaultActiveKVSpillColdPageBudget(24)
    guard model.vocabularySize == 200058, model.activeKVSpillColdPageBudget == 24 else { throw BadInput() }
    let cache = try model.newSpillCache(parameters: nil, directory: spill, pageTokens: 1024, byteLimit: 2 << 30)
    func forward(_ ids: ArraySlice<Int32>) throws -> MLXArray {
        let t = MLXArray(Array(ids), [1, ids.count])
        let last = try model.generationForward(.init(tokens: t), cache: cache, state: nil).logits[0, -1].asType(.float32)
        eval(last); return last
    }
    var rows = [MLXArray]()
    for i in stride(from: 0, to: f.prompt.count, by: 128) {
        let end = min(i+128, f.prompt.count); let last = try forward(f.prompt[i..<end])
        if end == f.prompt.count { rows.append(last) }
    }
    for i in f.forced.indices { rows.append(try forward(f.forced[i...i])) }
    let logits = stacked(rows)
    guard cache.count == 48, cache.allSatisfy({ $0.offset == f.prompt.count + f.forced.count }),
          logits.shape == [f.forced.count + 1, 200058], all(isFinite(logits)).item(Bool.self) else { throw BadInput() }
    try save(arrays: ["logits": logits, "forced": MLXArray(f.forced)], url: URL(fileURLWithPath: args[4]))
}
try Device.withDefaultDevice(.gpu) { try run() }
