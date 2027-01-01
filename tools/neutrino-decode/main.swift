import Foundation
import Metal

// Isolated decode benchmark. The caller owns the GPU reservation and supplies
// the checkpoint. Do not include startup, reference comparisons or I/O in timing.
guard let path = ProcessInfo.processInfo.environment["MEI_NEUTRINO_WEIGHTS"],
      let device = MTLCreateSystemDefaultDevice() else {
  throw NeutrinoFormatError("Set MEI_NEUTRINO_WEIGHTS on a Metal 4 Mac")
}
let tokens = CommandLine.arguments.dropFirst().compactMap { Int($0) }
guard tokens.count == CommandLine.arguments.count - 1, tokens.count <= 8192,
      tokens.allSatisfy({ (0..<200058).contains($0) }), tokens.count != 1 else {
  throw NeutrinoFormatError("Pass 2 to 8192 valid token IDs, or omit them for the fixed 32-step probe")
}
let inputs = tokens.isEmpty ? Array(repeating: [42,314,220,1234,890,15,104,121], count: 4).flatMap { $0 } : tokens
let weights = try NeutrinoWeights(NeutrinoContainer(url: URL(fileURLWithPath: path)))
let expandCore = ProcessInfo.processInfo.environment["MEI_NEUTRINO_EXPAND_CORE"] == "1"
let forward = try NeutrinoDecodeGraph(model: weights, device: device, expandCore: expandCore)
var warm = 0.0
print("step,input,ms,prediction,score")
for (index, token) in inputs.enumerated() {
  let start = DispatchTime.now().uptimeNanoseconds
  let scores = try forward.step(token)
  let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
  if index > 0 { warm += ms }
  guard let top = scores.indices.max(by: { scores[$0] < scores[$1] }) else {
    throw NeutrinoFormatError("Empty logits")
  }
  print("\(index),\(token),\(ms),\(top),\(scores[top])")
}
let summary = "Warm steps \(inputs.count - 1), tokens/s \(1000 * Double(inputs.count - 1) / warm)\n"
FileHandle.standardError.write(Data(summary.utf8))
