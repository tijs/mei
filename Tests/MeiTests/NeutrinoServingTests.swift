import Foundation
import Testing
@testable import MeiCore

@Suite("Neutrino server")
struct NeutrinoServingTests {
  @Test func explicitLocalProfile() throws {
    let args = ["--model-dir", "/tmp/local-neutrino", "--enable-neutrino"]
    let config = try ResolvedServingPlan.parse(arguments: args).config
    #expect(config.servedModelID == "neutrino-2")
    #expect(config.contextCap == 8192)
    #expect(config.prefillStepSize == 1)
    #expect(!config.cacheReuse && !config.neutrinoExpandCore)
    #expect(try ResolvedServingPlan.parse(arguments: args + ["--neutrino-expand-core"]).config.neutrinoExpandCore)
    for extra in [["--max-active-generations", "2"], ["--context-cap", "8193"], ["--kv-bits", "8"],
                  ["--cache-reuse", "true"], ["--prefill-step-size", "2"]] {
      #expect(throws: ConfigError.self) { try ResolvedServingPlan.parse(arguments: args + extra) }
    }
    #expect(throws: ConfigError.self) {
      try ResolvedServingPlan.parse(arguments: ["--model-dir", "/tmp/other", "--neutrino-expand-core"])
    }
  }

  @Test func separateChannelsAndStop() throws {
    var stream = NeutrinoChannels(channel: .between, allowed: ["weather"], stops: ["DONE"])
    for token in [200001, 200008] { _ = try stream.control(token, emit: nil) }
    _ = try stream.text("private", emit: nil)
    for token in [200010, 200001, 200004] { _ = try stream.control(token, emit: nil) }
    let partial = try stream.text("visible DO", emit: nil)
    #expect(!partial)
    #expect(stream.run.text == "visible ")
    let stopped = try stream.text("NE hidden", emit: nil)
    #expect(stopped)
    #expect(stream.run.text == "visible ")
    #expect(stream.run.reasoning == "private")
  }

  @Test func validatedToolsOnly() throws {
    var stream = NeutrinoChannels(channel: .header, allowed: ["weather"], stops: [])
    _ = try stream.text("weather", emit: nil)
    _ = try stream.control(200049, emit: nil)
    var invalid = stream
    _ = try invalid.text(#"{"name":"other","args":{}}"#, emit: nil)
    #expect(throws: EngineError.self) { try invalid.control(200010, emit: nil) }
    _ = try stream.text(#"{"name":"weather","args":{"city":"Tokyo"}}"#, emit: nil)
    #expect(stream.run.toolCalls.isEmpty)
    _ = try stream.control(200010, emit: nil)
    #expect(stream.run.toolCalls.first?.argumentsJSON == #"{"city":"Tokyo"}"#)
    #expect(stream.run.text.isEmpty)
  }

  @available(macOS 26, *)
  @Test func toolSelection() throws {
    let choice = MeiJSONValue.object(["type": .string("function"),
      "function": .object(["name": .string("weather")])])
    let names = ["search", "weather"]
    #expect(try NeutrinoService.requiredTools(choice, names: names) == ["weather"])
    #expect(try NeutrinoService.requiredTools(.string("required"), names: names) == names)
    #expect(throws: RequestFieldError.self) { try NeutrinoService.requiredTools(choice, names: ["search"]) }
  }

  @Test func sampler() throws {
    func make(_ temperature: Double) throws -> NeutrinoSampler {
      try NeutrinoSampler(temperature: temperature, topP: 1, topK: 2, minP: 0,
        repetitionPenalty: 2, presencePenalty: nil, frequencyPenalty: nil, seed: 0)
    }
    var greedy = try make(0)
    #expect(try greedy.sample([4, 3, 0], history: [0]) == 1)
    var a = try make(1), b = try make(1)
    let first = try (0..<32).map { _ in try a.sample([1, 1, 0], history: []) }
    let second = try (0..<32).map { _ in try b.sample([1, 1, 0], history: []) }
    #expect(first == second)
    #expect(Set(first) == [0, 1])
  }
}
