import Foundation
import Metal
import VMLXTokenizers

@available(macOS 26, *)
public actor NeutrinoService: InferenceService {
  public nonisolated let config: ServerConfig
  private nonisolated let scheduler: RequestScheduler
  private nonisolated let device: MTLDevice
  private let tokenizer: any Tokenizer
  private let graph: NeutrinoDecodeGraph

  public static func load(config: ServerConfig) async throws -> NeutrinoService {
    guard config.enableNeutrino, (1...8192).contains(config.contextCap),
          config.maxActiveGenerations == 1, let device = MTLCreateSystemDefaultDevice()
    else { throw ConfigError.invalidValue("Neutrino-2 requires Metal 4, one slot and context up to 8192") }
    let directory = URL(fileURLWithPath: config.modelDirectory, isDirectory: true)
    let tokenizer = try await NeutrinoTokenizer.load(directory)
    return try NeutrinoService(config, device, tokenizer, directory)
  }

  private init(_ config: ServerConfig, _ device: MTLDevice, _ tokenizer: any Tokenizer, _ directory: URL) throws {
    self.config = config
    self.device = device
    self.tokenizer = tokenizer
    scheduler = RequestScheduler(limits: .init(maxQueueDepth: config.maxQueueDepth,
      queueWaitTimeoutMilliseconds: config.queueWaitTimeoutMilliseconds))
    let container = try NeutrinoContainer(url: directory.appendingPathComponent("neutrino-2-mac.weights"))
    graph = try NeutrinoDecodeGraph(model: NeutrinoWeights(container), device: device,
                                    expandCore: config.neutrinoExpandCore)
  }

  public nonisolated func statusResponse(startedAt: Date) async -> MeiStatusResponse {
    let allocated = device.currentAllocatedSize
    let report = MeiMemoryReport(activeBytes: allocated, cacheBytes: 0, peakBytes: allocated,
      memoryLimitBytes: Int(device.recommendedMaxWorkingSetSize), cacheLimitBytes: 0,
      recommendedWorkingSetBytes: Int(device.recommendedMaxWorkingSetSize),
      device: .init(architecture: device.name, memoryBytes: Int(ProcessInfo.processInfo.physicalMemory)))
    return MeiStatusResponse(status: "ok", model: config.servedModelID, contextCap: config.contextCap,
      contextMode: "fixed", availableContextTokens: config.contextCap, prefillStepSize: 1,
      maxTokens: config.maxTokensDefault, kvBits: nil, cacheReuse: false,
      uptimeSeconds: Int(Date().timeIntervalSince(startedAt)), memory: report, cache: nil,
      scheduler: Router.schedulerStatus(await scheduler.snapshot()))
  }

  public nonisolated func chatRun(request: ChatRequest) async throws -> GenerationRun {
    try await scheduler.submit(priority: request.priority) { grant in
      try await self.chat(request, grant, nil)
    }
  }

  public nonisolated func deliverChat(request: ChatRequest, emit: @escaping Engine.EventSink) async throws {
    try await scheduler.submit(priority: request.priority) { grant in
      let result = try await self.chat(request, grant, emit)
      try emit(.finish(result))
    }
  }

  public nonisolated func completionRun(request: CompletionRequest) async throws -> GenerationRun {
    try await scheduler.submit(priority: request.priority) { grant in
      try await self.complete(request, grant)
    }
  }

  private func complete(_ r: CompletionRequest, _ grant: SlotGrant) throws -> GenerationRun {
    let tokens = tokenizer.encode(text: r.prompt, addSpecialTokens: false)
    let sampler = try makeSampler(r.temperature, r.topP, r.topK, r.minP, r.repetitionPenalty,
                                  r.presencePenalty, r.frequencyPenalty, r.seed)
    return try generate(tokens, r.maxTokens, sampler, grant, nil,
                        .init(channel: .raw, allowed: [], stops: r.stop ?? []))
  }

  private func makeSampler(_ temperature: Double?, _ topP: Double?, _ topK: Int?, _ minP: Double?,
                           _ repetition: Double?, _ presence: Double?, _ frequency: Double?,
                           _ seed: UInt64?) throws -> NeutrinoSampler {
    do {
      return try NeutrinoSampler(temperature: temperature ?? Double(config.temperature),
        topP: topP ?? Double(config.topP), topK: topK ?? config.topK, minP: minP ?? Double(config.minP),
        repetitionPenalty: repetition ?? config.repetitionPenalty.map { Double($0) },
        presencePenalty: presence ?? config.presencePenalty.map { Double($0) },
        frequencyPenalty: frequency ?? config.frequencyPenalty.map { Double($0) }, seed: seed)
    } catch { throw RequestFieldError.invalidMessageContent(error.localizedDescription) }
  }

  private func chat(_ r: ChatRequest, _ grant: SlotGrant, _ emit: Engine.EventSink?) throws -> GenerationRun {
    try InklingSupport.validateInput(r, enabled: true)
    let tools = r.toolChoice == .string("none") ? [] : r.tools ?? []
    let names = try tools.map { tool -> String in
      guard case .object(let spec) = tool, case .object(let fn) = spec["function"],
            case .string(let name) = fn["name"], !name.isEmpty else {
        throw RequestFieldError.invalidMessageContent("Expected a named function tool")
      }
      return name
    }
    let required = try Self.requiredTools(r.toolChoice, names: names)
    let effort = r.reasoningEffort ?? config.reasoningEffort
    if let effort, !["none","minimal","low","medium","high","xhigh","max"].contains(effort) {
      throw RequestFieldError.invalidMessageContent("Unsupported Neutrino-2 reasoning effort")
    }
    let context = MessageMapping.additionalContext(enableThinking: config.enableThinking,
      reasoningEffort: effort, toolChoice: nil)
    let history = InklingSupport.orderedToolResults(r.messages).map { MessageMapping.templateDictionary(from: $0) }
    var tokens: [Int]
    do {
      tokens = try tokenizer.applyChatTemplate(messages: history, tools: MessageMapping.templateTools(tools),
                                                additionalContext: context)
    } catch { throw RequestFieldError.invalidMessageContent("Unable to render Neutrino-2 chat history") }
    let sampler = try makeSampler(r.temperature, r.topP, r.topK, r.minP, r.repetitionPenalty,
                                  r.presencePenalty, r.frequencyPenalty, r.seed)
    // When thinking is off the template already opens a text message. Leave
    // the recipient undecided if a function call is possible.
    let textHeader = tokens.suffix(2).elementsEqual([200001, 200004])
    var channel: NeutrinoChannels.Channel = textHeader ? .text : .between
    if textHeader && !tools.isEmpty {
      tokens.removeLast(2)
      channel = .between
    }
    var prefixes = [[Int]]()
    for name in required {
      let ids = tokenizer.encode(text: name, addSpecialTokens: false)
      guard !ids.isEmpty, ids.allSatisfy({ (0..<199999).contains($0) }),
            tokenizer.decode(tokens: ids, skipSpecialTokens: false) == name else {
        throw RequestFieldError.invalidMessageContent("Invalid Neutrino-2 function name")
      }
      prefixes.append([200001] + ids + [200049])
    }
    let allowed = Set(required.isEmpty ? names : required)
    return try generate(tokens, r.maxTokens, sampler, grant, emit,
                        .init(channel: channel, allowed: allowed, stops: r.stop ?? []), prefixes: prefixes)
  }

  static func requiredTools(_ choice: MeiJSONValue?, names: [String]) throws -> [String] {
    switch choice {
    case nil, .string("auto"), .string("none"): return []
    case .string("required") where !names.isEmpty: return names
    case .object(let selection):
      if selection["type"] == .string("function"), case .object(let fn) = selection["function"],
         case .string(let name) = fn["name"], names.contains(name) { return [name] }
    default: break
    }
    throw RequestFieldError.invalidMessageContent("tool_choice must select a declared function")
  }

  private func generate(_ prompt: [Int], _ limit: Int?, _ options: NeutrinoSampler, _ grant: SlotGrant,
                        _ emit: Engine.EventSink?, _ initial: NeutrinoChannels,
                        prefixes: [[Int]] = []) throws -> GenerationRun {
    guard !prompt.isEmpty else { throw EngineError.emptyPrompt }
    let cap = config.contextCap
    guard prompt.count < cap else { throw EngineError.overContextCap(promptTokens: prompt.count, cap: cap) }
    let count = min(limit ?? config.maxTokensDefault, cap - prompt.count)
    guard count > 0 else { throw EngineError.invalidOutputLimit }
    var sampler = options, output = initial, history = prompt
    var scores = [Float]()
    let start = DispatchTime.now().uptimeNanoseconds
    graph.resetSequence()
    for (index, token) in prompt.enumerated() {
      scores = try graph.step(token)
      if (index + 1).isMultiple(of: 32) || index + 1 == prompt.count {
        try emit?(.prefill(completed: index + 1, total: prompt.count))
      }
    }
    let ready = DispatchTime.now().uptimeNanoseconds
    var pending = [Int]()
    var stopped = false
    var choices = prefixes
    for i in 0..<count {
      try Task.checkCancellation()
      // Constrain the first tool header only. Sample argument tokens from
      // the full vocabulary and emit the call only after validating the JSON.
      let id: Int
      if choices.isEmpty {
        id = try sampler.sample(scores, history: history)
      } else {
        let ids = Set(choices.map { $0[i] }).sorted()
        let selected = try sampler.sample(ids.map { scores[$0] }, history: [])
        id = ids[selected]
        choices.removeAll { $0[i] != id || $0.count == i + 1 }
      }
      history.append(id)
      let control = id == 199999 || id == 200006 || (initial.channel != .raw && id >= 200000)
      if !control { pending.append(id) }
      if !pending.isEmpty {
        let piece = tokenizer.decode(tokens: pending, skipSpecialTokens: false)
        if control || i + 1 == count || (!piece.isEmpty && !piece.hasSuffix("\u{fffd}")) {
          stopped = try output.text(piece, emit: emit)
          pending.removeAll(keepingCapacity: true)
        }
      }
      if control && !stopped { stopped = try output.control(id, emit: emit) }
      if stopped || i + 1 == count { break }
      scores = try graph.step(id)
    }
    try output.flush(emit)
    var run = output.run
    run.finishReason = !stopped ? "length" : run.toolCalls.isEmpty ? "stop" : "tool_calls"
    run.promptTokenCount = prompt.count
    run.completionTokenCount = history.count - prompt.count
    run.prefillMilliseconds = Double(ready - start) / 1e6
    run.generateMilliseconds = Double(DispatchTime.now().uptimeNanoseconds - ready) / 1e6
    run.wallMilliseconds = run.prefillMilliseconds + run.generateMilliseconds
    run.promptTokensPerSecond = Double(prompt.count) * 1000 / max(run.prefillMilliseconds, 0.001)
    run.decodeTokensPerSecond = Double(run.completionTokenCount - 1) * 1000 / max(run.generateMilliseconds, 0.001)
    run.priority = grant.priority.rawValue
    run.queueWaitMilliseconds = grant.queueWaitMilliseconds
    run.memoryActiveBytes = device.currentAllocatedSize
    run.memoryPeakBytes = run.memoryActiveBytes
    return run
  }
}
