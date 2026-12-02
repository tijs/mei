import Foundation
import MeiCore
import MLX

@main
struct MeiMain {
    static func main() async {
        if CommandLine.arguments.dropFirst().contains("--version") {
            print("mei \(ServerConfig.version)")
            return
        }

        // `mei pull <profile> [--dest DIR]` — fetch the exact artifact this
        // profile's settings were measured on, then verify it. Handled before
        // ServerConfig.parse because it is a subcommand, not a server run.
        let args = Array(CommandLine.arguments.dropFirst())
        if args.first == "pull" {
            guard args.count >= 2 else {
                FileHandle.standardError.write(Data((
                    "usage: mei pull <profile> [--dest DIR] [--dry-run]\nprofiles: "
                    + ModelPull.names.joined(separator: ", ") + "\n").utf8))
                exit(2)
            }
            var dest: String?
            if let i = args.firstIndex(of: "--dest"), i + 1 < args.count {
                dest = args[i + 1]
            }
            exit(ModelPull.run(profileName: args[1], destination: dest,
                               dryRun: args.contains("--dry-run")))
        }
        let config: ServerConfig
        do {
            config = try ServerConfig.parse()
        } catch {
            FileHandle.standardError.write(Data("mei: \(error.localizedDescription)\n\n\(ServerConfig.usage)\n".utf8))
            exit(2)
        }

        if !config.requestLogPath.isEmpty {
            RequestLog.configure(path: config.requestLogPath)
            if RequestLog.isEnabled {
                print("mei: request log at \(config.requestLogPath)")
                fflush(stdout)
            }
        }

        // Explicit opt-in bounded overlap is never silent: it changes
        // concurrency semantics, so say so at startup, with the one flag
        // that returns the process to the default.
        if config.maxActiveGenerations > 1 {
            print("mei: bounded overlap ENABLED (--max-active-generations \(config.maxActiveGenerations)): "
                + "up to \(config.maxActiveGenerations) generations may run concurrently. "
                + "This is an opt-in experiment; omit the flag for strict single-flight.")
            fflush(stdout)
        }

        if config.isInklingMini {
            let kernelCap = InklingSupport.runtimeContextCap(config)
            InklingSupport.applyRuntimeEnvironment(modelDirectory: config.modelDirectory, contextCap: kernelCap)
            print("mei: Inkling 2 Mini text profile selected")
        }
        let routedText = config.routedTextEnvironment(environment: ProcessInfo.processInfo.environment)
        config.optimizationProfile.applyRuntimeEnvironment(
            force: config.requestedOptimizationProfile.isQwen35MoE && !config.modelTuningWasDetected,
            modelDirectory: config.modelDirectory)
        for (name, value) in routedText { setenv(name, value, 0) }
        if !routedText.isEmpty {
            let precision = config.selectedQwen3BitPreset ? "Q3" : "Q4"
            print("mei: model profile selected \(precision) routed text kernels")
        }
        if let tuning = config.modelTuning {
            let kernelEnvironment = tuning.retainedKernelEnvironment(
                prefillStepSize: config.prefillStepSize,
                compiledDecode: config.enableCompiledDecode,
                environment: ProcessInfo.processInfo.environment)
            for (name, value) in kernelEnvironment {
                setenv(name, value, 0)
            }
            if !kernelEnvironment.isEmpty {
                print("mei: model profile selected eligible Groot blocked prefill with stock decode (prefill \(config.prefillStepSize))")
            }
        }
        print("mei: optimization profile \(config.optimizationProfile.rawValue) (requested \(config.requestedOptimizationProfile.rawValue), prefill \(config.prefillStepSize), compiled-decode \(config.enableCompiledDecode), kv-window \(config.maxKVWindowSize), ssm-anchors \(config.ssmAnchorBoundaryCount))")
        // If the operator sets no flags, the profile is choosing for them — so
        // say what it chose. Silent auto-tuning is only an improvement if it is
        // visible when something looks wrong.
        if config.optimizationProfile.isQwen35MoE {
            let compile = ProcessInfo.processInfo.environment["VMLX_ENABLE_UNSAFE_COMPILE"] ?? "unset"
            let fused = ProcessInfo.processInfo.environment["VMLX_FUSED_GATE_UP_CACHE_LIMIT_BYTES"] ?? "unset"
            print("mei: profile applied max-tokens \(config.maxTokensDefault)"
                + ", unsafe-compile \(compile), fused-gate-up-limit \(fused)")
        }
        if config.modelTuning == nil, routedText.isEmpty, config.optimizationProfile.isQwen35MoE {
            // Architecture fields alone cannot identify these models. If no
            // curated fingerprint matches, explain the safe fallback and the
            // available explicit profiles.
            print("mei: no supported artifact profile recognized; serving on architecture "
                + "defaults, which are safe but not tuned. If this is a "
                + "supported model, naming it loads its measured settings: "
                + ModelTuningRegistry.names.joined(separator: ", "))
        }
        if let tuning = config.modelTuning {
            print("mei: model profile \(tuning.name) (\(config.modelTuningWasDetected ? "automatic" : "explicit")) — \(tuning.model)")
            if let clamped = config.prefillStepClampedFrom {
                print(ModelOptimizationProfile.prefillClampMessage(
                    from: clamped, to: config.prefillStepSize))
            }
        }
        // Alignment is checked for EVERY model, not only profiles that declare
        // requiresAlignedWeights. Misaligned tensors cannot be mmap'd, so MLX
        // copies them into anonymous RAM at load, and the cost scales with how
        // much of the weight data sits at bad offsets. Measured range: 4.7 GB
        // on the Ornith checkpoint (survivable, invisible without measuring) up
        // to a hard Metal OOM on a community Qwen3.6 mixed quant, where 18.2 GB
        // of realignment on top of 20 GB of weights would not fit a 32 GB
        // machine. That crash produced no explanation, because this warning was
        // gated behind a profile flag the model's profile did not set.
        //
        // Nothing about a HuggingFace repo exposes this — not the size, not the
        // config, not the card. So say it for every model, and say what to do.
        switch ModelArtifactCheck.alignment(ofModelDirectory: config.modelDirectory) {
        case .aligned:
            break
        case .unaligned(let bad, let total):
            var message = "mei: WARNING \(bad) of \(total) weight shards are not "
                + "naturally aligned. MLX must copy unaligned tensors into RAM at "
                + "load; depending on how much of the checkpoint is affected this "
                + "costs memory and long-context prefill speed, and can exhaust "
                + "the GPU allocator outright. Repack with mei's "
                + "tools/align_safetensors.py (payload is unchanged; only header "
                + "padding differs)."
            if let tuning = config.modelTuning, tuning.requiresAlignedWeights {
                message += " This profile's settings were measured on the aligned "
                    + "repack \(tuning.repo); fetch it with: mei pull \(tuning.name)"
            }
            print(message)
        case .unknown:
            break   // never block a server start on an unreadable check
        }
        fflush(stdout)
        if config.servedModelIDWasDefaulted {
            print("mei: no --served-model-id given; serving as "
                + "\(config.servedModelID) (clients must use this exact id)")
            fflush(stdout)
        }
        if config.autoEnabledAnchorKVCacheDir {
            // Say it out loud: the operator asked for anchors, not for a cache
            // directory, and without one the feature would have done nothing.
            print("mei: --ssm-anchor-boundaries needs a durable KV tier; "
                + "using disposable cache at \(config.kvCacheDir) "
                + "(pass --kv-cache-dir to keep it across restarts)")
            fflush(stdout)
        }
        print("mei: loading model from \(config.modelDirectory) (served id: \(config.servedModelID))...")
        fflush(stdout)
        let engine: Engine
        do {
            engine = try await Engine.load(config: config)
        } catch {
            FileHandle.standardError.write(Data("mei: model load failed: \(error.localizedDescription)\n".utf8))
            exit(1)
        }
        print("mei: model loaded")
        fflush(stdout)
        let device = GPU.deviceInfo()
        let loaded = await engine.loadMemory
        print("mei: device \(device.architecture) memory \(device.memorySize) bytes; recommended working set \(GPU.maxRecommendedWorkingSetBytes() ?? -1) bytes")
        print("mei: memory after load: active \(loaded?.activeMemory ?? -1) cache \(loaded?.cacheMemory ?? -1) peak \(loaded?.peakMemory ?? -1) bytes; limit \(Memory.memoryLimit) cache-limit \(Memory.cacheLimit)")
        fflush(stdout)

        let router = Router(engine: engine, config: config)
        let server: MeiHTTPServer
        do {
            server = try MeiHTTPServer(router: router, config: config)
        } catch {
            FileHandle.standardError.write(Data("mei: failed to bind \(config.host):\(config.port): \(error.localizedDescription)\n".utf8))
            exit(1)
        }
        print("mei: listening on http://\(config.host):\(config.port) (context cap \(engine.contextCap), prefill step \(config.prefillStepSize), max-tokens \(config.maxTokensDefault), kv-bits \(config.kvBits.map(String.init) ?? "none"))")
        let queueWait = config.queueWaitTimeoutMilliseconds == 0
            ? "unlimited"
            : "\(config.queueWaitTimeoutMilliseconds) ms"
        let execution = config.maxActiveGenerations > 1
            ? "bounded overlap (\(config.maxActiveGenerations) active generations, opt-in)"
            : "strict single-flight execution"
        print("mei: admission: \(execution), queue depth \(config.maxQueueDepth), queue wait \(queueWait) (docs/INFERENCE-SCHEDULING.md)")
        fflush(stdout)

        do {
            try await server.run()
        } catch {
            FileHandle.standardError.write(Data("mei: server error: \(error.localizedDescription)\n".utf8))
            server.shutdown()
            exit(1)
        }
    }
}
