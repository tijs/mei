import Darwin
import Foundation

enum GGUFCommand {
    static let usage = """
        Usage: mei gguf MODEL.gguf [llama-server options]

        Serve a local GGUF through llama-server on PATH.
        Defaults: 127.0.0.1:8024, 8192 context tokens, one slot, Metal with Flash Attention.
        Run llama-server --help for backend options.
        """

    static func run(_ arguments: [String]) -> Never {
        if arguments == ["--help"] || arguments == ["-h"] {
            print(usage)
            exit(0)
        }
        guard let path = arguments.first,
              URL(fileURLWithPath: path).pathExtension.lowercased() == "gguf" else {
            fail("expected a local GGUF file\n\n\(usage)", status: 2)
        }
        let modelURL = URL(fileURLWithPath: path)
        let target = modelURL.resolvingSymlinksInPath()
        guard (try? target.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true,
              FileManager.default.isReadableFile(atPath: modelURL.path) else {
            fail("cannot read GGUF model at \(modelURL.path)", status: 2)
        }

        launch([
            "--model", modelURL.path,
            "--host", "127.0.0.1", "--port", "8024",
            "--ctx-size", "8192", "--parallel", "1",
            "--gpu-layers", "auto", "--flash-attn", "on",
        ] + arguments.dropFirst())
    }

    static func launch(_ arguments: [String]) -> Never {
        // Replace the process so signals and exit status reach the backend directly.
        var argv = (["llama-server"] + arguments).map { strdup($0) }
        guard argv.allSatisfy({ $0 != nil }) else {
            fail("could not allocate llama-server arguments", status: 1)
        }
        argv.append(nil)
        _ = execvp("llama-server", &argv)
        let error = errno
        let detail = error == ENOENT
            ? "llama-server was not found on PATH"
            : "could not start llama-server: \(String(cString: strerror(error)))"
        fail(detail, status: 1)
    }

    private static func fail(_ message: String, status: Int32) -> Never {
        FileHandle.standardError.write(Data("mei gguf: \(message)\n".utf8))
        exit(status)
    }
}
