import Foundation
import Darwin

struct SavedServerConfig: Codable {
    let version: Int
    let defaultModel: String
    let setup: Selection?

    struct Selection: Codable {
        let usage: SetupUsage
        let context: Int
        let reply: Int
        let checkpoint: String
    }

    static var defaultURL: URL {
        URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent(".config/mei/config.json")
    }

    static func read(from url: URL, required: Bool) throws -> Self? {
        guard let data = try readData(from: url, required: required) else { return nil }
        return try decode(data, at: url)
    }

    private static func readData(from url: URL, required: Bool) throws -> Data? {
        do {
            return try Data(contentsOf: url)
        } catch let error as CocoaError where error.code == .fileReadNoSuchFile && !required {
            return nil
        } catch {
            throw ConfigError.invalidValue("cannot read Mei config at \(url.path): \(error.localizedDescription)")
        }
    }

    private static func decode(_ data: Data, at url: URL) throws -> Self {
        guard let config = try? JSONDecoder().decode(Self.self, from: data) else {
            throw ConfigError.invalidValue("Mei config at \(url.path) requires a JSON version and defaultModel")
        }
        guard config.version == 1 else {
            throw ConfigError.invalidValue("unsupported Mei config version \(config.version) at \(url.path)")
        }
        guard ModelPull.Artifact.named(config.defaultModel) != nil else {
            throw ConfigError.invalidValue(
                "unknown defaultModel '\(config.defaultModel)' in Mei config at \(url.path); "
                + "choose from \(ModelPull.names.joined(separator: ", "))")
        }
        if let setup = config.setup,
           !(setup.context > 1 && (1..<setup.context).contains(setup.reply) && !setup.checkpoint.isEmpty) {
            throw ConfigError.invalidValue("invalid saved context or reply settings at \(url.path)")
        }
        return config
    }

    static func save(model: String, selection: Selection, to url: URL,
                     validateCheckpoint: () throws -> Void) throws {
        let parent = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        // The lock is a separate file so replacing the JSON atomically never
        // changes the inode other setup sessions are waiting on.
        let lock = open(url.appendingPathExtension("lock").path, O_CREAT | O_WRONLY | O_CLOEXEC, 0o600)
        guard lock >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        defer { close(lock) }
        guard flock(lock, LOCK_EX) == 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }

        var object: [String: Any] = [:]
        if let data = try readData(from: url, required: false) {
            _ = try decode(data, at: url)
            guard let existing = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw ConfigError.invalidValue("expected a Mei config object at \(url.path)")
            }
            object = existing
        }
        object["version"] = 1
        object["defaultModel"] = model
        var settings = object["setup"] as? [String: Any] ?? [:]
        let ownedSettings = try JSONSerialization.jsonObject(with: JSONEncoder().encode(selection)) as? [String: Any]
        settings.merge(ownedSettings ?? [:]) { _, current in current }
        object["setup"] = settings
        let data = try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
        try validateCheckpoint()
        try data.write(to: url, options: .atomic)
    }
}
