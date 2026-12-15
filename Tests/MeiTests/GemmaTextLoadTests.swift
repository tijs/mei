import Foundation
import XCTest
@testable import MeiCore

final class GemmaTextLoadTests: XCTestCase {
    func testOnlyRawMediaKeysAreRemovedDuringQualifiedLoad() {
        let media = ["vision_tower.encoder", "audio_tower.layers.0", "embed_audio.weight", "embed_vision.bias"]
        let retained = ["vision_tower", "audio_tower_extra.weight", "embed_visionary.weight",
                        "language_model.model.embed_tokens_per_layer.weight", "model.audio_tower.x",
                        "language_model.lm_head.weight", "multi_modal_projector.bias", "unrecognized"]
        XCTAssertFalse(media.contains(where: GemmaTextLoad.excludes))
        GemmaTextLoad.$skipMedia.withValue(true) {
            XCTAssertTrue(media.allSatisfy(GemmaTextLoad.excludes))
            XCTAssertFalse(retained.contains(where: GemmaTextLoad.excludes))
            GemmaTextLoad.$skipMedia.withValue(false) {
                XCTAssertFalse(media.contains(where: GemmaTextLoad.excludes))
            }
        }
        XCTAssertFalse(media.contains(where: GemmaTextLoad.excludes))
    }

    func testTruncatedOversizedAndDifferentHeadersFallBack() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let prefix = withUnsafeBytes(of: UInt64(352_186).littleEndian) { Data($0) }
        for data in [Data(), Data(repeating: 255, count: 8), prefix, prefix + Data(count: 352_186)] {
            try data.write(to: url, options: .withoutOverwriting)
            defer { try? FileManager.default.removeItem(at: url) }
            let file = try FileHandle(forReadingFrom: url)
            defer { try? file.close() }
            XCTAssertFalse(GemmaTextLoad.matchesHeader(file))
        }
    }
}
