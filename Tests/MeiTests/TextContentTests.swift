import Foundation
import XCTest
@testable import MeiCore

final class TextContentTests: XCTestCase {
    func testMixedMediaCannotSilentlyBecomeATextOnlyPrompt() throws {
        for url in ["https://example.invalid/photo", "data:image/png;base64,AAAA", ""] {
            let body = try JSONSerialization.data(withJSONObject: [
                "model": "groot", "messages": [["role": "user", "content": [
                    ["type": "text", "text": "Describe this"],
                    ["type": "image_url", "image_url": ["url": url]],
                ]]],
            ])
            XCTAssertTrue(try ChatRequest(json: body).containsUnsupportedContent)
        }
    }
}
