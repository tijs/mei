import CoreImage
import Foundation
import MLXLMCommon
import XCTest
@testable import MeiCore

final class VisionChatInputTests: XCTestCase {
    private let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAADUlEQVR4nGP4zwAE/wEHAAH/4iOeWQAAAABJRU5ErkJggg=="

    func testMixedContentKeepsOrderAndDecodesInlineImage() throws {
        let request = try ChatRequest(json: payload(
            parts: [["type": "text", "text": "before"], imagePart(png), ["type": "text", "text": "after"]]))
        XCTAssertTrue(request.containsUnsupportedContent)
        XCTAssertFalse(request.containsUnknownContent)
        let template = request.messages.map(MessageMapping.templateDictionary)
        let (messages, images) = try VisionChatInput.decode(messages: request.messages, template: template)
        XCTAssertEqual(messages[0]["content"] as? [[String: String]], [
            ["type": "text", "text": "before"], ["type": "image"], ["type": "text", "text": "after"],
        ])
        XCTAssertEqual(images.count, 1)
        let image = try XCTUnwrap(images.first).asCIImage()
        XCTAssertEqual(image.extent.width, 2)
        XCTAssertEqual(image.extent.height, 1)
    }

    func testRejectsExternalAndMalformedImageInput() throws {
        for value in ["https://example.com/image.png", "file:///tmp/image.png",
                      "data:image/png;base64,invalid", png.replacingOccurrences(of: "/png", with: "/jpeg")] {
            let request = try ChatRequest(json: payload(parts: [imagePart(value)]))
            let template = request.messages.map(MessageMapping.templateDictionary)
            XCTAssertThrowsError(try VisionChatInput.decode(messages: request.messages, template: template)) {
                XCTAssertEqual(($0 as? RequestFieldError)?.code, "invalid_message_content")
            }
        }
    }

    func testUnknownContentDoesNotBecomeAUsableImage() throws {
        let request = try ChatRequest(json: payload(parts: [
            ["type": "image_url", "image_url": [:] as [String: String]],
        ]))
        XCTAssertTrue(request.containsUnknownContent)
        XCTAssertFalse(request.messages[0].contentParts.containsImage)
    }

    private func imagePart(_ url: String) -> [String: Any] {
        ["type": "image_url", "image_url": ["url": url]]
    }

    private func payload(parts: [[String: Any]]) throws -> Data {
        try JSONSerialization.data(withJSONObject: [
            "model": "vision", "messages": [["role": "user", "content": parts]],
        ])
    }
}
