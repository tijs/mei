import CoreImage
import Foundation
import ImageIO
import MLXLMCommon
import UniformTypeIdentifiers

/// Translate ordered OpenAI content into Qwen's image placeholders and inputs.
enum VisionChatInput {
    static let maxPixels = 24_000_000

    static func prepare(
        messages: [APIMessage], template: [[String: any Sendable]],
        tools: [[String: any Sendable]]?, context: [String: any Sendable]?,
        container: ModelContainer
    ) async throws -> sending LMInput {
        let canSee = await container.perform { context in
            (context.model as? any ModalityBearing)?.modalities.contains(.vision) == true
        }
        guard canSee else {
            throw RequestFieldError.invalidMessageContent("the loaded model does not accept image input")
        }
        let (messagesWithImages, images) = try decode(messages: messages, template: template)
        let input = UserInput(
            messages: messagesWithImages, images: images, tools: tools, additionalContext: context)
        let prepared = try await container.prepare(input: input)
        guard prepared.image != nil else {
            throw RequestFieldError.invalidMessageContent("the loaded processor did not accept image input")
        }
        return prepared
    }

    static func decode(
        messages: [APIMessage], template: [[String: any Sendable]]
    ) throws -> ([[String: any Sendable]], [UserInput.Image]) {
        var remainingPixels = maxPixels
        var images: [UserInput.Image] = []
        var rendered = template
        for (index, message) in messages.enumerated() where message.contentParts.containsImage {
            guard message.role == "user" else {
                throw RequestFieldError.invalidMessageContent("image_url parts require a user message")
            }
            rendered[index]["content"] = try message.contentParts.map { part -> [String: String] in
                switch part {
                case .text(let text):
                    return ["type": "text", "text": text]
                case .imageURL(let value):
                    images.append(.ciImage(try image(value, remainingPixels: &remainingPixels)))
                    return ["type": "image"]
                case .unsupported:
                    throw RequestFieldError.invalidMessageContent("unsupported message content part")
                }
            }
        }
        return (rendered, images)
    }

    private static func image(_ value: String, remainingPixels: inout Int) throws -> CIImage {
        let formats: [String: UTType] = [
            "data:image/png;base64": .png, "data:image/jpeg;base64": .jpeg,
            "data:image/webp;base64": .webP,
        ]
        guard let separator = value.firstIndex(of: ","),
              let format = formats[String(value[..<separator])] else {
            throw RequestFieldError.invalidMessageContent(
                "image_url requires an inline base64 PNG, JPEG or WebP data URL")
        }
        guard let data = Data(base64Encoded: String(value[value.index(after: separator)...])),
              let source = CGImageSourceCreateWithData(data as CFData, nil),
              CGImageSourceGetType(source) as String? == format.identifier,
              CGImageSourceGetCount(source) == 1,
              let dimensions = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [String: Any],
              let width = dimensions[kCGImagePropertyPixelWidth as String] as? Int,
              let height = dimensions[kCGImagePropertyPixelHeight as String] as? Int,
              width > 0, height > 0 else {
            throw RequestFieldError.invalidMessageContent("invalid or animated image_url data")
        }
        guard width <= remainingPixels / height else {
            throw RequestFieldError.invalidMessageContent("image input exceeds the 24 megapixel request limit")
        }
        remainingPixels -= width * height
        guard let image = CIImage(data: data, options: [.applyOrientationProperty: true]) else {
            throw RequestFieldError.invalidMessageContent("invalid image_url data")
        }
        return image
    }
}

extension Array where Element == APIContentPart {
    var containsImage: Bool {
        contains { part in
            if case .imageURL = part { return true }
            return false
        }
    }
}
