import CoreImage
import Foundation
import ImageIO
import MLXLMCommon

enum GlimmerImages {
    // Decode inline images only. Keep URLs, file paths and network requests
    // out of the model processor, and preserve interleaved text/image order.
    static func input(_ messages: [APIMessage], tools: [ToolSpec]?,
                      context: [String: any Sendable]?) throws -> UserInput {
        var images = [UserInput.Image]()
        let template = try messages.map { message in
            var value = MessageMapping.templateDictionary(from: message)
            guard !message.contentParts.isEmpty else { return value }
            var parts = [[String: String]]()
            for part in message.contentParts {
                switch part {
                case .text(let text):
                    parts.append(["type": "text", "text": text])
                case .imageURL(let url) where message.role == "user" && images.count < 2:
                    images.append(.ciImage(try decode(url)))
                    parts.append(["type": "image"])
                default:
                    throw RequestFieldError.invalidMessageContent("Glimmer accepts text and up to two inline user images")
                }
            }
            value["content"] = parts
            return value
        }
        guard !images.isEmpty else {
            throw RequestFieldError.invalidMessageContent("Expected an inline image")
        }
        return UserInput(messages: template, images: images, tools: tools, additionalContext: context)
    }

    private static func decode(_ url: String) throws -> CIImage {
        let formats = ["data:image/png;base64,": "public.png", "data:image/jpeg;base64,": "public.jpeg"]
        guard let (prefix, type) = formats.first(where: { url.hasPrefix($0.key) }),
              url.utf8.count <= 12 << 20,
              let data = Data(base64Encoded: String(url.dropFirst(prefix.count))),
              let source = CGImageSourceCreateWithData(data as CFData, nil),
              CGImageSourceGetType(source) as String? == type, CGImageSourceGetCount(source) == 1,
              let info = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let w = info[kCGImagePropertyPixelWidth] as? Int,
              let h = info[kCGImagePropertyPixelHeight] as? Int,
              (1...8192).contains(w), (1...8192).contains(h), w * h <= 16_777_216,
              max(w,h) <= 100 * min(w,h),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                  kCGImageSourceCreateThumbnailFromImageAlways: true,
                  kCGImageSourceCreateThumbnailWithTransform: true,
                  kCGImageSourceThumbnailMaxPixelSize: 1024,
              ] as CFDictionary) else {
            throw RequestFieldError.invalidMessageContent("Expected an inline PNG or JPEG data URL within Glimmer’s image limits")
        }
        return CIImage(cgImage: image)
    }
}
