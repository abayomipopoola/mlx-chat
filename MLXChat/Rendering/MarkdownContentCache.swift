import Foundation
import MarkdownUI

/// Memoizes parsed Markdown for finished text, so a row that renders again
/// (a send, a finish, reopening a chat) skips the math pass and the parse.
/// Streaming text changes every flush and is not cached.
@MainActor
final class MarkdownContentCache {
    static let shared = MarkdownContentCache()

    private struct Key: Hashable {
        let text: String
        let math: Bool
    }

    private var cache: TwoGenerationCache<Key, MarkdownContent>

    init(capacity: Int = 256) {
        self.cache = TwoGenerationCache(capacity: capacity)
    }

    /// `math` runs `MathPreprocessor` first, as message bodies need.
    func content(for text: String, math: Bool = true) -> MarkdownContent {
        let key = Key(text: text, math: math)
        if let cached = cache.value(forKey: key) {
            return cached
        }
        let content = MarkdownContent(math ? MathPreprocessor.preprocess(text) : text)
        cache.insert(content, forKey: key)
        return content
    }
}
