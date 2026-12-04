import Foundation

/// Routes streamed model text into thinking vs. visible content.
///
/// The reasoning span is delimited by a pair of markers the model writes inline.
/// The markers are model-specific (see `ThinkingConfig`): Qwen3 / Ternary
/// Bonsai / R1 use `<think>…</think>`; Gemma 4 uses
/// `<|channel>thought … <channel|>`. Three shapes
/// are handled:
/// - `startsInside`: the chat template pre-opened the span (Qwen3.5 with thinking
///   on) — the stream begins mid-reasoning with no opening marker, only a close.
/// - `mayEmit`: the model may open with the marker at the start of the stream.
/// - neither: plain passthrough (non-reasoning model, or thinking switched off).
struct ThinkTagFilter {
    private enum Mode { case pending, thinking, content }

    private var mode: Mode
    private var pendingBuffer = ""
    /// Holdback while scanning for a possibly chunk-split close marker.
    private var carry = ""
    /// Everything emitted as thinking so far — needed for `finish()` reclassification.
    private var emittedThinking = ""

    private let openMarker: String
    private let closeMarker: String
    /// Holding back the close marker's length guarantees a split marker is never emitted.
    private let holdback: Int

    /// - Parameters:
    ///   - open: marker that opens the reasoning span (unused when `startsInside`).
    ///   - close: marker that closes it; text after it is the visible answer.
    ///   - startsInside: the stream begins already inside reasoning (no open marker).
    ///   - mayEmit: the model may write `open` at the start of the stream.
    init(open: String, close: String, startsInside: Bool, mayEmit: Bool) {
        self.openMarker = open
        self.closeMarker = close
        self.holdback = max(close.count, 1)
        if startsInside {
            mode = .thinking
        } else if mayEmit {
            mode = .pending
        } else {
            mode = .content
        }
    }

    /// Plain passthrough — no reasoning to separate.
    init() {
        self.init(open: "", close: "", startsInside: false, mayEmit: false)
    }

    var isPending: Bool { mode == .pending }
    var isThinking: Bool { mode == .thinking }

    mutating func consume(_ chunk: String) -> (thinking: String, content: String) {
        var input = chunk

        if mode == .pending {
            pendingBuffer += input
            let trimmed = String(pendingBuffer.drop(while: { $0.isWhitespace }))
            if trimmed.isEmpty { return ("", "") }
            if trimmed.hasPrefix(openMarker) {
                mode = .thinking
                input = String(trimmed.dropFirst(openMarker.count))
                pendingBuffer = ""
            } else if openMarker.hasPrefix(trimmed) {
                // Could still become the full open marker: keep buffering.
                return ("", "")
            } else {
                mode = .content
                input = trimmed
                pendingBuffer = ""
            }
        }

        switch mode {
        case .thinking:
            carry += input
            if let range = carry.range(of: closeMarker) {
                let thinking = String(carry[..<range.lowerBound])
                var rest = String(carry[range.upperBound...])
                // Intentional scope decision (AUDIT-28): strip leading newlines only
                // within the same chunk as `closeMarker`, not across a subsequent chunk.
                // Cross-chunk newline preservation is pinned by
                // `Tests/MLXChatTests/StreamedMoETests.swift:559-563`.
                while rest.hasPrefix("\n") { rest.removeFirst() }
                carry = ""
                mode = .content
                emittedThinking += thinking
                return (thinking, rest)
            }
            // Emit all but the last `holdback` characters.
            guard carry.count > holdback else { return ("", "") }
            let cut = carry.index(carry.endIndex, offsetBy: -holdback)
            let thinking = String(carry[..<cut])
            carry = String(carry[cut...])
            emittedThinking += thinking
            return (thinking, "")

        case .content:
            return ("", input)

        case .pending:
            return ("", "")
        }
    }

    /// Flush at end of stream.
    ///
    /// If the reasoning span never closed, ALL text (previously emitted thinking
    /// included) is reclassified as content: `reclassified == true` and `content`
    /// carries the full text — the caller must discard its thinking buffer and
    /// replace its content.
    mutating func finish() -> (thinking: String, content: String, reclassified: Bool) {
        defer {
            pendingBuffer = ""
            carry = ""
            emittedThinking = ""
        }
        switch mode {
        case .pending:
            return ("", pendingBuffer.trimmingCharacters(in: .whitespacesAndNewlines), false)
        case .thinking:
            return ("", emittedThinking + carry, true)
        case .content:
            return ("", carry, false)
        }
    }

    /// Flush safe buffered text on cancellation without reclassifying open reasoning
    /// as visible content and without emitting a partial open/close marker prefix.
    mutating func flushPartialOnCancel() -> (thinking: String, content: String) {
        defer {
            pendingBuffer = ""
            carry = ""
            emittedThinking = ""
        }
        switch mode {
        case .pending:
            let trimmed = String(pendingBuffer.drop(while: { $0.isWhitespace }))
            guard !trimmed.isEmpty, !openMarker.hasPrefix(trimmed) else { return ("", "") }
            return ("", trimmed)
        case .thinking:
            let safe = Self.safePrefixExcludingPartialMarker(carry, marker: closeMarker)
            emittedThinking += safe
            return (safe, "")
        case .content:
            return ("", carry)
        }
    }

    private static func safePrefixExcludingPartialMarker(_ text: String, marker: String) -> String {
        guard !text.isEmpty, !marker.isEmpty else { return text }
        var index = text.startIndex
        while index < text.endIndex {
            if marker.hasPrefix(text[index...]) {
                return String(text[..<index])
            }
            index = text.index(after: index)
        }
        return text
    }
}

/// Reasoning effort preset for models with always-on reasoning and token-budget control.
public enum ThinkingEffort: String, CaseIterable, Identifiable, Sendable {
    case low = "low"
    case medium = "medium"
    case high = "high"

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .low: "Low"
        case .medium: "Medium"
        case .high: "High"
        }
    }

    public var hint: String {
        switch self {
        case .low: "Fast"
        case .medium: "Balanced"
        case .high: "Deep · best accuracy"
        }
    }

    public var maxGenerationTokens: Int {
        switch self {
        case .low: 8_192
        case .medium: 12_288
        case .high: 16_384
        }
    }

    public var maxThinkingTokens: Int {
        switch self {
        case .low: 6_000
        case .medium: 10_000
        case .high: 14_000
        }
    }

    public var minimumAnswerTokens: Int { 2_048 }
}

enum ThinkingPreference {
    static var isEnabled: Bool {
        UserDefaults.standard.object(forKey: Keys.thinkingEnabled) as? Bool
            ?? Keys.Defaults.thinkingEnabled
    }

    static var effort: ThinkingEffort {
        let raw = UserDefaults.standard.string(forKey: Keys.thinkingEffort)
            ?? Keys.Defaults.thinkingEffort
        return ThinkingEffort(rawValue: raw) ?? .high
    }
}

extension ThinkingConfig {
    func makeFilter(enabled: Bool, preopened: Bool = false) -> ThinkTagFilter {
        guard enabled else { return ThinkTagFilter() }
        let beginsInside = startsInside || preopened
        return ThinkTagFilter(
            open: open,
            close: close,
            startsInside: beginsInside,
            mayEmit: !beginsInside)
    }
}

/// Maps one thinking filter into the engine event contract. Both local model
/// backends use this so close-marker handling and reclassification stay equal.
struct ThinkingEventRouter {
    private var filter: ThinkTagFilter

    init(filter: ThinkTagFilter) {
        self.filter = filter
    }

    var isPending: Bool { filter.isPending }
    var isThinking: Bool { filter.isThinking }

    mutating func consume(_ text: String, emit: (EngineEvent) -> Void) {
        guard !text.isEmpty else { return }
        let routed = filter.consume(text)
        if !routed.thinking.isEmpty { emit(.thinkingDelta(routed.thinking)) }
        if !routed.content.isEmpty { emit(.delta(routed.content)) }
    }

    mutating func finish(emit: (EngineEvent) -> Void) {
        let flush = filter.finish()
        if flush.reclassified {
            if !flush.content.isEmpty { emit(.delta(flush.content)) }
            emit(.thinkingReclassified)
        } else {
            if !flush.thinking.isEmpty { emit(.thinkingDelta(flush.thinking)) }
            if !flush.content.isEmpty { emit(.delta(flush.content)) }
        }
    }

    mutating func flushOnCancel(emit: (EngineEvent) -> Void) {
        let flush = filter.flushPartialOnCancel()
        if !flush.thinking.isEmpty { emit(.thinkingDelta(flush.thinking)) }
        if !flush.content.isEmpty { emit(.delta(flush.content)) }
    }
}
