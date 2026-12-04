import Foundation

/// Rewrites LaTeX math spans in markdown into `swiftmath://` image syntax that the
/// math image providers render natively. Applied ONLY to markdown blocks (never to
/// fenced code); inline code spans are protected here.
///
/// - Display math (`$$…$$`, `\[…\]`) → own-paragraph `![math](swiftmath://d/<b64url>)`
/// - Inline math (`\(…\)`, and `$…$` that looks like LaTeX) → `![math](swiftmath://i/<b64url>)`
/// - Bare `\boxed{X}` in prose → inline image. SwaTex renders `\boxed` itself.
enum MathPreprocessor {
    /// Single scalar scan guarding the regex pipeline: plain prose containing
    /// none of `$`, `\`, `` ` ``, or Unicode big operators (`Σ∑Π∏∫`) can never
    /// match any math rewrite and returns immediately with zero allocations.
    static func hasPotentialMath(_ text: String) -> Bool {
        for scalar in text.unicodeScalars {
            switch scalar.value {
            case 0x24, 0x5C, 0x60, 0x03A3, 0x2211, 0x03A0, 0x220F, 0x222B:
                return true
            default:
                continue
            }
        }
        return false
    }

    static func preprocess(_ markdown: String) -> String {
        guard hasPotentialMath(markdown) else { return markdown }
        // Math dressed up as a code fence renders as an equation instead.
        let markdown = repairAccidentalIndentedMath(
            convertMathFences(markdown))
        // Protect fenced and indented code blocks before inline-code handling.
        // Otherwise the generated swiftmath:// image syntax becomes visible
        // source inside a Markdown code block.
        return transformOutsideCodeBlocks(markdown)
    }

    private static func transformOutsideCodeBlocks(_ markdown: String) -> String {
        guard hasPotentialCodeBlock(markdown) else {
            return transformOutsideInlineCode(markdown)
        }
        var result = ""
        var cursor = markdown.startIndex
        for range in protectedCodeBlockRanges(in: markdown) {
            result += transformOutsideInlineCode(String(markdown[cursor..<range.lowerBound]))
            result += markdown[range]
            cursor = range.upperBound
        }
        result += transformOutsideInlineCode(String(markdown[cursor...]))
        return result
    }

    private static func hasPotentialCodeBlock(_ text: String) -> Bool {
        text.contains("```")
            || text.contains("~~~")
            || hasPotentialIndentedLine(text)
    }

    private static func hasPotentialIndentedLine(_ text: String) -> Bool {
        text.hasPrefix("    ")
            || text.hasPrefix("\t")
            || text.contains("\n    ")
            || text.contains("\n\t")
    }

    private static func transformOutsideInlineCode(_ markdown: String) -> String {
        // Transform only the gaps between CommonMark inline code spans.
        let spans = inlineCodeSpanRanges(in: markdown)
        guard !spans.isEmpty else { return transform(markdown) }
        var result = ""
        var cursor = markdown.startIndex
        for range in spans {
            result += transform(String(markdown[cursor..<range.lowerBound]))
            result += markdown[range]
            cursor = range.upperBound
        }
        result += transform(String(markdown[cursor...]))
        return result
    }

    /// Scans CommonMark inline code spans of arbitrary backtick run length,
    /// allowing shorter backtick runs inside a longer delimiter (e.g. `` `$x_1$` ``).
    private static func inlineCodeSpanRanges(in text: String) -> [Range<String.Index>] {
        var ranges: [Range<String.Index>] = []
        var index = text.startIndex
        while index < text.endIndex {
            guard text[index] == "`" else {
                index = text.index(after: index)
                continue
            }
            let openStart = index
            var openLength = 0
            while index < text.endIndex, text[index] == "`" {
                openLength += 1
                index = text.index(after: index)
            }
            var scan = index
            var matchedEnd: String.Index?
            while scan < text.endIndex {
                if text[scan] == "`" {
                    var closeLength = 0
                    while scan < text.endIndex, text[scan] == "`" {
                        closeLength += 1
                        scan = text.index(after: scan)
                    }
                    if closeLength == openLength {
                        matchedEnd = scan
                        break
                    }
                } else {
                    scan = text.index(after: scan)
                }
            }
            if let matchedEnd {
                ranges.append(openStart..<matchedEnd)
                index = matchedEnd
            }
        }
        return ranges
    }

    // MARK: - Code-block protection

    private struct LineSlice {
        let contentRange: Range<String.Index>
        let fullRange: Range<String.Index>
    }

    private struct OpenFence {
        let marker: Character
        let minimumLength: Int
        let start: String.Index
    }

    /// Finds CommonMark fenced and indented code regions. Math fences have
    /// already been converted, so every range returned here must stay literal.
    private static func protectedCodeBlockRanges(in text: String) -> [Range<String.Index>] {
        var ranges: [Range<String.Index>] = []
        var fence: OpenFence?
        var indentedStart: String.Index?
        var indentedEnd: String.Index?

        for line in lineSlices(in: text) {
            let content = text[line.contentRange]

            if let currentFence = fence {
                if isClosingFence(
                    content,
                    marker: currentFence.marker,
                    minimumLength: currentFence.minimumLength)
                {
                    ranges.append(currentFence.start..<line.fullRange.upperBound)
                    fence = nil
                }
                continue
            }

            if let start = indentedStart {
                if content.trimmingCharacters(in: .whitespaces).isEmpty
                    || isIndentedCodeLine(content)
                {
                    indentedEnd = line.fullRange.upperBound
                    continue
                }
                ranges.append(start..<(indentedEnd ?? line.fullRange.lowerBound))
                indentedStart = nil
                indentedEnd = nil
            }

            if let opening = openingFence(in: content) {
                fence = OpenFence(
                    marker: opening.marker,
                    minimumLength: opening.length,
                    start: line.fullRange.lowerBound)
            } else if !content.trimmingCharacters(in: .whitespaces).isEmpty,
                      isIndentedCodeLine(content) {
                indentedStart = line.fullRange.lowerBound
                indentedEnd = line.fullRange.upperBound
            }
        }

        if let fence {
            ranges.append(fence.start..<text.endIndex)
        } else if let indentedStart {
            ranges.append(indentedStart..<(indentedEnd ?? text.endIndex))
        }
        return ranges
    }

    private static func lineSlices(in text: String) -> [LineSlice] {
        var lines: [LineSlice] = []
        var start = text.startIndex
        while start < text.endIndex {
            let newline = text[start...].firstIndex(of: "\n")
            var contentEnd = newline ?? text.endIndex
            if contentEnd > start, text[text.index(before: contentEnd)] == "\r" {
                contentEnd = text.index(before: contentEnd)
            }
            let fullEnd = newline.map { text.index(after: $0) } ?? text.endIndex
            lines.append(LineSlice(
                contentRange: start..<contentEnd,
                fullRange: start..<fullEnd))
            start = fullEnd
        }
        return lines
    }

    private static func openingFence(
        in line: Substring
    ) -> (marker: Character, length: Int)? {
        var index = line.startIndex
        var spaces = 0
        while index < line.endIndex, line[index] == " ", spaces < 4 {
            spaces += 1
            index = line.index(after: index)
        }
        guard spaces <= 3, index < line.endIndex else { return nil }
        let marker = line[index]
        guard marker == "`" || marker == "~" else { return nil }
        var length = 0
        while index < line.endIndex, line[index] == marker {
            length += 1
            index = line.index(after: index)
        }
        guard length >= 3 else { return nil }
        if marker == "`", line[index...].contains("`") { return nil }
        return (marker, length)
    }

    private static func isClosingFence(
        _ line: Substring,
        marker: Character,
        minimumLength: Int
    ) -> Bool {
        var index = line.startIndex
        var spaces = 0
        while index < line.endIndex, line[index] == " ", spaces < 4 {
            spaces += 1
            index = line.index(after: index)
        }
        guard spaces <= 3 else { return false }
        var length = 0
        while index < line.endIndex, line[index] == marker {
            length += 1
            index = line.index(after: index)
        }
        guard length >= minimumLength else { return false }
        return line[index...].allSatisfy { $0 == " " || $0 == "\t" }
    }

    private static func isIndentedCodeLine(_ line: Substring) -> Bool {
        let remainder: Substring
        if line.first == "\t" {
            remainder = line.dropFirst()
        } else if line.hasPrefix("    ") {
            remainder = line.dropFirst(4)
        } else {
            return false
        }
        // Nested markdown lists use one indent unit plus a marker; they are
        // not CommonMark indented code, so `$…$` inside them must transform.
        if remainder.prefixMatch(of: /^[ \t]*(?:[-+*]|[0-9]+[.)])[ \t]+/) != nil {
            return false
        }
        return true
    }

    // MARK: - Malformed-model repair

    /// Models sometimes prefix prose or a bare LaTeX equation with four spaces,
    /// which CommonMark treats as code. Repair only one indentation level and
    /// only when the line is clearly math, leaving real code and list bodies
    /// untouched.
    private static func repairAccidentalIndentedMath(_ markdown: String) -> String {
        guard hasPotentialIndentedLine(markdown) else { return markdown }
        var lines = markdown.components(separatedBy: "\n")
        var previousNonblank: String?
        var fence: (marker: Character, minimumLength: Int)?

        for index in lines.indices {
            let rawLine = lines[index]
            let hasCR = rawLine.hasSuffix("\r")
            let original = hasCR ? String(rawLine.dropLast()) : rawLine
            let line = Substring(original)
            if let currentFence = fence {
                if isClosingFence(
                    line,
                    marker: currentFence.marker,
                    minimumLength: currentFence.minimumLength)
                {
                    fence = nil
                }
                continue
            }
            if let opening = openingFence(in: line) {
                fence = (opening.marker, opening.length)
                continue
            }

            let originalTrimmed = original.trimmingCharacters(in: .whitespaces)
            defer {
                if !originalTrimmed.isEmpty { previousNonblank = originalTrimmed }
            }

            guard let dedented = removeSingleCodeIndent(from: original),
                  previousNonblank?.wholeMatch(
                    of: /(?:[-+*]|[0-9]+[.)])[ \t]+.*/
                  ) == nil
            else { continue }

            let candidate = dedented.trimmingCharacters(in: .whitespaces)
            guard !candidate.isEmpty, !looksLikeSourceCode(candidate) else { continue }

            if transform(candidate) != candidate {
                lines[index] = hasCR ? dedented + "\r" : dedented
            } else if looksLikeBareLatexEquation(candidate) {
                lines[index] = hasCR ? "$$\(candidate)$$\r" : "$$\(candidate)$$"
            }
        }
        return lines.joined(separator: "\n")
    }

    private static func removeSingleCodeIndent(from line: String) -> String? {
        if line.hasPrefix("\t") {
            let result = String(line.dropFirst())
            return result.first == "\t" || result.hasPrefix("    ") ? nil : result
        }
        guard line.hasPrefix("    ") else { return nil }
        let result = String(line.dropFirst(4))
        return result.first == " " || result.first == "\t" ? nil : result
    }

    private static func looksLikeSourceCode(_ line: String) -> Bool {
        let prefixes = [
            "let ", "var ", "func ", "class ", "struct ", "enum ",
            "import ", "return ", "if ", "for ", "while ", "switch ",
            "case ", "print(", "#", "//", "/*", "<",
        ]
        return prefixes.contains { line.hasPrefix($0) }
            || line.contains("\"")
            || line.contains("`")
            || line.hasSuffix(";")
    }

    private static func looksLikeBareLatexEquation(_ line: String) -> Bool {
        let commands = [
            "\\frac", "\\sum", "\\prod", "\\int", "\\lim", "\\left",
            "\\right", "\\sqrt", "\\infty", "\\to", "\\cdot", "\\times",
            "\\nabla", "\\epsilon", "\\theta", "\\mathbb", "\\mathrm",
            "\\begin", "\\end", "\\tfrac", "\\dfrac", "\\text",
        ]
        guard commands.contains(where: { line.contains($0) }) else { return false }
        return line.contains("=") || line.first == "\\"
    }

    /// Models sometimes emit equations inside fences. Two shapes are rescued
    /// outside outer fenced code blocks:
    /// - ```math / ```latex / ```tex — the whole body is LaTeX
    /// - ```text (or bare ```) whose entire body is a single `$…$` span
    private static func convertMathFences(_ text: String) -> String {
        guard text.contains("```") else { return text }
        let slices = lineSlices(in: text)
        var result = ""
        result.reserveCapacity(text.count)
        var outerFence: (marker: Character, minimumLength: Int)?
        var lineIndex = 0

        while lineIndex < slices.count {
            let line = slices[lineIndex]
            let content = text[line.contentRange]

            if let currentFence = outerFence {
                result += text[line.fullRange]
                if isClosingFence(
                    content,
                    marker: currentFence.marker,
                    minimumLength: currentFence.minimumLength)
                {
                    outerFence = nil
                }
                lineIndex += 1
                continue
            }

            if let isExplicitMath = matchMathFenceOpening(content) {
                var closeIndex: Int?
                var scan = lineIndex + 1
                while scan < slices.count {
                    if text[slices[scan].contentRange].wholeMatch(of: /^```[ \t]*$/) != nil {
                        closeIndex = scan
                        break
                    }
                    scan += 1
                }
                if let closeIndex, closeIndex > lineIndex + 1 {
                    let bodyStart = slices[lineIndex + 1].fullRange.lowerBound
                    let bodyEnd = slices[closeIndex - 1].contentRange.upperBound
                    let body = String(text[bodyStart..<bodyEnd])
                    let trailingNewline = text[slices[closeIndex].fullRange].hasSuffix("\n") ? "\n" : ""
                    if isExplicitMath {
                        if !body.isEmpty, body.count <= 2_000 {
                            var latex = body.trimmingCharacters(in: .whitespacesAndNewlines)
                            latex = latex.trimmingCharacters(in: CharacterSet(charactersIn: "$"))
                            result += displayImage(latex) + trailingNewline
                            lineIndex = closeIndex + 1
                            continue
                        }
                    } else if closeIndex == lineIndex + 2,
                              let match = body.wholeMatch(
                                of: /^[ \t]*\$\$?([^$\r\n]{1,300}?)\$\$?[ \t]*$/) {
                        result += displayImage(String(match.1)) + trailingNewline
                        lineIndex = closeIndex + 1
                        continue
                    }
                }
                outerFence = ("`", 3)
                result += text[line.fullRange]
                lineIndex += 1
                continue
            }

            if let opening = openingFence(in: content) {
                outerFence = (opening.marker, opening.length)
            }
            result += text[line.fullRange]
            lineIndex += 1
        }
        return result
    }

    private static func matchMathFenceOpening(_ line: Substring) -> Bool? {
        if line.wholeMatch(of: /^```[ \t]*(?:math|latex|tex)[ \t]*$/) != nil {
            return true
        }
        if line.wholeMatch(of: /^```[ \t]*(?:text)?[ \t]*$/) != nil {
            return false
        }
        return nil
    }

    private static func transform(_ text: String) -> String {
        var output = text

        // Order matters: $$…$$ before $…$; brackets/parens are independent.
        output = output.replacing(/(?s)\$\$(.{1,2000}?)\$\$/) { match in
            math(String(match.1), display: isStandalone(output, match.range))
        }
        output = output.replacing(/(?s)\\\[(.{1,2000}?)\\\]/) { match in
            math(String(match.1), display: isStandalone(output, match.range))
        }
        output = output.replacing(/(?s)\\\((.{1,300}?)\\\)/) { match in
            inlineImage(String(match.1))
        }
        output = replacingSingleDollarMath(in: output)
        output = wrapUnicodeBigOperators(output)
        // `transform` only receives slices outside code blocks, so bare boxed
        // expressions can be converted directly without scanning for fences again.
        output = convertBareBoxed(output)
        return output
    }

    private static func isEscaped(_ text: String, at index: String.Index) -> Bool {
        var backslashes = 0
        var cursor = index
        while cursor > text.startIndex {
            let prev = text.index(before: cursor)
            if text[prev] == "\\" {
                backslashes += 1
                cursor = prev
            } else {
                break
            }
        }
        return !backslashes.isMultiple(of: 2)
    }

    private static func replacingSingleDollarMath(in text: String) -> String {
        guard text.contains("$") else { return text }
        var result = ""
        result.reserveCapacity(text.count)
        var index = text.startIndex

        while index < text.endIndex {
            guard let openIndex = text[index...].firstIndex(of: "$") else {
                result += text[index...]
                break
            }
            result += text[index..<openIndex]
            let afterOpen = text.index(after: openIndex)

            if isEscaped(text, at: openIndex) || afterOpen >= text.endIndex {
                result.append("$")
                index = afterOpen
                continue
            }

            // Scan to the next unescaped `$` on the same line within the span cap.
            var scan = afterOpen
            var closeIndex: String.Index?
            var count = 0
            while scan < text.endIndex, count <= 140 {
                let ch = text[scan]
                if ch == "\n" || ch == "\r" { break }
                if ch == "$", !isEscaped(text, at: scan) {
                    closeIndex = scan
                    break
                }
                scan = text.index(after: scan)
                count += 1
            }

            guard let close = closeIndex else {
                result.append("$")
                index = afterOpen
                continue
            }

            let afterClose = text.index(after: close)
            let charAfterClose: Character? = afterClose < text.endIndex ? text[afterClose] : nil
            let nextIsDigit = charAfterClose.map { $0 >= "0" && $0 <= "9" } ?? false

            let rawInner = text[afterOpen..<close]
            let trimmed = rawInner.trimmingCharacters(in: CharacterSet(charactersIn: " \t"))
            let hasTrailingSpaceBeforeClose = rawInner.last == " " || rawInner.last == "\t"
            let nextIsAlnum = charAfterClose.map { $0.isLetter || $0.isNumber } ?? false

            if !nextIsDigit, !trimmed.isEmpty, trimmed.count <= 120,
               let rendered = renderSingleDollarMath(
                latex: trimmed,
                hasTrailingSpaceBeforeClose: hasTrailingSpaceBeforeClose,
                nextIsAlnum: nextIsAlnum)
            {
                result += rendered
                index = afterClose
            } else {
                // Emit only the opening `$` and advance by one character so a
                // currency amount before real math (`$5 and $x^2$`) still finds
                // the math span instead of consuming its opening `$`.
                result.append("$")
                index = afterOpen
            }
        }

        return result
    }

    private static func renderSingleDollarMath(
        latex: String,
        hasTrailingSpaceBeforeClose: Bool,
        nextIsAlnum: Bool
    ) -> String? {
        // Simple expressions ($i$, $dp[i]$, $dp[0] = 1$) become math-italic
        // Unicode TEXT — it sits on the text baseline perfectly, unlike an
        // image. Must contain a letter so "$100$" stays money-like.
        // Trailing space before the closing `$` followed by an identifier/number
        // pairs two separate `$`-prefixed prose tokens (`$5/day and $ten`, `$a+b and $c`).
        if latex.wholeMatch(of: /[A-Za-z0-9'\[\](),=+\-*\/×·. ]{1,60}/) != nil,
           latex.contains(/[A-Za-z]/),
           !(hasTrailingSpaceBeforeClose && nextIsAlnum),
           !(latex.contains(" ") && latex.wholeMatch(of: /.*[=+\-*\/×·].*/) == nil) {
            return mathItalic(latex)
        }
        // Paired abs bars (`$|Pos(B) - Pos(D)| = 1$`) are math, but a lone
        // prose pipe is not. Do not add `|` to the italic charset — that
        // path is text, and this span needs a math image.
        if looksLikePairedPipeAbs(latex) {
            return inlineImage(latex)
        }
        // `$P ⇔ Q$` has no TeX commands; SwaTex still typesets the Unicode.
        if containsMathUnicode(latex) {
            return inlineImage(latex)
        }
        // Anything with real LaTeX syntax renders as an image.
        guard latex.contains(/[\\^_{}<>]/) else { return nil }
        return inlineImage(latex)
    }

    /// Unicode math in a `$…$` span with no TeX commands. Prose operators
    /// stay as text and draw through the font cascade.
    private static func containsMathUnicode(_ text: String) -> Bool {
        text.unicodeScalars.contains { $0.properties.isMath && $0.value > 0x7F }
    }

    /// Unicode Σ/∑/Π/∏/∫ plus a subscript and/or superscript become inline
    /// math images. Lone letters with no script stay literal.
    private static func wrapUnicodeBigOperators(_ text: String) -> String {
        text.replacing(
            /([Σ∑Π∏∫])(_\{[^}\n]{1,80}\}(?:\^\{[^}\n]{1,40}\})?|\^\{[^}\n]{1,40}\}(?:_\{[^}\n]{1,80}\})?)/
        ) { match in
            let command: String
            switch String(match.1) {
            case "Σ", "∑": command = "\\sum"
            case "Π", "∏": command = "\\prod"
            default: command = "\\int"
            }
            return inlineImage(command + String(match.2))
        }
    }

    /// True for a dollar span whose pipes are paired abs/norm bars and the
    /// rest of the span looks like an expression. A single prose pipe
    /// (`$a | b$`) and table-like `$| a | b | c |$` stay literal; currency
    /// spans never reach here because they have no `|`.
    private static func looksLikePairedPipeAbs(_ latex: String) -> Bool {
        let pipeCount = latex.reduce(into: 0) { count, character in
            if character == "|" { count += 1 }
        }
        guard pipeCount >= 2, pipeCount.isMultiple(of: 2) else { return false }
        if latex.contains(/[=+\-*\/^_{}\\<>]/) || latex.contains(/[A-Za-z]\(/) {
            return true
        }
        return pipeCount == 2 && latex.contains(/\|[A-Za-z0-9'\[\](),. ]+\|/)
    }

    /// Display or inline rendering chosen by position. Models often emit
    /// `\[…\]`/`$$…$$` right after a lead-in ("…in one line: \[ X \]"); a span
    /// embedded in a text line must stay inline on that line, not break into a
    /// centered block. Only a span alone on its own line(s) becomes display.
    private static func math(_ latex: String, display: Bool) -> String {
        display ? displayImage(latex) : inlineImage(latex)
    }

    /// True when the span is the only non-whitespace content on its line(s) —
    /// i.e. it forms its own block rather than trailing a colon in a sentence.
    private static func isStandalone(_ text: String, _ range: Range<String.Index>) -> Bool {
        let lineStart = text[..<range.lowerBound].lastIndex(of: "\n")
            .map { text.index(after: $0) } ?? text.startIndex
        let lineEnd = text[range.upperBound...].firstIndex(of: "\n") ?? text.endIndex
        return text[lineStart..<range.lowerBound].allSatisfy(" \t\r".contains)
            && text[range.upperBound..<lineEnd].allSatisfy(" \t\r".contains)
    }

    private static func convertBareBoxed(_ text: String) -> String {
        var rest = text
        var result = ""
        while let range = firstBoxed(in: rest) {
            result += rest[..<range.lowerBound] + inlineImage(String(rest[range]))
            rest = String(rest[range.upperBound...])
        }
        return result + rest
    }

    /// Locates the first `\boxed{X}` span, walking nested braces so X may itself
    /// contain `{…}`. Returns the full span's range, or nil when absent or
    /// unbalanced.
    private static func firstBoxed(in text: String) -> Range<String.Index>? {
        guard let start = text.range(of: #"\boxed{"#) else { return nil }
        var depth = 1
        var index = start.upperBound
        while index < text.endIndex, depth > 0 {
            switch text[index] {
            case "{": depth += 1
            case "}": depth -= 1
            default: break
            }
            if depth == 0 { break }
            index = text.index(after: index)
        }
        guard depth == 0 else { return nil }
        return start.lowerBound..<text.index(after: index)
    }

    /// Maps ASCII letters to their MATHEMATICAL ITALIC code points, leaving
    /// digits and symbols untouched.
    private static func mathItalic(_ text: String) -> String {
        String(text.flatMap { char -> [Character] in
            guard let scalar = char.unicodeScalars.first, char.unicodeScalars.count == 1 else {
                return [char]
            }
            let value: UInt32
            switch scalar.value {
            case 0x27:  // "'" → PRIME, so f'(x) typesets as f′(x)
                value = 0x2032
            case 0x68:  // "h" has no slot in the italic block (Planck constant).
                value = 0x210E
            case 0x41...0x5A:  // A–Z
                value = 0x1D434 + (scalar.value - 0x41)
            case 0x61...0x7A:  // a–z
                value = 0x1D44E + (scalar.value - 0x61)
            default:
                return [char]
            }
            return [Character(UnicodeScalar(value)!)]
        })
    }

    private static func displayImage(_ latex: String) -> String {
        "\n\n![math](swiftmath://d/\(base64URL(latex)))\n\n"
    }

    private static func inlineImage(_ latex: String) -> String {
        "![math](swiftmath://i/\(base64URL(latex)))"
    }

    static func base64URL(_ text: String) -> String {
        Data(text.utf8).base64EncodedString()
            .replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "=", with: "")
    }

    static func decodeBase64URL(_ encoded: String) -> String? {
        var base64 = encoded
            .replacingOccurrences(of: "-", with: "+")
            .replacingOccurrences(of: "_", with: "/")
        while base64.count % 4 != 0 { base64 += "=" }
        guard let data = Data(base64Encoded: base64) else { return nil }
        return String(data: data, encoding: .utf8)
    }
}
