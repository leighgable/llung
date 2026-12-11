import Foundation

/// One item of a markdown list.
public struct MarkdownListItem: Equatable {
    /// Nesting level, 0 for the outermost list.
    public var depth: Int
    /// The marker as written: `-`, `*`, `+`, `1.`, `2)`.
    public var marker: String
    public var text: String

    public init(depth: Int, marker: String, text: String) {
        self.depth = depth
        self.marker = marker
        self.text = text
    }
}

/// A block of a markdown document. Text payloads keep their inline
/// markup.
public enum MarkdownBlock: Equatable {
    case paragraph(String)
    case heading(level: Int, text: String)
    case code(language: String, text: String)
    case list([MarkdownListItem])
    case quote(String)
    case table(header: [String], rows: [[String]])
    case rule
}

/// Split markdown into blocks: fenced code, headings, lists, quotes,
/// pipe tables, rules and paragraphs. A fence left open runs to the end
/// of the text. Line breaks inside a paragraph are kept.
public func parseMarkdown(_ source: String) -> [MarkdownBlock] {
    var blocks: [MarkdownBlock] = []
    var paragraph: [String] = []
    let lines = source.components(separatedBy: "\n")
    var index = 0

    func flush() {
        if !paragraph.isEmpty {
            blocks.append(.paragraph(paragraph.joined(separator: "\n")))
            paragraph = []
        }
    }

    while index < lines.count {
        let line = lines[index]
        let trimmed = line.trimmingCharacters(in: .whitespaces)

        if let fence = fenceMarker(trimmed) {
            flush()
            let language = String(trimmed.dropFirst(fence.count)).trimmingCharacters(in: .whitespaces)
            var body: [String] = []
            index += 1
            while index < lines.count {
                if lines[index].trimmingCharacters(in: .whitespaces).hasPrefix(fence) {
                    index += 1
                    break
                }
                body.append(lines[index])
                index += 1
            }
            blocks.append(.code(language: language, text: body.joined(separator: "\n")))
            continue
        }

        if trimmed.isEmpty {
            flush()
            index += 1
            continue
        }

        if let (level, text) = headingParts(trimmed) {
            flush()
            blocks.append(.heading(level: level, text: text))
            index += 1
            continue
        }

        if paragraph.isEmpty, isRule(trimmed) {
            blocks.append(.rule)
            index += 1
            continue
        }

        if trimmed.hasPrefix(">") {
            flush()
            var quoted: [String] = []
            while index < lines.count {
                let next = lines[index].trimmingCharacters(in: .whitespaces)
                guard next.hasPrefix(">") else { break }
                quoted.append(String(next.dropFirst()).trimmingCharacters(in: .whitespaces))
                index += 1
            }
            blocks.append(.quote(quoted.joined(separator: "\n")))
            continue
        }

        if listParts(line) != nil {
            flush()
            var items: [MarkdownListItem] = []
            while index < lines.count {
                let next = lines[index]
                if let item = listParts(next) {
                    items.append(item)
                } else if !next.trimmingCharacters(in: .whitespaces).isEmpty,
                          next.hasPrefix(" ") || next.hasPrefix("\t"),
                          !items.isEmpty {
                    items[items.count - 1].text += " " + next.trimmingCharacters(in: .whitespaces)
                } else {
                    break
                }
                index += 1
            }
            blocks.append(.list(items))
            continue
        }

        if trimmed.contains("|"), index + 1 < lines.count, isTableSeparator(lines[index + 1]) {
            flush()
            let header = tableCells(trimmed)
            var rows: [[String]] = []
            index += 2
            while index < lines.count {
                let next = lines[index].trimmingCharacters(in: .whitespaces)
                guard next.contains("|") else { break }
                rows.append(tableCells(next))
                index += 1
            }
            blocks.append(.table(header: header, rows: rows))
            continue
        }

        paragraph.append(line)
        index += 1
    }
    flush()
    return blocks
}

/// The fence that opens a code block on this line: three or more
/// backticks or tildes.
private func fenceMarker(_ trimmed: String) -> String? {
    for mark in ["`", "~"] as [Character] {
        let run = trimmed.prefix { $0 == mark }
        if run.count >= 3 { return String(run) }
    }
    return nil
}

private func headingParts(_ trimmed: String) -> (Int, String)? {
    let hashes = trimmed.prefix { $0 == "#" }
    guard (1...6).contains(hashes.count) else { return nil }
    let rest = trimmed.dropFirst(hashes.count)
    guard rest.first == " " else { return nil }
    return (hashes.count, rest.trimmingCharacters(in: .whitespaces))
}

private func isRule(_ trimmed: String) -> Bool {
    let marks = trimmed.filter { $0 != " " }
    guard marks.count >= 3, let first = marks.first, "-*_".contains(first) else { return false }
    return marks.allSatisfy { $0 == first }
}

private func listParts(_ line: String) -> MarkdownListItem? {
    let indent = line.prefix { $0 == " " || $0 == "\t" }
    let width = indent.reduce(0) { $0 + ($1 == "\t" ? 4 : 1) }
    let rest = line.dropFirst(indent.count)
    guard let space = rest.firstIndex(of: " ") else { return nil }
    let marker = String(rest[..<space])
    let bullet = marker == "-" || marker == "*" || marker == "+"
    let digits = marker.dropLast()
    let numbered = (marker.hasSuffix(".") || marker.hasSuffix(")"))
        && !digits.isEmpty && digits.count <= 9 && digits.allSatisfy(\.isNumber)
    guard bullet || numbered else { return nil }
    let text = rest[space...].trimmingCharacters(in: .whitespaces)
    guard !text.isEmpty else { return nil }
    return MarkdownListItem(depth: width / 2, marker: marker, text: text)
}

private func isTableSeparator(_ line: String) -> Bool {
    let trimmed = line.trimmingCharacters(in: .whitespaces)
    guard trimmed.contains("-"), trimmed.contains("|") else { return false }
    return trimmed.allSatisfy { "|-: ".contains($0) }
}

private func tableCells(_ trimmed: String) -> [String] {
    var body = Substring(trimmed)
    if body.hasPrefix("|") { body = body.dropFirst() }
    if body.hasSuffix("|") { body = body.dropLast() }
    return body.split(separator: "|", omittingEmptySubsequences: false)
        .map { $0.trimmingCharacters(in: .whitespaces) }
}

/// Inline markdown (emphasis, code spans, links) as attributed text.
/// Text that does not parse is returned as written.
public func inlineMarkdown(_ text: String) -> AttributedString {
    let options = AttributedString.MarkdownParsingOptions(
        interpretedSyntax: .inlineOnlyPreservingWhitespace,
        failurePolicy: .returnPartiallyParsedIfPossible
    )
    return (try? AttributedString(markdown: text, options: options)) ?? AttributedString(text)
}
