import Foundation
import LlungKit

/// Text operations of the message input.
public enum InputEditing {
    /// `text` with the UTF-8 byte range `start..<end` replaced by
    /// `replacement`. A range outside the text, reversed, or cutting a
    /// character leaves the text unchanged.
    public static func replacing(_ text: String, start: Int, end: Int, with replacement: String) -> String {
        let utf8 = text.utf8
        guard start >= 0, start <= end, end <= utf8.count,
              let from = utf8.index(utf8.startIndex, offsetBy: start).samePosition(in: text),
              let to = utf8.index(utf8.startIndex, offsetBy: end).samePosition(in: text)
        else { return text }
        return text.replacingCharacters(in: from..<to, with: replacement)
    }

    /// `text` after accepting `item` of `completion`.
    public static func accepting(_ item: CompletionItemDto, of completion: CompletionDto, in text: String) -> String {
        replacing(
            text,
            start: Int(completion.replaceStart),
            end: Int(completion.replaceEnd),
            with: item.replace
        )
    }

    /// The `/attach` line that sends the file at `path`.
    public static func attachLine(path: String) -> String {
        path.contains(" ") ? "/attach \"\(path)\"" : "/attach \(path)"
    }

    /// The `/agent spawn` option terms for a spawn form. Empty values
    /// are left out.
    public static func spawnTerms(backend: String, model: String, thinking: String, save: Bool) -> [String] {
        var terms: [String] = []
        if !backend.isEmpty { terms.append("backend=\(backend)") }
        let model = model.trimmingCharacters(in: .whitespaces)
        if !model.isEmpty { terms.append("model=\(model)") }
        if !thinking.isEmpty { terms.append("thinking=\(thinking)") }
        if save { terms.append("--save") }
        return terms
    }

    /// Whether the spawn form accepts `name`: not empty, no whitespace,
    /// no `=`, and not starting with `-`, `/`, `#` or `@`.
    public static func isAgentName(_ name: String) -> Bool {
        guard let first = name.first, !"-/#@".contains(first) else { return false }
        return !name.contains { $0.isWhitespace || $0 == "=" }
    }
}
