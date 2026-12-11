import LlungKit
import SwiftUI

/// One row of the chat panel.
struct ChatRowView: View, Equatable {
    let row: ChatRow
    /// Whether the avatar, name and time are drawn. Off for a row that
    /// continues the previous sender's run.
    let showsHeader: Bool

    var body: some View {
        if case let .notice(text) = row.content {
            NoticeView(text: text)
                .padding(.top, 6)
        } else {
            HStack(alignment: .top, spacing: 10) {
                if showsHeader {
                    AvatarView(senderId: row.senderId, name: row.senderName)
                } else {
                    Color.clear.frame(width: 32, height: 1)
                }
                VStack(alignment: .leading, spacing: 4) {
                    if showsHeader { header }
                    content
                }
                Spacer(minLength: 0)
            }
            .padding(.top, showsHeader ? 12 : 4)
        }
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 6) {
            Text(row.senderName.isEmpty ? "unknown" : row.senderName)
                .fontWeight(.semibold)
            if row.fromAgent {
                Text("agent")
                    .font(.caption2)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(.quaternary, in: Capsule())
            }
            if let date = row.date {
                Text(date, format: Self.timeFormat(for: date))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    /// Time alone for today, date and time otherwise.
    static func timeFormat(for date: Date) -> Date.FormatStyle {
        Calendar.current.isDateInToday(date)
            ? .dateTime.hour().minute()
            : .dateTime.month(.abbreviated).day().hour().minute()
    }

    @ViewBuilder
    private var content: some View {
        switch row.content {
        case let .text(text):
            MarkdownView(text)
        case let .media(attachment, caption):
            AttachmentView(attachment: attachment, caption: caption)
        case let .tool(run):
            ToolRunView(run: run)
        case let .stream(text, thought):
            StreamView(text: text, thought: thought)
        case .notice:
            EmptyView()
        }
    }
}

/// A system line: command output, a warning, a hint. Monospaced so
/// column-aligned output and character plots keep their shape.
struct NoticeView: View {
    let text: String

    var body: some View {
        Text(text)
            .font(.chatMono)
            .foregroundStyle(.secondary)
            .textSelection(.enabled)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.leading, 42)
    }
}

/// Live agent output: the reply so far, or a spinner with the end of
/// the reasoning while no reply text has arrived.
struct StreamView: View {
    let text: String
    let thought: String

    var body: some View {
        if text.isEmpty {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                ProgressView().controlSize(.small)
                Text(thought.isEmpty ? "working…" : String(thought.suffix(240)))
                    .font(.callout)
                    .italic()
                    .foregroundStyle(.secondary)
                    .lineLimit(3)
            }
        } else {
            MarkdownView(text)
        }
    }
}

/// An attachment: images inline, other files as a labelled chip.
struct AttachmentView: View {
    let attachment: AttachmentDto
    let caption: String

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            if attachment.kind == "Image" {
                CachedImage(cid: attachment.cid, label: attachment.filename)
                    .frame(maxWidth: 420, maxHeight: 420, alignment: .leading)
                    .clipShape(RoundedRectangle(cornerRadius: 6))
            } else {
                Label(
                    "\(attachment.filename) · \(ByteCountFormatter.string(fromByteCount: Int64(attachment.sizeBytes), countStyle: .file))",
                    systemImage: "doc"
                )
                .padding(8)
                .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 6))
            }
            if !caption.isEmpty {
                MarkdownView(caption)
            }
        }
    }
}

/// A tool call and its output, in monospace. Short output and plots
/// start open; long output starts folded.
struct ToolRunView: View {
    let run: ToolRun
    /// The operator's choice, once they folded or unfolded the panel.
    @State private var chosen: Bool?

    private var opensByDefault: Bool {
        guard let output = run.output else { return false }
        return run.name.contains("plot") || output.split(separator: "\n").count <= 12
    }

    var body: some View {
        let expanded = Binding(
            get: { chosen ?? opensByDefault },
            set: { chosen = $0 }
        )
        DisclosureGroup(isExpanded: expanded) {
            VStack(alignment: .leading, spacing: 6) {
                if !run.arguments.isEmpty {
                    Text(Self.pretty(run.arguments))
                        .font(.chatMono)
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                }
                if let output = run.output, !output.isEmpty {
                    ScrollView([.vertical, .horizontal]) {
                        Text(output)
                            .font(.chatMono)
                            .textSelection(.enabled)
                    }
                    .defaultScrollAnchor(.topLeading)
                    .frame(maxWidth: .infinity, maxHeight: 360, alignment: .leading)
                }
            }
            .padding(.top, 4)
        } label: {
            HStack(spacing: 6) {
                status
                Text(run.name).font(.chatMono).fontWeight(.semibold)
                Text(Self.oneLine(run.arguments))
                    .font(.chatMono)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.tail)
            }
        }
        .padding(8)
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 6))
    }

    @ViewBuilder
    private var status: some View {
        if run.output == nil {
            ProgressView().controlSize(.small)
        } else if run.failed {
            Image(systemName: "xmark.circle.fill")
                .foregroundStyle(.red)
                .accessibilityLabel("failed")
        } else {
            Image(systemName: "checkmark.circle.fill")
                .foregroundStyle(.green)
                .accessibilityLabel("finished")
        }
    }

    /// JSON arguments indented; anything else as written.
    static func pretty(_ arguments: String) -> String {
        guard let data = arguments.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data),
              let out = try? JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]),
              let text = String(data: out, encoding: .utf8)
        else { return arguments }
        return text
    }

    static func oneLine(_ arguments: String) -> String {
        arguments.split(whereSeparator: \.isNewline).joined(separator: " ")
    }
}
