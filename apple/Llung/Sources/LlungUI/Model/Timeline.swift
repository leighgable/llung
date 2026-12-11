import Foundation
import LlungKit

/// One tool call with its response, once that has arrived.
public struct ToolRun: Equatable {
    public var name: String
    /// The call's arguments as the agent wrote them (JSON text).
    public var arguments: String
    /// The tool's output; `nil` while the tool runs.
    public var output: String?
    public var failed: Bool

    public init(name: String, arguments: String, output: String? = nil, failed: Bool = false) {
        self.name = name
        self.arguments = arguments
        self.output = output
        self.failed = failed
    }
}

/// One row of the chat panel.
public struct ChatRow: Identifiable, Equatable {
    public enum Content: Equatable {
        /// A human or agent message (markdown).
        case text(String)
        /// A message with an attachment and its caption.
        case media(AttachmentDto, caption: String)
        /// A system line: command output, a warning, a hint.
        case notice(String)
        case tool(ToolRun)
        /// Live agent output: the reply so far and the reasoning so far.
        case stream(text: String, thought: String)
    }

    public let id: String
    public var senderId: String
    public var senderName: String
    public var fromAgent: Bool
    public var date: Date?
    public var content: Content

    public init(
        id: String,
        senderId: String = "",
        senderName: String = "",
        fromAgent: Bool = false,
        date: Date? = nil,
        content: Content
    ) {
        self.id = id
        self.senderId = senderId
        self.senderName = senderName
        self.fromAgent = fromAgent
        self.date = date
        self.content = content
    }

    /// Whether the row shows a sender (avatar, name, time).
    public var hasSender: Bool {
        if case .notice = content { return false }
        return true
    }
}

/// The rows of one topic's chat panel, reduced from core events.
///
/// Message rows come from the core (history and live messages). Local
/// rows (notices, direct messages and live streams) exist only here
/// and keep their place among the messages across history reloads.
public struct Timeline: Equatable {
    public private(set) var topic: String
    public private(set) var rows: [ChatRow] = []
    /// Older messages of the topic that are not loaded.
    public private(set) var earlier: Int = 0

    /// Ids of every message folded in, tool responses included.
    private var messageIds: Set<String> = []
    private var localIds: Set<String> = []
    private var localCounter = 0

    public init(topic: String = "") {
        self.topic = topic
    }

    /// Drop every row and show `topic`.
    public mutating func reset(topic: String) {
        self = Timeline(topic: topic)
    }

    // MARK: Messages

    /// Replace the message rows with `messages` (oldest first). Each
    /// local row stays after the nearest message before it that is
    /// among `messages`, or at the top when there is none. A stream
    /// whose message is among `messages` is dropped.
    public mutating func replaceHistory(topic: String, messages: [MessageDto], earlier: Int) {
        let ids = Set(messages.map(\.id))
        var top: [ChatRow] = []
        var following: [String: [ChatRow]] = [:]
        var kept: Set<String> = []
        var anchor: String?
        for row in rows {
            if localIds.contains(row.id) {
                guard !ids.contains(row.id) else { continue }
                kept.insert(row.id)
                if let anchor {
                    following[anchor, default: []].append(row)
                } else {
                    top.append(row)
                }
            } else if ids.contains(row.id) {
                anchor = row.id
            }
        }

        self.topic = topic
        self.earlier = earlier
        rows = top
        messageIds = []
        localIds = kept
        for message in messages {
            fold(message)
            rows.append(contentsOf: following[message.id] ?? [])
        }
    }

    /// Add a live message. A stream with the same id is replaced by it;
    /// a message already present is ignored.
    public mutating func append(_ message: MessageDto) {
        removeLocal(message.id)
        fold(message)
    }

    private mutating func fold(_ message: MessageDto) {
        guard messageIds.insert(message.id).inserted else { return }
        let date = message.timestamp > 0
            ? Date(timeIntervalSince1970: TimeInterval(message.timestamp))
            : nil
        func row(_ content: ChatRow.Content, agent: Bool = false) -> ChatRow {
            ChatRow(
                id: message.id,
                senderId: message.senderId,
                senderName: message.senderName,
                fromAgent: agent,
                date: date,
                content: content
            )
        }
        switch message.kind {
        case .human:
            rows.append(row(.text(message.content)))
        case .agent:
            rows.append(row(.text(message.content), agent: true))
        case .media:
            if let attachment = message.attachment {
                rows.append(row(.media(attachment, caption: message.content)))
            } else {
                rows.append(row(.text(message.content)))
            }
        case .system:
            rows.append(ChatRow(id: message.id, date: date, content: .notice(message.content)))
        case let .toolCall(toolName, arguments):
            rows.append(row(.tool(ToolRun(name: toolName, arguments: arguments)), agent: true))
        case let .toolResponse(toolName, error):
            if let parent = message.parentId,
               let index = rows.lastIndex(where: { $0.id == parent }),
               case var .tool(run) = rows[index].content {
                run.output = message.content
                run.failed = error
                rows[index].content = .tool(run)
            } else {
                let run = ToolRun(name: toolName, arguments: "", output: message.content, failed: error)
                rows.append(row(.tool(run), agent: true))
            }
        case .notes:
            break
        }
    }

    /// Show `name` on every row sent by `senderId`.
    public mutating func rename(senderId: String, name: String) {
        for index in rows.indices where rows[index].senderId == senderId && rows[index].hasSender {
            rows[index].senderName = name
        }
    }

    // MARK: Local rows

    /// Add a system line at the end.
    public mutating func notice(_ text: String) {
        localCounter += 1
        addLocal(ChatRow(id: "local-\(localCounter)", content: .notice(text)))
    }

    /// Add a direct message at the end. It is shown, not stored.
    public mutating func direct(senderId: String, name: String, text: String) {
        localCounter += 1
        addLocal(ChatRow(
            id: "local-\(localCounter)",
            senderId: senderId,
            senderName: name,
            date: Date(),
            content: .text(text)
        ))
    }

    /// Fold one unit of live agent output into the stream row for
    /// `messageId`. Output for a message already present is ignored.
    public mutating func stream(
        _ state: StreamState,
        messageId: String,
        senderId: String,
        sender: String,
        delta: String
    ) {
        guard !messageIds.contains(messageId) else { return }
        let index = rows.lastIndex { $0.id == messageId && localIds.contains($0.id) }
        switch state {
        case .working:
            if index == nil { startStream(messageId, senderId: senderId, sender: sender) }
        case .thought:
            guard let index, case let .stream(text, thought) = rows[index].content else { return }
            rows[index].content = .stream(text: text, thought: thought + delta)
        case .delta:
            let at = index ?? startStream(messageId, senderId: senderId, sender: sender)
            guard case let .stream(text, thought) = rows[at].content else { return }
            rows[at].content = .stream(text: text + delta, thought: thought)
            if rows[at].senderName.isEmpty {
                rows[at].senderId = senderId
                rows[at].senderName = sender
            }
        case .retract:
            removeLocal(messageId)
        }
    }

    @discardableResult
    private mutating func startStream(_ id: String, senderId: String, sender: String) -> Int {
        addLocal(ChatRow(
            id: id,
            senderId: senderId,
            senderName: sender,
            fromAgent: true,
            date: Date(),
            content: .stream(text: "", thought: "")
        ))
        return rows.count - 1
    }

    private mutating func addLocal(_ row: ChatRow) {
        localIds.insert(row.id)
        rows.append(row)
    }

    private mutating func removeLocal(_ id: String) {
        guard localIds.remove(id) != nil else { return }
        rows.removeAll { $0.id == id }
    }
}
