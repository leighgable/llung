import Foundation
import LlungKit
import Observation

/// A permission prompt awaiting the operator's answer.
public enum PromptRequest: Identifiable, Equatable {
    /// An agent on this machine asks.
    case local(PermissionPromptDto)
    /// An agent on a host this device owns asks.
    case remote(RemotePrompt)

    public var id: String {
        switch self {
        case let .local(prompt): return "local\u{0}\(prompt.agentId)\u{0}\(prompt.effect)\u{0}\(prompt.summary)"
        case let .remote(prompt): return "remote\u{0}\(prompt.requestId)"
        }
    }
}

/// A prompt forwarded from another machine.
public struct RemotePrompt: Equatable {
    public var requestId: String
    public var agent: String
    public var effect: String
    public var tier: String
    public var summary: String
    public var allowStanding: Bool
    public var expiresAt: Date
    public var hostMachine: String
}

/// The app state: reduces core events into what the views draw and
/// forwards the operator's actions to the core.
@MainActor
@Observable
public final class AppModel {
    public enum Phase: Equatable {
        case starting
        case needsRegistration
        case ready
        case failed(String)
    }

    /// How many messages one history page adds.
    public static let historyPage: UInt32 = 200

    public private(set) var phase: Phase = .starting
    public private(set) var snapshot: ClientSnapshot?
    public private(set) var timeline = Timeline()
    /// Messages received per topic since it was last shown.
    public private(set) var unread: [String: Int] = [:]
    public private(set) var localPrompt: PermissionPromptDto?
    public private(set) var remotePrompts: [RemotePrompt] = []
    /// The provider an API key is being asked for, while the key sheet
    /// is up.
    public var keyEntryProvider: String?
    /// The message input.
    public var draft = ""
    public private(set) var completion: CompletionDto?
    public private(set) var completionSelection = 0
    public let images = ImageStore()
    /// Counts the lines sent from the input.
    public private(set) var sentCount = 0

    /// Called when the core asks the app to quit (`/quit`).
    @ObservationIgnored public var onQuit: () -> Void = {}

    @ObservationIgnored private var client: ChatClient?
    @ObservationIgnored private var eventTask: Task<Void, Never>?
    @ObservationIgnored private var pollTask: Task<Void, Never>?
    @ObservationIgnored private var refreshTask: Task<Void, Never>?
    @ObservationIgnored private var refreshAgain = false
    @ObservationIgnored private var historyLimit = AppModel.historyPage
    /// The draft the picker was dismissed for; it stays hidden until
    /// the draft differs.
    @ObservationIgnored private var dismissedDraft: String?

    public init() {}

    /// The prompt to show: the local one first, then forwarded ones in
    /// arrival order.
    public var activePrompt: PromptRequest? {
        if let localPrompt { return .local(localPrompt) }
        return remotePrompts.first.map(PromptRequest.remote)
    }

    public var currentTopic: String { timeline.topic }

    // MARK: Lifecycle

    /// Open the desktop account and start following its events. Does
    /// nothing once a client is attached.
    public func start(relays: [String] = []) {
        guard client == nil, phase == .starting else { return }
        Task {
            let result = await Task.detached { () -> Result<LlungClient, Error> in
                Result {
                    try LlungClient(config: ClientConfig.desktopAccount(relays: relays))
                }
            }.value
            switch result {
            case let .success(live):
                attach(live, events: live.events)
            case let .failure(error):
                phase = .failed(Self.describe(error))
            }
        }
    }

    /// Follow `events` and send actions to `client`.
    public func attach(_ client: ChatClient, events: AsyncStream<FfiEvent>) {
        self.client = client
        images.connect { cid in try? client.image(cid: cid) }
        eventTask = Task { [weak self] in
            for await event in events {
                self?.apply(event)
            }
        }
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(1))
                self?.refreshSnapshot()
            }
        }
    }

    /// Stop the core and wait up to five seconds for it to finish.
    public func shutdown() {
        eventTask?.cancel()
        pollTask?.cancel()
        client?.shutdownAndWait(seconds: 5)
        client = nil
    }

    // MARK: Events

    /// Fold one core event into the state.
    public func apply(_ event: FfiEvent) {
        switch event {
        case let .ready(_, _, topic):
            phase = .ready
            show(topic: topic)
        case .needsRegistration:
            phase = .needsRegistration
        case let .notice(text):
            timeline.notice(text)
        case let .message(message, view):
            switch view {
            case .render:
                timeline.append(message)
            case .otherBranch:
                timeline.notice("new message on another branch")
            case .offTopic:
                if Self.countsAsUnread(message), !isSelf(message.senderId) {
                    unread[message.topic, default: 0] += 1
                }
            }
        case let .historyMerged(newCount):
            if newCount > 0 { requestHistory() }
        case let .imageCached(cid):
            images.invalidate(cid)
        case let .peerRenamed(beingId, name):
            timeline.rename(senderId: beingId, name: name)
        case let .topicJoined(topic):
            show(topic: topic)
        case let .directMessage(senderId, name, text):
            timeline.direct(senderId: senderId, name: name, text: text)
        case let .permissionRequested(prompt):
            localPrompt = prompt
        case .permissionSettled:
            localPrompt = nil
        case let .stream(state, topic, messageId, senderId, sender, delta):
            if topic == timeline.topic {
                timeline.stream(state, messageId: messageId, senderId: senderId, sender: sender, delta: delta)
            }
        case let .history(topic, messages, earlier):
            unread[topic] = nil
            timeline.replaceHistory(topic: topic, messages: messages, earlier: Int(earlier))
        case let .keyEntryRequested(provider):
            keyEntryProvider = provider
        case .quitRequested:
            onQuit()
        case let .fatal(message):
            phase = .failed(message)
        case let .remotePermissionAsk(requestId, agent, effect, tier, summary, allowStanding, expiresAt, hostMachine):
            remotePrompts.removeAll { $0.requestId == requestId }
            remotePrompts.append(RemotePrompt(
                requestId: requestId,
                agent: agent,
                effect: effect,
                tier: tier,
                summary: summary,
                allowStanding: allowStanding,
                expiresAt: Date(timeIntervalSince1970: TimeInterval(expiresAt)),
                hostMachine: hostMachine
            ))
        case let .remotePermissionSettled(requestId):
            remotePrompts.removeAll { $0.requestId == requestId }
        }
        refreshSnapshot()
    }

    private static func countsAsUnread(_ message: MessageDto) -> Bool {
        switch message.kind {
        case .human, .agent, .media: return true
        case .system, .notes, .toolCall, .toolResponse: return false
        }
    }

    /// Empty the panel for `topic` and ask for its first history page.
    private func show(topic: String) {
        timeline.reset(topic: topic)
        unread[topic] = nil
        historyLimit = Self.historyPage
        requestHistory()
    }

    private func requestHistory() {
        perform { try $0.requestHistory(limit: self.historyLimit) }
    }

    /// Fetch a fresh snapshot off the main thread. Calls made while a
    /// fetch runs are folded into one more fetch.
    private func refreshSnapshot() {
        guard let client else { return }
        if refreshTask != nil {
            refreshAgain = true
            return
        }
        refreshTask = Task { [weak self] in
            repeat {
                self?.refreshAgain = false
                let fresh = await Task.detached { try? client.snapshot() }.value
                self?.adopt(fresh)
            } while self?.refreshAgain == true
            self?.refreshTask = nil
        }
    }

    private func adopt(_ fresh: ClientSnapshot?) {
        guard let fresh, fresh != snapshot else { return }
        snapshot = fresh
        if phase == .ready, fresh.currentTopic != timeline.topic {
            show(topic: fresh.currentTopic)
        }
    }

    /// The avatar image id of the peer `senderId`, if it has one.
    public func avatarCid(for senderId: String) -> String? {
        snapshot?.peers.first { $0.id == senderId }?.avatarCid
    }

    /// Whether `senderId` is this device or this account.
    private func isSelf(_ senderId: String) -> Bool {
        guard let snapshot else { return false }
        return senderId == snapshot.peerId || senderId == snapshot.selfBeingId
    }

    // MARK: Actions

    /// Send the draft as a message or command and clear it.
    public func send() {
        let line = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !line.isEmpty else { return }
        draft = ""
        completion = nil
        dismissedDraft = nil
        sentCount += 1
        submit(line)
    }

    /// Run one line as if it were typed into the input.
    public func submit(_ line: String) {
        perform { try $0.submit(line) }
    }

    public func join(_ topic: String) {
        let name = topic.trimmingCharacters(in: .whitespaces).drop { $0 == "#" }
        guard !name.isEmpty, name != timeline.topic else { return }
        submit("/join #\(name)")
    }

    /// Load one more page of older messages.
    public func loadEarlier() {
        historyLimit += Self.historyPage
        requestHistory()
    }

    /// Create the account. Returns the failure text, or `nil` on
    /// success.
    public func register(name: String, avatarPath: String?) async -> String? {
        guard let client else { return "the client is not running" }
        return await Task.detached { () -> String? in
            do {
                try client.register(name: name, avatarPath: avatarPath)
                return nil
            } catch {
                return Self.describe(error)
            }
        }.value
    }

    /// Answer `prompt`.
    public func answer(_ prompt: PromptRequest, _ answer: PermissionAnswerDto) {
        switch prompt {
        case .local:
            perform { try $0.answer(answer) }
        case let .remote(remote):
            remotePrompts.removeAll { $0.requestId == remote.requestId }
            perform { try $0.answerRemote(requestId: remote.requestId, answer) }
        }
    }

    public func spawnAgent(_ name: String, terms: [String]) {
        perform { try $0.spawnAgent(name, terms: terms) }
    }

    /// Abort the running turn of `agent`, or of every agent.
    public func stopAgents(_ agent: String? = nil) {
        perform { try $0.stopAgents(agent) }
    }

    public func storeKey(_ provider: String, key: String) {
        perform { try $0.storeKey(provider, key: key) }
    }

    public func deleteKey(_ provider: String) {
        perform { try $0.deleteKey(provider) }
    }

    /// Send the file at `path` to the current topic.
    public func attach(path: String) {
        submit(InputEditing.attachLine(path: path))
    }

    /// Which providers have an API key configured; empty when the core
    /// does not answer.
    public func keyStatus() async -> [KeyStatusDto] {
        guard let client else { return [] }
        return await Task.detached { (try? client.keyStatus()) ?? [] }.value
    }

    /// What the local model server lists; `nil` when the core does not
    /// answer or this build hosts no agents.
    public func modelServerStatus() async -> ModelServerStatusDto? {
        guard let client else { return nil }
        return await Task.detached { (try? client.modelServerStatus()) ?? nil }.value
    }

    private func perform(_ action: (ChatClient) throws -> Void) {
        guard let client else {
            timeline.notice("the client is not running")
            return
        }
        do {
            try action(client)
        } catch {
            timeline.notice("✗ \(Self.describe(error))")
        }
    }

    nonisolated static func describe(_ error: Error) -> String {
        (error as? LocalizedError)?.errorDescription ?? String(describing: error)
    }

    // MARK: Input picker

    /// Recompute the picker for the draft, with the cursor at its end.
    public func refreshCompletion() {
        if draft == dismissedDraft {
            completion = nil
            return
        }
        dismissedDraft = nil
        completion = completions(text: draft, cursor: UInt32(draft.utf8.count))
        completionSelection = 0
    }

    /// Move the picker's selection, wrapping around.
    public func moveCompletion(_ delta: Int) {
        guard let count = completion?.items.count, count > 0 else { return }
        completionSelection = ((completionSelection + delta) % count + count) % count
    }

    public func selectCompletion(_ index: Int) {
        guard let count = completion?.items.count, (0..<count).contains(index) else { return }
        completionSelection = index
    }

    /// Put the selected item into the draft.
    public func acceptCompletion() {
        guard let completion, completion.items.indices.contains(completionSelection) else { return }
        draft = InputEditing.accepting(completion.items[completionSelection], of: completion, in: draft)
        refreshCompletion()
    }

    /// Hide the picker until the draft changes.
    public func dismissCompletion() {
        dismissedDraft = draft
        completion = nil
    }
}
