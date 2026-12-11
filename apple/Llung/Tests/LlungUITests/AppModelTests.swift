import LlungKit
import XCTest
@testable import LlungUI

/// Records the calls the model makes; answers with a fixed snapshot.
final class FakeClient: ChatClient, @unchecked Sendable {
    private let lock = NSLock()
    private var recorded: [String] = []
    var currentTopic = "lab"
    var agents: [AgentDto] = []
    var extraPeers: [PeerDto] = []

    var calls: [String] {
        lock.lock()
        defer { lock.unlock() }
        return recorded
    }

    private func record(_ call: String) {
        lock.lock()
        recorded.append(call)
        lock.unlock()
    }

    func submit(_ line: String) throws { record("submit \(line)") }
    func register(name: String, avatarPath: String?) throws { record("register \(name)") }
    func spawnAgent(_ name: String, terms: [String]) throws { record("spawn \(name) \(terms.joined(separator: " "))") }
    func stopAgents(_ agent: String?) throws { record("stop \(agent ?? "*")") }
    func answer(_ answer: PermissionAnswerDto) throws { record("answer \(answer)") }
    func answerRemote(requestId: String, _ answer: PermissionAnswerDto) throws { record("answerRemote \(requestId) \(answer)") }
    func storeKey(_ provider: String, key: String) throws { record("storeKey \(provider)") }
    func deleteKey(_ provider: String) throws { record("deleteKey \(provider)") }
    func requestHistory(limit: UInt32) throws { record("history \(limit)") }
    func image(cid: String) throws -> Data? { nil }
    func keyStatus() throws -> [KeyStatusDto] { [] }
    func modelServerStatus() throws -> ModelServerStatusDto? { nil }
    func shutdownAndWait(seconds: UInt64) -> Bool { record("shutdown"); return true }

    func snapshot() throws -> ClientSnapshot {
        ClientSnapshot(
            registered: true,
            myName: "ada",
            peerId: "id-ada",
            selfBeingId: "being-ada",
            currentTopic: currentTopic,
            topics: ["lab", "other"],
            peers: [PeerDto(id: "id-ada", name: "ada", avatarCid: "cid-ada", canDm: false, relayed: nil)] + extraPeers,
            agents: agents,
            prompt: nil,
            statusLine: "#\(currentTopic)"
        )
    }
}

@MainActor
final class AppModelTests: XCTestCase {
    private func makeModel() -> (AppModel, FakeClient) {
        let model = AppModel()
        let client = FakeClient()
        let (events, _) = AsyncStream<FfiEvent>.makeStream()
        model.attach(client, events: events)
        return (model, client)
    }

    /// Wait until the model has adopted a snapshot.
    private func settle(_ model: AppModel) async throws {
        for _ in 0..<200 where model.snapshot == nil {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertNotNil(model.snapshot)
    }

    func testReadyShowsTheTopicAndAsksForHistory() {
        let (model, client) = makeModel()
        XCTAssertEqual(model.phase, .starting)
        model.apply(.needsRegistration)
        XCTAssertEqual(model.phase, .needsRegistration)
        model.apply(.ready(name: "ada", peerId: "peer-ada", topic: "lab"))
        XCTAssertEqual(model.phase, .ready)
        XCTAssertEqual(model.currentTopic, "lab")
        XCTAssertEqual(client.calls, ["history 200"])
    }

    func testHistoryPagesGrowAndATopicSwitchStartsOver() {
        let (model, client) = makeModel()
        model.apply(.ready(name: "ada", peerId: "peer-ada", topic: "lab"))
        model.loadEarlier()
        client.currentTopic = "other"
        model.apply(.topicJoined(topic: "other"))
        XCTAssertEqual(client.calls, ["history 200", "history 400", "history 200"])
        XCTAssertEqual(model.currentTopic, "other")
        XCTAssertTrue(model.timeline.rows.isEmpty)
    }

    func testMessagesRenderCountOrHint() async throws {
        let (model, _) = makeModel()
        model.apply(.ready(name: "ada", peerId: "peer-ada", topic: "lab"))
        try await settle(model)

        model.apply(.message(message: message("m1"), view: .render))
        model.apply(.message(message: message("m2"), view: .otherBranch))
        model.apply(.message(message: message("m3", sender: "bob", topic: "other"), view: .offTopic))
        model.apply(.message(message: message("m4", sender: "bob", topic: "other"), view: .offTopic))
        // Messages from this device or account, and tool traffic, are
        // not unread.
        model.apply(.message(message: message("m5", sender: "ada", topic: "other"), view: .offTopic))
        var fromOtherDevice = message("m7", topic: "other")
        fromOtherDevice.senderId = "being-ada"
        model.apply(.message(message: fromOtherDevice, view: .offTopic))
        model.apply(.message(message: message("m6", .toolCall(toolName: "bash", arguments: ""), sender: "bob", topic: "other"), view: .offTopic))

        XCTAssertEqual(model.timeline.rows.map(\.id), ["m1", "local-1"])
        XCTAssertEqual(model.unread, ["other": 2])

        // Showing the topic clears its count.
        model.apply(.history(topic: "other", messages: [], earlier: 0))
        XCTAssertEqual(model.unread, [:])
    }

    func testStreamsOfOtherTopicsAreIgnored() {
        let (model, _) = makeModel()
        model.apply(.ready(name: "ada", peerId: "peer-ada", topic: "lab"))
        model.apply(.stream(state: .delta, topic: "other", messageId: "s1", senderId: "x", sender: "x", delta: "no"))
        XCTAssertTrue(model.timeline.rows.isEmpty)
        model.apply(.stream(state: .delta, topic: "lab", messageId: "s2", senderId: "x", sender: "x", delta: "yes"))
        XCTAssertEqual(model.timeline.rows.map(\.id), ["s2"])
    }

    func testPromptsLocalFirstThenRemote() {
        let (model, client) = makeModel()
        let local = PermissionPromptDto(agentName: "scout", agentId: "a1", effect: "bash", tier: "Exec", summary: "ls", allowStanding: true)
        model.apply(.remotePermissionAsk(requestId: "r1", agent: "far", effect: "repl", tier: "Exec", summary: "1+1", allowStanding: false, expiresAt: 2_000_000_000, hostMachine: "host"))
        model.apply(.permissionRequested(prompt: local))
        XCTAssertEqual(model.activePrompt, .local(local))

        model.answer(.local(local), .once)
        // The local sheet stays until the core settles the prompt.
        XCTAssertEqual(model.activePrompt, .local(local))
        model.apply(.permissionSettled(effect: "bash"))

        guard case let .remote(remote)? = model.activePrompt else { return XCTFail("no remote prompt") }
        XCTAssertEqual(remote.requestId, "r1")
        model.answer(.remote(remote), .deny)
        XCTAssertNil(model.activePrompt)
        XCTAssertEqual(client.calls, ["answer once", "answerRemote r1 deny"])

        model.apply(.remotePermissionAsk(requestId: "r2", agent: "far", effect: "repl", tier: "Exec", summary: "", allowStanding: false, expiresAt: 0, hostMachine: "host"))
        model.apply(.remotePermissionSettled(requestId: "r2"))
        XCTAssertNil(model.activePrompt)
    }

    func testSendTrimsClearsAndCounts() {
        let (model, client) = makeModel()
        model.draft = "  hello  \n"
        model.send()
        model.draft = "   "
        model.send()
        XCTAssertEqual(client.calls, ["submit hello"])
        XCTAssertEqual(model.draft, "   ")
        XCTAssertEqual(model.sentCount, 1)
    }

    func testJoinSkipsTheCurrentTopicAndBlankNames() {
        let (model, client) = makeModel()
        model.apply(.ready(name: "ada", peerId: "peer-ada", topic: "lab"))
        model.join("lab")
        model.join("  ")
        model.join("#other")
        XCTAssertEqual(client.calls, ["history 200", "submit /join #other"])
    }

    func testKeyEntryQuitAndFatal() {
        let (model, _) = makeModel()
        var quit = false
        model.onQuit = { quit = true }
        model.apply(.keyEntryRequested(provider: "kimi"))
        XCTAssertEqual(model.keyEntryProvider, "kimi")
        model.apply(.quitRequested)
        XCTAssertTrue(quit)
        model.apply(.fatal(message: "network down"))
        XCTAssertEqual(model.phase, .failed("network down"))
    }

    func testPickerFollowsTheDraft() {
        let (model, _) = makeModel()
        model.draft = "/mod"
        model.refreshCompletion()
        XCTAssertEqual(model.completion?.items.first?.label, "/modelserver")

        model.dismissCompletion()
        model.refreshCompletion()
        XCTAssertNil(model.completion, "dismissed until the draft changes")

        model.draft = "/gr"
        model.refreshCompletion()
        XCTAssertNotNil(model.completion)
        let count = model.completion?.items.count ?? 0
        model.moveCompletion(-1)
        XCTAssertEqual(model.completionSelection, count - 1, "selection wraps")
        model.moveCompletion(1)
        model.acceptCompletion()
        XCTAssertEqual(model.draft, "/grant ")
        XCTAssertNil(model.completion)
    }

    func testAvatarLookupByPeerId() async throws {
        let (model, _) = makeModel()
        model.apply(.ready(name: "ada", peerId: "peer-ada", topic: "lab"))
        try await settle(model)
        XCTAssertEqual(model.avatarCid(for: "id-ada"), "cid-ada")
        XCTAssertNil(model.avatarCid(for: "id-bob"))
    }

    func testASnapshotOnAnotherTopicSwitchesThePanel() async throws {
        let (model, client) = makeModel()
        client.currentTopic = "other"
        model.apply(.ready(name: "ada", peerId: "peer-ada", topic: "lab"))
        try await settle(model)
        XCTAssertEqual(model.currentTopic, "other")
        XCTAssertEqual(client.calls, ["history 200", "history 200"])
    }
}
