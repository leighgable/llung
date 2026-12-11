import LlungKit
import XCTest
@testable import LlungUI

/// One agent turn through the bridge, against a running local model
/// server. Runs only with `LLUNG_LIVE_AGENT=1`; point `LLUNG_LLAMA_URL`
/// at the server and `XDG_CONFIG_HOME`, `LLUNG_DATA_DIR`,
/// `LLUNG_WORKSPACE` and `LLUNG_RUNS_DIR` at scratch directories.
@MainActor
final class LiveAgentTests: XCTestCase {
    func testAnAgentAnswersThroughTheBridge() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLUNG_LIVE_AGENT"] == "1" else {
            throw XCTSkip("set LLUNG_LIVE_AGENT=1 to run an agent turn")
        }
        for name in ["XDG_CONFIG_HOME", "LLUNG_DATA_DIR", "LLUNG_WORKSPACE", "LLUNG_RUNS_DIR"] {
            guard environment[name]?.isEmpty == false else {
                throw XCTSkip("\(name) must point at a scratch directory")
            }
        }

        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("llung-agent-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let client = try LlungClient(config: ClientConfig(
            dbPath: directory.appendingPathComponent("node.db").path,
            topic: "agent-\(UUID().uuidString.prefix(8))",
            relays: [],
            restoreAgents: false
        ))
        let model = AppModel()
        model.attach(client, events: client.events)
        defer { model.shutdown() }

        func wait(_ what: String, seconds: Int, _ condition: () -> Bool) async throws {
            for _ in 0..<(seconds * 20) {
                if condition() { return }
                if let prompt = model.activePrompt { model.answer(prompt, .deny) }
                try await Task.sleep(for: .milliseconds(50))
            }
            XCTFail("timed out waiting for \(what); rows: \(model.timeline.rows.map(\.content))")
            throw CancellationError()
        }

        try await wait("the registration request", seconds: 10) { model.phase == .needsRegistration }
        let failure = await model.register(name: "tester", avatarPath: nil)
        XCTAssertNil(failure)
        try await wait("ready", seconds: 10) { model.phase == .ready }

        model.spawnAgent("scout", terms: ["backend=llamacpp"])
        try await wait("the agent in the snapshot", seconds: 60) {
            model.snapshot?.agents.contains { $0.name == "scout" } == true
        }

        model.draft = "@scout reply with the single word pong and nothing else"
        model.send()
        var sawStream = false
        try await wait("the agent's reply", seconds: 180) {
            if model.timeline.rows.contains(where: { if case .stream = $0.content { return true } else { return false } }) {
                sawStream = true
            }
            return model.timeline.rows.contains { row in
                if case let .text(text) = row.content { return row.fromAgent && !text.isEmpty }
                return false
            }
        }
        XCTAssertTrue(sawStream, "no live output before the reply")
        let reply = try XCTUnwrap(model.timeline.rows.last { $0.fromAgent })
        XCTAssertEqual(reply.senderName, "scout")
        print("agent reply rows:", model.timeline.rows.filter(\.fromAgent).map(\.content))
        XCTAssertFalse(model.timeline.rows.contains { if case .stream = $0.content { return true } else { return false } }, "a stream row outlived its message")
    }
}
