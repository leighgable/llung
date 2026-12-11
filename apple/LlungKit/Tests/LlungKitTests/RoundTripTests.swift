// Round trip through the Rust core: Swift calls in, events come back
// over the callback interface.

import XCTest
import LlungKit

final class RoundTripTests: XCTestCase {
    private var directory: URL!
    private var client: LlungClient!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("llungkit-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        client = try LlungClient(config: ClientConfig(
            dbPath: directory.appendingPathComponent("node.db").path,
            topic: "llungkit-tests",
            relays: [],
            restoreAgents: false
        ))
    }

    override func tearDownWithError() throws {
        client.shutdown()
        client = nil
        try? FileManager.default.removeItem(at: directory)
    }

    /// The first event from `events` for which `pick` returns a value.
    /// Fails the test when the stream ends or `limit` events pass
    /// without one.
    @discardableResult
    private func next<T>(
        _ what: String,
        from events: inout AsyncStream<FfiEvent>.Iterator,
        limit: Int = 200,
        _ pick: (FfiEvent) -> T?
    ) async throws -> T {
        for _ in 0..<limit {
            guard let event = await events.next() else { break }
            if let value = pick(event) { return value }
        }
        XCTFail("no \(what) event")
        throw CancellationError()
    }

    func testRegistrationCommandsAndAgentSupport() async throws {
        var events = client.events.makeAsyncIterator()
        try await next("needsRegistration", from: &events) { event -> Bool? in
            if case .needsRegistration = event { return true }
            return nil
        }

        try client.register(name: "tester")
        let ready = try await next("ready", from: &events) { event -> (String, String)? in
            if case let .ready(name, _, topic) = event { return (name, topic) }
            return nil
        }
        XCTAssertEqual(ready.0, "tester")
        XCTAssertEqual(ready.1, "llungkit-tests")
        XCTAssertTrue(try client.snapshot().topics.contains("llungkit-tests"))

        try client.submit("/tools")
        let tools = try await next("tools notice", from: &events) { event -> String? in
            if case let .notice(text) = event, text.hasPrefix("Tools:") { return text }
            return nil
        }

        #if os(iOS)
        XCTAssertFalse(localAgentsSupported())
        XCTAssertTrue(tools.contains("agents run on a desktop peer"), tools)
        try client.spawnAgent("scout")
        try await next("spawn refusal", from: &events) { event -> Bool? in
            if case let .notice(text) = event, text == "agents run on a desktop peer" { return true }
            return nil
        }
        XCTAssertTrue(try client.snapshot().agents.isEmpty)
        #else
        XCTAssertTrue(localAgentsSupported())
        XCTAssertEqual(tools, "Tools:")
        #endif
    }
}
