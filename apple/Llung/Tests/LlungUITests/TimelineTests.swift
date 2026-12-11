import LlungKit
import XCTest
@testable import LlungUI

func message(
    _ id: String,
    _ kind: MessageKindDto = .human,
    content: String = "",
    sender: String = "ada",
    topic: String = "lab",
    parent: String? = nil,
    attachment: AttachmentDto? = nil,
    timestamp: UInt64 = 1_700_000_000
) -> MessageDto {
    MessageDto(
        id: id,
        topic: topic,
        senderId: "id-\(sender)",
        senderName: sender,
        content: content.isEmpty ? "text \(id)" : content,
        kind: kind,
        parentId: parent,
        attachment: attachment,
        timestamp: timestamp
    )
}

final class TimelineTests: XCTestCase {
    func testMessagesBecomeRowsByKind() {
        var timeline = Timeline(topic: "lab")
        timeline.append(message("m1"))
        timeline.append(message("m2", .agent, sender: "scout"))
        timeline.append(message("m3", .system, content: "joined"))
        timeline.append(message("m4", .notes))

        XCTAssertEqual(timeline.rows.map(\.id), ["m1", "m2", "m3"])
        XCTAssertEqual(timeline.rows[0].content, .text("text m1"))
        XCTAssertFalse(timeline.rows[0].fromAgent)
        XCTAssertTrue(timeline.rows[1].fromAgent)
        XCTAssertEqual(timeline.rows[2].content, .notice("joined"))
        XCTAssertFalse(timeline.rows[2].hasSender)
        XCTAssertEqual(timeline.rows[0].date, Date(timeIntervalSince1970: 1_700_000_000))
    }

    func testAMessageDeliveredTwiceIsOneRow() {
        var timeline = Timeline(topic: "lab")
        timeline.append(message("m1"))
        timeline.append(message("m1"))
        XCTAssertEqual(timeline.rows.count, 1)
    }

    func testAToolResponseFillsItsCall() {
        var timeline = Timeline(topic: "lab")
        timeline.append(message("call", .toolCall(toolName: "bash", arguments: "{\"cmd\":\"ls\"}"), sender: "scout"))
        XCTAssertEqual(timeline.rows[0].content, .tool(ToolRun(name: "bash", arguments: "{\"cmd\":\"ls\"}")))

        timeline.append(message("resp", .toolResponse(toolName: "bash", error: true), content: "boom", sender: "scout", parent: "call"))
        XCTAssertEqual(timeline.rows.count, 1)
        XCTAssertEqual(
            timeline.rows[0].content,
            .tool(ToolRun(name: "bash", arguments: "{\"cmd\":\"ls\"}", output: "boom", failed: true))
        )
    }

    func testAToolResponseWithoutItsCallIsItsOwnRow() {
        var timeline = Timeline(topic: "lab")
        timeline.append(message("resp", .toolResponse(toolName: "plot_device", error: false), content: "⠁⠂", parent: "gone"))
        XCTAssertEqual(timeline.rows.map(\.id), ["resp"])
        XCTAssertEqual(timeline.rows[0].content, .tool(ToolRun(name: "plot_device", arguments: "", output: "⠁⠂")))
    }

    func testAStreamGrowsAndIsReplacedByItsMessage() {
        var timeline = Timeline(topic: "lab")
        timeline.stream(.working, messageId: "s1", senderId: "id-scout", sender: "scout", delta: "")
        timeline.stream(.thought, messageId: "s1", senderId: "", sender: "", delta: "hmm")
        XCTAssertEqual(timeline.rows[0].content, .stream(text: "", thought: "hmm"))
        timeline.stream(.delta, messageId: "s1", senderId: "id-scout", sender: "scout", delta: "Hel")
        timeline.stream(.delta, messageId: "s1", senderId: "id-scout", sender: "scout", delta: "lo")
        XCTAssertEqual(timeline.rows[0].content, .stream(text: "Hello", thought: "hmm"))
        XCTAssertEqual(timeline.rows[0].senderName, "scout")

        timeline.append(message("s1", .agent, content: "Hello.", sender: "scout"))
        XCTAssertEqual(timeline.rows.count, 1)
        XCTAssertEqual(timeline.rows[0].content, .text("Hello."))

        // Output that arrives after the message is ignored.
        timeline.stream(.delta, messageId: "s1", senderId: "id-scout", sender: "scout", delta: "late")
        XCTAssertEqual(timeline.rows.count, 1)
    }

    func testADeltaWithoutAStartOpensTheStreamAndRetractRemovesIt() {
        var timeline = Timeline(topic: "lab")
        timeline.stream(.delta, messageId: "s1", senderId: "id-scout", sender: "scout", delta: "x")
        XCTAssertEqual(timeline.rows.map(\.id), ["s1"])
        timeline.stream(.retract, messageId: "s1", senderId: "", sender: "", delta: "")
        XCTAssertTrue(timeline.rows.isEmpty)
        // A thought for an unknown stream opens nothing.
        timeline.stream(.thought, messageId: "s2", senderId: "", sender: "", delta: "x")
        XCTAssertTrue(timeline.rows.isEmpty)
    }

    func testHistoryKeepsLocalRowsInPlace() {
        var timeline = Timeline(topic: "lab")
        timeline.notice("before anything")
        timeline.append(message("m1"))
        timeline.notice("after m1")
        timeline.append(message("m2"))
        timeline.stream(.working, messageId: "s1", senderId: "id-scout", sender: "scout", delta: "")
        timeline.append(message("m9"))
        timeline.notice("after m9")

        // The reload brings an older message and m3; m9 is not in it,
        // so its notice falls back to m2.
        timeline.replaceHistory(
            topic: "lab",
            messages: [message("m0"), message("m1"), message("m2"), message("m3")],
            earlier: 7
        )
        XCTAssertEqual(timeline.earlier, 7)
        XCTAssertEqual(
            timeline.rows.map(\.id),
            ["local-1", "m0", "m1", "local-2", "m2", "s1", "local-3", "m3"]
        )

        // A window that no longer holds the older messages keeps their
        // local rows at the top, and a new notice after its message.
        timeline.notice("tail")
        timeline.replaceHistory(topic: "lab", messages: [message("m3"), message("m4")], earlier: 0)
        XCTAssertEqual(
            timeline.rows.map(\.id),
            ["local-1", "local-2", "s1", "local-3", "m3", "local-4", "m4"]
        )

        // The kept rows still behave as local rows.
        timeline.stream(.retract, messageId: "s1", senderId: "", sender: "", delta: "")
        XCTAssertFalse(timeline.rows.contains { $0.id == "s1" })
    }

    func testHistoryDropsAStreamWhoseMessageArrived() {
        var timeline = Timeline(topic: "lab")
        timeline.stream(.delta, messageId: "s1", senderId: "id-scout", sender: "scout", delta: "partial")
        timeline.replaceHistory(topic: "lab", messages: [message("s1", .agent, content: "full", sender: "scout")], earlier: 0)
        XCTAssertEqual(timeline.rows.count, 1)
        XCTAssertEqual(timeline.rows[0].content, .text("full"))
    }

    func testHistoryRebuildsToolRuns() {
        var timeline = Timeline(topic: "lab")
        timeline.replaceHistory(
            topic: "lab",
            messages: [
                message("call", .toolCall(toolName: "repl", arguments: "{}"), sender: "scout"),
                message("resp", .toolResponse(toolName: "repl", error: false), content: "4", sender: "scout", parent: "call"),
            ],
            earlier: 0
        )
        XCTAssertEqual(timeline.rows.count, 1)
        XCTAssertEqual(timeline.rows[0].content, .tool(ToolRun(name: "repl", arguments: "{}", output: "4")))
    }

    func testRenameAndReset() {
        var timeline = Timeline(topic: "lab")
        timeline.append(message("m1", sender: "ada"))
        timeline.notice("note")
        timeline.rename(senderId: "id-ada", name: "Ada L.")
        XCTAssertEqual(timeline.rows[0].senderName, "Ada L.")
        XCTAssertEqual(timeline.rows[1].senderName, "")

        timeline.reset(topic: "other")
        XCTAssertEqual(timeline.topic, "other")
        XCTAssertTrue(timeline.rows.isEmpty)
        // A message seen before the reset is accepted again.
        timeline.append(message("m1"))
        XCTAssertEqual(timeline.rows.count, 1)
    }

    func testHeadersGroupASendersRun() {
        var timeline = Timeline(topic: "lab")
        timeline.append(message("m1", sender: "ada", timestamp: 1000))
        timeline.append(message("m2", sender: "ada", timestamp: 1100))
        timeline.append(message("m3", sender: "ada", timestamp: 1500))
        timeline.notice("note")
        timeline.append(message("m4", sender: "ada", timestamp: 1510))
        timeline.append(message("m5", sender: "bob", timestamp: 1520))
        let rows = timeline.rows
        let headers = rows.indices.map { ChatTimelineView.showsHeader(rows, at: $0) }
        // m1 starts; m2 continues; m3 is over five minutes later; the
        // notice has no sender; m4 follows a notice; m5 is someone else.
        XCTAssertEqual(headers, [true, false, true, false, true, true])
    }
}
