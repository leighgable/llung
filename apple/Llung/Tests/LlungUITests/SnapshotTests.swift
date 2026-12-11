#if os(macOS)
import AppKit
import LlungKit
import SwiftUI
import XCTest
@testable import LlungUI

/// Renders the main views off screen into PNG files for a visual
/// check. Runs only when `LLUNG_SNAPSHOT_DIR` names the directory to
/// write to.
@MainActor
final class SnapshotTests: XCTestCase {
    private func outputDirectory() throws -> URL {
        guard let path = ProcessInfo.processInfo.environment["LLUNG_SNAPSHOT_DIR"], !path.isEmpty else {
            throw XCTSkip("set LLUNG_SNAPSHOT_DIR to render the views")
        }
        let url = URL(fileURLWithPath: path, isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    /// The appearance to render in: `LLUNG_SNAPSHOT_APPEARANCE=dark`
    /// for dark, light otherwise.
    private var appearance: NSAppearance.Name {
        ProcessInfo.processInfo.environment["LLUNG_SNAPSHOT_APPEARANCE"] == "dark" ? .darkAqua : .aqua
    }

    private func render(_ view: some View, width: CGFloat, height: CGFloat, to name: String) throws {
        let directory = try outputDirectory()
        let host = NSHostingView(
            rootView: view
                .frame(width: width, height: height)
                .background(Color(nsColor: .windowBackgroundColor))
        )
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: width, height: height),
            styleMask: [.titled],
            backing: .buffered,
            defer: false
        )
        window.appearance = NSAppearance(named: appearance)
        window.contentView = host
        host.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.6))
        host.layoutSubtreeIfNeeded()
        let rep = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
        host.cacheDisplay(in: host.bounds, to: rep)
        let png = try XCTUnwrap(rep.representation(using: .png, properties: [:]))
        try png.write(to: directory.appendingPathComponent("\(name).png"))
    }

    private func populatedModel() -> AppModel {
        let model = AppModel()
        let client = FakeClient()
        client.agents = [AgentDto(name: "scout", status: "scout (repl 12s)")]
        client.extraPeers = [
            PeerDto(id: "id-bob", name: "bob", avatarCid: nil, canDm: true, relayed: true),
            PeerDto(id: "id-scout", name: "scout", avatarCid: nil, canDm: true, relayed: false),
        ]
        let (events, _) = AsyncStream<FfiEvent>.makeStream()
        model.attach(client, events: events)
        model.apply(.ready(name: "ada", peerId: "id-ada", topic: "lab"))
        let now = UInt64(Date().timeIntervalSince1970)
        let answer = """
        ## Result

        The mean is **4.2**; see `stats.py`:

        ```python
        import numpy as np
        print(np.mean(xs))
        ```

        | run | loss |
        |-----|------|
        | a   | 0.31 |
        | b   | 0.27 |

        - first point
          - nested point
        1. numbered

        > quoted line
        """
        model.apply(.history(topic: "lab", messages: [
            message("m1", content: "can you check the mean of the last run?", sender: "ada", timestamp: now - 900),
            message("m2", content: "and plot it", sender: "ada", timestamp: now - 880),
            message("c1", .toolCall(toolName: "repl", arguments: "{\"interp\":\"python3\",\"input\":\"print(np.mean(xs))\"}"), sender: "scout", timestamp: now - 600),
            message("r1", .toolResponse(toolName: "repl", error: false), content: "4.2", sender: "scout", parent: "c1", timestamp: now - 598),
            message("m3", .agent, content: answer, sender: "scout", timestamp: now - 590),
            message("c2", .toolCall(toolName: "bash", arguments: "{\"command\":\"make plots\"}"), sender: "scout", timestamp: now - 60),
        ], earlier: 120))
        model.apply(.notice(text: "Switched to #lab"))
        model.apply(.message(message: message("m4", content: "thanks", sender: "bob", timestamp: now - 30), view: .render))
        model.apply(.stream(state: .working, topic: "lab", messageId: "s1", senderId: "id-scout", sender: "scout", delta: ""))
        model.apply(.stream(state: .thought, topic: "lab", messageId: "s1", senderId: "", sender: "", delta: "The plots finished; summarise the three figures"))
        model.apply(.message(message: message("o1", sender: "bob", topic: "other"), view: .offTopic))
        return model
    }

    func testMainWindow() throws {
        let model = populatedModel()
        model.draft = "/mod"
        model.refreshCompletion()
        try render(RootView().environment(model), width: 1100, height: 760, to: "main")
    }

    func testSidebar() throws {
        let model = populatedModel()
        try render(SidebarView(spawning: .constant(false)).environment(model), width: 240, height: 520, to: "sidebar")
    }

    func testRegistration() throws {
        let model = AppModel()
        model.apply(.needsRegistration)
        try render(RootView().environment(model), width: 800, height: 520, to: "registration")
    }

    func testSheets() throws {
        let model = populatedModel()
        let prompt = PromptRequest.local(PermissionPromptDto(
            agentName: "scout",
            agentId: "a1",
            effect: "proc:bash",
            tier: "Execute",
            summary: "make plots\n  cwd: ~/work/experiment",
            allowStanding: true
        ))
        try render(PermissionSheet(prompt: prompt).environment(model), width: 520, height: 300, to: "permission")
        try render(SpawnSheet().environment(model).fixedSize(), width: 600, height: 400, to: "spawn")
        try render(KeySheet(provider: "anthropic").environment(model), width: 420, height: 190, to: "key")
    }

    /// Reads the settings files, so it also needs `XDG_CONFIG_HOME` to
    /// point away from the operator's own.
    func testSettings() throws {
        guard let config = ProcessInfo.processInfo.environment["XDG_CONFIG_HOME"], !config.isEmpty else {
            throw XCTSkip("set XDG_CONFIG_HOME to a scratch directory to render the settings")
        }
        let model = populatedModel()
        try render(SettingsView().environment(model), width: 620, height: 460, to: "settings")
    }
}
#endif
