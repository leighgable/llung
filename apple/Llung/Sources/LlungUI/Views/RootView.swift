import LlungKit
import SwiftUI

/// The main window: startup, registration, the chat, or a failure.
public struct RootView: View {
    @Environment(AppModel.self) private var model

    public init() {}

    public var body: some View {
        Group {
            switch model.phase {
            case .starting:
                ProgressView("Opening the account…")
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            case .needsRegistration:
                RegistrationView()
            case .ready:
                MainView()
            case let .failed(message):
                ContentUnavailableView {
                    Label("llung stopped", systemImage: "exclamationmark.triangle")
                } description: {
                    Text(message).textSelection(.enabled)
                } actions: {
                    Text("Quit and reopen the app to try again.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .frame(minWidth: 780, minHeight: 480)
    }
}

private struct KeyRequest: Identifiable {
    let provider: String
    var id: String { provider }
}

/// Sidebar and chat, with the sheets the core asks for.
struct MainView: View {
    @Environment(AppModel.self) private var model
    @State private var spawning = false

    var body: some View {
        NavigationSplitView {
            SidebarView(spawning: $spawning)
                .navigationSplitViewColumnWidth(min: 190, ideal: 230, max: 340)
        } detail: {
            ChatScreen(spawning: $spawning)
        }
        .sheet(item: promptBinding) { prompt in
            PermissionSheet(prompt: prompt)
        }
        .sheet(item: keyBinding) { request in
            KeySheet(provider: request.provider)
        }
        .sheet(isPresented: $spawning) {
            SpawnSheet()
        }
    }

    /// The sheet follows the core: it closes when the prompt is settled
    /// there, not when dismissed here.
    private var promptBinding: Binding<PromptRequest?> {
        Binding(get: { model.activePrompt }, set: { _ in })
    }

    private var keyBinding: Binding<KeyRequest?> {
        Binding(
            get: { model.keyEntryProvider.map(KeyRequest.init) },
            set: { model.keyEntryProvider = $0?.provider }
        )
    }
}

/// The chat panel with the input under it.
struct ChatScreen: View {
    @Environment(AppModel.self) private var model
    @Binding var spawning: Bool

    var body: some View {
        VStack(spacing: 0) {
            ChatTimelineView()
            Divider()
            InputBar()
        }
        .navigationTitle("#\(model.currentTopic)")
        #if os(macOS)
        .navigationSubtitle(model.snapshot?.myName ?? "")
        #endif
        .toolbar {
            if localAgentsSupported() {
                ToolbarItem {
                    Button {
                        spawning = true
                    } label: {
                        Label("Spawn Agent", systemImage: "plus.bubble")
                    }
                    .help("Spawn an agent in this topic")
                }
                ToolbarItem {
                    Button {
                        model.stopAgents()
                    } label: {
                        Label("Stop Agents", systemImage: "stop.circle")
                    }
                    .disabled(model.snapshot?.agents.isEmpty ?? true)
                    .help("Abort every agent's running turn")
                }
            }
        }
    }
}

/// The rows of the current topic, newest at the bottom.
struct ChatTimelineView: View {
    @Environment(AppModel.self) private var model
    private static let bottom = "timeline-bottom"

    var body: some View {
        let rows = model.timeline.rows
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 0) {
                    if model.timeline.earlier > 0 {
                        Button("Load earlier messages (\(model.timeline.earlier) more)") {
                            model.loadEarlier()
                        }
                        .buttonStyle(.borderless)
                        .frame(maxWidth: .infinity)
                        .padding(.bottom, 4)
                    }
                    ForEach(Array(rows.enumerated()), id: \.element.id) { index, row in
                        ChatRowView(row: row, showsHeader: Self.showsHeader(rows, at: index))
                            .equatable()
                    }
                    Color.clear.frame(height: 1).id(Self.bottom)
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 10)
            }
            .defaultScrollAnchor(.bottom)
            .onChange(of: model.sentCount) {
                proxy.scrollTo(Self.bottom, anchor: .bottom)
            }
        }
        .overlay {
            if rows.isEmpty {
                ContentUnavailableView(
                    "No messages yet",
                    systemImage: "bubble.left.and.bubble.right",
                    description: Text("Say something in #\(model.currentTopic), or type / for commands.")
                )
            }
        }
    }

    /// A row starts a new header unless it continues the same sender
    /// within five minutes.
    static func showsHeader(_ rows: [ChatRow], at index: Int) -> Bool {
        let row = rows[index]
        guard row.hasSender, index > 0 else { return row.hasSender }
        let previous = rows[index - 1]
        guard previous.hasSender, previous.senderId == row.senderId else { return true }
        if let earlier = previous.date, let later = row.date {
            return later.timeIntervalSince(earlier) > 300
        }
        return false
    }
}
