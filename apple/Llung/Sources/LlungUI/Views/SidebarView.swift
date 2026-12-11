import LlungKit
import SwiftUI

/// Topics, local agents and peers.
struct SidebarView: View {
    @Environment(AppModel.self) private var model
    @Binding var spawning: Bool
    @State private var newTopic = ""

    var body: some View {
        let snapshot = model.snapshot
        List(selection: topicSelection) {
            Section("Topics") {
                ForEach(snapshot?.topics ?? [model.currentTopic], id: \.self) { topic in
                    HStack {
                        Label(topic, systemImage: "number")
                        Spacer()
                        if let count = model.unread[topic], count > 0 {
                            Text("\(count)")
                                .font(.caption2)
                                .fontWeight(.semibold)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 1)
                                .background(Color.accentColor, in: Capsule())
                                .foregroundStyle(.white)
                                .accessibilityLabel("\(count) unread")
                        }
                    }
                    .tag(topic)
                }
                TextField("Join a topic…", text: $newTopic)
                    .textFieldStyle(.plain)
                    .foregroundStyle(.secondary)
                    .onSubmit {
                        model.join(newTopic)
                        newTopic = ""
                    }
            }

            if localAgentsSupported() {
                Section("Agents") {
                    ForEach(snapshot?.agents ?? [], id: \.name) { agent in
                        Label(agent.status, systemImage: "cpu")
                            .lineLimit(2)
                            .contextMenu {
                                Button("Stop \(agent.name)'s Turn") { model.stopAgents(agent.name) }
                                Button("Show Status") { model.submit("/status") }
                            }
                    }
                    Button {
                        spawning = true
                    } label: {
                        Label("Spawn Agent…", systemImage: "plus")
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(.secondary)
                }
            }

            Section("Peers") {
                ForEach(snapshot?.peers ?? [], id: \.id) { peer in
                    HStack(spacing: 8) {
                        AvatarView(senderId: peer.id, name: peer.name, size: 20)
                        Text(peer.name.isEmpty ? String(peer.id.prefix(10)) : peer.name)
                            .lineLimit(1)
                        if peer.id == snapshot?.peerId {
                            Text("you").font(.caption).foregroundStyle(.secondary)
                        }
                        Spacer()
                        if let relayed = peer.relayed {
                            Text(relayed ? "relay" : "direct")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                                .help(relayed
                                    ? "The last connection came through a relay"
                                    : "The last connection was direct")
                        }
                    }
                    .contextMenu {
                        Button("Copy ID") { Clipboard.copy(peer.id) }
                        if peer.canDm, peer.id != snapshot?.peerId {
                            Button("Invite to #\(model.currentTopic)") {
                                model.submit("/invite \(peer.id) #\(model.currentTopic)")
                            }
                        }
                    }
                }
            }
        }
        .listStyle(.sidebar)
    }

    private var topicSelection: Binding<String?> {
        Binding(
            get: { model.currentTopic },
            set: { if let topic = $0 { model.join(topic) } }
        )
    }
}
