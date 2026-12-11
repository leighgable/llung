import LlungKit
import SwiftUI
import UniformTypeIdentifiers

/// The settings window: model server, interpreters, agent places, API
/// keys and relays.
public struct SettingsView: View {
    @Environment(AppModel.self) private var model
    @State private var settings = SettingsModel()

    public init() {}

    public var body: some View {
        TabView {
            if localAgentsSupported() {
                ModelServerSettings(settings: settings)
                    .tabItem { Label("Model Server", systemImage: "server.rack") }
                InterpreterSettings(settings: settings)
                    .tabItem { Label("Interpreters", systemImage: "terminal") }
                PlacesSettings(settings: settings)
                    .tabItem { Label("Places", systemImage: "folder") }
            }
            KeySettings(settings: settings)
                .tabItem { Label("API Keys", systemImage: "key") }
            NetworkSettings()
                .tabItem { Label("Network", systemImage: "network") }
        }
        .frame(width: 620, height: 460)
        .onAppear { settings.reload() }
    }
}

/// The result lines of the last change.
private struct ReportView: View {
    let lines: [String]

    var body: some View {
        if !lines.isEmpty {
            Text(lines.joined(separator: "\n"))
                .font(.callout)
                .foregroundStyle(.secondary)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

private struct EnvironmentNote: View {
    let value: SettingValueDto

    var body: some View {
        if let variable = value.envVar {
            Label("\(variable) is set in the environment and wins over the saved value.", systemImage: "info.circle")
                .font(.callout)
                .foregroundStyle(.secondary)
        }
    }
}

private struct ModelServerSettings: View {
    @Environment(AppModel.self) private var model
    let settings: SettingsModel
    @State private var url = ""
    private static let protocols = ["line", "xml", "hermes"]

    var body: some View {
        Form {
            if let runtime = settings.runtime {
                Section {
                    TextField("URL", text: $url, prompt: Text(runtime.serverUrl.fallback))
                        .onSubmit(saveURL)
                    HStack {
                        serverStatus
                        Spacer()
                        Button("Check") { Task { await settings.checkServer(using: model) } }
                            .disabled(settings.checkingServer)
                        Button("Use Default") {
                            settings.apply(.serverUrl(url: nil))
                            sync()
                            Task { await settings.checkServer(using: model) }
                        }
                        .disabled(runtime.serverUrl.value == nil || runtime.serverUrl.envVar != nil)
                        Button("Save", action: saveURL)
                            .disabled(url.trimmingCharacters(in: .whitespaces).isEmpty || url == runtime.serverUrl.value)
                    }
                    EnvironmentNote(value: runtime.serverUrl)
                } header: {
                    Text("Server")
                } footer: {
                    Text("An OpenAI-compatible base URL ending in /v1, such as LM Studio's http://localhost:1234/v1. Agents spawned on the llamacpp backend from now on use it; running agents keep theirs.")
                }

                Section("Model") {
                    Picker("Model", selection: modelBinding(runtime)) {
                        Text("Default — \(runtime.model.fallback)").tag("")
                        ForEach(modelChoices(runtime), id: \.self) { id in
                            Text(id).tag(id)
                        }
                    }
                    .disabled(runtime.model.envVar != nil)
                    EnvironmentNote(value: runtime.model)
                }

                Section("Tool calls") {
                    Picker("Format", selection: protocolBinding(runtime)) {
                        Text("Default — \(runtime.toolProtocol.fallback)").tag("")
                        ForEach(protocolChoices(runtime), id: \.self) { name in
                            Text(name).tag(name)
                        }
                    }
                    .disabled(runtime.toolProtocol.envVar != nil)
                    EnvironmentNote(value: runtime.toolProtocol)
                }

                if let error = runtime.loadError {
                    Label("Could not read the saved settings: \(error)", systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.orange)
                }
                ReportView(lines: settings.report)
            } else {
                Text("This device runs no local agents.")
            }
        }
        .formStyle(.grouped)
        .onAppear(perform: sync)
        .task { await settings.checkServer(using: model) }
    }

    @ViewBuilder
    private var serverStatus: some View {
        if settings.checkingServer {
            ProgressView().controlSize(.small)
            Text("Checking…").foregroundStyle(.secondary)
        } else if let server = settings.server {
            if server.models.isEmpty {
                Label("No answer from \(server.url)", systemImage: "xmark.circle.fill")
                    .foregroundStyle(.red)
            } else {
                Label("\(server.models.count) model\(server.models.count == 1 ? "" : "s") at \(server.url)", systemImage: "checkmark.circle.fill")
                    .foregroundStyle(.green)
            }
        }
    }

    private func sync() {
        url = settings.runtime?.serverUrl.value ?? ""
    }

    private func saveURL() {
        let trimmed = url.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return }
        settings.apply(.serverUrl(url: trimmed))
        sync()
        Task { await settings.checkServer(using: model) }
    }

    /// The server's models, plus the named model when the server does
    /// not list it.
    private func modelChoices(_ runtime: RuntimeSettingsDto) -> [String] {
        var ids = settings.server?.models ?? []
        if let named = runtime.model.value, !ids.contains(named) { ids.insert(named, at: 0) }
        return ids
    }

    private func protocolChoices(_ runtime: RuntimeSettingsDto) -> [String] {
        var names = Self.protocols
        if let named = runtime.toolProtocol.value, !names.contains(named) { names.insert(named, at: 0) }
        return names
    }

    private func modelBinding(_ runtime: RuntimeSettingsDto) -> Binding<String> {
        Binding(
            get: { runtime.model.value ?? "" },
            set: { settings.apply(.model(id: $0.isEmpty ? nil : $0)) }
        )
    }

    private func protocolBinding(_ runtime: RuntimeSettingsDto) -> Binding<String> {
        Binding(
            get: { runtime.toolProtocol.value ?? "" },
            set: { settings.apply(.toolProtocol(name: $0.isEmpty ? nil : $0)) }
        )
    }
}

/// A directory row with its source, a missing mark and a remove button.
private struct PlaceRow: View {
    let place: PlaceDto
    var remove: (() -> Void)?

    var body: some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text(place.path)
                    .font(.chatMono)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .textSelection(.enabled)
                Text(place.missing ? "\(place.source) · missing" : place.source)
                    .font(.caption)
                    .foregroundStyle(place.missing ? .red : .secondary)
            }
            Spacer()
            if let remove {
                Button(role: .destructive, action: remove) {
                    Label("Remove", systemImage: "minus.circle")
                        .labelStyle(.iconOnly)
                }
                .buttonStyle(.borderless)
                .help("Remove \(place.path)")
            }
        }
    }
}

private struct InterpreterSettings: View {
    let settings: SettingsModel
    @State private var adding = false

    var body: some View {
        Form {
            Section {
                let dirs = settings.runtime?.interpreterDirs ?? []
                if dirs.isEmpty {
                    Text("None saved. Interpreters are found on PATH.")
                        .foregroundStyle(.secondary)
                }
                ForEach(dirs, id: \.path) { dir in
                    PlaceRow(place: dir) {
                        settings.apply(.removeInterpreter(path: dir.path))
                    }
                }
                Button("Add…") { adding = true }
            } header: {
                Text("Interpreter directories")
            } footer: {
                Text("A virtual environment or a bin directory. Agents use python3, torch-python, cad-python, chibi-scheme and futhark from here ahead of PATH. Interpreter sessions started from now on use it; running sessions keep theirs.")
            }
            ReportView(lines: settings.report)
        }
        .formStyle(.grouped)
        .fileImporter(isPresented: $adding, allowedContentTypes: [.folder]) { result in
            if case let .success(url) = result {
                settings.apply(.addInterpreter(path: pickedPath(url)))
            }
        }
    }
}

private struct PlacesSettings: View {
    private enum Target {
        case workspace, runs, rw, data
    }

    let settings: SettingsModel
    @State private var choosing = false
    @State private var target = Target.workspace

    var body: some View {
        Form {
            if let places = settings.places {
                Section {
                    PlaceRow(place: places.workspace)
                    HStack {
                        Spacer()
                        Button("Use Default") { settings.apply(.workspace(path: nil)) }
                        Button("Choose…") { choose(.workspace) }
                    }
                } header: {
                    Text("Workspace")
                } footer: {
                    Text("The code agents read. Writing there asks first.")
                }
                Section {
                    PlaceRow(place: places.runs)
                    HStack {
                        Spacer()
                        Button("Use Default") { settings.apply(.runs(path: nil)) }
                        Button("Choose…") { choose(.runs) }
                    }
                } header: {
                    Text("Runs")
                } footer: {
                    Text("Writable scratch: checkpoints, plots, results.")
                }
                Section("Extra writable directories") {
                    ForEach(places.rw, id: \.path) { place in
                        PlaceRow(place: place) { settings.apply(.removeRw(path: place.path)) }
                    }
                    Button("Add…") { choose(.rw) }
                }
                Section("Read-only data") {
                    ForEach(places.data, id: \.path) { place in
                        PlaceRow(place: place) { settings.apply(.removeData(path: place.path)) }
                    }
                    Button("Add…") { choose(.data) }
                }
                if let error = places.loadError {
                    Label("Could not read the saved places: \(error)", systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.orange)
                }
                Section {
                    ReportView(lines: settings.report)
                } footer: {
                    Text("Local agents are told about a change at their next turn.")
                }
            } else {
                Text("This device runs no local agents.")
            }
        }
        .formStyle(.grouped)
        .fileImporter(isPresented: $choosing, allowedContentTypes: [.folder]) { result in
            guard case let .success(url) = result else { return }
            let path = pickedPath(url)
            switch target {
            case .workspace: settings.apply(.workspace(path: path))
            case .runs: settings.apply(.runs(path: path))
            case .rw: settings.apply(.addRw(path: path))
            case .data: settings.apply(.addData(path: path))
            }
        }
    }

    private func choose(_ target: Target) {
        self.target = target
        choosing = true
    }
}

private struct KeySettings: View {
    @Environment(AppModel.self) private var model
    let settings: SettingsModel
    @State private var entries: [String: String] = [:]

    var body: some View {
        Form {
            Section {
                ForEach(settings.keys, id: \.provider) { status in
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(status.provider)
                            Text(status.stored ? "configured" : "not set")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        .frame(width: 110, alignment: .leading)
                        SecureField("New key", text: entry(status.provider))
                            .labelsHidden()
                            .onSubmit { save(status.provider) }
                        Button("Save") { save(status.provider) }
                            .disabled((entries[status.provider] ?? "").trimmingCharacters(in: .whitespaces).isEmpty)
                        Button("Delete", role: .destructive) {
                            model.deleteKey(status.provider)
                            reload()
                        }
                        .disabled(!status.stored)
                    }
                }
            } header: {
                Text("Cloud API keys")
            } footer: {
                Text("Keys are stored in your login keychain. A key in the environment (LLUNG_<PROVIDER>_API_KEY) counts as configured and wins.")
            }
        }
        .formStyle(.grouped)
        .task { await settings.loadKeys(using: model) }
    }

    private func entry(_ provider: String) -> Binding<String> {
        Binding(get: { entries[provider] ?? "" }, set: { entries[provider] = $0 })
    }

    private func save(_ provider: String) {
        let key = (entries[provider] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty else { return }
        model.storeKey(provider, key: key)
        entries[provider] = ""
        reload()
    }

    private func reload() {
        Task { await settings.loadKeys(using: model) }
    }
}

/// Relay addresses, kept in the app's preferences and read at launch.
private struct NetworkSettings: View {
    @Environment(AppModel.self) private var model
    @AppStorage(RelayPreference.key) private var relays = ""

    var body: some View {
        Form {
            Section {
                TextEditor(text: $relays)
                    .font(.chatMono)
                    .frame(height: 90)
                    .accessibilityLabel("Relay addresses")
            } header: {
                Text("Relays")
            } footer: {
                Text("One multiaddr per line. Takes effect the next time the app starts. While this is empty, LLUNG_RELAY from the environment is used.")
            }
            if let snapshot = model.snapshot {
                Section("This device") {
                    LabeledContent("Name", value: snapshot.myName)
                    LabeledContent("Peer ID") {
                        Text(snapshot.peerId).font(.chatMono).textSelection(.enabled)
                    }
                    LabeledContent("Account ID") {
                        Text(snapshot.selfBeingId).font(.chatMono).textSelection(.enabled)
                    }
                }
            }
        }
        .formStyle(.grouped)
    }
}

/// The relay list in the app's preferences.
public enum RelayPreference {
    public static let key = "relays"

    /// The saved relay addresses, one per non-empty line.
    public static func load(from defaults: UserDefaults = .standard) -> [String] {
        parse(defaults.string(forKey: key) ?? "")
    }

    public static func parse(_ text: String) -> [String] {
        text.split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
    }
}
