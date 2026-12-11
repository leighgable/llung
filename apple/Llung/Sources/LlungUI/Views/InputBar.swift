import LlungKit
import SwiftUI
import UniformTypeIdentifiers

/// The message input with its completion picker and the status row.
struct InputBar: View {
    @Environment(AppModel.self) private var model
    @FocusState private var focused: Bool
    @State private var attaching = false

    var body: some View {
        @Bindable var model = model
        VStack(alignment: .leading, spacing: 6) {
            if let completion = model.completion {
                CompletionList(completion: completion)
            }
            HStack(alignment: .bottom, spacing: 8) {
                Button {
                    attaching = true
                } label: {
                    Label("Attach Image", systemImage: "paperclip")
                        .labelStyle(.iconOnly)
                }
                .buttonStyle(.borderless)
                .help("Send an image")

                TextField("Message #\(model.currentTopic)", text: $model.draft, axis: .vertical)
                    .textFieldStyle(.plain)
                    .lineLimit(1...8)
                    .focused($focused)
                    .onSubmit(submit)
                    .onKeyPress(.upArrow) { pickerKey { model.moveCompletion(-1) } }
                    .onKeyPress(.downArrow) { pickerKey { model.moveCompletion(1) } }
                    .onKeyPress(.tab) { pickerKey { model.acceptCompletion() } }
                    .onKeyPress(.escape) { pickerKey { model.dismissCompletion() } }

                Button(action: submit) {
                    Label("Send", systemImage: "arrow.up.circle.fill")
                        .labelStyle(.iconOnly)
                        .font(.title2)
                }
                .buttonStyle(.borderless)
                .disabled(model.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                .help("Send")
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 10))

            Text(model.snapshot?.statusLine ?? "")
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .padding(.leading, 4)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .onChange(of: model.draft) { model.refreshCompletion() }
        .onAppear { focused = true }
        .fileImporter(isPresented: $attaching, allowedContentTypes: [.image]) { result in
            if case let .success(url) = result {
                model.attach(path: pickedPath(url))
            }
        }
    }

    /// Return accepts the picker's selection when the picker says so,
    /// else sends the draft.
    private func submit() {
        if let completion = model.completion, completion.enterAccepts {
            model.acceptCompletion()
        } else {
            model.send()
        }
        focused = true
    }

    /// Run `action` for a key the open picker takes; leave the key to
    /// the text field while no picker is open.
    private func pickerKey(_ action: () -> Void) -> KeyPress.Result {
        guard model.completion != nil else { return .ignored }
        action()
        return .handled
    }
}

/// The completion picker: a title and up to eight items around the
/// selection.
struct CompletionList: View {
    @Environment(AppModel.self) private var model
    let completion: CompletionDto
    private static let visible = 8

    var body: some View {
        let selected = model.completionSelection
        let start = max(0, min(selected - Self.visible + 1, completion.items.count - Self.visible))
        let window = Array(completion.items.enumerated()).dropFirst(max(0, start)).prefix(Self.visible)
        VStack(alignment: .leading, spacing: 0) {
            Text(completion.title)
                .font(.caption)
                .foregroundStyle(.secondary)
                .padding(.horizontal, 10)
                .padding(.vertical, 4)
            ForEach(Array(window), id: \.offset) { index, item in
                HStack {
                    Text(item.label).font(.chatMono)
                    Spacer()
                    Text(item.detail)
                        .font(.caption)
                        .foregroundStyle(index == selected ? .primary : .secondary)
                        .lineLimit(1)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 3)
                .background(index == selected ? Color.accentColor.opacity(0.25) : .clear)
                .contentShape(Rectangle())
                .onTapGesture {
                    model.selectCompletion(index)
                    model.acceptCompletion()
                }
            }
            Text(completion.enterAccepts ? "↑↓ choose · Tab or Return accept · Esc close" : "↑↓ choose · Tab accept · Esc close")
                .font(.caption2)
                .foregroundStyle(.tertiary)
                .padding(.horizontal, 10)
                .padding(.vertical, 3)
        }
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(.quaternary))
    }
}
