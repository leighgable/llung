import AppKit
import LlungUI
import SwiftUI

@main
struct LlungApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate

    var body: some Scene {
        Window("llung", id: "main") {
            RootView()
                .environment(delegate.model)
        }
        .defaultSize(width: 1100, height: 720)
        .commands {
            CommandGroup(replacing: .newItem) {}
            CommandGroup(after: .toolbar) {
                Button("Stop All Agents") { delegate.model.stopAgents() }
                    .keyboardShortcut(".", modifiers: .command)
                Button("Agent Status") { delegate.model.submit("/status") }
                Button("Command Help") { delegate.model.submit("/help") }
            }
        }

        Settings {
            SettingsView()
                .environment(delegate.model)
        }
    }
}

/// Owns the app model for the life of the process: starts the core at
/// launch and stops it, with the processes it started, before exit.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let model = AppModel()
    private var signalSources: [DispatchSourceSignal] = []

    func applicationDidFinishLaunching(_ notification: Notification) {
        // SIGTERM and SIGINT quit through the normal path, so the core
        // stops the processes it started.
        for number in [SIGTERM, SIGINT] {
            signal(number, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: number, queue: .main)
            source.setEventHandler { NSApp.terminate(nil) }
            source.resume()
            signalSources.append(source)
        }
        // A bare executable (not in an app bundle) starts as an
        // accessory process without a Dock icon or menu bar.
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
        model.onQuit = { NSApp.terminate(nil) }
        model.start(relays: RelayPreference.load())
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    func applicationWillTerminate(_ notification: Notification) {
        model.shutdown()
    }
}
