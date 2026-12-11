import Foundation
import LlungKit
import Observation

/// The state behind the settings window: the saved runtime settings,
/// the agent places, the model server's answer and the key status.
@MainActor
@Observable
public final class SettingsModel {
    public private(set) var runtime: RuntimeSettingsDto?
    public private(set) var places: PlacesDto?
    /// The model server's last answer; `nil` before the first check.
    public private(set) var server: ModelServerStatusDto?
    public private(set) var checkingServer = false
    public private(set) var keys: [KeyStatusDto] = []
    /// What the last change did, one line each.
    public private(set) var report: [String] = []

    public init() {}

    /// Read the settings and places as they resolve now.
    public func reload() {
        runtime = runtimeSettings()
        places = LlungKit.places()
    }

    public func apply(_ change: RuntimeChangeDto) {
        record { try changeRuntime(change: change) }
    }

    public func apply(_ change: PlacesChangeDto) {
        record { try changePlaces(change: change) }
    }

    private func record(_ change: () throws -> ChangeReportDto) {
        do {
            let result = try change()
            var lines = result.changes.map { "✓ \($0)" } + result.warnings.map { "⚠ \($0)" }
            if result.changes.isEmpty { lines.insert("unchanged", at: 0) }
            report = lines
        } catch {
            report = ["✗ \(AppModel.describe(error))"]
        }
        reload()
    }

    /// Ask the model server for its models.
    public func checkServer(using model: AppModel) async {
        checkingServer = true
        server = await model.modelServerStatus()
        checkingServer = false
    }

    public func loadKeys(using model: AppModel) async {
        keys = await model.keyStatus()
    }
}
