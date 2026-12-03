// LlungKit — the hand-written Swift half of the bridge (plan B3).
//
// The generated `llung_ffi.swift` (same target) is a raw UniFFI
// surface: a `Client` class, DTO records/enums and an `EventListener`
// callback protocol. This file turns that into idiomatic Swift — an
// `AsyncStream` of events and throwing wrappers — and resolves the
// container paths the Rust core must not guess at (no `dirs` on iOS).
//
// All app logic stays in Rust: nothing here decides what a command
// does, it only forwards calls and re-publishes events.

import Foundation

/// Failures local to this wrapper (Rust-side failures arrive as
/// `FfiError`).
public enum LlungKitError: Error, CustomStringConvertible {
    /// The event stream could not be wired up before the client started.
    case listenerNotCreated

    public var description: String {
        switch self {
        case .listenerNotCreated:
            return "the UniFFI event listener was not created"
        }
    }
}

/// Implements the Rust callback interface and forwards every event into
/// an `AsyncStream`. The Rust actor calls `onEvent` from its own thread.
final class EventBridge: EventListener {
    private let continuation: AsyncStream<FfiEvent>.Continuation

    init(continuation: AsyncStream<FfiEvent>.Continuation) {
        self.continuation = continuation
    }

    func onEvent(event: FfiEvent) {
        continuation.yield(event)
    }
}

/// One llung client: the app core in Rust, driven from Swift.
///
/// Create exactly ONE per process (Rust owns one tokio runtime per
/// client, and the account database is single-writer). Every method is
/// safe to call from any thread — the Rust side serialises work on its
/// actor task.
public final class LlungClient: @unchecked Sendable {
    /// The raw UniFFI object, for anything this wrapper does not cover.
    public let raw: Client

    /// Every core event, in order. Finishes when the client shuts down.
    public let events: AsyncStream<FfiEvent>

    /// Retained for the lifetime of the client: Rust holds a reference
    /// to it, and so must Swift.
    private let bridge: EventBridge

    public init(config: ClientConfig) throws {
        var bridge: EventBridge?
        let stream = AsyncStream<FfiEvent> { continuation in
            bridge = EventBridge(continuation: continuation)
        }
        guard let bridge else { throw LlungKitError.listenerNotCreated }
        self.bridge = bridge
        self.events = stream
        self.raw = try Client.create(config: config, listener: bridge)
    }

    deinit {
        raw.shutdown()
    }

    // MARK: - Input

    /// One line of user input: a chat message or a `/command`. Results
    /// arrive on `events` (as `notice`, `message`, …).
    public func submit(_ line: String) throws {
        try raw.submit(line: line)
    }

    /// Register the account after a `needsRegistration` event.
    public func register(name: String, avatarPath: String? = nil) throws {
        try raw.register(name: name, avatarPath: avatarPath)
    }

    // MARK: - Agents and permissions

    /// `/agent spawn <name> [backend=… model=… thinking=…]`.
    public func spawnAgent(_ name: String, terms: [String] = []) throws {
        try raw.spawnAgent(name: name, terms: terms)
    }

    /// `/stop [agent]`: abort the running turn(s).
    public func stopAgents(_ agent: String? = nil) throws {
        try raw.stopAgents(agent: agent)
    }

    /// Answer the pending prompt (the `permissionRequested` event).
    public func answer(_ answer: PermissionAnswerDto) throws {
        try raw.answerPermission(answer: answer)
    }

    /// `/grant <effect> perpetual [agent]`.
    public func grant(_ effect: String, agent: String? = nil) throws {
        try raw.setGrant(effect: effect, agent: agent, allow: true)
    }

    /// `/grant revoke <effect> [agent]`.
    public func revoke(_ effect: String, agent: String? = nil) throws {
        try raw.setGrant(effect: effect, agent: agent, allow: false)
    }

    // MARK: - Secrets

    /// Store an API key typed into a `SecureField`. Rust writes it to
    /// the Keychain; the key never round-trips through Swift storage.
    public func storeKey(_ provider: String, key: String) throws {
        try raw.storeKey(provider: provider, key: key)
    }

    public func deleteKey(_ provider: String) throws {
        try raw.deleteKey(provider: provider)
    }

    // MARK: - State

    /// The current state for rendering (topics, peers, agents, prompt,
    /// status row). Cheap, but call it on structural events rather than
    /// per frame.
    public func snapshot() throws -> ClientSnapshot {
        try raw.snapshot()
    }

    /// Stop the Rust actor. The client is unusable afterwards; `deinit`
    /// does this too.
    public func shutdown() {
        raw.shutdown()
    }
}

public extension ClientConfig {
    /// Config for a normal app install: the account database inside the
    /// app's Application Support directory, relays from the caller.
    ///
    /// Swift owns the paths on purpose — the Rust core must never call
    /// `dirs` on iOS (plan B5).
    ///
    /// - Parameters:
    ///   - topic: start topic; `nil` uses the Rust default.
    ///   - restoreAgents: `true` on a desktop host (spawn every
    ///     remembered agent), `false` on iOS (agents run on a desktop
    ///     peer there).
    static func standard(
        fileName: String = "node.db",
        topic: String? = nil,
        relays: [String] = [],
        restoreAgents: Bool
    ) throws -> ClientConfig {
        let dir = try accountDirectory()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return ClientConfig(
            dbPath: dir.appendingPathComponent(fileName).path,
            topic: topic,
            relays: relays,
            restoreAgents: restoreAgents
        )
    }

    /// `~/Library/Application Support/llung` on macOS; the app
    /// container's Application Support directory on iOS.
    static func accountDirectory() throws -> URL {
        let base = try FileManager.default.url(
            for: .applicationSupportDirectory,
            in: .userDomainMask,
            appropriateFor: nil,
            create: true
        )
        return base.appendingPathComponent("llung", isDirectory: true)
    }

    /// Where downloaded model weights live (the model-server supervisor
    /// of plan A7 points llama-server here).
    static func modelsDirectory() throws -> URL {
        try accountDirectory().appendingPathComponent("models", isDirectory: true)
    }
}
