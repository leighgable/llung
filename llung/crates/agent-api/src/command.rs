//! Commands a frontend sends into a running agent loop.

use crate::compressor::CompressorConfig;
use crate::config::{BackendKind, ThinkingLevel};
use tokio::sync::oneshot;

/// The model backend to run an agent on.
pub struct BackendChoice {
    pub kind: BackendKind,
    /// `None`: the backend's default model.
    pub model: Option<String>,
    pub thinking: Option<ThinkingLevel>,
    /// `None`: keep the agent's current wake-on-run-end preference.
    pub wake_on_run_end: Option<bool>,
    /// The API key of a cloud backend.
    pub api_key: Option<String>,
}

/// Commands the UI sends into a running agent loop (`/grant`).
pub enum AgentCommand {
    /// Pre-authorize `effect` perpetually for this agent.
    GrantStanding { effect: String },
    /// Remove the standing grant for `effect`.
    Revoke { effect: String },
    /// List this agent's standing grants.
    ListGrants { respond: oneshot::Sender<Vec<String>> },
    /// Answer on `topic` too (`/invite <agent> #topic`). The UI also
    /// subscribes the agent's NETWORK to the topic; this tells the
    /// agent LOOP to stop filtering it out.
    JoinTopic { topic: String },
    /// Let `being_id` drive this agent (`/agent allow`). Persisted, so
    /// it survives a restart (plan C1).
    Authorize { being_id: String },
    /// Remove `being_id` from the allowlist (`/agent deny`). Persisted
    /// as a tombstone so the owner default is not re-seeded.
    Deauthorize { being_id: String },
    /// List the beings allowed to drive this agent.
    ListAuthorized { respond: oneshot::Sender<Vec<String>> },
    /// Set the history compressor (`/compact`). Rebuilds it, swaps it in
    /// (a running compactor keeps the old one until it finishes), clears
    /// the cached view, and persists the choice. `respond` gets the
    /// applied `CompressorConfig::describe()` line, or the reason the
    /// compressor was left unchanged (unknown backend, missing API key)
    /// — the UI must not claim success the agent did not apply.
    SetCompressor { config: CompressorConfig, respond: oneshot::Sender<Result<String, String>> },
    /// Report the persisted compressor choice (`/compact` with no args).
    GetCompressor { respond: oneshot::Sender<CompressorConfig> },
    /// Move the agent to another model backend (`/agent spawn` with the
    /// name of a running agent). Its identity, history, grants, watches
    /// and queued messages stay; turns that start afterwards use the
    /// new backend. `respond` gets one line naming the backend and model
    /// now in use, or why the agent stays on its current one.
    SetBackend { choice: BackendChoice, respond: oneshot::Sender<Result<String, String>> },
    /// Abort the running turn (`/stop`). Queued messages and watches
    /// stay; tool output streamed so far stays in the chat.
    Stop,
}