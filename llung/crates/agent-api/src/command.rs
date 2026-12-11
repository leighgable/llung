//! Commands a frontend sends into a running agent loop.

use crate::compressor::CompressorConfig;
use tokio::sync::oneshot;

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
    /// the cached view, and persists the choice.
    SetCompressor { config: CompressorConfig },
    /// Report the persisted compressor choice (`/compact` with no args).
    GetCompressor { respond: oneshot::Sender<CompressorConfig> },
    /// Abort the running turn (`/stop`). Queued messages and watches
    /// stay; tool output streamed so far stays in the chat.
    Stop,
}