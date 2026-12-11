//! Streamed output of a local agent turn.

/// Incremental reply text from a local agent turn, for UI streaming.
/// Local-only: the complete reply still travels as one gossipsub
/// message; remote peers see the block.
pub enum AgentStream {
    /// The model started working on reply `message_id`: no output yet.
    /// Lets the UI show a spinner during the thinking phase instead of
    /// silence before the first delta.
    Working {
        topic: String,
        message_id: String,
        being_id: String,
        sender_name: String,
    },
    /// Append reasoning scratchpad text to the in-progress reply. The
    /// UI counts it as activity (spinner, then an elided trace) — it is
    /// never the answer itself.
    Thought {
        topic: String,
        message_id: String,
        delta: String,
    },
    /// Append text to the in-progress reply `message_id`.
    Delta {
        topic: String,
        message_id: String,
        being_id: String,
        sender_name: String,
        delta: String,
    },
    /// Withdraw the streamed preview of `message_id`: the "reply" turned
    /// out to be a tool call (or was discarded) and must not stay on
    /// screen as text.
    Retract {
        topic: String,
        message_id: String,
    },
}