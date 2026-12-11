//! Operator changes to the machine-local runtime settings.

/// A requested change (`/modelserver`, `/interpreters`). `None` resets
/// a value to its environment variable or default.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Change {
    /// Base URL of the local model server, including `/v1`.
    ServerUrl(Option<String>),
    /// Model id asked of the local model server.
    Model(Option<String>),
    /// Tool-call format taught to local models: line | xml | hermes.
    ToolProtocol(Option<String>),
    /// A venv, a `bin` directory or an interpreter binary.
    AddInterpreter(String),
    RemoveInterpreter(String),
}
