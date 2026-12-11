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

/// Where a model-server value in force comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Origin {
    /// The named environment variable.
    Env(String),
    /// The saved settings file.
    Saved,
    /// Nothing names a value.
    Default,
}

/// One model-server setting as it resolves now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Value {
    /// The value in force; `None` when `origin` is `Default`.
    pub value: Option<String>,
    pub origin: Origin,
    /// What applies while nothing names a value.
    pub fallback: String,
}

/// A saved interpreter directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterpreterDir {
    pub path: String,
    /// The directory does not exist now.
    pub missing: bool,
}

/// The runtime settings as they resolve now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct View {
    pub server_url: Value,
    pub model: Value,
    pub tool_protocol: Value,
    pub interpreter_dirs: Vec<InterpreterDir>,
    /// Problem reading the saved settings file, if any.
    pub load_error: Option<String>,
}

/// What the local model server answered when asked for its models.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServerStatus {
    /// Base URL that was queried.
    pub url: String,
    /// Model ids the server lists; empty when it could not be queried.
    pub models: Vec<String>,
    /// The model id the settings name, if any.
    pub pinned: Option<String>,
}
