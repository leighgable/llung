//! Operator changes to the directories agents work in.

/// A requested change (the tui's `/workspace`, `/runs`, `/data`).
#[derive(Clone, Debug)]
pub enum Change {
    /// `Some(dir)` sets the workspace; `None` resets to env/default.
    Workspace(Option<String>),
    /// `Some(dir)` sets the runs dir; `None` resets to env/default.
    Runs(Option<String>),
    AddData(String),
    RemoveData(String),
    AddRw(String),
    RemoveRw(String),
}

/// One agent place as it resolves now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaceView {
    pub path: String,
    /// Where the value comes from: `default`, `saved`, `env <VAR>`, …
    pub source: String,
    /// The directory does not exist now.
    pub missing: bool,
}

/// The directories agents work in, as they resolve now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct View {
    pub workspace: PlaceView,
    pub runs: PlaceView,
    pub rw: Vec<PlaceView>,
    pub data: Vec<PlaceView>,
    /// Problem reading the saved places file, if any.
    pub load_error: Option<String>,
}
