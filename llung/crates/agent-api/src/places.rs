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