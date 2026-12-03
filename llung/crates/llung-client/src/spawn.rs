//! Remembered agent spawns (moved verbatim from `tui/src/app.rs`).

use llung_core::storage::db::Database;

/// How a local agent was spawned, remembered in the account DB
/// (`agent_spawns`) so it can be resumed with the same identity.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default)]
pub struct SpawnSpec {
    /// `/agent spawn` options: backend=, model=, thinking=.
    pub terms: Vec<String>,
    /// Topics it answers on; the first is its home.
    pub topics: Vec<String>,
}

/// The remembered spawn of agent `name`, if any.
pub fn stored_spawn(db: &Database, name: &str) -> Option<SpawnSpec> {
    db.agent_spawn_load_all()
        .ok()?
        .into_iter()
        .find(|(n, _, _)| n == name)
        .and_then(|(_, _, spec)| serde_json::from_str(&spec).ok())
}
