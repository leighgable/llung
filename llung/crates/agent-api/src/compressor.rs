//! An agent's history-compressor choice.

use serde::{Deserialize, Serialize};

/// An agent's history-compressor choice (plan: `/compact`). `backend`
/// `None` = rules-only truncation (the default — no implicit model).
/// Persisted per agent; `model` `None` = the backend's default model.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompressorConfig {
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
}
impl CompressorConfig {
    /// Rules-only (no model): the default and `/compact rules`.
    pub fn is_rules(&self) -> bool {
        self.backend.is_none()
    }

    /// One line for `/compact` display.
    pub fn describe(&self) -> String {
        match &self.backend {
            None => "rules (truncation, no model)".to_string(),
            Some(b) => format!("{b}/{}", self.model.as_deref().unwrap_or("default")),
        }
    }

    /// From the persisted `(backend, model)` row (None row = default).
    pub fn from_db(row: Option<(Option<String>, Option<String>)>) -> Self {
        match row {
            None => Self::default(),
            Some((backend, model)) => Self { backend, model },
        }
    }
}