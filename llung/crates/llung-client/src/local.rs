//! Agent hosting on this machine: the tool catalogue, the directories
//! agents work in, the runtime settings (model server, interpreters),
//! locally run tools and the sandbox. Desktop targets do this through
//! the `agent` crate. iOS hosts no agents: listings there say so,
//! tools and changes are refused, and the rest are no-ops.

/// Whether this build can host agents.
pub const SUPPORTED: bool = cfg!(not(target_os = "ios"));

/// What a request to host an agent is told where `SUPPORTED` is false.
pub const UNSUPPORTED: &str = "agents run on a desktop peer";

/// What a change to the agent places or the runtime settings did.
pub struct ChangeReport {
    pub changes: Vec<String>,
    pub warnings: Vec<String>,
}

pub use imp::*;

#[cfg(not(target_os = "ios"))]
mod imp {
    use super::ChangeReport;
    use agent_api::places::Change;
    use llung_core::network::message::ChatMessage;

    /// `/tools` output: every tool this install can run (empty `name`),
    /// or one tool's description, usage and argument schema. A tool this
    /// install cannot run is absent from the list; asked for by name,
    /// its entry says why.
    pub fn tool_listing(name: &str) -> Vec<String> {
        let catalog = agent::tools::tool_catalog();
        if name.is_empty() {
            let mut lines = vec!["Tools:".to_string()];
            for spec in agent::tools::available_tools() {
                lines.push(format!("  {} — {}", spec.name, spec.description));
            }
            lines.push("Usage: /tools <name> — full description and arguments".into());
            return lines;
        }
        let Some(spec) = catalog.iter().find(|t| t.name == name) else {
            return vec![format!("Unknown tool '{name}' — try /tools for the list")];
        };
        let mut lines = vec![
            format!("{} — {}", spec.name, spec.description),
            format!("usage: {}", spec.usage),
        ];
        if let Some(reason) = agent::tools::unavailable_reason(spec.name) {
            lines.insert(1, format!("(not in this build) {reason}"));
        }
        if let Ok(schema) = serde_json::from_str::<serde_json::Value>(spec.schema) {
            if let Ok(pretty) = serde_json::to_string_pretty(&schema) {
                lines.push("arguments (JSON schema):".into());
                lines.extend(pretty.lines().map(str::to_string));
            }
        }
        lines
    }

    /// Run tool `name` in this process on JSON `arguments`, outside any
    /// agent turn. Returns the tool's output.
    pub async fn run_tool(name: &str, arguments: &str) -> Result<String, String> {
        agent::tools::run_tool_locally(name, arguments).await
    }

    /// One line per agent place, then a warning line when the saved
    /// places could not be read.
    pub fn places_lines() -> Vec<String> {
        let mut lines = agent::places::current().describe();
        if let Some(err) = agent::places::load_error() {
            lines.push(format!("⚠ could not read the saved places: {err}"));
        }
        lines
    }

    /// Apply `change` to the live agent places and save it.
    pub fn places_change(change: Change) -> Result<ChangeReport, String> {
        let report = agent::places::change(change)?;
        Ok(ChangeReport { changes: report.changes, warnings: report.warnings })
    }

    /// One line per runtime setting (model server URL, model id, tool
    /// protocol, interpreter directories) with its value and source.
    pub fn runtime_lines() -> Vec<String> {
        agent::settings::describe()
    }

    /// Apply `change` to the runtime settings and save it.
    pub fn runtime_change(change: agent_api::settings::Change) -> Result<ChangeReport, String> {
        let report = agent::settings::change(change)?;
        Ok(ChangeReport { changes: report.changes, warnings: report.warnings })
    }

    /// The agent places as they resolve now.
    pub fn places_view() -> Option<agent_api::places::View> {
        use agent_api::places::PlaceView;
        let places = agent::places::current();
        let place = |path: &std::path::Path, source: agent::places::Source| PlaceView {
            path: path.display().to_string(),
            source: source.label(),
            missing: !path.is_dir(),
        };
        let list = |places: &[agent::places::Place]| -> Vec<PlaceView> {
            places.iter().map(|p| place(&p.path, p.source)).collect()
        };
        Some(agent_api::places::View {
            workspace: place(places.workspace(), places.workspace.source),
            runs: place(places.runs(), places.runs.source),
            rw: list(&places.rw),
            data: list(&places.data),
            load_error: agent::places::load_error(),
        })
    }

    /// The runtime settings as they resolve now.
    pub fn runtime_view() -> Option<agent_api::settings::View> {
        Some(agent::settings::view())
    }

    /// Ask the local model server which models it serves, waiting at
    /// most five seconds.
    pub async fn model_server_status() -> Option<agent_api::settings::ServerStatus> {
        let url = agent::interface::llama_base_url();
        let query = agent::interface::models_at(&url);
        let models = tokio::time::timeout(std::time::Duration::from_secs(5), query)
            .await
            .unwrap_or_default();
        Some(agent_api::settings::ServerStatus { url, models, pinned: agent::settings::model() })
    }

    /// Bytes of the budgeted summary-tree view an agent would read for
    /// `messages`, computed with the rule-based summarizer (no model
    /// call).
    pub fn compressed_view_bytes(messages: &[ChatMessage], budget: usize) -> Option<usize> {
        use agent::history::{HeadlineSummarizer, HistoryCompressor};
        let compressor = HistoryCompressor::new(Box::new(HeadlineSummarizer::new()), budget);
        let tree = futures::executor::block_on(compressor.compress(messages));
        Some(compressor.flatten_budgeted(&tree, budget).len())
    }

    /// Stop every sandboxed process this app started. Blocking: call it
    /// via `spawn_blocking` on the way out.
    pub fn shutdown() {
        agent::sandbox::shutdown();
    }
}

#[cfg(target_os = "ios")]
mod imp {
    use super::{ChangeReport, UNSUPPORTED};
    use agent_api::places::Change;
    use llung_core::network::message::ChatMessage;

    /// `/tools` output: one line saying tools run on a desktop peer.
    pub fn tool_listing(_name: &str) -> Vec<String> {
        vec![format!("Tools: none on this device — {UNSUPPORTED}")]
    }

    /// Refuses: no tool runs on this device.
    pub async fn run_tool(name: &str, _arguments: &str) -> Result<String, String> {
        Err(format!("{name}: not available on this device — {UNSUPPORTED}"))
    }

    /// One line saying this device has no agent places.
    pub fn places_lines() -> Vec<String> {
        vec![format!("none on this device — {UNSUPPORTED}")]
    }

    /// Refuses: this device has no agent places.
    pub fn places_change(_change: Change) -> Result<ChangeReport, String> {
        Err(UNSUPPORTED.to_string())
    }

    /// One line saying this device has no runtime settings.
    pub fn runtime_lines() -> Vec<String> {
        vec![format!("none on this device — {UNSUPPORTED}")]
    }

    /// Refuses: this device has no runtime settings.
    pub fn runtime_change(_change: agent_api::settings::Change) -> Result<ChangeReport, String> {
        Err(UNSUPPORTED.to_string())
    }

    /// `None`: this device has no agent places.
    pub fn places_view() -> Option<agent_api::places::View> {
        None
    }

    /// `None`: this device has no runtime settings.
    pub fn runtime_view() -> Option<agent_api::settings::View> {
        None
    }

    /// `None`: this device uses no local model server.
    pub async fn model_server_status() -> Option<agent_api::settings::ServerStatus> {
        None
    }

    /// `None`: no agent reads a compressed view on this device.
    pub fn compressed_view_bytes(_messages: &[ChatMessage], _budget: usize) -> Option<usize> {
        None
    }

    /// No-op: this device starts no sandboxed process.
    pub fn shutdown() {}
}
