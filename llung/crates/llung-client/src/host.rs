//! Persistent agents (plan C5): `~/.config/llung/agents.toml`.
//!
//! An always-on host (`llung-cli --headless`, a systemd user service,
//! a launchd agent) must come back with the SAME agents it had before —
//! not because a UI happened to spawn them in a past session, but
//! because the operator declared them. Each entry pins name, backend,
//! model, thinking, topics, who may drive it (`authorized`, plan C1)
//! and its standing grants.
//!
//! Identity still rides on the DB spawn records (`agent_spawns`): the
//! TOML is the DECLARATION, the DB row is the provisioning (being id,
//! kernel state, watches, inbox). A name in agents.toml that was never
//! spawned provisions fresh on first host start.
//!
//! Keys NEVER go in this file: API keys stay in the keyring/Keychain
//! (secrets.rs); an agent whose backend needs one fails to spawn with
//! the usual `/key set …` hint. The file is plain config, people put it
//! in dotfiles repos.
//!
//! `/agent spawn <name> … --save` writes an entry (name, terms,
//! topics); edit the file for `authorized`/`grants`.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentEntry {
    /// The agent's display name (`@name` in chat).
    pub name: String,
    /// `backend=llamacpp` etc. without the key (None → default).
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    /// `low|medium|high`.
    #[serde(default)]
    pub thinking: Option<String>,
    /// Topics it answers on; the first is its home.
    #[serde(default)]
    pub topics: Vec<String>,
    /// Being ids allowed to drive it (plan C1). The owner is ALWAYS
    /// included even when the list omits them — a typo here must not
    /// lock the operator out of their own agent.
    #[serde(default)]
    pub authorized: Vec<String>,
    /// Standing grants applied after spawn (`gpu:torch`, `proc:bash`, …).
    #[serde(default)]
    pub grants: Vec<String>,
    /// Plan C7: also take a model turn when a run's notify-watch fires
    /// ("summarize metrics.csv and publish a loss plot"). Costs tokens;
    /// the no-token "run finished" post happens regardless.
    #[serde(default)]
    pub wake_on_run_end: bool,
    /// History compressor backend (`/compact`). None = rules-only
    /// truncation (the default). `compressor_model` None = backend default.
    #[serde(default)]
    pub compressor_backend: Option<String>,
    #[serde(default)]
    pub compressor_model: Option<String>,
}

impl AgentEntry {
    /// The `terms` shape `spawn_from_command` parses.
    pub fn terms(&self) -> Vec<String> {
        let mut t = Vec::new();
        if let Some(b) = &self.backend {
            t.push(format!("backend={b}"));
        }
        if let Some(m) = &self.model {
            t.push(format!("model={m}"));
        }
        if let Some(th) = &self.thinking {
            t.push(format!("thinking={th}"));
        }
        t
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostConfig {
    #[serde(default)]
    pub agents: Vec<AgentEntry>,
}

/// `<config dir>/llung/agents.toml` (next to places.json).
/// `LLUNG_AGENTS_FILE` overrides (tests, exotic layouts);
/// `LLUNG_CONFIG_DIR` relocates the whole config dir.
pub fn host_config_path() -> PathBuf {
    if let Some(p) = std::env::var_os("LLUNG_AGENTS_FILE").filter(|p| !p.to_string_lossy().is_empty())
    {
        return PathBuf::from(p);
    }
    let base = match std::env::var_os("LLUNG_CONFIG_DIR").filter(|d| !d.to_string_lossy().is_empty())
    {
        Some(dir) => PathBuf::from(dir),
        None => dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("llung"),
    };
    base.join("agents.toml")
}

impl HostConfig {
    /// Missing file = empty config (not an error). A PARSE error is
    /// surfaced: silently ignoring a typo'd agents.toml would let an
    /// operator believe their agents were declared.
    pub fn load(path: &Path) -> Result<Self, String> {
        match std::fs::read_to_string(path) {
            Ok(text) => toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    /// Atomic write (temp + rename), like places.json.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        let tmp = path.with_extension("toml.tmp");
        let text = toml::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(&tmp, format!("# llung persistent agents (plan C5).\n# API keys never belong here — they live in the login keyring.\n{text}"))
            .map_err(|e| format!("{}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Insert or replace the entry for `name`, keeping file order
    /// stable for existing entries.
    pub fn upsert(&mut self, entry: AgentEntry) {
        match self.agents.iter_mut().find(|a| a.name == entry.name) {
            Some(existing) => *existing = entry,
            None => self.agents.push(entry),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "llung-agents-{tag}-{}-{}.toml",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn round_trip_and_missing_file() {
        let path = temp_path("rt");
        // Missing file: empty config, no error.
        assert_eq!(HostConfig::load(&path).unwrap(), HostConfig::default());

        let mut cfg = HostConfig::default();
        cfg.upsert(AgentEntry {
            name: "scout".into(),
            backend: Some("llamacpp".into()),
            model: Some("sensenova-9b".into()),
            thinking: None,
            topics: vec!["lab".into(), "introductions".into()],
            authorized: vec!["12D3KooWOwner".into()],
            grants: vec!["gpu:torch".into(), "proc:bash".into()],
            wake_on_run_end: true,
            compressor_backend: Some("llamacpp".into()),
            compressor_model: Some("inkling-small".into()),
        });
        cfg.save(&path).unwrap();
        let back = HostConfig::load(&path).unwrap();
        assert_eq!(back, cfg);

        // Upsert replaces in place.
        cfg.upsert(AgentEntry {
            name: "scout".into(),
            model: Some("other".into()),
            ..Default::default()
        });
        assert_eq!(cfg.agents.len(), 1);
        assert_eq!(cfg.agents[0].model.as_deref(), Some("other"));

        // A broken file is an ERROR, not a silent empty config.
        std::fs::write(&path, "this = is not valid toml [[[").unwrap();
        assert!(HostConfig::load(&path).is_err());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn terms_render_spawn_syntax() {
        let e = AgentEntry {
            name: "scout".into(),
            backend: Some("kimi".into()),
            model: Some("kimi-k2-0905-preview".into()),
            thinking: Some("high".into()),
            ..Default::default()
        };
        assert_eq!(
            e.terms(),
            vec![
                "backend=kimi".to_string(),
                "model=kimi-k2-0905-preview".to_string(),
                "thinking=high".to_string()
            ]
        );
        assert_eq!(AgentEntry::default().terms(), Vec::<String>::new());
    }

    #[test]
    fn path_respects_env_overrides() {
        // Same unsafe-env-in-test pattern the agent crate uses; this
        // test only touches LLUNG_* vars no other test reads.
        let path = temp_path("env");
        #[allow(unused_unsafe)]
        unsafe {
            std::env::set_var("LLUNG_AGENTS_FILE", &path);
        }
        assert_eq!(host_config_path(), path);
        #[allow(unused_unsafe)]
        unsafe {
            std::env::remove_var("LLUNG_AGENTS_FILE");
            std::env::set_var("LLUNG_CONFIG_DIR", "/tmp/llung-cfg-test");
        }
        assert_eq!(host_config_path(), PathBuf::from("/tmp/llung-cfg-test/agents.toml"));
        #[allow(unused_unsafe)]
        unsafe {
            std::env::remove_var("LLUNG_CONFIG_DIR");
        }
        // Default lands in the config dir named llung.
        let p = host_config_path();
        assert_eq!(p.file_name().unwrap(), "agents.toml");
        std::fs::remove_file(&path).ok();
    }
}
