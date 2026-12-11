// crates/agent/src/settings.rs
//
// Machine-local runtime settings: the local model server (base URL,
// model id, tool-call format) and the directories interpreters are
// looked up in.
//
// Model-server values resolve per value, first match wins:
//
//   1. environment: LLUNG_LLAMA_URL, LLUNG_LLAMA_MODEL,
//      LLUNG_TOOL_PROTOCOL (read at every lookup)
//   2. the saved file `<config dir>/llung/runtime.json`
//   3. none: the caller applies its default
//
// Interpreter directories have no environment form. The saved list is
// searched before PATH, for the interpreter names only
// (`sandbox::closure::INTERPRETERS`).

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};

pub use agent_api::settings::{Change, InterpreterDir, Origin, Value, View};

use crate::sandbox::closure::INTERPRETERS;

const URL_VAR: &str = "LLUNG_LLAMA_URL";
const MODEL_VAR: &str = "LLUNG_LLAMA_MODEL";
const PROTOCOL_VAR: &str = "LLUNG_TOOL_PROTOCOL";

/// `runtime.json`: what the operator saved on this machine.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Saved {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_server_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_protocol: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interpreter_dirs: Vec<PathBuf>,
}

impl Saved {
    /// A missing file is the default (nothing saved).
    pub fn load(path: &Path) -> Result<Self, String> {
        match std::fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    /// Atomic write (temp file + rename).
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        let tmp = path.with_extension("json.tmp");
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(&tmp, text + "\n").map_err(|e| format!("{}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Validate `change` and apply it. Relative interpreter paths
    /// resolve against `base`. Returns one line describing what changed
    /// (`None` when the value was already that) and any warnings.
    fn apply(&mut self, change: Change, base: &Path) -> Result<(Option<String>, Vec<String>), String> {
        let mut warnings = Vec::new();
        let before = self.clone();
        let line = match change {
            Change::ServerUrl(None) => {
                self.model_server_url = None;
                "model server: saved URL removed".to_string()
            }
            Change::ServerUrl(Some(raw)) => {
                let url = normalize_url(&raw)?;
                if !url.ends_with("/v1") {
                    warnings.push(format!(
                        "{url} does not end in /v1 — requests go to {url}/models and \
                         {url}/chat/completions"
                    ));
                }
                self.model_server_url = Some(url.clone());
                format!("model server: {url}")
            }
            Change::Model(None) => {
                self.model = None;
                "model: saved id removed".to_string()
            }
            Change::Model(Some(raw)) => {
                let id = raw.trim().to_string();
                if id.is_empty() {
                    return Err("a model id is required".into());
                }
                self.model = Some(id.clone());
                format!("model: {id}")
            }
            Change::ToolProtocol(None) => {
                self.tool_protocol = None;
                "tool protocol: saved value removed".to_string()
            }
            Change::ToolProtocol(Some(raw)) => {
                let name = raw.trim().to_ascii_lowercase();
                if crate::tools::ToolProtocol::parse(&name).is_none() {
                    return Err(format!("unknown tool protocol '{name}' — line | xml | hermes"));
                }
                self.tool_protocol = Some(name.clone());
                format!("tool protocol: {name}")
            }
            Change::AddInterpreter(raw) => {
                let dir = interpreter_dir(&raw, base)?;
                if !self.interpreter_dirs.contains(&dir) {
                    self.interpreter_dirs.push(dir.clone());
                }
                format!("interpreter directory added: {}", dir.display())
            }
            Change::RemoveInterpreter(raw) => {
                let wanted = absolutize(&raw, base);
                // The spellings `AddInterpreter` accepts: the directory,
                // a venv root, an interpreter binary.
                let mut candidates = vec![wanted.clone(), wanted.join("bin")];
                let names_binary = wanted
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| INTERPRETERS.contains(&n));
                if let Some(parent) = wanted.parent().filter(|_| names_binary) {
                    candidates.push(parent.to_path_buf());
                }
                let found = self.interpreter_dirs.iter().position(|saved| {
                    candidates
                        .iter()
                        .any(|c| c == saved || c.canonicalize().is_ok_and(|c| &c == saved))
                });
                let Some(index) = found else {
                    return Err(format!("{} is not a saved interpreter directory", wanted.display()));
                };
                let dir = self.interpreter_dirs.remove(index);
                format!("interpreter directory removed: {}", dir.display())
            }
        };
        Ok(((*self != before).then_some(line), warnings))
    }
}

/// Trimmed, without a trailing `/`. Refuses anything but http(s) with a
/// host.
fn normalize_url(raw: &str) -> Result<String, String> {
    let url = raw.trim().trim_end_matches('/');
    let rest = url.strip_prefix("http://").or_else(|| url.strip_prefix("https://"));
    match rest {
        Some(rest) if !rest.is_empty() && !rest.starts_with('/') => Ok(url.to_string()),
        _ => Err(format!("'{}' is not an http:// or https:// URL", raw.trim())),
    }
}

/// `~`-expanded and absolute (relative to `base`).
fn absolutize(raw: &str, base: &Path) -> PathBuf {
    let p = PathBuf::from(shellexpand::tilde(raw.trim()).as_ref());
    if p.is_absolute() { p } else { base.join(p) }
}

fn holds_interpreter(dir: &Path) -> bool {
    INTERPRETERS.iter().any(|name| dir.join(name).is_file())
}

/// The canonical directory holding the interpreters `raw` names: `raw`
/// itself, its `bin` subdirectory (a venv root), or its parent (an
/// interpreter binary). Refuses a path that holds no interpreter.
fn interpreter_dir(raw: &str, base: &Path) -> Result<PathBuf, String> {
    if raw.trim().is_empty() {
        return Err("a venv, a bin directory or an interpreter is required".into());
    }
    let path = absolutize(raw, base);
    let dir = if path.is_file() {
        path.parent().map(Path::to_path_buf).unwrap_or_default()
    } else if holds_interpreter(&path.join("bin")) {
        path.join("bin")
    } else {
        path.clone()
    };
    if !dir.is_dir() {
        return Err(format!("{} does not exist", path.display()));
    }
    if !holds_interpreter(&dir) {
        return Err(format!(
            "no interpreter ({}) in {}",
            INTERPRETERS.join(", "),
            dir.display()
        ));
    }
    dir.canonicalize().map_err(|e| format!("{}: {e}", dir.display()))
}

/// Where a value came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Env(&'static str),
    Saved,
}

/// The environment value when it is set and not blank, else the saved
/// one.
fn pick(var: &'static str, env: Option<String>, saved: &Option<String>) -> Option<(String, Source)> {
    env.map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .map(|v| (v, Source::Env(var)))
        .or_else(|| saved.clone().map(|v| (v, Source::Saved)))
}

// ---------------------------------------------------------------- global

/// `<config dir>/llung/runtime.json`, beside `places.json`. `None` in
/// unit tests.
pub fn settings_file() -> Option<PathBuf> {
    crate::places::places_file().map(|p| p.with_file_name("runtime.json"))
}

struct State {
    saved: Saved,
    /// Problem reading runtime.json at startup.
    load_error: Option<String>,
}

static STATE: OnceLock<RwLock<State>> = OnceLock::new();

fn state() -> &'static RwLock<State> {
    STATE.get_or_init(|| {
        let (saved, load_error) = match settings_file().map(|path| Saved::load(&path)) {
            Some(Ok(saved)) => (saved, None),
            Some(Err(e)) => (Saved::default(), Some(e)),
            None => (Saved::default(), None),
        };
        RwLock::new(State { saved, load_error })
    })
}

fn saved() -> Saved {
    state().read().unwrap_or_else(|e| e.into_inner()).saved.clone()
}

fn env(var: &str) -> Option<String> {
    std::env::var(var).ok()
}

/// Base URL of the local model server, when the environment or the
/// saved settings name one.
pub fn model_server_url() -> Option<String> {
    pick(URL_VAR, env(URL_VAR), &saved().model_server_url).map(|(v, _)| v)
}

/// Model id for the local model server, when the environment or the
/// saved settings name one.
pub fn model() -> Option<String> {
    pick(MODEL_VAR, env(MODEL_VAR), &saved().model).map(|(v, _)| v)
}

/// Tool-call format name, when the environment or the saved settings
/// name one.
pub fn tool_protocol() -> Option<String> {
    pick(PROTOCOL_VAR, env(PROTOCOL_VAR), &saved().tool_protocol).map(|(v, _)| v)
}

/// Saved directories searched for interpreters before PATH.
pub fn interpreter_dirs() -> Vec<PathBuf> {
    saved().interpreter_dirs
}

/// The settings as they resolve now.
pub fn view() -> View {
    let st = state().read().unwrap_or_else(|e| e.into_inner());
    let value = |var: &'static str, saved: &Option<String>, fallback: String| {
        match pick(var, env(var), saved) {
            Some((v, Source::Env(var))) => Value { value: Some(v), origin: Origin::Env(var.into()), fallback },
            Some((v, Source::Saved)) => Value { value: Some(v), origin: Origin::Saved, fallback },
            None => Value { value: None, origin: Origin::Default, fallback },
        }
    };
    View {
        server_url: value(URL_VAR, &st.saved.model_server_url, crate::interface::llama_base_url_from(None)),
        model: value(MODEL_VAR, &st.saved.model, "the first model the server lists".into()),
        tool_protocol: value(
            PROTOCOL_VAR,
            &st.saved.tool_protocol,
            "from the model's chat template".into(),
        ),
        interpreter_dirs: st
            .saved
            .interpreter_dirs
            .iter()
            .map(|dir| InterpreterDir { path: dir.display().to_string(), missing: !dir.is_dir() })
            .collect(),
        load_error: st.load_error.clone(),
    }
}

fn describe_value(label: &str, value: &Value) -> String {
    match (&value.value, &value.origin) {
        (Some(v), Origin::Env(var)) => format!("{label}{v}  (env {var})"),
        (Some(v), _) => format!("{label}{v}  (saved)"),
        (None, _) => format!("{label}{}  (default)", value.fallback),
    }
}

/// One line per setting with its value and source, then a warning line
/// when runtime.json could not be read.
pub fn describe() -> Vec<String> {
    let view = view();
    let mut lines = vec![
        describe_value("model server  ", &view.server_url),
        describe_value("model         ", &view.model),
        describe_value("tool protocol ", &view.tool_protocol),
    ];
    if view.interpreter_dirs.is_empty() {
        lines.push("interpreters  found on PATH  (default)".into());
    }
    for dir in &view.interpreter_dirs {
        let missing = if dir.missing { "  ✗ missing" } else { "" };
        lines.push(format!("interpreters  {}  (saved){missing}", dir.path));
    }
    if let Some(err) = &view.load_error {
        lines.push(format!("⚠ could not read the saved settings: {err}"));
    }
    lines
}

/// What a change did.
pub struct Report {
    /// One line per value that changed; empty when nothing did.
    pub changes: Vec<String>,
    pub warnings: Vec<String>,
}

/// Apply an operator change and save it. Model-server values reach
/// agents spawned afterwards; interpreter directories reach interpreter
/// sessions started afterwards.
pub fn change(change: Change) -> Result<Report, String> {
    let shadow = match &change {
        Change::ServerUrl(Some(_)) => Some(URL_VAR),
        Change::Model(Some(_)) => Some(MODEL_VAR),
        Change::ToolProtocol(Some(_)) => Some(PROTOCOL_VAR),
        _ => None,
    };
    let base = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/"));
    let mut st = state().write().unwrap_or_else(|e| e.into_inner());
    let mut saved = st.saved.clone();
    let (line, mut warnings) = saved.apply(change, &base)?;
    if let Some(var) = shadow.filter(|var| env(var).is_some_and(|v| !v.trim().is_empty())) {
        warnings.push(format!("{var} is set in the environment and wins over the saved value"));
    }
    if line.is_some() {
        if let Some(path) = settings_file() {
            if let Err(e) = saved.save(&path) {
                warnings.push(format!("applied for this session, but not saved: {e}"));
            }
        }
        st.saved = saved;
        st.load_error = None;
    }
    Ok(Report { changes: line.into_iter().collect(), warnings })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("llung-settings-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.canonicalize().unwrap()
    }

    fn venv(root: &Path) -> PathBuf {
        let bin = root.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::write(bin.join("python3"), "").unwrap();
        bin
    }

    #[test]
    fn environment_wins_over_saved_and_blank_counts_as_unset() {
        let saved = Some("saved".to_string());
        assert_eq!(pick("V", Some(" env ".into()), &saved), Some(("env".into(), Source::Env("V"))));
        assert_eq!(pick("V", Some("  ".into()), &saved), Some(("saved".into(), Source::Saved)));
        assert_eq!(pick("V", None, &saved), Some(("saved".into(), Source::Saved)));
        assert_eq!(pick("V", None, &None), None);
    }

    #[test]
    fn urls_are_normalized_and_non_http_is_refused() {
        assert_eq!(normalize_url(" http://localhost:1234/v1/ ").unwrap(), "http://localhost:1234/v1");
        assert_eq!(normalize_url("https://host/v1").unwrap(), "https://host/v1");
        assert!(normalize_url("localhost:1234/v1").is_err());
        assert!(normalize_url("http://").is_err());
        assert!(normalize_url("file:///etc/passwd").is_err());
        assert!(normalize_url("").is_err());
    }

    #[test]
    fn server_values_set_reset_and_report_no_change() {
        let base = Path::new("/");
        let mut saved = Saved::default();
        let (line, warnings) =
            saved.apply(Change::ServerUrl(Some("http://localhost:1234/v1/".into())), base).unwrap();
        assert_eq!(line.as_deref(), Some("model server: http://localhost:1234/v1"));
        assert!(warnings.is_empty());
        assert_eq!(saved.model_server_url.as_deref(), Some("http://localhost:1234/v1"));

        let (line, _) =
            saved.apply(Change::ServerUrl(Some("http://localhost:1234/v1".into())), base).unwrap();
        assert_eq!(line, None, "same value is no change");

        let (_, warnings) =
            saved.apply(Change::ServerUrl(Some("http://localhost:11434".into())), base).unwrap();
        assert_eq!(warnings.len(), 1, "a base without /v1 is saved with a warning");

        saved.apply(Change::Model(Some(" qwen/qwen4 ".into())), base).unwrap();
        assert_eq!(saved.model.as_deref(), Some("qwen/qwen4"));
        assert!(saved.apply(Change::Model(Some("  ".into())), base).is_err());

        saved.apply(Change::ToolProtocol(Some("XML".into())), base).unwrap();
        assert_eq!(saved.tool_protocol.as_deref(), Some("xml"));
        assert!(saved.apply(Change::ToolProtocol(Some("yaml".into())), base).is_err());
        assert_eq!(saved.tool_protocol.as_deref(), Some("xml"), "a refused change leaves the value");

        saved.apply(Change::ServerUrl(None), base).unwrap();
        saved.apply(Change::Model(None), base).unwrap();
        saved.apply(Change::ToolProtocol(None), base).unwrap();
        assert_eq!(saved, Saved::default());
    }

    #[test]
    fn an_interpreter_is_accepted_as_venv_bin_dir_or_binary() {
        let root = temp_dir("interp");
        let bin = venv(&root.join("venv"));
        let base = Path::new("/");
        for given in [root.join("venv"), bin.clone(), bin.join("python3")] {
            assert_eq!(interpreter_dir(given.to_str().unwrap(), base).unwrap(), bin);
        }
        assert_eq!(interpreter_dir("venv", &root).unwrap(), bin, "relative to the base");

        let empty = root.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert!(interpreter_dir(empty.to_str().unwrap(), base).unwrap_err().contains("no interpreter"));
        assert!(interpreter_dir(root.join("absent").to_str().unwrap(), base)
            .unwrap_err()
            .contains("does not exist"));
        assert!(interpreter_dir(" ", base).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn interpreter_directories_add_once_and_remove_by_any_spelling() {
        let root = temp_dir("list");
        let bin = venv(&root.join("venv"));
        let base = Path::new("/");
        let mut saved = Saved::default();
        let venv_root = root.join("venv").to_str().unwrap().to_string();

        let (line, _) = saved.apply(Change::AddInterpreter(venv_root.clone()), base).unwrap();
        assert!(line.unwrap().ends_with(&bin.display().to_string()));
        let (line, _) = saved.apply(Change::AddInterpreter(bin.to_str().unwrap().into()), base).unwrap();
        assert_eq!(line, None, "the same directory is listed once");
        assert_eq!(saved.interpreter_dirs, vec![bin.clone()]);

        assert!(saved.apply(Change::RemoveInterpreter("/nowhere".into()), base).is_err());
        saved.apply(Change::RemoveInterpreter(venv_root), base).unwrap();
        assert!(saved.interpreter_dirs.is_empty());

        // A directory deleted after it was saved can still be removed.
        saved.interpreter_dirs.push(PathBuf::from("/gone/venv/bin"));
        saved.apply(Change::RemoveInterpreter("/gone/venv".into()), base).unwrap();
        assert!(saved.interpreter_dirs.is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_file_round_trips_and_a_missing_file_is_the_default() {
        let root = temp_dir("file");
        let path = root.join("nested").join("runtime.json");
        assert_eq!(Saved::load(&path).unwrap(), Saved::default());
        let saved = Saved {
            model_server_url: Some("http://localhost:1234/v1".into()),
            model: None,
            tool_protocol: Some("xml".into()),
            interpreter_dirs: vec![PathBuf::from("/venv/bin")],
        };
        saved.save(&path).unwrap();
        assert_eq!(Saved::load(&path).unwrap(), saved);
        assert!(!std::fs::read_to_string(&path).unwrap().contains("\"model\""), "unset values are omitted");

        std::fs::write(&path, "{ not json").unwrap();
        assert!(Saved::load(&path).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }
}
