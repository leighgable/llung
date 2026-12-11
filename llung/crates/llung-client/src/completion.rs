//! Input-completion catalog (B1 slice 7): the picker DATA — `Item`,
//! `Completion`, the `/agent spawn` option pickers and the fuzzy file
//! finder — is a pure function of `(text, cursor)` and belongs to the
//! client; only `render_picker` (TUI) draws it.

use agent_api::config::BackendKind;

/// Max item rows the picker shows; the list scrolls a window around
/// the selection beyond this.
pub const MAX_VISIBLE: usize = 8;
/// Cap scanned directory entries (score+sort happens on at most this
/// many candidates; big directories stay cheap).
const SCAN_CAP: usize = 100;

/// One selectable entry in the picker.
#[derive(Clone, Debug)]
pub struct Item {
    /// Main text (model id, backend name, file name, …).
    pub label: String,
    /// Right-aligned annotation (endpoint, token budget, byte size, …).
    pub detail: String,
    /// Text substituted for the completed token on accept.
    pub replace: String,
    /// Directories and bare keys (`backend=`) keep the picker open to
    /// complete the next level; finished values close it.
    pub keep_open: bool,
}

/// The picker state for one completable token in the input buffer.
#[derive(Clone, Debug)]
pub struct Completion {
    /// Byte range of the input token that accepting replaces.
    pub replace_start: usize,
    pub replace_end: usize,
    /// Box title: the completion context (e.g. `spawn · model (kimi)`,
    /// or the directory being listed).
    pub title: String,
    pub items: Vec<Item>,
    pub selected: usize,
    /// Whether Enter accepts the selection. `false` for unsolicited
    /// suggestions (the option-key list on an empty token after a
    /// finished value): Enter then submits the line instead of
    /// appending `backend=`. Tab always accepts.
    pub enter_accepts: bool,
}

impl Completion {
    /// Taffy rows the popup node needs: a title border row + items.
    pub fn visible_rows(&self) -> usize {
        1 + self.items.len().min(MAX_VISIBLE)
    }

    /// Wrap-around selection movement (Up/Down while the picker is open).
    pub fn move_selection(&mut self, delta: isize) {
        let len = self.items.len();
        if len == 0 {
            return;
        }
        self.selected = (self.selected as isize + delta).rem_euclid(len as isize) as usize;
    }
}

/// Derive the picker for the buffer, or `None` when nothing is
/// completable. `dismissed_for` is the buffer text as of the last
/// Esc-dismissal: while the text is unchanged the picker stays hidden
/// (so a second Esc reaches the app's quit handler).
pub fn for_input(text: &str, cursor: usize, dismissed_for: &str) -> Option<Completion> {
    if text == dismissed_for || text.trim().is_empty() {
        return None;
    }
    let (start, end) = token_span(text, cursor);
    let token = &text[start..end];
    file_completion(text, token, start, end)
        .or_else(|| spawn_completion(text, token, start, end))
        .or_else(|| compact_completion(text, token, start, end))
}

/// Every slash command with a one-line description, in `/help` order.
pub const COMMANDS: &[(&str, &str)] = &[
    ("/join", "switch to a topic"),
    ("/invite", "invite peers to a topic"),
    ("/agent", "spawn · allow · deny"),
    ("/status", "what each local agent is doing"),
    ("/stop", "abort an agent's running turn"),
    ("/tools", "list tools or describe one"),
    ("/grant", "standing tool grants"),
    ("/compact", "history compressor"),
    ("/key", "API keys per provider"),
    ("/places", "where agents work"),
    ("/workspace", "set the agents' workspace"),
    ("/runs", "set the runs directory"),
    ("/rw", "extra writable directories"),
    ("/data", "read-only data directories"),
    ("/modelserver", "the local model server"),
    ("/interpreters", "interpreter directories"),
    ("/attach", "send an image"),
    ("/plot", "plot a CSV file"),
    ("/branch", "navigate the chat tree"),
    ("/remote", "answer a forwarded prompt"),
    ("/remote-stop", "stop an agent on a host"),
    ("/remote-revoke", "revoke a grant on a host"),
    ("/help", "every command"),
    ("/quit", "exit"),
];

/// Picker over [`COMMANDS`] while the cursor is in the first token and
/// that token starts with `/`. Accepting an item replaces the token
/// with the command name and a trailing space. Enter accepts unless
/// the token already is a command name.
pub fn for_command(text: &str, cursor: usize) -> Option<Completion> {
    let (start, end) = token_span(text, cursor);
    let token = &text[start..end];
    if start != 0 || !token.starts_with('/') {
        return None;
    }
    let mut scored: Vec<(u32, &(&str, &str))> = COMMANDS
        .iter()
        .filter_map(|c| fuzzy(&c.0[1..], &token[1..]).map(|score| (score, c)))
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0));
    let items: Vec<Item> = scored
        .into_iter()
        .map(|(_, (name, detail))| Item {
            label: name.to_string(),
            detail: detail.to_string(),
            replace: format!("{name} "),
            keep_open: false,
        })
        .collect();
    (!items.is_empty()).then_some(Completion {
        replace_start: start,
        replace_end: end,
        title: "commands".into(),
        items,
        selected: 0,
        enter_accepts: !COMMANDS.iter().any(|(name, _)| *name == token),
    })
}

/// One backend an agent can be spawned on.
#[derive(Clone, Debug)]
pub struct BackendOption {
    /// The `backend=` value.
    pub name: String,
    pub detail: String,
    /// `(model id, annotation)` pairs for `model=`.
    pub models: Vec<(String, String)>,
    /// The provider whose API key the backend needs, if any.
    pub key_provider: Option<String>,
}

/// The `/agent spawn` backends with their model ids.
pub fn spawn_backends() -> Vec<BackendOption> {
    BACKENDS
        .iter()
        .filter_map(|(name, detail)| {
            let kind = BackendKind::parse(name)?;
            Some(BackendOption {
                name: name.to_string(),
                detail: detail.to_string(),
                models: models_for(kind)
                    .iter()
                    .map(|(id, note)| (id.to_string(), note.to_string()))
                    .collect(),
                key_provider: kind.key_provider().map(str::to_string),
            })
        })
        .collect()
}

/// The `thinking=` values with their annotations.
pub fn thinking_levels() -> Vec<(String, String)> {
    THINKING.iter().map(|(name, note)| (name.to_string(), note.to_string())).collect()
}

/// Byte span of the whitespace-delimited token under the cursor.
/// `cursor` is always on a char boundary (`crate::input::InputLine`
/// maintains that invariant).
fn token_span(text: &str, cursor: usize) -> (usize, usize) {
    let start = text[..cursor].rfind(' ').map(|i| i + 1).unwrap_or(0);
    let end = text[cursor..]
        .find(' ')
        .map(|i| cursor + i)
        .unwrap_or(text.len());
    (start, end)
}

// ---------------------------------------------------------------------------
// File completion: `@…` mentions and `/attach` / `/plot` paths.
// ---------------------------------------------------------------------------

fn file_completion(text: &str, token: &str, start: usize, end: usize) -> Option<Completion> {
    let mention = token.starts_with('@');
    let command = text.split(' ').next().unwrap_or("");
    let token_idx = text[..start].split(' ').filter(|t| !t.is_empty()).count();
    let command_path = (matches!(command, "/attach" | "/plot" | "/workspace" | "/runs")
        && token_idx == 1)
        || (matches!(command, "/data" | "/rw" | "/interpreters") && token_idx == 2);
    if !mention && !command_path {
        return None;
    }

    let quoted = token.starts_with('"') || (command_path && token.starts_with('"'));
    let raw = token
        .strip_prefix('@')
        .unwrap_or(token)
        .trim_start_matches('"');
    // Require a path anchor (`@`, `@/`, `@~`, `@.`, `@./`, `@../`, `@"…`)
    // so a bare word like `@plotter` (an agent mention) never opens
    // the finder.
    if !(raw.is_empty() || raw.starts_with('/') || raw.starts_with('~') || is_cwd_relative(raw)) {
        return None;
    }

    let (lookup_dir, display_dir, frag) = split_path(raw)?;
    let prefix = if mention {
        "@"
    } else if quoted {
        "\""
    } else {
        ""
    };
    let title = if mention {
        format!("mention · {display_dir}")
    } else {
        format!("{command} · {display_dir}")
    };
    list_dir(&lookup_dir, &display_dir, frag, prefix, title, start, end)
}

/// File picker for a form field that holds nothing but a path (the
/// registration avatar): the entire string is completed at once, so
/// `replace` covers `0..len`. Relative fragments list the launch
/// directory — the same resolution the avatar field applies.
pub fn for_path_field(text: &str) -> Option<Completion> {
    let (lookup_dir, display_dir, frag, title) = if text.is_empty() {
        let cwd = std::env::current_dir().ok()?;
        (
            cwd.to_string_lossy().into_owned() + "/",
            // Replacement stays relative ("name/"), only the title
            // orients the user with the absolute directory.
            String::new(),
            "",
            format!("file · {}/", cwd.display()),
        )
    } else if text.starts_with('/') || text.starts_with('~') || is_cwd_relative(text) {
        let (lookup, display, frag) = split_path(text)?;
        (lookup, display, frag, String::new())
    } else {
        // Relative path: complete against the launch directory so the
        // picked entry lands exactly where the field would look it up.
        let cwd = std::env::current_dir().ok()?;
        let cut = text.rfind('/').map(|i| i + 1).unwrap_or(0);
        let (parent, frag) = text.split_at(cut);
        (
            cwd.join(parent).to_string_lossy().into_owned(),
            parent.to_string(),
            frag,
            String::new(),
        )
    };
    let title = if title.is_empty() {
        format!("file · {display_dir}")
    } else {
        title
    };
    list_dir(&lookup_dir, &display_dir, frag, "", title, 0, text.len())
}

/// List one directory and build the picker for it. Shared by the
/// chat-input token completion and the bare-path form field.
#[allow(clippy::too_many_arguments)]
fn list_dir(
    lookup_dir: &str,
    display_dir: &str,
    frag: &str,
    prefix: &str,
    title: String,
    start: usize,
    end: usize,
) -> Option<Completion> {
    let lookup = std::path::Path::new(lookup_dir);

    // A fragment that already resolves to an existing file is complete —
    // no picker (Enter should submit/send, not re-pick).
    if !frag.is_empty() && lookup.join(frag).is_file() {
        return None;
    }

    let mut scored: Vec<(u32, bool, u64, String)> = Vec::new();
    for entry in std::fs::read_dir(lookup).ok()?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        // Dotfiles only surface when the fragment asks for them.
        if name.starts_with('.') && !frag.starts_with('.') {
            continue;
        }
        let Some(score) = fuzzy(&name, frag) else {
            continue;
        };
        let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
        let size = if is_dir {
            0
        } else {
            entry.metadata().map(|m| m.len()).unwrap_or(0)
        };
        scored.push((score, is_dir, size, name));
        if scored.len() >= SCAN_CAP {
            break;
        }
    }
    if scored.is_empty() {
        return None;
    }
    // Directories first (navigation beats files), then score, then name.
    scored.sort_by(|a, b| b.1.cmp(&a.1).then(b.0.cmp(&a.0)).then(a.3.cmp(&b.3)));

    let items = scored
        .into_iter()
        .map(|(_, is_dir, size, name)| {
            let slash = if is_dir { "/" } else { "" };
            Item {
                label: format!("{name}{slash}"),
                detail: if is_dir {
                    "dir".into()
                } else {
                    human_size(size)
                },
                replace: format!("{prefix}{display_dir}{name}{slash}"),
                keep_open: is_dir,
            }
        })
        .collect();

    Some(Completion {
        replace_start: start,
        replace_end: end,
        title,
        items,
        selected: 0,
        enter_accepts: true,
    })
}

/// Split a partially typed path into `(lookup_dir, display_dir, fragment)`.
/// Both dirs carry a trailing slash; `lookup` is tilde-expanded (for
/// `std::fs`), `display` preserves the user's `~` (so the replacement
/// keeps working with `expand_file_mentions`). `None` when the fragment
/// isn't anchored to a directory we can list.
fn split_path(raw: &str) -> Option<(String, String, &str)> {
    if is_cwd_relative(raw) {
        // `.` / `..` alone list that directory (as `./` / `../`); the
        // replacement keeps the user's relative prefix, the lookup
        // resolves against the launch directory.
        let rel = match raw {
            "." => "./",
            ".." => "../",
            r => r,
        };
        let cut = rel.rfind('/')? + 1;
        let (dir, frag) = rel.split_at(cut);
        let cwd = std::env::current_dir().ok()?;
        let mut lookup = cwd.join(dir).to_string_lossy().into_owned();
        if !lookup.ends_with('/') {
            lookup.push('/');
        }
        return Some((lookup, dir.to_string(), frag));
    }
    if raw.is_empty() || raw == "~" || raw.starts_with("~/") {
        let home = std::env::var("HOME").ok().filter(|h| !h.is_empty())?;
        let after = raw.strip_prefix('~').unwrap_or("");
        let cut = after.rfind('/').map(|i| i + 1).unwrap_or(0);
        let (dir, frag) = after.split_at(cut);
        let dir = if dir.is_empty() { "/" } else { dir };
        return Some((format!("{home}{dir}"), format!("~{dir}"), frag));
    }
    let cut = raw.rfind('/')? + 1;
    let (dir, frag) = raw.split_at(cut);
    Some((dir.to_string(), dir.to_string(), frag))
}

/// `.`, `..`, `./…`, `../…`: a path explicitly relative to the
/// launch directory (pi-style `@./src/main.rs`).
/// (Moved to `llung_client::paths` in B1; re-exported for the picker.)
pub use crate::paths::is_cwd_relative;

/// 950 → "950B", 3456 → "3.5kB", 1_234_567 → "1.2MB".
fn human_size(n: u64) -> String {
    if n < 1_000 {
        format!("{n}B")
    } else if n < 1_000_000 {
        format!("{:.1}kB", n as f64 / 1_000.0)
    } else {
        format!("{:.1}MB", n as f64 / 1_000_000.0)
    }
}

// ---------------------------------------------------------------------------
// /agent spawn completion: backend= / model= / thinking= values.
// ---------------------------------------------------------------------------

const BACKENDS: &[(&str, &str)] = &[
    ("llamacpp", "local llama.cpp :9931 (SenseNova 9B)"),
    ("lemonade", "local Lemonade :13305 (LFM2.5)"),
    ("kimi", "Moonshot cloud · needs API key"),
    ("kimi-coding", "Kimi for Coding · needs API key"),
    ("anthropic", "Anthropic cloud (Claude) · needs API key"),
    ("qwen", "Qwen cloud (MaaS) · needs API key"),
];

/// Static model catalog per backend. Local servers host exactly one
/// model each; cloud catalogs list the ids worth typing.
fn models_for(kind: BackendKind) -> &'static [(&'static str, &'static str)] {
    match kind {
        BackendKind::LlamaCpp => &[("sensenova-9b", "local llama.cpp :9931 (SenseNova U1.5 8B)")],
        BackendKind::Lemonade => &[("LFM2.5-8B-A1B", "local Lemonade :13305")],
        BackendKind::Kimi => &[
            ("kimi-k2-0905-preview", "K2, 256k ctx"),
            ("kimi-k2-turbo-preview", "K2 fast variant"),
            ("kimi-k2-thinking", "reasoning model"),
            ("moonshot-v1-128k", "older generation, 128k"),
        ],
        BackendKind::KimiCoding => &[("kimi-for-coding", "coding subscription")],
        BackendKind::Anthropic => &[
            ("claude-sonnet-4-5", "default · balanced, 64k out"),
            ("claude-opus-4-5", "most capable"),
            ("claude-opus-4-1", "previous Opus"),
            ("claude-opus-5-5", "extra capable Opus"),
            ("claude-haiku-4-5", "fast and cheap"),
        ],
        BackendKind::Qwen => &[
            ("qwen3-max", "default · flagship"),
            ("qwen3-coder-plus", "coding"),
            ("qwen-plus", "balanced"),
            ("qwen-turbo", "fast and cheap"),
        ],
    }
}

const THINKING: &[(&str, &str)] = &[
    ("low", "2k reasoning budget"),
    ("medium", "8k reasoning budget"),
    ("high", "32k reasoning budget"),
];

/// Build the picker for a value or key list. `prefix` is the `key=`
/// part of the token being replaced: value acceptance must reproduce
/// it (`backend=lem` -> `backend=lemonade `), never bare `lemonade ` —
/// the latter is a syntax error downstream.
fn value_picker(
    title: String,
    cands: &[(&str, &str)],
    frag: &str,
    prefix: &str,
    suffix: &str,
    keep_open: bool,
    start: usize,
    end: usize,
) -> Option<Completion> {
    let items: Vec<Item> = cands
        .iter()
        .filter(|(name, _)| fuzzy(name, frag).is_some())
        .map(|(name, detail)| Item {
            label: name.to_string(),
            detail: detail.to_string(),
            replace: format!("{prefix}{name}{suffix}"),
            keep_open,
        })
        .collect();
    (!items.is_empty()).then_some(Completion {
        replace_start: start,
        replace_end: end,
        title,
        items,
        selected: 0,
        // An empty key fragment is a suggestion, not a choice:
        // Enter must send the command, not add another option.
        enter_accepts: !(keep_open && frag.is_empty()),
    })
}

fn spawn_completion(text: &str, token: &str, start: usize, end: usize) -> Option<Completion> {
    let toks: Vec<&str> = text.split(' ').filter(|t| !t.is_empty()).collect();
    if toks.first().copied() != Some("/agent") || toks.get(1).copied() != Some("spawn") {
        return None;
    }
    // Token 2 is the agent's name — never complete that.
    let idx = text[..start].split(' ').filter(|t| !t.is_empty()).count();
    if idx < 3 {
        return None;
    }

    match token.split_once('=') {
        // Value position: `backend=lem` → backend list, and so on.
        Some(("backend", frag)) => value_picker(
            "spawn · backend".into(),
            BACKENDS,
            frag,
            "backend=",
            " ",
            false,
            start,
            end,
        ),
        Some(("model", frag)) => {
            // Models depend on the backend already typed (default:
            // llamacpp) — `/agent spawn scout backend=kimi model=` lists
            // Kimi ids, not SenseNova.
            let kind = toks
                .iter()
                .find_map(|t| t.strip_prefix("backend="))
                .and_then(BackendKind::parse)
                .unwrap_or_default();
            value_picker(
                format!("spawn · model ({kind:?})"),
                models_for(kind),
                frag,
                "model=",
                " ",
                false,
                start,
                end,
            )
        }
        Some(("thinking", frag)) => value_picker(
            "spawn · thinking".into(),
            THINKING,
            frag,
            "thinking=",
            " ",
            false,
            start,
            end,
        ),
        // Key position: a bare fragment (or nothing) after the name
        // suggests the option keys; accepting one opens its value list.
        None => {
            // Keys already present elsewhere on the line are not
            // offered again (a duplicate `backend=` fails the command).
            let keys: Vec<(&str, &str)> = [
                ("backend=", "model server"),
                ("model=", "model id (per backend)"),
                ("thinking=", "reasoning effort"),
            ]
            .into_iter()
            .filter(|(key, _)| {
                !text[..start]
                    .split(' ')
                    .chain(text[end..].split(' '))
                    .any(|t| t.starts_with(key))
            })
            .collect();
            value_picker("spawn · options".into(), &keys, token, "", "", true, start, end)
        }
        Some(_) => None,
    }
}

// ---------------------------------------------------------------------------
// /compact completion: backend= / model= values and the `rules` keyword.
// ---------------------------------------------------------------------------

fn compact_completion(text: &str, token: &str, start: usize, end: usize) -> Option<Completion> {
    let toks: Vec<&str> = text.split(' ').filter(|t| !t.is_empty()).collect();
    if toks.first().copied() != Some("/compact") {
        return None;
    }
    // Token 1 onward is the argument zone ([agent] then options); the
    // `/compact` command word itself is never completed.
    let idx = text[..start].split(' ').filter(|t| !t.is_empty()).count();
    if idx < 1 {
        return None;
    }
    // Tokens outside the one under the cursor. `rules` overrides the
    // key=value terms downstream and nothing follows it — no picker.
    let elsewhere = || text[..start].split(' ').chain(text[end..].split(' '));
    if elsewhere().any(|t| t == "rules") {
        return None;
    }
    let has_keys = || {
        elsewhere().any(|t| t.starts_with("backend=") || t.starts_with("model="))
    };

    match token.split_once('=') {
        Some(("backend", frag)) => value_picker(
            "compact · backend".into(),
            BACKENDS,
            frag,
            "backend=",
            " ",
            false,
            start,
            end,
        ),
        Some(("model", frag)) => {
            let kind = toks
                .iter()
                .find_map(|t| t.strip_prefix("backend="))
                .and_then(BackendKind::parse)
                .unwrap_or_default();
            value_picker(
                format!("compact · model ({kind:?})"),
                models_for(kind),
                frag,
                "model=",
                " ",
                false,
                start,
                end,
            )
        }
        // Key position: a bare fragment (or nothing, or an agent name)
        // suggests the option keys and `rules`. Agent names themselves
        // are dynamic (running agents) — not completable from this pure
        // catalog, but a typed fragment still filters the static list.
        None => {
            let mut cands: Vec<(String, String, bool)> = [
                ("backend=", "compressor backend", true),
                ("model=", "model id (per backend)", true),
            ]
            .into_iter()
            // Keys already present elsewhere on the line are not
            // offered again (a duplicate fails the command).
            .filter(|(key, _, _)| !elsewhere().any(|t| t.starts_with(key)))
            .map(|(key, detail, keep)| (key.to_string(), detail.to_string(), keep))
            .collect();
            // `rules` only alongside a key-free config: mixed with
            // backend=/model= it would silently discard them downstream.
            if !has_keys() {
                cands.push(("rules".into(), "truncation only".into(), false));
            }
            let items: Vec<Item> = cands
                .into_iter()
                .filter(|(name, _, _)| fuzzy(name, token).is_some())
                .map(|(name, detail, keep_open)| Item {
                    label: name.clone(),
                    detail,
                    // Keys open their value list; `rules` is terminal.
                    replace: if keep_open {
                        name
                    } else {
                        format!("{name} ")
                    },
                    keep_open,
                })
                .collect();
            (!items.is_empty()).then_some(Completion {
                replace_start: start,
                replace_end: end,
                title: "compact · options".into(),
                items,
                selected: 0,
                // Empty fragment: suggestion only, Enter submits.
                enter_accepts: !token.is_empty(),
            })
        }
        Some(_) => None,
    }
}

// ---------------------------------------------------------------------------
// Fuzzy filter: substring first (earlier + shorter wins), subsequence
// fallback. No new dependency — the catalogs and directories are small.
// ---------------------------------------------------------------------------

fn fuzzy(candidate: &str, frag: &str) -> Option<u32> {
    if frag.is_empty() {
        return Some(0);
    }
    let f = frag.to_ascii_lowercase();
    let c = candidate.to_ascii_lowercase();
    if let Some(i) = c.find(&f) {
        // Prefix matches score above later substrings; shorter names win.
        return Some(u32::MAX - 1000 - (i as u32) * 10 - candidate.len() as u32);
    }
    // Greedy subsequence match, penalized by skipped characters.
    let mut it = c.chars();
    let mut cost = 0u32;
    for fc in f.chars() {
        loop {
            let cc = it.next()?;
            if cc == fc {
                break;
            }
            cost += 1;
        }
    }
    Some(u32::MAX / 2 - cost)
}

// ---------------------------------------------------------------------------
// Rendering: shared by the chat popup strip (Taffy node above the
// input) and the registration form's avatar field.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paths::absolutize_cwd;

    fn labels(c: &Completion) -> Vec<&str> {
        c.items.iter().map(|i| i.label.as_str()).collect()
    }

    #[test]
    fn spawn_suggests_option_keys_after_the_name() {
        let text = "/agent spawn scout ";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(c.title, "spawn · options");
        assert_eq!(labels(&c), vec!["backend=", "model=", "thinking="]);
        // Accepting a key keeps the picker open for its values.
        assert!(c.items.iter().all(|i| i.keep_open));
    }

    #[test]
    fn used_keys_are_not_offered_and_enter_does_not_append_one() {
        let text = "/agent spawn scout backend=anthropic model=claude-opus-5-5 ";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(labels(&c), vec!["thinking="]);
        // Empty fragment: suggestion only, Enter submits.
        assert!(!c.enter_accepts);
        // Typed fragment: Enter accepts.
        let text = "/agent spawn scout th";
        assert!(for_input(text, text.len(), "").unwrap().enter_accepts);
        // All keys used: no picker at all.
        let text = "/agent spawn scout backend=kimi model=x thinking=high ";
        assert!(for_input(text, text.len(), "").is_none());
    }

    #[test]
    fn spawn_completes_backend_values() {
        let text = "/agent spawn scout backend=lem";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(c.title, "spawn · backend");
        assert_eq!(labels(&c), vec!["lemonade"]);
    }

    #[test]
    fn backend_value_acceptance_replaces_the_whole_token() {
        let text = "/agent spawn scout backend=lem";
        let c = for_input(text, text.len(), "").unwrap();
        let (s, e) = (c.replace_start, c.replace_end);
        assert_eq!(&text[s..e], "backend=lem");
        // The key prefix must survive acceptance: bare `lemonade ` is a
        // syntax error downstream (same for a fully-typed value).
        assert_eq!(c.items[0].replace, "backend=lemonade ");
        assert!(!c.items[0].keep_open);

        // Even with the value fully typed, accepting rewrites the token
        // WITH its prefix (previously it stripped `backend=`).
        let text = "/agent spawn sensei backend=llamacpp";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(c.items[0].replace, "backend=llamacpp ");
    }

    #[test]
    fn model_list_follows_the_typed_backend() {
        let text = "/agent spawn scout backend=kimi model=";
        let c = for_input(text, text.len(), "").unwrap();
        assert!(c.title.contains("Kimi"), "{c:?}");
        assert!(labels(&c).contains(&"kimi-k2-0905-preview"));

        let text = "/agent spawn scout backend=claude model=";
        let c = for_input(text, text.len(), "").unwrap();
        assert!(
            labels(&c).contains(&agent_api::models::ANTHROPIC_DEFAULT_MODEL),
            "{c:?}"
        );
        assert!(labels(&c).contains(&agent_api::models::ANTHROPIC_COMPRESSOR_MODEL));

        // No backend typed yet: the default backend's single model.
        let text = "/agent spawn scout model=";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(labels(&c), vec!["sensenova-9b"]);
        assert_eq!(c.items[0].replace, "model=sensenova-9b ");
    }

    #[test]
    fn thinking_filters_by_fragment() {
        let text = "/agent spawn scout thinking=h";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(labels(&c), vec!["high"]);
        assert!(c.items[0].replace.starts_with("thinking=high "));
    }

    #[test]
    fn the_name_token_is_not_completed() {
        assert!(for_input("/agent spawn he", 15, "").is_none());
    }

    #[test]
    fn outside_agent_spawn_nothing_completes() {
        assert!(for_input("/join topic", 11, "").is_none());
        assert!(for_input("hello world", 11, "").is_none());
    }

    #[test]
    fn dismissed_buffer_stays_hidden_until_it_changes() {
        let text = "/agent spawn scout backend=";
        assert!(for_input(text, text.len(), "").is_some());
        // Same text after an Esc: hidden. One char more: recompute.
        assert!(for_input(text, text.len(), text).is_none());
        let longer = format!("{text}k");
        assert!(for_input(&longer, longer.len(), text).is_some());
    }

    #[test]
    fn mention_opens_finder_and_directories_stay_open() {
        let dir = std::env::temp_dir().join("llung-completion-test");
        std::fs::create_dir_all(dir.join("subdir")).unwrap();
        std::fs::write(dir.join("data.csv"), "a,b\n").unwrap();

        // Trailing slash: the finder lists the directory's entries.
        let text = format!("plot @{}/", dir.display());
        let c = for_input(&text, text.len(), "").unwrap();
        assert!(c.title.starts_with("mention ·"), "{c:?}");
        // Directory sorts first and keeps the picker open to descend.
        assert_eq!(c.items[0].label, "subdir/");
        assert!(c.items[0].keep_open);
        assert!(c.items[0].replace.ends_with("subdir/"));
        // Files carry a size annotation and close the picker.
        let csv = c.items.iter().find(|i| i.label == "data.csv").unwrap();
        assert_eq!(csv.detail, "4B");
        assert!(!csv.keep_open);

        // Completing the exact file name yields no picker.
        let text = format!("plot @{}/data.csv", dir.display());
        assert!(for_input(&text, text.len(), "").is_none());

        // Without the slash the finder lists the PARENT (here /tmp),
        // filtered by the fragment — accepting the dir descends into it.
        let text = format!("plot @{}", dir.display());
        let c = for_input(&text, text.len(), "").unwrap();
        let dir_item = c
            .items
            .iter()
            .find(|i| i.label == "llung-completion-test/")
            .unwrap();
        assert!(dir_item.keep_open);
        assert!(dir_item.replace.ends_with("llung-completion-test/"));

        // Fragment filters the directory listing.
        let text = format!("plot @{}/su", dir.display());
        let c = for_input(&text, text.len(), "").unwrap();
        assert_eq!(labels(&c), vec!["subdir/"]);

        // Agent mentions (no path anchor) never open the finder.
        assert!(for_input("hey @plotter", 12, "").is_none());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn dot_paths_complete_against_the_launch_directory() {
        // cwd during tests = the crate dir (has src/ and Cargo.toml).
        for text in ["see @.", "see @./"] {
            let c = for_input(text, text.len(), "").unwrap();
            assert!(c.title.starts_with("mention · ./"), "{c:?}");
            let src = c.items.iter().find(|i| i.label == "src/").unwrap();
            assert_eq!(src.replace, "@./src/");
            assert!(src.keep_open);
        }
        // Descend + fragment filter keep the relative prefix.
        let text = "see @./src/complet";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(c.items[0].replace, "@./src/completion.rs");
        // A finished relative file closes the picker.
        let text = "see @./src/completion.rs";
        assert!(for_input(text, text.len(), "").is_none());
        // `..` lists the parent directory.
        let text = "see @../";
        let c = for_input(text, text.len(), "").unwrap();
        assert!(c.items.iter().any(|i| i.replace == "@../tui/"), "{c:?}");
        // Command paths too, without the `@`.
        let text = "/attach ./Carg";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(c.items[0].replace, "./Cargo.toml");
        // Relative paths resolve to absolute ones for agents/tools.
        let abs = absolutize_cwd("./src/../Cargo.toml");
        assert!(abs.starts_with('/') && abs.ends_with("/Cargo.toml"), "{abs}");
        // Dotted words that aren't paths stay unanchored.
        assert!(for_input("hey @.x", 7, "").is_none());
    }

    #[test]
    fn attach_command_completes_its_path_argument() {
        let dir = std::env::temp_dir().join("llung-attach-test");
        std::fs::create_dir_all(&dir).unwrap();
        let text = format!("/attach {}", dir.display());
        let c = for_input(&text, text.len(), "").unwrap();
        assert!(c.title.starts_with("/attach ·"), "{c:?}");
        assert!(!c.items[0].replace.starts_with('@'));

        // The caption argument (second token) is not completed.
        let text = format!("/attach {}/x pic", dir.display());
        let c = for_input(&text, text.len(), "");
        assert!(c.is_none(), "{c:?}");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn path_field_lists_cwd_and_descends_into_dirs() {
        // The whole field is the path: an empty field lists the launch
        // directory (cwd during tests = the crate dir), replacement
        // stays relative.
        let c = for_path_field("").expect("empty field should list cwd");
        assert!(c.title.contains("file · /"), "{c:?}");
        assert!(c.items.iter().any(|i| i.label == "src/"));
        assert!(c.items.iter().any(|i| i.label == "Cargo.toml"));
        assert_eq!((c.replace_start, c.replace_end), (0, 0));
        let src = c.items.iter().find(|i| i.label == "src/").unwrap();
        assert!(src.keep_open);
        assert_eq!(src.replace, "src/");

        // A directory fragment lists the parent; picking descends.
        let c = for_path_field("sr").unwrap();
        assert_eq!(c.items[0].label, "src/");
        let c = for_path_field("src/").unwrap();
        assert!(c.title.contains("file · src/"), "{c:?}");
        assert!(
            c.items
                .iter()
                .all(|i| i.keep_open == i.label.ends_with('/'))
        );

        // A fragment that resolves to an existing file is complete.
        assert!(for_path_field("Cargo.toml").is_none());

        // Anchored paths list their directory.
        let dir = std::env::temp_dir().join("llung-pathfield-test");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("note.txt"), "hi").unwrap();
        let text = format!("{}/note", dir.display());
        let c = for_path_field(&text).unwrap();
        assert_eq!(c.items[0].label, "note.txt");
        assert_eq!(c.items[0].replace, format!("{}/note.txt", dir.display()));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn compact_offers_rules_and_option_keys() {
        let text = "/compact ";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(c.title, "compact · options");
        assert_eq!(labels(&c), vec!["backend=", "model=", "rules"]);
        // Empty fragment: suggestion only, Enter submits.
        assert!(!c.enter_accepts);
        // Keys keep the picker open for their values; rules is terminal.
        assert!(c
            .items
            .iter()
            .filter(|i| i.label.ends_with('='))
            .all(|i| i.keep_open));
        let rules = c.items.iter().find(|i| i.label == "rules").unwrap();
        assert!(!rules.keep_open);
        assert_eq!(rules.replace, "rules ");
        // Same list after an agent name.
        let text = "/compact scout ";
        assert_eq!(
            labels(&for_input(text, text.len(), "").unwrap()),
            vec!["backend=", "model=", "rules"]
        );
    }

    #[test]
    fn compact_completes_backend_and_model_values() {
        let text = "/compact backend=lem";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(c.title, "compact · backend");
        assert_eq!(labels(&c), vec!["lemonade"]);
        // The key prefix survives acceptance (bare `lemonade ` is a
        // syntax error downstream).
        assert_eq!(c.items[0].replace, "backend=lemonade ");
        assert!(!c.items[0].keep_open);

        // Model ids follow the backend already typed, agent name or not.
        let text = "/compact scout backend=kimi model=";
        let c = for_input(text, text.len(), "").unwrap();
        assert!(c.title.contains("Kimi"), "{c:?}");
        assert!(labels(&c).contains(&"kimi-k2-0905-preview"));
    }

    #[test]
    fn compact_used_keys_and_rules_close_the_picker() {
        // backend= used: only model= remains; rules is not offered on
        // top of a key=value config (downstream it would silently
        // discard them).
        let text = "/compact backend=anthropic ";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(labels(&c), vec!["model="]);

        // model= without backend= still offers backend= (the command
        // fails without one).
        let text = "/compact model=x ";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(labels(&c), vec!["backend="]);

        // All keys used: no picker at all.
        let text = "/compact backend=kimi model=x ";
        assert!(for_input(text, text.len(), "").is_none());

        // rules is terminal — nothing completes after it.
        let text = "/compact rules ";
        assert!(for_input(text, text.len(), "").is_none());
        let text = "/compact scout rules ";
        assert!(for_input(text, text.len(), "").is_none());
    }

    #[test]
    fn selection_wraps() {
        let mut c = for_input("/agent spawn scout backend=", 27, "").unwrap();
        let first = c.selected;
        c.move_selection(-1);
        assert_eq!(c.selected, c.items.len() - 1);
        c.move_selection(1);
        assert_eq!(c.selected, first);
    }

    #[test]
    fn command_picker_covers_the_first_token_only() {
        let c = for_command("/mod", 4).expect("picker");
        assert_eq!(c.items[0].label, "/modelserver");
        assert_eq!(c.items[0].replace, "/modelserver ");
        assert_eq!((c.replace_start, c.replace_end), (0, 4));
        assert!(c.enter_accepts);
        // A complete command name submits on Enter.
        assert!(!for_command("/status", 7).expect("picker").enter_accepts);
        // Arguments, plain text and unknown fragments open nothing.
        assert!(for_command("/join lab", 9).is_none());
        assert!(for_command("hello", 5).is_none());
        assert!(for_command("/zzzz", 5).is_none());
        // The bare slash lists everything.
        assert_eq!(for_command("/", 1).expect("picker").items.len(), COMMANDS.len());
    }

    #[test]
    fn every_catalog_command_is_in_the_help() {
        let help = crate::commands::help_text().join("\n");
        for (name, _) in COMMANDS.iter().filter(|(name, _)| *name != "/help") {
            assert!(help.contains(name), "{name} missing from /help");
        }
    }

    #[test]
    fn spawn_catalog_lists_backends_with_models() {
        let backends = spawn_backends();
        assert_eq!(backends.len(), BACKENDS.len());
        assert!(backends.iter().all(|b| !b.models.is_empty()));
        let kimi = backends.iter().find(|b| b.name == "kimi").expect("kimi");
        assert_eq!(kimi.key_provider.as_deref(), Some("kimi"));
        let local = backends.iter().find(|b| b.name == "llamacpp").expect("llamacpp");
        assert_eq!(local.key_provider, None);
        assert_eq!(thinking_levels().len(), 3);
    }

    #[test]
    fn fuzzy_prefers_prefix_and_rejects_garbage() {
        assert!(fuzzy("lemonade", "lem") > fuzzy("lemonade", "ade"));
        assert!(fuzzy("kimi-k2-thinking", "kthink").is_some());
        assert!(fuzzy("abc", "zzz").is_none());
        assert!(fuzzy("anything", "").is_some());
    }
}
