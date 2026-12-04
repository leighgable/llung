// crates/agent/src/watch.rs
//
// Wake-ups: the harness waits so the agent doesn't have to.
//
// A long training run used to be monitored from INSIDE a turn
// (`time.sleep(600)` + `cli.py status`, over and over): the turn stayed
// open for hours, every poll re-sent the whole prompt, and the operator
// could not talk to the agent meanwhile. Instead the agent calls the
// `watch` tool and ends its turn; the agent loop checks the watch
// between turns (a few `stat`s, no tokens) and starts a NEW turn when it
// fires — a file appeared (a run's DONE/FAILED sentinel), a timer ran
// out, or a periodic check-in came due.
//
// Rust still knows nothing about training runs: a watch is paths and
// clocks. Watches are persisted (agent_watches table), so they survive
// a restart; a check-in missed while the app was down fires once.
//
// Also here: [`blocking_wait`], the pre-execution lint that turns long
// sleeps and polling loops inside tool calls into a "use watch" error.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Shortest periodic check-in: each wake is a full model turn.
pub const MIN_EVERY_MINS: u64 = 5;
/// Default lifetime of a watch before it fires as expired.
pub const DEFAULT_EXPIRE_HOURS: u64 = 48;
/// Longest a watch may live.
pub const MAX_EXPIRE_HOURS: u64 = 14 * 24;
/// Most active watches per agent.
pub const MAX_WATCHES: usize = 16;
/// A single sleep this long (seconds) inside a tool call is rejected.
pub const MAX_INLINE_WAIT_SECS: f64 = 60.0;
/// A sleep this long inside a loop is a polling loop: rejected.
pub const MAX_LOOP_WAIT_SECS: f64 = 10.0;

/// One active wake-up condition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Watch {
    /// `w1`, `w2`, ... — what `unwatch` takes.
    pub id: String,
    /// Topic the wake-up turn runs on (where the watch was set).
    pub topic: String,
    /// The agent's own note: what to do when it fires.
    pub note: String,
    /// Absolute paths; the watch fires when ANY exists.
    #[serde(default)]
    pub paths: Vec<PathBuf>,
    /// Periodic check-in interval (seconds).
    #[serde(default)]
    pub every_secs: Option<u64>,
    /// Next periodic check-in (unix seconds).
    #[serde(default)]
    pub next_at: Option<u64>,
    /// One-shot timer (unix seconds).
    #[serde(default)]
    pub at: Option<u64>,
    /// When the watch gives up (unix seconds): fires once as expired.
    pub expires_at: u64,
    pub created_at: u64,
    /// Check-ins delivered so far.
    #[serde(default)]
    pub check_ins: u32,
    /// Plan C7: when set, firing posts a templated run-finished message
    /// to `topic` WITHOUT a model turn (reading only the sentinel files
    /// and their directory name — Rust still knows nothing about
    /// training). Auto-registered for runs launched via
    /// `cli.py launch`; the `watch` tool never sets this.
    #[serde(default)]
    pub notify: Option<NotifySpec>,
    /// Whether firing also enqueues a wake turn. Default true (the
    /// classic watch behavior); notify-watches set it from the agent's
    /// `wake_on_run_end` config.
    #[serde(default = "default_wake_turn")]
    pub wake_turn: bool,
}

fn default_wake_turn() -> bool {
    true
}

/// What a notify-watch reports on: the run directory whose `DONE` /
/// `FAILED` sentinel appeared.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NotifySpec {
    pub run_dir: PathBuf,
}

/// Why a watch fired.
#[derive(Debug, Clone, PartialEq)]
pub enum WakeReason {
    /// A watched path now exists.
    Appeared(PathBuf),
    /// The one-shot timer ran out.
    Timer,
    /// A periodic check-in (the watch stays active).
    CheckIn(u32),
    /// The watch reached its expiry without anything happening.
    Expired,
}

/// A fired watch.
#[derive(Debug, Clone)]
pub struct Wake {
    pub watch: Watch,
    pub reason: WakeReason,
    /// The watch is finished (removed); false for periodic check-ins.
    pub done: bool,
}

impl Watch {
    /// Evaluate at `now` (unix seconds). `exists` checks a path (a
    /// parameter so tests need no files). Advances the periodic
    /// schedule when a check-in fires.
    pub fn poll(&mut self, now: u64, exists: impl Fn(&Path) -> bool) -> Option<Wake> {
        let fire = |w: &Watch, reason, done| {
            Some(Wake {
                watch: w.clone(),
                reason,
                done,
            })
        };
        if let Some(p) = self.paths.iter().find(|p| exists(p)) {
            return fire(self, WakeReason::Appeared(p.clone()), true);
        }
        if self.at.is_some_and(|at| now >= at) {
            return fire(self, WakeReason::Timer, true);
        }
        if now >= self.expires_at {
            return fire(self, WakeReason::Expired, true);
        }
        if let (Some(every), Some(next)) = (self.every_secs, self.next_at) {
            if now >= next {
                self.check_ins += 1;
                // Missed check-ins (app was closed) collapse into one.
                self.next_at = Some(now + every);
                return fire(self, WakeReason::CheckIn(self.check_ins), false);
            }
        }
        None
    }

    /// One line for the prompt and `/status`.
    pub fn describe(&self, now: u64) -> String {
        let mut parts = Vec::new();
        if !self.paths.is_empty() {
            parts.push(format!(
                "until {} exists",
                self.paths
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(" or ")
            ));
        }
        if let Some(at) = self.at {
            parts.push(format!("timer in {}", in_mins(at, now)));
        }
        if let (Some(every), Some(next)) = (self.every_secs, self.next_at) {
            parts.push(format!(
                "check-in every {}m (next in {})",
                every / 60,
                in_mins(next, now)
            ));
        }
        parts.push(format!("expires in {}", in_mins(self.expires_at, now)));
        format!("{} [#{}]: {} — note: {}", self.id, self.topic, parts.join(", "), self.note)
    }
}

fn in_mins(at: u64, now: u64) -> String {
    let mins = at.saturating_sub(now).div_ceil(60);
    if mins >= 120 {
        format!("{}h{:02}m", mins / 60, mins % 60)
    } else {
        format!("{mins}m")
    }
}

/// `watch` tool arguments.
#[derive(Debug, Deserialize)]
struct WatchArgs {
    #[serde(default)]
    paths: Vec<String>,
    #[serde(default)]
    every_mins: Option<f64>,
    #[serde(default)]
    after_mins: Option<f64>,
    #[serde(default)]
    expire_hours: Option<f64>,
    #[serde(default)]
    note: Option<String>,
}

/// Build a watch from `watch` tool arguments. Paths are confined to
/// what the agent may read; a path that doesn't exist yet (a sentinel)
/// needs an existing, readable parent directory.
pub fn parse_watch(
    arguments: &str,
    places: &crate::places::Places,
    id: String,
    topic: String,
    now: u64,
) -> Result<Watch, String> {
    let args: WatchArgs = serde_json::from_str(arguments)
        .map_err(|e| format!("watch: arguments must be JSON (paths, every_mins, after_mins, note): {e}"))?;
    if args.paths.is_empty() && args.every_mins.is_none() && args.after_mins.is_none() {
        return Err(
            "watch: give at least one of paths (wake when a file appears), after_mins \
             (one-shot timer) or every_mins (periodic check-in)"
                .into(),
        );
    }
    let mut paths = Vec::new();
    for p in &args.paths {
        paths.push(resolve_watch_path(p, places)?);
    }
    let every_secs = match args.every_mins {
        Some(m) if !(m.is_finite() && m >= MIN_EVERY_MINS as f64) => {
            return Err(format!(
                "watch: every_mins must be at least {MIN_EVERY_MINS} (each check-in is a full turn)"
            ));
        }
        Some(m) => Some((m * 60.0) as u64),
        None => None,
    };
    let at = match args.after_mins {
        Some(m) if !(m.is_finite() && m > 0.0) => {
            return Err("watch: after_mins must be a positive number".into());
        }
        Some(m) => Some(now + (m * 60.0).max(1.0) as u64),
        None => None,
    };
    let expire_hours = args.expire_hours.unwrap_or(DEFAULT_EXPIRE_HOURS as f64);
    if !(expire_hours.is_finite() && expire_hours > 0.0) {
        return Err("watch: expire_hours must be a positive number".into());
    }
    let expires_at = now + (expire_hours.min(MAX_EXPIRE_HOURS as f64) * 3600.0) as u64;
    let note = args
        .note
        .map(|n| n.trim().to_string())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| "(no note)".into());
    Ok(Watch {
        id,
        topic,
        note,
        paths,
        next_at: every_secs.map(|e| now + e),
        every_secs,
        at,
        expires_at,
        created_at: now,
        check_ins: 0,
        notify: None,
        wake_turn: true,
    })
}

/// An agent-named watch path: absolute (canonical parent) and inside
/// what the agent may read.
fn resolve_watch_path(path: &str, places: &crate::places::Places) -> Result<PathBuf, String> {
    if let Ok(p) = places.readable(path) {
        return Ok(p); // already exists
    }
    let expanded = PathBuf::from(shellexpand::tilde(path).as_ref());
    let full = if expanded.is_absolute() {
        expanded
    } else {
        places.workspace().join(expanded)
    };
    let (Some(parent), Some(name)) = (full.parent(), full.file_name()) else {
        return Err(format!("watch: '{path}' is not a file path"));
    };
    let parent = places
        .readable(&parent.to_string_lossy())
        .map_err(|e| format!("watch: '{path}': its directory must exist and be readable: {e}"))?;
    Ok(parent.join(name))
}

/// The trigger text of a wake-up turn.
pub fn wake_text(wake: &Wake, now: u64) -> String {
    let w = &wake.watch;
    let age = crate::status::human_duration(std::time::Duration::from_secs(
        now.saturating_sub(w.created_at),
    ));
    let what = match &wake.reason {
        WakeReason::Appeared(p) => format!("{} now exists", p.display()),
        WakeReason::Timer => "its timer ran out".into(),
        WakeReason::CheckIn(n) => format!("periodic check-in #{n} (the watch stays active)"),
        WakeReason::Expired => "it EXPIRED without anything happening (it is now removed)".into(),
    };
    format!(
        "WAKE-UP from your watch {} (set {age} ago): {what}. Your note: \"{}\". \
         This is not a message from a person: act on it now — check what \
         happened, tell the chat briefly, and set a new watch if you still \
         need to wait. Do NOT wait inside a tool.",
        w.id, w.note
    )
}

/// The short chat line published when a watch fires.
/// The templated no-token message for a notify-watch (plan C7):
/// "🏁 exp07 finished: DONE (exit 0)". Reads ONLY the run directory name
/// and the sentinel files' first/last line — no training knowledge.
/// Returns None for watches without a notify spec.
pub fn notify_text(w: &Watch) -> Option<String> {
    let spec = w.notify.as_ref()?;
    let run = spec
        .run_dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| spec.run_dir.display().to_string());
    let failed = spec.run_dir.join("FAILED");
    let done = spec.run_dir.join("DONE");
    let status = if failed.exists() {
        let last = std::fs::read_to_string(&failed)
            .ok()
            .and_then(|t| t.lines().map(str::trim_end).filter(|l| !l.is_empty()).next_back().map(String::from))
            .unwrap_or_default();
        if last.is_empty() {
            "FAILED".to_string()
        } else {
            format!("FAILED — {last}")
        }
    } else if done.exists() {
        let first = std::fs::read_to_string(&done)
            .ok()
            .and_then(|t| t.lines().next().map(|l| l.trim().to_string()))
            .filter(|l| !l.is_empty());
        match first {
            Some(code) => format!("DONE ({code})"),
            None => "DONE".to_string(),
        }
    } else {
        // Sentinel vanished between poll and render: report generically.
        "finished (sentinel no longer readable)".to_string()
    };
    Some(format!("🏁 {run} finished: {status}"))
}

pub fn wake_notice(agent_name: &str, wake: &Wake) -> String {
    let what = match &wake.reason {
        WakeReason::Appeared(p) => format!(
            "{} appeared",
            p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default()
        ),
        WakeReason::Timer => "timer".into(),
        WakeReason::CheckIn(n) => format!("check-in #{n}"),
        WakeReason::Expired => "expired".into(),
    };
    let path_hint = match &wake.reason {
        WakeReason::Appeared(p) => format!(" ({})", p.display()),
        _ => String::new(),
    };
    format!(
        "⏰ {agent_name} woke up — watch {}: {what}{path_hint}",
        wake.watch.id
    )
}

/// Unix seconds now.
pub fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

// ── blocking-wait lint ──

/// Tools whose code runs inside a sandboxed process.
fn code_of(tool: &str, arguments: &str) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(arguments).ok()?;
    let field = match tool {
        "bash" | "proc:bash" => "cmd",
        "repl" | "gpu:torch" | "gpu:futhark" | "cad" => "input",
        t if t.starts_with("repl:") || t.starts_with("gpu:") => "input",
        _ => return None,
    };
    v.get(field)?.as_str().map(str::to_string)
}

/// Reject a tool call that would block the turn waiting: one long
/// `sleep` (python `time.sleep(600)`, shell `sleep 10m`) or a polling
/// loop (`while ...: ... sleep(30)`). The model is told to use `watch`
/// instead. `LLUNG_ALLOW_BLOCKING_WAITS=1` turns the lint off.
pub fn blocking_wait(tool: &str, arguments: &str) -> Option<String> {
    if std::env::var("LLUNG_ALLOW_BLOCKING_WAITS").is_ok_and(|v| v == "1") {
        return None;
    }
    let code = code_of(tool, arguments)?;
    let in_loop = code.contains("while ") || code.contains("while(") || has_for_loop(&code);
    let worst = sleep_durations(&code).into_iter().fold(0.0f64, f64::max);
    let blocked = worst >= MAX_INLINE_WAIT_SECS || (in_loop && worst >= MAX_LOOP_WAIT_SECS);
    if !blocked {
        return None;
    }
    let what = if worst >= MAX_INLINE_WAIT_SECS {
        format!("a {}s sleep", worst as u64)
    } else {
        format!("a polling loop (sleep {}s per round)", worst as u64)
    };
    Some(format!(
        "rejected before running: {what} would block your turn — nobody can talk to \
         you while a tool waits, and every poll re-reads your whole context. Waiting is \
         the harness's job: call the watch tool (e.g. paths: the run's DONE and FAILED \
         sentinels, every_mins for progress check-ins, note: what to do next), tell the \
         chat what you are waiting for, and END your turn. You will be woken with a new \
         message when the watch fires. Run the rest of this code without the wait."
    ))
}

fn has_for_loop(code: &str) -> bool {
    code.lines().any(|l| {
        let t = l.trim_start();
        t.starts_with("for ") || t.starts_with("for(") || t.contains("; do") || t == "do"
    })
}

/// Literal durations (seconds) of every `sleep` in `code`: python
/// `sleep(600)`, `time.sleep(60*10)`, `asyncio.sleep(5.5)`, shell
/// `sleep 600`, `sleep 10m`. Non-literal arguments are ignored.
fn sleep_durations(code: &str) -> Vec<f64> {
    let mut out = Vec::new();
    for (i, _) in code.match_indices("sleep") {
        // `sleep` must be its own word (`time.sleep` ok, `nosleep` not).
        let before = code[..i].chars().next_back();
        if before.is_some_and(|c| c.is_alphanumeric() || c == '_') {
            continue;
        }
        let rest = &code[i + "sleep".len()..];
        let arg = if let Some(r) = rest.strip_prefix('(') {
            r.split(')').next().unwrap_or("")
        } else if rest.starts_with([' ', '\t']) {
            rest.trim_start()
                .split(|c: char| c.is_whitespace() || matches!(c, ';' | '&' | '|' | ')' | '"' | '\''))
                .next()
                .unwrap_or("")
        } else {
            continue;
        };
        if let Some(secs) = parse_duration(arg.trim()) {
            out.push(secs);
        }
    }
    out
}

/// `600`, `60*10`, `5.5`, `10m`, `2h`, `30s` -> seconds.
fn parse_duration(arg: &str) -> Option<f64> {
    let (num, unit) = match arg.chars().last()? {
        's' => (&arg[..arg.len() - 1], 1.0),
        'm' => (&arg[..arg.len() - 1], 60.0),
        'h' => (&arg[..arg.len() - 1], 3600.0),
        'd' => (&arg[..arg.len() - 1], 86400.0),
        _ => (arg, 1.0),
    };
    let mut product = 1.0;
    for factor in num.split('*') {
        let factor = factor.trim().replace('_', "");
        product *= factor.parse::<f64>().ok().filter(|f| f.is_finite())?;
    }
    Some(product * unit)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn watch(paths: Vec<&str>, every: Option<u64>, at: Option<u64>) -> Watch {
        Watch {
            id: "w1".into(),
            topic: "t".into(),
            note: "compare".into(),
            paths: paths.into_iter().map(PathBuf::from).collect(),
            every_secs: every,
            next_at: every.map(|e| 1000 + e),
            at,
            expires_at: 100_000,
            created_at: 1000,
            check_ins: 0,
            notify: None,
            wake_turn: true,
        }
    }

    #[test]
    fn path_watch_fires_once_the_file_exists() {
        let mut w = watch(vec!["/r/x/DONE", "/r/x/FAILED"], None, None);
        assert!(w.poll(2000, |_| false).is_none());
        let wake = w.poll(2000, |p| p.ends_with("FAILED")).expect("fires");
        assert_eq!(wake.reason, WakeReason::Appeared("/r/x/FAILED".into()));
        assert!(wake.done);
    }

    #[test]
    fn check_ins_repeat_and_collapse_missed_ones() {
        let mut w = watch(vec!["/r/x/DONE"], Some(600), None);
        assert!(w.poll(1500, |_| false).is_none());
        let wake = w.poll(1600, |_| false).expect("first check-in");
        assert_eq!(wake.reason, WakeReason::CheckIn(1));
        assert!(!wake.done);
        assert_eq!(w.next_at, Some(2200));
        // App closed for hours: ONE check-in, then the schedule resumes.
        let wake = w.poll(50_000, |_| false).expect("late check-in");
        assert_eq!(wake.reason, WakeReason::CheckIn(2));
        assert!(w.poll(50_001, |_| false).is_none());
        // The path still wins over a due check-in.
        let wake = w.poll(60_000, |_| true).unwrap();
        assert!(matches!(wake.reason, WakeReason::Appeared(_)));
    }

    #[test]
    fn timers_and_expiry() {
        let mut w = watch(vec![], None, Some(1300));
        assert!(w.poll(1299, |_| false).is_none());
        assert_eq!(w.poll(1300, |_| false).unwrap().reason, WakeReason::Timer);
        let mut w = watch(vec!["/r/DONE"], None, None);
        let wake = w.poll(100_000, |_| false).unwrap();
        assert_eq!(wake.reason, WakeReason::Expired);
        assert!(wake.done);
    }

    #[test]
    fn parse_confines_paths_and_validates_numbers() {
        let base = std::env::temp_dir().join(format!("llung-watch-{}", std::process::id()));
        let runs = base.join("runs");
        std::fs::create_dir_all(runs.join("exp07")).unwrap();
        let places = crate::places::Places::fixed(base.join("ws"), &runs, vec![]);
        std::fs::create_dir_all(base.join("ws")).unwrap();

        let sentinel = runs.join("exp07/DONE");
        let args = serde_json::json!({
            "paths": [sentinel.display().to_string()],
            "every_mins": 20,
            "note": "plot it"
        })
        .to_string();
        let w = parse_watch(&args, &places, "w1".into(), "t".into(), 1000).unwrap();
        assert_eq!(w.paths, vec![runs.canonicalize().unwrap().join("exp07/DONE")]);
        assert_eq!(w.every_secs, Some(1200));
        assert_eq!(w.next_at, Some(2200));
        assert_eq!(w.expires_at, 1000 + DEFAULT_EXPIRE_HOURS * 3600);
        assert!(w.describe(1000).contains("check-in every 20m"));

        let err = parse_watch(r#"{"paths":["/etc/passwd"]}"#, &places, "w2".into(), "t".into(), 0)
            .unwrap_err();
        assert!(err.contains("outside"), "{err}");
        let err = parse_watch(r#"{"note":"x"}"#, &places, "w2".into(), "t".into(), 0).unwrap_err();
        assert!(err.contains("at least one"), "{err}");
        let err = parse_watch(r#"{"every_mins":1}"#, &places, "w2".into(), "t".into(), 0).unwrap_err();
        assert!(err.contains("at least 5"), "{err}");
        let missing_dir = runs.join("nope/DONE").display().to_string();
        let err = parse_watch(
            &serde_json::json!({"paths": [missing_dir]}).to_string(),
            &places,
            "w2".into(),
            "t".into(),
            0,
        )
        .unwrap_err();
        assert!(err.contains("directory must exist"), "{err}");
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn wake_texts_name_the_reason_and_note() {
        let w = watch(vec!["/r/x/DONE"], None, None);
        let wake = Wake {
            watch: w,
            reason: WakeReason::Appeared("/r/x/DONE".into()),
            done: true,
        };
        let t = wake_text(&wake, 1000 + 3600);
        assert!(t.contains("WAKE-UP from your watch w1 (set 1h00m ago)"), "{t}");
        assert!(t.contains("/r/x/DONE now exists") && t.contains("\"compare\""), "{t}");
        assert_eq!(
            wake_notice("scout", &wake),
            "⏰ scout woke up — watch w1: DONE appeared (/r/x/DONE)"
        );
    }

    #[test]
    fn long_sleeps_and_polling_loops_are_rejected() {
        let torch = |code: &str| serde_json::json!({"input": code}).to_string();
        let bash = |cmd: &str| serde_json::json!({"cmd": cmd}).to_string();
        // The pattern from the field: sleep inside a gpu:torch call.
        assert!(blocking_wait("gpu:torch", &torch("import time\ntime.sleep(600)\nlab('status','x')")).is_some());
        assert!(blocking_wait("gpu:torch", &torch("time.sleep(60*10)")).is_some());
        assert!(blocking_wait("repl", &torch("while not done():\n    time.sleep(15)")).is_some());
        assert!(blocking_wait("bash", &bash("sleep 10m && cat log")).is_some());
        assert!(blocking_wait("bash", &bash("while true; do cat s; sleep 30; done")).is_some());
        // Short pauses, non-literal args, other tools: fine.
        assert!(blocking_wait("gpu:torch", &torch("time.sleep(2)\nprint(1)")).is_none());
        assert!(blocking_wait("gpu:torch", &torch("time.sleep(delay)")).is_none());
        assert!(blocking_wait("bash", &bash("for f in *.csv; do wc -l $f; done")).is_none());
        assert!(blocking_wait("bash", &bash("grep nosleep 600 x")).is_none());
        assert!(blocking_wait("glob", r#"{"pattern":"sleep 600"}"#).is_none());
        let msg = blocking_wait("gpu:torch", &torch("time.sleep(600)")).unwrap();
        assert!(msg.contains("watch tool") && msg.contains("END your turn"), "{msg}");
    }

    #[test]
    fn durations_parse() {
        assert_eq!(parse_duration("600"), Some(600.0));
        assert_eq!(parse_duration("60*10"), Some(600.0));
        assert_eq!(parse_duration("10m"), Some(600.0));
        assert_eq!(parse_duration("1.5h"), Some(5400.0));
        assert_eq!(parse_duration("x"), None);
    }
    #[test]
    fn notify_text_reads_only_the_sentinels() {
        let dir = std::env::temp_dir().join(format!(
            "llung-notify-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut w = watch(vec![], None, None);
        w.notify = Some(NotifySpec { run_dir: dir.join("exp07") });
        // No sentinel yet: generic fallback.
        std::fs::create_dir_all(dir.join("exp07")).unwrap();
        assert_eq!(
            notify_text(&w).unwrap(),
            "🏁 exp07 finished: finished (sentinel no longer readable)"
        );
        // DONE with an exit-code line (monitor.py's format).
        std::fs::write(dir.join("exp07/DONE"), "exit 0\n").unwrap();
        assert_eq!(notify_text(&w).unwrap(), "🏁 exp07 finished: DONE (exit 0)");
        // FAILED wins over DONE and carries its last line.
        std::fs::write(dir.join("exp07/FAILED"), "traceback...\nkilled by cli.py stop\n").unwrap();
        assert_eq!(
            notify_text(&w).unwrap(),
            "🏁 exp07 finished: FAILED — killed by cli.py stop"
        );
        // No notify spec -> None (plain watches keep the wake notice).
        w.notify = None;
        assert!(notify_text(&w).is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn legacy_watch_json_defaults_to_wake_turn_and_no_notify() {
        // A watch persisted before C7 has neither field: it must keep
        // waking the agent (wake_turn default true) and never notify.
        let json = r#"{"id":"w1","topic":"t","note":"n","paths":["/x/DONE"],
            "every_secs":null,"next_at":null,"at":null,
            "expires_at":100,"created_at":0,"check_ins":0}"#;
        let w: Watch = serde_json::from_str(json).unwrap();
        assert!(w.wake_turn);
        assert!(w.notify.is_none());
        // Round trip keeps both.
        let back: Watch = serde_json::from_str(&serde_json::to_string(&w).unwrap()).unwrap();
        assert_eq!(back, w);
    }
}
