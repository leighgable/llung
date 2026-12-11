// crates/agent/src/sandbox/repl.rs
//
// Stateful REPL tool (SANDBOXES.md): long-running interpreters spawned
// INSIDE the sandbox, with stdin/stdout piped across
// turns. One session per (agent, session-name) keeps its variables and
// definitions between tool calls. Interpreters: python, chibi-scheme,
// futhark, and torch (the fat ROCm torch closure, GPU sandbox, only via
// the gpu:torch effect).
//
// Turn delimiters: interactive interpreters don't exit after a command,
// so the harness must know when output finished. After every input we
// append a unique per-session sentinel print (a model printing the
// token inside evaluated code can only fake ITS OWN turn's end, never
// another session's — the token is random per session) and read stdout
// until the token appears. Futhark's repl has no print primitive, so it
// uses the idle-read fallback: output is returned once stdout has been
// quiet for a grace period.
//
// Isolation: each session's interpreter is its own sandbox child and
// leads its own process group (`bwrap --new-session` on Linux, the
// Seatbelt backend's spawn on macOS), so a runaway is killed via its
// process group without touching the other interpreters.

use rand::rand_core::Rng;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::{Mutex, Notify};

use crate::sandbox::Sandbox;
use crate::sandbox::closure;

const DEFAULT_TIMEOUT_SECS: u64 = 30;
const MAX_TIMEOUT_SECS: u64 = 120;
/// gpu:torch evaluations may run longer: the first Triton kernel use
/// JIT-compiles and autotunes for minutes (e.g. `cli.py check` on a
/// model using the prefix kernels). Training itself is detached.
const MAX_TORCH_TIMEOUT_SECS: u64 = 900;
/// cad: OpenCascade booleans, fillets and fine tessellation of big parts
/// are slow; the first call also pays the OCP import (~2 s) and
/// matplotlib's font cache.
const MAX_CAD_TIMEOUT_SECS: u64 = 600;
const DEFAULT_CAD_TIMEOUT_SECS: u64 = 120;
/// Abandoned-evaluation watchdog: `/stop` or the turn timeout DROPS
/// the evaluate future, which takes its per-evaluation timeout down
/// with it — without the watchdog the orphaned interpreter would spin
/// at 100% CPU until something called the same session again (maybe
/// never). Each evaluation spawns a task that sleeps until the same
/// deadline and, if the evaluation still runs (its `eval_done` flag is
/// unset), SIGKILLs the process group — idempotent with the in-await
/// timeout kill — and drops the session from the table. The flag is
/// set under the manager lock when the evaluation returns, so the
/// watchdog can never mistake a finished one for an orphan.
/// Run before the first input of every cad session (`python -i -c`):
/// a headless matplotlib with a persistent cache in the runs dir, then
/// build123d and the llung_cad helpers in the namespace.
const CAD_PRELUDE: &str = "import os; \
os.environ.setdefault('MPLBACKEND', 'Agg'); \
os.environ.setdefault('MPLCONFIGDIR', os.path.join(os.environ.get('LLUNG_RUNS_DIR', '/tmp'), '.cache', 'matplotlib')); \
from build123d import *; from llung_cad import *; \
from llung_cad import _name_hint as __llung_hint";
/// Futhark idle-read: stdout silence that ends a turn.
const IDLE_QUIET: Duration = Duration::from_millis(500);
/// Futhark idle-read: if nothing arrived at all, call the turn done.
const FIRST_OUTPUT_GRACE: Duration = Duration::from_millis(700);
/// Poll interval while waiting for output.
const WAIT_TICK: Duration = Duration::from_millis(25);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    C,
    OpenCl,
    Cuda,
}

impl Backend {
    fn parse(s: &str) -> Result<Backend, String> {
        match s {
            "c" => Ok(Backend::C),
            "opencl" => Ok(Backend::OpenCl),
            "cuda" => Ok(Backend::Cuda),
            other => Err(format!(
                "repl: unknown backend '{other}' (c | opencl | cuda)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interp {
    Python,
    Chibi,
    Futhark,
    Torus,
    /// The torch trainer interpreter: python with the fat ROCm torch
    /// closure bound. Always spawned in the GPU-enabled sandbox and
    /// reachable only through the `gpu:torch` effect.
    Torch,
    /// The CAD interpreter (`cad-python`: build123d, manifold3d,
    /// trimesh, llung_cad). CPU sandbox; reachable only through the
    /// `cad` tool.
    Cad,
}

/// Pre-resolve every interpreter's toolchain closure (the same
/// `which` + `store_closure` lookups `ReplSession::spawn` does) so the
/// first session start skips them. Starts no process: this is lookup
/// only, so it needs no grant — not even for the `gpu:torch` closure.
/// Missing interpreters and non-Nix hosts are skipped silently.
pub(crate) fn warm_closures() {
    for interp in [
        Interp::Python,
        Interp::Chibi,
        Interp::Futhark,
        Interp::Torus,
        Interp::Torch,
        Interp::Cad,
    ] {
        for dep in interp.deps() {
            if let Some(path) = closure::which(dep) {
                let _ = closure::store_closure(&path);
            }
        }
    }
}

/// The sh snippet that preloads the torus Scheme world ahead of the
/// agent's piped stdin and keeps chibi-scheme interactive (see the Torus
/// config). `$1` is the generated prelude.
const TORUS_WRAPPER: &str = "{ printf \"%s\\n\" \"$1\"; cat; } | chibi-scheme";

impl Interp {
    pub fn parse(s: &str) -> Result<Interp, String> {
        match s {
            "python" | "python3" => Ok(Interp::Python),
            "chibi" | "chibi-scheme" => Ok(Interp::Chibi),
            "futhark" => Ok(Interp::Futhark),
            "torch" | "pytorch" | "python-torch" => Ok(Interp::Torch),
            "grid" | "torus" => Ok(Interp::Torus),
            "cad" | "build123d" => Ok(Interp::Cad),
            other => Err(format!(
                "repl: unknown interpreter '{other}' (python | chibi-scheme | futhark | torus | torch | cad)"
            )),
        }
    }

    fn default_session(&self) -> &'static str {
        match self {
            Interp::Python => "python",
            Interp::Chibi => "chibi",
            Interp::Futhark => "futhark",
            Interp::Torus => "torus",
            Interp::Torch => "torch",
            Interp::Cad => "cad",
        }
    }

    /// Host binaries whose store closure the sandbox needs. Futhark's
    /// c backend shells out to `cc` at run time; Triton compiles its
    /// runtime shims with `gcc` AT KERNEL-LAUNCH TIME (not a build dep
    /// of the python env, so it must be bound explicitly); torch
    /// resolves to the dedicated `torch-python` wrapper (flake:
    /// torch-interp) so the lean `python3` keeps meaning the plain
    /// python closure.
    fn deps(&self) -> &'static [&'static str] {
        match self {
            Interp::Python => &["python3"],
            Interp::Chibi => &["chibi-scheme"],
            Interp::Futhark => &["futhark", "cc"],
            Interp::Torus => &["chibi-scheme"],
            Interp::Torch => &["torch-python", "gcc"],
            Interp::Cad => &["cad-python"],
        }
    }

    fn config(&self, backend: Backend) -> Result<SessionConfig, String> {
        let empty: Vec<(std::path::PathBuf, std::path::PathBuf)> = Vec::new();
        let base = |sentinel: SentinelStyle,
                    prompt: PromptStyle,
                    program: &str,
                    args: Vec<String>,
                    gpu: bool| {
            SessionConfig {
                program: program.into(),
                args,
                sentinel,
                prompt,
                deps: self.deps(),
                gpu,
                extra_ro_binds: empty.clone(),
                rw_subdirs: Vec::new(),
                require_runs: false,
                max_timeout_secs: MAX_TIMEOUT_SECS,
            }
        };
        match self {
            Interp::Python => Ok(base(
                SentinelStyle::Print,
                PromptStyle::None,
                "python3",
                vec!["-i".into(), "-q".into(), "-B".into()],
                false,
            )),
            Interp::Chibi => Ok(base(
                SentinelStyle::Display,
                PromptStyle::Chibi,
                "chibi-scheme",
                vec![],
                false,
            )),
            Interp::Futhark => {
                // NOTE: futhark repl has no --backend flag (verified
                // against futhark 0.25): the repl is what it is, and
                // opencl/cuda apply to *compiled* programs (futhark
                // run/test/bench) in a later phase. The backend choice
                // still controls the sandbox: non-c runs in the
                // GPU-enabled sandbox behind the gpu:futhark grant.
                Ok(base(
                    SentinelStyle::None,
                    PromptStyle::Futhark,
                    "futhark",
                    vec!["repl".into()],
                    backend != Backend::C,
                ))
            }
            Interp::Torch => {
                // Same sentinel protocol as python — it IS python,
                // just the fat torch closure with the GPU sandbox
                // always on. Reached via the gpu:torch effect; the
                // plain repl tool refuses this interpreter. The
                // trainer writes runs into the runs directory (mounted
                // rw in every session); torch REQUIRES it.
                let _ = backend;
                let mut cfg = base(
                    SentinelStyle::Print,
                    PromptStyle::None,
                    "torch-python",
                    vec!["-i".into(), "-q".into(), "-B".into()],
                    true,
                );
                cfg.require_runs = true;
                cfg.max_timeout_secs = MAX_TORCH_TIMEOUT_SECS;
                Ok(cfg)
            }
            Interp::Torus => {
                // The torus gridworld IS a chibi-scheme session: the Rust
                // host generates a world (sandbox::torus) and a Scheme
                // runtime, and chibi evaluates the agent's s-expressions
                // (navigation + programming challenges) in the sandbox.
                // chibi has no load-then-REPL flag, so `sh` concatenates
                // the prelude ahead of the piped stdin:
                //   { printf '%s\n' "$1"; cat; } | chibi-scheme
                // The prelude rides in as $1 (one argv element — no shell
                // re-parsing of the Scheme text). sh/cat/printf are in the
                // baseline runtime closure; only chibi-scheme is bound here.
                let _ = backend;
                let seed = std::env::var("LLUNG_TORUS_SEED")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or_else(|| {
                        std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_nanos() as u64)
                            .unwrap_or(0)
                    });
                // Size/density overrides (tests pin an empty world; the
                // defaults give a playable 8x8 with ~18% obstacles).
                let size = std::env::var("LLUNG_TORUS_SIZE")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|n| (2..=64).contains(n))
                    .unwrap_or(8);
                let density = std::env::var("LLUNG_TORUS_DENSITY")
                    .ok()
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|d| (0.0..=0.9).contains(d))
                    .unwrap_or(0.18);
                let prelude = crate::sandbox::torus::torus_prelude(size, size, seed, density);
                Ok(base(
                    SentinelStyle::Display,
                    PromptStyle::Chibi,
                    "sh",
                    vec![
                        "-c".into(),
                        TORUS_WRAPPER.into(),
                        "sh".into(),
                        prelude,
                    ],
                    false,
                ))
            },
            Interp::Cad => {
                // Python again (same sentinel protocol), the cad closure,
                // no GPU. Models go to <runs>/cad: required, like torch.
                let _ = backend;
                let mut cfg = base(
                    SentinelStyle::Print,
                    PromptStyle::None,
                    "cad-python",
                    vec![
                        "-i".into(),
                        "-q".into(),
                        "-B".into(),
                        "-c".into(),
                        CAD_PRELUDE.into(),
                    ],
                    false,
                );
                cfg.require_runs = true;
                cfg.max_timeout_secs = MAX_CAD_TIMEOUT_SECS;
                Ok(cfg)
            }
        }
    }
}

/// Runs one python input as a whole module. Piped line by line into
/// `python -i`, code breaks the interactive grammar: a dedented line
/// right after an indented block (no blank line in between) is a
/// SyntaxError — the field log has `print("Run finished!")` failing
/// exactly so after an `if` block. Like a notebook cell, the last
/// expression's value is echoed (`sys.displayhook`, as the REPL would).
/// The traceback starts at the user's code, not at this runner.
const PY_RUNNER: &str = "def __llung_run(__src):
    import ast as __ast, sys as __sys, traceback as __tb
    __g = __sys.modules['__main__'].__dict__
    try:
        __tree = __ast.parse(__src, '<input>', 'exec')
        __last = None
        if __tree.body and isinstance(__tree.body[-1], __ast.Expr):
            __last = __ast.Expression(__tree.body.pop().value)
        exec(compile(__tree, '<input>', 'exec'), __g)
        if __last is not None:
            __sys.displayhook(eval(compile(__last, '<input>', 'eval'), __g))
    except SystemExit:
        raise
    except BaseException as __e:
        __tb.print_exception(type(__e), __e, __e.__traceback__.tb_next)
        __hint = __g.get('__llung_hint')
        if isinstance(__e, NameError) and callable(__hint):
            try:
                print(__hint(__e))
            except Exception:
                pass
";

/// `s` as a python string literal (JSON escapes are valid python).
fn py_str(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "''".into())
}

/// How the sentinel expression is injected after each input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SentinelStyle {
    /// `print("<token>")` (python)
    Print,
    /// `(display "<token>")` (chibi-scheme)
    Display,
    /// No print primitive — idle-read fallback (futhark).
    None,
}

/// Prompt noise to strip from stdout. Several REPLs write prompts even
/// when stdin/stdout are pipes (they never got the readline memo):
/// chibi prefixes lines with "> ", futhark with "[N]> ".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptStyle {
    None,
    Chibi,
    Futhark,
}

impl PromptStyle {
    /// Strip prompt prefixes line-wise. Only LEADING prompts are
    /// removed, so user output like "10 > 5" mid-line survives.
    fn clean(&self, s: &str) -> String {
        match self {
            PromptStyle::None => s.trim_end().to_string(),
            PromptStyle::Chibi => s
                .lines()
                .map(|l| {
                    let mut l = l;
                    while let Some(rest) = l.strip_prefix("> ") {
                        l = rest;
                    }
                    if l == ">" { "" } else { l }
                })
                .collect::<Vec<_>>()
                .join("\n")
                .trim_end()
                .to_string(),
            PromptStyle::Futhark => s
                .lines()
                .map(|l| {
                    let mut l = l;
                    // Repeatedly strip a leading "[N]> " prompt.
                    loop {
                        if let Some(rest) = l.strip_prefix('[') {
                            if let Some(close) = rest.find(']') {
                                let digits = &rest[..close];
                                if !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit())
                                {
                                    let after = &rest[close + 1..];
                                    if let Some(after) = after.strip_prefix("> ") {
                                        l = after;
                                        continue;
                                    }
                                    if after == ">" {
                                        l = "";
                                    }
                                }
                            }
                        }
                        break;
                    }
                    l
                })
                .collect::<Vec<_>>()
                .join("\n")
                .trim_end()
                .to_string(),
        }
    }
}

/// Everything needed to spawn one REPL session. Tests build custom
/// configs (e.g. a fake sh interpreter) through this type.
pub struct SessionConfig {
    pub program: String,
    pub args: Vec<String>,
    pub sentinel: SentinelStyle,
    pub prompt: PromptStyle,
    pub deps: &'static [&'static str],
    pub gpu: bool,
    /// Extra read-only binds, e.g. a test script living outside the
    /// workspace. Real interpreter configs leave this empty.
    pub extra_ro_binds: Vec<(std::path::PathBuf, std::path::PathBuf)>,
    /// Workspace subdirectories mounted READ-WRITE over the ro
    /// workspace mount. Created if missing at spawn time. (The built-in
    /// interpreters use the runs directory instead; see `places`.)
    pub rw_subdirs: Vec<std::path::PathBuf>,
    /// Refuse to start without a mounted runs directory (torch: the
    /// trainer's checkpoints must not silently go nowhere). Other
    /// sessions just start without it.
    pub require_runs: bool,
    /// Upper clamp for a call's `timeout_secs`.
    pub max_timeout_secs: u64,
}

impl SessionConfig {
    /// Interp-built configs only; tests use struct literal.
    fn for_interp(interp: Interp, backend: Backend) -> Result<Self, String> {
        interp.config(backend)
    }
}

#[derive(Debug, Deserialize)]
pub struct ReplArgs {
    /// python | chibi-scheme | futhark | torch (torch only via gpu:torch)
    pub interp: String,
    /// Code to evaluate this turn.
    pub input: String,
    /// Session name separating independent states (default: the interpreter name).
    #[serde(default)]
    pub session: Option<String>,
    /// Per-evaluation wall-clock seconds (default 30; max 120, torch 900).
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    /// Futhark only: c (default) | opencl | cuda. Non-c backends need the
    /// gpu:futhark grant (Phase 5); via the plain repl they are rejected.
    #[serde(default)]
    pub backend: Option<String>,
}

fn parse_args(arguments_json: &str) -> Result<(Interp, Backend, ReplArgs), String> {
    let args: ReplArgs = serde_json::from_str(arguments_json)
        .map_err(|e| format!("repl: arguments must be JSON with 'interp' and 'input': {e}"))?;
    let interp = Interp::parse(&args.interp)?;
    let backend = match args.backend.as_deref() {
        None => Backend::C,
        Some(b) => Backend::parse(b)?,
    };
    Ok((interp, backend, args))
}

/// Args for a `gpu:<interp>` effect. The effect name already says
/// which interpreter runs, so the gpu schemas only require `input`:
/// fill in `interp` when the model (correctly) leaves it out.
fn parse_gpu_args(
    arguments_json: &str,
    interp: &str,
) -> Result<(Interp, Backend, ReplArgs), String> {
    let mut value: serde_json::Value = serde_json::from_str(arguments_json)
        .map_err(|e| format!("gpu:{interp}: arguments must be a JSON object with 'input': {e}"))?;
    let Some(obj) = value.as_object_mut() else {
        return Err(format!(
            "gpu:{interp}: arguments must be a JSON object with 'input'"
        ));
    };
    obj.entry("interp").or_insert_with(|| interp.into());
    parse_args(&value.to_string()).map_err(|e| e.replacen("repl:", &format!("gpu:{interp}:"), 1))
}

/// Shared output buffers + wakeup for one session's reader tasks.
/// stdout and stderr stay SEPARATE: interactive interpreters emit
/// prompts (python's `>>>`) on stderr, which would corrupt the
/// sentinel protocol if merged. Tracebacks arrive in `err` and are
/// appended to the turn's output.
struct SessionIo {
    buf: std::sync::Mutex<String>,
    err: std::sync::Mutex<String>,
    notify: Notify,
}

impl SessionIo {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            buf: std::sync::Mutex::new(String::new()),
            err: std::sync::Mutex::new(String::new()),
            notify: Notify::new(),
        })
    }

    /// Drain the turn output: stdout content up to `content_end`, the
    /// buffer drained through `drain_end` (past the sentinel), plus any
    /// stderr the interpreter produced (REPLs are line-oriented, not
    /// turn-oriented, so all pending stderr is this turn's).
    fn take_through(&self, content_end: usize, drain_end: usize) -> String {
        let mut out = String::new();
        {
            let mut buf = self.buf.lock().unwrap();
            let content_end = content_end.min(buf.len());
            out.push_str(buf[..content_end].trim_end());
            let drain_end = drain_end.min(buf.len());
            buf.drain(..drain_end);
        }
        let err = std::mem::take(&mut *self.err.lock().unwrap());
        // Interactive prompts (python's `>>>`/`...`) are written to
        // stderr WITHOUT newlines, so they glue together into
        // ">>> ...>>> " strings. They are protocol noise, not output:
        // strip every occurrence before deciding stderr has content.
        let err = err
            .replace(">>> ", "")
            .replace("... ", "")
            .replace(">>>", "")
            .replace("...", "");
        let err = err.trim();
        if !err.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str("[stderr]\n");
            out.push_str(err);
        }
        out
    }

    fn take_all_output(&self) -> String {
        let len = self.buf.lock().unwrap().len();
        self.take_through(len, len)
    }
}

/// One long-running sandboxed interpreter.
pub struct ReplSession {
    child: tokio::process::Child,
    stdin: tokio::process::ChildStdin,
    io: Arc<SessionIo>,
    token: String,
    style: SentinelStyle,
    prompt: PromptStyle,
    /// Set when the interpreter can no longer be talked to (write
    /// failure or a timed-out runaway); the manager then drops it.
    dead: bool,
    /// An evaluation is in flight. Still set when the next call comes
    /// in means that evaluation's future was DROPPED (the turn was
    /// stopped or timed out): the interpreter may still be running it
    /// and its sentinel would answer the next input — restart instead.
    /// The watchdog kills such an orphan at the deadline and removes
    /// it from the table, so this restart path is a fallback.
    in_flight: bool,
    /// Cleared while an evaluation runs, set when it returns — under
    /// the manager lock, so the watchdog (which reads it at the
    /// deadline) can tell "still running" from "finished" without
    /// touching the session. Shared with the watchdog by `Arc`.
    eval_done: Arc<std::sync::atomic::AtomicBool>,
    /// The python input runner ([`PY_RUNNER`]) is defined in this session.
    runner_defined: bool,
    /// `Places::generation` the mounts were built from. A session from
    /// an older generation is restarted (mounts can't change live).
    generation: u64,
    /// Last time an evaluation ran in this session. The idle reaper
    /// kills sessions quiet for longer than the TTL — unless the
    /// interpreter has live children of its own (a detached trainer
    /// like driver.py keeps its session alive, runs last days).
    last_active: Instant,
}

/// Per-agent environment for sandboxed sessions (plan C7): the
/// orchestrator records the agent's current topic/name here at the start
/// of every turn, and spawned sessions export them (LLUNG_TOPIC,
/// LLUNG_AGENT, …) so in-sandbox tools — `cli.py` — know which topic a
/// run's notify-watch should report to. Keyed by the agent being id
/// (the same key `repl::run` receives); turns run one at a time per
/// agent, so a mutex-guarded map is race-free.
type SessionEnvMap = std::collections::HashMap<String, Vec<(String, String)>>;

fn session_env_map() -> &'static std::sync::Mutex<SessionEnvMap> {
    static MAP: std::sync::OnceLock<std::sync::Mutex<SessionEnvMap>> = std::sync::OnceLock::new();
    MAP.get_or_init(|| std::sync::Mutex::new(SessionEnvMap::new()))
}

/// Record the env a agent's next spawned sessions should export.
pub fn set_session_env(agent_id: &str, vars: Vec<(String, String)>) {
    if let Ok(mut m) = session_env_map().lock() {
        m.insert(agent_id.to_string(), vars);
    }
}

fn session_env(agent_id: &str) -> Vec<(String, String)> {
    session_env_map()
        .lock()
        .ok()
        .and_then(|m| m.get(agent_id).cloned())
        .unwrap_or_default()
}

impl ReplSession {
    /// Spawn the interpreter inside a fresh sandbox with the
    /// toolchain closure bound and stdout merged with stderr.
    async fn spawn(
        agent: &str,
        config: &SessionConfig,
        places: &crate::places::Places,
    ) -> Result<ReplSession, String> {
        if std::env::var("LLUNG_SANDBOX").as_deref() == Ok("off") {
            return Err("repl: LLUNG_SANDBOX=off is not supported for repl sessions (they need persistent pipes)".into());
        }
        // No `exec 2>&1` merge: stderr must stay separate so REPL
        // prompts (which live on stderr) can't corrupt the sentinel
        // protocol on stdout.
        let mut sb = Sandbox::baseline(
            "sh",
            vec![
                "-c".into(),
                format!("exec {} {}", config.program, shell_join(&config.args)),
            ],
        );
        for dep in config.deps {
            sb.bind_binary(dep)?;
        }
        for (src, dest) in &config.extra_ro_binds {
            sb.bind_ro(src, dest);
        }
        let workspace = places.workspace().to_path_buf();
        sb.workspace(&workspace, false);
        // Bind-mount rw_subdirs AFTER the ro workspace mount: bwrap
        // applies mounts in order, so the later rw bind of the subdir
        // shadows the ro parent (same shadowing rule as tmpfs /tmp).
        for sub in &config.rw_subdirs {
            let path = workspace.join(sub);
            if let Err(e) = std::fs::create_dir_all(&path) {
                return Err(format!(
                    "repl: cannot create rw mount '{}' in the workspace: {e}",
                    path.display()
                ));
            }
            sb.bind_rw(&path, &path);
        }
        // Data directories: data that is too big for the workspace —
        // e.g. TBs of precomputed teacher traces on an external drive.
        // Same absolute path inside the sandbox, read at native
        // bind-mount speed, never writable. Missing ones are skipped.
        for dir in places.data_dirs() {
            sb.bind_ro(&dir, &dir);
        }
        // Extra rw directories (/rw add): read/write/exec at their own
        // paths, listed in $LLUNG_RW_DIRS.
        let rw = places.rw_dirs();
        for dir in &rw {
            sb.bind_rw(dir, dir);
        }
        if !rw.is_empty() {
            sb.setenv("LLUNG_RW_DIRS", crate::places::join_paths(&rw));
        }
        // Runs: the writable scratch area (checkpoints, metrics,
        // plots), also exported as $LLUNG_RUNS_DIR. bwrap orders mounts
        // by depth, so a runs dir inside the workspace or a data dir
        // stays writable.
        match places.runs_ready() {
            Ok(runs) => {
                sb.bind_rw(&runs, &runs);
                sb.setenv("LLUNG_RUNS_DIR", runs.to_string_lossy().into_owned());
            }
            Err(e) if config.require_runs => return Err(format!("repl: {e}")),
            Err(e) => tracing::warn!("repl session starts without a runs directory: {e}"),
        }
        // Plan C7: per-agent session env (LLUNG_TOPIC, LLUNG_AGENT, …).
        for (k, v) in session_env(agent) {
            sb.setenv(k, v);
        }
        if config.gpu {
            sb.enable_gpu();
            // GPU drivers live outside the store closure; propagate the
            // host's library path and ROCm overrides (set by the
            // devShell shellHook — e.g. HSA_OVERRIDE_GFX_VERSION for
            // the gfx1150 iGPU).
            if let Ok(ld) = std::env::var("LD_LIBRARY_PATH") {
                sb.setenv("LD_LIBRARY_PATH", ld);
            }
            if let Ok(hsa) = std::env::var("HSA_OVERRIDE_GFX_VERSION") {
                sb.setenv("HSA_OVERRIDE_GFX_VERSION", hsa);
            }
            // Triton (torch kernels, e.g. the `prefix` attention kernels)
            // JIT-compiles and AUTOTUNES on first use: minutes per
            // process. HOME is a fresh tmpfs here, so its default cache
            // (~/.triton) would be lost every session: keep the cache in
            // the runs dir instead, and persist autotune results too.
            // Deliberately NOT the host's ~/.triton: a cache the sandbox
            // can write and the host then loads kernels from would be an
            // escape hatch.
            if let Ok(runs) = places.runs_ready() {
                let cache = runs.join(".cache").join("triton");
                sb.setenv("TRITON_CACHE_DIR", cache.to_string_lossy().into_owned());
            }
            sb.setenv("TRITON_CACHE_AUTOTUNING", "1");
            sb.setenv("TRITON_DEFAULT_FP_FUSION", "1");
        }
        let mut child = sb.spawn_piped().await?;
        let stdin = child.stdin.take().expect("stdin is piped");
        let mut stdout = child.stdout.take().expect("stdout is piped");
        let mut stderr = child.stderr.take().expect("stderr is piped");

        let io = SessionIo::new();
        let reader = io.clone();
        tokio::spawn(async move {
            let mut chunk = [0u8; 8192];
            loop {
                match stdout.read(&mut chunk).await {
                    Ok(0) => break,
                    Ok(n) => {
                        reader
                            .buf
                            .lock()
                            .unwrap()
                            .push_str(&String::from_utf8_lossy(&chunk[..n]));
                        reader.notify.notify_waiters();
                    }
                    Err(_) => break,
                }
            }
        });
        let err_reader = io.clone();
        tokio::spawn(async move {
            let mut chunk = [0u8; 8192];
            loop {
                match stderr.read(&mut chunk).await {
                    Ok(0) => break,
                    Ok(n) => {
                        err_reader
                            .err
                            .lock()
                            .unwrap()
                            .push_str(&String::from_utf8_lossy(&chunk[..n]));
                        err_reader.notify.notify_waiters();
                    }
                    Err(_) => break,
                }
            }
        });

        let token = format!("__LLUNG_END_{:016x}__", {
            let mut rng = rand::rand_core::UnwrapErr(rand::rngs::SysRng);
            rng.next_u64()
        });
        Ok(ReplSession {
            child,
            stdin,
            io,
            token,
            style: config.sentinel,
            prompt: config.prompt,
            dead: false,
            in_flight: false,
            eval_done: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            runner_defined: false,
            generation: places.generation,
            last_active: Instant::now(),
        })
    }

    /// Strip this interpreter's prompt noise from a turn's output.
    fn clean(&self, s: &str) -> String {
        self.prompt.clean(s)
    }

    /// Evaluate one input in this session and return its output.
    async fn evaluate(&mut self, input: &str, timeout: Duration) -> Result<String, String> {
        let mut payload = String::new();
        if !input.trim().is_empty() {
            if self.style == SentinelStyle::Print {
                // Python: the whole input as ONE module (see PY_RUNNER),
                // never line by line into the interactive prompt.
                if !self.runner_defined {
                    payload.push_str(&format!("exec({})\n", py_str(PY_RUNNER)));
                    self.runner_defined = true;
                }
                payload.push_str(&format!("__llung_run({})\n", py_str(input)));
            } else {
                payload.push_str(input);
                payload.push('\n');
            }
        }
        match self.style {
            SentinelStyle::Print => payload.push_str(&format!("print({:?})\n", self.token)),
            SentinelStyle::Display => payload.push_str(&format!("(display {:?})\n", self.token)),
            SentinelStyle::None => {}
        }
        if let Err(e) = self.stdin.write_all(payload.as_bytes()).await {
            self.dead = true;
            return Err(format!(
                "repl: writing to interpreter: {e} (session is dead)"
            ));
        }
        let _ = self.stdin.flush().await;
        self.in_flight = true;
        let result = match self.style {
            SentinelStyle::None => self.await_idle(timeout).await,
            _ => self.await_sentinel(timeout).await,
        };
        self.in_flight = false;
        result
    }

    /// Sentinel read: drain everything up to and including the token.
    async fn await_sentinel(&mut self, timeout: Duration) -> Result<String, String> {
        let deadline = Instant::now() + timeout;
        loop {
            {
                let mut buf = self.io.buf.lock().unwrap();
                if let Some(pos) = buf.find(&self.token) {
                    let end = pos + self.token.len();
                    // '\n'/'\r' are ASCII: char count == byte count.
                    let trailing: usize = buf[end..]
                        .chars()
                        .take_while(|c| *c == '\n' || *c == '\r')
                        .count();
                    let upto = (end + trailing).min(buf.len());
                    let pos = pos.min(upto);
                    drop(buf);
                    let raw = self.io.take_through(pos, upto);
                    return Ok(self.clean(&raw));
                }
            }
            if Instant::now() >= deadline {
                let out = self.io.take_all_output();
                self.kill().await;
                self.dead = true;
                return Err(format!(
                    "repl: evaluation timed out after {}s — the session was killed; start a new session if it wedged [captured: {:?}]",
                    timeout.as_secs(),
                    out.chars().take(200).collect::<String>()
                ));
            }
            // `notified()` may miss a wakeup that raced our buffer check;
            // the tick branch bounds the loss to WAIT_TICK.
            tokio::select! {
                _ = self.io.notify.notified() => {}
                _ = tokio::time::sleep(WAIT_TICK) => {}
            }
        }
    }

    /// Idle read (futhark): no print primitive, so a turn ends when
    /// stdout has been quiet for IDLE_QUIET, or when nothing at all
    /// arrived within FIRST_OUTPUT_GRACE (definitions can be silent).
    async fn await_idle(&mut self, timeout: Duration) -> Result<String, String> {
        let deadline = Instant::now() + timeout;
        let start = Instant::now();
        let mut last_len = 0usize;
        let mut last_activity = Instant::now();
        loop {
            let len = self.io.buf.lock().unwrap().len();
            if len > last_len {
                last_len = len;
                last_activity = Instant::now();
            } else {
                let quiet_for = last_activity.elapsed();
                let done = if len == 0 {
                    start.elapsed() >= FIRST_OUTPUT_GRACE
                } else {
                    quiet_for >= IDLE_QUIET
                };
                if done {
                    let raw = self.io.take_all_output();
                    return Ok(self.clean(&raw));
                }
            }
            if Instant::now() >= deadline {
                self.kill().await;
                self.dead = true;
                return Err(format!(
                    "repl: evaluation timed out after {}s — the session was killed",
                    timeout.as_secs()
                ));
            }
            tokio::time::sleep(WAIT_TICK).await;
        }
    }

    /// Kill the sandbox behind this session and reap the supervisor.
    async fn kill(&mut self) {
        if let Some(pid) = self.child.id() {
            kill_sandbox_tree(pid);
        }
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
    }

    /// The interpreter has live processes of its own besides itself:
    /// the other live members of its process group. A child that
    /// started its own session is not counted.
    #[cfg(target_os = "macos")]
    fn has_live_children(&self) -> bool {
        let Some(pid) = self.child.id() else {
            return false;
        };
        crate::sandbox::groups::live_pids(pid as i32).len() > 1
    }

    /// The interpreter spawned live (non-zombie) processes of its own
    /// — e.g. a detached training driver (`Popen(driver.py)`). Such a
    /// session is working even while idle at the repl prompt, so the
    /// idle reaper leaves it alone. A quiet session's tree is exactly
    /// supervisor -> bwrap monitor -> interpreter (2 descendants); a
    /// third live descendant is interpreter-spawned work.
    #[cfg(target_os = "linux")]
    fn has_live_children(&self) -> bool {
        let Some(pid) = self.child.id() else {
            return false;
        };
        descendants_of(pid as i32, 4)
            .into_iter()
            .filter(|&p| process_state_of(p).is_some_and(|s| s != 'Z'))
            .count()
            > 2
    }
}

/// The process group `pid` belongs to, via /proc (None if it exited).
#[cfg(target_os = "linux")]
fn process_group_of(pid: i32) -> Option<i32> {
    // /proc/<pid>/stat: "pid (comm) state ppid pgrp ..." — comm may
    // contain spaces/parens, so parse only after the LAST ')'.
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let rest = stat.rsplit(')').next()?;
    let mut fields = rest.split_whitespace();
    let _state = fields.next()?;
    let _ppid = fields.next()?;
    fields.next()?.parse().ok()
}

/// Direct children of `pid`, via /proc (empty if it exited or the
/// kernel hides children of other namespaces' processes).
#[cfg(target_os = "linux")]
fn children_of(pid: i32) -> Vec<i32> {
    std::fs::read_to_string(format!("/proc/{pid}/children"))
        .map(|s| {
            s.split_whitespace()
                .flat_map(|p| p.parse())
                .collect()
        })
        .unwrap_or_default()
}

/// Kill the sandbox a session child spawned. bubblewrap RE-FORKS: the
/// pid tokio gave us is a short-lived supervisor, while the sandboxed
/// processes (bubblewrap's in-namespace monitor, the interpreter, and
/// anything the interpreter spawned) live in a DIFFERENT process group
/// led by a descendant — `kill(-pid)` signals a group that does not
/// exist (verified against /proc). So: walk the descendant tree and
/// group-kill every descendant that leads its own group (bubblewrap's
/// monitor is a `--new-session` leader), then SIGKILL the supervisor
/// itself, whose death triggers bubblewrap's `--die-with-parent` for
/// whatever escaped the group signals.
#[cfg(target_os = "linux")]
fn kill_sandbox_tree(child_pid: u32) {
    let descendants = descendants_of(child_pid as i32, 4);
    for &pid in &descendants {
        // SAFETY: kill(2); pids come from a live tree we own.
        unsafe {
            if process_group_of(pid) == Some(pid) {
                libc::kill(-pid, libc::SIGKILL);
            } else {
                libc::kill(pid, libc::SIGKILL);
            }
        }
    }
    // SAFETY: kill(2); the pid is our own (re)spawned child.
    unsafe {
        libc::kill(child_pid as i32, libc::SIGKILL);
    }
}

/// Kill the sandbox a session child leads: the child is the leader of
/// the sandbox's process group. Blocking for tens of milliseconds. A
/// descendant that started its own session survives.
#[cfg(target_os = "macos")]
fn kill_sandbox_tree(child_pid: u32) {
    crate::sandbox::groups::kill_group(child_pid as i32);
}

/// Descendants of `pid` (any depth up to `depth`), via /proc.
#[cfg(target_os = "linux")]
fn descendants_of(pid: i32, depth: usize) -> Vec<i32> {
    fn collect(pid: i32, out: &mut Vec<i32>, depth: usize) {
        if depth == 0 {
            return;
        }
        for child in children_of(pid) {
            out.push(child);
            collect(child, out, depth - 1);
        }
    }
    let mut out = Vec::new();
    collect(pid, &mut out, depth);
    out
}

/// Process state letter from /proc (None if it exited).
#[cfg(target_os = "linux")]
fn process_state_of(pid: i32) -> Option<char> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    stat.rsplit(')').next()?.split_whitespace().next()?.chars().next()
}

/// Join args for the `sh -c "exec 2>&1; exec prog args…"` wrapper.
fn shell_join(args: &[String]) -> String {
    args.iter()
        .map(|a| {
            if a.chars()
                .all(|c| c.is_ascii_alphanumeric() || "-_=./+".contains(c))
            {
                a.clone()
            } else {
                format!("'{}'", a.replace('\'', "'\\''"))
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Per-agent REPL session table. Global (like the wasm worker is per
/// context): sessions are keyed by "agent:session" so agents never
/// share interpreter state.
#[derive(Default)]
pub struct ReplManager {
    sessions: HashMap<String, ReplSession>,
}

static MANAGER: OnceLock<Mutex<ReplManager>> = OnceLock::new();

pub fn manager() -> &'static Mutex<ReplManager> {
    MANAGER.get_or_init(|| Mutex::new(ReplManager::default()))
}

/// Idle-session reaper: how often the table is scanned.
const REAPER_TICK: Duration = Duration::from_secs(60);
/// Default idle TTL: 6 hours. Override with
/// LLUNG_REPL_IDLE_TTL_SECS; 0 disables the reaper.
const DEFAULT_IDLE_TTL_SECS: u64 = 6 * 3600;

fn idle_ttl() -> Duration {
    std::env::var("LLUNG_REPL_IDLE_TTL_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(Duration::from_secs)
        .unwrap_or(Duration::from_secs(DEFAULT_IDLE_TTL_SECS))
}

/// Spawn the idle-session reaper once (first evaluation). Sessions
/// that accumulated over a long research run — each named session the
/// agent opened and then abandoned is a 2 GB interpreter idling
/// forever — are killed once quiet for the TTL, EXCEPT sessions whose
/// interpreter still has live children (detached trainers run for
/// days; their session must persist).
fn ensure_idle_reaper() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(REAPER_TICK).await;
                let ttl = idle_ttl();
                if ttl.is_zero() {
                    continue;
                }
                // try_lock: the lock is held for whole evaluations, so a
                // busy table just waits for the next tick — and a
                // session mid-evaluation can never look idle anyway
                // (its evaluate holds the lock).
                let Ok(mut mgr) = manager().try_lock() else {
                    continue;
                };
                let now = Instant::now();
                let stale: Vec<String> = mgr
                    .sessions
                    .iter()
                    .filter(|(_, s)| {
                        !s.in_flight
                            && now.duration_since(s.last_active) >= ttl
                            && !s.has_live_children()
                    })
                    .map(|(k, _)| k.clone())
                    .collect();
                for key in stale {
                    if let Some(mut session) = mgr.sessions.remove(&key) {
                        tracing::info!(session = %key, "repl: reaping idle session");
                        session.kill().await;
                    }
                }
            }
        });
    });
}



impl ReplManager {
    /// Evaluate `args.input` in the session named by `args.session`
    /// (created on first use). Dead sessions are recreated on the next
    /// call — the model gets a clean interpreter instead of a wedged one.
    pub async fn evaluate(
        &mut self,
        agent: &str,
        config: &SessionConfig,
        args: &ReplArgs,
    ) -> Result<String, String> {
        let places = crate::places::current();
        self.evaluate_in(agent, config, args, &places).await
    }

    /// [`Self::evaluate`] with explicit places. A live session spawned
    /// under a different places generation is restarted first (its
    /// mounts are stale), and the output says so — the model must know
    /// its variables are gone.
    pub async fn evaluate_in(
        &mut self,
        agent: &str,
        config: &SessionConfig,
        args: &ReplArgs,
        places: &crate::places::Places,
    ) -> Result<String, String> {
        ensure_idle_reaper();
        let name = args
            .session
            .clone()
            .unwrap_or_else(|| config_default_session(config));
        let key = format!("{agent}:{name}");
        if self.sessions.get(&key).is_some_and(|s| s.dead) {
            self.sessions.remove(&key);
        }
        let mut interrupted = false;
        if self.sessions.get(&key).is_some_and(|s| s.in_flight) {
            // The previous evaluation was abandoned mid-run (/stop, turn
            // timeout): its output would desync the sentinel protocol.
            if let Some(mut stale) = self.sessions.remove(&key) {
                stale.kill().await;
            }
            interrupted = true;
        }
        let mut restarted = false;
        if self
            .sessions
            .get(&key)
            .is_some_and(|s| s.generation != places.generation)
        {
            if let Some(mut stale) = self.sessions.remove(&key) {
                stale.kill().await;
            }
            restarted = true;
        }
        if !self.sessions.contains_key(&key) {
            let session = ReplSession::spawn(agent, config, places).await?;
            self.sessions.insert(key.clone(), session);
        }
        let timeout = Duration::from_secs(
            args.timeout_secs
                .unwrap_or(DEFAULT_TIMEOUT_SECS)
                .clamp(1, config.max_timeout_secs),
        );
        let session = self.sessions.get_mut(&key).expect("just inserted");
        // Abandoned-evaluation watchdog: if this turn is stopped (/stop,
        // turn timeout) while the evaluation runs, the await below is
        // dropped and its own deadline dies with it — the orphaned
        // interpreter would spin forever. This task outlives the drop:
        // at the same deadline it kills the process group unless the
        // evaluation already finished (idempotent with the in-await
        // timeout kill), then drops the orphan from the table.
        session
            .eval_done
            .store(false, std::sync::atomic::Ordering::SeqCst);
        let flag = session.eval_done.clone();
        let supervisor_pid = session.child.id();
        let watchdog_key = key.clone();
        tokio::spawn(async move {
            tokio::time::sleep(timeout).await;
            if flag.load(std::sync::atomic::Ordering::SeqCst) {
                return;
            }
            tracing::warn!(session = %watchdog_key, "repl: killing abandoned evaluation");
            if let Some(pid) = supervisor_pid {
                kill_sandbox_tree(pid);
            }
            // Drop the orphan from the table so the session key frees
            // up, reaping the supervisor. The flag/`in_flight` identity
            // check guards against touching a session rebuilt since
            // (same key, new interpreter). Retry the lock: a long
            // evaluation elsewhere must not leave the killed orphan in
            // the table.
            for _ in 0..40 {
                if let Ok(mut mgr) = manager().try_lock() {
                    match mgr.sessions.remove(&watchdog_key) {
                        Some(mut stale)
                            if Arc::ptr_eq(&stale.eval_done, &flag) && stale.in_flight =>
                        {
                            stale.kill().await;
                        }
                        // Finished or rebuilt since: put it back.
                        Some(stale) => {
                            mgr.sessions.insert(watchdog_key.clone(), stale);
                        }
                        None => {}
                    }
                    break;
                }
                tokio::time::sleep(Duration::from_millis(250)).await;
            }
        });
        let result = session.evaluate(&args.input, timeout).await;
        session.last_active = Instant::now();
        session
            .eval_done
            .store(true, std::sync::atomic::Ordering::SeqCst);
        if session.dead {
            self.sessions.remove(&key);
        }
        if restarted {
            return result
                .map(|out| format!("{RESTART_NOTE}\n{out}"))
                .map_err(|e| format!("{RESTART_NOTE}\n{e}"));
        }
        if interrupted {
            return result
                .map(|out| format!("{INTERRUPTED_NOTE}\n{out}"))
                .map_err(|e| format!("{INTERRUPTED_NOTE}\n{e}"));
        }
        result
    }

    /// Kill one session (exists so `/repl kill <name>`-style commands
    /// can land in a later phase; also used by tests).
    pub async fn kill_session(&mut self, key: &str) -> bool {
        if let Some(mut session) = self.sessions.remove(key) {
            session.kill().await;
            true
        } else {
            false
        }
    }

    pub fn session_keys(&self) -> Vec<String> {
        self.sessions.keys().cloned().collect()
    }
}

/// Prefixed to the first output of a session restarted because its
/// previous evaluation was abandoned (turn stopped or timed out).
pub const INTERRUPTED_NOTE: &str = "[session restarted: your previous evaluation in it was \
     interrupted (turn stopped or timed out) — its variables are gone]";

/// Prefixed to the first output of a session restarted because the
/// places changed.
pub const RESTART_NOTE: &str = "[session restarted: the operator changed the workspace/runs/data \
                                directories — earlier variables and imports are gone]";

fn config_default_session(config: &SessionConfig) -> String {
    // Matches Interp::default_session for the built-in configs; custom
    // (test) configs fall back to the program name.
    match config.program.as_str() {
        "python3" => "python".into(),
        "chibi-scheme" => "chibi".into(),
        "futhark" => "futhark".into(),
        "torch-python" => "torch".into(),
        "sh" if config.args.iter().any(|a| a == TORUS_WRAPPER) => "torus".into(),
        "cad-python" => "cad".into(),
        other => other.into(),
    }
}

/// Tier::Repl executor: the `repl` tool (python, chibi-scheme, futhark
/// c backend). Non-c futhark backends and the torch interpreter are
/// refused here — they require the `gpu:futhark` / `gpu:torch` effects.
pub async fn run(
    agent: &str,
    arguments_json: &str,
    places: &crate::places::Places,
) -> Result<String, String> {
    let (interp, backend, args) = parse_args(arguments_json)?;
    if interp == Interp::Cad {
        return Err(
            "repl: interp 'cad' is its own tool — call the cad tool with just 'input'".into(),
        );
    }
    if interp == Interp::Torch {
        return Err(
            "repl: interp 'torch' runs in the GPU sandbox and requires the gpu:torch effect — \
             call TOOL {\"name\":\"gpu:torch\",\"arguments\":{...}} instead"
                .into(),
        );
    }
    if backend != Backend::C {
        return Err(format!(
            "repl: futhark backend '{}' requires the gpu:futhark grant — Phase 5 wires the prompt",
            match backend {
                Backend::OpenCl => "opencl",
                Backend::Cuda => "cuda",
                Backend::C => unreachable!(),
            }
        ));
    }
    let config = SessionConfig::for_interp(interp, backend)?;
    manager()
        .lock()
        .await
        .evaluate_in(agent, &config, &args, places)
        .await
}

/// The `cad` tool (Tier::Repl, effect `cad`): a build123d session in the
/// CPU sandbox. Only `input` is required; the interpreter is implied and
/// the default timeout is longer than the plain repl's.
pub async fn run_cad(
    agent: &str,
    arguments_json: &str,
    places: &crate::places::Places,
) -> Result<String, String> {
    let (interp, _backend, mut args) = parse_cad_args(arguments_json)?;
    if interp != Interp::Cad {
        return Err("cad: the cad tool only runs the cad interpreter (omit 'interp')".into());
    }
    args.timeout_secs.get_or_insert(DEFAULT_CAD_TIMEOUT_SECS);
    let config = SessionConfig::for_interp(Interp::Cad, Backend::C)?;
    manager()
        .lock()
        .await
        .evaluate_in(agent, &config, &args, places)
        .await
}

/// `cad` args: `input` (+ optional session / timeout_secs); `interp`
/// is filled in.
fn parse_cad_args(arguments_json: &str) -> Result<(Interp, Backend, ReplArgs), String> {
    parse_gpu_args(arguments_json, "cad").map_err(|e| e.replacen("gpu:cad:", "cad:", 1))
}

/// Tier::Gpu executor (`gpu:futhark`, `gpu:torch`): futhark repl with
/// the opencl backend, or the torch trainer interpreter — both inside
/// the GPU-enabled sandbox. The human grant prompt sits in the
/// orchestrator (Phase 5), on top of the kernel check.
pub async fn run_gpu(
    agent: &str,
    effect_name: &str,
    arguments_json: &str,
    places: &crate::places::Places,
) -> Result<String, String> {
    match effect_name {
        "futhark" => {
            let (interp, _backend, mut args) = parse_gpu_args(arguments_json, "futhark")?;
            if interp != Interp::Futhark {
                return Err("gpu:futhark expects args for interp='futhark'".into());
            }
            args.backend = Some("opencl".into());
            let config = SessionConfig::for_interp(Interp::Futhark, Backend::OpenCl)?;
            manager()
                .lock()
                .await
                .evaluate_in(agent, &config, &args, places)
                .await
        }
        "torch" => {
            let (interp, _backend, args) = parse_gpu_args(arguments_json, "torch")?;
            if interp != Interp::Torch {
                return Err("gpu:torch expects args for interp='torch'".into());
            }
            let config = SessionConfig::for_interp(Interp::Torch, Backend::C)?;
            manager()
                .lock()
                .await
                .evaluate_in(agent, &config, &args, places)
                .await
        }
        other => Err(format!(
            "gpu:{other} has no executor (gpu:futhark opencl, gpu:torch)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn skip_without_bwrap() -> bool {
        crate::sandbox::backend_missing()
    }

    /// A scripted fake interpreter (sh): counts turns in `n` (state
    /// persists across turns), echoes the random sentinel back on any
    /// line containing __LLUNG_END_, and hangs on lines containing HANG.
    fn fake_interp_script(dir: &Path) -> std::path::PathBuf {
        let path = dir.join("fake-repl.sh");
        std::fs::write(
            &path,
            r#"#!/bin/sh
n=0
while IFS= read -r line; do
  case "$line" in
    *HANG*) sleep 999 ;;
    *__LLUNG_END_*) n=$((n + 1)); echo "result $n"; echo "$line" | grep -o '__LLUNG_END_[0-9a-f]*__' ;;
  esac
done
"#,
        )
        .unwrap();
        path
    }

    fn fake_config(script: &Path) -> SessionConfig {
        // Bound at /opt, NOT /tmp: baseline mounts a fresh tmpfs over
        // /tmp, which would shadow any bind underneath it.
        #[cfg(target_os = "linux")]
        let in_sandbox = std::path::PathBuf::from("/opt/fake-repl.sh");
        // Seatbelt cannot remap: the script is visible at its own path.
        #[cfg(target_os = "macos")]
        let in_sandbox = script.to_path_buf();
        SessionConfig {
            program: "sh".into(),
            args: vec![in_sandbox.to_string_lossy().into_owned()],
            sentinel: SentinelStyle::Print,
            prompt: PromptStyle::None,
            deps: &[],
            gpu: false,
            extra_ro_binds: vec![(script.to_path_buf(), in_sandbox)],
            rw_subdirs: Vec::new(),
            require_runs: false,
            max_timeout_secs: MAX_TIMEOUT_SECS,
        }
    }

    fn fake_args(input: &str, session: &str, timeout_secs: u64) -> ReplArgs {
        ReplArgs {
            interp: "fake".into(),
            input: input.into(),
            session: Some(session.into()),
            timeout_secs: Some(timeout_secs),
            backend: None,
        }
    }

    #[tokio::test]
    async fn sentinel_delimits_turns_and_state_persists() {
        if skip_without_bwrap() {
            return;
        }
        let dir = std::env::temp_dir().join(format!(
            "llung-repl-fake-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let script = fake_interp_script(&dir);
        let config = fake_config(&script);

        let mut mgr = ReplManager::default();
        let out1 = mgr
            .evaluate("tester", &config, &fake_args("anything", "s1", 10))
            .await
            .expect("turn 1");
        assert_eq!(out1, "result 1", "got: {out1:?}");
        let out2 = mgr
            .evaluate("tester", &config, &fake_args("more", "s1", 10))
            .await
            .expect("turn 2");
        assert_eq!(
            out2, "result 2",
            "state must persist across turns: {out2:?}"
        );

        // A named second session is independent state.
        let out3 = mgr
            .evaluate("tester", &config, &fake_args("x", "s2", 10))
            .await
            .expect("session 2");
        assert_eq!(out3, "result 1", "got: {out3:?}");

        // Killing a session resets it on next use.
        let key = format!("tester:{}", "s1");
        assert!(mgr.kill_session(&key).await, "session existed");
        let out4 = mgr
            .evaluate("tester", &config, &fake_args("again", "s1", 10))
            .await
            .expect("recreated");
        assert_eq!(out4, "result 1", "fresh interpreter after kill: {out4:?}");

        mgr.kill_session(&format!("tester:s2")).await;
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn runaway_turn_is_killed_without_touching_other_sessions() {
        if skip_without_bwrap() {
            return;
        }
        let dir = std::env::temp_dir().join(format!(
            "llung-repl-hang-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let script = fake_interp_script(&dir);
        let config = fake_config(&script);

        let mut mgr = ReplManager::default();
        mgr.evaluate("tester", &config, &fake_args("warm up", "ok", 10))
            .await
            .unwrap();

        // HANG wedges this session; the 2s evaluation timeout kills it.
        let err = mgr
            .evaluate("tester", &config, &fake_args("HANG", "bad", 2))
            .await
            .unwrap_err();
        assert!(err.contains("timed out"), "got: {err}");

        // The wedged session was removed; the healthy one still answers.
        let out = mgr
            .evaluate("tester", &config, &fake_args("still", "ok", 10))
            .await
            .expect("other session alive");
        assert_eq!(out, "result 2", "got: {out:?}");

        mgr.kill_session(&format!("tester:ok")).await;
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn python_state_persists_when_available() {
        if skip_without_bwrap() || closure::which("python3").is_none() {
            eprintln!("python3 not on PATH; skipping");
            return;
        }
        let (interp, backend, mut args) = parse_args(
            &serde_json::json!({"interp": "python", "input": "x = 41", "timeout_secs": 15})
                .to_string(),
        )
        .unwrap();
        let config = SessionConfig::for_interp(interp, backend).unwrap();
        manager()
            .lock()
            .await
            .evaluate("test-python", &config, &args)
            .await
            .expect("set x");
        args.input = "x + 1".into();
        let out = manager()
            .lock()
            .await
            .evaluate("test-python", &config, &args)
            .await
            .expect("read x");
        assert_eq!(out.trim(), "42", "state must persist: {out:?}");
        manager()
            .lock()
            .await
            .kill_session("test-python:python")
            .await;
    }

    /// What `/stop` and the turn timeout do to a running evaluation —
    /// drop its future — must not orphan the interpreter: the watchdog
    /// kills it at the deadline even when the session is never called
    /// again. (Field bug: an abandoned session spun at 100% CPU until
    /// the app was killed by hand.) Asserts on the process group, not
    /// the session table: the group check needs no manager lock, which
    /// a long evaluation elsewhere can hold for minutes.
    #[tokio::test]
    async fn abandoned_evaluation_is_reaped_when_available() {
        if skip_without_bwrap() || closure::which("python3").is_none() {
            eprintln!("python3 not on PATH; skipping");
            return;
        }
        // Sandbox processes busy-looping on the CPU: our `while True`
        // interpreter burns user time, idle ones (other tests'
        // sessions) do not. Identifying the spinner by cmdline + CPU
        // time needs no manager lock and is immune to zombie state
        // (a killed spinner is reaped by init, not by us).
        #[cfg(target_os = "macos")]
        fn spinners() -> Vec<i32> {
            let ps = std::process::Command::new("/bin/ps")
                .args(["-axo", "pid=,time=,command="])
                .output()
                .expect("ps");
            let mut out = Vec::new();
            for line in String::from_utf8_lossy(&ps.stdout).lines() {
                let mut fields = line.split_whitespace();
                let (Some(pid), Some(time)) = (fields.next(), fields.next()) else {
                    continue;
                };
                let command: Vec<&str> = fields.collect();
                if !command.join(" ").contains("ython") || !command.windows(3).any(|w| w == ["-i", "-q", "-B"]) {
                    continue;
                }
                // CPU time is [hours:]minutes:seconds.hundredths.
                let seconds: f64 = time
                    .split(':')
                    .fold(0.0, |total, part| total * 60.0 + part.parse::<f64>().unwrap_or(0.0));
                if seconds >= 1.0 {
                    out.extend(pid.parse::<i32>().ok());
                }
            }
            out
        }
        #[cfg(target_os = "linux")]
        fn spinners() -> Vec<i32> {
            let mut out = Vec::new();
            for entry in std::fs::read_dir("/proc").unwrap().flatten() {
                let Ok(pid) = entry.file_name().to_string_lossy().parse::<i32>() else {
                    continue;
                };
                let Ok(cmdline) = std::fs::read(entry.path().join("cmdline")) else {
                    continue;
                };
                let cmd = String::from_utf8_lossy(&cmdline);
                if !cmd.contains("python3\0-i\0-q\0-B") {
                    continue;
                }
                // utime ticks: field 14 of stat, i.e. index 11 after
                // "pid (comm)".
                let stat =
                    std::fs::read_to_string(entry.path().join("stat")).unwrap_or_default();
                let utime: u64 = stat
                    .rsplit(')')
                    .next()
                    .unwrap_or_default()
                    .split_whitespace()
                    .nth(11)
                    .and_then(|t| t.parse().ok())
                    .unwrap_or(0);
                if utime >= 100 {
                    out.push(pid);
                }
            }
            out
        }
        let config = SessionConfig::for_interp(Interp::Python, Backend::C).unwrap();
        let args = ReplArgs {
            interp: "python".into(),
            input: "while True:\n    pass".into(),
            session: Some("reap-me".into()),
            // Long enough that the abort below lands while the
            // evaluation runs; the watchdog fires at this deadline.
            timeout_secs: Some(10),
            backend: None,
        };
        let agent = "test-reaper";
        let handle = tokio::spawn(async move {
            manager()
                .lock()
                .await
                .evaluate(agent, &config, &args)
                .await
        });
        // A session lives entirely inside one manager-lock-held
        // evaluate call, so it cannot be observed from outside while
        // this turn runs — time, not the map, tells us the interpreter
        // is up and spinning.
        tokio::time::sleep(Duration::from_secs(3)).await;
        let spinners_before = spinners();
        if spinners_before.is_empty() {
            handle.abort();
            let _ = handle.await;
            eprintln!("spinner never observed (slow sandbox start); skipping");
            return;
        }
        handle.abort(); // == AgentCommand::Stop dropping the turn
        let _ = handle.await;
        // The watchdog must take the abandoned sandbox down at the
        // deadline even though nobody awaits the evaluation anymore.
        let mut reaped = false;
        for _ in 0..300 {
            tokio::time::sleep(Duration::from_millis(100)).await;
            let alive = |pid: i32| unsafe { libc::kill(pid, 0) } == 0;
            if spinners_before.iter().all(|&p| !alive(p)) {
                reaped = true;
                break;
            }
        }
        assert!(
            reaped,
            "watchdog must kill the abandoned evaluation's sandbox (spinners {:?})",
            spinners_before
        );
    }

    /// Inputs run as whole modules: a dedented line straight after a
    /// block (a SyntaxError when piped into `python -i`, seen in the
    /// field), the last expression echoed, unicode and quotes intact,
    /// and a traceback that points at the user's code.
    #[tokio::test]
    async fn python_inputs_run_as_whole_modules_when_available() {
        if skip_without_bwrap() || closure::which("python3").is_none() {
            eprintln!("python3 not on PATH; skipping");
            return;
        }
        let config = SessionConfig::for_interp(Interp::Python, Backend::C).unwrap();
        let mut args = ReplArgs {
            interp: "python".into(),
            input: "done = True\nif done:\n    msg = 'ok \\\"γ\\\"'\nprint(\"after the block:\", msg)\nlen(msg)".into(),
            session: Some("module".into()),
            timeout_secs: Some(15),
            backend: None,
        };
        let out = manager()
            .lock()
            .await
            .evaluate("test-pymod", &config, &args)
            .await
            .expect("block then dedent");
        assert!(out.contains("after the block: ok \"γ\""), "{out:?}");
        assert!(
            out.trim_end().ends_with('6'),
            "last expression echoed: {out:?}"
        );
        assert!(!out.contains("SyntaxError"), "{out:?}");
        args.input = "def f():\n    return 1 / 0\n\nf()".into();
        let out = manager()
            .lock()
            .await
            .evaluate("test-pymod", &config, &args)
            .await
            .expect("traceback is output, not a tool error");
        assert!(out.contains("ZeroDivisionError"), "{out:?}");
        assert!(
            out.contains("<input>"),
            "points at the user's code: {out:?}"
        );
        assert!(
            !out.contains("__llung_run"),
            "the runner frame is hidden: {out:?}"
        );
        manager()
            .lock()
            .await
            .kill_session("test-pymod:module")
            .await;
    }

    #[tokio::test]
    async fn chibi_scheme_state_persists_when_available() {
        if skip_without_bwrap() || closure::which("chibi-scheme").is_none() {
            eprintln!("chibi-scheme not on PATH; skipping");
            return;
        }
        let (interp, backend, mut args) = parse_args(
            &serde_json::json!({"interp": "chibi-scheme", "input": "(define y 10)", "timeout_secs": 15})
                .to_string(),
        )
        .unwrap();
        let config = SessionConfig::for_interp(interp, backend).unwrap();
        manager()
            .lock()
            .await
            .evaluate("test-chibi", &config, &args)
            .await
            .expect("define y");
        args.input = "y".into();
        let out = manager()
            .lock()
            .await
            .evaluate("test-chibi", &config, &args)
            .await
            .expect("read y");
        assert_eq!(out.trim(), "10", "got: {out:?}");
        manager()
            .lock()
            .await
            .kill_session("test-chibi:chibi")
            .await;
    }

    /// The torus gridworld runs as a sandboxed chibi-scheme session: the
    /// generated Scheme world + runtime load, the agent navigates with
    /// s-expressions, and state persists across calls. An empty world
    /// (density 0) makes movement deterministic.
    #[tokio::test]
    async fn torus_gridworld_navigates_and_persists_when_available() {
        if skip_without_bwrap() || closure::which("chibi-scheme").is_none() {
            eprintln!("chibi-scheme not on PATH; skipping");
            return;
        }
        #[allow(unused_unsafe)]
        unsafe {
            std::env::set_var("LLUNG_TORUS_SEED", "1");
            std::env::set_var("LLUNG_TORUS_SIZE", "6");
            std::env::set_var("LLUNG_TORUS_DENSITY", "0");
        }
        let mut args = ReplArgs {
            interp: "torus".into(),
            input: "(status)".into(),
            session: None,
            timeout_secs: Some(20),
            backend: None,
        };
        let config = SessionConfig::for_interp(Interp::Torus, Backend::C).unwrap();
        let eval = |input: &str| ReplArgs {
            interp: "torus".into(),
            input: input.into(),
            session: None,
            timeout_secs: Some(20),
            backend: None,
        };
        let out = manager().lock().await.evaluate("test-torus", &config, &args).await.expect("status");
        assert!(out.contains("(pos 0 0)"), "start position: {out:?}");

        args = eval("(move east)");
        let out = manager().lock().await.evaluate("test-torus", &config, &args).await.expect("move");
        assert!(out.contains("(moved 1 0)"), "move east: {out:?}");

        // Toroidal wrap: west from x=0 lands at x=5 (width 6).
        args = eval("(move west)");
        manager().lock().await.evaluate("test-torus", &config, &args).await.expect("back");
        args = eval("(move west)");
        let out = manager().lock().await.evaluate("test-torus", &config, &args).await.expect("wrap");
        assert!(out.contains("(moved 5 0)"), "wrap west: {out:?}");

        // State persists across calls (same chibi process).
        args = eval("(define z 7)");
        manager().lock().await.evaluate("test-torus", &config, &args).await.expect("define");
        args = eval("z");
        let out = manager().lock().await.evaluate("test-torus", &config, &args).await.expect("read z");
        assert_eq!(out.trim(), "7", "persisted: {out:?}");

        args = eval("(look)");
        let out = manager().lock().await.evaluate("test-torus", &config, &args).await.expect("look");
        assert!(out.contains("perception"), "pov: {out:?}");

        manager().lock().await.kill_session("test-torus:torus").await;
        #[allow(unused_unsafe)]
        unsafe {
            std::env::remove_var("LLUNG_TORUS_SEED");
            std::env::remove_var("LLUNG_TORUS_SIZE");
            std::env::remove_var("LLUNG_TORUS_DENSITY");
        }
    }

    #[tokio::test]
    async fn futhark_repl_evaluates_when_available() {
        if skip_without_bwrap() || closure::which("futhark").is_none() {
            eprintln!("futhark not on PATH; skipping");
            return;
        }
        let (interp, backend, mut args) = parse_args(
            &serde_json::json!({"interp": "futhark", "input": "1 + 1", "timeout_secs": 60})
                .to_string(),
        )
        .unwrap();
        let config = SessionConfig::for_interp(interp, backend).unwrap();
        let out = manager()
            .lock()
            .await
            .evaluate("test-futhark", &config, &args)
            .await
            .expect("1+1");
        assert!(out.contains('2'), "got: {out:?}");
        // Idle-read: a definition produces no value output but must
        // still return (FIRST_OUTPUT_GRACE path).
        args.input = "def f (x: i32) = x + 1".into();
        manager()
            .lock()
            .await
            .evaluate("test-futhark", &config, &args)
            .await
            .expect("definition turn returns");
        args.input = "f 41".into();
        let out = manager()
            .lock()
            .await
            .evaluate("test-futhark", &config, &args)
            .await
            .expect("call f");
        assert!(out.contains('2'), "42 as i32 starts with 2: {out:?}");
        manager()
            .lock()
            .await
            .kill_session("test-futhark:futhark")
            .await;
    }

    #[tokio::test]
    async fn arg_parsing_and_unknown_names() {
        let (interp, backend, args) = parse_args(
            &serde_json::json!({"interp": "futhark", "input": "1", "backend": "opencl"})
                .to_string(),
        )
        .unwrap();
        assert_eq!(interp, Interp::Futhark);
        assert_eq!(backend, Backend::OpenCl);
        assert_eq!(args.timeout_secs, None, "default filled at evaluate time");
        // Missing input is a schema error.
        assert!(
            parse_args(&serde_json::json!({"interp": "python"}).to_string())
                .unwrap_err()
                .contains("input")
        );
        assert!(
            Interp::parse("cobol")
                .unwrap_err()
                .contains("unknown interpreter")
        );
        assert!(
            Backend::parse("metal")
                .unwrap_err()
                .contains("unknown backend")
        );
        // Torch parses under all its aliases and never routes through
        // the plain repl executor.
        assert_eq!(Interp::parse("torch").unwrap(), Interp::Torch);
        // gpu:torch's schema requires only `input`: interp is implied.
        let (interp, _, args) =
            parse_gpu_args(r#"{"input":"1+1","session":"train"}"#, "torch").unwrap();
        assert_eq!(interp, Interp::Torch);
        assert_eq!(args.session.as_deref(), Some("train"));
        let (interp, _, _) = parse_gpu_args(r#"{"input":"1"}"#, "futhark").unwrap();
        assert_eq!(interp, Interp::Futhark);
        // An explicit mismatching interp is kept (and refused by run_gpu).
        let (interp, _, _) = parse_gpu_args(r#"{"input":"1","interp":"python"}"#, "torch").unwrap();
        assert_eq!(interp, Interp::Python);
        assert!(
            parse_gpu_args(r#"{"session":"x"}"#, "torch")
                .unwrap_err()
                .contains("gpu:torch")
        );
        assert_eq!(Interp::parse("pytorch").unwrap(), Interp::Torch);
        assert_eq!(Interp::parse("python-torch").unwrap(), Interp::Torch);
        assert_eq!(Interp::Torch.default_session(), "torch");
        assert!(
            run(
                "tester",
                &serde_json::json!({"interp": "torch", "input": "1"}).to_string(),
                &crate::places::current()
            )
            .await
            .unwrap_err()
            .contains("gpu:torch")
        );
    }

    /// Phase 0 acceptance (RESEARCH-HARNESS-PLAN.md 0.1): a torch REPL
    /// session survives across calls and a matmul runs on the iGPU
    /// (HIP/`cuda`) inside the GPU-enabled bwrap sandbox.
    #[tokio::test]
    async fn torch_repl_runs_on_the_gpu_when_available() {
        if skip_without_bwrap() || closure::which("torch-python").is_none() {
            eprintln!("torch-python not on PATH; skipping");
            return;
        }
        let config = SessionConfig::for_interp(Interp::Torch, Backend::C).unwrap();
        let mut args = ReplArgs {
            interp: "torch".into(),
            input: "import torch; assert torch.cuda.is_available(), 'no GPU visible inside the sandbox'; dev = 'cuda'; x = torch.zeros(8, 8, device=dev); print('dev', dev, torch.__version__, torch.cuda.get_device_name(0))".into(),
            session: Some("acc".into()),
            timeout_secs: Some(90),
            backend: None,
        };
        let out = manager()
            .lock()
            .await
            .evaluate("test-torch", &config, &args)
            .await
            .expect("import torch on GPU");
        assert!(
            out.contains("dev cuda"),
            "the iGPU must be visible inside the sandbox: {out:?}"
        );
        // State persists: x is still there; matmul on the iGPU.
        args.input =
            "y = x @ torch.ones(8, 8, device=dev); print('matmul_sum', y.sum().item())".into();
        let out = manager()
            .lock()
            .await
            .evaluate("test-torch", &config, &args)
            .await
            .expect("matmul");
        assert!(
            out.contains("matmul_sum 0.0"),
            "8x0 @ 8x1 must sum to 0: {out:?}"
        );
        // Triton's cache must outlive the session (HOME is a tmpfs):
        // it lives in the runs dir, with autotune results persisted.
        args.input = "import os; print('triton_cache', os.environ['TRITON_CACHE_DIR'].startswith(os.environ['LLUNG_RUNS_DIR']), os.environ['TRITON_CACHE_AUTOTUNING'])".into();
        let out = manager()
            .lock()
            .await
            .evaluate("test-torch", &config, &args)
            .await
            .expect("triton env");
        assert!(out.contains("triton_cache True 1"), "{out:?}");
        manager().lock().await.kill_session("test-torch:acc").await;
    }

    /// The `prefix` Triton kernels (flake input prefix-src) run forward
    /// AND backward inside the GPU sandbox. Ignored by default: a fresh
    /// test runs dir means a cold Triton cache (minutes of JIT +
    /// autotune). `cargo test -p agent prefix_kernel -- --ignored`
    #[tokio::test]
    #[ignore]
    async fn prefix_kernel_runs_in_the_gpu_sandbox() {
        if skip_without_bwrap() || closure::which("torch-python").is_none() {
            eprintln!("torch-python not on PATH; skipping");
            return;
        }
        let config = SessionConfig::for_interp(Interp::Torch, Backend::C).unwrap();
        let args = ReplArgs {
            interp: "torch".into(),
            input: "import torch\n\
                    from prefix.kernels.ops import prefix_sliding_attention\n\
                    from prefix.kernels.reference import attention_ref\n\
                    q, k, v = (torch.randn(1, 2, 128, 64, device='cuda', requires_grad=True) for _ in range(3))\n\
                    out = prefix_sliding_attention(q, k, v, prefix_length=8, window_size=32)\n\
                    out.sum().backward()\n\
                    ref, _ = attention_ref(q.detach(), k.detach(), v.detach(), prefix_length=8, window_size=32)\n\
                    print('prefix_err', (out - ref).abs().max().item() < 1e-4, q.grad is not None)"
                .into(),
            session: Some("prefix".into()),
            timeout_secs: Some(900),
            backend: None,
        };
        let out = manager()
            .lock()
            .await
            .evaluate("test-prefix", &config, &args)
            .await
            .expect("prefix kernels in the sandbox");
        assert!(out.contains("prefix_err True True"), "{out:?}");
        manager()
            .lock()
            .await
            .kill_session("test-prefix:prefix")
            .await;
    }

    #[test]
    fn cad_config_is_cpu_python_with_the_prelude() {
        let cfg = SessionConfig::for_interp(Interp::Cad, Backend::C).unwrap();
        assert!(!cfg.gpu, "CAD needs no GPU");
        assert_eq!(cfg.program, "cad-python");
        assert_eq!(cfg.sentinel, SentinelStyle::Print, "it IS python");
        assert!(cfg.require_runs, "models are written under <runs>/cad");
        assert_eq!(cfg.deps, &["cad-python"]);
        let c = cfg.args.iter().position(|a| a == "-c").expect("-c prelude");
        assert!(
            cfg.args.contains(&"-i".to_string()),
            "stays interactive after the prelude"
        );
        assert!(cfg.args[c + 1].contains("from build123d import *"));
        assert!(cfg.args[c + 1].contains("from llung_cad import *"));
        assert_eq!(config_default_session(&cfg), "cad");
        assert_eq!(Interp::parse("cad").unwrap(), Interp::Cad);
        assert_eq!(Interp::parse("build123d").unwrap(), Interp::Cad);
    }

    #[tokio::test]
    async fn cad_args_imply_the_interpreter_and_repl_refuses_it() {
        let (interp, _, args) = parse_cad_args(r#"{"input":"print(1)","session":"box"}"#).unwrap();
        assert_eq!(interp, Interp::Cad);
        assert_eq!(args.session.as_deref(), Some("box"));
        let err = parse_cad_args(r#"{"session":"x"}"#).unwrap_err();
        assert!(err.starts_with("cad:"), "{err}");
        let places = crate::places::Places::fixed("/tmp", "/tmp", vec![]);
        let err = run("a", r#"{"interp":"cad","input":"1"}"#, &places)
            .await
            .unwrap_err();
        assert!(err.contains("cad tool"), "{err}");
        // The cad tool runs nothing but the cad interpreter.
        let err = run_cad("a", r#"{"interp":"python","input":"1"}"#, &places)
            .await
            .unwrap_err();
        assert!(err.contains("only runs the cad interpreter"), "{err}");
    }

    /// End to end in the sandbox: a parametric project box with an
    /// opening (B-rep), then the same box loaded back as an STL and cut
    /// as a mesh — files land in <runs>/cad and the numbers add up.
    #[tokio::test]
    async fn cad_session_models_saves_and_cuts_meshes_when_available() {
        if skip_without_bwrap() || closure::which("cad-python").is_none() {
            eprintln!("cad-python not on PATH; skipping");
            return;
        }
        let base = std::env::temp_dir().join(format!("llung-cad-{}", std::process::id()));
        let ws = base.join("ws");
        let runs = base.join("runs");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&runs).unwrap();
        let places = crate::places::Places::fixed(&ws, &runs, vec![]);
        let call = |input: &str| {
            serde_json::json!({"input": input, "session": "test", "timeout_secs": 300}).to_string()
        };
        let out = run_cad(
            "test-cad",
            &call(
                "with BuildPart() as box:\n\
                 \x20   Box(80, 50, 30, align=(Align.CENTER, Align.CENTER, Align.MIN))\n\
                 \x20   offset(amount=-2, openings=box.faces().sort_by(Axis.Z)[-1])\n\
                 st = save(box.part - Pos(0, -25, 15) * Rot(90, 0, 0) * Cylinder(6, 10), 'box')\n\
                 print('VOL', round(st['volume_mm3']))",
            ),
            &places,
        )
        .await
        .expect("parametric box");
        assert!(out.contains("watertight"), "{out}");
        // 80*50*30 - 76*46*28 shell, minus a 12 mm hole through a 2 mm wall.
        assert!(out.contains("VOL 21886"), "{out}");
        for ext in ["stl", "step", "png", "json"] {
            assert!(
                runs.join("cad").join(format!("box.{ext}")).is_file(),
                "box.{ext} missing: {out}"
            );
        }
        // Same session: the mesh path on the STL just written.
        let out = run_cad(
            "test-cad",
            &call(
                "m = mesh_load(OUT / 'box.stl')\n\
                 cut = mesh_cut(m, Pos(40, 0, 15) * Box(10, 20, 8))\n\
                 st = save(cut, 'box_slot')\n\
                 print('CUT', round(st['volume_mm3']), st['watertight'])",
            ),
            &places,
        )
        .await
        .expect("mesh cut");
        assert!(out.contains("manifold: NoError"), "{out}");
        // The full path, not just the file name (models mistype paths).
        assert!(
            out.contains(&format!("loaded {}", runs.join("cad/box.stl").display())),
            "{out}"
        );
        // save() announces its preview for the harness to attach.
        assert!(
            out.contains(&format!(
                "[llung:image {}]",
                runs.join("cad/box_slot.png").display()
            )),
            "{out}"
        );
        // A 20x8 slot through the 2 mm end wall: 320 mm³ less.
        assert!(out.contains("CUT 21566 True"), "{out}");
        assert!(runs.join("cad/box_slot.png").is_file());
        assert!(
            std::fs::metadata(runs.join("cad/box_slot.png"))
                .unwrap()
                .len()
                <= 480_000,
            "previews fit a model attachment"
        );
        // A guessed helper gets a hint listing the real ones.
        let out = run_cad("test-cad", &call("cad_render(m)"), &places)
            .await
            .expect("name error is output");
        assert!(out.contains("NameError"), "{out}");
        assert!(
            out.contains("hint: 'cad_render' does not exist. Did you mean: render"),
            "{out}"
        );
        assert!(
            out.contains("mesh_cut") && out.contains("cad_help()"),
            "{out}"
        );
        // render() on its own announces its image too.
        let out = run_cad(
            "test-cad",
            &call("p = render(m, 'look', views=('iso',))"),
            &places,
        )
        .await
        .unwrap();
        assert!(
            out.contains("[llung:image ") && out.contains("look.png]"),
            "{out}"
        );
        assert!(
            !runs.join("cad/box_slot.step").exists(),
            "meshes have no STEP"
        );
        manager().lock().await.kill_session("test-cad:test").await;
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn torch_config_uses_gpu_and_requires_runs() {
        let cfg = SessionConfig::for_interp(Interp::Torch, Backend::C).unwrap();
        assert!(cfg.gpu, "torch sessions always spawn in the GPU sandbox");
        assert_eq!(cfg.program, "torch-python");
        assert_eq!(cfg.sentinel, SentinelStyle::Print, "it IS python");
        assert!(
            cfg.rw_subdirs.is_empty(),
            "the runs directory replaced experiments/"
        );
        assert!(cfg.require_runs, "checkpoints must not silently go nowhere");
        assert!(
            cfg.deps.contains(&"gcc"),
            "triton compiles runtime shims at kernel-launch time"
        );
    }

    /// Triton acceptance: custom kernels compile AND run on the iGPU
    /// inside the torch sandbox. Triton compiles through a C toolchain
    /// at RUNTIME — the sandbox must let that happen (writable /tmp
    /// for the cache, compiler on PATH via the closure).
    #[tokio::test]
    async fn triton_kernel_compiles_inside_the_torch_sandbox() {
        if skip_without_bwrap() || closure::which("torch-python").is_none() {
            eprintln!("torch-python not on PATH; skipping");
            return;
        }
        let config = SessionConfig::for_interp(Interp::Torch, Backend::C).unwrap();
        let args = ReplArgs {
            interp: "torch".into(),
            // Write the kernel to a REAL file (triton inspects source),
        // then run it as a subprocess and report back.
            input: r#"
import os, subprocess, sys
smoke = os.path.join(os.environ["LLUNG_RUNS_DIR"], "triton-smoke")
os.makedirs(smoke, exist_ok=True)
src = '''
import torch, triton, triton.language as tl
@triton.jit
def add_k(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask), mask=mask)
if __name__ == "__main__":
    n = 1024
    x = torch.randn(n, device="cuda"); y = torch.randn(n, device="cuda"); out = torch.empty_like(x)
    add_k[(1,)](x, y, out, n, BLOCK=1024)
    torch.cuda.synchronize()
    print("triton_ok", torch.allclose(out, x + y))
'''
open(os.path.join(smoke, "k.py"), "w").write(src)
r = subprocess.run([sys.executable, os.path.join(smoke, "k.py")], capture_output=True, text=True, timeout=180)
print(r.stdout.strip() or r.stderr[-500:])
"#
            .into(),
            session: Some("triton".into()),
            timeout_secs: Some(240),
            backend: None,
        };
        let out = manager()
            .lock()
            .await
            .evaluate("test-torch", &config, &args)
            .await
            .expect("triton smoke");
        assert!(
            out.contains("triton_ok True"),
            "custom triton kernels must compile and run in the sandbox: {out:?}"
        );
        manager()
            .lock()
            .await
            .kill_session("test-torch:triton")
            .await;
        // Fixture cleanup (host side; the runs bind is rw).
        let _ = std::fs::remove_dir_all(crate::places::current().runs().join("triton-smoke"));
    }

    #[test]
    fn parse_ro_binds_filters_and_splits() {
        let dir = std::env::temp_dir().join(format!("llung-robinds-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dir_s = dir.to_string_lossy().into_owned();

        use crate::paths::parse_ro_binds;
        assert!(parse_ro_binds(None).is_empty());
        assert!(parse_ro_binds(Some("")).is_empty());
        // Colon-split, empties dropped, nonexistent paths skipped (the
        // session binds each under the SAME absolute path, so configs
        // can reference them verbatim).
        let parsed = parse_ro_binds(Some(&format!(":/nonexistent-xyz:{dir_s}::")));
        assert_eq!(parsed, vec![dir.clone()]);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Data directories are actually readable inside a session — the
    /// streaming-traces path. Places passed explicitly: no env mutation.
    #[tokio::test]
    async fn data_dir_is_readable_inside_a_session() {
        if skip_without_bwrap() || closure::which("python3").is_none() {
            eprintln!("python3/bwrap not available; skipping");
            return;
        }
        // NOT under /tmp: the sandbox mounts a fresh tmpfs over /tmp,
        // which would shadow the bind (same rule as argv()'s note).
        let dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join(format!(
                "llung-robind-live-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("trace shard 0001.bin"), b"trace-bytes").unwrap();

        let places = crate::places::Places::fixed(
            std::env::current_dir().unwrap(),
            std::env::temp_dir().join(format!("llung-robind-runs-{}", std::process::id())),
            vec![dir.clone()],
        );
        let (interp, backend, mut args) = parse_args(
            &serde_json::json!({"interp": "python", "input": "pass", "timeout_secs": 15})
                .to_string(),
        )
        .unwrap();
        // The path inside the sandbox is the SAME absolute path.
        args.input = format!(
            "print(open({:?}).read())",
            dir.join("trace shard 0001.bin").to_string_lossy()
        );
        let config = SessionConfig::for_interp(interp, backend).unwrap();
        let out = manager()
            .lock()
            .await
            .evaluate_in("test-robind", &config, &args, &places)
            .await
            .expect("read through the data bind");
        assert!(
            out.contains("trace-bytes"),
            "external data must be streamable in the sandbox: {out:?}"
        );
        manager()
            .lock()
            .await
            .kill_session("test-robind:python")
            .await;
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Changing the places restarts a live session (its mounts are
    /// stale) and the output tells the model its state is gone.
    #[tokio::test]
    async fn places_change_restarts_the_session_and_says_so() {
        if skip_without_bwrap() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("llung-repl-gen-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = fake_interp_script(&dir);
        let config = fake_config(&script);
        let ws = std::env::current_dir().unwrap();
        let runs = std::env::temp_dir().join(format!("llung-gen-runs-{}", std::process::id()));
        let mut v1 = crate::places::Places::fixed(&ws, &runs, vec![]);
        v1.generation = 7;
        let mut v2 = v1.clone();
        v2.generation = 8;
        let mut mgr = ReplManager::default();
        let a = mgr
            .evaluate_in("gen", &config, &fake_args("x", "s", 10), &v1)
            .await
            .unwrap();
        assert_eq!(a.trim(), "result 1");
        let b = mgr
            .evaluate_in("gen", &config, &fake_args("x", "s", 10), &v1)
            .await
            .unwrap();
        assert_eq!(b.trim(), "result 2", "same generation: same session");
        let c = mgr
            .evaluate_in("gen", &config, &fake_args("x", "s", 10), &v2)
            .await
            .unwrap();
        assert!(c.starts_with(RESTART_NOTE), "{c}");
        assert!(c.ends_with("result 1"), "fresh interpreter: {c}");
        mgr.kill_session("gen:s").await;
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn shell_join_quotes() {
        assert_eq!(shell_join(&["a".into(), "b-c".into()]), "a b-c");
        assert_eq!(shell_join(&["it's".into()]), "'it'\\''s'");
        assert_eq!(shell_join(&["--backend=opencl".into()]), "--backend=opencl");
    }
}
