// crates/cli/src/main.rs
//
// The second llung frontend (B2): a line-oriented client on top of
// `llung-client`. No app logic lives here — every slash command, agent
// spawn, permission answer and network event goes through
// `ClientCore`; this file only renders events as text (or JSON lines)
// and collects one line of input at a time.
//
// Modes:
//   llung-cli                 interactive line mode (a chat REPL)
//   llung-cli --headless      no TTY: hosts the remembered agents so a
//                         phone or another machine can drive them
//   llung-cli --json          events as JSON lines (scripting, e2e tests)
//   llung-cli key <sub>       API-key management, before any account work

use agent::permissions::{PermissionAnswer, PermissionRequest};
use llung_client::input::FrontendAction;
use llung_client::{ClientCore, ClientEvent, ViewDisposition};
use llung_core::config::CoreConfig;
use llung_core::identity::being::BeingKind;
use llung_core::identity::session::resolve_account_path;
use llung_core::network::message::MessageKind;
use llung_core::storage::db::Database;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::mpsc;

const USAGE: &str = "\
Usage: llung-cli [OPTIONS]
       llung-cli key <set|get|delete|list> [provider]

Options:
  --headless         Host agents without a TTY (server / background mode).
                     Spawns the agents declared in agents.toml (plan C5,
                     see deploy/agents.toml.example), then restores any
                     other remembered spawn. Permission prompts are
                     answered by standing grants only — anything else is
                     denied (see --grant).
  --json             Print events as JSON lines on stdout (implies quiet
                     prompts; human text goes to stderr).
  --grant <effect>   Add a standing grant for every local agent at startup
                     (repeatable), e.g. --grant gpu:torch --grant proc:bash.
                     Only meaningful with --headless.
  --topic <name>     Start in this topic (default: introductions).
  -h, --help         Show this help.

Interactive mode: type a message, or /help for the command list.
A permission prompt takes over the next line: answer y (once),
Y (always, when the tier allows it) or n (deny).

Key management (works on a fresh machine, no account needed):
  echo \"sk-...\" | llung-cli key set kimi
  llung-cli key get kimi        # prints the key (for scripts)
  llung-cli key delete kimi
  llung-cli key list";

const KEY_USAGE: &str = "\
Usage: llung-cli key <set|get|delete|list> [provider]

Providers name a model backend's API key (kimi, anthropic). Keys are stored
in the login keyring (the Keychain on macOS, the freedesktop Secret Service
on Linux), encrypted at rest; LLUNG_<PROVIDER>_API_KEY overrides for one shell.";

#[derive(Default)]
struct Options {
    headless: bool,
    json: bool,
    topic: Option<String>,
    grants: Vec<String>,
}

fn parse_args() -> Result<Option<Options>, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("key") {
        return Ok(None); // handled by run_key_command
    }
    parse_args_from(&args).map(Some)
}

/// Option parsing (separated from `std::env::args` so it is testable).
fn parse_args_from(args: &[String]) -> Result<Options, String> {
    let mut opts = Options::default();
    let mut it = args.iter().map(String::as_str);
    while let Some(arg) = it.next() {
        match arg {
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            "--headless" => opts.headless = true,
            "--json" => opts.json = true,
            "--grant" => {
                let effect = it
                    .next()
                    .ok_or("--grant needs an effect (e.g. --grant gpu:torch)")?;
                opts.grants.push(effect.to_string());
            }
            "--topic" => {
                opts.topic = Some(it.next().ok_or("--topic needs a name")?.to_string());
            }
            other => {
                if let Some(effect) = other.strip_prefix("--grant=") {
                    opts.grants.push(effect.to_string());
                } else if let Some(topic) = other.strip_prefix("--topic=") {
                    opts.topic = Some(topic.to_string());
                } else {
                    return Err(format!("unknown argument: {other}"));
                }
            }
        }
    }
    Ok(opts)
}

/// How this frontend renders: plain lines or JSON lines.
#[derive(Clone, Copy, PartialEq)]
enum Output {
    Plain,
    Json,
}

impl Output {
    /// A human line. In JSON mode human text goes to stderr so stdout
    /// stays a clean event stream.
    fn line(&self, text: impl AsRef<str>) {
        match self {
            Output::Plain => println!("{}", text.as_ref()),
            Output::Json => eprintln!("{}", text.as_ref()),
        }
    }

    /// One JSON line (JSON mode only).
    fn json(&self, value: serde_json::Value) {
        if let Output::Json = self {
            println!("{value}");
        }
    }

    fn event(&self, value: serde_json::Value) {
        self.json(serde_json::json!({ "type": "event", "event": value }));
    }
}

/// Render one core event. Plain mode mirrors what the TUI shows; JSON
/// mode emits the serialized event for scripts and e2e tests.
fn render_event(out: Output, ev: &ClientEvent) {
    out.event(serde_json::to_value(ev).unwrap_or(serde_json::Value::Null));
    match ev {
        ClientEvent::Notice(text) => out.line(text),
        ClientEvent::MessageStored { msg, view } => match view {
            ViewDisposition::Render => {
                let line = format_message(msg);
                // Agent-internal notes render as nothing (empty line).
                if !line.is_empty() {
                    out.line(line);
                }
            }
            ViewDisposition::OtherBranch => out.line(
                "new message on another branch — /branch tip for the newest (TUI only)",
            ),
            ViewDisposition::OffTopic => {}
        },
        ClientEvent::HistoryMerged { new_count } => {
            if *new_count > 0 {
                out.line(format!("[history] {new_count} message(s) synced"));
            }
        }
        ClientEvent::DirectMessage { name, text, .. } => {
            out.line(format!("{name}: {text}"));
        }
        ClientEvent::TopicJoined { topic } => out.json(serde_json::json!({
            "type": "topic", "topic": topic,
        })),
        ClientEvent::RemotePermissionAsk { request_id, agent, effect, summary, allow_standing, .. } => {
            let standing = if *allow_standing { " · always" } else { "" };
            out.line(format!(
                "🔐 remote: {agent} asks `{effect}` ({summary}) — answer with /remote {request_id} y[once]{standing}|n"
            ));
        }
        ClientEvent::RemotePermissionSettled { request_id } => {
            out.line(format!("🔐 remote prompt {request_id} settled elsewhere"));
        }
        // Presentation-only signals: nothing to print outside a terminal.
        ClientEvent::Repaint | ClientEvent::StatusDirty | ClientEvent::ImageCached { .. }
        | ClientEvent::PeerRenamed { .. } => {}
    }
}

/// One stored message as a single line (the CLI has no tool panels).
fn format_message(msg: &llung_core::network::message::ChatMessage) -> String {
    let who = if msg.sender_name.is_empty() {
        &msg.sender_id
    } else {
        &msg.sender_name
    };
    match &msg.kind {
        MessageKind::Human | MessageKind::Agent => format!("{who}: {}", msg.content),
        MessageKind::System => format!("[system] {}", msg.content),
        MessageKind::Media(att) => {
            let caption = if msg.content.is_empty() {
                String::new()
            } else {
                format!(" {}", msg.content)
            };
            format!("{who}: [{:?} {}]{caption}", att.kind, att.cid)
        }
        MessageKind::ToolCall {
            tool_name,
            arguments,
        } => format!("[tool] {who} → {tool_name} {arguments}"),
        MessageKind::ToolResponse {
            tool_name, error, ..
        } => {
            let tag = if *error { "tool error" } else { "tool" };
            format!("[{tag}] {tool_name}: {}", msg.content)
        }
        MessageKind::Notes => String::new(),
    }
}

fn drain(out: Output, core: &mut ClientCore) {
    for ev in core.take_events() {
        render_event(out, &ev);
    }
}

/// Render the frontend-only actions the core hands back. The CLI has no
/// sidebar, theme or chat-tree view, so those report themselves as
/// unavailable instead of silently doing nothing.
async fn handle_frontend_action(
    out: Output,
    core: &mut ClientCore,
    pending_key: &mut Option<String>,
    action: FrontendAction,
) -> bool {
    match action {
        FrontendAction::Quit => return true,
        FrontendAction::RunPlot { arguments, .. } => {
            match ClientCore::run_plot(&arguments).await {
                Ok(output) => out.line(format!("[tool] plot_device: {output}")),
                Err(e) => out.line(format!("[tool error] plot_device: {e}")),
            }
        }
        FrontendAction::KeyEntry { provider } => {
            // No masked input in a line client: the NEXT stdin line is
            // the key. Same interception pattern as a permission prompt,
            // so the async stdin reader stays the only reader of stdin
            // (a blocking read here could race its buffer).
            out.line(format!(
                "Enter the {provider} API key on the next line (it ECHOES here — \
                 prefer `llung-cli key set {provider}` piped on stdin):"
            ));
            *pending_key = Some(provider);
        }
        FrontendAction::ToggleSidebar { .. } | FrontendAction::Theme { .. } => {
            out.line("not available in the CLI (TUI only)");
        }
        FrontendAction::Branch { .. } => {
            out.line("/branch navigates the chat tree view — TUI only. Messages are stored either way.");
        }
    }
    drain(out, core);
    false
}

/// Map one input line to a permission answer while a prompt is pending.
/// `None` = not an answer (the line is left for the caller to report).
fn parse_answer(line: &str, allow_standing: bool) -> Option<PermissionAnswer> {
    match line.trim() {
        "y" | "Y" | "yes" | "once" => Some(PermissionAnswer::Once),
        "n" | "N" | "no" | "deny" | "" => Some(PermissionAnswer::Deny),
        "always" | "standing" => allow_standing.then_some(PermissionAnswer::Standing),
        _ => None,
    }
}

/// Key management runs before any account/network work: it must be
/// usable on a fresh machine with no account yet.
async fn run_key_command(args: &[String]) -> Result<bool, Box<dyn std::error::Error>> {
    let Some(sub) = args.first().map(String::as_str) else {
        return Ok(false);
    };
    if sub != "key" {
        return Ok(false);
    }
    let rest = &args[1..];
    match rest.first().map(String::as_str) {
        Some("set") => {
            let provider = rest
                .get(1)
                .map(String::as_str)
                .ok_or("key set needs a provider")?;
            let mut key = String::new();
            std::io::stdin().read_line(&mut key)?;
            let key = key.trim();
            if key.is_empty() {
                return Err("empty key — pipe it on stdin: echo \"sk-...\" | llung-cli key set {provider}".into());
            }
            llung_core::secrets::store_api_key(provider, key).await?;
            println!("Stored {provider} API key in the {}.", llung_core::secrets::STORE_NAME);
        }
        Some("get") => {
            let provider = rest
                .get(1)
                .map(String::as_str)
                .ok_or("key get needs a provider")?;
            match llung_core::secrets::load_api_key(provider).await {
                Ok(key) => println!("{key}"),
                Err(e) => return Err(e.into()),
            }
        }
        Some("delete") => {
            let provider = rest
                .get(1)
                .map(String::as_str)
                .ok_or("key delete needs a provider")?;
            if llung_core::secrets::delete_api_key(provider).await? {
                println!("Deleted {provider} API key.");
            } else {
                println!("No stored {provider} key.");
            }
        }
        Some("list") => {
            for line in key_list_lines().await {
                println!("{line}");
            }
        }
        _ => {
            eprintln!("{KEY_USAGE}");
            std::process::exit(2);
        }
    }
    Ok(true)
}

/// `/key list` for the standalone subcommand: the same provider set the
/// client reports, without needing an account.
async fn key_list_lines() -> Vec<String> {
    let mut lines = Vec::new();
    for provider in agent::config::BackendKind::KEY_PROVIDERS {
        let state = if llung_core::secrets::has_api_key(provider).await {
            "set"
        } else {
            "not set"
        };
        lines.push(format!("{provider}: {state}"));
    }
    lines
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if run_key_command(&args).await? {
        return Ok(());
    }
    let mut opts = match parse_args() {
        Ok(Some(opts)) => opts,
        Ok(None) => return Ok(()),
        // Usage errors go to stderr unescaped (a Debug-printed Box<Error>
        // would show the help text as one line of \n escapes).
        Err(e) => {
            eprintln!("{e}\n\n{USAGE}");
            std::process::exit(2);
        }
    };
    let out = if opts.json { Output::Json } else { Output::Plain };

    // Logs go to stderr; stdout carries the event/JSON stream.
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init();

    // ── Account ──
    let db_path = resolve_account_path()?;
    let db_path_str = db_path.to_str().ok_or("invalid db path")?;
    let (db, machine) = Database::new(db_path_str)?;
    let being = match db.load_being()? {
        Some(b) => b,
        None if opts.headless => {
            // Plain eprintln + exit: a `String` turned into Box<dyn Error>
            // would print Debug-quoted (`Error: "no account…"`).
            eprintln!("no account registered — run `llung-cli` (or the TUI) once interactively first");
            std::process::exit(1);
        }
        None => {
            out.line("No account yet — register one:");
            llung_core::identity::being::create_local_being_interactive(&db, BeingKind::Human)?
        }
    };

    let topic = opts
        .topic
        .unwrap_or_else(|| llung_client::DEFAULT_TOPIC.to_string());
    let mut core = ClientCore::new(
        CoreConfig {
            db_path: db_path.clone(),
            chat_topic: topic.clone(),
            relays: CoreConfig::relays_from_env(),
        },
        machine,
    );
    // Plan C6: a headless host has no local operator, so forward prompts
    // to the owner's devices immediately (no local grace period).
    core.remote_forward_immediate = opts.headless;

    // Agent streaming + permission prompts arrive on channels the
    // frontend owns (same wiring as the TUI's run loop).
    let (stream_tx, mut stream_rx) = mpsc::channel::<agent::AgentStream>(256);
    core.stream_tx = Some(stream_tx);
    let (perm_tx, mut perm_rx) = mpsc::channel::<PermissionRequest>(32);
    core.perm_tx = Some(perm_tx);

    core.setup_identity(&being);
    let mut event_rx = core.start_network(being).await?;
    out.line(format!(
        "llung-cli — {} in #{} ({})",
        core.my_name, core.current_topic, core.peer_id
    ));
    drain(out, &mut core);

    // ── Agents ──
    if opts.headless {
        // Plan C5: agents declared in agents.toml are the contract of
        // the host — spawn those FIRST (fresh provisioning or same
        // identity via the DB spawn records).
        core.spawn_host_agents(&db).await;
        // Then any remembered spawn the file does not mention: a host
        // must answer @mentions even with nothing pending (the TUI only
        // resumes agents with watches or an unanswered inbox).
        core.restore_all_agents(&db).await;
    } else {
        core.resume_agents(&db).await;
    }
    drain(out, &mut core);
    if !opts.grants.is_empty() {
        if core.agent_grant_txs.is_empty() {
            out.line(
                "--grant ignored: no agents are running (spawn one, or restore a remembered agent)",
            );
        } else {
            for effect in &opts.grants {
                core.grant_change(effect.clone(), None, true).await;
            }
            drain(out, &mut core);
        }
    }
    if !opts.headless {
        out.line("type a message, or /help for commands (/quit to leave)");
    } else {
        out.line("headless: hosting agents; Ctrl+C to stop");
    }

    let image_result_rx = core
        .image_result_rx
        .take()
        .expect("fresh core has the receiver");
    let mut image_result_rx = Some(image_result_rx);
    let mut stdin = BufReader::new(tokio::io::stdin()).lines();
    /// `/key set <provider>`: the next input line is the secret.
    let mut pending_key: Option<String> = None;
    let mut tick = tokio::time::interval(std::time::Duration::from_millis(500));
    let mut running = true;

    while running {
        tokio::select! {
            // ── input (interactive only) ──
            line = async {
                if opts.headless { std::future::pending().await }
                else { stdin.next_line().await }
            } => {
                match line {
                    Ok(Some(line)) => {
                        // Masked key entry owns the next line (the TUI
                        // intercepts keys for this instead).
                        if let Some(provider) = pending_key.take() {
                            core.store_key(provider, line.trim().to_string()).await;
                            drain(out, &mut core);
                            continue;
                        }
                        // A pending permission prompt owns the next line,
                        // exactly like the TUI's key interception.
                        if let Some(req) = core.pending_perm.as_ref() {
                            let allow = req.allow_standing;
                            let effect = req.effect.clone();
                            match parse_answer(&line, allow) {
                                Some(answer) => {
                                    core.answer_permission(&db, answer);
                                    out.json(serde_json::json!({
                                        "type": "permission_answered",
                                        "effect": effect,
                                        "answer": format!("{answer:?}"),
                                    }));
                                }
                                None => {
                                    out.line(format!(
                                        "answer the prompt for `{effect}` first: \
                                         y (once){} · n (deny)",
                                        if allow { " · always" } else { "" }
                                    ));
                                }
                            }
                            drain(out, &mut core);
                            continue;
                        }
                        match core.handle_input(&line, &db).await {
                            Ok(Some(action)) => {
                                let quit = handle_frontend_action(
                                    out,
                                    &mut core,
                                    &mut pending_key,
                                    action,
                                )
                                .await;
                                if quit {
                                    running = false;
                                }
                            }
                            Ok(None) => drain(out, &mut core),
                            Err(e) => out.line(format!("error: {e}")),
                        }
                    }
                    Ok(None) => {
                        // EOF (piped input): keep hosting, stop reading.
                        out.line("stdin closed — staying connected (/quit or Ctrl+C to leave)");
                        pending_key = None;
                        opts.headless = true;
                    }
                    Err(e) => {
                        out.line(format!("stdin error: {e}"));
                        opts.headless = true;
                    }
                }
            }
            // ── network ──
            Some(ev) = event_rx.recv() => {
                core.handle_network_event(ev, &db);
                drain(out, &mut core);
            }
            // ── agent streaming ──
            Some(stream) = stream_rx.recv() => {
                match &stream {
                    agent::AgentStream::Working { sender_name, .. } => {
                        out.json(serde_json::json!({
                            "type": "stream", "state": "working", "sender": sender_name,
                        }));
                        if out == Output::Plain {
                            out.line(format!("{sender_name} is working…"));
                        }
                    }
                    agent::AgentStream::Delta { delta, .. } => {
                        out.json(serde_json::json!({
                            "type": "stream", "state": "delta", "delta": delta,
                        }));
                    }
                    agent::AgentStream::Thought { .. } => {}
                    agent::AgentStream::Retract { .. } => {
                        out.json(serde_json::json!({ "type": "stream", "state": "retract" }));
                    }
                }
            }
            // ── permission prompts ──
            Some(req) = perm_rx.recv() => {
                if opts.headless {
                    // No human here: standing grants (restored from the
                    // DB, or --grant) are the only approval path. Deny
                    // anything else, loudly, so the operator can see
                    // what to pre-grant. Remote forwarding is C6.
                    let effect = req.effect.clone();
                    let agent_name = req.agent_name.clone();
                    core.queue_permission(req);
                    drain(out, &mut core);
                    core.answer_permission(&db, PermissionAnswer::Deny);
                    out.line(format!(
                        "headless: `{effect}` for {agent_name} denied — no standing grant \
                         (restart with --grant {effect}, or grant it from a session)"
                    ));
                    out.json(serde_json::json!({
                        "type": "permission_denied_headless", "effect": effect,
                    }));
                } else {
                    out.json(serde_json::json!({
                        "type": "permission_request",
                        "agent": req.agent_name,
                        "effect": req.effect,
                        "summary": req.summary,
                        "allow_standing": req.allow_standing,
                    }));
                    core.queue_permission(req);
                }
                drain(out, &mut core);
            }
            // ── relay image fetches ──
            Some((cid, result)) = async {
                match image_result_rx.as_mut() {
                    Some(rx) => rx.recv().await,
                    None => std::future::pending().await,
                }
            } => {
                core.handle_image_result(&db, cid, result);
                drain(out, &mut core);
            }
            // ── housekeeping: expired prompts ──
            _ = tick.tick() => {
                core.expire_permission();
                core.tick_remote(&db);
                drain(out, &mut core);
            }
            // ── Ctrl+C ──
            _ = tokio::signal::ctrl_c() => {
                out.line("bye");
                running = false;
            }
        }
    }

    // Let in-flight turns stop before the process goes away (silent
    // when nothing was ever spawned — `stop_agents` would print its
    // "no local agents" hint on the way out).
    if !core.agent_grant_txs.is_empty() {
        core.stop_agents("").await;
        drain(out, &mut core);
    }
    // Sandboxed tool processes do not die with the app on macOS.
    let _ = tokio::task::spawn_blocking(agent::sandbox::shutdown).await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn args_parse_modes_and_flags() {
        let s = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let opts = parse_args_from(&s(&[
            "--headless", "--json", "--grant", "gpu:torch", "--grant=repl", "--topic", "lab",
        ]))
        .unwrap();
        assert!(opts.headless && opts.json);
        assert_eq!(opts.grants, vec!["gpu:torch", "repl"]);
        assert_eq!(opts.topic.as_deref(), Some("lab"));

        let opts = parse_args_from(&s(&[])).unwrap();
        assert!(!opts.headless && !opts.json && opts.grants.is_empty());
        assert!(parse_args_from(&s(&["--nope"])).is_err());
        assert!(parse_args_from(&s(&["--grant"])).is_err());
    }

    #[test]
    fn answers_follow_the_tui_semantics() {
        assert!(matches!(parse_answer("y", false), Some(PermissionAnswer::Once)));
        assert!(matches!(parse_answer("Y", false), Some(PermissionAnswer::Once)));
        assert!(matches!(parse_answer("n", true), Some(PermissionAnswer::Deny)));
        assert!(matches!(parse_answer("", true), Some(PermissionAnswer::Deny)));
        // "always" only works when the tier allows a standing grant.
        assert!(matches!(
            parse_answer("always", true),
            Some(PermissionAnswer::Standing)
        ));
        assert!(parse_answer("always", false).is_none());
        assert!(parse_answer("maybe", true).is_none());
    }

    #[test]
    fn messages_render_as_one_line_each() {
        let msg = |kind, content: &str| llung_core::network::message::ChatMessage {
            id: "i".into(),
            topic: "t".into(),
            parent_id: None,
            sender_id: "12D3Koo".into(),
            sender_name: "alice".into(),
            content: content.into(),
            timestamp: 0,
            kind,
            attachment: None,
        };
        assert_eq!(
            format_message(&msg(MessageKind::Human, "hi")),
            "alice: hi"
        );
        assert_eq!(
            format_message(&msg(MessageKind::System, "note")),
            "[system] note"
        );
        assert_eq!(
            format_message(&msg(
                MessageKind::ToolResponse {
                    tool_name: "bash".into(),
                    result_summary: String::new(),
                    error: true
                },
                "boom"
            )),
            "[tool error] bash: boom"
        );
        // Agent-internal notes render as nothing.
        assert_eq!(format_message(&msg(MessageKind::Notes, "x")), "");
    }

    #[test]
    fn json_mode_serializes_every_event_variant() {
        // The --json contract: every event must serialize (scripts parse it).
        let events = vec![
            ClientEvent::Notice("n".into()),
            ClientEvent::Repaint,
            ClientEvent::StatusDirty,
            ClientEvent::HistoryMerged { new_count: 1 },
            ClientEvent::ImageCached { cid: "c".into() },
            ClientEvent::PeerRenamed {
                being_id: "b".into(),
                name: "n".into(),
            },
            ClientEvent::TopicJoined { topic: "t".into() },
            ClientEvent::DirectMessage {
                sender_id: "s".into(),
                name: "[DM] n".into(),
                text: "hi".into(),
            },
        ];
        for ev in events {
            let v = serde_json::to_value(&ev).expect("serializable");
            assert!(v.is_object() || v.is_string());
        }
    }
}
