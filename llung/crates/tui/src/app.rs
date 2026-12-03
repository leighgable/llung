use crate::avatar::{decode_attachment, decode_avatar_hex, fallback_avatar, render_avatar};
use crate::prefix_text::PrefixText;
use crate::registration_panel::RegistrationPanel;
use crate::{chat_panel::ChatPanel, taffy_ui::TaffyUi};
use agent::config::AgentConfig;
use agent::history::HistoryCompressor;
use agent::interface::OpenAiCompatible;
use agent::AgentLoopContext;

const SPAWN_USAGE: &str = "Usage: /agent spawn <name> [backend=llamacpp|lemonade|kimi|kimi-coding|anthropic] [model=<id>] [thinking=low|medium|high]";

/// How a local agent was spawned, remembered in the account DB
/// (`agent_spawns`) so it can be resumed with the same identity.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default)]
struct SpawnSpec {
    /// `/agent spawn` options: backend=, model=, thinking=.
    terms: Vec<String>,
    /// Topics it answers on; the first is its home.
    topics: Vec<String>,
}

/// The remembered spawn of agent `name`, if any.
fn stored_spawn(db: &Database, name: &str) -> Option<SpawnSpec> {
    db.agent_spawn_load_all()
        .ok()?
        .into_iter()
        .find(|(n, _, _)| n == name)
        .and_then(|(_, _, spec)| serde_json::from_str(&spec).ok())
}
use core::option::Option::None;
use crossterm::{
    ExecutableCommand,
    event::{Event, KeyCode, KeyEventKind, KeyModifiers},
};
use libp2p::{PeerId, gossipsub::IdentTopic};
use llung_core::protocol::invite::InvitePayload;
use llung_core::utils::generate_cid_from_bytes;
use llung_core::{
    app::LlungApp,
    config::CoreConfig,
    identity::{
        being::{Being, BeingKind, PresenceMessage, create_local_being},
        crypto::encrypt_to_public_key,
        machine::MachineIdentity,
    },
    network::{
        NetworkCommand, NetworkEvent,
        message::{Attachment, AttachmentKind, ChatMessage, MessageKind},
    },
    storage::{dag::ChatDag, db::Database},
};
use ratatui::{
    Terminal,
    backend::CrosstermBackend,
    layout::Rect,
};
use serde_json;

use crate::settings::Settings;
use crate::theme::watch::ThemeWatcher;
use crate::theme::{Role, Theme};
use crate::tool_panel::ToolBlock;

/// Theme state resolved in `main` before the TUI starts.
pub struct ThemeStartup {
    pub theme: Theme,
    /// The selection that produced `theme` (name, pair or path).
    pub selection: String,
    pub settings: Settings,
    /// Messages to show once the chat is up (e.g. a bad saved theme).
    pub notices: Vec<String>,
}
use std::collections::HashMap;
use std::error::Error;
use std::io;
use std::result::Result;
// use taffy::{Dimension, Display, FlexDirection, NodeId, Size, TaffyTree};
use tokio::{sync::mpsc, time::Duration};

#[derive(Clone, Copy, PartialEq)]
pub enum AppScreen {
    Splash,
    Registration,
    Chat,
    // ProfilePicker,
}

#[derive(Clone, Copy, PartialEq)]
pub enum SidebarMode {
    Hidden,
    Peers,
    Chats,
    Media,
}

#[derive(Clone)]
pub struct PeerInfo {
    pub name: String,
    pub avatar_cid: Option<String>,
    pub avatar: Option<crate::avatar::AvatarThumbnail>,
    /// X25519 key learned from presence; required to encrypt DMs to them.
    pub enc_public_key: Option<[u8; 32]>,
}

/// Masked buffer for `/key set <provider>` (see `App::key_entry`).
struct KeyEntryState {
    provider: String,
    buffer: String,
}

pub struct App {
    terminal: Terminal<CrosstermBackend<io::Stdout>>,
    config: CoreConfig,
    machine: MachineIdentity,
    // Created lazily, once an account exists and the network starts.
    cmd_tx: Option<mpsc::Sender<NetworkCommand>>,
    my_name: String,

    taffy_ui: TaffyUi,
    theme: Theme,
    /// Selection behind `theme`, as the user wrote it (`/theme` shows it,
    /// `/theme reload` re-resolves it).
    theme_selection: String,
    theme_watch: ThemeWatcher,
    settings: Settings,
    /// System messages queued until the chat screen exists.
    pending_notices: Vec<String>,

    // Content
    screen: AppScreen,
    chat_panel: ChatPanel,
    registration: RegistrationPanel,
    input_text: String,
    /// The chat input line: cursor-based editing + history recall.
    input: crate::input::InputLine,
    last_size: (u16, u16),

    sidebar_mode: SidebarMode,
    peers: Vec<String>,
    chats: Vec<String>,
    media: Vec<String>,
    current_topic: String,

    peer_id: String,
    known_peers: HashMap<String, PeerInfo>,
    /// Local agents spawned via `/agent spawn`: name -> the command
    /// channel of the agent's own network stack. Everything else about
    /// an agent (being_id, avatar, presence) lives in `known_peers`,
    /// same as any remote peer — this is the only peer-specific extra.
    agent_cmd_txs: HashMap<String, mpsc::Sender<NetworkCommand>>,
    /// `/grant` commands into each local agent's orchestrator loop.
    agent_grant_txs: HashMap<String, mpsc::Sender<agent::AgentCommand>>,
    /// What each local agent is doing (shared with its loop): `/status`
    /// and the status row read it, even while the loop is mid-turn.
    agent_status: HashMap<String, agent::status::StatusHandle>,
    /// A permission prompt awaiting the operator's y/Y/n (see
    /// `agent::permissions::PermissionRequest`). While set, keys are
    /// intercepted by `handle_chat_key` before any editing.
    pending_perm: Option<agent::permissions::PermissionRequest>,
    /// Prompts waiting behind `pending_perm` (concurrent agents).
    perm_queue: std::collections::VecDeque<agent::permissions::PermissionRequest>,
    /// Masked key-entry mode (`/key set <provider>`): typed characters
    /// go into the key buffer instead of the chat input; Enter stores
    /// into the login keyring (gnome-keyring), Esc cancels.
    key_entry: Option<KeyEntryState>,
    /// Set when an external process may have scribbled on the terminal
    /// (polkit/systemd password prompts for sandboxed tool runs): the
    /// next frame is preceded by a full clear + repaint.
    repaint: bool,
    /// Our account's being_id — presence from the SAME being on a
    /// different machine is one of our other devices; dial it so the
    /// history-exchange protocol can sync the account across devices.
    self_being_id: String,
    /// Device addresses already dialed (dedup for presence redials).
    dialed_self_addrs: std::collections::HashSet<String>,
    /// Machines already mesh-dialed (general peers, not own devices).
    mesh_dialed: std::collections::HashSet<String>,
    /// Image cids already requested from the relays (dedup set).
    pending_image_fetches: std::collections::HashSet<String>,
    /// Relay-fetch completions: (cid, Some((mime, bytes)) | None).
    image_result_tx: mpsc::Sender<(String, Option<(String, Vec<u8>)>)>,
    /// Receiver half of `image_result_tx`; drained in `run`.
    image_result_rx: Option<mpsc::Receiver<(String, Option<(String, Vec<u8>)>)>>,
    /// Per-topic focus in the chat DAG: the message whose ancestor chain
    /// fills the panel (the "current branch"). Follows live messages
    /// that extend the chain; `/branch` moves it; the entry is created
    /// lazily by the first view render (following the topic's tip).
    branch_cursors: HashMap<String, String>,
    /// Sender half of the local agents' streaming channel; created in
    /// `run`, cloned into every spawned agent.
    stream_tx: Option<mpsc::Sender<agent::AgentStream>>,
    /// Sender half of the app-wide permission channel; cloned into
    /// every spawned agent. Requests arrive on the receiver in `run`.
    perm_tx: Option<mpsc::Sender<agent::permissions::PermissionRequest>>,
    /// The status row under the input (topic, agents, context length),
    /// recomputed when something relevant changes. `draw` has no DB
    /// access, so it is computed here, not in the render path.
    status_line: String,
    /// Pi-style completion picker: backend/model/thinking pickers for
    /// `/agent spawn`, fuzzy files for `@…` mentions and `/attach`.
    /// Purely derived from the input buffer on every keystroke (`draw`
    /// only reads it); the Taffy popup node above the input grows while
    /// this is `Some`.
    completion: Option<crate::completion::Completion>,
    /// Buffer text as of the last Esc-dismissal: the picker stays hidden
    /// while the buffer is byte-identical, so a second Esc reaches the
    /// app's quit handler instead of reopening the picker.
    completion_dismissed_for: String,
    /// In-memory chat DAG, built once then kept fresh with `dag_insert`
    /// as messages arrive. Replaces the old `db.load_dag()` that rescanned
    /// the entire messages table on every keystroke/message — the source
    /// of the research-scale lag.
    dag: Option<ChatDag>,
    /// Linearized ids of the focused branch (the full context chain) —
    /// cheap string handles. The panel only materializes a trailing
    /// window of these; scroll-up pages older ones in.
    view_ids: Vec<String>,
    /// Index into `view_ids` of the first message currently rendered: the
    /// top of the loaded window. `0` means the whole branch is loaded.
    view_start: usize,
}

impl App {
    pub fn new(
        terminal: Terminal<CrosstermBackend<io::Stdout>>,
        config: CoreConfig,
        machine: MachineIdentity,
        theme: ThemeStartup,
    ) -> Self {
        let size = terminal
            .size()
            .unwrap_or(ratatui::layout::Size::new(80, 24));
        let sidebar_mode = SidebarMode::Hidden;
        let (image_tx, image_rx) = mpsc::channel::<(String, Option<(String, Vec<u8>)>)>(32);

        Self {
            terminal,
            config,
            machine: machine.clone(),
            cmd_tx: None,
            my_name: String::new(),
            taffy_ui: TaffyUi::new_chat_layout(size.width, size.height, false),
            theme_watch: ThemeWatcher::new(theme.theme.source.as_deref()),
            theme: theme.theme,
            theme_selection: theme.selection,
            settings: theme.settings,
            pending_notices: theme.notices,
            screen: AppScreen::Splash,
            chat_panel: ChatPanel::new(String::new()),
            registration: RegistrationPanel::new(),
            input_text: String::new(),
            input: crate::input::InputLine::new(),
            last_size: (0, 0),
            sidebar_mode: sidebar_mode,
            peers: Vec::new(),
            chats: vec!["introductions".to_string()],
            media: Vec::new(),
            current_topic: "introductions".to_string(),
            peer_id: machine.peer_id.to_base58(),
            known_peers: HashMap::new(),
            agent_cmd_txs: HashMap::new(),
            agent_grant_txs: HashMap::new(),
            agent_status: HashMap::new(),
            pending_perm: None,
            perm_queue: std::collections::VecDeque::new(),
            key_entry: None,
            repaint: false,
            self_being_id: String::new(),
            dialed_self_addrs: std::collections::HashSet::new(),
            mesh_dialed: std::collections::HashSet::new(),
            pending_image_fetches: std::collections::HashSet::new(),
            image_result_tx: image_tx,
            image_result_rx: Some(image_rx),
            branch_cursors: HashMap::new(),
            stream_tx: None,
            perm_tx: None,
            status_line: String::new(),
            completion: None,
            completion_dismissed_for: String::new(),
            dag: None,
            view_ids: Vec::new(),
            view_start: 0,
        }
    }

    /// Messages materialized in the panel on a fresh branch render — the
    /// ring-buffer window. Older messages page in on scroll-up.
    const VIEW_WINDOW: usize = 200;
    /// Messages added per scroll-up page.
    const VIEW_PAGE: usize = 200;
    /// Hard cap on live-appended blocks before the window is retrimmed,
    /// so a long research session never rewraps thousands of messages.
    const MAX_PANEL: usize = 400;

    /// Lazily build and cache the global chat DAG. After the first load
    /// it is kept current by `dag_insert`, so hot paths never rescan.
    fn ensure_dag(&mut self, db: &Database) {
        if self.dag.is_none() {
            self.dag = Some(db.load_dag().unwrap_or_default());
        }
    }

    /// Fold a newly saved/received message into the cached DAG. Idempotent
    /// (re-delivered ids are ignored, matching the DB's INSERT OR IGNORE).
    /// A no-op until the DAG is first built — the message is already in
    /// the DB, so the next `ensure_dag` picks it up.
    fn dag_insert(&mut self, msg: &ChatMessage) {
        if let Some(dag) = self.dag.as_mut() {
            if !dag.nodes.contains_key(&msg.id) {
                dag.insert(msg.clone());
            }
        }
    }

    /// True when the cached DAG already holds this message id.
    fn dag_has(&self, id: &str) -> bool {
        self.dag.as_ref().is_some_and(|d| d.nodes.contains_key(id))
    }

    /// Re-derive the completion picker from the input buffer. Selection
    /// survives a recompute while the same token is still being
    /// completed (typing a filter fragment must not reset the cursor).
    fn refresh_completion(&mut self) {
        let prev = self.completion.take();
        let mut next = crate::completion::for_input(
            &self.input.text,
            self.input.cursor,
            &self.completion_dismissed_for,
        );
        if let (Some(p), Some(n)) = (&prev, &mut next)
            && p.title == n.title
            && p.replace_start == n.replace_start
        {
            n.selected = p.selected.min(n.items.len().saturating_sub(1));
        }
        self.completion = next;
    }

    /// Substitute the selected item into the input. Directories and
    /// bare keys (`backend=`) keep the picker open to complete the next
    /// level; finished values close it until the buffer changes again.
    fn accept_completion(&mut self, item: &crate::completion::Item) {
        let Some(comp) = self.completion.take() else {
            return;
        };
        let replace = item.replace.clone();
        let keep_open = item.keep_open;
        self.input
            .text
            .replace_range(comp.replace_start..comp.replace_end, &replace);
        self.input.cursor = comp.replace_start + replace.len();
        self.completion_dismissed_for = if keep_open {
            String::new()
        } else {
            self.input.text.clone()
        };
        self.refresh_completion();
    }

    /// Recompute the status row: current topic, local agents, and the
    /// context an agent would read on the focused branch — the
    /// budgeted summary-tree view, not the raw chat bytes. The size is
    /// a deterministic dry-run with the rule-based summarizer (no model
    /// calls); the agent's own summaries differ in wording, not in
    /// shape or budget.
    fn update_status_line(&mut self, db: &Database) {
        const CONTEXT_BUDGET: usize = agent::history::DEFAULT_CONTEXT_BUDGET;
        self.ensure_dag(db);
        let topic = self.current_topic.clone();
        let ctx = {
            let dag = self.dag.as_ref().expect("ensured");
            self.branch_cursors
                .get(&topic)
                .cloned()
                .or_else(|| dag.tip_of(&topic))
                .map(|focus| {
                    let view = dag.context_chain(&focus);
                    let messages: Vec<llung_core::network::message::ChatMessage> =
                        view.iter().map(|m| (*m).clone()).collect();
                    (view.len(), compressed_view_bytes(&messages, CONTEXT_BUDGET))
                })
        };
        // Agents are appended live at draw time (`agents_status`).
        let mut left = format!("#{}", self.current_topic);
        left.push_str(&match ctx {
            Some((0, _)) | None => " · ctx empty".to_string(),
            Some((n, Some(bytes))) => {
                format!(" · ctx {n} msgs · view {}/{}", human_len(bytes), human_len(CONTEXT_BUDGET))
            }
            Some((n, None)) => format!(" · ctx {n} msgs"),
        });
        self.status_line = left;
    }

    pub async fn run(&mut self, db: &mut Database) -> Result<(), Box<dyn std::error::Error>> {
        let (term_tx, mut term_rx) = mpsc::channel::<Event>(32);
        crate::events::spawn_terminal_reader(term_tx);

        // The network only exists once an account does.
        let mut event_rx: Option<mpsc::Receiver<NetworkEvent>> = None;
        let mut tick = tokio::time::interval(Duration::from_millis(50));

        // Local agents stream their in-progress replies here; the
        // complete message still arrives over gossipsub afterwards.
        let (stream_tx, mut stream_rx) = mpsc::channel::<agent::AgentStream>(256);
        self.stream_tx = Some(stream_tx);

        // App-wide permission prompt channel: every spawned agent sends
        // `PermissionRequest`s here; the loop below queues them into
        // `pending_perm` (one prompt at a time on screen).
        let (perm_tx, mut perm_rx) = mpsc::channel::<agent::permissions::PermissionRequest>(32);
        self.perm_tx = Some(perm_tx);

        // ── Splash: show a frame, then resolve the account ──
        self.draw()?;
        match db.load_being()? {
            Some(being) => {
                self.setup_identity(&being);
                event_rx = Some(self.start_network(being).await?);
                self.screen = AppScreen::Chat;
                self.render_topic_view(db);
                // Agents with watches or unanswered messages come back
                // on their own.
                self.resume_agents(db).await;
            }
            None => {
                self.screen = AppScreen::Registration;
            }
        }

        loop {
            tokio::select! {
                Some(ev) = term_rx.recv() => {
                    if let Event::Key(key) = ev {
                        if key.kind != KeyEventKind::Press {
                            continue;
                        }
                        match self.screen {
                            AppScreen::Splash => {}
                            AppScreen::Registration => {
                                if let Some(result) = self.registration.handle_key(key.code) {
                                    let avatar = if result.avatar.is_empty() {
                                        None
                                    } else {
                                        Some(result.avatar.as_str())
                                    };
                                    match create_local_being(db, result.name, avatar, BeingKind::Human) {
                                        Ok(being) => {
                                            self.setup_identity(&being);
                                            match self.start_network(being).await {
                                                Ok(rx) => {
                                                    event_rx = Some(rx);
                                                    self.screen = AppScreen::Chat;
                                                    self.render_topic_view(db);
                                                }
                                                Err(e) => {
                                                    self.registration.error_message =
                                                        Some(format!("Network failed to start: {e}"));
                                                }
                                            }
                                        }
                                        Err(e) => {
                                            self.registration.error_message =
                                                Some(format!("Registration failed: {e}"));
                                        }
                                    }
                                }
                            }
                            AppScreen::Chat => {
                                self.handle_chat_key(key, db).await?;
                            }
                        }
                    }
                }
                // Disabled until the network registration complete
                Some(net_ev) = async {
                    match event_rx.as_mut() {
                        Some(rx) => rx.recv().await,
                        None => std::future::pending().await,
                    }
                } => {
                    self.handle_network_event(net_ev, db);
                }
                Some(stream_ev) = stream_rx.recv() => {
                    self.handle_agent_stream(stream_ev);
                }
                Some(req) = perm_rx.recv() => {
                    self.queue_permission(req);
                }
                Some((cid, result)) = async {
                    match self.image_result_rx.as_mut() {
                        Some(rx) => rx.recv().await,
                        None => std::future::pending().await,
                    }
                } => {
                    self.handle_image_result(db, cid, result);
                }
                _ = tick.tick() => {
                    // Animate braille spinners on running tool panels.
                    // The frame counter always advances (it's free); the
                    // layout cache is only dropped while something is
                    // actually spinning, so idle ticks cost nothing.
                    crate::spinner::tick();
                    self.expire_permission();
                    if self.chat_panel.has_running_tools() || self.chat_panel.has_spinning_streams()
                    {
                        self.chat_panel.invalidate();
                    }
                }
            };
            self.poll_theme_file();
            if self.screen == AppScreen::Chat && !self.pending_notices.is_empty() {
                for notice in std::mem::take(&mut self.pending_notices) {
                    self.system(notice);
                }
            }
            self.load_missing_avatars(db);
            if self.repaint {
                // External auth prompts (polkit/systemd) write straight
                // to the terminal; ratatui's diff would keep their
                // residue. Clear + reset the back buffer: next draw
                // repaints every cell.
                self.force_full_repaint();
                self.repaint = false;
            }
            self.draw()?;
        }
    }

    /// Clear the screen and reset ratatui's back buffer so the next draw
    /// repaints every cell.
    ///
    /// NOT `Terminal::clear()`: that snapshots the cursor with
    /// `crossterm::cursor::position()`, which needs crossterm's global
    /// input-reader lock within 2 s — and the `EventStream` thread in
    /// `events.rs` holds that lock while it blocks waiting for input.
    /// Unless a key arrives in time, the query fails with "The cursor
    /// position could not be read within a normal duration" and the
    /// error used to exit the app. Resizing a Fullscreen viewport to its
    /// current size clears the screen and resets the back buffer without
    /// any terminal query. Failure here is cosmetic, so it's only logged.
    fn force_full_repaint(&mut self) {
        let result = self
            .terminal
            .size()
            .and_then(|size| self.terminal.resize(size.into()));
        if let Err(e) = result {
            tracing::warn!("full repaint failed: {e}");
        }
    }

    /// Adopt an account into the UI (chat panel title, own peer entry).
    fn setup_identity(&mut self, being: &Being) {
        self.my_name = being.human_name.clone();
        self.self_being_id = being.being_id.clone();
        self.chat_panel = ChatPanel::new(being.human_name.clone());
        self.known_peers.insert(
            self.peer_id.clone(),
            PeerInfo {
                name: being.human_name.clone(),
                avatar_cid: being.avatar_cid.clone(),
                avatar: None, // lazy loaded
                enc_public_key: None,
            },
        );
    }

    /// Resolve a peer query (exact name, case-insensitive, or a peer-id
    /// prefix of at least 4 characters) to a PeerId. Self is excluded.
    fn resolve_peer(&self, query: &str) -> std::result::Result<PeerId, String> {
        let q = query.trim();
        if q.is_empty() {
            return Err("empty peer name".into());
        }

        let mut matches: Vec<&String> = self
            .known_peers
            .iter()
            .filter(|(id, info)| *id != &self.peer_id && info.name.eq_ignore_ascii_case(q))
            .map(|(id, _)| id)
            .collect();

        if matches.is_empty() && q.len() >= 4 {
            matches = self
                .known_peers
                .iter()
                .filter(|(id, _)| *id != &self.peer_id && id.starts_with(q))
                .map(|(id, _)| id)
                .collect();
        }

        match matches.len() {
            0 => Err(format!("unknown peer '{q}' — see /peers for who is online")),
            1 => matches[0]
                .parse::<PeerId>()
                .map_err(|e| format!("'{q}' is not a valid peer id: {e}")),
            _ => Err(format!(
                "'{q}' is ambiguous — it matches: {}",
                matches
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        }
    }

    /// Start the network core now that a Being exists.
    async fn start_network(
        &mut self,
        being: Being,
    ) -> Result<mpsc::Receiver<NetworkEvent>, Box<dyn std::error::Error>> {
        let (llung_app, event_rx) =
            LlungApp::init(self.config.clone(), self.machine.clone(), being).await?;
        self.cmd_tx = Some(llung_app.command_tx());
        if !llung_app.dns_available {
            self.pending_notices.push(
                "No DNS (offline?): local peers only. Restart llung after reconnecting \
                 to reach peers by DNS name."
                    .into(),
            );
        }
        Ok(event_rx)
    }

    /// Join a topic: track it in the chats sidebar, switch to it, and
    /// subscribe the network. Idempotent — safe to call on every invite.
    fn join_topic(&mut self, topic_id: &str) {
        if !self.chats.iter().any(|t| t == topic_id) {
            self.chats.push(topic_id.to_string());
        }
        self.current_topic = topic_id.to_string();
        if let Some(tx) = &self.cmd_tx {
            let _ = tx.try_send(NetworkCommand::SubscribeTopic {
                topic: IdentTopic::new(topic_id),
            });
        }
    }

    /// Rebuild the chat panel from the DAG: the ancestor chain of the
    /// focused message IS the current branch. Called at startup, on
    /// topic switches, and after every `/branch` move. When the focus
    /// is not the topic's tip, an indicator line marks the fork point.
    fn render_topic_view(&mut self, db: &Database) {
        self.ensure_dag(db);
        let topic = self.current_topic.clone();
        // Resolve focus and the full linear id list of its branch (cheap
        // string handles), dropping the DAG borrow before any mutation.
        let resolved = {
            let dag = self.dag.as_ref().expect("ensured");
            self.branch_cursors
                .get(&topic)
                .cloned()
                .or_else(|| dag.tip_of(&topic))
                .map(|focus| {
                    // The view is the same context chain agents read: the
                    // branch, with parallel agent/tool chatter folded in;
                    // explicit forks (human children off chain) stay out.
                    let ids: Vec<String> =
                        dag.context_chain(&focus).iter().map(|m| m.id.clone()).collect();
                    (focus, ids)
                })
        };
        let Some((focus, ids)) = resolved else {
            self.chat_panel.clear();
            self.view_ids.clear();
            self.view_start = 0;
            self.update_status_line(db);
            return;
        };
        self.branch_cursors.insert(topic, focus);
        self.view_ids = ids;
        // Ring buffer: only the trailing window is materialized; older
        // messages page in on scroll-up (see `load_older`).
        self.view_start = self.view_ids.len().saturating_sub(Self::VIEW_WINDOW);
        self.render_window(db, None);
        self.chat_panel.jump_to_bottom();
    }

    /// Materialize `view_ids[view_start..]` into the panel from the cached
    /// DAG. `pin_at` (a `view_ids` index) keeps that message at the top of
    /// the viewport after an older page loads; `None` leaves the scroll
    /// position to the caller.
    fn render_window(&mut self, db: &Database, pin_at: Option<usize>) {
        self.ensure_dag(db);
        let topic = self.current_topic.clone();
        let Some(focus) = self.branch_cursors.get(&topic).cloned() else {
            self.chat_panel.clear();
            return;
        };
        let start = self.view_start;
        // Snapshot the window into owned messages so the DAG borrow ends
        // before render_message_line (which needs &mut self).
        let (window, off_tip, options_len, focus_pos) = {
            let dag = self.dag.as_ref().expect("dag loaded");
            let off_tip = dag.tip_of(&topic).as_deref() != Some(focus.as_str());
            let options_len = dag.branch_options(&focus).len();
            let focus_pos = self.view_ids.iter().position(|id| *id == focus);
            let window: Vec<ChatMessage> = self.view_ids[start..]
                .iter()
                .filter_map(|id| dag.nodes.get(id).map(|n| n.message.clone()))
                .collect();
            (window, off_tip, options_len, focus_pos)
        };

        self.chat_panel.clear();
        if start > 0 {
            self.chat_panel.push(
                "system".into(),
                "system".into(),
                format!("↑ {start} earlier messages — scroll up to load"),
                None,
                None,
            );
        }
        let mut pin_panel_index: Option<usize> = None;
        for (offset, msg) in window.iter().enumerate() {
            let i = start + offset;
            if pin_at == Some(i) {
                pin_panel_index = Some(self.chat_panel.message_count());
            }
            if off_tip && focus_pos == Some(i) {
                let sib = if options_len > 1 {
                    format!(" · {} sibling branches", options_len - 1)
                } else {
                    String::new()
                };
                self.chat_panel.push(
                    "system".into(),
                    "system".into(),
                    format!(
                        "⎇ on a branch{sib} — Enter forks here · \
                         /branch up/down/next/prev · /branch tip for the newest"
                    ),
                    None,
                    None,
                );
            }
            self.render_message_line(msg, db);
        }
        if let Some(idx) = pin_panel_index {
            self.chat_panel.pin_to(idx);
        }
        self.update_status_line(db);
    }

    /// Scroll-up reached the top with older history above: page in the
    /// previous `VIEW_PAGE` messages, pinning the viewport so it does not
    /// jump to the bottom.
    fn load_older(&mut self, db: &Database) {
        if self.view_start == 0 {
            return;
        }
        let pin_at = self.view_start;
        self.view_start = self.view_start.saturating_sub(Self::VIEW_PAGE);
        self.render_window(db, Some(pin_at));
    }

    /// After live appends, if the panel grew past `MAX_PANEL`, retrim to
    /// the trailing window so rewrap never churns thousands of messages.
    /// Skipped mid-stream (clearing would drop an in-progress reply).
    fn retrim_window_if_needed(&mut self, db: &Database) {
        if self.chat_panel.message_count() <= Self::MAX_PANEL {
            return;
        }
        if self.chat_panel.has_spinning_streams() || self.chat_panel.has_running_tools() {
            return;
        }
        self.view_start = self.view_ids.len().saturating_sub(Self::VIEW_WINDOW);
        self.render_window(db, None);
        self.chat_panel.jump_to_bottom();
    }

    /// `/branch` — navigate and fork the chat tree. The tree itself is
    /// the per-topic subgraph of the message DAG (already persisted);
    /// this command only moves the view focus:
    ///
    ///   /branch            where am I?
    ///   /branch <n>        focus the message n-back on this branch;
    ///                      Enter then forks at it
    ///   /branch up         focus the parent message
    ///   /branch down       focus the greatest child (toward a tip)
    ///   /branch next|prev  switch to a sibling branch at the same fork
    ///   /branch tip        release the focus; follow the newest branch
    fn handle_branch_command(&mut self, args: &str, db: &Database) {
        let Ok(dag) = db.load_dag() else {
            self.chat_panel.push(
                "system".into(), "system".into(),
                "branch: failed to load chat history".into(),
                None, None,
            );
            return;
        };
        let topic = self.current_topic.clone();
        let focus = self
            .branch_cursors
            .get(&topic)
            .cloned()
            .or_else(|| dag.tip_of(&topic));

        match args.trim() {
            "" => {
                let Some(f) = focus else {
                    self.chat_panel.push(
                        "system".into(), "system".into(),
                        format!("branch: no history in #{topic}"),
                        None, None,
                    );
                    return;
                };
                let view = dag.context_chain(&f);
                let n = view.len();
                let options = dag.branch_options(&f);
                let sib = if options.len() > 1 {
                    format!(" · {} branches at this fork", options.len())
                } else {
                    String::new()
                };
                let newest = if dag.tip_of(&topic).as_deref() == Some(f.as_str()) {
                    ""
                } else {
                    " · NOT the newest branch"
                };
                let preview: String = dag.nodes.get(&f).map(|node| {
                    let c: String = node
                        .message
                        .content
                        .chars()
                        .filter(|c| *c != '\n')
                        .take(40)
                        .collect();
                    format!(" — at: \"{c}\"")
                })
                .unwrap_or_default();
                self.chat_panel.push(
                    "system".into(), "system".into(),
                    format!("⎇ {n} message{s} up from the root{sib}{newest}{preview}",
                            s = if n == 1 { "" } else { "s" }),
                    None, None,
                );
            }
            "tip" => {
                self.branch_cursors.remove(&topic);
                self.render_topic_view(db);
            }
            "up" => {
                let parent = focus
                    .as_ref()
                    .and_then(|f| dag.nodes.get(f))
                    .and_then(|n| n.message.parent_id.clone());
                self.branch_move(db, parent, "already at the root message");
            }
            "down" => {
                // The most recent child (timestamp, then hash as the
                // deterministic tie-break): drifts back toward the live
                // end of the conversation after an `up`.
                let child = focus.as_ref().and_then(|f| {
                    dag.nodes.get(f).map(|n| {
                        n.children
                            .iter()
                            .filter(|c| dag.nodes[*c].message.topic == topic)
                            .max_by_key(|c| {
                                (
                                    dag.nodes[*c].message.timestamp,
                                    dag.nodes[*c].hash,
                                    (*c).clone(),
                                )
                            })
                            .cloned()
                    })
                });
                self.branch_move(db, child.flatten(), "already at the end of this branch");
            }
            "next" | "prev" => {
                let Some(f) = focus else {
                    self.chat_panel.push(
                        "system".into(), "system".into(),
                        "branch: no history in this topic".into(),
                        None, None,
                    );
                    return;
                };
                let options = dag.branch_options(&f);
                let Some(idx) = options.iter().position(|o| o == &f) else {
                    return;
                };
                let delta = if args.trim() == "next" { 1isize } else { -1 };
                let new_idx = idx as isize + delta;
                if new_idx < 0 || new_idx as usize >= options.len() {
                    self.chat_panel.push(
                        "system".into(), "system".into(),
                        format!(
                            "branch: no {} sibling ({} branches at this fork)",
                            args.trim(),
                            options.len()
                        ),
                        None, None,
                    );
                    return;
                }
                let target = options[new_idx as usize].clone();
                self.branch_move(db, Some(target), "unreachable");
            }
            other => match other.parse::<usize>() {
                Ok(n) => {
                    let Some(f) = focus else {
                        self.chat_panel.push(
                            "system".into(), "system".into(),
                            "branch: no history in this topic".into(),
                            None, None,
                        );
                        return;
                    };
                    // Count back over the rendered view (what you see),
                    // not the bare ancestor chain.
                    let view = dag.context_chain(&f);
                    if n >= view.len() {
                        self.chat_panel.push(
                            "system".into(), "system".into(),
                            format!("branch: only {} message{s} in this view",
                                    view.len(),
                                    s = if view.len() == 1 { "" } else { "s" }),
                            None, None,
                        );
                        return;
                    }
                    let target = view[view.len() - 1 - n].id.clone();
                    self.branch_move(db, Some(target), "unreachable");
                }
                Err(_) => {
                    self.chat_panel.push(
                        "system".into(), "system".into(),
                        "Usage: /branch [n|up|down|next|prev|tip]".into(),
                        None, None,
                    );
                }
            },
        }
    }

    /// Move the branch focus and re-render; `None` means the move was
    /// invalid (`err` tells the user why).
    fn branch_move(&mut self, db: &Database, new_focus: Option<String>, err: &str) {
        if let Some(f) = new_focus {
            self.branch_cursors
                .insert(self.current_topic.clone(), f);
            self.render_topic_view(db);
        } else {
            self.chat_panel.push(
                "system".into(), "system".into(),
                format!("branch: {err}"),
                None, None,
            );
        }
    }

    fn load_missing_avatars(&mut self, db: &Database) {
        let mut loaded: Vec<(String, crate::avatar::AvatarThumbnail)> = Vec::new();
        let mut missing: Vec<String> = Vec::new();
        for (id, info) in self.known_peers.iter_mut() {
            if info.avatar.is_some() || info.avatar_cid.is_none() {
                continue;
            }
            let cid = info.avatar_cid.as_ref().unwrap();
            if let Ok(Some(bytes)) = db.get_avatar_cache(cid) {
                if let Some(thumb) = decode_avatar_hex(&bytes, 4) {
                    info.avatar = Some(thumb.clone());
                    loaded.push((id.clone(), thumb));
                }
            } else {
                // Not local: ask the relay cache (after the borrow ends).
                missing.push(cid.clone());
            }
        }
        for cid in missing {
            self.fetch_image_from_relays(&cid);
        }
        // Avatars often arrive after the messages did; retro-attach them.
        for (id, thumb) in loaded {
            self.chat_panel.update_peer_avatar(&id, &thumb);
        }
    }

    /// Fire a `GetImage` at the relays unless one is already inflight
    /// for this cid. Results are handled where `image_result_rx` is
    /// drained (see `run`).
    fn fetch_image_from_relays(&mut self, cid: &str) {
        if !self.pending_image_fetches.insert(cid.to_string()) {
            return;
        }
        let Some(tx) = &self.cmd_tx else {
            return;
        };
        let (respond, rx) = tokio::sync::oneshot::channel();
        let cid_owned = cid.to_string();
        let result_tx = self.image_result_tx.clone();
        // Send the command, then forward the result (or timeout) onto the
        // app-wide result channel so the main loop can cache + redraw.
        let tx = tx.clone();
        tokio::spawn(async move {
            let _ = tx
                .send(llung_core::network::command::NetworkCommand::GetImage {
                    cid: cid_owned.clone(),
                    responder: respond,
                })
                .await;
            let result = tokio::time::timeout(std::time::Duration::from_secs(35), rx)
                .await
                .ok()
                .and_then(|r| r.ok())
                .flatten();
            let _ = result_tx.send((cid_owned, result)).await;
        });
    }

    /// Cache a relay-fetched image locally; `load_missing_avatars`
    /// re-attaches thumbnails to the right peers by cid, and the panel
    /// redraw picks up message attachments from the same cache.
    fn on_image_fetched(&mut self, db: &Database, cid: &str, data: &[u8]) {
        if db.save_avatar_cache(cid, data).is_err() {
            return;
        }
        self.load_missing_avatars(db);
        self.chat_panel.invalidate();
    }

    async fn handle_chat_key(
        &mut self,
        key: crossterm::event::KeyEvent,
        db: &Database,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        // Key-entry mode owns the keyboard: typed characters build the
        // (hidden) key buffer instead of the chat input.
        if self.key_entry.is_some() {
            return self.handle_key_entry(key).await;
        }

        // A pending permission prompt owns the keyboard until it is
        // answered: no typing into the chat while an agent waits.
        if self.pending_perm.is_some() {
            use agent::permissions::PermissionAnswer;
            match key.code {
                KeyCode::Char('y') => self.answer_permission(PermissionAnswer::Once),
                KeyCode::Char('Y') => {
                    let allow = self
                        .pending_perm
                        .as_ref()
                        .map(|r| r.allow_standing)
                        .unwrap_or(false);
                    if allow {
                        self.answer_permission(PermissionAnswer::Standing);
                    } else {
                        self.system(
                            "this tier has no 'always' — use `/grant <effect> perpetual`",
                        );
                    }
                }
                KeyCode::Char('n') | KeyCode::Esc => {
                    self.answer_permission(PermissionAnswer::Deny)
                }
                _ => {}
            }
            return Ok(());
        }

        // The completion picker (pi-style) is open: Up/Down move the
        // selection, Enter/Tab accept it, Esc dismisses it — every other
        // key edits the buffer normally and the picker re-derives on the
        // next keystroke. While it is open it shadows history recall
        // (Up/Down) and send (Enter).
        if self.completion.is_some() {
            let newline = key.modifiers.contains(KeyModifiers::SHIFT)
                || key.modifiers.contains(KeyModifiers::ALT);
            match key.code {
                KeyCode::Up => {
                    if let Some(c) = &mut self.completion {
                        c.move_selection(-1);
                    }
                    return Ok(());
                }
                KeyCode::Down => {
                    if let Some(c) = &mut self.completion {
                        c.move_selection(1);
                    }
                    return Ok(());
                }
                KeyCode::Esc => {
                    self.completion_dismissed_for = self.input.text.clone();
                    self.completion = None;
                    return Ok(());
                }
                // Unsolicited suggestion (e.g. option keys after a
                // finished value): Enter falls through and sends.
                KeyCode::Enter
                    if !newline && self.completion.as_ref().is_some_and(|c| !c.enter_accepts) =>
                {
                    self.completion = None;
                }
                KeyCode::Enter if !newline => {
                    let item = self
                        .completion
                        .as_ref()
                        .map(|c| c.items[c.selected].clone());
                    if let Some(item) = item {
                        self.accept_completion(&item);
                    }
                    return Ok(());
                }
                KeyCode::Tab => {
                    let item = self
                        .completion
                        .as_ref()
                        .map(|c| c.items[c.selected].clone());
                    if let Some(item) = item {
                        self.accept_completion(&item);
                    }
                    return Ok(());
                }
                _ => {}
            }
        }
        match key.code {
            // Ctrl+L: redraw every cell (the classic terminal "repaint").
            // Recovers the frame after anything wrote to the TTY behind
            // ratatui's back.
            KeyCode::Char('l') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.repaint = true;
            }

            // Typing inserts at the cursor.
            KeyCode::Char(c) => {
                self.input.insert(c);
            }

            // Backspace deletes before the cursor; Delete deletes under it.
            KeyCode::Backspace => {
                self.input.backspace();
            }
            KeyCode::Delete => {
                self.input.delete();
            }

            // Cursor movement.
            KeyCode::Left => self.input.move_left(),
            KeyCode::Right => self.input.move_right(),
            KeyCode::Home => self.input.home(),
            KeyCode::End if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.chat_panel.jump_to_bottom();
            }
            KeyCode::End => self.input.end(),

            // Up/Down recall input history; at the ends of the history
            // they fall back to scrolling the chat, as before.
            KeyCode::Up => {
                if !self.input.recall_older() {
                    if self.chat_panel.at_top() && self.view_start > 0 {
                        self.load_older(db);
                    } else {
                        self.chat_panel.scroll_up(1);
                    }
                }
            }
            KeyCode::Down => {
                if !self.input.recall_newer() {
                    self.chat_panel.scroll_down(1);
                }
            }

            // Send message. Shift+Enter inserts a newline (multi-line
            // messages: markdown lists, code blocks). Shift+Enter is
            // only distinguishable on terminals with CSI u reporting
            // (kitty/ghostty/WezTerm/foot — enabled at startup);
            // Alt+Enter works as a newline everywhere else.
            KeyCode::Enter => {
                if key.modifiers.contains(KeyModifiers::SHIFT)
                    || key.modifiers.contains(KeyModifiers::ALT)
                {
                    self.input.insert('\n');
                } else {
                    let is_command = self.input.text.trim().starts_with('/');
                    if is_command {
                        let cmd = std::mem::take(&mut self.input.text);
                        self.input.submit();
                        self.handle_command(cmd.trim(), db).await?;
                    } else if !self.input.text.trim().is_empty() {
                        let raw = std::mem::take(&mut self.input.text);
                        self.input.submit();
                        let text = expand_file_mentions(raw.trim()).trim().to_string();
                        let timestamp = chrono::Utc::now().timestamp();
                        // The new message extends the focused node: the
                        // topic tip normally, or the `/branch` focus —
                        // which is how a message forks the chat.
                        self.ensure_dag(db);
                        let parent_id = self
                            .branch_cursors
                            .get(&self.current_topic)
                            .cloned()
                            .or_else(|| {
                                self.dag
                                    .as_ref()
                                    .and_then(|dag| dag.tip_of(&self.current_topic))
                            });
                        let msg = ChatMessage {
                            id: generate_cid_from_bytes(
                                &(self.peer_id.clone() + &text + &timestamp.to_string()).as_bytes(),
                            )
                            .unwrap_or_else(|_| uuid::Uuid::new_v4().to_string()),
                            topic: self.current_topic.clone(),
                            parent_id,
                            sender_id: self.peer_id.clone(),
                            sender_name: self.my_name.clone(),
                            content: text.clone(),
                            timestamp: timestamp as u64,
                            kind: MessageKind::Human,
                            attachment: None,
                        };

                        if let Err(e) = db.save_message(&msg) {
                            self.report_error("Failed to save message", e);
                        }
                        self.dag_insert(&msg);
                        self.view_ids.push(msg.id.clone());
                        let my_avatar = self
                            .known_peers
                            .get(&self.peer_id)
                            .and_then(|i| i.avatar.clone());
                        let my_id = self.peer_id.clone();
                        self.chat_panel.push(
                            my_id,
                            self.my_name.clone(),
                            text.clone(),
                            my_avatar,
                            None,
                        );
                        self.retrim_window_if_needed(db);

                        let cmd = NetworkCommand::PublishMessage {
                            topic: IdentTopic::new(&self.current_topic),
                            contents: serde_json::to_vec(&msg)?,
                        };
                        if let Some(tx) = &self.cmd_tx {
                            tx.send(cmd).await?;
                        }
                        // The view follows the message just sent (the
                        // new tip of this branch).
                        self.branch_cursors
                            .insert(self.current_topic.clone(), msg.id.clone());
                    }
                }
            }
            // Chat scroll (Up/Down recall input history first — see above).
            KeyCode::PageUp => {
                if self.chat_panel.at_top() && self.view_start > 0 {
                    self.load_older(db);
                } else {
                    self.chat_panel.scroll_up(10);
                }
            }
            KeyCode::PageDown => self.chat_panel.scroll_down(10),

            // Quit — only from an empty input line. With text in the
            // buffer (e.g. a finished path the picker no longer shows
            // for) Esc must not throw the draft away; it does nothing.
            KeyCode::Esc => {
                if self.input.text.trim().is_empty() {
                    quit_cleanly();
                }
                return Ok(());
            }

            _ => {}
        }

        // Derive the picker from the buffer as edited by this keypress
        // (typing a filter fragment updates the list immediately).
        self.refresh_completion();

        Ok(())
    }

    fn handle_network_event(&mut self, ev: NetworkEvent, db: &Database) {
        match ev {
            NetworkEvent::MessageReceived {
                sender,
                data,
                topic,
            } => {
                if let Ok(msg) = serde_json::from_slice::<ChatMessage>(&data) {
                    self.handle_chat_message(msg, db);
                    return;
                }

                if let Ok(presence) = serde_json::from_slice::<PresenceMessage>(&data) {
                    self.handle_presence(sender, presence);
                    return;
                }

                let text = String::from_utf8_lossy(&data).into_owned();
                self.handle_raw_text(sender, topic, text, db);
            }

            NetworkEvent::DirectMessageReceived { sender, payload } => {
                self.handle_direct_message(sender, payload, db);
            }

            NetworkEvent::HistoryReceived { from, messages } => {
                // Idempotent merge (INSERT OR IGNORE per message):
                // devices of one account converge without conflicts.
                // Dedup against the cached DAG (O(1)) instead of
                // rescanning the whole table per message (was O(N²)).
                self.ensure_dag(db);
                let mut new_count = 0usize;
                for msg in &messages {
                    let had_it = self.dag_has(&msg.id);
                    if db.save_message(msg).is_ok() && !had_it {
                        self.dag_insert(msg);
                        new_count += 1;
                    }
                }
                tracing::info!(%from, total = messages.len(), new_count, "history synced");
                if new_count > 0 {
                    // Re-render the branch so synced history appears in the
                    // windowed view (view_ids must pick up new ancestors).
                    self.render_topic_view(db);
                }
            }

            NetworkEvent::ImagePushed {
                from,
                cid,
                data,
                ..
            } => {
                // A relay (or peer) cached one of our images back to us
                // — usually our own avatar/attachment arriving on a
                // second device of this account.
                tracing::debug!(%from, %cid, bytes = data.len(), "image pushed; caching");
                self.on_image_fetched(db, &cid, &data);
            }
            _ => {}
        }
    }

    /// Queue a permission request: shown one at a time; concurrent
    /// asks from other agents wait their turn.
    fn queue_permission(&mut self, req: agent::permissions::PermissionRequest) {
        self.perm_queue.push_back(req);
        self.promote_permission();
    }

    /// Move the next queued request onto the screen (if idle).
    fn promote_permission(&mut self) {
        if self.pending_perm.is_some() {
            return;
        }
        if let Some(req) = self.perm_queue.pop_front() {
            let standing = if req.allow_standing { " · Y always" } else { "" };
            self.system(format!(
                "🔐 {} asks for `{}`{}: {} — [y once{} · n deny]",
                req.agent_name, req.effect, tier_label(req.tier), req.summary, standing,
            ));
            self.update_status_line_pending();
            self.pending_perm = Some(req);
        }
    }

    /// ` · agents: scout (gpu:torch 4m), helper` for the status row.
    fn agents_status(&self) -> String {
        if self.agent_cmd_txs.is_empty() {
            return String::new();
        }
        let mut names: Vec<&String> = self.agent_cmd_txs.keys().collect();
        names.sort();
        let parts: Vec<String> = names
            .into_iter()
            .map(|n| match self.agent_status.get(n) {
                Some(h) => agent::status::snapshot(h).short(),
                None => n.clone(),
            })
            .collect();
        format!(" · agents: {}", parts.join(", "))
    }

    /// Drop the on-screen permission prompt if its agent stopped waiting
    /// (the request timed out, or the turn was stopped).
    fn expire_permission(&mut self) {
        if self.pending_perm.as_ref().is_some_and(|r| r.respond.is_closed()) {
            if let Some(req) = self.pending_perm.take() {
                self.system(format!(
                    "🔐 `{}` for {} expired unanswered (treated as denied)",
                    req.effect, req.agent_name
                ));
            }
            self.status_line.clear();
        }
        self.perm_queue.retain(|r| !r.respond.is_closed());
        self.promote_permission();
    }

    fn update_status_line_pending(&mut self) {
        if let Some(req) = &self.pending_perm {
            let always = if req.allow_standing { " · Y=always" } else { "" };
            self.status_line = format!(
                "⏳ permission: {} → `{}` — y=once{} · n=deny",
                req.agent_name, req.effect, always
            );
        }
    }

    /// Answer the on-screen permission prompt (y/Y/n).
    fn answer_permission(&mut self, answer: agent::permissions::PermissionAnswer) {
        // Anything an approved launch writes straight to the TTY lands
        // outside ratatui's knowledge. Sandboxes use a user systemd
        // scope with --no-ask-password, so the old polkit TTY prompt is
        // gone; this repaint (and the one when the tool result arrives,
        // and Ctrl+L) is cheap insurance against other residue.
        self.repaint = true;
        if let Some(req) = self.pending_perm.take() {
            let verb = match answer {
                agent::permissions::PermissionAnswer::Once => "allowed (once)",
                agent::permissions::PermissionAnswer::Standing => "allowed (always)",
                agent::permissions::PermissionAnswer::Deny => "denied",
            };
            self.system(format!("🔐 `{}` for {} {}", req.effect, req.agent_name, verb));
            let _ = req.respond.send(answer);
        }
        self.promote_permission();
        // Restore the normal status row on the next relevant update;
        // cheap to redo now only when idle.
        if self.pending_perm.is_none() {
            self.status_line.clear();
        }
    }

    /// Key-entry mode (`/key set <provider>`): accumulate typed
    /// characters into the hidden buffer; Enter stores the key in the
    /// login keyring, Esc cancels. Nothing is echoed but the `•` mask.
    async fn handle_key_entry(
        &mut self,
        key: crossterm::event::KeyEvent,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        use crossterm::event::{KeyCode, KeyModifiers};
        let Some(mut entry) = self.key_entry.take() else {
            return Ok(());
        };
        match key.code {
            KeyCode::Enter => {
                if entry.buffer.is_empty() {
                    self.system(format!("key entry for '{}' cancelled (empty)", entry.provider));
                } else {
                    match llung_core::secrets::store_api_key(&entry.provider, &entry.buffer).await
                    {
                        Ok(()) => self.system(format!(
                            "🔑 stored {provider} API key in the login keyring",
                            provider = entry.provider
                        )),
                        Err(e) => self.system(format!(
                            "✗ storing {provider} key failed: {e}",
                            provider = entry.provider
                        )),
                    }
                }
                // `entry` drops here with the key material.
            }
            KeyCode::Esc => {
                self.system(format!("key entry for '{}' cancelled", entry.provider));
            }
            KeyCode::Backspace => {
                entry.buffer.pop();
                self.key_entry = Some(entry);
            }
            KeyCode::Char(c)
                if key.modifiers.is_empty() || key.modifiers == KeyModifiers::SHIFT =>
            {
                entry.buffer.push(c);
                self.key_entry = Some(entry);
            }
            _ => {
                self.key_entry = Some(entry);
            }
        }
        Ok(())
    }

    /// `/key list`: which providers have a stored key (env override not
    /// visible to the keyring — mentioned for completeness).
    async fn key_list(&mut self) {
        for provider in agent::config::BackendKind::KEY_PROVIDERS {
            match llung_core::secrets::has_api_key(provider).await {
                true => self.system(format!("{provider}: set")),
                false => self.system(format!(
                    "{provider}: not set — `/key set {provider}` or LLUNG_{}_API_KEY",
                    provider.to_ascii_uppercase()
                )),
            }
        }
    }

    /// `/places`: where agents work on this machine.
    fn places_show(&mut self) {
        let places = agent::places::current();
        self.system("Agent places (workspace · runs · rw · data):");
        for line in places.describe() {
            self.system(format!("  {line}"));
        }
        if let Some(err) = agent::places::load_error() {
            self.system(format!("  ⚠ could not read the saved places: {err}"));
        }
        self.system(
            "  change: /workspace <dir>|reset · /runs <dir>|reset · /rw add|rm <dir> · /data add|rm <dir>",
        );
    }

    /// `/workspace`, `/runs`, `/data add|rm`: apply, save, and report.
    /// Local agents adopt the change at their next turn (their prompt
    /// leads with a NOTICE of what changed) and REPL sessions restart
    /// on next use — nothing is published to the network: paths are
    /// machine-local.
    fn places_change(&mut self, change: agent::places::Change) {
        match agent::places::change(change) {
            Err(e) => self.system(format!("✗ {e}")),
            Ok(report) => {
                if report.changes.is_empty() {
                    self.system("places unchanged");
                }
                for c in &report.changes {
                    self.system(format!("✓ {c}"));
                }
                for w in &report.warnings {
                    self.system(format!("⚠ {w}"));
                }
                if !report.changes.is_empty() {
                    let n = self.agent_grant_txs.len();
                    if n > 0 {
                        self.system(format!(
                            "{n} local agent(s) will be told at their next turn; their REPL \
                             sessions restart on next use"
                        ));
                    }
                }
            }
        }
    }

    /// Show a system message in the chat panel.
    fn system(&mut self, text: impl Into<String>) {
        self.chat_panel
            .push("system".into(), "system".into(), text.into(), None, None);
    }

    /// Make `theme` active and watch its file (if any) for edits.
    fn apply_theme(&mut self, theme: Theme, selection: String) {
        self.theme_watch = ThemeWatcher::new(theme.source.as_deref());
        self.theme = theme;
        self.theme_selection = selection;
        // Kitty plot images bake in theme colors: lay out again.
        self.chat_panel.invalidate();
    }

    /// Hot reload: re-read the active theme file after it changes. An
    /// invalid edit keeps the current theme and reports the error.
    /// Successful reloads are silent, so saving repeatedly while tweaking
    /// colors doesn't flood the chat.
    fn poll_theme_file(&mut self) {
        if !self.theme_watch.poll() {
            return;
        }
        let Some(path) = self.theme_watch.path().map(|p| p.to_path_buf()) else {
            return;
        };
        match Theme::from_path(&path, self.theme.mode) {
            Ok(theme) => {
                tracing::info!("theme reloaded from {}", path.display());
                self.theme = theme;
                self.chat_panel.invalidate();
            }
            Err(e) => self.report_error("Theme reload failed (keeping current theme)", e),
        }
    }

    /// `/theme [reload | <name> | <light>/<dark> | <path.json>]`
    fn handle_theme_command(&mut self, args: &str) {
        match args {
            "" => {
                let source = match &self.theme.source {
                    Some(p) => p.display().to_string(),
                    None => "built-in".to_string(),
                };
                let available: Vec<String> = Theme::available()
                    .into_iter()
                    .map(|n| if n == self.theme.name { format!("{n}*") } else { n })
                    .collect();
                self.system(format!(
                    "Theme: {} ({source}), selection '{}', {:?} color",
                    self.theme.name, self.theme_selection, self.theme.mode
                ));
                self.system(format!("Available: {}", available.join(", ")));
                self.system(
                    "Usage: /theme <name | light/dark | path.json> (saved) · /theme reload",
                );
            }
            "reload" => match Theme::select(&self.theme_selection, self.theme.mode) {
                Ok(theme) => {
                    let name = theme.name.clone();
                    let selection = self.theme_selection.clone();
                    self.apply_theme(theme, selection);
                    self.system(format!("Theme '{name}' reloaded"));
                }
                Err(e) => self.report_error("Theme reload failed (keeping current theme)", e),
            },
            sel => match Theme::select(sel, self.theme.mode) {
                Ok(theme) => {
                    let name = theme.name.clone();
                    self.apply_theme(theme, sel.to_string());
                    match self.settings.set_theme(sel) {
                        Ok(()) => {
                            let at = self
                                .settings
                                .path()
                                .map(|p| format!(" (saved to {})", p.display()))
                                .unwrap_or_default();
                            self.system(format!("Theme set to '{name}'{at}"));
                        }
                        Err(e) => self.report_error(
                            &format!("Theme set to '{name}' but not saved"),
                            e,
                        ),
                    }
                }
                Err(e) => self.report_error("Theme not changed", e),
            },
        }
    }

    /// Surface an error in the chat panel as a system message.
    fn report_error(&mut self, context: &str, e: impl std::fmt::Display) {
        self.chat_panel.push(
            "system".into(),
            "system".into(),
            format!("{context}: {e}"),
            None,
            None,
        );
    }

    fn handle_chat_message(&mut self, msg: ChatMessage, db: &Database) {
        // Save to local history
        if let Err(e) = db.save_message(&msg) {
            self.report_error("Failed to save message", e);
        }
        // Keep the cached DAG current for every topic (dedup is idempotent).
        self.ensure_dag(db);
        self.dag_insert(&msg);

        // Learn new peers by their stable being_id
        if !msg.sender_name.is_empty() && !self.known_peers.contains_key(&msg.sender_id) {
            self.known_peers.insert(
                msg.sender_id.clone(),
                PeerInfo {
                    name: msg.sender_name.clone(),
                    avatar_cid: None,
                    avatar: None,
                    enc_public_key: None,
                },
            );
        }

        // A message image we don't have yet: ask the relay cache. The
        // render path reads the avatar/media cache; when the bytes land
        // (handle_image_result) the panel invalidates and shows it.
        if let MessageKind::Media(attachment) = &msg.kind {
            if attachment.kind == AttachmentKind::Image
                && db.get_avatar_cache(&attachment.cid).ok().flatten().is_none()
            {
                self.fetch_image_from_relays(&attachment.cid);
            }
        }

        // Only render if it's the current topic
        if msg.topic != self.current_topic {
            return;
        }

        // Branch views: humans fork explicitly via /branch, so their
        // messages render only if they extend the focused node (or are
        // unparented legacy traffic). Conversational traffic — agent
        // replies, tool calls/responses, system, media — renders if it
        // is attached ANYWHERE along the viewed branch (several agents
        // answering the same message stay in view, and in each other's
        // context), but chatter on explicit forks stays out.
        let conversational = matches!(
            msg.kind,
            MessageKind::Agent
                | MessageKind::System
                | MessageKind::ToolCall { .. }
                | MessageKind::ToolResponse { .. }
                | MessageKind::Media(_)
        );
        let extends_focus = match msg.parent_id {
            None => true,
            Some(ref p) if self.branch_cursors.get(&msg.topic).is_some_and(|f| f == p) => true,
            Some(ref p) => {
                let dag = self.dag.as_ref().expect("ensured above");
                conversational
                    && self.branch_cursors.get(&msg.topic).is_some_and(|f| {
                        dag.ancestors_of(f).iter().any(|m| m.id == *p)
                    })
            }
        };
        if !extends_focus {
            self.chat_panel.push(
                "system".into(),
                "system".into(),
                "new message on another branch — /branch tip for the newest".into(),
                None,
                None,
            );
            return;
        }

        // Drop the streaming preview of this message, if any — the
        // authoritative copy renders next (same id, gossipsub-signed).
        self.chat_panel.remove_stream_line(&msg.id);

        self.render_message_line(&msg, db);
        // The view follows messages that extend the current branch; keep
        // the window's id list in step so scroll-up paging stays correct.
        self.view_ids.push(msg.id.clone());
        self.branch_cursors.insert(msg.topic.clone(), msg.id.clone());
        self.update_status_line(db);
        self.retrim_window_if_needed(db);
    }

    /// Local agents stream reply deltas while they generate; the final
    /// gossipsub message (same id) replaces the preview when it lands.
    fn handle_agent_stream(&mut self, ev: agent::AgentStream) {
        match ev {
            agent::AgentStream::Working {
                topic,
                message_id,
                being_id,
                sender_name,
            } => {
                if topic != self.current_topic {
                    return;
                }
                let avatar = self.known_peers.get(&being_id).and_then(|i| i.avatar.clone());
                self.chat_panel
                    .push_stream_start(being_id, sender_name, avatar, &message_id);
            }
            agent::AgentStream::Thought {
                topic,
                message_id,
                delta,
            } => {
                if topic != self.current_topic {
                    return;
                }
                self.chat_panel.push_stream_thought(&message_id, &delta);
            }
            agent::AgentStream::Delta {
                topic,
                message_id,
                being_id,
                sender_name,
                delta,
            } => {
                if topic != self.current_topic {
                    return;
                }
                let avatar = self.known_peers.get(&being_id).and_then(|i| i.avatar.clone());
                self.chat_panel
                    .push_stream_delta(being_id, sender_name, avatar, &message_id, &delta);
            }
            agent::AgentStream::Retract { topic, message_id } => {
                if topic != self.current_topic {
                    return;
                }
                self.chat_panel.remove_stream_line(&message_id);
            }
        }
    }

    /// Render one chat message into the panel, by kind. Shared by live
    /// delivery and by branch-view rebuilds (render_topic_view).
    fn render_message_line(&mut self, msg: &ChatMessage, db: &Database) {
        let avatar = self
            .known_peers
            .get(&msg.sender_id)
            .and_then(|i| i.avatar.clone());

        match msg.kind {
            MessageKind::Human | MessageKind::Agent => {
                self.chat_panel.push(
                    msg.sender_id.clone(),
                    msg.sender_name.clone(),
                    msg.content.clone(),
                    avatar,
                    None,
                );
            }

            MessageKind::Media(ref attachment) => {
                // Decode thumbnail if we have the bytes locally
                if attachment.kind == AttachmentKind::Image {
                    if let Ok(Some(bytes)) = db.get_avatar_cache(&attachment.cid) {
                        if let Some(thumb) = decode_attachment(&bytes) {
                            self.chat_panel
                                .thumb_cache
                                .insert(attachment.cid.clone(), thumb);
                        }
                    }
                }
                self.chat_panel.push(
                    msg.sender_id.clone(),
                    msg.sender_name.clone(),
                    msg.content.clone(), // caption
                    avatar,
                    Some(attachment.clone()),
                );
            }

            MessageKind::System => {
                self.chat_panel
                    .push("system".into(), "system".into(), msg.content.clone(), None, None);
            }

            // pi-style tool panels: pending on the call, then replaced in
            // place by the response (which points back via parent_id).
            MessageKind::ToolCall { ref tool_name, ref arguments } => {
                let block = ToolBlock::pending(msg.id.clone(), tool_name.clone(), arguments);
                self.chat_panel
                    .push_tool(msg.sender_id.clone(), msg.sender_name.clone(), avatar, block);
            }
            MessageKind::ToolResponse { ref tool_name, error, .. } => {
                // A finished tool run is when a child process (sandbox
                // launcher, an auth agent) may have scribbled on the
                // TTY: repaint the whole frame once.
                self.repaint = true;
                let block = ToolBlock::response(
                    msg.parent_id.clone(),
                    tool_name.clone(),
                    &msg.content,
                    error,
                );
                self.chat_panel.push_tool_response(
                    msg.sender_id.clone(),
                    msg.sender_name.clone(),
                    avatar,
                    msg.parent_id.as_deref(),
                    block,
                );
            }
            MessageKind::Notes => {
                // Agent-internal; not shown.
            }
        }
    }

    fn handle_presence(&mut self, sender: PeerId, presence: PresenceMessage) {
        // Key by being_id if your PresenceMessage has it, otherwise by peer_id
        let key = if presence.being_id.is_empty() {
            sender.to_base58()
        } else {
            presence.being_id.clone()
        };
        self.known_peers.insert(
            key.clone(),
            PeerInfo {
                name: presence.human_name.clone(),
                avatar_cid: presence.avatar_cid,
                avatar: None,
                enc_public_key: presence.enc_public_key,
            },
        );
        // Presence may arrive after the peer's messages did.
        self.chat_panel.update_peer_name(&key, &presence.human_name);

        // Another device of OUR account: dial its advertised addresses
        // so the history-exchange protocol can sync the account across
        // devices (over direct, hole-punched, or relay-circuit paths).
        // Own devices always get dialed, mesh rules don't apply.
        let their_machine = presence.machine_id.to_base58();
        let is_own_device = !self.self_being_id.is_empty()
            && presence.being_id == self.self_being_id
            && their_machine != self.peer_id;
        if is_own_device {
            for addr in &presence.listen_addrs {
                if self.dialed_self_addrs.insert(addr.clone()) {
                    tracing::info!(%addr, "dialing own device");
                    self.dial_addr(addr);
                }
            }
            return;
        }

        // Grow the p2p mesh: as the group scales, members should sync
        // history (and images) peer-to-peer instead of leaning on the
        // relay. Deterministic direction keeps exactly ONE side dialing
        // (halving connections on a full mesh); the cap bounds outbound
        // connections on big groups.
        if should_dial_for_mesh(
            &self.peer_id,
            &their_machine,
            self.mesh_dialed.len(),
            self.mesh_dialed.contains(&their_machine),
            MESH_TARGET,
        ) {
            self.mesh_dialed.insert(their_machine.clone());
            for addr in &presence.listen_addrs {
                tracing::info!(%addr, machine = %their_machine, "mesh dialing peer");
                self.dial_addr(addr);
            }
        }
    }

    /// Send one Dial command; unparsable addresses are skipped (logged).
    fn dial_addr(&self, addr: &str) {
        if let Some(tx) = &self.cmd_tx {
            let parsed = match addr.parse() {
                Ok(ma) => ma,
                Err(_) => {
                    tracing::warn!(%addr, "unparsable presence address");
                    return;
                }
            };
            let _ = tx
                .clone()
                .try_send(llung_core::network::command::NetworkCommand::Dial {
                    multiaddr: parsed,
                });
        }
    }

    fn handle_raw_text(&mut self, sender: PeerId, topic: String, text: String, db: &Database) {
        let sender_id = sender.to_base58();
        let sender_name = self
            .known_peers
            .get(&sender_id)
            .map(|i| i.name.clone())
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| {
                // Raw-text peer we haven't identified: short id beats "unknown".
                let mut short = sender_id.clone();
                short.truncate(8);
                short
            });

        let msg = ChatMessage {
            id: generate_cid_from_bytes(&(sender_id.clone() + &text).as_bytes())
                .unwrap_or_else(|_| uuid::Uuid::new_v4().to_string()),
            topic: topic.clone(),
            parent_id: None,
            sender_id: sender_id.clone(),
            sender_name: sender_name.clone(),
            content: text.clone(),
            timestamp: chrono::Utc::now().timestamp() as u64,
            kind: MessageKind::Human,
            attachment: None,
        };

        if let Err(e) = db.save_message(&msg) {
            self.report_error("Failed to save message", e);
        }
        self.dag_insert(&msg);

        if topic == self.current_topic {
            self.view_ids.push(msg.id.clone());
            let avatar = self
                .known_peers
                .get(&sender_id)
                .and_then(|i| i.avatar.clone());
            self.chat_panel
                .push(sender_id, sender_name, text, avatar, None);
            self.retrim_window_if_needed(db);
        }
    }

    pub fn draw(&mut self) -> io::Result<()> {
        // The agents' part is read live from their status handles (cheap
        // mutex reads), so "running gpu:torch 12m" ticks while it runs.
        let status_owned = if self.pending_perm.is_some() {
            self.status_line.clone()
        } else {
            format!("{}{}", self.status_line, self.agents_status())
        };
        let taffy_ui = &mut self.taffy_ui;
        let chat_panel = &mut self.chat_panel;
        let registration = &mut self.registration;
        let input_text = &self.input.text;
        let input_cursor = self.input.cursor;
        let status_line = &status_owned;
        let completion = &self.completion;
        let screen = self.screen;
        let sidebar_mode = self.sidebar_mode;
        let peers = &self.known_peers;
        let chats = &self.chats;
        let current_topic = &self.current_topic;
        let theme = &self.theme;
        // Key-entry mode borrows the input box: the chat buffer stays
        // untouched, the box shows the mask and the prompt.
        let key_masked: Option<(String, String)> = self.key_entry.as_ref().map(|k| {
            (
                "•".repeat(k.buffer.chars().count()),
                format!(
                    "🔑 key for '{}' — typing is hidden · Enter=store · Esc=cancel",
                    k.provider
                ),
            )
        });

        // The editing cursor's cell (set at the end of the draw, once
        // the buffer borrow ends).
        let mut cursor_pos: Option<(u16, u16)> = None;
        // Upload newly decoded Kitty images before the frame that shows
        // their placeholders. Order doesn't strictly matter (the terminal
        // renders placeholders once the image arrives), but this avoids a
        // blank flash. APC sequences don't move the cursor, so ratatui's
        // cursor tracking stays valid.
        // The picker grows the popup node; Taffy shifts only the chat
        // rect (the input box keeps its fixed height) and the popup
        // strip is rendered from its own node rect below.
        taffy_ui.set_popup_rows(completion.as_ref().map_or(0, |c| c.visible_rows() as u16));

        let pending = crate::terminal::kitty::take_pending();
        if !pending.is_empty() {
            use std::io::Write;
            let backend = self.terminal.backend_mut();
            backend.write_all(&pending)?;
            backend.flush()?;
        }

        self.terminal.draw(|frame| {
            let area = frame.area();
            taffy_ui.resize(area.width, area.height);

            let chat_rect = taffy_ui.node_rect(taffy_ui.chat);
            let popup_rect = taffy_ui.node_rect(taffy_ui.popup);
            let input_rect = taffy_ui.node_rect(taffy_ui.input);
            let sidebar_rect = taffy_ui.node_rect(taffy_ui.sidebar);
            let buf = frame.buffer_mut();

            match screen {
                AppScreen::Splash => {
                    Self::render_splash(buf, area, theme);
                }
                AppScreen::Registration => {
                    registration.render(buf, area, theme);
                }
                AppScreen::Chat => {
                    chat_panel.render(buf, chat_rect, theme);
                    if let Some(comp) = completion {
                        crate::completion::render_picker(buf, popup_rect, comp, theme);
                    }
                    // Cursor position is applied at the end of the
                    // closure (the buffer borrow must end first).
                    cursor_pos = match &key_masked {
                        Some((masked, prompt)) => Self::render_input_buf(
                            buf,
                            input_rect,
                            masked,
                            masked.len(),
                            prompt,
                            theme,
                        ),
                        None => Self::render_input_buf(
                            buf,
                            input_rect,
                            input_text,
                            input_cursor,
                            status_line,
                            theme,
                        ),
                    };
                    Self::render_sidebar_buf(
                        buf,
                        sidebar_rect,
                        sidebar_mode,
                        peers,
                        chats,
                        current_topic,
                        theme,
                    );
                }
            }
            // Position the editing cursor last, once the buffer borrow
            // has ended. (Only meaningful on the Chat screen; harmless
            // elsewhere since other screens don't read it.)
            if screen == AppScreen::Chat {
                if let Some((cx, cy)) = cursor_pos {
                    frame.set_cursor_position(ratatui::layout::Position::new(cx, cy));
                }
            }
        })?;

        Ok(())
    }

    fn render_splash(buf: &mut ratatui::buffer::Buffer, area: Rect, theme: &Theme) {
        let canvas_bg = theme.bg(Role::Canvas);
        for y in area.y..(area.y + area.height) {
            for x in area.x..(area.x + area.width) {
                if let Some(cell) = buf.cell_mut((x, y)) {
                    cell.reset();
                    cell.set_bg(canvas_bg);
                }
            }
        }

        let center =
            |text: &str| -> u16 { area.x + area.width.saturating_sub(text.len() as u16) / 2 };
        let mid = area.y + area.height / 2;

        let logo = "llung";
        buf.set_string(
            center(logo),
            mid.saturating_sub(2),
            logo,
            theme.style(Role::Logo),
        );
        let status = "loading account…";
        buf.set_string(
            center(status),
            mid,
            status,
            theme.style(Role::Muted),
        );
    }

    fn handle_direct_message(&mut self, sender: PeerId, payload: Vec<u8>, db: &Database) {
        let plaintext = match db.decrypt_with_identity_key(&payload) {
            Ok(bytes) => bytes,
            Err(e) => {
                tracing::warn!("Failed to decrypt DM from {sender}: {e}");
                return;
            }
        };

        if let Ok(invite) = serde_json::from_slice::<InvitePayload>(&plaintext) {
            self.handle_invite(sender, invite);
            return;
        }

        let text = String::from_utf8_lossy(&plaintext).into_owned();
        let dm_id = sender.to_base58();
        let dm_name = format!("[DM] {}", self.resolve_name(&sender));
        self.chat_panel.push(dm_id, dm_name, text, None, None);
    }

    pub fn handle_invite(&mut self, sender: PeerId, invite: InvitePayload) {
        let topic_id = invite.topic_id;

        // Follow the invite into the new topic.
        self.join_topic(&topic_id);

        let from = self.resolve_name(&sender);
        self.chat_panel.push(
            "system".to_string(),
            "system".to_string(),
            format!(
                "{} invited you to '{}' — switched to #{}",
                from, invite.display_name, topic_id
            ),
            None,
            None,
        );
    }

    fn resolve_name(&self, sender: &PeerId) -> String {
        let id = sender.to_base58();
        self.known_peers
            .get(&id)
            .map(|info| info.name.clone())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| id[..8.min(id.len())].to_string())
    }

    /// The input box: top border, wrapped text, bottom border, then the
    /// status row (pi-style). With fewer than 3 rows the bottom border
    /// and status row are dropped and only the top border is drawn.
    /// Returns the cell the editing cursor sits on (byte index into
    /// `text`), so the caller can position the terminal cursor.
    fn render_input_buf(
        buf: &mut ratatui::buffer::Buffer,
        area: Rect,
        text: &str,
        cursor: usize,
        status: &str,
        theme: &Theme,
    ) -> Option<(u16, u16)> {
        let canvas_bg = theme.bg(Role::Canvas);
        let border = theme.style(Role::BorderMuted);
        let buf_area = buf.area().clone();

        let x0 = area.x.min(buf_area.width);
        let y0 = area.y.min(buf_area.height);
        let x1 = (area.x + area.width).min(buf_area.width);
        let y1 = (area.y + area.height).min(buf_area.height);

        for y in y0..y1 {
            for x in x0..x1 {
                if let Some(cell) = buf.cell_mut((x, y)) {
                    cell.reset();
                    cell.set_bg(canvas_bg);
                }
            }
        }
        // Draw top border
        for x in x0..x1 {
            if let Some(cell) = buf.cell_mut((x, y0)) {
                cell.set_symbol("─");
                cell.set_style(border);
            }
        }

        let has_status_row = y1.saturating_sub(y0) >= 3;
        let text_end = if has_status_row { y1 - 2 } else { y1 };
        let max_lines = (text_end.saturating_sub(y0 + 1)) as usize;

        // Which wrapped line holds the cursor (byte offset within it).
        let pt = PrefixText::new(text.to_string());
        let lines: Vec<&str> = pt.wrap_lines((x1 - x0).saturating_sub(2)).collect();
        let mut cursor_line = 0usize;
        let mut cursor_col = 0usize; // byte offset within the line
        if !lines.is_empty() {
            let mut acc = 0usize;
            for (i, l) in lines.iter().enumerate() {
                if cursor <= acc + l.len() {
                    cursor_line = i;
                    cursor_col = cursor.saturating_sub(acc);
                    break;
                }
                acc += l.len() + 1; // implied '\n'
            }
        }
        // Keep the cursor visible: if it scrolled out of the tail window,
        // shift the window to show it.
        let start = lines
            .len()
            .saturating_sub(max_lines)
            .min(cursor_line);

        for (i, line) in lines[start..].iter().enumerate() {
            let y = y0 + 1 + i as u16;
            if y >= text_end {
                break;
            }
            buf.set_string(x0 + 1, y, line, theme.style(Role::Text));
        }

        // Cursor cell: column = display width of the line before the
        // cursor; row = the cursor's wrapped line (clamped visible).
        let (cursor_x, cursor_y) = {
            use unicode_width::UnicodeWidthStr;
            let line = lines.get(cursor_line).copied().unwrap_or("");
            let col = line[..cursor_col.min(line.len())].width() as u16;
            (
                (x0 + 1).saturating_add(col),
                (y0 + 1).saturating_add(cursor_line.saturating_sub(start) as u16),
            )
        };

        if has_status_row {
            // Bottom border demarcating the input, status row under it.
            for x in x0..x1 {
                if let Some(cell) = buf.cell_mut((x, y1 - 2)) {
                    cell.set_symbol("─");
                    cell.set_style(border);
                }
            }
            let width = (x1 - x0) as usize;
            let shown: String = status.chars().take(width.saturating_sub(2)).collect();
            buf.set_string(x0 + 1, y1 - 1, &shown, theme.style(Role::Dim));
        }

        if cursor_y < text_end {
            Some((cursor_x, cursor_y))
        } else {
            None
        }
    }

    fn render_sidebar_buf(
        buf: &mut ratatui::buffer::Buffer,
        area: Rect,
        mode: SidebarMode,
        peers: &HashMap<String, PeerInfo>,
        chats: &[String],
        current_topic: &str,
        theme: &Theme,
    ) {
        let panel_bg = theme.bg(Role::Panel);
        let buf_area = buf.area().clone();
        let x0 = area.x.min(buf_area.width);
        let y0 = area.y.min(buf_area.height);
        let x1 = (area.x + area.width).min(buf_area.width);
        let y1 = (area.y + area.height).min(buf_area.height);

        // Fill background
        for y in y0..y1 {
            for x in x0..x1 {
                if let Some(cell) = buf.cell_mut((x, y)) {
                    cell.reset();
                    cell.set_bg(panel_bg);
                }
            }
        }

        match mode {
            SidebarMode::Hidden => {}
            SidebarMode::Peers => {
                buf.set_string(x0 + 1, y0, " Peers ", theme.style(Role::PanelTitle));
                let mut y = y0 + 2;
                for (peer_id, info) in peers.iter() {
                    if y + 2 >= y1 {
                        break;
                    }

                    // Draw avatar (4x2 cells)
                    if let Some(ref thumb) = info.avatar {
                        render_avatar(buf, x0 + 1, y, thumb);
                    } else {
                        let initial = info.name.chars().next().unwrap_or('?');
                        fallback_avatar(
                            buf,
                            x0 + 1,
                            y,
                            initial,
                            theme.avatar_color(peer_id),
                            theme.avatar_text(),
                        );
                    }

                    let name = if info.name.is_empty() {
                        &peer_id[..8.min(peer_id.len())]
                    } else {
                        &info.name
                    };
                    let avail = (x1.saturating_sub(x0 + 1)) as usize;
                    buf.set_stringn(x0 + 1, y + 2, name, avail, theme.style(Role::PeerName));

                    // Avatar (2 rows) + name row + 1 row of padding.
                    y += 4;
                }
            }
            SidebarMode::Chats => {
                buf.set_string(x0 + 1, y0, " Chats ", theme.style(Role::PanelTitle));
                if chats.is_empty() {
                    buf.set_string(
                        x0 + 1,
                        y0 + 2,
                        "(no chats yet)",
                        theme.style(Role::Dim),
                    );
                } else {
                    let avail = (x1.saturating_sub(x0 + 1)) as usize;
                    let mut y = y0 + 2;
                    for topic in chats {
                        if y >= y1 {
                            break;
                        }
                        let is_current = topic == current_topic;
                        let style = if is_current {
                            theme.style(Role::ActiveItem)
                        } else {
                            theme.style(Role::InactiveItem)
                        };
                        buf.set_stringn(x0 + 1, y, format!("#{topic}"), avail, style);
                        y += 1;
                    }
                }
            }
            SidebarMode::Media => {
                buf.set_string(x0 + 1, y0, " Media ", theme.style(Role::PanelTitle));
                buf.set_string(
                    x0 + 1,
                    y0 + 2,
                    "(empty)",
                    theme.style(Role::Dim),
                );
            }
        }
    }

    /// Spawn (or resume) a local agent: its own network stack, model
    /// backend, history compressor and supervised loop. `terms` are the
    /// `/agent spawn` options (backend=, model=, thinking=); `topics`
    /// the topics it answers on, the first being its home.
    async fn spawn_agent(
        &mut self,
        db: &Database,
        name: String,
        terms: Vec<String>,
        topics: Vec<String>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        // A name collision leaves two agent loops answering
        // the same @mention (e.g. one with a dead backend,
        // one healthy) — confusing at best. Require a fresh
        // name per spawn.
        if self.agent_cmd_txs.contains_key(&name) {
            self.chat_panel.push(
                "system".into(), "system".into(),
                format!("Agent '{name}' already exists. Pick another name (or restart to respawn)."),
                None, None,
            );
            return Ok(());
        }

        // Optional terms after the name, e.g.
        // `/agent spawn helper backend=lemonade` or
        // `/agent spawn scout backend=kimi model=kimi-k2-thinking thinking=high`.
        let mut backend_kind = agent::config::BackendKind::default();
        let mut model: Option<String> = None;
        let mut thinking: Option<agent::config::ThinkingLevel> = None;
        for term in terms.iter().map(String::as_str) {
            if let Some(value) = term.strip_prefix("backend=") {
                match agent::config::BackendKind::parse(value) {
                    Some(kind) => backend_kind = kind,
                    None => {
                        self.chat_panel.push(
                            "system".into(), "system".into(),
                            format!("Unknown backend '{value}'. Try: llamacpp, lemonade, kimi, kimi-coding, anthropic"),
                            None, None,
                        );
                        return Ok(());
                    }
                }
            } else if let Some(value) = term.strip_prefix("model=") {
                model = Some(value.to_string());
            } else if let Some(value) = term.strip_prefix("thinking=") {
                match agent::config::ThinkingLevel::parse(value) {
                    Some(level) => thinking = Some(level),
                    None => {
                        self.chat_panel.push(
                            "system".into(), "system".into(),
                            format!("Unknown thinking level '{value}'. Try: low, medium, high"),
                            None, None,
                        );
                        return Ok(());
                    }
                }
            } else {
                self.chat_panel.push(
                    "system".into(), "system".into(),
                    format!("Unknown term '{term}'. {SPAWN_USAGE}"),
                    None, None,
                );
                return Ok(());
            }
        }

        // Cloud backends need an API key BEFORE we
        // provision anything — resolving it late would
        // leave an orphan Being in the DB.
        let api_key = match backend_kind.key_provider() {
            Some(provider) => match llung_core::secrets::load_api_key(provider).await {
                Ok(key) => Some(key),
                Err(e) => {
                    self.chat_panel.push(
                        "system".into(), "system".into(),
                        format!(
                            "{backend_kind:?} backend needs an API key: {e} \
                             (`/key set {provider}`)"
                        ),
                        None, None,
                    );
                    return Ok(());
                }
            },
            None => None,
        };

        // Provision in DB: new Being + new Machine — or, for a name
        // spawned before, the SAME identity: its kernel state, standing
        // grants, watches and unanswered messages come back with it.
        let (agent_id, resumed) = agent::provision_or_resume_agent(db, &name)?;
        let home_topic = topics
            .first()
            .cloned()
            .unwrap_or_else(|| self.current_topic.clone());
        let restored_watches = db.watch_load(&agent_id.being.being_id).map(|w| w.len()).unwrap_or(0);
        let restored_inbox = db.inbox_load(&agent_id.being.being_id).map(|i| i.len()).unwrap_or(0);

        // Start the agent's own network stack
        let (agent_app, agent_event_rx) = LlungApp::init(
            CoreConfig {
                db_path: self.config.db_path.clone(),
                chat_topic: home_topic.clone(),
                relays: CoreConfig::relays_from_env(),
            },
            agent_id.machine,
            agent_id.being.clone(),
        ).await?;

        // Spawn the agent loop. The Aukora kernel and the
        // wasm tool worker are wired up inside `new`; the
        // history compressor shares the agent's model
        // backend (with a compressor system prompt).
        let agent_cmd_tx = agent_app.command_tx();

        // Permission prompts arrive on the app-wide
        // `perm_tx` (created in `run`); our answer goes
        // back on the request's oneshot. `/grant`
        // commands travel the parallel cmd channel.
        let (grant_tx, grant_cmd_rx) = mpsc::channel::<agent::AgentCommand>(8);

        // Same-process wiring: our node and the agent's
        // node never discover each other when the host
        // filters multicast (broken mDNS), so hand the
        // agent our listen addresses and have it dial us
        // directly. Without this every topic publish dies
        // with NoPeersSubscribedToTopic.
        if let Some(our_tx) = &self.cmd_tx {
            let (resp_tx, resp_rx) = tokio::sync::oneshot::channel();
            if our_tx
                .send(NetworkCommand::GetListenAddrs { responder: resp_tx })
                .await
                .is_ok()
            {
                if let Ok(addrs) = resp_rx.await {
                    for addr in addrs {
                        let _ = agent_cmd_tx
                            .send(NetworkCommand::Dial { multiaddr: addr })
                            .await;
                    }
                }
            }
        }
        // Model default is backend-specific: a Kimi
        // spawn without model= gets the Kimi default.
        let agent_config = AgentConfig {
            name: name.clone(),
            model: model.clone().unwrap_or_else(|| backend_kind.default_model()),
            backend: backend_kind,
            thinking,
            ..Default::default()
        };
        // Multimodal input: resolve attachment cids
        // against the media cache so a vision backend
        // (SenseNova + mmproj, Claude) can SEE images the
        // chat carries — the agent's own published plots
        // included. A dedicated connection: rusqlite
        // `Connection` is Send but not Sync.
        let media_lookup = {
            let media_db = Database::open(
                self.config.db_path.to_str().ok_or("non-UTF8 db path")?,
            )?;
            let media_db = std::sync::Arc::new(std::sync::Mutex::new(media_db));
            move |cid: &str| media_db.lock().ok()?.get_avatar_cache(cid).ok().flatten()
        };
        // The agent's model, plus (Anthropic) a cheaper
        // model for history compression.
        let (backend, cheap_compressor): (
            Box<dyn agent::interface::Backend>,
            Option<(Box<dyn agent::interface::Backend>, String)>,
        ) = match agent_config.backend {
            agent::config::BackendKind::Anthropic => {
                let mut claude = agent::interface::Anthropic::from_config(&agent_config)
                    .with_media_lookup(media_lookup);
                if let Some(key) = api_key {
                    claude = claude.with_api_key(key);
                }
                let compressor = claude.compressor();
                let label = compressor.model().to_string();
                (Box::new(claude), Some((Box::new(compressor), label)))
            }
            _ => {
                let mut backend = OpenAiCompatible::from_config(&agent_config)
                    .with_media_lookup(media_lookup);
                if let Some(key) = api_key {
                    backend = backend.with_api_key(key);
                }
                // llama-server identifies models by their
                // full GGUF path — ask which model it
                // serves instead of guessing a friendly
                // name. Failure keeps the configured
                // fallback; probe() reports the outage
                // right below when the server is down.
                if agent_config.backend == agent::config::BackendKind::LlamaCpp {
                    backend.discover_model().await;
                }
                (Box::new(backend), None)
            }
        };

        // Warn early when the model server isn't there —
        // otherwise the agent simply never answers and it
        // looks like a hang.
        let backend_up = match backend.probe().await {
            Ok(()) => true,
            Err(e) => {
                self.chat_panel.push(
                    "system".into(), "system".into(),
                    format!(
                        "Warning: model backend {backend_kind:?} unreachable ({e}). \
                         The agent will fail until it is up — or respawn with backend=..."
                    ),
                    None, None,
                );
                false
            }
        };

        // History compression: on the local llamacpp
        // backend SmolVLM does it (same llama-server,
        // router mode); on Anthropic the cheap model;
        // elsewhere the agent's own model.
        // The profile sizes the history view: a frontier
        // model sees ~400 KB verbatim before any compression.
        let profile = agent::config::ModelProfile::for_backend(agent_config.backend);
        // LLUNG_COMPRESSOR=rules: plain truncation, never a
        // model call (explicit; not upgraded to the agent's model).
        let rules_only = std::env::var("LLUNG_COMPRESSOR")
            .is_ok_and(|v| v.eq_ignore_ascii_case("rules"));
        let compressor = if rules_only {
            HistoryCompressor::rules_only(profile.context_budget)
        } else if let Some((model, label)) = cheap_compressor {
            HistoryCompressor::with_model(model).with_label(label)
        } else if agent::history::uses_smolvlm(&agent_config) {
            let mut smol = OpenAiCompatible::smolvlm(9931);
            if !smol.discover_smolvlm().await && backend_up {
                self.chat_panel.push(
                    "system".into(), "system".into(),
                    "Warning: llama-server lists no SmolVLM model (router mode, \
                     see scripts/serve-sensenova.sh). History compression falls \
                     back to truncation.".into(),
                    None, None,
                );
            }
            HistoryCompressor::with_model(Box::new(smol)).with_label("SmolVLM")
        } else {
            HistoryCompressor::with_model(
                backend.try_duplicate().ok_or("model backend cannot be duplicated")?,
            )
        }
        .with_budget(profile.context_budget);
        let stream_tx = self
            .stream_tx
            .clone()
            .ok_or("streaming channel not initialized")?;
        let perm_tx = self
            .perm_tx
            .clone()
            .ok_or("permission channel not initialized")?;
        let ctx = AgentLoopContext::new(
            agent_config.clone(),
            backend,
            compressor,
            Database::open(
                self.config.db_path.to_str().ok_or("non-UTF8 db path")?,
            )?,
            agent_cmd_tx.clone(),
            home_topic.clone(),
            agent_id.being.being_id.clone(),
            name.clone(),
            stream_tx,
            perm_tx,
        );
        // Readable while the loop is busy in a turn: /status, the
        // status row.
        self.agent_status.insert(name.clone(), ctx.status_handle());
        // Supervised: a panic in the loop is logged and shown in
        // /status instead of the agent silently going deaf.
        agent::spawn_agent_loop(ctx, agent_event_rx, grant_cmd_rx);
        // Every topic it answered on before, not just the first.
        for topic in topics.iter().skip(1) {
            let _ = agent_cmd_tx
                .send(NetworkCommand::SubscribeTopic {
                    topic: IdentTopic::new(topic),
                })
                .await;
            let _ = grant_tx
                .send(agent::AgentCommand::JoinTopic { topic: topic.clone() })
                .await;
        }
        // Remember how it was spawned: `/agent spawn <name>` without
        // terms and the startup resume reuse this.
        let spec = SpawnSpec { terms: terms.clone(), topics: topics.clone() };
        if let Ok(json) = serde_json::to_string(&spec) {
            if let Err(e) = db.agent_spawn_save(&name, &agent_id.being.being_id, &json) {
                tracing::warn!("agent spawn not remembered: {e}");
            }
        }

        // The agent's Being is already a peer (its own
        // machine + being in the DB, listed in known_peers
        // below). Keep only what /invite needs: a handle
        // to tell its network stack to join a topic.
        self.agent_cmd_txs.insert(name.clone(), agent_cmd_tx);

        // Also add to known_peers so presence rendering works
        self.agent_grant_txs.insert(name.clone(), grant_tx);
        self.known_peers.insert(
            agent_id.being.being_id.clone(),
            PeerInfo {
                name: name.clone(),
                avatar_cid: None,
                avatar: None,
                enc_public_key: None,
            }
        );

        self.chat_panel.push(
            "system".into(), "system".into(),
            // Already in this topic: its network joined
            // #current_topic at init and the loop answers
            // there — no /invite step needed.
            format!(
                "Agent '{name}' is {state} in #{home_topic} (backend: {backend_kind:?}) — talk to it with @{name}. \
                 To bring it to another topic later: /join #other, then /invite {name}{restored}",
                state = if resumed { "back (same identity)" } else { "ready" },
                restored = if restored_watches + restored_inbox > 0 {
                    format!(
                        ". Restored: {restored_watches} watch(es), {restored_inbox} unanswered message(s)"
                    )
                } else {
                    String::new()
                },
            ),
            None, None,
        );
        self.update_status_line(db);
        Ok(())
    }

    async fn handle_command(
        &mut self,
        cmd: &str,
        db: &Database,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (name, args) = match cmd.find(' ') {
            Some(i) => (&cmd[..i], cmd[i + 1..].trim()),
            None => (cmd, ""),
        };

        match name {
            "/quit" | "/q" => quit_cleanly(),
            "/peers" => self.toggle_sidebar(SidebarMode::Peers),
            "/chats" => self.toggle_sidebar(SidebarMode::Chats),
            "/media" => self.toggle_sidebar(SidebarMode::Media),
            "/theme" => self.handle_theme_command(args),
            "/invite" => {
                if let Err(e) = self.handle_invite_command(args, db).await {
                    self.chat_panel
                        .push("system".to_string(), "system".to_string(), e, None, None);
                }
            }
            "/join" => {
                let topic_id = args
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_start_matches('#');
                if topic_id.is_empty() {
                    self.chat_panel.push(
                        "system".to_string(),
                        "system".to_string(),
                        "usage: /join #<topic>".to_string(),
                        None,
                        None,
                    );
                } else {
                    self.join_topic(topic_id);
                    self.render_topic_view(db);
                    self.chat_panel.push(
                        "system".to_string(),
                        "system".to_string(),
                        format!("Switched to #{topic_id}"),
                        None,
                        None,
                    );
                }
            }

            "/branch" => self.handle_branch_command(args, db),

            "/agent" => {
                let mut parts = args.split_whitespace();
                let sub = parts.next().unwrap_or("");
                match sub {
                    "spawn" => {
                        let name = parts.next().unwrap_or("").to_string();
                        if name.is_empty() {
                            self.system(SPAWN_USAGE);
                            return Ok(());
                        }
                        let mut terms: Vec<String> = parts.map(String::from).collect();
                        let stored = stored_spawn(db, &name);
                        // Bare `/agent spawn <name>` for an agent spawned
                        // before: same backend/model/thinking as last time.
                        if terms.is_empty() {
                            if let Some(spec) = &stored {
                                terms = spec.terms.clone();
                            }
                        }
                        let mut topics = vec![self.current_topic.clone()];
                        for t in stored.map(|s| s.topics).unwrap_or_default() {
                            if !topics.contains(&t) {
                                topics.push(t);
                            }
                        }
                        self.spawn_agent(db, name, terms, topics).await?;
                    }
                    _ => {
                        self.chat_panel.push(
                            "system".into(), "system".into(),
                            "Unknown /agent subcommand. Try: /agent spawn <name> [backend=llamacpp|lemonade]".into(),
                            None, None,
                        );
                    }
                }
            }

            "/attach" => {
                let rest = args;
                let (path_str, caption) = if rest.starts_with('"') {
                    if let Some(end_quote) = rest[1..].find('"') {
                        let path = &rest[1..=end_quote];
                        let cap = rest[end_quote + 2..].trim();
                        (
                            path,
                            if cap.is_empty() {
                                None
                            } else {
                                Some(cap.to_string())
                            },
                        )
                    } else {
                        self.chat_panel.push(
                            "system".into(),
                            String::new(),
                            "Usage: /attach <path> [caption]".into(),
                            None,
                            None,
                        );
                        return Ok(());
                    }
                } else {
                    let mut parts = rest.splitn(2, ' ');
                    let path = parts.next().unwrap_or("");
                    let cap = parts.next().map(|s| s.to_string());
                    (path, cap)
                };

                if path_str.is_empty() {
                    self.chat_panel.push(
                        "system".into(),
                        String::new(),
                        "Usage: /attach <path> [caption]".into(),
                        None,
                        None,
                    );
                    return Ok(());
                }

                let expanded = shellexpand::tilde(path_str);
                let path = std::path::Path::new(expanded.as_ref());

                if !path.exists() {
                    self.chat_panel.push(
                        "system".into(),
                        String::new(),
                        format!("File not found: {}", path.display()),
                        None,
                        None,
                    );
                    return Ok(());
                }

                if let Err(e) = self.send_attachment(path, caption, db).await {
                    self.chat_panel.push(
                        "system".into(),
                        String::new(),
                        format!("Failed to attach: {e}"),
                        None,
                        None,
                    );
                }
            }
            "/plot" => {
                // /plot <path> [kind=scatter] [x=col] [y=col] [z=col] [bins=N]
                // Run plot_device on a CSV file directly — the pending
                // panel spins while the wasm tool runs.
                let mut parts = args.split_whitespace();
                let Some(path) = parts.next() else {
                    self.chat_panel.push(
                        "system".into(), "system".into(),
                        "Usage: /plot <csv-path> [kind=scatter|histogram|cdf] [x=col] [y=col] [z=col] [bins=N]".into(),
                        None, None,
                    );
                    return Ok(());
                };
                let mut map = serde_json::json!({
                    "path": normalize_plot_path(path),
                });
                for kv in parts {
                    let Some((k, v)) = kv.split_once('=') else {
                        self.chat_panel.push(
                            "system".into(), "system".into(),
                            format!("Usage: /plot <csv-path> [kind=…] [x=col] [y=col] [z=col] [bins=N] — '{kv}' is not key=value"),
                            None, None,
                        );
                        return Ok(());
                    };
                    map[k] = serde_json::Value::String(v.to_string());
                }
                let arguments = map.to_string();
                let call_id = generate_cid_from_bytes(
                    &(self.peer_id.clone() + &arguments).as_bytes(),
                )
                .unwrap_or_else(|_| uuid::Uuid::new_v4().to_string());
                self.chat_panel.push_tool(
                    self.peer_id.clone(),
                    self.my_name.clone(),
                    None,
                    ToolBlock::pending(call_id.clone(), "plot_device".into(), &arguments),
                );
                match agent::tools::run_tool_locally("plot_device", &arguments).await {
                    Ok(output) => {
                        let block = ToolBlock::response(
                            Some(call_id.clone()),
                            "plot_device".into(),
                            &output,
                            false,
                        );
                        self.chat_panel.push_tool_response(
                            self.peer_id.clone(),
                            self.my_name.clone(),
                            None,
                            Some(&call_id),
                            block,
                        );
                    }
                    Err(e) => {
                        let block = ToolBlock::response(
                            Some(call_id.clone()),
                            "plot_device".into(),
                            &e,
                            true,
                        );
                        self.chat_panel.push_tool_response(
                            self.peer_id.clone(),
                            self.my_name.clone(),
                            None,
                            Some(&call_id),
                            block,
                        );
                    }
                }
            }
            "/stop" => self.stop_agents(args.trim()).await,
            "/status" => self.show_agent_status(),
            "/tools" => {
                for line in Self::format_tool_listing(args.trim()) {
                    self.chat_panel
                        .push("system".into(), "system".into(), line, None, None);
                }
            }
            "/grant" => {
                match parse_grant_command(args) {
                    Err(usage) => self.system(usage),
                    Ok(GrantCommand::Pending) => {
                        if let Some(req) = &self.pending_perm {
                            self.system(format!(
                                "pending: {} asks `{}`{} — answer with y/Y/n",
                                req.agent_name,
                                req.effect,
                                tier_label(req.tier)
                            ));
                        } else if !self.perm_queue.is_empty() {
                            self.system(format!("{} permission request(s) queued", self.perm_queue.len()));
                        } else {
                            self.system("no pending permission requests");
                        }
                    }
                    Ok(GrantCommand::List) => self.grant_list().await,
                    Ok(GrantCommand::Grant { effect, agent }) => {
                        self.grant_change(effect, agent, true).await;
                    }
                    Ok(GrantCommand::Revoke { effect, agent }) => {
                        self.grant_change(effect, agent, false).await;
                    }
                }
            }
            "/places" | "/workspace" | "/runs" | "/data" | "/rw" => {
                match parse_places_command(name, args) {
                    Err(usage) => self.system(usage),
                    Ok(None) => self.places_show(),
                    Ok(Some(change)) => self.places_change(change),
                }
            }
            "/key" => {
                match parse_key_command(args.trim()) {
                    Err(usage) => self.system(usage),
                    Ok(KeyCommand::List) => self.key_list().await,
                    Ok(KeyCommand::Set { provider }) => {
                        self.system(format!(
                            "typing now goes to the '{provider}' key (hidden) — Enter stores, \
                             Esc cancels"
                        ));
                        self.key_entry = Some(KeyEntryState {
                            provider,
                            buffer: String::new(),
                        });
                    }
                    Ok(KeyCommand::Delete { provider }) => {
                        match llung_core::secrets::delete_api_key(&provider).await {
                            Ok(true) => self.system(format!("deleted {provider} API key")),
                            Ok(false) => self.system(format!("no stored {provider} key")),
                            Err(e) => self.system(format!("✗ {e}")),
                        }
                    }
                }
            }
            "/help" | "/h" | "/?" => {
                for line in Self::help_text() {
                    self.chat_panel
                        .push("system".into(), "system".into(), line, None, None);
                }
            }
            _ => {
                self.chat_panel.push(
                    "system".into(),
                    "system".into(),
                    format!("Unknown command '{name}' — try /help"),
                    None,
                    None,
                );
            }
        }
        Ok(())
    }

    /// Drain one relay-fetched image result: cache it, drop the inflight
    /// marker, redraw.
    fn handle_image_result(
        &mut self,
        db: &Database,
        cid: String,
        result: Option<(String, Vec<u8>)>,
    ) {
        self.pending_image_fetches.remove(&cid);
        match result {
            Some((_mime, data)) => self.on_image_fetched(db, &cid, &data),
            None => tracing::debug!(%cid, "image not on any relay (yet)"),
        }
    }

    /// `/stop [agent]`: abort the running turn of one agent, or of every
    /// local agent. Queued messages and watches stay.
    async fn stop_agents(&mut self, agent: &str) {
        let targets: Vec<String> = if agent.is_empty() {
            let mut all: Vec<String> = self.agent_grant_txs.keys().cloned().collect();
            all.sort();
            all
        } else {
            vec![agent.trim_start_matches('@').to_string()]
        };
        if targets.is_empty() {
            self.system("no local agents — spawn one with /agent spawn");
            return;
        }
        for name in targets {
            let busy = self
                .agent_status
                .get(&name)
                .is_some_and(|h| agent::status::snapshot(h).turn_since.is_some());
            match self.agent_grant_txs.get(&name) {
                None => self.system(format!("no local agent named '{name}'")),
                Some(_) if !busy => self.system(format!("{name}: not in a turn")),
                Some(tx) => {
                    // try_send: never block the UI on a full channel.
                    match tx.try_send(agent::AgentCommand::Stop) {
                        Ok(()) => self.system(format!("{name}: stopping the current turn…")),
                        Err(e) => self.system(format!("{name}: stop not delivered ({e})")),
                    }
                }
            }
        }
    }

    /// `/status`: what every local agent is doing, plus its watches.
    fn show_agent_status(&mut self) {
        if self.agent_status.is_empty() {
            self.system("no local agents — spawn one with /agent spawn");
            return;
        }
        let mut names: Vec<String> = self.agent_status.keys().cloned().collect();
        names.sort();
        for name in names {
            let st = agent::status::snapshot(&self.agent_status[&name]);
            self.system(st.summary());
            for w in &st.watches {
                self.system(format!("    ⏰ {w}"));
            }
            if let Some(e) = &st.last_error {
                self.system(format!("    last problem: {e}"));
            }
        }
    }

    /// Bring back, at startup, every remembered agent with unfinished
    /// business (watches or unanswered messages) — a watch set before a
    /// restart must still wake its agent.
    async fn resume_agents(&mut self, db: &Database) {
        let spawns = db.agent_spawn_load_all().unwrap_or_default();
        for (name, being_id, spec) in spawns {
            let watches = db.watch_load(&being_id).map(|w| w.len()).unwrap_or(0);
            let inbox = db.inbox_load(&being_id).map(|i| i.len()).unwrap_or(0);
            if watches + inbox == 0 || self.agent_grant_txs.contains_key(&name) {
                continue;
            }
            let spec: SpawnSpec = serde_json::from_str(&spec).unwrap_or_default();
            let topics = if spec.topics.is_empty() {
                vec![self.current_topic.clone()]
            } else {
                spec.topics.clone()
            };
            tracing::info!(agent = %name, watches, inbox, "resuming agent");
            if let Err(e) = self.spawn_agent(db, name.clone(), spec.terms, topics).await {
                self.system(format!("could not resume agent '{name}': {e}"));
            }
        }
    }

    /// `/grant list`: standing grants per local agent (round-trips into
    /// each agent's orchestrator loop).
    async fn grant_list(&mut self) {
        if self.agent_grant_txs.is_empty() {
            self.system("no local agents — spawn one with /agent spawn");
            return;
        }
        let mut names: Vec<String> = self.agent_grant_txs.keys().cloned().collect();
        names.sort();
        for name in names {
            let tx = self.agent_grant_txs.get(&name).expect("key from keys");
            let (respond, rx) = tokio::sync::oneshot::channel();
            if tx.send(agent::AgentCommand::ListGrants { respond }).await.is_err() {
                self.system(format!("{name}: agent loop unreachable"));
                continue;
            }
            match tokio::time::timeout(std::time::Duration::from_secs(2), rx).await {
                Ok(Ok(effects)) if effects.is_empty() => {
                    self.system(format!("{name}: (no standing grants)"));
                }
                Ok(Ok(effects)) => {
                    self.system(format!("{name}: {}", effects.join(", ")));
                }
                Ok(Err(_)) => self.system(format!("{name}: grant list dropped")),
                Err(_) => self.system(format!("{name}: grant list timed out")),
            }
        }
    }

    /// `/grant <effect> perpetual [agent]` / `revoke`: add or remove a
    /// standing grant. Without `agent`, applies to every local agent.
    async fn grant_change(&mut self, effect: String, agent: Option<String>, grant: bool) {
        let targets: Vec<String> = match &agent {
            Some(a) => vec![a.clone()],
            None => {
                let mut all: Vec<String> = self.agent_grant_txs.keys().cloned().collect();
                all.sort();
                all
            }
        };
        if targets.is_empty() {
            self.system("no local agents — spawn one with /agent spawn");
            return;
        }
        for name in targets {
            let Some(tx) = self.agent_grant_txs.get(&name) else {
                self.system(format!("no local agent named '{name}'"));
                continue;
            };
            let cmd = if grant {
                agent::AgentCommand::GrantStanding { effect: effect.clone() }
            } else {
                agent::AgentCommand::Revoke { effect: effect.clone() }
            };
            if tx.send(cmd).await.is_err() {
                self.system(format!("{name}: agent loop unreachable"));
            } else {
                let verb = if grant { "granted (perpetual)" } else { "revoked" };
                self.system(format!("{name}: `{effect}` {verb}"));
            }
        }
    }

    /// `/tools` output: every tool (no arg), or one tool's description,
    /// usage, and argument schema (`/tools <name>`). The list hides tools
    /// this install cannot run; asking for one by name says why.
    fn format_tool_listing(name: &str) -> Vec<String> {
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
            return vec![format!(
                "Unknown tool '{name}' — try /tools for the list"
            )];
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

    /// Every slash command, one per line, for `/help`.
    fn help_text() -> Vec<String> {
        vec![
            "Commands:".into(),
            "  /join #<topic> — switch to a topic (and subscribe)".into(),
            "  /invite <peer> [peer...] [#<topic>] [display name] — invite peers to a topic (default: current chat)".into(),
            "  /agent spawn <name> [backend=llamacpp|lemonade|kimi|kimi-coding|anthropic] [model=<id>] [thinking=low|medium|high] — spawn a local agent, then invite it like any peer".into(),
            "  /key set kimi|anthropic — store a cloud API key in your login keyring from here (hidden input); /key list · /key delete".into(),
            "  /branch — where am I in the chat tree?".into(),
            "  /branch <n> — focus the message n-back; your next message forks the chat there".into(),
            "  /branch up|down — walk to the parent / most recent child message".into(),
            "  /branch next|prev — switch to a sibling branch at the same fork".into(),
            "  /branch tip — return to the newest branch".into(),
            "  /tools [name] — list tools, or show one tool's description and arguments".into(),
            "  /agent spawn <name> again (no options) — resume an earlier agent: same identity, backend, topics, watches and unanswered messages".into(),
            "  /status — what each local agent is doing (phase, turn time, queue, watches)".into(),
            "  /stop [agent] — abort an agent's running turn (default: all); queued messages and watches stay".into(),
            "  /grant list — standing tool grants per local agent".into(),
            "  /grant <effect> perpetual [agent] — pre-authorize a tool (e.g. bash, repl, gpu:torch); agent defaults to all · or answer Y at a prompt".into(),
            "  /grant revoke <effect> [agent] — remove a standing grant".into(),
            "  /grant pending — show the permission prompt queue".into(),
            "  /key list — API keys per provider · /key set <provider> — store one (hidden input, login keyring) · /key delete <provider>".into(),
            "  /plot <csv-path> [kind=scatter|histogram|cdf] [x=col] [y=col] [z=col] — run plot_device on a file yourself".into(),
            "  /places — where agents work: workspace (code), runs (writable scratch: checkpoints, plots), data (read-only)".into(),
            "  /workspace <dir>|reset · /runs <dir>|reset · /rw add|rm <dir> · /data add|rm <dir> — change them (saved; agents are told next turn)".into(),
            "  /attach <path> [caption] — send an image".into(),
            "  /peers · /chats · /media — toggle the sidebars".into(),
            "  /theme <name | light/dark | path.json> · /theme reload — theme picker".into(),
            "  /quit — exit".into(),
            "  Ctrl+L — redraw the screen (if anything scrambled it)".into(),
            "Example — spawn an agent and ask it to plot:".into(),
            "  /agent spawn plotter backend=lemonade".into(),
            "  /invite plotter #introductions".into(),
            "  @plotter plot cos(x)*sin(y)".into(),
            "Example — fork the conversation:".into(),
            "  /branch 3          (next message replies 3 messages back)".into(),
            "  actually, let's talk about Y".into(),
            "  /branch tip        (back to the newest branch)".into(),
        ]
    }

    async fn send_attachment(
        &mut self,
        path: &std::path::Path,
        caption: Option<String>,
        db: &Database,
    ) -> Result<(), Box<dyn Error>> {
        let bytes = std::fs::read(path)?;

        let cid = generate_cid_from_bytes(&bytes)?;
        db.save_avatar_cache(&cid, &bytes)?;

        let attachment = Attachment::from_path(path.to_str().unwrap_or("unknown"), cid.clone())?;

        if let Some(tx) = &self.cmd_tx {
            tx.send(NetworkCommand::ProvideMediaCid { cid: cid.clone() })
                .await?;
            // Lightweight images (avatars, message images ≤512KB) also
            // go into the relay caches, so peers behind NATs and your
            // other devices can fetch them later.
            let mime = attachment.mime_type.clone();
            if attachment.kind == AttachmentKind::Image
                && bytes.len() <= llung_core::media::image::MAX_IMAGE_BYTES
            {
                tx.send(NetworkCommand::PublishImage {
                    cid: cid.clone(),
                    mime_type: mime,
                    data: bytes.clone(),
                })
                .await?;
            }
        }

        let my_avatar = self
            .known_peers
            .get(&self.peer_id)
            .and_then(|info| info.avatar.clone());

        if attachment.kind == AttachmentKind::Image {
            if let Some(thumb) = decode_attachment(&bytes) {
                self.chat_panel
                    .thumb_cache
                    .insert(attachment.cid.clone(), thumb);
            }
        }

        let timestamp = chrono::Utc::now().timestamp();
        let msg = ChatMessage {
            id: generate_cid_from_bytes(
                &(self.peer_id.clone() + &cid + &timestamp.to_string()).as_bytes(),
            )
            .unwrap_or_else(|_| uuid::Uuid::new_v4().to_string()),
            topic: self.current_topic.clone(),
            parent_id: None,
            sender_id: self.peer_id.clone(),
            sender_name: self.my_name.clone(),
            content: caption.clone().unwrap_or_default(),
            timestamp: timestamp as u64,
            kind: MessageKind::Media(attachment.clone()),
            attachment: Some(attachment.clone()),
        };

        db.save_message(&msg)?;
        self.dag_insert(&msg);
        self.view_ids.push(msg.id.clone());

        self.chat_panel.push(
            self.peer_id.clone(),
            self.my_name.clone(),
            msg.content.clone(),
            my_avatar,
            Some(attachment),
        );
        self.retrim_window_if_needed(db);

        if let Some(tx) = &self.cmd_tx {
            tx.send(NetworkCommand::PublishMessage {
                topic: IdentTopic::new(&self.current_topic),
                contents: serde_json::to_vec(&msg)?,
            })
            .await?;
        }

        Ok(())
    }

    async fn handle_invite_command(
        &mut self,
        args: &str,
        db: &Database,
    ) -> std::result::Result<(), String> {
        let (peer_queries, topic_id, display_name) =
            parse_invite_args(args, &self.current_topic)?;

        let mut remote_targets: Vec<PeerId> = Vec::new();

        for q in &peer_queries {
            // LOCAL AGENT: by name. It is a peer like any other — we just
            // also hold its command channel, so tell it to join directly
            // instead of sending an encrypted DM to itself.
            if let Some(tx) = self.agent_cmd_txs.get(q) {
                let _ = tx.send(NetworkCommand::SubscribeTopic {
                    topic: IdentTopic::new(&topic_id),
                }).await;
                // The network now delivers the topic; the agent LOOP
                // must also stop filtering it out, or it never answers.
                if let Some(agent_tx) = self.agent_grant_txs.get(q) {
                    let _ = agent_tx
                        .send(agent::AgentCommand::JoinTopic { topic: topic_id.clone() })
                        .await;
                }
                // Remembered, so a resumed agent answers here too.
                if let Some(mut spec) = stored_spawn(db, q) {
                    if !spec.topics.contains(&topic_id) {
                        spec.topics.push(topic_id.clone());
                        let being = db
                            .agent_spawn_load_all()
                            .ok()
                            .and_then(|all| all.into_iter().find(|(n, _, _)| n == q))
                            .map(|(_, b, _)| b);
                        if let (Some(being), Ok(json)) = (being, serde_json::to_string(&spec)) {
                            let _ = db.agent_spawn_save(q, &being, &json);
                        }
                    }
                }
                continue;
            }
            // REMOTE PEER: resolve via known_peers / DHT
            remote_targets.push(self.resolve_peer(q)?);
        }

        // ── Remote peers: encrypted DM invite ──
        for target in &remote_targets {
            let id = target.to_base58();
            let info = self.known_peers.get(&id);
            let name = info.map(|i| i.name.as_str()).unwrap_or(&id);
            let Some(pk) = info.and_then(|i| i.enc_public_key) else {
                return Err(format!("no encryption key for '{name}'"));
            };

            let payload = InvitePayload {
                topic_id: topic_id.clone(),
                encryption_key: random_hex_key(),
                display_name: display_name.clone(),
                invited_by: self.my_name.clone(),
                timestamp: chrono::Utc::now().timestamp(),
            };
            let json = serde_json::to_vec(&payload).map_err(|e| e.to_string())?;
            let encrypted = encrypt_to_public_key(&pk, &json).map_err(|e| e.to_string())?;

            let tx = self.cmd_tx.as_ref().ok_or("network not connected")?;
            tx.send(NetworkCommand::SendDirectMessage {
                target: *target,
                payload: encrypted,
            }).await.map_err(|e| e.to_string())?;
        }

        // Join the topic ourselves
        self.join_topic(&topic_id);
        self.render_topic_view(db);

        let invited_names = peer_queries.join(", ");
        self.chat_panel.push(
            "system".into(), "system".into(),
            format!("Invited {invited_names} to '{display_name}' — now in #{topic_id}"),
            None, None,
        );
        Ok(())
    }

    fn toggle_sidebar(&mut self, mode: SidebarMode) {
        if self.sidebar_mode == mode {
            self.sidebar_mode = SidebarMode::Hidden;
            self.taffy_ui.set_sidebar_visible(false);
        } else {
            self.sidebar_mode = mode;
            self.taffy_ui.set_sidebar_visible(true);
        }
    }
}

/// `/grant` subcommands, parsed for `handle_command`.
#[derive(Debug, PartialEq)]
enum GrantCommand {
    List,
    Pending,
    Grant { effect: String, agent: Option<String> },
    Revoke { effect: String, agent: Option<String> },
}

const GRANT_USAGE: &str = "Usage: /grant list | /grant <effect> perpetual [agent] | /grant revoke <effect> [agent] | /grant pending";

const KEY_USAGE: &str = "\
Usage: /key list | /key set <provider> | /key delete <provider>

Providers name a model backend's API key (currently: kimi, anthropic). Keys are
stored in the login keyring (freedesktop Secret Service — gnome-keyring
or KWallet), encrypted at rest and unlocked with your login; `/key set`
reads the key with hidden input, so it never sits in the chat history.
LLUNG_<PROVIDER>_API_KEY overrides for one shell.";

#[derive(Debug, PartialEq, Eq)]
enum KeyCommand {
    List,
    Set { provider: String },
    Delete { provider: String },
}

/// `/key` subcommands; providers mirror `llung_core::secrets`.
/// Restore the terminal (keyboard flags, raw mode, alt screen) and
/// exit. A bare `process::exit` leaves the shell in raw mode.
fn quit_cleanly() -> ! {
    {
        use std::io::Write;
        let mut out = std::io::stdout();
        let _ = out.write_all(&crate::terminal::cleanup_sequence());
        let _ = out.flush();
    }
    crossterm::terminal::disable_raw_mode().ok();
    let _ = std::io::stdout().execute(crossterm::terminal::LeaveAlternateScreen);
    std::process::exit(0);
}

fn parse_key_command(args: &str) -> Result<KeyCommand, String> {
    let parts: Vec<&str> = args.split_whitespace().collect();
    match parts.as_slice() {
        [] | ["list"] => Ok(KeyCommand::List),
        ["set", provider] => Ok(KeyCommand::Set {
            provider: provider.to_string(),
        }),
        ["delete", provider] | ["rm", provider] => Ok(KeyCommand::Delete {
            provider: provider.to_string(),
        }),
        _ => Err(KEY_USAGE.into()),
    }
}

const PLACES_USAGE: &str = "\
Usage: /places | /workspace [<dir> | reset] | /runs [<dir> | reset] | /rw [add <dir> | rm <dir>]
       | /data [add <dir> | rm <dir>]

workspace — the code agents read (writes need your approval); default:
            the launch directory
runs      — agents' writable scratch: experiment runs, checkpoints,
            plots; default: the app data dir. Must already exist (an
            unmounted drive is refused, never created)
rw        — extra read/write/exec directories, no approval needed
            (e.g. experiments/ in the workspace); as many as you like
data      — read-only input directories (CSV files, traces)

Changes are saved to ~/.config/llung/places.json. LLUNG_WORKSPACE,
LLUNG_RUNS_DIR override the saved values at launch; LLUNG_RW_BINDS and
LLUNG_RO_BINDS (colon-separated) add to them.";

/// `/places`, `/workspace`, `/runs`, `/data`. `Ok(None)` = show.
fn parse_places_command(
    name: &str,
    args: &str,
) -> Result<Option<agent::places::Change>, String> {
    use agent::places::Change;
    // Paths may contain spaces: everything after the subcommand is the
    // path; surrounding quotes are dropped.
    let unquote = |s: &str| s.trim().trim_matches('"').trim_matches('\'').to_string();
    let args = args.trim();
    match name {
        "/places" if args.is_empty() => Ok(None),
        "/workspace" | "/runs" => {
            let value = match args {
                "" => return Ok(None),
                "reset" => None,
                path => Some(unquote(path)),
            };
            Ok(Some(if name == "/workspace" {
                Change::Workspace(value)
            } else {
                Change::Runs(value)
            }))
        }
        "/data" | "/rw" => {
            let rw = name == "/rw";
            let (sub, rest) = args.split_once(char::is_whitespace).unwrap_or((args, ""));
            match (sub, unquote(rest)) {
                ("" | "list", _) => Ok(None),
                ("add", p) if !p.is_empty() => {
                    Ok(Some(if rw { Change::AddRw(p) } else { Change::AddData(p) }))
                }
                ("rm" | "remove", p) if !p.is_empty() => {
                    Ok(Some(if rw { Change::RemoveRw(p) } else { Change::RemoveData(p) }))
                }
                _ => Err(PLACES_USAGE.into()),
            }
        }
        _ => Err(PLACES_USAGE.into()),
    }
}

/// Effects are keyed by the bare tool name used in manifests
/// (`bash`, `repl`, `gpu:futhark`). `agent` defaults to all local agents.
fn parse_grant_command(args: &str) -> Result<GrantCommand, String> {
    let parts: Vec<&str> = args.split_whitespace().collect();
    match parts.as_slice() {
        ["list"] => Ok(GrantCommand::List),
        ["pending"] => Ok(GrantCommand::Pending),
        ["revoke", effect] => Ok(GrantCommand::Revoke {
            effect: effect.to_string(),
            agent: None,
        }),
        ["revoke", effect, agent] => Ok(GrantCommand::Revoke {
            effect: effect.to_string(),
            agent: Some(agent.to_string()),
        }),
        [effect, "perpetual"] => Ok(GrantCommand::Grant {
            effect: effect.to_string(),
            agent: None,
        }),
        [effect, "perpetual", agent] => Ok(GrantCommand::Grant {
            effect: effect.to_string(),
            agent: Some(agent.to_string()),
        }),
        _ => Err(GRANT_USAGE.into()),
    }
}

/// Target number of mesh-dialed peers (outbound p2p connections). With
/// deterministic single-direction dialing, a group of N members forms
/// ~N/2 outbound + N/2 inbound links per node; gossipsub's own mesh
/// targets ~6 peers, so this sits comfortably above it.
const MESH_TARGET: usize = 8;

/// Should we dial this presence-advertising peer to grow the p2p mesh?
/// Pure decision — unit tested.
///
/// - Deterministic direction (`own_machine < their_machine`): exactly
///   one side dials, halving full-mesh connections.
/// - Cap: bounds outbound connections as the group scales.
/// - Dedup: never re-dial a machine (presence repeats every 15s).
fn should_dial_for_mesh(
    own_machine: &str,
    their_machine: &str,
    mesh_dialed_count: usize,
    already_dialed: bool,
    target: usize,
) -> bool {
    !already_dialed && own_machine < their_machine && mesh_dialed_count < target
}

/// Human description of an effect tier for permission prompts.
fn tier_label(tier: agent::effects::Tier) -> &'static str {
    use agent::effects::Tier;
    match tier {
        Tier::Wasm => "",
        Tier::FsRead => " (filesystem read)",
        Tier::Edit => " (file edit)",
        Tier::ProcBash => " (sandboxed shell)",
        Tier::Repl => " (interpreter)",
        Tier::Gpu => " (GPU)",
        Tier::Host => " (host publish)",
        Tier::Net => " (network)",
    }
}

/// `/plot` paths accept the mention form too: strip a leading `@`,
/// expand `~`.
fn normalize_plot_path(token: &str) -> String {
    crate::completion::absolutize_cwd(token.strip_prefix('@').unwrap_or(token))
}

/// pi-style file mentions: tokens like `@/path/to.csv` or `@~/data.csv`
/// expand to the plain absolute path plus a small descriptor (CSV
/// shape, or byte size) so the model can call file-reading tools
/// (`plot_device`) with the path instead of transcribing the data.
fn expand_file_mentions(text: &str) -> String {
    text.split(' ').map(expand_one_mention).collect::<Vec<_>>().join(" ")
}

fn expand_one_mention(token: &str) -> String {
    let Some(rest) = token
        .strip_prefix('@')
        .filter(|r| {
            r.starts_with('/') || r.starts_with('~') || crate::completion::is_cwd_relative(r)
        })
    else {
        return token.to_string();
    };
    let expanded = crate::completion::absolutize_cwd(rest);
    let Ok(meta) = std::fs::metadata(&expanded) else {
        return token.to_string();
    };
    if !meta.is_file() {
        return token.to_string();
    }
    let desc = if rest.ends_with(".csv") {
        csv_file_desc(&expanded)
    } else {
        format!("{} bytes", meta.len())
    };
    format!("{expanded} (file: {desc})")
}

fn csv_file_desc(path: &str) -> String {
    let Ok(content) = std::fs::read_to_string(path) else {
        return "unreadable".into();
    };
    let lines: Vec<&str> = content.lines().filter(|l| !l.trim().is_empty()).collect();
    let Some(header) = lines.first() else {
        return "empty csv".into();
    };
    let cols = header.split(',').count();
    let rows = lines.len().saturating_sub(1);
    format!("csv, {cols} columns, {rows} rows")
}

/// Bytes of the budgeted summary-tree view an agent would read for
/// `messages` — a dry-run with the rule-based summarizer (no model
/// calls, so the status row stays instant). Returns None when the
/// compressor cannot run (shouldn't happen; the caller falls back).
fn compressed_view_bytes(messages: &[llung_core::network::message::ChatMessage], budget: usize) -> Option<usize> {
    use agent::history::{HeadlineSummarizer, HistoryCompressor};
    let compressor = HistoryCompressor::new(Box::new(HeadlineSummarizer::new()), budget);
    let tree = futures::executor::block_on(compressor.compress(messages));
    let view = compressor.flatten_budgeted(&tree, budget);
    Some(view.len())
}

/// 950 → "950", 3456 → "3.5k", 1_234_567 → "1.2M".
fn human_len(n: usize) -> String {
    if n < 1_000 {
        n.to_string()
    } else if n < 1_000_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    }
}

/// Parse `/invite` arguments into `(peer queries, topic id, display name)`.
/// The first `#`-prefixed token splits peers from the topic; any remaining
/// tokens become the display name (falling back to the topic id).
/// Split `/invite` args into `(peers, topic id, display name)`. The
/// `#<topic>` token is optional: without it the invite targets
/// `default_topic` (the current chat).
fn parse_invite_args(
    args: &str,
    default_topic: &str,
) -> std::result::Result<(Vec<String>, String, String), String> {
    let tokens: Vec<&str> = args.split_whitespace().collect();
    let hash_pos = tokens.iter().position(|t| t.starts_with('#'));
    let (peers, topic_id, display_name) = match hash_pos {
        Some(pos) => {
            if pos == 0 {
                return Err("name at least one peer to invite (see /peers)".into());
            }
            let topic_id = tokens[pos].trim_start_matches('#').to_string();
            if topic_id.is_empty() {
                return Err("topic name cannot be empty".into());
            }
            let display_name = if tokens.len() > pos + 1 {
                tokens[pos + 1..].join(" ")
            } else {
                topic_id.clone()
            };
            (
                tokens[..pos].iter().map(|s| s.to_string()).collect(),
                topic_id,
                display_name,
            )
        }
        None => {
            if tokens.is_empty() {
                return Err("usage: /invite <peer> [peer...] [#<topic>] [display name]".into());
            }
            // No #topic: invite to the current chat. (A custom display
            // name requires an explicit topic, since everything here is
            // peer names.)
            let topic_id = default_topic.trim_start_matches('#').to_string();
            if topic_id.is_empty() {
                return Err("no current topic — use /invite <peer> #<topic>".into());
            }
            let display_name = topic_id.clone();
            (
                tokens.iter().map(|s| s.to_string()).collect(),
                topic_id,
                display_name,
            )
        }
    };
    Ok((peers, topic_id, display_name))
}

/// Random 32-byte hex string for `InvitePayload::encryption_key`
/// (reserved for future per-topic encryption).
fn random_hex_key() -> String {
    use rand::Rng;
    let mut rng = rand_core::UnwrapErr(rand::rngs::SysRng);
    let mut bytes = [0u8; 32];
    rng.fill_bytes(&mut bytes);
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_command_parsing() {
        assert_eq!(parse_key_command(""), Ok(KeyCommand::List));
        assert_eq!(parse_key_command("list"), Ok(KeyCommand::List));
        assert_eq!(
            parse_key_command("set kimi"),
            Ok(KeyCommand::Set { provider: "kimi".into() })
        );
        assert_eq!(
            parse_key_command("delete kimi"),
            Ok(KeyCommand::Delete { provider: "kimi".into() })
        );
        assert_eq!(
            parse_key_command("rm kimi"),
            Ok(KeyCommand::Delete { provider: "kimi".into() })
        );
        assert!(parse_key_command("set").is_err());
        assert!(parse_key_command("set a b").is_err());
        assert!(parse_key_command("frobnicate kimi").is_err());
    }

    #[test]
    fn grant_command_parsing() {
        assert_eq!(parse_grant_command("list"), Ok(GrantCommand::List));
        {
            use agent::places::Change;
            let p = |n: &str, a: &str| format!("{:?}", parse_places_command(n, a));
            assert_eq!(p("/places", ""), "Ok(None)");
            assert!(p("/places", "x").starts_with("Err"));
            assert_eq!(p("/workspace", ""), "Ok(None)");
            assert_eq!(p("/workspace", "reset"), format!("{:?}", Ok::<_, String>(Some(Change::Workspace(None)))));
            assert_eq!(
                p("/runs", " \"/mnt/big drive/runs\" "),
                format!("{:?}", Ok::<_, String>(Some(Change::Runs(Some("/mnt/big drive/runs".into())))))
            );
            assert_eq!(p("/data", "add ~/Code/data"), format!("{:?}", Ok::<_, String>(Some(Change::AddData("~/Code/data".into())))));
            assert_eq!(p("/data", "rm /x"), format!("{:?}", Ok::<_, String>(Some(Change::RemoveData("/x".into())))));
            assert_eq!(p("/rw", "add experiments"), format!("{:?}", Ok::<_, String>(Some(Change::AddRw("experiments".into())))));
            assert_eq!(p("/rw", "rm /x"), format!("{:?}", Ok::<_, String>(Some(Change::RemoveRw("/x".into())))));
            assert_eq!(p("/data", ""), "Ok(None)");
            assert!(p("/data", "add").starts_with("Err"));
            assert!(p("/data", "zap /x").starts_with("Err"));
        }
        assert_eq!(parse_grant_command("pending"), Ok(GrantCommand::Pending));
        assert_eq!(
            parse_grant_command("bash perpetual"),
            Ok(GrantCommand::Grant { effect: "bash".into(), agent: None })
        );
        assert_eq!(
            parse_grant_command("repl perpetual plotter"),
            Ok(GrantCommand::Grant { effect: "repl".into(), agent: Some("plotter".into()) })
        );
        assert_eq!(
            parse_grant_command("revoke bash"),
            Ok(GrantCommand::Revoke { effect: "bash".into(), agent: None })
        );
        assert_eq!(
            parse_grant_command("revoke gpu:futhark plotter"),
            Ok(GrantCommand::Revoke {
                effect: "gpu:futhark".into(),
                agent: Some("plotter".into())
            })
        );
        assert!(parse_grant_command("").unwrap_err().contains("Usage"));
        assert!(parse_grant_command("bash").unwrap_err().contains("Usage"));
        assert!(parse_grant_command("bash forever").unwrap_err().contains("Usage"));
    }

    #[test]
    fn mesh_dialing_is_directional_capped_and_deduped() {
        // Direction: exactly one side dials.
        assert!(should_dial_for_mesh("aaa", "bbb", 0, false, 8));
        assert!(!should_dial_for_mesh("bbb", "aaa", 0, false, 8));
        assert!(!should_dial_for_mesh("aaa", "aaa", 0, false, 8), "never dial self");
        // Dedup.
        assert!(!should_dial_for_mesh("aaa", "bbb", 1, true, 8));
        // Cap.
        assert!(!should_dial_for_mesh("aaa", "zzz", 8, false, 8));
        assert!(should_dial_for_mesh("aaa", "zzz", 7, false, 8));
    }

    #[test]
    fn tier_labels_describe_effect_classes() {
        assert_eq!(tier_label(agent::effects::Tier::Wasm), "");
        assert_eq!(tier_label(agent::effects::Tier::ProcBash), " (sandboxed shell)");
        assert_eq!(tier_label(agent::effects::Tier::Gpu), " (GPU)");
    }

    #[test]
    fn parse_invite_basic() {
        let (peers, topic, display) = parse_invite_args("alice bob #book-club", "default").unwrap();
        assert_eq!(peers, vec!["alice", "bob"]);
        assert_eq!(topic, "book-club");
        assert_eq!(display, "book-club");
    }

    #[test]
    fn parse_invite_with_display_name() {
        let (peers, topic, display) =
            parse_invite_args("agent1 #book-club The Book Club", "default").unwrap();
        assert_eq!(peers, vec!["agent1"]);
        assert_eq!(topic, "book-club");
        assert_eq!(display, "The Book Club");
    }

    #[test]
    fn parse_invite_defaults_to_current_topic() {
        let (peers, topic, display) = parse_invite_args("plotter", "introductions").unwrap();
        assert_eq!(peers, vec!["plotter"]);
        assert_eq!(topic, "introductions");
        assert_eq!(display, "introductions");

        // A stray '#' on the default topic must not break anything.
        let (_, topic, _) = parse_invite_args("plotter helper", "#introductions").unwrap();
        assert_eq!(topic, "introductions");
    }

    #[test]
    fn parse_invite_requires_args() {
        assert!(
            parse_invite_args("", "introductions")
                .unwrap_err()
                .contains("usage")
        );
        // No topic given and no current topic to fall back on.
        assert!(
            parse_invite_args("alice", "")
                .unwrap_err()
                .contains("no current topic")
        );
    }

    #[test]
    fn parse_invite_requires_peers_and_topic() {
        assert!(
            parse_invite_args("#topic", "default")
                .unwrap_err()
                .contains("peer")
        );
        assert!(
            parse_invite_args("alice #", "default")
                .unwrap_err()
                .contains("empty")
        );
    }

    #[test]
    fn random_key_is_64_hex_chars() {
        let key = random_hex_key();
        assert_eq!(key.len(), 64);
        assert!(key.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn input_box_has_two_borders_and_a_status_row() {
        let theme = crate::theme::Theme::default();
        let mut buf = ratatui::buffer::Buffer::empty(ratatui::layout::Rect::new(0, 0, 40, 4));
        App::render_input_buf(&mut buf, ratatui::layout::Rect::new(0, 0, 40, 4), "hi", 2, "#t · ctx 1 msgs / 2", &theme);
        // Row 0 and row 2 are the demarcating lines; row 3 is the status.
        assert!(buf[(0, 0)].symbol() == "─");
        assert!(buf[(39, 0)].symbol() == "─");
        assert_eq!(buf[(1, 1)].symbol(), "h");
        assert!(buf[(0, 2)].symbol() == "─");
        assert!(buf[(39, 2)].symbol() == "─");
        assert!(buf[(1, 3)].symbol() == "#");
    }

    #[test]
    fn completion_popup_renders_title_and_selection() {
        let theme = crate::theme::Theme::default();
        let comp = crate::completion::for_input("/agent spawn scout backend=", 27, "")
            .expect("backend picker");
        let mut buf = ratatui::buffer::Buffer::empty(ratatui::layout::Rect::new(0, 0, 60, 6));
        crate::completion::render_picker(&mut buf, ratatui::layout::Rect::new(0, 0, 60, 6), &comp, &theme);
        // Title row carries the context; the first item shows a marker
        // at the left edge (label text starts two cells in).
        assert_eq!(buf[(2, 0)].symbol(), "s");
        assert_eq!(buf[(1, 1)].symbol(), "›");
        assert_eq!(buf[(3, 1)].symbol(), "l"); // "llamacpp"
        assert!(comp.visible_rows() <= 1 + crate::completion::MAX_VISIBLE);
        // Selection movement wraps and stays renderable.
        let mut comp = comp;
        comp.move_selection(1);
        crate::completion::render_picker(&mut buf, ratatui::layout::Rect::new(0, 0, 60, 6), &comp, &theme);
    }

    #[test]
    fn plot_paths_accept_mentions_and_tilde() {
        assert_eq!(normalize_plot_path("@~/Documents/flights.csv"), shellexpand::tilde("~/Documents/flights.csv").to_string());
        assert_eq!(normalize_plot_path("~/Documents/flights.csv"), shellexpand::tilde("~/Documents/flights.csv").to_string());
        assert_eq!(normalize_plot_path("/tmp/x.csv"), "/tmp/x.csv");
    }

    #[test]
    fn file_mentions_expand_with_csv_shape() {
        let dir = std::env::temp_dir();
        let csv = dir.join("llung-mention-test.csv");
        std::fs::write(&csv, "age,height\n30,170\n40,180\n").unwrap();

        let out = expand_file_mentions(&format!("plot @{} please", csv.display()));
        assert!(out.contains(csv.to_str().unwrap()), "{out}");
        assert!(out.contains("csv, 2 columns, 2 rows"), "{out}");

        // Agent mentions (@name) and non-files pass through untouched.
        assert_eq!(expand_file_mentions("@plotter hi"), "@plotter hi");
        assert_eq!(expand_file_mentions("@/no/such/file.csv ok"), "@/no/such/file.csv ok");

        std::fs::remove_file(&csv).ok();
    }

    #[test]
    fn tools_listing_shows_every_tool_then_details() {
        let lines = App::format_tool_listing("");
        assert!(lines[0].starts_with("Tools:"));
        for spec in agent::tools::available_tools() {
            assert!(
                lines.iter().any(|l| l.contains(spec.name)),
                "listing must include {}",
                spec.name
            );
        }

        // Detail view: description, usage, and the argument schema.
        let lines = App::format_tool_listing("artist");
        assert!(lines[0].starts_with("artist — "));
        assert!(lines.iter().any(|l| l.starts_with("usage: ")));
        let schema = lines
            .iter()
            .position(|l| l.starts_with("arguments (JSON schema):"))
            .expect("schema section");
        assert!(lines[schema + 1..].iter().any(|l| l.contains("\"seed\"")));
        assert!(lines[schema + 1..].iter().any(|l| l.contains("\"style\"")));

        assert!(App::format_tool_listing("nope")[0].contains("Unknown tool"));
    }

    #[test]
    fn human_len_scales() {
        assert_eq!(human_len(950), "950");
        assert_eq!(human_len(3_456), "3.5k");
        assert_eq!(human_len(1_234_567), "1.2M");
    }
}
