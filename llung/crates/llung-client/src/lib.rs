//! llung-client: the headless app core extracted from `tui::App`.
//!
//! Frontends (TUI, CLI, FFI) embed [`ClientCore`], drive it from their
//! own event loop, and render the [`ClientEvent`]s it emits. No
//! terminal or UI dependencies here — that is the whole point of B1
//! (see B1-CLIENT-EXTRACTION.md).

use libp2p::{PeerId, gossipsub::IdentTopic};
use llung_core::app::LlungApp;
use llung_core::config::CoreConfig;
use llung_core::identity::being::Being;
use llung_core::identity::machine::MachineIdentity;
use llung_core::network::{NetworkCommand, NetworkEvent};
use llung_core::network::message::ChatMessage;
use llung_core::storage::dag::ChatDag;
use llung_core::storage::db::Database;
use std::collections::{HashMap, HashSet, VecDeque};
use tokio::sync::mpsc;

pub mod agents;
pub mod commandimpls;
pub mod completion;
pub mod input;
pub mod local;
pub mod commands;
pub mod host;
pub mod network;
pub mod remote;
pub mod paths;
pub mod perm;
pub mod spawn;
pub mod util;

/// The topic every client starts in. One definition, used by
/// `ClientCore::new` and by frontends that let the user override it
/// (CLI `--topic`, the FFI `ClientConfig.topic`).
pub const DEFAULT_TOPIC: &str = "introductions";

/// What a frontend should do with a stored message.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum ViewDisposition {
    /// Extends (or is on) the focused branch: render it.
    Render,
    /// Same topic, different branch: show the "other branch" hint.
    OtherBranch,
    /// Another topic: stored, not shown.
    OffTopic,
}

/// Core → frontend signals, drained after every core call. Order is
/// the order the old code performed its side effects.
#[derive(Debug, serde::Serialize)]
pub enum ClientEvent {
    /// A chat-panel system line (was `App::system` / `report_error`).
    Notice(String),
    /// The terminal may have been scribbled on: full repaint.
    Repaint,
    /// The status row should be considered stale.
    StatusDirty,
    /// A message was persisted; how (and whether) to render it.
    MessageStored {
        msg: ChatMessage,
        view: ViewDisposition,
    },
    /// History sync merged `new_count` unseen messages.
    HistoryMerged { new_count: usize },
    /// An image landed in the media cache (avatars/thumbnails redraw).
    ImageCached { cid: String },
    /// A known peer's display name changed (presence after messages).
    PeerRenamed { being_id: String, name: String },
    /// We joined a topic: rebuild the view for it.
    TopicJoined { topic: String },
    /// A decrypted direct message that is not a protocol payload.
    DirectMessage {
        sender_id: String,
        name: String,
        text: String,
    },
    /// Plan C6: a remote permission prompt forwarded from a host we own
    /// (this device is a paired device of the owner). The UI shows the
    /// same sheet as a local prompt; answer with `answer_remote`.
    RemotePermissionAsk {
        request_id: String,
        agent: String,
        effect: String,
        tier: String,
        summary: String,
        allow_standing: bool,
        expires_at: i64,
        host_machine: String,
    },
    /// Plan C6: a remote prompt was settled elsewhere — dismiss the sheet.
    RemotePermissionSettled { request_id: String },
}

/// Topic names as users write them: `#lab` and ` lab ` both mean `lab`.
/// Empty falls back to [`DEFAULT_TOPIC`].
pub fn normalize_topic(raw: &str) -> String {
    let t = raw.trim().trim_start_matches('#').trim();
    if t.is_empty() {
        DEFAULT_TOPIC.to_string()
    } else {
        t.to_string()
    }
}

/// A peer as the app core knows it. The UI thumbnail cache lives in
/// the frontend (B1-CLIENT-EXTRACTION.md §2.3).
#[derive(Clone, Debug)]
pub struct PeerRecord {
    pub name: String,
    pub avatar_cid: Option<String>,
    /// X25519 key learned from presence; required to encrypt DMs to them.
    pub enc_public_key: Option<[u8; 32]>,
    /// Plan C4 (measure): the last connection to this peer arrived
    /// through a relay circuit rather than directly. None = never
    /// observed. The direct-vs-relayed ratio decides whether more NAT
    /// work is worth it, so the peer list shows it.
    pub relayed: Option<bool>,
}

/// The app logic extracted from `tui::App`: identity, network
/// startup, topics, peers, agents, permissions and the chat DAG.
/// Embed it; render its events.
pub struct ClientCore {
    pub config: CoreConfig,
    pub machine: MachineIdentity,
    // Created lazily, once an account exists and the network starts.
    pub cmd_tx: Option<mpsc::Sender<NetworkCommand>>,
    pub my_name: String,

    pub chats: Vec<String>,
    pub current_topic: String,

    pub peer_id: String,
    pub known_peers: HashMap<String, PeerRecord>,
    /// Local agents spawned via `/agent spawn`: name -> the command
    /// channel of the agent's own network stack. Everything else about
    /// an agent (being_id, avatar, presence) lives in `known_peers`,
    /// same as any remote peer — this is the only peer-specific extra.
    pub agent_cmd_txs: HashMap<String, mpsc::Sender<NetworkCommand>>,
    /// `/grant` commands into each local agent's orchestrator loop.
    pub agent_grant_txs: HashMap<String, mpsc::Sender<agent_api::AgentCommand>>,
    /// What each local agent is doing (shared with its loop): `/status`
    /// and the status row read it, even while the loop is mid-turn.
    pub agent_status: HashMap<String, agent_api::status::StatusHandle>,
    /// A permission prompt awaiting the operator's y/Y/n (see
    /// `agent_api::permissions::PermissionRequest`). While set, keys are
    /// intercepted by the frontend before any editing.
    pub pending_perm: Option<agent_api::permissions::PermissionRequest>,
    /// Prompts waiting behind `pending_perm` (concurrent agents).
    pub perm_queue: VecDeque<agent_api::permissions::PermissionRequest>,
    /// Our account's being_id — presence from the SAME being on a
    /// different machine is one of our other devices; dial it so the
    /// history-exchange protocol can sync the account across devices.
    pub self_being_id: String,
    /// Device addresses already dialed (dedup for presence redials).
    pub dialed_self_addrs: HashSet<String>,
    /// Machines already mesh-dialed (general peers, not own devices).
    pub mesh_dialed: HashSet<String>,
    /// Image cids already requested from the relays (dedup set).
    pub pending_image_fetches: HashSet<String>,
    /// Relay-fetch completions: (cid, Some((mime, bytes)) | None).
    pub image_result_tx: mpsc::Sender<(String, Option<(String, Vec<u8>)>)>,
    /// Receiver half of `image_result_tx`; drained by the frontend.
    pub image_result_rx: Option<mpsc::Receiver<(String, Option<(String, Vec<u8>)>)>>,
    /// Per-topic focus in the chat DAG: the message whose ancestor chain
    /// fills the panel (the "current branch"). Follows live messages
    /// that extend the chain; `/branch` moves it; the entry is created
    /// lazily by the first view render (following the topic's tip).
    pub branch_cursors: HashMap<String, String>,
    /// Per-topic membership set of the focused branch view (the ids
    /// `dag.context_chain` would return): lets the live path answer
    /// "is this message's parent on the branch?" in O(1) instead of an
    /// O(chain) `is_on_branch` walk per message — quadratic over a long
    /// research session. Rebuilt when the focus is set explicitly
    /// (`focus_branch`); live appends only grow it (`follow_message`).
    view_members: HashMap<String, HashSet<String>>,
    /// Status row needs a recompute. Set per incoming message; drained
    /// on the frontend's tick — a recompute walks AND re-compresses the
    /// whole branch (O(history bytes)), so bursts of gossipsub traffic
    /// must coalesce, not re-run per message.
    status_dirty: bool,
    /// Sender half of the local agents' streaming channel; created by
    /// the frontend loop, cloned into every spawned agent.
    pub stream_tx: Option<mpsc::Sender<agent_api::AgentStream>>,
    /// Sender half of the app-wide permission channel; cloned into
    /// every spawned agent. Requests arrive on the receiver in the
    /// frontend loop.
    pub perm_tx: Option<mpsc::Sender<agent_api::permissions::PermissionRequest>>,
    /// The status row under the input (topic, agents, context length),
    /// recomputed when something relevant changes.
    pub status_line: String,
    /// In-memory chat DAG, built once then kept fresh with `dag_insert`
    /// as messages arrive. Replaces the old `db.load_dag()` that rescanned
    /// the entire messages table on every keystroke/message — the source
    /// of the research-scale lag.
    pub dag: Option<ChatDag>,
    /// Machine peer id → last transport flag (connected? relayed?),
    /// plan C4. Kept even before presence maps the machine to a being,
    /// so the stamping happens whenever either side arrives first.
    pub last_transports: HashMap<String, Option<bool>>,
    /// Machine peer id → being id, learned from presence (the transport
    /// events speak machine ids; the peer list is keyed by being id).
    /// Plan C2's cached certs extend this to remote devices.
    pub machine_beings: HashMap<String, String>,
    /// Plan C6: machine peer id → X25519 DM encryption key (from
    /// presence), so the host can seal forwarded prompts to the owner's
    /// other devices.
    pub machine_enc_keys: HashMap<String, [u8; 32]>,
    /// Plan C6: the host's approval state machine for forwarded prompts.
    pub remote: llung_core::identity::remote::RemoteApprovalTracker,
    /// Plan C6: request_id → (registered_at, forwarded). A prompt is
    /// forwarded immediately in headless mode, else after a short local
    /// grace period so a present operator can answer first.
    pub remote_timing: HashMap<String, (std::time::Instant, bool)>,
    /// Plan C6: forward without the local grace period (headless host).
    pub remote_forward_immediate: bool,
    /// Plan C6 (device side): remote asks awaiting this device's answer,
    /// request_id → the ask (carries the host machine to reply to).
    pub remote_asks: HashMap<String, llung_core::identity::remote::PermissionAsk>,
    /// Core → frontend signals; drained with [`Self::take_events`].
    outbox: Vec<ClientEvent>,
}

impl ClientCore {
    /// `config.chat_topic` is the start topic: it is normalized here
    /// (trimmed, `#` stripped, empty → [`DEFAULT_TOPIC`]) and written
    /// back into `config`, so the topic the UI shows and the topic the
    /// network subscribes to (`start_network` → `LlungApp::init`) are
    /// always the same string.
    pub fn new(mut config: CoreConfig, machine: MachineIdentity) -> Self {
        let (image_tx, image_rx) = mpsc::channel::<(String, Option<(String, Vec<u8>)>)>(32);
        let topic = normalize_topic(&config.chat_topic);
        config.chat_topic = topic.clone();
        Self {
            config,
            peer_id: machine.peer_id.to_base58(),
            machine,
            cmd_tx: None,
            my_name: String::new(),
            chats: vec![topic.clone()],
            current_topic: topic,
            known_peers: HashMap::new(),
            agent_cmd_txs: HashMap::new(),
            agent_grant_txs: HashMap::new(),
            agent_status: HashMap::new(),
            pending_perm: None,
            perm_queue: VecDeque::new(),
            self_being_id: String::new(),
            dialed_self_addrs: HashSet::new(),
            mesh_dialed: HashSet::new(),
            pending_image_fetches: HashSet::new(),
            image_result_tx: image_tx,
            image_result_rx: Some(image_rx),
            branch_cursors: HashMap::new(),
            view_members: HashMap::new(),
            status_dirty: true,
            stream_tx: None,
            perm_tx: None,
            status_line: String::new(),
            dag: None,
            machine_beings: HashMap::new(),
            machine_enc_keys: HashMap::new(),
            remote: llung_core::identity::remote::RemoteApprovalTracker::new(),
            remote_timing: HashMap::new(),
            remote_forward_immediate: false,
            remote_asks: HashMap::new(),
            last_transports: HashMap::new(),
            outbox: Vec::new(),
        }
    }

    /// Queue a system message for the frontend (was `App::system`).
    pub fn notice(&mut self, text: impl Into<String>) {
        self.outbox.push(ClientEvent::Notice(text.into()));
    }

    /// Queue an event for the frontend.
    pub fn emit(&mut self, ev: ClientEvent) {
        self.outbox.push(ev);
    }

    /// Take the pending events; the frontend renders them in order.
    pub fn take_events(&mut self) -> Vec<ClientEvent> {
        std::mem::take(&mut self.outbox)
    }

    /// Lazily build and cache the global chat DAG. After the first load
    /// it is kept current by `dag_insert`, so hot paths never rescan.
    pub fn ensure_dag(&mut self, db: &Database) {
        if self.dag.is_none() {
            self.dag = Some(db.load_dag().unwrap_or_default());
        }
    }

    /// Fold a newly saved/received message into the cached DAG. Idempotent
    /// (re-delivered ids are ignored, matching the DB's INSERT OR IGNORE).
    /// A no-op until the DAG is first built — the message is already in
    /// the DB, so the next `ensure_dag` picks it up.
    pub fn dag_insert(&mut self, msg: &ChatMessage) {
        if let Some(dag) = self.dag.as_mut() {
            if !dag.nodes.contains_key(&msg.id) {
                dag.insert(msg.clone());
            }
        }
    }

    /// True when the cached DAG already holds this message id.
    pub fn dag_has(&self, id: &str) -> bool {
        self.dag.as_ref().is_some_and(|d| d.nodes.contains_key(id))
    }

    /// Rebuild `topic`'s branch-membership set from the cached DAG —
    /// the ids of the cursor's `context_chain`. Callers ensure the DAG
    /// first; a missing cursor yields an empty set.
    fn rebuild_view_members(&mut self, topic: &str) {
        let members = self
            .branch_cursors
            .get(topic)
            .and_then(|focus| {
                self.dag
                    .as_ref()
                    .map(|dag| dag.context_chain(focus).iter().map(|m| m.id.clone()).collect())
            })
            .unwrap_or_default();
        self.view_members.insert(topic.to_string(), members);
    }

    /// Set the branch focus explicitly (`/branch` moves, view rebuilds)
    /// and recompute the membership set — the view may shrink here, so
    /// an incremental grow is not enough.
    pub fn focus_branch(&mut self, topic: &str, focus: String) {
        self.branch_cursors.insert(topic.to_string(), focus);
        self.rebuild_view_members(topic);
        self.status_dirty = true;
    }

    /// Drop the focus and its membership set (`/branch tip` on an empty
    /// topic, or a topic switch into empty history).
    pub fn clear_branch(&mut self, topic: &str) {
        self.branch_cursors.remove(topic);
        self.view_members.remove(topic);
        self.status_dirty = true;
    }

    /// The live-append path: the rendered message becomes the cursor
    /// and joins the membership set. The branch view only grows here
    /// (the new message's chain contains the old view), so no rebuild.
    pub fn follow_message(&mut self, topic: &str, id: &str) {
        if !self.view_members.contains_key(topic) {
            self.rebuild_view_members(topic);
        }
        self.branch_cursors.insert(topic.to_string(), id.to_string());
        self.view_members
            .entry(topic.to_string())
            .or_default()
            .insert(id.to_string());
        self.status_dirty = true;
    }

    /// O(1) "is `id` part of `topic`'s focused branch view?" — the hot
    /// test for incoming conversational traffic. False when the topic
    /// has no focus, matching the old `is_on_branch` guard.
    pub fn view_contains(&mut self, topic: &str, id: &str) -> bool {
        if self.branch_cursors.get(topic).is_none() {
            return false;
        }
        if !self.view_members.contains_key(topic) {
            self.rebuild_view_members(topic);
        }
        self.view_members.get(topic).is_some_and(|m| m.contains(id))
    }

    /// The live-view membership test for an incoming message's parent:
    /// the O(1) set first, and on a miss the DAG itself (`is_on_branch`,
    /// the exact test the panel view uses). The cached set is only an
    /// approximation — it is rebuilt on focus changes while live
    /// appends merely grow it, and gossip delivers messages out of
    /// order — so trusting a miss blindly flags one message "another
    /// branch" and then cascades the flag down its whole subtree. A
    /// confirmed on-branch hit re-syncs the cache instead.
    pub fn parent_in_view(&mut self, topic: &str, parent: &str) -> bool {
        if self.view_contains(topic, parent) {
            return true;
        }
        let on_branch = match (self.branch_cursors.get(topic), self.dag.as_ref()) {
            (Some(focus), Some(dag)) => dag.is_on_branch(focus, parent),
            _ => false,
        };
        if on_branch {
            // The cache was stale; rebuild it from the focus so the
            // rest of this subtree classifies in O(1) again.
            self.rebuild_view_members(topic);
        }
        on_branch
    }

    /// Focus the current topic's branch view and return its message
    /// ids, oldest first: the context chain of the branch cursor, or of
    /// the topic's tip when no cursor is set. An empty topic clears the
    /// focus and returns nothing.
    pub fn focus_topic_view(&mut self, db: &Database) -> Vec<String> {
        self.ensure_dag(db);
        let topic = self.current_topic.clone();
        let resolved = {
            let dag = self.dag.as_ref().expect("ensured");
            self.branch_cursors
                .get(&topic)
                .cloned()
                .or_else(|| dag.tip_of(&topic))
                .map(|focus| {
                    let ids: Vec<String> =
                        dag.context_chain(&focus).iter().map(|m| m.id.clone()).collect();
                    (focus, ids)
                })
        };
        match resolved {
            Some((focus, ids)) => {
                self.focus_branch(&topic, focus);
                ids
            }
            None => {
                self.clear_branch(&topic);
                Vec::new()
            }
        }
    }

    /// The newest `limit` messages of the current topic's branch view,
    /// oldest first, and how many older ones the view holds. Focuses
    /// the view like [`Self::focus_topic_view`].
    pub fn topic_history(&mut self, db: &Database, limit: usize) -> (Vec<ChatMessage>, usize) {
        let ids = self.focus_topic_view(db);
        let earlier = ids.len().saturating_sub(limit);
        let dag = self.dag.as_ref().expect("ensured");
        let messages = ids[earlier..]
            .iter()
            .filter_map(|id| dag.nodes.get(id).map(|n| n.message.clone()))
            .collect();
        (messages, earlier)
    }

    /// Flag the status row stale; the frontend recomputes it on its
    /// tick, coalescing bursts of incoming messages into one recompute.
    pub fn mark_status_dirty(&mut self) {
        self.status_dirty = true;
    }

    /// Recompute the status row when it is stale (see
    /// [`Self::update_status_line`] — too expensive to run per message).
    pub fn refresh_status_if_dirty(&mut self, db: &Database) {
        if self.status_dirty {
            self.status_dirty = false;
            self.update_status_line(db);
        }
    }

    /// Recompute the status row: current topic, local agents, and the
    /// context an agent would read on the focused branch — the
    /// budgeted summary-tree view, not the raw chat bytes. The size is
    /// a deterministic dry-run with the rule-based summarizer (no model
    /// calls); the agent's own summaries differ in wording, not in
    /// shape or budget.
    pub fn update_status_line(&mut self, db: &Database) {
        const CONTEXT_BUDGET: usize = agent_api::models::DEFAULT_CONTEXT_BUDGET;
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
                    (view.len(), local::compressed_view_bytes(&messages, CONTEXT_BUDGET))
                })
        };
        // Agents are appended live at draw time (`agents_status`).
        let mut left = format!("#{}", self.current_topic);
        left.push_str(&match ctx {
            Some((0, _)) | None => " · ctx empty".to_string(),
            Some((n, Some(bytes))) => {
                format!(" · ctx {n} msgs · view {}/{}", util::human_len(bytes), util::human_len(CONTEXT_BUDGET))
            }
            Some((n, None)) => format!(" · ctx {n} msgs"),
        });
        self.status_line = left;
    }

    /// Adopt an account into the core (display name, own peer entry).
    /// The frontend re-creates its chat panel at the call site.
    pub fn setup_identity(&mut self, being: &Being) {
        self.my_name = being.human_name.clone();
        self.self_being_id = being.being_id.clone();
        self.known_peers.insert(
            self.peer_id.clone(),
            PeerRecord {
                name: being.human_name.clone(),
                avatar_cid: being.avatar_cid.clone(),
                enc_public_key: None, // lazy loaded
                relayed: None,
            },
        );
    }

    /// Start the network core now that a Being exists.
    pub async fn start_network(
        &mut self,
        being: Being,
    ) -> Result<mpsc::Receiver<NetworkEvent>, Box<dyn std::error::Error>> {
        let (llung_app, event_rx) =
            LlungApp::init(self.config.clone(), self.machine.clone(), being).await?;
        self.cmd_tx = Some(llung_app.command_tx());
        // Plan C3: hand the engine every topic key we hold so it can
        // seal/open the private topics we are members of.
        self.push_all_topic_keys();
        if !llung_app.dns_available {
            self.notice(
                "No DNS (offline?): local peers only. Restart llung after reconnecting \
                 to reach peers by DNS name.",
            );
        }
        Ok(event_rx)
    }

    /// Join a topic: track it in the chats sidebar, switch to it, and
    /// subscribe the network. Idempotent — safe to call on every invite.
    /// Switch to (and subscribe) a topic. Unlike [`ClientCore::new`], a
    /// blank name is a NO-OP here — it must never silently jump to the
    /// default topic.
    pub fn join_topic(&mut self, topic_id: &str) {
        if topic_id.trim().trim_start_matches('#').trim().is_empty() {
            return;
        }
        let topic_id = normalize_topic(topic_id);
        if !self.chats.iter().any(|t| *t == topic_id) {
            self.chats.push(topic_id.clone());
        }
        self.current_topic = topic_id.clone();
        if let Some(tx) = &self.cmd_tx {
            let _ = tx.try_send(NetworkCommand::SubscribeTopic {
                topic: IdentTopic::new(topic_id.clone()),
            });
        }
        // Plan C3: a private topic we already hold a key for must be
        // sealed/opened by the engine from the moment we (re)join it.
        if let Some(key) = self.load_topic_key(&topic_id) {
            self.push_topic_key(&topic_id, key);
        }
    }

    // ── per-topic keys (plan C3) ──

    /// Open a short-lived connection to the account DB (the client does
    /// not own the handle; the frontend does).
    fn open_db(&self) -> Option<llung_core::storage::db::Database> {
        self.config
            .db_path
            .to_str()
            .and_then(|p| llung_core::storage::db::Database::open(p).ok())
    }

    fn load_topic_key(&self, topic: &str) -> Option<[u8; 32]> {
        self.open_db()?.topic_key_load(topic).ok().flatten()
    }

    /// Tell the engine to seal/open this topic with `key`.
    fn push_topic_key(&self, topic: &str, key: [u8; 32]) {
        if let Some(tx) = &self.cmd_tx {
            let _ = tx.try_send(NetworkCommand::SetTopicKey {
                topic: IdentTopic::new(topic),
                key,
            });
        }
    }

    /// Persist a topic key and push it to the engine (invite/join path).
    pub fn set_topic_key(&self, topic: &str, key: [u8; 32]) {
        if let Some(db) = self.open_db() {
            let _ = db.topic_key_save(topic, &key);
        }
        self.push_topic_key(topic, key);
    }

    /// The shared key for a topic: reuse the stored one, or mint and
    /// persist a fresh one. ONE key per topic, so every invitee of the
    /// same topic can read each other (plan C3).
    pub fn ensure_topic_key(&self, topic: &str) -> [u8; 32] {
        if let Some(k) = self.load_topic_key(topic) {
            self.push_topic_key(topic, k);
            return k;
        }
        let k = llung_core::network::topic_crypto::TopicKey::generate().0;
        self.set_topic_key(topic, k);
        k
    }

    /// Push every stored topic key to the engine (startup).
    fn push_all_topic_keys(&self) {
        if let Some(db) = self.open_db() {
            if let Ok(keys) = db.topic_keys_all() {
                for (topic, key) in keys {
                    self.push_topic_key(&topic, key);
                }
            }
        }
    }

    /// Resolve a peer query (exact name, case-insensitive, or a peer-id
    /// prefix of at least 4 characters) to a PeerId. Self is excluded.
    pub fn resolve_peer(&self, query: &str) -> std::result::Result<PeerId, String> {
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

    pub fn resolve_name(&self, sender: &PeerId) -> String {
        let id = sender.to_base58();
        self.known_peers
            .get(&id)
            .map(|info| info.name.clone())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| id[..8.min(id.len())].to_string())
    }

    /// Send one Dial command; unparsable addresses are skipped (logged).
    pub fn dial_addr(&self, addr: &str) {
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

    /// Fire a `GetImage` at the relays unless one is already inflight
    /// for this cid. Results are handled where `image_result_rx` is
    /// drained (see the frontend loop).
    pub fn fetch_image_from_relays(&mut self, cid: &str) {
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use llung_core::identity::machine::MachineIdentity;

    fn machine() -> MachineIdentity {
        let keypair = libp2p::identity::Keypair::generate_ed25519();
        let peer_id = keypair.public().to_peer_id();
        MachineIdentity {
            keypair,
            peer_id,
            device_name: "test-device".to_string(),
            being_id: String::new(),
        }
    }

    /// The configured start topic wins over the default, and is
    /// normalized the same way for the UI and the network.
    #[test]
    fn start_topic_comes_from_the_config() {
        let cfg = |topic: &str| CoreConfig {
            db_path: "/tmp/x.db".into(),
            chat_topic: topic.to_string(),
            relays: Vec::new(),
        };

        let core = ClientCore::new(cfg("lab"), machine());
        assert_eq!(core.current_topic, "lab");
        assert_eq!(core.config.chat_topic, "lab", "network subscribes to the same topic");
        assert_eq!(core.chats, vec!["lab".to_string()]);

        // User spellings normalize identically in both places.
        let core = ClientCore::new(cfg("  #Lab-Room "), machine());
        assert_eq!(core.current_topic, "Lab-Room");
        assert_eq!(core.config.chat_topic, "Lab-Room");

        // Empty falls back to the default.
        let core = ClientCore::new(cfg(""), machine());
        assert_eq!(core.current_topic, DEFAULT_TOPIC);
        assert_eq!(core.config.chat_topic, DEFAULT_TOPIC);
    }

    #[test]
    fn join_topic_normalizes_and_dedupes() {
        let mut core = ClientCore::new(
            CoreConfig {
                db_path: "/tmp/x.db".into(),
                chat_topic: "introductions".into(),
                relays: Vec::new(),
            },
            machine(),
        );
        core.join_topic("#lab");
        assert_eq!(core.current_topic, "lab");
        core.join_topic("lab");
        assert_eq!(core.chats, vec!["introductions".to_string(), "lab".to_string()]);
        core.join_topic("   ");
        assert_eq!(core.current_topic, "lab", "an empty topic changes nothing");
    }
}
