//! llung-ffi — the UniFFI bridge between Rust and the Swift apps
//! (B3). Renamed from `ios-bridge`: it serves macOS and iOS alike.
//!
//! Shape: ONE [`Client`] object per app, owning the single tokio
//! runtime for the process. The object is a thin command sender; an
//! actor task owns the [`ClientCore`] and the SQLite handle, runs the
//! same select loop the TUI and CLI run, and pushes every
//! [`ClientEvent`] out through the [`EventListener`] callback the
//! foreign side implements (Swift wraps it in an `AsyncStream`).
//!
//! No app logic lives here: commands go in, core events come out, and
//! the only transformation is the DTO mapping at the boundary.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use llung_client::input::FrontendAction;
use llung_client::{ClientCore, ClientEvent, ViewDisposition, DEFAULT_TOPIC};
use llung_core::config::CoreConfig;
use llung_core::identity::being::{create_local_being, BeingKind};
use llung_core::network::message::{Attachment, ChatMessage, MessageKind};
use llung_core::network::NetworkEvent;
use llung_core::storage::db::Database;
use tokio::runtime::Runtime;
use tokio::sync::mpsc;

uniffi::setup_scaffolding!();

/// Whether this build can host agents on the device. Where it cannot,
/// `spawn_agent` posts a notice and spawns nothing.
#[uniffi::export]
pub fn local_agents_supported() -> bool {
    llung_client::local::SUPPORTED
}

// ─────────────────────────────────────────────────────────────────────
// Errors
// ─────────────────────────────────────────────────────────────────────

#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum FfiError {
    #[error("the client is not running any more")]
    Closed,
    #[error("startup failed: {message}")]
    Startup { message: String },
    #[error("the client did not answer within {secs}s")]
    Timeout { secs: u64 },
    #[error("{message}")]
    Refused { message: String },
}

// ─────────────────────────────────────────────────────────────────────
// Data types crossing the boundary
// ─────────────────────────────────────────────────────────────────────

/// Startup configuration. Swift owns the paths: on iOS everything must
/// live inside the app container, so `dirs` is never consulted here.
#[derive(Debug, uniffi::Record)]
pub struct ClientConfig {
    /// Absolute path of the account SQLite database.
    pub db_path: String,
    /// Start topic; `None` = the client default (`introductions`).
    pub topic: Option<String>,
    /// Relay multiaddrs (`LLUNG_RELAY` on the desktop clients). Phones
    /// behind CGNAT need at least one.
    pub relays: Vec<String>,
    /// Restore every remembered agent at startup. Desktop hosts say
    /// true; iOS says false — agents run on a desktop peer there.
    pub restore_agents: bool,
}

#[derive(Debug, Clone, uniffi::Enum)]
pub enum ViewDto {
    Render,
    OtherBranch,
    OffTopic,
}

impl From<ViewDisposition> for ViewDto {
    fn from(v: ViewDisposition) -> Self {
        match v {
            ViewDisposition::Render => ViewDto::Render,
            ViewDisposition::OtherBranch => ViewDto::OtherBranch,
            ViewDisposition::OffTopic => ViewDto::OffTopic,
        }
    }
}

#[derive(Debug, Clone, uniffi::Enum)]
pub enum MessageKindDto {
    Human,
    Agent,
    System,
    Notes,
    Media,
    ToolCall { tool_name: String, arguments: String },
    ToolResponse { tool_name: String, error: bool },
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct AttachmentDto {
    pub cid: String,
    pub filename: String,
    pub mime_type: String,
    pub size_bytes: u64,
    pub kind: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
}

impl From<&Attachment> for AttachmentDto {
    fn from(a: &Attachment) -> Self {
        Self {
            cid: a.cid.clone(),
            filename: a.filename.clone(),
            mime_type: a.mime_type.clone(),
            size_bytes: a.size_bytes,
            kind: format!("{:?}", a.kind),
            width: a.width,
            height: a.height,
        }
    }
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct MessageDto {
    pub id: String,
    pub topic: String,
    pub sender_id: String,
    pub sender_name: String,
    pub content: String,
    pub kind: MessageKindDto,
    pub parent_id: Option<String>,
    pub attachment: Option<AttachmentDto>,
    pub timestamp: u64,
}

fn message_dto(msg: &ChatMessage) -> MessageDto {
    let kind = match &msg.kind {
        MessageKind::Human => MessageKindDto::Human,
        MessageKind::Agent => MessageKindDto::Agent,
        MessageKind::System => MessageKindDto::System,
        MessageKind::Notes => MessageKindDto::Notes,
        MessageKind::Media(_) => MessageKindDto::Media,
        MessageKind::ToolCall {
            tool_name,
            arguments,
        } => MessageKindDto::ToolCall {
            tool_name: tool_name.clone(),
            arguments: arguments.clone(),
        },
        MessageKind::ToolResponse {
            tool_name, error, ..
        } => MessageKindDto::ToolResponse {
            tool_name: tool_name.clone(),
            error: *error,
        },
    };
    MessageDto {
        id: msg.id.clone(),
        topic: msg.topic.clone(),
        sender_id: msg.sender_id.clone(),
        sender_name: msg.sender_name.clone(),
        content: msg.content.clone(),
        kind,
        parent_id: msg.parent_id.clone(),
        attachment: msg.attachment.as_ref().map(AttachmentDto::from),
        timestamp: msg.timestamp,
    }
}

#[derive(Debug, Clone, uniffi::Enum)]
pub enum StreamState {
    Working,
    Thought,
    Delta,
    Retract,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct PermissionPromptDto {
    pub agent_name: String,
    pub agent_id: String,
    pub effect: String,
    pub tier: String,
    pub summary: String,
    /// False when the tier forbids standing grants: the UI must not
    /// offer "always" (mirrors `PermissionRequest::allow_standing`).
    pub allow_standing: bool,
}

/// Identity of a prompt for transition tracking (see `sync_prompt`).
fn prompt_key(p: &PermissionPromptDto) -> String {
    format!("{}\u{0}{}\u{0}{}", p.agent_id, p.effect, p.summary)
}

fn prompt_dto(req: &agent_api::permissions::PermissionRequest) -> PermissionPromptDto {
    PermissionPromptDto {
        agent_name: req.agent_name.clone(),
        agent_id: req.agent_id.clone(),
        effect: req.effect.clone(),
        tier: format!("{:?}", req.tier),
        summary: req.summary.clone(),
        allow_standing: req.allow_standing,
    }
}

/// Plan C6: a remote kill-switch action (mirrors
/// `llung_core::identity::remote::CommandAction`).
#[derive(Debug, Clone, uniffi::Enum)]
pub enum RemoteActionDto {
    Revoke { agent: Option<String>, effect: String },
    StopAgent { agent: Option<String> },
    StopRun { agent: String, run: String },
}

impl From<RemoteActionDto> for llung_core::identity::remote::CommandAction {
    fn from(a: RemoteActionDto) -> Self {
        use llung_core::identity::remote::CommandAction as C;
        match a {
            RemoteActionDto::Revoke { agent, effect } => C::Revoke { agent, effect },
            RemoteActionDto::StopAgent { agent } => C::StopAgent { agent },
            RemoteActionDto::StopRun { agent, run } => C::StopRun { agent, run },
        }
    }
}

#[derive(Debug, Clone, uniffi::Enum)]
pub enum PermissionAnswerDto {
    Once,
    Standing,
    Deny,
}

impl From<PermissionAnswerDto> for agent_api::permissions::PermissionAnswer {
    fn from(a: PermissionAnswerDto) -> Self {
        use agent_api::permissions::PermissionAnswer as A;
        match a {
            PermissionAnswerDto::Once => A::Once,
            PermissionAnswerDto::Standing => A::Standing,
            PermissionAnswerDto::Deny => A::Deny,
        }
    }
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct PeerDto {
    pub id: String,
    pub name: String,
    pub avatar_cid: Option<String>,
    /// True when this peer can receive encrypted DMs (invite needs it).
    pub can_dm: bool,
    /// Plan C4 (measure): last connection arrived through a relay
    /// circuit. `None` = never observed. The UIs badge these peers so
    /// the direct-vs-relayed ratio is visible.
    pub relayed: Option<bool>,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct AgentDto {
    pub name: String,
    /// One-line live status (phase, turn time, queue).
    pub status: String,
}

/// Everything a renderer needs to draw the current state. Cheap to
/// build; call it after events that change structure (topic switch,
/// agent spawn) rather than per frame.
#[derive(Debug, Clone, uniffi::Record)]
pub struct ClientSnapshot {
    pub registered: bool,
    pub my_name: String,
    pub peer_id: String,
    pub self_being_id: String,
    pub current_topic: String,
    pub topics: Vec<String>,
    pub peers: Vec<PeerDto>,
    pub agents: Vec<AgentDto>,
    pub prompt: Option<PermissionPromptDto>,
    pub status_line: String,
}

/// One selectable entry of an input picker.
#[derive(Debug, Clone, uniffi::Record)]
pub struct CompletionItemDto {
    pub label: String,
    pub detail: String,
    /// Text that replaces the completed token on accept.
    pub replace: String,
    /// The picker stays open after accepting (directories, bare keys).
    pub keep_open: bool,
}

/// The picker for the token under the cursor.
#[derive(Debug, Clone, uniffi::Record)]
pub struct CompletionDto {
    /// UTF-8 byte range of the input that accepting replaces.
    pub replace_start: u32,
    pub replace_end: u32,
    pub title: String,
    pub items: Vec<CompletionItemDto>,
    /// Whether Return accepts the selection instead of submitting.
    pub enter_accepts: bool,
}

/// The input picker for `text` with the cursor at UTF-8 byte offset
/// `cursor`: file paths, `/agent spawn` and `/compact` options, and
/// command names. `None` when nothing is completable. A cursor past
/// the end or inside a character counts as the end of the text.
#[uniffi::export]
pub fn completions(text: String, cursor: u32) -> Option<CompletionDto> {
    let cursor = usize::try_from(cursor)
        .ok()
        .filter(|c| text.is_char_boundary(*c))
        .unwrap_or(text.len());
    let found = llung_client::completion::for_input(&text, cursor, "")
        .or_else(|| llung_client::completion::for_command(&text, cursor))?;
    Some(CompletionDto {
        replace_start: found.replace_start as u32,
        replace_end: found.replace_end as u32,
        title: found.title,
        items: found
            .items
            .into_iter()
            .map(|i| CompletionItemDto {
                label: i.label,
                detail: i.detail,
                replace: i.replace,
                keep_open: i.keep_open,
            })
            .collect(),
        enter_accepts: found.enter_accepts,
    })
}

/// A value with its annotation (a model id, a thinking level).
#[derive(Debug, Clone, uniffi::Record)]
pub struct OptionDto {
    pub name: String,
    pub detail: String,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct BackendOptionDto {
    /// The `backend=` value.
    pub name: String,
    pub detail: String,
    pub models: Vec<OptionDto>,
    /// The provider whose API key this backend needs, if any.
    pub key_provider: Option<String>,
}

/// What an agent spawn form offers.
#[derive(Debug, Clone, uniffi::Record)]
pub struct SpawnOptionsDto {
    pub backends: Vec<BackendOptionDto>,
    pub thinking: Vec<OptionDto>,
}

/// The backends, model ids and thinking levels `/agent spawn` accepts.
#[uniffi::export]
pub fn spawn_options() -> SpawnOptionsDto {
    let option = |(name, detail): (String, String)| OptionDto { name, detail };
    SpawnOptionsDto {
        backends: llung_client::completion::spawn_backends()
            .into_iter()
            .map(|b| BackendOptionDto {
                name: b.name,
                detail: b.detail,
                models: b.models.into_iter().map(option).collect(),
                key_provider: b.key_provider,
            })
            .collect(),
        thinking: llung_client::completion::thinking_levels().into_iter().map(option).collect(),
    }
}

/// One model-server setting as it resolves now.
#[derive(Debug, Clone, uniffi::Record)]
pub struct SettingValueDto {
    /// The value in force; `None` while nothing names one.
    pub value: Option<String>,
    /// The environment variable the value comes from, if it does. A
    /// saved value does not take effect while this is set.
    pub env_var: Option<String>,
    /// What applies while nothing names a value.
    pub fallback: String,
}

impl From<agent_api::settings::Value> for SettingValueDto {
    fn from(v: agent_api::settings::Value) -> Self {
        let env_var = match v.origin {
            agent_api::settings::Origin::Env(var) => Some(var),
            _ => None,
        };
        Self { value: v.value, env_var, fallback: v.fallback }
    }
}

/// A directory with where it comes from and whether it exists.
#[derive(Debug, Clone, uniffi::Record)]
pub struct PlaceDto {
    pub path: String,
    pub source: String,
    pub missing: bool,
}

impl From<agent_api::places::PlaceView> for PlaceDto {
    fn from(p: agent_api::places::PlaceView) -> Self {
        Self { path: p.path, source: p.source, missing: p.missing }
    }
}

/// The local model server and interpreter settings.
#[derive(Debug, Clone, uniffi::Record)]
pub struct RuntimeSettingsDto {
    pub server_url: SettingValueDto,
    pub model: SettingValueDto,
    pub tool_protocol: SettingValueDto,
    pub interpreter_dirs: Vec<PlaceDto>,
    pub load_error: Option<String>,
}

/// The directories agents work in.
#[derive(Debug, Clone, uniffi::Record)]
pub struct PlacesDto {
    pub workspace: PlaceDto,
    pub runs: PlaceDto,
    pub rw: Vec<PlaceDto>,
    pub data: Vec<PlaceDto>,
    pub load_error: Option<String>,
}

/// A change to the runtime settings. `None` removes the saved value.
#[derive(Debug, Clone, uniffi::Enum)]
pub enum RuntimeChangeDto {
    ServerUrl { url: Option<String> },
    Model { id: Option<String> },
    ToolProtocol { name: Option<String> },
    AddInterpreter { path: String },
    RemoveInterpreter { path: String },
}

/// A change to the agent places. `None` resets to the default.
#[derive(Debug, Clone, uniffi::Enum)]
pub enum PlacesChangeDto {
    Workspace { path: Option<String> },
    Runs { path: Option<String> },
    AddRw { path: String },
    RemoveRw { path: String },
    AddData { path: String },
    RemoveData { path: String },
}

/// What a settings change did.
#[derive(Debug, Clone, uniffi::Record)]
pub struct ChangeReportDto {
    /// One line per value that changed; empty when nothing did.
    pub changes: Vec<String>,
    pub warnings: Vec<String>,
}

fn change_report(
    result: Result<llung_client::local::ChangeReport, String>,
) -> Result<ChangeReportDto, FfiError> {
    result
        .map(|r| ChangeReportDto { changes: r.changes, warnings: r.warnings })
        .map_err(|message| FfiError::Refused { message })
}

/// The runtime settings; `None` where this build hosts no agents.
#[uniffi::export]
pub fn runtime_settings() -> Option<RuntimeSettingsDto> {
    let view = llung_client::local::runtime_view()?;
    Some(RuntimeSettingsDto {
        server_url: view.server_url.into(),
        model: view.model.into(),
        tool_protocol: view.tool_protocol.into(),
        interpreter_dirs: view
            .interpreter_dirs
            .into_iter()
            .map(|d| PlaceDto { path: d.path, source: "saved".into(), missing: d.missing })
            .collect(),
        load_error: view.load_error,
    })
}

/// Apply and save a runtime-settings change. Model-server values reach
/// agents spawned afterwards; interpreter directories reach interpreter
/// sessions started afterwards.
#[uniffi::export]
pub fn change_runtime(change: RuntimeChangeDto) -> Result<ChangeReportDto, FfiError> {
    use agent_api::settings::Change as C;
    let change = match change {
        RuntimeChangeDto::ServerUrl { url } => C::ServerUrl(url),
        RuntimeChangeDto::Model { id } => C::Model(id),
        RuntimeChangeDto::ToolProtocol { name } => C::ToolProtocol(name),
        RuntimeChangeDto::AddInterpreter { path } => C::AddInterpreter(path),
        RuntimeChangeDto::RemoveInterpreter { path } => C::RemoveInterpreter(path),
    };
    change_report(llung_client::local::runtime_change(change))
}

/// The agent places; `None` where this build hosts no agents.
#[uniffi::export]
pub fn places() -> Option<PlacesDto> {
    let view = llung_client::local::places_view()?;
    let list = |v: Vec<agent_api::places::PlaceView>| v.into_iter().map(PlaceDto::from).collect();
    Some(PlacesDto {
        workspace: view.workspace.into(),
        runs: view.runs.into(),
        rw: list(view.rw),
        data: list(view.data),
        load_error: view.load_error,
    })
}

/// Apply and save a change to the agent places. Local agents adopt it
/// at their next turn.
#[uniffi::export]
pub fn change_places(change: PlacesChangeDto) -> Result<ChangeReportDto, FfiError> {
    use agent_api::places::Change as C;
    let change = match change {
        PlacesChangeDto::Workspace { path } => C::Workspace(path),
        PlacesChangeDto::Runs { path } => C::Runs(path),
        PlacesChangeDto::AddRw { path } => C::AddRw(path),
        PlacesChangeDto::RemoveRw { path } => C::RemoveRw(path),
        PlacesChangeDto::AddData { path } => C::AddData(path),
        PlacesChangeDto::RemoveData { path } => C::RemoveData(path),
    };
    change_report(llung_client::local::places_change(change))
}

/// Whether an API key is configured for a provider.
#[derive(Debug, Clone, uniffi::Record)]
pub struct KeyStatusDto {
    pub provider: String,
    pub stored: bool,
}

/// What the local model server answered when asked for its models.
#[derive(Debug, Clone, uniffi::Record)]
pub struct ModelServerStatusDto {
    pub url: String,
    /// Model ids the server lists; empty when it could not be queried.
    pub models: Vec<String>,
    /// The model id the settings name, if any.
    pub pinned: Option<String>,
}

/// Core → foreign events. Terminal-only signals (`Repaint`,
/// `StatusDirty`) are dropped here: a SwiftUI renderer has no cells to
/// repaint and reads the status row from [`ClientSnapshot`].
#[derive(Debug, Clone, uniffi::Enum)]
pub enum FfiEvent {
    /// Account loaded (or just registered) and the swarm is up.
    Ready {
        name: String,
        peer_id: String,
        topic: String,
    },
    /// No account in this database yet: call `register`.
    NeedsRegistration,
    /// A system line (command output, warnings, errors).
    Notice { text: String },
    /// A persisted chat message plus how to treat it.
    Message { message: MessageDto, view: ViewDto },
    /// History sync merged unseen messages.
    HistoryMerged { new_count: u32 },
    /// An image (avatar, attachment) landed in the local cache.
    ImageCached { cid: String },
    PeerRenamed { being_id: String, name: String },
    TopicJoined { topic: String },
    DirectMessage { sender_id: String, name: String, text: String },
    /// An agent needs a decision: answer with `answer_permission`.
    PermissionRequested { prompt: PermissionPromptDto },
    /// The prompt was settled (locally or by expiry): dismiss the sheet.
    PermissionSettled { effect: String },
    /// Live agent output on `topic`. `sender_id` and `sender` are
    /// empty for `Thought` and `Retract`.
    Stream {
        state: StreamState,
        topic: String,
        message_id: String,
        sender_id: String,
        sender: String,
        delta: String,
    },
    /// The answer to `request_history`: the newest messages of the
    /// current topic's branch view, oldest first, and how many older
    /// ones the view holds.
    History {
        topic: String,
        messages: Vec<MessageDto>,
        earlier: u32,
    },
    /// `/key set <provider>`: show a secure field, then call `store_key`.
    KeyEntryRequested { provider: String },
    /// `/quit`: the host app decides what that means.
    QuitRequested,
    /// Unrecoverable: the actor stopped. Create a new client.
    Fatal { message: String },
    /// Plan C6: a remote permission prompt forwarded from a host this
    /// device owns. Show the same sheet as a local prompt; answer with
    /// `answer_remote`.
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

/// Map one unit of live agent output to its FFI event.
fn stream_event(stream: agent_api::AgentStream) -> FfiEvent {
    use agent_api::AgentStream as S;
    let none = String::new;
    let (state, topic, message_id, sender_id, sender, delta) = match stream {
        S::Working { topic, message_id, being_id, sender_name } => {
            (StreamState::Working, topic, message_id, being_id, sender_name, none())
        }
        S::Thought { topic, message_id, delta } => {
            (StreamState::Thought, topic, message_id, none(), none(), delta)
        }
        S::Delta { topic, message_id, being_id, sender_name, delta } => {
            (StreamState::Delta, topic, message_id, being_id, sender_name, delta)
        }
        S::Retract { topic, message_id } => {
            (StreamState::Retract, topic, message_id, none(), none(), none())
        }
    };
    FfiEvent::Stream { state, topic, message_id, sender_id, sender, delta }
}

/// Map one core event to zero or more FFI events (pure function; the
/// unit tests below pin it).
fn ffi_events(ev: ClientEvent) -> Vec<FfiEvent> {
    match ev {
        ClientEvent::Notice(text) => vec![FfiEvent::Notice { text }],
        ClientEvent::MessageStored { msg, view } => vec![FfiEvent::Message {
            message: message_dto(&msg),
            view: view.into(),
        }],
        ClientEvent::HistoryMerged { new_count } => vec![FfiEvent::HistoryMerged {
            new_count: new_count as u32,
        }],
        ClientEvent::ImageCached { cid } => vec![FfiEvent::ImageCached { cid }],
        ClientEvent::PeerRenamed { being_id, name } => vec![FfiEvent::PeerRenamed { being_id, name }],
        ClientEvent::TopicJoined { topic } => vec![FfiEvent::TopicJoined { topic }],
        ClientEvent::DirectMessage {
            sender_id,
            name,
            text,
        } => vec![FfiEvent::DirectMessage {
            sender_id,
            name,
            text,
        }],
        ClientEvent::RemotePermissionAsk {
            request_id, agent, effect, tier, summary, allow_standing, expires_at, host_machine,
        } => vec![FfiEvent::RemotePermissionAsk {
            request_id, agent, effect, tier, summary, allow_standing, expires_at, host_machine,
        }],
        ClientEvent::RemotePermissionSettled { request_id } => {
            vec![FfiEvent::RemotePermissionSettled { request_id }]
        }
        // Terminal-only.
        ClientEvent::Repaint | ClientEvent::StatusDirty => vec![],
    }
}

// ─────────────────────────────────────────────────────────────────────
// Callback interface (implemented in Swift, bridged to an AsyncStream)
// ─────────────────────────────────────────────────────────────────────

#[uniffi::export(with_foreign)]
pub trait EventListener: Send + Sync {
    fn on_event(&self, event: FfiEvent);
}

// ─────────────────────────────────────────────────────────────────────
// Actor: owns the core + DB, runs the loop, emits events
// ─────────────────────────────────────────────────────────────────────

type ImageResult = (String, Option<(String, Vec<u8>)>);
/// Reply channel for the calls that need an answer. `std` (not
/// tokio) so waiting never needs a reactor and never panics when a
/// foreign thread calls in.
type Reply<T> = std::sync::mpsc::Sender<Result<T, FfiError>>;

enum Command {
    Input { line: String },
    Register { name: String, avatar_path: Option<String>, reply: Reply<()> },
    Answer { answer: PermissionAnswerDto },
    AnswerRemote { request_id: String, answer: PermissionAnswerDto },
    RemoteCommand { host_machine: String, action: RemoteActionDto },
    Grant { effect: String, agent: Option<String>, allow: bool },
    Spawn { name: String, terms: Vec<String> },
    Stop { agent: Option<String> },
    StoreKey { provider: String, key: String },
    DeleteKey { provider: String },
    Snapshot { reply: Reply<ClientSnapshot> },
    History { limit: u32 },
    Image { cid: String, reply: Reply<Option<Vec<u8>>> },
    KeyStatus { reply: Reply<Vec<KeyStatusDto>> },
    ModelServer { reply: Reply<Option<ModelServerStatusDto>> },
    Shutdown,
}

struct Actor {
    core: ClientCore,
    db: Database,
    listener: Arc<dyn EventListener>,
    restore_agents: bool,
    /// Taken by `run` (kept out of the signature so `create` can build
    /// everything on the actor's own thread).
    cmd_rx: Option<mpsc::Receiver<Command>>,
    /// The prompt currently shown to the foreign UI, so transitions
    /// (queued → promoted → answered → expired) become exactly one
    /// `PermissionRequested` / `PermissionSettled` pair.
    prompt: Option<PermissionPromptDto>,
}

impl Actor {
    fn emit(&self, ev: FfiEvent) {
        self.listener.on_event(ev);
    }

    /// Flush the core's outbox, in order, then reconcile the
    /// permission sheet with whatever the core now holds.
    fn drain(&mut self) {
        for ev in self.core.take_events() {
            for out in ffi_events(ev) {
                self.emit(out);
            }
        }
        self.sync_prompt();
    }

    /// Emit the prompt transitions since the last drain.
    ///
    /// `PermissionRequest` carries no id, so "the same prompt" is
    /// decided by its fingerprint (agent + effect + summary). Two
    /// byte-identical prompts back to back therefore collapse into one
    /// sheet; the notice text still shows both, so nothing is silent.
    fn sync_prompt(&mut self) {
        let now = self.core.pending_perm.as_ref().map(prompt_dto);
        let same = match (&self.prompt, &now) {
            (Some(a), Some(b)) => prompt_key(a) == prompt_key(b),
            (None, None) => true,
            _ => false,
        };
        if same {
            return;
        }
        if let Some(old) = self.prompt.take() {
            self.emit(FfiEvent::PermissionSettled {
                effect: old.effect,
            });
        }
        if let Some(prompt) = now {
            self.emit(FfiEvent::PermissionRequested {
                prompt: prompt.clone(),
            });
            self.prompt = Some(prompt);
        }
    }

    /// Load the account (if any) and start the swarm.
    async fn boot(&mut self) -> Option<mpsc::Receiver<NetworkEvent>> {
        match self.db.load_being() {
            Ok(Some(being)) => self.start(being).await,
            Ok(None) => {
                self.emit(FfiEvent::NeedsRegistration);
                None
            }
            Err(e) => {
                self.emit(FfiEvent::Fatal {
                    message: format!("could not load the account: {e}"),
                });
                None
            }
        }
    }

    /// Adopt a being, start the network, restore agents. `None` when
    /// the network failed (the caller reports Fatal).
    async fn start(
        &mut self,
        being: llung_core::identity::being::Being,
    ) -> Option<mpsc::Receiver<NetworkEvent>> {
        let name = being.human_name.clone();
        self.core.setup_identity(&being);
        match self.core.start_network(being).await {
            Ok(rx) => {
                let (peer_id, topic) = (self.core.peer_id.clone(), self.core.current_topic.clone());
                if self.restore_agents {
                    self.core.restore_all_agents(&self.db).await;
                } else {
                    self.core.resume_agents(&self.db).await;
                }
                self.drain();
                self.emit(FfiEvent::Ready {
                    name,
                    peer_id,
                    topic,
                });
                Some(rx)
            }
            Err(e) => {
                self.drain();
                self.emit(FfiEvent::Fatal {
                    message: format!("the network failed to start: {e}"),
                });
                None
            }
        }
    }

    /// The frontend-only arms of the shared command table.
    async fn frontend_action(&mut self, action: FrontendAction) {
        match action {
            FrontendAction::Quit => self.emit(FfiEvent::QuitRequested),
            FrontendAction::RunPlot { arguments, .. } => {
                match ClientCore::run_plot(&arguments).await {
                    Ok(output) => self.emit(FfiEvent::Notice { text: output }),
                    Err(e) => self.emit(FfiEvent::Notice {
                        text: format!("[tool error] plot_device: {e}"),
                    }),
                }
            }
            FrontendAction::KeyEntry { provider } => {
                self.emit(FfiEvent::KeyEntryRequested { provider })
            }
            FrontendAction::ToggleSidebar { .. }
            | FrontendAction::Theme { .. }
            | FrontendAction::Branch { .. } => self.emit(FfiEvent::Notice {
                text: "that command belongs to the terminal UI; it has no effect here".into(),
            }),
        }
    }

    fn snapshot(&self) -> ClientSnapshot {
        let mut peers: Vec<PeerDto> = self
            .core
            .known_peers
            .iter()
            .map(|(id, info)| PeerDto {
                id: id.clone(),
                name: info.name.clone(),
                avatar_cid: info.avatar_cid.clone(),
                can_dm: info.enc_public_key.is_some(),
                relayed: info.relayed,
            })
            .collect();
        peers.sort_by(|a, b| a.name.cmp(&b.name).then(a.id.cmp(&b.id)));

        let mut agents: Vec<AgentDto> = self
            .core
            .agent_status
            .iter()
            .map(|(name, handle)| AgentDto {
                name: name.clone(),
                status: agent_api::status::snapshot(handle).short(),
            })
            .collect();
        agents.sort_by(|a, b| a.name.cmp(&b.name));

        ClientSnapshot {
            registered: !self.core.self_being_id.is_empty(),
            my_name: self.core.my_name.clone(),
            peer_id: self.core.peer_id.clone(),
            self_being_id: self.core.self_being_id.clone(),
            current_topic: self.core.current_topic.clone(),
            topics: self.core.chats.clone(),
            peers,
            agents,
            prompt: self.core.pending_perm.as_ref().map(prompt_dto),
            status_line: self.core.status_line.clone(),
        }
    }

    /// The select loop. Receivers are locals (not fields) so the arm
    /// bodies can borrow the actor mutably — the same shape as the
    /// TUI's run loop.
    async fn run(
        mut self,
        mut stream_rx: mpsc::Receiver<agent_api::AgentStream>,
        mut perm_rx: mpsc::Receiver<agent_api::permissions::PermissionRequest>,
        mut image_rx: Option<mpsc::Receiver<ImageResult>>,
    ) {
        let mut cmd_rx = self.cmd_rx.take().expect("actor built with a command receiver");
        let mut event_rx = self.boot().await;
        let mut tick = tokio::time::interval(Duration::from_millis(250));

        loop {
            tokio::select! {
                cmd = cmd_rx.recv() => {
                    let Some(cmd) = cmd else { break };
                    match cmd {
                        Command::Input { line } => {
                            // Before `Ready` (or after a failed network
                            // start) there is nowhere to publish: refuse
                            // instead of silently storing a local-only
                            // message.
                            if self.core.cmd_tx.is_none() {
                                self.emit(FfiEvent::Notice {
                                    text: "not connected yet — register the account or wait for ready".into(),
                                });
                                continue;
                            }
                            let outcome = self
                                .core
                                .handle_input(&line, &self.db)
                                .await
                                .map_err(|e| e.to_string());
                            match outcome {
                                Ok(Some(action)) => self.frontend_action(action).await,
                                Ok(None) => {}
                                Err(text) => {
                                    self.emit(FfiEvent::Notice {
                                        text: format!("error: {text}"),
                                    })
                                }
                            }
                            self.drain();
                        }
                        Command::Register { name, avatar_path, reply } => {
                            match create_local_being(
                                &self.db,
                                name,
                                avatar_path.as_deref(),
                                BeingKind::Human,
                            ) {
                                Ok(being) => {
                                    if let Some(rx) = self.start(being).await {
                                        event_rx = Some(rx);
                                    }
                                    let _ = reply.send(Ok(()));
                                }
                                Err(e) => {
                                    let _ = reply.send(Err(FfiError::Startup {
                                        message: e.to_string(),
                                    }));
                                }
                            }
                        }
                        Command::Answer { answer } => {
                            if self.core.pending_perm.is_none() {
                                self.emit(FfiEvent::Notice {
                                    text: "no pending permission request".into(),
                                });
                            } else {
                                self.core.answer_permission(&self.db, answer.into());
                            }
                            self.drain();
                        }
                        Command::AnswerRemote { request_id, answer } => {
                            if let Err(e) = self.core.answer_remote(&request_id, answer.into()) {
                                self.emit(FfiEvent::Notice { text: format!("✗ {e}") });
                            }
                            self.drain();
                        }
                        Command::RemoteCommand { host_machine, action } => {
                            if let Err(e) = self.core.send_remote_command(&host_machine, action.into()) {
                                self.emit(FfiEvent::Notice { text: format!("✗ {e}") });
                            }
                            self.drain();
                        }
                        Command::Grant { effect, agent, allow } => {
                            self.core.grant_change(effect, agent, allow).await;
                            self.drain();
                        }
                        Command::Spawn { name, terms } => {
                            let spawned = self
                                .core
                                .spawn_from_command(&self.db, name, terms)
                                .await
                                .map_err(|e| e.to_string());
                            if let Err(e) = spawned {
                                self.emit(FfiEvent::Notice {
                                    text: format!("could not spawn the agent: {e}"),
                                });
                            }
                            self.drain();
                        }
                        Command::Stop { agent } => {
                            self.core.stop_agents(agent.as_deref().unwrap_or("")).await;
                            self.drain();
                        }
                        Command::StoreKey { provider, key } => {
                            self.core.store_key(provider, key).await;
                            self.drain();
                        }
                        Command::DeleteKey { provider } => {
                            self.core.delete_key(provider).await;
                            self.drain();
                        }
                        Command::Snapshot { reply } => {
                            let _ = reply.send(Ok(self.snapshot()));
                        }
                        Command::History { limit } => {
                            let (messages, earlier) =
                                self.core.topic_history(&self.db, limit as usize);
                            self.emit(FfiEvent::History {
                                topic: self.core.current_topic.clone(),
                                messages: messages.iter().map(message_dto).collect(),
                                earlier: earlier as u32,
                            });
                        }
                        Command::Image { cid, reply } => {
                            let _ = reply.send(Ok(self.db.get_avatar_cache(&cid).ok().flatten()));
                        }
                        Command::KeyStatus { reply } => {
                            let mut keys = Vec::new();
                            for provider in agent_api::config::BackendKind::KEY_PROVIDERS {
                                keys.push(KeyStatusDto {
                                    provider: provider.to_string(),
                                    stored: llung_core::secrets::has_api_key(provider).await,
                                });
                            }
                            let _ = reply.send(Ok(keys));
                        }
                        Command::ModelServer { reply } => {
                            // The query waits on the network: off the loop.
                            tokio::spawn(async move {
                                let status = llung_client::local::model_server_status().await;
                                let _ = reply.send(Ok(status.map(|s| ModelServerStatusDto {
                                    url: s.url,
                                    models: s.models,
                                    pinned: s.pinned,
                                })));
                            });
                        }
                        Command::Shutdown => break,
                    }
                }
                ev = async {
                    match event_rx.as_mut() {
                        Some(rx) => rx.recv().await,
                        None => std::future::pending().await,
                    }
                } => {
                    if let Some(ev) = ev {
                        self.core.handle_network_event(ev, &self.db);
                        self.drain();
                    }
                }
                Some(stream) = stream_rx.recv() => {
                    self.emit(stream_event(stream));
                }
                Some(req) = perm_rx.recv() => {
                    self.core.queue_permission(req);
                    self.drain();
                }
                Some((cid, result)) = async {
                    match image_rx.as_mut() {
                        Some(rx) => rx.recv().await,
                        None => std::future::pending().await,
                    }
                } => {
                    self.core.handle_image_result(&self.db, cid, result);
                    self.drain();
                }
                _ = tick.tick() => {
                    // Expired prompts drop out of the core; sync_prompt
                    // turns that into PermissionSettled.
                    self.core.expire_permission();
                    self.core.tick_remote(&self.db);
                    self.core.refresh_status_if_dirty(&self.db);
                    self.drain();
                }
            }
        }
        // Sandboxed tool processes do not die with the app on macOS.
        let _ = tokio::task::spawn_blocking(llung_client::local::shutdown).await;
        tracing::info!("llung-ffi actor stopped");
    }
}

/// Open the database and wire the actor. Runs ON the actor thread: the
/// SQLite handle is `!Send`, so nothing here may cross a thread
/// boundary afterwards.
/// What `build_actor` hands to the actor thread: the actor plus the
/// receivers it selects over.
type ActorParts = (
    Actor,
    mpsc::Receiver<agent_api::AgentStream>,
    mpsc::Receiver<agent_api::permissions::PermissionRequest>,
    Option<mpsc::Receiver<ImageResult>>,
);

fn build_actor(
    config: ClientConfig,
    listener: Arc<dyn EventListener>,
    cmd_rx: mpsc::Receiver<Command>,
) -> Result<ActorParts, FfiError> {
    let (db, machine) = Database::new(&config.db_path)
        .map_err(|e| FfiError::Startup { message: e.to_string() })?;

    // No hardcoded topic here: Swift may pick one, `ClientCore::new`
    // normalizes it and falls back to DEFAULT_TOPIC — the network then
    // subscribes to exactly the topic the UI shows.
    let topic = config.topic.clone().unwrap_or_default();

    let mut core = ClientCore::new(
        CoreConfig {
            db_path: config.db_path.clone().into(),
            chat_topic: topic,
            relays: config.relays.clone(),
        },
        machine,
    );

    // Agent streaming + permission prompts arrive on channels the
    // frontend owns (same wiring as the TUI and CLI loops).
    let (stream_tx, stream_rx) = mpsc::channel::<agent_api::AgentStream>(256);
    core.stream_tx = Some(stream_tx);
    let (perm_tx, perm_rx) = mpsc::channel::<agent_api::permissions::PermissionRequest>(32);
    core.perm_tx = Some(perm_tx);
    let image_rx = core.image_result_rx.take();

    Ok((
        Actor {
            core,
            db,
            listener,
            restore_agents: config.restore_agents,
            prompt: None,
            cmd_rx: Some(cmd_rx),
        },
        stream_rx,
        perm_rx,
        image_rx,
    ))
}

// ─────────────────────────────────────────────────────────────────────
// The object Swift holds
// ─────────────────────────────────────────────────────────────────────

/// The runtime for one client. It is driven by `block_on` on a
/// dedicated thread (see `create`): the SQLite handle inside the core
/// is `!Send`, so the actor future cannot be `spawn`ed — exactly the
/// situation the TUI and CLI are in under `#[tokio::main]`. Tasks the
/// core spawns (agent loops, image fetches) still land on the worker
/// threads.
///
/// One `Client` per process is the intended shape (plan B3: "one tokio
/// runtime per process, owned by the FFI object"); a second client
/// would get its own runtime and is logged as a mistake.
fn runtime() -> Result<Runtime, FfiError> {
    static CLIENTS: AtomicUsize = AtomicUsize::new(0);
    let n = CLIENTS.fetch_add(1, Ordering::Relaxed);
    if n > 0 {
        tracing::warn!("creating a second llung-ffi Client (and runtime) in this process");
    }
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_name("llung-ffi")
        .build()
        .map_err(|e| FfiError::Startup {
            message: format!("could not start the tokio runtime: {e}"),
        })
}

#[derive(uniffi::Object)]
pub struct Client {
    /// Keeps the runtime alive for as long as the app holds the client.
    #[allow(dead_code)]
    rt: Arc<Runtime>,
    cmd_tx: mpsc::Sender<Command>,
    /// Receives one unit when the actor thread has finished.
    stopped: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
}

impl Client {
    fn send(&self, cmd: Command) -> Result<(), FfiError> {
        self.cmd_tx.try_send(cmd).map_err(|_| FfiError::Closed)
    }

    /// Send a command and wait up to 30 seconds for its reply.
    fn request<T: Send + 'static>(
        &self,
        build: impl FnOnce(Reply<T>) -> Command,
    ) -> Result<T, FfiError> {
        let (tx, rx) = std::sync::mpsc::channel();
        self.send(build(tx))?;
        rx.recv_timeout(Duration::from_secs(30))
            .map_err(|_| FfiError::Timeout { secs: 30 })?
    }
}

#[uniffi::export]
impl Client {
    /// Create the client: opens the account database, starts the actor
    /// and begins delivering events to `listener`.
    #[uniffi::constructor]
    pub fn create(
        config: ClientConfig,
        listener: Arc<dyn EventListener>,
    ) -> Result<Arc<Self>, FfiError> {
        let rt = Arc::new(runtime()?);
        let (cmd_tx, cmd_rx) = mpsc::channel::<Command>(64);
        // Startup errors (bad db path, unreadable account) are reported
        // synchronously, even though the database is opened on the
        // actor's thread (it is !Send).
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), FfiError>>();
        let (stopped_tx, stopped_rx) = std::sync::mpsc::channel::<()>();

        {
            let rt = rt.clone();
            std::thread::Builder::new()
                .name("llung-ffi-actor".into())
                .spawn(move || {
                    let built = build_actor(config, listener, cmd_rx);
                    let (actor, stream_rx, perm_rx, image_rx) = match built {
                        Ok(parts) => {
                            let _ = ready_tx.send(Ok(()));
                            parts
                        }
                        Err(e) => {
                            let _ = ready_tx.send(Err(e));
                            return;
                        }
                    };
                    rt.block_on(actor.run(stream_rx, perm_rx, image_rx));
                    let _ = stopped_tx.send(());
                })
                .map_err(|e| FfiError::Startup {
                    message: format!("could not start the client thread: {e}"),
                })?;
        }

        ready_rx
            .recv_timeout(Duration::from_secs(60))
            .map_err(|_| FfiError::Timeout { secs: 60 })??;

        Ok(Arc::new(Self { rt, cmd_tx, stopped: std::sync::Mutex::new(stopped_rx) }))
    }

    /// One line of user input: a chat message or a `/command`. Results
    /// arrive as events.
    pub fn submit(&self, line: String) -> Result<(), FfiError> {
        self.send(Command::Input { line })
    }

    /// Register the account in this database (after `NeedsRegistration`).
    pub fn register(&self, name: String, avatar_path: Option<String>) -> Result<(), FfiError> {
        self.request(|reply| Command::Register {
            name,
            avatar_path,
            reply,
        })
    }

    /// Answer the pending permission prompt.
    pub fn answer_permission(&self, answer: PermissionAnswerDto) -> Result<(), FfiError> {
        self.send(Command::Answer { answer })
    }

    /// Plan C6 (device side): answer a forwarded remote prompt. Signs
    /// with this device's machine key and replies to the host.
    pub fn answer_remote(&self, request_id: String, answer: PermissionAnswerDto) -> Result<(), FfiError> {
        self.send(Command::AnswerRemote { request_id, answer })
    }

    /// Plan C6 (device side): send a signed kill-switch command to a host.
    pub fn send_remote_command(&self, host_machine: String, action: RemoteActionDto) -> Result<(), FfiError> {
        self.send(Command::RemoteCommand { host_machine, action })
    }

    /// Standing grant (`/grant <effect> perpetual [agent]` when `allow`,
    /// `/grant revoke …` otherwise).
    pub fn set_grant(
        &self,
        effect: String,
        agent: Option<String>,
        allow: bool,
    ) -> Result<(), FfiError> {
        self.send(Command::Grant {
            effect,
            agent,
            allow,
        })
    }

    /// `/agent spawn <name> [backend=… model=… thinking=…]`.
    pub fn spawn_agent(&self, name: String, terms: Vec<String>) -> Result<(), FfiError> {
        self.send(Command::Spawn { name, terms })
    }

    /// `/stop [agent]`: abort the running turn(s).
    pub fn stop_agents(&self, agent: Option<String>) -> Result<(), FfiError> {
        self.send(Command::Stop { agent })
    }

    /// Store an API key (Keychain on Apple platforms — see
    /// `llung_core::secrets`).
    pub fn store_key(&self, provider: String, key: String) -> Result<(), FfiError> {
        self.send(Command::StoreKey { provider, key })
    }

    pub fn delete_key(&self, provider: String) -> Result<(), FfiError> {
        self.send(Command::DeleteKey { provider })
    }

    /// Current state for rendering.
    pub fn snapshot(&self) -> Result<ClientSnapshot, FfiError> {
        self.request(|reply| Command::Snapshot { reply })
    }

    /// Ask for the newest `limit` messages of the current topic's
    /// branch view. They arrive as one `History` event, in order with
    /// the live events around it.
    pub fn request_history(&self, limit: u32) -> Result<(), FfiError> {
        self.send(Command::History { limit })
    }

    /// The bytes of a cached image (an avatar or an attachment), or
    /// `None` when the cache does not hold `cid`.
    pub fn image(&self, cid: String) -> Result<Option<Vec<u8>>, FfiError> {
        self.request(|reply| Command::Image { cid, reply })
    }

    /// Every provider an API key can be stored for, with whether one
    /// is configured (in the environment or the secret store).
    pub fn key_status(&self) -> Result<Vec<KeyStatusDto>, FfiError> {
        self.request(|reply| Command::KeyStatus { reply })
    }

    /// Ask the local model server which models it serves. Waits up to
    /// five seconds for the server. `None` where this build hosts no
    /// agents.
    pub fn model_server_status(&self) -> Result<Option<ModelServerStatusDto>, FfiError> {
        self.request(|reply| Command::ModelServer { reply })
    }

    /// Stop the actor. The runtime stays (one per process); the object
    /// is unusable afterwards.
    pub fn shutdown(&self) {
        let _ = self.send(Command::Shutdown);
    }

    /// Stop the actor and wait up to `secs` seconds for it to finish,
    /// which includes stopping the sandboxed processes it started.
    /// Returns whether it finished in time.
    pub fn shutdown_and_wait(&self, secs: u64) -> bool {
        self.shutdown();
        let stopped = self.stopped.lock().unwrap_or_else(|e| e.into_inner());
        // A disconnected channel means the actor thread is gone.
        !matches!(
            stopped.recv_timeout(Duration::from_secs(secs)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llung_core::network::message::{AttachmentKind, MessageKind};

    fn msg(kind: MessageKind, content: &str) -> ChatMessage {
        ChatMessage {
            id: "id1".into(),
            topic: "lab".into(),
            sender_id: "12D3".into(),
            sender_name: "alice".into(),
            parent_id: None,
            kind,
            content: content.into(),
            attachment: None,
            timestamp: 7,
        }
    }

    #[test]
    fn message_kinds_map_one_to_one() {
        let m = msg(MessageKind::Human, "hi");
        assert!(matches!(message_dto(&m).kind, MessageKindDto::Human));

        let m = msg(
            MessageKind::ToolCall {
                tool_name: "bash".into(),
                arguments: "{}".into(),
            },
            "",
        );
        match message_dto(&m).kind {
            MessageKindDto::ToolCall {
                tool_name,
                arguments,
            } => {
                assert_eq!(tool_name, "bash");
                assert_eq!(arguments, "{}");
            }
            other => panic!("{other:?}"),
        }

        let m = msg(
            MessageKind::ToolResponse {
                tool_name: "bash".into(),
                result_summary: "ok".into(),
                error: true,
            },
            "boom",
        );
        match message_dto(&m).kind {
            MessageKindDto::ToolResponse { tool_name, error } => {
                assert_eq!(tool_name, "bash");
                assert!(error);
            }
            other => panic!("{other:?}"),
        }
        // Content, ids and timestamps survive untouched.
        let d = message_dto(&msg(MessageKind::Agent, "answer"));
        assert_eq!((d.id.as_str(), d.sender_name.as_str(), d.timestamp), ("id1", "alice", 7));
        assert_eq!(d.content, "answer");
    }

    #[test]
    fn attachments_cross_the_boundary() {
        let mut m = msg(MessageKind::Media(dummy_attachment()), "caption");
        m.attachment = Some(dummy_attachment());
        let d = message_dto(&m);
        assert!(matches!(d.kind, MessageKindDto::Media));
        let att = d.attachment.expect("attachment");
        assert_eq!(att.cid, "cid1");
        assert_eq!(att.kind, "Image");
        assert_eq!(att.size_bytes, 12);
    }

    fn dummy_attachment() -> Attachment {
        Attachment {
            cid: "cid1".into(),
            filename: "plot.png".into(),
            mime_type: "image/png".into(),
            size_bytes: 12,
            kind: AttachmentKind::Image,
            width: Some(4),
            height: Some(2),
        }
    }

    /// Terminal-only signals must not reach a native renderer; every
    /// other event maps to exactly one FFI event.
    #[test]
    fn terminal_only_events_are_dropped() {
        assert!(ffi_events(ClientEvent::Repaint).is_empty());
        assert!(ffi_events(ClientEvent::StatusDirty).is_empty());

        let one = ffi_events(ClientEvent::Notice("n".into()));
        assert_eq!(one.len(), 1);
        assert!(matches!(&one[0], FfiEvent::Notice { text } if text == "n"));

        let one = ffi_events(ClientEvent::MessageStored {
            msg: msg(MessageKind::Human, "hi"),
            view: ViewDisposition::OtherBranch,
        });
        match &one[0] {
            FfiEvent::Message { view, message } => {
                assert!(matches!(view, ViewDto::OtherBranch));
                assert_eq!(message.content, "hi");
            }
            other => panic!("{other:?}"),
        }

        let one = ffi_events(ClientEvent::HistoryMerged { new_count: 3 });
        assert!(matches!(&one[0], FfiEvent::HistoryMerged { new_count } if *new_count == 3));

        let one = ffi_events(ClientEvent::DirectMessage {
            sender_id: "s".into(),
            name: "[DM] bob".into(),
            text: "hey".into(),
        });
        assert!(matches!(&one[0], FfiEvent::DirectMessage { name, .. } if name == "[DM] bob"));
    }

    #[test]
    fn permission_answers_round_trip() {
        use agent_api::permissions::PermissionAnswer as A;
        assert_eq!(A::from(PermissionAnswerDto::Once), A::Once);
        assert_eq!(A::from(PermissionAnswerDto::Standing), A::Standing);
        assert_eq!(A::from(PermissionAnswerDto::Deny), A::Deny);
    }

    #[test]
    fn prompts_carry_the_tier_and_standing_flag() {
        let (respond, _rx) = tokio::sync::oneshot::channel();
        let req = agent_api::permissions::PermissionRequest {
            request_id: "req-test".into(),
            expires_at: 1_000_000,
            agent_name: "scout".into(),
            agent_id: "being1".into(),
            effect: "gpu:torch".into(),
            tier: agent_api::effects::Tier::Gpu,
            summary: "run a training step".into(),
            allow_standing: true,
            respond,
        };
        let dto = prompt_dto(&req);
        assert_eq!(dto.effect, "gpu:torch");
        assert_eq!(dto.tier, "Gpu");
        assert!(dto.allow_standing);
        assert_eq!(dto.agent_name, "scout");
    }
    // ── End-to-end: the actor thread, the runtime and the reply
    // channels. No network assertions (a sandbox may have none): the
    // point is that create → event → command → snapshot → shutdown
    // works across the thread boundary with a !Send database.

    #[derive(Default)]
    struct Recorder(std::sync::Mutex<Vec<String>>);

    impl EventListener for Recorder {
        fn on_event(&self, event: FfiEvent) {
            self.0.lock().expect("recorder").push(tag(&event));
        }
    }

    /// Stable name per event case, so tests can assert on sequences.
    fn tag(ev: &FfiEvent) -> String {
        match ev {
            FfiEvent::Ready { .. } => "ready",
            FfiEvent::NeedsRegistration => "needs_registration",
            FfiEvent::Notice { .. } => "notice",
            FfiEvent::Message { .. } => "message",
            FfiEvent::HistoryMerged { .. } => "history_merged",
            FfiEvent::ImageCached { .. } => "image_cached",
            FfiEvent::PeerRenamed { .. } => "peer_renamed",
            FfiEvent::TopicJoined { .. } => "topic_joined",
            FfiEvent::DirectMessage { .. } => "direct_message",
            FfiEvent::PermissionRequested { .. } => "permission_requested",
            FfiEvent::PermissionSettled { .. } => "permission_settled",
            FfiEvent::Stream { .. } => "stream",
            FfiEvent::History { .. } => "history",
            FfiEvent::KeyEntryRequested { .. } => "key_entry_requested",
            FfiEvent::QuitRequested => "quit_requested",
            FfiEvent::Fatal { .. } => "fatal",
            FfiEvent::RemotePermissionAsk { .. } => "remote_permission_ask",
            FfiEvent::RemotePermissionSettled { .. } => "remote_permission_settled",
        }
        .to_string()
    }

    fn temp_db(label: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "llung-ffi-{label}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("node.db")
    }

    /// Wait until the recorder holds an event tagged `want`.
    fn wait_for(rec: &Recorder, want: &str) -> bool {
        for _ in 0..200 {
            if rec.0.lock().unwrap().iter().any(|t| t == want) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        false
    }

    #[test]
    fn boots_unregistered_then_registers_and_serves_snapshots() {
        let db_path = temp_db("register");
        let rec = Arc::new(Recorder::default());
        let client = Client::create(
            ClientConfig {
                db_path: db_path.to_str().unwrap().to_string(),
                topic: Some("#lab".to_string()),
                relays: Vec::new(),
                restore_agents: false,
            },
            rec.clone(),
        )
        .expect("client creates");

        // A fresh database asks for registration before anything else.
        assert!(wait_for(&rec, "needs_registration"), "no needs_registration: {:?}", rec.0.lock().unwrap());

        // Input before the network is up is refused, not silently stored.
        client.submit("hello".into()).expect("submit accepted for delivery");
        assert!(wait_for(&rec, "notice"), "no refusal notice");

        // Register: a request/reply round trip to the actor thread.
        client
            .register("Tester".into(), None)
            .expect("register succeeds");
        // Either the swarm came up (ready) or the sandbox has no network
        // (fatal) — both prove the event path works; nothing may hang.
        assert!(
            wait_for(&rec, "ready") || wait_for(&rec, "fatal"),
            "no terminal event after register: {:?}",
            rec.0.lock().unwrap()
        );

        let snap = client.snapshot().expect("snapshot");
        assert!(snap.registered, "snapshot must report the account");
        assert_eq!(snap.my_name, "Tester");
        assert_eq!(snap.current_topic, "lab", "the '#' prefix is trimmed");
        assert!(!snap.peer_id.is_empty());
        assert!(snap.agents.is_empty());
        assert!(snap.prompt.is_none());

        // An empty topic still answers with one History event.
        client.request_history(50).expect("history requested");
        assert!(wait_for(&rec, "history"), "no history event");
        assert_eq!(client.image("no-such-cid".into()).expect("image lookup"), None);

        assert!(client.shutdown_and_wait(20), "the actor did not stop");
        // After shutdown the actor is gone: commands report Closed
        // instead of hanging (the channel may still accept briefly, so
        // only assert that nothing panics).
        let _ = client.submit("after shutdown".into());
        std::fs::remove_dir_all(db_path.parent().unwrap()).ok();
    }

    #[test]
    fn streams_keep_their_topic_and_sender() {
        let ev = stream_event(agent_api::AgentStream::Delta {
            topic: "lab".into(),
            message_id: "m1".into(),
            being_id: "b1".into(),
            sender_name: "scout".into(),
            delta: "hi".into(),
        });
        match ev {
            FfiEvent::Stream { state: StreamState::Delta, topic, message_id, sender_id, sender, delta } => {
                assert_eq!(
                    (topic, message_id, sender_id, sender, delta),
                    ("lab".into(), "m1".into(), "b1".into(), "scout".into(), "hi".into())
                );
            }
            other => panic!("unexpected {other:?}"),
        }
        let ev = stream_event(agent_api::AgentStream::Retract {
            topic: "lab".into(),
            message_id: "m1".into(),
        });
        assert!(matches!(
            ev,
            FfiEvent::Stream { state: StreamState::Retract, ref topic, ref sender, .. }
                if topic == "lab" && sender.is_empty()
        ));
    }

    #[test]
    fn completions_cover_commands_and_spawn_options() {
        let c = completions("/mod".into(), 4).expect("command picker");
        assert_eq!(c.items[0].replace, "/modelserver ");
        assert_eq!((c.replace_start, c.replace_end), (0, 4));

        let line = "/agent spawn scout backend=";
        let c = completions(line.into(), line.len() as u32).expect("backend picker");
        assert!(c.items.iter().any(|i| i.replace == "backend=llamacpp "));

        // A cursor inside a character counts as the end of the text.
        assert!(completions("/é".into(), 2).is_none());
        assert!(completions("plain words".into(), 5).is_none());
        // Past the end is clamped, not a panic.
        assert!(completions("/jo".into(), 99).is_some());
    }

    #[test]
    fn spawn_options_name_key_providers() {
        let options = spawn_options();
        let anthropic = options.backends.iter().find(|b| b.name == "anthropic").expect("anthropic");
        assert_eq!(anthropic.key_provider.as_deref(), Some("anthropic"));
        assert!(!anthropic.models.is_empty());
        assert_eq!(options.thinking.len(), 3);
    }

    #[test]
    fn create_reports_a_bad_database_path() {
        let rec = Arc::new(Recorder::default());
        // `Client` has no Debug impl (uniffi object), so match instead
        // of expect_err.
        let err = match Client::create(
            ClientConfig {
                db_path: "/nonexistent-dir-xyz/node.db".into(),
                topic: None,
                relays: Vec::new(),
                restore_agents: false,
            },
            rec,
        ) {
            Ok(_) => panic!("an unwritable database path must fail"),
            Err(e) => e,
        };
        assert!(
            matches!(err, FfiError::Startup { .. }),
            "expected a Startup error, got {err:?}"
        );
    }
}
