//! Local-agent lifecycle extracted from `tui::App` (B1 slice 4):
//! spawn/resume/stop/status and the grant channels.

use crate::commands::SPAWN_USAGE;
use crate::spawn::{same_terms, stored_spawn, SpawnChoice, SpawnSpec};
use crate::{ClientCore, local};
use llung_core::storage::db::Database;
use tokio::sync::mpsc;

impl ClientCore {

    /// Spawn (or resume) a local agent: its own network stack, model
    /// backend, history compressor and supervised loop. `terms` are the
    /// `/agent spawn` options (backend=, model=, thinking=); `topics`
    /// the topics it answers on, the first being its home.
    #[cfg(not(target_os = "ios"))]
    pub async fn spawn_agent(
        &mut self,
        db: &Database,
        name: String,
        terms: Vec<String>,
        topics: Vec<String>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use crate::PeerRecord;
        use agent::AgentLoopContext;
        use agent_api::config::AgentConfig;
        use libp2p::gossipsub::IdentTopic;
        use llung_core::app::LlungApp;
        use llung_core::config::CoreConfig;
        use llung_core::network::NetworkCommand;

        let choice = match SpawnChoice::parse(&terms) {
            Ok(choice) => choice,
            Err(problem) => {
                self.notice(problem);
                return Ok(());
            }
        };
        // A running agent keeps its loop and moves to the chosen
        // backend in place.
        if self.agent_cmd_txs.contains_key(&name) {
            self.move_agent_backend(db, &name, choice, terms).await;
            return Ok(());
        }
        let SpawnChoice { backend_kind, model, thinking, wake_on_run_end } = choice;

        // Cloud backends need an API key BEFORE we
        // provision anything — resolving it late would
        // leave an orphan Being in the DB.
        let Ok(api_key) = self.backend_api_key(backend_kind).await else {
            return Ok(());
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
                relays: CoreConfig::configured_relays(),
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
        let (grant_tx, grant_cmd_rx) = mpsc::channel::<agent_api::AgentCommand>(8);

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
            // Plan C1: who may drive this agent. Persisted per agent; the
            // first spawn seeds the owner (see `authorized_for`).
            authorized: authorized_for(db, &agent_id.being.being_id)?,
            // Plan C7: opt-in model turn when a run's notify-watch fires.
            wake_on_run_end: wake_on_run_end.unwrap_or(false),
            ..Default::default()
        };
        // Multimodal input: resolve attachment cids
        // against the media cache so a vision backend
        // (local vision backends, Claude) can SEE images the
        // chat carries — the agent's own published plots
        // included. A dedicated connection: rusqlite
        // `Connection` is Send but not Sync.
        let media_lookup: std::sync::Arc<agent::interface::MediaLookupFn> = {
            let media_db = Database::open(
                self.config.db_path.to_str().ok_or("non-UTF8 db path")?,
            )?;
            let media_db = std::sync::Arc::new(std::sync::Mutex::new(media_db));
            std::sync::Arc::new(move |cid: &str| media_db.lock().ok()?.get_avatar_cache(cid).ok().flatten())
        };
        // The agent's chat model. History compression is configured
        // separately (`/compact`); there is no implicit compressor model.
        let backend =
            agent::interface::build_backend(&agent_config, api_key, Some(media_lookup.clone())).await;

        // Warn early when the model server isn't there —
        // otherwise the agent simply never answers and it
        // looks like a hang.
        let _backend_up = match backend.probe().await {
            Ok(()) => true,
            Err(e) => {
                self.notice(
                format!(
                        "Warning: model backend {backend_kind:?} unreachable ({e}). \
                         The agent will fail until it is up — or respawn with backend=..."
                    )
            );
                false
            }
        };

        // History compression: rules-only unless the agent's `/compact`
        // choice (persisted per agent) names a model. A durable memo
        // (dedicated DB handle) makes restarts re-pay only the new right
        // spine of the summary tree.
        let profile = agent_api::config::ModelProfile::for_backend(agent_config.backend);
        let memo_store = {
            let mdb = Database::open(self.config.db_path.to_str().ok_or("non-UTF8 db path")?)?;
            std::sync::Arc::new(std::sync::Mutex::new(mdb))
        };
        // An agent without a `/compact` choice of its own starts with
        // the `compact.defaults.*` settings, which then become its
        // choice.
        let stored_choice = db.compressor_config_load(&agent_id.being.being_id)?;
        let from_defaults = stored_choice.is_none();
        let mut comp_cfg = match stored_choice {
            Some(row) => agent_api::CompressorConfig::from_db(Some(row)),
            None => compact_defaults(),
        };
        // `compact.mode` = rules forces truncation regardless of the
        // persisted choice.
        let forced_rules =
            llung_settings::keys::COMPACT_MODE.text().is_some_and(|v| v.eq_ignore_ascii_case("rules"));
        if forced_rules {
            comp_cfg = agent_api::CompressorConfig::default();
        }
        let built =
            agent::history::build_compressor(&comp_cfg, profile.context_budget, Some(memo_store.clone())).await;
        let compressor = match built {
            Ok(compressor) => {
                if from_defaults && !comp_cfg.is_rules() {
                    let saved = db.compressor_config_save(
                        &agent_id.being.being_id,
                        comp_cfg.backend.as_deref(),
                        comp_cfg.model.as_deref(),
                    );
                    if let Err(e) = saved {
                        tracing::warn!("default compressor choice not remembered: {e}");
                    }
                }
                compressor
            }
            // A default that cannot be built must not block the spawn.
            Err(e) if from_defaults && !forced_rules => {
                self.notice(format!(
                    "Default compressor {} not used ({e}); '{name}' compacts by rules — change it with /compact",
                    comp_cfg.describe()
                ));
                agent::history::build_compressor(
                    &agent_api::CompressorConfig::default(),
                    profile.context_budget,
                    Some(memo_store.clone()),
                )
                .await?
            }
            Err(e) => return Err(e.into()),
        };
        let stream_tx = self.stream_tx
            .clone()
            .ok_or("streaming channel not initialized")?;
        let perm_tx = self.perm_tx
            .clone()
            .ok_or("permission channel not initialized")?;
        let mut ctx = AgentLoopContext::new(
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
        // Share the durable memo handle so `/compact` can rebuild the
        // compressor with the same store.
        ctx.memo_store = Some(memo_store);
        // A backend the agent is moved to later sees images too.
        ctx.media_lookup = Some(media_lookup);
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
                .send(agent_api::AgentCommand::JoinTopic { topic: topic.clone() })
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
            PeerRecord {
                name: name.clone(),
                avatar_cid: None,
                enc_public_key: None,
                relayed: None,
            }
        );

        self.notice(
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
            )
            );
        self.update_status_line(db);
        Ok(())
    }

    /// The API key `kind` needs, `None` for a backend without one. A
    /// key that is needed but cannot be loaded is reported as a notice
    /// and `Err`.
    #[cfg(not(target_os = "ios"))]
    async fn backend_api_key(&mut self, kind: agent_api::config::BackendKind) -> Result<Option<String>, ()> {
        let Some(provider) = kind.key_provider() else {
            return Ok(None);
        };
        match llung_core::secrets::load_api_key(provider).await {
            Ok(key) => Ok(Some(key)),
            Err(e) => {
                self.notice(format!("{kind:?} backend needs an API key: {e} (`/key set {provider}`)"));
                Err(())
            }
        }
    }

    /// `/agent spawn` for an agent that is running: move it to the
    /// backend `choice` names without restarting it, and remember
    /// `terms` as its spawn. The agent keeps its identity, history,
    /// grants, watches and queue; a turn in progress finishes on the old
    /// backend. Everything is reported as notices.
    #[cfg(not(target_os = "ios"))]
    async fn move_agent_backend(&mut self, db: &Database, name: &str, choice: SpawnChoice, terms: Vec<String>) {
        use agent_api::command::BackendChoice;
        use agent_api::config::AgentConfig;

        let stored = stored_spawn(db, name);
        if stored.as_ref().is_some_and(|spec| same_terms(&spec.terms, &terms)) {
            let with = if terms.is_empty() { "the built-in backend".to_string() } else { terms.join(" ") };
            self.notice(format!(
                "Agent '{name}' is already running with {with} — name another backend= or model= to move it"
            ));
            return;
        }
        let Some(tx) = self.agent_grant_txs.get(name).cloned() else {
            self.notice(format!("{name}: agent loop unreachable"));
            return;
        };
        let kind = choice.backend_kind;
        let Ok(api_key) = self.backend_api_key(kind).await else {
            return;
        };
        // Warn now when the new model server is not there.
        let probe_config = AgentConfig {
            model: choice.model.clone().unwrap_or_else(|| kind.default_model()),
            backend: kind,
            thinking: choice.thinking,
            ..Default::default()
        };
        let probe = agent::interface::build_backend(&probe_config, api_key.clone(), None).await;
        if let Err(e) = probe.probe().await {
            self.notice(format!(
                "Warning: model backend {kind:?} unreachable ({e}). '{name}' will fail until it is up — or move it again with backend=..."
            ));
        }

        let (respond, answer) = tokio::sync::oneshot::channel();
        let command = agent_api::AgentCommand::SetBackend {
            choice: BackendChoice {
                kind,
                model: choice.model,
                thinking: choice.thinking,
                wake_on_run_end: choice.wake_on_run_end,
                api_key,
            },
            respond,
        };
        if tx.send(command).await.is_err() {
            self.notice(format!("{name}: agent loop unreachable"));
            return;
        }
        // The loop answers between turns.
        let moved = match tokio::time::timeout(std::time::Duration::from_secs(3), answer).await {
            Ok(Ok(Ok(now))) => {
                self.notice(format!(
                    "Agent '{name}' now runs on {now} — same identity, history and grants"
                ));
                true
            }
            Ok(Ok(Err(e))) => {
                self.notice(format!("✗ '{name}' stays on its current backend: {e}"));
                false
            }
            Ok(Err(_)) => {
                self.notice(format!("{name}: agent loop unreachable"));
                false
            }
            Err(_) => {
                self.notice(format!(
                    "Agent '{name}' is in a turn: it moves to {kind:?} · {} when the turn ends (/stop {name} ends it now)",
                    probe_config.model
                ));
                true
            }
        };
        if !moved {
            return;
        }
        // The next launch resumes it on the new backend.
        let being_id = db
            .agent_spawn_load_all()
            .ok()
            .and_then(|all| all.into_iter().find(|(n, _, _)| n == name).map(|(_, being, _)| being));
        let spec = SpawnSpec { terms, topics: stored.map(|spec| spec.topics).unwrap_or_default() };
        let saved = match (being_id, serde_json::to_string(&spec)) {
            (Some(being_id), Ok(json)) => db.agent_spawn_save(name, &being_id, &json).map_err(|e| e.to_string()),
            _ => Err("no remembered spawn to update".to_string()),
        };
        if let Err(e) = saved {
            tracing::warn!("agent spawn not remembered: {e}");
        }
        self.update_status_line(db);
    }

    /// Posts the notice that agents run on a desktop peer; nothing is
    /// spawned or stored.
    #[cfg(target_os = "ios")]
    pub async fn spawn_agent(
        &mut self,
        _db: &Database,
        _name: String,
        _terms: Vec<String>,
        _topics: Vec<String>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.notice(local::UNSUPPORTED);
        Ok(())
    }

    /// `/stop [agent]`: abort the running turn of one agent, or of every
    /// local agent. Queued messages and watches stay.
    pub async fn stop_agents(&mut self, agent: &str) {
        let targets: Vec<String> = if agent.is_empty() {
            let mut all: Vec<String> = self.agent_grant_txs.keys().cloned().collect();
            all.sort();
            all
        } else {
            vec![agent.trim_start_matches('@').to_string()]
        };
        if targets.is_empty() {
            self.notice("no local agents — spawn one with /agent spawn");
            return;
        }
        for name in targets {
            let busy = self.agent_status
                .get(&name)
                .is_some_and(|h| agent_api::status::snapshot(h).turn_since.is_some());
            match self.agent_grant_txs.get(&name) {
                None => self.notice(format!("no local agent named '{name}'")),
                Some(_) if !busy => self.notice(format!("{name}: not in a turn")),
                Some(tx) => {
                    // try_send: never block the UI on a full channel.
                    match tx.try_send(agent_api::AgentCommand::Stop) {
                        Ok(()) => self.notice(format!("{name}: stopping the current turn…")),
                        Err(e) => self.notice(format!("{name}: stop not delivered ({e})")),
                    }
                }
            }
        }
    }

    /// `/status` lines: what every local agent is doing, plus its
    /// watches. The frontend renders them as system messages.
    pub fn agent_status_lines(&self) -> Vec<String> {
        if self.agent_status.is_empty() {
            return vec!["no local agents — spawn one with /agent spawn".to_string()];
        }
        let mut names: Vec<String> = self.agent_status.keys().cloned().collect();
        names.sort();
        let mut lines = Vec::new();
        for name in names {
            let st = agent_api::status::snapshot(&self.agent_status[&name]);
            lines.push(st.summary());
            for w in &st.watches {
                lines.push(format!("    ⏰ {w}"));
            }
            if let Some(e) = &st.last_error {
                lines.push(format!("    last problem: {e}"));
            }
        }
        lines
    }

    /// Bring back, at startup, every remembered agent with unfinished
    /// business (watches or unanswered messages) — a watch set before a
    /// restart must still wake its agent.
    pub async fn resume_agents(&mut self, db: &Database) {
        if !local::SUPPORTED {
            return;
        }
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
                self.notice(format!("could not resume agent '{name}': {e}"));
            }
        }
    }

    /// `/grant list`: standing grants per local agent (round-trips into
    /// each agent's orchestrator loop).
    pub async fn grant_list(&mut self) {
        if self.agent_grant_txs.is_empty() {
            self.notice("no local agents — spawn one with /agent spawn");
            return;
        }
        let mut names: Vec<String> = self.agent_grant_txs.keys().cloned().collect();
        names.sort();
        for name in names {
            let tx = self.agent_grant_txs.get(&name).expect("key from keys");
            let (respond, rx) = tokio::sync::oneshot::channel();
            if tx.send(agent_api::AgentCommand::ListGrants { respond }).await.is_err() {
                self.notice(format!("{name}: agent loop unreachable"));
                continue;
            }
            match tokio::time::timeout(std::time::Duration::from_secs(2), rx).await {
                Ok(Ok(effects)) if effects.is_empty() => {
                    self.notice(format!("{name}: (no standing grants)"));
                }
                Ok(Ok(effects)) => {
                    self.notice(format!("{name}: {}", effects.join(", ")));
                }
                Ok(Err(_)) => self.notice(format!("{name}: grant list dropped")),
                Err(_) => self.notice(format!("{name}: grant list timed out")),
            }
        }
    }

    /// `/grant <effect> perpetual [agent]` / `revoke`: add or remove a
    /// standing grant. Without `agent`, applies to every local agent.
    pub async fn grant_change(&mut self, effect: String, agent: Option<String>, grant: bool) {
        let targets: Vec<String> = match &agent {
            Some(a) => vec![a.clone()],
            None => {
                let mut all: Vec<String> = self.agent_grant_txs.keys().cloned().collect();
                all.sort();
                all
            }
        };
        if targets.is_empty() {
            self.notice("no local agents — spawn one with /agent spawn");
            return;
        }
        for name in targets {
            let Some(tx) = self.agent_grant_txs.get(&name) else {
                self.notice(format!("no local agent named '{name}'"));
                continue;
            };
            let cmd = if grant {
                agent_api::AgentCommand::GrantStanding { effect: effect.clone() }
            } else {
                agent_api::AgentCommand::Revoke { effect: effect.clone() }
            };
            if tx.send(cmd).await.is_err() {
                self.notice(format!("{name}: agent loop unreachable"));
            } else {
                let verb = if grant { "granted (perpetual)" } else { "revoked" };
                self.notice(format!("{name}: `{effect}` {verb}"));
            }
        }
    }

    /// The `/agent spawn` arm: merge with the stored spec exactly as the
    /// old inline block did, then spawn.
    pub async fn spawn_from_command(
        &mut self,
        db: &Database,
        name: String,
        terms: Vec<String>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if !local::SUPPORTED {
            self.notice(local::UNSUPPORTED);
            return Ok(());
        }
        if name.is_empty() {
            self.notice(SPAWN_USAGE);
            return Ok(());
        }
        // Plan C5: `/agent spawn … --save` also writes the persistent
        // declaration (agents.toml) so an always-on host restores it.
        let save = terms.iter().any(|t| t == "--save" || t == "save");
        let typed: Vec<String> = terms
            .into_iter()
            .filter(|t| t != "--save" && t != "save")
            .collect();
        let stored = stored_spawn(db, &name);
        // What is not typed comes from the agent's last spawn, or for a
        // new name from the `agent.defaults.*` settings.
        let terms = crate::spawn::merged_spawn_terms(
            &typed,
            stored.as_ref().map(|spec| spec.terms.as_slice()),
            &crate::spawn::SpawnDefaults::from_settings(),
        );
        let running = self.agent_cmd_txs.contains_key(&name);
        if terms != typed && !terms.is_empty() && !running {
            let from = if stored.is_some() { "as last time" } else { "from the defaults" };
            self.notice(format!("Spawning '{name}' with {} ({from})", terms.join(" ")));
        }
        let mut topics = vec![self.current_topic.clone()];
        for t in stored.map(|s| s.topics).clone().unwrap_or_default() {
            if !topics.contains(&t) {
                topics.push(t);
            }
        }
        let topics_for_save = topics.clone();
        let terms_for_save = terms.clone();
        self.spawn_agent(db, name.clone(), terms, topics).await?;
        if save {
            self.save_agent_declaration(db, &name, &terms_for_save, &topics_for_save)
                .await;
        }
        Ok(())
    }

    /// Write/update the agents.toml entry for a just-spawned agent
    /// (plan C5). The current allowlist and grants are captured so the
    /// host comes back exactly as configured. A failed write is a
    /// NOTICE, never a spawn failure: the agent runs NOW regardless.
    async fn save_agent_declaration(
        &mut self,
        db: &Database,
        name: &str,
        terms: &[String],
        topics: &[String],
    ) {
        let mut backend = None;
        let mut model = None;
        let mut thinking = None;
        let mut wake_on_run_end = false;
        for t in terms {
            if let Some(v) = t.strip_prefix("backend=") {
                backend = Some(v.to_string());
            } else if let Some(v) = t.strip_prefix("model=") {
                model = Some(v.to_string());
            } else if let Some(v) = t.strip_prefix("thinking=") {
                thinking = Some(v.to_string());
            } else if let Some(v) = t.strip_prefix("wake=") {
                wake_on_run_end = matches!(v, "on" | "true" | "1");
            }
        }
        // Live allowlist + grants from the running loop (best effort;
        // short timeouts — the file can always be hand-edited).
        let being_id = db
            .agent_spawn_load_all()
            .ok()
            .and_then(|all| all.into_iter().find(|(n, _, _)| n == name).map(|(_, b, _)| b));
        let (authorized, grants) = match (&being_id, self.agent_grant_txs.get(name)) {
            (Some(_), Some(tx)) => {
                // Short round trips into the loop (same pattern as
                // grant_list); a busy loop just yields empty lists —
                // the file stays hand-editable.
                let (asend, arecv) = tokio::sync::oneshot::channel();
                let (gsend, grecv) = tokio::sync::oneshot::channel();
                let _ = tx.try_send(agent_api::AgentCommand::ListAuthorized { respond: asend });
                let _ = tx.try_send(agent_api::AgentCommand::ListGrants { respond: gsend });
                let auth = tokio::time::timeout(std::time::Duration::from_millis(500), arecv)
                    .await
                    .ok()
                    .and_then(|r| r.ok())
                    .unwrap_or_default();
                let grants = tokio::time::timeout(std::time::Duration::from_millis(500), grecv)
                    .await
                    .ok()
                    .and_then(|r| r.ok())
                    .unwrap_or_default();
                (auth, grants)
            }
            _ => (Vec::new(), Vec::new()),
        };
        let path = crate::host::host_config_path();
        let mut cfg = crate::host::HostConfig::load(&path).unwrap_or_else(|e| {
            tracing::warn!("{e}; writing a fresh file");
            Default::default()
        });
        let (compressor_backend, compressor_model) = being_id
            .as_deref()
            .and_then(|b| db.compressor_config_load(b).ok().flatten())
            .unwrap_or((None, None));
        cfg.upsert(crate::host::AgentEntry {
            name: name.to_string(),
            backend,
            model,
            thinking,
            topics: topics.to_vec(),
            authorized,
            grants,
            wake_on_run_end,
            compressor_backend,
            compressor_model,
        });
        match cfg.save(&path) {
            Ok(()) => self.notice(format!("saved to {}", path.display())),
            Err(e) => self.notice(format!("⚠ could not write {}: {e}", path.display())),
        }
    }

    /// Plan C5: spawn every agent declared in `agents.toml`. Called by
    /// an always-on host (`llung-cli --headless`) after the network is
    /// up. Idempotent per process (a name already running is skipped)
    /// and tolerant per entry: one bad entry warns, the rest spawn.
    /// API keys are NOT in the file — a cloud backend without a keyring
    /// entry fails to spawn with the usual `/key set` notice.
    pub async fn spawn_host_agents(&mut self, db: &Database) {
        if !local::SUPPORTED {
            return;
        }
        let path = crate::host::host_config_path();
        let cfg = match crate::host::HostConfig::load(&path) {
            Ok(cfg) => cfg,
            Err(e) => {
                self.notice(format!("⚠ {e}"));
                return;
            }
        };
        if cfg.agents.is_empty() {
            return;
        }
        // The owner can always drive (see the host.rs note: a typo in
        // `authorized` must not lock the operator out).
        let owner = db.owner_being_id().ok().flatten();
        for entry in cfg.agents {
            if self.agent_grant_txs.contains_key(&entry.name) {
                continue;
            }
            let mut topics = entry.topics.clone();
            if topics.is_empty() {
                topics.push(self.current_topic.clone());
            }
            tracing::info!(agent = %entry.name, "spawning persistent agent (agents.toml)");
            let mut terms = entry.terms();
            // Plan C7: the declaration's wake flag rides along as a term
            // unless the terms already carry one.
            if entry.wake_on_run_end && !terms.iter().any(|t| t.starts_with("wake=")) {
                terms.push("wake=on".to_string());
            }
            if let Err(e) = self
                .spawn_agent(db, entry.name.clone(), terms, topics)
                .await
            {
                self.notice(format!("could not spawn persistent agent '{}': {e}", entry.name));
                continue;
            }
            // C1 allowlist: the entry's ids + the owner.
            let Some(tx) = self.agent_grant_txs.get(&entry.name) else {
                continue;
            };
            let mut wanted = entry.authorized.clone();
            if let Some(o) = &owner {
                if !wanted.iter().any(|b| b == o) {
                    wanted.push(o.clone());
                }
            }
            for being in &wanted {
                let _ = tx
                    .send(agent_api::AgentCommand::Authorize {
                        being_id: being.clone(),
                    })
                    .await;
            }
            for effect in &entry.grants {
                let _ = tx
                    .send(agent_api::AgentCommand::GrantStanding {
                        effect: effect.clone(),
                    })
                    .await;
            }
            // Declared history compressor (None backend = rules default,
            // which spawn already applied — only send when configured).
            if entry.compressor_backend.is_some() {
                let (respond, rx) = tokio::sync::oneshot::channel();
                let _ = tx
                    .send(agent_api::AgentCommand::SetCompressor {
                        config: agent_api::CompressorConfig {
                            backend: entry.compressor_backend.clone(),
                            model: entry.compressor_model.clone(),
                        },
                        respond,
                    })
                    .await;
                // A saved-but-now-broken compressor (missing key, dead
                // backend) must not fail the spawn: log and continue.
                tokio::spawn(async move {
                    match rx.await {
                        Ok(Err(e)) => tracing::warn!("saved compressor not applied: {e}"),
                        Ok(Ok(desc)) => tracing::info!(compressor = %desc, "compressor applied"),
                        Err(_) => {}
                    }
                });
            }
        }
    }

    /// `/compact [agent] [backend=… model=… | rules]` — configure the
    /// history compressor. No args: list each local agent's choice.
    /// `rules` (or no backend) = truncation only. With no agent named,
    /// applies to every local agent (like `/grant`).
    pub async fn compact_command(&mut self, args: &str) {
        let tokens: Vec<&str> = args.split_whitespace().collect();
        if tokens.is_empty() {
            // List each local agent's persisted compressor choice.
            let names: Vec<String> = {
                let mut n: Vec<String> = self.agent_grant_txs.keys().cloned().collect();
                n.sort();
                n
            };
            if names.is_empty() {
                self.notice("no local agents — spawn one with /agent spawn");
                return;
            }
            for name in names {
                let Some(tx) = self.agent_grant_txs.get(&name) else { continue };
                let (respond, rx) = tokio::sync::oneshot::channel();
                if tx.send(agent_api::AgentCommand::GetCompressor { respond }).await.is_err() {
                    self.notice(format!("{name}: agent loop unreachable"));
                    continue;
                }
                match tokio::time::timeout(std::time::Duration::from_secs(2), rx).await {
                    Ok(Ok(cfg)) => self.notice(format!("{name}: compact {}", cfg.describe())),
                    _ => self.notice(format!("{name}: compressor query timed out")),
                }
            }
            return;
        }

        // Target: a leading bare word (not rules / not key=value) names one
        // agent; otherwise the change applies to all local agents.
        let first = tokens[0];
        let (target, rest): (Option<String>, Vec<&str>) =
            if first == "rules" || first.contains('=') {
                (None, tokens.clone())
            } else {
                (Some(first.trim_start_matches('@').to_string()), tokens[1..].to_vec())
            };

        // Parse the config from the remaining tokens.
        let cfg = if rest.contains(&"rules") {
            agent_api::CompressorConfig::default()
        } else if rest == ["default"] {
            compact_defaults()
        } else {
            let mut backend = None;
            let mut model = None;
            for t in &rest {
                if let Some(v) = t.strip_prefix("backend=") {
                    backend = Some(v.to_string());
                } else if let Some(v) = t.strip_prefix("model=") {
                    model = Some(v.to_string());
                } else {
                    self.notice(format!("unknown /compact term '{t}'. {COMPACT_USAGE}"));
                    return;
                }
            }
            // A model alone goes to the default compressor backend.
            let backend = backend.or_else(|| compact_defaults().backend);
            if backend.is_none() {
                self.notice(COMPACT_USAGE);
                return;
            }
            agent_api::CompressorConfig { backend, model }
        };

        let targets: Vec<String> = match target {
            Some(a) => vec![a],
            None => {
                let mut n: Vec<String> = self.agent_grant_txs.keys().cloned().collect();
                n.sort();
                n
            }
        };
        if targets.is_empty() {
            self.notice("no local agents — spawn one with /agent spawn");
            return;
        }
        for name in targets {
            let Some(tx) = self.agent_grant_txs.get(&name) else {
                self.notice(format!("no local agent named '{name}'"));
                continue;
            };
            let (respond, rx) = tokio::sync::oneshot::channel();
            if tx.send(agent_api::AgentCommand::SetCompressor { config: cfg.clone(), respond }).await.is_err() {
                self.notice(format!("{name}: agent loop unreachable"));
                continue;
            }
            // The agent answers with what it ACTUALLY applied: a
            // missing API key or unknown backend leaves the old
            // compressor in place, and the notice must say so —
            // claiming "compact nvidia/..." while the spinner still
            // says ollama/gemma4:31b is what made /compact feel
            // hard-coded.
            match tokio::time::timeout(std::time::Duration::from_secs(10), rx).await {
                Ok(Ok(Ok(desc))) => self.notice(format!("{name}: compact {desc}")),
                Ok(Ok(Err(e))) => {
                    let current = self.compact_status_line(&name).await;
                    self.notice(format!("{name}: compressor NOT changed ({e}); still on {current}"));
                }
                _ => self.notice(format!("{name}: compressor query timed out")),
            }
        }
    }

    /// One line naming the compressor an agent currently runs, for the
    /// failure branch of `/compact` (best effort; "unknown" on timeout).
    async fn compact_status_line(&mut self, name: &str) -> String {
        let Some(tx) = self.agent_grant_txs.get(name) else { return "unknown".into() };
        let (respond, rx) = tokio::sync::oneshot::channel();
        if tx.send(agent_api::AgentCommand::GetCompressor { respond }).await.is_err() {
            return "unknown".into();
        }
        match tokio::time::timeout(std::time::Duration::from_secs(2), rx).await {
            Ok(Ok(cfg)) => cfg.describe(),
            _ => "unknown".into(),
        }
    }

    /// `/agent allow <agent> [<being-id>|me]` — with a being: let it
    /// drive the agent; without: list the current allowlist (plan C1).
    pub async fn agent_allow(&mut self, args: &str) {
        let mut parts = args.split_whitespace();
        let Some(agent) = parts.next() else {
            self.notice(AGENT_ALLOW_USAGE);
            return;
        };
        let being_arg = parts.next();
        if parts.next().is_some() {
            self.notice(AGENT_ALLOW_USAGE);
            return;
        }
        let Some(tx) = self.agent_command_tx(agent) else {
            return;
        };
        let name = agent.trim_start_matches('@');
        let Some(being_arg) = being_arg else {
            // No being given: list the allowlist (round trip into the
            // agent loop, same pattern as `/grant list`).
            let (respond, rx) = tokio::sync::oneshot::channel();
            if tx.send(agent_api::AgentCommand::ListAuthorized { respond }).await.is_err() {
                self.notice(format!("{name}: agent loop unreachable"));
                return;
            }
            match tokio::time::timeout(std::time::Duration::from_secs(2), rx).await {
                Ok(Ok(list)) if list.is_empty() => self.notice(format!(
                    "{name}: nobody may drive it (the allowlist is empty — it answers no @mention)"
                )),
                Ok(Ok(list)) => self.notice(format!("{name}: may be driven by {}", list.join(", "))),
                Ok(Err(_)) => self.notice(format!("{name}: allowlist dropped")),
                Err(_) => self.notice(format!("{name}: allowlist timed out")),
            }
            return;
        };
        let being = match self.resolve_being_arg(being_arg) {
            Ok(b) => b,
            Err(e) => {
                self.notice(e);
                return;
            }
        };
        if tx
            .send(agent_api::AgentCommand::Authorize {
                being_id: being.clone(),
            })
            .await
            .is_err()
        {
            self.notice(format!("{name}: agent loop unreachable"));
            return;
        }
        self.notice(format!("{name}: `{being}` may now drive it"));
    }

    /// `/agent deny <agent> <being-id>|me` — remove a being from the
    /// allowlist. The revocation is persisted as a tombstone, so a
    /// respawn does not re-seed it.
    pub async fn agent_deny(&mut self, args: &str) {
        let mut parts = args.split_whitespace();
        let (Some(agent), Some(being_arg)) = (parts.next(), parts.next()) else {
            self.notice(AGENT_DENY_USAGE);
            return;
        };
        if parts.next().is_some() {
            self.notice(AGENT_DENY_USAGE);
            return;
        }
        let Some(tx) = self.agent_command_tx(agent) else {
            return;
        };
        let name = agent.trim_start_matches('@');
        let being = match self.resolve_being_arg(being_arg) {
            Ok(b) => b,
            Err(e) => {
                self.notice(e);
                return;
            }
        };
        if tx
            .send(agent_api::AgentCommand::Deauthorize {
                being_id: being.clone(),
            })
            .await
            .is_err()
        {
            self.notice(format!("{name}: agent loop unreachable"));
            return;
        }
        self.notice(format!(
            "{name}: `{being}` may no longer drive it (an empty allowlist means it answers nobody)"
        ));
    }

    /// `<being>` for `/agent allow|deny`: `me`/`owner` means this
    /// account's being, anything else must be a base58 being id.
    /// Display NAMES are deliberately not accepted: a name reaches us via
    /// presence or a message payload, both self-reported (plan C1 rule:
    /// never authorize from self-reported data). Remote ids come from
    /// device pairing (C2).
    fn resolve_being_arg(&self, arg: &str) -> Result<String, String> {
        let arg = arg.trim().trim_start_matches('@');
        if arg.eq_ignore_ascii_case("me") || arg.eq_ignore_ascii_case("owner") {
            return if self.self_being_id.is_empty() {
                Err("no account is registered on this device".to_string())
            } else {
                Ok(self.self_being_id.clone())
            };
        }
        arg.parse::<libp2p::PeerId>()
            .map(|p| p.to_base58())
            .map_err(|_| {
                format!(
                    "'{arg}' is not a being id — give a base58 id, or `me` for this account. \
                     Display names are not accepted (they are self-reported)."
                )
            })
    }

    /// A running local agent's command channel, or a notice and `None`.
    fn agent_command_tx(&mut self, agent: &str) -> Option<mpsc::Sender<agent_api::AgentCommand>> {
        let name = agent.trim_start_matches('@');
        match self.agent_grant_txs.get(name) {
            Some(tx) => Some(tx.clone()),
            None => {
                self.notice(format!("no local agent named '{name}'"));
                None
            }
        }
    }
}

/// `/agent allow|deny` usage lines (plan C1).
const AGENT_ALLOW_USAGE: &str =
    "Usage: /agent allow <agent> [<being-id>|me] — without a being, lists who may drive it";
const AGENT_DENY_USAGE: &str = "Usage: /agent deny <agent> <being-id>|me";
const COMPACT_USAGE: &str = "Usage: /compact [agent] backend=<name> [model=<id>] | /compact [agent] default | /compact [agent] rules \
     (default: the compact.defaults.* settings; a model alone goes to the default backend)";

/// The compressor of the `compact.defaults.*` settings: rules-only
/// when no backend is set there, or when it is `rules`.
fn compact_defaults() -> agent_api::CompressorConfig {
    use llung_settings::keys;
    match keys::COMPACT_DEFAULT_BACKEND.text().filter(|b| !b.eq_ignore_ascii_case("rules")) {
        Some(backend) => {
            agent_api::CompressorConfig { backend: Some(backend), model: keys::COMPACT_DEFAULT_MODEL.text() }
        }
        None => agent_api::CompressorConfig::default(),
    }
}

/// Plan C1: the beings allowed to drive an agent.
///
/// Persisted per agent in the account DB. The FIRST spawn seeds the
/// account's human being (the owner) and records it, so later
/// `/agent deny` decisions survive a respawn (the tombstone row is what
/// `authorized_is_configured` sees). An empty list means the agent
/// answers nobody — fail closed, never fail open.
#[cfg(not(target_os = "ios"))]
fn authorized_for(
    db: &Database,
    agent_being_id: &str,
) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    if db.authorized_is_configured(agent_being_id)? {
        return Ok(db.authorized_load(agent_being_id)?);
    }
    // The owner: the account's human being (locally spawned agents are
    // rows in `beings` too, so this filters on kind). No owner → no
    // allowlist → the agent answers nobody until `/agent allow`.
    let Some(owner) = db.owner_being_id()? else {
        return Ok(Vec::new());
    };
    db.authorized_set(agent_being_id, &owner, true)?;
    Ok(vec![owner])
}
