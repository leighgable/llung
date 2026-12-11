//! Slash-command implementations extracted from `tui::App` (B1
//! slice 5): invite, attach, places, keys, plot, grant-pending.

use crate::commands::parse_invite_args;
use crate::paths::normalize_plot_path;
use crate::spawn::stored_spawn;
use crate::util::tier_label;
use crate::{ClientCore, ClientEvent, ViewDisposition};
use libp2p::{PeerId, gossipsub::IdentTopic};
use llung_core::network::message::{Attachment, AttachmentKind, ChatMessage, MessageKind};
use llung_core::identity::crypto::encrypt_to_public_key;
use llung_core::network::NetworkCommand;
use llung_core::protocol::invite::InvitePayload;
use llung_core::storage::db::Database;
use llung_core::utils::generate_cid_from_bytes;
use std::error::Error;

impl ClientCore {

    pub async fn handle_invite_command(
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
                        .send(agent_api::AgentCommand::JoinTopic { topic: topic_id.clone() })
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

        // Plan C3: ONE shared key per topic (reuse the stored one or mint
        // it), so every invitee can read the others. Sealed into the
        // invite DM; the engine seals the topic's gossipsub payloads.
        let topic_key_hex =
            llung_core::network::topic_crypto::TopicKey(self.ensure_topic_key(&topic_id)).to_hex();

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
                encryption_key: topic_key_hex.clone(),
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

        // Join the topic ourselves; the frontend re-renders the view
        // (TopicJoined) BEFORE the notice, matching the old order.
        self.join_topic(&topic_id);
        self.emit(ClientEvent::TopicJoined { topic: topic_id.clone() });

        let invited_names = peer_queries.join(", ");
        self.notice(format!("Invited {invited_names} to '{display_name}' — now in #{topic_id}"));
        Ok(())
    }

    pub async fn send_attachment(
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
            // Images within the transfer cap (MAX_IMAGE_BYTES) also go
            // into the relay caches, so peers behind NATs and your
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

        if let Some(tx) = &self.cmd_tx {
            tx.send(NetworkCommand::PublishMessage {
                topic: IdentTopic::new(&self.current_topic),
                contents: serde_json::to_vec(&msg)?,
            })
            .await?;
        }

        // Own message on the focused branch: always rendered. The
        // frontend decodes the image thumbnail on the render path
        // (B1-CLIENT-EXTRACTION slice 5).
        self.emit(ClientEvent::MessageStored {
            msg,
            view: ViewDisposition::Render,
        });
        Ok(())
    }

    /// `/key list`: which providers have a stored key (env override not
    /// visible to the keyring — mentioned for completeness).
    /// `/key list`: which providers have a stored key (env override not
    /// visible to the keyring — mentioned for completeness).
    pub async fn key_list_lines(&mut self) -> Vec<String> {
        let mut lines = Vec::new();
        for provider in agent_api::config::BackendKind::KEY_PROVIDERS {
            match llung_core::secrets::has_api_key(provider).await {
                true => lines.push(format!("{provider}: set")),
                false => lines.push(format!(
                    "{provider}: not set — `/key set {provider}` or LLUNG_{}_API_KEY",
                    provider.to_ascii_uppercase()
                )),
            }
        }
        lines
    }

    /// `/places`: where agents work on this machine.
    pub fn places_show(&mut self) -> Vec<String> {
        let mut lines = vec!["Agent places (workspace · runs · rw · data):".to_string()];
        for line in crate::local::places_lines() {
            lines.push(format!("  {line}"));
        }
        lines.push(
            "  change: /workspace <dir>|reset · /runs <dir>|reset · /rw add|rm <dir> · /data add|rm <dir>".to_string(),
        );
        lines
    }

    /// `/workspace`, `/runs`, `/data add|rm`: apply, save, and report.
    /// Local agents adopt the change at their next turn (their prompt
    /// leads with a NOTICE of what changed) and REPL sessions restart
    /// on next use — nothing is published to the network: paths are
    /// machine-local.
    pub fn places_change(&mut self, change: agent_api::places::Change) {
        match crate::local::places_change(change) {
            Err(e) => self.notice(format!("✗ {e}")),
            Ok(report) => {
                if report.changes.is_empty() {
                    self.notice("places unchanged");
                }
                for c in &report.changes {
                    self.notice(format!("✓ {c}"));
                }
                for w in &report.warnings {
                    self.notice(format!("⚠ {w}"));
                }
                if !report.changes.is_empty() {
                    let n = self.agent_grant_txs.len();
                    if n > 0 {
                        self.notice(format!(
                            "{n} local agent(s) will be told at their next turn; their REPL \
                             sessions restart on next use"
                        ));
                    }
                }
            }
        }
    }

    /// `/modelserver`, `/interpreters`: the runtime settings.
    pub fn runtime_show(&mut self) -> Vec<String> {
        let mut lines = vec!["Runtime (model server · interpreters):".to_string()];
        for line in crate::local::runtime_lines() {
            lines.push(format!("  {line}"));
        }
        lines.push(
            "  change: /modelserver url|model|protocol <value>|reset · /interpreters add|rm <path>"
                .to_string(),
        );
        lines
    }

    /// `/modelserver …`, `/interpreters add|rm`: apply, save, and
    /// report. Nothing is published to the network.
    pub fn runtime_change(&mut self, change: agent_api::settings::Change) {
        use agent_api::settings::Change;
        let scope = match change {
            Change::AddInterpreter(_) | Change::RemoveInterpreter(_) => {
                "interpreter sessions started from now on use it; running sessions keep theirs"
            }
            _ => "agents spawned from now on use it; running agents keep theirs",
        };
        match crate::local::runtime_change(change) {
            Err(e) => self.notice(format!("✗ {e}")),
            Ok(report) => {
                if report.changes.is_empty() {
                    self.notice("runtime settings unchanged");
                }
                for c in &report.changes {
                    self.notice(format!("✓ {c} — {scope}"));
                }
                for w in &report.warnings {
                    self.notice(format!("⚠ {w}"));
                }
            }
        }
    }

    /// `/grant pending`: the prompt queue, as display lines.
    pub fn grant_pending_lines(&self) -> Vec<String> {
        if let Some(req) = &self.pending_perm {
            vec![format!(
                "pending: {} asks `{}`{} — answer with y/Y/n",
                req.agent_name,
                req.effect,
                tier_label(req.tier)
            )]
        } else if !self.perm_queue.is_empty() {
            vec![format!("{} permission request(s) queued", self.perm_queue.len())]
        } else {
            vec!["no pending permission requests".to_string()]
        }
    }

    /// `/key delete <provider>`: remove a stored key.
    pub async fn delete_key(&mut self, provider: String) {
        match llung_core::secrets::delete_api_key(&provider).await {
            Ok(true) => self.notice(format!("deleted {provider} API key")),
            Ok(false) => self.notice(format!("no stored {provider} key")),
            Err(e) => self.notice(format!("✗ {e}")),
        }
    }

    /// Store the masked-entry buffer (the TUI owns the buffer; the
    /// client owns the keyring side).
    pub async fn store_key(&mut self, provider: String, key: String) {
        if key.is_empty() {
            self.notice(format!("key entry for '{provider}' cancelled (empty)"));
            return;
        }
        match llung_core::secrets::store_api_key(&provider, &key).await {
            Ok(()) => self.notice(format!(
                "🔑 stored {provider} API key in the {store}",
                provider = provider,
                store = llung_core::secrets::STORE_NAME
            )),
            Err(e) => self.notice(format!(
                "✗ storing {provider} key failed: {e}",
                provider = provider
            )),
        }
    }

    /// `/plot <path> [kind=…] [x=col] [y=col] [z=col] [bins=N]` — parse
    /// into plot_device arguments. Ok((call_id, arguments_json)).
    pub fn prepare_plot(&self, args: &str) -> Result<(String, String), String> {
        let mut parts = args.split_whitespace();
        let Some(path) = parts.next() else {
            return Err(
                "Usage: /plot <csv-path> [kind=scatter|histogram|cdf] [x=col] [y=col] [z=col] [bins=N]"
                    .to_string(),
            );
        };
        let mut map = serde_json::json!({
            "path": normalize_plot_path(path),
        });
        for kv in parts {
            let Some((k, v)) = kv.split_once('=') else {
                return Err(format!(
                    "Usage: /plot <csv-path> [kind=…] [x=col] [y=col] [z=col] [bins=N] — '{kv}' is not key=value"
                ));
            };
            map[k] = serde_json::Value::String(v.to_string());
        }
        let arguments = map.to_string();
        let call_id = generate_cid_from_bytes(
            &(self.peer_id.clone() + &arguments).as_bytes(),
        )
        .unwrap_or_else(|_| uuid::Uuid::new_v4().to_string());
        Ok((call_id, arguments))
    }

    /// Run plot_device on prepared arguments.
    pub async fn run_plot(arguments: &str) -> Result<String, String> {
        crate::local::run_tool("plot_device", arguments).await
    }
}
