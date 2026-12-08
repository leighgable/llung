//! Network event handling extracted from `tui::App` (B1 slice 2):
//! presence/mesh dialing and the relay image pipeline.

use crate::paths::expand_file_mentions;
use crate::util;
use crate::{ClientEvent, ClientCore, PeerRecord, ViewDisposition};
use libp2p::gossipsub::IdentTopic;
use libp2p::PeerId;
use llung_core::identity::being::PresenceMessage;
use llung_core::network::message::{AttachmentKind, ChatMessage, MessageKind};
use llung_core::network::{NetworkCommand, NetworkEvent};
use llung_core::protocol::invite::InvitePayload;
use llung_core::storage::db::Database;
use llung_core::utils::generate_cid_from_bytes;
use util::{should_dial_for_mesh, MESH_TARGET};

impl ClientCore {
    // ── B1 slice 6: event reduction ──

    pub fn handle_presence(&mut self, db: &Database, sender: PeerId, presence: PresenceMessage) {
        // Plan C2: verify any device cert before trusting it, and cache
        // it so our agents can map this remote machine to its being
        // (C1's remote-device authorization). A cert that fails
        // verification is ignored entirely — never cached.
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let mut cert_valid_for_own_being = false;
        if let Some(cert) = &presence.device_cert {
            if cert.verify(now).is_ok()
                && cert.machine_peer_id() == presence.machine_id.to_base58()
                && !db.device_is_revoked(cert.machine_peer_id()).unwrap_or(true)
            {
                let _ = db.device_cert_save(cert);
                cert_valid_for_own_being = !self.self_being_id.is_empty()
                    && cert.being_id() == self.self_being_id;
            }
        }

        // Key by being_id if your PresenceMessage has it, otherwise by peer_id
        let key = if presence.being_id.is_empty() {
            sender.to_base58()
        } else {
            presence.being_id.clone()
        };
        let machine = presence.machine_id.to_base58();
        self.machine_beings.insert(machine.clone(), key.clone());
        // Plan C6: remember this machine's DM key so we can seal
        // forwarded permission prompts to it (the owner's other devices).
        if let Some(enc) = presence.enc_public_key {
            self.machine_enc_keys.insert(machine.clone(), enc);
        }
        let relayed = self
            .last_transports
            .get(&machine)
            .copied()
            .unwrap_or(None);
        self.known_peers.insert(
            key.clone(),
            PeerRecord {
                name: presence.human_name.clone(),
                avatar_cid: presence.avatar_cid,
                enc_public_key: presence.enc_public_key,
                relayed,
            },
        );
        // Presence may arrive after the peer's messages did.
        self.emit(ClientEvent::PeerRenamed {
            being_id: key,
            name: presence.human_name.clone(),
        });

        // Another device of OUR account: dial its advertised addresses
        // so the history-exchange protocol can sync the account across
        // devices (over direct, hole-punched, or relay-circuit paths).
        // Own devices always get dialed, mesh rules don't apply.
        let their_machine = presence.machine_id.to_base58();
        // Plan C2: an "own device" must present a VALID being-signed cert
        // for our being — not merely claim our being_id in presence
        // (which any peer could forge). No cert / bad cert → treated as a
        // stranger (mesh rules), never auto-dialed as our own device.
        let is_own_device = cert_valid_for_own_being && their_machine != self.peer_id;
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

    /// Drain one relay-fetched image result: cache it, drop the inflight
    /// marker, notify the frontend.
    pub fn handle_image_result(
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

    /// Plan C4 (measure): a machine peer connected/disconnected, and
    /// whether its live path is a relay circuit. Stamped onto the being
    /// record the peer list shows (resolving machine → being through
    /// presence, or C2's cached certs when presence hasn't arrived).
    pub fn handle_peer_transport(&mut self, peer: PeerId, connected: bool, relayed: bool) {
        let machine = peer.to_base58();
        let flag = connected.then_some(relayed);
        // Remember even without a mapping yet: presence may come later.
        self.last_transports.insert(machine.clone(), flag);
        // Machine → being comes from presence when it has arrived;
        // until then the machine id itself keys the record (the same
        // fallback handle_presence uses for cert-less peers).
        let being = self
            .machine_beings
            .get(&machine)
            .cloned()
            .unwrap_or_else(|| machine.clone());
        if let Some(info) = self.known_peers.get_mut(&being) {
            info.relayed = flag;
        }
    }

    /// Cache a relay-fetched image locally; the frontend re-attaches
    /// thumbnails (load_missing_avatars) and redraws on `ImageCached`.
    pub fn on_image_fetched(&mut self, db: &Database, cid: &str, data: &[u8]) {
        if db.save_avatar_cache(cid, data).is_err() {
            return;
        }
        self.emit(ClientEvent::ImageCached { cid: cid.into() });
    }
    pub fn handle_network_event(&mut self, ev: NetworkEvent, db: &Database) {
        match ev {
            NetworkEvent::MessageReceived {
                sender,
                // The signing author. The chat reducers key peers by the
                // propagation source (presence, mesh dialing, DMs), so it
                // is not used here; agent-turn authorization (plan C1)
                // happens in the orchestrator, which reads `author`.
                author: _,
                data,
                topic,
            } => {
                if let Ok(msg) = serde_json::from_slice::<ChatMessage>(&data) {
                    self.handle_chat_message(msg, db);
                    return;
                }

                if let Ok(presence) = serde_json::from_slice::<PresenceMessage>(&data) {
                    self.handle_presence(db, sender, presence);
                    return;
                }

                let text = String::from_utf8_lossy(&data).into_owned();
                self.handle_raw_text(sender, topic, text, db);
            }

            NetworkEvent::PeerTransport {
                peer_id,
                connected,
                relayed,
            } => {
                self.handle_peer_transport(peer_id, connected, relayed);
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
                // Re-render the branch (frontend) so synced history
                // appears in the windowed view (view_ids must pick up
                // new ancestors).
                self.emit(ClientEvent::HistoryMerged { new_count });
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

    pub fn handle_chat_message(&mut self, msg: ChatMessage, db: &Database) {
        // Save to local history
        if let Err(e) = db.save_message(&msg) {
            self.notice(format!("Failed to save message: {e}"));
        }
        // Keep the cached DAG current for every topic (dedup is idempotent).
        self.ensure_dag(db);
        self.dag_insert(&msg);

        // Learn new peers by their stable being_id
        if !msg.sender_name.is_empty() && !self.known_peers.contains_key(&msg.sender_id) {
            self.known_peers.insert(
                msg.sender_id.clone(),
                PeerRecord {
                    name: msg.sender_name.clone(),
                    avatar_cid: None,
                    enc_public_key: None,
                    relayed: None,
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
            self.emit(ClientEvent::MessageStored {
                msg,
                view: ViewDisposition::OffTopic,
            });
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
                // Conversational traffic renders when its parent is part
                // of the focused branch VIEW (ancestor chain + the
                // conversational sibling subtrees it folds in). An
                // ancestor-only test mis-flagged interleaved tool/agent
                // traffic as "another branch" once the cursor followed a
                // sibling (the turn DAG is a star under the trigger).
                // O(1) membership set with a DAG fallback instead of
                // the old per-message O(chain) walk (quadratic over a
                // long research session).
                conversational && self.parent_in_view(&msg.topic, p)
            }
        };
        if !extends_focus {
            self.emit(ClientEvent::MessageStored {
                msg,
                view: ViewDisposition::OtherBranch,
            });
            return;
        }

        // The view follows messages that extend the current branch (the
        // frontend drops the streaming preview, renders the row, grows
        // and retrims the window — same order as before the split).
        self.follow_message(&msg.topic, &msg.id);
        self.emit(ClientEvent::MessageStored {
            msg,
            view: ViewDisposition::Render,
        });
    }

    pub fn handle_raw_text(&mut self, sender: PeerId, topic: String, text: String, db: &Database) {
        let sender_id = sender.to_base58();
        let sender_name = self.known_peers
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
            self.notice(format!("Failed to save message: {e}"));
        }
        self.dag_insert(&msg);

        if topic == self.current_topic {
            // NOTE (B1): raw text renders through the panel's message
            // renderer instead of a hand-built push — same Human row.
            self.emit(ClientEvent::MessageStored {
                msg,
                view: ViewDisposition::Render,
            });
        }
    }

    pub fn handle_direct_message(&mut self, sender: PeerId, payload: Vec<u8>, db: &Database) {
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

        // Plan C6: remote permission approval / kill-switch envelopes.
        if let Ok(env) = serde_json::from_slice::<llung_core::identity::remote::RemoteEnvelope>(&plaintext) {
            use llung_core::identity::remote::RemoteEnvelope;
            match env {
                RemoteEnvelope::Reply(reply) => self.handle_remote_reply(db, &reply),
                RemoteEnvelope::Command(cmd) => self.handle_remote_command(db, &cmd),
                RemoteEnvelope::Ask(ask) => {
                    // Plan C6: only accept a forwarded prompt from a host
                    // that is a certified device of OUR being — a stranger
                    // must not be able to inject approval sheets. (The
                    // reply is signed + sealed back to that host anyway,
                    // but gate the UI surface too.)
                    let now = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs() as i64)
                        .unwrap_or(0);
                    let host_being = db.verified_cert_being(&sender.to_base58(), now).unwrap_or(None);
                    if !self.self_being_id.is_empty() && host_being.as_deref() == Some(self.self_being_id.as_str()) {
                        self.handle_remote_ask(ask);
                    } else {
                        tracing::warn!(%sender, "ignored a remote permission ask from an unverified host");
                    }
                }
                RemoteEnvelope::Settled(s) => self.handle_remote_settled(&s.request_id),
            }
            return;
        }

        let text = String::from_utf8_lossy(&plaintext).into_owned();
        let dm_id = sender.to_base58();
        let dm_name = format!("[DM] {}", self.resolve_name(&sender));
        self.emit(ClientEvent::DirectMessage {
            sender_id: dm_id,
            name: dm_name,
            text,
        });
    }

    pub fn handle_invite(&mut self, sender: PeerId, invite: InvitePayload) {
        let topic_id = invite.topic_id;

        // Plan C3: adopt the topic key the inviter sent (if any) so we
        // can read and write the private topic, then follow the invite.
        if !invite.encryption_key.is_empty() {
            if let Ok(k) = llung_core::network::topic_crypto::TopicKey::from_hex(&invite.encryption_key) {
                self.set_topic_key(&topic_id, k.0);
            }
        }
        // Follow the invite into the new topic.
        self.join_topic(&topic_id);
        self.emit(ClientEvent::TopicJoined { topic: topic_id.clone() });

        let from = self.resolve_name(&sender);
        self.notice(format!(
            "{} invited you to '{}' — switched to #{}",
            from, invite.display_name, topic_id
        ));
    }

    /// Send one chat message (the Enter path): expand mentions, pick
    /// the branch focus as parent, persist, publish, follow the branch.
    pub async fn send_text(
        &mut self,
        raw: String,
        db: &Database,
    ) -> Result<(), Box<dyn std::error::Error>> {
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
            self.notice(format!("Failed to save message: {e}"));
        }
        self.dag_insert(&msg);

        let cmd = NetworkCommand::PublishMessage {
            topic: IdentTopic::new(&self.current_topic),
            contents: serde_json::to_vec(&msg)?,
        };
        if let Some(tx) = &self.cmd_tx {
            tx.send(cmd).await?;
        }
        // The view follows the message just sent (the
        // new tip of this branch).
        let sent_topic = self.current_topic.clone();
        let sent_id = msg.id.clone();
        self.follow_message(&sent_topic, &sent_id);
        self.emit(ClientEvent::MessageStored {
            msg,
            view: ViewDisposition::Render,
        });
        Ok(())
    }
}

#[cfg(test)]
mod c2_tests {
    use super::*;
    use libp2p::identity::Keypair;
    use llung_core::config::CoreConfig;
    use llung_core::identity::being::{BeingKind, BeingStatus, PresenceMessage};
    use llung_core::identity::device::issue_cert;
    use llung_core::identity::machine::MachineIdentity;
    use llung_core::storage::db::Database;

    fn core_with_db(path: &str, self_being: &str) -> ClientCore {
        let kp = Keypair::generate_ed25519();
        let machine = MachineIdentity {
            peer_id: kp.public().to_peer_id(),
            keypair: kp,
            device_name: "test".into(),
            being_id: self_being.to_string(),
        };
        let mut core = ClientCore::new(
            CoreConfig {
                db_path: path.into(),
                chat_topic: "t".into(),
                relays: Vec::new(),
            },
            machine,
        );
        core.self_being_id = self_being.to_string();
        core
    }

    fn presence(machine: PeerId, being_id: &str, cert: Option<llung_core::identity::device::DeviceCert>) -> PresenceMessage {
        PresenceMessage {
            being_id: being_id.into(),
            machine_id: machine,
            human_name: "other-device".into(),
            kind: BeingKind::Human,
            status: BeingStatus::Available,
            avatar_cid: None,
            enc_public_key: None,
            listen_addrs: vec!["/ip4/1.2.3.4/tcp/4001".into()],
            device_cert: cert,
        }
    }

    /// Plan C2: claiming our being_id in presence is NOT enough to be
    /// treated as our own device — a valid being-signed cert is required.
    #[test]
    fn own_device_requires_a_valid_cert_not_a_claim() {
        let path = std::env::temp_dir().join(format!("llung-c2-presence-{}.db", std::process::id()));
        let path_str = path.to_str().unwrap().to_string();
        let (db, _m) = Database::new(&path_str).unwrap();

        let being_kp = Keypair::generate_ed25519();
        let being_id = being_kp.public().to_peer_id().to_base58();
        let remote = Keypair::generate_ed25519();
        let remote_id = remote.public().to_peer_id();
        let mut core = core_with_db(&path_str, &being_id);

        // Forged: claims our being, no cert → NOT dialed as own device.
        core.handle_presence(&db, remote_id, presence(remote_id, &being_id, None));
        assert!(core.dialed_self_addrs.is_empty(), "a bare being_id claim must not be trusted");

        // Valid cert for our being → dialed as own device.
        let cert = issue_cert(&being_kp, &being_id, &remote_id.to_base58(), 0, None).unwrap();
        core.handle_presence(&db, remote_id, presence(remote_id, &being_id, Some(cert)));
        assert!(
            core.dialed_self_addrs.contains("/ip4/1.2.3.4/tcp/4001"),
            "a verified own-device cert must be dialed"
        );
        // The cert was cached for C1's remote-device mapping.
        assert_eq!(
            db.verified_cert_being(&remote_id.to_base58(), 1000).unwrap().as_deref(),
            Some(being_id.as_str())
        );

        std::fs::remove_file(&path).ok();
    }

    /// Regression: the live view treats media (a plot) as
    /// conversational — renders it and adds it to the cached view set —
    /// but a view rebuild (HistoryMerged → render_topic_view) recomputes
    /// `context_chain`, which used to EXCLUDE media chatter roots. Once
    /// the cursor had moved to another agent's reply, the rebuild dropped
    /// the plot subtree from the cache and every follow-up under it was
    /// flagged "new message on another branch" — a flood, one flag per
    /// remaining message of the turn. The subtree must survive.
    #[test]
    fn media_subtree_survives_a_view_rebuild() {
        let path = std::env::temp_dir().join(format!("llung-media-branch-{}.db", std::process::id()));
        let path_str = path.to_str().unwrap().to_string();
        let (db, _m) = Database::new(&path_str).unwrap();
        let mut core = core_with_db(&path_str, "owner");
        core.current_topic = "t".into();

        let m = |id: &str, parent: Option<&str>, kind: MessageKind| ChatMessage {
            id: id.into(),
            topic: "t".into(),
            sender_id: "agent".into(),
            sender_name: "alpha".into(),
            parent_id: parent.map(Into::into),
            kind,
            content: id.into(),
            attachment: None,
            timestamp: 0,
        };
        let plot = || MessageKind::Media(llung_core::network::message::Attachment {
            cid: "plot".into(),
            filename: "plot.png".into(),
            mime_type: "image/png".into(),
            size_bytes: 0,
            kind: llung_core::network::message::AttachmentKind::Image,
            width: None,
            height: None,
        });
        let feed = |core: &mut ClientCore, msg: ChatMessage| -> ViewDisposition {
            core.handle_chat_message(msg, &db);
            let mut view = ViewDisposition::Render;
            for ev in core.take_events() {
                if let ClientEvent::MessageStored { view: v, .. } = ev {
                    view = v;
                }
            }
            view
        };

        assert_eq!(feed(&mut core, m("h1", None, MessageKind::Human)), ViewDisposition::Render);
        assert_eq!(feed(&mut core, m("user", Some("h1"), MessageKind::Human)), ViewDisposition::Render);
        assert_eq!(feed(&mut core, m("a1", Some("user"), MessageKind::Agent)), ViewDisposition::Render);
        // The plot hangs off the trigger; the agent's next reply hangs
        // off the plot (the turn continues after emitting the image).
        assert_eq!(feed(&mut core, m("plot", Some("user"), plot())), ViewDisposition::Render);
        assert_eq!(feed(&mut core, m("a2", Some("plot"), MessageKind::Agent)), ViewDisposition::Render);
        // Another agent's reply interleaves; the cursor follows it.
        assert_eq!(feed(&mut core, m("b1", Some("user"), MessageKind::Agent)), ViewDisposition::Render);

        // A history merge rebuilds the topic view: focus = cursor (b1),
        // the membership set is recomputed from `context_chain`.
        core.focus_branch("t", "b1".into());

        // The rest of the first agent's turn continues under the plot:
        // on the viewed branch, NOT "another branch".
        assert_eq!(
            feed(&mut core, m("a3", Some("a2"), MessageKind::Agent)),
            ViewDisposition::Render,
            "a follow-up under the plot must stay on the branch after a rebuild"
        );
        assert_eq!(
            feed(&mut core, m("a4", Some("a3"), MessageKind::Agent)),
            ViewDisposition::Render,
        );
        // A genuine fork still flags OtherBranch.
        assert_eq!(
            feed(&mut core, m("fork", Some("h1"), MessageKind::Human)),
            ViewDisposition::OtherBranch,
            "an explicit fork off the chain must still flag"
        );

        std::fs::remove_file(&path).ok();
    }

    /// Regression: heavy agent work publishes a STAR under the trigger
    /// (tool calls siblings of the trigger, responses under their call).
    /// Once the cursor follows one sibling, a response under another
    /// sibling must still render — not spam "new message on another
    /// branch".
    #[test]
    fn interleaved_tool_traffic_does_not_spam_other_branch() {
        let path = std::env::temp_dir().join(format!("llung-branch-{}.db", std::process::id()));
        let path_str = path.to_str().unwrap().to_string();
        let (db, _m) = Database::new(&path_str).unwrap();
        let mut core = core_with_db(&path_str, "owner");
        core.current_topic = "t".into();

        let m = |id: &str, parent: Option<&str>, kind: MessageKind| ChatMessage {
            id: id.into(),
            topic: "t".into(),
            sender_id: "agent".into(),
            sender_name: "scout".into(),
            parent_id: parent.map(Into::into),
            kind,
            content: id.into(),
            attachment: None,
            timestamp: 0,
        };
        let tool = |name: &str| MessageKind::ToolCall {
            tool_name: name.into(),
            arguments: "{}".into(),
        };
        let resp = |name: &str| MessageKind::ToolResponse {
            tool_name: name.into(),
            result_summary: "ok".into(),
            error: false,
        };

        // Feed one message, return the view disposition it was given.
        let feed = |core: &mut ClientCore, msg: ChatMessage| -> ViewDisposition {
            core.handle_chat_message(msg, &db);
            let mut view = ViewDisposition::Render;
            for ev in core.take_events() {
                if let ClientEvent::MessageStored { view: v, .. } = ev {
                    view = v;
                }
            }
            view
        };

        assert_eq!(feed(&mut core, m("h1", None, MessageKind::Human)), ViewDisposition::Render);
        assert_eq!(feed(&mut core, m("h2", Some("h1"), MessageKind::Human)), ViewDisposition::Render);
        assert_eq!(feed(&mut core, m("a1", Some("h2"), MessageKind::Agent)), ViewDisposition::Render);
        assert_eq!(feed(&mut core, m("t1", Some("h2"), tool("bash"))), ViewDisposition::Render);
        // Cursor now follows sibling a2…
        assert_eq!(feed(&mut core, m("a2", Some("h2"), MessageKind::Agent)), ViewDisposition::Render);
        // …so the response under sibling t1 used to be flagged "another
        // branch". It must render.
        assert_eq!(
            feed(&mut core, m("r1", Some("t1"), resp("bash"))),
            ViewDisposition::Render,
            "a tool response under a sibling call must stay on the branch"
        );
        // A second tool step under the trigger, then its response.
        assert_eq!(feed(&mut core, m("t2", Some("h2"), tool("repl"))), ViewDisposition::Render);
        assert_eq!(feed(&mut core, m("r2", Some("t2"), resp("repl"))), ViewDisposition::Render);

        std::fs::remove_file(&path).ok();
    }
}
