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

    pub fn handle_presence(&mut self, sender: PeerId, presence: PresenceMessage) {
        // Key by being_id if your PresenceMessage has it, otherwise by peer_id
        let key = if presence.being_id.is_empty() {
            sender.to_base58()
        } else {
            presence.being_id.clone()
        };
        self.known_peers.insert(
            key.clone(),
            PeerRecord {
                name: presence.human_name.clone(),
                avatar_cid: presence.avatar_cid,
                enc_public_key: presence.enc_public_key,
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
                let dag = self.dag.as_ref().expect("ensured above");
                conversational
                    && self.branch_cursors.get(&msg.topic).is_some_and(|f| {
                        dag.ancestors_of(f).iter().any(|m| m.id == *p)
                    })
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
        self.branch_cursors.insert(msg.topic.clone(), msg.id.clone());
        self.update_status_line(db);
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
        self.branch_cursors
            .insert(self.current_topic.clone(), msg.id.clone());
        self.emit(ClientEvent::MessageStored {
            msg,
            view: ViewDisposition::Render,
        });
        Ok(())
    }
}
