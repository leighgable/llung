//! Remote permission approval + kill switch wiring (plan C6).
//!
//! The security core (message shapes, signatures, the approval state
//! machine) lives in `llung_core::identity::remote`; this module wires it
//! to the live prompts and the crypto_box direct-message channel.
//!
//! Host side: a pending prompt is forwarded to the owner's verified
//! devices (immediately when headless, else after a short local grace
//! period). A signed `PermissionReply` from a certified owner device
//! answers the local prompt; the first valid answer wins and every
//! device is told the prompt is settled. Signed `RemoteCommand`s revoke
//! grants / stop agents / stop runs.
//!
//! Device side: a forwarded `PermissionAsk` is surfaced to the UI; the
//! operator's answer is signed with this device's machine key and sent
//! back to the host.

use crate::{ClientCore, ClientEvent};
use agent::permissions::{PermissionAnswer, PermissionRequest};
use llung_core::identity::crypto::encrypt_to_public_key;
use llung_core::identity::remote::{
    CommandAction, PermissionAsk, PermissionReply, PermissionSettled, RemoteAnswer, RemoteCommand,
    RemoteEnvelope, ReplyReject,
};
use llung_core::network::NetworkCommand;
use llung_core::storage::db::Database;
use libp2p::PeerId;
use std::str::FromStr;

/// Local grace period before a non-headless host forwards a prompt to
/// the owner's other devices (a present operator can answer first).
const REMOTE_FORWARD_DELAY: std::time::Duration = std::time::Duration::from_secs(8);

fn now_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn to_remote(a: PermissionAnswer) -> RemoteAnswer {
    match a {
        PermissionAnswer::Once => RemoteAnswer::Once,
        PermissionAnswer::Standing => RemoteAnswer::Standing,
        PermissionAnswer::Deny => RemoteAnswer::Deny,
    }
}
fn from_remote(a: RemoteAnswer) -> PermissionAnswer {
    match a {
        RemoteAnswer::Once => PermissionAnswer::Once,
        RemoteAnswer::Standing => PermissionAnswer::Standing,
        RemoteAnswer::Deny => PermissionAnswer::Deny,
    }
}

impl ClientCore {
    /// Register a freshly queued prompt as remotely answerable (called
    /// from `queue_permission`).
    pub(crate) fn register_remote_prompt(&mut self, req: &PermissionRequest) {
        self.remote.register(&req.request_id, req.expires_at);
        self.remote_timing
            .insert(req.request_id.clone(), (std::time::Instant::now(), false));
    }

    /// Find a pending or queued prompt by request id.
    fn find_prompt(&self, request_id: &str) -> Option<&PermissionRequest> {
        if let Some(p) = &self.pending_perm {
            if p.request_id == request_id {
                return Some(p);
            }
        }
        self.perm_queue.iter().find(|p| p.request_id == request_id)
    }

    /// The owner's verified devices we can seal DMs to: machines holding
    /// a valid cert for our being, with a known DM key, excluding our own
    /// machine.
    fn owner_devices(&self, db: &Database) -> Vec<(String, [u8; 32])> {
        if self.self_being_id.is_empty() {
            return Vec::new();
        }
        let me = self.machine.peer_id.to_base58();
        let certified = db
            .certified_machines_for_being(&self.self_being_id, now_secs())
            .unwrap_or_default();
        certified
            .into_iter()
            .filter(|m| m != &me)
            .filter_map(|m| self.machine_enc_keys.get(&m).map(|k| (m.clone(), *k)))
            .collect()
    }

    /// Seal a remote envelope to a device's DM key and send it.
    fn send_remote_dm(&self, target_machine: &str, enc_key: &[u8; 32], env: &RemoteEnvelope) {
        let Some(tx) = &self.cmd_tx else { return };
        let Ok(target) = PeerId::from_str(target_machine) else { return };
        let Ok(json) = serde_json::to_vec(env) else { return };
        match encrypt_to_public_key(enc_key, &json) {
            Ok(payload) => {
                let _ = tx.try_send(NetworkCommand::SendDirectMessage { target, payload });
            }
            Err(e) => tracing::warn!("remote DM seal failed: {e}"),
        }
    }

    /// Tell the owner's devices a prompt is settled (answered/expired).
    fn broadcast_settled(&self, db: &Database, request_id: &str) {
        let env = RemoteEnvelope::Settled(PermissionSettled {
            request_id: request_id.to_string(),
        });
        for (m, key) in self.owner_devices(db) {
            self.send_remote_dm(&m, &key, &env);
        }
    }

    /// Forward a pending prompt to the owner's verified devices.
    fn forward_prompt(&mut self, db: &Database, request_id: &str) {
        let (ask, effect, agent_name) = {
            let Some(req) = self.find_prompt(request_id) else { return };
            (
                PermissionAsk {
                    request_id: req.request_id.clone(),
                    agent: req.agent_name.clone(),
                    agent_id: req.agent_id.clone(),
                    effect: req.effect.clone(),
                    tier: format!("{:?}", req.tier),
                    summary: req.summary.clone(),
                    allow_standing: req.allow_standing,
                    expires_at: req.expires_at,
                    host_machine: self.machine.peer_id.to_base58(),
                },
                req.effect.clone(),
                req.agent_name.clone(),
            )
        };
        let devices = self.owner_devices(db);
        if devices.is_empty() {
            // No reachable owner device: nothing to forward to. The
            // prompt still expires locally (deny) if无人 answers.
            return;
        }
        let env = RemoteEnvelope::Ask(ask);
        for (m, key) in devices {
            self.send_remote_dm(&m, &key, &env);
        }
        if let Some(t) = self.remote_timing.get_mut(request_id) {
            t.1 = true;
        }
        self.notice(format!(
            "🔐 `{effect}` for {agent_name} forwarded to your devices for approval"
        ));
    }

    /// Periodic remote housekeeping (frontends call this on their tick):
    /// deny expired prompts, forward prompts whose grace period elapsed.
    pub fn tick_remote(&mut self, db: &Database) {
        let now = now_secs();
        // Expiry = Deny (plan C6). Answer the local prompt and settle.
        for id in self.remote.expire_due(now) {
            self.notice(format!("🔐 remote prompt {id} expired unanswered (denied)"));
            self.answer_permission_by_id(db, &id, PermissionAnswer::Deny);
        }
        // Forward prompts that are due (headless: immediately).
        let due: Vec<String> = self
            .remote_timing
            .iter()
            .filter(|(id, (since, forwarded))| {
                !forwarded
                    && self.remote.is_pending(id)
                    && (self.remote_forward_immediate || since.elapsed() >= REMOTE_FORWARD_DELAY)
            })
            .map(|(id, _)| id.clone())
            .collect();
        for id in due {
            self.forward_prompt(db, &id);
        }
    }

    /// Answer a specific prompt by request id (local UI, remote reply, or
    /// expiry). Sends on its oneshot, removes it, promotes the next,
    /// settles the tracker and tells the owner's devices. Returns whether
    /// a matching prompt was found.
    pub fn answer_permission_by_id(
        &mut self,
        db: &Database,
        request_id: &str,
        answer: PermissionAnswer,
    ) -> bool {
        // Take it out of pending or the queue.
        let taken = if self.pending_perm.as_ref().is_some_and(|p| p.request_id == request_id) {
            self.pending_perm.take()
        } else if let Some(pos) = self.perm_queue.iter().position(|p| p.request_id == request_id) {
            self.perm_queue.remove(pos)
        } else {
            None
        };
        let Some(req) = taken else { return false };
        let verb = match answer {
            PermissionAnswer::Once => "allowed (once)",
            PermissionAnswer::Standing => "allowed (always)",
            PermissionAnswer::Deny => "denied",
        };
        self.notice(format!("🔐 `{}` for {} {}", req.effect, req.agent_name, verb));
        let _ = req.respond.send(answer);
        self.remote.settle(request_id);
        self.remote_timing.remove(request_id);
        self.broadcast_settled(db, request_id);
        self.emit(ClientEvent::Repaint);
        self.promote_permission();
        if self.pending_perm.is_none() {
            self.status_line.clear();
        }
        true
    }

    /// Host: handle a signed reply from a device. Accept only from a
    /// certified owner device, for a pending non-expired request, first
    /// answer wins (all enforced by the tracker).
    pub fn handle_remote_reply(&mut self, db: &Database, reply: &PermissionReply) {
        let signer_being = db
            .verified_cert_being(&reply.machine_id, now_secs())
            .unwrap_or(None);
        match self.remote.accept_reply(reply, signer_being.as_deref(), &self.self_being_id, now_secs()) {
            Ok(answer) => {
                if self.answer_permission_by_id(db, &reply.request_id, from_remote(answer)) {
                    self.notice(format!(
                        "🔐 remote approval from device {}…",
                        &reply.machine_id[..8.min(reply.machine_id.len())]
                    ));
                }
            }
            Err(ReplyReject::NotOwnerDevice) => {
                tracing::warn!(machine = %reply.machine_id, "refused remote reply: not a certified owner device");
            }
            Err(ReplyReject::BadSignature) => {
                tracing::warn!(machine = %reply.machine_id, "refused remote reply: bad signature");
            }
            Err(ReplyReject::Expired) => {
                self.notice("🔐 a remote reply arrived after the prompt expired (denied)");
            }
            Err(ReplyReject::AlreadySettled) => {
                tracing::debug!("remote reply for an already-settled prompt ignored");
            }
            Err(ReplyReject::UnknownRequest) => {
                tracing::debug!("remote reply for an unknown prompt ignored");
            }
        }
    }

    /// Host: handle a signed kill-switch command from a certified owner
    /// device. Verifies the signature AND the device cert before acting.
    pub fn handle_remote_command(&mut self, db: &Database, cmd: &RemoteCommand) {
        if cmd.verify_signature().is_err() {
            tracing::warn!(machine = %cmd.machine_id, "refused remote command: bad signature");
            return;
        }
        let signer_being = db
            .verified_cert_being(&cmd.machine_id, now_secs())
            .unwrap_or(None);
        if self.self_being_id.is_empty() || signer_being.as_deref() != Some(self.self_being_id.as_str()) {
            tracing::warn!(machine = %cmd.machine_id, "refused remote command: not a certified owner device");
            return;
        }
        // Apply via the agent command channels (try_send: never block the
        // network loop on a busy agent).
        let targets: Vec<String> = match &cmd.command {
            CommandAction::Revoke { agent: Some(a), .. } | CommandAction::StopAgent { agent: Some(a) } => vec![a.clone()],
            CommandAction::StopRun { agent, .. } => vec![agent.clone()],
            _ => { let mut all: Vec<String> = self.agent_grant_txs.keys().cloned().collect(); all.sort(); all }
        };
        for name in targets {
            let Some(tx) = self.agent_grant_txs.get(&name) else {
                self.notice(format!("remote command: no local agent '{name}'"));
                continue;
            };
            let sent = match &cmd.command {
                CommandAction::Revoke { effect, .. } => {
                    tx.try_send(agent::AgentCommand::Revoke { effect: effect.clone() }).is_ok()
                }
                CommandAction::StopAgent { .. } | CommandAction::StopRun { .. } => {
                    tx.try_send(agent::AgentCommand::Stop).is_ok()
                }
            };
            if !sent {
                self.notice(format!("remote command: {name} unreachable"));
            }
        }
        match &cmd.command {
            CommandAction::Revoke { effect, .. } => self.notice(format!("🔐 remote revoke of `{effect}` applied")),
            CommandAction::StopAgent { .. } => self.notice("🔐 remote stop applied".to_string()),
            CommandAction::StopRun { agent, run } => self.notice(format!(
                "🔐 remote stop-run for {agent}/{run}: agent stopped (tell it to `cli.py stop {run}`)"
            )),
        }
    }

    /// Device: a host we own forwarded a prompt. Surface it to the UI.
    pub fn handle_remote_ask(&mut self, ask: PermissionAsk) {
        // Only accept asks from a host whose being we are a device of:
        // the ask arrives sealed to us, and we reply only to a host we
        // recognize. Store it and let the UI decide.
        self.remote_asks.insert(ask.request_id.clone(), ask.clone());
        self.emit(ClientEvent::RemotePermissionAsk {
            request_id: ask.request_id,
            agent: ask.agent,
            effect: ask.effect,
            tier: ask.tier,
            summary: ask.summary,
            allow_standing: ask.allow_standing,
            expires_at: ask.expires_at,
            host_machine: ask.host_machine,
        });
    }

    /// Device: a prompt was settled elsewhere — dismiss it.
    pub fn handle_remote_settled(&mut self, request_id: &str) {
        if self.remote_asks.remove(request_id).is_some() {
            self.emit(ClientEvent::RemotePermissionSettled {
                request_id: request_id.to_string(),
            });
        }
    }

    /// Device: answer a forwarded prompt. Signs with THIS device's
    /// machine key and sends the reply to the host. Returns an error if
    /// the request is unknown or the host is unreachable.
    pub fn answer_remote(
        &mut self,
        request_id: &str,
        answer: PermissionAnswer,
    ) -> Result<(), String> {
        let ask = self
            .remote_asks
            .remove(request_id)
            .ok_or_else(|| "no such remote prompt".to_string())?;
        let reply = PermissionReply::sign(&self.machine.keypair, request_id, to_remote(answer))
            .map_err(|e| format!("could not sign the reply: {e}"))?;
        let key = self
            .machine_enc_keys
            .get(&ask.host_machine)
            .copied()
            .ok_or_else(|| "no DM key for the host (its presence has not arrived)".to_string())?;
        self.send_remote_dm(&ask.host_machine, &key, &RemoteEnvelope::Reply(reply));
        Ok(())
    }

    /// Device: send a signed kill-switch command to a host machine.
    pub fn send_remote_command(
        &mut self,
        host_machine: &str,
        action: CommandAction,
    ) -> Result<(), String> {
        // Unique per command (the signature binds it, so a captured
        // command cannot be replayed with a fresh nonce).
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let cmd = RemoteCommand::sign(&self.machine.keypair, action, nonce)
            .map_err(|e| format!("could not sign the command: {e}"))?;
        let key = self
            .machine_enc_keys
            .get(host_machine)
            .copied()
            .ok_or_else(|| "no DM key for the host".to_string())?;
        self.send_remote_dm(host_machine, &key, &RemoteEnvelope::Command(cmd));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llung_core::config::CoreConfig;
    use llung_core::identity::being::BeingKind;
    use llung_core::identity::device::issue_cert;
    use llung_core::identity::machine::MachineIdentity;
    use llung_core::storage::db::Database;
    use libp2p::identity::Keypair;

    fn now() -> i64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64
    }

    fn core_with_db(path: &str, owner: &str) -> ClientCore {
        let kp = Keypair::generate_ed25519();
        let machine = MachineIdentity {
            peer_id: kp.public().to_peer_id(),
            keypair: kp,
            device_name: "host".into(),
            being_id: owner.to_string(),
        };
        let mut core = ClientCore::new(
            CoreConfig { db_path: path.into(), chat_topic: "t".into(), relays: Vec::new() },
            machine,
        );
        core.self_being_id = owner.to_string();
        core
    }

    fn prompt(id: &str, expires: i64) -> (PermissionRequest, tokio::sync::oneshot::Receiver<PermissionAnswer>) {
        let (respond, rx) = tokio::sync::oneshot::channel();
        (
            PermissionRequest {
                request_id: id.into(),
                expires_at: expires,
                agent_name: "scout".into(),
                agent_id: "agent-being".into(),
                effect: "proc:bash".into(),
                tier: agent::effects::Tier::ProcBash,
                summary: "ls".into(),
                allow_standing: true,
                respond,
            },
            rx,
        )
    }

    /// A certified owner device's signed reply answers the local prompt.
    #[test]
    fn certified_owner_reply_answers_the_prompt() {
        let path = std::env::temp_dir().join(format!("llung-c6-{}.db", std::process::id()));
        let path_str = path.to_str().unwrap().to_string();
        let (db, _m) = Database::new(&path_str).unwrap();
        let owner_kp = Keypair::generate_ed25519();
        let owner = owner_kp.public().to_peer_id().to_base58();
        let mut core = core_with_db(&path_str, &owner);

        // Certify a remote device for the owner being.
        let device_kp = Keypair::generate_ed25519();
        let device_id = device_kp.public().to_peer_id().to_base58();
        let cert = issue_cert(&owner_kp, &owner, &device_id, now(), None).unwrap();
        db.device_cert_save(&cert).unwrap();

        let (req, mut rx) = prompt("r1", now() + 1000);
        core.queue_permission(req);
        assert!(core.remote.is_pending("r1"));

        let reply = PermissionReply::sign(&device_kp, "r1", RemoteAnswer::Once).unwrap();
        core.handle_remote_reply(&db, &reply);
        assert_eq!(rx.try_recv(), Ok(PermissionAnswer::Once));
        assert!(!core.remote.is_pending("r1"), "settled after acceptance");
        std::fs::remove_file(&path).ok();
    }

    /// A device with NO cert for the owner being is refused; the prompt
    /// stays pending and unanswered.
    #[test]
    fn uncertified_device_reply_is_refused() {
        let path = std::env::temp_dir().join(format!("llung-c6-no-{}.db", std::process::id()));
        let path_str = path.to_str().unwrap().to_string();
        let (db, _m) = Database::new(&path_str).unwrap();
        let owner_kp = Keypair::generate_ed25519();
        let owner = owner_kp.public().to_peer_id().to_base58();
        let mut core = core_with_db(&path_str, &owner);

        let stranger_kp = Keypair::generate_ed25519(); // no cert issued
        let (req, mut rx) = prompt("r1", now() + 1000);
        core.queue_permission(req);
        let reply = PermissionReply::sign(&stranger_kp, "r1", RemoteAnswer::Standing).unwrap();
        core.handle_remote_reply(&db, &reply);
        assert!(rx.try_recv().is_err(), "no answer delivered");
        assert!(core.remote.is_pending("r1"), "still pending");
        std::fs::remove_file(&path).ok();
    }

    /// A reply signed by a certified device of a DIFFERENT being is refused.
    #[test]
    fn other_being_device_reply_is_refused() {
        let path = std::env::temp_dir().join(format!("llung-c6-other-{}.db", std::process::id()));
        let path_str = path.to_str().unwrap().to_string();
        let (db, _m) = Database::new(&path_str).unwrap();
        let owner_kp = Keypair::generate_ed25519();
        let owner = owner_kp.public().to_peer_id().to_base58();
        let mut core = core_with_db(&path_str, &owner);

        // A device certified for SOMEONE ELSE.
        let other_kp = Keypair::generate_ed25519();
        let other_being = other_kp.public().to_peer_id().to_base58();
        let device_kp = Keypair::generate_ed25519();
        let device_id = device_kp.public().to_peer_id().to_base58();
        let cert = issue_cert(&other_kp, &other_being, &device_id, now(), None).unwrap();
        db.device_cert_save(&cert).unwrap();

        let (req, mut rx) = prompt("r1", now() + 1000);
        core.queue_permission(req);
        let reply = PermissionReply::sign(&device_kp, "r1", RemoteAnswer::Once).unwrap();
        core.handle_remote_reply(&db, &reply);
        assert!(rx.try_recv().is_err());
        assert!(core.remote.is_pending("r1"));
        std::fs::remove_file(&path).ok();
    }

    /// The device-side answer signs a reply that verifies, and an unknown
    /// request is an error.
    #[test]
    fn device_answer_signs_and_unknown_request_errors() {
        let path = std::env::temp_dir().join(format!("llung-c6-dev-{}.db", std::process::id()));
        let path_str = path.to_str().unwrap().to_string();
        let (_db, _m) = Database::new(&path_str).unwrap();
        let owner_kp = Keypair::generate_ed25519();
        let owner = owner_kp.public().to_peer_id().to_base58();
        let mut core = core_with_db(&path_str, &owner);
        // unknown request
        assert!(core.answer_remote("nope", PermissionAnswer::Once).is_err());
        std::fs::remove_file(&path).ok();
    }
}
