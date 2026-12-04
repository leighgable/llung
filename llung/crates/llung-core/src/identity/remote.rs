//! Remote permission approval + kill switch (plan C6).
//!
//! A headless host (or an operator who stepped away) forwards an
//! unanswered permission prompt to the owner's VERIFIED devices over the
//! crypto_box-sealed direct-message protocol. A device answers with a
//! [`PermissionReply`] signed by its MACHINE key; the host accepts it
//! only when:
//!
//!   1. the signature verifies against the signer's machine key,
//!   2. that machine holds a valid, non-revoked device cert for the
//!      OWNER's being (C2) — resolved by the caller and passed in,
//!   3. the `request_id` is still pending and not expired,
//!   4. no answer has been accepted yet (first valid answer wins).
//!
//! The same signed channel carries a remote kill switch
//! ([`RemoteCommand`]: revoke a grant, stop an agent, stop a run).
//!
//! This module is the platform-neutral security core: the message
//! shapes, the signatures, and the approval state machine. The client
//! wires it to the live prompts and DMs; nothing here touches the
//! network or the database, so it is fully unit-testable.

use serde::{Deserialize, Serialize};

use crate::identity::device::{being_public_key, CertError};

/// Wire form of a permission answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RemoteAnswer {
    Once,
    Standing,
    Deny,
}

/// Host → device: an unanswered prompt, forwarded for approval.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionAsk {
    pub request_id: String,
    pub agent: String,
    pub agent_id: String,
    pub effect: String,
    pub tier: String,
    pub summary: String,
    pub allow_standing: bool,
    /// Unix seconds; an answer after this is refused (expiry = Deny).
    pub expires_at: i64,
    /// The host machine to reply to (the DM sender).
    pub host_machine: String,
}

/// Device → host: a signed answer. The signature is by the replying
/// MACHINE key over [`PermissionReply::signing_payload`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionReply {
    pub request_id: String,
    pub answer: RemoteAnswer,
    pub machine_id: String,
    pub sig: Vec<u8>,
}

impl PermissionReply {
    /// Deterministic bytes that are signed / verified (domain-separated
    /// so a reply signature can never be replayed as a command).
    pub fn signing_payload(&self) -> Vec<u8> {
        let mut v = b"llung-permission-reply-v1\n".to_vec();
        v.extend_from_slice(self.request_id.as_bytes());
        v.push(0);
        v.extend_from_slice(answer_tag(self.answer).as_bytes());
        v.push(0);
        v.extend_from_slice(self.machine_id.as_bytes());
        v
    }

    /// Sign an answer with the device's machine keypair.
    pub fn sign(
        machine_keypair: &libp2p::identity::Keypair,
        request_id: &str,
        answer: RemoteAnswer,
    ) -> Result<Self, CertError> {
        let machine_id = machine_keypair.public().to_peer_id().to_base58();
        let mut reply = Self {
            request_id: request_id.to_string(),
            answer,
            machine_id,
            sig: Vec::new(),
        };
        reply.sig = machine_keypair
            .sign(&reply.signing_payload())
            .map_err(|_| CertError::BadSignature)?;
        Ok(reply)
    }

    /// Verify the signature against the signer's machine key (the ed25519
    /// key embedded in `machine_id`). Does NOT check the device cert or
    /// the request state — the tracker does that with caller-supplied
    /// cert resolution.
    pub fn verify_signature(&self) -> Result<(), CertError> {
        let pk = being_public_key(&self.machine_id)?;
        if pk.verify(&self.signing_payload(), &self.sig) {
            Ok(())
        } else {
            Err(CertError::BadSignature)
        }
    }
}

fn answer_tag(a: RemoteAnswer) -> &'static str {
    match a {
        RemoteAnswer::Once => "once",
        RemoteAnswer::Standing => "standing",
        RemoteAnswer::Deny => "deny",
    }
}

/// A remote kill-switch action (plan C6).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "action", content = "args")]
pub enum CommandAction {
    /// Revoke a standing grant (`/grant revoke <effect> [agent]`).
    Revoke { agent: Option<String>, effect: String },
    /// Abort an agent's running turn (`/stop <agent>`).
    StopAgent { agent: Option<String> },
    /// Stop a detached experiment run (the agent's `cli.py stop`).
    StopRun { agent: String, run: String },
}

/// Device → host: a signed kill-switch command. `nonce` makes each
/// command unique so a captured command cannot be replayed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteCommand {
    pub command: CommandAction,
    pub machine_id: String,
    pub nonce: u64,
    pub sig: Vec<u8>,
}

impl RemoteCommand {
    pub fn signing_payload(&self) -> Vec<u8> {
        let mut v = b"llung-remote-command-v1\n".to_vec();
        v.extend_from_slice(&self.nonce.to_le_bytes());
        v.push(0);
        v.extend_from_slice(self.machine_id.as_bytes());
        v.push(0);
        // serde_json of the action is field-order deterministic.
        v.extend_from_slice(&serde_json::to_vec(&self.command).expect("command serializes"));
        v
    }

    pub fn sign(
        machine_keypair: &libp2p::identity::Keypair,
        command: CommandAction,
        nonce: u64,
    ) -> Result<Self, CertError> {
        let machine_id = machine_keypair.public().to_peer_id().to_base58();
        let mut cmd = Self { command, machine_id, nonce, sig: Vec::new() };
        cmd.sig = machine_keypair
            .sign(&cmd.signing_payload())
            .map_err(|_| CertError::BadSignature)?;
        Ok(cmd)
    }

    pub fn verify_signature(&self) -> Result<(), CertError> {
        let pk = being_public_key(&self.machine_id)?;
        if pk.verify(&self.signing_payload(), &self.sig) {
            Ok(())
        } else {
            Err(CertError::BadSignature)
        }
    }
}

/// Host → devices: a prompt is settled (answered locally or remotely, or
/// expired). Devices dismiss any sheet they still show for it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionSettled {
    pub request_id: String,
}

/// The tagged envelope carried in a crypto_box DM plaintext for C6.
/// Distinguished from `InvitePayload` by the client's DM dispatcher.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "body")]
pub enum RemoteEnvelope {
    Ask(PermissionAsk),
    Reply(PermissionReply),
    Command(RemoteCommand),
    Settled(PermissionSettled),
}

/// Why a remote reply was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplyReject {
    BadSignature,
    /// The signer machine has no valid cert for the owner's being.
    NotOwnerDevice,
    UnknownRequest,
    Expired,
    AlreadySettled,
}

#[derive(Debug, Clone)]
struct PendingPrompt {
    expires_at: i64,
    settled: bool,
}

/// The host's approval state machine (plan C6): tracks pending prompts,
/// enforces first-valid-answer-wins, expiry, and owner-device gating.
/// Pure — the caller resolves the signer's cert to a being and supplies
/// the owner being and the current time.
#[derive(Debug, Default)]
pub struct RemoteApprovalTracker {
    pending: std::collections::HashMap<String, PendingPrompt>,
}

impl RemoteApprovalTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a prompt as remotely answerable until `expires_at`.
    pub fn register(&mut self, request_id: &str, expires_at: i64) {
        self.pending.insert(
            request_id.to_string(),
            PendingPrompt { expires_at, settled: false },
        );
    }

    pub fn is_pending(&self, request_id: &str) -> bool {
        self.pending.get(request_id).is_some_and(|p| !p.settled)
    }

    /// Accept a signed reply. `signer_being` is the being the signer's
    /// machine is certified for (None = no valid cert), resolved by the
    /// caller from the device-cert cache. Returns the answer on success
    /// and marks the request settled (first valid answer wins).
    pub fn accept_reply(
        &mut self,
        reply: &PermissionReply,
        signer_being: Option<&str>,
        owner_being: &str,
        now: i64,
    ) -> Result<RemoteAnswer, ReplyReject> {
        reply.verify_signature().map_err(|_| ReplyReject::BadSignature)?;
        // The signer must be a verified device of the OWNER's being.
        match signer_being {
            Some(b) if b == owner_being => {}
            _ => return Err(ReplyReject::NotOwnerDevice),
        }
        let prompt = self
            .pending
            .get_mut(&reply.request_id)
            .ok_or(ReplyReject::UnknownRequest)?;
        if prompt.settled {
            return Err(ReplyReject::AlreadySettled);
        }
        if now >= prompt.expires_at {
            return Err(ReplyReject::Expired);
        }
        prompt.settled = true;
        Ok(reply.answer)
    }

    /// Mark a prompt settled because it was answered LOCALLY (or denied
    /// on expiry): a later remote reply must then be refused.
    pub fn settle(&mut self, request_id: &str) {
        if let Some(p) = self.pending.get_mut(request_id) {
            p.settled = true;
        }
    }

    /// Forget a prompt entirely (its turn ended).
    pub fn remove(&mut self, request_id: &str) {
        self.pending.remove(request_id);
    }

    /// Request ids whose deadline has passed and that are not yet
    /// settled — the caller denies them and broadcasts settlement.
    pub fn expire_due(&mut self, now: i64) -> Vec<String> {
        let mut due = Vec::new();
        for (id, p) in self.pending.iter_mut() {
            if !p.settled && now >= p.expires_at {
                p.settled = true;
                due.push(id.clone());
            }
        }
        due
    }

    /// Ids still awaiting an answer (for forwarding / re-forwarding).
    pub fn pending_ids(&self) -> Vec<String> {
        self.pending
            .iter()
            .filter(|(_, p)| !p.settled)
            .map(|(id, _)| id.clone())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use libp2p::identity::Keypair;

    fn machine() -> Keypair {
        Keypair::generate_ed25519()
    }
    fn mid(kp: &Keypair) -> String {
        kp.public().to_peer_id().to_base58()
    }

    #[test]
    fn reply_signs_and_verifies() {
        let kp = machine();
        let reply = PermissionReply::sign(&kp, "req-1", RemoteAnswer::Once).unwrap();
        assert_eq!(reply.verify_signature(), Ok(()));
        assert_eq!(reply.machine_id, mid(&kp));
    }

    #[test]
    fn tampered_reply_fails() {
        let kp = machine();
        let mut reply = PermissionReply::sign(&kp, "req-1", RemoteAnswer::Once).unwrap();
        reply.answer = RemoteAnswer::Standing; // escalate without re-signing
        assert_eq!(reply.verify_signature(), Err(CertError::BadSignature));
        let mut reply2 = PermissionReply::sign(&kp, "req-1", RemoteAnswer::Deny).unwrap();
        reply2.request_id = "req-2".into();
        assert_eq!(reply2.verify_signature(), Err(CertError::BadSignature));
    }

    #[test]
    fn wrong_machine_key_fails() {
        let kp = machine();
        let other = machine();
        let mut reply = PermissionReply::sign(&kp, "req-1", RemoteAnswer::Once).unwrap();
        // Claim a different machine id without its signature.
        reply.machine_id = mid(&other);
        assert_eq!(reply.verify_signature(), Err(CertError::BadSignature));
    }

    #[test]
    fn reply_and_command_signatures_are_domain_separated() {
        let kp = machine();
        let reply = PermissionReply::sign(&kp, "x", RemoteAnswer::Once).unwrap();
        // A command reusing the reply's signature must not verify.
        let cmd = RemoteCommand {
            command: CommandAction::StopAgent { agent: None },
            machine_id: mid(&kp),
            nonce: 0,
            sig: reply.sig.clone(),
        };
        assert_eq!(cmd.verify_signature(), Err(CertError::BadSignature));
    }

    #[test]
    fn command_signs_and_verifies_and_binds_nonce() {
        let kp = machine();
        let cmd = RemoteCommand::sign(
            &kp,
            CommandAction::Revoke { agent: Some("scout".into()), effect: "gpu:torch".into() },
            42,
        )
        .unwrap();
        assert_eq!(cmd.verify_signature(), Ok(()));
        let mut replayed = cmd.clone();
        replayed.nonce = 43; // replay with a different nonce
        assert_eq!(replayed.verify_signature(), Err(CertError::BadSignature));
    }

    fn tracker_with(req: &str, expires: i64) -> RemoteApprovalTracker {
        let mut t = RemoteApprovalTracker::new();
        t.register(req, expires);
        t
    }

    #[test]
    fn owner_device_reply_accepted_first_wins() {
        let kp = machine();
        let owner = "owner-being";
        let mut t = tracker_with("req-1", 1000);
        let reply = PermissionReply::sign(&kp, "req-1", RemoteAnswer::Standing).unwrap();
        // signer certified for the owner being
        assert_eq!(
            t.accept_reply(&reply, Some(owner), owner, 500),
            Ok(RemoteAnswer::Standing)
        );
        // a second reply (even a different answer) is refused
        let again = PermissionReply::sign(&kp, "req-1", RemoteAnswer::Deny).unwrap();
        assert_eq!(
            t.accept_reply(&again, Some(owner), owner, 500),
            Err(ReplyReject::AlreadySettled)
        );
        assert!(!t.is_pending("req-1"));
    }

    #[test]
    fn non_owner_device_refused() {
        let kp = machine();
        let mut t = tracker_with("req-1", 1000);
        let reply = PermissionReply::sign(&kp, "req-1", RemoteAnswer::Once).unwrap();
        // signer certified for a DIFFERENT being
        assert_eq!(
            t.accept_reply(&reply, Some("someone-else"), "owner", 500),
            Err(ReplyReject::NotOwnerDevice)
        );
        // no cert at all
        assert_eq!(
            t.accept_reply(&reply, None, "owner", 500),
            Err(ReplyReject::NotOwnerDevice)
        );
        // still pending (the refused reply did not settle it)
        assert!(t.is_pending("req-1"));
    }

    #[test]
    fn unknown_and_expired_refused() {
        let kp = machine();
        let mut t = tracker_with("req-1", 1000);
        let unknown = PermissionReply::sign(&kp, "req-999", RemoteAnswer::Once).unwrap();
        assert_eq!(
            t.accept_reply(&unknown, Some("owner"), "owner", 500),
            Err(ReplyReject::UnknownRequest)
        );
        let late = PermissionReply::sign(&kp, "req-1", RemoteAnswer::Once).unwrap();
        assert_eq!(
            t.accept_reply(&late, Some("owner"), "owner", 1000),
            Err(ReplyReject::Expired)
        );
    }

    #[test]
    fn bad_signature_refused_before_state() {
        let kp = machine();
        let mut t = tracker_with("req-1", 1000);
        let mut reply = PermissionReply::sign(&kp, "req-1", RemoteAnswer::Once).unwrap();
        reply.sig[0] ^= 0xff;
        assert_eq!(
            t.accept_reply(&reply, Some("owner"), "owner", 500),
            Err(ReplyReject::BadSignature)
        );
        assert!(t.is_pending("req-1"));
    }

    #[test]
    fn local_settle_blocks_later_remote() {
        let kp = machine();
        let mut t = tracker_with("req-1", 1000);
        t.settle("req-1"); // answered at the laptop
        let reply = PermissionReply::sign(&kp, "req-1", RemoteAnswer::Once).unwrap();
        assert_eq!(
            t.accept_reply(&reply, Some("owner"), "owner", 500),
            Err(ReplyReject::AlreadySettled)
        );
    }

    #[test]
    fn expire_due_marks_and_reports() {
        let mut t = RemoteApprovalTracker::new();
        t.register("a", 100);
        t.register("b", 1000);
        t.register("c", 100);
        t.settle("c"); // already answered
        let due = t.expire_due(500);
        assert_eq!(due, vec!["a".to_string()]);
        assert!(!t.is_pending("a"));
        assert!(t.is_pending("b"));
        // idempotent: a second sweep reports nothing new
        assert!(t.expire_due(500).is_empty());
        assert_eq!(t.pending_ids(), vec!["b".to_string()]);
    }

    #[test]
    fn envelope_round_trips() {
        let kp = machine();
        let reply = PermissionReply::sign(&kp, "r", RemoteAnswer::Deny).unwrap();
        let env = RemoteEnvelope::Reply(reply.clone());
        let json = serde_json::to_string(&env).unwrap();
        let back: RemoteEnvelope = serde_json::from_str(&json).unwrap();
        assert_eq!(back, env);
        // An ask is distinguishable from a reply by its tag.
        let ask = RemoteEnvelope::Ask(PermissionAsk {
            request_id: "r".into(),
            agent: "scout".into(),
            agent_id: "b".into(),
            effect: "proc:bash".into(),
            tier: "ProcBash".into(),
            summary: "ls".into(),
            allow_standing: true,
            expires_at: 1000,
            host_machine: mid(&kp),
        });
        assert!(serde_json::to_string(&ask).unwrap().contains("\"ask\""));
    }
}
