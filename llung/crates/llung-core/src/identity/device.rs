//! Device certificates (plan C2): verified multi-device accounts.
//!
//! A *being* (an account) has its own ed25519 keypair; `being_id` is the
//! PeerId derived from that public key. Each physical device has a
//! separate *machine* keypair (the libp2p network identity). A
//! [`DeviceCert`] binds one machine to one being, signed by the BEING
//! key — so any peer can verify "this machine really belongs to that
//! account" without trusting a self-reported presence field.
//!
//! Key custody (pinned): the being SECRET key never leaves the device
//! that created it. A paired device holds only its own machine key plus
//! its cert. Only a device holding the being key can issue certs, so a
//! lost phone cannot mint itself fresh ones, and a being-signed
//! [`DeviceRevoke`] is authoritative.
//!
//! Verification needs only `being_id`: for an ed25519 key the public key
//! is embedded inline in the PeerId, so we reconstruct it and check the
//! signature — no database lookup of the being key required.

use libp2p::identity::PublicKey;
use libp2p::multihash::Multihash;
use libp2p::PeerId;
use serde::{Deserialize, Serialize};
use std::str::FromStr;

/// Why a certificate (or revocation) was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CertError {
    BadBeingId,
    BadMachineId,
    /// The being_id does not embed an ed25519 public key we can verify
    /// against (e.g. a hashed/RSA PeerId).
    NotVerifiable,
    BadSignature,
    Expired,
    /// `issued_at` is in the future beyond the allowed clock skew.
    NotYetValid,
}

impl std::fmt::Display for CertError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadBeingId => write!(f, "being_id is not a valid PeerId"),
            Self::BadMachineId => write!(f, "machine_peer_id is not a valid PeerId"),
            Self::NotVerifiable => write!(f, "being_id does not embed a verifiable ed25519 key"),
            Self::BadSignature => write!(f, "signature does not verify against the being key"),
            Self::Expired => write!(f, "certificate has expired"),
            Self::NotYetValid => write!(f, "certificate issued_at is in the future"),
        }
    }
}
impl std::error::Error for CertError {}

/// Clock skew tolerated for `issued_at` (seconds).
pub const CLOCK_SKEW_SECS: i64 = 300;

/// The signed body of a certificate — everything except the signature.
/// Serialized deterministically (fixed struct field order) so the bytes
/// the issuer signs are exactly the bytes a verifier reconstructs.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceCertBody {
    pub being_id: String,
    pub machine_peer_id: String,
    pub issued_at: i64,
    pub expires_at: Option<i64>,
}

/// A being-signed binding of one machine to one account.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceCert {
    #[serde(flatten)]
    pub body: DeviceCertBody,
    /// ed25519 signature over `body.signing_payload()`, by the being key.
    pub sig: Vec<u8>,
}

impl DeviceCertBody {
    /// Deterministic bytes that are signed / verified.
    pub fn signing_payload(&self) -> Vec<u8> {
        // serde_json of a struct is field-order deterministic.
        serde_json::to_vec(self).expect("cert body serializes")
    }
}

impl DeviceCert {
    pub fn being_id(&self) -> &str {
        &self.body.being_id
    }
    pub fn machine_peer_id(&self) -> &str {
        &self.body.machine_peer_id
    }

    /// Verify the signature and validity window at `now` (unix seconds).
    pub fn verify(&self, now: i64) -> Result<(), CertError> {
        verify_body(&self.body, &self.sig, now)
    }
}

/// A being-signed revocation of one machine's certificate.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceRevoke {
    pub being_id: String,
    pub machine_peer_id: String,
    pub issued_at: i64,
    pub sig: Vec<u8>,
}

impl DeviceRevoke {
    fn signing_payload(&self) -> Vec<u8> {
        // Distinct domain separator from a cert so a cert signature can
        // never be replayed as a revocation (or vice versa).
        let mut v = b"llung-device-revoke-v1\n".to_vec();
        v.extend_from_slice(self.being_id.as_bytes());
        v.push(0);
        v.extend_from_slice(self.machine_peer_id.as_bytes());
        v.push(0);
        v.extend_from_slice(&self.issued_at.to_le_bytes());
        v
    }

    pub fn verify(&self, now: i64) -> Result<(), CertError> {
        let pk = being_public_key(&self.being_id)?;
        if !pk.verify(&self.signing_payload(), &self.sig) {
            return Err(CertError::BadSignature);
        }
        if self.issued_at > now + CLOCK_SKEW_SECS {
            return Err(CertError::NotYetValid);
        }
        Ok(())
    }
}

/// Reconstruct the ed25519 public key embedded in a being's PeerId.
///
/// libp2p encodes small public keys (ed25519) *inline* in the PeerId: an
/// identity-code multihash whose digest is the protobuf-encoded
/// PublicKey. We decode that and confirm it round-trips to the same
/// PeerId, so a forged being_id cannot point at a different key.
pub fn being_public_key(being_id: &str) -> Result<PublicKey, CertError> {
    let peer = PeerId::from_str(being_id).map_err(|_| CertError::BadBeingId)?;
    let mh = Multihash::<64>::from_bytes(&peer.to_bytes()).map_err(|_| CertError::NotVerifiable)?;
    // Identity code (0x00) means the digest IS the public key encoding;
    // a SHA-256 hashed PeerId (large/RSA keys) is not verifiable here.
    if mh.code() != 0x00 {
        return Err(CertError::NotVerifiable);
    }
    let pk = PublicKey::try_decode_protobuf(mh.digest()).map_err(|_| CertError::NotVerifiable)?;
    // Bind: the decoded key must derive exactly this being_id.
    if pk.to_peer_id() != peer {
        return Err(CertError::NotVerifiable);
    }
    Ok(pk)
}

fn verify_body(body: &DeviceCertBody, sig: &[u8], now: i64) -> Result<(), CertError> {
    PeerId::from_str(&body.machine_peer_id).map_err(|_| CertError::BadMachineId)?;
    let pk = being_public_key(&body.being_id)?;
    if !pk.verify(&body.signing_payload(), sig) {
        return Err(CertError::BadSignature);
    }
    if body.issued_at > now + CLOCK_SKEW_SECS {
        return Err(CertError::NotYetValid);
    }
    if let Some(exp) = body.expires_at {
        if now >= exp {
            return Err(CertError::Expired);
        }
    }
    Ok(())
}

/// Issue a certificate: sign `body` with the BEING keypair. Only a device
/// holding the being secret can call this (key custody).
pub fn issue_cert(
    being_keypair: &libp2p::identity::Keypair,
    being_id: &str,
    machine_peer_id: &str,
    issued_at: i64,
    expires_at: Option<i64>,
) -> Result<DeviceCert, CertError> {
    // The keypair must actually belong to this being_id.
    if being_keypair.public().to_peer_id().to_base58() != being_id {
        return Err(CertError::BadBeingId);
    }
    let body = DeviceCertBody {
        being_id: being_id.to_string(),
        machine_peer_id: machine_peer_id.to_string(),
        issued_at,
        expires_at,
    };
    let sig = being_keypair
        .sign(&body.signing_payload())
        .map_err(|_| CertError::BadSignature)?;
    Ok(DeviceCert { body, sig })
}

/// Issue a revocation, signed by the being key.
pub fn issue_revoke(
    being_keypair: &libp2p::identity::Keypair,
    being_id: &str,
    machine_peer_id: &str,
    issued_at: i64,
) -> Result<DeviceRevoke, CertError> {
    if being_keypair.public().to_peer_id().to_base58() != being_id {
        return Err(CertError::BadBeingId);
    }
    let mut rev = DeviceRevoke {
        being_id: being_id.to_string(),
        machine_peer_id: machine_peer_id.to_string(),
        issued_at,
        sig: Vec::new(),
    };
    rev.sig = being_keypair
        .sign(&rev.signing_payload())
        .map_err(|_| CertError::BadSignature)?;
    Ok(rev)
}

// ── Pairing (plan C2): prove machine-key possession, then issue a cert ──
//
// The being-key device shows a one-time pairing secret (QR / short code).
// The new device opens a direct connection, receives a challenge nonce,
// and signs it with its MACHINE key. The being-key device verifies the
// proof (the machine PeerId embeds the ed25519 public key) and only then
// issues a cert binding that machine to the being. The being SECRET never
// leaves the issuing device — the new device gets a cert, not the key.
//
// The interactive transport (DirectMessage request/response + QR UX) is
// the remaining integration; the cryptographic handshake below is the
// security-critical core and is unit-tested.

/// A challenge from the being-key device: the new device must sign this
/// exact nonce with its machine key.
pub fn pairing_challenge() -> [u8; 32] {
    let mut n = [0u8; 32];
    use rand::Rng;
    rand_core::UnwrapErr(rand::rngs::SysRng).fill_bytes(&mut n);
    n
}

/// The new device's proof: signature over the challenge nonce by its
/// machine key.
pub fn pairing_proof(machine_keypair: &libp2p::identity::Keypair, nonce: &[u8; 32]) -> Vec<u8> {
    machine_keypair.sign(nonce).expect("machine key signs")
}

/// Verify a pairing proof against the claimed machine PeerId.
pub fn verify_pairing_proof(
    machine_peer_id: &str,
    nonce: &[u8; 32],
    sig: &[u8],
) -> Result<(), CertError> {
    let pk = being_public_key(machine_peer_id)?;
    if pk.verify(nonce, sig) {
        Ok(())
    } else {
        Err(CertError::BadSignature)
    }
}

/// Complete pairing: verify the proof, then issue a cert for the machine.
/// Only the being-key device can call this (it holds `being_keypair`).
pub fn complete_pairing(
    being_keypair: &libp2p::identity::Keypair,
    being_id: &str,
    machine_peer_id: &str,
    nonce: &[u8; 32],
    proof_sig: &[u8],
    issued_at: i64,
    expires_at: Option<i64>,
) -> Result<DeviceCert, CertError> {
    verify_pairing_proof(machine_peer_id, nonce, proof_sig)?;
    issue_cert(being_keypair, being_id, machine_peer_id, issued_at, expires_at)
}

#[cfg(test)]
mod tests {
    use super::*;
    use libp2p::identity::Keypair;

    fn being() -> (Keypair, String) {
        let kp = Keypair::generate_ed25519();
        let id = kp.public().to_peer_id().to_base58();
        (kp, id)
    }
    fn machine() -> String {
        Keypair::generate_ed25519().public().to_peer_id().to_base58()
    }

    #[test]
    fn issued_cert_verifies() {
        let (bk, bid) = being();
        let m = machine();
        let cert = issue_cert(&bk, &bid, &m, 1000, Some(2000)).unwrap();
        assert_eq!(cert.verify(1500), Ok(()));
    }

    #[test]
    fn tampered_body_fails() {
        let (bk, bid) = being();
        let m = machine();
        let mut cert = issue_cert(&bk, &bid, &m, 1000, None).unwrap();
        // Swap the machine: signature no longer matches the body.
        cert.body.machine_peer_id = machine();
        assert_eq!(cert.verify(1500), Err(CertError::BadSignature));
    }

    #[test]
    fn wrong_being_key_fails() {
        let (_bk, bid) = being();
        let (other, _other_id) = being();
        let m = machine();
        // Sign with a DIFFERENT being key but claim the first being_id.
        let body = DeviceCertBody {
            being_id: bid.clone(),
            machine_peer_id: m,
            issued_at: 1000,
            expires_at: None,
        };
        let sig = other.sign(&body.signing_payload()).unwrap();
        let cert = DeviceCert { body, sig };
        assert_eq!(cert.verify(1500), Err(CertError::BadSignature));
    }

    #[test]
    fn issue_rejects_mismatched_keypair() {
        let (bk, _bid) = being();
        let (_other, other_id) = being();
        let m = machine();
        assert_eq!(
            issue_cert(&bk, &other_id, &m, 1000, None),
            Err(CertError::BadBeingId)
        );
    }

    #[test]
    fn expired_and_not_yet_valid() {
        let (bk, bid) = being();
        let m = machine();
        let cert = issue_cert(&bk, &bid, &m, 1000, Some(2000)).unwrap();
        assert_eq!(cert.verify(2000), Err(CertError::Expired));
        assert_eq!(cert.verify(2500), Err(CertError::Expired));
        // issued_at far in the future.
        let future = issue_cert(&bk, &bid, &m, 10_000, None).unwrap();
        assert_eq!(future.verify(1000), Err(CertError::NotYetValid));
        // Within skew is fine.
        let skew = issue_cert(&bk, &bid, &m, 1200, None).unwrap();
        assert_eq!(skew.verify(1000), Ok(()));
    }

    #[test]
    fn revocation_verifies_and_is_domain_separated() {
        let (bk, bid) = being();
        let m = machine();
        let rev = issue_revoke(&bk, &bid, &m, 1000).unwrap();
        assert_eq!(rev.verify(1500), Ok(()));
        // A cert's signature must not verify as a revocation.
        let cert = issue_cert(&bk, &bid, &m, 1000, None).unwrap();
        let forged = DeviceRevoke {
            being_id: bid,
            machine_peer_id: m,
            issued_at: 1000,
            sig: cert.sig,
        };
        assert_eq!(forged.verify(1500), Err(CertError::BadSignature));
    }

    #[test]
    fn hashed_peer_id_is_not_verifiable() {
        // A random (SHA-256 hashed) PeerId embeds no public key.
        let hashed = PeerId::random().to_base58();
        assert!(matches!(
            being_public_key(&hashed),
            Err(CertError::NotVerifiable) | Err(CertError::BadBeingId)
        ));
    }
    #[test]
    fn pairing_proof_verifies_and_binds_machine() {
        let (bk, bid) = being();
        let mk = Keypair::generate_ed25519();
        let mid = mk.public().to_peer_id().to_base58();
        let nonce = pairing_challenge();
        let proof = pairing_proof(&mk, &nonce);
        assert_eq!(verify_pairing_proof(&mid, &nonce, &proof), Ok(()));
        // Wrong nonce → fails.
        let other = pairing_challenge();
        assert_eq!(verify_pairing_proof(&mid, &other, &proof), Err(CertError::BadSignature));
        // Proof from a DIFFERENT machine → fails for this machine id.
        let other_mk = Keypair::generate_ed25519();
        let bad = pairing_proof(&other_mk, &nonce);
        assert_eq!(verify_pairing_proof(&mid, &nonce, &bad), Err(CertError::BadSignature));
        // Full pairing issues a verifiable cert.
        let cert = complete_pairing(&bk, &bid, &mid, &nonce, &proof, 1000, None).unwrap();
        assert_eq!(cert.verify(1500), Ok(()));
        assert_eq!(cert.machine_peer_id(), mid);
    }

    #[test]
    fn pairing_rejects_bad_proof() {
        let (bk, bid) = being();
        let mk = Keypair::generate_ed25519();
        let mid = mk.public().to_peer_id().to_base58();
        let nonce = pairing_challenge();
        // Garbage signature.
        assert!(complete_pairing(&bk, &bid, &mid, &nonce, &[0u8; 64], 1000, None).is_err());
    }
}
