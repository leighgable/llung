//! Per-topic message encryption (plan C3).
//!
//! Gossipsub signs messages (authorship) but does not hide them: anyone
//! who subscribes to a topic name can read the payload. A private topic
//! carries a symmetric key (the invite key); every payload — chat
//! messages AND presence — is sealed with XChaCha20-Poly1305 before it
//! goes on the wire, and opened on receipt. Topics without a key stay
//! plaintext (the public lobby, and backward compatibility).
//!
//! Wire format: `nonce (24 bytes) || ciphertext+tag`. The nonce is
//! random per message (XChaCha's 192-bit nonce makes random nonces safe
//! at any realistic message volume). The topic name is NOT secret — the
//! key is. Relays never see plaintext (circuits are noise end-to-end and
//! the relay runs no gossipsub).

use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use rand::Rng;
use rand::rngs::SysRng;
use rand_core::UnwrapErr;

pub const KEY_LEN: usize = 32;
pub const NONCE_LEN: usize = 24;

/// A per-topic symmetric key.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct TopicKey(pub [u8; KEY_LEN]);

impl std::fmt::Debug for TopicKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never leak key material into logs.
        write!(f, "TopicKey(<redacted>)")
    }
}

impl TopicKey {
    /// Generate a fresh random key.
    pub fn generate() -> Self {
        let mut key = [0u8; KEY_LEN];
        UnwrapErr(SysRng).fill_bytes(&mut key);
        Self(key)
    }

    /// Parse the hex form used by `InvitePayload.encryption_key`.
    pub fn from_hex(s: &str) -> Result<Self, String> {
        let s = s.trim();
        if s.len() != KEY_LEN * 2 {
            return Err(format!("topic key must be {} hex chars", KEY_LEN * 2));
        }
        let mut key = [0u8; KEY_LEN];
        for (i, b) in key.iter_mut().enumerate() {
            *b = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16)
                .map_err(|_| "topic key is not valid hex".to_string())?;
        }
        Ok(Self(key))
    }

    pub fn to_hex(&self) -> String {
        self.0.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Seal `plaintext`, binding `aad` (the topic name) so a ciphertext
    /// cannot be replayed into a different topic that shares a key.
    /// Returns `nonce || ciphertext+tag`.
    pub fn seal(&self, aad: &[u8], plaintext: &[u8]) -> Vec<u8> {
        let cipher = XChaCha20Poly1305::new((&self.0).into());
        let mut nonce = [0u8; NONCE_LEN];
        UnwrapErr(SysRng).fill_bytes(&mut nonce);
        let ct = cipher
            .encrypt(
                XNonce::from_slice(&nonce),
                Payload { msg: plaintext, aad },
            )
            .expect("seal never fails for valid inputs");
        let mut out = Vec::with_capacity(NONCE_LEN + ct.len());
        out.extend_from_slice(&nonce);
        out.extend_from_slice(&ct);
        out
    }

    /// Open a `nonce || ciphertext+tag` blob sealed for `aad`.
    pub fn open(&self, aad: &[u8], blob: &[u8]) -> Result<Vec<u8>, String> {
        if blob.len() < NONCE_LEN + 16 {
            return Err("ciphertext too short".into());
        }
        let (nonce, ct) = blob.split_at(NONCE_LEN);
        let cipher = XChaCha20Poly1305::new((&self.0).into());
        cipher
            .decrypt(
                XNonce::from_slice(nonce),
                Payload { msg: ct, aad },
            )
            .map_err(|_| "decryption failed (wrong key, wrong topic, or tampered)".into())
    }
}

/// Convenience: seal with a raw 32-byte key.
pub fn seal(key: &[u8; KEY_LEN], aad: &[u8], plaintext: &[u8]) -> Vec<u8> {
    TopicKey(*key).seal(aad, plaintext)
}
/// Convenience: open with a raw 32-byte key.
pub fn open(key: &[u8; KEY_LEN], aad: &[u8], blob: &[u8]) -> Result<Vec<u8>, String> {
    TopicKey(*key).open(aad, blob)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let k = TopicKey::generate();
        let blob = k.seal(b"lab", b"hello secret world");
        assert_eq!(k.open(b"lab", &blob).unwrap(), b"hello secret world");
    }

    #[test]
    fn wrong_key_fails() {
        let k = TopicKey::generate();
        let other = TopicKey::generate();
        let blob = k.seal(b"lab", b"secret");
        assert!(other.open(b"lab", &blob).is_err());
    }

    #[test]
    fn wrong_topic_aad_fails() {
        let k = TopicKey::generate();
        let blob = k.seal(b"lab", b"secret");
        // Same key, different topic binding → rejected (no cross-topic replay).
        assert!(k.open(b"other", &blob).is_err());
    }

    #[test]
    fn tamper_fails() {
        let k = TopicKey::generate();
        let mut blob = k.seal(b"lab", b"secret");
        let last = blob.len() - 1;
        blob[last] ^= 0x01;
        assert!(k.open(b"lab", &blob).is_err());
    }

    #[test]
    fn nonces_are_unique() {
        let k = TopicKey::generate();
        let a = k.seal(b"t", b"same");
        let b = k.seal(b"t", b"same");
        assert_ne!(a[..NONCE_LEN], b[..NONCE_LEN]);
        assert_ne!(a, b);
    }

    #[test]
    fn hex_round_trip_and_validation() {
        let k = TopicKey::generate();
        let hex = k.to_hex();
        assert_eq!(hex.len(), 64);
        assert_eq!(TopicKey::from_hex(&hex).unwrap(), k);
        assert!(TopicKey::from_hex("zz").is_err());
        assert!(TopicKey::from_hex(&"0".repeat(63)).is_err());
    }

    #[test]
    fn short_blob_rejected() {
        let k = TopicKey::generate();
        assert!(k.open(b"t", &[0u8; 10]).is_err());
    }

    #[test]
    fn debug_redacts_key() {
        let k = TopicKey([7u8; KEY_LEN]);
        assert!(!format!("{k:?}").contains("7"));
    }
}
