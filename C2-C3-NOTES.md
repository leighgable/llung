# C2 + C3 notes — device certificates & topic encryption

Implements `APPLE-PLATFORMS-PLAN.md` §C2 and §C3 (the platform-neutral
crypto / storage / verification / network core). Branch `refactor`.
Builds on C1 (`C1-NOTES.md`). **558 tests pass, 0 fail; workspace builds.**

## C2 — device certificates

**New `llung-core/src/identity/device.rs`:**
- `DeviceCert { body{being_id, machine_peer_id, issued_at, expires_at}, sig }`,
  signed by the BEING ed25519 key. `DeviceRevoke` likewise, with a distinct
  domain separator so a cert signature can never be replayed as a
  revocation.
- Verification needs only `being_id`: an ed25519 public key is embedded
  inline in the PeerId (identity-code multihash → protobuf PublicKey).
  `being_public_key()` decodes it AND checks it round-trips to the same
  PeerId, so a forged being_id cannot point at another key. Hashed/RSA
  PeerIds are rejected (`NotVerifiable`).
- `issue_cert` / `issue_revoke` require the keypair to actually belong to
  the being_id (key custody: only the founding device holds the being
  secret). `verify` checks signature + `issued_at` skew (±300 s) + expiry.
- Pairing handshake (crypto core): `pairing_challenge` (random nonce) →
  new device `pairing_proof` (signs nonce with its MACHINE key) →
  `verify_pairing_proof` → `complete_pairing` issues the cert. The being
  secret never leaves the issuing device.

**Storage (`llung-core`):** `device_certs`, `device_revocations` tables;
`device_cert_save` / `device_revoke_save` / `device_is_revoked` /
`verified_cert_being(machine, now)` (valid + non-revoked → being_id).
`load_being_keypair` reads `beings.secret_key` (None on paired devices).

**Wiring:**
- `PresenceMessage.device_cert` (serde default). `LlungApp::init` issues a
  self-cert when this device holds the being key, and attaches it; the
  engine heartbeats it.
- `ClientCore::handle_presence` verifies the cert before trusting it,
  caches it, and **replaces the self-asserted `is_own_device`**: a peer
  claiming our being_id is dialed as our own device ONLY with a valid,
  non-revoked being-signed cert for that being. A bare claim is now
  treated as a stranger (mesh rules).
- **C1 ↔ C2 integration:** `orchestrator::admit` falls back from the local
  `machines` table to `verified_cert_being` for remote machines — so the
  owner's paired phone/laptop (a machine this host never registered) can
  drive the agent once its cert is cached from presence. This is the
  M2.5 path.

**Key custody finding:** nothing in the codebase transfers the being
secret today — `network/sync.rs` exchanges only `ChatMessage`s (its trust
boundary comment confirms history is served to any connected peer). So
there was no secret-copying to stop; the pairing protocol issues certs
only. Losing the founding device = account recovery, out of scope (as the
plan pins).

**Tests:** 9 device tests (issue/verify, tamper, wrong being key,
mismatched keypair, expiry/skew, revocation domain-separation, hashed
PeerId rejection, pairing proof + bad proof); 1 storage test (cert cache
maps verified/non-revoked, expiry, revocation); 1 orchestrator test
(remote owner device authorizes via cert, refused without/after revoke);
1 client test (own-device requires a valid cert, not a claim; cert cached
for C1).

## C3 — topic encryption

**New `llung-core/src/network/topic_crypto.rs`:** `TopicKey([u8;32])`,
XChaCha20-Poly1305 `seal`/`open` (`nonce(24) || ct+tag`), random per-message
nonce, **topic hash as AAD** (no cross-topic replay). Hex parse/format for
the invite key. `Debug` redacts the key. Enabled the `chacha20poly1305`
dep (0.10, already vendored).

**Storage:** `topic_keys(topic, key, created_at)`; `topic_key_save/load`,
`topic_keys_all`.

**Network engine (transparent, backward-compatible):**
- `NetworkCommand::SetTopicKey { topic, key }`; engine keeps a
  `topic_keys: HashMap<TopicHash, [u8;32]>` cache.
- Publish seals; receive opens; **a payload we hold a key for but cannot
  open is dropped** (not a member). Presence (initial + heartbeat) is
  sealed too. **Keyless topics stay plaintext** — the public lobby and
  older peers keep working (the existing two-node test is unchanged).

**Client:** persists keys; pushes all stored keys to the engine at
startup and on (re)join; `ensure_topic_key` mints/reuses ONE key per topic;
`/invite` now sends the SAME shared topic key to every invitee (was a
fresh random key per invite — invitees couldn't read each other);
`handle_invite` adopts the received key.

**Tests:** 8 topic-crypto tests (round trip, wrong key, wrong-topic AAD,
tamper, unique nonces, hex validation, short blob, redaction); 1 storage
test; **1 two-node integration test**: members A/B read plaintext over
real gossipsub, eve (no key) never sees the plaintext (engine drops it).

## Deferred follow-ups (NOT implemented — flagged, not silent)

These C2/C3 bullets need live multi-device transport / a Mac and are left
as explicit follow-ups rather than half-wired:

1. **Pairing transport + QR UX.** The cryptographic handshake is done and
   tested; the interactive flow (being-key device shows a one-time secret
   / QR, new device proves possession over a DirectMessage round trip,
   human approves) is not wired into a command/UI yet.
2. **History-sync membership gating (C3).** `sync.rs` still serves history
   to any directly-connected peer. **Residual exposure:** until this is
   gated, a directly-connected non-member can pull a private topic's
   plaintext history via sync even though live gossipsub is sealed. The
   plan's "cert + known topic membership" gate needs a per-topic
   membership store + the requester's cert in the sync request — not
   built here. **This is the most important remaining C3 item.**
3. **Attachment encryption before `PublishImage` (C3).** Image cache is
   keyed by cid across topics; sealing per topic key needs the fetcher to
   know the topic. Deferred.
4. **Key rotation on member removal (C3).** Plan says "later"; recorded.
5. **Revocation gossip.** `DeviceRevoke` is issued/verified/stored and
   honored locally; gossiping it to the account's other devices (so a lost
   phone is revoked everywhere) rides on the pairing/sync transport above.

## Verification

- `cargo test --workspace`: 558 passed / 0 failed (+22 over C1's 536).
- `cargo build --workspace`: clean. `cargo clippy` on llung-core /
  llung-client / agent: no new warnings in the added code.
- The two-node encryption test exercises the real seal→gossipsub→open
  path including the TopicHash AAD consistency between publisher
  (`IdentTopic` hash) and receiver (`TopicHash::from_raw`).
