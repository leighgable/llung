# C6 notes — remote permission approval + kill switch

Implements `APPLE-PLATFORMS-PLAN.md` §C6. Branch `refactor`.
Builds on C1 (sender authorization), C2 (device certs), C4/C5 (relay +
headless host). **Workspace: 585 tests pass / 0 fail.** C4/C5 re-verified
green before starting (circuit_reconnect, relay config, host tests).

## What landed

### Security core — `llung-core/src/identity/remote.rs` (12 unit tests)
Platform-neutral, no network/DB, fully tested:
- `PermissionAsk` (host→device): request_id, agent, agent_id, effect,
  tier, summary, allow_standing, expires_at, host_machine.
- `PermissionReply` (device→host): signed by the replying MACHINE key
  over a domain-separated payload; `verify_signature` reconstructs the
  ed25519 key from the machine PeerId (reuses C2's `being_public_key`).
- `RemoteCommand` (kill switch): `Revoke{agent,effect}`,
  `StopAgent{agent}`, `StopRun{agent,run}`, signed + nonce-bound (a
  captured command can't be replayed with a fresh nonce). Reply and
  command signatures are domain-separated (can't cross-replay).
- `PermissionSettled` (host→devices): dismiss the sheet.
- `RemoteEnvelope`: tagged enum carried in the crypto_box DM plaintext.
- `RemoteApprovalTracker`: the host state machine enforcing ALL the
  plan's acceptance rules — signature valid, signer certified for the
  OWNER being, request_id pending, not expired, **first valid answer
  wins** (later replies → AlreadySettled). `expire_due` reports prompts
  to deny; `settle` records a local answer so a late remote reply is
  refused.

### Agent crate
- `PermissionRequest` gains `request_id` (random hex, generated in
  `ask_permission`) and `expires_at` (now + `permission_timeout`). These
  correlate a remote reply with the pending prompt and bound its life.

### Storage
- `Database::certified_machines_for_being(being_id, now)`: the owner's
  verified, non-revoked devices to forward to (C2 certs).

### Client wiring — `llung-client/src/remote.rs` (4 tests) + hooks
- **Host:** `queue_permission` registers each prompt in the tracker.
  `tick_remote` (called on every frontend tick) denies expired prompts
  and forwards prompts whose grace period elapsed — **immediately when
  headless** (`remote_forward_immediate`, set by `llung-cli --headless`),
  else after an 8 s local grace so a present operator answers first.
  Forwarding seals a `PermissionAsk` to each owner device's DM key
  (learned from presence, `machine_enc_keys`).
- **Acceptance:** `handle_remote_reply` resolves the signer's cert →
  being, runs `tracker.accept_reply`, and on success answers the local
  prompt by request_id (`answer_permission_by_id`), which sends on the
  agent's oneshot, settles the tracker, and broadcasts `Settled`.
- **Local answer:** `answer_permission(db, answer)` now delegates to
  `answer_permission_by_id` (settles + broadcasts). `expire_permission`
  settles the tracker for dropped prompts so late remote replies fail.
- **Kill switch:** `handle_remote_command` verifies signature AND owner
  cert, then applies Revoke/Stop via the agent command channels
  (try_send, never blocks the network loop).
- **Device side:** `handle_remote_ask` surfaces a forwarded prompt
  (`ClientEvent::RemotePermissionAsk`); `answer_remote` signs with this
  device's machine key and seals the reply to the host;
  `handle_remote_settled` dismisses. **Trust gate:** an Ask is only
  accepted from a host certified for OUR being (a stranger can't inject
  approval sheets).
- **Commands:** `/remote <id> <y|n|always>`, `/remote-stop <host> [agent]`,
  `/remote-revoke <host> <effect> [agent]` (in the shared dispatcher, so
  TUI/CLI/FFI all get them); documented in `/help`.

### Frontends
- TUI/CLI/FFI render the new events; their ticks call `tick_remote`.
- FFI exposes `answer_remote`, `send_remote_command` + `RemoteActionDto`
  and `RemotePermissionAsk`/`RemotePermissionSettled` events for the
  SwiftUI sheet (B4). Swift bindings regenerate cleanly with the new
  surface.

## Acceptance rules verified (tests)
- certified owner device reply → answers the prompt, settles (first-wins).
- uncertified device → refused, prompt stays pending.
- device certified for a DIFFERENT being → refused.
- tampered reply / wrong machine key / reply↔command cross-replay →
  BadSignature.
- unknown request / expired / already-settled (incl. after a local
  answer) → refused.
- expire_due marks + reports once; command nonce binding.

## Notes / scope
- **Receipts:** the plan asks the aukora receipt to record the approving
  device. The acceptance path delivers the answer through the existing
  `respond` oneshot, so the receipt is signed by the host supervisor as
  before; the approving device id is logged + noticed but not yet
  threaded into the receipt struct (a small follow-up in the orchestrator
  receipt path — flagged, not done, to avoid touching the kernel receipt
  format blind).
- **StopRun** stops the agent's turn and tells the operator to have the
  agent run `cli.py stop <run>`; the detached run itself is killed by the
  agent on its next turn (the harness can't reach into a detached
  process group from here without the run-watch plumbing of C7).
- **Device-side trust:** asks are gated on the host being certified for
  our being; replies are signed + sealed. The cryptographic acceptance
  is entirely host-side and fully verified.
- Two-live-node remote approval (phone↔laptop over a relay) is M2.5 field
  work; the security core + acceptance path are unit/client-tested here.
