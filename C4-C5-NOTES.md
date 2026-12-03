# C4 + C5 notes — relay/transport & always-on host

Implements `APPLE-PLATFORMS-PLAN.md` §C4 and §C5. Branch `refactor`.
Builds on C1/C2/C3. **Workspace: 562 tests pass, 0 fail.**

This session also RECOVERED a half-finished attempt at these tasks: the
working tree had uncommitted C4/C5 changes whose new integration test
(`circuit_reconnect`) failed with "the relayed session never came up".
Root-causing that test found **two real bugs** — reservations never
worked in either the old or the in-progress code:

1. **Reserving before the relay connection exists silently dies.**
   `swarm.listen_on(<relay>/p2p-circuit)` issued at startup (before the
   dial completes) makes libp2p's relay-client drop the reservation
   listener immediately (`Listener closed reason=Ok(())` before
   `ConnectionEstablished`; the internal dial-for-reservation races the
   engine's own dial). Fix: reservations are requested ONLY from the
   relay's `ConnectionEstablished` handler and the 20 s keep-alive tick
   (`request_reservation`, idempotent per relay, tracked by listener id;
   `ListenerClosed` forgets the entry so it gets re-requested).
2. **The relay server could not answer ANY reservation.**
   `relay::Behaviour` (server) builds the reservation address list from
   its `external_addresses`; that set was empty (nothing ever called
   `add_external_address`), so every RESERVE response came back with
   zero addresses and clients aborted with
   `Reservation(Protocol(NoAddressesInReservation))`. This means
   relayed INBOUND circuits (phone → home laptop) never worked before
   C4 either. Fix: the relay now learns its external address from
   identify's `observed_addr` (canonicalized to the configured port so
   per-connection source ports don't pollute the set) and accepts
   explicit `LLUNG_RELAY_ANNOUNCE` multiaddrs (required behind NAT).

With both fixed, the failing test passes in ~12 s (was: 93 s timeout).

## C4 — what landed, per plan bullet

- **Circuit limits** (`relay/src/config.rs` + `main.rs`):
  `LLUNG_RELAY_MAX_CIRCUIT_SECS` (default **3600**, libp2p default was
  2 min), `LLUNG_RELAY_MAX_CIRCUIT_BYTES` (default **256 MiB**, was
  128 KiB), `LLUNG_RELAY_MAX_CIRCUITS` total cap (default 1024).
  Config test pins the defaults so they can't silently regress to the
  libp2p ones. The 60 s stats line now reports live
  reservations/circuits vs caps (tracked from relay events:
  `ReservationReqAccepted/Denied/Closed/TimedOut`,
  `CircuitReqAccepted`, `CircuitClosed`).
- **Client reconnects** (`engine.rs`): `addr_book` records every
  address a peer was successfully reached at; when the LAST connection
  to a peer closes, the peer enters a redial queue (1 s tick, capped
  exponential backoff 2 s→30 s, give up after 8 attempts; a successful
  connect or later presence redial resets). Redials include freshly
  SYNTHESIZED circuit addresses per relay — the old circuit string dies
  with the circuit. Relays themselves are excluded from the queue
  (the keep-alive tick owns them). Test: `circuit_reconnect.rs` stages a
  real relay with `max_circuit_duration = 4 s`, exchanges a message over
  a circuit, waits out the forced reset, and asserts traffic flows again
  without any test-side intervention.
- **IPv6** (`app.rs`): nodes also listen on `/ip6/::/tcp/0` and
  `/ip6/::/udp/0/quic-v1` (failure on v6-less hosts logged, not fatal).
  The relay listens on v6 TCP+QUIC (`LLUNG_RELAY_LISTEN_V6`, default on)
  and prints every listen multiaddr at startup, so operators can copy
  both `/ip4` and `/ip6` forms into clients' `LLUNG_RELAY`.
- **Measure** (`event.rs` + `engine.rs` + client): per-connection
  direct-vs-relayed classification (`/p2p-circuit` in the endpoint
  address), logged at INFO, emitted as `NetworkEvent::PeerTransport`,
  folded into `PeerRecord.relayed`. TUI peer list marks relayed peers
  with ⛁; FFI `PeerDto.relayed` exposes it to SwiftUI.

## C5 — what landed, per plan bullet

- **Host process**: `llung-cli --headless` (from B2) is now the real
  host: on start it spawns every agent declared in **agents.toml**, then
  restores any other remembered DB spawn (`restore_all_agents`), applies
  `--grant` flags, and refuses uncovered permission prompts loudly
  (remote approval is C6).
- **Persistent agents** (`llung-client/src/host.rs`):
  `~/.config/llung/agents.toml` (`LLUNG_AGENTS_FILE` /
  `LLUNG_CONFIG_DIR` override) with `name, backend, model, thinking,
  topics, authorized, grants` per agent — the plan's exact field list.
  `/agent spawn <name> … --save` writes an entry, capturing the LIVE
  allowlist and standing grants from the running agent (round trip,
  500 ms budget; on failure the file stays editable by hand). Keys never
  touch the file (enforced by construction — the loader has no key
  field; the file header says so). Parse errors are surfaced, not
  silently ignored. The owner is always re-added to `authorized` at
  spawn even if the file omits them (a typo must not lock the operator
  out). Missing file = empty config, not an error. Tests: round trip,
  upsert, broken-file error, `terms()` rendering, env-override paths.
- **Services**:
  - flake: `homeManagerModules.llung-host` → `systemd.user.services.
    llung-host` (`Restart=always`, `network-online.target`,
    `systemd-inhibit --what=idle` wrapper by default — "a sleeping
    laptop is an offline peer"), `services.llung-host.{enable,package,
    extraArgs,environment,inhibitSleep}`. `llung-unwrapped` now also
    builds `-p cli` and the wrapper wraps `llung-cli` with the same
    sandboxRuntime PATH as the TUI (agents' sandboxes resolve their
    closure from PATH — without the wrap, headless tools would run in
    degraded Fallback mode).
  - macOS: `deploy/com.llung.host.plist` launchd template (KeepAlive,
    log paths, commented `caffeinate -i` wrapper). Template only — not
    runnable here (no macOS); B4/A-track will exercise it.
  - `deploy/README.md`: install steps for both, lingering, relay sizing
    table (C4 env vars), keep-awake guidance, sibling llama-server note
    (plan: model servers are siblings, not children).
  - No NixOS (system-wide) module — the plan says "NixOS / home-manager";
    HM covers the single-user host case, which is what C5 describes.
- **`deploy/agents.toml.example`**: documented example; verified it
  parses and spawns through the real headless path.

## End-to-end smoke (real binaries, temp dirs)

1. `/agent spawn scout backend=llamacpp --save` → agents.toml written
   with topics + captured allowlist (owner being id).
2. `llung-cli --headless --grant proc:bash` on that data dir → "Agent
   'scout' is back (same identity)", grant applied, Ctrl+C clean exit.
3. Fresh account + `deploy/agents.toml.example` → headless spawns
   "scout" from the declaration ("ready", new identity).
4. `circuit_reconnect` integration test: message over a relay circuit →
   relay kills the circuit at 4 s → engine redials → second message
   flows. Passes in ~12 s.

## Not covered here (by plan design)

- **C6 remote permission approval** — headless still DENIES uncovered
  prompts (safe default per C6's stopgap); forwarding to owner devices
  is C6 itself.
- **C8 iOS specifics** (mDNS entitlement, DNS, backgrounding) — needs a
  device; the v6 listeners and relay multiaddr guidance here are the C8
  prerequisites that exist on this side.
- **DCUtR hole-punch success rates / carrier behavior** — measurement
  is M2.5 field work; the transport plumbing (reservations, circuits,
  redials, v6) is what makes it measurable.
- launchd plist + systemd unit are untested artifacts (no macOS here;
  no user systemd in this shell) — templates follow standard patterns.

## Housekeeping

- The previous session stashed the user's unrelated WIP
  (`agent/src/sandbox/torus.rs` + its `mod.rs` line) as
  `stash@{0}: external WIP: torus.rs` because it does not compile
  (rand 0.9→0.10 API: `rng.gen` → `rng.r#gen`/`random`, `gen_range` →
  `random_range`). It stays stashed so the repo builds; restore with
  `git stash pop` and fix the rand calls when ready.
- `python-tool/pyproject.toml` (scipy/sklearn) is the user's own commit
  `2b12953`, untouched here.
