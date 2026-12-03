# Always-on host (plan C5) + relay sizing (plan C4)

How to run llung as a persistent host for agents, and how to configure
the relay so phones behind CGNAT stay connected.

## 1. The host process

`llung-cli --headless` is the host: no TTY, no UI, it

- restores every agent declared in `agents.toml` (see
  `deploy/agents.toml.example`), then any other remembered spawn from
  the account DB,
- answers @mentions on their topics,
- applies standing grants from the declaration, and **denies** any
  permission prompt that is not covered by one (there is no human to
  ask; remote approval forwarding is plan C6),
- keeps relays dialed, reservations alive, and reconnects peers after
  circuit resets (plan C4).

Keys come from the keyring/Keychain only — never from `agents.toml`.
Write an entry with `/agent spawn <name> … --save` from any frontend,
or copy `deploy/agents.toml.example` to `~/.config/llung/agents.toml`.

Local model servers (llama-server) are **sibling** services, not
children of the host: run `scripts/serve-sensenova.sh` (Linux/ROCm) or
your Metal llama-server (macOS, plan A7) under its own unit so either
side restarts independently.

## 2. Linux: systemd user service (NixOS / home-manager)

The flake ships a home-manager module:

```nix
# flake.nix inputs:  llung.url = "…";  llung.inputs.nixpkgs.follows = "nixpkgs";
imports = [ llung.homeManagerModules.llung-host ];

services.llung-host = {
  enable = true;
  environment = {
    LLUNG_RELAY = "/ip4/203.0.113.7/tcp/4001/p2p/12D3KooW…,/ip4/203.0.113.7/udp/4001/quic-v1/p2p/12D3KooW…";
    LLUNG_LOG_FILE = "%h/.local/state/llung/llung.log";
  };
  # extraArgs = [ "--json" ];      # JSON-lines events into the journal
  # inhibitSleep = false;          # default true: holds a systemd idle lock
};
```

`home-manager switch`, then `systemctl --user status llung-host`.
`inhibitSleep` (default on) wraps the process in `systemd-inhibit
--what=idle`: a sleeping laptop is an offline peer. On a server, set it
to false and rely on the machine's power settings.

Plain systemd (no Nix): drop a user unit equivalent to the module —
`ExecStart=/path/to/llung-cli --headless`, `Restart=always`,
`Environment=LLUNG_RELAY=…`, `WantedBy=default.target` — and enable
lingering (`loginctl enable-linger $USER`) so it runs without a login
session.

## 3. macOS: launchd agent

See `deploy/com.llung.host.plist` (template with install instructions in
its header comment). Keep-awake options, in order of preference:

1. the plist's commented `caffeinate -i` wrapper,
2. System Settings → Energy: prevent idle sleep on power adapter,
3. `sudo pmset -c sleep 0` (desktops).

Note: the macOS host still needs Track A (Seatbelt sandbox, A2–A5)
before it can run agents safely; until then `--headless` on macOS
refuses sandboxed tool calls rather than running them unconfined.

## 4. Relay configuration (plan C4)

Server (`crates/relay`), all via env with sane defaults:

| Var | Default | Meaning |
|---|---|---|
| `LLUNG_RELAY_PORT` | 4001 | TCP + QUIC listen port |
| `LLUNG_RELAY_MAX_CIRCUITS` | 1024 | total concurrent circuits (DoS cap) |
| `LLUNG_RELAY_MAX_CIRCUITS_PER_PEER` | 8 | per-peer circuits |
| `LLUNG_RELAY_MAX_CIRCUIT_SECS` | 3600 | circuit lifetime (libp2p default was 2 min — cuts relayed sessions constantly) |
| `LLUNG_RELAY_MAX_CIRCUIT_BYTES` | 268435456 | 256 MiB per circuit (default was 128 KiB — one plot image exceeds it) |
| `LLUNG_RELAY_LISTEN_V6` | true | also listen on `/ip6/::` (TCP+QUIC); failure to bind is logged, not fatal |
| `LLUNG_RELAY_ANNOUNCE` | – | comma-separated public multiaddrs. **Required behind NAT**; on a plain VPS the relay learns its addresses from identify. Reservations are answered with these addresses — without any, clients get `NoAddressesInReservation`. |
| `LLUNG_RELAY_MAX_RESERVATIONS` | 512 | reservation slots |

Size circuit seconds/bytes for YOUR bandwidth: every relayed byte
crosses the VPS twice. The 60-second stats line reports live
reservations/circuits against the caps.

Clients: `LLUNG_RELAY` takes a comma-separated list — ship `/ip4` AND
`/ip6` (and `/dns4` if you have a name; iOS may not resolve DNS, plan
C8) forms of the same relay, plus several relays if you run them
(availability; relays never see plaintext — C3).

The relay's PeerId is its identity: back up `relay-key.pb`
(`LLUNG_RELAY_KEY`). Rotating it strands every client's configured
multiaddr.

## 5. What the host does on flaky networks (plan C4, client side)

- Relay connection dropped → re-dialed every 20 s; the reservation
  listener is re-established once the relay connection is back.
- A peer's last connection closed (circuit hit its TTL, Wi-Fi ↔ cellular
  switch) → the engine re-dials every address it ever saw for that peer
  PLUS a freshly synthesized circuit address per relay, with capped
  exponential backoff (2 s → 30 s, 8 attempts). A successful connection
  or a later presence heartbeat resets the chase.
- Every connection is logged and emitted as `direct`/`relayed`
  (`PeerTransport` event; the TUI peer list marks relayed peers with ⛁,
  the FFI snapshot exposes `relayed`). Watch that ratio before investing
  in more NAT work.
