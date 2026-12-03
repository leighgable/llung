# C1 notes — sender authorization for agent turns

Implements `APPLE-PLATFORMS-PLAN.md` §C1. Branch `refactor`.
Builds on B1/B2/B3 (`llung-client`) and A1 (`sandbox/spec.rs`).

**The hole closed:** any peer who learned a topic name could @mention a
hosted agent and, with standing grants, get sandboxed bash and the GPU on
that host. Now a turn requires a **cryptographically verified** sender
mapped to an allowlisted being.

## What changed

### llung-core
- `network/event.rs` — `NetworkEvent::MessageReceived` gains
  `author: Option<PeerId>`: the gossipsub **signing** identity
  (`message.source`, present because the swarm runs
  `ValidationMode::Strict`). `sender` keeps its old meaning (propagation
  source) — presence, mesh dialing and DM keying still need it. Documented
  on both fields.
- `network/behaviour.rs` — populates `author: message.source`.
- `storage/schema.rs` — new `agent_authorized(agent_id, being_id, allowed,
  updated_at)` table (`CREATE TABLE IF NOT EXISTS`, registered in
  `run_migrations`). **Revocations are kept as tombstones** (`allowed = 0`):
  their presence is what distinguishes "never configured" (seed the owner)
  from "deliberately emptied" (answer nobody).
- `storage/db.rs` — `authorized_load` / `authorized_is_configured` /
  `authorized_set`, plus `owner_being_id()`
  (`WHERE kind = 'human' ORDER BY rowid`) for the default seed. No new
  mapping query for authorization itself: C1 reuses the existing (until now
  unused) `get_being_by_peer_id`, which JOINs `machines → beings`.

### agent
- `config.rs` — `AgentConfig.authorized: Vec<String>` (being ids).
  **Empty = nobody** (fail closed); `Default` is empty on purpose.
- `orchestrator.rs::admit` — the gate, on the single path used both between
  turns and by the mid-turn steering drain:
  1. topic check (unchanged);
  2. no `author` → dropped (unsigned traffic never earns a turn);
  3. `author` → being via the local `machines` table;
  4. **self-filter fixed**: `author_being == ctx.self_being_id` → dropped.
     The old check compared a *machine peer id* with a *being id* and so
     never fired;
  5. decode + persist (**unauthorized messages are still stored** — they
     are chat);
  6. `kind_responds`;
  7. **authorization gate, before `is_addressed`** — unauthorized +
     addressed is logged at `info` (that is an attempt worth seeing);
  8. `is_addressed`.
  New `is_authorized()` helper: unknown machine → `false`, empty allowlist
  → `false`.
- `orchestrator.rs::AgentCommand` — `Authorize{being_id}`,
  `Deauthorize{being_id}`, `ListAuthorized{respond}`; handled in
  `handle_agent_command` (update the live list + persist + log). Mid-turn
  they queue via the existing `other => pending_cmds.push(other)` arm, like
  grants.
- Nothing authorizes from `ChatMessage.sender_id` / `sender_name` or from
  presence, per the plan.

### llung-client
- `agents.rs` — `authorized_for(db, agent_being_id)`: persisted rows win;
  on a first spawn it seeds **the owner** (`db.owner_being_id()`, not
  `load_being()`'s first row — every local agent is also a `beings` row)
  and records it, so a later `/agent deny` sticks across respawns. Wired
  into `AgentConfig` in `spawn_agent` (so TUI, CLI and FFI all get it).
- `agents.rs` — `agent_allow` / `agent_deny` / `resolve_being_arg` /
  `agent_command_tx`. `/agent allow <agent>` with no being lists the
  allowlist (round trip into the loop, 2 s timeout, like `/grant list`).
- `resolve_being_arg` accepts `me`/`owner` (this account's being) or a
  base58 being id. **Display names are refused** with an explanatory
  message: a name arrives via presence or a payload, both self-reported.
  Remote ids come from pairing (C2).
- `input.rs` — the `/agent` arm dispatches `spawn` / `allow` / `deny`; the
  unknown-subcommand hint names them.
- `commands.rs` — `help_text()` documents `/agent allow|deny`.
- `network.rs` — destructures `author: _` with a comment (the chat
  reducers key peers by propagation source; authorization lives in the
  orchestrator).

## Verification

- `cargo test --workspace`: **536 passed, 0 failed** (31 suites; +6 C1 tests).
- New orchestrator tests (all with a real DB machine→being mapping, no
  mocking of the trust chain):
  - `only_the_authorized_owner_earns_a_turn` — owner's device triggers;
    a stranger's **byte-identical** message does not, and is still
    persisted;
  - `a_forged_sender_id_does_not_authorize_a_turn` — payload claiming the
    owner's `sender_id` + a stranger signature → no turn; `author: None` →
    no turn;
  - `an_empty_allowlist_refuses_everyone` — fail closed;
  - `an_agent_never_answers_its_own_signed_messages` — the self-filter now
    actually fires;
  - `unauthorized_mid_turn_messages_are_stored_but_never_steer` — intruder
    text never reaches any model prompt, the owner's mid-turn message
    still steers, the intruder's message is in the DAG;
  - `allow_and_deny_update_and_persist_the_allowlist` — live list + DB,
    idempotent allow, tombstone keeps the agent "configured", denied owner
    earns no turn.
- `llung-core/tests/two_nodes_gossipsub.rs` now asserts
  `author == Some(publisher)` in both directions over **real gossipsub** —
  that is the trust anchor C1 rests on.
- CLI end-to-end (temp `LLUNG_DATA_DIR`, real spawn): spawn seeds the
  owner; `/agent allow scout` lists the owner id; `/agent allow scout me`
  resolves; `/agent allow scout bob` is refused; `/agent deny scout me` →
  "nobody may drive it"; the DB shows the `allowed = 0` tombstone keyed on
  the agent's being id, and `machines` maps the CLI node → the human being
  and scout's node → the agent being (so the owner authorizes and the
  agent's own traffic self-filters).
- `cargo clippy`: no new warnings from the touched code.

## Behaviour changes to be aware of

1. **Strangers stop working, by design.** Anyone not on the allowlist can
   still read and post in the topic; they just never trigger or steer a
   turn.
2. **Agent → agent turns stop by default.** A second local agent is a
   different being, so it is not on the first agent's allowlist. Re-enable
   deliberately with `/agent allow scout <other-agent-being-id>`. This is
   the plan's rule 7 ("being able to @mention an agent is not authority
   over it"), but it is a real change for multi-agent setups.
3. **The owner's OTHER devices are refused until C2.** The mapping is the
   local `machines` table, which only knows devices registered in *this*
   database. A phone or second laptop signs with a machine key the host has
   never seen → no mapping → dropped. That is the documented C1/C2 split;
   M2.5 needs C2.
4. Existing agents keep working for their owner: a pre-C1 agent has no
   rows, so the next spawn seeds the owner.

## Deliberate omissions

- **The optional "I only take requests from my owner" reply** (plan:
  "Optionally the agent replies once per peer per hour"). Skipped: it
  publishes traffic that other agents' unauthorized-mention paths would
  see, and two such agents could trade hourly replies forever. The attempt
  is logged at `info` instead. Trivial to add later behind a per-agent flag
  if the operator wants the social signal.
- **No name→being resolution** for `/agent allow` (see above).
- **Presence/DM routing untouched** — `sender` semantics unchanged, so
  `handle_presence`, mesh dialing and DM keying behave exactly as before
  (the plan's explicit requirement).

## Observed while working here (NOT changed)

- `Database::get_or_create_machine_identity` does
  `SELECT peer_id, secret_key FROM machines LIMIT 1` with no `ORDER BY`.
  Every locally spawned agent inserts another row into `machines`, so the
  row an account adopts on next start is only *incidentally* the human's
  (SQLite rowid order). If it ever picked an agent's row, the app would run
  as that agent. Worth an explicit `WHERE machine_name = 'default'` or
  `ORDER BY rowid LIMIT 1` — flagged, not fixed (out of C1's scope).
- `db.load_being()` is `SELECT … FROM beings LIMIT 1`: the same ordering
  assumption, and it would seed an agent as "the owner" once agents exist.
  C1 therefore added `owner_being_id()` and uses that; the other
  `load_being()` callers (TUI/CLI/FFI startup, before any agent exists)
  are unchanged.
