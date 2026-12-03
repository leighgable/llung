# B2 notes — CLI on `llung-client`

Implements `APPLE-PLATFORMS-PLAN.md` §B2. Branch `refactor`.
Builds on B1 (`B1-CLIENT-EXTRACTION.md`, `B1-NOTES.md`).

## What landed

**1. Shared input dispatcher in the core** — `llung-client/src/input.rs`
- `ClientCore::handle_input(line, db)` → runs a `/command` or sends a
  chat message (`send_text`). This is the plan's `Client::parse_input`.
- `ClientCore::handle_command(cmd, db) -> Result<Option<FrontendAction>>`
  holds the whole slash-command table. All logic and all strings live
  here now; frontends only render.
- `FrontendAction` = the arms a core cannot perform:
  `Quit`, `ToggleSidebar{mode}`, `Theme{args}`, `Branch{args}`,
  `KeyEntry{provider}`, `RunPlot{call_id, arguments}`. Both are
  `Serialize` so `--json` frontends can log them.
- `ClientCore::restore_all_agents(db)` — headless startup: restores
  EVERY remembered spawn, not only the ones with watches/inbox like the
  TUI's `resume_agents`.
- `/attach` argument parsing moved from the TUI arm into
  `parse_attach_args` (plan slice 5 allowed either) so the CLI shares
  it; unit-tested for all four forms.
- `ClientEvent` + `ViewDisposition` now derive `serde::Serialize`
  (needed by `--json`; additive).

**2. TUI migrated onto the dispatcher** — `tui/src/app.rs`
`App::handle_command` shrank from ~300 lines to a ~35-line
`FrontendAction` handler + `drain_client_events`. `/plot`'s panel work
moved to `App::run_plot_panel` (pending → run → response, same order).
String fidelity verified against the pre-B1 baseline (`47cc7ff`):
`usage: /join #<topic>`, `Switched to #{topic}`,
`Unknown command '{name}' — try /help`, the `/agent` subcommand hint,
all `/attach` strings, the `/key set` masked-entry notice (incl. its
line continuation), `/tools`, `/help`, grant/places/status lines —
all byte-identical.

**3. New CLI** — `crates/cli/src/main.rs` (rewritten, 129 → ~640 lines
incl. tests)
```
llung-cli                     interactive line mode (chat REPL)
llung-cli --headless          no TTY; hosts remembered agents
llung-cli --json              JSON-lines events on stdout, human text on stderr
llung-cli --grant <effect>    standing grant at startup (repeatable)
llung-cli --topic <name>      start topic (default: introductions)
llung-cli key set|get|delete|list [provider]     (kept)
```
Binary renamed `cli` → `llung-cli` via `[[bin]]` (package name stays
`cli`, so `-p cli` and the workspace are untouched): its own help text
already said `llung-cli key set kimi`, and nothing in `flake.nix` or
`scripts/` referenced the old binary name. Usage errors now print the
help to stderr unescaped and exit 2 (a `Box<dyn Error>` Debug print
showed them as one line of `\n` escapes).
- One `tokio::select!` loop: stdin lines, network events, agent
  streams, permission prompts, relay image results, a 500 ms tick
  (`expire_permission`), Ctrl+C. Same wiring the TUI uses; the core
  owns the state.
- Permission prompts: the pending prompt owns the next input line
  (mirrors the TUI's key interception). `y|Y|yes|once` → Once,
  `always|standing` → Standing (only when the tier allows it),
  `n|N|no|deny|""` → Deny, anything else → a "answer the prompt first"
  line. Expiry is handled by the tick → `expire_permission`.
- **Headless permission policy:** standing grants (restored from the DB
  or given with `--grant`) are the only approval path; anything else is
  denied immediately with an explicit line telling the operator what to
  pre-grant. Remote forwarding to owner devices is C6 — not built, so
  the safe default (deny, matching C6's "expiry = Deny") applies.
  Rule 6 of the plan holds: nothing runs unsandboxed or ungranted.
- Rendering: `Notice` → line; `MessageStored{Render}` → one line per
  message (`alice: hi`, `[system] …`, `[tool] …`, `[tool error] …`,
  media as `[Image <cid>] caption`, `Notes` skipped);
  `HistoryMerged` → `[history] N message(s) synced`; `DirectMessage` →
  `[DM] name: text`; `Repaint`/`StatusDirty`/`ImageCached`/
  `PeerRenamed` → nothing (presentation-only).
- `--json` emits `{"type":"event","event":<ClientEvent>}` plus
  `stream` / `topic` / `permission_request` / `permission_answered` /
  `permission_denied_headless` records. stdout is pure JSON; the banner
  and prompts go to stderr. Logs → stderr (`RUST_LOG`, default `warn`).
- stdin EOF (piped input) switches to headless behaviour instead of
  spinning: keeps hosting, stops reading.
- `/key set <provider>` in the CLI: no masked input exists here, so the
  NEXT stdin line is the secret (same interception pattern as a
  permission prompt) and the prompt warns that it echoes. It must not
  read stdin directly — a blocking `std::io::stdin` read would race the
  async `BufReader` buffer and could swallow or hang the line.
  `llung-cli key set <provider>` (piped) stays the recommended path.
- Dropped the old direct `LlungApp`/`PublishMessage` code and the
  `libp2p` + `dirs` deps; added `llung-client`, `agent`, `serde_json`,
  `tracing`, `tracing-subscriber`.

## Verification

- `cargo test --workspace`: all green (cli 4 new tests, client 31,
  tui 122; 0 failures, 2 pre-existing ignores).
- `cargo check --workspace`: 0 errors. `cargo clippy -p cli`: clean.
- Smoke runs (temp `LLUNG_DATA_DIR`):
  - `--help`; `--headless` with no account → clear error, exit 1.
  - interactive: registration → `/help`, `/tools`, `/places`,
    `/grant list`, `/status`, `/join #lab`, a message (renders once),
    `/branch` + `/theme` + `/peers` (report "TUI only"), `/quit`.
  - `--json`: `TopicJoined`, `Notice`, `MessageStored` records on
    stdout; banner on stderr.
  - `--headless --grant gpu:torch` with no agents → grant ignored with
    an explanation; Ctrl+C → "bye".
  - `/agent spawn scout backend=llamacpp` with no model server →
    backend-unreachable warning, spawn notice, `/status` = `scout: idle`,
    `/grant list` = `(no standing grants)`, `@scout hello` sends,
    `/stop` reports "not in a turn".

## Deviations / follow-ups (flagged for review)

1. **Cosmetic TUI change (3 lines).** The old `/attach` error arms
   pushed with an EMPTY sender name, so they rendered without the
   `system ` prefix every other system line has. Going through
   `notice()` unifies them: `system Usage: /attach <path> [caption]`,
   `system File not found: …`, `system Failed to attach: …`. Judged an
   improvement in consistency; revert by adding a nameless-notice event
   if the old look matters.
2. **`llung key list` now lists all `BackendKind::KEY_PROVIDERS`**
   (kimi, anthropic, github) instead of a hardcoded `["kimi",
   "anthropic"]` — it was stale, and now matches the in-app
   `/key list`. Behaviour change in a kept subcommand, intentional.
3. **No `agents.toml` yet.** The plan's B2 bullet mentions restoring
   agents "from config (C5)"; C5's `~/.config/llung/agents.toml` does
   not exist, so headless restores from the existing DB spawn records
   (`agent_spawn_save`), which already carry backend/model/thinking/
   topics, and standing grants come back with the agent identity.
   C5 adds the TOML + service units on top; `restore_all_agents` is the
   hook it should call.
4. **`/branch` and `/theme` are reported as unavailable in the CLI.**
   Branch navigation is TUI view state (B1 §8.2); messages are stored
   either way, so nothing is lost.
5. **Binary name** `cli` → `llung-cli` (see above) — flagged because it
   is user-visible; revert by deleting the `[[bin]]` stanza. Note the
   stale `target/debug/cli` from before the rename is NOT rebuilt: use
   `target/debug/llung-cli` (a stale binary silently runs old code).
7. **Test hygiene:** smoke-testing `/key set kimi` writes to the REAL
   login keyring (`store_api_key` replaces the item) and clobbered the
   developer's stored kimi key; it was deleted afterwards
   (`llung-cli key delete kimi` → `kimi: not set`) and must be re-added
   by hand. Future CLI smoke tests must not touch real providers — use
   a throwaway provider name or `LLUNG_DATA_DIR` + env overrides.
6. Clippy `manual_strip`-style warnings inside moved code
   (`commandimpls.rs`, `input.rs::parse_attach_args`) are the original
   code's, left verbatim per the B1 no-cleanup rule.
