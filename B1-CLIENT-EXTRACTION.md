# B1 Execution Plan — extract `llung-client` from `tui/src/app.rs`

Written by the planning pass for a **MID-tier executing model**. Every
architectural decision is already made below. Your job is mechanical
extraction, not design. If a step seems to require a decision that is
not written here, STOP and escalate (see §9).

Parent plan: `APPLE-PLATFORMS-PLAN.md` §B1. Read its "Guiding rules"
first. This document overrides the parent where they differ; the
differences are listed in §8.

---

## 1. Goal and non-goals

**Goal:** a new workspace crate `llung/crates/llung-client` that owns
all app logic currently in `tui/src/app.rs`, with **zero terminal/UI
dependencies**. The TUI becomes a renderer: it embeds the client,
forwards keys/commands, and renders the events the client emits.

**Acceptance for the whole of B1:**
- `cargo test -p llung-client -p tui` green after EVERY slice.
- `cargo check --workspace` green after every slice.
- `llung-client/Cargo.toml` contains no `ratatui`, `crossterm`, `taffy`,
  `unicode-width`, or `image` dependency.
- No behaviour change: same notices, same ordering, same rendering.
- The TUI manual smoke checklist (§7) passes at the end.

**Non-goals (do NOT do these in B1):**
- No async actor/task wrapper, no `Action` enum, no `Client::start /
  dispatch / snapshot` API. The client is an **embeddable state struct**
  (`ClientCore`) each frontend drives in its own loop. The channel/actor
  facade is B3's job (see §8).
- No `cfg(target_os = "ios")` gating yet. `agent` stays a plain
  dependency in B1; the iOS split happens in B3.
- No changes to the `agent` crate, `llung-core`, the DB schema, or the
  network protocol. If a move seems to require one, escalate.
- No renames, no "cleanups", no reformatting of moved code beyond what
  the compiler forces. Move code verbatim; keep doc comments.
- No new features, no fixing bugs you notice (note them in the commit
  message or a `B1-NOTES.md` instead).

---

## 2. Target architecture (fixed — do not redesign)

### 2.1 Embedding, not messaging

Today `tui::App::run` is one `tokio::select!` loop over terminal events,
network events, agent streams, permission requests, image results and a
tick. That loop **stays in the TUI**. What changes:

```
before:  App { all state }                     run loop calls self.handle_*
after:   App { core: ClientCore, UI state }    run loop calls self.core.handle_*
                                               then drains core.take_events()
```

`ClientCore` keeps the same method signatures it has today
(`&mut self`, `db: &Database` parameters). The DB connection stays
owned by `main.rs` and passed in, exactly as now. No ownership change.

### 2.2 The outbox (how logic talks to the UI)

`ClientCore` has one new field:

```rust
outbox: Vec<ClientEvent>,
```

Every place the moved code used to touch the UI, it pushes an event
instead. The TUI drains after each call:

```rust
// in tui/src/app.rs
fn drain_client_events(&mut self, db: &Database) {
    for ev in self.core.take_events() {
        match ev {
            ClientEvent::Notice(text) => {
                if self.screen == AppScreen::Chat { self.system(text); }
                else { self.pending_notices.push(text); }
            }
            ClientEvent::Repaint => self.repaint = true,
            ClientEvent::StatusDirty => { /* status_line lives in core; nothing to do */ }
            ClientEvent::MessageStored { msg, view } => {
                match view {
                    ViewDisposition::Render => {
                        self.chat_panel.remove_stream_line(&msg.id);
                        // attachments: decode thumbnail exactly where the old
                        // code did (send_attachment / render_message_line)
                        self.render_message_line(&msg, db);
                        self.view_ids.push(msg.id.clone());
                        self.retrim_window_if_needed(db);
                    }
                    ViewDisposition::OtherBranch => {
                        self.chat_panel.push("system".into(), "system".into(),
                            "new message on another branch — /branch tip for the newest".into(),
                            None, None);
                    }
                    ViewDisposition::OffTopic => {}
                }
            }
            ClientEvent::HistoryMerged { new_count } => {
                if new_count > 0 { self.render_topic_view(db); }
            }
            ClientEvent::ImageCached { .. } => {
                self.chat_panel.invalidate();
            }
            ClientEvent::PeerRenamed { being_id, name } => {
                self.chat_panel.update_peer_name(&being_id); // keep old args
            }
            ClientEvent::TopicJoined { .. } => self.render_topic_view(db),
            ClientEvent::DirectMessage { sender_id, name, text } => {
                self.chat_panel.push(sender_id, name, text, None, None);
            }
        }
    }
}
```

The exact enum (put in `llung-client/src/lib.rs`, adjust `PeerRenamed`
payload to whatever `chat_panel.update_peer_name` actually takes):

```rust
pub enum ClientEvent {
    Notice(String),
    Repaint,
    StatusDirty,
    MessageStored { msg: ChatMessage, view: ViewDisposition },
    HistoryMerged { new_count: usize },
    ImageCached { cid: String },
    PeerRenamed { being_id: String, name: String },
    TopicJoined { topic: String },
    DirectMessage { sender_id: String, name: String, text: String },
}
pub enum ViewDisposition { Render, OtherBranch, OffTopic }
```

**Rewrite rules (apply mechanically everywhere in moved code):**

| old call | new code |
|---|---|
| `self.system(text)` | `self.notice(text)` (helper: pushes `ClientEvent::Notice`) |
| `self.chat_panel.push("system".into(), "system".into(), text, None, None)` | `self.notice(text)` |
| `self.report_error(ctx, e)` | `self.notice(format!("{ctx}: {e}"))` — keep the exact format string |
| `self.repaint = true` | `self.outbox.push(ClientEvent::Repaint)` |
| `self.update_status_line(db)` | stays a core method (see §2.4); no event needed |
| `self.render_topic_view(db)` inside moved code | `self.outbox.push(ClientEvent::TopicJoined { topic })` |
| `self.chat_panel.invalidate()` | `ClientEvent::ImageCached` or a `Notice`-free invalidation — see slice notes |

**Ordering rule (critical):** events must be emitted in the same order
as the old side effects ran. `render_topic_view` REBUILDS the panel and
drops transient system lines, so a `Notice` emitted before a
`TopicJoined` in the same drain would be wiped where the old code kept
it. When the old code did `join → render → notify`, emit
`TopicJoined` first, `Notice` second. When the old code rendered
AFTER pushing a notice, check `render_topic_view`/`render_window`
behaviour and preserve the visible result; if unsure, escalate.

### 2.3 State split (fixed — every field accounted for)

Move into `ClientCore` (same names, same types unless noted):

- `config`, `machine`, `cmd_tx`, `my_name`, `peer_id`, `self_being_id`
- `chats`, `current_topic`
- `known_peers` — **type change**, see below
- `agent_cmd_txs`, `agent_grant_txs`, `agent_status`
- `pending_perm`, `perm_queue`
- `dialed_self_addrs`, `mesh_dialed`, `pending_image_fetches`
- `image_result_tx`, `image_result_rx`
- `branch_cursors`, `dag` (+ `ensure_dag`, `dag_insert`, `dag_has`)
- `stream_tx`, `perm_tx`
- `status_line` (+ `update_status_line`, `agents_status`,
  `update_status_line_pending`)
- new: `outbox`

Stay in `tui::App`:

- `terminal`, `taffy_ui`, `theme`, `theme_selection`, `theme_watch`,
  `settings`, `pending_notices`, `screen`, `chat_panel`, `registration`,
  `input_text`, `input`, `last_size`, `sidebar_mode`, `peers`, `media`,
  `key_entry`, `repaint`, `completion`, `completion_dismissed_for`,
  `view_ids`, `view_start`
- new: `avatars: HashMap<String, crate::avatar::AvatarThumbnail>` —
  the thumbnail cache extracted out of `PeerInfo` (below)
- `core: ClientCore`

**`PeerInfo` split.** Today `PeerInfo { name, avatar_cid, avatar,
enc_public_key }` mixes app state with a UI thumbnail. Split:

```rust
// llung-client
pub struct PeerRecord {
    pub name: String,
    pub avatar_cid: Option<String>,
    pub enc_public_key: Option<[u8; 32]>,
}
// tui keeps: avatars: HashMap<String, AvatarThumbnail>  (key = same id)
```

Every `info.avatar.clone()` in code that STAYS in the TUI becomes
`self.avatars.get(id).cloned()`. Every `info.avatar` in code that MOVES
is dropped (the moved code never rendered; it only passed thumbnails
through — the TUI now looks them up itself). `load_missing_avatars`
stays in the TUI and fills `self.avatars` (read `avatar_cid` via
`self.core.known_peers`).

**Accessors.** Make the moved fields `pub` on `ClientCore` (simplest,
and this is an internal workspace crate). The TUI reads
`self.core.current_topic`, `self.core.known_peers`, etc. directly.
Do not build getter methods.

### 2.4 What stays in the TUI even though it looks like logic

- `handle_agent_stream` — pure panel manipulation. It reads
  `self.core.current_topic` and `self.avatars` instead of old fields.
  The stream channel (`stream_rx`) stays consumed by the TUI loop;
  `stream_tx` lives in core (cloned into spawned agents).
- `render_topic_view`, `render_window`, `load_older`,
  `retrim_window_if_needed`, `render_message_line` — view
  materialization. They read `self.core.dag` / `self.core.branch_cursors`
  via the pub fields. `ensure_dag` is called on core.
- `handle_branch_command`, `branch_move` — **deliberately deferred**
  (see §8). They stay in the TUI, mutating `self.core.branch_cursors`.
  Note: `handle_branch_command` loads a FRESH `db.load_dag()` — keep
  that, do not "optimize" it to the cached DAG.
- `handle_chat_key`, `handle_key_entry`, completion handling,
  `draw`, `render_*_buf`, `toggle_sidebar`, theme code, registration
  flow, `quit_cleanly` (restores the terminal — the client must never
  exit the process).
- The `run` loop itself, including the `perm_rx` / `stream_rx` /
  `image_result_rx` / tick arms — they now call core methods and drain.

---

## 3. Crate scaffold (do this first, part of slice 0)

`llung/crates/llung-client/Cargo.toml`:

```toml
[package]
name = "llung-client"
version = "0.1.0"
edition = "2024"

[dependencies]
llung-core = { path = "../llung-core" }
agent = { path = "../agent" }
tokio.workspace = true
libp2p.workspace = true
futures.workspace = true
serde.workspace = true
serde_json.workspace = true
tracing = "0.1.44"
chrono = "0.4.45"
uuid = "1.26.1"
rand = "0.10.3"
rand_core = "0.10.1"
shellexpand = "3.1.2"
```

Add `"crates/llung-client"` to the workspace members in
`llung/Cargo.toml`, and `llung-client = { path = "../llung-client" }` to
`tui/Cargo.toml`. Module layout (grow it slice by slice):

```
llung-client/src/
  lib.rs        ClientCore, ClientEvent, ViewDisposition, PeerRecord, notice/take_events
  commands.rs   parse_key_command, parse_places_command, parse_grant_command,
                parse_invite_args, KeyCommand, GrantCommand, random_hex_key,
                help_text, format_tool_listing
  paths.rs      is_cwd_relative, absolutize_cwd, normalize_plot_path,
                expand_file_mentions, expand_one_mention, csv_file_desc
  util.rs       human_len, compressed_view_bytes, tier_label, should_dial_for_mesh
  spawn.rs      SpawnSpec, stored_spawn   (agents land here in slice 4)
```

Line numbers below are **hints from the pre-refactor file** — locate
symbols by name, they will drift.

---

## 4. Slices

Commit after each slice. Message: `B1 slice N: <what moved>`.
Run `cargo test -p llung-client -p tui && cargo check --workspace`
before every commit. If a test fails, fix the move — never change the
test's assertions (moving a test file is fine; editing its expectations
is not, unless the only change is `App::format_tool_listing` →
`llung_client::commands::format_tool_listing` style path fixes).

### Slice 0 — scaffold + pure helpers (~400 lines, zero risk)

Move, verbatim, with their tests:

| symbol (app.rs hint) | destination |
|---|---|
| `SpawnSpec` (15), `stored_spawn` (23) | `spawn.rs` |
| `GrantCommand` (3446), `KeyCommand` (3465) | `commands.rs` |
| `parse_key_command` (3486), `parse_places_command` (3518), `parse_grant_command` (3561), `parse_invite_args` (3704), `random_hex_key` (3754) | `commands.rs` |
| `tier_label` (3610), `should_dial_for_mesh` (3599), `human_len` (3688), `compressed_view_bytes` (3679) | `util.rs` |
| `normalize_plot_path` (3626), `expand_file_mentions` (3634), `expand_one_mention` (3638), `csv_file_desc` (3662) | `paths.rs` |
| `is_cwd_relative` (completion.rs:291), `absolutize_cwd` (completion.rs:298) | `paths.rs` — **needed by the mention/plot helpers**; `tui/src/completion.rs` re-imports them from `llung_client::paths` |
| `App::format_tool_listing` (3192), `App::help_text` (3224) | `commands.rs` as free functions |

Tests that move with them (from `app.rs` `mod tests`):
`key_command_parsing`, `grant_command_parsing`,
`mesh_dialing_is_directional_capped_and_deduped`,
`tier_labels_describe_effect_classes`, `parse_invite_basic`,
`parse_invite_with_display_name`, `parse_invite_defaults_to_current_topic`,
`parse_invite_requires_args`, `parse_invite_requires_peers_and_topic`,
`random_key_is_64_hex_chars`, `plot_paths_accept_mentions_and_tilde`,
`file_mentions_expand_with_csv_shape`, `human_len_scales`,
`tools_listing_shows_every_tool_then_details`.

In the TUI, replace each moved item with a `use llung_client::…`.
The `/tools` and `/help` arms call the free functions.

**Watch out:** `parse_places_command` returns `agent::places::Change` —
fine, `agent` is a dependency. `compressed_view_bytes` uses
`futures::executor::block_on` — keep it synchronous, do not make it
async.

### Slice 1 — `ClientCore` struct + identity/network startup

1. Create `ClientCore` in `lib.rs` with the fields listed in §2.3
   (move the field declarations and their doc comments out of `App`).
   Add `outbox`, `notice()`, `take_events()`.
2. `App` gets `core: ClientCore`; `App::new` builds it (the channel
   creation for `image_result_tx/rx` moves into `ClientCore::new`).
3. Rewrite every remaining `self.<moved-field>` in app.rs to
   `self.core.<moved-field>`. This is the bulk of the slice — do it
   field by field, compiling between fields.
4. Move methods: `setup_identity` (553) — minus the
   `self.chat_panel = ChatPanel::new(...)` line, which stays at the TUI
   call sites; `start_network` (609) — the DNS warning becomes
   `self.notice(...)` (the TUI buffers notices until the Chat screen,
   §2.2, preserving the old `pending_notices` behaviour);
   `join_topic` (628) — no event (call sites render explicitly, as
   today); `dial_addr` (1918); `resolve_peer` (570); `resolve_name`
   (2169).
5. Move the DAG helpers: `ensure_dag` (297), `dag_insert` (307),
   `dag_has` (316), and `update_status_line` (366) + `status_line`.
   TUI `draw` reads `self.core.status_line`.
6. Split `PeerInfo` → `PeerRecord` + TUI `avatars` map (§2.3). Fix
   `load_missing_avatars` (957) and every thumbnail read.

**Watch out:** `setup_identity` is called from two places in `run`
(startup + registration); both must still re-create the `ChatPanel`.
`update_status_line` calls `compressed_view_bytes` (moved in slice 0).

### Slice 2 — presence, dialing, image pipeline

Move: `handle_presence` (1860) — the
`chat_panel.update_peer_name` call becomes `ClientEvent::PeerRenamed`;
the `is_own_device` dialing logic and mesh dialing move unchanged
(`should_dial_for_mesh` already moved).
`fetch_image_from_relays` (987), `handle_image_result` (3036),
`on_image_fetched` (1019) — the DB cache write moves; the panel
invalidation becomes `ClientEvent::ImageCached`.

The `image_result_rx` arm in `run` calls
`self.core.handle_image_result(db, cid, result)` then drains.

**Watch out:** keep the `is_own_device` check EXACTLY as it is
(self-asserted presence). C2 replaces it later; B1 must not change
security behaviour in either direction.

### Slice 3 — permissions

Move: `queue_permission` (1346), `promote_permission` (1352),
`expire_permission` (1386), `answer_permission` (1411),
`update_status_line_pending` (1400), `agents_status` (1368).

- The prompt text built in `promote_permission` becomes
  `self.notice(...)` — copy the format string character-for-character
  (emoji included).
- `answer_permission`'s `self.repaint = true` → `ClientEvent::Repaint`.
- `status_line.clear()` stays (core owns `status_line`).
- The TUI key handler's permission interception
  (`handle_chat_key`, ~1040) reads `self.core.pending_perm` and calls
  `self.core.answer_permission(...)`, then drains.
- The tick arm calls `self.core.expire_permission()` then drains.
- The `perm_rx` arm calls `self.core.queue_permission(req)` then drains.

**Watch out:** `PermissionRequest` contains a oneshot responder;
`expire_permission` checks `respond.is_closed()`. Move the whole logic,
do not re-implement expiry.

### Slice 4 — agents (the biggest single move)

Move into `spawn.rs` (or a new `agents.rs` if you prefer; keep
`SpawnSpec`/`stored_spawn` where slice 0 put them):

- `spawn_agent` (2389) — ~340 lines. Every
  `self.chat_panel.push("system", ...)` becomes `self.notice(...)` with
  the identical format string. The final `self.update_status_line(db)`
  stays a core call. Nothing else changes: backend choice, key loading,
  media lookup closure, compressor wiring, `AgentLoopContext::new`,
  `agent::spawn_agent_loop`, topic subscriptions, `agent_spawn_save`.
- `resume_agents` (3105), `stop_agents` (3051), `grant_list` (3128),
  `grant_change` (3157).
- `show_agent_status` (3083) becomes
  `pub fn agent_status_lines(&self) -> Vec<String>` returning the same
  lines it used to push (including the "no local agents" line); the TUI
  `/status` arm prints them via `self.system`.
- The `/agent spawn` parsing block inside `handle_command` (2773–2808)
  moves into a core method `spawn_from_command(db, name, terms)` that
  does the stored-spec merge exactly as today, then calls
  `spawn_agent`. The TUI arm parses `name`/`terms` and delegates.

**Watch out:**
- `spawn_agent` reads `self.stream_tx` / `self.perm_tx` — both are core
  fields now, initialized by the TUI `run` loop before any spawn
  (`self.core.stream_tx = Some(stream_tx)` etc., same place as today).
- The `media_lookup` closure opens a second `Database` connection —
  keep it verbatim.
- Do not touch the `GetListenAddrs`/`Dial` handshake block.

### Slice 5 — commands

Split `handle_command` (2726). The TUI keeps the dispatcher and these
arms unchanged (they are UI): `/quit`, `/peers`, `/chats`, `/media`,
`/theme`, `/branch`, `/join` (thin: parse, `self.core.join_topic`,
`self.render_topic_view`, `self.system("Switched…")`), `/help`,
`/tools`, `/key set` (masked entry stays; see below).

Core gets one method per remaining arm, bodies moved verbatim with the
rewrite rules:

| arm | core method |
|---|---|
| `/invite` | `handle_invite_command` (3349) — the trailing `self.render_topic_view(db)` becomes `TopicJoined` emitted BEFORE the "Invited …" notice (ordering rule §2.2) |
| `/agent` | slice 4's `spawn_from_command` |
| `/attach` | keep the path/caption parsing in the TUI arm OR move it — your choice, but `send_attachment` (3264) moves to core. The thumbnail decode (`decode_attachment` + `thumb_cache.insert`) STAYS in the TUI: emit `MessageStored { msg, view: Render }` and let the drain path decode (add the decode to the drain's Render arm for Media messages, mirroring the old insert) |
| `/plot` | split in two: `prepare_plot(args) -> Result<(call_id, arguments), String>` (parse + normalize + cid) and `run_plot(arguments) -> Result<String, String>` (the `agent::tools::run_tool_locally` call). The TUI arm pushes the pending `ToolBlock`, awaits `run_plot`, pushes the response block — same order as today |
| `/stop`, `/status` | slice 4 methods |
| `/grant` | `grant_pending_lines()` for the `Pending` arm (reads `pending_perm`/`perm_queue`, same strings); `List`/`Grant`/`Revoke` → slice 4 methods |
| `/places` etc. | `places_show` (1500) → returns `Vec<String>`; `places_change` (1519) moves (notices via outbox) |
| `/key list` | `key_list` (1487) → returns `Vec<String>` |
| `/key delete` | core `delete_key(provider)` (the `secrets::delete_api_key` call + result notices) |
| `/key set` (Enter path) | `handle_key_entry` (1438) STAYS in the TUI (masked buffer, echo); only the final `secrets::store_api_key` call + its result notices move to a core `store_key(provider, key)` |

**Watch out:** the unknown-command fallback stays in the TUI.
`SPAWN_USAGE` moves to core (used by spawn parsing) — re-export or
duplicate the const; do not change its text.

### Slice 6 — event reduction + send path (the delicate one)

Move:

- `handle_network_event` (1281) — the dispatcher.
- `handle_chat_message` (1646) — save, DAG insert, peer learning,
  image-fetch trigger, and the `extends_focus` computation move. The
  rendering tail becomes:
  - not current topic → `MessageStored { view: OffTopic }` (or nothing —
    match the old early-return),
  - `!extends_focus` → `MessageStored { view: OtherBranch }`,
  - else → `self.branch_cursors.insert(...)` (core, as today) THEN
    `MessageStored { view: Render }`.
  The TUI drain does `remove_stream_line` + `render_message_line` +
  `view_ids.push` + `retrim` (§2.2). `update_status_line` stays a core
  call at the same point in the sequence.
- `handle_raw_text` (1935) — same pattern, but note: the old code does
  NOT update `branch_cursors` here. Preserve that.
- `handle_direct_message` (2130) — decrypt + invite detection move;
  the DM text push becomes `ClientEvent::DirectMessage` with
  `name = format!("[DM] {}", self.resolve_name(&sender))` computed in
  core.
- `handle_invite` (2150) — `join_topic` + `TopicJoined` + notice,
  in the old visible order (render happened via the TUI call sites
  before; here emit `TopicJoined` then the notice).
- `HistoryReceived` arm — the merge loop moves; emit
  `HistoryMerged { new_count }`.
- `ImagePushed` arm — calls core `on_image_fetched`.
- The Enter-send block of `handle_chat_key` (1174–1252) → core
  `send_text(text, db)`: mention expansion, parent selection from
  `branch_cursors`, message build, save, DAG insert, publish, cursor
  update. Emit `MessageStored { view: Render }` — own messages always
  render (the old code never ran the `extends_focus` check on them).
  The TUI keeps: taking the input buffer, `input.submit()`, and the
  command-vs-text branch.

**Watch out:**
- `view_ids.push` happens in the TUI drain; `branch_cursors.insert`
  in core. Both must happen for the same message — the drain's Render
  arm is the only place `view_ids` grows for received messages.
- The old send path pushed the panel line BEFORE publishing; the drain
  runs after `send_text` returns (publish included). This is an
  ordering change of milliseconds with no visible effect (same frame),
  but do not reorder anything else.
- `handle_agent_stream` does NOT move (§2.4).

### Slice 7 — final audit + completion catalog split

1. Split `tui/src/completion.rs`: the data half (`Item`, `Completion`,
   `for_input`, `for_path_field`, and the spawn-option catalog) moves
   to `llung-client/src/completion.rs`; `render_picker` and anything
   touching `ratatui::Buffer`/`Theme` stays in the TUI. The path
   helpers already moved in slice 0. (If `for_input` turns out to
   reference TUI types beyond the catalog, leave the whole file and
   note it in `B1-NOTES.md` — this sub-step is optional, the rest of
   the slice is not.)
2. Dependency audit: `cargo tree -p llung-client` must show no
   ratatui/crossterm/taffy/image. Remove any unused deps from both
   crates' Cargo.toml.
3. `grep -n "chat_panel\|terminal\|ratatui\|crossterm" llung/crates/llung-client/src/`
   → zero hits.
4. `cargo clippy -p llung-client -p tui` — fix only warnings your
   moves introduced.
5. Run the manual smoke checklist (§7). Write `B1-NOTES.md`: anything
   you noticed but did not change, any deviation from this plan.

---

## 5. Test inventory (where everything ends up)

| test | ends in |
|---|---|
| `key_command_parsing`, `grant_command_parsing`, `parse_invite_*` (5), `random_key_is_64_hex_chars`, `mesh_dialing_*`, `tier_labels_*`, `plot_paths_*`, `file_mentions_*`, `human_len_scales`, `tools_listing_*` | `llung-client` (slice 0) |
| `input_box_has_two_borders_and_a_status_row`, `completion_popup_renders_title_and_selection` | `tui` (unchanged) |

The `landscape-tool` dev-dependency stays in `tui`. If a moved test
needs a helper that stayed behind, move the helper too — never
duplicate it.

## 6. Per-slice definition of done

1. `cargo test -p llung-client -p tui` green.
2. `cargo check --workspace` green.
3. No assertion edits (path fixes only).
4. Moved code is verbatim modulo the rewrite rules (§2.2) and
   `self.` → `self.core.` adjustments at call sites.
5. Commit.

## 7. Manual smoke checklist (after slices 4, 6, 7)

Run `cargo run -p tui` in the nix devshell:

1. Fresh account registration works; chat screen appears.
2. `/help`, `/tools`, `/tools artist` print the same text as before.
3. `/agent spawn scout backend=llamacpp` with no model server running:
   the "unreachable" warning appears, the agent is listed in `/status`.
   (Set `LLUNG_COMPRESSOR=rules` to avoid SmolVLM warnings.)
4. Send a message; it renders once (not twice), scrolls, `/branch 2`
   then a reply forks, `/branch tip` returns.
5. `@scout hi` with the dead backend: the failure notice appears; a
   permission prompt (if any) answers with y/n and the status row
   restores.
6. `/grant list`, `/grant pending`, `/places`, `/key list` work.
7. `/attach <some.png>` renders the image; `/plot <some.csv>` shows the
   pending spinner then the result.
8. Ctrl+L repaints; `/quit` restores the terminal cleanly.

If a model server IS available, also verify a real agent turn streams
and the final message replaces the preview.

## 8. Deliberate deviations from the parent plan (recorded, approved)

1. **No actor/`Action`/`snapshot` API in B1.** The parent's API sketch
   is delivered by B3 as a wrapper around `ClientCore`. Rationale:
   the embeddable struct preserves the single-loop architecture and
   makes every slice a verbatim move; an actor rewrite would be a
   behaviour-risky redesign, not an extraction.
2. **`handle_branch_command`/`branch_move` stay in the TUI** (focus
   state lives in core). They are view navigation interleaved with
   rendering; B4 extracts them when the Swift UI needs them.
3. **iOS cfg gating deferred to B3** (plain `agent` dependency in B1).
4. `status_line` computation moves to core (it is derived from the DAG
   and context budget, not from terminal geometry); the TUI only draws
   the string.

## 9. Escalation rules (STOP and ask the planning model)

- A move requires changing the `agent` crate, `llung-core`, or the DB.
- The borrow checker fights you for more than ~30 minutes on one
  slice — the seam is wrong, do not restructure around it.
- You cannot preserve the visible ordering of notices/renders (§2.2).
- A test fails and the fix would change its assertions.
- You find a security-relevant bug (e.g. in `is_own_device`). Note it,
  do not fix it in B1.
- Any temptation to add a feature, rename a public symbol, or "improve"
  moved code. Don't.
