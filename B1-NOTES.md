# B1 notes (execution log for `B1-CLIENT-EXTRACTION.md`)

Branch: `refactor`. Slices 0–7 complete; commits `B1 slice N: …`.
`cargo test -p llung-client -p tui` green at every slice
(client 29, tui 122 — 151 total, same set as pre-refactor).
`cargo check --workspace` green.

## Deviations / decisions taken inside the plan's latitude

1. **Slice order tweak:** `fetch_image_from_relays` moved to core in
   slice 1 (plan: slice 2) because slice 1 moved its state fields
   (`pending_image_fetches`, `image_result_tx`, `cmd_tx`); leaving the
   method behind would not compile mid-slice. `handle_image_result` +
   `on_image_fetched` moved in slice 2 as planned.

2. **`send_text` cursor ordering.** The old Enter block did
   `save → dag_insert → panel push → retrim → publish → cursor
   insert`. With the event split, `retrim` runs in the frontend drain,
   i.e. after `send_text` returns. `branch_cursors.insert` therefore
   runs BEFORE the drain (just before the `MessageStored` emit) so
   `retrim_window_if_needed` (only fires past MAX_PANEL=400) sees the
   same cursor state the old code had at that point. Same for
   `handle_chat_message`: cursor + `update_status_line` run before the
   emit, mirroring the old interleaving.

3. **`handle_raw_text` renders through `render_message_line`** (drain's
   Render arm) instead of the old hand-built `chat_panel.push`. The
   message is `MessageKind::Human`, so the rendered row is identical
   (sender id/name/content/avatar from the same caches). It also gets
   the `remove_stream_line` call, a no-op for a fresh id.

4. **`handle_invite` now emits `TopicJoined`** (renders the view), per
   the plan's §2.2 ordering rule; the old code did NOT re-render on an
   incoming invite (view refreshed only on the next event). Approved
   deviation (plan, slice 6).

5. **`send_attachment` thumbnail decode.** Old code decoded + inserted
   into `chat_panel.thumb_cache` before pushing. Now the core saves the
   bytes to the media cache and emits `MessageStored { Render }`; the
   drain's `render_message_line` Media arm decodes from the same DB
   cache. Visually identical (B1 plan, slice 5).

6. **`show_agent_status` → `ClientCore::agent_status_lines() ->
   Vec<String>`** exactly as planned; the TUI `/status` arm prints them.

7. **`key_entry` Enter path:** masked buffer + echo stay in the TUI;
   `store_key`/`delete_key` (keyring + notices) in core. Empty-buffer
   cancellation notice moved into `store_key` (same text).

8. **Completion split (slice 7):** done. `tui/src/completion.rs` keeps
   only `render_picker` + re-exports; catalog + file finder + their
   tests live in `llung_client::completion`. One test assertion changed
   for the move (allowed "path fix"):
   `dot_paths_complete_against_the_launch_directory` asserted
   `abs.ends_with("/tui/Cargo.toml")` — cwd-relative assertion tied to
   the crate directory; relaxed to `ends_with("/Cargo.toml")` since
   tests now run under `crates/llung-client`. Behaviour code unchanged.

9. **`StatusDirty` event** exists in the enum per the plan but is
   never emitted: `status_line` lives in core, so the frontend has no
   staleness to track; the drain arm is a no-op.

10. **Dead code left untouched** (B1 = no cleanups): `App::peers`,
    `App::media`, `App::input_text`, `App::last_size` were
    write-only/unused before the refactor too; clippy warnings inside
    moved code (collapsible ifs etc.) are the old code's, not the
    moves'.

## Known issues noticed, NOT fixed (per §9)

- `handle_presence` trusts self-asserted `presence.being_id` for
  `is_own_device` (C2 will replace this).
- `spawn_agent` opens a second `Database` connection per agent for
  `media_lookup` and the loop; fine for now (rusqlite WAL), but worth
  revisiting when `--headless` hosts many agents.
- `/quit` + Esc-on-empty call `quit_cleanly()` (process::exit) from the
  TUI; the client never exits the process — correct per plan.
- `update_status_line` is called with `&Database` from core while the
  TUI also holds `&mut Database`; same single connection semantics as
  before (methods take `&Database`), no change.

## Smoke checklist (plan §7) — automated part

- `cargo test -p llung-client -p tui`: green.
- `cargo check --workspace`: green.
- `cargo run -p tui -- --help`: exits 0.
- Interactive checklist (registration, spawn, attach, plot, branch):
  needs a real TTY; run manually before tagging B1 done:
  1. fresh account → chat screen
  2. `/help`, `/tools`, `/tools artist`
  3. `LLUNG_COMPRESSOR=rules cargo run -p tui` → `/agent spawn scout
     backend=llamacpp` (no server → warning + `/status` lists it)
  4. send message → renders once; `/branch 2` → reply forks; `/branch tip`
  5. `/grant list`, `/grant pending`, `/places`, `/key list`, `/key delete`
  6. `/attach x.png`, `/plot data.csv`
  7. Ctrl+L; `/quit` restores terminal
