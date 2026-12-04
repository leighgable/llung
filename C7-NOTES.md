# C7 notes — run monitoring (extend `watch`, no second watcher)

Implements `APPLE-PLATFORMS-PLAN.md` §C7. Branch `refactor`.
Builds on C5 (agents.toml host) and the existing `watch` machinery.
**Workspace: 588 tests pass / 0 fail.**

## Design (exactly the plan's shape)

One watcher, not two: everything rides the EXISTING `watch` tool
infrastructure — the 15 s `check_watches` poll, the `agent_watches`
persistence, the restart restore, the wake-turn queue. C7 adds:

1. **`Watch.notify: Option<NotifySpec>`** (`watch.rs`) — a notify-watch
   posts a templated run-finished line to its topic **without a model
   turn**. `notify_text()` reads ONLY the run directory's name and its
   `DONE`/`FAILED` sentinel (first/last line): "🏁 exp07 finished: DONE
   (exit 0)" / "🏁 exp07 finished: FAILED — killed by cli.py stop".
   Rust still knows nothing about training (RESEARCH-HARNESS-PLAN
   rule 1) — same sentinel format `monitor.py` already writes.
2. **`Watch.wake_turn: bool`** (serde-default `true`) — whether firing
   also enqueues the model turn. Legacy persisted watches deserialize
   to `true`: behavior unchanged. Notify-watches set it from the
   request (below).
3. **Auto-registration via a runs-dir drop file.** The sandbox can't
   call back into the orchestrator, so `cli.py launch` appends one
   JSONL line to `<runs>/.llung-watch-requests.jsonl`
   (`{run, dir, topic, agent, wake}`); `check_watches` →
   `poll_watch_requests` consumes the file every poll (even when no
   watches exist — the old early-return was removed), registers a
   notify-watch on `<dir>/DONE` + `<dir>/FAILED`, dedupes by run dir
   (idempotent), persists it like any watch, and joins the request's
   topic to the agent's topics. The agent never has to remember to
   call `watch`.
4. **Env plumbing**: the orchestrator records `LLUNG_TOPIC`,
   `LLUNG_AGENT`, `LLUNG_WAKE_ON_RUN_END` per agent at the start of
   every turn (a small mutex registry in `repl.rs`, keyed by being id —
   turns are serial per agent, so no races); `ReplSession::spawn`
   exports them into every repl/gpu sandbox. `cli.py new` snapshots
   topic/agent into `meta.json`; `cli.py launch` prefers `meta.json`
   (survives env changes between new and launch), falls back to env.
5. **`wake_on_run_end` opt-in**: `AgentConfig` field (default false) →
   exported as `LLUNG_WAKE_ON_RUN_END` → carried in the request line →
   stored as the watch's `wake_turn`. Settable via
   `/agent spawn … wake=on` and via `agents.toml`
   (`AgentEntry.wake_on_run_end`, merged as a `wake=on` term by
   `spawn_host_agents`; captured back by `--save`).

Wake flow in `check_watches`: publish the notice (notify text when
present, else the classic "⏰ woke up" line) as a System message hung
off the topic tip; enqueue the wake turn ONLY when `wake_turn`.
No-token notify always happens; the token-spending turn stays opt-in —
plan wording, implemented literally.

## Files

| File | Change |
|---|---|
| `agent/src/watch.rs` | `NotifySpec`, `Watch.notify`/`wake_turn` (+`default_wake_turn`), `notify_text()` |
| `agent/src/orchestrator.rs` | `poll_watch_requests` + `WatchRequest`, `WATCH_REQUESTS_FILE`, notify/wake_turn in the wake loop, per-turn `set_session_env` |
| `agent/src/sandbox/repl.rs` | session-env registry (`set_session_env`), applied in `ReplSession::spawn` (agent param added) |
| `agent/src/config.rs` | `AgentConfig.wake_on_run_end` |
| `llung-client/src/agents.rs` | `wake=on|off` spawn term; `--save` captures it; `spawn_host_agents` merges the TOML flag |
| `llung-client/src/host.rs` | `AgentEntry.wake_on_run_end` |
| `experiments/core/cli.py` | `new` writes `meta.json` (topic/agent/created); `launch` appends the watch request (best effort — a failure never fails the launch) |
| `deploy/agents.toml.example` | documents `wake_on_run_end` |

## Tests

- `watch.rs`: `notify_text_reads_only_the_sentinels` (DONE exit line,
  FAILED last-line wins over DONE, missing-sentinel fallback, None for
  plain watches); `legacy_watch_json_defaults_to_wake_turn_and_no_notify`
  (pre-C7 JSON round-trips with `wake_turn=true`).
- `orchestrator.rs`: `launch_requests_register_notify_watches` — two
  request lines (wake=false/true): file consumed, both watches
  registered + persisted, empty topic falls back to the agent's current
  one, request topic joined, re-poll idempotent; `DONE` → templated
  System post on the right topic with **zero model calls and an empty
  turn queue**; `FAILED` → templated post AND a queued WAKE-UP turn.
- `cli.py`: `_request_run_watch` smoke-run under the project's uv env —
  emitted JSONL matches the Rust `WatchRequest` shape exactly
  (`{"run","dir","topic","agent","wake"}`), meta.json preferred over
  env, `LLUNG_WAKE_ON_RUN_END=1` → `wake: true`.
- Full workspace: 588 pass / 0 fail; clippy clean on all touched code
  (remaining warnings are pre-existing, untouched).

## Deviations / notes

1. **No `mention` field in the template.** The plan's example ends with
   "— @owner"; the agent crate doesn't know the owner's display name,
   and a bare `@owner` string is decoration. The notify posts to the
   run's topic, which the owner watches. Trivial to add later via
   `NotifySpec` if wanted.
2. **Drop-file race (documented in code):** the request file is removed
   after reading; an append landing between read and remove is lost.
   Window is milliseconds, dedup makes reprocessing safe, the file is
   recreated by the next append, and the agent can always `watch`
   manually. Chosen over truncate/offset tracking for simplicity.
3. **`cli.py launch` registers the watch even when launched outside a
   sandbox** (env vars absent → topic "" → the agent's current topic at
   poll time; agent "" → fine, dedup/registration don't need it).
4. **experiments pytest suite not run here**: the freshly `uv sync`ed
   venv fails on `import numpy` (`libstdc++.so.6` missing — a nix/uv
   environment issue predating this change, unrelated to C7). The
   `_request_run_watch` smoke test above covers the C7 python delta;
   run `uv run pytest experiments/core/tests` inside the proper dev
   shell (uv2nix) to exercise `test_cli.py` fully. `uv.lock` untouched;
   the created `.venv` is gitignored.
5. `__pycache__` files are tracked in git in this repo and get dirty on
   any python run — restored, not committed (consider gitignoring them
   separately).

## Not covered (out of C7 scope)

- Plot delivery on the notify (RESEARCH-HARNESS-PLAN phase 2
  `show_image`): the wake turn (when enabled) is where the agent
  publishes the plot; the no-token notify intentionally sends text only.
- `RUNNING?` → `RUNNING`/`DEAD` platform-aware `cli.py status`
  improvement (plan A3 bullet) — separate task.
