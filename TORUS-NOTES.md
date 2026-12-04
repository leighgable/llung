# torus gridworld — fix & wiring notes

The `torus` sandboxed tool now works end-to-end. Branch `refactor`.
**agent: 253 tests pass; workspace: 569 pass / 0 fail.**

## What was broken

1. **rand API drift.** `torus.rs` was generated against rand ≤0.8
   (`rng.gen()`, `rng.gen_range()`). The crate uses **rand 0.10**, where
   those are `rng.random()` / `rng.random_range()` on the **`RngExt`**
   trait (not `Rng`). Fixed the import (`Rng` → `RngExt`) and all 10 call
   sites. `SeedableRng::seed_from_u64` and `StdRng` are unchanged.
2. **No interpreter existed.** `repl.rs` pointed `torus` at a `torus-repl`
   binary that is nowhere in the repo or flake, and `TorusWorld` was never
   used. `grid` was a placeholder plain-`python3` config. So neither
   interpreter could start.

## Design chosen

The repl architecture runs a real interpreter binary in bubblewrap with
a sentinel protocol. chibi-scheme has no "load a file then stay
interactive" flag (`-e` evaluates and exits). So `torus` is a
**chibi-scheme session preloaded with a generated Scheme gridworld**:

```
sh -c '{ printf "%s\n" "$1"; cat; } | chibi-scheme'  sh  "<prelude>"
```

`printf` emits the prelude, `cat` appends the agent's piped stdin, both
feed chibi — which loads the world then stays interactive. The prelude
rides in as `$1` (one argv element, so the Scheme text is never
re-parsed by the shell). `sh`/`cat`/`printf` are in the baseline runtime
closure; only `chibi-scheme` is bound. **No new binary, no flake change.**

- `torus.rs` is the world GENERATOR (its rand-based obstacle generation
  is reused) plus a reference model. `TorusWorld::scheme_tiles()` renders
  the tiles as Scheme constructor expressions (verifier lambdas evaluate
  to real procedures; sample/sequence data stays quoted).
  `torus_prelude(w,h,seed,density)` = world data + `TORUS_RUNTIME`.
- `TORUS_RUNTIME` (chibi-scheme) is the live, sandboxed game: a single
  agent (id 0) on a toroidal grid with a 5×5 egocentric POV and three
  obstacle kinds, all solved with s-expressions:
  - `(look)` → 5×5 perception; `(status)`; `(help)`
  - `(move dir)` — 8 directions, toroidal wrap, blocked by unsolved
    obstacles (returns the challenge), costs budget
  - `(solve dir expr)` — gate: `expr` is a procedure the gate's verifier
    tests; rift: `expr` is a procedure applied to the input list, result
    must `equal?` the goal; well: `expr` is a value the predicate tests
  - `(emit expr)` / `(write-tile expr)` — stigmergy; `(tick)` — regen
    wells, tick gate cooldowns
  - Direction names (`east`, `north`, …) are bound to their symbols so
    `(move east)` and `(move 'east)` both work.
- Config knobs (env): `LLUNG_TORUS_SEED` (reproducible worlds; tests pin
  it), `LLUNG_TORUS_SIZE` (2..64, default 8), `LLUNG_TORUS_DENSITY`
  (0..0.9, default 0.18).

## repl.rs / tools.rs changes

- `Interp::Grid` removed; **`grid` is now an alias for `torus`** (the
  gridworld IS the torus). The placeholder python `grid` config is gone.
- `Interp::Torus` config builds the sh-wrapper above; deps reduced to
  `["chibi-scheme"]`; `config_default_session` recognizes the wrapper →
  session name `torus`.
- The `repl` tool schema/description/usage now list `torus` and explain
  the gridworld commands, so the model knows it exists.

## Tests

- `torus.rs` (6): per-seed determinism, empty-world rendering, prelude
  carries world+runtime, obstacle verifier lambdas render, toroidal
  distance/wrap, scheme-string escaping.
- `repl.rs` (1): `torus_gridworld_navigates_and_persists_when_available`
  — a REAL bubblewrap + chibi-scheme session (empty world via density 0):
  status at origin, move east, toroidal wrap west, state persists across
  calls, `(look)` renders. Skips when bwrap/chibi absent (same pattern as
  the other repl tests).
- Gate/rift/well solving verified directly against chibi-scheme during
  development (solve gate with `(lambda (a b) (+ a (* 2 b)))`, rift with
  `(lambda (input) (reverse input))`, well with `24` → +120 budget).

## Notes / housekeeping

- The earlier session stashed this file as `stash@{0}: external WIP:
  torus.rs` (the broken version). The working tree now holds the FIXED
  file; that stash is the old broken copy and can be dropped
  (`git stash drop`) once you're happy — left in place for you to decide.
- `sandbox/mod.rs` carries your `pub mod torus;` registration (kept).
- The Rust `TorusWorld` mutation/perception methods (emit_signal,
  render_perception_sexp, advance_tick, multi-agent broadcasts, helper
  attribution) remain as a tested reference model; the live sandboxed
  game is the Scheme runtime (single agent). The multi-agent stigmergy
  helpers are not exposed to the single-agent REPL yet — a follow-up if
  you want multi-agent worlds.
