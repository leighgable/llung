# A2–A4 notes — Seatbelt backend, process lifecycle, resource limits

Implements `APPLE-PLATFORMS-PLAN.md` §A2, §A3, §A4 on macOS 26.7 (M3 Max),
from the S1/S2/S4 spike results in that file. Also contains the part of A5
(runtime resolution without Nix) that the backend cannot run without.

## Layout (`crates/agent/src/sandbox/`)

| File | Role |
|---|---|
| `seatbelt.rs` | policy → SBPL profile + `sandbox-exec` argv; `run`, `spawn_piped` |
| `groups.rs` (new) | process-group registry, watchdog thread, freeze-then-kill, temp dirs, stale sweep |
| `closure.rs` | macOS Fallback binds/PATH, `symlink_chain`, `install_root`, `interpreter_venvs` |
| `spec.rs` | `bind_binary_at` binds host binaries on macOS; venv protection in `baseline` |
| `process.rs` | `SandboxOutput::killed_by_limit` |
| `mod.rs` | `shutdown()`, startup sweep in `warm_up()`, `backend_missing()` for tests |

Callers: `bash.rs` and `pdf.rs` report `killed_by_limit`; `repl.rs` kills
sessions through `groups::kill_group` on macOS. TUI, CLI and the FFI actor
call `agent::sandbox::shutdown()` on exit.

## What the backend does

- **Profile.** Fixed base (the S2 allowlist plus `/usr/share/terminfo`,
  which `python -i` reads) followed by one rule set per bind, then
  `(deny network*)`. Paths are `-D` parameters; the text depends only on
  the number, kind and order of the rules (golden test).
- **Bind semantics match bwrap.** Rules are emitted parent before child,
  equal depth in policy order. A read-only bind emits an allow-read and a
  deny-write, so a read-only path inside a writable one stays read-only,
  and a later writable bind of the same path wins.
- **Paths.** Every bind is resolved; each symlink crossed gets a metadata
  rule, each ancestor directory gets a metadata rule. A remapped bind
  (src ≠ dest), a missing bind source, or a GPU policy is an error.
- **Environment.** Cleared; only the policy's variables, with `HOME` and
  `TMPDIR` pointing at a private 0700 directory under the system temp
  dir, and `USER`/`LOGNAME` set to `sandbox`.
- **Lifetime.** Every child leads its own process group and is
  registered. `run` kills the group on timeout and when the command
  exits. Sessions are released by the watchdog when their leader exits.
  `shutdown()` kills every registered group.
- **Limits.** A watchdog thread samples each group every 100 ms: summed
  physical footprint against `memory_max`, live process count against 64
  (runs) or 256 (sessions). Kills are SIGSTOP until the size is stable,
  then SIGKILL. `RLIMIT_NPROC` is set to the user's process count + 2048
  (capped below `kern.maxprocperuid`); runs also get `RLIMIT_CPU` =
  timeout × cores. `RLIMIT_AS` is never set.
- **Cleanup after a crash.** Temp dirs are named with the app's pid and
  start time; a record file next to each holds the group leader and its
  start time. The first `warm_up()` of a later instance removes dirs
  whose owner is gone and kills a recorded group only if its leader is
  still the same process.

## Decisions and deviations (flagged for review)

1. **Detached runs outlive the session and the app (A3).** A child that
   starts its own session (`cli.py launch`) leaves the process group: it
   is not counted by the watchdog and not killed with the session or at
   shutdown. On Linux the pid namespace kills it with the session. It
   remains inside its Seatbelt sandbox. `cli.py status` already reports
   RUNNING/DEAD correctly on macOS (checked: a dead pid gives ESRCH, a
   live one outside the sandbox gives EPERM). `cli.py stop` from a
   different session fails with EPERM, because signals are limited to the
   same sandbox; C6's `StopRun` will hit this.
2. **Runtime without Nix (part of A5).** Fallback binds Homebrew's
   `Cellar`, `opt`, `lib`, `bin`, `share`, `Frameworks` (not `etc`, `var`)
   and the Command Line Tools; PATH is `<CLT>/usr/bin:/usr/bin:/bin`. A
   host binary named to `bind_binary` gets its symlink chain bound, widened
   to a whole installation only for a venv, a conda env or a framework
   version, and its directory goes first on PATH. `Runtime::Bundle` is
   not done. Every tool output carries the degraded note.
3. **The interpreter comes from the PATH the app was started with.** With
   no venv on PATH, `python3` is Apple's `/usr/bin` shim, which fails in
   the sandbox. GUI builds need a stored setting (A5/A7).
4. **Venvs are read-only in every sandbox**, including a writable
   workspace that contains them: `baseline` binds any venv that provides
   `python3`, `torch-python` or `cad-python` on PATH.
5. **`killed_by_limit: Option<String>`** instead of the plan's
   `memory_killed: bool`: the process cap needs reporting too.
6. **`run` reads output for at most 250 ms after the command exits.** A
   process outside the group can hold the pipes open. Seen once in about
   18 parallel test runs as a 10 s stall of `echo hello`; the suspected
   cause is macOS creating pipes without an atomic close-on-exec, so a
   concurrently spawned long-lived child inherits them. Not reproduced
   in 14 runs before the change or 12 after; the deterministic test uses
   a child that starts its own session.
7. **The fork-bomb test is `#[ignore]`.** The default suite uses a bounded
   storm of 150 sleepers. The real bomb was contained once by the S4
   prototype (freeze-then-kill); the ignored test has not been run.
8. **Session watchdog limits are new behaviour**, not parity: Linux
   sessions have no process cap.

## Verification (macOS)

- `cargo test -p agent`: 282 passed, 0 failed, 3 ignored. This now
  includes the bash-tool, orchestrator and REPL-session tests that
  skipped on macOS before (they looked for `bwrap`).
- New tests: `sandbox::seatbelt` 22 (rendering goldens; read, write,
  network and environment confinement; ro-in-rw and rw-in-ro; timeout and
  leftover group kills; memory and process limits; piped session),
  `sandbox::groups` 8, `sandbox::closure` 2.
- Live check through `bash::run` and `repl::run` with
  `.venv/python-tool` first on PATH: Python 3.14.10 with numpy, state
  persists across calls, `$HOME`, the model server and the venv are
  unreachable or unwritable, the startup sweep removed 29 stale dirs.
- `cargo test --workspace`: all green except
  `relay::image_store::tests::put_get_round_trip_and_validation`, which
  fails intermittently ("attempt to write a readonly database") and is
  untouched by this work.

## NOT verified

- **Linux.** Nothing was compiled or run on Linux. The Linux code paths
  are unchanged by construction (`cfg(target_os = "macos")` around every
  new branch; Fallback strings moved into `closure.rs` verbatim), but the
  bwrap golden tests have not been re-run.
- GPU (S3), `Runtime::Bundle`, Nix on Darwin.
- The TUI end to end: an agent actually calling the tools.
- Other macOS versions.

## Observed, not changed

- On Linux the sandboxed child inherits the app's whole environment
  (bwrap gets `--setenv` only, no `--clearenv`), including any
  `LLUNG_<PROVIDER>_API_KEY` set in the shell. The macOS backend clears
  the environment.
- `tui/src/app.rs` still carries the systemd-scope repaint logic on macOS
  (A4's last bullet); it is inert there.
