# A1 notes — sandbox split into policy + backends

Implements `APPLE-PLATFORMS-PLAN.md` §A1. Branch `refactor`.
**Linux behaviour is unchanged** — verified two ways, see "Verification".

## New layout (`crates/agent/src/sandbox/`)

| File | Lines | Role |
|---|---|---|
| `spec.rs` | 311 | the POLICY: `Sandbox` + `Bind`/`BindKind`, builder methods, intent fields |
| `process.rs` | 224 | shared execution: `MAX_OUTPUT_BYTES`, `SandboxOutput`, `parse_size`, `spawn_and_wait` (timeout + output cap + optional RLIMIT_AS), `spawn_piped` |
| `bwrap.rs` | 577 | `#[cfg(target_os = "linux")]` — `argv()`, systemd-scope logic, `run`, `spawn_piped`, GPU char devices + the golden/smoke tests |
| `seatbelt.rs` | 46 | `#[cfg(target_os = "macos")]` — A1 **skeleton**: refuses loudly (A2 renders SBPL) |
| `mod.rs` | 65 | backend `cfg`s, `pub use spec::Sandbox` / `process::{SandboxOutput, MAX_OUTPUT_BYTES}`, `warm_up`, `compile_error!` for other OSes |
| `closure.rs`, `bash.rs`, `repl.rs`, `pdf.rs` | — | unchanged except one `use` line each |

Caller diff is exactly what the plan asked for:
`use crate::sandbox::bwrap::{MAX_OUTPUT_BYTES, Sandbox}` →
`use crate::sandbox::{MAX_OUTPUT_BYTES, Sandbox}` (bash.rs), and the
`Sandbox` import in repl.rs / pdf.rs. No caller logic touched.

## Decisions and deviations (flagged for review)

1. **`binds: Vec<Bind>` instead of the plan's flat `ro: Vec<PathBuf>` /
   `rw: Vec<PathBuf>`.** Bind ORDER is load-bearing on Linux: bwrap
   applies mounts in argv order and a later bind shadows an earlier one
   at the same path. Real callers depend on it — `bash.rs` and `repl.rs`
   declare a **read-only workspace** and then bind the runs dir (and
   `/rw` dirs) read-write, which can be the *same* path or a child of
   it. Two flat vectors would lose that order and could turn a writable
   runs dir read-only. `Bind { src, dest, kind }` is still intent, not
   mount syntax: flags, layering, `--dev`, `--proc`, `/dev/shm` and the
   systemd scope all stayed in `bwrap.rs`. New test
   `rw_bind_after_ro_workspace_of_the_same_path_stays_writable` pins it.
2. **Remapping is visible to backends.** `Sandbox::remapped_binds()`
   lists the `src != dest` binds so a non-mounting backend can refuse
   them (A2). The only current user is the repl test fixture that binds
   a fake interpreter at `/opt/fake-repl.sh` (it must escape the `/tmp`
   tmpfs), so nothing had to be rewritten to `src == dest`.
3. **`tmpfs: Vec<PathBuf>` → `tmp: bool`.** `baseline()` only ever
   pushed `/tmp`; the field now says "the child gets a fresh empty
   /tmp" and each backend decides how (tmpfs on Linux, a per-session
   0700 dir + `TMPDIR`/`HOME` on macOS, A2). `/dev/shm` was never in the
   list — it is bwrap rendering and stayed there.
4. **`MountKind::Dev` dropped.** Dead variant (GPU device nodes are
   rendered directly by `argv()`); clippy had been flagging it.
5. **`enable_gpu()` keeps its name and its Linux binds.** The driver
   dir / OpenCL / sysfs binds moved into a `#[cfg(target_os = "linux")]`
   helper *called from* `enable_gpu`, so they keep their exact position
   in the policy order (moving them into `argv()` would have reordered
   same-depth binds). macOS records only `gpu = true`; A2 appends the
   Metal sub-profile from spike S3. `OCL_ICD_VENDORS` and the char
   devices remain Linux-only.
6. **`create_dev` / `create_proc` kept in the policy, marked bwrap-only**
   (comment in `spec.rs`): the Seatbelt backend ignores them, per plan.
7. **`network: bool` recorded, always `false`, read by nobody yet**
   (`#[allow(dead_code)]` with a comment): both backends deny network
   unconditionally, and the field exists so a future backend cannot
   forget the invariant.
8. **`seatbelt.rs` is a refusal, not a passthrough.** `run` and
   `spawn_piped` return an error naming A2 and the `LLUNG_SANDBOX=off`
   escape hatch, so a macOS build can compile but can never execute a
   tool unsandboxed by default (plan rule 6). Its header lists exactly
   what A2–A5 add, including the `remapped_binds()` refusal.
9. **`compile_error!` on other OSes.** Previously `bwrap.rs` was
   unconditional, so any unix target compiled and failed at runtime with
   "is bubblewrap installed?". Now an unsupported target gets one clear
   message pointing at the backend pattern instead of ~40 missing-method
   errors. Linux/macOS unaffected.
10. **Spawn-error text preserved via a hint parameter.**
    `process::spawn_and_wait`/`spawn_piped` take `spawn_hint`; Linux
    passes the old string verbatim (`is bubblewrap installed? \`nix
    develop\` provides it`), so no user-visible message changed.

## Verification (Linux, the thing that must not break)

1. **Golden argv vector byte-identical.** Extracted the expected vector
   from `HEAD~`'s `bwrap.rs` and the new one programmatically: 27
   tokens, exact match. The test's *construction* changed
   (`sb.tmp = true`, `sb.binds.push(Bind{…})`), the expectation did not.
2. **Real baseline argv byte-identical.** Built a temporary
   `tests/zz_dump_argv.rs` that renders a realistic bash-tool policy
   (baseline + Nix closure binds + ro workspace + ro data dir + rw
   experiments subdir + rw runs + env + `memory_max` + `enable_gpu`) and
   ran it in (a) a `git worktree` of the pre-A1 commit and (b) the new
   tree: **428 tokens, `diff` empty**. Temp test and worktree removed.
3. `cargo test -p agent`: **239 passed, 0 failed, 2 ignored** — includes
   the real bwrap smokes (`smoke_echo_in_bwrap`,
   `smoke_readonly_workspace_blocks_writes`,
   `smoke_rw_subdir_writable_inside_ro_workspace`,
   `smoke_uv_and_git_run_in_the_sandbox`; bubblewrap 0.13.1 present, so
   they ran, not skipped) and the repl session tests (python, chibi,
   futhark).
4. `cargo test --workspace`: 31 suites ok, 0 failures.
5. `cargo clippy -p agent`: no new warnings (the two remaining
   `does not need to be mutable` in `process.rs` and the collapsible-if
   in `spec.rs`/`bwrap.rs` moved verbatim from `bwrap.rs`, where clippy
   already flagged them).
6. **macOS code path compile-checked from Linux:** temporarily flipped
   the `cfg` gates (`bwrap` off, `seatbelt` on for `target_os =
   "linux"`, `compile_error!` disabled) and ran `cargo check -p agent`
   and `cargo check -p agent --tests` → both clean, i.e. `seatbelt.rs`
   compiles and every caller type-checks against the stub. Gates
   restored afterwards (`cargo test -p agent` re-run green).

## Tests added / moved

- Moved with the code: `parse_size_units` → `process.rs`; all argv,
  scope and smoke tests stayed in `bwrap.rs`.
- New: `process::spawn_and_wait_captures_output_and_exit_code`,
  `process::spawn_and_wait_times_out_and_reports_it`,
  `process::spawn_and_wait_names_the_backend_in_spawn_errors`,
  `bwrap::rw_bind_after_ro_workspace_of_the_same_path_stays_writable`.

## What A2 picks up (unchanged from the plan)

SBPL rendering with `-D` parameters (never spliced paths), path
canonicalization, parent-before-child rule order (last-match-wins),
scoped `file-read-metadata`, per-session tmp dir, `(deny network*)`, the
S2/S3 system + Metal allowlists, the `remapped_binds()` refusal, and
golden profile tests mirroring `argv_is_deterministic_and_golden`.
A3 adds `process_group(0)` in **both** `run` and `spawn_piped` (the
`ReplSession::kill` group-kill currently relies on bwrap's
`--new-session`).
