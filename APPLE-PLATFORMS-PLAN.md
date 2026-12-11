# Apple Platforms Implementation Plan (macOS + iOS)

Ship llung as a SwiftUI app on macOS and iOS without forking the app
logic, and run **sandboxed agents on local models on the Mac** — the same
guarantees the Linux build gets from bubblewrap, provided by a Seatbelt
(`sandbox-exec`) backend. Make **remote operation** safe: a phone (or
any other device) away from home drives an agent on a home laptop —
launch an experiment, approve its permissions, get told when it
finishes, see the plots.

Written for an implementing agent. Every integration point names the file
and the symbol to change. Read `RESEARCH-HARNESS-PLAN.md` for the
torch/experiments background and `llung/crates/agent/src/sandbox/mod.rs`
for the current sandbox design.

## Guiding rules (do not violate)

1. **One app core, many renderers.** Slash commands, agent wiring,
   permissions, keys, places and event→state logic live in Rust, in ONE
   headless crate. The TUI, the CLI and the SwiftUI apps only render state
   and send actions. Never re-implement app logic in Swift.
2. **No subprocess frontends.** The Swift apps link Rust as a library
   (UniFFI). They do NOT drive the CLI over stdio: iOS cannot spawn
   processes, and a stdout protocol breaks on every UI change.
3. **Platform differences come from the dependency graph and `cfg`, not
   cargo features.** `#[cfg(target_os = …)]` inside crates, and which
   crates each frontend depends on (iOS never links `agent`). No
   `--features ios,mac,relay,…` matrix.
4. **The sandbox policy stays platform-neutral.** `bash.rs` / `repl.rs`
   describe *what* a child may touch (ro paths, rw paths, env, GPU,
   memory, time); a per-OS backend decides *how*. A new OS is a new
   backend, never a new caller.
5. **Local models are first-class on the Mac.** Cloud backends are
   optional on every platform. A Mac build without a working local
   model path does not ship.
6. **Agents never run unsandboxed by default on any platform.**
   `LLUNG_SANDBOX=off` stays the only (explicit, labelled) escape hatch.
7. **Remote control is authenticated, not addressed.** Being able to
   @mention an agent is not authority over it. Every turn trigger,
   permission answer and grant change is checked against a
   cryptographically verified sender, never a self-reported field
   (`sender_id`, `sender_name`, presence `being_id`).

## Key decisions

| Decision | Choice | Why |
|---|---|---|
| Frontend architecture | New `llung-client` crate; TUI, CLI, FFI on top | `tui/src/app.rs` holds ~4.0k lines of app logic with ~16 ratatui references — extract it, don't duplicate it |
| Swift ↔ Rust | UniFFI (already in `ios-bridge`), async + callback interface | Existing direction; supports async fns and foreign traits |
| macOS sandbox | Seatbelt via `/usr/bin/sandbox-exec -p <profile> -D K=V …` | Only in-OS mechanism that confines an arbitrary child (interpreters, shell) without a VM; same approach as other agent harnesses on macOS |
| macOS distribution | Developer ID + notarization + hardened runtime, **not** the Mac App Store | App Sandbox children inherit the app's sandbox and cannot apply their own Seatbelt profile (verify in Spike S1); Store rules also forbid spawning bundled unsigned interpreters |
| iOS agents | None in v1 — iOS is a chat peer; agents run on the Mac/Linux box | No processes, no JIT, no Python on iOS. Agents are already p2p peers, so the phone reaches them over gossip/relay |
| Local models on Mac | llama-server with Metal (existing `LlamaCpp` backend, port 9931); optional MLX server | `OpenAiCompatible` already speaks both; model servers run *outside* the tool sandbox |
| Mac runtime for sandboxed tools | Dev: Nix store closure (as on Linux). Shipped app: relocatable runtime bundled in `Contents/Resources/runtime` | Nix store paths are not relocatable; users won't have Nix |
| Remote reachability | Your own relay (Circuit Relay v2 + DCUtR, `crates/relay`) with raised circuit limits; IPv6 listeners | Phones on cellular sit behind CGNAT; hole punching often fails, so relayed circuits must carry real traffic |
| Who may drive an agent | Owner's verified devices + an explicit allowlist; everyone else is ignored | Today any @mention in a joined topic triggers a turn (`orchestrator.rs::admit`; `handle_event` is a test-only shim) |
| Remote permission prompts | Forwarded to the owner's devices as encrypted direct messages; answers signed and verified on the host | Today prompts only reach the local UI (`ask_permission` → `perm_tx`); a phone-triggered tool call would block |
| Monitoring | Extend the existing `watch` tool (`agent/src/watch.rs`) with a no-turn notify post | Sentinel watches, persistence and wake turns already exist; a second watcher would diverge. Keeps "Rust knows files, not training" (RESEARCH-HARNESS-PLAN rule 1) |

---

## Phase 0 — Spikes (de-risk before writing production code)

Each spike is a throwaway branch with a written result appended to this
file (`## Spike results`). Do them in this order; S1–S3 can change the
plan.

**Model routing legend.** Each spike (and each track step, see the
routing table under Milestones) is tagged with a difficulty and a
suggested model tier:

- **FAST** — cheap/small model with shell access. Mechanical work, tight
  feedback loop, the plan already contains the answer.
- **MID** — solid workhorse model. Multi-file work, iterative debugging,
  well-documented APIs.
- **FRONTIER** — top model. Novel platform surface, security protocol
  design, or large-scale delicate refactoring. Also use FRONTIER to
  *review* anything security-critical a cheaper model wrote.
- **+human** — needs physical hardware, an Apple developer account, or
  hands on a device; no model tier removes this.

Rule of thumb: empirical loops (S2, S5, packaging) need patience and
tool access more than raw intelligence; security protocols (C1/C2/C3/C6)
and uncharted platform behaviour (S3, S6) need FRONTIER.

**Execution environment:** S1–S6 all run on a Mac, not the Linux dev
box. S1–S4 need only a terminal + Command Line Tools (`codesign`,
`sandbox-exec`, `log`); S5 needs full Xcode; S6 needs an iPhone, a
carrier SIM and the relay VPS. An agent on the Linux box can *prepare*
profiles/scripts/probes, but execution and log capture happen on the
Mac — route the session accordingly.

- **S1 Seatbelt under a hardened-runtime app.** A minimal signed
  (ad-hoc is fine) `.app` whose Rust binary spawns
  `sandbox-exec -p '(version 1)(deny default)(allow process-exec)(allow process-fork)(allow file-read* (subpath "/usr") (subpath "/System") (subpath "/private/var/db/dyld"))' /bin/echo ok`.
  Confirm it works. Then enable App Sandbox
  (`com.apple.security.app-sandbox`) and confirm it **fails** — this
  justifies the non-Store distribution decision.
  _Difficulty: LOW (~1 h). Model: FAST. Known mechanism, one command,
  ad-hoc codesign; the plan spells out the exact profile. Escalate to
  MID only if signing/entitlement errors fight back._
- **S2 Deny-default reads with a Nix interpreter.** Run
  `python3 -c 'import numpy; print(1)'` from the `python_tool` closure
  under `(deny default)` with reads limited to the closure + system
  paths. Record the minimal system allowlist (dyld cache, `/usr/lib`,
  `/System/Library`, `/private/etc` bits, `sysctl-read`, a few
  `mach-lookup`s). Diagnose with `(debug deny)` and
  `log stream --style compact --predicate 'sender == "Sandbox"'`.
  _Difficulty: MEDIUM (½–1 day). Model: MID. Iterative allowlist
  archaeology: run → read denial log → add rule → repeat. Tedium, not
  novelty — needs a patient model with good log-diffing discipline and
  a long-enough context for the growing profile. FRONTIER not needed
  unless a denial has no obvious path (then escalate one question)._
- **S3 Metal under Seatbelt.** Same as S2, adding torch with the MPS
  backend: a 100-step `torch.ones(512,512, device="mps")` matmul loop.
  Record the GPU allowlist (expect `iokit-open` for the AGX/IOSurface
  user clients, `mach-lookup` for `com.apple.MTLCompilerService`,
  read access to Metal shader caches). This becomes the GPU sub-profile.
  _Difficulty: HIGH (1–3 days, may fail → A10). Model: FRONTIER. The
  Metal/IOKit surface under Seatbelt is undocumented territory:
  iokit user-client classes, MTLCompilerService, shader caches, and
  failures that look like hangs rather than denials. Needs hypothesis-
  driven debugging and web research, not just log iteration. This is
  the spike most likely to change the plan — budget accordingly._
- **S4 Memory enforcement.** `setrlimit(RLIMIT_AS)` is not reliably
  enforced on macOS. Prototype a watchdog: sum
  `proc_pid_rusage(..., RUSAGE_INFO_V4).ri_phys_footprint` over the
  child's process group every 250 ms and `kill(-pgid, SIGKILL)` over the
  limit. Measure overshoot on a `python -c 'b=bytearray(10**10)'` probe.
  The same watchdog must also cap the group's **process count** (see
  A4 — `RLIMIT_NPROC` is per-UID on macOS and useless as a sandbox
  guard): probe with `sh -c ':(){ :|:& };:'` and record the overshoot
  before the kill.
  _Difficulty: LOW–MEDIUM (½ day). Model: MID (FAST works if handed the
  libproc API signatures). Small self-contained Rust probe against
  documented APIs (`proc_listpids`, `proc_pid_rusage`); the only craft
  is honest measurement of overshoot and race-free group kills._
- **S5 UniFFI round trip.** A SwiftUI "hello" (macOS + iOS simulator)
  linking an XCFramework that exposes one async Rust fn and one
  callback interface (Rust → Swift events). Proves the build pipeline
  before real code depends on it.
  _Difficulty: MEDIUM (~1 day). Model: MID +human (Xcode). Toolchain
  plumbing: bindgen, XCFramework, SwiftPM, async + callback bridging.
  Well-trodden path with fiddly, verbose build errors — patience and
  exact version-matching (uniffi crate ↔ bindgen ↔ generated Swift)
  matter more than intelligence. First SwiftUI/Xcode project setup may
  need a human click-through (signing team, simulator)._
- **S6 libp2p on an iOS device over cellular.** Extend the S5 app to
  start a swarm (TCP + QUIC, relay client, DCUtR, mDNS disabled), dial
  the relay by `/dns4/…` AND `/ip4/…` multiaddr, and reach a laptop on
  home Wi-Fi through a circuit. Record: does `network::dns::system`
  find resolvers on iOS; DCUtR success rate on 2–3 carriers; IPv6
  reachability; what survives a Wi-Fi ↔ cellular switch.
  _Difficulty: HIGH (1–2 days). Model: FRONTIER +human (iPhone, SIMs,
  relay VPS). The code is medium; the diagnosis is hard — real-world
  NAT/carrier behaviour, non-deterministic results, device logs, and
  several interacting unknowns (DNS, IPv6, DCUtR, interface switches).
  Human runs the phone scenarios; model designs the measurement matrix
  and interprets results. Second-most-likely spike to change the plan
  (C4/C8)._

Gate: all six spikes written up; any failed assumption reflected in the
phases below before Phase 1 starts.

---

## Track A — Portable agent runtime (macOS sandbox + local models)

Track A is validated with the **TUI running on macOS** — no Swift
needed. That proves "agents on the Mac" independently of Track B.

### A1. Split the sandbox into policy + backends

Today `crates/agent/src/sandbox/bwrap.rs::Sandbox` mixes the policy
builder (`baseline`, `bind_ro`, `bind_rw`, `workspace`, `setenv`,
`memory_max`, `bind_binary`, `enable_gpu`) with bwrap rendering
(`argv`) and execution (`run`, `spawn_piped`, systemd scopes). Split:

```
sandbox/
  mod.rs        Sandbox (re-export), warm_up
  spec.rs       Sandbox builder = the policy (platform-neutral, moved from bwrap.rs)
  process.rs    shared: run-with-timeout, output cap, spawn_piped, SandboxOutput
  bwrap.rs      #[cfg(target_os = "linux")]  spec -> bwrap argv (+ systemd scope)
  seatbelt.rs   #[cfg(target_os = "macos")]  spec -> SBPL profile + sandbox-exec argv
  closure.rs    runtime resolution (A5)
  bash.rs, repl.rs, pdf.rs   unchanged callers (use line only)
```

- The public builder API stays byte-for-byte the same so the three
  callers — `bash.rs`, `repl.rs`, `pdf.rs` — and `mod.rs::warm_up`
  (which builds a baseline for the closure cache) only change their
  `use` line.
- `spec.rs` records intent, not mount syntax: `ro: Vec<PathBuf>`,
  `rw: Vec<PathBuf>`, `workspace`, `env`, `tmp: bool`, `gpu: bool`,
  `memory_max`, `network: false` (always, for now).
- **Path remapping (src ≠ dest) is Linux-only.** Seatbelt filters
  paths; it cannot mount. Audit `SessionConfig::extra_ro_binds`
  (`repl.rs`, used with a remapped destination around line 910): make
  remapping a bwrap-only capability and have the seatbelt backend return
  a clear error for src ≠ dest. Prefer changing such callers to use
  src == dest.
- The bwrap golden argv **vectors** must stay byte-identical; that is
  the refactor's acceptance test on Linux. The tests themselves move
  with the code — they construct private builder fields in-module, so
  they cannot literally stay unchanged: builder-shape tests go to
  `spec.rs`, argv rendering goldens stay in `bwrap.rs` against the same
  expected vectors.
- `create_dev` / `create_proc` / `/dev/shm` are bwrap concepts: the
  seatbelt backend ignores them (with a comment).

### A2. Seatbelt backend (`sandbox/seatbelt.rs`)

Render the spec into an SBPL profile and run
`/usr/bin/sandbox-exec -p <profile> -D WORKSPACE=… -D RUNS=… -- sh -c …`.

Profile skeleton. **S2 is done: the measured profile under
`## Spike results` → S2 supersedes this sketch** (system allowlist, device
files, POSIX IPC, scoped metadata). The GPU part still waits for S3.

```scheme
(version 1)
(deny default)
(allow process-fork)
(allow process-exec)
(allow signal (target same-sandbox))
(allow sysctl-read)
(allow file-read-metadata)
; system runtime (from S2)
(allow file-read* (subpath "/usr/lib") (subpath "/System/Library")
                  (subpath "/private/var/db/dyld") …)
; runtime closure / bundle: one (subpath (param "RO_n")) per entry
(allow file-read* (subpath (param "RO_0")) …)
; workspace: ro, or rw when the spec says writable
(allow file-read* (subpath (param "WORKSPACE")))
; runs + per-session tmp: the only writable places
(allow file-read* file-write* (subpath (param "RUNS")) (subpath (param "TMP")))
(allow file-read* file-write-data (literal "/dev/null"))
(allow file-read* (literal "/dev/urandom") (literal "/dev/random"))
(deny network*)
; GPU sub-profile appended only when spec.gpu (from S3)
```

Rules:
- **Paths are passed as `-D` parameters, never spliced into the profile
  text** — no SBPL quoting or injection bugs. The profile text is a pure
  function of the spec's *shape* and can be golden-tested like the bwrap argv.
- **Canonicalize every path** (`/tmp` → `/private/tmp`, `/var` →
  `/private/var`, resolve symlinks): Seatbelt matches real paths.
- **Rule order matters only between allow and deny** (S2). SBPL is
  last-match-wins and there is no mount layering, but allows union: an
  rw child (`SessionConfig::rw_subdirs` in `repl.rs`) inside an ro
  workspace works in any order. A read-only path inside a writable
  parent (an interpreter venv inside a writable workspace) needs an
  explicit `(deny file-write* (subpath …))` emitted AFTER the parent's
  allow. Still emit parent-before-child for determinism; `(deny
  network*)` and the GPU sub-profile come after the base allows.
  Golden-test ro-workspace + rw-subdir and rw-workspace + ro-subdir.
- `file-read-metadata` is NOT global (S2): allow it on the literal
  ancestors of every allowed path (one `-D` parameter each), plus the
  fixed system literals in the S2 profile. With that, existence probes
  outside the allowlist fail, so there is no `$HOME` name leakage.
- **Resolve symlink chains** (S2): every symlink between a PATH entry
  and the real interpreter gets a metadata literal, or exec falls
  through to the `/usr/bin` Xcode shims.
- **Child environment** (S2): `LANG=C`, `USER`/`LOGNAME` set (directory
  services are denied), real tool directories ahead of `/usr/bin` on
  PATH.
- **Per-session tmp**: create `$TMPDIR/llung-sbx-<rand>` (0700), set
  `HOME`, `TMPDIR`, `TRITON_CACHE_DIR`-style vars to it, and remove it
  when the run/session ends. This stands in for bwrap's tmpfs `/tmp`.
- **Reads are deny-default** (parity with bwrap's closure-only view).
  `$HOME` is not readable except for the workspace, runs and data dirs;
  in particular `~/.ssh`, `~/Library/Keychains` and browser profiles are
  unreachable.
- No network, matching `--unshare-all`. Loopback is also denied: tools
  never talk to the local model server; only the orchestrator does.
- `sandbox-exec` is deprecated but present and widely relied on.
  Isolate it entirely inside `seatbelt.rs` so a replacement (A10) only
  touches one file.

### A3. Process lifecycle without namespaces

bwrap gives `--die-with-parent`, `--new-session` and a pid namespace.
macOS has none of these. In `process.rs` (cfg macos):
- Spawn every sandboxed child in its own process group
  (`CommandExt::process_group(0)`) in BOTH `run` and `spawn_piped`;
  timeouts and drops kill the **group** (`kill(-pgid, SIGKILL)`), not
  just the leader. `ReplSession::kill` (repl.rs, `kill(-pid)`) already
  group-kills but silently depends on bwrap's `--new-session` making
  the child a group leader — on macOS that guarantee must come from
  `process_group(0)` at spawn, or the kill hits a nonexistent group.
  Register long-lived REPL session groups too, not just `run` children.
- Keep a process-group registry in the agent runtime; kill every
  registered group on app shutdown (TUI exit, SwiftUI
  `applicationWillTerminate`).
- **Detached experiment runs** (`cli.py launch` uses
  `start_new_session=True`) leave the group. Check what Linux does today
  when a REPL session's bwrap exits (pid-namespace teardown kills them?)
  and match that behaviour deliberately on macOS: either track launched
  pids via the `PID` file in the run dir and add them to the registry,
  or document that runs outlive the session. Write down the choice.
  **Choice (see `A2-A4-NOTES.md`):** on macOS a detached run outlives
  its REPL session and the app. It stays inside its Seatbelt sandbox
  and is stopped with `cli.py stop` from the session that launched it.
- Pids are global on macOS, so `cli.py status` can actually check
  liveness there. Make `RUNNING?` → `RUNNING`/`DEAD` a platform-aware
  improvement, not a divergence in the file contract.

### A4. Resource limits on macOS

- Wall-clock timeout: shared code (already in `run`).
- Memory: the polling watchdog from Spike S4, behind the same
  `memory_max("512M")` API. Report "killed: memory limit 512M
  exceeded" in `SandboxOutput` (add a `memory_killed: bool`).
  Document that it is soft: S4 measured overshoot of about 10–13 GB/s
  times the poll interval (3.3 GB at 250 ms, 0.6 GB at 50 ms), so poll
  at 50–100 ms. Never pass `rlimit_as` to `process.rs` on macOS:
  `setrlimit(RLIMIT_AS)` returns EINVAL and fails the spawn (S4).
- **Group kills freeze first** (S4): `SIGSTOP` the group until its
  member count is stable, then `SIGKILL`. A plain SIGKILL loop did not
  contain a fork bomb. Applies to the watchdog, timeouts, session drop
  and the shutdown registry (A3).
- CPU time: `RLIMIT_CPU` via `pre_exec`. Enforced, but per process
  (S4): it does not bound a group, only the wall-clock timeout does.
- Process count: the S4 watchdog counts the group's members each poll
  and kills the group past a cap (e.g. 64). Linux gets per-sandbox
  counting from the pid namespace; macOS has none. `RLIMIT_NPROC` is
  per-UID, so it cannot be the limit itself, but S4 showed it works as
  a backstop: set it in `pre_exec` to the user's current process count
  plus a margin so a fork bomb cannot reach `kern.maxprocperuid`
  between polls. A child that starts its own session leaves the group
  and is not counted (S4); see A3 on detached runs.
- The systemd-scope / polkit code becomes `#[cfg(target_os = "linux")]`
  (`bwrap.rs::use_systemd_scope`, `scope_argv`, `scope_denied`, and the
  repaint logic in `tui/src/app.rs` around `repaint`).

### A5. Runtime resolution (`sandbox/closure.rs`)

`closure::resolve_runtime()` returns `Nix | Fallback` today. Add:

- `Runtime::Nix` on macOS: unchanged logic (`nix-store -qR`) works with
  Nix on Darwin. This is the dev path.
- `Runtime::Bundle { root }`: a relocatable runtime shipped in
  `Contents/Resources/runtime/{bin,lib,…}` (found via
  `current_exe()/../Resources/runtime`, the same lookup `paths.rs::tools_dir`
  already does for `runtime-tools`). Read-only allowlist = `root`.
  Contents: python-build-standalone + the `python-tool` deps, `uv`,
  `git`, `chibi-scheme`. `futhark` and `cc` are optional (the Xcode CLT
  `cc` is outside the bundle; allow-list `/Library/Developer/CommandLineTools`
  only when present, or drop futhark's c backend on shipped Mac builds).
- `Runtime::Fallback` on macOS: Homebrew (`/opt/homebrew`) + `/usr/bin`,
  degraded warning as today.
- `bind_binary(name)` on Bundle/Fallback: allow-list the binary's
  directory (no closure query).
- `torch-python` resolution and `tools::unavailable_reason("gpu:torch")`
  carry over unchanged: availability is still "is it on PATH".

### A6. Platform plumbing

- **Secrets** (`llung-core/src/secrets.rs`): add a Keychain
  implementation for `cfg(target_vendor = "apple")` (macOS and iOS) using
  `security-framework` (generic password, service `llung`, account =
  provider). Today only iOS is excluded from Secret Service, so a macOS
  build would try D-Bus at runtime. `LLUNG_<PROVIDER>_API_KEY` env
  override stays.
- **Places** (`agent/src/places.rs`): confirm the defaults resolve to
  `~/Library/Application Support/llung/…` on macOS (the `dirs` crate does
  this). The runs dir must be canonicalized before going into the profile.
- **GPU env** (`repl.rs`, the `config.gpu` block): `HSA_OVERRIDE_GFX_VERSION`
  and the `LD_LIBRARY_PATH` forwarding are Linux-only. On macOS set
  `PYTORCH_ENABLE_MPS_FALLBACK=1`; keep the Triton cache vars only on Linux.
- **Tool availability** (`agent/src/tools.rs::unavailable_reason`): add
  platform rules as they come up (e.g. `gpu:futhark` opencl is
  deprecated on macOS: unavailable unless verified). This function is the
  one place availability rules live.
- **`enable_gpu`** keeps its name; the seatbelt backend appends the
  Metal sub-profile (Spike S3) instead of dev-binds and sysfs.

### A7. Local models on the Mac

- **llama-server (Metal)**: the existing `BackendKind::LlamaCpp`
  (`interface.rs::OpenAiCompatible::llamacpp`, model discovery,
  SmolVLM router mode for history compression) works unchanged against
  a Metal llama-server on :9931. Port `scripts/serve-sensenova.sh` to
  macOS (no ROCm env; `-ngl 99` for Metal offload).
- **flake.nix**: make the llama.cpp input build on `aarch64-darwin`
  (the `sensenova-loop` fork's Metal build; fall back to nixpkgs
  `llama-cpp`, which enables Metal on Darwin) and expose it in the
  Darwin dev shell. Model weights are never committed or bundled.
- **MLX (optional, after llama-server works)**: `mlx_lm.server` is
  OpenAI-compatible. Add `BackendKind::Mlx` (`config.rs`, parse
  `mlx`, default port 8080, no API key) that maps to
  `OpenAiCompatible::new("http://localhost:8080/v1", …)` with
  `discover_model()`. Add it to `completion.rs::BACKENDS`.
- **Model server supervisor** (needed for the shipped app, lives in
  `llung-client`, B1): start/stop a bundled `llama-server` helper,
  models directory `~/Library/Application Support/llung/models`,
  health via `Backend::probe`, logs to the app's log dir. The TUI can
  keep relying on an externally started server.

### A8. Research harness on the Mac

- **flake.nix `pythonSets`**: the `projectOverlay` torch/torchvision
  overrides (`torchWithRocm`, `nvidia-`/`cuda-` filtering) apply only on
  Linux. On Darwin use the PyPI wheels from `uv.lock` (MPS built in).
  `prefix-src` (Triton kernels) is Linux-only: Triton has no Metal
  backend. `researchFor` gets a Darwin branch with no `gfxVersion`.
- **Trainer** (`experiments/core/train.py`): device selection
  `cuda/hip → mps → cpu`; models that import `prefix` must degrade with
  a clear error on MPS, not a stack trace.
- `gpu:torch` on macOS = the Metal sub-profile + `torch-python` on PATH.
  Same grant (`/grant gpu:torch perpetual`).

### A9. Tests and CI

- Golden tests: SBPL profile text for baseline / workspace-rw / gpu
  specs (like `argv_is_deterministic_and_golden`).
- Escape tests (macOS only, skip when `sandbox-exec` is absent):
  read `~/.ssh` → denied; write outside runs/tmp → denied; `curl`
  / socket → denied; read the workspace → ok; write the runs dir → ok;
  timeout kills the whole group (child that forks a sleeper);
  memory probe is killed; `sh -c 'b(){ b|b& };b'` (macOS `sh` rejects
  `:` as a function name, S4) is contained by the
  watchdog's process-count cap (A4).
- Repl tests in `repl.rs` (python/chibi/futhark/torch sessions) run on
  macOS unchanged; they already skip when interpreters are absent.
- CI: a macOS arm64 runner runs `cargo test -p agent -p llung-core -p tui`.

### A10. Fallback if Seatbelt breaks

If a macOS release breaks `sandbox-exec`, or Spike S3 cannot make Metal
work under it: run tools inside a lightweight Linux VM
(Virtualization.framework) with the existing bwrap backend inside it,
and keep model servers on the host. GPU access from the VM is limited
(Vulkan via Venus/MoltenVK at best), so `gpu:torch` would run
unsandboxed-on-host behind its grant or be unavailable. This is the
contingency, not the plan. Do not build it unless forced.

---

## Track B — Headless client and frontends

### B1. `llung-client` crate (extract from `tui/src/app.rs`)

**Execution plan: `B1-CLIENT-EXTRACTION.md`** (repo root) — slice-by-slice
instructions for the executing model. It pins the architecture:
`ClientCore` is an embeddable state struct with an event outbox, driven
by each frontend's own loop; the `Action`/`dispatch`/`snapshot` facade
below is delivered by B3 as a wrapper around it. `handle_branch_command`
stays in the TUI until B4; iOS cfg gating lands in B3.

New workspace member `crates/llung-client`. It owns everything in
`tui::App` that is not drawing or key handling:

| Move into `llung-client` | From `tui/src/app.rs` |
|---|---|
| Account/network startup | `setup_identity`, `start_network`, `join_topic`, `dial_addr`, `should_dial_for_mesh` |
| Event → state reduction | `handle_network_event`, `handle_chat_message`, `handle_presence`, `handle_direct_message`, `handle_agent_stream`, `handle_image_result`, `on_image_fetched` |
| Commands (parse + execute) | `handle_command`, `parse_key_command`, `parse_places_command`, `parse_grant_command`, `parse_invite_args`, the `/agent spawn` block, `handle_branch_command`, `send_attachment`, `handle_invite_command`, `expand_file_mentions` |
| Agents | spawn wiring (backend choice, key loading, compressor, `AgentLoopContext`), `agent_cmd_txs`, `agent_grant_txs`, `grant_list`, `grant_change` |
| Permissions | `queue_permission`, `promote_permission`, `answer_permission`, `perm_queue` |
| Keys / places / tools | `key_list`, key storage (not the masked input UI), `places_show/change`, `format_tool_listing` |

API sketch (delivered by the B3 wrapper over `ClientCore`; B1 itself
ships the embeddable struct — see `B1-CLIENT-EXTRACTION.md` §8):

```rust
pub struct Client { /* owns LlungApp handles, agents, state */ }
impl Client {
    pub async fn start(cfg: ClientConfig) -> Result<(Client, mpsc::Receiver<ClientEvent>)>;
    pub async fn dispatch(&self, action: Action) -> Result<()>;
    pub fn parse_input(line: &str) -> Result<Action, Usage>; // slash commands + plain text
    pub fn snapshot(&self) -> StateSnapshot;                  // topics, peers, messages, agents
}
pub enum Action { Send{..}, Join{..}, SpawnAgent(SpawnSpec), Grant{..}, AnswerPermission{..},
                  SetKey{provider, key}, SetPlace(..), Invite{..}, Attach{path}, … }
pub enum ClientEvent { Message{..}, StreamStart/Delta/End{..}, Presence{..},
                       PermissionRequested(PermissionRequest), Notice(String), AgentReady{..}, … }
```

- Output that is UI text today (`self.system(...)`) becomes
  `ClientEvent::Notice` or typed events. The TUI renders notices exactly
  as before.
- `agent` is a dependency only on non-iOS targets:
  `[target.'cfg(not(target_os = "ios"))'.dependencies] agent = …`.
  On iOS `Action::SpawnAgent` returns "agents run on a desktop peer".
  Everything touching `agent` needs a cfg stub, not just spawn:
  `format_tool_listing`, `tools::unavailable_reason`, grant plumbing,
  the sandbox warm-up call. Define a small tools facade in
  `llung-client` — non-iOS delegates to `agent`, iOS returns empty
  listings / "desktop only" reasons. (`agent-rt`/wasmtime is only
  reachable through `agent`, so excluding `agent` keeps wasmtime off
  iOS.)
  The types both sides share (permission prompts, status, effect
  tiers, `AgentCommand`, `AgentStream`, spawn config) live in
  `crates/agent-api`, which every target builds, so they need no stubs;
  the facade is `llung-client/src/local.rs`.
- Move the tests with the code (`key_command_parsing`,
  `grant_command_parsing`, `parse_invite_*`,
  `mesh_dialing_is_directional_capped_and_deduped`,
  `tools_listing_shows_every_tool_then_details`, …).
- Do it in slices (commands → permissions → agents → event reduction),
  keeping `cargo test -p tui` green after each slice. No behaviour change.

### B2. CLI on `llung-client`

Rewrite `crates/cli/src/main.rs` (129 lines today) as a second frontend:
- Interactive line mode: the same `Client::parse_input` (all slash
  commands work), events printed as plain lines.
- `--headless`: no TTY, hosts agents on a server/Linux box for phones
  and Macs to talk to. Permission prompts are answered by standing
  grants or forwarded to the owner's devices (C6). Agents and their
  grants are restored from config on start (C5).
- `--json`: JSON-lines events for scripting and end-to-end tests.
- Keep the existing `key set|get|delete|list` subcommands.

### B3. `llung-ffi` (rename `ios-bridge`)

- Rename the crate; depend on `llung-client` instead of reaching into
  `llung-core`. Delete the hardcoded `"introductions"` topic and the
  dropped `_event_rx` in `ios_init`.
- UniFFI surface: `Client` as an `Object`; `Action`/`ClientEvent` as
  `Enum`s/`Record`s; events delivered through a callback interface
  (`trait EventListener: Send + Sync { fn on_event(&self, e: ClientEvent); }`)
  implemented in Swift and bridged to an `AsyncStream`.
- One tokio runtime per process, owned by the FFI object.
- `scripts/build-xcframework.sh`: `cargo build --release` for
  `aarch64-apple-darwin`, `aarch64-apple-ios`, `aarch64-apple-ios-sim`
  (+ `x86_64-apple-darwin` if Intel Macs matter), `uniffi-bindgen
  generate --language swift`, `xcodebuild -create-xcframework`. Output a
  Swift package `LlungKit`.
- flake.nix: add the Apple targets to `rustToolchain` on Darwin. Xcode
  and `xcodebuild` stay outside Nix.

### B4. SwiftUI app — macOS first

One multiplatform SwiftUI project (`apple/Llung.xcodeproj` or a Swift
package + thin app targets) depending on `LlungKit`.

macOS v1 screens: registration, topic list, chat (markdown, image
attachments rendered natively — no Kitty), peers/presence, input with
slash-command autocomplete (from Rust's completion data — move
`tui/src/completion.rs`'s catalog into `llung-client`), agent spawn
sheet (backend, model, thinking), **permission prompt sheet** (once /
standing / deny — maps to `PermissionAnswer`), API key entry
(`SecureField` → Rust → Keychain), places pickers (plain paths: the app
is not App-Sandboxed), model server status (A7 supervisor), tool output
panel (monospace; braille plots render fine in SF Mono).

As built: the Swift package `apple/Llung` (`LlungUI` library for macOS
and iOS, `Llung` macOS executable) and `scripts/build-macos-app.sh`,
which assembles `dist/Llung.app`. The model server screen shows what
the server at the saved URL lists; there is no supervisor. See
`B4-NOTES.md`.

### B5. iOS

- Same Swift package, same views where possible; no agent spawn UI.
- Lifecycle: on `scenePhase == .background` pause the swarm; on
  `.active` resume and run DAG history sync (`network/sync.rs`) through
  relays. Relays are mandatory on iOS (`CoreConfig::relays`).
- Networking specifics (mDNS entitlement, DNS, background, network
  changes): see C8. `NSBonjourServices` does NOT cover libp2p's mDNS —
  that sends raw multicast, which needs Apple's multicast entitlement.
- Keychain secrets from A6 (same code path).
- Storage under the app container: Swift passes the paths (as
  `ios_init(db_path)` already does). Never rely on `dirs` on iOS.
- Push notifications for messages while suspended: C9 (later).
- wasm tools on iOS (later, if ever): wasmtime cannot JIT there, so use
  its Pulley interpreter target.

---

## Track C — Networking and remote operation

Target scenario: the phone (cellular, CGNAT) asks `@scout` on the home
laptop (Wi-Fi behind a home router) to launch an experiment, approves
`gpu:torch` from the phone, closes the app, and later sees "exp07: DONE"
plus the loss plot.

**Almost all of Track C is platform-neutral** and is tested with two
laptops before any iOS work: one at home, one tethered to a phone hotspot
(the same network conditions the phone has). Only C8 is iOS-specific.

What already exists and stays: gossipsub chat with `ValidationMode::Strict`
(messages signed by the author's machine key), the direct-message
protocol (`/llung/direct/1.0.0`, crypto_box with keys from presence),
history sync (`network/sync.rs`), image transfer with the relay image
cache, relay client + DCUtR in `llung-core/src/app.rs::build_swarm`, and
the relay server in `crates/relay`.

### C1. Sender authorization for agent turns

Today `orchestrator.rs::admit` admits any message in a joined topic
whose text @mentions the agent (`handle_event` is a `#[cfg(test)]`
shim). `admit` also runs mid-turn for the steering drain, so both paths
must authorize. Combined with standing grants (which remote use pushes
you towards), anyone who learns the topic name gets sandboxed bash and
the GPU on the host.

- **Verified fact:** `NetworkEvent::MessageReceived.sender` is the
  gossipsub `propagation_source`, not the signing author
  (`network/behaviour.rs`, the `Gossipsub(Event::Message …)` arm). Do
  NOT change `sender`'s meaning: presence handling
  (`tui/src/app.rs::handle_presence`), mesh dialing and direct-message
  keying all need the machine peer. Add a separate
  `author: Option<PeerId>` field carrying `message.source` (the
  Strict-mode signing author) and authorize on it.
- Fix the existing self-filter while here: `admit` compares
  `sender.to_base58() == ctx.self_being_id` — a machine peer id against
  a being id, which never matches. Compare `author` against the
  account's own machine ids / being instead.
- Add to the agent's config an `authorized: Vec<String>` of being ids
  (default: the owner, i.e. the account's human being from
  `db.load_being()`), editable with `/agent allow <agent> <being>` /
  `/agent deny …`.
- In `admit`, before `is_addressed` (and therefore also on the steering
  drain): map the verified author machine to a being via a valid device
  certificate (C2) and drop the message unless that being is
  authorized. Local same-account machines map via the DB's
  `machines.being_id`; remote owner devices need C2 — the gate can land
  first (strangers blocked), but the M2.5 scenario requires C2.
  Unauthorized @mentions are persisted like any message (they're still
  chat) but never trigger a turn or steer one. Optionally the agent
  replies once per peer per hour: "I only take requests from my owner."
- Never authorize from `ChatMessage.sender_id` / `sender_name` (self-
  reported) or a presence message.
- Tests: owner's device triggers a turn; another peer's identical
  message does not; a forged `sender_id` equal to the owner's does not;
  an unauthorized message arriving mid-turn is persisted but does not
  steer; presence/DM routing is unchanged by the new `author` field.

### C2. Device certificates (verified multi-device accounts)

The being has its own keypair (`being_id` is its PeerId, see
`storage/db.rs` where it's derived). Multi-device today trusts the
`being_id` in presence (`tui/src/app.rs::handle_presence`,
`is_own_device`), which any peer can claim.

- `DeviceCert { being_id, machine_peer_id, issued_at, expires_at?,
  sig }`: signed by the being key. Each device holds its own cert and
  attaches it to presence. Peers cache verified certs per machine.
- **Key custody (pinned decision):** the being secret key never leaves
  the device that created it. A paired device holds only its own
  machine key plus its cert. Pairing is therefore only possible from a
  device that holds the being key (it must sign the cert); a phone
  cannot pair a third device. Check what account sync copies today
  (`storage/db.rs` stores the being's `secret_key`): if it transfers
  the being secret to other devices, stop that as part of this work —
  otherwise a lost phone can mint itself fresh certs and revocation is
  meaningless. Losing the founding device = account recovery, out of
  scope; document it.
- Pairing a new device (the phone) is an explicit step on the
  being-key device: show a QR code / short code containing a one-time
  pairing secret; the new device proves possession of its machine key
  over a direct connection and receives only its cert (plus the
  account's shared data keys needed for history sync — never the being
  secret). Never pair from presence alone.
- Revocation: a signed `DeviceRevoke { machine_peer_id }` (signed by
  the being key) gossiped on the account's devices and honored by the
  host's agents (lost phone). Sound precisely because no paired device
  can issue certs itself.
- Replace the `is_own_device` check with "has a valid cert for our
  being". Verify what pairing does today before designing the migration.

### C3. Topic encryption

As far as the code shows, topic messages are signed but not encrypted:
anyone who subscribes to the topic name can read them. `/invite`
generates an `InvitePayload.encryption_key` (`tui/src/app.rs`,
`random_hex_key`) that nothing uses for message encryption yet.

- Per-topic symmetric key (the invite key), stored per topic in the DB.
  Seal each gossiped `ChatMessage` payload with XChaCha20-Poly1305
  (`chacha20poly1305` is listed but commented out in
  `llung-core/Cargo.toml`);
  gossipsub carries ciphertext and keeps signing it.
- Presence on encrypted topics: sealed too (it carries listen addrs and
  keys). Keep a separate public presence only if discovery needs it.
- History sync (`sync.rs`) answers only for topics the requester is a
  verified member of (cert + known topic membership); responses travel
  over noise point-to-point, so no extra sealing is needed there.
- Key rotation on member removal: later; record it.
- Relays never see plaintext either way (circuits are noise end to end;
  the relay runs no gossipsub). The relay image cache does store image
  bytes: encrypt attachments with the topic key before `PublishImage`.

### C4. Relay and transport for CGNAT

- **Raise circuit limits.** `crates/relay/src/main.rs` overrides only
  `max_reservations`, `max_circuits_per_peer` and
  `reservation_duration`; the rest is libp2p's default:
  `max_circuit_duration` = **2 min**, `max_circuit_bytes` = **128 KiB**.
  Relayed phone ↔ laptop sessions get cut constantly and plots or
  history sync can't fit. Add `LLUNG_RELAY_MAX_CIRCUIT_SECS` (default
  3600) and `LLUNG_RELAY_MAX_CIRCUIT_BYTES` (default 256 MiB) to
  `relay/src/config.rs`, plus a total-circuits cap. It's your relay; size
  them for your bandwidth.
- **Client reconnects.** When a circuit closes, re-dial through the relay
  and keep the reservation alive. Verify the engine already does this
  after a circuit reset; add a test with a tiny circuit limit.
- **IPv6.** `LlungApp::init` listens only on `/ip4/0.0.0.0`. Add
  `/ip6/::/udp/0/quic-v1` and `/ip6/::/tcp/0`: cellular networks are
  largely IPv6 and DCUtR over v6 succeeds more often than over CGNAT'd v4.
- **Relay addresses.** Ship `/ip4` + `/ip6` multiaddrs alongside `/dns4`
  ones (DNS may be unavailable on iOS, see C8). Run the relay on TCP and
  QUIC.
- **Measure.** Log per-connection whether a peer is direct or relayed;
  show it in the peer list. That number decides whether more NAT work is
  worth it.

### C5. Always-on host

Agents exist only inside an interactive TUI process today, spawned by
hand each session.

- Host process: `cli --headless` (B2). Before B2 lands, run the TUI in
  tmux as a stopgap.
- **Persistent agents**: `~/.config/llung/agents.toml` (name, backend,
  model, thinking, topics, `authorized`, standing grants). The host
  spawns them on start; `/agent spawn … --save` writes an entry. Keys
  still come from the keyring/Keychain, never from this file.
- Services: a systemd user unit on Linux (flake: a NixOS / home-manager
  module for `llung --headless`), a launchd agent on macOS. Document
  keeping the laptop awake (`systemd-inhibit` / `caffeinate -i`, power
  settings): a sleeping laptop is an offline peer.
- Local model servers (llama-server) run as sibling services, not
  children of the host.

### C6. Remote permission approval

Today `orchestrator.rs::ask_permission` sends a `PermissionRequest` to
`perm_tx`, which only the local UI reads. A turn triggered from the phone
that needs `proc:bash`, `repl` or `gpu:torch` blocks until someone at the
laptop answers.

- **Stopgap (works today):** pre-grant before leaving, e.g.
  `/grant gpu:torch perpetual scout`, `/grant proc:bash perpetual scout`.
  Safe only after C1.
- **Forwarding:** the host (in `llung-client`) forwards an unanswered
  request to the owner's verified devices: immediately in headless mode,
  after a short local timeout otherwise. Payload over the direct-message
  protocol, crypto_box-sealed: `PermissionAsk { request_id, agent,
  effect, tier, summary, allow_standing, expires_at }`.
- **Answer:** `PermissionReply { request_id, answer }` signed by the
  replying device. The host accepts it only if the signer has a valid
  device cert for the owner's being, `request_id` is pending, and it
  hasn't expired. First valid answer wins (local or remote); all devices
  are told the prompt is settled. Expiry = Deny.
- **Receipts:** the aukora receipt records which device approved. Standing
  grants approved remotely are still signed by the host's supervisor
  key (`ctx.supervisor`), after verification.
- **Remote kill switch:** the same signed-command channel carries
  `Revoke { agent, effect }`, `StopAgent { agent }` and
  `StopRun { agent, run }` (the agent's `cli.py stop`), so a lost or
  runaway session can be ended from the phone.
- UI: the SwiftUI permission sheet (B4) is the same view whether the
  request is local or remote.

### C7. Run monitoring (extend `watch`, don't build a second watcher)

`agent/src/watch.rs` already exists: persisted watches (`agent_watches`
table) over file paths and clocks, checked between turns, firing a
synthetic wake turn when a `DONE`/`FAILED` sentinel appears — the agent
does NOT only act when @mentioned. Build on it:

- Add a `notify` field to `Watch`: when the watch fires, the harness
  posts a templated message to a topic ("exp07 finished: DONE (exit 0)
  — @owner") WITHOUT a model turn, then optionally takes the wake turn.
  The template reads only the sentinel and `meta.json`; Rust still
  knows nothing about training (RESEARCH-HARNESS-PLAN rule 1).
- Auto-register a notify-watch when a run is launched: the sandbox
  exports `LLUNG_TOPIC` and `LLUNG_AGENT` to repl/gpu sessions,
  `cli.py new` records them in `meta.json`, and `cli.py launch` (or the
  orchestrator observing the run's `PID` file) registers the watch on
  the run's `DONE`/`FAILED` paths — the agent doesn't have to remember
  to call `watch`.
- The wake turn stays opt-in per agent (`wake_on_run_end = true` in
  agents.toml): "run exp07 finished; summarize metrics.csv and publish
  a loss plot" (costs tokens). The no-token notify post always happens.
- Watches already survive restarts and fire missed check-ins once; the
  always-on host (C5) inherits that — no new persistence, no second
  polling loop.
- Phase 2 of RESEARCH-HARNESS-PLAN (`show_image`) delivers the plot as
  an attachment, which the phone fetches through the relay image cache
  (encrypted per C3).

### C8. iOS networking specifics

- **mDNS:** libp2p's mDNS sends raw multicast, which on iOS requires the
  `com.apple.developer.networking.multicast` entitlement (requested from
  Apple). Until granted, disable mDNS on iOS
  (`#[cfg(target_os = "ios")]` in `build_swarm`, e.g. a disabled
  `Toggle`). LAN peers are then reached through the relay or via
  addresses from presence. Later alternative: Bonjour from Swift
  (`NWBrowser`/`NWListener` + `NSBonjourServices`) feeding discovered
  addresses into Rust as dial actions. Either way add
  `NSLocalNetworkUsageDescription`.
- **DNS:** `network/dns.rs` uses hickory's system config; S6 decides
  whether it works on iOS. If not, accept resolver addresses from Swift
  or rely on `/ip4`/`/ip6` relay multiaddrs (C4).
- **Background:** on `.background` call
  `beginBackgroundTask` to flush outgoing messages, then pause the swarm.
  On `.active`: re-dial relays, re-publish presence, run history sync
  for joined topics. Expect zero connectivity while suspended.
- **Network changes:** `NWPathMonitor` in Swift →
  `Action::NetworkChanged` → drop stale connections, re-dial relays.

### C9. Push notifications (later)

While the phone is suspended, nothing arrives until the user opens the
app. Push needs a server: the relay (or a small companion service) holds
an APNs token per device and is told by the host to wake the phone
("exp07 finished"). The payload stays content-free ("new activity in
#lab"); the app fetches the real message on wake. Privacy cost: the push
service learns which devices get notified when. Record the design; build
it after M5.

### C10. Tests

- Unit: C1 authorization (owner / stranger / forged `sender_id`;
  unauthorized mid-turn steering persisted but ignored; presence/DM
  routing unaffected by the `author` field), C2 cert verification and
  revocation, C3 seal/open and wrong-key rejection, C6 reply
  verification (wrong signer, unknown or expired request, double
  answer), C7 notify-watch fires once, posts without a turn, survives
  restart.
- Integration in-process (like the existing multi-node tests): two
  nodes + a staged relay with a tiny circuit limit; messages survive
  circuit resets.
- Manual two-network run (the M2.5 gate below).

---

## Packaging and distribution (macOS)

- Developer ID signing, hardened runtime, notarization (`notarytool`).
- Entitlements: `com.apple.security.cs.allow-jit` (wasmtime tool
  worker). Sign every bundled executable and dylib in
  `Resources/runtime` (python and its extension modules) rather than
  using `disable-library-validation`, if feasible.
- Bundle layout:
  ```
  Llung.app/Contents/
    MacOS/Llung                      SwiftUI app (links LlungKit)
    Resources/runtime-tools/*.wasm   (paths.rs already looks here)
    Resources/runtime/               A5 Bundle runtime (python, uv, git, chibi)
    Helpers/llama-server             Metal build, run by the A7 supervisor
  ```
- The research build (torch, MPS) is a separate, larger download or an
  in-app "install research runtime" step into Application Support. It
  must not inflate the default app (same principle as `llung` vs
  `llung-research` in flake.nix).
- `flake.nix`: allow the `llung` package (TUI) on `aarch64-darwin`.
  Its `sandboxRuntime` already drops `bubblewrap` off Linux; `meta.platforms`
  must include Darwin once A1–A5 land.

---

## Milestones and gates

| Milestone | Contents | Gate |
|---|---|---|
| M0 | Phase 0 spikes S1–S6 | Results written up; plan amended |
| M1 | A1–A7 (+A9) | **TUI on macOS**: `/agent spawn scout backend=llamacpp` answers via Metal llama-server; bash and python repl run under Seatbelt; all escape tests pass; Linux bwrap golden tests unchanged |
| M2 | B1–B2 | TUI and CLI both run on `llung-client`; `cargo test -p tui -p llung-client` green; `cli --headless` hosts an agent a second device can talk to |
| M2.5 | C1–C7 (+C10) | **Remote operation, two laptops**: laptop B on a phone hotspot asks `@scout` on laptop A (home) to launch an experiment; `gpu:torch` is approved from B; B disconnects and reconnects; the DONE message and plot arrive on B. A third, unauthorized peer's `@scout` is ignored; topic traffic is unreadable without the key; relayed sessions survive past 2 min / 128 KiB |
| M3 | B3–B4 | macOS SwiftUI app: chat, spawn a local-model agent, approve a permission prompt, see a tool result and a published plot |
| M4 | Packaging | Notarized `.app` on a clean Mac (no Nix, no Homebrew): bundled runtime, supervised llama-server, sandboxed tools work |
| M5 | B5 + C8 | The M2.5 scenario from an iOS device on cellular: pair the phone (C2), drive the home agent, approve a prompt from the phone, survive background/foreground and a Wi-Fi ↔ cellular switch |
| M6 | A8 | Research harness on the Mac: `gpu:torch` MPS session, `cli.py` new → check → launch → status on parity |

M1 and M2 are independent and can run in parallel. M2.5 needs M2 for
`cli --headless` and the forwarding hooks in `llung-client`, but C1, C3
and C4 can start immediately against the current TUI. Order within
Track C: C1's gate first (prerequisite for safe standing grants), then
C2 — C1 blocks strangers without certs, but authorizing the owner's
REMOTE devices (the M2.5 scenario) requires C2, so C2 must land before
the M2.5 gate. M6 can start any time after M1.

### Step difficulty and model routing

Same tiers as the Phase 0 legend. "Review" means: a cheaper model may
implement, but a FRONTIER pass over the diff is mandatory before merge
(security-critical or hard-to-reverse code).

| Step | Difficulty | Model | Why |
|---|---|---|---|
| A1 policy/backend split | MEDIUM (large, mechanical) | MID | Fully specified, golden argv vectors are the oracle; long context helps, novelty none |
| A2 seatbelt backend | MEDIUM–HIGH | MID, FRONTIER review | SBPL semantics from S2/S3; escape tests are the oracle; profile bugs = silent over-permission |
| A3 process lifecycle | MEDIUM | MID | Group registry + kill paths; well-understood after S4 |
| A4 resource limits | LOW–MEDIUM | MID | Port the S4 prototype behind the existing API |
| A5 runtime resolution | MEDIUM | MID | Nix/Fallback branches easy; relocatable Bundle is the hard part (lands at M4) |
| A6 platform plumbing | LOW | FAST | Keychain, cfg gates, env vars; plan names every file |
| A7 local models | MEDIUM | MID | flake Darwin cross-build of llama.cpp can turn nasty; escalate that sub-task only |
| A8 research harness | MEDIUM | MID | Darwin python set + MPS device selection |
| A9 tests/CI | MEDIUM | MID | Escape tests are security assertions — FRONTIER review |
| A10 VM fallback | HIGH | FRONTIER | Only if S3 forces it; do not staff speculatively |
| B1 client extraction | HIGH (scale, not novelty) | FRONTIER plans slices, MID executes | ~4k lines, tests green after every slice; wrong seams are expensive to undo |
| B2 CLI frontend | LOW–MEDIUM | MID | Thin renderer over `llung-client` |
| B3 FFI crate | MEDIUM | MID | Pipeline already proven by S5 |
| B4 SwiftUI macOS | MEDIUM–HIGH | FRONTIER +human | UI architecture + Swift concurrency; small models write poor SwiftUI; Xcode signing needs a human |
| B5 iOS app | MEDIUM | MID | Reuses B4 views; lifecycle rules already in C8 |
| C1 sender authorization | MEDIUM, security-critical | MID + FRONTIER review | Small diff, but a hole here = remote RCE-by-@mention |
| C2 device certs + pairing | HIGH | FRONTIER | Crypto protocol, key custody, migration of live accounts |
| C3 topic encryption | MEDIUM–HIGH | FRONTIER | Key handling and sync membership; misuse bugs are silent |
| C4 relay/transport | LOW–MEDIUM | FAST/MID | Config knobs, listeners, reconnect test |
| C5 always-on host | LOW–MEDIUM | MID | agents.toml + service units; mostly plumbing |
| C6 remote approval | HIGH | FRONTIER | Signed-command protocol, expiry, races between devices |
| C7 watch notify | LOW–MEDIUM | MID | Extends existing `watch.rs`; clear spec |
| C8 iOS networking | MEDIUM–HIGH | FRONTIER +human | Entitlements, device behaviour, S6 findings |
| C9 push | deferred | — | Design only until after M5 |
| C10 tests | MEDIUM | MID | Protocol tests; FRONTIER review of the security cases |
| Packaging/notarization | MEDIUM | MID +human | Apple Developer account, clean-Mac iteration; tedium over novelty |

## Risks

- **`sandbox-exec` deprecation.** Present and widely used, but
  unsupported. Mitigation: everything lives in `seatbelt.rs`; A10
  contingency; CI on every new macOS release.
- **Metal allowlist drift.** The GPU sub-profile is empirical (S3) and
  may change across macOS versions. Mitigation: opt-in (only `gpu:*`
  effects), escape tests + an MPS smoke test in CI.
- **Soft memory and process-count limits.** The polling watchdog can
  overshoot (macOS has no per-sandbox rlimit for either). Document it
  in the tool output; keep wall-clock and CPU-time limits as the hard
  bounds.
- **No die-with-parent.** Orphans are possible if the app crashes.
  Mitigation: the process-group registry plus a startup sweep of stale
  `llung-sbx-*` temp dirs and recorded pgids.
- **No Mac App Store build** with local agents. Accepted.
- **Triton has no Metal backend.** `prefix` kernels stay Linux-only.
- **CGNAT.** Hole punching from cellular often fails, so the relay
  carries real traffic. Mitigation: IPv6 listeners, raised circuit
  limits, measuring direct vs relayed (C4); size the VPS for it.
- **Relay as a single point of availability.** If it's down, remote
  peers can't meet. Support several relays (`LLUNG_RELAY` is already a
  list); the relay never needs to be trusted for confidentiality (C3).
- **Identity migration.** Moving multi-device from self-asserted
  presence to device certificates (C2) touches existing accounts. Plan
  a one-time re-pairing. If today's account sync copies the being
  secret key to other devices, stop that (C2 key custody) and treat
  existing copies as a rotation/re-pairing event.
- **Remote approval UX.** Prompts that expire while the phone is
  suspended read as denials. Mitigation: pre-granted standing grants for
  routine effects, push later (C9).
- **Apple's multicast entitlement** may be slow to get or refused.
  Mitigation: relay-only LAN, Bonjour from Swift (C8).

## Non-goals

- Mac App Store distribution of the agent-capable build.
- Agents running on iOS (v1).
- Windows / Android.
- Per-platform cargo features.
- A Swift reimplementation of any `llung-client` logic.
- A VM-based sandbox, unless forced by A10.
- A llung-operated hosted service: every user runs (or picks) their own
  relay; push (C9) follows the same rule.
- Arbitrary remote shell or remote control beyond C6's signed
  approve / revoke / stop commands. Everything else goes through chat
  and the agent.

## Spike results

Environment for S1, S2, S4: macOS 26.7.3 (25G342), Apple M3 Max, Xcode 27.2,
SIP enabled, 2026-12-11. One machine, one OS version. Interpreter: a venv at
`.venv/python-tool` on Homebrew Python 3.14.10 (no Nix on this Mac), so S2's
"closure" is the venv plus the Homebrew Cellar. S3 and S6 are not done. S5 is
done as package tests; the SwiftUI hello app is not written (see S5 below).

Denials are readable without sudo:
`/usr/bin/log show --last 15s --style compact --predicate 'sender == "Sandbox"'`
(`log` alone is a zsh builtin). `(debug deny)` was not needed.

### S1 — Seatbelt under a hardened-runtime app: CONFIRMED

A Rust binary inside `S1.app` spawning `/usr/bin/sandbox-exec -p <profile> /bin/echo ok`:

| Signing | Result |
|---|---|
| ad-hoc + hardened runtime (`codesign --options runtime --sign -`) | child runs, prints `ok`, exit 0 |
| same + `com.apple.security.app-sandbox` | `sandbox-exec: sandbox_apply: Operation not permitted`, exit 71; kernel logs `deny forbidden-sandbox-reinit` |

- The non-Store distribution decision stands.
- The profile quoted in S1 is too tight for macOS 26: `/bin/echo` dies with
  SIGABRT. Adding `(allow sysctl-read)` and `(allow file-read* (literal "/"))`
  fixes it (denials seen: `file-read-data /`, `sysctl-read kern.bootargs`,
  `sysctl-read security.mac.lockdown_mode_state`).
- Only ad-hoc signing was tested, not Developer ID + notarization (M4).

### S2 — deny-default reads with a real interpreter: WORKS, allowlist recorded

Final profile. All 37 checks of the battery pass (16 must-work, 21 must-be-denied):

```scheme
(version 1)
(deny default)
(allow process-fork)
(allow process-exec)
(allow signal (target same-sandbox))
(allow sysctl-read)
(allow ipc-posix-sem)
(allow ipc-posix-shm* (ipc-posix-name-regex #"^/psm_"))
(allow file-read* (literal "/"))
(allow file-read* (subpath "/usr/lib") (subpath "/System/Library") (subpath "/private/var/db/dyld"))
(allow file-read* (subpath "/bin") (subpath "/usr/bin"))
(allow file-read* (literal "/private/var/select/sh"))
(allow file-read-metadata (literal "/etc") (literal "/var") (literal "/tmp") (subpath "/private/etc"))
(allow file-read* (subpath (param "RO_0")) (subpath (param "RO_1")))      ; venv, /opt/homebrew/Cellar/python@3.14
(allow file-read-metadata (literal (param "LINK_0")))                      ; /opt/homebrew/opt/python@3.14 (symlink)
(allow file-read* (subpath (param "WORKSPACE")))
(allow file-read* file-write* (subpath (param "RUNS")) (subpath (param "TMP")))
(allow file-read* file-write-data (literal "/dev/null"))
(allow file-read* (literal "/dev/urandom") (literal "/dev/random") (literal "/dev/zero"))
(allow file-read* file-write-data (literal "/dev/stdin") (literal "/dev/stdout") (literal "/dev/stderr") (subpath "/dev/fd"))
(allow file-read* (subpath "/Library/Developer/CommandLineTools"))        ; only when git/cc are wanted
(deny network*)
; generated per run: scoped metadata on every ANCESTOR directory of an allowed path
(allow file-read-metadata (literal (param "ANC_0")) (literal (param "ANC_1")) …)
```

Works under it: importing numpy, scipy, scikit-learn, pandas, plotly,
matplotlib; `savefig` and CSV writes into runs; reading the workspace; BLAS
threads; `multiprocessing` (spawn) and joblib/loky process pools;
`shared_memory`; a piped `python3 -i` REPL; `sh` with ls, cat, grep, sed, awk,
find, sort, tar, diff, date; git init/add/commit/log in runs (Command Line Tools
binary). Environment used: `env -i`, `PATH=<venv>/bin:<CLT>/usr/bin:/usr/bin:/bin`,
`HOME` = `TMPDIR` = `MPLCONFIGDIR` = the per-run tmp dir, `LANG=C`.

Denied under it: reading or listing `$HOME`, `~/.ssh`, `~/.zshrc`,
`~/Library/Keychains`, `/Users`, the rest of the repo; writes to the workspace,
the venv, `/private/tmp`; rename/unlink in the workspace; symlink and hardlink
escapes from runs; TCP out, loopback to the model server, DNS, bind/listen, unix
sockets; signals to processes outside the sandbox; `ps` (lists nothing);
`osascript`, `open`, `security`, `pbpaste`, `screencapture`, `defaults` (they
exec but every mach-lookup is denied); pty allocation and `/dev/tty`.

Findings that change A2 / A5:

1. **No mach-lookup, iokit or global `file-read-metadata` is needed.** Metadata
   scoped to the ancestors of each allowed path is enough (`realpath`, `getcwd`
   need it). Existence probing is closed: `os.path.exists("~/.ssh")` returns
   False. The plan's assumed parity gap (leaking `$HOME` top-level names) does
   not exist with this profile.
2. **Symlinked interpreters need each link allowed.** The venv's `python3`
   points through `/opt/homebrew/opt/python@3.14` (a symlink) into the Cellar.
   Without metadata access to that link, exec fails and PATH search falls
   through to `/usr/bin/python3`, Apple's Xcode shim. A5 must resolve the chain
   and emit one literal per link.
3. **`/usr/bin` shims** (`git`, `cc`, `python3`) fail under the sandbox
   (`/var/select/developer_dir`). Put the real Command Line Tools `usr/bin`
   ahead of `/usr/bin` on PATH and allow that tree. git also needs the
   `/private/etc` metadata rule (EPERM on `/etc/gitconfig` is fatal, ENOENT is not).
4. **Rule order only matters between allow and deny.** A read-write child of a
   read-only parent works in either order (allows union). A read-only child of
   a read-write parent needs an explicit `(deny file-write* (subpath …))`
   AFTER the parent's allow; before it, the write is allowed. The deny also
   blocks renaming the protected directory. This is how a venv inside a
   writable workspace stays read-only.
5. **Paths must be canonical.** A `/tmp/…` parameter silently matches nothing
   (fails closed). A parameter the profile references but the argv omits is a
   compile error (fails closed). Quotes, spaces, `$`, `#` and parentheses in a
   `-D` value are safe. `--` before the command is accepted.
6. **Child stdio must be pipes.** With stdout redirected to a file outside the
   allowlist, `cat` fails (`fstat` on the inherited fd is path-checked).
   `process.rs` already uses pipes.
7. **`/bin/sh` reads `/private/var/select/sh`** on every start; without the
   literal rule each shell prints an error (it still runs).
8. **`/dev/stdout`, `/dev/stderr`, `/dev/stdin`, `/dev/fd/N`** need their own
   rule or common shell idioms and process substitution break.
9. **POSIX IPC.** Semaphores are needed by `multiprocessing` and joblib; names
   are library-specific (`/mp-…`, `/loky-…`, `/joblib-…`), so they are allowed
   unfiltered (they carry no data). Shared memory is name-filtered to Python's
   `/psm_` prefix; a foreign name is denied. torch will need its own prefix (S3/A8).
10. **Directory services stay denied**: `getpwuid` fails and git cannot guess an
    author. Set `USER`/`LOGNAME` and pass git identity explicitly.
11. **Time zone is UTC inside the sandbox** (`/etc/localtime` unreadable), and
    literal `/tmp/x` writes fail (use `$TMPDIR`). Linux gives a private tmpfs
    `/tmp`, so scripts that hardcode `/tmp` behave differently on macOS.
12. Overhead: about 5 ms per sandboxed exec (`/usr/bin/true` 1.8 ms plain,
    7.1 ms under `sandbox-exec`).

### S4 — memory and process-count watchdog: WORKS, with two corrections

Prototype: child in its own process group; every poll, `proc_listpgrppids`
then `proc_pid_rusage(RUSAGE_INFO_V4).ri_phys_footprint` summed over the group.
All three are in the `libc` crate.

Memory, limit 512 MB:

| Probe | Poll | Footprint when caught |
|---|---|---|
| `bytearray(10**10)` (the plan's probe) | 250 ms | 2479 MB |
| `b"x"*10**10` | 250 ms | 3278 MB |
| same | 100 ms | 1283 MB |
| same | 50 ms | 613 MB |
| same | 20 ms | 861 MB (interpreter start-up dominates) |
| +64 MB every 50 ms | 250 ms | 518 MB |
| 8 children × 100 MB | 250 ms | 844 MB (group sum works) |

Memory fills at roughly 10–13 GB/s on this machine, so overshoot is about
that rate times the poll interval. After SIGKILL the group is empty within
15–55 ms (longer with a larger footprint).

Process count, cap 64, poll 250 ms:

| Probe | Result |
|---|---|
| 300 background `sleep`s | caught at 301 processes, no leftovers |
| real fork bomb, repeated `kill(-pgid, SIGKILL)` only | **NOT contained**: 418 kill rounds over 10 s, 290 processes still alive and re-forking |
| real fork bomb, SIGSTOP rounds until the count is stable, then SIGKILL | contained: caught at 343, frozen at 410 after 9 rounds (162 ms), one kill round, no leftovers |

Findings that change A3 / A4 / A9:

1. **Kill by freezing first.** A SIGKILL loop loses to a fork bomb. Send
   `SIGSTOP` to the group until the member count stops changing (stopped
   processes cannot fork), then `SIGKILL`. Use this for every group kill.
2. **`RLIMIT_AS` cannot be set at all**: `setrlimit` returns EINVAL
   (`RLIMIT_DATA` and `RLIMIT_RSS` also refuse). `process.rs::spawn_and_wait`
   turns a failed `setrlimit` into a spawn error, so on macOS it must be called
   with `rlimit_as = None`.
3. **`RLIMIT_NPROC` is a useful backstop after all.** It is per-UID, but set to
   (the user's current process count + N) in `pre_exec` it capped a 300-process
   storm at 60 and the fork bomb at about 400. It is soft both ways (other apps
   starting or exiting move the headroom), so the watchdog stays primary. All
   bomb runs here had it at +400; growth without it was not measured.
4. **`RLIMIT_CPU` is enforced but per process** (SIGXCPU at 1.0 s; four
   children each got their own second). It does not bound a group; only the
   wall-clock timeout does.
5. **The plan's fork-bomb string is a no-op on macOS**: `/bin/sh` rejects `:`
   as a function name. Use `sh -c 'b(){ b|b& };b'`.
6. **A child that starts its own session escapes.** A `start_new_session=True`
   child holding 300 MB was invisible to the watchdog (limit 64 MB never
   tripped) and survived the group kill. This is what `cli.py launch` does.
   A3's decision on detached runs must cover accounting as well as lifetime.
7. Not measured: CPU cost of polling, behaviour under memory pressure.

### S5 — UniFFI round trip: WORKS as package tests, no app yet

`scripts/build-xcframework.sh` builds `LlungKitFFI.xcframework` with three
slices (macOS arm64, iOS arm64, iOS simulator arm64) and the Swift bindings.
`apple/LlungKit/Tests` starts the real client, registers an account, waits for
`ready` over the callback interface, and sends `/tools`. It passes with
`swift test` on macOS and with
`xcodebuild test -scheme LlungKit -destination 'platform=iOS Simulator,…'` on
an iPhone 17 simulator (iOS 26.3). On iOS it also checks that spawning an agent
answers "agents run on a desktop peer".

1. **The static library needs `SystemConfiguration` linked explicitly**
   (reachability and interface lookups in the network stack). `swift build` of
   the library alone does not show this; the first executable link does. It is
   in `Package.swift` with `Security`.
2. **C and assembly objects default to the SDK's OS version** (27.2), which the
   linker warns about against the package's macOS 14 / iOS 17 minimum. The
   build script sets `MACOSX_DEPLOYMENT_TARGET` and `IPHONEOS_DEPLOYMENT_TARGET`.
3. The iOS slices contain no wasmtime symbols (`nm`); the macOS slice does.
4. Not covered: a SwiftUI app target, a signed build, a physical device. The
   iOS device slice is built and linked into nothing yet.

Left on this machine by S1: an empty container directory
`~/Library/Containers/dev.llung.spike.s1` (macOS refuses to delete its metadata
file from a terminal; Finder can remove it).
