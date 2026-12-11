# B3 notes — `llung-ffi` (renamed `ios-bridge`)

Implements `APPLE-PLATFORMS-PLAN.md` §B3. Branch `refactor`. Builds on
B1 (`B1-CLIENT-EXTRACTION.md`) and B2 (`B2-NOTES.md`).

## What landed

**1. Crate rename** `crates/ios-bridge` → `crates/llung-ffi`
(`git mv`, workspace member updated, lib name `llung_ffi`, crate-type
`["lib", "staticlib", "cdylib"]` — `lib` so `cargo test -p llung-ffi`
runs, `staticlib` for the XCFramework, `cdylib` for bindgen metadata).
The placeholder `src/main.rs` ("Hello, world!") is gone; the stale
`package.crate-type` manifest warning with it.

**2. The bridge now sits on `llung-client`** (plan: "depend on
`llung-client` instead of reaching into `llung-core`"). The old
`ios_init` hardcoded `"introductions"` and dropped `_event_rx`; both
are gone:
- topic comes from `ClientConfig.topic`, falling back to
  `llung_client::DEFAULT_TOPIC` — a new single source of truth also
  used by `ClientCore::new` and the CLI's `--topic` default, so the
  literal exists exactly once in the workspace. The network subscribes
  to exactly the topic the UI shows.
- the network event receiver is consumed by the actor's select loop.

**3. Shape** — one `Client` object, one actor task, one runtime:
```
Swift ──(submit/answer/grant/spawn/storeKey/snapshot…)──▶ mpsc<Command>
                                                             │
                              actor thread: rt.block_on(actor.run(…))
                              owns ClientCore + Database + receivers
                                                             │
Swift ◀──(EventListener::on_event ← FfiEvent)── drain() ◀────┘
```
- The actor runs the same select loop the TUI and CLI run: commands,
  network events, agent streams, permission prompts, relay image
  results, and a 250 ms tick for prompt expiry.
- **Why `block_on` on a dedicated thread instead of `rt.spawn`:** the
  SQLite handle in `llung-core` is `RefCell<Connection>` → `!Send`, so
  the actor future cannot be spawned. Same situation as the TUI/CLI
  under `#[tokio::main]`. Tasks the core spawns (agent loops, image
  fetches) still get the worker threads. The database is therefore
  opened INSIDE that thread (`build_actor`), with startup errors
  reported back synchronously over a `std::sync::mpsc` reply channel.
- `runtime()` builds one multi-thread runtime per `Client` and counts
  creations (a second client in one process logs a warning). The plan's
  "one runtime per process" holds for the intended one-client-per-app
  shape; a hard process-wide `OnceLock` is impossible with
  `block_on`-per-client, since a runtime can only be blocked on once at
  a time.
- Reply-style calls (`register`, `snapshot`) use `std::sync::mpsc` +
  `recv_timeout`, never `blocking_recv`/`block_on`, so a Swift thread
  can call them from anywhere without a reactor.

**4. UniFFI surface** (`crates/llung-ffi/src/lib.rs`)
- `Client` — `#[derive(uniffi::Object)]`, `#[uniffi::constructor]
  create(config, listener)`, methods: `submit`, `register`,
  `answer_permission`, `set_grant`, `spawn_agent`, `stop_agents`,
  `store_key`, `delete_key`, `snapshot`, `shutdown`. All sync: the
  async-ness is the event stream (and uniffi's async fns would pull in
  a second runtime via `async-compat`).
- `EventListener` — `#[uniffi::export(with_foreign)] trait … { fn
  on_event(&self, event: FfiEvent) }`, i.e. a Swift-implemented
  callback interface.
- Records: `ClientConfig`, `ClientSnapshot`, `MessageDto`,
  `AttachmentDto`, `PeerDto`, `AgentDto`, `PermissionPromptDto`.
  Enums: `FfiEvent` (16 cases), `MessageKindDto`, `ViewDto`,
  `StreamState`, `PermissionAnswerDto`. Error: `FfiError`
  (`Closed`/`Startup`/`Timeout`, thiserror + `uniffi::Error`).
- DTO mapping is the ONLY transformation in the crate (`ffi_events`,
  `message_dto`, `prompt_dto`) — pinned by unit tests. Terminal-only
  events (`Repaint`, `StatusDirty`) are dropped at the boundary.
- Prompt sheets: `sync_prompt` turns core queue transitions
  (queued → promoted → answered → expired) into exactly one
  `permissionRequested` / `permissionSettled` pair. `PermissionRequest`
  has no id, so identity is a fingerprint (agent_id + effect +
  summary); two byte-identical back-to-back prompts collapse into one
  sheet (the notice text still shows both — documented in the code).

**5. `scripts/build-xcframework.sh`** — builds `--release --lib` for
`aarch64-apple-darwin`, `aarch64-apple-ios`, `aarch64-apple-ios-sim`
(+ `x86_64-apple-darwin` via `LLUNG_INCLUDE_INTEL=1`, override with
`LLUNG_APPLE_TARGETS`), generates the Swift bindings, writes the
headers dir (`llung_ffiFFI.h` + `module.modulemap`), runs
`xcodebuild -create-xcframework`, and drops the generated
`llung_ffi.swift` into the package. Fails early with actionable
messages (not macOS, no `xcodebuild`, missing rust target, missing
`.a`/`.dylib`, missing committed files) and hints at the "two
equivalent libraries" SDK pitfall.

**6. `apple/LlungKit`** — the Swift package (committed parts):
`Package.swift` (binary target `LlungKitFFI` + `LlungKit` target,
macOS 14 / iOS 17) and `Sources/LlungKit/LlungKit.swift`:
`EventBridge` (implements the callback protocol) → `AsyncStream`,
`LlungClient` (`@unchecked Sendable` wrapper with throwing methods,
`shutdown` in `deinit`), and `ClientConfig.standard(...)` resolving
Application Support / models paths in Swift (never `dirs` on iOS).
Generated files are gitignored.

**7. `src/bin/uniffi-bindgen.rs`** — a 40-line generator CLI over
`uniffi_bindgen::library_mode::generate_bindings` (swift/kotlin/
python/ruby, `--format`). uniffi's own `cli` feature was rejected: it
pulls `clap`, which is NOT in the nix vendor set (the build would only
work online). `BindingGenerator` is not dyn-compatible, hence the
generic helper.

**8. `flake.nix`** — `rustToolchain` gains `targets` on Darwin:
`aarch64-apple-darwin`, `x86_64-apple-darwin`, `aarch64-apple-ios`,
`aarch64-apple-ios-sim`. Xcode/`xcodebuild` stay outside Nix (plan).
Linux is unaffected (`targets = []`).

## Verified here (Linux devshell)

- `cargo test --workspace`: green (31 suites; `llung-ffi` adds 5 tests:
  kind/attachment mapping, terminal-event drop, answer round-trip,
  prompt fingerprint fields).
- `cargo build --workspace`: green. `cargo clippy -p llung-ffi`: clean.
- **Bindings really generate:** `cargo build -p llung-ffi --lib` then
  `uniffi-bindgen target/debug/libllung_ffi.so /tmp/gen --language
  swift` → `llung_ffi.swift` (79 KB), `llung_ffiFFI.h`,
  `llung_ffiFFI.modulemap`. Inspected the output: `Client.create(config:
  listener:)`, `protocol EventListener { func onEvent(event:) }`,
  `enum FfiEvent` with associated values, `struct ClientSnapshot`,
  `enum FfiError`. So the whole proc-macro surface (object, foreign
  callback trait, records, fielded enums, error enum) is valid uniffi
  0.28.3 — that is the part most likely to be wrong, and it is checked.
- `nix-instantiate --parse flake.nix` + `nix eval
  .#devShells.x86_64-linux.default.name` → flake still evaluates.
- `bash -n scripts/build-xcframework.sh` → syntax ok.

## NOT verifiable here (needs a Mac) — the risk list for the first M3 run

1. **The script itself.** No `xcodebuild` on Linux. Expect to iterate on
   `xcodebuild -create-xcframework` (device vs simulator slices must
   carry their SDK platform or it reports "two equivalent libraries").
2. **Cross-compiling the C/asm deps for iOS.** `rusqlite` (`bundled` →
   libsqlite3 via `cc`) and libp2p's QUIC provider (`quinn` →
   `aws-lc-rs`/`ring`, which want `cmake`/`nasm`) are the usual
   breakages. If `aws-lc-rs` refuses to cross-build, the fallback is to
   select libp2p's `quic` with the `ring` provider, or drop QUIC on iOS
   and rely on TCP + relays (C8 measures what is needed anyway).
3. **`LlungKit.swift` does not compile here** (no Swift toolchain). It
   is written against the generated API names verified above, but the
   first `swift build` on a Mac is the real check.
4. **Keychain (A6) is not done.** `llung_core::secrets` is
   `#[cfg(not(target_os = "ios"))]` → on macOS it tries the freedesktop
   Secret Service (D-Bus) and will fail; on iOS it is stubbed out. So
   `store_key`/`delete_key`/`key_list` through the bridge do not work
   on Apple platforms until A6 lands the `security-framework` backend.
   `LLUNG_<PROVIDER>_API_KEY` still works. Local models (llama-server,
   no key) are unaffected — which is why plan rule 5 puts them first.
5. **iOS never links `agent`.** The types a frontend exchanges with
   an agent loop live in `crates/agent-api` (spawn config, effect
   tiers, permission prompts, status, `AgentCommand`, `AgentStream`,
   `CompressorConfig`, `places::Change`, model defaults); `agent`
   re-exports them under their old paths. `llung-client` and
   `llung-ffi` depend on `agent-api` everywhere and on `agent` only
   off iOS (`[target.'cfg(not(target_os = "ios"))'.dependencies]`).
   Everything that needs a running agent goes through
   `llung-client/src/local.rs`: tool listing, `/plot`, agent places,
   the status row's context size, sandbox shutdown. On iOS those say
   "agents run on a desktop peer" or do nothing, `spawn_agent` posts
   that notice, and startup restore is skipped. The bridge exports
   `local_agents_supported()` for the UI.

## Bug found by the new end-to-end test (fixed)

`ClientCore::new` ignored `config.chat_topic` and always started in
`DEFAULT_TOPIC`, while `start_network` subscribed the network to
`config.chat_topic`. Any frontend that let the user pick a start topic
showed one topic and listened to another:
- the CLI's `--topic lab` (B2) → UI said `#introductions`, network
  subscribed `lab`;
- the FFI's `ClientConfig.topic` would have done the same.

Fix in `llung-client`: `ClientCore::new` normalizes the configured
topic (trim, strip a leading `#`, empty → `DEFAULT_TOPIC`) and writes
the normalized value back into `config.chat_topic`, so the UI topic and
the subscribed topic are one string. `join_topic` normalizes too, but a
blank name is a no-op there (it must never silently jump to the
default). Covered by `start_topic_comes_from_the_config` and
`join_topic_normalizes_and_dedupes`; verified end-to-end with
`llung-cli --topic '#Lab Room'` (banner and subscription agree).

## Smaller notes

- `llung/ios/Llung/{ContentView,CoreBridge,LlungApp}.swift` are 0-byte
  placeholders from the original spike and are superseded by
  `apple/LlungKit`. Left in place (deleting files is not B3's call);
  suggest removing them in B4.
- The bridge does NOT create accounts implicitly: with no being it
  emits `needsRegistration` and waits for `register(name:avatarPath:)`.
  `--headless`-style hosting is `ClientConfig.restoreAgents = true`
  (desktop); iOS passes `false`.
- `FfiEvent.stream` collapses the four `AgentStream` variants into one
  case with a `StreamState`, so Swift can drive one streaming view.
- `snapshot()` blocks up to 30 s on the actor. If a long agent spawn
  (model probe) is in flight, a Swift call can wait; the timeout turns
  that into `FfiError.timeout` rather than a hang.
