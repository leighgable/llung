# B4 notes — the SwiftUI macOS app

Implements `APPLE-PLATFORMS-PLAN.md` §B4 on macOS 26.7 / Xcode 27.2. Builds
on B3 (`B3-NOTES.md`).

## Build and run

    ./scripts/build-macos-app.sh        # → dist/Llung.app (ad hoc signed)
    open dist/Llung.app

The script builds `apple/LlungKit/LlungKitFFI.xcframework` when it is
missing and otherwise uses it as it is: after changing Rust code run it with
`LLUNG_REBUILD_CORE=1`. For development, `swift run --package-path apple/Llung`
starts the same executable without a bundle.

The app opens the desktop account, `account/node.db` under
`~/Library/Application Support/llung` (or `LLUNG_DATA_DIR`) — the account the
tui and cli use. They share one database and one machine identity, so run one
of them at a time.

## Layout

| Path | Role |
|---|---|
| `apple/Llung/Package.swift` | `LlungUI` (library, macOS 14 / iOS 17), `Llung` (macOS executable), `LlungUITests` |
| `Sources/LlungUI/Model/Timeline.swift` | chat rows reduced from core events |
| `Sources/LlungUI/Model/AppModel.swift` | app state, event loop, actions, input picker |
| `Sources/LlungUI/Model/Markdown.swift` | block parser (code, headings, lists, quotes, tables) |
| `Sources/LlungUI/Model/SettingsModel.swift` | settings window state |
| `Sources/LlungUI/Model/ImageStore.swift` | images from the core's media cache |
| `Sources/LlungUI/Views/` | window, sidebar, rows, input, sheets, settings |
| `Sources/Llung/LlungApp.swift` | scenes, menu commands, launch and quit |
| `scripts/build-macos-app.sh` | release build, bundle, Info.plist, codesign |

No app logic is in Swift. The model forwards actions to the core and folds
`FfiEvent`s into rows; every command still goes through the core's command
table (`submit`).

## Screens

- **Registration**: name and optional picture.
- **Sidebar**: topics with unread counts and a join field; local agents with
  their live status (context menu: stop, status); peers with avatar and a
  direct/relay mark (context menu: copy id, invite).
- **Chat**: one row per message, grouped by sender. Markdown is drawn as
  native text blocks; code blocks have a copy button. Image attachments are
  drawn from the media cache. Tool calls are foldable monospace panels that
  fill in when the response arrives; short output and plots start open.
  Live agent output shows as a growing row, replaced by the final message.
  Command output is monospace. "Load earlier messages" pages back 200 at a time.
- **Input**: Return sends. The picker offers command names, `/agent spawn`
  and `/compact` options and file paths (↑↓, Tab, Return, Esc). The
  paperclip sends an image. The status row under the input is the core's
  (topic, context size).
- **Sheets**: agent spawn (backend, model, thinking, save); permission prompt
  (deny / allow once / always allow, local and forwarded prompts); API key
  entry (`/key set <provider>`).
- **Settings**: model server (URL, model, tool-call format, live check of
  what the server lists), interpreter directories, agent places, API keys,
  relays (read at launch; `LLUNG_RELAY` applies while the list is empty).

## Core and bridge additions

- `llung-client`: `completion::COMMANDS` and `for_command` (command-name
  picker; the tui does not call it), `spawn_backends`, `thinking_levels`;
  `ClientCore::focus_topic_view` (the tui's view resolution, now shared) and
  `topic_history`; `local::{places_view, runtime_view, model_server_status}`.
- `agent-api`: `settings::{View, Value, Origin, InterpreterDir, ServerStatus}`,
  `places::{View, PlaceView}`. `agent::settings::describe` is built on `view`.
- `llung-ffi`:
  - `FfiEvent::Stream` carries `topic` and `sender_id`.
  - `request_history(limit)` answers with a `History` event, so the reload is
    ordered with the live events around it.
  - `image(cid)`, `key_status()`, `model_server_status()`,
    `shutdown_and_wait(secs)`.
  - Free functions: `completions`, `spawn_options`, `runtime_settings`,
    `change_runtime`, `places`, `change_places`.
  - The actor refreshes the status row on its tick.
- `LlungKit`: wrappers for the new calls and `ClientConfig.desktopAccount`.

## Verified on this Mac

- `swift test` in `apple/Llung`: 40 tests pass, 6 more skip without their
  environment variables.
  - Reducer, markdown, input and model tests with a fake client.
  - `LiveCoreTests`: the model on the real core with a temporary account
    registers, sends, runs `/help`, switches topics and reloads history.
- `LLUNG_LIVE_AGENT=1 … swift test --filter LiveAgentTests` against LM Studio:
  spawn on `backend=llamacpp`, live output row, final reply, no stream row
  left over.
- `LLUNG_SNAPSHOT_DIR=… swift test --filter SnapshotTests` renders the main
  window, sidebar, registration, sheets and settings off screen to PNG; the
  renders were read by eye.
- `dist/Llung.app/Contents/MacOS/Llung` on a scratch account: one window, the
  account database open, TCP/QUIC/mDNS sockets listening, exit status 0 on
  SIGTERM.
- `xcodebuild build -scheme LlungUI` for the iOS simulator succeeds.
- `swift test` in `apple/LlungKit` and its `xcodebuild test` on an iPhone 17
  simulator still pass with the extended bridge.
- `cargo test --workspace`: 639 pass, 3 ignored.

## Not verified

Nobody has clicked through the app: this session could not take screenshots
of, or send input to, a running window. Unchecked by hand:

- key handling in the input (picker keys, Return, line breaks, focus);
- scrolling: staying at the bottom while messages arrive, position after
  "Load earlier messages";
- sheets appearing and closing in a real window, the file pickers;
- the settings tabs other than the first, which no render covers;
- the Keychain from the app: a key stored by the tui belongs to a different
  binary, so macOS asks before the app may read it;
- two peers, image transfer and avatars with real data.

## Not done

- `/branch` and `/theme` answer "that command belongs to the terminal UI".
- No log file: the bridge installs no tracing subscriber.
- No app icon, no notarization, no hardened runtime (M4). Hardened runtime
  will need the JIT entitlement for wasmtime.
- No Xcode project. iOS (B5) needs one for its app target; `LlungUI`
  already compiles for iOS.
- Launched from Finder the app's working directory is `/`, so the agent
  workspace defaults to the home directory until one is chosen in
  Settings › Places. The spawn sheet shows the workspace in force.
- The spawn sheet's backend descriptions come from the completion catalogue
  and name the original default server (`:9931`, SenseNova), whatever the
  saved URL is.
