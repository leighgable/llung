# Embedded terminal panes in the llung TUI: feasibility (libghostty-vt)

Question: can the Linux build use libghostty to embed an interactive
terminal (e.g. an ipython REPL) inside the chat, and what would it take?

Verdict: **FEASIBLE, medium effort (~2 focused sessions), low risk.**
The design sketch already in `llung/crates/tui/src/terminal/mod.rs`
("Extending: embedded terminal panes") is the right shape and this
analysis follows it. The only genuinely uncertain part is upstream
packaging state — spike 0 resolves it in under an hour.

## 0. Which library: libghostty-vt, not libghostty

Two related but different things (names are easy to confuse):

- **libghostty** (ghostty-org's own extraction): the terminal core plus
  an *app runtime* (apprt) callback surface and renderer interfaces.
  Powerful, but an apprt implementation is a large surface: windowing,
  GL/Vulkan rendering, fonts. Wrong fit for embedding *inside* ratatui.
- **libghostty-vt** (the standalone VT core, C ABI): parses the byte
  stream and maintains screen state — grid, styles, scrollback, cursor,
  Kitty image payloads — with **no rendering obligations**. That is
  exactly what a ratatui embedder needs: we own the renderer (copy cells
  into the `Buffer`), so the heavy/impossible part (GPU, fonts,
  windowing) never touches us.

The existing repo comment already says `libghostty-vt` — keep that.

## 1. What already exists in this repo (why the fit is good)

- `llung/crates/tui` is ratatui 0.30 + crossterm 0.29 + taffy layout:
  a pane is a `Rect` in a `Buffer` — the natural render target for a
  cell-copy renderer. `taffy_ui::NodeContent` is where a new pane node
  type plugs in.
- `terminal/mod.rs` + `kitty.rs` + `graphics.rs` already solve the
  *host-terminal* side: capability detection, Kitty graphics uploads
  with Unicode placeholders, half-block fallback. Embedded panes can
  re-use `kitty::upload` to forward child-generated Kitty images at
  pane-translated positions — inline images in the REPL "for free" on
  Kitty/ghostty hosts.
- `theme`: ANSI 0-15 → theme palette mapping already exists for the UI;
  apply the same map to pane cells so the REPL matches the chat.
- The Cargo.toml comment already names the gating plan: an opt-in
  `ghostty = ["dep:libghostty-vt-sys"]` feature so default builds never
  need Zig.
- The agent runtime already knows how to pin toolchains and bind store
  closures (`agent/src/sandbox/closure.rs`) — reusable later if panes
  should run *sandboxed* children; v1 panes run host-side processes
  like any local REPL.

## 2. The moving parts (all standard, none exotic)

1. **Zig build in Nix.** The pinned nixpkgs already builds the full
   Ghostty 1.3.1 app with Zig (`nixpkgs#ghostty`), so the toolchain
   (`zig.hook`, pinned compiler) works on this nixpkgs today. The VT
   core is *lighter* than the app: no GTK, no fontconfig/FreeType, no
   GPU — expect a static `libghostty-vt.a` + `ghostty-vt.h` plus libc
   only. Deliverable: `pkgs.libghostty-vt` (~40-line derivation from a
   `flake = false` input), exposing `pkg-config` metadata.
   Gate: NOT in `sharedFor` — only referenced by the feature build.
2. **`-sys` crate** (`llung/crates/libghostty-vt-sys`, ~60 lines):
   `build.rs` via `pkg-config`, `links = "ghostty-vt"`, bindgen at
   build time (or check in generated bindings — preferable: no bindgen
   in the tree's build path).
3. **Safe wrapper** (`tui/src/terminal/vt.rs`, ~300 lines): `Vt::new`,
   `resize(cols, rows)`, `feed(&[u8])` from the PTY, and a `grid`
   accessor yielding styled cells per row. Plus child-input encoding.
4. **PTY** (`portable-pty`, pure Rust): spawn `ipython` (or any shell),
   pump output into the VT, forward encoded keys when the pane is
   focused, resize on taffy relayout (SIGWINCH).
5. **Pane widget** (`tui/src/terminal/pane.rs`, feature-gated):
   - render: copy visible grid cells into the pane `Rect`, mapping
     colors through `Theme`; truecolor/256 passthrough where the theme
     allows.
   - input: crossterm `KeyEvent` → VT byte encoding (arrows, modifiers,
     function keys, bracketed paste). Careful: the *host* pushes CSI u
     keyboard enhancement; the *child* must receive classic encodings —
     translate back on the forwarding path.
   - `TERM` for the child: advertise `xterm-256color` (safe) or ship
     ghostty-vt's terminfo as `xterm-ghostty` if we pass its full
     capability set (prompt_toolkit probes terminfo).
6. **Feature gating / UX without it:** `TerminalPane` trait + a stub
   rendering "embedded terminals need the `ghostty` build", so call
   sites carry no `cfg`s (per the existing sketch).

## 3. Build integration (flake)

- New flake input `ghostty-vt` (`flake = false`; exact upstream repo +
  rev pinned — spike 0 item; llung pins everything, no floating refs).
- A `libghostty-vt` package in `packages` (Linux-only attr, lazy like
  the research outputs: nothing evaluates unless requested).
- `devShells.full` (or an added `devShells.terminal` overlay on
  `default`) adds `libghostty-vt` + `pkg-config` and sets
  `LIBGHOSTTY_VT` env for the `-sys` build script.
- `llungFor { research/terminal = true; }`-style passthrough or a
  `--features tui/ghostty` build flag on the tui crate; the default
  `nix build .#llung` stays Zig-free.
- Static linking preferred: no runtime closure change, and the binary
  works identically inside and outside the devShell.

## 4. Risks and unknowns (ranked)

1. **Upstream state** (only real unknown): exact repo/version, C-ABI
   stability promise, required Zig pin, license (expected MIT — Ghostty
   is MIT — verify). If the C API is still churning, pin a rev and
   regenerate bindings; the wrapper isolates churn to one file.
2. **Zig version drift**: ghostty-vt pins a Zig; nixpkgs ships a finite
   set (`zig_0_13`, `zig_0_14`, ...). Mismatch = package the matching
   Zig from `zig-overlay`-style input or use upstream's nix setup.
   Non-issue if upstream publishes release tarballs with prebuilt
   `libghostty-vt.a` for linux x86_64/aarch64 — check first.
3. **Correctness surface**: full VT fidelity is the point, but prompt
   applications exercise corners (bracketed paste, cursor shape
   reports, DEC modes). ghostty-vt handles the parse; *we* must not lie
   in the child's terminfo. Mitigation: conservative `TERM` first,
   widen later.
4. **Performance**: per-frame grid copy of one pane (~10k cells) is
   trivial; scrollback only when the pane is focused/scrolled. No risk.
5. **Input encoding bugs** are the classic annoyance (alt/meta, IME,
   CSI u round-trip). crossterm's event model covers what the app
   already receives; the encoder is testable as a pure function table.
6. **Sandbox interplay**: panes run host-side; if you later want
   *sandboxed* panes (gpu:torch REPLs in a chat pane), reuse
   `closure.rs` — but that's a separate milestone.

## 5. Alternatives (and why ghostty-vt still wins here)

- **alacritty_terminal crate**: pure Rust, no Zig, mature Grid API.
  Honest competitor. Loses on: Kitty-image passthrough (matplotlib
  `plt.show()` inline in the pane), VT fidelity parity, and cell/style
  details. If spike 0 shows upstream packaging pain, this is the
  fallback with a nearly identical integration shape.
- **wezterm `term` crate**: heavier, pulls more of wezterm's world.
- **tmux control/passthrough**: parses tmux's rendering instead; extra
  process, extra protocol, worse fidelity.
- **Spawn a real terminal window** (ghostty/kitty floating window wired
  to the chat): zero embedding work, but it's a separate window, not
  "in" the chat — different feature.

## 6. Spike plan (step 0 before committing)

1. Confirm upstream: repo, license, latest tag, C API stability
   statement, release artifacts (prebuilt static lib?), required Zig.
2. `nix build` the library from a 40-line derivation; confirm static
   output + header + libc-only linkage.
3. 100-line throwaway Rust bin: pty + vt + print the grid to stdout;
   run `ipython` inside; confirm prompt rendering, colors, history
   editing, bracketed paste, `plt.show()` Kitty payload visibility.
4. Only then: `-sys` crate + feature wiring + pane widget per §2.

Gate: if spike (1) fails (no usable upstream artifact and a Zig pin we
can't cheaply satisfy), pivot to `alacritty_terminal` — the pane/widget
layer above the VT handle is written against a small trait either way,
so the pivot cost is the wrapper (~300 lines), not the integration.

## 7. Design considerations for shared agent/human repl

How It Fits Your Architecture

 • Headless State Engine. libghostty-vt does not draw to the screen or spawn processes; it simply consumes raw bytes from your sandboxed PTYs (Python, Scheme, Futhark) and exposes an in-memory cell grid, cursor state, scrollback, and style attributes.
 • Embedding Inside Your TUI. Because it exposes the exact cell grid (characters, foreground/background colors, bold/italic flags) via ghostty/render.h and ghostty/screen.h, you can read a rectangular slice of the virtual terminal and paint it directly into a pane or widget inside your existing TUI framework (e.g., Ratatui, Bubble Tea, Textual, or custom).
 • Multiplayer & Agent "Pair Programming". Since the terminal state lives in memory as structured data rather than being locked inside a GUI window:
  	• Shared Input. Both you (via your TUI's key encoder) and the agent (via programmatic   input) can write bytes to the same underlying REPL PTY.
	  • Agent Vision. The agent can inspect the clean screen text or semantic prompt marks (OSC 133, which libghostty-vt tracks) via ghostty/formatter.h without dealing with raw ANSI escape noise.
	  • P2P Sync. You can sync either the raw PTY byte stream across your P2P chat layer (so peers run their own libghostty-vt instance locally with zero-latency resizing) or broadcast formatted screen diffs.

Practical Caveats & Things to Wire Up

While libghostty-vt handles the hardest part (terminal state and escape sequence parsing), you are still responsible for the plumbing around it:
 1. PTY Management. You must spawn and manage the pseudo-terminals (openpty/forkpty or language equivalents) for your Python, Scheme, and Futhark sandboxes and pipe their stdout/stderr into ghostty_terminal_vt_write().
 2. Input Re-encoding. When your TUI has focus on the embedded REPL pane, your TUI framework will intercept keystrokes first. You will need to use libghostty-vt's key/mouse encoders (ghostty/key.h, ghostty/mouse.h) to translate those events back into VT escape sequences to send to the REPL's PTY.
 3. Nested Terminal Quirks. Running a terminal emulator inside another terminal (your host TUI) requires translating colors (e.g., downgrading truecolor if the outer terminal doesn't support it) and ensuring your outer TUI reserves a dedicated hotkey (like Ctrl+Space or Esc) to unfocus the REPL pane so you don't get trapped inside readline/vim modes.
