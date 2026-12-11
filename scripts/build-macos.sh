#!/usr/bin/env bash
# Pure-cargo macOS build — no Nix on the target machine.
# (APPLE-PLATFORMS-PLAN.md: dev-with-Nix is the Darwin dev path; this is
# the friend-laptop path: TUI as a chat/remote peer while Track A lands.)
#
#   ./scripts/build-macos.sh          # build + assemble dist/llung-macos
#   ./dist/llung-macos/llung          # run the TUI from any workspace dir
#
# What works today on macOS (cargo only):
#   - TUI/CLI chat peer, p2p, relay, remote agent control + permission
#     approval (C1–C7): agents run on the Linux host, the Mac drives them.
#   - wasm tools (runtime-tools bundled below), pdf helper (llung-pdf).
#   - API keys in the login Keychain (A6): `/key set <provider>`. A
#     rebuilt unsigned binary counts as a new app, so macOS asks before
#     releasing a stored key; LLUNG_<PROVIDER>_API_KEY skips the Keychain.
#   - Local models: any OpenAI-compatible server. llama-server on :9931
#     is the default (`llama-server -m model.gguf --port 9931 -ngl 99`,
#     Metal); for LM Studio / Ollama set LLUNG_LLAMA_URL, e.g.
#     LLUNG_LLAMA_URL=http://localhost:1234/v1 (see README).
# What does NOT (plan Track A, not yet implemented):
#   - Local sandboxed agent tools: seatbelt.rs is the A1 skeleton and
#     refuses every run (rule 6). LLUNG_SANDBOX=off is the only explicit,
#     unconfined escape hatch — do not use it on a machine you care about.
set -euo pipefail

[ "$(uname -s)" = "Darwin" ] || { echo "error: macOS only (Linux: use the flake)"; exit 1; }
cd "$(dirname "$0")/.."

# Toolchain: nightly, matching the flake's rustToolchain. rustup keeps it
# current; without rustup fall back to whatever cargo is on PATH.
CARGO=(cargo)
if command -v rustup >/dev/null 2>&1; then
  rustup toolchain install nightly --profile minimal
  CARGO=(cargo +nightly)
fi
command -v "${CARGO[0]}" >/dev/null 2>&1 || {
  echo "error: no cargo. Install rustup: https://rustup.rs (or: brew install rustup)"
  exit 1
}
cc --version >/dev/null 2>&1 || {
  echo "error: no C compiler. Install Command Line Tools: xcode-select --install"
  exit 1
}

# Plain cargo: rusqlite/zstd build their bundled C sources (the nixpkgs
# un-vendoring env vars are flake-only), reqwest is rustls — no openssl,
# no pkg-config, no system deps beyond the CLT.
"${CARGO[@]}" build --release --manifest-path llung/Cargo.toml \
  -p tui -p cli -p llung-pdf

# Layout mirrors the flake package so agent::paths finds everything
# exe-relative: <exe dir>/../share/llung/runtime-tools; llung-pdf is
# found on PATH (sandbox/pdf.rs::helper).
dist=dist/llung-macos
mkdir -p "$dist/bin" "$dist/share/llung"
cp llung/target/release/tui llung/target/release/llung-cli llung/target/release/llung-pdf "$dist/bin/"
ln -sf tui "$dist/bin/llung"
rm -rf "$dist/share/llung/runtime-tools"
cp -R llung/runtime-tools "$dist/share/llung/runtime-tools"

# Launchers: prepend bin/ to PATH (pdf helper + interpreters resolve by
# name), then exec the real binary — current_exe() resolves symlinks, so
# the exe-relative runtime-tools lookup still works from any cwd.
for name in llung llung-cli; do
  cat > "$dist/$name" <<EOF
#!/usr/bin/env bash
dir="\$(cd "\$(dirname "\$0")" && pwd)"
export PATH="\$dir/bin:\$PATH"
exec "\$dir/bin/$name" "\$@"
EOF
  chmod +x "$dist/$name"
done

echo
echo "built: $dist/llung (TUI), $dist/llung-cli"
echo "note:  local agent tools refuse until plan A2 (Seatbelt) lands;"
echo "       spawn agents on the Linux host and drive them remotely."
echo "keys:  /key set anthropic (Keychain), or export LLUNG_ANTHROPIC_API_KEY=…"
