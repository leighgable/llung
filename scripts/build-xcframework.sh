#!/usr/bin/env bash
#
# B3: build `LlungKit` — the Swift package that wraps `llung-ffi`.
#
#   scripts/build-xcframework.sh [output-dir]
#
# Output layout (default `apple/LlungKit`):
#
#   LlungKitFFI.xcframework/          static libs + the UniFFI C header
#   Package.swift                     (committed; not overwritten)
#   Sources/LlungKit/LlungKit.swift    (committed; the AsyncStream bridge)
#   Sources/LlungKit/llung_ffi.swift   (GENERATED; gitignored)
#
# macOS only: needs Xcode (`xcodebuild`) and the Apple Rust targets,
# which flake.nix adds to `rustToolchain` on Darwin (`nix develop`).
# Xcode deliberately stays outside Nix.
#
# Environment:
#   LLUNG_APPLE_TARGETS   space-separated target triples to build
#                         (default: device + simulator + Apple silicon mac)
#   LLUNG_INCLUDE_INTEL   1 → also build x86_64-apple-darwin
#   MACOSX_DEPLOYMENT_TARGET / IPHONEOS_DEPLOYMENT_TARGET
#                         minimum OS versions (default: 14.0 / 17.0)

set -euo pipefail

die() { echo "build-xcframework: $*" >&2; exit 1; }
info() { echo "==> $*" >&2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/apple/LlungKit}"
CRATE=llung-ffi
LIB_NAME=libllung_ffi

DEFAULT_TARGETS="aarch64-apple-darwin aarch64-apple-ios aarch64-apple-ios-sim"
TARGETS="${LLUNG_APPLE_TARGETS:-$DEFAULT_TARGETS}"
if [[ "${LLUNG_INCLUDE_INTEL:-0}" == "1" ]]; then
  TARGETS="$TARGETS x86_64-apple-darwin"
fi

# ── Preconditions ────────────────────────────────────────────────────
[[ "$(uname -s)" == "Darwin" ]] \
  || die "must run on macOS (needs xcodebuild and the Apple SDKs)"
command -v cargo >/dev/null || die "cargo not found — enter the devShell: nix develop"
command -v xcodebuild >/dev/null \
  || die "xcodebuild not found — install Xcode and run: xcode-select --install"

SYSROOT="$(rustc --print sysroot)"
HOST="$(rustc -vV | sed -n 's|^host: ||p')"
[[ -n "$HOST" ]] || die "could not determine the host triple"

for t in $TARGETS; do
  [[ -d "$SYSROOT/lib/rustlib/$t" ]] \
    || die "rust target '$t' is not installed.
       In the flake devShell it comes from rustToolchain (flake.nix); otherwise:
         rustup target add $t"
done
# The bindgen tool reads the component metadata out of a host cdylib.
[[ " $TARGETS " == *" $HOST "* ]] || TARGETS="$TARGETS $HOST"

# Minimum OS versions for the C and assembly objects in the static
# libraries; keep in step with `platforms` in Package.swift.
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"
export IPHONEOS_DEPLOYMENT_TARGET="${IPHONEOS_DEPLOYMENT_TARGET:-17.0}"

cd "$ROOT/llung"

# ── Build ────────────────────────────────────────────────────────────
info "building $CRATE for: $TARGETS"
for t in $TARGETS; do
  cargo build --release -p "$CRATE" --lib --target "$t"
done
# The bindgen binary itself (host only).
cargo build --release -p "$CRATE" --bin uniffi-bindgen

for t in $TARGETS; do
  [[ -f "target/$t/release/$LIB_NAME.a" ]] \
    || die "missing static lib for $t (expected target/$t/release/$LIB_NAME.a)"
done
DYLIB="target/$HOST/release/$LIB_NAME.dylib"
[[ -f "$DYLIB" ]] || die "missing host cdylib $DYLIB (needed for binding generation)"

# ── Generate the Swift bindings ──────────────────────────────────────
GEN="$(mktemp -d)"
trap 'rm -rf "$GEN"' EXIT
info "generating Swift bindings"
./target/release/uniffi-bindgen "$DYLIB" "$GEN/swift" --language swift

SWIFT_SRC="$GEN/swift/llung_ffi.swift"
HEADER="$GEN/swift/llung_ffiFFI.h"
[[ -f "$SWIFT_SRC" ]] || die "bindgen produced no llung_ffi.swift"
[[ -f "$HEADER" ]] || die "bindgen produced no llung_ffiFFI.h"

# The XCFramework's headers dir: the C header plus a module map, so the
# generated Swift's `#if canImport(llung_ffiFFI)` branch is taken.
HDRS="$GEN/headers"
mkdir -p "$HDRS"
cp "$HEADER" "$HDRS/llung_ffiFFI.h"
cat > "$HDRS/module.modulemap" <<'MODULEMAP'
module llung_ffiFFI {
    header "llung_ffiFFI.h"
    export *
}
MODULEMAP

# ── Assemble the package ─────────────────────────────────────────────
mkdir -p "$OUT/Sources/LlungKit"
[[ -f "$OUT/Package.swift" ]] \
  || die "$OUT/Package.swift is missing — it is committed in the repo; do not delete it"
[[ -f "$OUT/Sources/LlungKit/LlungKit.swift" ]] \
  || die "$OUT/Sources/LlungKit/LlungKit.swift is missing (committed hand-written bridge)"

XC="$OUT/LlungKitFFI.xcframework"
rm -rf "$XC"
info "creating $XC"
args=(-create-xcframework)
for t in $TARGETS; do
  args+=(-library "$ROOT/llung/target/$t/release/$LIB_NAME.a" -headers "$HDRS")
done
args+=(-output "$XC")
# NOTE: if this fails with "both represent two equivalent libraries",
# the iOS device and simulator slices were built without their SDKs
# (same arch, same platform). Make sure the rust targets come from the
# flake toolchain / rustup and that Xcode's SDKs are selected
# (`xcode-select -p`).
xcodebuild "${args[@]}"

cp "$SWIFT_SRC" "$OUT/Sources/LlungKit/llung_ffi.swift"

info "done: $OUT"
cat >&2 <<EOF

LlungKit is ready:
  targets      $TARGETS
  xcframework  $XC
  bindings     $OUT/Sources/LlungKit/llung_ffi.swift

Use it from Xcode (File ▸ Add Package Dependencies ▸ Add Local…) or
from another Swift package:
  .package(path: "apple/LlungKit")

EOF
