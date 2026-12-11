#!/usr/bin/env bash
#
# B4: build `Llung.app`, the SwiftUI macOS app.
#
#   scripts/build-macos-app.sh [output-dir]      (default: dist)
#   open dist/Llung.app
#
# Steps: build the Rust core into `apple/LlungKit/LlungKitFFI.xcframework`
# when that is missing, build the `Llung` executable of `apple/Llung`
# in release mode, assemble `Llung.app` around it and sign it.
#
# An existing XCFramework is used as it is: after changing Rust code,
# run with LLUNG_REBUILD_CORE=1 (or run scripts/build-xcframework.sh).
#
# macOS only: needs Xcode and a Rust toolchain with the
# aarch64-apple-darwin target.
#
# Environment:
#   LLUNG_REBUILD_CORE    1 → rebuild the XCFramework first
#   LLUNG_APPLE_TARGETS   Rust targets for that rebuild (default: this
#                         Mac only; see scripts/build-xcframework.sh)
#   LLUNG_SIGN_IDENTITY   codesign identity (default "-": ad hoc)
#   LLUNG_APP_VERSION     version shown in the bundle (default 0.1.0)

set -euo pipefail

die() { echo "build-macos-app: $*" >&2; exit 1; }
info() { echo "==> $*" >&2; }

[[ "$(uname -s)" == "Darwin" ]] || die "macOS only"
command -v swift >/dev/null || die "swift not found: install Xcode"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/dist}"
KIT="$ROOT/apple/LlungKit"
PACKAGE="$ROOT/apple/Llung"
IDENTITY="${LLUNG_SIGN_IDENTITY:--}"
VERSION="${LLUNG_APP_VERSION:-0.1.0}"

if [[ "${LLUNG_REBUILD_CORE:-0}" == "1" || ! -d "$KIT/LlungKitFFI.xcframework" ]]; then
  info "building the Rust core"
  LLUNG_APPLE_TARGETS="${LLUNG_APPLE_TARGETS:-aarch64-apple-darwin}" \
    "$ROOT/scripts/build-xcframework.sh" "$KIT"
else
  info "using the existing LlungKitFFI.xcframework (LLUNG_REBUILD_CORE=1 rebuilds it)"
fi

info "building the app executable"
swift build -c release --package-path "$PACKAGE" --product Llung
BIN="$(swift build -c release --package-path "$PACKAGE" --show-bin-path)/Llung"
[[ -x "$BIN" ]] || die "no executable at $BIN"

APP="$OUT/Llung.app"
info "assembling $APP"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN" "$APP/Contents/MacOS/Llung"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key><string>en</string>
  <key>CFBundleExecutable</key><string>Llung</string>
  <key>CFBundleIdentifier</key><string>dev.llung.Llung</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>CFBundleName</key><string>Llung</string>
  <key>CFBundleDisplayName</key><string>llung</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.social-networking</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSPrincipalClass</key><string>NSApplication</string>
  <key>NSLocalNetworkUsageDescription</key><string>llung finds and talks to peers on your local network.</string>
  <key>NSBonjourServices</key>
  <array>
    <string>_p2p._udp</string>
  </array>
</dict>
</plist>
PLIST

info "signing with identity '$IDENTITY'"
codesign --force --sign "$IDENTITY" "$APP"
codesign --verify --strict "$APP" || die "the signature does not verify"

info "done: $APP"
echo "Run it:  open \"$APP\""
