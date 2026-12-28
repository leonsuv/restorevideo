#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> [1/4] Generiere App-Icons (.icns + .ico) …"
uv run python scripts/generate_icons.py

echo "==> [2/4] Baue React Studio Frontend (desktop-ui/dist) …"
cd "$ROOT/desktop-ui"
npm run build

echo "==> [3/4] Kompiliere native macOS arm64 Rust-Shell (WebKit) …"
cd "$ROOT/desktop-shell"
cargo build --release

echo "==> [4/4] Erzeuge macOS Application Bundle (dist/RestoreVideo.app) …"
APP_DIR="$ROOT/dist/RestoreVideo.app"
rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"

cp "$ROOT/desktop-shell/target/release/restorevideo-studio" "$APP_DIR/Contents/MacOS/restorevideo-studio"
chmod +x "$APP_DIR/Contents/MacOS/restorevideo-studio"

if [[ -f "$ROOT/desktop-shell/icons/RestoreVideo.icns" ]]; then
  cp "$ROOT/desktop-shell/icons/RestoreVideo.icns" "$APP_DIR/Contents/Resources/RestoreVideo.icns"
fi

VERSION="$(python3 -c 'import tomllib, pathlib; print(tomllib.loads(pathlib.Path("pyproject.toml").read_text())["project"]["version"])' 2>/dev/null || echo "0.1.0")"

printf "%s\n" "$ROOT" > "$APP_DIR/Contents/Resources/project_root.txt"

cat > "$APP_DIR/Contents/Info.plist" << PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>RestoreVideo</string>
  <key>CFBundleDisplayName</key>
  <string>RestoreVideo Studio</string>
  <key>CFBundleIdentifier</key>
  <string>dev.restorevideo.studio</string>
  <key>CFBundleVersion</key>
  <string>${VERSION}</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleExecutable</key>
  <string>restorevideo-studio</string>
  <key>CFBundleIconFile</key>
  <string>RestoreVideo</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSAppTransportSecurity</key>
  <dict>
    <key>NSAllowsLocalNetworking</key>
    <true/>
  </dict>
</dict>
</plist>
PLIST

codesign --force --deep --sign - "$APP_DIR" >/dev/null 2>&1 || true

echo "✓ Fertig: $APP_DIR"
