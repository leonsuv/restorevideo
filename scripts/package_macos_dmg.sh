#!/usr/bin/env bash
# Build a portable, path-leak-free macOS Apple Silicon (.dmg) for GitHub Releases.
# Bundles RestoreVideo.app with self-contained Contents/Resources/engine + static Metal C++ binaries
# (sd-cli & llama-mtmd-cli) and an /Applications drag-and-drop symlink via built-in `hdiutil`.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VERSION="$(uv run python -c 'import tomllib, pathlib; print(tomllib.loads(pathlib.Path("pyproject.toml").read_text())["project"]["version"])' 2>/dev/null || echo "0.1.0")"
echo "==> Packaging RestoreVideo Studio v${VERSION} (macOS arm64 .dmg) …"

echo "==> [1/5] Generating macOS .icns icon …"
uv run python scripts/generate_icons.py

if [[ ! -f "$ROOT/desktop-ui/dist/index.html" ]] || [[ "${1:-}" == "--rebuild-ui" ]]; then
  echo "==> [2/5] Building React Studio UI (desktop-ui/dist) …"
  (cd "$ROOT/desktop-ui" && npm install && npm run build)
else
  echo "==> [2/5] Using pre-built desktop-ui/dist (pass --rebuild-ui to recompile) …"
fi

echo "==> [3/5] Building static Apple Metal arm64 C++ runtimes (sd-cli & llama-mtmd-cli) …"
STAGE_BIN="$ROOT/dist/_macos_bin_stage"
mkdir -p "$STAGE_BIN"

if [[ ! -x "$STAGE_BIN/sd-cli" ]]; then
  rm -rf "$ROOT/.build_tmp/sdcpp_static"
  git clone --depth 1 --recurse-submodules --shallow-submodules https://github.com/leejet/stable-diffusion.cpp.git "$ROOT/.build_tmp/sdcpp_static"
  cmake -S "$ROOT/.build_tmp/sdcpp_static" -B "$ROOT/.build_tmp/sdcpp_static/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DBUILD_SHARED_LIBS=OFF \
    -DSD_METAL=ON \
    -DSD_WEBP=OFF \
    -DSD_WEBM=OFF
  cmake --build "$ROOT/.build_tmp/sdcpp_static/build" --config Release --target sd-cli -j8
  cp "$ROOT/.build_tmp/sdcpp_static/build/bin/sd-cli" "$STAGE_BIN/sd-cli"
  strip -x "$STAGE_BIN/sd-cli" || true
  rm -rf "$ROOT/.build_tmp/sdcpp_static"
fi

if [[ ! -x "$STAGE_BIN/llama-mtmd-cli" ]]; then
  rm -rf "$ROOT/.build_tmp/llamacpp_static"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$ROOT/.build_tmp/llamacpp_static"
  cmake -S "$ROOT/.build_tmp/llamacpp_static" -B "$ROOT/.build_tmp/llamacpp_static/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_METAL=ON \
    -DGGML_METAL_EMBED_LIBRARY=ON \
    -DLLAMA_CURL=OFF
  cmake --build "$ROOT/.build_tmp/llamacpp_static/build" --config Release --target llama-mtmd-cli -j8
  cp "$ROOT/.build_tmp/llamacpp_static/build/bin/llama-mtmd-cli" "$STAGE_BIN/llama-mtmd-cli"
  strip -x "$STAGE_BIN/llama-mtmd-cli" || true
  rm -rf "$ROOT/.build_tmp/llamacpp_static"
fi

if [[ ! -x "$STAGE_BIN/realesrgan/realesrgan-ncnn-vulkan" ]]; then
  mkdir -p "$STAGE_BIN/realesrgan"
  curl -LsSf -o "$ROOT/.build_tmp/esr_macos.zip" "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-macos.zip"
  unzip -qo "$ROOT/.build_tmp/esr_macos.zip" -d "$STAGE_BIN/realesrgan"
  chmod +x "$STAGE_BIN/realesrgan/realesrgan-ncnn-vulkan"
  rm -f "$ROOT/.build_tmp/esr_macos.zip"
fi

if [[ ! -x "$STAGE_BIN/rife/rife-ncnn-vulkan" ]]; then
  mkdir -p "$STAGE_BIN/rife"
  curl -LsSf -o "$ROOT/.build_tmp/rife_macos.zip" "https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-macos.zip"
  rm -rf "$ROOT/.build_tmp/rife_ext"
  unzip -qo "$ROOT/.build_tmp/rife_macos.zip" -d "$ROOT/.build_tmp/rife_ext"
  RIFE_INNER="$(find "$ROOT/.build_tmp/rife_ext" -maxdepth 1 -mindepth 1 -type d | head -n 1)"
  cp "$RIFE_INNER/rife-ncnn-vulkan" "$STAGE_BIN/rife/"
  cp -R "$RIFE_INNER/rife-v4.6" "$STAGE_BIN/rife/"
  chmod +x "$STAGE_BIN/rife/rife-ncnn-vulkan"
  rm -rf "$ROOT/.build_tmp/rife_macos.zip" "$ROOT/.build_tmp/rife_ext"
fi

echo "   Checking dynamic linkage (must only link macOS system frameworks / /usr/lib):"
otool -L "$STAGE_BIN/sd-cli" "$STAGE_BIN/llama-mtmd-cli"
if otool -L "$STAGE_BIN/sd-cli" "$STAGE_BIN/llama-mtmd-cli" | grep -E "/opt/homebrew|/usr/local"; then
  echo "ERROR: Non-portable Homebrew dylib detected in staged C++ binaries!" >&2
  exit 1
fi

echo "==> [4/5] Compiling native macOS arm64 Rust WebKit shell …"
(cd "$ROOT/desktop-shell" && cargo build --release)

DMG_STAGE="$ROOT/dist/_dmg_stage"
APP_DIR="$DMG_STAGE/RestoreVideo.app"
ENGINE_DIR="$APP_DIR/Contents/Resources/engine"
rm -rf "$DMG_STAGE"
mkdir -p "$APP_DIR/Contents/MacOS" "$ENGINE_DIR/bin" "$ENGINE_DIR/src" "$ENGINE_DIR/desktop-ui"

cp "$ROOT/desktop-shell/target/release/restorevideo-studio" "$APP_DIR/Contents/MacOS/restorevideo-studio"
strip -x "$APP_DIR/Contents/MacOS/restorevideo-studio" || true
chmod +x "$APP_DIR/Contents/MacOS/restorevideo-studio"

if [[ -f "$ROOT/desktop-shell/icons/RestoreVideo.icns" ]]; then
  cp "$ROOT/desktop-shell/icons/RestoreVideo.icns" "$APP_DIR/Contents/Resources/RestoreVideo.icns"
fi

cp "$ROOT/pyproject.toml" "$ROOT/README.md" "$ENGINE_DIR/"
cp -R "$ROOT/src/restorevideo" "$ENGINE_DIR/src/restorevideo"
find "$ENGINE_DIR/src" -name "__pycache__" -o -name "*.pyc" | xargs rm -rf || true
cp -R "$ROOT/desktop-ui/dist" "$ENGINE_DIR/desktop-ui/dist"
cp "$STAGE_BIN/sd-cli" "$ENGINE_DIR/bin/sd-cli"
cp "$STAGE_BIN/llama-mtmd-cli" "$ENGINE_DIR/bin/llama-mtmd-cli"
cp -R "$STAGE_BIN/realesrgan" "$ENGINE_DIR/bin/realesrgan"
cp -R "$STAGE_BIN/rife" "$ENGINE_DIR/bin/rife"
chmod +x "$ENGINE_DIR/bin/sd-cli" "$ENGINE_DIR/bin/llama-mtmd-cli" "$ENGINE_DIR/bin/realesrgan/realesrgan-ncnn-vulkan" "$ENGINE_DIR/bin/rife/rife-ncnn-vulkan"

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

if grep -rnI "/Users/" "$APP_DIR/Contents"; then
  echo "ERROR: Personal /Users/ path leaked into RestoreVideo.app bundle!" >&2
  exit 1
fi

codesign --force --deep --sign - "$APP_DIR"
ln -s /Applications "$DMG_STAGE/Applications"

echo "==> [5/5] Creating compressed UDZO disk image dist/RestoreVideo-macOS-arm64.dmg …"
DMG_OUT="$ROOT/dist/RestoreVideo-macOS-arm64.dmg"
rm -f "$DMG_OUT"
hdiutil create \
  -volname "RestoreVideo Studio ${VERSION}" \
  -srcfolder "$DMG_STAGE" \
  -ov \
  -format UDZO \
  "$DMG_OUT"

rm -rf "$DMG_STAGE"
ls -lh "$DMG_OUT"
echo "✓ Built portable macOS DMG: $DMG_OUT"
echo "  Upload to existing v${VERSION} release (WITHOUT deleting Windows assets!):"
echo "  gh release upload v${VERSION} \"$DMG_OUT\" --clobber"
