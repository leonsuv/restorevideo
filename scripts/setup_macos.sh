#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> [1/4] Prüfe Homebrew-Pakete (cmake, ninja, llama.cpp, ffmpeg) …"
if ! command -v llama-mtmd-cli >/dev/null 2>&1 || ! command -v cmake >/dev/null 2>&1 || ! command -v ffmpeg >/dev/null 2>&1; then
  brew install cmake ninja llama.cpp ffmpeg
fi

echo "==> [2/4] Synchronisiere Python-3.12-Umgebung via uv …"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
[[ -d .venv ]] || uv venv --python 3.12
uv sync --extra dev

echo "==> [3/4] Kompiliere stable-diffusion.cpp (Apple Metal) nach ./bin/sd-cli …"
if [[ ! -x "$ROOT/bin/sd-cli" ]]; then
  mkdir -p "$ROOT/bin"
  rm -rf "$ROOT/.build_tmp"
  git clone --depth 1 --recurse-submodules --shallow-submodules https://github.com/leejet/stable-diffusion.cpp.git "$ROOT/.build_tmp/sdcpp"
  cmake -S "$ROOT/.build_tmp/sdcpp" -B "$ROOT/.build_tmp/sdcpp/build" -G Ninja -DSD_METAL=ON -DCMAKE_BUILD_TYPE=Release -DSD_WEBP=OFF -DSD_WEBM=OFF
  cmake --build "$ROOT/.build_tmp/sdcpp/build" --config Release --target sd-cli -j8
  cp "$ROOT/.build_tmp/sdcpp/build/bin/sd-cli" "$ROOT/bin/sd-cli"
  rm -rf "$ROOT/.build_tmp"
fi

echo "==> [4/5] Lade RealESRGAN 4× & RIFE v4.6 (macOS Metal/MoltenVK) nach ./bin …"
if [[ ! -x "$ROOT/bin/realesrgan/realesrgan-ncnn-vulkan" ]]; then
  mkdir -p "$ROOT/bin/realesrgan"
  curl -LsSf -o "$ROOT/.build_tmp_esr.zip" "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-macos.zip"
  unzip -qo "$ROOT/.build_tmp_esr.zip" -d "$ROOT/bin/realesrgan"
  chmod +x "$ROOT/bin/realesrgan/realesrgan-ncnn-vulkan"
  rm -f "$ROOT/.build_tmp_esr.zip"
fi
if [[ ! -x "$ROOT/bin/rife/rife-ncnn-vulkan" ]]; then
  mkdir -p "$ROOT/bin/rife"
  curl -LsSf -o "$ROOT/.build_tmp_rife.zip" "https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-macos.zip"
  rm -rf "$ROOT/.build_tmp_rife_ext"
  unzip -qo "$ROOT/.build_tmp_rife.zip" -d "$ROOT/.build_tmp_rife_ext"
  RIFE_SUB="$(find "$ROOT/.build_tmp_rife_ext" -maxdepth 1 -mindepth 1 -type d | head -n 1)"
  cp "$RIFE_SUB/rife-ncnn-vulkan" "$ROOT/bin/rife/"
  cp -R "$RIFE_SUB/rife-v4.6" "$ROOT/bin/rife/"
  chmod +x "$ROOT/bin/rife/rife-ncnn-vulkan"
  rm -rf "$ROOT/.build_tmp_rife.zip" "$ROOT/.build_tmp_rife_ext"
fi

echo "==> [5/5] Baue RestoreVideo.app (dist/RestoreVideo.app) …"
if command -v cargo >/dev/null 2>&1 && command -v npm >/dev/null 2>&1; then
  bash "$ROOT/scripts/build_macos.sh"
  echo "✓ Fertig! Starten mit: open dist/RestoreVideo.app"
else
  echo "✓ Engine bereit! Starten im Browser mit: uv run restore-video-ui --open-browser"
fi
