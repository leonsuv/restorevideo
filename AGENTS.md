# AGENTS.md — Cross-Platform Engineering Rules & macOS Handoff (`macOS Metal` + `Windows CUDA`)

Welcome! **RestoreVideo Studio (`v0.1.0`)** is a dual-platform (**macOS Apple Silicon Metal** + **Windows 11 NVIDIA CUDA**) local historical video restoration & temporal OKLab L*-locked colorization workstation — built 1:1 alongside **RestorePhoto Studio**.

**READ THIS ENTIRE FILE BEFORE EDITING CODE, RUNNING GIT COMMANDS, OR TOUCHING GITHUB RELEASES.**

---

## 1. Mission Brief for macOS Packaging: Add `RestoreVideo-macOS-arm64.dmg` to Release `v0.1.0`

`v0.1.0` ships with the Windows x64 WebView2 build (`RestoreVideo-Windows-x64.zip`), pre-compiled 25-language Pro Darkroom UI (`desktop-ui/dist/`), and live RTX 3060 Ti CUDA screenshots.

To attach the Apple Silicon `.dmg` (`RestoreVideo-macOS-arm64.dmg`) onto Release `v0.1.0`:
1. **Sync & Run Unit Tests First:**
   ```bash
   git pull --ff-only origin main
   uv sync --extra dev
   uv run pytest -v
   ```
2. **Build the Portable, Path-Leak-Free macOS `.dmg`:**
   ```bash
   chmod +x scripts/package_macos_dmg.sh scripts/build_macos.sh scripts/setup_macos.sh
   bash scripts/package_macos_dmg.sh
   ```
3. **Upload without Deleting Existing Windows Assets:**
   ```bash
   gh release upload v0.1.0 dist/RestoreVideo-macOS-arm64.dmg --clobber
   gh release view v0.1.0 --json assets
   ```

---

## 2. Hard Invariants (Do Not Break!)

- **Zero Hallucination Law (`SSIM(L_ok) >= 0.995` on EVERY frame):**
  - Never use Face-GANs (`GFPGAN`/`CodeFormer`) and never output raw VAE RGB frames.
  - Stage 4 (`src/restorevideo/fuse.py`) propagates OKLab chrominance `(a, b)` bidirectionally across frames via same-modality DIS Optical Flow + forward-backward occlusion confidence gating, snaps chroma razor-sharply to every frame's `L_mastered` via confidence-weighted Edge-Halo Guided Filtering, applies motion-compensated temporal chroma smoothing, and locks exact `L_mastered` via 12-step hue-preserving gamut bisection.
- **Zero-Duplication Weight Sharing with RestorePhoto:**
  - `src/restorevideo/models.py` checks `%LOCALAPPDATA%\RestorePhoto\models` / `~/Library/Application Support/RestorePhoto/models` in `shared_candidates` so users who already installed RestorePhoto share all ~20 GB of GGUF/VAE weights without downloading twice.
- **Windows DLL Isolation (`bin/sd/` vs `bin/llama/`):**
  - Keep `.\bin\sd\sd-cli.exe` and `.\bin\llama\llama-mtmd-cli.exe` in strictly separated subdirectories so `stable-diffusion.cpp` and `llama.cpp` `ggml*.dll` versions never collide.
- **Windows 8 GB VRAM Protections (RTX 3060 Ti):**
  - Keep `sd-cli -M dgl --run-once on` in `colorize.py`, `"-ngl", "99" if IS_MACOS else "auto"` in `describe.py`, and `Q4_K_M` (5.63 GB) on Windows for `flux3_pup` in `models.py`.
- **25-Language Parity (`desktop-ui/src/lib/locales.json`):**
  - Never leave missing translation keys across the 25 locales (`tests/test_server.py::test_locales_25_language_parity` enforces 0 missing keys).
- **Pure Achromatic Darkroom Aesthetic:**
  - Keep `#09090a` / `#111113` / `#18181b` strictly neutral — zero gradients, zero sparkles.
- **Line Endings (`.gitattributes`):**
  - `LF` on `*.sh` / `*.py` / `*.rs` / `*.ts` / `*.tsx`, `CRLF` on `*.ps1` / `*.bat`.
