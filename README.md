<h1 align="center">RestoreVideo Studio — Local AI Video Restoration &amp; Colorization</h1>

<p align="center">
  <strong>Free, open-source, 100% offline historical video restoration, stabilization, 4K super-resolution, 60/120 fps frame generation &amp; temporal OKLab luminance-locked B&amp;W film colorization workstation for Windows 11 (NVIDIA CUDA) &amp; macOS (Apple Silicon Metal).</strong><br>
  Zero-hallucination, flicker-free alternative to frame-by-frame DeOldify, DDColor &amp; cloud video colorizers — powered locally by FLUX.3 Image Klein, Fibo 2.0 Turbo, Qwen3-VL, RealESRGAN-x4plus 4× GPU SR, RIFE v4.6 Frame Generation &amp; Bidirectional DIS Optical-Flow Propagation with Pro Darkroom UI, Interactive ROI Fast Preview &amp; 25 Languages.
</p>

<p align="center">
  <a href="https://restorevideo.azendix.de"><img src="https://img.shields.io/badge/Website-restorevideo.azendix.de-d97706" alt="RestoreVideo Studio Website"></a>
  <a href="../../releases/latest"><img src="https://img.shields.io/github/v/release/leonsuv/restorevideo?label=Download&color=007AFF" alt="Download RestoreVideo Studio"></a>
  <img src="https://img.shields.io/badge/Platforms-Windows%2011%20CUDA%20%7C%20macOS%20Metal-lightgrey" alt="Windows 11 CUDA | macOS Metal">
  <img src="https://img.shields.io/badge/Languages-25-purple" alt="25 Languages">
  <img src="https://img.shields.io/badge/Privacy-100%25%20Local%20%2F%20Offline-2dd4bf" alt="100% Local Offline">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License"></a>
</p>

<p align="center">
  <a href="https://restorevideo.azendix.de">Website</a> ·
  <a href="#before--after-showcase">Showcase</a> ·
  <a href="#highlights">Highlights</a> ·
  <a href="#benchmarks-nvidia-rtx-3060-ti-8-gb-cuda-12">Benchmarks</a> ·
  <a href="#install--quick-start">Install &amp; Quick Start</a> ·
  <a href="#cli--batch-usage">CLI &amp; Batch</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#contributing">Contributing</a> ·
  <a href="#license--legal-notices">License &amp; Legal</a>
</p>

![RestoreVideo Studio — Pro Darkroom Synchronized Video Split Workstation](docs/screenshots/01_studio_darkroom_split.jpg)

> **Guaranteed Frame-by-Frame Structural &amp; Facial Identity (`SSIM(L_ok) >= 0.995`, typically `0.9994 – 0.9997` on every frame) &amp; `99.2% – 99.7%` Temporal Stability:** Zero face-hallucination GANs (`GFPGAN`/`CodeFormer`) and zero raw blurred VAE video outputs. Every frame retains 100% of its gently deflickered, dust-cleaned, and gamut-mastered original film grain and fine detail via an analytical **Ottosson OKLab Luminance Lock** combined with **Bidirectional DIS Optical-Flow Chrominance Propagation**, forward-backward occlusion confidence gating, and per-frame **Edge-Halo Guided Chroma Snapping**.

Built 1:1 alongside **[RestorePhoto Studio](https://restorephoto.azendix.de)** ([GitHub](https://github.com/leonsuv/restorephoto)) — and automatically **shares all ~20 GB of downloaded GGUF/VAE weights with RestorePhoto** with zero disk duplication.

For deep-dive temporal color math, occlusion-gated bidirectional optical-flow propagation, and 8 GB VRAM CUDA tuning notes, see **[docs/ENGINEERING_AND_WINDOWS_NOTES.md](docs/ENGINEERING_AND_WINDOWS_NOTES.md)**.

---

## Before / After Showcase

Real public-domain archival motion pictures (**Lumière Brothers 1897**, **Miles Brothers 1906 Market Street**, and **Prelinger Archives 1932 Downtown Los Angeles**) restored 100% locally on an 8 GB NVIDIA RTX 3060 Ti:

![Before / After Historical Archival Film Restoration Showcase](docs/screenshots/05_before_after_showcase.jpg)

---

## Highlights

### 1. Pro Darkroom Video Workstation &amp; Non-Destructive Multi-Take Collections
- **Pure Achromatic 3-Pane Layout (`1:1` with RestorePhoto Studio):** Strictly neutral `#09090a` / `#111113` / `#18181b` darkroom palette (zero blue/slate tints, zero gradients) so color grading judgment is never skewed.
- **Real-Time Lockstep A/B Video Split Loupe (`1`–`5`, `Space`, `←/→`):** Play, pause, loop, scrub, or single-frame step two videos in frame-accurate lockstep (`requestAnimationFrame` drift correction) — dragging the optical split hairline live while footage plays! Compare `Original B&W` (`A`, amber), `Cleaned & Deflickered L*`, or any earlier video take directly against your active take (`B`, white) in `Split` or `2-Up` views up to `300%–400%` zoom.
- **Anchor Keyframe &amp; Shot-Cut Timeline:** The transport scrubber displays every synthesized **Anchor Keyframe** (amber ticks) and detected **Shot Cut** (white ticks) directly on the timeline alongside live timecode, frame counter, `0.5× / 1×` speed toggle, audio toggle, and hold-to-peek `B&W Peek`.
- **Multiple Video Takes per Source Clip (`V1`, `V2`, `V3` …):** Every render with a different color engine (`FLUX.3 Q6_K` vs. `Fibo 2.0 Turbo`), keyframe density (`Shot` / `48f` / `24f` / `12f` / `All`), OKLab chroma density (`0.65× – 1.65×`), or zone edit appends a non-destructive MP4 take in the bottom **Takes Filmstrip** rather than overwriting earlier renders.
- **25 Languages Built In (`100%` Parity — `6,525` Translations, `0` Missing Keys):** Automatic OS/browser detection plus an instant top-right **Language Picker** across `English`, `Deutsch`, `Français`, `Español`, `Italiano`, `Português`, `Nederlands`, `Svenska`, `Polski`, `Čeština`, `Slovenščina`, `Hrvatski`, `Srpski`, `Български`, `Română`, `Magyar`, `Ελληνικά`, `Shqip`, `Türkçe`, `Русский`, `Українська`, `日本語`, `한국어`, `简体中文`, and `繁體中文`.

### 2. True GPU 4× / 1440p / 4K Super-Resolution, Frame Generation (24–120 fps), Video Stabilization &amp; Selected-Area ROI Preview *(New in v0.2.0)*
- **True Batch GPU Super-Resolution (`1×` | `2×` | `4×` | `1440p` | `4K / 2160p`):** Runs native `RealESRGAN-x4plus` (`realesrgan-ncnn-vulkan`) in single-invocation GPU batch mode (zero per-frame startup overhead) with strict output-dimension & sharpness verification (`9.9×`–`13.6×` sharper Laplacian variance than Bicubic!) plus `12%` organic film micro-grain preservation so `1440p` and `4K` archival remasters stay razor-sharp without waxy plastic smoothing.
- **Shot-Aware Arbitrary-FPS Frame Generation (`Orig` | `24` | `30` | `50` | `60` | `120` fps):** Smoothly converts hand-cranked silent-era frame rates (e.g. `14 fps → 24 / 50 / 60 / 120 fps` or `24 fps → 60 / 120 fps`) via **RIFE v4.6 GPU** (with automatic `-u` UHD mode for 1440p/4K) and an automatic **Bidirectional Occlusion-Gated DIS Optical-Flow** CPU fallback. Strictly isolated per `ShotSegment` so scene cuts never morph.
- **Shot-Aware Video Stabilization (`Off` | `Low` | `Med` | `High`):** Removes 20th-century archival projector gate-weave, handheld wobble, and heavy camera shake via forward-backward-gated Lucas-Kanade tracking + RANSAC rigid 2D motion estimation + pan-preserving linear-detrended Gaussian trajectory smoothing + exact minimum safe auto-zoom (zero black borders!). Verified **`-99.1%` camera shake reduction** on 1906 San Francisco Market Street footage.
- **Interactive Selected-Area (ROI) &amp; Time-Slice Fast Preview:** Toggle **`Select Area`** right on the video frame to drag and resize an optical amber ROI box over any subject (streetcar, face, locomotive), then click **`Preview Area (1.5s)`** to rapidly develop a 1.5s playhead-centered preview with **100% authentic full-frame stabilization, full-frame scene colors, and true 1440p/4K pixel density** in ~65s before launching a full-length 4K 60fps render!

![Interactive ROI Preview Selector & v0.2.0 Stabilization / 4K / 60fps Controls](docs/screenshots/06_roi_preview_selector.jpg)

![Live 4K 60fps Stabilized (-99%) Selected-Area ROI Split Comparison](docs/screenshots/07_roi_4k60_stabilized_split.jpg)

### 3. Temporal Film Restoration &amp; Bidirectional Optical-Flow Propagation
- **Automatic Shot-Cut Detection:** Splits multi-shot reels cleanly via histogram chi-square + normalized luminance MAD so color propagation never bleeds across scene cuts.
- **Temporal Exposure Deflicker:** Eliminates hand-cranked 1890s–1950s projector &amp; shutter brightness flicker per shot (**68% – 85% measured flicker reduction**) without muting intentional camera pans or fades.
- **Motion-Compensated Temporal Denoise &amp; Dust Removal:** Suppresses single-frame film dust specks, scratches, and MPEG macroblocking along DIS optical flow trajectories while preserving fine natural film grain.
- **Optional VHS/TV Deinterlacing (`yadif`), Audio Preservation &amp; Clip Trimming:** Preserves original audio streams losslessly (`AAC 192 kbps` muxed into `libx264 yuv420p +faststart` MP4), trims test ranges (`Start – End`), and trims black pillarboxes/letterboxes automatically.

### 4. Interactive Zone Palette &amp; Local AI Colorist Helper
- **Spatially Isolated Video Zone Control:** `Qwen3-VL-4B` decomposes the clip's hero keyframe into named foreground, midground, and background zones plus transparent, removable **Neutral Locks** (clear glass, tires, chrome, snow, steam) and propagates your exact color grading across every frame of the clip!
- **`Refine Edits with AI` &amp; 1-Line `Style Directive`:** Write short notes in any language directly into individual zones (e.g. `crimson streetcar`, `deep forest green`, `golden sunset`) or enter a global style directive. `Qwen3-VL-4B` refines them locally in ~4–5 s into precision English pigment &amp; lighting descriptions with 0-ms `AI Undo`.

![Interactive Zone Palette & AI Colorist Helper on 1906 Market Street](docs/screenshots/02_zone_palette_ai_helper.jpg)

### 5. `300% Audit` + Temporal Continuity Filmstrip &amp; Self-Calibrating Hardware ETA
- **`300% Audit` (`Key 5`):** Renders an archival diagnostic sheet comparing `Original Video Hero Frame`, `Stage 1 Mastered & Deflickered L*`, and `OKLab L*-Locked Restored` alongside three `300%` detail zoom pairs AND a **6-frame Temporal Continuity Filmstrip** marking Anchor Keyframes (`ANKER`) vs. Bidirectional Optical-Flow frames (`FLOW`).
- **Autonomous Critic-Improver Loop:** Audits the Hero Anchor across all 4 gates (`SSIM >= 0.995`, `p95_flow <= 6.5 px`, spatial anti-sepia &amp; background coverage, and `300%`-zoom VLM inspection) *before* synthesizing remaining keyframes or propagating across the clip.

![300% Video Quality Audit & Temporal Continuity Filmstrip on Lumière 1897](docs/screenshots/03_300pct_audit.jpg)

### 6. Integrated 1-Click Local AI Model Manager (Zero Duplication with RestorePhoto)
- Downloads all required GGUF/VAE weights (`FLUX.3 Image Klein Q6_K`, `flux-3-image-klein-pup 9B`, `Fibo 2.0 Edit Turbo`, `Qwen3-VL-4B`) AND native GPU runtimes (**`RealESRGAN 4× GPU Upscaler`** + **`RIFE v4.6 GPU Frame Generator`**) with HTTP range resume and live MB/s ETA — or **automatically reuses existing weights from RestorePhoto Studio** with 0 extra bytes downloaded.
- Ships with **bundled static FFmpeg** (`imageio-ffmpeg`) so zero manual FFmpeg setup is required on Windows or macOS.

![1-Click Local AI Model Manager on NVIDIA RTX 3060 Ti CUDA](docs/screenshots/04_model_manager_cuda.jpg)

---

## Benchmarks: NVIDIA RTX 3060 Ti (8 GB · CUDA 12)

Measured live end-to-end on real public-domain 24 fps archival motion pictures (`72 frames = 3.0 s`, `keyframe_interval = 24` → `4` synthesized anchors + `68` bidirectional flow-propagated frames, `~5.43 GB` peak RAM/VRAM footprint):

| Real Historical Film Clip (`72f @ 24fps`) | Engine / Mode | Deflicker (`Δmean L`) | `SSIM(L_ok)` (Mean / Min Frame) | Temporal Stability (Flicker) | Total Wall Time |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **San Francisco Market Street (1906)** · `948×714` | `FLUX.3 Q6` + 9B PUP *(cold)* | `0.0179 → 0.0040` (−78%) | **`0.99963`** / `0.99939` | **`99.7%`** (`0.00024`) | **125.9 s** |
| **San Francisco Market Street (1906)** · `948×714` | `Fibo 2.0 Turbo` *(4-step, warm)* | `0.0179 → 0.0040` (−78%) | **`0.99962`** / `0.99940` | **`99.5%`** (`0.00040`) | **78.3 s** |
| **San Francisco Market Street (1906)** · `948×714` | `FLUX.3 Q6` Zone Edit *(Crimson Tram)* | `0.0179 → 0.0040` (−78%) | **`0.99963`** / `0.99939` | **`99.4%`** (`0.00054`) | **114.3 s** |
| **Lumière Train at La Ciotat (1897)** · `960×718` | `FLUX.3 Q6` + 9B PUP *(cold)* | `0.0026 → 0.0022` | **`0.99961`** / `0.99949` | **`99.2%`** (`0.00064`) | **127.2 s** |
| **Los Angeles Downtown (1932)** · `640×464` | `FLUX.3 Q6` + 9B PUP *(2 critic rounds)* | `0.0081 → 0.0025` (−68%) | **`0.99968`** / `0.99964` | **`99.7%`** (`0.00027`) | **140.0 s** |
| **San Francisco Market Street (1906)** · *ROI 1.5s Preview* | `Fibo 2.0` + **4K (2160p)** + **60 fps RIFE** + **Stab High** | `−99.1%` shake (`8.47→0.07 px`) | **`0.99960`** | **`13.56×`** sharper SR (`1266×992 @ 60p`) | **65.0 s** |
| **Lumière Train (1897)** · *14 fps → 60 fps Full 1440p* | `Fibo 2.0` + **1440p SR** + **14→60 fps RIFE** + **Stab Med** | `−99.5%` gate-weave | **`0.99965`** | **`13.53×`** sharper SR (`1926×1440 @ 60p`) | **174.4 s** |

- **Per-Stage Breakdown (`72 frames @ 960×718` on RTX 3060 Ti + Ryzen 5 5600XT):**
  - Stage 1 (Decode, Border-Crop, Shot-Detect, Deflicker, Temporal Denoise, Mastering): **~3.4 – 7.8 s**
  - Stage 2a (`Qwen3-VL-4B` Scene Inventory, cached per video): **~8.8 – 12.8 s**
  - Stage 3 (Anchor Keyframe Synthesis): **~18 s/keyframe** (`FLUX.3 Q6`) or **~11.6 s/keyframe** (`Fibo 2.0 Turbo`)
  - Stage 4 (Bidirectional DIS Optical Flow + Occlusion Gating + Per-Frame Guided OKLab Fusion): **~9.3 – 21.8 s** (~`0.13 – 0.30 s/frame` CPU)
  - Stage 5 (H.264 `crf=16` MP4 Encode + Sync Streams + `300%` Video Diagnostic Sheet): **~0.7 – 1.9 s**

---

## How RestoreVideo Compares

| Capability | **RestoreVideo Studio** | Cloud AI Colorizers &amp; Upscalers | Frame-by-Frame DeOldify / DDColor |
| :--- | :---: | :---: | :---: |
| **100% Offline &amp; Local (Zero Uploads)** | Yes (CUDA 12 / Apple Metal) | No (cloud upload required) | Local, no GUI workstation |
| **Price &amp; License** | **Free · Open Source (MIT)** | Paid subscription / per-minute | Open source |
| **Zero Face Hallucination (`SSIM >= 0.995`)** | Yes (OKLab L\* Luminance Lock) | No (generative re-synthesis) | Partial |
| **Temporal Anti-Flicker Colorization** | Yes (`99.2–99.7%` via DIS Flow) | Varies | No (severe frame flicker) |
| **4K GPU Upscaling + 60/120 fps RIFE + Stabilization** | Yes (RealESRGAN + RIFE v4.6 + LK/RANSAC) | Paid tier | No |
| **Interactive ROI 1.5s Preview &amp; Zone Colorist** | Yes (`Qwen3-VL-4B` + Darkroom UI) | No | No |

---

## Install &amp; Quick Start

### Windows 11 (NVIDIA CUDA 12 · 8 GB+ VRAM)

The compiled 25-language React Studio frontend (`desktop-ui/dist`) is already tracked in Git — **neither Node.js, Rust, Visual Studio Build Tools, FFmpeg, nor the CUDA Toolkit SDK are required** (only an up-to-date NVIDIA GeForce driver `>= 551.x` and Git).

```powershell
git clone https://github.com/leonsuv/restorevideo.git
cd restorevideo
.\run_windows.bat
```

On first launch, `run_windows.bat` automatically runs `scripts\setup_windows.ps1`:
1. Installs `uv` + an isolated Python 3.12 environment (`.venv`) including bundled FFmpeg (`imageio-ffmpeg`).
2. Downloads official prebuilt **CUDA 12** binaries + `cudart`/`cublas` DLLs for `stable-diffusion.cpp` (`.\bin\sd\sd-cli.exe`) and `llama.cpp` (`.\bin\llama\llama-mtmd-cli.exe`) into **strictly isolated folders** (zero `ggml*.dll` collisions).
3. Launches **RestoreVideo Studio** as a native desktop window (or extract **`RestoreVideo-Windows-x64.zip`** from the latest GitHub Release into `dist\RestoreVideo\` for the standalone native Edge WebView2 `RestoreVideo Studio.exe`).
4. Open **`Models`** in the top-right corner and click **`Download`** on the **Quality Pack** or **Fast Pack** (skipped automatically if RestorePhoto Studio weights are already installed!).

### macOS (Apple Silicon M1–M5 · 16 GB+ Unified Memory · Metal)

```bash
git clone https://github.com/leonsuv/restorevideo.git
cd restorevideo
chmod +x scripts/setup_macos.sh scripts/build_macos.sh scripts/package_macos_dmg.sh
bash scripts/setup_macos.sh
open dist/RestoreVideo.app
```

Or launch directly in any browser on Windows, macOS, or Linux:
```bash
uv run restore-video-ui --open-browser
```

---

## CLI &amp; Batch Usage

```bash
# Restore & colorize a single archival video (FLUX.3 Q6 + 9B PUP, 24-frame anchor interval, deflicker + temporal denoise ON)
uv run restore-video path/to/archive_1928.mp4 -o outputs

# Fast 4-step Fibo 2.0 Turbo + Stabilization High + 1440p/4K Neural SR + 60 fps RIFE Frame Generation
uv run restore-video path/to/silent_14fps_reel.mp4 --backend fibo2 --stabilize high --upscale 2160p --fps 60 -o outputs

# Rapid Selected-Area ROI Preview (center 40% box, 1.5s slice) in 4K 60fps before committing to a full render
uv run restore-video path/to/reel.mp4 --stabilize high --upscale 2160p --fps 60 --roi 0.30,0.30,0.40,0.40 --trim-start 2.0 --trim-end 3.5 -o outputs/preview

# Interlaced VHS / PAL / NTSC transfer + trim a 10-second test segment
uv run restore-video vhs_capture.avi --deinterlace --trim-start 12.0 --trim-end 22.0 -o outputs

# Batch-restore an entire folder of archival videos
uv run restore-video ./historical_reels/ -o outputs/batch

# Run the complete unit, temporal propagation, 25-language parity & API test suite
uv run pytest -v
```

---

## Architecture

- `src/restorevideo/`
  - `video_io.py` — Bundled FFmpeg + OpenCV probing, optional `yadif` deinterlacing, frame decoding, lossless audio muxing, and H.264 `yuv420p +faststart` encoding.
  - `prep.py` — **Stage 1 (CPU):** Conservative multi-frame border/pillarbox crop, automatic shot-cut detection + sharpness-guided anchor keyframe scheduling, per-shot temporal exposure deflicker, motion-compensated temporal dust & noise suppression, shift-invariant `(0..7)` de-JPEG, and per-shot gamut-safe tonal mastering.
  - `describe.py` — **Stage 2 (`llama-mtmd-cli`):** Exhaustive foreground/background & sanitized neutral-zone inventory via `Qwen3-VL-4B`, interactive AI Zone Colorist Helper, and official BFL 9B `flux-3-image-klein-pup` Prompt Upsampler.
  - `colorize.py` — **Stage 3 (`sd-cli -M dgl --run-once on`):** Memory-sequenced 1:1 zero-crop DGL graphs for `FLUX.3 Image Klein` & `Fibo 2.0 Edit Turbo` (~5.5 GB VRAM ceiling on 8 GB GPUs).
  - `stabilize.py` — **Stage 1b:** Shot-aware camera stabilization (`off` / `low` / `medium` / `high`) using forward-backward-gated LK tracking, RANSAC `estimateAffinePartial2D`, pan-preserving linear-detrended Gaussian smoothing, and exact zero-black-border minimum auto-zoom.
  - `upscale.py` — **Stage 4b (`realesrgan-ncnn-vulkan`):** Single-invocation batch GPU `RealESRGAN-x4plus` super-resolution (`2×` / `4×` / `1440p` / `2160p 4K`) with strict anti-silent-failure resolution validation, Laplacian sharpness telemetry, and `12%` photographic micro-grain preservation.
  - `interpolate.py` — **Stage 4c (`rife-ncnn-vulkan` + CPU fallback):** Shot-aware arbitrary-FPS frame generation (`24` / `30` / `50` / `60` / `120` fps) powered by GPU **RIFE v4.6** (auto `-u` UHD mode for 1440p/4K) with deterministic **Bidirectional Occlusion-Gated DIS Optical-Flow** fallback and strict shot-cut isolation.
  - `color_math.py` &amp; `fuse.py` — **Stage 4 (CPU):** Keyframe DIS optical-flow micro-alignment, cross-keyframe OKLab chromatic distribution alignment, **Bidirectional DIS Optical-Flow Chrominance Propagation** with forward-backward occlusion gating, per-frame confidence-weighted **Edge-Halo Guided Chroma Filter**, motion-compensated temporal chroma stabilization, and 12-step hue-preserving gamut bisection (`SSIM(L_ok) >= 0.995` on every frame).
  - `critic.py` — **Autonomous Critic-Improver Loop:** Verifies `SSIM(L_ok) >= 0.995`, `p95(flow) <= 6.5 px`, spatial anti-sepia &amp; background coverage, plus a `300%`-zoom + 6-frame Temporal Continuity Filmstrip diagnostic sheet audited by `Qwen3-VL-4B`.
  - `estimator.py` — Cross-platform video runtime profiler (CUDA, Metal, Vulkan, CPU) with persistent EMA self-calibration (`timing_profile.json`) and live step/frame ETA.
  - `downloader.py` &amp; `server.py` — Resumable HuggingFace model pack downloader + local FastAPI/SSE Studio server with persistent multi-take collections (`collections.json`) and HTTP Range video streaming.
- `desktop-ui/` — React + TypeScript Pro Darkroom Video Studio frontend with synchronized dual-video split playback &amp; 25-language localization (`desktop-ui/dist/` pre-compiled in Git).
- `desktop-shell/` — Native cross-platform Rust desktop shell (`tao` + `wry` + `muda`: Edge WebView2 `.exe` on Windows, WebKit `.app` on macOS).
- `scripts/` — `setup_windows.ps1`, `build_windows.ps1`, `setup_macos.sh`, `build_macos.sh`, `package_macos_dmg.sh`, `generate_icons.py`.

---

## Contributing

Contributions, bug reports, GPU/Apple Silicon benchmarks, and translation refinements are welcome! See **[CONTRIBUTING.md](CONTRIBUTING.md)**, **[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)**, and **[SECURITY.md](SECURITY.md)**.

---

## License &amp; Legal Notices

- **Source Code:** **[MIT License](LICENSE)** (`Copyright (c) 2026 leonsuv`).
- **Third-Party Libraries &amp; Model Weights:** No AI model weights (`.gguf`, `.safetensors`, `.pth`) are distributed in this repository or its release binaries; weights are downloaded directly from Hugging Face at runtime (or shared locally from RestorePhoto Studio) and remain subject to their upstream model licenses. See **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)** for complete attribution and licensing details.
