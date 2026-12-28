# Engineering, Temporal Color-Science & Windows RTX 3060 Ti (8 GB) Notes

This document summarizes the temporal color-science architecture, bidirectional optical-flow chrominance propagation math, zero-hallucination guarantees, and empirical Windows 11 NVIDIA CUDA (RTX 3060 Ti 8 GB) & macOS Apple Silicon (Metal) tuning notes for **RestoreVideo Studio**.

---

## 1. Why Standard Video Colorizers Systematically Fail on Archival Footage

1. **Frame-by-Frame Lab/GAN Colorizers (`DeOldify`, `DDColor`, naive per-frame diffusion):**
   - Running an image colorizer independently per frame produces severe **temporal chroma pumping / flickering**: coats shift between green, brown, and teal from frame to frame, skies pulse warm and cool, and shadows wander.
   - On washed-out archival footage with blown overcast skies (`L* > 95`) and vintage compression blocking, standard estimators collapse into a flat sepia/yellow cast.
2. **End-to-End Video-to-Video Diffusion Models & Face Restoration GANs:**
   - Re-encoding and decoding full video tensors through an 8×8 spatial-temporal VAE destroys high-frequency film texture, warps facial identity across motion, smears signage/text, and demands 24–80 GB of VRAM.
3. **Interlacing, Projector Flicker & Letterbox/Pillarbox Contamination:**
   - 8mm/16mm/35mm transfers suffer from projector shutter exposure flicker (`Δmean(L)` frame-to-frame) and single-frame dust specks.
   - Dark black pillarboxes/letterboxes and scan borders bias generative colorizers into assuming a "vintage monochrome transfer", dragging colors back toward sepia.

---

## 2. How RestoreVideo Studio's 5-Stage Pipeline Solves Every Problem Mathematically

### Stage 1 (`prep.py` + `video_io.py` — CPU + Bundled FFmpeg)
- **Conservative Multi-Frame Border & Pillarbox Detection (`detect_video_border_crop`):**
  - Samples frames across the clip and computes the conservative 25th-percentile uniform dark/bright border depth (keeping even dimensions for `yuv420p`), trimming persistent black pillarboxes/letterboxes without ever clipping bright overcast skies or transient dark shots.
- **Automatic Shot-Cut Detection & Sharp Anchor Keyframe Scheduling (`detect_shots_and_keyframes`):**
  - Computes 32-bin histogram chi-square distance + normalized frame-to-frame luminance MAD on downsampled frames (`128×72`) to detect hard shot boundaries so chrominance propagation **never bleeds across scene cuts**.
  - Inside each shot, schedules anchor keyframes according to user density (`Shot` / `48f` / `24f` / `12f` / `All`), nudging interior anchors ±2 frames to the sharpest frame (maximum Laplacian variance) to avoid motion-blurred reference anchors.
- **Temporal Exposure Deflicker (`temporal_deflicker_luminance`):**
  - Computes per-frame luminance `(mean, std)` trajectories strictly inside each shot, smooths them with a Gaussian temporal low-pass filter (`σ ≈ 4.5 frames`), and applies bounded luminance stabilization (`gain ∈ [0.88, 1.14]`). Cuts 16mm/8mm exposure flicker by **~80–85%** while preserving real pans/fades.
- **Motion-Compensated Temporal Denoise & Dust/Speckle Removal (`temporal_denoise_luminance`):**
  - Computes ultra-fast DIS optical flow from `t` to `t-1` and `t+1`, identifies single-frame dust/scratch impulses where warped neighbors agree (`|L_{t-1} - L_{t+1}| < 0.06`) while frame `t` spikes (`> 0.11`), and applies luminance-difference-gated temporal blending on stationary noise without ghosting moving objects.
- **Per-Shot Gamut-Safe Tonal Mastering (`master_luminance_for_gamut`):**
  - Uses a **per-shot constant black-point anchor** (median `p0.5` across sampled shot frames — prevents introducing new frame-to-frame brightness pumping!) and rolls off blown highlights above `knee = 0.865` onto `~0.928` via a C1-continuous `tanh` shoulder curve with `65%` local high-frequency detail reinjection.

### Stage 2 (`describe.py` — `llama-mtmd-cli`)
- **`Qwen3-VL-4B-Instruct` Video Scene Inventory (`scene_spec.json`):**
  - Exhaustively catalogs foreground, midground, background, and sky zones plus sanitized **Neutral Locks (`achromatic_zones`)** (clear glass, rubber tires, chrome, snow, steam, sclera) so strong colors never spill onto neighboring neutral physics.
  - Supports **Interactive Zone Palette Editing** and the local **AI Colorist Helper (`refine_zones_vlm`)**, translating shorthand user notes or 1-line style directives (e.g. `Cherry red vintage car`, `1955 Kodachrome Sunset`, `Cyberpunk Neon`) in ~4–5 s on RTX 3060 Ti into precision English pigment & light-reflection descriptions applied consistently across the entire clip.
- **Official BFL 9B Prompt Upsampler (`flux-3-image-klein-pup`):**
  - Expands the compiled instruction once per shot (content-addressed cache) for maximum `FLUX.3 Image Klein` color accuracy.

### Stage 3 (`colorize.py` — `sd-cli -M dgl --run-once on`)
- Synthesizes anchor keyframes via zero-crop reflect-padded (`BORDER_REFLECT_101`) 1:1 DGL graphs (`FLUX.3 Image Klein Q6_K` 16 steps or `Fibo 2.0 Edit Turbo` 4 steps).
- **Autonomous Critic-Improver Loop on Hero Anchor FIRST (`critic.py`):**
  - Before spending compute synthesizing remaining keyframes or propagating across hundreds of frames, the Hero Anchor undergoes all 4 automated quality gates (`SSIM(L_ok) >= 0.995`, `p95_flow <= 6.5 px`, 6×4 spatial anti-sepia & background coverage, and `300%`-zoom VLM audit via `Qwen3-VL-4B`).
- **Cross-Keyframe OKLab Chromatic Distribution Alignment (`align_keyframe_chroma_distribution`):**
  - Gently harmonizes midtone `(a, b)` mean & spread of subsequent anchors within the same shot against the nearest prior anchor, eliminating subtle white-balance or saturation jumps between anchors.

### Stage 4 (`fuse.py` + `color_math.py` — Bidirectional Optical-Flow Propagation & Exact OKLab L*-Lock)
1. **Same-Modality Adjacent DIS Optical Flow + Forward-Backward Occlusion Gating:**
   - Because propagation tracks motion strictly on cleaned grayscale luminance `L_clean[t] ↔ L_clean[t±1]` (same modality!), brightness constancy holds cleanly.
   - Forward-backward roundtrip error `fb_err = ||f_fwd + warp(f_bwd)||` yields a continuous per-pixel occlusion confidence mask `occ = exp(-(fb_err / 1.5)^2)`.
2. **Bidirectional Convex Fusion Between Anchors `K_a` and `K_b`:**
   - Warps `(a, b)` (and optional `albedo_delta_L` when Tonal Recolor / Albedo Transfer is active) forward from `K_a` and backward from `K_b`, decaying cumulative occlusion confidence at each step (`× occ × 0.985`).
   - Blends both directions by time weight `α = d_fwd / (d_fwd + d_bwd)` modulated by occlusion confidence: whenever a moving person/car disoccludes new background (`C_fwd ≈ 0`), the backward anchor (`C_bwd ≈ 1`) seamlessly supplies exact unoccluded background colors with zero streaking!
3. **Per-Frame Edge-Halo Confidence-Weighted Guided Chroma Snapping (`guided_filter_chroma`):**
   - Every single frame snaps propagated `(a, b)` razor-sharply onto that frame's exact 1-pixel `L_mastered` object boundaries.
4. **Motion-Compensated Temporal Chroma Smoothing:**
   - Applies a gentle occlusion-gated bidirectional temporal EMA along flow trajectories (`w = 0.28 * occ`) to eliminate residual micro-flicker (`temporal_chroma_flicker < 0.002`, `temporal_stability >= 98%`).
5. **Exact OKLab `L*`-Lock + 12-Step Hue-Preserving Gamut Bisection:**
   - Every frame preserves `SSIM(L_ok) >= 0.995` (typically `0.9990 – 0.9998`) with zero RGB-clipping lightness distortion.

### Stage 5 (`video_io.py` + `critic.py` — H.264 Encoding, Audio Mux & Video 300% Audit)
- Encodes `libx264` (`yuv420p`, BT.709 signaling, `crf=16`, `-movflags +faststart`) for instant WebView2/WebKit seeking and playback, muxing the original audio track cleanly (`AAC 192 kbps`).
- Encodes frame-exact aligned `Original B&W` and `Mastered Luminance L*` comparison streams for lockstep real-time A/B Split-View & 2-Up video playback.
- Renders a **Video 300% Audit & 6-Frame Temporal Continuity Strip** PNG combining hero 300% zoom crops with sampled Anchor (`ANKER`) and Flow-Propagated (`FLOW`) frames across the clip.

---

## 3. Windows 11 + NVIDIA RTX 3060 Ti (8 GB VRAM · CUDA 12) Invariants & Benchmarks

- **Zero-Duplication Model Sharing:** If **RestorePhoto Studio** is already installed, RestoreVideo automatically discovers and reuses all ~20 GB of downloaded GGUF/VAE/ESRGAN weights from `%LOCALAPPDATA%\RestorePhoto\models` (or `~/Library/Application Support/RestorePhoto/models` on macOS).
- **Strict Windows DLL Isolation:** `bin\sd\sd-cli.exe` and `bin\llama\llama-mtmd-cli.exe` remain in separate folders to avoid incompatible `ggml*.dll` collisions.
- **8 GB VRAM Peak Ceiling (~5.5 GB Peak):** Every ML stage runs in an isolated short-lived subprocess; `sd-cli -M dgl --run-once on` unloads `Qwen3-VL-4B` before `FLUX.3 Q6_K` loads; `llama-mtmd-cli` uses `-ngl auto` and `flux-3-image-klein-pup-Q4_K_M.gguf` (5.63 GB) on Windows.
- **Self-Calibrating Runtime Estimator (`estimator.py`):** Persists per-frame Stage 1/4/5 and per-keyframe Stage 3 EMA timings to `%LOCALAPPDATA%\RestoreVideo\timing_profile.json` (or `~/Library/Application Support/RestoreVideo/timing_profile.json`).
