"""True GPU batch Neural Super-Resolution (2x, 4x, 1440p, 2160p/4K) via RealESRGAN-x4plus (realesrgan-ncnn-vulkan)."""

from __future__ import annotations

import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from restorevideo.models import (
    JobCancelledError,
    find_realesrgan_cli,
    resolve_realesrgan_cli,
    run_timed_subprocess,
)

UPSCALE_MODES = ("none", "2x", "4x", "1440p", "2160p")


@dataclass
class UpscaleMetrics:
    mode: str
    backend: str
    src_width: int
    src_height: int
    out_width: int
    out_height: int
    scale_factor: float
    wall_seconds: float
    sharpness_gain_vs_bicubic: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_upscale_mode(mode: str | None) -> str | None:
    if mode is None:
        return None
    m = mode.strip().lower()
    if m in ("", "none", "1x", "native", "off"):
        return None
    if m in ("4k", "uhd", "2160", "2160p"):
        return "2160p"
    if m in ("qhd", "2k", "1440", "1440p"):
        return "1440p"
    if m in ("2x", "4x"):
        return m
    raise ValueError(f"Unsupported upscale mode '{mode}'. Supported: 2x, 4x, 1440p, 2160p (4K).")


def compute_target_resolution(
    src_w: int,
    src_h: int,
    mode: str | None,
    roi_full_src_h: int | None = None,
) -> tuple[int, int, float]:
    """Compute aspect-preserving, even-aligned target `(out_w, out_h, scale)` for a given upscale mode.

    When previewing a spatial ROI (`roi_full_src_h` is set), target-height presets like `1440p` or `2160p`
    compute their exact scale factor from the FULL video height so the ROI preview matches the exact pixel
    density of a full-frame `1440p` or `4K` render!
    """
    norm = normalize_upscale_mode(mode)
    if norm is None:
        return src_w + (src_w % 2), src_h + (src_h % 2), 1.0

    ref_h = max(1, int(roi_full_src_h)) if roi_full_src_h else max(1, int(src_h))

    if norm == "2x":
        scale = 2.0
    elif norm == "4x":
        scale = 4.0
    elif norm == "1440p":
        scale = max(1.0, 1440.0 / float(ref_h))
    elif norm == "2160p":
        scale = max(1.0, 2160.0 / float(ref_h))
    else:
        scale = 1.0

    # Cap extreme scale beyond 4.0x (single-pass RealESRGAN-x4plus ceiling)
    scale = min(scale, 4.0)
    out_w = max(2, int(round(src_w * scale)))
    out_h = max(2, int(round(src_h * scale)))
    # Keep even for H.264 yuv420p
    out_w += out_w % 2
    out_h += out_h % 2
    eff_scale = out_h / max(float(src_h), 1.0)
    return out_w, out_h, round(eff_scale, 4)


def _blend_micro_grain(sr_rgb: np.ndarray, orig_rgb: np.ndarray, grain_strength: float = 0.12) -> np.ndarray:
    """Restore subtle photographic film micro-texture so 4K/1440p neural SR stays crisp and organic, not waxy."""
    if grain_strength <= 1e-4:
        return sr_rgb
    h, w = sr_rgb.shape[:2]
    lanc = cv2.resize(orig_rgb, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    lanc_blur = cv2.GaussianBlur(lanc, (0, 0), 1.2)
    high_freq = lanc - lanc_blur
    sr_f = sr_rgb.astype(np.float32)
    blended = sr_f + np.float32(grain_strength) * high_freq
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def upscale_video_frames_batch(
    frames_rgb: list[np.ndarray],
    mode: str | None,
    work_dir: Path,
    roi_full_src_h: int | None = None,
    grain_preserve: float = 0.12,
    tile_size: int = 0,
    cancel_event: threading.Event | None = None,
    on_frame_progress: Callable[[int, int], None] | None = None,
) -> tuple[list[np.ndarray], UpscaleMetrics]:
    """Batch-upscale restored RGB video frames on GPU via `realesrgan-ncnn-vulkan` (`realesrgan-x4plus`).

    Loads the RRDBNet 4× model into GPU VRAM ONCE per batch (zero per-frame startup overhead), strictly verifies
    that every output frame truly grew by 4× in resolution (never silently falling back to bicubic!), resizes cleanly
    with `INTER_AREA` to the exact requested target (`2x`, `1440p`, `2160p`, or native `4x`), and measures real
    Laplacian sharpness gain vs bicubic.
    """
    if not frames_rgb:
        raise ValueError("Keine Frames für Super-Resolution.")

    src_h, src_w = frames_rgb[0].shape[:2]
    norm = normalize_upscale_mode(mode)
    out_w, out_h, eff_scale = compute_target_resolution(src_w, src_h, norm, roi_full_src_h=roi_full_src_h)

    if norm is None or eff_scale <= 1.02:
        return frames_rgb, UpscaleMetrics(
            mode=norm or "none",
            backend="native",
            src_width=src_w,
            src_height=src_h,
            out_width=src_w,
            out_height=src_h,
            scale_factor=1.0,
            wall_seconds=0.0,
            sharpness_gain_vs_bicubic=1.0,
        )

    esr_bin, models_dir = resolve_realesrgan_cli()
    model_name = "realesrgan-x4plus"
    if not (models_dir / f"{model_name}.param").is_file() or not (models_dir / f"{model_name}.bin").is_file():
        raise FileNotFoundError(
            f"RealESRGAN 4× Gewichte ({model_name}.bin/.param) fehlen in {models_dir}. "
            "Bitte im Modell-Manager installieren."
        )

    t0 = time.perf_counter()
    n_frames = len(frames_rgb)
    batch_root = (work_dir / "_esrgan_batch").resolve()
    in_dir = batch_root / "in"
    out_dir = batch_root / "out"
    if batch_root.exists():
        shutil.rmtree(batch_root, ignore_errors=True)
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Write numbered RGB frames (BGR for OpenCV PNG fast compression=1 for speed!)
        for idx, frame in enumerate(frames_rgb):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Super-Resolution abgebrochen.")
            cv2.imwrite(
                str(in_dir / f"{idx + 1:06d}.png"),
                cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_PNG_COMPRESSION, 1],
            )

        # Pick safe tile size for large inputs on 8 GB GPUs (auto=0 works up to ~1080p, 400px tile for >1280px)
        eff_tile = tile_size if tile_size > 0 else (400 if max(src_w, src_h) > 1280 else 0)
        cmd = [
            str(esr_bin),
            "-i",
            str(in_dir),
            "-o",
            str(out_dir),
            "-m",
            str(models_dir),
            "-n",
            model_name,
            "-s",
            "4",
            "-f",
            "png",
            "-j",
            "2:2:2",
        ]
        if eff_tile > 0:
            cmd.extend(["-t", str(eff_tile)])

        # Background watcher polls completed output PNG count for smooth UI progress during single batch call
        watcher_stop = threading.Event()

        def _watch_progress() -> None:
            last_cnt = -1
            while not watcher_stop.is_set():
                if on_frame_progress is not None:
                    try:
                        cnt = sum(1 for _ in out_dir.glob("*.png"))
                        if cnt != last_cnt:
                            last_cnt = cnt
                            on_frame_progress(min(cnt, n_frames), n_frames)
                    except OSError:
                        pass
                watcher_stop.wait(0.35)

        t_watch = threading.Thread(target=_watch_progress, daemon=True)
        t_watch.start()
        try:
            proc, _ = run_timed_subprocess(
                cmd,
                cwd=batch_root,
                timeout=max(600, n_frames * 15),
                cancel_event=cancel_event,
            )
        finally:
            watcher_stop.set()
            t_watch.join(timeout=1.0)

        if proc.returncode != 0:
            raise RuntimeError(
                f"RealESRGAN-x4plus Batch-Upscaling fehlgeschlagen (rc={proc.returncode}):\n"
                f"{proc.stderr[-1500:]}"
            )

        sr_frames: list[np.ndarray] = []
        sharp_ratios: list[float] = []
        sample_check_indices = {0, n_frames // 2, n_frames - 1}

        for idx in range(n_frames):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Super-Resolution abgebrochen.")
            out_png = out_dir / f"{idx + 1:06d}.png"
            if not out_png.is_file():
                raise RuntimeError(
                    f"RealESRGAN-x4plus hat Frame {idx + 1}/{n_frames} nicht erzeugt ({out_png.name})."
                )
            bgr = cv2.imread(str(out_png), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Konnte SR-Frame nicht dekodieren: {out_png}")

            # STRICT ANTI-SILENT-FAILURE GATE: verify true 4x pixel expansion occurred!
            got_h, got_w = bgr.shape[:2]
            if got_w < src_w * 3 or got_h < src_h * 3:
                raise RuntimeError(
                    f"RealESRGAN-x4plus lieferte ungültige Auflösung {got_w}x{got_h} statt ~{src_w * 4}x{src_h * 4}!"
                )

            rgb_4x = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if (got_w, got_h) != (out_w, out_h):
                interp = cv2.INTER_AREA if (out_w < got_w or out_h < got_h) else cv2.INTER_LANCZOS4
                rgb_target = cv2.resize(rgb_4x, (out_w, out_h), interpolation=interp)
            else:
                rgb_target = rgb_4x

            # Measure real sharpness gain over bicubic on sampled frames
            if idx in sample_check_indices:
                bic = cv2.resize(frames_rgb[idx], (out_w, out_h), interpolation=cv2.INTER_CUBIC)
                lap_sr = float(cv2.Laplacian(cv2.cvtColor(rgb_target, cv2.COLOR_RGB2GRAY), cv2.CV_32F).var())
                lap_bi = float(cv2.Laplacian(cv2.cvtColor(bic, cv2.COLOR_RGB2GRAY), cv2.CV_32F).var())
                if lap_bi > 1e-4:
                    sharp_ratios.append(lap_sr / lap_bi)

            rgb_final = _blend_micro_grain(rgb_target, frames_rgb[idx], grain_strength=grain_preserve)
            sr_frames.append(rgb_final)

        if on_frame_progress is not None:
            on_frame_progress(n_frames, n_frames)

        wall = round(time.perf_counter() - t0, 3)
        gain = round(float(np.mean(sharp_ratios)) if sharp_ratios else 1.0, 2)
        metrics = UpscaleMetrics(
            mode=norm,
            backend="realesrgan-x4plus-vulkan",
            src_width=src_w,
            src_height=src_h,
            out_width=out_w,
            out_height=out_h,
            scale_factor=eff_scale,
            wall_seconds=wall,
            sharpness_gain_vs_bicubic=gain,
        )
        return sr_frames, metrics
    finally:
        shutil.rmtree(batch_root, ignore_errors=True)


def is_realesrgan_ready() -> bool:
    found = find_realesrgan_cli()
    if found is None:
        return False
    exe_p, models_d = found
    return (
        exe_p.is_file()
        and (models_d / "realesrgan-x4plus.bin").is_file()
        and (models_d / "realesrgan-x4plus.param").is_file()
    )
