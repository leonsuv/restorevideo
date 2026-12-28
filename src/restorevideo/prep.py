"""Stage 1 (CPU): Video border/pillarbox crop, shot detection, deflicker, temporal denoise, de-block, and tonal mastering."""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from restorevideo.color_math import (
    linear_to_srgb,
    srgb_to_linear,
    srgb_u8_to_oklab,
)
from restorevideo.models import JobCancelledError
from restorevideo.video_io import VideoMetadata, decode_video_frames_rgb


@dataclass
class BorderCrop:
    top: int
    bottom: int
    left: int
    right: int
    orig_h: int
    orig_w: int

    @property
    def cropped_h(self) -> int:
        return self.orig_h - self.top - self.bottom

    @property
    def cropped_w(self) -> int:
        return self.orig_w - self.left - self.right

    @property
    def any_cropped(self) -> bool:
        return (self.top + self.bottom + self.left + self.right) > 0


@dataclass
class DitPadInfo:
    scaled_w: int
    scaled_h: int
    dit_w: int
    dit_h: int
    pad_top: int
    pad_bottom: int
    pad_left: int
    pad_right: int


@dataclass
class ShotSegment:
    shot_index: int
    start_frame: int
    end_frame: int  # inclusive
    keyframe_indices: list[int] = field(default_factory=list)
    hero_frame: int = 0


@dataclass
class SpatialRoi:
    x: float  # normalized left [0..1]
    y: float  # normalized top [0..1]
    w: float  # normalized width (0..1]
    h: float  # normalized height (0..1]

    def to_dict(self) -> dict[str, float]:
        return {
            "x": round(float(self.x), 5),
            "y": round(float(self.y), 5),
            "w": round(float(self.w), 5),
            "h": round(float(self.h), 5),
        }


def compute_roi_pixel_box(
    frame_w: int,
    frame_h: int,
    roi: SpatialRoi | dict[str, float],
    min_dim: int = 96,
) -> tuple[int, int, int, int]:
    """Convert normalized [0..1] ROI box into clamped, even-aligned `(x0, y0, x1, y1)` pixel coordinates."""
    rx = float(roi.x if isinstance(roi, SpatialRoi) else roi["x"])
    ry = float(roi.y if isinstance(roi, SpatialRoi) else roi["y"])
    rw = float(roi.w if isinstance(roi, SpatialRoi) else roi["w"])
    rh = float(roi.h if isinstance(roi, SpatialRoi) else roi["h"])

    rx = max(0.0, min(0.95, rx))
    ry = max(0.0, min(0.95, ry))
    rw = max(0.05, min(1.0 - rx, rw))
    rh = max(0.05, min(1.0 - ry, rh))

    x0 = int(round(rx * frame_w))
    y0 = int(round(ry * frame_h))
    x1 = int(round((rx + rw) * frame_w))
    y1 = int(round((ry + rh) * frame_h))

    eff_min_w = min(frame_w, max(32, min_dim))
    eff_min_h = min(frame_h, max(32, min_dim))
    if (x1 - x0) < eff_min_w:
        cx = (x0 + x1) // 2
        x0 = max(0, min(frame_w - eff_min_w, cx - eff_min_w // 2))
        x1 = x0 + eff_min_w
    if (y1 - y0) < eff_min_h:
        cy = (y0 + y1) // 2
        y0 = max(0, min(frame_h - eff_min_h, cy - eff_min_h // 2))
        y1 = y0 + eff_min_h

    # Ensure even width & height for clean H.264 yuv420p encoding
    x0 = x0 - (x0 % 2)
    y0 = y0 - (y0 % 2)
    w_box = max(2, (x1 - x0) - ((x1 - x0) % 2))
    h_box = max(2, (y1 - y0) - ((y1 - y0) % 2))
    x1 = min(frame_w, x0 + w_box)
    y1 = min(frame_h, y0 + h_box)
    if (x1 - x0) % 2 == 1 and x1 > x0 + 2:
        x1 -= 1
    if (y1 - y0) % 2 == 1 and y1 > y0 + 2:
        y1 -= 1
    return x0, y0, x1, y1


@dataclass
class VideoPrepResult:
    color_state: str
    residual_hue_summary: str
    jpeg_blockiness: float
    jpeg_grid_offset: tuple[int, int]
    halftone_score: float
    shadow_p05: float
    highlight_p995: float
    flicker_before: float
    flicker_after: float
    border: BorderCrop
    dit_pad: DitPadInfo
    metadata: VideoMetadata
    shots: list[ShotSegment]
    all_keyframe_indices: list[int]
    hero_frame_index: int
    hero_ref_padded_path: Path
    hero_clean_gray_path: Path
    hero_orig_cropped_path: Path
    vlm_hero_ref_padded_path: Path | None = None
    stabilization: dict[str, Any] = field(default_factory=dict)
    roi: dict[str, float] | None = None
    roi_pixel_box: list[int] | None = None
    full_cropped_w: int = 0
    full_cropped_h: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, Path):
                d[k] = str(v)
        return d


def _detect_single_edge_border(strip: np.ndarray, max_depth: int) -> int:
    """Detect uniform bright paper or dark pillarbox/letterbox border along top edge of `strip`."""
    if max_depth < 2 or strip.shape[0] <= max_depth + 8:
        return 0

    rows = strip[: max_depth + 6].astype(np.float32)
    tangential_grad = np.mean(np.abs(np.diff(rows, axis=1)), axis=1)
    bright_frac = np.mean(rows >= 218.0, axis=1)
    dark_frac = np.mean(rows <= 26.0, axis=1)
    row_med = np.median(rows, axis=1)

    if bright_frac[0] >= 0.80 and tangential_grad[0] <= 7.5:
        last_border = -1
        for i in range(max_depth):
            if bright_frac[i] >= 0.78 and tangential_grad[i] <= 8.5 and row_med[i] >= 220.0:
                last_border = i
            else:
                break
        if last_border >= 0:
            interior_med = float(np.median(rows[last_border + 1 : min(rows.shape[0], last_border + 6)]))
            interior_bright = float(np.mean(rows[last_border + 1 : min(rows.shape[0], last_border + 6)] >= 218.0))
            if (row_med[last_border] - interior_med) >= 18.0 or interior_bright <= 0.58:
                return last_border + 1

    if dark_frac[0] >= 0.85 and tangential_grad[0] <= 6.5:
        last_border = -1
        for i in range(max_depth):
            if dark_frac[i] >= 0.82 and tangential_grad[i] <= 7.5 and row_med[i] <= 26.0:
                last_border = i
            else:
                break
        if last_border >= 0:
            interior_med = float(np.median(rows[last_border + 1 : min(rows.shape[0], last_border + 6)]))
            if (interior_med - row_med[last_border]) >= 18.0:
                return last_border + 1

    return 0


def detect_border_crop(rgb_u8: np.ndarray, max_ratio: float = 0.08) -> BorderCrop:
    """Detect outer scan/letterbox/pillarbox margins on all 4 sides without touching sky or foreground."""
    h, w = rgb_u8.shape[:2]
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)

    max_y = max(2, int(round(h * max_ratio)))
    max_x = max(2, int(round(w * max_ratio)))

    top = _detect_single_edge_border(gray, max_y)
    bottom = _detect_single_edge_border(gray[::-1, :], max_y)
    left = _detect_single_edge_border(gray.T, max_x)
    right = _detect_single_edge_border(gray[:, ::-1].T, max_x)

    if (top + bottom) > int(0.18 * h):
        top = bottom = 0
    if (left + right) > int(0.18 * w):
        left = right = 0

    return BorderCrop(top=top, bottom=bottom, left=left, right=right, orig_h=h, orig_w=w)


def detect_video_border_crop(frames_rgb: list[np.ndarray], max_ratio: float = 0.08) -> BorderCrop:
    """Aggregate border detection conservatively across sampled frames so transient dark shots never trigger false crops."""
    if not frames_rgb:
        raise ValueError("Keine Frames für Border-Erkennung.")
    h, w = frames_rgb[0].shape[:2]
    n = len(frames_rgb)
    sample_idx = sorted(set(np.linspace(0, n - 1, min(n, 9), dtype=int).tolist()))
    crops = [detect_border_crop(frames_rgb[i], max_ratio=max_ratio) for i in sample_idx]

    # Use conservative 25th percentile (minimum persistent margin across the clip)
    top = int(np.percentile([c.top for c in crops], 25))
    bottom = int(np.percentile([c.bottom for c in crops], 25))
    left = int(np.percentile([c.left for c in crops], 25))
    right = int(np.percentile([c.right for c in crops], 25))

    # Keep cropped width/height even for clean H.264 yuv420p encoding
    if (h - top - bottom) % 2 == 1 and bottom > 0:
        bottom -= 1
    elif (h - top - bottom) % 2 == 1 and top > 0:
        top -= 1
    if (w - left - right) % 2 == 1 and right > 0:
        right -= 1
    elif (w - left - right) % 2 == 1 and left > 0:
        left -= 1

    return BorderCrop(top=top, bottom=bottom, left=left, right=right, orig_h=h, orig_w=w)


def classify_color_state(rgb_u8: np.ndarray) -> tuple[str, str]:
    """Classify frame into `grayscale`, `monochrome_tinted` (sepia/cast), or `faded_polychrome`."""
    L, a, b = srgb_u8_to_oklab(rgb_u8)
    chroma = np.hypot(a, b)
    mid = (L > 0.16) & (L < 0.90)
    if not np.any(mid):
        mid = np.ones_like(L, dtype=bool)

    c_mid = chroma[mid]
    p95_c = float(np.percentile(c_mid, 95))
    if p95_c < 0.012:
        return "grayscale", "none"

    a_mid = a[mid]
    b_mid = b[mid]
    pts = np.stack([a_mid - np.mean(a_mid), b_mid - np.mean(b_mid)], axis=0)
    cov = (pts @ pts.T) / max(pts.shape[1], 1)
    eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    eig_ratio = float(eigvals[1] / max(eigvals[0], 1e-9))

    cool_frac = float(np.mean((b_mid < -0.018) & (c_mid > 0.020)))
    green_frac = float(np.mean((a_mid < -0.018) & (c_mid > 0.020)))
    warm_frac = float(np.mean((b_mid > 0.018) & (c_mid > 0.020)))
    active_quadrants = sum(x >= 0.025 for x in (cool_frac, green_frac, warm_frac))

    if active_quadrants < 2 or (eig_ratio < 0.15 and float(np.sqrt(eigvals[1])) < 0.008):
        return "monochrome_tinted", "sepia_or_uniform_cast_discarded"

    hints: list[str] = []
    if cool_frac >= 0.025:
        hints.append(f"cool_blue_regions({cool_frac:.1%})")
    if green_frac >= 0.025:
        hints.append(f"green_foliage_or_paint({green_frac:.1%})")
    if warm_frac >= 0.025:
        hints.append(f"warm_earth_or_skin({warm_frac:.1%})")
    return "faded_polychrome", ", ".join(hints)


def measure_jpeg_and_halftone(gray_f32: np.ndarray) -> tuple[float, tuple[int, int], float]:
    """Measure shift-invariant 8x8 DCT/macroblock blockiness and 2D-FFT periodic interference."""
    h, w = gray_f32.shape
    dx = np.abs(gray_f32[:, 1:] - gray_f32[:, :-1])
    dy = np.abs(gray_f32[1:, :] - gray_f32[:-1, :])

    dx_smooth = np.minimum(dx, 0.08)
    dy_smooth = np.minimum(dy, 0.08)

    col_means = np.mean(dx_smooth, axis=0)
    row_means = np.mean(dy_smooth, axis=1)

    x_scores = [float(np.mean(col_means[ox::8])) for ox in range(min(8, len(col_means)))]
    y_scores = [float(np.mean(row_means[oy::8])) for oy in range(min(8, len(row_means)))]

    best_ox = int(np.argmax(x_scores))
    best_oy = int(np.argmax(y_scores))
    med_x = float(np.median(x_scores)) + 1e-6
    med_y = float(np.median(y_scores)) + 1e-6

    ratio_x = x_scores[best_ox] / med_x
    ratio_y = y_scores[best_oy] / med_y
    blockiness = max(0.0, 0.5 * (ratio_x + ratio_y) - 1.0)

    ch = min(512, h)
    cw = min(512, w)
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    patch = gray_f32[y0 : y0 + ch, x0 : x0 + cw] - float(np.mean(gray_f32[y0 : y0 + ch, x0 : x0 + cw]))
    win = np.outer(np.hanning(ch), np.hanning(cw)).astype(np.float32)
    spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(patch * win))))

    cy, cx = ch // 2, cw // 2
    yy, xx = np.ogrid[:ch, :cw]
    rad = np.hypot(yy - cy, xx - cx)
    off_axis = (rad > min(ch, cw) * 0.12) & (rad < min(ch, cw) * 0.45) & (np.abs(yy - cy) > 6) & (np.abs(xx - cx) > 6)
    if np.any(off_axis):
        vals = spec[off_axis]
        p999 = float(np.percentile(vals, 99.95))
        med = float(np.median(vals))
        std = float(np.std(vals)) + 1e-6
        halftone_score = max(0.0, (p999 - med) / std - 5.5)
    else:
        halftone_score = 0.0

    return round(blockiness, 4), (best_ox, best_oy), round(halftone_score, 4)


def adaptive_dejpeg_luminance(
    gray_f32: np.ndarray,
    blockiness: float,
    grid_offset: tuple[int, int],
) -> np.ndarray:
    """Remove 8x8 block steps and mosquito noise on luminance while preserving pores, wood, and film grain."""
    out = gray_f32.astype(np.float32).copy()
    if blockiness < 0.025:
        return out

    ox, oy = grid_offset
    strength = float(np.clip(blockiness * 2.2, 0.10, 0.42))
    step_thresh = float(np.clip(0.025 + 0.08 * blockiness, 0.025, 0.065))

    h, w = out.shape
    cols = np.arange(ox, w - 1, 8)
    cols = cols[(cols >= 1) & (cols < w - 2)]
    if len(cols) > 0:
        d_seam = out[:, cols + 1] - out[:, cols]
        d_left = out[:, cols] - out[:, cols - 1]
        d_right = out[:, cols + 2] - out[:, cols + 1]
        flat_interior = (np.abs(d_left) < step_thresh * 0.8) & (np.abs(d_right) < step_thresh * 0.8)
        small_step = np.abs(d_seam) < step_thresh
        mask = flat_interior & small_step
        corr = np.where(mask, strength * d_seam, 0.0).astype(np.float32)
        out[:, cols] += 0.5 * corr
        out[:, cols + 1] -= 0.5 * corr

    rows = np.arange(oy, h - 1, 8)
    rows = rows[(rows >= 1) & (rows < h - 2)]
    if len(rows) > 0:
        d_seam = out[rows + 1, :] - out[rows, :]
        d_up = out[rows, :] - out[rows - 1, :]
        d_dn = out[rows + 2, :] - out[rows + 1, :]
        flat_interior = (np.abs(d_up) < step_thresh * 0.8) & (np.abs(d_dn) < step_thresh * 0.8)
        small_step = np.abs(d_seam) < step_thresh
        mask = flat_interior & small_step
        corr = np.where(mask, strength * d_seam, 0.0).astype(np.float32)
        out[rows, :] += 0.5 * corr
        out[rows + 1, :] -= 0.5 * corr

    sigma_color = float(np.clip(0.018 + 0.045 * blockiness, 0.018, 0.040))
    bilateral = cv2.bilateralFilter(out, d=5, sigmaColor=sigma_color, sigmaSpace=2.0)
    gx = cv2.Sobel(out, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(out, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.hypot(gx, gy)
    edge_halo_zone = cv2.dilate((edge_mag > 0.16).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    edge_halo_zone = cv2.GaussianBlur(edge_halo_zone, (5, 5), 1.0) * (edge_mag < 0.12).astype(np.float32)
    blend_w = np.clip(0.25 + 0.45 * edge_halo_zone, 0.0, 0.65) * float(np.clip(blockiness * 3.0, 0.25, 0.85))

    cleaned = out * (1.0 - blend_w) + bilateral * blend_w
    return np.clip(cleaned, 0.0, 1.0).astype(np.float32)


def master_luminance_for_gamut(
    clean_srgb_gray: np.ndarray,
    black_anchor_override: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """Anchor milky shadows gently and roll off blown highlights (L > 0.865) with micro-contrast preservation."""
    L = np.clip(clean_srgb_gray.astype(np.float32), 0.0, 1.0)
    p05 = float(np.percentile(L, 0.5))
    p995 = float(np.percentile(L, 99.5))

    black_anchor = (
        float(black_anchor_override)
        if black_anchor_override is not None
        else min(max(p05 - 0.018, 0.0), 0.065)
    )
    if black_anchor > 0.002:
        toe_weight = np.clip(1.0 - L / 0.55, 0.0, 1.0) ** 1.5
        L_anchored = np.clip(L - black_anchor * toe_weight, 0.0, 1.0)
    else:
        L_anchored = L.copy()

    knee = np.float32(0.865)
    headroom = np.float32(0.063)
    over = np.maximum(L_anchored - knee, np.float32(0.0))
    rolled = np.where(
        L_anchored > knee,
        knee + headroom * np.tanh(over / np.float32(0.085)),
        L_anchored,
    ).astype(np.float32)

    hi_mask = np.clip((L_anchored - knee) / np.float32(0.135), 0.0, 1.0)
    local_detail = L_anchored - cv2.GaussianBlur(L_anchored, (0, 0), 2.5)
    mastered = np.clip(rolled + np.float32(0.65) * hi_mask * local_detail, 0.0, 0.948).astype(np.float32)

    return mastered, round(p05, 4), round(p995, 4)


def detect_shots_and_keyframes(
    gray_frames: list[np.ndarray],
    keyframe_interval: int = 24,
    scene_detect: bool = True,
) -> list[ShotSegment]:
    """Detect shot boundaries via histogram chi-square + normalized MAD, then choose sharp anchor keyframes per shot."""
    n = len(gray_frames)
    if n == 0:
        return []

    cut_starts: list[int] = [0]
    if scene_detect and n >= 4:
        # Downsample frames to 128x72 for ultra-fast shot boundary scoring
        smalls = [cv2.resize(g, (128, 72), interpolation=cv2.INTER_AREA) for g in gray_frames]
        hists = [cv2.calcHist([np.clip(s * 255.0, 0, 255).astype(np.uint8)], [0], None, [32], [0, 256]).flatten() for s in smalls]
        hists = [h / (np.sum(h) + 1e-6) for h in hists]

        mads = [float(np.mean(np.abs(smalls[i] - smalls[i - 1]))) for i in range(1, n)]
        chi_sqs = [
            float(np.sum(((hists[i] - hists[i - 1]) ** 2) / (hists[i] + hists[i - 1] + 1e-4)))
            for i in range(1, n)
        ]

        med_mad = float(np.median(mads)) if mads else 0.0
        min_shot_len = 6
        for i in range(1, n):
            mad = mads[i - 1]
            chi = chi_sqs[i - 1]
            is_cut = (mad > max(0.16, med_mad * 3.8) and chi > 0.22) or (mad > 0.28 and chi > 0.14)
            if is_cut and (i - cut_starts[-1]) >= min_shot_len:
                cut_starts.append(i)

    shots: list[ShotSegment] = []
    for s_idx, start_f in enumerate(cut_starts):
        end_f = (cut_starts[s_idx + 1] - 1) if (s_idx + 1 < len(cut_starts)) else (n - 1)
        shot_len = end_f - start_f + 1

        # Compute sharpness (Laplacian variance) on compact thumbnails to prefer crisp non-blurred keyframes
        sharpness: list[float] = []
        for fi in range(start_f, end_f + 1):
            thumb = cv2.resize(gray_frames[fi], (256, 144), interpolation=cv2.INTER_AREA)
            sharpness.append(float(cv2.Laplacian(thumb, cv2.CV_32F).var()))

        # Pick hero frame near 25%-50% of shot with highest sharpness
        hero_lo = int(0.15 * (shot_len - 1))
        hero_hi = max(hero_lo, int(0.65 * (shot_len - 1)))
        hero_rel = hero_lo + int(np.argmax(sharpness[hero_lo : hero_hi + 1]))
        hero_frame = start_f + hero_rel

        if keyframe_interval <= 0:
            # Shot-anchor mode: 1 keyframe for short shots (<=36 frames), or start + end for longer shots
            if shot_len <= 36:
                kf_indices = [hero_frame]
            else:
                kf_indices = [start_f, end_f]
        elif keyframe_interval == 1:
            kf_indices = list(range(start_f, end_f + 1))
        else:
            # Uniformly spaced anchors covering [start_f .. end_f], nudging interior anchors +-2 frames to sharpest frame
            if shot_len <= max(4, keyframe_interval // 2):
                kf_indices = [hero_frame]
            else:
                num_kfs = max(2, int(np.ceil((shot_len - 1) / float(keyframe_interval))) + 1)
                raw_pts = np.linspace(start_f, end_f, num_kfs)
                picked: list[int] = []
                for idx_p, pt in enumerate(raw_pts):
                    f_nom = int(round(pt))
                    if 0 < idx_p < num_kfs - 1:
                        win_lo = max(start_f + 1, f_nom - 2)
                        win_hi = min(end_f - 1, f_nom + 2)
                        best_f = max(range(win_lo, win_hi + 1), key=lambda f: sharpness[f - start_f])
                        f_nom = best_f
                    if f_nom not in picked:
                        picked.append(f_nom)
                kf_indices = sorted(picked)

        # Ensure hero_frame is one of the keyframes if single-shot or snap hero to nearest keyframe
        if hero_frame not in kf_indices:
            hero_frame = min(kf_indices, key=lambda k: abs(k - hero_frame))

        shots.append(
            ShotSegment(
                shot_index=s_idx,
                start_frame=start_f,
                end_frame=end_f,
                keyframe_indices=kf_indices,
                hero_frame=hero_frame,
            )
        )

    return shots


def measure_temporal_flicker(gray_frames: list[np.ndarray], shots: list[ShotSegment]) -> float:
    """Measure frame-to-frame global luminance exposure flicker inside shots (mean |Δmean(L)|)."""
    diffs: list[float] = []
    for sh in shots:
        if sh.end_frame <= sh.start_frame:
            continue
        means = [float(np.mean(gray_frames[i])) for i in range(sh.start_frame, sh.end_frame + 1)]
        for i in range(1, len(means)):
            diffs.append(abs(means[i] - means[i - 1]))
    return round(float(np.mean(diffs)) if diffs else 0.0, 5)


def temporal_deflicker_luminance(
    gray_frames: list[np.ndarray],
    shots: list[ShotSegment],
    sigma_frames: float = 4.5,
) -> list[np.ndarray]:
    """Eliminate 8mm/16mm/VHS exposure flicker per shot via Gaussian temporal smoothing of (mean, std) envelopes."""
    out = [g.copy() for g in gray_frames]
    for sh in shots:
        length = sh.end_frame - sh.start_frame + 1
        if length < 3:
            continue
        means = np.array([float(np.mean(out[i])) for i in range(sh.start_frame, sh.end_frame + 1)], dtype=np.float32)
        stds = np.array([float(np.std(out[i])) for i in range(sh.start_frame, sh.end_frame + 1)], dtype=np.float32)

        sig = min(sigma_frames, max(1.0, length / 4.0))
        smooth_means = gaussian_filter1d(means, sigma=sig, mode="nearest")
        smooth_stds = gaussian_filter1d(stds, sigma=sig, mode="nearest")

        for rel_i, f_idx in enumerate(range(sh.start_frame, sh.end_frame + 1)):
            m_cur = max(float(means[rel_i]), 1e-4)
            s_cur = max(float(stds[rel_i]), 1e-3)
            gain = float(np.clip(smooth_stds[rel_i] / s_cur, 0.88, 1.14))
            # Gentle blend (75% stabilized) so true intentional fades/pans stay natural
            gain_eff = 1.0 + 0.75 * (gain - 1.0)
            target_mean = float(means[rel_i] + 0.85 * (smooth_means[rel_i] - means[rel_i]))
            stabilized = (out[f_idx] - np.float32(m_cur)) * np.float32(gain_eff) + np.float32(target_mean)
            out[f_idx] = np.clip(stabilized, 0.0, 1.0).astype(np.float32)

    return out


def temporal_denoise_luminance(
    gray_frames: list[np.ndarray],
    shots: list[ShotSegment],
    strength: float = 0.32,
    cancel_event: threading.Event | None = None,
) -> list[np.ndarray]:
    """Motion-compensated temporal dust/speckle & MPEG noise suppression on L* using DIS optical flow."""
    n = len(gray_frames)
    if n < 3 or strength <= 0.01:
        return gray_frames

    h, w = gray_frames[0].shape
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    out = [g.copy() for g in gray_frames]

    for sh in shots:
        if sh.end_frame - sh.start_frame < 2:
            continue
        u8_shot = [
            np.clip(np.round(gray_frames[i] * 255.0), 0, 255).astype(np.uint8)
            for i in range(sh.start_frame, sh.end_frame + 1)
        ]
        for rel_i in range(1, len(u8_shot) - 1):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Temporales Denoising abgebrochen.")
            f_idx = sh.start_frame + rel_i
            cur_u8 = u8_shot[rel_i]
            prev_u8 = u8_shot[rel_i - 1]
            next_u8 = u8_shot[rel_i + 1]

            flow_prev = dis.calc(cur_u8, prev_u8, None)
            flow_next = dis.calc(cur_u8, next_u8, None)

            warped_prev = cv2.remap(
                gray_frames[f_idx - 1],
                grid_x + flow_prev[..., 0],
                grid_y + flow_prev[..., 1],
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            warped_next = cv2.remap(
                gray_frames[f_idx + 1],
                grid_x + flow_next[..., 0],
                grid_y + flow_next[..., 1],
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

            cur = gray_frames[f_idx]
            # 1) Impulse dust/scratch detection: pixel differs strongly from BOTH aligned neighbors while neighbors agree
            neighbor_agree = np.abs(warped_prev - warped_next) < np.float32(0.06)
            neighbor_avg = np.float32(0.5) * (warped_prev + warped_next)
            dust_spike = neighbor_agree & (np.abs(cur - neighbor_avg) > np.float32(0.11))

            # 2) Motion-gated soft temporal blend for stationary/smoothly tracked grain & compression noise
            w_prev = np.exp(-((cur - warped_prev) / np.float32(0.045)) ** 2) * np.float32(strength)
            w_next = np.exp(-((cur - warped_next) / np.float32(0.045)) ** 2) * np.float32(strength)
            blended = (cur + w_prev * warped_prev + w_next * warped_next) / (np.float32(1.0) + w_prev + w_next)
            out[f_idx] = np.where(dust_spike, neighbor_avg, blended).astype(np.float32)

    return out


def build_zero_crop_dit_reference(
    mastered_gray_f32: np.ndarray,
    target_pixels: int = 360_000,
    multiple: int = 16,
) -> tuple[np.ndarray, DitPadInfo]:
    """Scale aspect-preserving to ~0.36 MP with INTER_AREA and reflect-pad to exact multiples of 16."""
    h, w = mastered_gray_f32.shape
    scale = float(np.sqrt(target_pixels / max(h * w, 1)))
    scale = min(scale, 1.25)

    scaled_w = max(multiple, int(round(w * scale)))
    scaled_h = max(multiple, int(round(h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(mastered_gray_f32, (scaled_w, scaled_h), interpolation=interp)

    dit_w = ((scaled_w + multiple - 1) // multiple) * multiple
    dit_h = ((scaled_h + multiple - 1) // multiple) * multiple

    pad_w = dit_w - scaled_w
    pad_h = dit_h - scaled_h
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_REFLECT_101,
    )
    padded_u8 = np.clip(np.round(padded * 255.0), 0, 255).astype(np.uint8)
    padded_rgb = np.stack([padded_u8, padded_u8, padded_u8], axis=-1)

    info = DitPadInfo(
        scaled_w=scaled_w,
        scaled_h=scaled_h,
        dit_w=dit_w,
        dit_h=dit_h,
        pad_top=pad_top,
        pad_bottom=pad_bottom,
        pad_left=pad_left,
        pad_right=pad_right,
    )
    return padded_rgb, info


def strip_dit_padding_and_resize(
    gen_rgb_u8: np.ndarray,
    pad: DitPadInfo,
    target_w: int,
    target_h: int,
) -> np.ndarray:
    """Strip exact reflect-pad border from sd-cli output and resize bicubically to full L_clean resolution."""
    h, w = gen_rgb_u8.shape[:2]
    if (w, h) != (pad.dit_w, pad.dit_h):
        gen_rgb_u8 = cv2.resize(gen_rgb_u8, (pad.dit_w, pad.dit_h), interpolation=cv2.INTER_CUBIC)

    y1 = pad.pad_top
    y2 = pad.dit_h - pad.pad_bottom
    x1 = pad.pad_left
    x2 = pad.dit_w - pad.pad_right
    unpadded = gen_rgb_u8[y1:y2, x1:x2]

    if (unpadded.shape[1], unpadded.shape[0]) != (target_w, target_h):
        return cv2.resize(unpadded, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    return unpadded


def reattach_cleaned_border(
    restored_cropped_rgb_u8: np.ndarray,
    orig_full_rgb_u8: np.ndarray,
    border: BorderCrop,
    scale: int = 1,
) -> np.ndarray:
    """Optionally re-attach desaturated neutral letterbox/pillarbox border when `keep_border` is enabled."""
    if not border.any_cropped:
        return restored_cropped_rgb_u8

    full_gray = cv2.cvtColor(orig_full_rgb_u8, cv2.COLOR_RGB2GRAY)
    if scale > 1:
        full_gray = cv2.resize(
            full_gray,
            (border.orig_w * scale, border.orig_h * scale),
            interpolation=cv2.INTER_CUBIC,
        )
    canvas = np.stack([full_gray, full_gray, full_gray], axis=-1)
    y1 = border.top * scale
    y2 = (border.orig_h - border.bottom) * scale
    x1 = border.left * scale
    x2 = (border.orig_w - border.right) * scale
    canvas[y1:y2, x1:x2] = restored_cropped_rgb_u8
    return canvas


def run_stage1_video_prep(
    input_path: Path,
    work_dir: Path,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    keyframe_interval: int = 24,
    scene_detect: bool = True,
    deflicker: bool = True,
    temporal_denoise: bool = True,
    deinterlace: bool = False,
    stabilization_mode: str = "off",
    roi: SpatialRoi | dict[str, float] | None = None,
    target_pixels: int = 360_000,
    cancel_event: threading.Event | None = None,
) -> tuple[VideoPrepResult, list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Execute Stage 1 end-to-end on CPU for an entire video clip (including optional stabilization & ROI crop).

    When `roi` is set (Selected-Area Fast Preview), shot detection, camera stabilization, and the full-frame VLM
    reference are ALL computed on the full border-cropped frame FIRST, then cropped to the exact ROI box so preview
    stabilization and scene colors match a full-frame render 1:1 while running 5x-15x faster.
    """
    from restorevideo.stabilize import normalize_stabilization_mode, stabilize_video_frames

    work_dir.mkdir(parents=True, exist_ok=True)
    orig_full_frames, meta = decode_video_frames_rgb(
        input_path,
        start_sec=start_sec,
        end_sec=end_sec,
        deinterlace=deinterlace,
        cancel_event=cancel_event,
    )

    border = detect_video_border_crop(orig_full_frames)
    y1 = border.top
    y2 = border.orig_h - border.bottom
    x1 = border.left
    x2 = border.orig_w - border.right
    orig_cropped_full = [f[y1:y2, x1:x2] for f in orig_full_frames]
    full_h, full_w = orig_cropped_full[0].shape[:2]

    # Fast grayscale preview strictly for full-frame shot detection (before stabilization so cuts never blur!)
    full_det_gray = [
        (cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) / np.float32(255.0))
        for f in orig_cropped_full
    ]
    shots = detect_shots_and_keyframes(
        full_det_gray,
        keyframe_interval=keyframe_interval,
        scene_detect=scene_detect,
    )
    all_kf = sorted({k for sh in shots for k in sh.keyframe_indices})
    hero_idx = shots[0].hero_frame if shots else 0

    # Stage 1b: Full-frame shot-aware camera stabilization (computed BEFORE optional ROI crop!)
    stab_mode = normalize_stabilization_mode(stabilization_mode)
    if stab_mode != "off":
        working_full_frames, _, stab_metrics = stabilize_video_frames(
            frames_rgb=orig_cropped_full,
            shots=shots,
            fps=meta.fps,
            mode=stab_mode,
            cancel_event=cancel_event,
        )
    else:
        working_full_frames = orig_cropped_full
        from restorevideo.stabilize import StabilizationMetrics

        stab_metrics = StabilizationMetrics(mode="off")

    # Build full-frame VLM hero reference so cached scene_spec.json always sees the entire scene
    hero_full_lin = srgb_to_linear(working_full_frames[hero_idx].astype(np.float32) / np.float32(255.0))
    hero_full_gray = linear_to_srgb(
        np.float32(0.2126) * hero_full_lin[..., 0]
        + np.float32(0.7152) * hero_full_lin[..., 1]
        + np.float32(0.0722) * hero_full_lin[..., 2]
    )
    hero_full_mastered, _, _ = master_luminance_for_gamut(hero_full_gray)
    vlm_hero_padded_rgb, _ = build_zero_crop_dit_reference(hero_full_mastered, target_pixels=target_pixels)
    vlm_hero_ref_path = work_dir / "hero_ref_padded_full.png"
    cv2.imwrite(str(vlm_hero_ref_path), cv2.cvtColor(vlm_hero_padded_rgb, cv2.COLOR_RGB2BGR))

    # Stage 1c: Optional Spatial ROI Crop for fast area previews
    roi_dict: dict[str, float] | None = None
    roi_box_list: list[int] | None = None
    if roi is not None:
        rx0, ry0, rx1, ry1 = compute_roi_pixel_box(full_w, full_h, roi)
        roi_obj = roi if isinstance(roi, SpatialRoi) else SpatialRoi(**roi)
        roi_dict = roi_obj.to_dict()
        roi_box_list = [rx0, ry0, rx1, ry1]
        working_frames = [f[ry0:ry1, rx0:rx1] for f in working_full_frames]
        orig_compare_frames = [f[ry0:ry1, rx0:rx1] for f in orig_cropped_full]
    else:
        working_frames = working_full_frames
        orig_compare_frames = orig_cropped_full

    # Convert every working frame to true perceptual linear luminance discarding sepia/cast
    raw_gray_frames: list[np.ndarray] = []
    for f in working_frames:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Stage 1 abgebrochen.")
        rgb_lin = srgb_to_linear(f.astype(np.float32) / np.float32(255.0))
        lum_lin = (
            np.float32(0.2126) * rgb_lin[..., 0]
            + np.float32(0.7152) * rgb_lin[..., 1]
            + np.float32(0.0722) * rgb_lin[..., 2]
        )
        raw_gray_frames.append(linear_to_srgb(lum_lin))

    color_state, residual_hints = classify_color_state(orig_cropped_full[hero_idx])
    blockiness, offset, halftone_score = measure_jpeg_and_halftone(raw_gray_frames[hero_idx])

    flicker_before = measure_temporal_flicker(raw_gray_frames, shots)
    clean_gray_frames = raw_gray_frames

    # Adaptive de-JPEG / macroblock smoothing across frames if compression blocking detected
    if blockiness >= 0.025:
        clean_gray_frames = [
            adaptive_dejpeg_luminance(g, blockiness=blockiness, grid_offset=offset)
            for g in clean_gray_frames
        ]

    # Temporal exposure deflicker per shot
    if deflicker:
        clean_gray_frames = temporal_deflicker_luminance(clean_gray_frames, shots)
    flicker_after = measure_temporal_flicker(clean_gray_frames, shots)

    # Motion-compensated temporal dust & noise cleanup
    if temporal_denoise:
        clean_gray_frames = temporal_denoise_luminance(
            clean_gray_frames,
            shots,
            strength=0.30,
            cancel_event=cancel_event,
        )

    # Compute consistent per-shot black-point anchor so mastering never introduces flicker!
    mastered_gray_frames: list[np.ndarray] = [np.empty_like(clean_gray_frames[0]) for _ in clean_gray_frames]
    p05_vals: list[float] = []
    p995_vals: list[float] = []
    for sh in shots:
        shot_sample = clean_gray_frames[sh.start_frame : sh.end_frame + 1 : max(1, (sh.end_frame - sh.start_frame + 1) // 8)]
        shot_p05 = float(np.median([float(np.percentile(g, 0.5)) for g in shot_sample]))
        shot_black_anchor = min(max(shot_p05 - 0.018, 0.0), 0.065)
        for fi in range(sh.start_frame, sh.end_frame + 1):
            m_g, p05, p995 = master_luminance_for_gamut(
                clean_gray_frames[fi],
                black_anchor_override=shot_black_anchor,
            )
            mastered_gray_frames[fi] = m_g
            if fi == sh.hero_frame:
                p05_vals.append(p05)
                p995_vals.append(p995)

    # Build zero-crop DiT reference for the hero keyframe (and compute pad_info shared across all frames)
    hero_padded_rgb, pad_info = build_zero_crop_dit_reference(
        mastered_gray_frames[hero_idx],
        target_pixels=target_pixels,
    )

    roi_sfx = f"_roi_{roi_box_list[0]}_{roi_box_list[1]}_{roi_box_list[2]}_{roi_box_list[3]}" if roi_box_list else ""
    hero_ref_path = work_dir / f"hero_ref_padded{roi_sfx}.png"
    hero_clean_path = work_dir / f"hero_L_clean_16bit{roi_sfx}.png"
    hero_orig_path = work_dir / f"hero_orig_cropped{roi_sfx}.png"

    cv2.imwrite(str(hero_ref_path), cv2.cvtColor(hero_padded_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(
        str(hero_clean_path),
        np.clip(np.round(clean_gray_frames[hero_idx] * 65535.0), 0, 65535).astype(np.uint16),
    )
    cv2.imwrite(str(hero_orig_path), cv2.cvtColor(orig_compare_frames[hero_idx], cv2.COLOR_RGB2BGR))

    prep_res = VideoPrepResult(
        color_state=color_state,
        residual_hue_summary=residual_hints,
        jpeg_blockiness=blockiness,
        jpeg_grid_offset=offset,
        halftone_score=halftone_score,
        shadow_p05=round(float(np.mean(p05_vals)) if p05_vals else 0.0, 4),
        highlight_p995=round(float(np.mean(p995_vals)) if p995_vals else 1.0, 4),
        flicker_before=flicker_before,
        flicker_after=flicker_after,
        border=border,
        dit_pad=pad_info,
        metadata=meta,
        shots=shots,
        all_keyframe_indices=all_kf,
        hero_frame_index=hero_idx,
        hero_ref_padded_path=hero_ref_path,
        hero_clean_gray_path=hero_clean_path,
        hero_orig_cropped_path=hero_orig_path,
        vlm_hero_ref_padded_path=vlm_hero_ref_path,
        stabilization=stab_metrics.to_dict(),
        roi=roi_dict,
        roi_pixel_box=roi_box_list,
        full_cropped_w=full_w,
        full_cropped_h=full_h,
    )
    return prep_res, orig_full_frames, orig_compare_frames, clean_gray_frames, mastered_gray_frames
