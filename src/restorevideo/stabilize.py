"""Shot-aware archival video stabilization (gate-weave, handheld wobble, and tripod lock) with zero black borders."""

from __future__ import annotations

import math
import threading
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from restorevideo.models import JobCancelledError
from restorevideo.prep import ShotSegment

STABILIZATION_MODES = ("off", "low", "medium", "high")

# Per-preset physical smoothing & safe crop limits:
# (sigma_seconds, max_shift_frac, max_rot_deg, max_auto_zoom)
_PRESET_PARAMS: dict[str, tuple[float, float, float, float]] = {
    "low": (0.28, 0.025, 1.2, 1.07),
    "medium": (0.68, 0.055, 3.0, 1.15),
    "high": (1.40, 0.095, 5.5, 1.24),
}


@dataclass
class StabilizationMetrics:
    mode: str = "off"
    shake_before_px: float = 0.0
    shake_after_px: float = 0.0
    shake_reduction_pct: float = 0.0
    auto_zoom_factor: float = 1.0
    tracked_pairs: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_stabilization_mode(mode: str | None) -> str:
    m = (mode or "off").strip().lower()
    if m in ("med", "normal"):
        return "medium"
    if m in ("none", "false", "0", ""):
        return "off"
    if m not in STABILIZATION_MODES:
        raise ValueError(f"Unsupported stabilization mode '{mode}'. Choose from: {', '.join(STABILIZATION_MODES)}.")
    return m


def _estimate_pair_motion(prev_u8: np.ndarray, curr_u8: np.ndarray) -> tuple[float, float, float, bool]:
    """Estimate rigid 2D camera motion (dx, dy, d_angle_rad) from prev -> curr using FB-gated LK + RANSAC."""
    h, w = prev_u8.shape[:2]
    min_dist = max(10, min(h, w) // 32)
    pts0 = cv2.goodFeaturesToTrack(
        prev_u8,
        maxCorners=320,
        qualityLevel=0.01,
        minDistance=min_dist,
        blockSize=5,
    )
    if pts0 is None or len(pts0) < 8:
        return 0.0, 0.0, 0.0, False

    lk_params = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    pts1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(prev_u8, curr_u8, pts0, None, **lk_params)
    if pts1 is None or st_fwd is None:
        return 0.0, 0.0, 0.0, False

    # Backward tracking check eliminates foreground occlusions & moving streetcars/people
    pts0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(curr_u8, prev_u8, pts1, None, **lk_params)
    if pts0_back is None or st_bwd is None:
        return 0.0, 0.0, 0.0, False

    fb_err = np.linalg.norm((pts0 - pts0_back).reshape(-1, 2), axis=1)
    valid = (st_fwd.reshape(-1) == 1) & (st_bwd.reshape(-1) == 1) & (fb_err < 1.6)
    if int(np.sum(valid)) < 8:
        return 0.0, 0.0, 0.0, False

    p0 = pts0[valid].reshape(-1, 2)
    p1 = pts1[valid].reshape(-1, 2)

    mat, inliers = cv2.estimateAffinePartial2D(
        p0,
        p1,
        method=cv2.RANSAC,
        ransacReprojThreshold=2.5,
        maxIters=2000,
        confidence=0.995,
    )
    if mat is None or inliers is None or int(np.sum(inliers)) < 6:
        return 0.0, 0.0, 0.0, False

    # Evaluate translation around the frame center so rotation & translation decouple cleanly!
    cx, cy = w * 0.5, h * 0.5
    da = float(math.atan2(mat[1, 0], mat[0, 0]))
    # Where does center (cx, cy) move under mat?
    cx_next = float(mat[0, 0] * cx + mat[0, 1] * cy + mat[0, 2])
    cy_next = float(mat[1, 0] * cx + mat[1, 1] * cy + mat[1, 2])
    dx = cx_next - cx
    dy = cy_next - cy

    # Reject impossible single-frame film splice spikes
    max_jump_x = w * 0.14
    max_jump_y = h * 0.14
    max_jump_a = math.radians(8.0)
    if abs(dx) > max_jump_x or abs(dy) > max_jump_y or abs(da) > max_jump_a:
        return 0.0, 0.0, 0.0, False

    return dx, dy, da, True


def _detrended_smooth(traj: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth a 1D cumulative camera trajectory while preserving steady linear camera pans without edge lag."""
    n = len(traj)
    if n < 3 or sigma <= 0.2:
        return traj.copy()
    trend = np.linspace(float(traj[0]), float(traj[-1]), n, dtype=np.float64)
    detrended = traj - trend
    smoothed = gaussian_filter1d(detrended, sigma=sigma, mode="nearest")
    return (smoothed + trend).astype(np.float64)


def _highfreq_jitter_rms(x: np.ndarray, y: np.ndarray, a: np.ndarray, radius_px: float) -> float:
    """Measure RMS high-frequency camera shake (2nd finite difference in pixels, including rotational edge motion)."""
    if len(x) < 3:
        return 0.0
    ddx = np.diff(x, n=2)
    ddy = np.diff(y, n=2)
    dda_px = np.diff(a, n=2) * radius_px
    mag = np.sqrt(ddx * ddx + ddy * ddy + dda_px * dda_px)
    return float(np.sqrt(np.mean(mag * mag)))


def _build_centered_warp_matrix(
    w: int,
    h: int,
    tx: float,
    ty: float,
    angle_rad: float,
    zoom: float,
) -> np.ndarray:
    """Build 2x3 affine matrix applying p_dst = center + zoom * (R(angle) * (p_src - center) + (tx, ty))."""
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    a00 = zoom * c
    a01 = -zoom * s
    a10 = zoom * s
    a11 = zoom * c
    # Center-relative shift applied before zoom:
    b0 = cx + zoom * tx - (a00 * cx + a01 * cy)
    b1 = cy + zoom * ty - (a10 * cx + a11 * cy)
    return np.array([[a00, a01, b0], [a10, a11, b1]], dtype=np.float64)


def _compute_safe_zoom(
    w: int,
    h: int,
    corr_x: np.ndarray,
    corr_y: np.ndarray,
    corr_a: np.ndarray,
    max_zoom: float,
) -> float:
    """Compute exact minimum uniform zoom >= 1.0 keeping all 4 corners inside source bounds across a shot."""
    hw = w * 0.5
    hh = h * 0.5
    needed = 1.0
    for tx, ty, ang in zip(corr_x, corr_y, corr_a):
        ca = math.cos(float(ang))
        sa = math.sin(float(ang))
        # Inverse map: x_src = (ca*u + sa*v)/z - (ca*tx + sa*ty)
        # Worst-case corner magnitude must stay <= hw and <= hh
        shift_x = abs(ca * float(tx) + sa * float(ty))
        shift_y = abs(-sa * float(tx) + ca * float(ty))
        denom_x = max(hw - shift_x, hw * 0.35)
        denom_y = max(hh - shift_y, hh * 0.35)
        zx = (abs(ca) * hw + abs(sa) * hh) / denom_x
        zy = (abs(sa) * hw + abs(ca) * hh) / denom_y
        needed = max(needed, zx, zy)
    # Add tiny 0.4% safety margin for Lanczos tap radius
    if needed > 1.0005:
        needed *= 1.004
    return float(min(max(1.0, needed), max_zoom))


def estimate_shot_stabilization_matrices(
    frames_rgb: list[np.ndarray],
    shots: list[ShotSegment],
    fps: float = 24.0,
    mode: str = "medium",
    cancel_event: threading.Event | None = None,
) -> tuple[list[np.ndarray], StabilizationMetrics]:
    """Compute per-frame 2x3 stabilization warp matrices across all shots without crossing scene cuts."""
    norm_mode = normalize_stabilization_mode(mode)
    n = len(frames_rgb)
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

    if norm_mode == "off" or n < 3:
        return [identity.copy() for _ in range(n)], StabilizationMetrics(mode=norm_mode)

    sigma_sec, max_shift_frac, max_rot_deg, max_zoom = _PRESET_PARAMS[norm_mode]
    h, w = frames_rgb[0].shape[:2]
    max_shift_x = w * max_shift_frac
    max_shift_y = h * max_shift_frac
    max_rot_rad = math.radians(max_rot_deg)
    rot_radius = 0.35 * math.hypot(w, h)

    matrices: list[np.ndarray] = [identity.copy() for _ in range(n)]
    before_list: list[float] = []
    after_list: list[float] = []
    zoom_list: list[float] = []
    total_tracked = 0

    for sh in shots:
        s0, s1 = sh.start_frame, sh.end_frame
        shot_len = s1 - s0 + 1
        if shot_len < 3:
            zoom_list.append(1.0)
            continue

        # Build mild-denoised uint8 grayscale thumbnails (full res up to 960px wide for fast, subpixel tracking)
        track_scale = min(1.0, 960.0 / max(w, 1))
        tw = max(64, int(round(w * track_scale)))
        th = max(64, int(round(h * track_scale)))

        gray_u8: list[np.ndarray] = []
        for fi in range(s0, s1 + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Video-Stabilisierung abgebrochen.")
            g = cv2.cvtColor(frames_rgb[fi], cv2.COLOR_RGB2GRAY) if frames_rgb[fi].ndim == 3 else frames_rgb[fi]
            if track_scale < 0.99:
                g = cv2.resize(g, (tw, th), interpolation=cv2.INTER_AREA)
            g = cv2.GaussianBlur(g, (3, 3), 0.7)
            gray_u8.append(g)

        dxs = np.zeros(shot_len, dtype=np.float64)
        dys = np.zeros(shot_len, dtype=np.float64)
        das = np.zeros(shot_len, dtype=np.float64)

        inv_scale = 1.0 / max(track_scale, 1e-6)
        for i in range(1, shot_len):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Video-Stabilisierung abgebrochen.")
            dx, dy, da, ok = _estimate_pair_motion(gray_u8[i - 1], gray_u8[i])
            if ok:
                dxs[i] = dx * inv_scale
                dys[i] = dy * inv_scale
                das[i] = da
                total_tracked += 1

        traj_x = np.cumsum(dxs)
        traj_y = np.cumsum(dys)
        traj_a = np.cumsum(das)

        sigma_frames = max(1.5, min(sigma_sec * max(fps, 1.0), shot_len * 0.45))
        smooth_x = _detrended_smooth(traj_x, sigma=sigma_frames)
        smooth_y = _detrended_smooth(traj_y, sigma=sigma_frames)
        smooth_a = _detrended_smooth(traj_a, sigma=sigma_frames)

        # Soft-clamp correction smoothly via tanh so extreme jolts never cause harsh border cropping
        raw_cx = smooth_x - traj_x
        raw_cy = smooth_y - traj_y
        raw_ca = smooth_a - traj_a

        corr_x = max_shift_x * np.tanh(raw_cx / max(max_shift_x, 1e-6))
        corr_y = max_shift_y * np.tanh(raw_cy / max(max_shift_y, 1e-6))
        corr_a = max_rot_rad * np.tanh(raw_ca / max(max_rot_rad, 1e-6))

        # Measure real shake reduction using actual applied (clamped) trajectory
        applied_x = traj_x + corr_x
        applied_y = traj_y + corr_y
        applied_a = traj_a + corr_a
        before_rms = _highfreq_jitter_rms(traj_x, traj_y, traj_a, rot_radius)
        after_rms = _highfreq_jitter_rms(applied_x, applied_y, applied_a, rot_radius)
        before_list.append(before_rms)
        after_list.append(after_rms)

        shot_zoom = _compute_safe_zoom(w, h, corr_x, corr_y, corr_a, max_zoom=max_zoom)
        zoom_list.append(shot_zoom)

        for rel_i, fi in enumerate(range(s0, s1 + 1)):
            matrices[fi] = _build_centered_warp_matrix(
                w=w,
                h=h,
                tx=float(corr_x[rel_i]),
                ty=float(corr_y[rel_i]),
                angle_rad=float(corr_a[rel_i]),
                zoom=shot_zoom,
            )

    mean_before = float(np.mean(before_list)) if before_list else 0.0
    mean_after = float(np.mean(after_list)) if after_list else 0.0
    reduction = (
        max(0.0, min(100.0, (1.0 - mean_after / mean_before) * 100.0))
        if mean_before > 1e-4
        else 0.0
    )
    metrics = StabilizationMetrics(
        mode=norm_mode,
        shake_before_px=round(mean_before, 3),
        shake_after_px=round(mean_after, 3),
        shake_reduction_pct=round(reduction, 1),
        auto_zoom_factor=round(float(np.max(zoom_list)) if zoom_list else 1.0, 4),
        tracked_pairs=total_tracked,
    )
    return matrices, metrics


def apply_stabilization_matrices(
    frames: list[np.ndarray],
    matrices: list[np.ndarray],
    cancel_event: threading.Event | None = None,
) -> list[np.ndarray]:
    """Warp a list of RGB uint8 or float32 grayscale frames with Lanczos4 subpixel precision & reflect border guard."""
    if not frames:
        return []
    h, w = frames[0].shape[:2]
    out: list[np.ndarray] = []
    for frame, mat in zip(frames, matrices):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Stabilisierung abgebrochen.")
        warped = cv2.warpAffine(
            frame,
            mat,
            (w, h),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        if frame.dtype == np.float32:
            warped = np.clip(warped, 0.0, 1.0).astype(np.float32)
        out.append(warped)
    return out


def stabilize_video_frames(
    frames_rgb: list[np.ndarray],
    shots: list[ShotSegment],
    fps: float = 24.0,
    mode: str = "medium",
    cancel_event: threading.Event | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], StabilizationMetrics]:
    """Convenience entry point: estimate per-shot stabilization transforms and return stabilized RGB frames + matrices."""
    norm_mode = normalize_stabilization_mode(mode)
    matrices, metrics = estimate_shot_stabilization_matrices(
        frames_rgb=frames_rgb,
        shots=shots,
        fps=fps,
        mode=norm_mode,
        cancel_event=cancel_event,
    )
    if norm_mode == "off":
        return frames_rgb, matrices, metrics
    stabilized = apply_stabilization_matrices(frames_rgb, matrices, cancel_event=cancel_event)
    return stabilized, matrices, metrics
