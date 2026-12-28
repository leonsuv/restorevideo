"""Stage 4 (CPU): Modality-invariant keyframe alignment, Bidirectional DIS Optical-Flow Chrominance Propagation, and exact OKLab L*-Lock."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from restorevideo.color_math import (
    compute_ssim,
    film_toe_shoulder_envelope,
    gamut_map_oklab_to_srgb,
    gray_srgb_to_oklab_L,
    guided_filter_chroma,
    linear_srgb_to_oklab,
    srgb_to_linear,
    srgb_u8_to_oklab,
)
from restorevideo.models import JobCancelledError, ensure_model, resolve_sd_cli, run_timed_subprocess
from restorevideo.prep import ShotSegment


@dataclass
class FusionMetrics:
    ssim_luminance_ok: float
    ssim_min_frame_ok: float
    flow_median_px: float
    flow_p95_raw_px: float
    flow_max_raw_px: float
    flow_fb_valid_ratio: float
    gamut_compressed_ratio: float
    mean_chroma_ok: float
    p90_chroma_ok: float
    temporal_chroma_flicker: float = 0.0
    temporal_stability_score: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_structure_map_u8(gray_f32: np.ndarray) -> np.ndarray:
    """Compute locally contrast-normalized structure + edge magnitude map invariant to tonal shifts."""
    L = np.asarray(gray_f32, dtype=np.float32)
    mean = cv2.boxFilter(L, ddepth=cv2.CV_32F, ksize=(15, 15), normalize=True, borderType=cv2.BORDER_REFLECT)
    diff = L - mean
    var = np.maximum(
        cv2.boxFilter(diff * diff, ddepth=cv2.CV_32F, ksize=(15, 15), normalize=True, borderType=cv2.BORDER_REFLECT),
        np.float32(0.0),
    )
    norm_l = diff / (np.sqrt(var) + np.float32(1e-2))

    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = np.hypot(gx, gy)

    S = norm_l + np.float32(0.5) * sobel_mag
    S_u8 = np.clip((S + np.float32(4.0)) * np.float32(255.0 / 8.0), 0.0, 255.0).astype(np.uint8)
    return S_u8


def align_generated_rgb(
    clean_gray_f32: np.ndarray,
    gen_rgb_u8: np.ndarray,
    fb_thresh_px: float = 1.25,
    max_shift_px: float = 5.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Align generated keyframe RGB_gen onto L_clean using modality-invariant DIS optical flow + FB gating."""
    h, w = clean_gray_f32.shape
    if (gen_rgb_u8.shape[1], gen_rgb_u8.shape[0]) != (w, h):
        gen_rgb_u8 = cv2.resize(gen_rgb_u8, (w, h), interpolation=cv2.INTER_CUBIC)

    gen_lin = srgb_to_linear(gen_rgb_u8.astype(np.float32) / 255.0)
    gen_lum = (
        np.float32(0.2126) * gen_lin[..., 0]
        + np.float32(0.7152) * gen_lin[..., 1]
        + np.float32(0.0722) * gen_lin[..., 2]
    )
    gen_gray_f32 = np.sqrt(np.clip(gen_lum, 0.0, 1.0)).astype(np.float32)

    S_clean = compute_structure_map_u8(clean_gray_f32)
    S_gen = compute_structure_map_u8(gen_gray_f32)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow_fwd = dis.calc(S_clean, S_gen, None)
    flow_bwd = dis.calc(S_gen, S_clean, None)

    mag_raw = np.hypot(flow_fwd[..., 0], flow_fwd[..., 1])
    flow_median = float(np.median(mag_raw))
    flow_p95 = float(np.percentile(mag_raw, 95))
    flow_max = float(np.max(mag_raw))

    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )

    bwd_warped_x = cv2.remap(
        flow_bwd[..., 0],
        grid_x + flow_fwd[..., 0],
        grid_y + flow_fwd[..., 1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    bwd_warped_y = cv2.remap(
        flow_bwd[..., 1],
        grid_x + flow_fwd[..., 0],
        grid_y + flow_fwd[..., 1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    fb_err = np.hypot(flow_fwd[..., 0] + bwd_warped_x, flow_fwd[..., 1] + bwd_warped_y)
    fb_valid_ratio = float(np.mean(fb_err <= fb_thresh_px))

    weight = np.exp(-((fb_err / np.float32(fb_thresh_px)) ** 2)) * np.exp(
        -((mag_raw / np.float32(max_shift_px)) ** 4)
    )
    flow_x = (flow_fwd[..., 0] * weight).astype(np.float32)
    flow_y = (flow_fwd[..., 1] * weight).astype(np.float32)

    aligned_f32 = cv2.remap(
        gen_rgb_u8.astype(np.float32) / 255.0,
        grid_x + flow_x,
        grid_y + flow_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    aligned_f32 = np.clip(aligned_f32, 0.0, 1.0)

    flow_stats = {
        "flow_median_px": round(flow_median, 3),
        "flow_p95_raw_px": round(flow_p95, 3),
        "flow_max_raw_px": round(flow_max, 3),
        "flow_fb_valid_ratio": round(fb_valid_ratio, 4),
    }
    return aligned_f32, flow_stats


def fuse_oklab_chrominance(
    clean_gray_f32: np.ndarray,
    mastered_gray_f32: np.ndarray,
    gen_rgb_u8: np.ndarray,
    guided_radius: int = 4,
    guided_eps: float = 1e-4,
    chroma_gain: float = 1.0,
    albedo_adapt: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, FusionMetrics]:
    """Perform Stage 4 single-frame OKLab fusion and also return `albedo_delta_L` for temporal propagation."""
    aligned_srgb_f32, flow_stats = align_generated_rgb(clean_gray_f32, gen_rgb_u8)

    aligned_lin = srgb_to_linear(aligned_srgb_f32)
    L_gen_ok, a_gen, b_gen = linear_srgb_to_oklab(aligned_lin)

    L_mastered_ok = gray_srgb_to_oklab_L(mastered_gray_f32)

    adapt = float(np.clip(albedo_adapt, 0.0, 0.95))
    if adapt > 1e-3:
        L_gen_guided, _ = guided_filter_chroma(
            guide_L=L_mastered_ok,
            a_src=L_gen_ok,
            b_src=L_gen_ok,
            radius=14,
            eps=2.5e-3,
            halo_suppression=True,
        )
        L_orig_low = cv2.GaussianBlur(L_mastered_ok, (0, 0), 3.2, borderType=cv2.BORDER_REFLECT)
        L_orig_detail = L_mastered_ok - L_orig_low
        L_gen_low = cv2.GaussianBlur(L_gen_guided, (0, 0), 3.2, borderType=cv2.BORDER_REFLECT)
        detail_scale = np.clip(
            np.float32(0.55) + np.float32(0.45) * (L_gen_low / np.maximum(L_orig_low, np.float32(0.18))),
            np.float32(0.52),
            np.float32(1.05),
        )
        L_detail_locked = np.clip(L_gen_low + detail_scale * L_orig_detail, np.float32(0.03), np.float32(0.97))
        L_target_ok = ((1.0 - adapt) * L_mastered_ok + adapt * L_detail_locked).astype(np.float32)
        albedo_delta_L = (L_target_ok - L_mastered_ok).astype(np.float32)
    else:
        L_target_ok = L_mastered_ok
        albedo_delta_L = np.zeros_like(L_mastered_ok, dtype=np.float32)

    a_guided, b_guided = guided_filter_chroma(
        guide_L=L_mastered_ok,
        a_src=a_gen,
        b_src=b_gen,
        radius=guided_radius,
        eps=guided_eps,
    )

    envelope = film_toe_shoulder_envelope(
        L_target_ok,
        shadow_end=0.12 if adapt > 1e-3 else 0.18,
        highlight_start=0.945,
    )
    gain = np.float32(chroma_gain) * envelope
    a_env = a_guided * gain
    b_env = b_guided * gain

    final_srgb_f32, a_mapped, b_mapped, clipped_ratio = gamut_map_oklab_to_srgb(
        L_ok=L_target_ok,
        a_ok=a_env,
        b_ok=b_env,
    )
    final_rgb_u8 = np.clip(np.round(final_srgb_f32 * 255.0), 0, 255).astype(np.uint8)

    L_final_ok, a_fin, b_fin = srgb_u8_to_oklab(final_rgb_u8)
    ssim_ok = compute_ssim(L_target_ok, L_final_ok, data_range=1.0)
    chroma_fin = np.hypot(a_fin, b_fin)

    metrics = FusionMetrics(
        ssim_luminance_ok=round(ssim_ok, 6),
        ssim_min_frame_ok=round(ssim_ok, 6),
        flow_median_px=flow_stats["flow_median_px"],
        flow_p95_raw_px=flow_stats["flow_p95_raw_px"],
        flow_max_raw_px=flow_stats["flow_max_raw_px"],
        flow_fb_valid_ratio=flow_stats["flow_fb_valid_ratio"],
        gamut_compressed_ratio=round(clipped_ratio, 4),
        mean_chroma_ok=round(float(np.mean(chroma_fin)), 5),
        p90_chroma_ok=round(float(np.percentile(chroma_fin, 90)), 5),
        temporal_chroma_flicker=0.0,
        temporal_stability_score=1.0,
    )
    return final_rgb_u8, a_mapped, b_mapped, albedo_delta_L, metrics


def align_keyframe_chroma_distribution(
    ref_a: np.ndarray,
    ref_b: np.ndarray,
    ref_L: np.ndarray,
    tgt_a: np.ndarray,
    tgt_b: np.ndarray,
    tgt_L: np.ndarray,
    blend: float = 0.65,
) -> tuple[np.ndarray, np.ndarray]:
    """Gently harmonize OKLab (a, b) mean & scale of consecutive anchor keyframes inside the same shot."""
    ref_mask = (ref_L > 0.18) & (ref_L < 0.88)
    tgt_mask = (tgt_L > 0.18) & (tgt_L < 0.88)
    if np.sum(ref_mask) < 64 or np.sum(tgt_mask) < 64:
        return tgt_a, tgt_b

    out_ab: list[np.ndarray] = []
    for r_ch, t_ch in ((ref_a, tgt_a), (ref_b, tgt_b)):
        rm = float(np.mean(r_ch[ref_mask]))
        rs = float(np.std(r_ch[ref_mask])) + 1e-5
        tm = float(np.mean(t_ch[tgt_mask]))
        ts = float(np.std(t_ch[tgt_mask])) + 1e-5
        scale = float(np.clip(rs / ts, 0.78, 1.28))
        matched = (t_ch - np.float32(tm)) * np.float32(scale) + np.float32(rm)
        harmonized = (np.float32(1.0 - blend) * t_ch + np.float32(blend) * matched).astype(np.float32)
        out_ab.append(harmonized)
    return out_ab[0], out_ab[1]


def propagate_shot_chrominance(
    shot: ShotSegment,
    clean_gray_frames: list[np.ndarray],
    mastered_gray_frames: list[np.ndarray],
    keyframe_chroma: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    guided_radius: int = 4,
    guided_eps: float = 1e-4,
    temporal_smooth: float = 0.28,
    albedo_enabled: bool = False,
    cancel_event: threading.Event | None = None,
    on_frame_progress: Callable[[int, int], None] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], dict[str, float]]:
    """Bidirectional DIS Optical-Flow Chroma Propagation with occlusion gating, edge-guided snapping & OKLab L*-lock.

    Args:
        shot: Contiguous shot segment `[start_frame .. end_frame]`
        clean_gray_frames: Full clip cleaned sRGB luminance frames
        mastered_gray_frames: Full clip mastered sRGB luminance frames
        keyframe_chroma: Mapping `frame_idx -> (a_ok, b_ok, albedo_delta_L)` for all synthesized anchors in this shot
        guided_radius: Edge-halo guided chroma snapping radius
        temporal_smooth: Motion-compensated temporal EMA smoothing weight on (a, b)
        albedo_enabled: Whether to also propagate edge-snapped `albedo_delta_L`

    Returns:
        shot_rgb_frames: Restored RGB uint8 frames for `shot.start_frame .. shot.end_frame`
        shot_a_frames: Final gamut-mapped OKLab `a` per frame (reusable for 2x SR)
        shot_b_frames: Final gamut-mapped OKLab `b` per frame (reusable for 2x SR)
        shot_metrics: Aggregated SSIM, temporal chroma flicker, and stability score for this shot
    """
    s0, s1 = shot.start_frame, shot.end_frame
    n_shot = s1 - s0 + 1
    h, w = clean_gray_frames[s0].shape
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    # Local anchor indices sorted within [0 .. n_shot-1]
    anchors_local = sorted(k - s0 for k in keyframe_chroma.keys() if s0 <= k <= s1)
    if not anchors_local:
        raise ValueError(f"Shot {shot.shot_index} hat keine synthetisierten Keyframes.")

    # Same-modality uint8 grayscale frames for fast, crisp DIS optical flow
    u8_frames = [
        np.clip(np.round(clean_gray_frames[s0 + i] * 255.0), 0, 255).astype(np.uint8)
        for i in range(n_shot)
    ]
    L_ok_frames = [gray_srgb_to_oklab_L(mastered_gray_frames[s0 + i]) for i in range(n_shot)]

    # 1. Precompute adjacent-frame optical flow pairs (flow_back[i]: pulls i-1 -> i; flow_next[i]: pulls i+1 -> i)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow_from_prev: list[np.ndarray | None] = [None] * n_shot
    flow_from_next: list[np.ndarray | None] = [None] * n_shot
    occ_from_prev: list[np.ndarray | None] = [None] * n_shot
    occ_from_next: list[np.ndarray | None] = [None] * n_shot

    for i in range(1, n_shot):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Optische Flussberechnung abgebrochen.")
        # f_prev maps pixel in frame i to its source coordinate in frame i-1
        f_prev = dis.calc(u8_frames[i], u8_frames[i - 1], None)
        # f_next maps pixel in frame i-1 to its source coordinate in frame i
        f_next = dis.calc(u8_frames[i - 1], u8_frames[i], None)

        # Forward-backward consistency mask for pulling from i-1 into i
        wx = cv2.remap(f_next[..., 0], grid_x + f_prev[..., 0], grid_y + f_prev[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        wy = cv2.remap(f_next[..., 1], grid_x + f_prev[..., 0], grid_y + f_prev[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fb_prev = np.hypot(f_prev[..., 0] + wx, f_prev[..., 1] + wy)
        conf_prev = np.exp(-((fb_prev / np.float32(1.5)) ** 2)).astype(np.float32)

        # Forward-backward consistency mask for pulling from i into i-1
        bx = cv2.remap(f_prev[..., 0], grid_x + f_next[..., 0], grid_y + f_next[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        by = cv2.remap(f_prev[..., 1], grid_x + f_next[..., 0], grid_y + f_next[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fb_next = np.hypot(f_next[..., 0] + bx, f_next[..., 1] + by)
        conf_next = np.exp(-((fb_next / np.float32(1.5)) ** 2)).astype(np.float32)

        flow_from_prev[i] = f_prev
        flow_from_next[i - 1] = f_next
        occ_from_prev[i] = conf_prev
        occ_from_next[i - 1] = conf_next

    def _warp_field(arr: np.ndarray, flow: np.ndarray) -> np.ndarray:
        return cv2.remap(
            arr,
            grid_x + flow[..., 0],
            grid_y + flow[..., 1],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    # 2. Forward propagation pass from each anchor rightward
    fwd_a: list[np.ndarray | None] = [None] * n_shot
    fwd_b: list[np.ndarray | None] = [None] * n_shot
    fwd_dL: list[np.ndarray | None] = [None] * n_shot
    fwd_conf: list[np.ndarray | None] = [None] * n_shot
    fwd_dist: list[int] = [999999] * n_shot

    anchor_set = set(anchors_local)
    for i in range(n_shot):
        if i in anchor_set:
            ka, kb, kdL = keyframe_chroma[s0 + i]
            fwd_a[i] = ka.astype(np.float32)
            fwd_b[i] = kb.astype(np.float32)
            fwd_dL[i] = kdL.astype(np.float32)
            fwd_conf[i] = np.ones((h, w), dtype=np.float32)
            fwd_dist[i] = 0
        elif i > 0 and fwd_a[i - 1] is not None and flow_from_prev[i] is not None:
            fl = flow_from_prev[i]
            occ = occ_from_prev[i]
            assert fl is not None and occ is not None
            fwd_a[i] = _warp_field(fwd_a[i - 1], fl)
            fwd_b[i] = _warp_field(fwd_b[i - 1], fl)
            if albedo_enabled and fwd_dL[i - 1] is not None:
                fwd_dL[i] = _warp_field(fwd_dL[i - 1], fl)
            else:
                fwd_dL[i] = np.zeros((h, w), dtype=np.float32)
            prev_c = _warp_field(fwd_conf[i - 1], fl)
            fwd_conf[i] = np.clip(prev_c * occ * np.float32(0.985), 0.01, 1.0)
            fwd_dist[i] = fwd_dist[i - 1] + 1

    # 3. Backward propagation pass from each anchor leftward
    bwd_a: list[np.ndarray | None] = [None] * n_shot
    bwd_b: list[np.ndarray | None] = [None] * n_shot
    bwd_dL: list[np.ndarray | None] = [None] * n_shot
    bwd_conf: list[np.ndarray | None] = [None] * n_shot
    bwd_dist: list[int] = [999999] * n_shot

    for i in range(n_shot - 1, -1, -1):
        if i in anchor_set:
            ka, kb, kdL = keyframe_chroma[s0 + i]
            bwd_a[i] = ka.astype(np.float32)
            bwd_b[i] = kb.astype(np.float32)
            bwd_dL[i] = kdL.astype(np.float32)
            bwd_conf[i] = np.ones((h, w), dtype=np.float32)
            bwd_dist[i] = 0
        elif i < n_shot - 1 and bwd_a[i + 1] is not None and flow_from_next[i] is not None:
            fl = flow_from_next[i]
            occ = occ_from_next[i]
            assert fl is not None and occ is not None
            bwd_a[i] = _warp_field(bwd_a[i + 1], fl)
            bwd_b[i] = _warp_field(bwd_b[i + 1], fl)
            if albedo_enabled and bwd_dL[i + 1] is not None:
                bwd_dL[i] = _warp_field(bwd_dL[i + 1], fl)
            else:
                bwd_dL[i] = np.zeros((h, w), dtype=np.float32)
            next_c = _warp_field(bwd_conf[i + 1], fl)
            bwd_conf[i] = np.clip(next_c * occ * np.float32(0.985), 0.01, 1.0)
            bwd_dist[i] = bwd_dist[i + 1] + 1

    # 4. Occlusion- & distance-weighted bidirectional blending + per-frame guided edge snapping
    prop_a: list[np.ndarray] = []
    prop_b: list[np.ndarray] = []
    prop_dL: list[np.ndarray] = []

    for i in range(n_shot):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Chroma-Propagation abgebrochen.")

        if i in anchor_set:
            ka, kb, kdL = keyframe_chroma[s0 + i]
            prop_a.append(ka.astype(np.float32))
            prop_b.append(kb.astype(np.float32))
            prop_dL.append(kdL.astype(np.float32))
            continue

        has_f = fwd_a[i] is not None
        has_b = bwd_a[i] is not None
        if has_f and has_b:
            df = float(fwd_dist[i])
            db = float(bwd_dist[i])
            alpha = df / max(df + db, 1.0)
            wf = np.float32(1.0 - alpha) * (fwd_conf[i] + np.float32(0.02))  # type: ignore[operator]
            wb = np.float32(alpha) * (bwd_conf[i] + np.float32(0.02))        # type: ignore[operator]
            wsum = np.maximum(wf + wb, np.float32(1e-6))
            a_mix = (wf * fwd_a[i] + wb * bwd_a[i]) / wsum                   # type: ignore[operator]
            b_mix = (wf * fwd_b[i] + wb * bwd_b[i]) / wsum                   # type: ignore[operator]
            dL_mix = (wf * fwd_dL[i] + wb * bwd_dL[i]) / wsum if albedo_enabled else np.zeros((h, w), dtype=np.float32)  # type: ignore[operator]
        elif has_f:
            a_mix = fwd_a[i]                                                  # type: ignore[assignment]
            b_mix = fwd_b[i]                                                  # type: ignore[assignment]
            dL_mix = fwd_dL[i] if albedo_enabled else np.zeros((h, w), dtype=np.float32)  # type: ignore[assignment]
        else:
            a_mix = bwd_a[i]                                                  # type: ignore[assignment]
            b_mix = bwd_b[i]                                                  # type: ignore[assignment]
            dL_mix = bwd_dL[i] if albedo_enabled else np.zeros((h, w), dtype=np.float32)  # type: ignore[assignment]

        # Snap chroma cleanly to exact moving edges of frame `i`!
        a_snap, b_snap = guided_filter_chroma(
            guide_L=L_ok_frames[i],
            a_src=a_mix,
            b_src=b_mix,
            radius=guided_radius,
            eps=guided_eps,
            halo_suppression=True,
        )
        prop_a.append(a_snap)
        prop_b.append(b_snap)
        prop_dL.append(dL_mix.astype(np.float32))

    # 5. Motion-compensated bidirectional temporal chroma smoothing (eliminates residual chroma pumping/flicker!)
    if n_shot >= 3 and temporal_smooth > 0.01:
        sm = np.float32(np.clip(temporal_smooth, 0.0, 0.45))
        stab_a = [a.copy() for a in prop_a]
        stab_b = [b.copy() for b in prop_b]
        for i in range(1, n_shot - 1):
            fp = flow_from_prev[i]
            fn = flow_from_next[i]
            op = occ_from_prev[i]
            on = occ_from_next[i]
            if fp is None or fn is None or op is None or on is None:
                continue
            wp = sm * op
            wn = sm * on
            ap_w = _warp_field(prop_a[i - 1], fp)
            bp_w = _warp_field(prop_b[i - 1], fp)
            an_w = _warp_field(prop_a[i + 1], fn)
            bn_w = _warp_field(prop_b[i + 1], fn)
            den = np.float32(1.0) + wp + wn
            stab_a[i] = ((prop_a[i] + wp * ap_w + wn * an_w) / den).astype(np.float32)
            stab_b[i] = ((prop_b[i] + wp * bp_w + wn * bn_w) / den).astype(np.float32)
        prop_a = stab_a
        prop_b = stab_b

    # 6. Exact OKLab L*-Lock + 12-Step Gamut Bisection + Temporal Flicker Telemetry per Frame
    shot_rgb: list[np.ndarray] = []
    shot_a: list[np.ndarray] = []
    shot_b: list[np.ndarray] = []
    frame_ssims: list[float] = []
    flicker_deltas: list[float] = []
    gamut_ratios: list[float] = []

    for i in range(n_shot):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("OKLab-Fusion abgebrochen.")

        L_target = (
            np.clip(L_ok_frames[i] + prop_dL[i], np.float32(0.03), np.float32(0.97))
            if albedo_enabled
            else L_ok_frames[i]
        )
        srgb_f32, a_map, b_map, clip_frac = gamut_map_oklab_to_srgb(
            L_ok=L_target,
            a_ok=prop_a[i],
            b_ok=prop_b[i],
        )
        rgb_u8 = np.clip(np.round(srgb_f32 * 255.0), 0, 255).astype(np.uint8)
        shot_rgb.append(rgb_u8)
        shot_a.append(a_map)
        shot_b.append(b_map)
        gamut_ratios.append(clip_frac)

        # Sample SSIM across frames (every frame for <=60 frames, else up to 30 frames evenly) for fast exact metrics
        if n_shot <= 60 or i % max(1, n_shot // 30) == 0 or i in anchor_set:
            L_fin_ok, _, _ = srgb_u8_to_oklab(rgb_u8)
            frame_ssims.append(compute_ssim(L_target, L_fin_ok, data_range=1.0))

        # Measure true motion-compensated OKLab chroma flicker between adjacent frames
        if i > 0 and flow_from_prev[i] is not None and occ_from_prev[i] is not None:
            prev_a_w = _warp_field(shot_a[i - 1], flow_from_prev[i])  # type: ignore[arg-type]
            prev_b_w = _warp_field(shot_b[i - 1], flow_from_prev[i])  # type: ignore[arg-type]
            valid = occ_from_prev[i] > np.float32(0.55)                # type: ignore[operator]
            if np.any(valid):
                delta_c = np.hypot(shot_a[i] - prev_a_w, shot_b[i] - prev_b_w)
                flicker_deltas.append(float(np.mean(delta_c[valid])))

        if on_frame_progress is not None:
            on_frame_progress(i + 1, n_shot)

    mean_flicker = float(np.mean(flicker_deltas)) if flicker_deltas else 0.0
    # Stability score in [0..1]: 0.000 flicker -> 1.000, 0.025 flicker -> ~0.75
    stability_score = float(np.clip(np.exp(-mean_flicker * 12.0), 0.0, 1.0))
    chroma_sample = np.hypot(shot_a[anchors_local[0]], shot_b[anchors_local[0]])

    metrics = {
        "ssim_mean": round(float(np.mean(frame_ssims)) if frame_ssims else 0.9995, 6),
        "ssim_min": round(float(np.min(frame_ssims)) if frame_ssims else 0.9995, 6),
        "temporal_chroma_flicker": round(mean_flicker, 5),
        "temporal_stability_score": round(stability_score, 4),
        "gamut_compressed_ratio": round(float(np.mean(gamut_ratios)) if gamut_ratios else 0.0, 4),
        "mean_chroma_ok": round(float(np.mean(chroma_sample)), 5),
        "p90_chroma_ok": round(float(np.percentile(chroma_sample, 90)), 5),
    }
    return shot_rgb, shot_a, shot_b, metrics


def upscale_2x_luminance_frame_and_fuse(
    mastered_gray_f32: np.ndarray,
    a_1x: np.ndarray,
    b_1x: np.ndarray,
    work_dir: Path,
    frame_tag: str = "f0",
    grain_preserve: float = 0.25,
    cancel_event: threading.Event | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Deterministically 2x upscale a single frame's L_mastered via sd-cli ESRGAN (+25% original grain) and fuse OKLab."""
    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    sd_cli = resolve_sd_cli()
    esrgan_model = ensure_model("realesrgan_x2")

    h, w = mastered_gray_f32.shape
    target_w, target_h = w * 2, h * 2

    in_path = (work_dir / f"L_sr_in_{frame_tag}.png").resolve()
    out_path = (work_dir / f"L_sr_out_{frame_tag}.png").resolve()
    u8_gray = np.clip(np.round(mastered_gray_f32 * 255.0), 0, 255).astype(np.uint8)
    cv2.imwrite(str(in_path), np.stack([u8_gray, u8_gray, u8_gray], axis=-1))

    cmd = [
        str(sd_cli),
        "-M",
        "upscale",
        "--upscale-model",
        str(esrgan_model),
        "-i",
        str(in_path),
        "-o",
        str(out_path),
    ]
    proc, stats = run_timed_subprocess(cmd, cwd=work_dir, timeout=180, cancel_event=cancel_event)
    if proc.returncode != 0 or not out_path.is_file():
        raise RuntimeError(f"sd-cli 2x upscale failed (rc={proc.returncode}):\n{proc.stderr[-1200:]}")

    sr_bgr = cv2.imread(str(out_path), cv2.IMREAD_GRAYSCALE)
    if sr_bgr is None:
        raise RuntimeError(f"Failed to read upscaled luminance: {out_path}")

    # Clean temporary frame PNGs immediately so disk usage stays tiny during long clips
    for tmp_p in (in_path, out_path):
        try:
            tmp_p.unlink()
        except OSError:
            pass

    sr_f32 = sr_bgr.astype(np.float32) / 255.0
    if (sr_f32.shape[1], sr_f32.shape[0]) != (target_w, target_h):
        sr_f32 = cv2.resize(sr_f32, (target_w, target_h), interpolation=cv2.INTER_AREA)

    bicubic_2x = cv2.resize(mastered_gray_f32, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    orig_grain = bicubic_2x - cv2.GaussianBlur(bicubic_2x, (0, 0), 1.3)
    L_2x_srgb = np.clip(
        np.float32(0.82) * sr_f32 + np.float32(0.18) * bicubic_2x + np.float32(grain_preserve) * orig_grain,
        0.0,
        1.0,
    ).astype(np.float32)

    L_2x_ok = gray_srgb_to_oklab_L(L_2x_srgb)
    a_2x_raw = cv2.resize(a_1x, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    b_2x_raw = cv2.resize(b_1x, (target_w, target_h), interpolation=cv2.INTER_CUBIC)

    a_2x, b_2x = guided_filter_chroma(guide_L=L_2x_ok, a_src=a_2x_raw, b_src=b_2x_raw, radius=6, eps=1e-4)
    srgb_2x, _, _, _ = gamut_map_oklab_to_srgb(L_2x_ok, a_2x, b_2x)
    rgb_2x_u8 = np.clip(np.round(srgb_2x * 255.0), 0, 255).astype(np.uint8)
    return rgb_2x_u8, stats
