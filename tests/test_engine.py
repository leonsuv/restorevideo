"""Unit tests for OKLab color math, video shot detection, temporal deflicker/denoise, bidirectional optical-flow chroma propagation, and video diagnostics."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from restorevideo.color_math import (
    compute_ssim,
    gamut_map_oklab_to_srgb,
    gray_srgb_to_oklab_L,
    guided_filter_chroma,
    linear_srgb_to_oklab,
    linear_to_srgb,
    oklab_to_linear_srgb,
    srgb_to_linear,
    srgb_u8_to_oklab,
)
from restorevideo.critic import evaluate_spatial_chroma_gates, render_diagnostic_sheet
from restorevideo.describe import SceneSpec, VariantPalette, ZoneColor, compile_edit_instruction, sanitize_achromatic_zones
from restorevideo.fuse import align_generated_rgb, fuse_oklab_chrominance, propagate_shot_chrominance
from restorevideo.prep import (
    ShotSegment,
    build_zero_crop_dit_reference,
    classify_color_state,
    detect_shots_and_keyframes,
    detect_video_border_crop,
    master_luminance_for_gamut,
    measure_temporal_flicker,
    strip_dit_padding_and_resize,
    temporal_deflicker_luminance,
    temporal_denoise_luminance,
)


def test_oklab_srgb_roundtrip_exact() -> None:
    rng = np.random.default_rng(123)
    srgb = rng.uniform(0.0, 1.0, size=(64, 64, 3)).astype(np.float32)
    lin = srgb_to_linear(srgb)
    L, a, b = linear_srgb_to_oklab(lin)
    lin_back = oklab_to_linear_srgb(L, a, b)
    srgb_back = linear_to_srgb(lin_back)
    assert np.max(np.abs(srgb - srgb_back)) < 1e-4

    gray = np.linspace(0.0, 1.0, 50, dtype=np.float32).reshape(5, 10)
    rgb_gray = np.stack([gray, gray, gray], axis=-1)
    Lg, ag, bg = linear_srgb_to_oklab(srgb_to_linear(rgb_gray))
    L_fast = gray_srgb_to_oklab_L(gray)
    assert np.max(np.abs(Lg - L_fast)) < 1e-5
    assert np.max(np.abs(ag)) < 1e-6
    assert np.max(np.abs(bg)) < 1e-6


def test_gamut_mapping_preserves_hue_and_lightness() -> None:
    L = np.full((16, 16), 0.90, dtype=np.float32)
    a = np.full((16, 16), -0.04, dtype=np.float32)
    b = np.full((16, 16), -0.22, dtype=np.float32)
    orig_hue = float(np.arctan2(b[0, 0], a[0, 0]))

    srgb, a_map, b_map, clipped_frac = gamut_map_oklab_to_srgb(L, a, b)
    assert clipped_frac == 1.0
    assert np.all((srgb >= 0.0) & (srgb <= 1.0))

    mapped_hue = float(np.arctan2(b_map[0, 0], a_map[0, 0]))
    assert abs(orig_hue - mapped_hue) < 1e-4

    L_out, _, _ = linear_srgb_to_oklab(srgb_to_linear(srgb))
    assert np.max(np.abs(L_out - L)) < 1e-4


def test_guided_filter_snaps_blurred_color_to_sharp_edge() -> None:
    guide = np.zeros((128, 128), dtype=np.float32)
    guide[:, :64] = 0.25
    guide[:, 64:] = 0.78

    a_bleed = np.zeros((128, 128), dtype=np.float32)
    a_bleed[:, :69] = 0.08
    a_bleed[:, 69:] = -0.06
    b_bleed = np.zeros_like(a_bleed)

    a_ref, _ = guided_filter_chroma(guide, a_bleed, b_bleed, radius=6, eps=1e-5)
    jump_at_true_edge = float(abs(a_ref[64, 63] - a_ref[64, 65]))
    bleed_residual_inside = float(abs(a_ref[64, 66] - a_ref[64, 80]))
    assert jump_at_true_edge > 0.06
    assert bleed_residual_inside < jump_at_true_edge


def test_video_border_crop_trims_pillarbox_without_cropping_sky() -> None:
    frames = []
    for i in range(6):
        img = np.full((240, 320, 3), 70 + i * 2, dtype=np.uint8)
        img[:100, 16:150] = 244  # sky
        img[:100, 150:-16] = 115  # roof
        img[:, :14] = 8           # left black pillarbox
        img[:, -14:] = 8          # right black pillarbox
        frames.append(img)

    crop = detect_video_border_crop(frames)
    assert crop.top == 0
    assert crop.bottom == 0
    assert 12 <= crop.left <= 14
    assert 12 <= crop.right <= 14
    assert crop.cropped_w % 2 == 0
    assert crop.cropped_h % 2 == 0


def test_zero_crop_padding_roundtrip() -> None:
    gray = np.linspace(0.1, 0.9, 540 * 960, dtype=np.float32).reshape(540, 960)
    padded_rgb, info = build_zero_crop_dit_reference(gray)
    assert padded_rgb.shape[0] % 16 == 0
    assert padded_rgb.shape[1] % 16 == 0
    restored = strip_dit_padding_and_resize(padded_rgb, info, target_w=960, target_h=540)
    assert restored.shape == (540, 960, 3)


def test_color_state_triage_distinguishes_gray_sepia_polychrome() -> None:
    base = np.linspace(40, 210, 100 * 100, dtype=np.float32).reshape(100, 100)
    gray_rgb = np.stack([base, base, base], axis=-1).astype(np.uint8)
    assert classify_color_state(gray_rgb)[0] == "grayscale"

    sepia_rgb = np.stack(
        [np.clip(base * 1.12, 0, 255), np.clip(base * 0.98, 0, 255), np.clip(base * 0.76, 0, 255)],
        axis=-1,
    ).astype(np.uint8)
    assert classify_color_state(sepia_rgb)[0] == "monochrome_tinted"

    poly = np.zeros((120, 120, 3), dtype=np.uint8)
    poly[:40, :] = [130, 175, 225]
    poly[40:80, :] = [85, 145, 75]
    poly[80:, :] = [175, 105, 80]
    assert classify_color_state(poly)[0] == "faded_polychrome"


def test_shot_detection_and_keyframe_scheduling() -> None:
    # Shot 1 (frames 0..11): dark bottom, bright top; Shot 2 (frames 12..23): inverted bright bottom, dark top
    yy, xx = np.mgrid[0:120, 0:160].astype(np.float32)
    shot1 = [
        np.clip(np.where(yy < 60, 0.85, 0.20) + 0.04 * np.sin((xx + i * 2) * 0.2), 0.0, 1.0).astype(np.float32)
        for i in range(12)
    ]
    shot2 = [
        np.clip(np.where(yy > 60, 0.88, 0.14) + 0.04 * np.cos((xx - i * 2) * 0.2), 0.0, 1.0).astype(np.float32)
        for i in range(12)
    ]
    shots = detect_shots_and_keyframes(shot1 + shot2, keyframe_interval=12, scene_detect=True)
    assert len(shots) == 2
    assert shots[0].start_frame == 0 and shots[0].end_frame == 11
    assert shots[1].start_frame == 12 and shots[1].end_frame == 23
    assert all(0 <= k <= 11 for k in shots[0].keyframe_indices)
    assert all(12 <= k <= 23 for k in shots[1].keyframe_indices)


def test_temporal_deflicker_reduces_exposure_flicker() -> None:
    yy, xx = np.mgrid[0:96, 0:128].astype(np.float32)
    base = 0.45 + 0.15 * np.sin(xx * 0.1) * np.cos(yy * 0.1)
    # Alternate +0.09 / -0.09 projector flicker
    frames = [
        np.clip(base + (0.09 if i % 2 == 0 else -0.09), 0.05, 0.95).astype(np.float32)
        for i in range(16)
    ]
    shots = [ShotSegment(0, 0, 15, [0, 15], 7)]
    before = measure_temporal_flicker(frames, shots)
    deflickered = temporal_deflicker_luminance(frames, shots)
    after = measure_temporal_flicker(deflickered, shots)
    assert before > 0.12
    assert after < before * 0.35


def test_temporal_denoise_removes_single_frame_dust_speckle() -> None:
    yy, xx = np.mgrid[0:96, 0:96].astype(np.float32)
    base = (0.42 + 0.08 * np.sin(xx * 0.15)).astype(np.float32)
    frames = [base.copy() for _ in range(5)]
    # Inject white film dust speck on frame 2 only
    frames[2][44:48, 44:48] = 0.96
    shots = [ShotSegment(0, 0, 4, [0, 4], 2)]
    cleaned = temporal_denoise_luminance(frames, shots, strength=0.30)
    assert float(np.mean(cleaned[2][44:48, 44:48])) < 0.55


def test_bidirectional_optical_flow_chroma_propagation_and_lstar_lock(tmp_path: Path) -> None:
    # Synthesize 10-frame clip with a moving circle across textured background
    h, w = 128, 160
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg_tex = 0.68 + 0.08 * np.sin(xx * 0.18) * np.cos(yy * 0.18)

    clean_frames: list[np.ndarray] = []
    mastered_frames: list[np.ndarray] = []
    colored_gt: list[np.ndarray] = []

    for t in range(10):
        cx = 50.0 + t * 5.0
        cy = 64.0
        mask = ((xx - cx) ** 2 + (yy - cy) ** 2) < 22.0 ** 2
        g = np.where(mask, bg_tex * 0.52, bg_tex).astype(np.float32)
        m, _, _ = master_luminance_for_gamut(g)
        clean_frames.append(g)
        mastered_frames.append(m)

        # Ground-truth red circle on cool sky-blue background
        u8 = np.clip(m * 255.0, 0, 255).astype(np.uint8)
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[..., 0] = np.where(mask, np.clip(u8 * 1.35, 0, 255), np.clip(u8 * 0.80, 0, 255)).astype(np.uint8)
        rgb[..., 1] = np.where(mask, np.clip(u8 * 0.72, 0, 255), np.clip(u8 * 0.94, 0, 255)).astype(np.uint8)
        rgb[..., 2] = np.where(mask, np.clip(u8 * 0.68, 0, 255), np.clip(u8 * 1.18, 0, 255)).astype(np.uint8)
        colored_gt.append(rgb)

    # Fuse anchor keyframes 0 and 9 only
    _, a0, b0, dL0, m0 = fuse_oklab_chrominance(clean_frames[0], mastered_frames[0], colored_gt[0])
    _, a9, b9, dL9, _ = fuse_oklab_chrominance(clean_frames[9], mastered_frames[9], colored_gt[9])

    shot = ShotSegment(0, 0, 9, [0, 9], 0)
    rgb_seq, _, _, prop_metrics = propagate_shot_chrominance(
        shot=shot,
        clean_gray_frames=clean_frames,
        mastered_gray_frames=mastered_frames,
        keyframe_chroma={0: (a0, b0, dL0), 9: (a9, b9, dL9)},
    )
    assert len(rgb_seq) == 10
    assert prop_metrics["ssim_mean"] >= 0.995
    assert prop_metrics["ssim_min"] >= 0.995
    assert prop_metrics["temporal_stability_score"] >= 0.85

    # Verify middle frame t=5 tracked the red moving circle cleanly (R > B inside moved circle!)
    cx5 = int(50 + 5 * 5)
    mid_patch = rgb_seq[5][58:70, cx5 - 6 : cx5 + 6]
    assert float(np.mean(mid_patch[..., 0])) > float(np.mean(mid_patch[..., 2])) + 20.0

    # Verify video diagnostic sheet with temporal filmstrip renders cleanly
    diag_out = tmp_path / "video_diag_300pct.png"
    render_diagnostic_sheet(
        orig_rgb_u8=colored_gt[0],
        clean_gray_f32=clean_frames[0],
        final_rgb_u8=rgb_seq[0],
        metrics=m0,
        title="Test Video Diagnostic",
        out_path=diag_out,
        temporal_strip_frames=[(0, rgb_seq[0], True), (5, rgb_seq[5], False), (9, rgb_seq[9], True)],
    )
    assert diag_out.is_file() and diag_out.stat().st_size > 10_000


def test_spatial_anti_sepia_and_achromatic_sanitizer() -> None:
    yy, xx = np.mgrid[0:120, 0:180].astype(np.float32)
    lum = (90 + 60 * np.sin(xx * 0.05) * np.cos(yy * 0.05)).astype(np.float32)
    sepia = np.stack([np.clip(lum * 1.18, 0, 255), np.clip(lum * 0.98, 0, 255), np.clip(lum * 0.68, 0, 255)], axis=-1).astype(np.uint8)
    anti_sepia_ok, _, ortho, wedge_ratio, _, _ = evaluate_spatial_chroma_gates(sepia)
    assert not anti_sepia_ok
    assert wedge_ratio > 0.90
    assert ortho < 0.007

    zones = [
        ZoneColor("steam locomotive", "center", "painted steel", "dark green paint on smokestack and boiler"),
        ZoneColor("woman's face and hands", "center", "fair skin", "afro american woman, rich dark ebony brown skin"),
    ]
    achromatic = [
        ZoneColor("locomotive boiler", "center", "steel", "dark grey"),
        ZoneColor("locomotive cab windows", "upper", "glass", "clear transparent glass"),
        ZoneColor("woman's mouth", "center", "skin", "neutral white"),
    ]
    cleaned = sanitize_achromatic_zones(zones, achromatic)
    assert [a.zone for a in cleaned] == ["locomotive cab windows"]

    spec = SceneSpec("1930s film", "overcast daylight", zones=zones, achromatic_zones=achromatic)
    inst, _, _ = compile_edit_instruction(spec, backend="fibo2", modified_zone_indices={1})
    assert "fair skin" not in inst
    assert "afro american woman" in inst

    from restorevideo.describe import _extract_json_object

    repaired = _extract_json_object('```json\n{"era_and_setting": "1940s", "zones": [{"zone": "sky",},],}\n```')
    assert repaired["era_and_setting"] == "1940s"
    assert repaired["zones"][0]["zone"] == "sky"

