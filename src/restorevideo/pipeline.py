"""End-to-end Historical Video Restoration, Stabilization, Temporal OKLab L*-Lock, 4K Neural SR & Frame Generation Orchestrator."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from rich.console import Console

from restorevideo.colorize import run_stage3_colorize
from restorevideo.critic import CriticVerdict, audit_candidate, render_diagnostic_sheet
from restorevideo.describe import (
    SceneSpec,
    VariantPalette,
    ZoneColor,
    analyze_scene_vlm,
    compile_edit_instruction,
    has_albedo_shift_keywords,
    upsample_prompt_flux3_pup,
)
from restorevideo.fuse import (
    FusionMetrics,
    align_keyframe_chroma_distribution,
    fuse_oklab_chrominance,
    propagate_shot_chrominance,
)
from restorevideo.interpolate import interpolate_video_frames_by_shot, normalize_target_fps
from restorevideo.models import JobCancelledError
from restorevideo.prep import (
    SpatialRoi,
    VideoPrepResult,
    build_zero_crop_dit_reference,
    reattach_cleaned_border,
    run_stage1_video_prep,
)
from restorevideo.stabilize import normalize_stabilization_mode
from restorevideo.upscale import normalize_upscale_mode, upscale_video_frames_batch
from restorevideo.video_io import encode_rgb_frames_to_mp4

console = Console(safe_box=True, legacy_windows=False)


def _safe_log(message: str) -> None:
    """Print rich status lines without ever crashing under pythonw.exe or Windows cp1252 consoles."""
    try:
        console.print(message)
    except Exception:
        try:
            clean = message.encode("ascii", errors="replace").decode("ascii")
            console.print(clean, markup=False)
        except Exception:
            pass

ProgressCallback = Callable[[str, float, str], None]


@dataclass
class VideoDeliverable:
    variant_index: int
    variant_name: str
    variant_slug: str
    backend: str
    seed_used: int
    attempts_run: int
    output_1x_path: str
    output_2x_path: str | None
    aligned_input_video_path: str
    mastered_gray_video_path: str
    poster_1x_path: str
    diagnostic_path: str
    expanded_prompt: str
    shots_count: int
    keyframes_count: int
    keyframe_indices: list[int]
    shot_boundaries: list[int]
    frame_count: int
    fps: float
    duration_sec: float
    fusion_metrics: dict[str, Any]
    critic_verdict: dict[str, Any]
    stage_timings_and_memory: dict[str, Any]
    width: int = 0
    height: int = 0
    src_fps: float = 24.0
    upscale_mode: str | None = None
    upscale_metrics: dict[str, Any] = field(default_factory=dict)
    stabilization_mode: str = "off"
    stabilization_metrics: dict[str, Any] = field(default_factory=dict)
    target_fps: float | None = None
    interpolation_metrics: dict[str, Any] = field(default_factory=dict)
    is_preview: bool = False
    roi: dict[str, float] | None = None
    roi_pixel_box: list[int] | None = None


@dataclass
class VideoRestorationReport:
    input_path: str
    stem: str
    total_wall_seconds: float
    prep: dict[str, Any]
    scene_spec: dict[str, Any]
    variants: list[VideoDeliverable] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def restore_single_video(
    input_path: Path,
    output_dir: Path,
    upscale: str | None = None,
    keep_border: bool = False,
    preserve_audio: bool = True,
    backend: str = "flux3",
    flux3_quant: str = "q6",
    use_pup: bool = True,
    base_seed: int = 42,
    max_critic_rounds: int = 2,
    chroma_gain_override: float | None = None,
    albedo_adapt: float | None = None,
    keyframe_interval: int = 24,
    scene_detect: bool = True,
    deflicker: bool = True,
    temporal_denoise: bool = True,
    deinterlace: bool = False,
    stabilization: str = "off",
    target_fps: float | int | str | None = None,
    roi: SpatialRoi | dict[str, float] | None = None,
    preview_mode: bool = False,
    trim_start: float = 0.0,
    trim_end: float | None = None,
    run_tag: str = "",
    force_refresh: bool = False,
    cache_root: Path | None = None,
    custom_scene_spec: SceneSpec | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> VideoRestorationReport:
    """Restore, stabilize, OKLab L*-lock colorize, neural-upscale (2x/4x/1440p/4K), and frame-generate a video."""
    t_start = time.perf_counter()
    input_path = input_path.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    upscale_norm = normalize_upscale_mode(upscale)
    stab_norm = normalize_stabilization_mode(stabilization)
    target_fps_norm = normalize_target_fps(target_fps)
    is_roi_preview = roi is not None

    def _emit(stage_code: str, pct: float, msg: str) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Video-Restaurierung wurde abgebrochen.")
        if progress_callback is not None:
            progress_callback(stage_code, round(max(0.0, min(100.0, pct)), 1), msg)

    # Fast hash of file header + size + mtime for content-addressed stage cache
    st_in = input_path.stat()
    h_obj = hashlib.sha256()
    with open(input_path, "rb") as fh:
        h_obj.update(fh.read(2 * 1024 * 1024))
    h_obj.update(f"{st_in.st_size}:{int(st_in.st_mtime)}".encode("utf-8"))
    file_hash = h_obj.hexdigest()[:10]
    stem = input_path.stem
    work_dir = (cache_root or (output_dir / ".stage_cache")) / f"{stem}_{file_hash}"
    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    mode_desc = "Preview Area" if is_roi_preview else ("Preview" if preview_mode else "Full Video")
    _safe_log(
        f"\n[bold cyan]>>> Restoring Video ({mode_desc})[/bold cyan] [white]{input_path.name}[/white] "
        f"[dim](stab={stab_norm}, sr={upscale_norm or '1x'}, fps={target_fps_norm or 'orig'})[/dim]"
    )
    stab_msg = f" + Stabilisierung ({stab_norm.upper()})" if stab_norm != "off" else ""
    _emit("stage1_prep", 3.0, f"Stufe 1/6: Dekodierung, Szenenschnitt{stab_msg}, Deflicker & Mastering …")

    # --- STAGE 1: Decode, Border Crop, Shot Detect, Full-Frame Stabilization, Optional ROI Crop, Deflicker & Mastering ---
    t_s1 = time.perf_counter()
    (
        prep,
        orig_full_frames,
        orig_compare_frames,
        clean_gray_frames,
        mastered_gray_frames,
    ) = run_stage1_video_prep(
        input_path=input_path,
        work_dir=work_dir,
        start_sec=trim_start,
        end_sec=trim_end,
        keyframe_interval=keyframe_interval,
        scene_detect=scene_detect,
        deflicker=deflicker,
        temporal_denoise=temporal_denoise,
        deinterlace=deinterlace,
        stabilization_mode=stab_norm,
        roi=roi,
        cancel_event=cancel_event,
    )
    s1_sec = round(time.perf_counter() - t_s1, 3)
    n_frames = len(clean_gray_frames)
    target_h, target_w = clean_gray_frames[0].shape
    src_fps = prep.metadata.fps
    hero_idx = prep.hero_frame_index

    _safe_log(
        f"  [bold]Stage 1 (Video Prep):[/bold] {n_frames} frames @ {src_fps:.2f}fps ({target_w}x{target_h}), "
        f"shots={len(prep.shots)}, anchors={len(prep.all_keyframe_indices)}, "
        f"stab={stab_norm} (-{prep.stabilization.get('shake_reduction_pct', 0):.0f}%), "
        f"flicker {prep.flicker_before:.4f}->{prep.flicker_after:.4f} ({s1_sec}s)"
    )

    # --- STAGE 2: VLM Scene Inventory (always analyzes FULL frame & caches across previews/full renders!) ---
    _emit("stage2_vlm", 10.0, "Stufe 2/6: Szenen-KI analysiert Epoche, Licht & alle Videozonen …")
    spec_cache = work_dir / "scene_spec.json"
    base_spec_for_diff: SceneSpec | None = None
    if spec_cache.is_file():
        try:
            bd = json.loads(spec_cache.read_text(encoding="utf-8"))
            base_spec_for_diff = SceneSpec(
                era_and_setting=bd["era_and_setting"],
                lighting_and_weather=bd["lighting_and_weather"],
                zones=[ZoneColor(**z) for z in bd["zones"]],
                achromatic_zones=[ZoneColor(**a) for a in bd["achromatic_zones"]],
                variants=[
                    VariantPalette(
                        name=v["name"],
                        slug=v["slug"],
                        hero_overrides=[ZoneColor(**o) for o in v.get("hero_overrides", [])],
                    )
                    for v in bd.get("variants", [])
                ],
                raw_vlm_stats=bd.get("raw_vlm_stats", {}),
            )
        except Exception:
            base_spec_for_diff = None

    modified_zone_indices: set[int] = set()
    auto_albedo_requested = False

    if custom_scene_spec is not None:
        spec = custom_scene_spec
        custom_tag = run_tag or "edit"
        (work_dir / f"scene_spec_custom_{custom_tag}.json").write_text(
            json.dumps(spec.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        for idx, z in enumerate(spec.zones):
            base_z = (
                base_spec_for_diff.zones[idx]
                if (base_spec_for_diff and idx < len(base_spec_for_diff.zones))
                else None
            )
            if base_z is None or z.color_description.strip() != base_z.color_description.strip():
                modified_zone_indices.add(idx)
                if has_albedo_shift_keywords(z.color_description):
                    auto_albedo_requested = True
    elif base_spec_for_diff is not None:
        spec = base_spec_for_diff
        _safe_log(f"  [bold]Stage 2 (VLM):[/bold] loaded cached scene_spec.json ({len(spec.zones)} zones)")
    else:
        vlm_img = prep.vlm_hero_ref_padded_path or prep.hero_ref_padded_path
        spec = analyze_scene_vlm(
            vlm_img,
            work_dir,
            residual_hint=prep.residual_hue_summary,
            cancel_event=cancel_event,
        )
        _safe_log(
            f"  [bold]Stage 2 (VLM):[/bold] {len(spec.zones)} zones + {len(spec.achromatic_zones)} neutral zones "
            f"({spec.raw_vlm_stats.get('wall_seconds', 0):.1f}s)"
        )

    # --- STAGE 2b & STAGE 3a: Hero Keyframe Colorization + Autonomous Critic-Improver Loop ---
    default_cg = 1.10 if backend == "flux3" else 1.0
    chroma_gain = float(chroma_gain_override) if chroma_gain_override is not None else default_cg
    guided_radius = 4
    eff_albedo_adapt = (
        float(albedo_adapt)
        if albedo_adapt is not None
        else (0.85 if auto_albedo_requested else 0.0)
    )
    critic_feedback = ""

    # On tight spatial ROI previews, skip extra VLM critic loop retries so previews stay fast & focused
    eff_critic_rounds = 1 if (is_roi_preview or preview_mode) else max_critic_rounds
    run_vlm_critic = not (is_roi_preview or preview_mode)

    best_hero: tuple[
        float,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        FusionMetrics,
        CriticVerdict,
        str,
        int,
        dict[str, float],
        dict[str, float],
        str,
        str,
    ] | None = None

    total_kfs = len(prep.all_keyframe_indices)
    round_idx = 1

    for round_idx in range(1, eff_critic_rounds + 1):
        seed = base_seed + (round_idx - 1) * 137
        raw_inst, v_name, v_slug = compile_edit_instruction(
            spec,
            variant_index=0,
            backend=backend,
            critic_feedback=critic_feedback,
            modified_zone_indices=modified_zone_indices,
        )

        round_note = f" (Korrektur-Runde {round_idx})" if round_idx > 1 else ""
        pup_stats: dict[str, float] = {}
        if backend == "flux3" and use_pup:
            _emit(
                "stage2b_pup",
                14.0,
                f"Stufe 2b/6: Prompt-Upsampler (9B) detailliert Zonenfarben{round_note} …",
            )
            inst_hash = hashlib.sha256(raw_inst.encode("utf-8")).hexdigest()[:10]
            pup_cache = work_dir / f"pup_r{round_idx}_{inst_hash}.txt"
            if pup_cache.is_file() and not force_refresh:
                final_prompt = pup_cache.read_text(encoding="utf-8").strip()
            else:
                pup_ref = prep.vlm_hero_ref_padded_path or prep.hero_ref_padded_path
                final_prompt, pup_stats = upsample_prompt_flux3_pup(
                    ref_padded_path=pup_ref,
                    edit_instruction=raw_inst,
                    work_dir=work_dir,
                    cancel_event=cancel_event,
                )
                pup_cache.write_text(final_prompt, encoding="utf-8")
        else:
            final_prompt = raw_inst

        _emit(
            "stage3_dit",
            18.0,
            f"Stufe 3/6: Anker 1/{total_kfs} (Hero F{hero_idx}) — {backend.upper()}{round_note} …",
        )

        def _on_hero_step(cur_s: int, tot_s: int, detail: str) -> None:
            frac = cur_s / max(tot_s, 1)
            kf_span = 40.0 / max(total_kfs, 1)
            _emit(
                "stage3_dit",
                18.0 + frac * kf_span,
                f"Stufe 3/6: Anker 1/{total_kfs} (F{hero_idx}) — {detail}{round_note}",
            )

        hero_tag = f"{run_tag}_kf{hero_idx}_r{round_idx}" if run_tag else f"kf{hero_idx}_r{round_idx}"
        hero_gen_rgb, _, hero_dit_stats = run_stage3_colorize(
            ref_padded_path=prep.hero_ref_padded_path,
            pad_info=prep.dit_pad,
            target_w=target_w,
            target_h=target_h,
            prompt=final_prompt,
            work_dir=work_dir,
            backend=backend,
            flux3_quant=flux3_quant,
            seed=seed,
            tag=hero_tag,
            force_refresh=force_refresh,
            cancel_event=cancel_event,
            on_step_progress=_on_hero_step,
        )

        hero_rgb, hero_a, hero_b, hero_dL, hero_metrics = fuse_oklab_chrominance(
            clean_gray_f32=clean_gray_frames[hero_idx],
            mastered_gray_f32=mastered_gray_frames[hero_idx],
            gen_rgb_u8=hero_gen_rgb,
            guided_radius=guided_radius,
            chroma_gain=chroma_gain,
            albedo_adapt=eff_albedo_adapt,
        )

        _emit(
            "stage4_critic",
            18.0 + (40.0 / max(total_kfs, 1)) + 1.5,
            f"Stufe 3/6: 300%-Zoom-Qualitätsprüfung am Hero-Anker F{hero_idx} …",
        )
        round_diag = work_dir / f"diag_hero_r{round_idx}.png"
        verdict = audit_candidate(
            orig_rgb_u8=orig_compare_frames[hero_idx],
            clean_gray_f32=clean_gray_frames[hero_idx],
            final_rgb_u8=hero_rgb,
            fusion_metrics=hero_metrics,
            diagnostic_path=round_diag,
            work_dir=work_dir,
            title=f"{stem} [Hero F{hero_idx}] — Round {round_idx} ({backend})",
            run_vlm_check=run_vlm_critic,
            cancel_event=cancel_event,
        )
        _safe_log(
            f"  [bold]Critic (Hero F{hero_idx} r{round_idx}):[/bold] "
            f"passed={'[green]YES[/green]' if verdict.passed else '[yellow]RETRY[/yellow]'} "
            f"score={verdict.quality_score:.2f} | SSIM={hero_metrics.ssim_luminance_ok:.5f} | "
            f"p95_flow={hero_metrics.flow_p95_raw_px:.2f}px | bg_cov={verdict.bg_colored_ratio:.0%}"
        )

        cand = (
            verdict.quality_score,
            hero_rgb,
            hero_a,
            hero_b,
            hero_dL,
            hero_metrics,
            verdict,
            final_prompt,
            seed,
            pup_stats,
            hero_dit_stats,
            v_name,
            v_slug,
        )
        if best_hero is None or cand[0] > best_hero[0]:
            best_hero = cand

        if verdict.passed:
            break

        critic_feedback = verdict.recommended_feedback
        if chroma_gain_override is None:
            chroma_gain = verdict.recommended_chroma_gain
        guided_radius = verdict.recommended_guided_radius

    assert best_hero is not None
    (
        _,
        win_hero_rgb,
        win_hero_a,
        win_hero_b,
        win_hero_dL,
        win_hero_metrics,
        win_verdict,
        win_prompt,
        win_seed,
        win_pup_stats,
        win_hero_dit_stats,
        win_name,
        win_slug,
    ) = best_hero

    # --- STAGE 3b: Synthesize Remaining Anchor Keyframes across all Shots ---
    keyframe_chroma: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        hero_idx: (win_hero_a, win_hero_b, win_hero_dL)
    }
    dit_wall_samples: list[float] = []
    if not win_hero_dit_stats.get("cached") and win_hero_dit_stats.get("wall_seconds", 0) > 0:
        dit_wall_samples.append(float(win_hero_dit_stats["wall_seconds"]))
    peak_dit_gb = float(win_hero_dit_stats.get("peak_footprint_gb", 0.0))

    remaining_kfs = [k for k in prep.all_keyframe_indices if k != hero_idx]
    for kf_pos, kf_idx in enumerate(remaining_kfs, start=2):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Keyframe-Synthese abgebrochen.")

        kf_padded_rgb, kf_pad = build_zero_crop_dit_reference(mastered_gray_frames[kf_idx])
        kf_sfx = f"_roi_{prep.roi_pixel_box[0]}_{prep.roi_pixel_box[1]}" if prep.roi_pixel_box else ""
        kf_ref_path = work_dir / f"ref_padded_f{kf_idx:05d}{kf_sfx}.png"
        cv2.imwrite(str(kf_ref_path), cv2.cvtColor(kf_padded_rgb, cv2.COLOR_RGB2BGR))

        kf_base_pct = 18.0 + ((kf_pos - 1) / max(total_kfs, 1)) * 40.0
        kf_span = 40.0 / max(total_kfs, 1)
        _emit(
            "stage3_dit",
            kf_base_pct,
            f"Stufe 3/6: Anker {kf_pos}/{total_kfs} (Frame {kf_idx}) — {backend.upper()} …",
        )

        def _on_kf_step(cur_s: int, tot_s: int, detail: str, _base=kf_base_pct, _span=kf_span, _pos=kf_pos, _fi=kf_idx) -> None:
            _emit(
                "stage3_dit",
                _base + (cur_s / max(tot_s, 1)) * _span,
                f"Stufe 3/6: Anker {_pos}/{total_kfs} (F{_fi}) — {detail}",
            )

        kf_tag = f"{run_tag}_kf{kf_idx}" if run_tag else f"kf{kf_idx}"
        kf_gen_rgb, _, kf_dit_stats = run_stage3_colorize(
            ref_padded_path=kf_ref_path,
            pad_info=kf_pad,
            target_w=target_w,
            target_h=target_h,
            prompt=win_prompt,
            work_dir=work_dir,
            backend=backend,
            flux3_quant=flux3_quant,
            seed=win_seed,
            tag=kf_tag,
            force_refresh=force_refresh,
            cancel_event=cancel_event,
            on_step_progress=_on_kf_step,
        )
        if not kf_dit_stats.get("cached") and kf_dit_stats.get("wall_seconds", 0) > 0:
            dit_wall_samples.append(float(kf_dit_stats["wall_seconds"]))
        peak_dit_gb = max(peak_dit_gb, float(kf_dit_stats.get("peak_footprint_gb", 0.0)))

        _, kf_a, kf_b, kf_dL, _ = fuse_oklab_chrominance(
            clean_gray_f32=clean_gray_frames[kf_idx],
            mastered_gray_f32=mastered_gray_frames[kf_idx],
            gen_rgb_u8=kf_gen_rgb,
            guided_radius=guided_radius,
            chroma_gain=chroma_gain,
            albedo_adapt=eff_albedo_adapt,
        )

        # Harmonize anchor keyframe chroma distribution inside same shot to prevent sudden color shifts
        same_shot_ref = None
        for sh in prep.shots:
            if sh.start_frame <= kf_idx <= sh.end_frame:
                prior_in_shot = [p for p in sh.keyframe_indices if p in keyframe_chroma]
                if prior_in_shot:
                    same_shot_ref = min(prior_in_shot, key=lambda p: abs(p - kf_idx))
                break
        if same_shot_ref is not None:
            ra, rb, _ = keyframe_chroma[same_shot_ref]
            kf_a, kf_b = align_keyframe_chroma_distribution(
                ref_a=ra,
                ref_b=rb,
                ref_L=mastered_gray_frames[same_shot_ref],
                tgt_a=kf_a,
                tgt_b=kf_b,
                tgt_L=mastered_gray_frames[kf_idx],
                blend=0.60,
            )

        keyframe_chroma[kf_idx] = (kf_a, kf_b, kf_dL)

    # --- STAGE 4: Bidirectional DIS Optical-Flow Chrominance Propagation & Per-Frame OKLab L*-Lock ---
    _emit("stage4_propagate", 59.0, f"Stufe 4/6: Bidirektionale Optical-Flow-Propagation ({n_frames} Frames) …")
    t_s4 = time.perf_counter()
    restored_1x_frames: list[np.ndarray] = [np.empty((target_h, target_w, 3), dtype=np.uint8)] * n_frames

    shot_ssims_mean: list[float] = []
    shot_ssims_min: list[float] = []
    shot_flickers: list[float] = []
    shot_stabs: list[float] = []
    shot_gamuts: list[float] = []
    frames_done = 0

    for sh in prep.shots:
        def _on_shot_frame(cur_in_shot: int, _tot_in_shot: int, _done_before=frames_done) -> None:
            done_now = _done_before + cur_in_shot
            if done_now % max(1, n_frames // 20) == 0 or done_now == n_frames:
                _emit(
                    "stage4_propagate",
                    59.0 + 13.0 * (done_now / max(n_frames, 1)),
                    f"Stufe 4/6: OKLab-Propagation Frame {done_now}/{n_frames} …",
                )

        sh_rgb, _, _, sh_m = propagate_shot_chrominance(
            shot=sh,
            clean_gray_frames=clean_gray_frames,
            mastered_gray_frames=mastered_gray_frames,
            keyframe_chroma=keyframe_chroma,
            guided_radius=guided_radius,
            temporal_smooth=0.28,
            albedo_enabled=(eff_albedo_adapt > 1e-3),
            cancel_event=cancel_event,
            on_frame_progress=_on_shot_frame,
        )
        for rel_i, f_idx in enumerate(range(sh.start_frame, sh.end_frame + 1)):
            restored_1x_frames[f_idx] = sh_rgb[rel_i]

        frames_done += sh.end_frame - sh.start_frame + 1
        shot_ssims_mean.append(sh_m["ssim_mean"])
        shot_ssims_min.append(sh_m["ssim_min"])
        shot_flickers.append(sh_m["temporal_chroma_flicker"])
        shot_stabs.append(sh_m["temporal_stability_score"])
        shot_gamuts.append(sh_m["gamut_compressed_ratio"])

    s4_prop_sec = round(time.perf_counter() - t_s4, 3)

    final_metrics = FusionMetrics(
        ssim_luminance_ok=round(float(np.mean(shot_ssims_mean)), 6),
        ssim_min_frame_ok=round(float(np.min(shot_ssims_min)), 6),
        flow_median_px=win_hero_metrics.flow_median_px,
        flow_p95_raw_px=win_hero_metrics.flow_p95_raw_px,
        flow_max_raw_px=win_hero_metrics.flow_max_raw_px,
        flow_fb_valid_ratio=win_hero_metrics.flow_fb_valid_ratio,
        gamut_compressed_ratio=round(float(np.mean(shot_gamuts)), 4),
        mean_chroma_ok=win_hero_metrics.mean_chroma_ok,
        p90_chroma_ok=win_hero_metrics.p90_chroma_ok,
        temporal_chroma_flicker=round(float(np.mean(shot_flickers)), 5),
        temporal_stability_score=round(float(np.mean(shot_stabs)), 4),
    )

    _safe_log(
        f"  [bold]Stage 4 (Temporal Fusion):[/bold] SSIM(L*)={final_metrics.ssim_luminance_ok:.5f} "
        f"(min={final_metrics.ssim_min_frame_ok:.5f}), flicker={final_metrics.temporal_chroma_flicker:.4f}, "
        f"stability={final_metrics.temporal_stability_score:.1%} ({s4_prop_sec}s)"
    )

    # Re-attach desaturated border only on full-frame (non-ROI) renders if requested
    eff_keep_border = keep_border and (not is_roi_preview) and prep.border.any_cropped
    working_output_frames = (
        [reattach_cleaned_border(restored_1x_frames[i], orig_full_frames[i], prep.border, scale=1) for i in range(n_frames)]
        if eff_keep_border
        else restored_1x_frames
    )

    # --- STAGE 4b (Optional): True Batch GPU Neural Super-Resolution (2x / 4x / 1440p / 2160p 4K) ---
    upscale_metrics_dict: dict[str, Any] = {}
    s4b_sr_sec = 0.0
    if upscale_norm is not None:
        sr_label = "4K (2160p)" if upscale_norm == "2160p" else upscale_norm.upper()
        _emit("stage4b_upscale", 73.0, f"Stufe 4b/6: RealESRGAN 4× Neural SR ({sr_label}) startet …")

        def _on_sr_frame(done_i: int, tot_i: int) -> None:
            _emit(
                "stage4b_upscale",
                73.0 + 13.0 * (done_i / max(tot_i, 1)),
                f"Stufe 4b/6: {sr_label} Super-Resolution Frame {done_i}/{tot_i} …",
            )

        working_output_frames, up_metrics = upscale_video_frames_batch(
            frames_rgb=working_output_frames,
            mode=upscale_norm,
            work_dir=work_dir,
            roi_full_src_h=prep.full_cropped_h if is_roi_preview else None,
            grain_preserve=0.12,
            cancel_event=cancel_event,
            on_frame_progress=_on_sr_frame,
        )
        s4b_sr_sec = up_metrics.wall_seconds
        upscale_metrics_dict = up_metrics.to_dict()
        _safe_log(
            f"  [bold]Stage 4b (Neural SR {sr_label}):[/bold] {up_metrics.src_width}x{up_metrics.src_height} -> "
            f"{up_metrics.out_width}x{up_metrics.out_height} ({up_metrics.sharpness_gain_vs_bicubic:.1f}x sharper vs bicubic, {s4b_sr_sec:.1f}s)"
        )

    # --- STAGE 4c (Optional): Shot-Aware Frame Generation (24 / 30 / 50 / 60 / 120 fps via RIFE v4.6 GPU / DIS Flow) ---
    interp_metrics_dict: dict[str, Any] = {}
    s4c_interp_sec = 0.0
    out_fps = src_fps
    if target_fps_norm is not None and target_fps_norm > src_fps + 0.25:
        _emit(
            "stage4c_interpolate",
            86.0,
            f"Stufe 4c/6: Frame-Generation ({src_fps:.0f} → {target_fps_norm:.0f} fps) …",
        )

        def _on_interp_frame(done_i: int, tot_i: int) -> None:
            if done_i % max(1, tot_i // 20) == 0 or done_i == tot_i:
                _emit(
                    "stage4c_interpolate",
                    86.0 + 8.0 * (done_i / max(tot_i, 1)),
                    f"Stufe 4c/6: Frame-Generation ({target_fps_norm:.0f} fps) Frame {done_i}/{tot_i} …",
                )

        working_output_frames, out_fps, interp_m = interpolate_video_frames_by_shot(
            frames_rgb=working_output_frames,
            shots=prep.shots,
            src_fps=src_fps,
            target_fps=target_fps_norm,
            work_dir=work_dir,
            prefer_rife=True,
            cancel_event=cancel_event,
            on_frame_progress=_on_interp_frame,
        )
        s4c_interp_sec = interp_m.wall_seconds
        interp_metrics_dict = interp_m.to_dict()
        _safe_log(
            f"  [bold]Stage 4c (Frame Gen {interp_m.backend}):[/bold] "
            f"{interp_m.src_frames}f @ {src_fps:.1f}fps -> {interp_m.out_frames}f @ {out_fps:.1f}fps ({s4c_interp_sec:.1f}s)"
        )

    # --- STAGE 5: Encode Final Delivered MP4, Synchronized Original/Luminance MP4s & 300% Video Audit ---
    _emit("stage5_encode", 94.0, "Stufe 5/6: H.264 MP4-Encoding, Audio-Mux & 300%-Video-Audit …")
    t_s5 = time.perf_counter()

    tag_part = f"_{run_tag}" if run_tag else ""
    res_part = f"_{upscale_norm}" if upscale_norm else "_1x"
    fps_part = f"_{int(round(out_fps))}fps" if (target_fps_norm is not None and target_fps_norm > src_fps + 0.25) else ""
    out_h, out_w = working_output_frames[0].shape[:2]
    out_frame_count = len(working_output_frames)
    out_duration_sec = round(out_frame_count / max(out_fps, 1.0), 3)
    audio_src = input_path if (preserve_audio and prep.metadata.has_audio) else None

    final_out_path = output_dir / f"{stem}{tag_part}_restored{res_part}{fps_part}.mp4"
    encode_rgb_frames_to_mp4(
        frames_rgb=working_output_frames,
        out_path=final_out_path,
        fps=out_fps,
        width=out_w,
        height=out_h,
        audio_source_path=audio_src,
        audio_start_sec=trim_start,
        audio_duration_sec=out_duration_sec,
        crf=16,
        cancel_event=cancel_event,
    )

    # Synchronized Original B&W comparison video (keeps unstabilized native FPS so stabilization, SR & FPS gains are visible!)
    roi_sig = f"_r{prep.roi_pixel_box[0]}_{prep.roi_pixel_box[1]}_{prep.roi_pixel_box[2]}_{prep.roi_pixel_box[3]}" if prep.roi_pixel_box else ""
    sync_sig = f"kb{int(eff_keep_border)}_ts{int(round(trim_start*10))}_te{int(round((trim_end or 0)*10))}_n{n_frames}{roi_sig}"
    aligned_orig_video = work_dir / f"aligned_orig_{sync_sig}.mp4"
    if not aligned_orig_video.is_file():
        src_sync_frames = orig_full_frames if eff_keep_border else orig_compare_frames
        oh_s, ow_s = src_sync_frames[0].shape[:2]
        encode_rgb_frames_to_mp4(
            frames_rgb=src_sync_frames,
            out_path=aligned_orig_video,
            fps=src_fps,
            width=ow_s,
            height=oh_s,
            audio_source_path=audio_src,
            audio_start_sec=trim_start,
            audio_duration_sec=prep.metadata.duration_sec,
            crf=18,
            preset="fast",
            cancel_event=cancel_event,
        )

    mastered_gray_video = work_dir / f"mastered_L_{sync_sig}_st{stab_norm}.mp4"
    if not mastered_gray_video.is_file():
        gray_u8_frames = [
            np.clip(np.round(mastered_gray_frames[i] * 255.0), 0, 255).astype(np.uint8)
            for i in range(n_frames)
        ]
        if eff_keep_border:
            gray_sync_rgb = [
                reattach_cleaned_border(np.stack([g, g, g], axis=-1), orig_full_frames[i], prep.border, scale=1)
                for i, g in enumerate(gray_u8_frames)
            ]
        else:
            gray_sync_rgb = [np.stack([g, g, g], axis=-1) for g in gray_u8_frames]
        gh_s, gw_s = gray_sync_rgb[0].shape[:2]
        encode_rgb_frames_to_mp4(
            frames_rgb=gray_sync_rgb,
            out_path=mastered_gray_video,
            fps=src_fps,
            width=gw_s,
            height=gh_s,
            audio_source_path=audio_src,
            audio_start_sec=trim_start,
            audio_duration_sec=prep.metadata.duration_sec,
            crf=18,
            preset="fast",
            cancel_event=cancel_event,
        )

    # Save crisp poster thumbnail from final output (scaled to <= 960px wide for fast UI filmstrip)
    poster_idx = min(out_frame_count - 1, int(round(hero_idx * (out_frame_count / max(n_frames, 1)))))
    poster_rgb = working_output_frames[poster_idx]
    if poster_rgb.shape[1] > 960:
        ph = max(2, int(round(poster_rgb.shape[0] * (960.0 / poster_rgb.shape[1]))))
        poster_rgb = cv2.resize(poster_rgb, (960, ph), interpolation=cv2.INTER_AREA)
    poster_1x_path = output_dir / f"{stem}{tag_part}_poster.jpg"
    cv2.imwrite(
        str(poster_1x_path),
        cv2.cvtColor(poster_rgb, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 92],
    )

    # Build 6-frame Temporal Continuity Strip for 300% Video Diagnostic Sheet
    strip_indices = sorted(set(np.linspace(0, n_frames - 1, min(n_frames, 6), dtype=int).tolist()))
    kf_set = set(prep.all_keyframe_indices)
    temporal_strip = [(idx, restored_1x_frames[idx], idx in kf_set) for idx in strip_indices]

    final_diag_path = output_dir / f"{stem}{tag_part}_diagnostic_300pct.png"
    peak_gb = max(
        float(spec.raw_vlm_stats.get("peak_footprint_gb", 0.0)),
        float(win_pup_stats.get("peak_footprint_gb", 0.0)),
        peak_dit_gb,
    )
    extra_parts = [f"Anchors={total_kfs}", f"Shots={len(prep.shots)}", f"Out={out_w}x{out_h}@{out_fps:.0f}fps"]
    if stab_norm != "off":
        extra_parts.append(f"Stab={stab_norm}(-{prep.stabilization.get('shake_reduction_pct', 0):.0f}%)")
    if upscale_norm:
        extra_parts.append(f"SR={upscale_norm}({upscale_metrics_dict.get('sharpness_gain_vs_bicubic', 1.0):.1f}x)")
    extra_parts.append(f"Peak={peak_gb:.2f}GB")

    render_diagnostic_sheet(
        orig_rgb_u8=orig_compare_frames[hero_idx],
        clean_gray_f32=clean_gray_frames[hero_idx],
        final_rgb_u8=restored_1x_frames[hero_idx],
        metrics=final_metrics,
        title=f"{stem} — {win_name} ({backend}, seed={win_seed}, {out_frame_count}f @ {out_fps:.1f}fps)",
        out_path=final_diag_path,
        extra_subtitle=" | ".join(extra_parts),
        temporal_strip_frames=temporal_strip,
    )

    s5_enc_sec = round(time.perf_counter() - t_s5, 3)

    avg_dit_sec = round(float(np.mean(dit_wall_samples)), 3) if dit_wall_samples else float(win_hero_dit_stats.get("wall_seconds", 0.0))
    stage_stats = {
        "stage1_prep_seconds": s1_sec,
        "stage2_vlm": spec.raw_vlm_stats,
        "stage2b_pup": win_pup_stats,
        "stage3_dit": win_hero_dit_stats,
        "stage3_dit_avg_keyframe": {"wall_seconds": avg_dit_sec, "cached": 0.0 if dit_wall_samples else 1.0},
        "stage4_propagation_seconds": s4_prop_sec,
        "stage4b_upscale_seconds": s4b_sr_sec,
        "stage4b_upscale_2x_seconds": s4b_sr_sec,
        "stage4c_interpolate_seconds": s4c_interp_sec,
        "stage5_encode_seconds": s5_enc_sec,
        "critic_vlm": win_verdict.vlm_stats,
    }

    # Map keyframe indices & shot boundaries to output frame coordinate space when frame-generated
    fps_scale = out_frame_count / max(float(n_frames), 1.0)
    mapped_kfs = [min(out_frame_count - 1, int(round(k * fps_scale))) for k in prep.all_keyframe_indices]
    mapped_cuts = [min(out_frame_count - 1, int(round(sh.start_frame * fps_scale))) for sh in prep.shots if sh.start_frame > 0]

    deliverable = VideoDeliverable(
        variant_index=1,
        variant_name=win_name,
        variant_slug=win_slug,
        backend=backend,
        seed_used=win_seed,
        attempts_run=round_idx,
        output_1x_path=str(final_out_path),
        output_2x_path=str(final_out_path) if upscale_norm else None,
        aligned_input_video_path=str(aligned_orig_video),
        mastered_gray_video_path=str(mastered_gray_video),
        poster_1x_path=str(poster_1x_path),
        diagnostic_path=str(final_diag_path),
        expanded_prompt=win_prompt,
        shots_count=len(prep.shots),
        keyframes_count=total_kfs,
        keyframe_indices=mapped_kfs,
        shot_boundaries=mapped_cuts,
        frame_count=out_frame_count,
        fps=round(out_fps, 3),
        duration_sec=out_duration_sec,
        fusion_metrics=final_metrics.to_dict(),
        critic_verdict=win_verdict.to_dict(),
        stage_timings_and_memory=stage_stats,
        width=out_w,
        height=out_h,
        src_fps=round(src_fps, 3),
        upscale_mode=upscale_norm,
        upscale_metrics=upscale_metrics_dict,
        stabilization_mode=stab_norm,
        stabilization_metrics=prep.stabilization,
        target_fps=target_fps_norm,
        interpolation_metrics=interp_metrics_dict,
        is_preview=bool(preview_mode or is_roi_preview),
        roi=prep.roi,
        roi_pixel_box=prep.roi_pixel_box,
    )

    total_sec = round(time.perf_counter() - t_start, 2)
    report = VideoRestorationReport(
        input_path=str(input_path),
        stem=stem,
        total_wall_seconds=total_sec,
        prep=prep.to_dict(),
        scene_spec=spec.to_dict(),
        variants=[deliverable],
    )
    report_path = output_dir / f"{stem}{tag_part}_metrics.json"
    report_path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    _emit("completed", 100.0, "Video-Restaurierung abgeschlossen ✓")
    _safe_log(
        f"[bold green][OK] Saved[/bold green] {final_out_path.name} "
        f"({out_w}x{out_h}, {out_frame_count}f @ {out_fps:.1f}fps) in {total_sec:.1f}s"
    )
    return report
