"""End-to-end 5-Stage Historical Video Restoration & Temporal OKLab L*-Locked Orchestrator."""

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

from restorevideo.color_math import linear_to_srgb, srgb_u8_to_oklab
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
    upscale_2x_luminance_frame_and_fuse,
)
from restorevideo.models import JobCancelledError
from restorevideo.prep import (
    VideoPrepResult,
    build_zero_crop_dit_reference,
    reattach_cleaned_border,
    run_stage1_video_prep,
)
from restorevideo.video_io import encode_rgb_frames_to_mp4

console = Console()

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
    trim_start: float = 0.0,
    trim_end: float | None = None,
    run_tag: str = "",
    force_refresh: bool = False,
    cache_root: Path | None = None,
    custom_scene_spec: SceneSpec | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> VideoRestorationReport:
    """Restore & colorize a historical monochrome/faded video with temporal OKLab L*-locking & audio preservation."""
    t_start = time.perf_counter()
    input_path = input_path.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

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

    console.print(f"\n[bold cyan]>>> Restoring Video[/bold cyan] [white]{input_path.name}[/white] -> [green]{output_dir}[/green]")
    _emit("stage1_prep", 3.0, "Stufe 1/5: Video-Dekodierung, Szenenschnitt, Deflicker & Tonwert-Mastering …")

    # --- STAGE 1: Video Decode, Shot Detection, Deflicker, Temporal Denoise & Tonal Mastering ---
    t_s1 = time.perf_counter()
    (
        prep,
        orig_full_frames,
        orig_cropped_frames,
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
        cancel_event=cancel_event,
    )
    s1_sec = round(time.perf_counter() - t_s1, 3)
    n_frames = len(clean_gray_frames)
    target_h, target_w = clean_gray_frames[0].shape
    fps = prep.metadata.fps
    hero_idx = prep.hero_frame_index

    console.print(
        f"  [bold]Stage 1 (Video Prep):[/bold] {n_frames} frames @ {fps:.2f}fps ({target_w}x{target_h}), "
        f"shots={len(prep.shots)}, anchors={len(prep.all_keyframe_indices)}, "
        f"flicker {prep.flicker_before:.4f}->{prep.flicker_after:.4f} ({s1_sec}s)"
    )

    # --- STAGE 2: VLM Scene Inventory (cached per video; custom Zone Edits never overwrite base spec!) ---
    _emit("stage2_vlm", 10.0, "Stufe 2/5: Szenen-KI analysiert Epoche, Licht & alle Videozonen …")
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
        console.print(f"  [bold]Stage 2 (VLM):[/bold] loaded cached scene_spec.json ({len(spec.zones)} zones)")
    else:
        spec = analyze_scene_vlm(
            prep.hero_ref_padded_path,
            work_dir,
            residual_hint=prep.residual_hue_summary,
            cancel_event=cancel_event,
        )
        console.print(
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

    for round_idx in range(1, max_critic_rounds + 1):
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
                f"Stufe 2b/5: Prompt-Upsampler (9B) detailliert Zonenfarben{round_note} …",
            )
            inst_hash = hashlib.sha256(raw_inst.encode("utf-8")).hexdigest()[:10]
            pup_cache = work_dir / f"pup_r{round_idx}_{inst_hash}.txt"
            if pup_cache.is_file() and not force_refresh:
                final_prompt = pup_cache.read_text(encoding="utf-8").strip()
            else:
                final_prompt, pup_stats = upsample_prompt_flux3_pup(
                    ref_padded_path=prep.hero_ref_padded_path,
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
            f"Stufe 3/5: Anker 1/{total_kfs} (Hero F{hero_idx}) — {backend.upper()}{round_note} …",
        )

        def _on_hero_step(cur_s: int, tot_s: int, detail: str) -> None:
            frac = cur_s / max(tot_s, 1)
            kf_span = 46.0 / max(total_kfs, 1)
            _emit(
                "stage3_dit",
                18.0 + frac * kf_span,
                f"Stufe 3/5: Anker 1/{total_kfs} (F{hero_idx}) — {detail}{round_note}",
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
            18.0 + (46.0 / max(total_kfs, 1)) + 2.0,
            f"Stufe 3/5: 300%-Zoom-Qualitätsprüfung am Hero-Anker F{hero_idx} …",
        )
        round_diag = work_dir / f"diag_hero_r{round_idx}.png"
        verdict = audit_candidate(
            orig_rgb_u8=orig_cropped_frames[hero_idx],
            clean_gray_f32=clean_gray_frames[hero_idx],
            final_rgb_u8=hero_rgb,
            fusion_metrics=hero_metrics,
            diagnostic_path=round_diag,
            work_dir=work_dir,
            title=f"{stem} [Hero F{hero_idx}] — Round {round_idx} ({backend})",
            run_vlm_check=True,
            cancel_event=cancel_event,
        )
        console.print(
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
        kf_ref_path = work_dir / f"ref_padded_f{kf_idx:05d}.png"
        cv2.imwrite(str(kf_ref_path), cv2.cvtColor(kf_padded_rgb, cv2.COLOR_RGB2BGR))

        kf_base_pct = 18.0 + ((kf_pos - 1) / max(total_kfs, 1)) * 46.0
        kf_span = 46.0 / max(total_kfs, 1)
        _emit(
            "stage3_dit",
            kf_base_pct,
            f"Stufe 3/5: Anker {kf_pos}/{total_kfs} (Frame {kf_idx}) — {backend.upper()} …",
        )

        def _on_kf_step(cur_s: int, tot_s: int, detail: str, _base=kf_base_pct, _span=kf_span, _pos=kf_pos, _fi=kf_idx) -> None:
            _emit(
                "stage3_dit",
                _base + (cur_s / max(tot_s, 1)) * _span,
                f"Stufe 3/5: Anker {_pos}/{total_kfs} (F{_fi}) — {detail}",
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
    _emit("stage4_propagate", 66.0, f"Stufe 4/5: Bidirektionale Optical-Flow-Propagation ({n_frames} Frames) …")
    t_s4 = time.perf_counter()
    restored_1x_frames: list[np.ndarray] = [np.empty((target_h, target_w, 3), dtype=np.uint8)] * n_frames
    all_a_frames: list[np.ndarray] = [np.empty((target_h, target_w), dtype=np.float32)] * n_frames
    all_b_frames: list[np.ndarray] = [np.empty((target_h, target_w), dtype=np.float32)] * n_frames

    shot_ssims_mean: list[float] = []
    shot_ssims_min: list[float] = []
    shot_flickers: list[float] = []
    shot_stabs: list[float] = []
    shot_gamuts: list[float] = []
    frames_done = 0

    for sh in prep.shots:
        def _on_shot_frame(cur_in_shot: int, _tot_in_shot: int, _done_before=frames_done) -> None:
            done_now = _done_before + cur_in_shot
            if done_now % max(1, n_frames // 25) == 0 or done_now == n_frames:
                _emit(
                    "stage4_propagate",
                    66.0 + 20.0 * (done_now / max(n_frames, 1)),
                    f"Stufe 4/5: OKLab-Propagation Frame {done_now}/{n_frames} …",
                )

        sh_rgb, sh_a, sh_b, sh_m = propagate_shot_chrominance(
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
            all_a_frames[f_idx] = sh_a[rel_i]
            all_b_frames[f_idx] = sh_b[rel_i]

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

    console.print(
        f"  [bold]Stage 4 (Temporal Fusion):[/bold] SSIM(L*)={final_metrics.ssim_luminance_ok:.5f} "
        f"(min={final_metrics.ssim_min_frame_ok:.5f}), flicker={final_metrics.temporal_chroma_flicker:.4f}, "
        f"stability={final_metrics.temporal_stability_score:.1%} ({s4_prop_sec}s)"
    )

    # --- STAGE 4b (Optional): Deterministic 2x Super-Resolution ---
    tag_part = f"_{run_tag}" if run_tag else ""
    out_2x_str: str | None = None
    s4b_sr_sec = 0.0
    audio_src = input_path if (preserve_audio and prep.metadata.has_audio) else None

    if upscale and upscale.lower() == "2x":
        t_sr = time.perf_counter()
        sr_frames_2x: list[np.ndarray] = []
        for fi in range(n_frames):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("2x Upscaling abgebrochen.")
            _emit(
                "stage4b_upscale",
                86.0 + 8.0 * ((fi + 1) / max(n_frames, 1)),
                f"Stufe 4b/5: 2× Super-Resolution Frame {fi + 1}/{n_frames} …",
            )
            eff_g = (
                linear_to_srgb(np.clip(srgb_u8_to_oklab(restored_1x_frames[fi])[0], 0.0, 1.0) ** np.float32(3.0))
                if eff_albedo_adapt > 1e-3
                else mastered_gray_frames[fi]
            )
            f2x, _ = upscale_2x_luminance_frame_and_fuse(
                mastered_gray_f32=eff_g,
                a_1x=all_a_frames[fi],
                b_1x=all_b_frames[fi],
                work_dir=work_dir / "_sr_tmp",
                frame_tag=f"f{fi:05d}",
                cancel_event=cancel_event,
            )
            if keep_border:
                f2x = reattach_cleaned_border(f2x, orig_full_frames[fi], prep.border, scale=2)
            sr_frames_2x.append(f2x)
        s4b_sr_sec = round(time.perf_counter() - t_sr, 3)

        out_2x_path = output_dir / f"{stem}{tag_part}_restored_2x.mp4"
        h2, w2 = sr_frames_2x[0].shape[:2]
        encode_rgb_frames_to_mp4(
            frames_rgb=sr_frames_2x,
            out_path=out_2x_path,
            fps=fps,
            width=w2,
            height=h2,
            audio_source_path=audio_src,
            audio_start_sec=trim_start,
            audio_duration_sec=prep.metadata.duration_sec,
            crf=16,
            cancel_event=cancel_event,
        )
        out_2x_str = str(out_2x_path)

    # --- STAGE 5: Encode Synchronized Restored 1x MP4, Original Aligned MP4, Mastered L* MP4 & 300% Video Diagnostic ---
    _emit("stage5_encode", 94.0, "Stufe 5/5: H.264 MP4-Encoding, Audio-Mux & 300%-Video-Audit …")
    t_s5 = time.perf_counter()

    out_1x_frames_final = (
        [reattach_cleaned_border(restored_1x_frames[i], orig_full_frames[i], prep.border, scale=1) for i in range(n_frames)]
        if keep_border
        else restored_1x_frames
    )
    out_h, out_w = out_1x_frames_final[0].shape[:2]

    out_1x_path = output_dir / f"{stem}{tag_part}_restored_1x.mp4"
    encode_rgb_frames_to_mp4(
        frames_rgb=out_1x_frames_final,
        out_path=out_1x_path,
        fps=fps,
        width=out_w,
        height=out_h,
        audio_source_path=audio_src,
        audio_start_sec=trim_start,
        audio_duration_sec=prep.metadata.duration_sec,
        crf=16,
        cancel_event=cancel_event,
    )

    # Frame-exact synchronized comparison videos (cached inside work_dir per crop/trim signature)
    sync_sig = f"kb{int(keep_border)}_ts{int(round(trim_start*10))}_te{int(round((trim_end or 0)*10))}_n{n_frames}"
    aligned_orig_video = work_dir / f"aligned_orig_{sync_sig}.mp4"
    if not aligned_orig_video.is_file():
        src_sync_frames = orig_full_frames if keep_border else orig_cropped_frames
        encode_rgb_frames_to_mp4(
            frames_rgb=src_sync_frames,
            out_path=aligned_orig_video,
            fps=fps,
            width=out_w,
            height=out_h,
            audio_source_path=audio_src,
            audio_start_sec=trim_start,
            audio_duration_sec=prep.metadata.duration_sec,
            crf=18,
            preset="fast",
            cancel_event=cancel_event,
        )

    mastered_gray_video = work_dir / f"mastered_L_{sync_sig}.mp4"
    if not mastered_gray_video.is_file():
        gray_u8_frames = [
            np.clip(np.round(mastered_gray_frames[i] * 255.0), 0, 255).astype(np.uint8)
            for i in range(n_frames)
        ]
        if keep_border:
            gray_sync_rgb = [
                reattach_cleaned_border(np.stack([g, g, g], axis=-1), orig_full_frames[i], prep.border, scale=1)
                for i, g in enumerate(gray_u8_frames)
            ]
        else:
            gray_sync_rgb = [np.stack([g, g, g], axis=-1) for g in gray_u8_frames]
        encode_rgb_frames_to_mp4(
            frames_rgb=gray_sync_rgb,
            out_path=mastered_gray_video,
            fps=fps,
            width=out_w,
            height=out_h,
            audio_source_path=audio_src,
            audio_start_sec=trim_start,
            audio_duration_sec=prep.metadata.duration_sec,
            crf=18,
            preset="fast",
            cancel_event=cancel_event,
        )

    poster_1x_path = output_dir / f"{stem}{tag_part}_poster.jpg"
    cv2.imwrite(
        str(poster_1x_path),
        cv2.cvtColor(out_1x_frames_final[hero_idx], cv2.COLOR_RGB2BGR),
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
    render_diagnostic_sheet(
        orig_rgb_u8=orig_cropped_frames[hero_idx],
        clean_gray_f32=clean_gray_frames[hero_idx],
        final_rgb_u8=restored_1x_frames[hero_idx],
        metrics=final_metrics,
        title=f"{stem} — {win_name} ({backend}, seed={win_seed}, {n_frames}f @ {fps:.1f}fps)",
        out_path=final_diag_path,
        extra_subtitle=f"Anchors={total_kfs} | Shots={len(prep.shots)} | Peak RAM={peak_gb:.2f}GB",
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
        "stage4b_upscale_2x_seconds": s4b_sr_sec,
        "stage5_encode_seconds": s5_enc_sec,
        "critic_vlm": win_verdict.vlm_stats,
    }

    deliverable = VideoDeliverable(
        variant_index=1,
        variant_name=win_name,
        variant_slug=win_slug,
        backend=backend,
        seed_used=win_seed,
        attempts_run=round_idx,
        output_1x_path=str(out_1x_path),
        output_2x_path=out_2x_str,
        aligned_input_video_path=str(aligned_orig_video),
        mastered_gray_video_path=str(mastered_gray_video),
        poster_1x_path=str(poster_1x_path),
        diagnostic_path=str(final_diag_path),
        expanded_prompt=win_prompt,
        shots_count=len(prep.shots),
        keyframes_count=total_kfs,
        keyframe_indices=list(prep.all_keyframe_indices),
        shot_boundaries=[sh.start_frame for sh in prep.shots if sh.start_frame > 0],
        frame_count=n_frames,
        fps=fps,
        duration_sec=prep.metadata.duration_sec,
        fusion_metrics=final_metrics.to_dict(),
        critic_verdict=win_verdict.to_dict(),
        stage_timings_and_memory=stage_stats,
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
    console.print(f"[bold green]✓ Saved[/bold green] {out_1x_path.name} ({n_frames}f @ {fps:.1f}fps) in {total_sec:.1f}s")
    return report
