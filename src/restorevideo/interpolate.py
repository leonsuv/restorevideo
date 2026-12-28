"""Shot-aware arbitrary-FPS Frame Generation (RIFE v4.6 GPU neural engine + Occlusion-Gated Optical-Flow fallback)."""

from __future__ import annotations

import math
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
    find_rife_cli,
    run_timed_subprocess,
)
from restorevideo.prep import ShotSegment

SUPPORTED_TARGET_FPS = (24, 30, 50, 60, 120)


@dataclass
class InterpolationMetrics:
    enabled: bool = False
    backend: str = "none"  # "rife-v4.6-vulkan" | "dis-optical-flow-cpu" | "none"
    src_fps: float = 24.0
    out_fps: float = 24.0
    src_frames: int = 0
    out_frames: int = 0
    shots_processed: int = 0
    wall_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_target_fps(target_fps: float | int | str | None) -> float | None:
    if target_fps is None:
        return None
    if isinstance(target_fps, str):
        s = target_fps.strip().lower().replace("fps", "").strip()
        if s in ("", "none", "orig", "native", "off", "0"):
            return None
        val = float(s)
    else:
        val = float(target_fps)
    if val <= 0.0:
        return None
    if val < 12.0 or val > 240.0:
        raise ValueError(f"Unsupported target FPS '{target_fps}'. Choose between 12 and 240 fps.")
    return round(val, 3)


def is_rife_ready() -> bool:
    found = find_rife_cli()
    if found is None:
        return False
    exe_p, model_d = found
    return (
        exe_p.is_file()
        and (model_d / "flownet.bin").is_file()
        and (model_d / "flownet.param").is_file()
    )


def _interpolate_shot_dis_flow_cpu(
    shot_frames: list[np.ndarray],
    target_count: int,
    cancel_event: threading.Event | None = None,
    on_frame_done: Callable[[int], None] | None = None,
) -> list[np.ndarray]:
    """Deterministic Bidirectional Occlusion-Gated DIS Optical-Flow Frame Synthesizer (arbitrary timestamps t in [0..1])."""
    n_src = len(shot_frames)
    if n_src <= 1 or target_count <= 1:
        return [shot_frames[0].copy() for _ in range(max(1, target_count))]

    h, w = shot_frames[0].shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in shot_frames]

    # Cache adjacent optical flows lazily per pair (i, i+1)
    pair_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def _get_pair_flow(idx_a: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if idx_a in pair_cache:
            return pair_cache[idx_a]
        # f_ab: motion from frame A to B; f_ba: motion from frame B to A
        f_ab = dis.calc(grays[idx_a], grays[idx_a + 1], None)
        f_ba = dis.calc(grays[idx_a + 1], grays[idx_a], None)

        # Forward-backward occlusion consistency masks
        bx = cv2.remap(f_ba[..., 0], grid_x + f_ab[..., 0], grid_y + f_ab[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        by = cv2.remap(f_ba[..., 1], grid_x + f_ab[..., 0], grid_y + f_ab[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        occ_ab = np.exp(-((np.hypot(f_ab[..., 0] + bx, f_ab[..., 1] + by) / np.float32(2.0)) ** 2)).astype(np.float32)

        fx = cv2.remap(f_ab[..., 0], grid_x + f_ba[..., 0], grid_y + f_ba[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fy = cv2.remap(f_ab[..., 1], grid_x + f_ba[..., 0], grid_y + f_ba[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        occ_ba = np.exp(-((np.hypot(f_ba[..., 0] + fx, f_ba[..., 1] + fy) / np.float32(2.0)) ** 2)).astype(np.float32)

        pair_cache[idx_a] = (f_ab, f_ba, occ_ab, occ_ba)
        return pair_cache[idx_a]

    out_frames: list[np.ndarray] = []
    # Map target indices [0 .. target_count-1] cleanly over source span [0 .. n_src-1]
    positions = np.linspace(0.0, float(n_src - 1), target_count, dtype=np.float64)

    for out_i, pos in enumerate(positions):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Frame-Generation abgebrochen.")

        idx_a = int(math.floor(pos))
        t = float(pos - idx_a)
        if idx_a >= n_src - 1 or t <= 1e-3:
            out_frames.append(shot_frames[min(idx_a, n_src - 1)].copy())
        elif t >= 1.0 - 1e-3:
            out_frames.append(shot_frames[min(idx_a + 1, n_src - 1)].copy())
        else:
            f_ab, f_ba, occ_ab, occ_ba = _get_pair_flow(idx_a)
            # Pull pixels from A using -t * f_ab (or approximate backward warp from intermediate frame t -> A & t -> B)
            # Using symmetric bidirectional approximation:
            # p_in_A ≈ x + t * f_ba(x)  and  p_in_B ≈ x + (1 - t) * f_ab(x)
            # Wait: f_ab(x) points from A->B, so pixel moving by v has p_t = p_A + t*v => p_A = p_t - t*v, p_B = p_t + (1-t)*v.
            # Approximating v at p_t via blended flow `v_ab = f_ab`, `v_ba = -f_ba`:
            fa = shot_frames[idx_a].astype(np.float32)
            fb = shot_frames[idx_a + 1].astype(np.float32)

            map_ax = (grid_x - np.float32(t) * f_ab[..., 0]).astype(np.float32)
            map_ay = (grid_y - np.float32(t) * f_ab[..., 1]).astype(np.float32)
            map_bx = (grid_x - np.float32(1.0 - t) * f_ba[..., 0]).astype(np.float32)
            map_by = (grid_y - np.float32(1.0 - t) * f_ba[..., 1]).astype(np.float32)

            warp_a = cv2.remap(fa, map_ax, map_ay, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            warp_b = cv2.remap(fb, map_bx, map_by, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

            ca = cv2.remap(occ_ab, map_ax, map_ay, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            cb = cv2.remap(occ_ba, map_bx, map_by, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

            wa = (np.float32(1.0 - t) * (ca + np.float32(0.05)))[..., None]
            wb = (np.float32(t) * (cb + np.float32(0.05)))[..., None]
            blended = (wa * warp_a + wb * warp_b) / np.maximum(wa + wb, np.float32(1e-5))
            out_frames.append(np.clip(np.round(blended), 0, 255).astype(np.uint8))

        if on_frame_done is not None:
            on_frame_done(out_i + 1)

    return out_frames


def _interpolate_shot_rife_gpu(
    shot_frames: list[np.ndarray],
    target_count: int,
    work_dir: Path,
    shot_index: int,
    cancel_event: threading.Event | None = None,
    on_frame_done: Callable[[int], None] | None = None,
) -> list[np.ndarray]:
    """Interpolate a single shot cleanly to `target_count` frames on GPU via `rife-ncnn-vulkan` (RIFE v4.6)."""
    found = find_rife_cli()
    if found is None:
        raise FileNotFoundError("rife-ncnn-vulkan binary not found.")
    rife_bin, model_dir = found

    n_src = len(shot_frames)
    if n_src <= 1 or target_count <= 1:
        return [shot_frames[0].copy() for _ in range(max(1, target_count))]

    h, w = shot_frames[0].shape[:2]
    shot_dir = (work_dir / f"_rife_s{shot_index}").resolve()
    in_dir = shot_dir / "in"
    out_dir = shot_dir / "out"
    if shot_dir.exists():
        shutil.rmtree(shot_dir, ignore_errors=True)
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        for i, fr in enumerate(shot_frames):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("RIFE Frame-Generation abgebrochen.")
            cv2.imwrite(
                str(in_dir / f"{i + 1:08d}.png"),
                cv2.cvtColor(fr, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_PNG_COMPRESSION, 1],
            )

        cmd = [
            str(rife_bin),
            "-i",
            str(in_dir),
            "-o",
            str(out_dir),
            "-m",
            str(model_dir),
            "-n",
            str(target_count),
            "-f",
            "%08d.png",
            "-j",
            "1:2:2" if max(w, h) >= 1920 else "2:2:2",
        ]
        # Enable RIFE UHD mode (-u) for 1440p/4K frames so optical flow tracks large motions cleanly within 8 GB VRAM
        if max(w, h) >= 1920:
            cmd.append("-u")

        watcher_stop = threading.Event()

        def _watch() -> None:
            last_cnt = -1
            while not watcher_stop.is_set():
                if on_frame_done is not None:
                    try:
                        cnt = sum(1 for _ in out_dir.glob("*.png"))
                        if cnt != last_cnt:
                            last_cnt = cnt
                            on_frame_done(min(cnt, target_count))
                    except OSError:
                        pass
                watcher_stop.wait(0.25)

        t_w = threading.Thread(target=_watch, daemon=True)
        t_w.start()
        try:
            proc, _ = run_timed_subprocess(
                cmd,
                cwd=shot_dir,
                timeout=max(300, target_count * 6),
                cancel_event=cancel_event,
            )
        finally:
            watcher_stop.set()
            t_w.join(timeout=1.0)

        if proc.returncode != 0:
            raise RuntimeError(
                f"rife-ncnn-vulkan fehlgeschlagen (rc={proc.returncode}):\n{proc.stderr[-1200:]}"
            )

        pngs = sorted(out_dir.glob("*.png"))
        if len(pngs) < max(1, target_count - 1):
            raise RuntimeError(
                f"rife-ncnn-vulkan lieferte nur {len(pngs)} statt {target_count} Frames."
            )

        out_frames: list[np.ndarray] = []
        for p in pngs[:target_count]:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Konnte RIFE-Frame nicht lesen: {p}")
            out_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        # Pad by 1 frame if RIFE rounding fell 1 frame short
        while len(out_frames) < target_count:
            out_frames.append(out_frames[-1].copy())

        if on_frame_done is not None:
            on_frame_done(target_count)
        return out_frames
    finally:
        shutil.rmtree(shot_dir, ignore_errors=True)


def interpolate_video_frames_by_shot(
    frames_rgb: list[np.ndarray],
    shots: list[ShotSegment],
    src_fps: float,
    target_fps: float | int | str | None,
    work_dir: Path,
    prefer_rife: bool = True,
    cancel_event: threading.Event | None = None,
    on_frame_progress: Callable[[int, int], None] | None = None,
) -> tuple[list[np.ndarray], float, InterpolationMetrics]:
    """Synthesize smooth higher-FPS video frames per shot (NEVER morphing across scene cuts!).

    Automatically uses GPU neural **RIFE v4.6 (`rife-ncnn-vulkan`)** when installed, and gracefully falls back
    to deterministic **Bidirectional Occlusion-Gated DIS Optical Flow** on CPU when RIFE is unavailable.
    """
    if not frames_rgb:
        raise ValueError("Keine Frames für Frame-Generation.")

    n_src = len(frames_rgb)
    norm_fps = normalize_target_fps(target_fps)
    if norm_fps is None or norm_fps <= src_fps + 0.25 or n_src < 2:
        return (
            frames_rgb,
            src_fps,
            InterpolationMetrics(
                enabled=False,
                backend="none",
                src_fps=round(src_fps, 3),
                out_fps=round(src_fps, 3),
                src_frames=n_src,
                out_frames=n_src,
                shots_processed=len(shots),
                wall_seconds=0.0,
            ),
        )

    t0 = time.perf_counter()
    ratio = norm_fps / max(src_fps, 1.0)
    use_rife = prefer_rife and is_rife_ready()
    backend_name = "rife-v4.6-vulkan" if use_rife else "dis-optical-flow-cpu"

    # Compute exact target frame count per shot preserving true playback duration
    shot_targets: list[tuple[ShotSegment, int]] = []
    for sh in shots:
        sh_len = sh.end_frame - sh.start_frame + 1
        tgt_n = max(sh_len, int(round(sh_len * ratio)))
        shot_targets.append((sh, tgt_n))

    total_target = sum(t_n for _, t_n in shot_targets)
    all_out: list[np.ndarray] = []
    done_before = 0

    for sh, tgt_n in shot_targets:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Frame-Generation abgebrochen.")
        sh_frames = frames_rgb[sh.start_frame : sh.end_frame + 1]

        def _on_shot_done(cur_in_shot: int, _base=done_before) -> None:
            if on_frame_progress is not None:
                on_frame_progress(min(_base + cur_in_shot, total_target), total_target)

        if len(sh_frames) < 2:
            sh_out = [sh_frames[0].copy() for _ in range(tgt_n)]
            _on_shot_done(tgt_n)
        elif use_rife:
            sh_out = _interpolate_shot_rife_gpu(
                shot_frames=sh_frames,
                target_count=tgt_n,
                work_dir=work_dir,
                shot_index=sh.shot_index,
                cancel_event=cancel_event,
                on_frame_done=_on_shot_done,
            )
        else:
            sh_out = _interpolate_shot_dis_flow_cpu(
                shot_frames=sh_frames,
                target_count=tgt_n,
                cancel_event=cancel_event,
                on_frame_done=_on_shot_done,
            )

        all_out.extend(sh_out)
        done_before += tgt_n

    wall = round(time.perf_counter() - t0, 3)
    metrics = InterpolationMetrics(
        enabled=True,
        backend=backend_name,
        src_fps=round(src_fps, 3),
        out_fps=round(norm_fps, 3),
        src_frames=n_src,
        out_frames=len(all_out),
        shots_processed=len(shots),
        wall_seconds=wall,
    )
    return all_out, norm_fps, metrics
