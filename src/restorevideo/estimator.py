"""Cross-platform video hardware runtime estimator, persistent local EMA self-calibration, and live ETA."""

from __future__ import annotations

import json
import math
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psutil


@dataclass
class StageTimingProfile:
    """Per-stage & per-frame execution durations in seconds + metadata."""

    profile_id: str
    source: str  # "calibrated" | "hardware_tier"
    samples_recorded: int
    stage1_prep_per_frame: float
    stage2_vlm: float
    stage2b_pup: float
    stage3_flux3: float
    stage3_fibo2: float
    stage4_prop_per_frame: float
    stage4_critic: float
    stage4b_upscale_per_frame: float  # RealESRGAN-x4plus per ~0.68 MP frame
    stage4c_interp_per_frame: float = 0.06  # RIFE v4.6 per output frame at ~1x
    encode_per_frame: float = 0.020
    overhead: float = 1.6

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Empirical baseline for Windows 11 + NVIDIA RTX 3060 Ti (8 GB CUDA 12 / Vulkan) + 6-core Ryzen
ANCHOR_CUDA_RTX_3060_TI = StageTimingProfile(
    profile_id="cuda_rtx_3060_ti",
    source="hardware_tier",
    samples_recorded=0,
    stage1_prep_per_frame=0.028,
    stage2_vlm=11.0,
    stage2b_pup=8.75,
    stage3_flux3=18.0,
    stage3_fibo2=11.6,
    stage4_prop_per_frame=0.065,
    stage4_critic=3.7,
    stage4b_upscale_per_frame=2.85,
    stage4c_interp_per_frame=0.055,
    encode_per_frame=0.022,
    overhead=1.6,
)

# Empirical baseline for macOS Apple MacBook Air M4 (16 GB Unified Memory, Metal / MoltenVK)
ANCHOR_METAL_M4_AIR = StageTimingProfile(
    profile_id="metal_m4_air",
    source="hardware_tier",
    samples_recorded=0,
    stage1_prep_per_frame=0.024,
    stage2_vlm=46.0,
    stage2b_pup=43.0,
    stage3_flux3=410.0,
    stage3_fibo2=210.0,
    stage4_prop_per_frame=0.060,
    stage4_critic=19.1,
    stage4b_upscale_per_frame=5.2,
    stage4c_interp_per_frame=0.14,
    encode_per_frame=0.024,
    overhead=1.8,
)


def _scale_profile(base: StageTimingProfile, gpu_scale: float, cpu_scale: float, profile_id: str) -> StageTimingProfile:
    return StageTimingProfile(
        profile_id=profile_id,
        source="hardware_tier",
        samples_recorded=0,
        stage1_prep_per_frame=round(base.stage1_prep_per_frame * cpu_scale, 4),
        stage2_vlm=round(base.stage2_vlm * gpu_scale, 2),
        stage2b_pup=round(base.stage2b_pup * gpu_scale, 2),
        stage3_flux3=round(base.stage3_flux3 * gpu_scale, 2),
        stage3_fibo2=round(base.stage3_fibo2 * gpu_scale, 2),
        stage4_prop_per_frame=round(base.stage4_prop_per_frame * cpu_scale, 4),
        stage4_critic=round(base.stage4_critic * gpu_scale, 2),
        stage4b_upscale_per_frame=round(base.stage4b_upscale_per_frame * gpu_scale, 3),
        stage4c_interp_per_frame=round(base.stage4c_interp_per_frame * gpu_scale, 4),
        encode_per_frame=round(base.encode_per_frame * cpu_scale, 4),
        overhead=base.overhead,
    )


def estimate_hardware_baseline(gpu_backend: str, gpu_name: str, cpu_brand: str = "") -> StageTimingProfile:
    """Derive an accurate zero-shot StageTimingProfile for any CUDA, Metal, Vulkan, or CPU machine."""
    backend = (gpu_backend or "CPU").upper()
    g = (gpu_name or "").lower()
    c = (cpu_brand or "").lower()

    if backend == "CUDA":
        scale = 1.00
        if any(k in g for k in ("5090", "4090", "h100", "a100", "l40")):
            scale = 0.34
        elif any(k in g for k in ("5080", "4080", "4070 ti super")):
            scale = 0.48
        elif any(k in g for k in ("5070 ti", "5070", "4070 ti", "4070 super", "4070", "3090", "3080 ti", "3080")):
            scale = 0.68
        elif any(k in g for k in ("4060 ti", "3070 ti", "3070", "a4000")):
            scale = 0.86
        elif any(k in g for k in ("3060 ti", "4060", "2080 ti", "2080 super")):
            scale = 1.00
        elif any(k in g for k in ("3060", "2080", "2070", "2060 super")):
            scale = 1.24
        elif any(k in g for k in ("3050", "2060", "1660", "1650", "1080", "1070")):
            scale = 1.75
        return _scale_profile(ANCHOR_CUDA_RTX_3060_TI, gpu_scale=scale, cpu_scale=1.0, profile_id=f"cuda_tier_{scale:.2f}")

    if backend == "METAL":
        tag = f"{g} {c}"
        scale = 1.00
        if "ultra" in tag:
            scale = 0.25
        elif "max" in tag:
            scale = 0.38 if ("m4" in tag or "m3" in tag or "m5" in tag) else 0.50
        elif "pro" in tag:
            scale = 0.58 if ("m4" in tag or "m3" in tag or "m5" in tag) else 0.74
        elif "m5" in tag:
            scale = 0.85
        elif "m4" in tag:
            scale = 1.00
        elif "m3" in tag:
            scale = 1.15
        elif "m2" in tag:
            scale = 1.32
        elif "m1" in tag:
            scale = 1.55
        return _scale_profile(ANCHOR_METAL_M4_AIR, gpu_scale=scale, cpu_scale=1.0, profile_id=f"metal_tier_{scale:.2f}")

    if backend == "VULKAN":
        scale = 1.45
        if any(k in g for k in ("7900", "9070", "4080", "4090")):
            scale = 0.75
        elif any(k in g for k in ("7800", "6900", "6800", "3080")):
            scale = 1.05
        elif any(k in g for k in ("radeon(tm)", "iris", "uhd", "arc")):
            scale = 2.60
        return _scale_profile(ANCHOR_CUDA_RTX_3060_TI, gpu_scale=scale, cpu_scale=1.1, profile_id=f"vulkan_tier_{scale:.2f}")

    cores = psutil.cpu_count(logical=False) or 4
    cpu_factor = max(0.65, min(2.0, 8.0 / max(cores, 2)))
    return _scale_profile(ANCHOR_METAL_M4_AIR, gpu_scale=5.2 * cpu_factor, cpu_scale=1.4 * cpu_factor, profile_id="cpu_fallback")


def estimate_keyframe_count(frame_count: int, keyframe_interval: int) -> int:
    """Estimate number of synthesized anchor keyframes for a clip of `frame_count` frames."""
    n = max(1, int(frame_count))
    iv = int(keyframe_interval)
    if iv <= 0:
        return 1 if n <= 36 else 2
    if iv == 1:
        return n
    if n <= max(4, iv // 2):
        return 1
    return max(2, int(math.ceil((n - 1) / float(iv))) + 1)


def estimate_effective_frames(
    total_frames: int,
    fps: float,
    settings: dict[str, Any],
) -> int:
    """Compute effective frame count after optional trim_start / trim_end."""
    n = max(1, int(total_frames))
    s0 = max(0.0, float(settings.get("trim_start") or 0.0))
    s1_raw = settings.get("trim_end")
    if s1_raw is None or float(s1_raw) <= s0 + 0.05:
        if s0 <= 0.0:
            return n
        dur = n / max(fps, 1.0)
        rem = max(0.1, dur - s0)
        return max(1, min(n, int(round(rem * fps))))
    dur_trim = max(0.1, float(s1_raw) - s0)
    return max(1, min(n, int(round(dur_trim * fps))))


def _roi_area_fraction(settings: dict[str, Any]) -> float:
    roi = settings.get("roi")
    if not isinstance(roi, dict):
        return 1.0
    try:
        rw = float(roi.get("w", 1.0))
        rh = float(roi.get("h", 1.0))
        return max(0.04, min(1.0, rw * rh))
    except Exception:
        return 1.0


def _upscale_res_multiplier(upscale: str | None) -> float:
    if not upscale or str(upscale).lower() in ("none", "1x", "off", ""):
        return 1.0
    m = str(upscale).lower()
    if m == "2x":
        return 2.0
    if m == "1440p":
        return 2.2
    if m in ("2160p", "4k"):
        return 3.2
    if m == "4x":
        return 4.0
    return 2.0


class TimingCalibrator:
    """Thread-safe self-calibrating stage duration tracker persisted per hardware signature."""

    def __init__(
        self,
        storage_path: Path,
        gpu_backend: str,
        gpu_name: str,
        cpu_brand: str,
        seed_outputs_dirs: list[Path] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._storage_path = storage_path
        self._hw_key = f"{gpu_backend}:{gpu_name}".strip()
        self._baseline = estimate_hardware_baseline(gpu_backend, gpu_name, cpu_brand)
        self._profile = StageTimingProfile(**self._baseline.to_dict())

        loaded = self._load_from_disk()
        if not loaded and seed_outputs_dirs:
            self._seed_from_existing_metrics(seed_outputs_dirs)

    def get_profile(self) -> StageTimingProfile:
        with self._lock:
            return StageTimingProfile(**self._profile.to_dict())

    def get_profile_dict(self) -> dict[str, Any]:
        return self.get_profile().to_dict()

    def _load_from_disk(self) -> bool:
        if not self._storage_path.is_file():
            return False
        try:
            raw = json.loads(self._storage_path.read_text(encoding="utf-8"))
            schema_ver = int(raw.get("schema_version", 1))
            entry = raw.get("profiles", {}).get(self._hw_key)
            if not entry:
                return False
            # Upgrade stale v1 timing profiles cleanly (v1 used broken 0.62s sd-cli x2plus instead of 2.85s RealESRGAN-x4plus)
            sr_per_f = (
                float(entry.get("stage4b_upscale_per_frame", self._baseline.stage4b_upscale_per_frame))
                if schema_ver >= 2
                else self._baseline.stage4b_upscale_per_frame
            )
            self._profile = StageTimingProfile(
                profile_id=str(entry.get("profile_id", self._baseline.profile_id)),
                source=str(entry.get("source", "calibrated")),
                samples_recorded=int(entry.get("samples_recorded", 1)),
                stage1_prep_per_frame=float(entry.get("stage1_prep_per_frame", self._baseline.stage1_prep_per_frame)),
                stage2_vlm=float(entry.get("stage2_vlm", self._baseline.stage2_vlm)),
                stage2b_pup=float(entry.get("stage2b_pup", self._baseline.stage2b_pup)),
                stage3_flux3=float(entry.get("stage3_flux3", self._baseline.stage3_flux3)),
                stage3_fibo2=float(entry.get("stage3_fibo2", self._baseline.stage3_fibo2)),
                stage4_prop_per_frame=float(entry.get("stage4_prop_per_frame", self._baseline.stage4_prop_per_frame)),
                stage4_critic=float(entry.get("stage4_critic", self._baseline.stage4_critic)),
                stage4b_upscale_per_frame=sr_per_f,
                stage4c_interp_per_frame=float(entry.get("stage4c_interp_per_frame", self._baseline.stage4c_interp_per_frame)),
                encode_per_frame=float(entry.get("encode_per_frame", self._baseline.encode_per_frame)),
                overhead=float(entry.get("overhead", self._baseline.overhead)),
            )
            return True
        except Exception:
            return False

    def _save_locked(self) -> None:
        try:
            self._storage_path.parent.mkdir(parents=True, exist_ok=True)
            existing: dict[str, Any] = {"schema_version": 2, "profiles": {}}
            if self._storage_path.is_file():
                try:
                    existing = json.loads(self._storage_path.read_text(encoding="utf-8"))
                except Exception:
                    existing = {"schema_version": 2, "profiles": {}}
            existing["schema_version"] = 2
            existing.setdefault("profiles", {})[self._hw_key] = self._profile.to_dict()
            tmp = self._storage_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._storage_path)
        except Exception:
            pass

    @staticmethod
    def _ema(old: float, measured: float, alpha: float, baseline: float, digits: int = 2) -> float:
        if measured <= 1e-4 or measured > baseline * 6.0:
            return old
        return round(alpha * measured + (1.0 - alpha) * old, digits)

    def _ingest_stage_dict_locked(
        self,
        backend: str,
        st: dict[str, Any],
        frame_count: int,
        keyframes_count: int,
        is_fresh_vlm: bool,
        is_roi_preview: bool = False,
        alpha: float = 0.35,
    ) -> bool:
        p = self._profile
        b = self._baseline
        n_f = max(1, frame_count)
        touched = False

        if is_fresh_vlm:
            s2 = float((st.get("stage2_vlm") or {}).get("wall_seconds") or 0.0)
            if s2 > 0.5:
                p.stage2_vlm = self._ema(p.stage2_vlm, s2, alpha, b.stage2_vlm)
                touched = True

        pup_d = st.get("stage2b_pup") or {}
        if not pup_d.get("cached"):
            pup = float(pup_d.get("wall_seconds") or 0.0)
            if pup > 0.5:
                p.stage2b_pup = self._ema(p.stage2b_pup, pup, alpha, b.stage2b_pup)
                touched = True

        # Only calibrate full-frame per-frame timings from full renders so small ROI crops don't skew baseline
        if not is_roi_preview:
            s1 = float(st.get("stage1_prep_seconds") or 0.0)
            if s1 > 0.05:
                p.stage1_prep_per_frame = self._ema(p.stage1_prep_per_frame, s1 / n_f, alpha, b.stage1_prep_per_frame, 4)
                touched = True

            dit_d = st.get("stage3_dit_avg_keyframe") or st.get("stage3_dit") or {}
            if not dit_d.get("cached"):
                dit_sec = float(dit_d.get("wall_seconds") or 0.0)
                if dit_sec > 0.5:
                    if backend == "fibo2":
                        p.stage3_fibo2 = self._ema(p.stage3_fibo2, dit_sec, alpha, b.stage3_fibo2)
                    else:
                        p.stage3_flux3 = self._ema(p.stage3_flux3, dit_sec, alpha, b.stage3_flux3)
                    touched = True

            s4 = float(st.get("stage4_propagation_seconds") or 0.0)
            if s4 > 0.05:
                p.stage4_prop_per_frame = self._ema(p.stage4_prop_per_frame, s4 / n_f, alpha, b.stage4_prop_per_frame, 4)
                touched = True

            crit = float((st.get("critic_vlm") or {}).get("wall_seconds") or 0.0)
            if crit > 0.5:
                p.stage4_critic = self._ema(p.stage4_critic, crit, alpha, b.stage4_critic)
                touched = True

            enc = float(st.get("stage5_encode_seconds") or 0.0)
            if enc > 0.05:
                p.encode_per_frame = self._ema(p.encode_per_frame, enc / n_f, alpha, b.encode_per_frame, 4)
                touched = True

            sr_s = float(st.get("stage4b_upscale_seconds") or st.get("stage4b_upscale_2x_seconds") or 0.0)
            if sr_s > 0.3:
                p.stage4b_upscale_per_frame = self._ema(p.stage4b_upscale_per_frame, sr_s / n_f, alpha, b.stage4b_upscale_per_frame, 3)
                touched = True

            interp_s = float(st.get("stage4c_interpolate_seconds") or 0.0)
            if interp_s > 0.3 and not (sr_s > 0.3):
                p.stage4c_interp_per_frame = self._ema(p.stage4c_interp_per_frame, interp_s / max(n_f * 2, 1), alpha, b.stage4c_interp_per_frame, 4)
                touched = True

        if touched:
            p.samples_recorded += 1
            p.source = "calibrated"
        return touched

    def _seed_from_existing_metrics(self, dirs: list[Path]) -> None:
        with self._lock:
            any_seeded = False
            for d in dirs:
                if not d.is_dir():
                    continue
                for mf in sorted(d.glob("*_metrics.json")):
                    try:
                        data = json.loads(mf.read_text(encoding="utf-8"))
                        n_f = int((data.get("prep") or {}).get("metadata", {}).get("frame_count", 24))
                        n_kf = len((data.get("prep") or {}).get("all_keyframe_indices", [0]))
                        for v in data.get("variants", []):
                            st = v.get("stage_timings_and_memory") or {}
                            b = str(v.get("backend", "flux3"))
                            is_roi = bool(v.get("roi"))
                            if self._ingest_stage_dict_locked(b, st, n_f, n_kf, is_fresh_vlm=True, is_roi_preview=is_roi, alpha=0.30):
                                any_seeded = True
                    except Exception:
                        continue
            if any_seeded:
                self._save_locked()

    def record_completed_report(self, report_dict: dict[str, Any], had_cached_scene: bool) -> dict[str, Any]:
        with self._lock:
            changed = False
            n_f = int((report_dict.get("prep") or {}).get("metadata", {}).get("frame_count", 24))
            n_kf = len((report_dict.get("prep") or {}).get("all_keyframe_indices", [0]))
            for idx, v in enumerate(report_dict.get("variants", [])):
                st = v.get("stage_timings_and_memory") or {}
                b = str(v.get("backend", "flux3"))
                is_roi = bool(v.get("roi"))
                if self._ingest_stage_dict_locked(
                    b,
                    st,
                    frame_count=n_f,
                    keyframes_count=n_kf,
                    is_fresh_vlm=(not had_cached_scene and idx == 0),
                    is_roi_preview=is_roi,
                    alpha=0.35,
                ):
                    changed = True
            if changed:
                self._save_locked()
            return self._profile.to_dict()


def _estimate_components(
    profile: StageTimingProfile,
    settings: dict[str, Any],
    frame_count: int,
    fps: float,
    has_cached_scene_spec: bool,
) -> dict[str, float]:
    backend = str(settings.get("backend", "flux3"))
    use_pup = bool(settings.get("use_pup", True)) and backend == "flux3"
    upscale = settings.get("upscale")
    has_sr = bool(upscale and str(upscale).lower() not in ("none", "1x", "off", ""))
    stab = str(settings.get("stabilization", "off") or "off").lower()
    has_stab = stab in ("low", "medium", "med", "high")
    target_fps_raw = settings.get("target_fps")
    target_fps = float(target_fps_raw) if target_fps_raw is not None else 0.0
    has_interp = target_fps > fps + 0.25
    is_preview = bool(settings.get("preview_mode")) or bool(settings.get("roi"))
    kf_interval = int(settings.get("keyframe_interval", 24))

    n_f = estimate_effective_frames(frame_count, fps, settings)
    n_kf = estimate_keyframe_count(n_f, kf_interval)
    area = _roi_area_fraction(settings)
    res_mult = _upscale_res_multiplier(upscale)
    out_frames = int(round(n_f * (target_fps / max(fps, 1.0)))) if has_interp else n_f

    t_dit_one = (profile.stage3_fibo2 if backend == "fibo2" else profile.stage3_flux3) * (0.65 + 0.35 * math.sqrt(area))
    t_s1 = n_f * (profile.stage1_prep_per_frame + (0.024 if has_stab else 0.0))
    t_vlm = 0.0 if has_cached_scene_spec else profile.stage2_vlm
    t_pup = profile.stage2b_pup if use_pup else 0.0
    t_crit = 0.0 if is_preview else profile.stage4_critic
    t_prop = n_f * profile.stage4_prop_per_frame * max(0.18, area)
    t_sr = (n_f * profile.stage4b_upscale_per_frame * max(0.15, area)) if has_sr else 0.0
    # RIFE cost scales roughly with output pixel area (res_mult^1.5 * roi_area)
    t_interp = (out_frames * profile.stage4c_interp_per_frame * max(0.20, area) * (res_mult ** 1.35)) if has_interp else 0.0
    t_enc = out_frames * profile.encode_per_frame * max(0.25, area) * (res_mult ** 1.1)

    return {
        "n_f": float(n_f),
        "n_kf": float(n_kf),
        "out_frames": float(out_frames),
        "t_s1": t_s1,
        "t_vlm": t_vlm,
        "t_pup": t_pup,
        "t_dit_one": t_dit_one,
        "t_dit_total": n_kf * t_dit_one,
        "t_crit": t_crit,
        "t_prop": t_prop,
        "t_sr": t_sr,
        "t_interp": t_interp,
        "t_enc": t_enc,
    }


def estimate_run_seconds(
    profile: StageTimingProfile,
    settings: dict[str, Any],
    frame_count: int = 48,
    fps: float = 24.0,
    has_cached_scene_spec: bool = False,
) -> float:
    """Estimate total wall-clock seconds for restoring a video clip with given settings."""
    c = _estimate_components(profile, settings, frame_count, fps, has_cached_scene_spec)
    t_total = (
        c["t_s1"]
        + c["t_vlm"]
        + c["t_pup"]
        + c["t_dit_total"]
        + c["t_crit"]
        + c["t_prop"]
        + c["t_sr"]
        + c["t_interp"]
        + c["t_enc"]
        + profile.overhead
    )
    return round(max(3.0, t_total), 1)


def estimate_remaining_live_seconds(
    profile: StageTimingProfile,
    settings: dict[str, Any],
    frame_count: int,
    fps: float,
    has_cached_scene_spec: bool,
    stage_code: str,
    message: str,
    stage_started_at: float,
    now: float | None = None,
) -> float:
    """Compute live remaining ETA in seconds during an active video restoration run."""
    now_t = now if now is not None else time.time()
    stage_elapsed = max(0.0, now_t - stage_started_at)

    c = _estimate_components(profile, settings, frame_count, fps, has_cached_scene_spec)
    n_kf = int(c["n_kf"])
    t_dit = c["t_dit_one"]
    tail_after_prop = c["t_sr"] + c["t_interp"] + c["t_enc"]

    if stage_code == "stage1_prep":
        rem = max(0.5, c["t_s1"] - stage_elapsed) + c["t_vlm"] + c["t_pup"] + c["t_dit_total"] + c["t_crit"] + c["t_prop"] + tail_after_prop
    elif stage_code == "stage2_vlm":
        vlm_rem = 0.0 if has_cached_scene_spec else max(1.0, c["t_vlm"] - stage_elapsed)
        rem = vlm_rem + c["t_pup"] + c["t_dit_total"] + c["t_crit"] + c["t_prop"] + tail_after_prop
    elif stage_code == "stage2b_pup":
        rem = max(1.0, c["t_pup"] - stage_elapsed) + c["t_dit_total"] + c["t_crit"] + c["t_prop"] + tail_after_prop
    elif stage_code == "stage3_dit":
        cur_kf = 1
        tot_kf = n_kf
        m_kf = re.search(r"Anker\s+(\d+)/(\d+)", message)
        if m_kf:
            cur_kf, tot_kf = int(m_kf.group(1)), max(1, int(m_kf.group(2)))
        rem_kfs = max(0, tot_kf - cur_kf)

        m_step = re.search(r"Step\s+(\d+)/(\d+)\s*\(([0-9.]+)(s/it|it/s)\)", message)
        if m_step:
            cur_s, tot_s = int(m_step.group(1)), int(m_step.group(2))
            val, unit = float(m_step.group(3)), m_step.group(4)
            sec_per_step = val if unit == "s/it" else (1.0 / max(val, 1e-3))
            cur_kf_rem = max(0.4, (tot_s - cur_s) * sec_per_step + 0.7)
        else:
            cur_kf_rem = max(1.2, t_dit - (stage_elapsed % max(t_dit, 1.0)))
        rem = cur_kf_rem + rem_kfs * t_dit + (c["t_crit"] if cur_kf == 1 else 0.0) + c["t_prop"] + tail_after_prop
    elif stage_code == "stage4_critic":
        rem = max(0.5, c["t_crit"] - stage_elapsed) + max(0, n_kf - 1) * t_dit + c["t_prop"] + tail_after_prop
    elif stage_code == "stage4_propagate":
        m_fr = re.search(r"Frame\s+(\d+)/(\d+)", message)
        if m_fr:
            cf, tf = int(m_fr.group(1)), max(1, int(m_fr.group(2)))
            rem = max(0.0, 1.0 - cf / tf) * c["t_prop"] + tail_after_prop
        else:
            rem = max(0.5, c["t_prop"] - stage_elapsed) + tail_after_prop
    elif stage_code == "stage4b_upscale":
        m_fr = re.search(r"Frame\s+(\d+)/(\d+)", message)
        if m_fr:
            cf, tf = int(m_fr.group(1)), max(1, int(m_fr.group(2)))
            if cf >= 2 and stage_elapsed > 1.0:
                rate = stage_elapsed / cf
                rem = max(0.5, (tf - cf) * rate) + c["t_interp"] + c["t_enc"]
            else:
                rem = max(0.0, 1.0 - cf / tf) * c["t_sr"] + c["t_interp"] + c["t_enc"]
        else:
            rem = max(0.5, c["t_sr"] - stage_elapsed) + c["t_interp"] + c["t_enc"]
    elif stage_code == "stage4c_interpolate":
        m_fr = re.search(r"Frame\s+(\d+)/(\d+)", message)
        if m_fr:
            cf, tf = int(m_fr.group(1)), max(1, int(m_fr.group(2)))
            if cf >= 4 and stage_elapsed > 0.8:
                rate = stage_elapsed / cf
                rem = max(0.5, (tf - cf) * rate) + c["t_enc"]
            else:
                rem = max(0.0, 1.0 - cf / tf) * c["t_interp"] + c["t_enc"]
        else:
            rem = max(0.5, c["t_interp"] - stage_elapsed) + c["t_enc"]
    elif stage_code == "stage5_encode":
        rem = max(0.5, c["t_enc"] - stage_elapsed)
    elif stage_code == "completed":
        return 0.0
    else:
        rem = estimate_run_seconds(profile, settings, frame_count, fps, has_cached_scene_spec)

    return round(max(1.0, rem), 1)
