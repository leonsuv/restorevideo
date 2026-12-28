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
    stage4b_upscale_per_frame: float
    encode_per_frame: float
    overhead: float = 1.6

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Empirical baseline for Windows 11 + NVIDIA RTX 3060 Ti (8 GB CUDA 12) + 6-core Ryzen
ANCHOR_CUDA_RTX_3060_TI = StageTimingProfile(
    profile_id="cuda_rtx_3060_ti",
    source="hardware_tier",
    samples_recorded=0,
    stage1_prep_per_frame=0.025,
    stage2_vlm=11.0,
    stage2b_pup=8.75,
    stage3_flux3=18.0,
    stage3_fibo2=11.6,
    stage4_prop_per_frame=0.065,
    stage4_critic=3.7,
    stage4b_upscale_per_frame=0.62,
    encode_per_frame=0.020,
    overhead=1.6,
)

# Empirical baseline for macOS Apple MacBook Air M4 (16 GB Unified Memory, Metal)
ANCHOR_METAL_M4_AIR = StageTimingProfile(
    profile_id="metal_m4_air",
    source="hardware_tier",
    samples_recorded=0,
    stage1_prep_per_frame=0.022,
    stage2_vlm=46.0,
    stage2b_pup=43.0,
    stage3_flux3=410.0,
    stage3_fibo2=210.0,
    stage4_prop_per_frame=0.060,
    stage4_critic=19.1,
    stage4b_upscale_per_frame=7.5,
    encode_per_frame=0.022,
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
            entry = raw.get("profiles", {}).get(self._hw_key)
            if not entry:
                return False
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
                stage4b_upscale_per_frame=float(entry.get("stage4b_upscale_per_frame", self._baseline.stage4b_upscale_per_frame)),
                encode_per_frame=float(entry.get("encode_per_frame", self._baseline.encode_per_frame)),
                overhead=float(entry.get("overhead", self._baseline.overhead)),
            )
            return True
        except Exception:
            return False

    def _save_locked(self) -> None:
        try:
            self._storage_path.parent.mkdir(parents=True, exist_ok=True)
            existing: dict[str, Any] = {"profiles": {}}
            if self._storage_path.is_file():
                try:
                    existing = json.loads(self._storage_path.read_text(encoding="utf-8"))
                except Exception:
                    existing = {"profiles": {}}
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
        alpha: float = 0.35,
    ) -> bool:
        p = self._profile
        b = self._baseline
        n_f = max(1, frame_count)
        n_kf = max(1, keyframes_count)
        touched = False

        s1 = float(st.get("stage1_prep_seconds") or 0.0)
        if s1 > 0.05:
            p.stage1_prep_per_frame = self._ema(p.stage1_prep_per_frame, s1 / n_f, alpha, b.stage1_prep_per_frame, 4)
            touched = True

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

        sr_s = float(st.get("stage4b_upscale_2x_seconds") or 0.0)
        if sr_s > 0.1:
            p.stage4b_upscale_per_frame = self._ema(p.stage4b_upscale_per_frame, sr_s / n_f, alpha, b.stage4b_upscale_per_frame, 3)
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
                            if self._ingest_stage_dict_locked(b, st, n_f, n_kf, is_fresh_vlm=True, alpha=0.30):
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
                if self._ingest_stage_dict_locked(
                    b,
                    st,
                    frame_count=n_f,
                    keyframes_count=n_kf,
                    is_fresh_vlm=(not had_cached_scene and idx == 0),
                    alpha=0.35,
                ):
                    changed = True
            if changed:
                self._save_locked()
            return self._profile.to_dict()


def estimate_run_seconds(
    profile: StageTimingProfile,
    settings: dict[str, Any],
    frame_count: int = 48,
    fps: float = 24.0,
    has_cached_scene_spec: bool = False,
) -> float:
    """Estimate total wall-clock seconds for restoring a video clip with given settings."""
    backend = str(settings.get("backend", "flux3"))
    use_pup = bool(settings.get("use_pup", True)) and backend == "flux3"
    upscale_2x = settings.get("upscale") == "2x"
    kf_interval = int(settings.get("keyframe_interval", 24))

    n_f = estimate_effective_frames(frame_count, fps, settings)
    n_kf = estimate_keyframe_count(n_f, kf_interval)
    t_dit = profile.stage3_fibo2 if backend == "fibo2" else profile.stage3_flux3

    t_total = (
        n_f * profile.stage1_prep_per_frame
        + (0.0 if has_cached_scene_spec else profile.stage2_vlm)
        + (profile.stage2b_pup if use_pup else 0.0)
        + n_kf * t_dit
        + profile.stage4_critic
        + n_f * profile.stage4_prop_per_frame
        + (n_f * profile.stage4b_upscale_per_frame if upscale_2x else 0.0)
        + n_f * profile.encode_per_frame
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

    backend = str(settings.get("backend", "flux3"))
    use_pup = bool(settings.get("use_pup", True)) and backend == "flux3"
    upscale_2x = settings.get("upscale") == "2x"
    kf_interval = int(settings.get("keyframe_interval", 24))

    n_f = estimate_effective_frames(frame_count, fps, settings)
    n_kf = estimate_keyframe_count(n_f, kf_interval)
    t_dit = profile.stage3_fibo2 if backend == "fibo2" else profile.stage3_flux3
    t_pup = profile.stage2b_pup if use_pup else 0.0
    t_prop = n_f * profile.stage4_prop_per_frame
    t_sr = n_f * profile.stage4b_upscale_per_frame if upscale_2x else 0.0
    t_enc = n_f * profile.encode_per_frame

    if stage_code == "stage1_prep":
        rem = max(0.5, n_f * profile.stage1_prep_per_frame - stage_elapsed) + (0.0 if has_cached_scene_spec else profile.stage2_vlm) + t_pup + n_kf * t_dit + profile.stage4_critic + t_prop + t_sr + t_enc
    elif stage_code == "stage2_vlm":
        vlm_rem = 0.0 if has_cached_scene_spec else max(1.0, profile.stage2_vlm - stage_elapsed)
        rem = vlm_rem + t_pup + n_kf * t_dit + profile.stage4_critic + t_prop + t_sr + t_enc
    elif stage_code == "stage2b_pup":
        rem = max(1.0, t_pup - stage_elapsed) + n_kf * t_dit + profile.stage4_critic + t_prop + t_sr + t_enc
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
        rem = cur_kf_rem + rem_kfs * t_dit + (profile.stage4_critic if cur_kf == 1 else 0.0) + t_prop + t_sr + t_enc
    elif stage_code == "stage4_critic":
        rem = max(0.8, profile.stage4_critic - stage_elapsed) + max(0, n_kf - 1) * t_dit + t_prop + t_sr + t_enc
    elif stage_code == "stage4_propagate":
        m_fr = re.search(r"Frame\s+(\d+)/(\d+)", message)
        if m_fr:
            cf, tf = int(m_fr.group(1)), max(1, int(m_fr.group(2)))
            frac_left = max(0.0, 1.0 - cf / tf)
            rem = frac_left * t_prop + t_sr + t_enc
        else:
            rem = max(0.5, t_prop - stage_elapsed) + t_sr + t_enc
    elif stage_code == "stage4b_upscale":
        m_fr = re.search(r"Frame\s+(\d+)/(\d+)", message)
        if m_fr:
            cf, tf = int(m_fr.group(1)), max(1, int(m_fr.group(2)))
            rem = max(0.5, (tf - cf) * profile.stage4b_upscale_per_frame) + t_enc
        else:
            rem = max(0.5, t_sr - stage_elapsed) + t_enc
    elif stage_code == "stage5_encode":
        rem = max(0.5, t_enc - stage_elapsed)
    elif stage_code == "completed":
        return 0.0
    else:
        rem = estimate_run_seconds(profile, settings, frame_count, fps, has_cached_scene_spec)

    return round(max(1.0, rem), 1)
