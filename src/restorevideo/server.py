"""Local FastAPI + SSE backend server powering the RestoreVideo Studio desktop app (macOS & Windows)."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import mimetypes
import os
import queue
import re
import shutil
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from restorevideo.describe import (
    SceneSpec,
    VariantPalette,
    ZoneColor,
    analyze_scene_vlm,
    refine_zones_vlm,
)
from restorevideo.downloader import ModelDownloadManager
from restorevideo.estimator import (
    TimingCalibrator,
    estimate_remaining_live_seconds,
    estimate_run_seconds,
)
from restorevideo.models import (
    JobCancelledError,
    PACK_DEFINITIONS,
    find_llama_mtmd_cli,
    find_realesrgan_cli,
    find_rife_cli,
    find_sd_cli,
    is_model_installed,
    list_models_status,
)
from restorevideo.pipeline import restore_single_video
from restorevideo.platform_paths import (
    IS_WINDOWS,
    collect_system_info,
    find_ffmpeg,
    get_app_data_dir,
    get_default_outputs_dir,
    get_models_dir,
    get_workspace_root,
    reveal_in_file_manager,
)
from restorevideo.prep import build_zero_crop_dit_reference, detect_border_crop, master_luminance_for_gamut
from restorevideo.video_io import (
    VIDEO_EXTENSIONS,
    extract_poster_frame,
    probe_video_metadata,
)

def _ensure_utf8_stdio() -> None:
    """Guarantee UTF-8 stdio (or safe devnull under pythonw.exe) so logging never throws UnicodeEncodeError."""
    for attr in ("stdout", "stderr"):
        stream = getattr(sys, attr, None)
        if stream is None:
            try:
                setattr(sys, attr, open(os.devnull, "w", encoding="utf-8", errors="replace"))
            except Exception:
                pass
        elif hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


_ensure_utf8_stdio()

# ---------------------------------------------------------------------------
# Safe Media Token Registry (zero path-traversal exposure)
# ---------------------------------------------------------------------------
_MEDIA_LOCK = threading.Lock()
_MEDIA_REGISTRY: dict[str, Path] = {}


def register_media(path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(path).resolve()
    if not p.is_file():
        return None
    token = hashlib.sha256(str(p).encode("utf-8")).hexdigest()[:20]
    with _MEDIA_LOCK:
        _MEDIA_REGISTRY[token] = p
    mtime_ns = p.stat().st_mtime_ns
    return f"/api/media/{token}?v={mtime_ns}"


def resolve_media_token(token: str) -> Path:
    with _MEDIA_LOCK:
        p = _MEDIA_REGISTRY.get(token)
    if p is None or not p.is_file():
        raise HTTPException(status_code=404, detail="Mediendatei nicht gefunden.")
    return p


def _format_backend_short(backend: str, quant: str = "q6") -> str:
    if backend == "fibo2":
        return "Fibo 2.0 Turbo"
    return f"FLUX.3 {quant.upper()}"


def _build_output_label(
    version_num: int,
    backend: str,
    quant: str,
    is_custom_zones: bool,
    custom_note: str = "",
    upscale: str | None = None,
    target_fps: float | None = None,
    stabilization: str = "off",
    is_preview: bool = False,
) -> str:
    base = _format_backend_short(backend, quant)
    tags: list[str] = []
    if is_preview:
        tags.append("Preview")
    if upscale and upscale.lower() not in ("none", "1x", "off"):
        tags.append("4K" if upscale.lower() == "2160p" else upscale.upper())
    if target_fps and target_fps > 0:
        tags.append(f"{int(round(target_fps))}fps")
    if stabilization and stabilization.lower() not in ("off", "none"):
        tags.append(f"Stab-{stabilization[0].upper()}")

    suffix = f" ({' · '.join(tags)})" if tags else ""
    if custom_note.strip():
        return f"#{version_num} · {custom_note.strip()}{suffix}"
    if is_custom_zones:
        return f"#{version_num} · Zonen-Edit ({base}){suffix}"
    if is_preview:
        return f"#{version_num} · Preview ROI{suffix}"
    return f"#{version_num} · {base}{suffix}"


# ---------------------------------------------------------------------------
# Job & Settings Models
# ---------------------------------------------------------------------------
class RoiModel(BaseModel):
    x: float = Field(ge=0.0, le=0.95)
    y: float = Field(ge=0.0, le=0.95)
    w: float = Field(ge=0.05, le=1.0)
    h: float = Field(ge=0.05, le=1.0)


class JobSettingsModel(BaseModel):
    backend: str = "flux3"  # "flux3" | "fibo2"
    quant: str = "q6"
    upscale: str | None = None  # None | "2x" | "4x" | "1440p" | "2160p"
    stabilization: str = "off"  # "off" | "low" | "medium" | "high"
    target_fps: float | None = None  # None | 24 | 30 | 50 | 60 | 120
    roi: RoiModel | None = None
    preview_mode: bool = False
    keep_border: bool = False
    preserve_audio: bool = True
    use_pup: bool = True
    seed: int = 42
    chroma_gain: float = Field(default=1.10, ge=0.5, le=2.0)
    allow_albedo_shift: bool = False
    keyframe_interval: int = Field(default=24, ge=0, le=240)
    scene_detect: bool = True
    deflicker: bool = True
    temporal_denoise: bool = True
    deinterlace: bool = False
    trim_start: float = Field(default=0.0, ge=0.0)
    trim_end: float | None = None
    force_refresh: bool = False
    max_retries: int = Field(default=2, ge=1, le=4)
    run_label: str = ""


class DownloadRequest(BaseModel):
    pack: str | None = None
    keys: list[str] | None = None


class LocalPathsRequest(BaseModel):
    paths: list[str]
    auto_start: bool = False
    settings: JobSettingsModel = Field(default_factory=JobSettingsModel)


class StartJobsRequest(BaseModel):
    job_ids: list[str] | None = None
    settings: JobSettingsModel | None = None


class RecolorRequest(BaseModel):
    scene_spec: dict[str, Any]
    settings: JobSettingsModel | None = None


class RefineZonesRequest(BaseModel):
    scene_spec: dict[str, Any]
    modified_indices: list[int] = Field(default_factory=list)
    directive: str = ""


class ExportRequest(BaseModel):
    output_id: str | None = None
    variant_index: int = 0
    resolution: str = "1x"  # "1x" | "2x"
    destination_dir: str | None = None
    reveal: bool = True


class RevealRequest(BaseModel):
    target: str  # "models" | "outputs" | "job_output"
    job_id: str | None = None
    output_id: str | None = None
    variant_index: int = 0
    resolution: str = "1x"


@dataclass
class VideoRestorationJob:
    """Represents one Input Video and its entire collection of generated restored Video Versions."""

    id: str
    filename: str
    input_path: str
    output_dir: str
    file_hash: str = ""
    status: str = "idle"  # idle | queued | running | completed | cancelled | error
    is_sample: bool = False
    stage_code: str = ""
    progress: float = 0.0
    message: str = "Bereit für erste Video-Restaurierung"
    error: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    eta_seconds: float | None = None
    eta_updated_at: float | None = None
    settings: dict[str, Any] = field(default_factory=lambda: JobSettingsModel().model_dump())
    active_run_settings: dict[str, Any] | None = None
    raw_input_url: str | None = None
    input_url: str | None = None
    poster_url: str | None = None
    poster_path: str | None = None
    mastered_gray_url: str | None = None
    width: int = 0
    height: int = 0
    raw_width: int = 0
    raw_height: int = 0
    fps: float = 24.0
    frame_count: int = 0
    duration_sec: float = 0.0
    has_audio: bool = False
    prep: dict[str, Any] | None = None
    scene_spec: dict[str, Any] | None = None
    outputs: list[dict[str, Any]] = field(default_factory=list)
    latest_output_id: str | None = None
    next_version_num: int = 1
    variants: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Studio State & Background Queue Engine
# ---------------------------------------------------------------------------
class StudioEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, VideoRestorationJob] = {}
        self._job_order: list[str] = []
        self._cancel_events: dict[str, threading.Event] = {}
        self._wake_event = threading.Event()
        self._subscribers: list[queue.Queue[dict[str, Any]]] = []

        self.uploads_dir = get_app_data_dir() / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.posters_dir = get_app_data_dir() / "posters"
        self.posters_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir = get_default_outputs_dir()
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.collections_file = self.outputs_dir / "collections.json"

        esr_found = find_realesrgan_cli()
        rife_found = find_rife_cli()
        boot_sys = collect_system_info(
            find_sd_cli(),
            find_llama_mtmd_cli(),
            esr_found[0] if esr_found else None,
            rife_found[0] if rife_found else None,
        )
        self.calibrator = TimingCalibrator(
            storage_path=get_app_data_dir() / "timing_profile.json",
            gpu_backend=boot_sys.gpu_backend,
            gpu_name=boot_sys.gpu_name,
            cpu_brand=boot_sys.cpu_brand,
            seed_outputs_dirs=[self.outputs_dir, get_workspace_root() / "outputs"],
        )

        self.downloader = ModelDownloadManager(on_update=self._on_download_update)
        self._load_or_hydrate_collections()

        self._worker = threading.Thread(target=self._queue_loop, daemon=True)
        self._worker.start()

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=128)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _broadcast(self, event_type: str, payload: Any) -> None:
        msg = {"type": event_type, "data": payload, "ts": time.time()}
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(msg)
            except queue.Full:
                try:
                    _ = q.get_nowait()
                    q.put_nowait(msg)
                except Exception:
                    pass

    def _on_download_update(self, dl_state: dict[str, object]) -> None:
        self._broadcast("download", dl_state)
        if dl_state.get("status") in {"completed", "cancelled", "error"}:
            self._broadcast("models", list_models_status())

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._jobs[jid].to_dict() for jid in self._job_order if jid in self._jobs]

    def _recompute_queue_etas_locked(self) -> None:
        prof = self.calibrator.get_profile()
        now_t = time.time()
        accum = 0.0
        for jid in self._job_order:
            j = self._jobs.get(jid)
            if not j:
                continue
            if j.status == "running" and j.eta_seconds is not None:
                accum += max(1.0, j.eta_seconds)
        for jid in self._job_order:
            j = self._jobs.get(jid)
            if not j:
                continue
            if j.status == "queued":
                cfg = j.active_run_settings or j.settings
                own = estimate_run_seconds(
                    prof,
                    cfg,
                    frame_count=j.frame_count or 48,
                    fps=j.fps or 24.0,
                    has_cached_scene_spec=bool(j.scene_spec),
                )
                accum += own
                j.eta_seconds = round(accum, 1)
                j.eta_updated_at = now_t

    def get_job(self, job_id: str) -> VideoRestorationJob:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Eingabe-Video {job_id} nicht gefunden.")
        return job

    def _compute_file_hash(self, path: Path) -> str:
        try:
            st = path.stat()
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                h.update(fh.read(2 * 1024 * 1024))
            h.update(f"{st.st_size}".encode("utf-8"))
            return h.hexdigest()[:16]
        except Exception:
            return ""

    def _ensure_poster(self, video_path: Path, fhash: str) -> Path | None:
        poster = self.posters_dir / f"{fhash or uuid.uuid4().hex[:10]}_poster.jpg"
        if poster.is_file():
            return poster
        try:
            return extract_poster_frame(video_path, poster)
        except Exception:
            return None

    def _refresh_output_urls(self, out_entry: dict[str, Any], raw_input_path: Path) -> dict[str, Any]:
        entry = dict(out_entry)
        entry["output_1x_url"] = register_media(entry.get("output_1x_path"))
        entry["output_2x_url"] = register_media(entry.get("output_2x_path"))
        entry["diagnostic_url"] = register_media(entry.get("diagnostic_path"))
        entry["poster_1x_url"] = register_media(entry.get("poster_1x_path"))
        entry["mastered_gray_url"] = register_media(entry.get("mastered_gray_video_path"))

        aligned_p = entry.get("aligned_input_video_path")
        if aligned_p and Path(aligned_p).is_file():
            entry["aligned_input_url"] = register_media(aligned_p)
        else:
            entry["aligned_input_url"] = register_media(raw_input_path)
        return entry

    def _save_collections_locked(self) -> None:
        try:
            records: list[dict[str, Any]] = []
            for jid in self._job_order:
                job = self._jobs.get(jid)
                if not job or not job.outputs:
                    continue
                records.append(
                    {
                        "id": job.id,
                        "filename": job.filename,
                        "input_path": job.input_path,
                        "output_dir": job.output_dir,
                        "file_hash": job.file_hash,
                        "is_sample": job.is_sample,
                        "created_at": job.created_at,
                        "finished_at": job.finished_at,
                        "settings": job.settings,
                        "poster_path": job.poster_path,
                        "raw_width": job.raw_width,
                        "raw_height": job.raw_height,
                        "width": job.width,
                        "height": job.height,
                        "fps": job.fps,
                        "frame_count": job.frame_count,
                        "duration_sec": job.duration_sec,
                        "has_audio": job.has_audio,
                        "prep": job.prep,
                        "scene_spec": job.scene_spec,
                        "outputs": job.outputs,
                        "latest_output_id": job.latest_output_id,
                        "next_version_num": job.next_version_num,
                    }
                )
            payload_txt = json.dumps({"version": 1, "collections": records}, indent=2, ensure_ascii=False)
            tmp = self.collections_file.with_suffix(".json.tmp")
            tmp.write_text(payload_txt, encoding="utf-8")
            # Retry atomic replace briefly on Windows in case Explorer/Defender peeks at collections.json
            for attempt in range(5):
                try:
                    tmp.replace(self.collections_file)
                    break
                except OSError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05)
        except Exception as exc:
            print(f"[RestoreVideo] Failed to persist collections.json: {exc}", file=sys.stderr, flush=True)

    def _load_or_hydrate_collections(self) -> None:
        tracked_output_paths: set[str] = set()

        if self.collections_file.is_file():
            try:
                payload = json.loads(self.collections_file.read_text(encoding="utf-8"))
                for rec in payload.get("collections", []):
                    in_path = Path(rec.get("input_path", ""))
                    if not in_path.is_file():
                        continue
                    valid_outputs: list[dict[str, Any]] = []
                    for o in rec.get("outputs", []):
                        refreshed = self._refresh_output_urls(o, in_path)
                        if refreshed.get("output_1x_url"):
                            valid_outputs.append(refreshed)
                            if refreshed.get("output_1x_path"):
                                tracked_output_paths.add(str(Path(refreshed["output_1x_path"]).resolve()))
                    if not valid_outputs:
                        continue

                    fhash = str(rec.get("file_hash") or self._compute_file_hash(in_path))
                    poster_p = Path(rec["poster_path"]) if rec.get("poster_path") else self._ensure_poster(in_path, fhash)
                    if poster_p and not poster_p.is_file():
                        poster_p = self._ensure_poster(in_path, fhash)

                    latest_out = valid_outputs[-1]
                    jid = str(rec.get("id") or f"vcol_{uuid.uuid4().hex[:10]}")
                    max_ver = max((int(o.get("version_num", 1)) for o in valid_outputs), default=0)
                    next_ver = max(int(rec.get("next_version_num", 1)), max_ver + 1)

                    job = VideoRestorationJob(
                        id=jid,
                        filename=str(rec.get("filename") or in_path.name),
                        input_path=str(in_path),
                        output_dir=str(rec.get("output_dir") or self.outputs_dir),
                        file_hash=fhash,
                        status="completed",
                        is_sample=bool(rec.get("is_sample", False)),
                        stage_code="completed",
                        progress=100.0,
                        message=f"{len(valid_outputs)} Version(en) verfügbar ✓",
                        created_at=float(rec.get("created_at") or time.time()),
                        finished_at=rec.get("finished_at"),
                        settings=rec.get("settings") or JobSettingsModel().model_dump(),
                        raw_input_url=register_media(in_path),
                        input_url=latest_out.get("aligned_input_url") or register_media(in_path),
                        poster_url=register_media(poster_p),
                        poster_path=str(poster_p) if poster_p else None,
                        mastered_gray_url=latest_out.get("mastered_gray_url"),
                        raw_width=int(rec.get("raw_width") or rec.get("width") or 0),
                        raw_height=int(rec.get("raw_height") or rec.get("height") or 0),
                        width=int(rec.get("raw_width") or rec.get("width") or 0),
                        height=int(rec.get("raw_height") or rec.get("height") or 0),
                        fps=float(rec.get("fps") or 24.0),
                        frame_count=int(rec.get("frame_count") or 0),
                        duration_sec=float(rec.get("duration_sec") or 0.0),
                        has_audio=bool(rec.get("has_audio", False)),
                        prep=rec.get("prep"),
                        scene_spec=rec.get("scene_spec"),
                        outputs=valid_outputs,
                        latest_output_id=str(rec.get("latest_output_id") or latest_out["output_id"]),
                        next_version_num=next_ver,
                        variants=valid_outputs[-1:],
                    )
                    self._jobs[jid] = job
                    self._job_order.append(jid)
            except Exception:
                pass

        # Discover & hydrate any standalone `*_metrics.json` video restorations
        ws = get_workspace_root()
        candidate_dirs: list[Path] = []
        for d in (self.outputs_dir, ws / "outputs"):
            if d.is_dir() and d.resolve() not in [x.resolve() for x in candidate_dirs]:
                candidate_dirs.append(d)

        hydrated_any = False
        for out_dir in candidate_dirs:
            for metrics_file in sorted(out_dir.glob("*_metrics.json")):
                stem = metrics_file.name[: -len("_metrics.json")]
                try:
                    data = json.loads(metrics_file.read_text(encoding="utf-8"))
                    in_path = Path(data["input_path"]).resolve()
                    if not in_path.is_file():
                        continue
                    raw_variants = data.get("variants", [])
                    if not raw_variants:
                        continue
                    first_out_p = str(Path(raw_variants[0].get("output_1x_path", "")).resolve())
                    if first_out_p in tracked_output_paths:
                        continue

                    prep_d = data.get("prep", {})
                    meta_d = prep_d.get("metadata") or {}
                    meta = probe_video_metadata(in_path)
                    fhash = self._compute_file_hash(in_path)
                    poster_p = self._ensure_poster(in_path, fhash)

                    existing_job: VideoRestorationJob | None = None
                    for cand_j in self._jobs.values():
                        if Path(cand_j.input_path).resolve() == in_path:
                            existing_job = cand_j
                            break

                    if existing_job is None:
                        jid = f"vcol_{stem[:28]}"
                        existing_job = VideoRestorationJob(
                            id=jid,
                            filename=in_path.name,
                            input_path=str(in_path),
                            output_dir=str(out_dir),
                            file_hash=fhash,
                            status="completed",
                            stage_code="completed",
                            progress=100.0,
                            message="Restauriert ✓",
                            raw_input_url=register_media(in_path),
                            input_url=register_media(in_path),
                            poster_url=register_media(poster_p),
                            poster_path=str(poster_p) if poster_p else None,
                            raw_width=meta.width,
                            raw_height=meta.height,
                            width=int(prep_d.get("border", {}).get("cropped_w") or meta.width),
                            height=int(prep_d.get("border", {}).get("cropped_h") or meta.height),
                            fps=float(meta_d.get("fps") or meta.fps),
                            frame_count=int(meta_d.get("frame_count") or meta.frame_count),
                            duration_sec=float(meta_d.get("duration_sec") or meta.duration_sec),
                            has_audio=bool(meta_d.get("has_audio", meta.has_audio)),
                            prep=prep_d,
                            scene_spec=data.get("scene_spec"),
                            next_version_num=1,
                        )
                        self._jobs[jid] = existing_job
                        self._job_order.append(jid)

                    for v in raw_variants:
                        out1_str = v.get("output_1x_path", "")
                        if not out1_str or not Path(out1_str).is_file():
                            continue
                        ver_num = existing_job.next_version_num
                        existing_job.next_version_num += 1
                        backend_v = str(v.get("backend", "flux3"))
                        seed_v = int(v.get("seed_used", 42))
                        up_mode_v = v.get("upscale_mode")
                        if up_mode_v is None and v.get("output_2x_path") and Path(v["output_2x_path"]).is_file():
                            up_mode_v = "2x"
                        stab_mode_v = str(v.get("stabilization_mode") or (prep_d.get("stabilization") or {}).get("mode") or "off")
                        target_fps_v = v.get("target_fps")
                        is_preview_v = bool(v.get("is_preview", False) or v.get("roi"))
                        roi_v = v.get("roi")
                        out_w_v = int(v.get("width") or 0)
                        out_h_v = int(v.get("height") or 0)
                        if out_w_v <= 0 or out_h_v <= 0:
                            try:
                                pm = probe_video_metadata(Path(out1_str))
                                out_w_v, out_h_v = pm.width, pm.height
                            except Exception:
                                out_w_v, out_h_v = existing_job.width, existing_job.height
                        snap_settings = {
                            **JobSettingsModel().model_dump(),
                            "backend": backend_v,
                            "upscale": up_mode_v,
                            "stabilization": stab_mode_v,
                            "target_fps": target_fps_v,
                            "roi": roi_v,
                            "preview_mode": is_preview_v,
                            "use_pup": backend_v == "flux3",
                            "seed": seed_v,
                            "chroma_gain": 1.10 if backend_v == "flux3" else 1.0,
                        }
                        oid = f"vout_{uuid.uuid4().hex[:10]}"
                        out_item = self._refresh_output_urls(
                            {
                                "output_id": oid,
                                "version_num": ver_num,
                                "created_at": metrics_file.stat().st_mtime,
                                "label": _build_output_label(
                                    ver_num,
                                    backend_v,
                                    "q6",
                                    False,
                                    upscale=up_mode_v,
                                    target_fps=target_fps_v,
                                    stabilization=stab_mode_v,
                                    is_preview=is_preview_v,
                                ),
                                "is_custom_zones": False,
                                "wall_seconds": float(data.get("total_wall_seconds") or 0.0),
                                "settings": snap_settings,
                                "width": out_w_v,
                                "height": out_h_v,
                                "scene_spec": data.get("scene_spec"),
                                **v,
                            },
                            in_path,
                        )
                        existing_job.outputs.append(out_item)
                        existing_job.latest_output_id = oid
                        existing_job.input_url = out_item.get("aligned_input_url") or existing_job.input_url
                        existing_job.mastered_gray_url = out_item.get("mastered_gray_url") or existing_job.mastered_gray_url
                        tracked_output_paths.add(str(Path(out1_str).resolve()))
                        hydrated_any = True

                    existing_job.variants = existing_job.outputs[-1:]
                    existing_job.message = f"{len(existing_job.outputs)} Version(en) verfügbar ✓"
                except Exception:
                    continue

        if hydrated_any:
            self._save_collections_locked()

    def _find_job_by_hash_locked(self, file_hash: str) -> VideoRestorationJob | None:
        if not file_hash:
            return None
        for jid in self._job_order:
            cand = self._jobs.get(jid)
            if cand and cand.file_hash and cand.file_hash == file_hash:
                return cand
        return None

    def add_video_path(
        self,
        path: Path,
        settings: JobSettingsModel,
        auto_start: bool = False,
        display_name: str | None = None,
    ) -> VideoRestorationJob:
        path = path.resolve()
        if not path.is_file():
            raise HTTPException(status_code=400, detail=f"Videodatei existiert nicht: {path}")
        try:
            meta = probe_video_metadata(path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Ungültiges Videoformat ({path.name}): {exc}") from exc

        fhash = self._compute_file_hash(path)
        poster_p = self._ensure_poster(path, fhash)

        with self._lock:
            existing = self._find_job_by_hash_locked(fhash)
            if existing is not None:
                if auto_start and existing.status != "running":
                    existing.settings = settings.model_dump()
                    existing.active_run_settings = settings.model_dump()
                    existing.status = "queued"
                    existing.progress = 0.0
                    existing.error = ""
                    existing.message = f"Version #{existing.next_version_num} in Warteschlange …"
                    self._cancel_events[existing.id] = threading.Event()
                job = existing
            else:
                jid = uuid.uuid4().hex[:12]
                in_url = register_media(path)
                job = VideoRestorationJob(
                    id=jid,
                    filename=display_name or path.name,
                    input_path=str(path),
                    output_dir=str(self.outputs_dir),
                    file_hash=fhash,
                    status="queued" if auto_start else "idle",
                    message="In Warteschlange …" if auto_start else "Bereit für erste Video-Restaurierung",
                    settings=settings.model_dump(),
                    active_run_settings=settings.model_dump() if auto_start else None,
                    raw_input_url=in_url,
                    input_url=in_url,
                    poster_url=register_media(poster_p),
                    poster_path=str(poster_p) if poster_p else None,
                    width=meta.width,
                    height=meta.height,
                    raw_width=meta.width,
                    raw_height=meta.height,
                    fps=meta.fps,
                    frame_count=meta.frame_count,
                    duration_sec=meta.duration_sec,
                    has_audio=meta.has_audio,
                )
                self._jobs[jid] = job
                self._job_order.insert(0, jid)
                self._cancel_events[jid] = threading.Event()

        self._broadcast("jobs", self.list_jobs())
        if auto_start:
            self._wake_event.set()
        return job

    def check_backend_models_ready(self, backend: str, upscale: str | None = None) -> tuple[bool, list[str]]:
        pack_key = "quality" if backend == "flux3" else "fast"
        req_keys = [
            k
            for k in PACK_DEFINITIONS[pack_key]["keys"]  # type: ignore[index]
            if k != "realesrgan_x4" or bool(upscale and str(upscale).lower() not in ("none", "1x", "off"))
        ]
        missing = [k for k in req_keys if not is_model_installed(k)[0]]
        return (len(missing) == 0, missing)

    def enqueue_jobs(self, job_ids: list[str] | None, settings: JobSettingsModel | None) -> list[dict[str, Any]]:
        target_backend = settings.backend if settings else "flux3"
        target_upscale = settings.upscale if settings else None
        ready, missing = self.check_backend_models_ready(target_backend, upscale=target_upscale)
        if not ready:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "MODELS_MISSING",
                    "backend": target_backend,
                    "missing_keys": missing,
                    "message": "Benötigte KI-Modelle sind noch nicht heruntergeladen. Bitte im Modell-Manager laden.",
                },
            )
        if not find_sd_cli() or not find_llama_mtmd_cli() or not find_ffmpeg():
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "RUNTIMES_MISSING",
                    "message": "sd-cli, llama-mtmd-cli oder FFmpeg wurde nicht gefunden. Bitte im Modell-Manager prüfen.",
                },
            )

        with self._lock:
            ids = (
                job_ids
                if job_ids
                else [
                    jid
                    for jid in self._job_order
                    if self._jobs[jid].status in {"idle", "error", "cancelled"}
                ]
            )
            for jid in ids:
                job = self._jobs.get(jid)
                if not job or job.status == "running":
                    continue
                run_cfg = settings.model_dump() if settings is not None else dict(job.settings)
                job.settings = dict(run_cfg)
                job.active_run_settings = dict(run_cfg)
                job.status = "queued"
                job.is_sample = False
                job.progress = 0.0
                job.error = ""
                b_label = _format_backend_short(run_cfg.get("backend", "flux3"), run_cfg.get("quant", "q6"))
                job.message = f"Version #{job.next_version_num} ({b_label}) in Warteschlange …"
                self._cancel_events[jid] = threading.Event()
            self._recompute_queue_etas_locked()

        self._broadcast("jobs", self.list_jobs())
        self._wake_event.set()
        return self.list_jobs()

    def recolor_job(
        self,
        job_id: str,
        scene_spec_dict: dict[str, Any],
        settings: JobSettingsModel | None,
    ) -> dict[str, Any]:
        job = self.get_job(job_id)
        if job.status == "running":
            raise HTTPException(status_code=409, detail="Auftrag läuft bereits.")

        eff_settings = settings.model_dump() if settings else dict(job.settings)
        ready, missing = self.check_backend_models_ready(
            eff_settings.get("backend", "flux3"),
            upscale=eff_settings.get("upscale"),
        )
        if not ready:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "MODELS_MISSING",
                    "missing_keys": missing,
                    "message": "Benötigte KI-Modelle fehlen.",
                },
            )

        with self._lock:
            run_cfg = dict(eff_settings)
            run_cfg["_custom_recolor"] = True
            run_cfg["_custom_scene_spec"] = scene_spec_dict
            if job.scene_spec is None:
                job.scene_spec = scene_spec_dict
            job.settings = dict(eff_settings)
            job.active_run_settings = run_cfg
            job.status = "queued"
            job.is_sample = False
            job.progress = 8.0
            job.error = ""
            job.message = f"Version #{job.next_version_num} (Zonen-Edit) eingereiht …"
            self._cancel_events[job_id] = threading.Event()
            self._recompute_queue_etas_locked()

        self._broadcast("jobs", self.list_jobs())
        self._wake_event.set()
        return job.to_dict()

    def _ensure_hero_ref_for_job(self, job: VideoRestorationJob) -> tuple[Path, Path]:
        in_path = Path(job.input_path).resolve()
        out_dir = Path(job.output_dir).resolve()
        st_in = in_path.stat()
        h_obj = hashlib.sha256()
        with open(in_path, "rb") as fh:
            h_obj.update(fh.read(2 * 1024 * 1024))
        h_obj.update(f"{st_in.st_size}:{int(st_in.st_mtime)}".encode("utf-8"))
        file_hash10 = h_obj.hexdigest()[:10]
        work_dir = (out_dir / ".stage_cache" / f"{in_path.stem}_{file_hash10}").resolve()
        work_dir.mkdir(parents=True, exist_ok=True)

        hero_ref = work_dir / "hero_ref_padded.png"
        if not hero_ref.is_file():
            poster_tmp = work_dir / "hero_poster_extract.jpg"
            extract_poster_frame(in_path, poster_tmp, fraction=0.20)
            bgr = cv2.imread(str(poster_tmp), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError("Konnte keinen Hero-Frame für die Szenenanalyse lesen.")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            border = detect_border_crop(rgb)
            rgb_c = rgb[border.top : border.orig_h - border.bottom, border.left : border.orig_w - border.right]
            gray = cv2.cvtColor(rgb_c, cv2.COLOR_RGB2GRAY).astype("float32") / 255.0
            mastered, _, _ = master_luminance_for_gamut(gray)
            padded_rgb, _ = build_zero_crop_dit_reference(mastered)
            cv2.imwrite(str(hero_ref), cv2.cvtColor(padded_rgb, cv2.COLOR_RGB2BGR))
        return work_dir, hero_ref

    def rescan_zones(self, job_id: str) -> dict[str, Any]:
        """Re-run Qwen3-VL-4B scene analysis on the video's hero frame to freshly discover zones."""
        job = self.get_job(job_id)
        if job.status in {"running", "queued"}:
            raise HTTPException(status_code=409, detail="Video wird gerade verarbeitet – bitte kurz warten.")
        if not is_model_installed("qwen3vl_4b")[0] or not is_model_installed("qwen3vl_4b_mmproj")[0]:
            raise HTTPException(status_code=409, detail="Qwen3-VL-4B Szenen-KI ist noch nicht installiert.")
        if not find_llama_mtmd_cli():
            raise HTTPException(status_code=409, detail="llama-mtmd-cli wurde nicht gefunden.")

        work_dir, hero_ref = self._ensure_hero_ref_for_job(job)
        residual_hint = str((job.prep or {}).get("residual_hue_summary", "none"))
        temp = 0.22 if job.scene_spec is not None else 0.0
        fresh_spec = analyze_scene_vlm(
            image_path=hero_ref,
            work_dir=work_dir,
            residual_hint=residual_hint,
            temperature=temp,
        )
        spec_dict = fresh_spec.to_dict()

        with self._lock:
            job.scene_spec = spec_dict
            self._save_collections_locked()

        self._broadcast("jobs", self.list_jobs())
        return job.to_dict()

    def refine_zones(
        self,
        job_id: str,
        scene_spec_dict: dict[str, Any],
        modified_indices: list[int],
        directive: str = "",
    ) -> dict[str, Any]:
        """Translate shorthand user zone edits or a style directive into colorist English via Qwen3-VL-4B."""
        job = self.get_job(job_id)
        if not is_model_installed("qwen3vl_4b")[0] or not is_model_installed("qwen3vl_4b_mmproj")[0]:
            raise HTTPException(status_code=409, detail="Qwen3-VL-4B Szenen-KI ist noch nicht installiert.")
        if not find_llama_mtmd_cli():
            raise HTTPException(status_code=409, detail="llama-mtmd-cli wurde nicht gefunden.")

        work_dir, hero_ref = self._ensure_hero_ref_for_job(job)
        return refine_zones_vlm(
            image_path=hero_ref,
            scene_spec_dict=scene_spec_dict,
            modified_indices=modified_indices,
            work_dir=work_dir,
            directive=directive,
        )

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Auftrag nicht gefunden.")
            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()
            if job.status == "queued":
                job.active_run_settings = None
                job.eta_seconds = None
                job.eta_updated_at = None
                if job.outputs:
                    job.status = "completed"
                    job.progress = 100.0
                    job.message = f"Lauf abgebrochen ({len(job.outputs)} Versionen erhalten)"
                else:
                    job.status = "cancelled"
                    job.message = "Abgebrochen"
        self._broadcast("jobs", self.list_jobs())
        return job.to_dict()

    def delete_output_version(self, job_id: str, output_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Eingabe-Video nicht gefunden.")
            target = next((o for o in job.outputs if o.get("output_id") == output_id), None)
            if target is None:
                raise HTTPException(status_code=404, detail="Output-Version nicht gefunden.")

            job.outputs = [o for o in job.outputs if o.get("output_id") != output_id]
            out_dir_resolved = Path(job.output_dir).resolve()
            for p_key in ("output_1x_path", "output_2x_path", "diagnostic_path", "poster_1x_path"):
                p_str = target.get(p_key)
                if p_str:
                    p_obj = Path(p_str).resolve()
                    is_managed_take_file = (
                        p_obj.parent == out_dir_resolved and bool(re.search(r"_v\d+_", p_obj.name))
                    )
                    if p_obj.is_file() and is_managed_take_file:
                        try:
                            p_obj.unlink()
                        except OSError:
                            pass
                    # Also remove companion *_metrics.json so deleted takes never re-hydrate or leave clutter
                    if p_key == "poster_1x_path" and p_obj.name.endswith("_poster.jpg"):
                        m_json = p_obj.with_name(p_obj.name[: -len("_poster.jpg")] + "_metrics.json")
                        if m_json.is_file() and m_json.parent == out_dir_resolved and bool(re.search(r"_v\d+_", m_json.name)):
                            try:
                                m_json.unlink()
                            except OSError:
                                pass

            if job.outputs:
                job.latest_output_id = job.outputs[-1]["output_id"]
                job.variants = job.outputs[-1:]
                if job.status not in {"running", "queued"}:
                    job.status = "completed"
                    job.message = f"{len(job.outputs)} Version(en) verfügbar ✓"
            else:
                job.latest_output_id = None
                job.variants = []
                if job.status not in {"running", "queued"}:
                    job.status = "idle"
                    job.progress = 0.0
                    job.message = "Bereit für neue Video-Restaurierung"

            self._save_collections_locked()

        self._broadcast("jobs", self.list_jobs())
        return job.to_dict()

    def clear_job_error(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Auftrag nicht gefunden.")
            job.error = ""
            if job.outputs and job.status == "completed":
                job.message = f"{len(job.outputs)} Version(en) verfügbar ✓"
        self._broadcast("jobs", self.list_jobs())
        return job.to_dict()

    def delete_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            if job.status == "running":
                ev = self._cancel_events.get(job_id)
                if ev:
                    ev.set()
            self._jobs.pop(job_id, None)
            if job_id in self._job_order:
                self._job_order.remove(job_id)
            self._save_collections_locked()
        self._broadcast("jobs", self.list_jobs())

    def _resolve_output_entry(
        self,
        job: VideoRestorationJob,
        output_id: str | None = None,
        variant_index: int = 0,
    ) -> dict[str, Any]:
        if output_id:
            found = next((o for o in job.outputs if o.get("output_id") == output_id), None)
            if found is not None:
                return found
        if job.outputs:
            idx = min(max(variant_index, 0), len(job.outputs) - 1)
            return job.outputs[idx]
        if job.variants:
            idx = min(max(variant_index, 0), len(job.variants) - 1)
            return job.variants[idx]
        raise HTTPException(status_code=400, detail="Noch keine restaurierte Video-Fassung vorhanden.")

    def _queue_loop(self) -> None:
        while True:
            self._wake_event.wait(timeout=1.0)
            next_job: VideoRestorationJob | None = None
            cancel_ev: threading.Event | None = None

            with self._lock:
                for jid in self._job_order:
                    cand = self._jobs.get(jid)
                    if cand and cand.status == "queued":
                        next_job = cand
                        cancel_ev = self._cancel_events.get(jid) or threading.Event()
                        self._cancel_events[jid] = cancel_ev
                        cand.status = "running"
                        cand.started_at = time.time()
                        cand.finished_at = None
                        cand.error = ""
                        prof = self.calibrator.get_profile()
                        cand.eta_seconds = estimate_run_seconds(
                            prof,
                            cand.active_run_settings or cand.settings,
                            frame_count=cand.frame_count or 48,
                            fps=cand.fps or 24.0,
                            has_cached_scene_spec=bool(cand.scene_spec),
                        )
                        cand.eta_updated_at = cand.started_at
                        cand.message = f"Starte Video-Fassung #{cand.next_version_num} …"
                        break
                if next_job is None:
                    self._wake_event.clear()
                else:
                    self._recompute_queue_etas_locked()

            if next_job is None:
                continue

            self._broadcast("jobs", self.list_jobs())
            self._execute_job(next_job, cancel_ev or threading.Event())

    def _execute_job(self, job: VideoRestorationJob, cancel_ev: threading.Event) -> None:
        with self._lock:
            cfg = dict(job.active_run_settings or job.settings)
            base_ver_num = job.next_version_num
            had_cached_scene = bool(job.scene_spec)
            job_fc = job.frame_count or 48
            job_fps = job.fps or 24.0

        is_custom_recolor = bool(cfg.pop("_custom_recolor", False))
        custom_spec_dict = cfg.pop("_custom_scene_spec", None) or (job.scene_spec if is_custom_recolor else None)
        custom_spec: SceneSpec | None = None

        if is_custom_recolor and custom_spec_dict:
            sd = custom_spec_dict
            custom_spec = SceneSpec(
                era_and_setting=str(sd.get("era_and_setting", "historical archival film")),
                lighting_and_weather=str(sd.get("lighting_and_weather", "natural daylight")),
                zones=[ZoneColor(**z) for z in sd.get("zones", [])],
                achromatic_zones=[ZoneColor(**a) for a in sd.get("achromatic_zones", [])],
                variants=[
                    VariantPalette(
                        name=v["name"],
                        slug=v["slug"],
                        hero_overrides=[ZoneColor(**o) for o in v.get("hero_overrides", [])],
                    )
                    for v in sd.get("variants", [])
                ],
                raw_vlm_stats=sd.get("raw_vlm_stats", {}),
            )

        backend = str(cfg.get("backend", "flux3"))
        quant = str(cfg.get("quant", "q6"))
        seed = int(cfg.get("seed", 42))
        chroma_gain = float(cfg.get("chroma_gain", 1.10 if backend == "flux3" else 1.0))
        allow_albedo = bool(cfg.get("allow_albedo_shift", False))
        use_pup = bool(cfg.get("use_pup", True))
        keep_border = bool(cfg.get("keep_border", False))
        preserve_audio = bool(cfg.get("preserve_audio", True))
        upscale = cfg.get("upscale")
        stabilization = str(cfg.get("stabilization", "off") or "off")
        target_fps_raw = cfg.get("target_fps")
        target_fps = float(target_fps_raw) if target_fps_raw is not None else None
        roi_cfg = cfg.get("roi")
        preview_mode = bool(cfg.get("preview_mode", False)) or bool(roi_cfg)
        keyframe_interval = int(cfg.get("keyframe_interval", 24))
        scene_detect = bool(cfg.get("scene_detect", True))
        deflicker = bool(cfg.get("deflicker", True))
        temporal_denoise = bool(cfg.get("temporal_denoise", True))
        deinterlace = bool(cfg.get("deinterlace", False))
        trim_start = float(cfg.get("trim_start") or 0.0)
        trim_end = float(cfg["trim_end"]) if cfg.get("trim_end") is not None else None
        force_refresh = bool(cfg.get("force_refresh", False))
        run_label = str(cfg.get("run_label", "")).strip()

        cg_tag = f"cg{int(round(chroma_gain * 100))}"
        alb_tag = "_alb" if allow_albedo else ""
        kf_tag = f"kf{keyframe_interval}"
        st_tag = f"_st{stabilization[0]}" if stabilization.lower() != "off" else ""
        pv_tag = "_prev" if preview_mode else ""
        z_tag = f"_z{uuid.uuid4().hex[:4]}" if is_custom_recolor else ""
        run_tag = f"v{base_ver_num}_{backend}_s{seed}_{cg_tag}{alb_tag}_{kf_tag}{st_tag}{pv_tag}{z_tag}"

        last_broadcast = 0.0
        cur_stage_tracker = {"code": "", "t0": time.time()}

        def _on_progress(stage_code: str, pct: float, msg: str) -> None:
            nonlocal last_broadcast
            now_wall = time.time()
            prev_stage = cur_stage_tracker["code"]
            if stage_code != prev_stage:
                cur_stage_tracker["code"] = stage_code
                cur_stage_tracker["t0"] = now_wall

            prof = self.calibrator.get_profile()
            rem_eta = estimate_remaining_live_seconds(
                profile=prof,
                settings=cfg,
                frame_count=job_fc,
                fps=job_fps,
                has_cached_scene_spec=had_cached_scene or is_custom_recolor,
                stage_code=stage_code,
                message=msg,
                stage_started_at=cur_stage_tracker["t0"],
                now=now_wall,
            )
            with self._lock:
                job.stage_code = stage_code
                job.progress = pct
                job.message = msg
                job.eta_seconds = rem_eta
                job.eta_updated_at = now_wall
                self._recompute_queue_etas_locked()
            now = time.perf_counter()
            if (now - last_broadcast) >= 0.25 or pct >= 99.9 or stage_code != prev_stage:
                last_broadcast = now
                self._broadcast("jobs", self.list_jobs())

        try:
            rep = restore_single_video(
                input_path=Path(job.input_path),
                output_dir=Path(job.output_dir),
                upscale=upscale,
                keep_border=keep_border,
                preserve_audio=preserve_audio,
                backend=backend,
                flux3_quant=quant,
                use_pup=use_pup,
                base_seed=seed,
                max_critic_rounds=int(cfg.get("max_retries", 2)),
                chroma_gain_override=chroma_gain,
                albedo_adapt=0.92 if allow_albedo else None,
                keyframe_interval=keyframe_interval,
                scene_detect=scene_detect,
                deflicker=deflicker,
                temporal_denoise=temporal_denoise,
                deinterlace=deinterlace,
                stabilization=stabilization,
                target_fps=target_fps,
                roi=roi_cfg,
                preview_mode=preview_mode,
                trim_start=trim_start,
                trim_end=trim_end,
                run_tag=run_tag,
                force_refresh=force_refresh,
                custom_scene_spec=custom_spec,
                progress_callback=_on_progress,
                cancel_event=cancel_ev,
            )

            prep_d = rep.prep
            in_path_obj = Path(job.input_path)
            v0 = rep.variants[0]
            out_meta = probe_video_metadata(Path(v0.output_1x_path))

            clean_snap_settings = {
                "backend": backend,
                "quant": quant,
                "upscale": upscale,
                "stabilization": stabilization,
                "target_fps": target_fps,
                "roi": roi_cfg,
                "preview_mode": preview_mode,
                "keep_border": keep_border,
                "preserve_audio": preserve_audio,
                "use_pup": use_pup,
                "seed": v0.seed_used,
                "chroma_gain": round(chroma_gain, 2),
                "allow_albedo_shift": allow_albedo,
                "keyframe_interval": keyframe_interval,
                "scene_detect": scene_detect,
                "deflicker": deflicker,
                "temporal_denoise": temporal_denoise,
                "deinterlace": deinterlace,
                "trim_start": trim_start,
                "trim_end": trim_end,
                "force_refresh": False,
                "max_retries": int(cfg.get("max_retries", 2)),
                "run_label": run_label,
            }

            new_outputs: list[dict[str, Any]] = []
            with self._lock:
                for v in rep.variants:
                    ver_num = job.next_version_num
                    job.next_version_num += 1
                    vd = asdict(v)
                    oid = f"vout_{uuid.uuid4().hex[:10]}"
                    lbl = _build_output_label(
                        version_num=ver_num,
                        backend=backend,
                        quant=quant,
                        is_custom_zones=is_custom_recolor,
                        custom_note=run_label,
                        upscale=v.upscale_mode,
                        target_fps=v.target_fps,
                        stabilization=v.stabilization_mode,
                        is_preview=v.is_preview,
                    )
                    out_entry = self._refresh_output_urls(
                        {
                            "output_id": oid,
                            "version_num": ver_num,
                            "created_at": time.time(),
                            "label": lbl,
                            "is_custom_zones": is_custom_recolor,
                            "wall_seconds": rep.total_wall_seconds,
                            "settings": dict(clean_snap_settings, seed=v.seed_used),
                            "width": out_meta.width,
                            "height": out_meta.height,
                            "scene_spec": rep.scene_spec,
                            **vd,
                        },
                        in_path_obj,
                    )
                    job.outputs.append(out_entry)
                    new_outputs.append(out_entry)

                latest_o = new_outputs[-1]
                job.status = "completed"
                job.stage_code = "completed"
                job.progress = 100.0
                job.active_run_settings = None
                job.eta_seconds = None
                job.eta_updated_at = None
                job.message = (
                    f"Fassung #{latest_o['version_num']} fertig in {rep.total_wall_seconds:.0f}s "
                    f"({len(job.outputs)} gesamt) ✓"
                )
                job.finished_at = time.time()
                job.raw_input_url = job.raw_input_url or register_media(in_path_obj)
                job.input_url = latest_o.get("aligned_input_url") or job.raw_input_url
                job.mastered_gray_url = latest_o.get("mastered_gray_url")
                job.prep = prep_d
                if not is_custom_recolor or job.scene_spec is None:
                    job.scene_spec = rep.scene_spec
                job.latest_output_id = latest_o["output_id"]
                job.variants = new_outputs
                self._recompute_queue_etas_locked()
                self._save_collections_locked()

            updated_prof = self.calibrator.record_completed_report(
                rep.to_dict(),
                had_cached_scene=had_cached_scene or is_custom_recolor,
            )
            self._broadcast("timing", updated_prof)

        except JobCancelledError:
            with self._lock:
                job.active_run_settings = None
                job.eta_seconds = None
                job.eta_updated_at = None
                if job.outputs:
                    job.status = "completed"
                    job.progress = 100.0
                    job.message = f"Lauf abgebrochen ({len(job.outputs)} Versionen erhalten)"
                else:
                    job.status = "cancelled"
                    job.message = "Abgebrochen"
                job.finished_at = time.time()
        except Exception as exc:
            print(f"[RestoreVideo] Job {job.id} ({job.filename}) FAILED: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)
            with self._lock:
                job.active_run_settings = None
                job.eta_seconds = None
                job.eta_updated_at = None
                job.error = str(exc)
                if job.outputs:
                    job.status = "completed"
                    job.progress = 100.0
                    job.message = f"Letzter Lauf fehlgeschlagen: {str(exc)[:110]}"
                else:
                    job.status = "error"
                    job.message = f"Fehler: {str(exc)[:140]}"
                job.finished_at = time.time()

        self._broadcast("jobs", self.list_jobs())


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------
def create_app() -> FastAPI:
    api = FastAPI(title="RestoreVideo Studio Engine", version="0.2.1")
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    studio = StudioEngine()
    api.state.studio = studio

    @api.get("/api/health")
    def health() -> dict[str, object]:
        return {"ok": True, "version": "0.2.1"}

    @api.get("/api/system")
    def system_status() -> dict[str, object]:
        sd_p = find_sd_cli()
        ll_p = find_llama_mtmd_cli()
        esr_f = find_realesrgan_cli()
        rife_f = find_rife_cli()
        d = collect_system_info(
            sd_p,
            ll_p,
            esr_f[0] if esr_f else None,
            rife_f[0] if rife_f else None,
        ).to_dict()
        d["timing_profile"] = studio.calibrator.get_profile_dict()
        return d

    @api.get("/api/models")
    def models_status() -> dict[str, object]:
        data = list_models_status()
        data["download"] = studio.downloader.get_state()
        return data

    @api.post("/api/models/download")
    def models_download(req: DownloadRequest) -> dict[str, object]:
        try:
            return studio.downloader.start_download(keys=req.keys, pack=req.pack)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/models/cancel")
    def models_cancel() -> dict[str, object]:
        return studio.downloader.cancel()

    @api.delete("/api/models/{model_key}")
    def models_delete(model_key: str) -> dict[str, object]:
        try:
            removed = studio.downloader.delete_model(model_key)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        status = list_models_status()
        studio._broadcast("models", status)
        return {"removed": removed, **status}

    @api.get("/api/jobs")
    def get_jobs() -> dict[str, object]:
        return {"jobs": studio.list_jobs()}

    @api.post("/api/jobs/upload")
    async def upload_jobs(
        files: list[UploadFile] = File(...),
        auto_start: bool = Form(default=False),
        settings_json: str = Form(default="{}"),
    ) -> dict[str, object]:
        try:
            settings = JobSettingsModel.model_validate_json(settings_json)
        except Exception:
            settings = JobSettingsModel()

        created: list[dict[str, Any]] = []
        for uf in files:
            orig_name = Path(uf.filename or "clip.mp4").name
            ext = Path(orig_name).suffix.lower()
            if ext not in VIDEO_EXTENSIONS:
                continue
            dest = studio.uploads_dir / f"{uuid.uuid4().hex[:8]}_{orig_name}"
            with open(dest, "wb") as out_fh:
                while True:
                    chunk = await uf.read(1024 * 1024)
                    if not chunk:
                        break
                    out_fh.write(chunk)
            job = studio.add_video_path(dest, settings=settings, auto_start=False, display_name=orig_name)
            created.append(job.to_dict())

        if not created:
            raise HTTPException(status_code=400, detail="Keine unterstützten Videodateien ausgewählt.")

        if auto_start:
            studio.enqueue_jobs([c["id"] for c in created], settings=settings)

        return {"created": created, "jobs": studio.list_jobs()}

    @api.post("/api/jobs/paths")
    def add_local_paths(req: LocalPathsRequest) -> dict[str, object]:
        collected: list[Path] = []
        for raw in req.paths:
            p = Path(raw).expanduser().resolve()
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
                collected.append(p)
            elif p.is_dir():
                collected.extend(
                    sorted(c for c in p.iterdir() if c.is_file() and c.suffix.lower() in VIDEO_EXTENSIONS)
                )

        if not collected:
            raise HTTPException(status_code=400, detail="Keine unterstützten Videodateien unter dem angegebenen Pfad gefunden.")

        created_ids: list[str] = []
        for vid_p in reversed(collected):
            job = studio.add_video_path(vid_p, settings=req.settings, auto_start=False)
            if job.id not in created_ids:
                created_ids.append(job.id)
        created_ids.reverse()

        if req.auto_start:
            studio.enqueue_jobs(created_ids, settings=req.settings)

        return {"created_ids": created_ids, "jobs": studio.list_jobs()}

    @api.post("/api/jobs/start")
    def start_jobs(req: StartJobsRequest) -> dict[str, object]:
        jobs = studio.enqueue_jobs(req.job_ids, req.settings)
        return {"jobs": jobs}

    @api.post("/api/jobs/{job_id}/recolor")
    def recolor_job(job_id: str, req: RecolorRequest) -> dict[str, object]:
        updated = studio.recolor_job(job_id, req.scene_spec, req.settings)
        return {"job": updated, "jobs": studio.list_jobs()}

    @api.post("/api/jobs/{job_id}/rescan-zones")
    def rescan_job_zones(job_id: str) -> dict[str, object]:
        updated = studio.rescan_zones(job_id)
        return {"job": updated, "jobs": studio.list_jobs()}

    @api.post("/api/jobs/{job_id}/refine-zones")
    def refine_job_zones(job_id: str, req: RefineZonesRequest) -> dict[str, object]:
        refined_spec = studio.refine_zones(
            job_id=job_id,
            scene_spec_dict=req.scene_spec,
            modified_indices=req.modified_indices,
            directive=req.directive,
        )
        return {"scene_spec": refined_spec}

    @api.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, object]:
        updated = studio.cancel_job(job_id)
        return {"job": updated, "jobs": studio.list_jobs()}

    @api.post("/api/jobs/{job_id}/clear-error")
    def clear_job_error(job_id: str) -> dict[str, object]:
        updated = studio.clear_job_error(job_id)
        return {"job": updated, "jobs": studio.list_jobs()}

    @api.delete("/api/jobs/{job_id}/outputs/{output_id}")
    def remove_output_version(job_id: str, output_id: str) -> dict[str, object]:
        updated = studio.delete_output_version(job_id, output_id)
        return {"job": updated, "jobs": studio.list_jobs()}

    @api.delete("/api/jobs/{job_id}")
    def remove_job(job_id: str) -> dict[str, object]:
        studio.delete_job(job_id)
        return {"jobs": studio.list_jobs()}

    @api.post("/api/jobs/{job_id}/export")
    def export_job(job_id: str, req: ExportRequest) -> dict[str, object]:
        job = studio.get_job(job_id)
        out_entry = studio._resolve_output_entry(job, output_id=req.output_id, variant_index=req.variant_index)
        src_str = (
            out_entry.get("output_2x_path")
            if req.resolution == "2x" and out_entry.get("output_2x_path")
            else out_entry.get("output_1x_path")
        )
        if not src_str or not Path(src_str).is_file():
            raise HTTPException(status_code=404, detail="Ausgabedatei nicht gefunden.")

        src = Path(src_str)
        base_vids = Path.home() / ("Videos" if IS_WINDOWS else "Movies")
        dest_dir = (
            Path(req.destination_dir).expanduser().resolve()
            if req.destination_dir
            else (base_vids / "RestoreVideo" / "Exports")
        )
        dest_dir.mkdir(parents=True, exist_ok=True)
        clean_stem = Path(job.filename).stem.replace(" (Beispiel)", "")
        v_num = out_entry.get("version_num", 1)
        backend_tag = out_entry.get("backend", "flux3")
        seed_tag = out_entry.get("seed_used", 42)
        up_mode = out_entry.get("upscale_mode") or ("2x" if (req.resolution == "2x" and out_entry.get("output_2x_path")) else "1x")
        fps_tag = f"_{int(round(float(out_entry.get('fps'))))}fps" if out_entry.get("target_fps") else ""
        prev_tag = "_preview" if out_entry.get("is_preview") else ""
        dest_path = dest_dir / f"{clean_stem}_v{v_num}_{backend_tag}_s{seed_tag}_{up_mode}{fps_tag}{prev_tag}.mp4"
        shutil.copy2(src, dest_path)
        if req.reveal:
            reveal_in_file_manager(dest_path)
        return {"exported_path": str(dest_path)}

    @api.post("/api/system/reveal")
    def reveal_target(req: RevealRequest) -> dict[str, object]:
        if req.target == "models":
            p = get_models_dir()
            reveal_in_file_manager(p)
            return {"revealed": str(p)}
        if req.target == "outputs":
            p = studio.outputs_dir
            reveal_in_file_manager(p)
            return {"revealed": str(p)}
        if req.target == "job_output" and req.job_id:
            job = studio.get_job(req.job_id)
            out_entry = studio._resolve_output_entry(job, output_id=req.output_id, variant_index=req.variant_index)
            src_str = (
                out_entry.get("output_2x_path")
                if req.resolution == "2x" and out_entry.get("output_2x_path")
                else out_entry.get("output_1x_path")
            )
            if src_str and Path(src_str).is_file():
                reveal_in_file_manager(Path(src_str))
                return {"revealed": src_str}
        raise HTTPException(status_code=400, detail="Ziel konnte nicht geöffnet werden.")

    @api.get("/api/media/{token}")
    def serve_media(
        token: str,
        download: bool = Query(default=False),
        filename: str | None = Query(default=None),
    ) -> FileResponse:
        path = resolve_media_token(token)
        if download:
            dl_name = filename or path.name
            return FileResponse(path, filename=dl_name, media_type="application/octet-stream")
        mime, _ = mimetypes.guess_type(str(path))
        if path.suffix.lower() == ".mp4":
            mime = "video/mp4"
        return FileResponse(path, media_type=mime)

    @api.get("/api/events")
    async def sse_events() -> StreamingResponse:
        sub_q = studio.subscribe()

        async def _gen():
            try:
                init_payload = {
                    "type": "init",
                    "data": {
                        "jobs": studio.list_jobs(),
                        "models": list_models_status(),
                        "download": studio.downloader.get_state(),
                        "timing_profile": studio.calibrator.get_profile_dict(),
                    },
                    "ts": time.time(),
                }
                yield f"data: {json.dumps(init_payload, ensure_ascii=False)}\n\n"

                while True:
                    try:
                        msg = await asyncio.to_thread(sub_q.get, True, 12.0)
                        yield f"data: {json.dumps(msg, ensure_ascii=False)}\n\n"
                    except queue.Empty:
                        yield ": keepalive\n\n"
            finally:
                studio.unsubscribe(sub_q)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    dist_candidates = [
        Path(os.environ.get("RESTOREVIDEO_UI_DIST", "")) if os.environ.get("RESTOREVIDEO_UI_DIST") else None,
        get_workspace_root() / "desktop-ui" / "dist",
        Path(__file__).resolve().parent / "ui_dist",
    ]
    for cand in dist_candidates:
        if cand and cand.is_dir() and (cand / "index.html").is_file():
            api.mount("/", StaticFiles(directory=str(cand), html=True), name="ui")
            break

    return api


def main() -> None:
    parser = argparse.ArgumentParser(description="Start RestoreVideo Studio local backend / UI server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    parser.add_argument("--port", type=int, default=int(os.environ.get("RESTOREVIDEO_PORT", "8430")), help="Bind port.")
    parser.add_argument("--open-browser", action="store_true", help="Open UI in default web browser.")
    args = parser.parse_args()

    if args.open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(f"http://{args.host}:{args.port}")).start()

    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
