"""Streaming HuggingFace Model Download Helper with byte progress, resume, speed/ETA, and cancellation."""

from __future__ import annotations

import os
import shutil
import stat
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from restorevideo.models import (
    MODEL_SPECS,
    PACK_DEFINITIONS,
    free_disk_gb,
    get_model_target_path,
    is_model_installed,
)
from restorevideo.platform_paths import EXE_SUFFIX, IS_WINDOWS, get_bin_dir, get_models_dir


@dataclass
class DownloadProgressState:
    active: bool = False
    status: str = "idle"  # idle | downloading | completed | cancelled | error
    current_key: str = ""
    current_name: str = ""
    queue_keys: list[str] | None = None
    completed_keys: list[str] | None = None
    file_index: int = 0
    file_total: int = 0
    downloaded_bytes: int = 0
    total_bytes: int = 0
    percent: float = 0.0
    speed_mbps: float = 0.0
    eta_seconds: float | None = None
    error: str = ""

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["queue_keys"] = self.queue_keys or []
        d["completed_keys"] = self.completed_keys or []
        return d


class ModelDownloadManager:
    """Thread-safe background model downloader for single models and curated model packs."""

    def __init__(self, on_update: Callable[[dict[str, object]], None] | None = None) -> None:
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._state = DownloadProgressState(queue_keys=[], completed_keys=[])
        self._on_update = on_update

    def get_state(self) -> dict[str, object]:
        with self._lock:
            return self._state.to_dict()

    def _emit(self) -> None:
        if self._on_update is not None:
            try:
                self._on_update(self.get_state())
            except Exception:
                pass

    def start_download(self, keys: list[str] | None = None, pack: str | None = None) -> dict[str, object]:
        target_keys: list[str] = []
        if pack:
            if pack not in PACK_DEFINITIONS:
                raise ValueError(f"Unbekanntes Modell-Paket: {pack}")
            target_keys.extend(list(PACK_DEFINITIONS[pack]["keys"]))  # type: ignore[arg-type]
        if keys:
            for k in keys:
                if k not in MODEL_SPECS:
                    raise ValueError(f"Unbekanntes Modell: {k}")
                if k not in target_keys:
                    target_keys.append(k)

        missing = [k for k in target_keys if not is_model_installed(k)[0]]
        if not missing:
            with self._lock:
                self._state = DownloadProgressState(
                    active=False,
                    status="completed",
                    queue_keys=[],
                    completed_keys=target_keys,
                    percent=100.0,
                )
            self._emit()
            return self.get_state()

        needed_gb = sum(MODEL_SPECS[k].approx_gb for k in missing)
        avail_gb = free_disk_gb()
        if avail_gb - needed_gb < 1.8:
            raise RuntimeError(
                f"Nicht genügend freier Speicherplatz: {needed_gb:.2f} GB benötigt, aber nur {avail_gb:.2f} GB verfügbar."
            )

        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                cur_q = self._state.queue_keys or []
                for k in missing:
                    if k not in cur_q and k != self._state.current_key:
                        cur_q.append(k)
                        self._state.file_total += 1
                self._state.queue_keys = cur_q
                return self._state.to_dict()

            self._cancel_event.clear()
            self._state = DownloadProgressState(
                active=True,
                status="downloading",
                queue_keys=list(missing),
                completed_keys=[],
                file_index=0,
                file_total=len(missing),
            )
            self._worker = threading.Thread(target=self._run_loop, daemon=True)
            self._worker.start()

        self._emit()
        return self.get_state()

    def cancel(self) -> dict[str, object]:
        self._cancel_event.set()
        return self.get_state()

    def delete_model(self, key: str) -> bool:
        if key not in MODEL_SPECS:
            raise KeyError(f"Unbekanntes Modell: {key}")
        with self._lock:
            if self._state.active and self._state.current_key == key:
                raise RuntimeError("Modell wird gerade heruntergeladen – bitte zuerst abbrechen.")

        spec = MODEL_SPECS[key]
        if spec.install_kind in ("realesrgan_zip", "rife_zip"):
            sub = "realesrgan" if spec.install_kind == "realesrgan_zip" else "rife"
            target_dir = get_bin_dir() / sub
            if target_dir.is_dir():
                shutil.rmtree(target_dir, ignore_errors=True)
                return True
            return False

        target = get_model_target_path(key)
        part = target.with_suffix(target.suffix + ".part")
        removed = False
        for p in (target, part):
            if p.is_symlink() or p.exists():
                p.unlink()
                removed = True
        return removed

    def _run_loop(self) -> None:
        models_dir = get_models_dir()
        models_dir.mkdir(parents=True, exist_ok=True)

        while True:
            with self._lock:
                q = self._state.queue_keys or []
                if not q or self._cancel_event.is_set():
                    break
                key = q.pop(0)
                spec = MODEL_SPECS[key]
                self._state.current_key = key
                self._state.current_name = spec.display_name or spec.filename
                self._state.file_index += 1
                self._state.downloaded_bytes = 0
                self._state.total_bytes = int(spec.approx_gb * 1e9)
                self._state.percent = 0.0
                self._state.speed_mbps = 0.0
                self._state.eta_seconds = None
            self._emit()

            try:
                self._download_single_key(key)
                with self._lock:
                    comp = self._state.completed_keys or []
                    comp.append(key)
                    self._state.completed_keys = comp
                self._emit()
            except InterruptedError:
                with self._lock:
                    self._state.active = False
                    self._state.status = "cancelled"
                    self._state.speed_mbps = 0.0
                    self._state.eta_seconds = None
                self._emit()
                return
            except Exception as exc:
                with self._lock:
                    self._state.active = False
                    self._state.status = "error"
                    self._state.error = str(exc)
                    self._state.speed_mbps = 0.0
                    self._state.eta_seconds = None
                self._emit()
                return

        with self._lock:
            cancelled = self._cancel_event.is_set()
            self._state.active = False
            self._state.status = "cancelled" if cancelled else "completed"
            self._state.current_key = ""
            self._state.current_name = ""
            if not cancelled:
                self._state.percent = 100.0
            self._state.speed_mbps = 0.0
            self._state.eta_seconds = None
        self._emit()

    def _download_single_key(self, key: str) -> Path:
        spec = MODEL_SPECS[key]
        installed, existing, _ = is_model_installed(key)
        if installed and existing is not None:
            return existing

        if spec.install_kind in ("realesrgan_zip", "rife_zip"):
            return self._download_and_extract_runtime_zip(key)

        target = get_model_target_path(key)
        part_path = target.with_suffix(target.suffix + ".part")
        quoted_file = "/".join(urllib.parse.quote(seg, safe="") for seg in spec.hf_filename.split("/"))
        url = f"https://huggingface.co/{spec.repo_id}/resolve/main/{quoted_file}?download=true"
        self._stream_download_file(url, part_path, approx_bytes=int(spec.approx_gb * 1e9))

        if target.is_symlink() or target.exists():
            target.unlink()
        part_path.replace(target)
        return target.resolve()

    def _stream_download_file(self, url: str, part_path: Path, approx_bytes: int) -> None:
        part_path.parent.mkdir(parents=True, exist_ok=True)
        resume_bytes = part_path.stat().st_size if part_path.is_file() else 0

        headers = {"User-Agent": "RestoreVideoStudio/0.2"}
        hf_token = os.environ.get("HF_TOKEN")
        if hf_token and "huggingface.co" in url:
            headers["Authorization"] = f"Bearer {hf_token}"
        if resume_bytes > 0:
            headers["Range"] = f"bytes={resume_bytes}-"

        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp:
            status_code = getattr(resp, "status", 200)
            content_len = int(resp.headers.get("Content-Length") or 0)
            if status_code == 206 and resume_bytes > 0:
                total_bytes = resume_bytes + content_len
                mode = "ab"
                downloaded = resume_bytes
            else:
                total_bytes = content_len or approx_bytes
                mode = "wb"
                downloaded = 0

            t_window = time.perf_counter()
            bytes_window = 0
            speed_ema = 0.0

            with open(part_path, mode) as fh:
                while True:
                    if self._cancel_event.is_set():
                        raise InterruptedError("Download vom Nutzer abgebrochen.")
                    chunk = resp.read(1024 * 512)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    bytes_window += len(chunk)

                    now = time.perf_counter()
                    dt = now - t_window
                    if dt >= 0.25:
                        inst_mbps = (bytes_window / (1024 * 1024)) / max(dt, 1e-6)
                        speed_ema = inst_mbps if speed_ema <= 0.01 else (0.35 * inst_mbps + 0.65 * speed_ema)
                        rem = max(0, total_bytes - downloaded)
                        eta = (rem / (1024 * 1024)) / speed_ema if speed_ema > 0.05 else None
                        pct = min(99.9, (downloaded / max(total_bytes, 1)) * 100.0)

                        with self._lock:
                            self._state.downloaded_bytes = downloaded
                            self._state.total_bytes = total_bytes
                            self._state.percent = round(pct, 1)
                            self._state.speed_mbps = round(speed_ema, 2)
                            self._state.eta_seconds = round(eta, 1) if eta is not None else None
                        self._emit()
                        t_window = now
                        bytes_window = 0

    def _download_and_extract_runtime_zip(self, key: str) -> Path:
        """Download official RealESRGAN or RIFE ncnn-vulkan zip and unpack only the lean required files."""
        spec = MODEL_SPECS[key]
        if not spec.direct_url:
            raise RuntimeError(f"Keine Download-URL für {key} hinterlegt.")

        sub = "realesrgan" if spec.install_kind == "realesrgan_zip" else "rife"
        dest_dir = (get_bin_dir() / sub).resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)
        zip_part = dest_dir / f".{key}.zip.part"

        self._stream_download_file(spec.direct_url, zip_part, approx_bytes=int(spec.approx_gb * 1e9))

        try:
            with zipfile.ZipFile(zip_part) as zf:
                names = [n for n in zf.namelist() if not n.endswith("/")]
                # Detect if zip has a single top-level wrapper folder
                top_dirs = {Path(n).parts[0] for n in names if len(Path(n).parts) > 1}
                strip_top = len(top_dirs) == 1 and all(len(Path(n).parts) > 1 for n in names)

                for member in names:
                    parts = Path(member).parts
                    rel = Path(*parts[1:]) if strip_top else Path(member)
                    if spec.install_kind == "realesrgan_zip":
                        if rel.suffix.lower() in {".jpg", ".jpeg", ".mp4", ".md"}:
                            continue
                        keep = True
                    else:
                        # Keep only the executable, runtime DLLs, and lean rife-v4.6 model folder (~18 MB total)
                        keep = (
                            rel.name in (f"rife-ncnn-vulkan{EXE_SUFFIX}", "vcomp140.dll", "vcomp140d.dll")
                            or (len(rel.parts) >= 2 and rel.parts[0] == "rife-v4.6")
                        )
                    if not keep:
                        continue
                    dst = (dest_dir / rel).resolve()
                    if not str(dst).startswith(str(dest_dir)):
                        continue
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member) as src_f, open(dst, "wb") as out_f:
                        shutil.copyfileobj(src_f, out_f)
                    if not IS_WINDOWS and dst.name in ("realesrgan-ncnn-vulkan", "rife-ncnn-vulkan"):
                        dst.chmod(dst.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        finally:
            try:
                zip_part.unlink()
            except OSError:
                pass

        installed, resolved, _ = is_model_installed(key)
        if not installed or resolved is None:
            raise RuntimeError(f"Entpackte Laufzeitdateien für {key} wurden in {dest_dir} nicht gefunden.")
        return resolved
