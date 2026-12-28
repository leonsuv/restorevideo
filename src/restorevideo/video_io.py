"""Cross-platform FFmpeg & OpenCV video probing, frame decoding, audio muxing, and H.264/HEVC encoding."""

from __future__ import annotations

import re
import subprocess
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from restorevideo.models import JobCancelledError
from restorevideo.platform_paths import IS_WINDOWS, find_ffmpeg

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".wmv", ".mpg", ".mpeg", ".ts"}


@dataclass
class VideoMetadata:
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    has_audio: bool
    codec_name: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _creationflags() -> int:
    return subprocess.CREATE_NO_WINDOW if IS_WINDOWS and hasattr(subprocess, "CREATE_NO_WINDOW") else 0


def resolve_ffmpeg() -> Path:
    found = find_ffmpeg()
    if found:
        return found
    raise FileNotFoundError(
        "FFmpeg wurde nicht gefunden. Installiere `imageio-ffmpeg` (via `uv sync`) oder FFmpeg im System-PATH."
    )


def probe_video_metadata(video_path: Path) -> VideoMetadata:
    """Probe dimensions, FPS, frame count, duration, codec, and audio stream presence reliably."""
    video_path = video_path.resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Videodatei nicht gefunden: {video_path}")

    width = 0
    height = 0
    fps = 24.0
    frame_count = 0
    duration_sec = 0.0
    has_audio = False
    codec_name = ""

    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
        cap_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if 1.0 <= cap_fps <= 240.0:
            fps = cap_fps
        frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        if frame_count > 0 and fps > 0:
            duration_sec = frame_count / fps
        cap.release()

    # Use ffmpeg -i stderr inspection for rock-solid audio detection, codec, and exact duration fallback
    ffmpeg = find_ffmpeg()
    if ffmpeg is not None:
        try:
            proc = subprocess.run(
                [str(ffmpeg), "-hide_banner", "-i", str(video_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=12,
                check=False,
                creationflags=_creationflags(),
            )
            info = proc.stderr or ""
            if re.search(r"Stream\s+#\d+:\d+.*?:\s+Audio:", info):
                has_audio = True
            m_v = re.search(r"Stream\s+#\d+:\d+.*?:\s+Video:\s+([a-zA-Z0-9_]+)", info)
            if m_v:
                codec_name = m_v.group(1).lower()
            m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", info)
            if m_dur:
                ff_dur = int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))
                if ff_dur > 0 and (duration_sec <= 0 or abs(ff_dur - duration_sec) > 0.5):
                    duration_sec = ff_dur
            if width == 0 or height == 0:
                m_dim = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})", info)
                if m_dim:
                    width, height = int(m_dim.group(1)), int(m_dim.group(2))
            if frame_count <= 0 and duration_sec > 0 and fps > 0:
                frame_count = max(1, int(round(duration_sec * fps)))
        except Exception:
            pass

    if width <= 0 or height <= 0:
        raise ValueError(f"Ungültige oder nicht lesbare Videodatei: {video_path.name}")

    if frame_count <= 0:
        frame_count = max(1, int(round(max(duration_sec, 0.1) * fps)))
    if duration_sec <= 0:
        duration_sec = frame_count / max(fps, 1.0)

    return VideoMetadata(
        width=width,
        height=height,
        fps=round(fps, 4),
        frame_count=frame_count,
        duration_sec=round(duration_sec, 3),
        has_audio=has_audio,
        codec_name=codec_name,
    )


def extract_poster_frame(video_path: Path, out_jpg_path: Path, fraction: float = 0.15) -> Path:
    """Extract a crisp representative poster thumbnail frame (at ~15% duration) for the catalog."""
    out_jpg_path.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Video konnte nicht geöffnet werden: {video_path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target_idx = int(total * fraction) if total > 4 else 0
        if target_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, bgr = cap.read()
        if not ok or bgr is None:
            raise ValueError(f"Konnte keinen Frame aus {video_path.name} lesen.")
        cv2.imwrite(str(out_jpg_path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return out_jpg_path
    finally:
        cap.release()


def decode_video_frames_rgb(
    video_path: Path,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    deinterlace: bool = False,
    max_frames: int = 3600,
    cancel_event: threading.Event | None = None,
) -> tuple[list[np.ndarray], VideoMetadata]:
    """Decode video frames as RGB uint8 list (using FFmpeg yadif when deinterlacing, or fast FFmpeg/OpenCV)."""
    meta = probe_video_metadata(video_path)
    s0 = max(0.0, float(start_sec or 0.0))
    s1 = float(end_sec) if (end_sec is not None and end_sec > s0 + 0.04) else None

    ffmpeg = find_ffmpeg()
    if deinterlace and ffmpeg is not None:
        # Decode exact deinterlaced RGB24 raw stream via FFmpeg yadif filter
        cmd = [str(ffmpeg), "-hide_banner", "-loglevel", "error"]
        if s0 > 0.0:
            cmd.extend(["-ss", f"{s0:.3f}"])
        cmd.extend(["-i", str(video_path)])
        if s1 is not None:
            cmd.extend(["-t", f"{max(0.05, s1 - s0):.3f}"])
        cmd.extend(["-vf", "yadif=mode=0:parity=-1:deint=0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=_creationflags(),
        )
        frame_bytes = meta.width * meta.height * 3
        frames: list[np.ndarray] = []
        assert proc.stdout is not None
        try:
            while len(frames) < max_frames:
                if cancel_event is not None and cancel_event.is_set():
                    proc.kill()
                    raise JobCancelledError("Restaurierung wurde abgebrochen.")
                raw = proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                arr = np.frombuffer(raw, dtype=np.uint8).reshape((meta.height, meta.width, 3)).copy()
                frames.append(arr)
        finally:
            proc.stdout.close()
            proc.wait(timeout=15)

        if frames:
            actual_meta = VideoMetadata(
                width=frames[0].shape[1],
                height=frames[0].shape[0],
                fps=meta.fps,
                frame_count=len(frames),
                duration_sec=round(len(frames) / max(meta.fps, 1.0), 3),
                has_audio=meta.has_audio,
                codec_name=meta.codec_name,
            )
            return frames, actual_meta

    # Fast OpenCV sequential decode
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Konnte Video nicht dekodieren: {video_path}")
    frames_out: list[np.ndarray] = []
    try:
        start_idx = int(round(s0 * meta.fps)) if s0 > 0 else 0
        end_idx = int(round(s1 * meta.fps)) if s1 is not None else None
        if start_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
        cur_idx = start_idx
        while len(frames_out) < max_frames:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Restaurierung wurde abgebrochen.")
            if end_idx is not None and cur_idx >= end_idx:
                break
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            frames_out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cur_idx += 1
    finally:
        cap.release()

    if not frames_out:
        raise ValueError(f"Keine Frames im gewählten Bereich aus {video_path.name} dekodiert.")

    actual_meta = VideoMetadata(
        width=frames_out[0].shape[1],
        height=frames_out[0].shape[0],
        fps=meta.fps,
        frame_count=len(frames_out),
        duration_sec=round(len(frames_out) / max(meta.fps, 1.0), 3),
        has_audio=meta.has_audio,
        codec_name=meta.codec_name,
    )
    return frames_out, actual_meta


def encode_rgb_frames_to_mp4(
    frames_rgb: Iterable[np.ndarray],
    out_path: Path,
    fps: float,
    width: int,
    height: int,
    audio_source_path: Path | None = None,
    audio_start_sec: float = 0.0,
    audio_duration_sec: float | None = None,
    crf: int = 16,
    preset: str = "medium",
    cancel_event: threading.Event | None = None,
) -> Path:
    """Encode RGB uint8 frames via FFmpeg libx264 (yuv420p, +faststart, optional audio mux) for WebView & archival playback."""
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = resolve_ffmpeg()

    # H.264 yuv420p requires even dimensions; pad by at most 1px with edge replication if odd
    even_w = width + (width % 2)
    even_h = height + (height % 2)

    cmd = [
        str(ffmpeg),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{even_w}x{even_h}",
        "-r",
        f"{fps:.4f}",
        "-i",
        "-",
    ]

    include_audio = bool(audio_source_path and audio_source_path.is_file())
    if include_audio:
        if audio_start_sec > 0.0:
            cmd.extend(["-ss", f"{audio_start_sec:.3f}"])
        if audio_duration_sec is not None and audio_duration_sec > 0.05:
            cmd.extend(["-t", f"{audio_duration_sec:.3f}"])
        cmd.extend(["-i", str(audio_source_path)])

    # For ultra-high-res (>2048px, e.g. 4K/4x 60-120fps), cap peak bitrate smoothly so WebView2/hardware decoders never choke
    is_uhd_plus = max(even_w, even_h) > 2048
    eff_crf = max(crf, 18) if is_uhd_plus else crf

    cmd.extend(
        [
            "-map",
            "0:v:0",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(eff_crf),
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-movflags",
            "+faststart",
        ]
    )
    if is_uhd_plus:
        cmd.extend(["-maxrate", "45M", "-bufsize", "90M"])

    if include_audio:
        cmd.extend(["-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k", "-shortest"])

    cmd.append(str(out_path))

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=_creationflags(),
    )
    assert proc.stdin is not None
    stderr_out = b""
    try:
        for frame in frames_rgb:
            if cancel_event is not None and cancel_event.is_set():
                proc.kill()
                raise JobCancelledError("Video-Encoding abgebrochen.")
            f = frame
            if f.ndim == 2:
                f = np.stack([f, f, f], axis=-1)
            if f.shape[1] != even_w or f.shape[0] != even_h:
                f = cv2.copyMakeBorder(
                    f,
                    0,
                    even_h - f.shape[0],
                    0,
                    even_w - f.shape[1],
                    borderType=cv2.BORDER_REPLICATE,
                )
            proc.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
        proc.stdin.close()
        _, stderr_out = proc.communicate(timeout=300)
    except Exception:
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.kill()
        proc.wait(timeout=5)
        raise

    if proc.returncode != 0 or not out_path.is_file():
        err_txt = stderr_out.decode("utf-8", errors="replace")[-1200:]
        raise RuntimeError(f"FFmpeg MP4-Encoding fehlgeschlagen (rc={proc.returncode}):\n{err_txt}")
    return out_path
