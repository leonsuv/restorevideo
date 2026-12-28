"""Cross-platform (macOS + Windows + Linux) directory, binary, FFmpeg, hardware, and Finder/Explorer helpers."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import psutil

APP_NAME = "RestoreVideo"
IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"
EXE_SUFFIX = ".exe" if IS_WINDOWS else ""

_SRC_ROOT = Path(__file__).resolve().parents[2]
IS_DEV_CHECKOUT = (_SRC_ROOT / "pyproject.toml").is_file()


def get_app_data_dir() -> Path:
    """Return OS-standard per-user application data root."""
    override = os.environ.get("RESTOREVIDEO_DATA_DIR")
    if override:
        p = Path(override).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    if IS_MACOS:
        base = Path.home() / "Library" / "Application Support" / APP_NAME
    elif IS_WINDOWS:
        local_appdata = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        base = Path(local_appdata) / APP_NAME
    else:
        xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
        base = Path(xdg) / APP_NAME

    base.mkdir(parents=True, exist_ok=True)
    return base


def get_restorephoto_app_data_dir() -> Path:
    """Return RestorePhoto's standard app data dir so already-downloaded GGUF weights are shared with zero duplication."""
    if IS_MACOS:
        return Path.home() / "Library" / "Application Support" / "RestorePhoto"
    if IS_WINDOWS:
        local_appdata = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(local_appdata) / "RestorePhoto"
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(xdg) / "RestorePhoto"


def get_models_dir() -> Path:
    """Return active models directory, preferring populated workspace ./models in dev mode."""
    override = os.environ.get("RESTOREVIDEO_MODELS_DIR")
    if override:
        p = Path(override).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    dev_models = _SRC_ROOT / "models"
    if IS_DEV_CHECKOUT and dev_models.is_dir() and any(dev_models.glob("*.gguf")):
        return dev_models.resolve()

    p = get_app_data_dir() / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_bin_dir() -> Path:
    """Return directory for local C++ inference binaries (`sd-cli[.exe]`, `llama-mtmd-cli[.exe]`)."""
    override = os.environ.get("RESTOREVIDEO_BIN_DIR")
    if override:
        p = Path(override).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    dev_bin = _SRC_ROOT / "bin"
    if IS_DEV_CHECKOUT and dev_bin.is_dir():
        return dev_bin.resolve()

    p = get_app_data_dir() / "bin"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_default_outputs_dir() -> Path:
    """Return user-friendly default output folder."""
    if IS_DEV_CHECKOUT and (_SRC_ROOT / "outputs").is_dir():
        return (_SRC_ROOT / "outputs").resolve()
    vids = Path.home() / "Videos" / APP_NAME if IS_WINDOWS else Path.home() / "Movies" / APP_NAME
    vids.mkdir(parents=True, exist_ok=True)
    return vids


def get_workspace_root() -> Path:
    return _SRC_ROOT if IS_DEV_CHECKOUT else get_app_data_dir()


def find_ffmpeg() -> Path | None:
    """Locate FFmpeg binary: env override -> local bin -> system PATH -> bundled imageio-ffmpeg."""
    env_override = os.environ.get("RESTOREVIDEO_FFMPEG")
    if env_override and Path(env_override).is_file():
        return Path(env_override).resolve()

    bin_name = f"ffmpeg{EXE_SUFFIX}"
    for cand_dir in (
        get_bin_dir() / "ffmpeg",
        get_bin_dir(),
        _SRC_ROOT / "bin" / "ffmpeg",
        _SRC_ROOT / "bin",
    ):
        cand = cand_dir / bin_name
        if cand.is_file():
            return cand.resolve()

    which_ff = shutil.which(bin_name) or shutil.which("ffmpeg")
    if which_ff:
        return Path(which_ff).resolve()

    try:
        import imageio_ffmpeg

        exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
        if exe.is_file():
            return exe.resolve()
    except Exception:
        pass

    return None


def reveal_in_file_manager(target: Path) -> None:
    """Reveal a file or directory in macOS Finder, Windows Explorer, or Linux file manager."""
    target = target.expanduser().resolve()
    if not target.exists():
        target = target.parent
    if IS_MACOS:
        if target.is_file():
            subprocess.Popen(["open", "-R", str(target)])
        else:
            subprocess.Popen(["open", str(target)])
    elif IS_WINDOWS:
        if target.is_file():
            subprocess.Popen(["explorer", f"/select,{target}"])
        else:
            subprocess.Popen(["explorer", str(target)])
    else:
        folder = target if target.is_dir() else target.parent
        subprocess.Popen(["xdg-open", str(folder)])


@dataclass
class SystemInfo:
    os_name: str
    arch: str
    cpu_brand: str
    ram_total_gb: float
    disk_free_gb: float
    disk_total_gb: float
    gpu_backend: str
    gpu_name: str
    sd_cli_ready: bool
    sd_cli_path: str
    llama_cli_ready: bool
    llama_cli_path: str
    ffmpeg_ready: bool
    ffmpeg_path: str
    realesrgan_ready: bool = False
    realesrgan_path: str = ""
    rife_ready: bool = False
    rife_path: str = ""
    models_dir: str = ""
    outputs_dir: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def detect_cpu_brand() -> str:
    if IS_MACOS:
        try:
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=3).strip()
            if out:
                return out
        except Exception:
            pass
    elif IS_WINDOWS:
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(val, str) and val.strip():
                    return val.strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def detect_gpu_devices(sd_cli_path: Path | None) -> tuple[str, str]:
    """Detect Metal / CUDA / Vulkan GPU device using `sd-cli --list-devices`."""
    if sd_cli_path and sd_cli_path.is_file():
        try:
            creationflags = (
                subprocess.CREATE_NO_WINDOW
                if IS_WINDOWS and hasattr(subprocess, "CREATE_NO_WINDOW")
                else 0
            )
            proc = subprocess.run(
                [str(sd_cli_path), "--list-devices"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
                check=False,
                creationflags=creationflags,
            )
            for line in proc.stdout.splitlines():
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    dev_id, desc = parts[0].strip(), parts[1].strip()
                    if dev_id.upper().startswith("MTL"):
                        return "Metal", desc
                    if dev_id.upper().startswith("CUDA"):
                        return "CUDA", desc
                    if dev_id.upper().startswith("VULKAN"):
                        return "Vulkan", desc
        except Exception:
            pass
    if IS_MACOS and platform.machine() == "arm64":
        return "Metal", detect_cpu_brand()
    return "CPU", detect_cpu_brand()


def collect_system_info(
    sd_cli_path: Path | None,
    llama_cli_path: Path | None,
    realesrgan_path: Path | None = None,
    rife_path: Path | None = None,
) -> SystemInfo:
    models_dir = get_models_dir()
    usage = shutil.disk_usage(models_dir)
    vm = psutil.virtual_memory()
    gpu_backend, gpu_name = detect_gpu_devices(sd_cli_path)
    ffmpeg_path = find_ffmpeg()
    os_label = "macOS" if IS_MACOS else ("Windows" if IS_WINDOWS else platform.system())

    return SystemInfo(
        os_name=f"{os_label} {platform.release()}",
        arch=platform.machine(),
        cpu_brand=detect_cpu_brand(),
        ram_total_gb=round(vm.total / (1024**3), 1),
        disk_free_gb=round(usage.free / 1e9, 2),
        disk_total_gb=round(usage.total / 1e9, 1),
        gpu_backend=gpu_backend,
        gpu_name=gpu_name,
        sd_cli_ready=bool(sd_cli_path and sd_cli_path.is_file()),
        sd_cli_path=str(sd_cli_path) if sd_cli_path else "",
        llama_cli_ready=bool(llama_cli_path and llama_cli_path.is_file()),
        llama_cli_path=str(llama_cli_path) if llama_cli_path else "",
        ffmpeg_ready=bool(ffmpeg_path and ffmpeg_path.is_file()),
        ffmpeg_path=str(ffmpeg_path) if ffmpeg_path else "",
        realesrgan_ready=bool(realesrgan_path and realesrgan_path.is_file()),
        realesrgan_path=str(realesrgan_path) if realesrgan_path else "",
        rife_ready=bool(rife_path and rife_path.is_file()),
        rife_path=str(rife_path) if rife_path else "",
        models_dir=str(models_dir),
        outputs_dir=str(get_default_outputs_dir()),
    )
