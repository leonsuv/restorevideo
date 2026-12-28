"""Cross-platform model registry, binary resolution, and cancellable live-progress subprocess runner."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import psutil
from huggingface_hub import hf_hub_download

from restorevideo.platform_paths import (
    EXE_SUFFIX,
    IS_MACOS,
    IS_WINDOWS,
    get_bin_dir,
    get_models_dir,
    get_restorephoto_app_data_dir,
    get_workspace_root,
)

PROJECT_ROOT = get_workspace_root()
RESTOREPHOTO_MODELS_DIR = get_restorephoto_app_data_dir() / "models"
SIBLING_RESTOREPHOTO_ROOT = PROJECT_ROOT.parent / "restorephoto"
LOCALSR_MODELS_DIR = (
    Path.home() / "Library" / "Application Support" / "LocalSR" / "models"
    if IS_MACOS
    else Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "LocalSR" / "models"
)
LOCALSR_SD_CLI = Path("/Applications/LocalSR.app/Contents/Resources/engine/_internal/edit/sd-cli")


class JobCancelledError(RuntimeError):
    """Raised when the user cancels an active restoration job from the UI."""


@dataclass(frozen=True)
class ModelSpec:
    key: str
    filename: str
    repo_id: str
    hf_filename: str
    approx_gb: float
    display_name: str = ""
    description: str = ""
    pack: str = "quality"  # "core", "quality", "fast", "optional"
    backends: tuple[str, ...] = ("flux3",)
    shared_candidates: tuple[Path, ...] = ()
    install_kind: str = "hf"  # "hf" | "realesrgan_zip" | "rife_zip"
    direct_url: str = ""


MODEL_SPECS: dict[str, ModelSpec] = {
    "qwen3vl_4b": ModelSpec(
        key="qwen3vl_4b",
        filename="Qwen3VL-4B-Instruct-Q4_K_M.gguf",
        repo_id="Qwen/Qwen3-VL-4B-Instruct-GGUF",
        hf_filename="Qwen3VL-4B-Instruct-Q4_K_M.gguf",
        approx_gb=2.50,
        display_name="Qwen3-VL 4B Scene & Critic AI",
        description="Analyzes era, lighting, and all image zones; serves as text encoder and 300%-zoom auditor.",
        pack="core",
        backends=("flux3", "fibo2"),
        shared_candidates=(
            RESTOREPHOTO_MODELS_DIR / "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
            SIBLING_RESTOREPHOTO_ROOT / "models" / "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
            LOCALSR_MODELS_DIR / "flux-3-image-klein" / "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
        ),
    ),
    "qwen3vl_4b_mmproj": ModelSpec(
        key="qwen3vl_4b_mmproj",
        filename="mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
        repo_id="Qwen/Qwen3-VL-4B-Instruct-GGUF",
        hf_filename="mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
        approx_gb=0.45,
        display_name="Qwen3-VL 4B Vision Projector",
        description="Enables the Scene AI and Critic Loop to visually inspect photographs.",
        pack="core",
        backends=("flux3", "fibo2"),
        shared_candidates=(
            RESTOREPHOTO_MODELS_DIR / "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
            SIBLING_RESTOREPHOTO_ROOT / "models" / "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
        ),
    ),
    "flux2_vae": ModelSpec(
        key="flux2_vae",
        filename="flux2-vae.safetensors",
        repo_id="Comfy-Org/Fibo-2.0",
        hf_filename="vae/flux2-vae.safetensors",
        approx_gb=0.34,
        display_name="FLUX Autoencoder (VAE)",
        description="High-precision image encoder/decoder for reference latents and chrominance synthesis.",
        pack="core",
        backends=("flux3", "fibo2"),
        shared_candidates=(
            RESTOREPHOTO_MODELS_DIR / "flux2-vae.safetensors",
            SIBLING_RESTOREPHOTO_ROOT / "models" / "flux2-vae.safetensors",
            LOCALSR_MODELS_DIR / "flux-3-image-klein" / "flux2-vae.safetensors",
        ),
    ),
    "realesrgan_x4": ModelSpec(
        key="realesrgan_x4",
        filename=f"realesrgan-ncnn-vulkan{EXE_SUFFIX}",
        repo_id="xinntao/Real-ESRGAN",
        hf_filename="realesrgan-x4plus",
        approx_gb=0.052 if IS_MACOS else 0.046,
        display_name="RealESRGAN 4× GPU Upscaler (2× / 4× / 1440p / 4K)",
        description="Native GPU batch RRDBNet 4× super-resolution for crisp 1440p & 4K remasters.",
        pack="core",
        backends=("flux3", "fibo2"),
        install_kind="realesrgan_zip",
        direct_url=(
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-macos.zip"
            if IS_MACOS
            else (
                "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip"
                if IS_WINDOWS
                else "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-ubuntu.zip"
            )
        ),
    ),
    "rife_v46": ModelSpec(
        key="rife_v46",
        filename=f"rife-ncnn-vulkan{EXE_SUFFIX}",
        repo_id="nihui/rife-ncnn-vulkan",
        hf_filename="rife-v4.6",
        approx_gb=0.43,
        display_name="RIFE v4.6 GPU Frame Generator (24–120 fps)",
        description="Neural arbitrary-FPS frame interpolation (e.g. 14 → 60 / 120 fps) with shot-cut isolation.",
        pack="optional",
        backends=(),
        install_kind="rife_zip",
        direct_url=(
            "https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-macos.zip"
            if IS_MACOS
            else (
                "https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-windows.zip"
                if IS_WINDOWS
                else "https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-ubuntu.zip"
            )
        ),
    ),
    "flux3_klein_q6": ModelSpec(
        key="flux3_klein_q6",
        filename="flux-3-image-klein-Q6_K.gguf",
        repo_id="unsloth/flux-3-image-klein-GGUF",
        hf_filename="flux-3-image-klein-Q6_K.gguf",
        approx_gb=4.80,
        display_name="FLUX.3 Image Klein (Q6_K · Recommended)",
        description="Primary color model (16 steps): highest detail & tonal fidelity at only ~5.6 GB RAM.",
        pack="quality",
        backends=("flux3",),
        shared_candidates=(
            RESTOREPHOTO_MODELS_DIR / "flux-3-image-klein-Q6_K.gguf",
            SIBLING_RESTOREPHOTO_ROOT / "models" / "flux-3-image-klein-Q6_K.gguf",
        ),
    ),
    "flux3_pup": ModelSpec(
        key="flux3_pup",
        filename="flux-3-image-klein-pup-Q4_K_M.gguf" if IS_WINDOWS else "flux-3-image-klein-pup-UD-Q4_K_XL.gguf",
        repo_id="unsloth/flux-3-image-klein-pup-GGUF",
        hf_filename="flux-3-image-klein-pup-Q4_K_M.gguf" if IS_WINDOWS else "flux-3-image-klein-pup-UD-Q4_K_XL.gguf",
        approx_gb=5.63 if IS_WINDOWS else 5.97,
        display_name="FLUX.3 Prompt Upsampler (9B)",
        description="Official Black Forest Labs prompt upsampler for full background and material colorization.",
        pack="quality",
        backends=("flux3",),
        shared_candidates=(
            get_models_dir() / "flux-3-image-klein-pup-UD-Q4_K_XL.gguf",
            get_models_dir() / "flux-3-image-klein-pup-Q4_K_M.gguf",
            RESTOREPHOTO_MODELS_DIR / "flux-3-image-klein-pup-Q4_K_M.gguf",
            RESTOREPHOTO_MODELS_DIR / "flux-3-image-klein-pup-UD-Q4_K_XL.gguf",
            SIBLING_RESTOREPHOTO_ROOT / "models" / "flux-3-image-klein-pup-Q4_K_M.gguf",
            SIBLING_RESTOREPHOTO_ROOT / "models" / "flux-3-image-klein-pup-UD-Q4_K_XL.gguf",
        ),
    ),
    "flux3_pup_mmproj": ModelSpec(
        key="flux3_pup_mmproj",
        filename="flux-3-image-klein-pup-mmproj-F16.gguf",
        repo_id="unsloth/flux-3-image-klein-pup-GGUF",
        hf_filename="mmproj-F16.gguf",
        approx_gb=0.92,
        display_name="FLUX.3 Upsampler Vision Projector",
        description="Visual understanding module for the FLUX.3 Prompt Upsampler.",
        pack="quality",
        backends=("flux3",),
        shared_candidates=(
            RESTOREPHOTO_MODELS_DIR / "flux-3-image-klein-pup-mmproj-F16.gguf",
            SIBLING_RESTOREPHOTO_ROOT / "models" / "flux-3-image-klein-pup-mmproj-F16.gguf",
        ),
    ),
    "flux3_pup_prompts": ModelSpec(
        key="flux3_pup_prompts",
        filename="flux3_pup_system_prompts.json",
        repo_id="unsloth/flux-3-image-klein-pup-GGUF",
        hf_filename="system_prompts.json",
        approx_gb=0.001,
        display_name="FLUX.3 System Templates",
        description="Official system prompt templates for reference image editing.",
        pack="quality",
        backends=("flux3",),
        shared_candidates=(
            RESTOREPHOTO_MODELS_DIR / "flux3_pup_system_prompts.json",
            SIBLING_RESTOREPHOTO_ROOT / "models" / "flux3_pup_system_prompts.json",
        ),
    ),
    "flux3_klein_q4": ModelSpec(
        key="flux3_klein_q4",
        filename="flux-3-image-klein-Q4_K_M.gguf",
        repo_id="unsloth/flux-3-image-klein-GGUF",
        hf_filename="flux-3-image-klein-Q4_K_M.gguf",
        approx_gb=3.67,
        display_name="FLUX.3 Image Klein (Q4_K_M · Compact)",
        description="Compact 4-bit variant of FLUX.3 for systems with limited disk space.",
        pack="optional",
        backends=(),
        shared_candidates=(
            RESTOREPHOTO_MODELS_DIR / "flux-3-image-klein-Q4_K_M.gguf",
            LOCALSR_MODELS_DIR / "flux-3-image-klein" / "flux-3-image-klein-Q4_K_M.gguf",
        ),
    ),
    "fibo2_edit_turbo": ModelSpec(
        key="fibo2_edit_turbo",
        filename="fibo2_edit_turbo-Q4_K_M.gguf",
        repo_id="Abiray/Fibo-2.0-edit-turbo-GGUF",
        hf_filename="fibo2_edit_turbo-Q4_K_M.gguf",
        approx_gb=5.28,
        display_name="Fibo 2.0 Edit Turbo (4-Step Fast Mode)",
        description="Optional high-speed model (~2× shorter runtime in 4 steps).",
        pack="fast",
        backends=("fibo2",),
        shared_candidates=(
            RESTOREPHOTO_MODELS_DIR / "fibo2_edit_turbo-Q4_K_M.gguf",
            SIBLING_RESTOREPHOTO_ROOT / "models" / "fibo2_edit_turbo-Q4_K_M.gguf",
        ),
    ),
}

PACK_DEFINITIONS: dict[str, dict[str, object]] = {
    "quality": {
        "id": "quality",
        "title": "Qualitäts-Paket (Empfohlen)",
        "subtitle": "FLUX.3 Image Klein Q6_K + 9B Prompt-Upsampler + Szenen-KI + 4× GPU Upscaler",
        "badge": "Beste Farbtreue",
        "keys": [
            "qwen3vl_4b",
            "qwen3vl_4b_mmproj",
            "flux2_vae",
            "realesrgan_x4",
            "flux3_klein_q6",
            "flux3_pup",
            "flux3_pup_mmproj",
            "flux3_pup_prompts",
        ],
    },
    "fast": {
        "id": "fast",
        "title": "Schnell-Paket (Fibo 2.0 Turbo)",
        "subtitle": "4-Step Schnell-Kolorierung + Szenen-KI + 4× GPU Upscaler (~2× schneller für lange Videos)",
        "badge": "4-Step Turbo",
        "keys": [
            "qwen3vl_4b",
            "qwen3vl_4b_mmproj",
            "flux2_vae",
            "realesrgan_x4",
            "fibo2_edit_turbo",
        ],
    },
}


def find_sd_cli() -> Path | None:
    """Locate `sd-cli` (or `sd-cli.exe` on Windows, strictly preserving isolated `bin/sd/` folders)."""
    env_override = os.environ.get("RESTORE_SD_CLI") or os.environ.get("RESTOREVIDEO_SD_CLI")
    if env_override and Path(env_override).is_file():
        return Path(env_override).resolve()

    bin_name = f"sd-cli{EXE_SUFFIX}"
    for cand_dir in (
        get_bin_dir() / "sd",
        get_bin_dir(),
        PROJECT_ROOT / "bin" / "sd",
        PROJECT_ROOT / "bin",
        SIBLING_RESTOREPHOTO_ROOT / "bin" / "sd",
        SIBLING_RESTOREPHOTO_ROOT / "bin",
        get_restorephoto_app_data_dir() / "bin" / "sd",
        get_restorephoto_app_data_dir() / "bin",
    ):
        cand = cand_dir / bin_name
        if cand.is_file():
            return cand.resolve()

    which_sd = shutil.which(bin_name) or shutil.which("sd-cli")
    if which_sd:
        return Path(which_sd).resolve()

    if IS_MACOS and LOCALSR_SD_CLI.is_file():
        return LOCALSR_SD_CLI.resolve()
    return None


def resolve_sd_cli() -> Path:
    found = find_sd_cli()
    if found:
        return found
    raise FileNotFoundError(
        f"sd-cli{EXE_SUFFIX} binary not found. Place it in {get_bin_dir() / 'sd'} or run scripts/setup_windows.ps1."
    )


def find_llama_mtmd_cli() -> Path | None:
    """Locate `llama-mtmd-cli` (or `llama-mtmd-cli.exe` on Windows, preserving isolated `bin/llama/` folders)."""
    env_override = os.environ.get("RESTORE_LLAMA_MTMD_CLI") or os.environ.get("RESTOREVIDEO_LLAMA_MTMD_CLI")
    if env_override and Path(env_override).is_file():
        return Path(env_override).resolve()

    bin_name = f"llama-mtmd-cli{EXE_SUFFIX}"
    for cand_dir in (
        get_bin_dir() / "llama",
        get_bin_dir(),
        PROJECT_ROOT / "bin" / "llama",
        PROJECT_ROOT / "bin",
        SIBLING_RESTOREPHOTO_ROOT / "bin" / "llama",
        SIBLING_RESTOREPHOTO_ROOT / "bin",
        get_restorephoto_app_data_dir() / "bin" / "llama",
        get_restorephoto_app_data_dir() / "bin",
    ):
        cand = cand_dir / bin_name
        if cand.is_file():
            return cand.resolve()

    which_bin = shutil.which(bin_name) or shutil.which("llama-mtmd-cli")
    if which_bin:
        return Path(which_bin).resolve()

    if IS_MACOS:
        for brew_cand in (Path("/opt/homebrew/bin/llama-mtmd-cli"), Path("/usr/local/bin/llama-mtmd-cli")):
            if brew_cand.is_file():
                return brew_cand.resolve()
    return None


def resolve_llama_mtmd_cli() -> Path:
    found = find_llama_mtmd_cli()
    if found:
        return found
    hint = "`brew install llama.cpp`" if IS_MACOS else f"running scripts/setup_windows.ps1 into {get_bin_dir() / 'llama'}"
    raise FileNotFoundError(f"llama-mtmd-cli{EXE_SUFFIX} not found. Install via {hint}.")


def find_realesrgan_cli() -> tuple[Path, Path] | None:
    """Locate `realesrgan-ncnn-vulkan[.exe]` and its `models/` directory containing `realesrgan-x4plus`."""
    env_override = os.environ.get("RESTOREVIDEO_REALESRGAN_CLI")
    if env_override and Path(env_override).is_file():
        exe_p = Path(env_override).resolve()
        models_d = exe_p.parent / "models"
        if models_d.is_dir():
            return exe_p, models_d

    bin_name = f"realesrgan-ncnn-vulkan{EXE_SUFFIX}"
    for cand_dir in (
        get_bin_dir() / "realesrgan",
        PROJECT_ROOT / "bin" / "realesrgan",
        get_bin_dir(),
    ):
        exe_p = cand_dir / bin_name
        models_d = cand_dir / "models"
        if exe_p.is_file() and (models_d / "realesrgan-x4plus.bin").is_file():
            return exe_p.resolve(), models_d.resolve()

    which_bin = shutil.which(bin_name) or shutil.which("realesrgan-ncnn-vulkan")
    if which_bin:
        exe_p = Path(which_bin).resolve()
        models_d = exe_p.parent / "models"
        if (models_d / "realesrgan-x4plus.bin").is_file():
            return exe_p, models_d
    return None


def resolve_realesrgan_cli() -> tuple[Path, Path]:
    found = find_realesrgan_cli()
    if found:
        return found
    raise FileNotFoundError(
        f"realesrgan-ncnn-vulkan{EXE_SUFFIX} (4× GPU Upscaler) nicht gefunden. "
        "Bitte im Modell-Manager herunterladen oder scripts/setup_windows.ps1 / setup_macos.sh ausführen."
    )


def find_rife_cli() -> tuple[Path, Path] | None:
    """Locate `rife-ncnn-vulkan[.exe]` and its `rife-v4.6` model directory."""
    env_override = os.environ.get("RESTOREVIDEO_RIFE_CLI")
    if env_override and Path(env_override).is_file():
        exe_p = Path(env_override).resolve()
        for mname in ("rife-v4.6", "rife-v4"):
            md = exe_p.parent / mname
            if (md / "flownet.bin").is_file():
                return exe_p, md

    bin_name = f"rife-ncnn-vulkan{EXE_SUFFIX}"
    for cand_dir in (
        get_bin_dir() / "rife",
        PROJECT_ROOT / "bin" / "rife",
        get_bin_dir(),
    ):
        exe_p = cand_dir / bin_name
        if exe_p.is_file():
            for mname in ("rife-v4.6", "rife-v4"):
                md = cand_dir / mname
                if (md / "flownet.bin").is_file():
                    return exe_p.resolve(), md.resolve()

    which_bin = shutil.which(bin_name) or shutil.which("rife-ncnn-vulkan")
    if which_bin:
        exe_p = Path(which_bin).resolve()
        for mname in ("rife-v4.6", "rife-v4"):
            md = exe_p.parent / mname
            if (md / "flownet.bin").is_file():
                return exe_p, md
    return None


def resolve_rife_cli() -> tuple[Path, Path]:
    found = find_rife_cli()
    if found:
        return found
    raise FileNotFoundError(
        f"rife-ncnn-vulkan{EXE_SUFFIX} (RIFE v4.6 GPU Frame Generator) nicht gefunden. "
        "Bitte im Modell-Manager herunterladen."
    )


def free_disk_gb(path: Path | None = None) -> float:
    """Return free disk space in decimal GB."""
    target = path or get_models_dir()
    target.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(target).free / 1e9


def get_model_target_path(key: str) -> Path:
    if key not in MODEL_SPECS:
        raise KeyError(f"Unknown model key: {key}")
    return get_models_dir() / MODEL_SPECS[key].filename


def is_model_installed(key: str) -> tuple[bool, Path | None, int]:
    """Check whether a model or GPU runtime exists locally or via shared read-only candidate (including RestorePhoto)."""
    spec = MODEL_SPECS[key]

    if spec.install_kind == "realesrgan_zip":
        found = find_realesrgan_cli()
        if found is None:
            return False, None, 0
        exe_p, models_d = found
        total_b = sum(p.stat().st_size for p in exe_p.parent.rglob("*") if p.is_file())
        return True, exe_p, total_b

    if spec.install_kind == "rife_zip":
        found = find_rife_cli()
        if found is None:
            return False, None, 0
        exe_p, model_d = found
        total_b = sum(p.stat().st_size for p in exe_p.parent.rglob("*") if p.is_file())
        return True, exe_p, total_b

    target = get_model_target_path(key)
    if target.exists() and target.stat().st_size > 0:
        resolved = target.resolve()
        return True, resolved, resolved.stat().st_size

    for cand in spec.shared_candidates:
        if cand.is_file() and cand.stat().st_size > 0:
            return True, cand.resolve(), cand.stat().st_size

    return False, None, 0


def list_models_status() -> dict[str, object]:
    """Return complete model and pack status dictionary for the UI Model Download Helper."""
    models_dir = get_models_dir()
    items: list[dict[str, object]] = []
    installed_map: dict[str, bool] = {}

    for key, spec in MODEL_SPECS.items():
        installed, resolved_path, size_bytes = is_model_installed(key)
        installed_map[key] = installed
        d = asdict(spec)
        d.pop("shared_candidates", None)
        d["installed"] = installed
        d["path"] = str(resolved_path) if resolved_path else ""
        d["size_bytes"] = size_bytes
        d["size_gb"] = round(size_bytes / 1e9, 2) if size_bytes > 0 else spec.approx_gb
        items.append(d)

    packs_out: list[dict[str, object]] = []
    for pack_id, pdef in PACK_DEFINITIONS.items():
        keys = list(pdef["keys"])  # type: ignore[arg-type]
        missing_keys = [k for k in keys if not installed_map.get(k, False)]
        missing_gb = round(sum(MODEL_SPECS[k].approx_gb for k in missing_keys), 2)
        total_gb = round(sum(MODEL_SPECS[k].approx_gb for k in keys), 2)
        packs_out.append(
            {
                **pdef,
                "ready": len(missing_keys) == 0,
                "missing_keys": missing_keys,
                "missing_gb": missing_gb,
                "total_gb": total_gb,
            }
        )

    return {
        "models_dir": str(models_dir),
        "free_disk_gb": round(free_disk_gb(models_dir), 2),
        "models": items,
        "packs": packs_out,
    }


def ensure_model(key: str, min_free_gb_after: float = 2.0) -> Path:
    """Resolve or download a model artifact into active models_dir (reusing RestorePhoto weights if present)."""
    if key not in MODEL_SPECS:
        raise KeyError(f"Unknown model key: {key}")
    spec = MODEL_SPECS[key]
    models_dir = get_models_dir()
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / spec.filename

    if target.exists() and target.stat().st_size > 0:
        return target.resolve()

    for cand in spec.shared_candidates:
        if cand.is_file() and cand.stat().st_size > 0:
            if target.is_symlink() or target.exists():
                target.unlink()
            try:
                target.symlink_to(cand)
                return target.resolve()
            except OSError:
                return cand.resolve()

    avail_gb = free_disk_gb(models_dir)
    if avail_gb - spec.approx_gb < min_free_gb_after:
        raise RuntimeError(
            f"Nicht genügend freier Speicherplatz für {spec.filename} ({spec.approx_gb:.2f} GB): "
            f"nur {avail_gb:.2f} GB frei ({min_free_gb_after:.1f} GB Systemreserve erforderlich)."
        )

    local_dl_dir = models_dir / ".hf_dl"
    local_dl_dir.mkdir(parents=True, exist_ok=True)
    downloaded = Path(
        hf_hub_download(
            repo_id=spec.repo_id,
            filename=spec.hf_filename,
            local_dir=str(local_dl_dir),
        )
    )
    if target.is_symlink() or target.exists():
        target.unlink()
    shutil.move(str(downloaded), str(target))
    return target.resolve()


def _terminate_process_tree(proc: subprocess.Popen[bytes]) -> None:
    """Cleanly terminate a subprocess and all of its children cross-platform (macOS + Windows)."""
    try:
        parent = psutil.Process(proc.pid)
        children = parent.children(recursive=True)
        for child in children:
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        parent.terminate()
        _, alive = psutil.wait_procs([parent, *children], timeout=3.0)
        for p in alive:
            try:
                p.kill()
            except psutil.NoSuchProcess:
                pass
    except psutil.NoSuchProcess:
        pass


def run_timed_subprocess(
    cmd: list[str],
    cwd: Path | None = None,
    timeout: int = 900,
    cancel_event: threading.Event | None = None,
    on_stderr_chunk: Callable[[str], None] | None = None,
) -> tuple[subprocess.CompletedProcess[str], dict[str, float]]:
    """Run a CLI subprocess cross-platform with live stderr progress streaming, cancellation, and RAM tracking."""
    time_bin = Path("/usr/bin/time")
    use_bsd_time = IS_MACOS and time_bin.is_file()
    wrapped_cmd = [str(time_bin), "-l", *cmd] if use_bsd_time else cmd

    creationflags = subprocess.CREATE_NO_WINDOW if IS_WINDOWS and hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    t0 = time.perf_counter()

    proc = subprocess.Popen(
        wrapped_cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=False,
        creationflags=creationflags,
    )

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    peak_psutil_rss_bytes = 0

    def _read_stdout() -> None:
        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(4096)
            if not chunk:
                break
            stdout_chunks.append(chunk)

    def _read_stderr() -> None:
        assert proc.stderr is not None
        buf = ""
        while True:
            chunk = proc.stderr.read(512)
            if not chunk:
                break
            stderr_chunks.append(chunk)
            if on_stderr_chunk is not None:
                text_piece = chunk.decode("utf-8", errors="replace")
                buf += text_piece
                while "\r" in buf or "\n" in buf:
                    m = re.search(r"[\r\n]", buf)
                    if not m:
                        break
                    line = buf[: m.start()].strip()
                    buf = buf[m.end() :]
                    if line:
                        try:
                            on_stderr_chunk(line)
                        except Exception:
                            pass

    t_out = threading.Thread(target=_read_stdout, daemon=True)
    t_err = threading.Thread(target=_read_stderr, daemon=True)
    t_out.start()
    t_err.start()

    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                _terminate_process_tree(proc)
                raise JobCancelledError("Restaurierung wurde abgebrochen.")

            elapsed_now = time.perf_counter() - t0
            if elapsed_now > timeout:
                _terminate_process_tree(proc)
                raise subprocess.TimeoutExpired(cmd=wrapped_cmd, timeout=timeout)

            if not use_bsd_time:
                try:
                    p = psutil.Process(proc.pid)
                    rss = p.memory_info().rss + sum(
                        c.memory_info().rss for c in p.children(recursive=True)
                    )
                    peak_psutil_rss_bytes = max(peak_psutil_rss_bytes, rss)
                except psutil.Error:
                    pass

            time.sleep(0.20)
    finally:
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

    elapsed = time.perf_counter() - t0
    stdout_str = b"".join(stdout_chunks).decode("utf-8", errors="replace")
    stderr_str = b"".join(stderr_chunks).decode("utf-8", errors="replace")

    peak_rss_mb = peak_psutil_rss_bytes / (1024 * 1024)
    peak_footprint_mb = peak_rss_mb

    m_rss = re.search(r"(\d+)\s+maximum resident set size", stderr_str)
    if m_rss:
        peak_rss_mb = int(m_rss.group(1)) / (1024 * 1024)
    m_fp = re.search(r"(\d+)\s+peak memory footprint", stderr_str)
    if m_fp:
        peak_footprint_mb = int(m_fp.group(1)) / (1024 * 1024)
    elif peak_footprint_mb == 0.0:
        peak_footprint_mb = peak_rss_mb

    completed = subprocess.CompletedProcess(
        args=wrapped_cmd,
        returncode=proc.returncode if proc.returncode is not None else -1,
        stdout=stdout_str,
        stderr=stderr_str,
    )
    stats = {
        "wall_seconds": round(elapsed, 3),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "peak_footprint_mb": round(peak_footprint_mb, 1),
        "peak_footprint_gb": round(peak_footprint_mb / 1024.0, 3),
        "returncode": float(completed.returncode),
    }
    return completed, stats
