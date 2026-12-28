"""Stage 3 (sd-cli / DGL): Memory-sequenced 1:1 reference keyframe colorization with FLUX.3 Image Klein and Fibo 2.0."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from restorevideo.models import ensure_model, resolve_sd_cli, run_timed_subprocess
from restorevideo.prep import DitPadInfo, strip_dit_padding_and_resize


def _build_flux3_edit_dgl(
    dit_path: Path,
    llm_path: Path,
    vae_path: Path,
    ref_path: Path,
    out_path: Path,
    prompt: str,
    seed: int,
    steps: int = 16,
) -> str:
    """Build custom 1:1 zero-crop FLUX.3 Image Klein DGL script with sequential encoder -> DiT -> VAE lifecycle."""
    return f"""# version: 0.0.0
var {{
    model_path = {json.dumps(str(dit_path))}
    text_path = {json.dumps(str(llm_path))}
    vae_path = {json.dumps(str(vae_path))}
    ref_path = {json.dumps(str(ref_path))}
    output_path = {json.dumps(str(out_path))}
    prompt = {json.dumps(prompt)}
    seed = {int(seed)}
    steps = {int(steps)}
}}

fn main() {{
    ref_pixels = image::to_f32(image::load(ref_path), channels = 3)
    shape = tensor::shape(ref_pixels)
    width = shape[0]
    height = shape[1]

    text = load_text_encoder(text_path, family = "flux3_klein")
    condition = encode_prompt(text, prompt, width = width, height = height)

    vae = load_vae(vae_path, family = "flux3_klein")
    encode_rng = make_rng("cpu", seed = seed)
    base = tensor::zeros(latent_shape(vae, width = width, height = height))
    ref_latent = vae_to_dit_latents(vae, vae_encode(vae, ref_pixels, rng = encode_rng))

    model = load_dit(model_path, family = "flux3_klein")
    predict = predictor(model, condition, ref_latents = [ref_latent], ref_index_mode = "increase")
    sigmas = make_sigmas(predict, latent = base, steps = steps, scheduler = "discrete")
    rng = make_rng("cpu", seed = seed)
    start = add_noise(predict, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = predict, method = "euler", rng = rng)

    decoded = vae_decode(vae, dit_to_vae_latents(vae, latent))
    saved = image::save(output_path, decoded)
    return {{output_path = saved}}
}}
"""


def _build_fibo2_edit_turbo_dgl(
    dit_path: Path,
    llm_path: Path,
    vision_path: Path,
    vae_path: Path,
    ref_path: Path,
    out_path: Path,
    prompt: str,
    seed: int,
    steps: int = 4,
) -> str:
    """Build custom 1:1 zero-crop Fibo 2.0 Edit Turbo DGL script (no center_crop_reference drift!)."""
    return f"""# version: 0.0.0
var {{
    model_path = {json.dumps(str(dit_path))}
    text_path = {json.dumps(str(llm_path))}
    vision_path = {json.dumps(str(vision_path))}
    vae_path = {json.dumps(str(vae_path))}
    ref_path = {json.dumps(str(ref_path))}
    output_path = {json.dumps(str(out_path))}
    prompt = {json.dumps(prompt)}
    seed = {int(seed)}
    steps = {int(steps)}
}}

fn main() {{
    ref_pixels = image::to_f32(image::load(ref_path), channels = 3)
    shape = tensor::shape(ref_pixels)
    width = shape[0]
    height = shape[1]

    text = load_text_encoder(text_path, family = "fibo2", vision_path = vision_path)
    condition = encode_prompt(text, prompt, width = width, height = height, media = [ref_pixels])

    vae = load_vae(vae_path, family = "fibo2")
    encode_rng = make_rng("cpu", seed = seed)
    base = tensor::zeros(latent_shape(vae, width = width, height = height))
    ref_latent = vae_to_dit_latents(vae, vae_encode(vae, ref_pixels, rng = encode_rng))

    model = load_dit(model_path, family = "fibo2")
    predict = predictor(model, condition, ref_latents = [ref_latent], ref_index_mode = "increase")
    sigmas = make_sigmas(predict, latent = base, steps = steps, scheduler = "flux")
    rng = make_rng("cpu", seed = seed)
    start = add_noise(predict, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = predict, method = "euler", rng = rng)

    decoded = vae_decode(vae, dit_to_vae_latents(vae, latent))
    saved = image::save(output_path, decoded)
    return {{output_path = saved}}
}}
"""


def run_stage3_colorize(
    ref_padded_path: Path,
    pad_info: DitPadInfo,
    target_w: int,
    target_h: int,
    prompt: str,
    work_dir: Path,
    backend: str = "flux3",
    flux3_quant: str = "q6",
    seed: int = 42,
    tag: str = "kf0",
    force_refresh: bool = False,
    cancel_event: threading.Event | None = None,
    on_step_progress: Callable[[int, int, str], None] | None = None,
) -> tuple[np.ndarray, Path, dict[str, float]]:
    """Run sd-cli in isolated DGL mode (`--run-once on`) and return unpadded, full-crop-resized RGB uint8."""
    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    sd_cli = resolve_sd_cli()
    llm_path = ensure_model("qwen3vl_4b")
    vae_path = ensure_model("flux2_vae")

    raw_dit_out = (work_dir / f"dit_raw_{backend}_{tag}_s{seed}.png").resolve()
    dgl_path = (work_dir / f"job_{backend}_{tag}_s{seed}.dgl").resolve()

    total_steps = 16 if backend == "flux3" else 4
    if backend == "flux3":
        model_key = "flux3_klein_q6" if flux3_quant == "q6" else "flux3_klein_q4"
        dit_path = ensure_model(model_key)
        dgl_src = _build_flux3_edit_dgl(
            dit_path=dit_path,
            llm_path=llm_path,
            vae_path=vae_path,
            ref_path=ref_padded_path.resolve(),
            out_path=raw_dit_out.resolve(),
            prompt=prompt,
            seed=seed,
            steps=total_steps,
        )
    elif backend == "fibo2":
        dit_path = ensure_model("fibo2_edit_turbo")
        vision_path = ensure_model("qwen3vl_4b_mmproj")
        dgl_src = _build_fibo2_edit_turbo_dgl(
            dit_path=dit_path,
            llm_path=llm_path,
            vision_path=vision_path,
            vae_path=vae_path,
            ref_path=ref_padded_path.resolve(),
            out_path=raw_dit_out.resolve(),
            prompt=prompt,
            seed=seed,
            steps=total_steps,
        )
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    if (
        not force_refresh
        and dgl_path.is_file()
        and raw_dit_out.is_file()
        and dgl_path.read_text(encoding="utf-8") == dgl_src
    ):
        if on_step_progress is not None:
            on_step_progress(total_steps, total_steps, "Stage-Cache geladen")
        stats = {
            "wall_seconds": 0.0,
            "peak_rss_mb": 0.0,
            "peak_footprint_mb": 0.0,
            "peak_footprint_gb": 0.0,
            "returncode": 0.0,
            "cached": 1.0,
        }
    else:
        dgl_path.write_text(dgl_src, encoding="utf-8")
        cmd = [
            str(sd_cli),
            "-M",
            "dgl",
            "--script",
            str(dgl_path),
            "--run-once",
            "on",
            "--flash-attn",
            "off,diffusion=on",
            "--vae-tiling",
            "--vae-tile-size",
            "512x512",
        ]

        def _parse_sd_stderr(line: str) -> None:
            if on_step_progress is None:
                return
            m = re.search(r"\|\s*(\d+)/(\d+)\s*-\s*([0-9.]+(?:s/it|it/s))", line)
            if m:
                cur_i, tot_i, rate = int(m.group(1)), int(m.group(2)), m.group(3)
                if tot_i == total_steps:
                    on_step_progress(cur_i, tot_i, f"Farb-Synthese Step {cur_i}/{tot_i} ({rate})")
                elif tot_i <= 64 and "it/s" in rate:
                    on_step_progress(total_steps, total_steps, f"VAE-Decode Kachel {cur_i}/{tot_i}")

        proc, stats = run_timed_subprocess(
            cmd,
            cwd=work_dir,
            timeout=1200,
            cancel_event=cancel_event,
            on_stderr_chunk=_parse_sd_stderr,
        )
        if proc.returncode != 0 or not raw_dit_out.is_file():
            raise RuntimeError(
                f"sd-cli DGL colorization ({backend}) failed (rc={proc.returncode}):\n"
                f"STDERR:\n{proc.stderr[-2000:]}\nSTDOUT:\n{proc.stdout[-800:]}"
            )

    bgr = cv2.imread(str(raw_dit_out), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to decode sd-cli output image: {raw_dit_out}")
    rgb_raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb_full_crop = strip_dit_padding_and_resize(rgb_raw, pad_info, target_w=target_w, target_h=target_h)

    unpadded_path = work_dir / f"gen_unpadded_{backend}_{tag}_s{seed}.png"
    cv2.imwrite(str(unpadded_path), cv2.cvtColor(rgb_full_crop, cv2.COLOR_RGB2BGR))
    return rgb_full_crop, unpadded_path, stats
