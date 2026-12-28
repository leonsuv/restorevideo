"""CLI entrypoint (`uv run restore-video <input_video_or_folder> ...`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from restorevideo.pipeline import VideoRestorationReport, restore_single_video
from restorevideo.video_io import VIDEO_EXTENSIONS

app = typer.Typer(
    name="restore-video",
    help="Local historical video restoration & temporal OKLab L*-locked colorization engine (Windows CUDA & macOS Metal).",
    add_completion=False,
)
console = Console()


def _collect_inputs(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        files = sorted(
            p for p in target.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        )
        if not files:
            raise typer.BadParameter(f"No supported video files found in directory: {target}")
        return files
    raise typer.BadParameter(f"Input path does not exist: {target}")


@app.command()
def main(
    target: Annotated[
        Path,
        typer.Argument(help="Path to an input historical video or a folder of videos."),
    ],
    upscale: Annotated[
        str | None,
        typer.Option("--upscale", "-u", help="Optional GPU neural super-resolution (`2x`, `4x`, `1440p`, `2160p`/`4k`)."),
    ] = None,
    stabilize: Annotated[
        str,
        typer.Option("--stabilize", help="Shot-aware camera stabilization (`off`, `low`, `medium`, `high`)."),
    ] = "off",
    target_fps: Annotated[
        float | None,
        typer.Option("--fps", help="Target output frame rate via RIFE v4.6 / optical flow (e.g. `24`, `50`, `60`, `120`)."),
    ] = None,
    roi: Annotated[
        str | None,
        typer.Option("--roi", help="Optional normalized preview area `x,y,w,h` in [0..1] (e.g. `0.25,0.25,0.5,0.5`)."),
    ] = None,
    keep_border: Annotated[
        bool,
        typer.Option("--keep-border", help="Re-attach desaturated original letterbox/pillarbox border."),
    ] = False,
    preserve_audio: Annotated[
        bool,
        typer.Option("--audio/--no-audio", help="Preserve original audio stream in restored MP4."),
    ] = True,
    backend: Annotated[
        str,
        typer.Option("--backend", "-b", help="Diffusion edit backend (`flux3` or `fibo2`)."),
    ] = "flux3",
    quant: Annotated[
        str,
        typer.Option("--quant", help="FLUX.3 DiT quantization (`q6` recommended, or `q4`)."),
    ] = "q6",
    no_pup: Annotated[
        bool,
        typer.Option("--no-pup", help="Skip FLUX.3 9B Prompt Upsampler and pass VLM scene prompt directly."),
    ] = False,
    keyframe_interval: Annotated[
        int,
        typer.Option("--keyframe-interval", "-k", min=0, max=240, help="Anchor keyframe spacing in frames (0 = shot-anchor, 1 = every frame, 24 = ~1/sec)."),
    ] = 24,
    scene_detect: Annotated[
        bool,
        typer.Option("--scene-detect/--no-scene-detect", help="Detect shot cuts automatically to prevent color bleed across cuts."),
    ] = True,
    deflicker: Annotated[
        bool,
        typer.Option("--deflicker/--no-deflicker", help="Stabilize vintage projector exposure flicker per shot."),
    ] = True,
    temporal_denoise: Annotated[
        bool,
        typer.Option("--temporal-denoise/--no-temporal-denoise", help="Apply motion-compensated temporal dust & noise suppression on L*."),
    ] = True,
    deinterlace: Annotated[
        bool,
        typer.Option("--deinterlace", help="Apply FFmpeg yadif deinterlacing for interlaced VHS/TV sources."),
    ] = False,
    trim_start: Annotated[
        float,
        typer.Option("--trim-start", min=0.0, help="Optional trim start time in seconds."),
    ] = 0.0,
    trim_end: Annotated[
        float | None,
        typer.Option("--trim-end", help="Optional trim end time in seconds."),
    ] = None,
    chroma_gain: Annotated[
        float | None,
        typer.Option("--chroma-gain", min=0.5, max=2.0, help="Override OKLab chroma density multiplier."),
    ] = None,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Directory where restored MP4s and 300% diagnostic sheets are saved."),
    ] = Path("./outputs"),
    seed: Annotated[
        int,
        typer.Option("--seed", "-s", help="Base deterministic RNG seed."),
    ] = 42,
    max_retries: Annotated[
        int,
        typer.Option("--max-retries", min=1, max=4, help="Maximum autonomous Critic-Improver rounds on hero keyframe."),
    ] = 2,
    report: Annotated[
        bool,
        typer.Option("--report/--no-report", help="Write batch summary JSON and rich summary table."),
    ] = True,
) -> None:
    """Restore and colorize historical monochrome/faded videos with temporal OKLab L*-locking."""
    if upscale is not None and upscale.lower() not in {"2x", "4x", "1440p", "2160p", "4k", "none", "1x"}:
        raise typer.BadParameter("--upscale supports `2x`, `4x`, `1440p`, `2160p` (`4k`), or `none`.")
    if stabilize.lower() not in {"off", "low", "medium", "med", "high"}:
        raise typer.BadParameter("--stabilize must be `off`, `low`, `medium`, or `high`.")
    if backend not in {"flux3", "fibo2"}:
        raise typer.BadParameter("--backend must be `flux3` or `fibo2`.")

    roi_dict: dict[str, float] | None = None
    if roi:
        parts = [float(x.strip()) for x in roi.split(",")]
        if len(parts) != 4:
            raise typer.BadParameter("--roi must have 4 comma-separated floats `x,y,w,h` in [0..1].")
        roi_dict = {"x": parts[0], "y": parts[1], "w": parts[2], "h": parts[3]}

    inputs = _collect_inputs(target)
    reports: list[VideoRestorationReport] = []

    for vid_path in inputs:
        rep = restore_single_video(
            input_path=vid_path,
            output_dir=output_dir,
            upscale=None if (upscale and upscale.lower() in {"none", "1x"}) else upscale,
            keep_border=keep_border,
            preserve_audio=preserve_audio,
            backend=backend,
            flux3_quant=quant,
            use_pup=not no_pup,
            base_seed=seed,
            max_critic_rounds=max_retries,
            chroma_gain_override=chroma_gain,
            keyframe_interval=keyframe_interval,
            scene_detect=scene_detect,
            deflicker=deflicker,
            temporal_denoise=temporal_denoise,
            deinterlace=deinterlace,
            stabilization=stabilize,
            target_fps=target_fps,
            roi=roi_dict,
            preview_mode=bool(roi_dict),
            trim_start=trim_start,
            trim_end=trim_end,
        )
        reports.append(rep)

    if report and reports:
        table = Table(title="Video Restoration Summary (Temporal OKLab L*-Locked)")
        table.add_column("Video", style="cyan")
        table.add_column("Frames", justify="right")
        table.add_column("Anchors", justify="right")
        table.add_column("SSIM(L*)", justify="right", style="green")
        table.add_column("Stability", justify="right", style="green")
        table.add_column("p95 Flow", justify="right")
        table.add_column("Output", style="magenta")

        for r in reports:
            for v in r.variants:
                fm = v.fusion_metrics
                table.add_row(
                    r.stem,
                    f"{v.frame_count}f",
                    f"{v.keyframes_count} ({v.shots_count}s)",
                    f"{fm['ssim_luminance_ok']:.5f}",
                    f"{fm.get('temporal_stability_score', 1.0):.1%}",
                    f"{fm['flow_p95_raw_px']:.2f}px",
                    Path(v.output_1x_path).name,
                )
        console.print(table)

        if len(reports) > 1:
            batch_path = output_dir.resolve() / "batch_summary.json"
            batch_path.write_text(
                json.dumps([r.to_dict() for r in reports], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )


if __name__ == "__main__":
    app()
