"""Generate high-resolution macOS .icns and Windows .ico app icons for RestoreVideo Studio."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "desktop-shell" / "icons"


def render_master_icon(size: int = 1024) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = xx / size
    ny = yy / size

    # Matching dark sapphire-to-cyan studio gradient squircle in the RestorePhoto family
    r = np.clip(18 + 24 * (1 - ny) + 20 * nx, 0, 255)
    g = np.clip(28 + 82 * (1 - ny) + 52 * nx, 0, 255)
    b = np.clip(58 + 165 * (1 - ny) + 32 * nx, 0, 255)
    bg = np.stack([r, g, b, np.full_like(r, 255)], axis=-1).astype(np.uint8)
    base = Image.fromarray(bg, mode="RGBA")

    mask = Image.new("L", (size, size), 0)
    mdraw = ImageDraw.Draw(mask)
    pad = int(size * 0.08)
    radius = int(size * 0.21)
    mdraw.rounded_rectangle([pad, pad, size - pad, size - pad], radius=radius, fill=255)
    base.putalpha(mask)

    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Cinema film frame with top & bottom sprocket perforations + split B&W/Color canvas
    fx0, fy0, fx1, fy1 = int(size * 0.19), int(size * 0.24), int(size * 0.81), int(size * 0.76)
    mid_x = size // 2

    # Film strip dark border plate
    draw.rounded_rectangle([fx0 - 24, fy0 - 52, fx1 + 24, fy1 + 52], radius=42, fill=(14, 17, 24, 245))

    # Top and bottom sprocket holes
    sprocket_w = int(size * 0.056)
    sprocket_h = int(size * 0.032)
    for i in range(6):
        sx = int(fx0 + i * ((fx1 - fx0 - sprocket_w) / 5.0))
        draw.rounded_rectangle([sx, fy0 - 40, sx + sprocket_w, fy0 - 40 + sprocket_h], radius=8, fill=(220, 228, 238, 220))
        draw.rounded_rectangle([sx, fy1 + 40 - sprocket_h, sx + sprocket_w, fy1 + 40], radius=8, fill=(220, 228, 238, 220))

    # Left half: monochrome archival film frame; Right half: vibrant restored sky/emerald/gold
    draw.rounded_rectangle([fx0, fy0, mid_x, fy1], radius=24, fill=(215, 222, 232, 245))
    draw.rounded_rectangle([mid_x - 16, fy0, fx1, fy1], radius=24, fill=(56, 189, 248, 248))
    draw.rectangle([mid_x - 24, fy0, mid_x, fy1], fill=(215, 222, 232, 245))
    draw.rectangle([mid_x, fy0, mid_x + 24, fy1], fill=(56, 189, 248, 248))

    # Horizon silhouette inside film frame
    poly_left = [(fx0 + 18, fy1 - 18), (fx0 + 145, fy0 + 190), (mid_x, fy0 + 255), (mid_x, fy1 - 18)]
    poly_right = [(mid_x, fy1 - 18), (mid_x, fy0 + 255), (fx1 - 140, fy0 + 170), (fx1 - 18, fy1 - 18)]
    draw.polygon(poly_left, fill=(72, 80, 94, 255))
    draw.polygon(poly_right, fill=(16, 155, 112, 255))

    # Sun highlight on restored right side
    sr = int(size * 0.044)
    sx_sun, sy_sun = int(size * 0.67), int(size * 0.35)
    draw.ellipse([sx_sun - sr, sy_sun - sr, sx_sun + sr, sy_sun + sr], fill=(252, 211, 77, 255))

    # Crisp frame outline + vertical split slider line + play-triangle knob
    draw.rounded_rectangle([fx0, fy0, fx1, fy1], radius=24, outline=(255, 255, 255, 245), width=14)
    draw.line([(mid_x, fy0 - 66), (mid_x, fy1 + 66)], fill=(255, 255, 255, 255), width=14)

    kr = int(size * 0.062)
    cy = size // 2
    draw.ellipse([mid_x - kr, cy - kr, mid_x + kr, cy + kr], fill=(16, 19, 27, 255), outline=(255, 255, 255, 255), width=12)
    # Subtle play triangle inside knob
    tri = [
        (mid_x - int(kr * 0.28), cy - int(kr * 0.42)),
        (mid_x - int(kr * 0.28), cy + int(kr * 0.42)),
        (mid_x + int(kr * 0.44), cy),
    ]
    draw.polygon(tri, fill=(255, 255, 255, 255))

    return Image.alpha_composite(base, overlay)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    master = render_master_icon(1024)
    png_path = ASSETS_DIR / "icon_1024.png"
    master.save(png_path, format="PNG")

    ico_path = ASSETS_DIR / "RestoreVideo.ico"
    master.save(
        ico_path,
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )

    if sys.platform == "darwin" and shutil.which("iconutil"):
        iconset = ASSETS_DIR / "RestoreVideo.iconset"
        if iconset.exists():
            shutil.rmtree(iconset)
        iconset.mkdir(parents=True)
        specs = [
            (16, "icon_16x16.png"),
            (32, "icon_16x16@2x.png"),
            (32, "icon_32x32.png"),
            (64, "icon_32x32@2x.png"),
            (128, "icon_128x128.png"),
            (256, "icon_128x128@2x.png"),
            (256, "icon_256x256.png"),
            (512, "icon_256x256@2x.png"),
            (512, "icon_512x512.png"),
            (1024, "icon_512x512@2x.png"),
        ]
        for px, name in specs:
            resized = master.resize((px, px), Image.Resampling.LANCZOS)
            resized.save(iconset / name, format="PNG")
        icns_path = ASSETS_DIR / "RestoreVideo.icns"
        subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(icns_path)], check=True)
        shutil.rmtree(iconset)
        print("Generated:", icns_path, "and", ico_path)
    else:
        print("Generated:", png_path, "and", ico_path)


if __name__ == "__main__":
    main()
