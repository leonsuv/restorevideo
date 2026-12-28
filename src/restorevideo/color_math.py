"""Exact sRGB <-> OKLab color science, edge-guided filtering, and SSIM metrics."""

from __future__ import annotations

import cv2
import numpy as np


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert non-linear sRGB in [0, 1] to linear sRGB (IEC 61966-2-1)."""
    c = np.clip(np.asarray(srgb, dtype=np.float32), 0.0, 1.0)
    hi = ((np.maximum(c, 0.04045) + np.float32(0.055)) / np.float32(1.055)) ** np.float32(2.4)
    return np.where(c <= np.float32(0.04045), c / np.float32(12.92), hi).astype(np.float32)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Convert linear sRGB in [0, 1] to gamma-companded sRGB (IEC 61966-2-1)."""
    c = np.clip(np.asarray(lin, dtype=np.float32), 0.0, 1.0)
    hi = np.float32(1.055) * (np.maximum(c, np.float32(0.0031308)) ** np.float32(1.0 / 2.4)) - np.float32(0.055)
    return np.where(c <= np.float32(0.0031308), np.float32(12.92) * c, hi).astype(np.float32)


def linear_srgb_to_oklab(rgb_lin: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert linear sRGB (..., 3) to Björn Ottosson OKLab (L, a, b) float32 arrays."""
    rgb = np.asarray(rgb_lin, dtype=np.float32)
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]

    l = np.float32(0.4122214708) * r + np.float32(0.5363325363) * g + np.float32(0.0514459929) * b
    m = np.float32(0.2119034982) * r + np.float32(0.6806995451) * g + np.float32(0.1073969566) * b
    s = np.float32(0.0883024619) * r + np.float32(0.2817188376) * g + np.float32(0.6299787005) * b

    l_ = np.cbrt(np.maximum(l, np.float32(0.0)))
    m_ = np.cbrt(np.maximum(m, np.float32(0.0)))
    s_ = np.cbrt(np.maximum(s, np.float32(0.0)))

    L = np.float32(0.2104542553) * l_ + np.float32(0.7936177850) * m_ - np.float32(0.0040720468) * s_
    a = np.float32(1.9779984951) * l_ - np.float32(2.4285922050) * m_ + np.float32(0.4505937099) * s_
    b_ok = np.float32(0.0259040371) * l_ + np.float32(0.7827717662) * m_ - np.float32(0.8086757660) * s_
    return L.astype(np.float32), a.astype(np.float32), b_ok.astype(np.float32)


def gray_srgb_to_oklab_L(gray_srgb: np.ndarray) -> np.ndarray:
    """Convert non-linear sRGB grayscale [0, 1] directly to exact OKLab L."""
    lin = srgb_to_linear(gray_srgb)
    return np.cbrt(np.maximum(lin, np.float32(0.0))).astype(np.float32)


def oklab_to_linear_srgb(L: np.ndarray, a: np.ndarray, b_ok: np.ndarray) -> np.ndarray:
    """Convert OKLab (L, a, b) to linear sRGB (..., 3) without gamut clipping."""
    L = np.asarray(L, dtype=np.float32)
    a = np.asarray(a, dtype=np.float32)
    b_ok = np.asarray(b_ok, dtype=np.float32)

    l_ = L + np.float32(0.3963377774) * a + np.float32(0.2158037573) * b_ok
    m_ = L - np.float32(0.1055613458) * a - np.float32(0.0638541728) * b_ok
    s_ = L - np.float32(0.0894841775) * a - np.float32(1.2914855480) * b_ok

    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_

    r = np.float32(+4.0767416621) * l - np.float32(3.3077115913) * m + np.float32(0.2309699292) * s
    g = np.float32(-1.2684380046) * l + np.float32(2.6097574011) * m - np.float32(0.3413193965) * s
    b = np.float32(-0.0041960863) * l - np.float32(0.7034186147) * m + np.float32(1.7076147010) * s
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def srgb_u8_to_oklab(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert uint8 RGB image (H, W, 3) to OKLab (L, a, b) float32."""
    lin = srgb_to_linear(rgb_u8.astype(np.float32) / np.float32(255.0))
    return linear_srgb_to_oklab(lin)


def film_toe_shoulder_envelope(
    L_ok: np.ndarray,
    shadow_end: float = 0.18,
    highlight_start: float = 0.94,
    min_shadow_gain: float = 0.15,
    min_highlight_gain: float = 0.10,
) -> np.ndarray:
    """Smooth C1 chroma envelope keeping deep shadows (tires/interiors) and specular highlights neutral."""
    L = np.asarray(L_ok, dtype=np.float32)
    env = np.ones_like(L, dtype=np.float32)

    if shadow_end > 1e-4:
        t_sh = np.clip(L / np.float32(shadow_end), 0.0, 1.0)
        smooth_sh = t_sh * t_sh * (np.float32(3.0) - np.float32(2.0) * t_sh)
        env *= np.float32(min_shadow_gain) + (np.float32(1.0 - min_shadow_gain)) * smooth_sh

    if highlight_start < 0.9999:
        denom = max(1.0 - highlight_start, 1e-4)
        t_hi = np.clip((np.float32(1.0) - L) / np.float32(denom), 0.0, 1.0)
        smooth_hi = t_hi * t_hi * (np.float32(3.0) - np.float32(2.0) * t_hi)
        env *= np.float32(min_highlight_gain) + (np.float32(1.0 - min_highlight_gain)) * smooth_hi

    return env


def gamut_map_oklab_to_srgb(
    L_ok: np.ndarray,
    a_ok: np.ndarray,
    b_ok: np.ndarray,
    bisection_steps: int = 12,
    soft_knee: float = 0.985,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Hue-preserving, constant-lightness OKLab -> sRGB gamut mapping via vectorized bisection."""
    L = np.clip(np.asarray(L_ok, dtype=np.float32), 0.0, 1.0)
    a = np.asarray(a_ok, dtype=np.float32).copy()
    b = np.asarray(b_ok, dtype=np.float32).copy()

    rgb_lin = oklab_to_linear_srgb(L, a, b)
    out_of_gamut = (
        (rgb_lin[..., 0] < 0.0)
        | (rgb_lin[..., 0] > 1.0)
        | (rgb_lin[..., 1] < 0.0)
        | (rgb_lin[..., 1] > 1.0)
        | (rgb_lin[..., 2] < 0.0)
        | (rgb_lin[..., 2] > 1.0)
    )
    clipped_fraction = float(np.mean(out_of_gamut))

    if np.any(out_of_gamut):
        L_sub = L[out_of_gamut]
        a_sub = a[out_of_gamut]
        b_sub = b[out_of_gamut]

        lo = np.zeros_like(L_sub, dtype=np.float32)
        hi = np.ones_like(L_sub, dtype=np.float32)
        for _ in range(bisection_steps):
            mid = np.float32(0.5) * (lo + hi)
            cand = oklab_to_linear_srgb(L_sub, a_sub * mid, b_sub * mid)
            inside = (
                (cand[..., 0] >= 0.0)
                & (cand[..., 0] <= 1.0)
                & (cand[..., 1] >= 0.0)
                & (cand[..., 1] <= 1.0)
                & (cand[..., 2] >= 0.0)
                & (cand[..., 2] <= 1.0)
            )
            lo = np.where(inside, mid, lo)
            hi = np.where(inside, hi, mid)

        scale = lo * np.float32(soft_knee)
        a[out_of_gamut] = a_sub * scale
        b[out_of_gamut] = b_sub * scale
        rgb_lin = oklab_to_linear_srgb(L, a, b)

    srgb = linear_to_srgb(np.clip(rgb_lin, 0.0, 1.0))
    return srgb, a, b, clipped_fraction


def guided_filter_chroma(
    guide_L: np.ndarray,
    a_src: np.ndarray,
    b_src: np.ndarray,
    radius: int = 4,
    eps: float = 1e-4,
    halo_suppression: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Confidence-weighted He et al. edge-guided filter using float32 cv2.boxFilter."""
    if radius <= 0:
        return a_src.astype(np.float32), b_src.astype(np.float32)

    I = np.asarray(guide_L, dtype=np.float32)
    r_eff = max(radius, 5) if halo_suppression else radius
    ksize = (2 * r_eff + 1, 2 * r_eff + 1)

    def _box(x: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(x, ddepth=cv2.CV_32F, ksize=ksize, normalize=True, borderType=cv2.BORDER_REFLECT)

    if halo_suppression:
        gx = cv2.Sobel(I, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(I, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)
        bleed_band = cv2.dilate(grad, np.ones((2 * radius + 1, 2 * radius + 1), dtype=np.uint8))
        bleed_band = cv2.GaussianBlur(bleed_band, (5, 5), 1.0)
        w = (np.float32(0.03) + np.float32(0.97) * np.exp(-((bleed_band / np.float32(0.22)) ** 2))).astype(np.float32)
    else:
        w = np.ones_like(I, dtype=np.float32)

    w_sum = np.maximum(_box(w), np.float32(1e-6))
    mean_I = _box(w * I) / w_sum
    corr_I = _box(w * I * I) / w_sum
    denom = np.maximum(corr_I - mean_I * mean_I, np.float32(0.0)) + np.float32(eps)

    out_channels: list[np.ndarray] = []
    for p_in in (a_src, b_src):
        p = np.asarray(p_in, dtype=np.float32)
        mean_p = _box(w * p) / w_sum
        cov_Ip = (_box(w * I * p) / w_sum) - mean_I * mean_p
        A = cov_Ip / denom
        B = mean_p - A * mean_I
        q = _box(A) * I + _box(B)
        out_channels.append(q.astype(np.float32))

    return out_channels[0], out_channels[1]


def compute_ssim(
    img1: np.ndarray,
    img2: np.ndarray,
    data_range: float = 1.0,
    mask: np.ndarray | None = None,
) -> float:
    """Compute Wang et al. (2004) Structural Similarity Index on 2D float32 luminance maps."""
    x = np.asarray(img1, dtype=np.float32)
    y = np.asarray(img2, dtype=np.float32)
    if x.shape != y.shape:
        raise ValueError(f"SSIM shape mismatch: {x.shape} vs {y.shape}")

    c1 = np.float32((0.01 * data_range) ** 2)
    c2 = np.float32((0.03 * data_range) ** 2)

    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = np.maximum(cv2.GaussianBlur(x * x, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mu_x2, 0.0)
    sigma_y2 = np.maximum(cv2.GaussianBlur(y * y, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mu_y2, 0.0)
    sigma_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mu_xy

    num = (np.float32(2.0) * mu_xy + c1) * (np.float32(2.0) * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ssim_map = num / np.maximum(den, np.float32(1e-12))

    if mask is not None:
        m = mask.astype(bool)
        if np.any(m):
            return float(np.mean(ssim_map[m]))
    return float(np.mean(ssim_map))
