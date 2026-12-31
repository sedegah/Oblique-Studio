from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageFilter

try:
    import cv2
except ImportError:
    cv2 = None

@dataclass
class EnhanceOptions:
    clarity_strength: float = 0.65
    lowlight_strength: float = 0.55
    neon_glow: float = 0.25
    denoise: float = 0.30
    vibrance: float = 0.32
    warmth: float = 0.0
    auto_color: float = 0.30

def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, np.power(np.clip((x + 0.055) / 1.055, 0.0, 1.0), 2.4))

def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)

def _luma(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]

def _blur_rgb(arr: np.ndarray, radius: float) -> np.ndarray:
    if cv2 is not None:
        sigma = max(0.3, float(radius))
        return cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
    img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    blurred = img.filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(blurred, dtype=np.float32) / 255.0

def _blur_gray(arr: np.ndarray, radius: float) -> np.ndarray:
    if cv2 is not None:
        sigma = max(0.3, float(radius))
        return cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
    img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="L")
    blurred = img.filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(blurred, dtype=np.float32) / 255.0

def _gentle_auto_color(rgb: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0.01:
        return rgb
    means = rgb.mean(axis=(0, 1))
    gray = float(means.mean())
    if gray > 0.04:
        gains = np.clip(gray / np.maximum(means, 1e-4), 0.85, 1.18)
        balanced = np.clip(rgb * gains[None, None, :], 0.0, 1.0)
        rgb = rgb * (1.0 - 0.45 * strength) + balanced * (0.45 * strength)

    y = _luma(rgb)
    lo = float(np.percentile(y, 1.0))
    hi = float(np.percentile(y, 99.2))
    if hi - lo > 0.15 and (lo > 0.03 or hi < 0.92):
        stretched = np.clip((rgb - lo * 0.6) / max(hi - lo * 0.6, 0.25), 0.0, 1.0)
        rgb = rgb * (1.0 - 0.35 * strength) + stretched * (0.35 * strength)
    return rgb

def instant_oblique_enhance(image: Image.Image, opts: EnhanceOptions) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = rgb.shape
    scale = max(1.0, min(h, w) / 1000.0)

    if opts.denoise > 0.01:
        y = _luma(rgb)
        shadow_mask = np.clip((0.42 - y) / 0.42, 0.0, 1.0) ** 1.5
        if cv2 is not None:
            smooth = cv2.bilateralFilter(rgb, d=5, sigmaColor=0.08 + 0.12 * opts.denoise, sigmaSpace=2.5 * scale)
            blend = (shadow_mask * opts.denoise * 0.85)[..., None]
        else:
            smooth = _blur_rgb(rgb, radius=1.2 * scale)
            edge = np.mean(np.abs(rgb - smooth), axis=-1)
            edge_keep = np.exp(-edge * 18.0)
            blend = (shadow_mask * edge_keep * opts.denoise * 0.85)[..., None]
        rgb = rgb * (1.0 - blend) + smooth * blend

    if opts.auto_color > 0.01:
        rgb = _gentle_auto_color(rgb, opts.auto_color)

    if opts.lowlight_strength > 0.01:
        lin = _srgb_to_linear(rgb)
        y_lin = _luma(lin)
        darkness = float(np.clip((0.35 - np.percentile(y_lin, 45)) / 0.35, 0.15, 1.0))
        strength = opts.lowlight_strength * darkness

        illum = _blur_gray(np.clip(y_lin, 0.0, 1.0), radius=14.0 * scale)
        gain = 1.0 + strength * 2.4 * np.power(1.0 - np.clip(illum, 0.0, 1.0), 2.1)
        black_anchor = np.clip(y_lin / 0.015, 0.35, 1.0)
        gain = 1.0 + (gain - 1.0) * black_anchor

        lin = lin * gain[..., None]
        lin = lin / (1.0 + 0.22 * strength * lin)
        rgb = _linear_to_srgb(lin)

    if opts.neon_glow > 0.01:
        y = _luma(rgb)
        bright_mask = np.clip((y - 0.72) / 0.28, 0.0, 1.0) ** 2.0
        highlights = rgb * bright_mask[..., None]
        glow_tight = _blur_rgb(highlights, radius=4.0 * scale)
        glow_wide = _blur_rgb(highlights, radius=14.0 * scale)
        glow = 0.55 * glow_tight + 0.45 * glow_wide
        g_amt = opts.neon_glow * 0.55
        rgb = 1.0 - (1.0 - rgb) * (1.0 - np.clip(glow * g_amt, 0.0, 0.85))

    if opts.clarity_strength > 0.01:
        blur_mid = _blur_rgb(rgb, radius=8.0 * scale)
        clarity = rgb - blur_mid
        rgb = np.clip(rgb + clarity * (0.24 * opts.clarity_strength), 0.0, 1.0)

        blur_fine = _blur_rgb(rgb, radius=1.1 * scale)
        detail = rgb - blur_fine
        detail = np.sign(detail) * np.maximum(np.abs(detail) - 0.008, 0.0)
        rgb = np.clip(rgb + detail * (0.65 * opts.clarity_strength), 0.0, 1.0)

        c = 0.20 * opts.clarity_strength
        rgb = np.clip(rgb + c * rgb * (1.0 - rgb) * (2.0 * rgb - 1.0), 0.0, 1.0)

    if opts.vibrance > 0.01:
        y = _luma(rgb)[..., None]
        sat = np.max(rgb, axis=-1, keepdims=True) - np.min(rgb, axis=-1, keepdims=True)
        boost = 1.0 + opts.vibrance * 0.52 * (1.0 - sat)
        rgb = np.clip(y + (rgb - y) * boost, 0.0, 1.0)

    if abs(opts.warmth) > 0.01:
        w_val = opts.warmth * 0.08
        rgb[..., 0] = np.clip(rgb[..., 0] * (1.0 + w_val), 0.0, 1.0)
        rgb[..., 2] = np.clip(rgb[..., 2] * (1.0 - w_val), 0.0, 1.0)

    return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")
