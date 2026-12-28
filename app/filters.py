from __future__ import annotations

import json
from typing import Any

import cv2
import numpy as np

from .config import PRESETS_DIR

FILTER_CATALOG: list[dict[str, Any]] = [
    {"id": "unsharp_mask", "name": "Crisp Detail", "category": "Sharpen", "default_intensity": 55},
    {"id": "gaussian_blur", "name": "Soft Focus Blur", "category": "Blur", "default_intensity": 35},
    {"id": "bilateral_denoise", "name": "Smooth Denoise", "category": "Noise Reduction", "default_intensity": 50},
    {"id": "film_grain", "name": "35mm Film Grain", "category": "Film Grain", "default_intensity": 30},
    {"id": "studio_vignette", "name": "Studio Vignette", "category": "Vignette", "default_intensity": 45},
    {"id": "warm_sunset", "name": "Golden Hour", "category": "Colour", "default_intensity": 50},
    {"id": "cool_nordic", "name": "Nordic Cool", "category": "Colour", "default_intensity": 50},
    {"id": "sepia_classic", "name": "Classic Sepia", "category": "Colour", "default_intensity": 65},
    {"id": "noir_bw", "name": "Silver Noir B&W", "category": "Colour", "default_intensity": 80},
    {"id": "cross_process", "name": "Cross Process", "category": "Colour", "default_intensity": 45},
    {"id": "soft_glow", "name": "Dreamy Glow", "category": "Lighting", "default_intensity": 45},
    {"id": "orton_bloom", "name": "Orton Bloom", "category": "Lighting", "default_intensity": 40},
    {"id": "local_texture", "name": "Micro Texture", "category": "Texture", "default_intensity": 50},
    {"id": "oil_paint", "name": "Painterly Matte", "category": "Artistic", "default_intensity": 45},
    {"id": "pencil_sketch", "name": "Graphite Sketch", "category": "Artistic", "default_intensity": 60},
    {"id": "pincushion", "name": "Anamorphic Warp", "category": "Distortion", "default_intensity": 35},
]


def _blend(base: np.ndarray, fx: np.ndarray, alpha: float) -> np.ndarray:
    a = float(np.clip(alpha, 0.0, 1.0))
    return np.clip(base * (1.0 - a) + fx * a, 0.0, 255.0)


def apply_single_filter(rgb: np.ndarray, filter_id: str, intensity: float = 50.0) -> np.ndarray:
    a = float(np.clip(intensity / 100.0, 0.0, 1.0))
    if a <= 0.001:
        return rgb
    f = rgb.astype(np.float32)

    if filter_id == "unsharp_mask":
        blur = cv2.GaussianBlur(f, (0, 0), 1.6)
        fx = np.clip(f + (f - blur) * 1.45, 0, 255)
        return _blend(f, fx, a).astype(np.uint8)

    if filter_id == "gaussian_blur":
        sigma = 0.8 + a * 8.0
        return cv2.GaussianBlur(rgb, (0, 0), sigma)

    if filter_id == "bilateral_denoise":
        sc = 25 + int(a * 65)
        fx = cv2.bilateralFilter(rgb, 7, sc, sc).astype(np.float32)
        return _blend(f, fx, a).astype(np.uint8)

    if filter_id == "film_grain":
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, 22.0 * a, (rgb.shape[0], rgb.shape[1], 1)).astype(np.float32)
        return np.clip(f + noise, 0, 255).astype(np.uint8)

    if filter_id == "studio_vignette":
        h, w = rgb.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((xx - w * 0.5) / (w * 0.55)) ** 2 + ((yy - h * 0.5) / (h * 0.55)) ** 2
        mask = np.clip(1.0 - r2 * 0.55 * a, 0.25, 1.0)[..., None]
        return np.clip(f * mask, 0, 255).astype(np.uint8)

    if filter_id == "warm_sunset":
        fx = np.stack([np.clip(f[:, :, 0] * 1.12 + 12, 0, 255), np.clip(f[:, :, 1] * 1.03 + 4, 0, 255), np.clip(f[:, :, 2] * 0.86, 0, 255)], axis=2)
        return _blend(f, fx, a).astype(np.uint8)

    if filter_id == "cool_nordic":
        fx = np.stack([np.clip(f[:, :, 0] * 0.88, 0, 255), np.clip(f[:, :, 1] * 1.01, 0, 255), np.clip(f[:, :, 2] * 1.14 + 10, 0, 255)], axis=2)
        return _blend(f, fx, a).astype(np.uint8)

    if filter_id == "sepia_classic":
        m = np.array([[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]], dtype=np.float32)
        fx = np.clip(f @ m.T, 0, 255)
        return _blend(f, fx, a).astype(np.uint8)

    if filter_id == "noir_bw":
        g = 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]
        g = np.clip((g - 120.0) * 1.32 + 124.0, 0, 255)
        fx = np.stack([g, g, g], axis=2)
        return _blend(f, fx, a).astype(np.uint8)

    if filter_id == "cross_process":
        fx = np.stack([
            np.clip((f[:, :, 0] - 128) * 1.18 + 132, 0, 255),
            np.clip((f[:, :, 1] - 128) * 1.12 + 122, 0, 255),
            np.clip(f[:, :, 2] * 0.82 + 28, 0, 255),
        ], axis=2)
        return _blend(f, fx, a).astype(np.uint8)

    if filter_id == "soft_glow":
        blur = cv2.GaussianBlur(f, (0, 0), 14.0)
        screen = 255.0 - ((255.0 - f) * (255.0 - blur) / 255.0)
        return _blend(f, screen, a * 0.72).astype(np.uint8)

    if filter_id == "orton_bloom":
        bright = np.clip(f * 1.18, 0, 255)
        blur = cv2.GaussianBlur(bright, (0, 0), 16.0)
        mult = (f * blur) / 255.0
        return _blend(f, np.clip(mult * 1.15, 0, 255), a * 0.78).astype(np.uint8)

    if filter_id == "local_texture":
        blur = cv2.GaussianBlur(f, (0, 0), 4.5)
        fx = np.clip(f + (f - blur) * 1.25, 0, 255)
        return _blend(f, fx, a).astype(np.uint8)

    if filter_id == "oil_paint":
        fx = cv2.edgePreservingFilter(rgb, flags=1, sigma_s=50, sigma_r=0.45).astype(np.float32)
        return _blend(f, fx, a).astype(np.uint8)

    if filter_id == "pencil_sketch":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        inv = 255 - gray
        blur = cv2.GaussianBlur(inv, (21, 21), 0)
        sketch = cv2.divide(gray, 255 - blur, scale=256.0)
        fx = np.stack([sketch, sketch, sketch], axis=2).astype(np.float32)
        return _blend(f, fx, a).astype(np.uint8)

    if filter_id == "pincushion":
        h, w = rgb.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w * 0.5) / (w * 0.5)
        ny = (yy - h * 0.5) / (h * 0.5)
        r2 = nx * nx + ny * ny
        k = 0.14 * a
        map_x = (nx * (1.0 + k * r2) * (w * 0.5) + w * 0.5).astype(np.float32)
        map_y = (ny * (1.0 + k * r2) * (h * 0.5) + h * 0.5).astype(np.float32)
        return cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)

    return rgb


def apply_filter_stack(rgb: np.ndarray, stack: list[dict[str, Any]]) -> np.ndarray:
    out = rgb
    for item in stack:
        if not item.get("enabled", True):
            continue
        fid = str(item.get("id", ""))
        intensity = float(item.get("intensity", 50.0))
        out = apply_single_filter(out, fid, intensity)
    return out


def _recipes_path():
    PRESETS_DIR.mkdir(parents=True, exist_ok=True)
    return PRESETS_DIR / "filter_recipes.json"


def load_filter_recipes() -> list[dict[str, Any]]:
    p = _recipes_path()
    if not p.is_file():
        return []
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_filter_recipe(name: str, stack: list[dict[str, Any]]) -> list[dict[str, Any]]:
    recipes = [r for r in load_filter_recipes() if r.get("name") != name]
    recipes.insert(0, {"name": name, "stack": stack})
    _recipes_path().write_text(json.dumps(recipes, indent=2), encoding="utf-8")
    return recipes
