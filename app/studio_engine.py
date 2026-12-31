from __future__ import annotations

import io
import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import ExifTags, Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from .config import PRESETS_DIR, RAW_EXTS, WATERMARK_LOGO
from .inpaint import erase_healing_spots
from .lut_engine import apply_lut
from .masking import apply_mask_stack, apply_selective_mask

try:
    import rawpy
except ImportError:
    rawpy = None

try:
    import cv2

    cv2.setNumThreads(min(4, max(2, (os.cpu_count() or 4) // 2)))
except ImportError:
    cv2 = None

HSL_BANDS: tuple[tuple[str, float, float], ...] = (
    ("red", 0.0, 30.0),
    ("orange", 30.0, 28.0),
    ("yellow", 60.0, 30.0),
    ("green", 120.0, 48.0),
    ("aqua", 180.0, 36.0),
    ("blue", 228.0, 42.0),
    ("purple", 278.0, 34.0),
    ("magenta", 322.0, 36.0),
)

def default_curve() -> list[list[float]]:
    return [[0.0, 0.0], [1.0, 1.0]]

def default_hsl() -> dict[str, dict[str, float]]:
    return {name: {"h": 0.0, "s": 0.0, "l": 0.0} for name, _, _ in HSL_BANDS}

def default_mask() -> dict[str, Any]:
    return {
        "type": "none",
        "invert": False,
        "exposure": 0.0,
        "warmth": 0.0,
        "clarity": 0.0,
        "saturation": 0.0,
        "bokeh": 0.0,
        "cx": 0.5,
        "cy": 0.5,
        "rx": 0.35,
        "ry": 0.35,
        "feather": 0.45,
        "x1": 0.5,
        "y1": 0.0,
        "x2": 0.5,
        "y2": 0.6,
    }

@dataclass
class EditParams:
    rotate_90: int = 0
    flip_h: bool = False
    flip_v: bool = False
    straighten: float = 0.0
    crop_x: float = 0.0
    crop_y: float = 0.0
    crop_w: float = 1.0
    crop_h: float = 1.0

    exposure: float = 0.0
    contrast: float = 0.0
    highlights: float = 0.0
    shadows: float = 0.0
    whites: float = 0.0
    blacks: float = 0.0
    dehaze: float = 0.0
    lowlight_lift: float = 0.0

    curve_rgb: list[list[float]] = field(default_factory=default_curve)
    curve_r: list[list[float]] = field(default_factory=default_curve)
    curve_g: list[list[float]] = field(default_factory=default_curve)
    curve_b: list[list[float]] = field(default_factory=default_curve)

    temperature: float = 0.0
    tint: float = 0.0
    vibrance: float = 0.0
    saturation: float = 0.0
    auto_wb: float = 0.0
    split_shadow_hue: float = 215.0
    split_shadow_sat: float = 0.0
    split_highlight_hue: float = 38.0
    split_highlight_sat: float = 0.0

    hsl: dict[str, dict[str, float]] = field(default_factory=default_hsl)

    lut_name: str = "none"
    lut_strength: float = 65.0

    mask: dict[str, Any] = field(default_factory=default_mask)
    masks: list[dict[str, Any]] = field(default_factory=list)

    texture: float = 0.0
    clarity: float = 0.0
    sharpen: float = 0.0
    sharpen_radius: float = 1.2
    sharpen_masking: float = 25.0
    denoise_luma: float = 0.0
    denoise_chroma: float = 0.0
    neon_bloom: float = 0.0
    vignette: float = 0.0
    lens_profile: str = "off"
    lens_distortion: float = 0.0
    defringe: float = 0.0
    grain_amount: float = 0.0
    grain_size: float = 1.4

    healing_spots: list[dict[str, float]] = field(default_factory=list)

    ai_engine: str = "instant"
    upscale: str = "off"
    ai_denoise: float = 35.0
    remove_bg: str = "off"
    face_restore: bool = False
    face_fidelity: float = 0.65
    face_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "EditParams":
        if not data:
            return cls()
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        if "hsl" in filtered and isinstance(filtered["hsl"], dict):
            base_hsl = default_hsl()
            for band, vals in filtered["hsl"].items():
                if band in base_hsl and isinstance(vals, dict):
                    base_hsl[band] = {
                        "h": float(vals.get("h", 0.0)),
                        "s": float(vals.get("s", 0.0)),
                        "l": float(vals.get("l", 0.0)),
                    }
            filtered["hsl"] = base_hsl
        if "mask" in filtered and isinstance(filtered["mask"], dict):
            base_mask = default_mask()
            base_mask.update(filtered["mask"])
            filtered["mask"] = base_mask
        return cls(**filtered)

PRESET_LIBRARY: dict[str, dict[str, Any]] = {
    "neutral": {
        "label": "Default (Reset)",
        "builtin": True,
        "params": EditParams().to_dict(),
    },
    "oblique_studio": {
        "label": "Oblique Studio",
        "builtin": True,
        "params": EditParams(
            exposure=0.12,
            contrast=12,
            highlights=-16,
            shadows=24,
            whites=6,
            blacks=-4,
            dehaze=8,
            lowlight_lift=16,
            auto_wb=18,
            vibrance=18,
            texture=10,
            clarity=10,
            sharpen=18,
            sharpen_radius=1.0,
            sharpen_masking=48,
            denoise_luma=0,
            denoise_chroma=12,
            upscale="restore",
            ai_denoise=35,
            face_restore=True,
            face_fidelity=0.68,
            ai_engine="instant",
        ).to_dict(),
    },
    "oblique_night": {
        "label": "Oblique Night",
        "builtin": True,
        "params": EditParams(
            exposure=0.22,
            contrast=14,
            highlights=-24,
            shadows=42,
            whites=8,
            blacks=-6,
            dehaze=10,
            lowlight_lift=52,
            temperature=-6,
            auto_wb=10,
            vibrance=22,
            split_shadow_hue=210,
            split_shadow_sat=12,
            split_highlight_hue=35,
            split_highlight_sat=8,
            texture=8,
            clarity=12,
            sharpen=16,
            sharpen_radius=1.0,
            sharpen_masking=55,
            denoise_luma=0,
            denoise_chroma=24,
            neon_bloom=28,
            vignette=-14,
            upscale="restore",
            ai_denoise=45,
            face_restore=True,
            face_fidelity=0.62,
            ai_engine="instant",
        ).to_dict(),
    },
    "oblique_portrait": {
        "label": "Oblique Portrait",
        "builtin": True,
        "params": EditParams(
            exposure=0.14,
            contrast=8,
            highlights=-14,
            shadows=20,
            whites=6,
            blacks=-3,
            temperature=5,
            tint=2,
            auto_wb=16,
            vibrance=15,
            texture=6,
            clarity=6,
            sharpen=14,
            sharpen_radius=1.0,
            sharpen_masking=60,
            denoise_luma=0,
            denoise_chroma=12,
            vignette=-10,
            upscale="restore",
            ai_denoise=35,
            face_restore=True,
            face_fidelity=0.72,
            ai_engine="instant",
        ).to_dict(),
    },
    "oblique_editorial": {
        "label": "Oblique Editorial",
        "builtin": True,
        "params": EditParams(
            exposure=0.08,
            contrast=14,
            highlights=-16,
            shadows=18,
            whites=8,
            blacks=-6,
            dehaze=10,
            auto_wb=18,
            vibrance=18,
            texture=8,
            clarity=12,
            sharpen=18,
            sharpen_radius=1.0,
            sharpen_masking=58,
            denoise_luma=0,
            denoise_chroma=10,
            vignette=-10,
            upscale="restore",
            ai_denoise=40,
            face_restore=True,
            face_fidelity=0.70,
            ai_engine="instant",
        ).to_dict(),
    },
    "oblique_cinema": {
        "label": "Oblique Cinema",
        "builtin": True,
        "params": EditParams(
            exposure=0.10,
            contrast=18,
            highlights=-20,
            shadows=28,
            whites=6,
            blacks=-10,
            dehaze=10,
            lowlight_lift=24,
            vibrance=14,
            saturation=-6,
            lut_name="cinestill_800t",
            lut_strength=40.0,
            clarity=12,
            sharpen=16,
            sharpen_radius=1.0,
            sharpen_masking=52,
            denoise_luma=0,
            denoise_chroma=16,
            neon_bloom=20,
            vignette=-20,
            upscale="restore",
            ai_denoise=38,
            face_restore=True,
            face_fidelity=0.68,
            ai_engine="instant",
        ).to_dict(),
    },
}

def load_all_presets() -> dict[str, dict[str, Any]]:
    combined = dict(PRESET_LIBRARY)
    if PRESETS_DIR.is_dir():
        for path in sorted(PRESETS_DIR.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                key = f"user_{path.stem}"
                combined[key] = {
                    "label": raw.get("label", path.stem),
                    "builtin": False,
                    "params": EditParams.from_dict(raw.get("params")).to_dict(),
                }
            except Exception:
                continue
    return combined

def save_user_preset(name: str, params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    PRESETS_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_")[:40] or "custom_preset"
    clean_params = EditParams.from_dict(params).to_dict()
    payload = {"label": name.strip() or slug, "params": clean_params}
    (PRESETS_DIR / f"{slug}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    key = f"user_{slug}"
    return key, {"label": payload["label"], "builtin": False, "params": clean_params}

def delete_user_preset(key: str) -> bool:
    if not key.startswith("user_"):
        return False
    slug = Path(key[5:]).name
    path = (PRESETS_DIR / f"{slug}.json").resolve()
    if path.parent != PRESETS_DIR.resolve() or not path.is_file():
        return False
    path.unlink()
    return True

_LUT_SIZE = 4096
_LUT_MAX = float(_LUT_SIZE - 1)
_LUT_X = np.linspace(0.0, 1.0, _LUT_SIZE, dtype=np.float32)
_SRGB_TO_LIN_LUT = np.where(
    _LUT_X <= 0.04045,
    _LUT_X / 12.92,
    np.power(np.clip((_LUT_X + 0.055) / 1.055, 0.0, 1.0), 2.4),
).astype(np.float32)
_LIN_TO_SRGB_LUT = np.where(
    _LUT_X <= 0.0031308,
    _LUT_X * 12.92,
    1.055 * np.power(_LUT_X, 1.0 / 2.4) - 0.055,
).astype(np.float32)

def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    idx = np.clip(x * _LUT_MAX + 0.5, 0.0, _LUT_MAX).astype(np.int32)
    return _SRGB_TO_LIN_LUT[idx]

def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    idx = np.clip(x * _LUT_MAX + 0.5, 0.0, _LUT_MAX).astype(np.int32)
    return _LIN_TO_SRGB_LUT[idx]

def _luma(rgb: np.ndarray) -> np.ndarray:
    return (
        np.float32(0.2126) * rgb[..., 0]
        + np.float32(0.7152) * rgb[..., 1]
        + np.float32(0.0722) * rgb[..., 2]
    )

def _fast_gaussian(arr: np.ndarray, sigma: float) -> np.ndarray:
    s = max(0.3, float(sigma))
    h, w = arr.shape[:2]
    if s >= 12.0 and min(h, w) >= 256:
        small = cv2.resize(arr, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(small, (0, 0), sigmaX=s * 0.25, sigmaY=s * 0.25, borderType=cv2.BORDER_REFLECT)
        return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)
    if s >= 5.0 and min(h, w) >= 128:
        small = cv2.resize(arr, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(small, (0, 0), sigmaX=s * 0.5, sigmaY=s * 0.5, borderType=cv2.BORDER_REFLECT)
        return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(arr, (0, 0), sigmaX=s, sigmaY=s, borderType=cv2.BORDER_REFLECT)

def _blur_rgb(arr: np.ndarray, sigma: float) -> np.ndarray:
    s = max(0.3, float(sigma))
    if cv2 is not None:
        return _fast_gaussian(arr, s)
    img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    return np.asarray(img.filter(ImageFilter.GaussianBlur(radius=s)), dtype=np.float32) / 255.0

def _blur_gray(arr: np.ndarray, sigma: float) -> np.ndarray:
    s = max(0.3, float(sigma))
    if cv2 is not None:
        return _fast_gaussian(arr, s)
    img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="L")
    return np.asarray(img.filter(ImageFilter.GaussianBlur(radius=s)), dtype=np.float32) / 255.0

def _hue_to_rgb(hue_deg: float) -> np.ndarray:
    h = (hue_deg % 360.0) / 60.0
    x = 1.0 - abs(h % 2.0 - 1.0)
    if h < 1:
        r, g, b = 1.0, x, 0.0
    elif h < 2:
        r, g, b = x, 1.0, 0.0
    elif h < 3:
        r, g, b = 0.0, 1.0, x
    elif h < 4:
        r, g, b = 0.0, x, 1.0
    elif h < 5:
        r, g, b = x, 0.0, 1.0
    else:
        r, g, b = 1.0, 0.0, x
    return np.array([r, g, b], dtype=np.float32)

def _apply_geometry(image: Image.Image, p: EditParams) -> Image.Image:
    out = image
    rot = int(p.rotate_90) % 360
    if rot == 90:
        out = out.transpose(Image.Transpose.ROTATE_270)
    elif rot == 180:
        out = out.transpose(Image.Transpose.ROTATE_180)
    elif rot == 270:
        out = out.transpose(Image.Transpose.ROTATE_90)

    if p.flip_h:
        out = out.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if p.flip_v:
        out = out.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    angle = float(np.clip(p.straighten, -15.0, 15.0))
    if abs(angle) > 0.05:
        w, h = out.size
        rotated = out.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=False)
        rad = math.radians(abs(angle))
        scale = math.cos(rad) + (max(w, h) / max(1, min(w, h))) * math.sin(rad)
        cw = max(16, int(round(w / scale)))
        ch = max(16, int(round(h / scale)))
        x0 = (w - cw) // 2
        y0 = (h - ch) // 2
        out = rotated.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.Resampling.LANCZOS)

    cx = float(np.clip(p.crop_x, 0.0, 0.95))
    cy = float(np.clip(p.crop_y, 0.0, 0.95))
    cw_n = float(np.clip(p.crop_w, 0.05, 1.0 - cx))
    ch_n = float(np.clip(p.crop_h, 0.05, 1.0 - cy))
    if cx > 0.001 or cy > 0.001 or cw_n < 0.999 or ch_n < 0.999:
        w, h = out.size
        x1 = int(round(cx * w))
        y1 = int(round(cy * h))
        x2 = max(x1 + 16, int(round((cx + cw_n) * w)))
        y2 = max(y1 + 16, int(round((cy + ch_n) * h)))
        out = out.crop((x1, y1, min(w, x2), min(h, y2)))
    return out

def _is_identity_curve(pts: list[list[float]]) -> bool:
    if not pts or len(pts) < 2:
        return True
    if len(pts) == 2 and abs(pts[0][0]) < 1e-4 and abs(pts[0][1]) < 1e-4 and abs(pts[1][0] - 1.0) < 1e-4 and abs(pts[1][1] - 1.0) < 1e-4:
        return True
    return False

def _build_monotonic_curve_lut(pts: list[list[float]]) -> np.ndarray:
    cleaned = sorted(
        [(float(np.clip(pt[0], 0.0, 1.0)), float(np.clip(pt[1], 0.0, 1.0))) for pt in pts],
        key=lambda t: t[0],
    )
    dedup: list[tuple[float, float]] = []
    for x, y in cleaned:
        if not dedup or x - dedup[-1][0] > 1e-3:
            dedup.append((x, y))
        else:
            dedup[-1] = (x, y)
    if len(dedup) < 2:
        return np.linspace(0.0, 1.0, 256, dtype=np.float32)

    xs = np.array([t[0] for t in dedup], dtype=np.float32)
    ys = np.array([t[1] for t in dedup], dtype=np.float32)
    n = len(xs)
    h = np.diff(xs)
    d = np.diff(ys) / np.maximum(h, 1e-5)

    m = np.zeros(n, dtype=np.float32)
    m[0] = d[0]
    m[-1] = d[-1]
    for i in range(1, n - 1):
        if d[i - 1] * d[i] > 0:
            m[i] = 0.5 * (d[i - 1] + d[i])
    for i in range(n - 1):
        if abs(d[i]) < 1e-6:
            m[i] = 0.0
            m[i + 1] = 0.0
        else:
            a, b = m[i] / d[i], m[i + 1] / d[i]
            s = a * a + b * b
            if s > 9.0:
                tau = 3.0 / math.sqrt(s)
                m[i] = tau * a * d[i]
                m[i + 1] = tau * b * d[i]

    grid = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.empty(256, dtype=np.float32)
    for idx, gx in enumerate(grid):
        if gx <= xs[0]:
            lut[idx] = ys[0]
        elif gx >= xs[-1]:
            lut[idx] = ys[-1]
        else:
            i = int(np.searchsorted(xs, gx) - 1)
            t = (gx - xs[i]) / max(1e-5, xs[i + 1] - xs[i])
            t2, t3 = t * t, t * t * t
            h00 = 2 * t3 - 3 * t2 + 1
            h10 = t3 - 2 * t2 + t
            h01 = -2 * t3 + 3 * t2
            h11 = t3 - t2
            lut[idx] = h00 * ys[i] + h10 * h[i] * m[i] + h01 * ys[i + 1] + h11 * h[i] * m[i + 1]
    return np.clip(lut, 0.0, 1.0)

def _apply_lut_1d(arr: np.ndarray, lut: np.ndarray) -> np.ndarray:
    idx = np.clip(arr * 255.0, 0.0, 255.0)
    lo = np.floor(idx).astype(np.int32)
    hi = np.minimum(lo + 1, 255)
    frac = idx - lo
    return lut[lo] * (1.0 - frac) + lut[hi] * frac

def _apply_curves(rgb: np.ndarray, p: EditParams) -> np.ndarray:
    if not _is_identity_curve(p.curve_rgb):
        rgb = _apply_lut_1d(rgb, _build_monotonic_curve_lut(p.curve_rgb))
    for ch, pts in enumerate((p.curve_r, p.curve_g, p.curve_b)):
        if not _is_identity_curve(pts):
            rgb[..., ch] = _apply_lut_1d(rgb[..., ch], _build_monotonic_curve_lut(pts))
    return np.clip(rgb, 0.0, 1.0)

def _apply_hsl_mixer(rgb: np.ndarray, hsl: dict[str, dict[str, float]]) -> np.ndarray:
    if cv2 is None or not hsl:
        return rgb
    active = [
        (center, width, vals)
        for name, center, width in HSL_BANDS
        if (vals := hsl.get(name)) is not None
        and (abs(vals.get("h", 0.0)) > 0.5 or abs(vals.get("s", 0.0)) > 0.5 or abs(vals.get("l", 0.0)) > 0.5)
    ]
    if not active:
        return rgb

    hsv = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.float32), cv2.COLOR_RGB2HSV)
    h_deg = hsv[..., 0]
    sat = hsv[..., 1]
    val = hsv[..., 2]

    chroma_mask = np.clip((sat - 0.04) / 0.16, 0.0, 1.0)
    dh = np.zeros_like(h_deg)
    ds = np.zeros_like(sat)
    dl = np.zeros_like(val)

    for center, width, vals in active:
        dist = np.abs(((h_deg - center + 180.0) % 360.0) - 180.0)
        w = np.where(dist < width, 0.5 * (1.0 + np.cos(np.pi * dist / width)), 0.0).astype(np.float32)
        w *= chroma_mask
        dh += w * (float(vals.get("h", 0.0)) / 100.0) * 28.0
        ds += w * (float(vals.get("s", 0.0)) / 100.0) * 0.75
        dl += w * (float(vals.get("l", 0.0)) / 100.0) * 0.35

    hsv[..., 0] = (h_deg + dh) % 360.0
    hsv[..., 1] = np.clip(sat * (1.0 + ds), 0.0, 1.0)
    hsv[..., 2] = np.clip(val * (1.0 + dl), 0.0, 1.0)
    return np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), 0.0, 1.0)

def decode_image_bytes(raw: bytes, filename: str) -> tuple[Image.Image, dict[str, str]]:
    ext = Path(filename).suffix.lower()
    if ext in RAW_EXTS:
        if rawpy is None:
            raise ValueError(
                f"Camera RAW format ({ext}) requires 'rawpy'. Install with: pip install rawpy"
            )
        with rawpy.imread(io.BytesIO(raw)) as r:
            rgb_u16 = r.postprocess(
                demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
                use_camera_wb=True,
                no_auto_bright=False,
                auto_bright_thr=0.005,
                highlight_mode=rawpy.HighlightMode.Blend,
                fbdd_noise_reduction=rawpy.FBDDNoiseReductionMode.Light,
                output_bps=16,
            )
        rgb_u8 = np.clip(np.rint(rgb_u16.astype(np.float32) * (255.0 / 65535.0)), 0, 255).astype(np.uint8)
        img = Image.fromarray(rgb_u8, mode="RGB")
        meta = {
            "File Name": filename,
            "Format": f"16-bit Bayer RAW ({ext.upper()})",
            "Dimensions": f"{img.width} x {img.height} px",
            "Color Mode": "16-bit AHD Demosaiced RGB",
        }
        return img, meta

    raw_img = Image.open(io.BytesIO(raw))
    meta = extract_exif_metadata(raw_img, filename)
    img = ImageOps.exif_transpose(raw_img).convert("RGB")
    meta["Dimensions"] = f"{img.width} x {img.height} px"
    return img, meta

def _apply_lens_distortion(rgb: np.ndarray, amount: float) -> np.ndarray:
    if cv2 is None or abs(amount) < 0.5:
        return rgb
    h, w = rgb.shape[:2]
    k = float(np.clip(amount / 100.0, -0.5, 0.5)) * 0.45
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w * 0.5) / max(1.0, w * 0.5)
    ny = (yy - h * 0.5) / max(1.0, h * 0.5)
    r2 = nx * nx + ny * ny
    scale = 1.0 + k * r2
    zoom = 1.0 / (1.0 + max(0.0, k)) if k > 0 else 1.0
    map_x = (nx * scale * zoom) * (w * 0.5) + w * 0.5
    map_y = (ny * scale * zoom) * (h * 0.5) + h * 0.5
    return cv2.remap(
        np.ascontiguousarray(rgb, dtype=np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )

def _apply_defringe(rgb: np.ndarray, amount: float) -> np.ndarray:
    if cv2 is None or amount < 0.5:
        return rgb
    amt = float(np.clip(amount / 100.0, 0.0, 1.0))
    gray = _luma(rgb)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.clip(np.hypot(gx, gy) * 2.5, 0.0, 1.0)
    edge = cv2.dilate(edge, np.ones((3, 3), np.uint8))

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    purple = np.clip(np.minimum(r, b) - g, 0.0, 1.0)
    green = np.clip(g - np.maximum(r, b), 0.0, 1.0)
    fringe_mask = np.clip((purple + green) * 4.5, 0.0, 1.0) * edge * amt
    if float(fringe_mask.max()) < 0.01:
        return rgb

    ycrcb = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.float32), cv2.COLOR_RGB2YCrCb)
    cr_m = cv2.medianBlur((ycrcb[..., 1] * 255).astype(np.uint8), 5).astype(np.float32) / 255.0
    cb_m = cv2.medianBlur((ycrcb[..., 2] * 255).astype(np.uint8), 5).astype(np.float32) / 255.0
    ycrcb[..., 1] = ycrcb[..., 1] * (1.0 - fringe_mask) + cr_m * fringe_mask
    ycrcb[..., 2] = ycrcb[..., 2] * (1.0 - fringe_mask) + cb_m * fringe_mask
    return np.clip(cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB), 0.0, 1.0)

def _apply_healing_spots(rgb: np.ndarray, spots: list[dict[str, float]]) -> np.ndarray:
    if cv2 is None or not spots:
        return rgb
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    min_side = float(min(h, w))
    max_r = 3
    for s in spots:
        cx = int(np.clip(round(float(s.get("x", 0.5)) * w), 0, w - 1))
        cy = int(np.clip(round(float(s.get("y", 0.5)) * h), 0, h - 1))
        rad = max(2, int(round(float(s.get("r", 0.015)) * min_side)))
        max_r = max(max_r, rad)
        cv2.circle(mask, (cx, cy), rad, 255, -1)
    if mask.max() == 0:
        return rgb
    u8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    healed = cv2.inpaint(u8, mask, inpaintRadius=max(3, min(18, max_r)), flags=cv2.INPAINT_TELEA)
    return healed.astype(np.float32) / 255.0

def _apply_film_grain(rgb: np.ndarray, amount: float, size: float) -> np.ndarray:
    if amount < 0.5:
        return rgb
    h, w = rgb.shape[:2]
    amt = float(np.clip(amount / 100.0, 0.0, 1.0)) * 0.085
    sz = float(np.clip(size, 0.5, 3.0))
    rng = np.random.default_rng(42)
    gh = max(16, int(round(h / sz)))
    gw = max(16, int(round(w / sz)))
    noise = rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32)
    if cv2 is not None and (gh != h or gw != w):
        noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)
    elif gh != h or gw != w:
        noise = np.asarray(Image.fromarray(noise).resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    y = _luma(rgb)
    mid_weight = 4.0 * y * (1.0 - y)
    return np.clip(rgb + (noise * amt * (0.35 + 0.65 * mid_weight))[..., None], 0.0, 1.0)

def process_parametric_edits(image: Image.Image, p: EditParams) -> Image.Image:
    img = _apply_geometry(image.convert("RGB"), p)
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    h, w, _ = rgb.shape
    scale = max(1.0, min(h, w) / 1000.0)

    if p.lens_profile and p.lens_profile not in ("off", "auto"):
        from .lens_profiles import LENS_PROFILES, apply_lens_profile

        rgb = apply_lens_profile(rgb, p.lens_profile)
        prof_df = float(LENS_PROFILES.get(p.lens_profile, {}).get("defringe", 0.0))
        if prof_df >= 0.5 and p.defringe < prof_df:
            rgb = _apply_defringe(rgb, prof_df)
    if abs(p.lens_distortion) >= 0.5:
        rgb = _apply_lens_distortion(rgb, p.lens_distortion)
    if p.defringe >= 0.5:
        rgb = _apply_defringe(rgb, p.defringe)
    if p.healing_spots:
        rgb = erase_healing_spots(rgb, p.healing_spots)

    if (p.denoise_chroma > 0.5 or p.denoise_luma > 0.5) and cv2 is not None:
        ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
        if p.denoise_chroma > 0.5:
            amt = float(np.clip(p.denoise_chroma / 100.0, 0.0, 1.0))
            sig = (1.5 + 3.5 * amt) * scale
            cr_s = cv2.GaussianBlur(ycrcb[..., 1], (0, 0), sigmaX=sig)
            cb_s = cv2.GaussianBlur(ycrcb[..., 2], (0, 0), sigmaX=sig)
            ycrcb[..., 1] = ycrcb[..., 1] * (1.0 - amt * 0.85) + cr_s * (amt * 0.85)
            ycrcb[..., 2] = ycrcb[..., 2] * (1.0 - amt * 0.85) + cb_s * (amt * 0.85)
        if p.denoise_luma > 0.5:
            amt = float(np.clip(p.denoise_luma / 100.0, 0.0, 1.0))
            y_smooth = cv2.bilateralFilter(ycrcb[..., 0], d=5, sigmaColor=0.05 + 0.14 * amt, sigmaSpace=2.5 * scale)
            shadow_w = np.clip(1.15 - ycrcb[..., 0], 0.35, 1.0) * (amt * 0.82)
            ycrcb[..., 0] = ycrcb[..., 0] * (1.0 - shadow_w) + y_smooth * shadow_w
        rgb = np.clip(cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB), 0.0, 1.0)

    if p.auto_wb > 0.5:
        awb = float(np.clip(p.auto_wb / 100.0, 0.0, 1.0))
        means = rgb.mean(axis=(0, 1))
        gray = float(means.mean())
        if gray > 0.03:
            gains = np.clip(gray / np.maximum(means, 1e-4), 0.82, 1.22)
            balanced = np.clip(rgb * gains[None, None, :], 0.0, 1.0)
            rgb = rgb * (1.0 - 0.55 * awb) + balanced * (0.55 * awb)

    if abs(p.temperature) > 0.5 or abs(p.tint) > 0.5:
        temp = float(np.clip(p.temperature / 100.0, -1.0, 1.0)) * 0.16
        tint = float(np.clip(p.tint / 100.0, -1.0, 1.0)) * 0.12
        rgb[..., 0] = np.clip(rgb[..., 0] * (1.0 + temp + tint * 0.45), 0.0, 1.0)
        rgb[..., 1] = np.clip(rgb[..., 1] * (1.0 - tint * 0.65), 0.0, 1.0)
        rgb[..., 2] = np.clip(rgb[..., 2] * (1.0 - temp + tint * 0.45), 0.0, 1.0)

    has_tone = (
        abs(p.exposure) > 0.005
        or abs(p.highlights) > 0.5
        or abs(p.shadows) > 0.5
        or abs(p.whites) > 0.5
        or abs(p.blacks) > 0.5
        or p.lowlight_lift > 0.5
    )
    if has_tone:
        lin = _srgb_to_linear(rgb)
        if abs(p.exposure) > 0.005:
            ev = float(np.clip(p.exposure, -3.0, 3.0))
            lin = lin * (2.0 ** ev)
            over = np.maximum(0.0, lin - 0.85)
            lin = np.where(lin > 0.85, 0.85 + over / (1.0 + over * 1.4), lin)

        y_lin = _luma(lin)

        if p.lowlight_lift > 0.5:
            nl = float(np.clip(p.lowlight_lift / 100.0, 0.0, 1.0))
            darkness = float(np.clip((0.36 - np.percentile(y_lin, 45)) / 0.36, 0.2, 1.0))
            s = nl * darkness
            illum = _blur_gray(np.clip(y_lin, 0.0, 1.0), 14.0 * scale)
            gain = 1.0 + s * 2.3 * np.power(1.0 - np.clip(illum, 0.0, 1.0), 2.1)
            black_anchor = np.clip(y_lin / 0.015, 0.35, 1.0)
            gain = 1.0 + (gain - 1.0) * black_anchor
            lin = lin * gain[..., None]
            lin = lin / (1.0 + 0.20 * s * lin)
            y_lin = _luma(lin)

        if abs(p.shadows) > 0.5 or abs(p.highlights) > 0.5:
            local_y = _blur_gray(np.clip(y_lin, 0.0, 1.0), 10.0 * scale)
            np.clip(local_y, 0.0, 1.0, out=local_y)
            if abs(p.shadows) > 0.5:
                sh = np.float32(np.clip(p.shadows / 100.0, -1.0, 1.0) * 1.15)
                inv_y = np.float32(1.0) - local_y
                sh_mask = inv_y * inv_y
                lin *= np.exp2(sh * sh_mask)[..., None]
            if abs(p.highlights) > 0.5:
                hi = np.float32(np.clip(p.highlights / 100.0, -1.0, 1.0) * 0.95)
                hi_mask = local_y * local_y
                lin *= np.exp2(hi * hi_mask)[..., None]

        rgb = _linear_to_srgb(lin)

        if abs(p.whites) > 0.5 or abs(p.blacks) > 0.5:
            wh = float(np.clip(p.whites / 100.0, -1.0, 1.0)) * 0.14
            bl = float(np.clip(p.blacks / 100.0, -1.0, 1.0)) * 0.12
            lo, hi = -bl, 1.0 - wh
            if hi > lo + 0.05:
                rgb = np.clip((rgb - lo) / (hi - lo), 0.0, 1.0)

    if p.dehaze > 0.5:
        dh = float(np.clip(p.dehaze / 100.0, 0.0, 1.0))
        dark_ch = np.minimum(np.minimum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])
        atmo = _blur_gray(dark_ch, 18.0 * scale)
        t = np.clip(1.0 - dh * 0.55 * atmo, 0.42, 1.0)[..., None]
        airlight = float(np.percentile(dark_ch[::2, ::2], 96))
        dehazed = np.clip((rgb - airlight * (1.0 - t)) / t, 0.0, 1.0)
        rgb = rgb * (1.0 - 0.75 * dh) + dehazed * (0.75 * dh)

    rgb = _apply_curves(rgb, p)
    if abs(p.contrast) > 0.5:
        c = np.float32(np.clip(p.contrast / 100.0, -1.0, 1.0) * 0.55)
        rgb += c * rgb * (np.float32(1.0) - rgb) * (np.float32(2.0) * rgb - np.float32(1.0))
        np.clip(rgb, 0.0, 1.0, out=rgb)

    rgb = _apply_hsl_mixer(rgb, p.hsl)

    if abs(p.vibrance) > 0.5:
        vib = np.float32(np.clip(p.vibrance / 100.0, -1.0, 1.0) * 0.65)
        y = _luma(rgb)[..., None]
        cmax = np.maximum(np.maximum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])
        cmin = np.minimum(np.minimum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])
        gain = (np.float32(1.0) + vib * (np.float32(1.0) - (cmax - cmin)))[..., None]
        rgb = y + (rgb - y) * gain
        np.clip(rgb, 0.0, 1.0, out=rgb)

    if abs(p.saturation) > 0.5:
        sat_amt = np.float32(1.0 + np.clip(p.saturation / 100.0, -1.0, 1.0) * 0.85)
        y = _luma(rgb)[..., None]
        rgb = y + (rgb - y) * sat_amt
        np.clip(rgb, 0.0, 1.0, out=rgb)

    if p.split_shadow_sat > 0.5 or p.split_highlight_sat > 0.5:
        y = _luma(rgb)
        if p.split_shadow_sat > 0.5:
            sh_tint = _hue_to_rgb(p.split_shadow_hue)
            sh_amt = float(np.clip(p.split_shadow_sat / 100.0, 0.0, 1.0)) * 0.22
            sh_w = (np.clip((0.55 - y) / 0.55, 0.0, 1.0) ** 1.6 * sh_amt)[..., None]
            rgb = np.clip(rgb * (1.0 - sh_w) + (rgb * 0.5 + sh_tint * y[..., None] * 0.5) * sh_w + sh_tint * sh_w * 0.18, 0.0, 1.0)
        if p.split_highlight_sat > 0.5:
            hi_tint = _hue_to_rgb(p.split_highlight_hue)
            hi_amt = float(np.clip(p.split_highlight_sat / 100.0, 0.0, 1.0)) * 0.20
            hi_w = (np.clip((y - 0.45) / 0.55, 0.0, 1.0) ** 1.6 * hi_amt)[..., None]
            rgb = np.clip(rgb * (1.0 - hi_w) + (rgb * 0.6 + hi_tint * 0.4) * hi_w, 0.0, 1.0)

    if p.lut_name and p.lut_name != "none" and p.lut_strength > 0.5:
        rgb = apply_lut(rgb, p.lut_name, p.lut_strength)

    if abs(p.texture) > 0.5:
        tx = np.float32(np.clip(p.texture / 100.0, -1.0, 1.0) * 0.45)
        rgb += (rgb - _blur_rgb(rgb, 2.2 * scale)) * tx
        np.clip(rgb, 0.0, 1.0, out=rgb)

    if abs(p.clarity) > 0.5:
        cl = np.float32(np.clip(p.clarity / 100.0, -1.0, 1.0) * 0.38)
        rgb += (rgb - _blur_rgb(rgb, 9.0 * scale)) * cl
        np.clip(rgb, 0.0, 1.0, out=rgb)

    if p.sharpen > 0.5:
        sh_amt = np.float32(np.clip(p.sharpen / 100.0, 0.0, 1.0) * 1.85)
        rad = float(np.clip(p.sharpen_radius, 0.5, 3.0)) * scale
        mask_amt = float(np.clip(p.sharpen_masking / 100.0, 0.0, 1.0))

        y_luma = _luma(rgb)
        fine_detail = y_luma - _blur_gray(y_luma, rad)
        micro_detail = y_luma - _blur_gray(y_luma, max(0.5, rad * 0.5))
        detail = np.float32(0.72) * fine_detail + np.float32(0.28) * micro_detail
        detail = np.sign(detail) * np.maximum(np.abs(detail) - np.float32(0.0025), np.float32(0.0))

        if mask_amt > 0.01 and cv2 is not None:
            gx = cv2.Sobel(y_luma, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(y_luma, cv2.CV_32F, 0, 1, ksize=3)
            grad = np.sqrt(gx * gx + gy * gy)
            grad = _blur_gray(grad, 1.8 * scale)
            thresh = np.float32(mask_amt * 0.22)
            edge_mask = np.clip((grad - thresh * np.float32(0.55)) / np.float32(max(0.02, thresh * 0.9 + 0.03)), 0.0, 1.0)
            detail *= edge_mask

        delta = (detail * sh_amt)[..., None]
        rgb += delta
        np.clip(rgb, 0.0, 1.0, out=rgb)

    if p.neon_bloom > 0.5:
        nb = np.float32(np.clip(p.neon_bloom / 100.0, 0.0, 1.0) * 0.55)
        y = _luma(rgb)
        bright_mask = np.clip((y - np.float32(0.72)) * np.float32(1.0 / 0.28), 0.0, 1.0)
        bright_mask *= bright_mask
        highlights = rgb * bright_mask[..., None]
        glow = np.float32(0.55) * _blur_rgb(highlights, 4.0 * scale) + np.float32(0.45) * _blur_rgb(highlights, 14.0 * scale)
        rgb = np.float32(1.0) - (np.float32(1.0) - rgb) * (np.float32(1.0) - np.clip(glow * nb, 0.0, 0.85))

    if abs(p.vignette) > 0.5:
        vig = np.float32(np.clip(p.vignette / 100.0, -1.0, 1.0))
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        dist2 = (xx * xx + yy * yy) * np.float32(0.5)
        falloff = np.clip(dist2 - np.float32(0.18), 0.0, 1.5)
        falloff = falloff * np.sqrt(falloff)
        gain = np.clip(np.float32(1.0) + vig * np.float32(0.65) * falloff, 0.2, 1.0) if vig < 0 else (np.float32(1.0) + vig * np.float32(0.45) * falloff)
        rgb *= gain[..., None]
        np.clip(rgb, 0.0, 1.0, out=rgb)

    if p.masks:
        rgb = apply_mask_stack(rgb, p.masks)
    elif p.mask and p.mask.get("type", "none") != "none":
        rgb = apply_selective_mask(rgb, p.mask)

    if p.grain_amount >= 0.5:
        rgb = _apply_film_grain(rgb, p.grain_amount, p.grain_size)

    return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")

def apply_export_finishing(
    image: Image.Image,
    resize_preset: str = "original",
    watermark_type: str = "none",
    watermark_text: str = "OBLIQUE",
    watermark_position: str = "bottom_right",
    watermark_opacity: float = 55.0,
) -> Image.Image:
    keep_alpha = image.mode == "RGBA"
    out = image.convert("RGBA") if keep_alpha else image.convert("RGB")
    max_edge_map = {"4k": 3840, "web_2048": 2048, "social_1080": 1080}
    max_edge = max_edge_map.get(resize_preset.lower().strip())
    if max_edge and max(out.width, out.height) > max_edge:
        scale = max_edge / float(max(out.width, out.height))
        out = out.resize((max(1, int(round(out.width * scale))), max(1, int(round(out.height * scale)))), Image.Resampling.LANCZOS)

    wm_type = watermark_type.lower().strip()
    if wm_type == "none":
        return out

    op = float(np.clip(watermark_opacity / 100.0, 0.05, 1.0))
    rgba = out.convert("RGBA")
    w, h = rgba.size
    pad = max(14, int(min(w, h) * 0.03))

    def _place_coords(ow: int, oh: int) -> tuple[int, int]:
        pos = watermark_position.lower().strip()
        if pos == "top_left":
            return pad, pad
        if pos == "top_right":
            return max(pad, w - ow - pad), pad
        if pos == "bottom_left":
            return pad, max(pad, h - oh - pad)
        if pos == "center":
            return (w - ow) // 2, (h - oh) // 2
        return max(pad, w - ow - pad), max(pad, h - oh - pad)

    if wm_type == "logo" and WATERMARK_LOGO.exists():
        logo = Image.open(WATERMARK_LOGO).convert("RGBA")
        target_w = max(80, int(w * 0.14))
        target_h = max(16, int(round(logo.height * (target_w / max(1, logo.width)))))
        logo = logo.resize((target_w, target_h), Image.Resampling.LANCZOS)
        r, g, b, a = logo.split()
        a = a.point(lambda px: int(round(px * op)))
        logo = Image.merge("RGBA", (r, g, b, a))
        x, y = _place_coords(target_w, target_h)
        rgba.alpha_composite(logo, (x, y))
        return rgba.convert("RGB")

    if wm_type == "text" and watermark_text.strip():
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        font_size = max(14, int(min(w, h) * 0.028))
        try:
            font = ImageFont.truetype("segoeui.ttf", font_size)
        except Exception:
            font = ImageFont.load_default()
        text = watermark_text.strip()
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x, y = _place_coords(tw, th)
        draw.text((x + 1, y + 1), text, font=font, fill=(0, 0, 0, int(round(160 * op))))
        draw.text((x, y), text, font=font, fill=(255, 255, 255, int(round(255 * op))))
        rgba.alpha_composite(overlay)
        return rgba.convert("RGB")

    return out

def compute_histogram(image: Image.Image) -> dict[str, Any]:
    arr = np.asarray(image if image.mode == "RGB" else image.convert("RGB"), dtype=np.uint8)
    sample = arr[::2, ::2] if min(arr.shape[0], arr.shape[1]) >= 400 else arr
    if cv2 is not None:
        luma = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
        r_hist = cv2.calcHist([sample], [0], None, [256], [0, 256]).ravel().astype(np.int64)
        g_hist = cv2.calcHist([sample], [1], None, [256], [0, 256]).ravel().astype(np.int64)
        b_hist = cv2.calcHist([sample], [2], None, [256], [0, 256]).ravel().astype(np.int64)
        l_hist = cv2.calcHist([luma], [0], None, [256], [0, 256]).ravel().astype(np.int64)
    else:
        r_hist = np.bincount(sample[..., 0].ravel(), minlength=256)
        g_hist = np.bincount(sample[..., 1].ravel(), minlength=256)
        b_hist = np.bincount(sample[..., 2].ravel(), minlength=256)
        luma = ((54 * sample[..., 0].astype(np.uint16) + 183 * sample[..., 1].astype(np.uint16) + 19 * sample[..., 2].astype(np.uint16)) >> 8).astype(np.uint8)
        l_hist = np.bincount(luma.ravel(), minlength=256)

    total = max(1, sample.shape[0] * sample.shape[1])
    shadow_clip = round(float(l_hist[:3].sum()) / total * 100.0, 2)
    highlight_clip = round(float(l_hist[253:].sum()) / total * 100.0, 2)

    peak = max(1, int(max(r_hist[1:255].max(), g_hist[1:255].max(), b_hist[1:255].max(), l_hist[1:255].max())))
    scale_100 = 100.0 / peak
    norm = lambda h: np.minimum(100, np.rint(h * scale_100).astype(np.int32)).tolist()
    mean_luma = round(float((l_hist * np.arange(256, dtype=np.float64)).sum()) / (total * 255.0) * 100.0, 1)
    return {
        "r": norm(r_hist),
        "g": norm(g_hist),
        "b": norm(b_hist),
        "l": norm(l_hist),
        "shadow_clip_pct": shadow_clip,
        "highlight_clip_pct": highlight_clip,
        "mean_luma": mean_luma,
    }

def compute_auto_develop(image: Image.Image, has_faces: bool = False) -> EditParams:
    rgb_img = image.convert("RGB")
    arr = np.asarray(rgb_img, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    max_side = max(h, w)
    luma = _luma(arr)
    p5, p50, p95 = (
        float(np.percentile(luma, 5)),
        float(np.percentile(luma, 50)),
        float(np.percentile(luma, 95)),
    )
    mean_l = float(luma.mean())

    sharpness = 200.0
    if cv2 is not None:
        gray_u8 = (luma * 255.0).clip(0, 255).astype(np.uint8)
        sharpness = float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())
    is_low_res = max_side < 700
    is_blurry = sharpness < 140.0 or is_low_res

    target_mid = 0.44 if p50 < 0.28 else 0.48
    ev = float(np.clip((target_mid - p50) * 0.80, -0.35, 0.45))
    is_lowlight = p50 < 0.24 or mean_l < 0.26

    shadows = float(np.clip((0.30 - p5) * 90.0, 6.0, 28.0)) if p5 < 0.22 else 8.0
    highlights = float(np.clip(-(p95 - 0.78) * 75.0, -24.0, -4.0)) if p95 > 0.80 else -6.0
    lowlight_lift = float(np.clip((0.26 - p50) * 140.0, 0.0, 35.0)) if is_lowlight else 0.0

    r_m, g_m, b_m = float(arr[..., 0].mean()), float(arr[..., 1].mean()), float(arr[..., 2].mean())
    color_spread = max(r_m, g_m, b_m) - min(r_m, g_m, b_m)
    is_stylized_lighting = color_spread > 0.12
    auto_wb = 0.0 if is_stylized_lighting else 16.0

    dyn_range = p95 - p5
    contrast = (6.0 if dyn_range > 0.65 else 14.0) if has_faces else (10.0 if dyn_range > 0.65 else 18.0)
    dehaze = float(np.clip((p5 - 0.06) * 120.0, 0.0, 12.0 if has_faces else 20.0))

    sat_est = float((arr.max(axis=-1) - arr.min(axis=-1)).mean())
    vibrance = float(np.clip((0.36 - sat_est) * 60.0, 6.0, 16.0 if has_faces else 24.0))

    from .config import REALESRGAN_ONNX, REALESRGAN_WEIGHTS
    from .onnx_runtime import ort_available

    use_neural_restore = (
        (REALESRGAN_ONNX.exists() and ort_available())
        or REALESRGAN_WEIGHTS.exists()
    )

    face_fidelity = 0.58 if is_blurry else 0.78
    ai_denoise = 42.0 if (is_lowlight or is_blurry) else 25.0

    return EditParams(
        exposure=round(ev, 2),
        contrast=round(contrast),
        highlights=round(highlights),
        shadows=round(shadows),
        whites=4.0 if p95 < 0.86 else 0.0,
        blacks=-3.0 if p5 > 0.06 else 0.0,
        dehaze=round(dehaze),
        lowlight_lift=round(lowlight_lift),
        auto_wb=round(auto_wb),
        vibrance=round(vibrance),
        texture=(6.0 if has_faces else 14.0) if use_neural_restore else (18.0 if has_faces else 28.0),
        clarity=(6.0 if has_faces else 14.0) if use_neural_restore else (16.0 if has_faces else 28.0),
        sharpen=(14.0 if has_faces else 24.0) if use_neural_restore else 38.0,
        sharpen_radius=1.0,
        sharpen_masking=48.0 if has_faces else 22.0,
        denoise_luma=0.0,
        denoise_chroma=10.0 if is_lowlight else 0.0,
        upscale="restore" if use_neural_restore else "off",
        ai_denoise=round(ai_denoise),
        face_restore=has_faces,
        face_fidelity=round(face_fidelity, 2),
        ai_engine="instant",
    )

def compute_wb_from_point(image: Image.Image, x_norm: float, y_norm: float) -> tuple[float, float]:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    cx = int(np.clip(round(x_norm * (w - 1)), 0, w - 1))
    cy = int(np.clip(round(y_norm * (h - 1)), 0, h - 1))
    patch = arr[max(0, cy - 4) : min(h, cy + 5), max(0, cx - 4) : min(w, cx + 5)]
    r, g, b = float(patch[..., 0].mean()), float(patch[..., 1].mean()), float(patch[..., 2].mean())
    gray = max(0.05, (r + g + b) / 3.0)
    temp = float(np.clip(((b - r) / gray) * 140.0, -100.0, 100.0))
    tint = float(np.clip(((g - 0.5 * (r + b)) / gray) * 160.0, -100.0, 100.0))
    return round(temp, 1), round(tint, 1)

def extract_exif_metadata(image: Image.Image, filename: str) -> dict[str, str]:
    meta: dict[str, str] = {
        "File Name": filename,
        "Dimensions": f"{image.width} x {image.height} px",
        "Color Mode": image.mode,
    }
    try:
        exif = image.getexif()
        if not exif:
            return meta
        tag_map = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif.items()}
        try:
            exif_ifd = exif.get_ifd(0x8769)
            for k, v in exif_ifd.items():
                tag_map[ExifTags.TAGS.get(k, str(k))] = v
        except Exception:
            pass

        def _fmt_ratio(val: Any) -> str:
            try:
                f = float(val)
                return f"{f:.2f}".rstrip("0").rstrip(".")
            except Exception:
                return str(val)

        if tag_map.get("Make") or tag_map.get("Model"):
            meta["Camera"] = f"{tag_map.get('Make', '')} {tag_map.get('Model', '')}".strip()
        if tag_map.get("LensModel"):
            meta["Lens"] = str(tag_map["LensModel"]).strip()
        if tag_map.get("FocalLength"):
            meta["Focal Length"] = f"{_fmt_ratio(tag_map['FocalLength'])} mm"
        if tag_map.get("FNumber"):
            meta["Aperture"] = f"f/{_fmt_ratio(tag_map['FNumber'])}"
        if tag_map.get("ExposureTime"):
            et = float(tag_map["ExposureTime"])
            meta["Shutter Speed"] = f"1/{int(round(1.0 / et))} s" if 0 < et < 1 else f"{et:.2f} s"
        if tag_map.get("ISOSpeedRatings"):
            meta["ISO"] = str(tag_map["ISOSpeedRatings"])
        if tag_map.get("DateTimeOriginal"):
            meta["Date Taken"] = str(tag_map["DateTimeOriginal"])
        if tag_map.get("Software"):
            meta["Software"] = str(tag_map["Software"])
    except Exception:
        pass
    return meta
