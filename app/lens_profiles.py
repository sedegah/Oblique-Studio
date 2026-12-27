from __future__ import annotations

from typing import Any
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

LENS_PROFILES: dict[str, dict[str, Any]] = {
    "off": {"label": "Off (Manual Only)", "k1": 0.0, "k2": 0.0, "vignette": 0.0, "defringe": 0.0},
    "auto": {"label": "Auto-Detect from EXIF", "k1": 0.0, "k2": 0.0, "vignette": 0.0, "defringe": 0.0},
    "canon_rf_24_70_28": {"label": "Canon RF 24-70mm f/2.8L IS USM", "match": ["rf24-70", "rf 24-70"], "k1": -0.028, "k2": 0.008, "vignette": 22.0, "defringe": 12.0},
    "canon_rf_50_12": {"label": "Canon RF 50mm f/1.2L USM", "match": ["rf50mm f1.2", "rf 50mm f/1.2"], "k1": -0.012, "k2": 0.003, "vignette": 28.0, "defringe": 16.0},
    "canon_rf_85_12": {"label": "Canon RF 85mm f/1.2L USM", "match": ["rf85mm f1.2", "rf 85mm f/1.2"], "k1": 0.014, "k2": -0.004, "vignette": 24.0, "defringe": 14.0},
    "canon_ef_24_70_28": {"label": "Canon EF 24-70mm f/2.8L II USM", "match": ["ef24-70", "ef 24-70"], "k1": -0.022, "k2": 0.006, "vignette": 20.0, "defringe": 15.0},
    "canon_ef_50_18": {"label": "Canon EF 50mm f/1.8 STM", "match": ["ef50mm f/1.8", "ef 50mm f/1.8"], "k1": -0.015, "k2": 0.004, "vignette": 18.0, "defringe": 20.0},
    "sony_fe_24_70_gm2": {"label": "Sony FE 24-70mm f/2.8 GM II", "match": ["fe 24-70", "24-70mm f2.8 gm"], "k1": -0.032, "k2": 0.009, "vignette": 24.0, "defringe": 10.0},
    "sony_fe_35_14_gm": {"label": "Sony FE 35mm f/1.4 GM", "match": ["fe 35mm f1.4", "35mm f1.4 gm"], "k1": -0.018, "k2": 0.005, "vignette": 26.0, "defringe": 12.0},
    "sony_fe_50_12_gm": {"label": "Sony FE 50mm f/1.2 GM", "match": ["fe 50mm f1.2", "50mm f1.2 gm"], "k1": -0.010, "k2": 0.002, "vignette": 24.0, "defringe": 10.0},
    "sony_fe_85_14_gm": {"label": "Sony FE 85mm f/1.4 GM", "match": ["fe 85mm f1.4", "85mm f1.4 gm"], "k1": 0.016, "k2": -0.004, "vignette": 22.0, "defringe": 18.0},
    "nikon_z_24_70_28": {"label": "Nikon NIKKOR Z 24-70mm f/2.8 S", "match": ["z 24-70", "nikkor z 24-70"], "k1": -0.025, "k2": 0.007, "vignette": 20.0, "defringe": 10.0},
    "nikon_z_50_18": {"label": "Nikon NIKKOR Z 50mm f/1.8 S", "match": ["z 50mm", "nikkor z 50"], "k1": -0.008, "k2": 0.002, "vignette": 18.0, "defringe": 8.0},
    "nikon_z_85_18": {"label": "Nikon NIKKOR Z 85mm f/1.8 S", "match": ["z 85mm", "nikkor z 85"], "k1": 0.012, "k2": -0.003, "vignette": 18.0, "defringe": 8.0},
    "fuji_xf_16_55_28": {"label": "Fujifilm XF 16-55mm f/2.8 R LM WR", "match": ["xf16-55", "16-55mm"], "k1": -0.030, "k2": 0.008, "vignette": 22.0, "defringe": 14.0},
    "fuji_xf_23_14": {"label": "Fujifilm XF 23mm f/1.4 R LM WR", "match": ["xf23mm", "23mm f/1.4"], "k1": -0.016, "k2": 0.004, "vignette": 20.0, "defringe": 12.0},
    "fuji_xf_56_12": {"label": "Fujifilm XF 56mm f/1.2 R WR", "match": ["xf56mm", "56mm f/1.2"], "k1": 0.011, "k2": -0.002, "vignette": 24.0, "defringe": 16.0},
    "sigma_35_14_art": {"label": "Sigma 35mm f/1.4 DG DN Art", "match": ["sigma 35mm", "35mm f1.4 dg"], "k1": -0.020, "k2": 0.006, "vignette": 26.0, "defringe": 14.0},
    "sigma_85_14_art": {"label": "Sigma 85mm f/1.4 DG DN Art", "match": ["sigma 85mm", "85mm f1.4 dg"], "k1": 0.022, "k2": -0.005, "vignette": 24.0, "defringe": 12.0},
    "tamron_28_75_28": {"label": "Tamron 28-75mm f/2.8 Di III VXD G2", "match": ["28-75mm", "tamron 28-75"], "k1": -0.028, "k2": 0.007, "vignette": 22.0, "defringe": 14.0},
    "leica_summilux_50": {"label": "Leica Summilux-M 50mm f/1.4 ASPH", "match": ["summilux", "leica 50"], "k1": -0.008, "k2": 0.002, "vignette": 26.0, "defringe": 10.0},
    "iphone_main_24": {"label": "Apple iPhone Main 24mm f/1.78", "match": ["iphone", "back dual wide", "back triple"], "k1": -0.014, "k2": 0.004, "vignette": 12.0, "defringe": 10.0},
    "iphone_ultrawide_13": {"label": "Apple iPhone Ultra Wide 13mm f/2.2", "match": ["ultra wide", "13mm"], "k1": -0.048, "k2": 0.015, "vignette": 22.0, "defringe": 18.0},
    "pixel_main_25": {"label": "Google Pixel Main 25mm f/1.7", "match": ["pixel"], "k1": -0.014, "k2": 0.004, "vignette": 12.0, "defringe": 10.0},
    "generic_wide_24": {"label": "Generic Wide Angle (16-28mm)", "match": [], "k1": -0.036, "k2": 0.010, "vignette": 22.0, "defringe": 14.0},
    "generic_standard_50": {"label": "Generic Standard Prime (35-50mm)", "match": [], "k1": -0.012, "k2": 0.003, "vignette": 16.0, "defringe": 10.0},
    "generic_tele_85": {"label": "Generic Portrait / Telephoto (85-200mm)", "match": [], "k1": 0.018, "k2": -0.004, "vignette": 18.0, "defringe": 10.0},
}


def match_lens_profile(metadata: dict[str, str] | None) -> str:
    if not metadata:
        return "off"
    haystack = " ".join(
        str(metadata.get(k, ""))
        for k in ("Lens", "LensModel", "Camera", "Model", "Make")
    ).lower()
    if not haystack.strip():
        return "off"
    for key, prof in LENS_PROFILES.items():
        for token in prof.get("match", []):
            if token in haystack:
                return key
    return "off"


def apply_lens_profile(rgb: np.ndarray, profile_key: str) -> np.ndarray:
    prof = LENS_PROFILES.get(profile_key)
    if not prof or profile_key in ("off", "auto"):
        return rgb
    k1 = float(prof.get("k1", 0.0))
    k2 = float(prof.get("k2", 0.0))
    vig = float(prof.get("vignette", 0.0))

    h, w = rgb.shape[:2]
    out = rgb

    if cv2 is not None and (abs(k1) > 1e-4 or abs(k2) > 1e-4):
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        r2 = xx * xx + yy * yy
        factor = 1.0 + k1 * r2 + k2 * r2 * r2
        map_x = ((xx * factor) * 0.5 + 0.5) * (w - 1)
        map_y = ((yy * factor) * 0.5 + 0.5) * (h - 1)
        out = cv2.remap(out, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT101)

    if abs(vig) > 0.5:
        v_amt = np.float32(np.clip(vig / 100.0, -1.0, 1.0))
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        dist2 = (xx * xx + yy * yy) * np.float32(0.5)
        falloff = np.clip(dist2 - np.float32(0.15), 0.0, 1.5)
        falloff = falloff * np.sqrt(falloff)
        gain = np.float32(1.0) + v_amt * np.float32(0.45) * falloff
        out = np.clip(out * gain[..., None], 0.0, 1.0)

    return out
