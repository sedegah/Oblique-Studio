from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .config import LUTS_DIR

BUILTIN_LUTS: dict[str, str] = {
    "none": "None",
    "portra_400": "Film: Kodak Portra 400",
    "cinestill_800t": "Film: CineStill 800T",
    "classic_chrome": "Film: Fuji Classic Chrome",
    "kodak_gold": "Film: Kodak Gold 200",
    "ilford_hp5": "Film: Ilford HP5 Plus (B&W)",
}

def list_available_luts() -> list[dict[str, str]]:
    items = [{"id": k, "label": v, "kind": "builtin"} for k, v in BUILTIN_LUTS.items()]
    if LUTS_DIR.is_dir():
        for path in sorted(LUTS_DIR.glob("*.cube")):
            items.append(
                {
                    "id": f"cube:{path.name}",
                    "label": f"LUT: {path.stem}",
                    "kind": "cube",
                }
            )
    return items

@lru_cache(maxsize=16)
def load_cube_lut(path_str: str, mtime: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _ = mtime
    path = Path(path_str)
    size = 0
    dmin = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    dmax = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    data: list[list[float]] = []

    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        upper = line.upper()
        if upper.startswith("TITLE"):
            continue
        if upper.startswith("LUT_3D_SIZE"):
            size = int(line.split()[-1])
            continue
        if upper.startswith("DOMAIN_MIN"):
            parts = line.split()
            dmin = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float32)
            continue
        if upper.startswith("DOMAIN_MAX"):
            parts = line.split()
            dmax = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float32)
            continue
        parts = line.split()
        if len(parts) == 3:
            try:
                data.append([float(parts[0]), float(parts[1]), float(parts[2])])
            except ValueError:
                continue

    if size <= 1 or len(data) != size * size * size:
        raise ValueError(f"Invalid 3D .cube LUT file: {path.name} (expected {size**3} entries, got {len(data)})")

    table = np.asarray(data, dtype=np.float32).reshape((size, size, size, 3))
    return table, dmin, dmax

def _apply_3d_lut_trilinear(rgb: np.ndarray, table: np.ndarray, dmin: np.ndarray, dmax: np.ndarray) -> np.ndarray:
    n = table.shape[0]
    span = np.maximum(dmax - dmin, 1e-6)
    norm = np.clip((rgb - dmin) / span, 0.0, 1.0) * (n - 1)

    r = norm[..., 0]
    g = norm[..., 1]
    b = norm[..., 2]

    r0 = np.floor(r).astype(np.int32)
    g0 = np.floor(g).astype(np.int32)
    b0 = np.floor(b).astype(np.int32)
    r1 = np.minimum(r0 + 1, n - 1)
    g1 = np.minimum(g0 + 1, n - 1)
    b1 = np.minimum(b0 + 1, n - 1)

    dr = (r - r0)[..., None]
    dg = (g - g0)[..., None]
    db = (b - b0)[..., None]

    c000 = table[b0, g0, r0]
    c100 = table[b0, g0, r1]
    c010 = table[b0, g1, r0]
    c110 = table[b0, g1, r1]
    c001 = table[b1, g0, r0]
    c101 = table[b1, g0, r1]
    c011 = table[b1, g1, r0]
    c111 = table[b1, g1, r1]

    c00 = c000 * (1.0 - dr) + c100 * dr
    c10 = c010 * (1.0 - dr) + c110 * dr
    c01 = c001 * (1.0 - dr) + c101 * dr
    c11 = c011 * (1.0 - dr) + c111 * dr

    c0 = c00 * (1.0 - dg) + c10 * dg
    c1 = c01 * (1.0 - dg) + c11 * dg
    return np.clip(c0 * (1.0 - db) + c1 * db, 0.0, 1.0)

def _apply_builtin_film(rgb: np.ndarray, lut_id: str) -> np.ndarray:
    y = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2])[..., None]

    if lut_id == "portra_400":
        out = rgb * 0.94 + 0.035
        out[..., 0] = np.clip(out[..., 0] * 1.04 + 0.012, 0.0, 1.0)
        out[..., 1] = np.clip(out[..., 1] * 1.01 + 0.005, 0.0, 1.0)
        out[..., 2] = np.clip(out[..., 2] * 0.95 + 0.018 * (1.0 - y[..., 0]), 0.0, 1.0)
        out = y + (out - y) * 0.92
        return np.clip(out, 0.0, 1.0)

    if lut_id == "cinestill_800t":
        out = rgb.copy()
        sh = np.clip(1.0 - y[..., 0], 0.0, 1.0) ** 1.6
        hi = np.clip(y[..., 0] - 0.5, 0.0, 1.0) ** 1.4
        out[..., 0] = np.clip(out[..., 0] * (0.94 + 0.16 * hi) - 0.02 * sh, 0.0, 1.0)
        out[..., 1] = np.clip(out[..., 1] * 1.01 + 0.015 * sh, 0.0, 1.0)
        out[..., 2] = np.clip(out[..., 2] * (1.06 - 0.08 * hi) + 0.045 * sh, 0.0, 1.0)
        out = np.clip(out + 0.14 * out * (1.0 - out) * (2.0 * out - 1.0), 0.0, 1.0)
        return out

    if lut_id == "classic_chrome":
        out = y + (rgb - y) * 0.80
        out = np.clip(out + 0.18 * out * (1.0 - out) * (2.0 * out - 1.0), 0.0, 1.0)
        out[..., 0] = np.clip(out[..., 0] * 1.03, 0.0, 1.0)
        out[..., 1] = np.clip(out[..., 1] * 0.98, 0.0, 1.0)
        out[..., 2] = np.clip(out[..., 2] * 0.95 + 0.015 * (1.0 - y[..., 0]), 0.0, 1.0)
        return out

    if lut_id == "kodak_gold":
        out = rgb.copy()
        out[..., 0] = np.clip(out[..., 0] * 1.07 + 0.015, 0.0, 1.0)
        out[..., 1] = np.clip(out[..., 1] * 1.02 + 0.008, 0.0, 1.0)
        out[..., 2] = np.clip(out[..., 2] * 0.89 + 0.01, 0.0, 1.0)
        out = np.clip(y + (out - y) * 1.10, 0.0, 1.0)
        out = np.clip(out + 0.10 * out * (1.0 - out) * (2.0 * out - 1.0), 0.0, 1.0)
        return out

    if lut_id == "ilford_hp5":
        bw = 0.34 * rgb[..., 0] + 0.56 * rgb[..., 1] + 0.10 * rgb[..., 2]
        bw = np.clip(bw * 0.96 + 0.02, 0.0, 1.0)
        bw = np.clip(bw + 0.24 * bw * (1.0 - bw) * (2.0 * bw - 1.0), 0.0, 1.0)
        return np.stack([bw, bw, bw], axis=-1)

    return rgb

def apply_lut(rgb: np.ndarray, lut_id: str, strength: float) -> np.ndarray:
    if not lut_id or lut_id == "none" or strength <= 0.5:
        return rgb
    amt = float(np.clip(strength / 100.0, 0.0, 1.0))

    if lut_id.startswith("cube:"):
        fname = Path(lut_id[5:]).name
        path = (LUTS_DIR / fname).resolve()
        if path.parent != LUTS_DIR.resolve() or not path.is_file():
            return rgb
        table, dmin, dmax = load_cube_lut(str(path), path.stat().st_mtime)
        graded = _apply_3d_lut_trilinear(rgb, table, dmin, dmax)
    else:
        graded = _apply_builtin_film(rgb, lut_id)

    return np.clip(rgb * (1.0 - amt) + graded * amt, 0.0, 1.0)
