from __future__ import annotations

from collections import OrderedDict
import hashlib
from typing import Any

import numpy as np

from PIL import Image

from .config import U2NET_WEIGHTS, YUNET_WEIGHTS

try:
    import cv2
except ImportError:
    cv2 = None

_U2NET_SESSION: Any = None


def _get_u2net_session():
    global _U2NET_SESSION
    if _U2NET_SESSION is not None:
        return _U2NET_SESSION
    if not U2NET_WEIGHTS.exists():
        return None
    try:
        from .onnx_runtime import _create_session

        _U2NET_SESSION = _create_session(U2NET_WEIGHTS)
        return _U2NET_SESSION
    except Exception:
        return None

_MASK_CACHE: OrderedDict[str, np.ndarray] = OrderedDict()
_MASK_CACHE_MAX = 12

def _image_fingerprint(rgb_f32: np.ndarray, mtype: str) -> str:
    h, w = rgb_f32.shape[:2]
    sample = rgb_f32[:: max(1, h // 16), :: max(1, w // 16), :].tobytes()
    return f"{mtype}:{w}x{h}:" + hashlib.md5(sample).hexdigest()[:12]

def _build_face_mask(rgb_f32: np.ndarray) -> np.ndarray:
    h, w = rgb_f32.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    if cv2 is None or not YUNET_WEIGHTS.exists():
        return mask

    rgb_u8 = np.clip(rgb_f32 * 255.0, 0, 255).astype(np.uint8)
    max_side = 1024
    scale = min(1.0, max_side / float(max(h, w)))
    dw, dh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    det = cv2.FaceDetectorYN.create(str(YUNET_WEIGHTS), "", (dw, dh), 0.55, 0.3, 50)
    _, raw = det.detect(cv2.resize(rgb_u8[..., ::-1], (dw, dh), interpolation=cv2.INTER_AREA))
    if raw is None or len(raw) == 0:
        return mask

    inv = 1.0 / scale
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for row in raw:
        fx, fy, fw, fh = row[0] * inv, row[1] * inv, row[2] * inv, row[3] * inv
        cx = fx + fw * 0.5
        cy = fy + fh * 0.48
        rx = max(12.0, fw * 0.72)
        ry = max(14.0, fh * 0.80)
        d = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        m = np.clip(1.0 - (d - 0.55) / 0.55, 0.0, 1.0)
        mask = np.maximum(mask, m)

    k = max(15, (min(h, w) // 28) | 1)
    return cv2.GaussianBlur(mask, (k, k), sigmaX=k * 0.35)

def _build_subject_mask(rgb_f32: np.ndarray) -> np.ndarray:
    h, w = rgb_f32.shape[:2]
    if cv2 is None:
        return np.ones((h, w), dtype=np.float32)

    if U2NET_WEIGHTS.exists():
        try:
            sess = _get_u2net_session()
            inp_320 = cv2.resize(rgb_f32, (320, 320), interpolation=cv2.INTER_AREA).astype(np.float32)
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            norm = (inp_320 - mean) / std
            if sess is not None:
                inp_name = sess.get_inputs()[0].name
                pred = sess.run(None, {inp_name: norm.transpose(2, 0, 1)[None, ...]})[0][0, 0]
            else:
                net = cv2.dnn.readNetFromONNX(str(U2NET_WEIGHTS))
                net.setInput(norm.transpose(2, 0, 1)[None, ...])
                pred = net.forward()[0, 0]
            lo, hi = float(pred.min()), float(pred.max())
            pred = (pred - lo) / max(1e-6, hi - lo)
            mask = cv2.resize(pred.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            mask = np.clip((mask - 0.12) / 0.76, 0.0, 1.0)
            return mask
        except Exception:
            pass

    proxy_max = 360
    scale = min(1.0, proxy_max / float(max(h, w)))
    pw, ph = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    small_bgr = cv2.resize(np.clip(rgb_f32 * 255.0, 0, 255).astype(np.uint8)[..., ::-1], (pw, ph), interpolation=cv2.INTER_AREA)

    gc_mask = np.full((ph, pw), cv2.GC_PR_BGD, dtype=np.uint8)
    b = max(4, min(pw, ph) // 18)
    gc_mask[:b, :] = cv2.GC_BGD
    gc_mask[:, :b] = cv2.GC_BGD
    gc_mask[:, -b:] = cv2.GC_BGD

    seeded_by_face = False
    if YUNET_WEIGHTS.exists():
        det = cv2.FaceDetectorYN.create(str(YUNET_WEIGHTS), "", (pw, ph), 0.55, 0.3, 20)
        _, raw = det.detect(small_bgr)
        if raw is not None and len(raw) > 0:
            seeded_by_face = True
            for row in raw:
                fx, fy, fw, fh = row[0], row[1], row[2], row[3]
                cx, cy = int(fx + fw * 0.5), int(fy + fh * 0.5)
                cv2.ellipse(gc_mask, (cx, cy), (max(3, int(fw * 0.42)), max(4, int(fh * 0.50))), 0, 0, 360, cv2.GC_FGD, -1)
                cv2.ellipse(gc_mask, (cx, int(fy + fh * 0.35)), (max(5, int(fw * 0.85)), max(6, int(fh * 0.95))), 0, 0, 360, cv2.GC_PR_FGD, -1)
                torso_top = max(0, int(fy + fh * 0.85))
                torso_x1 = max(0, int(cx - fw * 1.45))
                torso_x2 = min(pw - 1, int(cx + fw * 1.45))
                gc_mask[torso_top:ph, torso_x1:torso_x2] = np.where(
                    gc_mask[torso_top:ph, torso_x1:torso_x2] == cv2.GC_FGD,
                    cv2.GC_FGD,
                    cv2.GC_PR_FGD,
                )

    if not seeded_by_face:
        rx1, ry1 = int(pw * 0.16), int(ph * 0.12)
        rx2, ry2 = int(pw * 0.84), int(ph * 0.92)
        gc_mask[ry1:ry2, rx1:rx2] = cv2.GC_PR_FGD
        cv2.ellipse(gc_mask, (pw // 2, ph // 2), (pw // 5, ph // 4), 0, 0, 360, cv2.GC_FGD, -1)

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small_bgr, gc_mask, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
        fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
    except Exception:
        fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)

    fg = cv2.GaussianBlur(fg, (9, 9), sigmaX=2.8)
    mask = cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(mask, 0.0, 1.0)

def _build_radial_mask(h: int, w: int, cfg: dict[str, Any]) -> np.ndarray:
    cx = float(cfg.get("cx", 0.5))
    cy = float(cfg.get("cy", 0.5))
    rx = max(0.05, float(cfg.get("rx", 0.35)))
    ry = max(0.05, float(cfg.get("ry", 0.35)))
    feather = max(0.05, float(cfg.get("feather", 0.45)))
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    inner = max(0.0, 1.0 - feather)
    return np.clip(1.0 - (d - inner) / max(0.05, 1.0 - inner), 0.0, 1.0)

def _build_linear_mask(h: int, w: int, cfg: dict[str, Any]) -> np.ndarray:
    x1 = float(cfg.get("x1", 0.5))
    y1 = float(cfg.get("y1", 0.0))
    x2 = float(cfg.get("x2", 0.5))
    y2 = float(cfg.get("y2", 0.6))
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    vx, vy = x2 - x1, y2 - y1
    denom = max(1e-5, vx * vx + vy * vy)
    t = ((xx - x1) * vx + (yy - y1) * vy) / denom
    return np.clip(1.0 - t, 0.0, 1.0)

def _lens_bokeh_blur(rgb: np.ndarray, amount: float) -> np.ndarray:
    if cv2 is None or amount <= 0.5:
        return rgb
    h, w = rgb.shape[:2]
    scale = max(1.0, min(h, w) / 1000.0)
    radius = max(2, int(round((amount / 100.0) * 18.0 * scale)))
    ksize = radius * 2 + 1
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    kernel = ((xx * xx + yy * yy) <= radius * radius).astype(np.float32)
    kernel /= max(1.0, float(kernel.sum()))

    lin = np.power(np.clip(rgb, 0.0, 1.0), 2.2)
    blurred = cv2.filter2D(lin, -1, kernel, borderType=cv2.BORDER_REFLECT)
    return np.power(np.clip(blurred, 0.0, 1.0), 1.0 / 2.2)

def compute_mask_array(rgb: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    mtype = str(cfg.get("type", "none")).lower()
    h, w = rgb.shape[:2]
    if mtype in ("face", "background", "subject"):
        base_kind = "face" if mtype == "face" else "subject"
        cache_key = _image_fingerprint(rgb, base_kind)
        cached = _MASK_CACHE.get(cache_key)
        if cached is not None:
            _MASK_CACHE.move_to_end(cache_key)
            base_mask = cached
        else:
            base_mask = _build_face_mask(rgb) if base_kind == "face" else _build_subject_mask(rgb)
            _MASK_CACHE[cache_key] = base_mask
            while len(_MASK_CACHE) > _MASK_CACHE_MAX:
                _MASK_CACHE.popitem(last=False)
        mask = (1.0 - base_mask) if mtype == "background" else base_mask
    elif mtype == "radial":
        mask = _build_radial_mask(h, w, cfg)
    elif mtype == "linear":
        mask = _build_linear_mask(h, w, cfg)
    else:
        return np.zeros((h, w), dtype=np.float32)

    if bool(cfg.get("invert", False)):
        mask = 1.0 - mask
    return np.clip(mask, 0.0, 1.0)

def apply_mask_stack(rgb: np.ndarray, masks: list[dict[str, Any]]) -> np.ndarray:
    out = rgb
    for cfg in masks:
        if not isinstance(cfg, dict) or cfg.get("enabled") is False:
            continue
        out = apply_selective_mask(out, cfg)
    return out

def build_rubylith_overlay(rgb_f32: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    mask = compute_mask_array(rgb_f32, cfg)
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = 235
    rgba[..., 1] = 28
    rgba[..., 2] = 36
    rgba[..., 3] = np.clip(mask * 135.0, 0.0, 180.0).astype(np.uint8)
    return rgba

def apply_selective_mask(rgb: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    mtype = str(cfg.get("type", "none")).lower()
    if mtype == "none":
        return rgb

    exposure = float(cfg.get("exposure", 0.0))
    warmth = float(cfg.get("warmth", 0.0))
    clarity = float(cfg.get("clarity", 0.0))
    saturation = float(cfg.get("saturation", 0.0))
    bokeh = float(cfg.get("bokeh", 0.0))
    if (
        abs(exposure) < 0.01
        and abs(warmth) < 0.5
        and abs(clarity) < 0.5
        and abs(saturation) < 0.5
        and bokeh < 0.5
    ):
        return rgb

    h, w = rgb.shape[:2]
    mask = compute_mask_array(rgb, cfg)

    if float(mask.max()) < 0.01:
        return rgb

    edited = rgb.copy()
    if bokeh >= 0.5:
        edited = _lens_bokeh_blur(edited, bokeh)

    if abs(exposure) >= 0.01:
        ev = float(np.clip(exposure, -2.5, 2.5))
        lin = np.power(np.clip(edited, 0.0, 1.0), 2.2) * (2.0 ** ev)
        over = np.maximum(0.0, lin - 0.85)
        lin = np.where(lin > 0.85, 0.85 + over / (1.0 + over * 1.4), lin)
        edited = np.power(np.clip(lin, 0.0, 1.0), 1.0 / 2.2)

    if abs(warmth) >= 0.5:
        wt = float(np.clip(warmth / 100.0, -1.0, 1.0)) * 0.14
        edited[..., 0] = np.clip(edited[..., 0] * (1.0 + wt), 0.0, 1.0)
        edited[..., 2] = np.clip(edited[..., 2] * (1.0 - wt), 0.0, 1.0)

    if abs(clarity) >= 0.5 and cv2 is not None:
        cl = float(np.clip(clarity / 100.0, -1.0, 1.0))
        sig = max(1.0, 8.0 * max(1.0, min(h, w) / 1000.0))
        blur = cv2.GaussianBlur(edited, (0, 0), sigmaX=sig, borderType=cv2.BORDER_REFLECT)
        edited = np.clip(edited + (edited - blur) * (0.35 * cl), 0.0, 1.0)

    if abs(saturation) >= 0.5:
        sa = float(np.clip(saturation / 100.0, -1.0, 1.0))
        y = (0.2126 * edited[..., 0] + 0.7152 * edited[..., 1] + 0.0722 * edited[..., 2])[..., None]
        edited = np.clip(y + (edited - y) * (1.0 + sa * 0.85), 0.0, 1.0)

    m3 = mask[..., None]
    return np.clip(rgb * (1.0 - m3) + edited * m3, 0.0, 1.0)
