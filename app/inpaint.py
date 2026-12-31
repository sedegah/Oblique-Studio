from __future__ import annotations

from typing import Any

import numpy as np

from .config import LAMA_WEIGHTS

try:
    import cv2
except ImportError:
    cv2 = None

_LAMA_SESSION: Any = None
_LAMA_CHECKED = False

def _get_lama_session():
    global _LAMA_SESSION, _LAMA_CHECKED
    if _LAMA_CHECKED:
        return _LAMA_SESSION
    _LAMA_CHECKED = True
    if not LAMA_WEIGHTS.exists() or LAMA_WEIGHTS.stat().st_size < 10_000_000:
        return None
    try:
        from .onnx_runtime import _create_session

        _LAMA_SESSION = _create_session(LAMA_WEIGHTS)
    except Exception:
        _LAMA_SESSION = None
    return _LAMA_SESSION

def lama_available() -> bool:
    return LAMA_WEIGHTS.exists() and LAMA_WEIGHTS.stat().st_size >= 10_000_000

def _run_lama_patch(rgb_u8: np.ndarray, mask_u8: np.ndarray, sess) -> np.ndarray | None:
    if cv2 is None:
        return None
    try:
        h, w = rgb_u8.shape[:2]
        img_512 = cv2.resize(rgb_u8, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        m_512 = (cv2.resize(mask_u8, (512, 512), interpolation=cv2.INTER_NEAREST) > 127).astype(np.float32)
        img_in = img_512.transpose(2, 0, 1)[None, ...]
        mask_in = m_512[None, None, ...]
        inputs = {sess.get_inputs()[0].name: img_in, sess.get_inputs()[1].name: mask_in}
        out = sess.run(None, inputs)[0][0].transpose(1, 2, 0)
        if out.max() <= 1.5:
            out = out * 255.0
        out_u8 = np.clip(out, 0, 255).astype(np.uint8)
        out_full = cv2.resize(out_u8, (w, h), interpolation=cv2.INTER_CUBIC)
        alpha = cv2.GaussianBlur((mask_u8 > 127).astype(np.float32), (9, 9), 2.5)[..., None]
        return np.clip(rgb_u8.astype(np.float32) * (1.0 - alpha) + out_full.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    except Exception:
        return None

def erase_healing_spots(rgb_f32: np.ndarray, spots: list[dict[str, float]]) -> np.ndarray:
    if cv2 is None or not spots:
        return rgb_f32
    h, w = rgb_f32.shape[:2]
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
        return rgb_f32

    u8 = np.clip(rgb_f32 * 255.0, 0, 255).astype(np.uint8)
    if max_r >= 18:
        sess = _get_lama_session()
        if sess is not None:
            lama_out = _run_lama_patch(u8, mask, sess)
            if lama_out is not None:
                return lama_out.astype(np.float32) / 255.0

    flag = cv2.INPAINT_NS if max_r >= 22 else cv2.INPAINT_TELEA
    healed = cv2.inpaint(u8, mask, inpaintRadius=max(3, min(16, max_r)), flags=flag)
    return healed.astype(np.float32) / 255.0
