from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import base64
import io

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None

FFHQ_5PT_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)

@dataclass
class DetectedFace:
    bbox: tuple[float, float, float, float]
    landmarks: np.ndarray
    score: float

def _build_feathered_mask(size: int = 512) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.float32)
    margin = int(size * 0.08)
    mask[margin : size - margin, margin : size - margin] = 1.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cy, cx = size * 0.5, size * 0.5
    ry, rx = size * 0.44, size * 0.42
    ell = np.clip(1.0 - (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 - 0.65) / 0.35, 0.0, 1.0)
    mask = mask * ell
    if cv2 is not None:
        k = max(31, (size // 8) | 1)
        mask = cv2.GaussianBlur(mask, (k, k), sigmaX=size * 0.055)
    return np.clip(mask, 0.0, 1.0)

def _build_eye_mask_512() -> np.ndarray:
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    mask = np.zeros((512, 512), dtype=np.float32)
    for ex, ey in (FFHQ_5PT_512[0], FFHQ_5PT_512[1]):
        dist = ((xx - ex) / 48.0) ** 2 + ((yy - ey) / 30.0) ** 2
        mask = np.maximum(mask, np.exp(-dist * 1.4))
    return np.clip(mask, 0.0, 1.0)

def _match_face_lighting(restored: np.ndarray, original: np.ndarray, mask: np.ndarray, strength: float = 0.22) -> np.ndarray:
    if strength <= 0.01:
        return restored
    w = mask > 0.35
    if w.sum() < 100:
        return restored
    out = restored.astype(np.float32)
    orig = original.astype(np.float32)
    for ch in range(3):
        m_r, s_r = out[..., ch][w].mean(), out[..., ch][w].std() + 1e-5
        m_o, s_o = orig[..., ch][w].mean(), orig[..., ch][w].std() + 1e-5
        ratio = float(np.clip(s_o / s_r, 0.78, 1.25))
        matched = (out[..., ch] - m_r) * ratio + m_o
        out[..., ch] = out[..., ch] * (1.0 - strength) + matched * strength
    out_u8 = np.clip(out, 0.0, 255.0).astype(np.uint8)
    if cv2 is not None:
        r_lab = cv2.cvtColor(out_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        o_lab = cv2.cvtColor(original, cv2.COLOR_RGB2LAB).astype(np.float32)
        for ch in (1, 2):
            diff = r_lab[..., ch] - o_lab[..., ch]
            r_lab[..., ch] = o_lab[..., ch] + np.clip(diff, -14.0, 14.0)
        out_u8 = cv2.cvtColor(np.clip(r_lab, 0.0, 255.0).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out_u8

def _optical_portrait_refine_512(face_rgb: np.ndarray, fidelity: float, eye_mask: np.ndarray) -> np.ndarray:
    strength = float(np.clip(1.0 - 0.55 * fidelity, 0.25, 0.95))
    f = face_rgb.astype(np.float32) / 255.0

    low_freq = cv2.bilateralFilter(f, d=7, sigmaColor=0.09, sigmaSpace=6.0)
    high_freq = f - cv2.GaussianBlur(f, (0, 0), sigmaX=1.4)
    clean = np.clip(low_freq + high_freq * (0.85 + 0.55 * strength), 0.0, 1.0)

    eye_blur = cv2.GaussianBlur(clean, (0, 0), sigmaX=2.2)
    eye_detail = clean - eye_blur
    eye_boost = clean + eye_detail * (0.95 * strength)
    eye_boost = np.clip(eye_boost + 0.04 * strength * eye_boost * (1.0 - eye_boost), 0.0, 1.0)
    clean = clean * (1.0 - eye_mask[..., None]) + eye_boost * eye_mask[..., None]

    luma = 0.2126 * clean[..., 0] + 0.7152 * clean[..., 1] + 0.0722 * clean[..., 2]
    mean_luma = float(luma[96:416, 96:416].mean())
    if mean_luma < 0.42:
        lift = min(0.32, (0.42 - mean_luma) * 0.85) * strength
        clean = np.clip(clean + lift * clean * (1.0 - clean) * 1.8, 0.0, 1.0)

    return np.clip(clean * 255.0, 0.0, 255.0).astype(np.uint8)

class FaceRestorer:

    def __init__(self, yunet_path: Path, codeformer_model=None, device: str = "cpu") -> None:
        if cv2 is None:
            raise RuntimeError("OpenCV (opencv-python-headless) is required for face detection.")
        if not yunet_path.exists():
            raise FileNotFoundError(f"YuNet weights missing at {yunet_path}")
        self.yunet_path = str(yunet_path)
        self.model = codeformer_model
        self.device = device
        self._mask_512 = _build_feathered_mask(512)
        self._eye_mask_512 = _build_eye_mask_512()

    @property
    def mode_name(self) -> str:
        return "codeformer" if self.model is not None else "optical"

    def detect_faces(self, rgb_u8: np.ndarray, score_threshold: float = 0.58) -> list[DetectedFace]:
        h, w = rgb_u8.shape[:2]
        max_side = 1280
        scale = 1.0
        bgr = rgb_u8[..., ::-1]
        if max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            det_w, det_h = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
            det_img = cv2.resize(bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
        else:
            det_w, det_h = w, h
            det_img = bgr

        detector = cv2.FaceDetectorYN.create(
            self.yunet_path,
            "",
            (det_w, det_h),
            score_threshold=score_threshold,
            nms_threshold=0.3,
            top_k=50,
        )
        _, raw = detector.detect(det_img)
        if raw is None or len(raw) == 0:
            return []

        inv = 1.0 / scale
        faces: list[DetectedFace] = []
        for row in raw:
            x, y, fw, fh = row[0] * inv, row[1] * inv, row[2] * inv, row[3] * inv
            if min(fw, fh) < 24:
                continue
            lm = np.array(
                [
                    [row[4] * inv, row[5] * inv],
                    [row[6] * inv, row[7] * inv],
                    [row[8] * inv, row[9] * inv],
                    [row[10] * inv, row[11] * inv],
                    [row[12] * inv, row[13] * inv],
                ],
                dtype=np.float32,
            )
            faces.append(DetectedFace(bbox=(x, y, fw, fh), landmarks=lm, score=float(row[14])))

        faces.sort(key=lambda f: f.bbox[2] * f.bbox[3], reverse=True)
        return faces

    def inspect_faces(self, image: Image.Image) -> list[dict[str, Any]]:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        faces = self.detect_faces(rgb)
        h, w = rgb.shape[:2]
        out: list[dict[str, Any]] = []
        for idx, face in enumerate(faces):
            x, y, fw, fh = face.bbox
            pad = max(fw, fh) * 0.25
            x1 = max(0, int(round(x - pad)))
            y1 = max(0, int(round(y - pad)))
            x2 = min(w, int(round(x + fw + pad)))
            y2 = min(h, int(round(y + fh + pad)))
            crop = Image.fromarray(rgb[y1:y2, x1:x2], mode="RGB").resize((84, 84), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            crop.save(buf, format="JPEG", quality=85)
            thumb = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            out.append(
                {
                    "id": str(idx),
                    "bbox": [round(float(x), 1), round(float(y), 1), round(float(fw), 1), round(float(fh), 1)],
                    "score": round(float(face.score), 3),
                    "thumb": thumb,
                }
            )
        return out

    def restore_image(
        self,
        image: Image.Image,
        fidelity: float = 0.65,
        blend: float = 0.92,
        face_overrides: dict[str, dict[str, Any]] | None = None,
        source_image: Image.Image | None = None,
    ) -> tuple[Image.Image, int, str]:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        if source_image is not None:
            src_img = source_image.convert("RGB")
            if src_img.size != (w, h):
                src_img = src_img.resize((w, h), Image.Resampling.BICUBIC)
            src_rgb = np.asarray(src_img, dtype=np.uint8)
        else:
            src_rgb = rgb

        faces = self.detect_faces(src_rgb)
        if not faces:
            faces = self.detect_faces(rgb)
        if not faces:
            return image, 0, self.mode_name

        canvas = rgb.astype(np.float32)
        overrides = face_overrides or {}
        restored_count = 0

        for idx, face in enumerate(faces):
            ov = overrides.get(str(idx), {})
            if ov.get("enabled") is False:
                continue
            face_fid = float(np.clip(ov.get("fidelity", fidelity), 0.0, 1.0))

            affine, _ = cv2.estimateAffinePartial2D(
                face.landmarks,
                FFHQ_5PT_512,
                method=cv2.LMEDS,
            )
            if affine is None:
                continue

            aligned_orig = cv2.warpAffine(
                src_rgb,
                affine,
                (512, 512),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REFLECT_101,
            )

            if self.model is not None:
                if hasattr(self.model, "restore_face_rgb"):
                    restored_512 = self.model.restore_face_rgb(aligned_orig, fidelity=face_fid)
                else:
                    from .codeformer import restore_face_rgb

                    restored_512 = restore_face_rgb(self.model, aligned_orig, fidelity=face_fid, device=self.device)
                restored_512 = _match_face_lighting(restored_512, aligned_orig, self._mask_512, strength=0.22)
            else:
                restored_512 = _optical_portrait_refine_512(aligned_orig, fidelity=face_fid, eye_mask=self._eye_mask_512)

            inv_affine = cv2.invertAffineTransform(affine)
            warped_face = cv2.warpAffine(
                restored_512,
                inv_affine,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
            warped_mask = cv2.warpAffine(
                self._mask_512,
                inv_affine,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            alpha = np.clip(warped_mask * float(np.clip(blend, 0.0, 1.0)), 0.0, 1.0)[..., None]
            canvas = canvas * (1.0 - alpha) + warped_face.astype(np.float32) * alpha
            restored_count += 1

        out_u8 = np.clip(canvas, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(out_u8, mode="RGB"), restored_count, self.mode_name
