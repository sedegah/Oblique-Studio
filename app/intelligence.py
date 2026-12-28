from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from .config import YUNET_WEIGHTS

_YUNET_DETECTOR: Any = None


def _get_yunet(w: int, h: int) -> Any:
    global _YUNET_DETECTOR
    if not YUNET_WEIGHTS.is_file():
        return None
    if _YUNET_DETECTOR is None:
        try:
            _YUNET_DETECTOR = cv2.FaceDetectorYN.create(str(YUNET_WEIGHTS), "", (w, h), 0.72, 0.3, 10)
        except Exception:
            _YUNET_DETECTOR = False
            return None
    if _YUNET_DETECTOR is False:
        return None
    try:
        _YUNET_DETECTOR.setInputSize((w, h))
        return _YUNET_DETECTOR
    except Exception:
        return None


def compute_dhash(img_rgb: np.ndarray) -> str:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY) if img_rgb.ndim == 3 else img_rgb
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return f"{bits:016x}"


def hamming_distance(h1: str, h2: str) -> int:
    try:
        return bin(int(h1, 16) ^ int(h2, 16)).count("1")
    except Exception:
        return 64


def analyze_image_quality(img: Image.Image | np.ndarray) -> dict[str, Any]:
    if isinstance(img, Image.Image):
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    else:
        rgb = img[:, :, :3] if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    h, w = rgb.shape[:2]
    scale = min(1.0, 640.0 / max(1, max(h, w)))
    small = cv2.resize(rgb, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness = float(np.clip((np.log1p(lap_var) / np.log1p(900.0)) * 100.0, 0.0, 100.0))
    is_blurry = sharpness < 38.0

    mean_luma = float(np.mean(gray))
    dark_pct = float(np.mean(gray < 14) * 100.0)
    bright_pct = float(np.mean(gray > 242) * 100.0)
    luma_penalty = abs(mean_luma - 124.0) / 124.0 * 52.0
    clip_penalty = min(35.0, (dark_pct + bright_pct) * 0.7)
    exposure_score = float(np.clip(100.0 - luma_penalty - clip_penalty, 0.0, 100.0))
    is_underexposed = mean_luma < 68.0 or dark_pct > 28.0
    is_overexposed = mean_luma > 195.0 or bright_pct > 22.0

    edges = cv2.Canny(gray, 60, 160).astype(np.float32) / 255.0
    sh, sw = edges.shape
    thirds_mask = np.zeros_like(edges)
    for ry in (sh // 3, (2 * sh) // 3):
        for rx in (sw // 3, (2 * sw) // 3):
            cv2.circle(thirds_mask, (rx, ry), max(12, min(sh, sw) // 7), 1.0, -1)
    total_e = float(edges.sum()) + 1e-5
    thirds_ratio = float((edges * thirds_mask).sum()) / total_e
    composition_score = float(np.clip(45.0 + thirds_ratio * 135.0, 20.0, 100.0))

    faces: list[dict[str, float]] = []
    det = _get_yunet(small.shape[1], small.shape[0])
    if det is not None:
        try:
            _, raw_faces = det.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
            if raw_faces is not None:
                for row in raw_faces:
                    faces.append(
                        {
                            "x": round(float(row[0]) / small.shape[1], 4),
                            "y": round(float(row[1]) / small.shape[0], 4),
                            "w": round(float(row[2]) / small.shape[1], 4),
                            "h": round(float(row[3]) / small.shape[0], 4),
                            "score": round(float(row[14]), 3),
                        }
                    )
        except Exception:
            pass

    face_bonus = 6.0 if faces else 0.0
    quality_score = float(np.clip(sharpness * 0.50 + exposure_score * 0.34 + composition_score * 0.16 + face_bonus, 0.0, 100.0))

    issues: list[str] = []
    if is_blurry:
        issues.append("Soft / blurry detail")
    if is_underexposed:
        issues.append("Underexposed / dark shadows")
    if is_overexposed:
        issues.append("Overexposed highlights")
    verdict = "Sharp & well-balanced" if not issues else " · ".join(issues)

    return {
        "width": int(w),
        "height": int(h),
        "sharpness": round(sharpness, 1),
        "is_blurry": bool(is_blurry),
        "exposure_score": round(exposure_score, 1),
        "mean_luma": round(mean_luma, 1),
        "dark_clip_pct": round(dark_pct, 1),
        "bright_clip_pct": round(bright_pct, 1),
        "is_underexposed": bool(is_underexposed),
        "is_overexposed": bool(is_overexposed),
        "composition_score": round(composition_score, 1),
        "face_count": len(faces),
        "faces": faces,
        "dhash": compute_dhash(small),
        "quality_score": round(quality_score, 1),
        "verdict": verdict,
    }


def interpret_command(prompt: str, current_params: dict[str, Any], analysis: dict[str, Any] | None = None) -> dict[str, Any]:
    text = (prompt or "").strip().lower()
    patch: dict[str, Any] = {}
    actions: list[str] = []
    trigger: str | None = None

    if any(k in text for k in ("remove background", "remove bg", "cutout", "cut out", "transparent")) or (
        "background" in text and any(v in text for v in ("remove", "erase", "delete", "clear"))
    ):
        patch["remove_bg"] = True
        actions.append("Enable 1-click U2-Net background removal (transparent PNG)")

    if any(k in text for k in ("sharp", "clear", "unblur", "blur", "crisp", "detail", "upscale", "hd", "4x")):
        patch["ai_upscale"] = "4x"
        patch["sharpen"] = max(float(current_params.get("sharpen", 0)), 58.0)
        patch["sharpen_masking"] = max(float(current_params.get("sharpen_masking", 0)), 42.0)
        patch["clarity"] = max(float(current_params.get("clarity", 0)), 22.0)
        patch["face_restore"] = True
        actions.append("Enable 4x Real-ESRGAN super-resolution + luminance sharpening")

    if any(k in text for k in ("old photo", "restore", "vintage", "damage", "face", "portrait")):
        patch["face_restore"] = True
        patch["face_fidelity"] = 0.72
        patch["ai_upscale"] = "4x"
        patch["ai_denoise"] = 0.45
        patch["clarity"] = 18.0
        patch["contrast"] = 14.0
        actions.append("Restore facial details with CodeFormer + denoise & 4x clarity")

    if any(k in text for k in ("light", "bright", "dark", "shadow", "night", "exposure", "underexpos")):
        if analysis and analysis.get("is_overexposed"):
            patch["exposure"] = -0.45
            patch["highlights"] = -45.0
            actions.append("Recover overexposed highlights and balance exposure")
        else:
            patch["exposure"] = 0.45
            patch["shadows"] = 42.0
            patch["lowlight"] = 55.0
            patch["highlights"] = -18.0
            actions.append("Lift dark shadows and balance overall lighting")

    if any(k in text for k in ("overexpos", "too bright", "highlight", "glare")):
        patch["exposure"] = -0.4
        patch["highlights"] = -50.0
        patch["whites"] = -20.0
        actions.append("Pull back bright highlights and whites")

    if any(k in text for k in ("noise", "grain", "smooth", "clean", "denoise")):
        patch["ai_denoise"] = 0.55
        patch["denoise"] = 42.0
        actions.append("Apply AI luminance and chroma noise reduction")

    if any(k in text for k in ("warm", "golden", "sunset", "cozy")):
        patch["temperature"] = 18.0
        patch["vibrance"] = 24.0
        actions.append("Warm white balance and boost golden tones")

    if any(k in text for k in ("cool", "blue", "cold", "neon", "cyber")):
        patch["temperature"] = -16.0
        patch["vibrance"] = 28.0
        patch["contrast"] = 18.0
        actions.append("Apply cool twilight color balance and contrast")

    if any(k in text for k in ("black and white", "b&w", "bw", "monochrome", "noir", "editorial")):
        patch["saturation"] = -100.0
        patch["contrast"] = 26.0
        patch["clarity"] = 28.0
        patch["vignette"] = 22.0
        actions.append("Convert to high-contrast editorial black & white")

    if any(k in text for k in ("cinema", "cinematic", "film", "movie")):
        patch["contrast"] = 20.0
        patch["shadows"] = 15.0
        patch["highlights"] = -22.0
        patch["vignette"] = 24.0
        patch["vibrance"] = 18.0
        actions.append("Apply cinematic tone curve and subtle vignette")

    if any(k in text for k in ("video", "frame", "best moment")):
        trigger = "open_frame_select"
        actions.append("Switch to Frame Select workspace to rank best video frames")

    if not patch and not trigger:
        if analysis:
            if analysis.get("is_blurry"):
                patch["ai_upscale"] = "4x"
                patch["sharpen"] = 52.0
                actions.append("Detected soft focus -> enabled 4x clarity & sharpening")
            if analysis.get("is_underexposed"):
                patch["exposure"] = 0.4
                patch["shadows"] = 38.0
                actions.append("Detected dark exposure -> lifted shadows & exposure")
            if analysis.get("face_count", 0) > 0:
                patch["face_restore"] = True
                actions.append(f"Detected {analysis['face_count']} face(s) -> enabled CodeFormer Face AI")
        if not patch:
            patch["clarity"] = 20.0
            patch["vibrance"] = 18.0
            patch["contrast"] = 12.0
            patch["sharpen"] = 36.0
            actions.append("Applied balanced Oblique smart polish")

    return {
        "prompt": prompt,
        "summary": "; ".join(actions),
        "actions": actions,
        "params_patch": patch,
        "trigger_action": trigger,
    }
