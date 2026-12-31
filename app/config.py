from __future__ import annotations

import os
import sys
from pathlib import Path

_env_root = os.environ.get("OBLIQUE_APP_ROOT", "").strip()
if _env_root:
    ROOT = Path(_env_root).resolve()
elif getattr(sys, "frozen", False):
    ROOT = Path(sys.executable).resolve().parent
else:
    ROOT = Path(__file__).resolve().parent.parent


def _is_packaged_or_readonly(path: Path) -> bool:
    if os.environ.get("OBLIQUE_STORE_MODE") == "1":
        return True
    s = str(path).lower()
    if "windowsapps" in s or "\\program files\\" in s or "\\program files (x86)\\" in s:
        return True
    return False


def _resolve_data_dir() -> Path:
    if _is_packaged_or_readonly(ROOT):
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
        return base / "Oblique" / "data"
    return ROOT / "data"


WEIGHTS_DIR = ROOT / "weights"
OBLIQUE_CHECKPOINT = WEIGHTS_DIR / "oblique_best.pt"
OBLIQUE_ONNX = WEIGHTS_DIR / "oblique_best.onnx"
REALESRGAN_WEIGHTS = WEIGHTS_DIR / "realesr-general-x4v3.pth"
REALESRGAN_WDN_WEIGHTS = WEIGHTS_DIR / "realesr-general-wdn-x4v3.pth"
REALESRGAN_ONNX = WEIGHTS_DIR / "realesr-general-x4v3.onnx"
CODEFORMER_WEIGHTS = WEIGHTS_DIR / "codeformer.pth"
CODEFORMER_ONNX = WEIGHTS_DIR / "codeformer.onnx"
YUNET_WEIGHTS = WEIGHTS_DIR / "face_detection_yunet_2023mar.onnx"
U2NET_WEIGHTS = WEIGHTS_DIR / "u2netp.onnx"
LAMA_WEIGHTS = WEIGHTS_DIR / "lama_fp32.onnx"
WATERMARK_LOGO = ROOT / "web" / "brand" / "png" / "horizontal-white.png"

WEB_DIR = ROOT / "web"
WEB_INDEX = WEB_DIR / "index.html"
SAMPLES_DIR = WEB_DIR / "samples"

DATA_DIR = _resolve_data_dir()
LOGS_DIR = DATA_DIR / "logs"
ORIGINALS_DIR = DATA_DIR / "originals"
RESULTS_DIR = DATA_DIR / "results"
EXPORT_DIR = Path.home() / "Pictures" / "Oblique"
FRAMES_EXPORT_DIR = EXPORT_DIR / "Frames"
TRAINING_DIR = DATA_DIR / "training"
PRESETS_DIR = DATA_DIR / "presets"
LUTS_DIR = DATA_DIR / "luts"
LIBRARY_DIR = DATA_DIR / "library"
FRAMES_DIR = DATA_DIR / "frames"
WORKFLOWS_DIR = DATA_DIR / "workflows"
PREVIEWS_DIR = DATA_DIR / "previews"

RAW_EXTS = {".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"} | RAW_EXTS
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}

SAMPLE_METADATA: dict[str, dict[str, str]] = {
    "neon-muse.jpg": {
        "title": "Neon Muse",
        "preset": "oblique_night",
        "tag": "Night Portrait",
    },
    "portrait-crimson.jpg": {
        "title": "Crimson Portrait",
        "preset": "oblique_portrait",
        "tag": "Portrait",
    },
    "after-hours.jpg": {
        "title": "After Hours",
        "preset": "oblique_night",
        "tag": "Low Light",
    },
    "city-dusk.jpg": {
        "title": "City Dusk",
        "preset": "oblique_editorial",
        "tag": "Cityscape",
    },
}


def ensure_dirs() -> None:
    writable_dirs = (
        DATA_DIR,
        LOGS_DIR,
        ORIGINALS_DIR,
        RESULTS_DIR,
        EXPORT_DIR,
        FRAMES_EXPORT_DIR,
        PRESETS_DIR,
        LUTS_DIR,
        LIBRARY_DIR,
        FRAMES_DIR,
        WORKFLOWS_DIR,
        PREVIEWS_DIR,
    )
    for folder in writable_dirs:
        folder.mkdir(parents=True, exist_ok=True)
    if not _is_packaged_or_readonly(ROOT):
        for folder in (WEIGHTS_DIR, TRAINING_DIR, SAMPLES_DIR):
            folder.mkdir(parents=True, exist_ok=True)
