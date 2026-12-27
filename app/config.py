from __future__ import annotations

import sys
from pathlib import Path

if getattr(sys, "frozen", False):
    ROOT = Path(sys.executable).resolve().parent
else:
    ROOT = Path(__file__).resolve().parent.parent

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

DATA_DIR = ROOT / "data"
ORIGINALS_DIR = DATA_DIR / "originals"
RESULTS_DIR = DATA_DIR / "results"
EXPORT_DIR = Path.home() / "Pictures" / "Oblique"
TRAINING_DIR = DATA_DIR / "training"
PRESETS_DIR = DATA_DIR / "presets"
LUTS_DIR = DATA_DIR / "luts"
PREVIEWS_DIR = ROOT / "runs" / "previews"

RAW_EXTS = {".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"} | RAW_EXTS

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
    for folder in (WEIGHTS_DIR, ORIGINALS_DIR, RESULTS_DIR, EXPORT_DIR, TRAINING_DIR, PRESETS_DIR, LUTS_DIR, SAMPLES_DIR):
        folder.mkdir(parents=True, exist_ok=True)
