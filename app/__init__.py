from .config import (
    CODEFORMER_WEIGHTS,
    DATA_DIR,
    OBLIQUE_CHECKPOINT,
    ORIGINALS_DIR,
    REALESRGAN_WDN_WEIGHTS,
    REALESRGAN_WEIGHTS,
    RESULTS_DIR,
    SAMPLES_DIR,
    TRAINING_DIR,
    WEIGHTS_DIR,
    YUNET_WEIGHTS,
    ensure_dirs,
)
from .enhance import EnhanceOptions, instant_oblique_enhance
from .face_restore import FaceRestorer
from .pipeline import EnhanceResult, ObliquePipeline
from .session_store import DocumentStore, ObliqueDocument
from .studio_engine import EditParams, PRESET_LIBRARY, compute_histogram, process_parametric_edits

try:
    from .oblique_net import ObliqueNet, enhance_tensor_tiled
    from .realesrgan import SRVGGNetCompact, load_realesrgan_compact, upscale_image_realesrgan
    from .codeformer import CodeFormer, load_codeformer, restore_face_rgb
except ImportError:
    ObliqueNet = None
    enhance_tensor_tiled = None
    SRVGGNetCompact = None
    load_realesrgan_compact = None
    upscale_image_realesrgan = None
    CodeFormer = None
    load_codeformer = None
    restore_face_rgb = None

__all__ = [
    "CODEFORMER_WEIGHTS",
    "CodeFormer",
    "DATA_DIR",
    "DocumentStore",
    "EditParams",
    "EnhanceOptions",
    "EnhanceResult",
    "FaceRestorer",
    "OBLIQUE_CHECKPOINT",
    "ORIGINALS_DIR",
    "ObliqueDocument",
    "ObliqueNet",
    "ObliquePipeline",
    "PRESET_LIBRARY",
    "REALESRGAN_WDN_WEIGHTS",
    "REALESRGAN_WEIGHTS",
    "RESULTS_DIR",
    "SAMPLES_DIR",
    "SRVGGNetCompact",
    "TRAINING_DIR",
    "WEIGHTS_DIR",
    "YUNET_WEIGHTS",
    "compute_histogram",
    "enhance_tensor_tiled",
    "ensure_dirs",
    "instant_oblique_enhance",
    "load_codeformer",
    "load_realesrgan_compact",
    "process_parametric_edits",
    "restore_face_rgb",
    "upscale_image_realesrgan",
]
