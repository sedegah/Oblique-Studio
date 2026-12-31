from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from .config import (
    CODEFORMER_ONNX,
    CODEFORMER_WEIGHTS,
    OBLIQUE_CHECKPOINT,
    OBLIQUE_ONNX,
    REALESRGAN_ONNX,
    REALESRGAN_WDN_WEIGHTS,
    REALESRGAN_WEIGHTS,
    ROOT,
    YUNET_WEIGHTS,
)
from .enhance import EnhanceOptions, instant_oblique_enhance
from .onnx_runtime import (
    OnnxCodeFormer,
    OnnxObliqueNet,
    OnnxRealESRGAN,
    active_provider_label,
    ort_available,
)
from .studio_engine import EditParams, compute_histogram, process_parametric_edits

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_ENABLED = True
except ImportError:
    HEIF_ENABLED = False

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import torch
    from .oblique_net import ObliqueNet, enhance_tensor_tiled
    from .realesrgan import load_realesrgan_compact, upscale_image_realesrgan
    from .codeformer import load_codeformer
except ImportError:
    torch = None
    ObliqueNet = None
    enhance_tensor_tiled = None
    load_realesrgan_compact = None
    upscale_image_realesrgan = None
    load_codeformer = None

@dataclass
class EnhanceResult:
    image: Image.Image
    engine_used: str
    upscale_used: str
    face_engine: str
    faces_restored: int
    histogram: dict[str, Any] | None = None

class ObliquePipeline:

    def __init__(self) -> None:
        self._oblique_model: Any = None
        self._oblique_mtime: float | None = None
        self._oblique_meta: dict[str, Any] = {}

        self._esrgan_model: Any = None
        self._esrgan_key: tuple[float, float] | None = None

        self._codeformer_model: Any = None
        self._codeformer_mtime: float | None = None

        self._onnx_esrgan: OnnxRealESRGAN | None = None
        self._onnx_codeformer: OnnxCodeFormer | None = None
        self._onnx_oblique: OnnxObliqueNet | None = None

    def warmup_gpu(self) -> None:
        try:
            if self._load_onnx_esrgan() is None:
                self._load_realesrgan(ai_denoise=0.35)
        except Exception:
            pass
        try:
            self._load_codeformer()
        except Exception:
            pass

    def device(self) -> str:
        if torch is not None and torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _load_oblique_model(self):
        if torch is None or ObliqueNet is None or not OBLIQUE_CHECKPOINT.exists():
            self._oblique_model = None
            self._oblique_mtime = None
            return None
        mtime = OBLIQUE_CHECKPOINT.stat().st_mtime
        if self._oblique_model is not None and self._oblique_mtime == mtime:
            return self._oblique_model

        dev = self.device()
        ckpt = torch.load(OBLIQUE_CHECKPOINT, map_location=dev, weights_only=True)
        base_channels = ckpt.get("base_channels", 32) if isinstance(ckpt, dict) else 32
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model = ObliqueNet(base_channels=base_channels).to(dev)
        model.load_state_dict(state)
        model.eval()
        self._oblique_model = model
        self._oblique_mtime = mtime
        self._oblique_meta = {
            "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
            "loss": ckpt.get("loss") if isinstance(ckpt, dict) else None,
            "mode": ckpt.get("mode") if isinstance(ckpt, dict) else None,
            "base_channels": base_channels,
        }
        return model

    def _load_realesrgan(self, ai_denoise: float = 0.0):
        if torch is None or load_realesrgan_compact is None or not REALESRGAN_WEIGHTS.exists():
            self._esrgan_model = None
            self._esrgan_key = None
            return None
        dn_bucket = round(float(np.clip(ai_denoise, 0.0, 1.0)), 2)
        key = (REALESRGAN_WEIGHTS.stat().st_mtime, dn_bucket)
        if self._esrgan_model is not None and self._esrgan_key == key:
            return self._esrgan_model

        dev = self.device()
        self._esrgan_model = load_realesrgan_compact(
            REALESRGAN_WEIGHTS,
            device=dev,
            wdn_weights_path=REALESRGAN_WDN_WEIGHTS,
            denoise_strength=dn_bucket,
        )
        self._esrgan_key = key
        return self._esrgan_model

    def _load_onnx_esrgan(self) -> OnnxRealESRGAN | None:
        if not ort_available() or not REALESRGAN_ONNX.exists():
            return None
        if self._onnx_esrgan is None:
            self._onnx_esrgan = OnnxRealESRGAN(REALESRGAN_ONNX)
        return self._onnx_esrgan

    def _load_onnx_codeformer(self) -> OnnxCodeFormer | None:
        if not ort_available() or not CODEFORMER_ONNX.exists() or CODEFORMER_ONNX.stat().st_size < 100_000_000:
            return None
        if self._onnx_codeformer is None:
            self._onnx_codeformer = OnnxCodeFormer(CODEFORMER_ONNX)
        return self._onnx_codeformer

    def _load_onnx_oblique(self) -> OnnxObliqueNet | None:
        if not ort_available() or not OBLIQUE_ONNX.exists():
            return None
        if self._onnx_oblique is None:
            self._onnx_oblique = OnnxObliqueNet(OBLIQUE_ONNX)
        return self._onnx_oblique

    def _load_codeformer(self):
        onnx_cf = self._load_onnx_codeformer()
        if onnx_cf is not None:
            return onnx_cf
        if torch is None or load_codeformer is None or not CODEFORMER_WEIGHTS.exists():
            self._codeformer_model = None
            self._codeformer_mtime = None
            return None
        if CODEFORMER_WEIGHTS.stat().st_size < 300_000_000:
            return None
        mtime = CODEFORMER_WEIGHTS.stat().st_mtime
        if self._codeformer_model is not None and self._codeformer_mtime == mtime:
            return self._codeformer_model

        self._codeformer_model = load_codeformer(CODEFORMER_WEIGHTS, device=self.device())
        self._codeformer_mtime = mtime
        return self._codeformer_model

    def status(self) -> dict[str, Any]:
        cuda_ok = bool(torch is not None and torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
        ort_label = active_provider_label()
        has_ckpt = OBLIQUE_CHECKPOINT.exists() or OBLIQUE_ONNX.exists()
        has_esrgan = REALESRGAN_WEIGHTS.exists() or REALESRGAN_ONNX.exists()
        has_wdn = REALESRGAN_WDN_WEIGHTS.exists()
        has_yunet = YUNET_WEIGHTS.exists() and cv2 is not None
        has_codeformer_pt = CODEFORMER_WEIGHTS.exists() and CODEFORMER_WEIGHTS.stat().st_size >= 300_000_000
        has_codeformer_onnx = CODEFORMER_ONNX.exists() and CODEFORMER_ONNX.stat().st_size >= 100_000_000
        esrgan_ready = (REALESRGAN_ONNX.exists() and ort_available()) or (REALESRGAN_WEIGHTS.exists() and torch is not None)
        codeformer_ready = has_yunet and ((has_codeformer_onnx and ort_available()) or (has_codeformer_pt and torch is not None))
        ckpt_ready = (OBLIQUE_ONNX.exists() and ort_available()) or (OBLIQUE_CHECKPOINT.exists() and torch is not None)

        if OBLIQUE_CHECKPOINT.exists() and torch is not None and self._oblique_model is None:
            try:
                self._load_oblique_model()
            except Exception:
                pass

        return {
            "torch_installed": torch is not None,
            "onnx_runtime": ort_label,
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
            "heif_supported": HEIF_ENABLED,
            "checkpoint_ready": ckpt_ready,
            "checkpoint_path": str((OBLIQUE_ONNX if OBLIQUE_ONNX.exists() else OBLIQUE_CHECKPOINT).relative_to(ROOT)),
            "checkpoint_meta": self._oblique_meta if OBLIQUE_CHECKPOINT.exists() else None,
            "realesrgan_ready": esrgan_ready,
            "realesrgan_weights_present": has_esrgan,
            "realesrgan_wdn_present": has_wdn,
            "realesrgan_path": str((REALESRGAN_ONNX if REALESRGAN_ONNX.exists() else REALESRGAN_WEIGHTS).relative_to(ROOT)),
            "yunet_ready": has_yunet,
            "codeformer_ready": codeformer_ready,
            "codeformer_weights_present": has_codeformer_pt or has_codeformer_onnx,
            "face_restore_mode": (
                "codeformer"
                if codeformer_ready
                else ("optical" if has_yunet else "unavailable")
            ),
        }

    def _run_oblique_net(self, img: Image.Image, clarity_strength: float, lowlight_strength: float) -> Image.Image:
        onnx_m = self._load_onnx_oblique()
        if onnx_m is not None:
            return onnx_m.enhance(img, clarity_strength, lowlight_strength)
        model = self._load_oblique_model()
        if model is None or torch is None or enhance_tensor_tiled is None:
            raise RuntimeError(
                f"No trained ObliqueNet checkpoint found at {OBLIQUE_CHECKPOINT.relative_to(ROOT)}. "
                "Train with src/train.py first, or switch to Parametric / Hybrid."
            )
        dev = self.device()
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(dev)
        cond = torch.tensor([[clarity_strength, lowlight_strength]], device=dev, dtype=torch.float32)
        out = enhance_tensor_tiled(model, tensor, cond=cond, tile_size=512, overlap=64)
        out_np = (out.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        return Image.fromarray(out_np, mode="RGB")

    def _run_realesrgan(self, img: Image.Image, outscale: float, ai_denoise: float) -> Image.Image:
        onnx_esr = self._load_onnx_esrgan()
        if onnx_esr is not None:
            return onnx_esr.upscale(img, outscale=outscale)
        esr_model = self._load_realesrgan(ai_denoise=ai_denoise)
        if esr_model is None or upscale_image_realesrgan is None:
            if torch is None and not ort_available():
                raise RuntimeError(
                    "Real-ESRGAN requires either ONNX Runtime DirectML (weights/realesr-general-x4v3.onnx) "
                    "or PyTorch CUDA. Set Super-Resolution to Off or complete setup."
                )
            raise RuntimeError(f"Real-ESRGAN weights missing in weights/.")
        return upscale_image_realesrgan(esr_model, img, outscale=outscale, device=self.device())

    def inspect_faces(self, image: Image.Image) -> list[dict[str, Any]]:
        if not YUNET_WEIGHTS.exists() or cv2 is None:
            return []
        from .face_restore import FaceRestorer

        restorer = FaceRestorer(YUNET_WEIGHTS, codeformer_model=None, device=self.device())
        return restorer.inspect_faces(image)

    def render_studio(
        self,
        image: Image.Image,
        params: EditParams,
        is_preview: bool = True,
        include_histogram: bool = True,
        interactive: bool = False,
    ) -> EnhanceResult:
        out = image.convert("RGB")
        has_ckpt = (OBLIQUE_ONNX.exists() and ort_available()) or (OBLIQUE_CHECKPOINT.exists() and torch is not None)
        used_engine = params.ai_engine

        if params.ai_engine == "neural":
            if not has_ckpt:
                raise RuntimeError(
                    "No trained checkpoint found at weights/oblique_best.pt. "
                    "Train with src/train.py first, or switch AI Engine to Parametric / Hybrid."
                )
            clarity_s = float(np.clip((params.clarity + 100.0) / 200.0, 0.2, 1.0))
            night_s = float(np.clip(params.lowlight_lift / 100.0, 0.1, 1.0))
            out = self._run_oblique_net(out, clarity_s, night_s)
        elif params.ai_engine == "hybrid" and has_ckpt:
            clarity_s = float(np.clip((params.clarity + 100.0) / 200.0, 0.2, 1.0))
            night_s = float(np.clip(params.lowlight_lift / 100.0, 0.1, 1.0))
            out = self._run_oblique_net(out, clarity_s, night_s)
        else:
            used_engine = "parametric"

        upscale_mode = params.upscale.lower().strip()
        upscale_used = "off"
        faces_restored = 0
        face_engine = "off"

        if not interactive and (upscale_mode in {"restore", "2x", "4x"} or params.face_restore):
            from .studio_engine import _apply_geometry

            raw_geom = _apply_geometry(out, params)
            neural_out = raw_geom
            if upscale_mode in {"restore", "2x", "4x"}:
                scale_map = {"restore": 1.0, "2x": 2.0, "4x": 4.0}
                max_side = max(neural_out.width, neural_out.height)
                if is_preview:
                    target_scale = min(4.0, max(1.0, 960.0 / max(1, max_side)))
                else:
                    base_scale = scale_map[upscale_mode]
                    target_scale = min(4.0, max(base_scale, 1440.0 / max(1, max_side))) if upscale_mode == "restore" else base_scale
                neural_out = self._run_realesrgan(neural_out, outscale=target_scale, ai_denoise=params.ai_denoise / 100.0)
                upscale_used = f"{upscale_mode} ({target_scale:.1f}x)" if target_scale > 1.05 else upscale_mode

            if params.face_restore and YUNET_WEIGHTS.exists() and cv2 is not None:
                from .face_restore import FaceRestorer

                cf_model = self._load_codeformer()
                restorer = FaceRestorer(YUNET_WEIGHTS, codeformer_model=cf_model, device=self.device())
                neural_out, faces_restored, face_engine = restorer.restore_image(
                    neural_out,
                    fidelity=float(np.clip(params.face_fidelity, 0.0, 1.0)),
                    face_overrides=params.face_overrides,
                    source_image=raw_geom,
                )

            grade_params = EditParams.from_dict(params.to_dict())
            grade_params.rotate_90 = 0
            grade_params.flip_h = False
            grade_params.flip_v = False
            grade_params.straighten = 0.0
            grade_params.crop_x = 0.0
            grade_params.crop_y = 0.0
            grade_params.crop_w = 1.0
            grade_params.crop_h = 1.0
            out = process_parametric_edits(neural_out, grade_params)
        else:
            out = process_parametric_edits(out, params)

        hist = compute_histogram(out) if include_histogram else None
        bg_mode = (params.remove_bg or "off").lower().strip()
        if bg_mode in {"transparent", "white", "black", "studio"}:
            from .masking import compute_mask_array

            rgb_f32 = np.asarray(out.convert("RGB"), dtype=np.float32) / 255.0
            alpha_f = compute_mask_array(rgb_f32, {"type": "subject"})
            if bg_mode == "transparent":
                rgba = np.dstack([
                    np.asarray(out.convert("RGB"), dtype=np.uint8),
                    np.clip(alpha_f * 255.0, 0, 255).astype(np.uint8),
                ])
                out = Image.fromarray(rgba, mode="RGBA")
            else:
                bg_colors = {
                    "white": np.array([1.0, 1.0, 1.0], dtype=np.float32),
                    "black": np.array([0.0, 0.0, 0.0], dtype=np.float32),
                    "studio": np.array([18.0 / 255.0, 18.0 / 255.0, 24.0 / 255.0], dtype=np.float32),
                }
                bg = bg_colors[bg_mode][None, None, :]
                comp = rgb_f32 * alpha_f[..., None] + bg * (1.0 - alpha_f[..., None])
                out = Image.fromarray(np.clip(comp * 255.0, 0, 255).astype(np.uint8), mode="RGB")

        if torch is not None and torch.cuda.is_available() and (upscale_used != "off" or face_engine == "codeformer"):
            torch.cuda.empty_cache()
        return EnhanceResult(
            image=out,
            engine_used=used_engine,
            upscale_used=upscale_used,
            face_engine=face_engine,
            faces_restored=faces_restored,
            histogram=hist,
        )

    def enhance(
        self,
        image: Image.Image,
        opts: EnhanceOptions,
        engine: str = "hybrid",
        upscale: str = "off",
        face_restore: bool = True,
        face_fidelity: float = 0.65,
        ai_denoise: float = 0.35,
    ) -> EnhanceResult:
        has_ckpt = (OBLIQUE_ONNX.exists() and ort_available()) or (
            OBLIQUE_CHECKPOINT.exists() and torch is not None
        )
        used_engine = engine

        if engine == "neural":
            if not has_ckpt:
                raise RuntimeError(
                    "No trained checkpoint found at weights/oblique_best.pt. "
                    "Train with src/train.py first, or switch to Instant / Hybrid."
                )
            out = self._run_oblique_net(image, opts.clarity_strength, opts.lowlight_strength)
        elif engine == "hybrid" and has_ckpt:
            neural_img = self._run_oblique_net(image, opts.clarity_strength, opts.lowlight_strength)
            polish_opts = EnhanceOptions(
                clarity_strength=opts.clarity_strength * 0.45,
                lowlight_strength=opts.lowlight_strength * 0.25,
                neon_glow=opts.neon_glow,
                denoise=opts.denoise * 0.25,
                vibrance=opts.vibrance * 0.65,
                warmth=opts.warmth,
                auto_color=opts.auto_color * 0.5,
            )
            out = instant_oblique_enhance(neural_img, polish_opts)
        else:
            used_engine = "instant"
            out = instant_oblique_enhance(image, opts)

        upscale_mode = upscale.lower().strip()
        upscale_used = "off"
        if upscale_mode in {"restore", "2x", "4x"}:
            scale_map = {"restore": 1.0, "2x": 2.0, "4x": 4.0}
            out = self._run_realesrgan(out, outscale=scale_map[upscale_mode], ai_denoise=ai_denoise)
            upscale_used = upscale_mode

        faces_restored = 0
        face_engine = "off"
        if face_restore and YUNET_WEIGHTS.exists() and cv2 is not None:
            from .face_restore import FaceRestorer

            cf_model = self._load_codeformer()
            restorer = FaceRestorer(YUNET_WEIGHTS, codeformer_model=cf_model, device=self.device())
            out, faces_restored, face_engine = restorer.restore_image(
                out,
                fidelity=float(np.clip(face_fidelity, 0.0, 1.0)),
            )

        return EnhanceResult(
            image=out,
            engine_used=used_engine,
            upscale_used=upscale_used,
            face_engine=face_engine,
            faces_restored=faces_restored,
        )
