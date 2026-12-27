from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn

from app.codeformer import load_codeformer
from app.config import (
    CODEFORMER_ONNX,
    CODEFORMER_WEIGHTS,
    OBLIQUE_CHECKPOINT,
    OBLIQUE_ONNX,
    REALESRGAN_ONNX,
    REALESRGAN_WDN_WEIGHTS,
    REALESRGAN_WEIGHTS,
)
from app.oblique_net import ObliqueNet
from app.realesrgan import load_realesrgan_compact

class _CodeFormerOnnxWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return self.model(x, w=float(w.item()) if not torch.jit.is_tracing() else w.reshape(()), adain=True)

def _export_realesrgan(denoise: float, fp16: bool) -> None:
    if not REALESRGAN_WEIGHTS.exists():
        print("[SKIP] Real-ESRGAN weights not found.")
        return
    print(f"[1/3] Exporting Real-ESRGAN x4v3 (wdn blend={denoise}, fp16={fp16})...")
    model = load_realesrgan_compact(
        REALESRGAN_WEIGHTS,
        device="cpu",
        wdn_weights_path=REALESRGAN_WDN_WEIGHTS,
        denoise_strength=denoise,
    )
    dtype = torch.float16 if fp16 else torch.float32
    model = model.to(dtype).eval()
    dummy = torch.randn(1, 3, 256, 256, dtype=dtype)
    torch.onnx.export(
        model,
        (dummy,),
        str(REALESRGAN_ONNX),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "out_height", 3: "out_width"}},
        opset_version=17,
    )
    print(f"  -> Saved {REALESRGAN_ONNX.name} ({REALESRGAN_ONNX.stat().st_size / 1e6:.2f} MB)")

def _export_codeformer(fp16: bool, fixed_w: float) -> None:
    if not CODEFORMER_WEIGHTS.exists() or CODEFORMER_WEIGHTS.stat().st_size < 300_000_000:
        print("[SKIP] CodeFormer weights not found (run python scripts/setup_models.py first).")
        return
    print(f"[2/3] Exporting CodeFormer 512x512 (FP32 for DirectML accuracy, default w={fixed_w})...")
    export_dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_codeformer(CODEFORMER_WEIGHTS, device=export_dev)
    model = model.to(torch.float32).eval()

    class _CFExport(nn.Module):
        def __init__(self, net: nn.Module, w_val: float) -> None:
            super().__init__()
            self.net = net
            self.w_val = w_val

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x, w=self.w_val, adain=True)

    wrapped = _CFExport(model, fixed_w).eval()
    dummy = torch.randn(1, 3, 512, 512, dtype=torch.float32, device=export_dev)
    data_file = CODEFORMER_ONNX.with_name(CODEFORMER_ONNX.name + ".data")
    if data_file.exists():
        data_file.unlink()
    torch.onnx.export(
        wrapped,
        (dummy,),
        str(CODEFORMER_ONNX),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
    )
    print(f"  -> Saved {CODEFORMER_ONNX.name} ({CODEFORMER_ONNX.stat().st_size / 1e6:.2f} MB)")

def _export_oblique_net(fp16: bool) -> None:
    if not OBLIQUE_CHECKPOINT.exists():
        print("[SKIP] ObliqueNet checkpoint not found (train with src/train.py first if desired).")
        return
    print(f"[3/3] Exporting ObliqueNet (fp16={fp16})...")
    ckpt = torch.load(OBLIQUE_CHECKPOINT, map_location="cpu", weights_only=True)
    base_ch = ckpt.get("base_channels", 32) if isinstance(ckpt, dict) else 32
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    dtype = torch.float16 if fp16 else torch.float32
    model = ObliqueNet(base_channels=base_ch)
    model.load_state_dict(state)
    model = model.to(dtype).eval()
    dummy_x = torch.randn(1, 3, 512, 512, dtype=dtype)
    dummy_c = torch.tensor([[0.75, 0.65]], dtype=dtype)
    torch.onnx.export(
        model,
        (dummy_x, dummy_c),
        str(OBLIQUE_ONNX),
        input_names=["input", "cond"],
        output_names=["output"],
        dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}},
        opset_version=17,
    )
    print(f"  -> Saved {OBLIQUE_ONNX.name} ({OBLIQUE_ONNX.stat().st_size / 1e6:.2f} MB)")

def main() -> None:
    parser = argparse.ArgumentParser(description="Export Oblique PyTorch weights to compact FP16 ONNX")
    parser.add_argument("--fp32", action="store_true", help="Export FP32 instead of compact FP16")
    parser.add_argument("--denoise", type=float, default=0.35, help="Real-ESRGAN WDN denoise blend (0..1)")
    parser.add_argument("--fidelity", type=float, default=0.65, help="CodeFormer fidelity weight w (0..1)")
    args = parser.parse_args()

    fp16 = not args.fp32
    _export_realesrgan(args.denoise, fp16)
    _export_codeformer(fp16, args.fidelity)
    _export_oblique_net(fp16)
    print("\nONNX export complete. Ready to run .\\build_oblique.ps1!")

if __name__ == "__main__":
    main()
