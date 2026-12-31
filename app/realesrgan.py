from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

class SRVGGNetCompact(nn.Module):
    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        num_feat: int = 64,
        num_conv: int = 32,
        upscale: int = 4,
    ) -> None:
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList()

        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(nn.PReLU(num_parameters=num_feat))

        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat))

        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return (out + base).clamp(0.0, 1.0)

def _extract_state(path: Path, map_location: str = "cpu") -> dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    if isinstance(ckpt, dict):
        return ckpt.get("params_ema") or ckpt.get("params") or ckpt
    return ckpt

def load_realesrgan_compact(
    weights_path: Path,
    device: str = "cpu",
    wdn_weights_path: Path | None = None,
    denoise_strength: float = 0.0,
) -> SRVGGNetCompact:
    state = _extract_state(weights_path, map_location=device)
    dn = float(np.clip(denoise_strength, 0.0, 1.0))
    if wdn_weights_path is not None and wdn_weights_path.exists() and dn > 0.01:
        wdn_state = _extract_state(wdn_weights_path, map_location=device)
        blended: dict[str, torch.Tensor] = {}
        for k, v in state.items():
            if k in wdn_state:
                blended[k] = (1.0 - dn) * v + dn * wdn_state[k]
            else:
                blended[k] = v
        state = blended

    model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model

@torch.no_grad()
def upscale_image_realesrgan(
    model: SRVGGNetCompact,
    image: Image.Image,
    outscale: float = 2.0,
    device: str = "cpu",
    tile_size: int = 384,
    tile_pad: int = 16,
) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)

    _, _, h, w = tensor.shape
    scale = model.upscale
    use_amp = device == "cuda"

    if h <= tile_size and w <= tile_size:
        with torch.amp.autocast(device_type=tensor.device.type, enabled=use_amp):
            out = model(tensor).float().clamp(0.0, 1.0)
    else:
        out = torch.zeros((1, 3, h * scale, w * scale), device=device, dtype=torch.float32)
        tiles_x = math.ceil(w / tile_size)
        tiles_y = math.ceil(h / tile_size)

        for y in range(tiles_y):
            for x in range(tiles_x):
                ofs_x = x * tile_size
                ofs_y = y * tile_size
                input_start_x = ofs_x
                input_end_x = min(ofs_x + tile_size, w)
                input_start_y = ofs_y
                input_end_y = min(ofs_y + tile_size, h)

                pad_start_x = max(input_start_x - tile_pad, 0)
                pad_end_x = min(input_end_x + tile_pad, w)
                pad_start_y = max(input_start_y - tile_pad, 0)
                pad_end_y = min(input_end_y + tile_pad, h)

                patch = tensor[:, :, pad_start_y:pad_end_y, pad_start_x:pad_end_x]
                with torch.amp.autocast(device_type=tensor.device.type, enabled=use_amp):
                    pred = model(patch).float().clamp(0.0, 1.0)

                out_start_x = input_start_x * scale
                out_end_x = input_end_x * scale
                out_start_y = input_start_y * scale
                out_end_y = input_end_y * scale

                tile_start_x = (input_start_x - pad_start_x) * scale
                tile_end_x = (input_end_x - pad_start_x) * scale
                tile_start_y = (input_start_y - pad_start_y) * scale
                tile_end_y = (input_end_y - pad_start_y) * scale

                out[:, :, out_start_y:out_end_y, out_start_x:out_end_x] = pred[
                    :, :, tile_start_y:tile_end_y, tile_start_x:tile_end_x
                ]

    out_rgb = (out.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    result = Image.fromarray(out_rgb, mode="RGB")

    target_w = max(1, int(round(w * outscale)))
    target_h = max(1, int(round(h * outscale)))
    if (result.width, result.height) != (target_w, target_h):
        result = result.resize((target_w, target_h), Image.Resampling.LANCZOS)
    return result
