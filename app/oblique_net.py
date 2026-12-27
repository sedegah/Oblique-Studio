from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

class LayerNorm2d(nn.Module):

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias

class FiLM(nn.Module):

    def __init__(self, cond_dim: int, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cond_dim, channels * 2),
            nn.SiLU(inplace=True),
            nn.Linear(channels * 2, channels * 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gb = self.net(cond).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        return x * (1.0 + gamma) + beta

class NAFBlock(nn.Module):

    def __init__(self, channels: int, cond_dim: int = 2, expansion: int = 2) -> None:
        super().__init__()
        mid = channels * expansion
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, mid, 1)
        self.dwconv = nn.Conv2d(mid, mid, 3, padding=1, groups=mid)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(mid // 2, mid // 2, 1),
        )
        self.conv2 = nn.Conv2d(mid // 2, channels, 1)

        self.norm2 = LayerNorm2d(channels)
        self.ffn1 = nn.Conv2d(channels, mid, 1)
        self.ffn2 = nn.Conv2d(mid // 2, channels, 1)

        self.film = FiLM(cond_dim, channels)
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    @staticmethod
    def _simple_gate(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h = self.dwconv(self.conv1(h))
        h = self._simple_gate(h)
        h = h * self.sca(h)
        h = self.conv2(h)
        x = x + h * self.beta

        h = self.norm2(x)
        h = self.ffn2(self._simple_gate(self.ffn1(h)))
        x = x + h * self.gamma
        return self.film(x, cond)

class IlluminationCurveHead(nn.Module):

    def __init__(self, in_ch: int, iterations: int = 4) -> None:
        super().__init__()
        self.iterations = iterations
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, 3 * iterations, 1),
            nn.Tanh(),
        )
        nn.init.zeros_(self.head[-2].weight)
        nn.init.zeros_(self.head[-2].bias)

    def forward(self, img: torch.Tensor, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        curves = self.head(feat)
        alphas = curves.chunk(self.iterations, dim=1)
        out = img
        for alpha in alphas:
            out = out + alpha * out * (1.0 - out)
        return out.clamp(0.0, 1.0), curves

class GlobalColorGradeHead(nn.Module):

    def __init__(self, in_ch: int, cond_dim: int = 2) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(in_ch + cond_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 12),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, img: torch.Tensor, feat: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(feat).flatten(1)
        params = torch.tanh(self.mlp(torch.cat([pooled, cond], dim=1))) * 0.25
        mat_delta = params[:, :9].view(-1, 3, 3)
        bias = params[:, 9:].view(-1, 3, 1, 1) * 0.15
        eye = torch.eye(3, device=img.device, dtype=img.dtype).unsqueeze(0)
        mat = eye + mat_delta
        b, c, h, w = img.shape
        flat = img.view(b, c, h * w)
        graded = torch.bmm(mat, flat).view(b, c, h, w) + bias
        return graded.clamp(0.0, 1.0)

class ObliqueNet(nn.Module):

    def __init__(self, base_channels: int = 32, curve_iterations: int = 4) -> None:
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4

        self.intro = nn.Conv2d(3, c1, 3, padding=1)

        self.enc1 = nn.ModuleList([NAFBlock(c1), NAFBlock(c1)])
        self.down1 = nn.Conv2d(c1, c2, 2, stride=2)

        self.enc2 = nn.ModuleList([NAFBlock(c2), NAFBlock(c2)])
        self.down2 = nn.Conv2d(c2, c3, 2, stride=2)

        self.mid = nn.ModuleList([NAFBlock(c3), NAFBlock(c3), NAFBlock(c3)])

        self.up2 = nn.Sequential(nn.Conv2d(c3, c2 * 4, 1, bias=False), nn.PixelShuffle(2))
        self.fuse2 = nn.Conv2d(c2 * 2, c2, 1)
        self.dec2 = nn.ModuleList([NAFBlock(c2), NAFBlock(c2)])

        self.up1 = nn.Sequential(nn.Conv2d(c2, c1 * 4, 1, bias=False), nn.PixelShuffle(2))
        self.fuse1 = nn.Conv2d(c1 * 2, c1, 1)
        self.dec1 = nn.ModuleList([NAFBlock(c1), NAFBlock(c1)])

        self.curve_head = IlluminationCurveHead(c1, iterations=curve_iterations)
        self.color_head = GlobalColorGradeHead(c3)
        self.detail_head = nn.Conv2d(c1, 3, 3, padding=1)
        nn.init.zeros_(self.detail_head.weight)
        nn.init.zeros_(self.detail_head.bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        b, _, h, w = x.shape
        if cond is None:
            cond = torch.tensor([[0.75, 0.65]], device=x.device, dtype=x.dtype).expand(b, -1)

        pad_h = (4 - h % 4) % 4
        pad_w = (4 - w % 4) % 4
        x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else x

        f1 = self.intro(x_pad)
        for blk in self.enc1:
            f1 = blk(f1, cond)

        f2 = self.down1(f1)
        for blk in self.enc2:
            f2 = blk(f2, cond)

        fm = self.down2(f2)
        for blk in self.mid:
            fm = blk(fm, cond)

        d2 = self.fuse2(torch.cat([self.up2(fm), f2], dim=1))
        for blk in self.dec2:
            d2 = blk(d2, cond)

        d1 = self.fuse1(torch.cat([self.up1(d2), f1], dim=1))
        for blk in self.dec1:
            d1 = blk(d1, cond)

        lit, curves = self.curve_head(x_pad, d1)
        graded = self.color_head(lit, fm, cond)
        detail = torch.tanh(self.detail_head(d1)) * 0.25
        out = (graded + detail).clamp(0.0, 1.0)

        if pad_h or pad_w:
            out = out[:, :, :h, :w]
            curves = curves[:, :, :h, :w]

        if return_aux:
            return out, {"curves": curves, "lit": lit[:, :, :h, :w]}
        return out

@torch.no_grad()
def enhance_tensor_tiled(
    model: nn.Module,
    img: torch.Tensor,
    cond: torch.Tensor | None = None,
    tile_size: int = 512,
    overlap: int = 64,
    use_amp: bool = True,
) -> torch.Tensor:
    _, _, h, w = img.shape
    if h <= tile_size and w <= tile_size:
        with torch.amp.autocast(device_type=img.device.type, enabled=use_amp and img.device.type == "cuda"):
            return model(img, cond).float().clamp(0.0, 1.0)

    stride = tile_size - overlap
    out = torch.zeros_like(img, dtype=torch.float32)
    weight = torch.zeros((1, 1, h, w), device=img.device, dtype=torch.float32)

    wy = torch.hann_window(tile_size + 2, device=img.device)[1:-1]
    wx = torch.hann_window(tile_size + 2, device=img.device)[1:-1]
    window_full = (wy[:, None] * wx[None, :]).clamp(min=1e-3).unsqueeze(0).unsqueeze(0)

    ys = list(range(0, max(1, h - tile_size + 1), stride))
    if ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))
    xs = list(range(0, max(1, w - tile_size + 1), stride))
    if xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))

    for y in ys:
        y2 = min(y + tile_size, h)
        th = y2 - y
        for x in xs:
            x2 = min(x + tile_size, w)
            tw = x2 - x
            patch = img[:, :, y:y2, x:x2]
            with torch.amp.autocast(device_type=img.device.type, enabled=use_amp and img.device.type == "cuda"):
                pred = model(patch, cond).float().clamp(0.0, 1.0)
            w_patch = window_full[:, :, :th, :tw]
            out[:, :, y:y2, x:x2] += pred * w_patch
            weight[:, :, y:y2, x:x2] += w_patch

    return (out / weight.clamp(min=1e-6)).clamp(0.0, 1.0)
