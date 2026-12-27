from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    diff = pred - target
    return torch.mean(torch.sqrt(diff * diff + eps * eps))

def ssim_loss(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    pad = window_size // 2
    mu_x = F.avg_pool2d(pred, window_size, stride=1, padding=pad)
    mu_y = F.avg_pool2d(target, window_size, stride=1, padding=pad)

    sigma_x = F.avg_pool2d(pred * pred, window_size, stride=1, padding=pad) - mu_x * mu_x
    sigma_y = F.avg_pool2d(target * target, window_size, stride=1, padding=pad) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(pred * target, window_size, stride=1, padding=pad) - mu_x * mu_y

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2) + 1e-8
    )
    return torch.clamp((1.0 - ssim) * 0.5, 0.0, 1.0).mean()

def edge_gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    return F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t)

def color_constancy_loss(img: torch.Tensor) -> torch.Tensor:
    mean_rgb = img.mean(dim=(2, 3))
    r, g, b = mean_rgb[:, 0], mean_rgb[:, 1], mean_rgb[:, 2]
    return torch.mean((r - g) ** 2 + (r - b) ** 2 + (g - b) ** 2)

def exposure_control_loss(img: torch.Tensor, target_level: float = 0.55, patch_size: int = 16) -> torch.Tensor:
    gray = img.mean(dim=1, keepdim=True)
    pooled = F.avg_pool2d(gray, patch_size, stride=patch_size)
    return torch.mean((pooled - target_level) ** 2)

def illumination_smoothness_loss(curves: torch.Tensor) -> torch.Tensor:
    tv_h = torch.mean(torch.abs(curves[:, :, 1:, :] - curves[:, :, :-1, :]))
    tv_w = torch.mean(torch.abs(curves[:, :, :, 1:] - curves[:, :, :, :-1]))
    return tv_h + tv_w

class PairedObliqueLoss(nn.Module):

    def __init__(self, tv_weight: float = 0.05) -> None:
        super().__init__()
        self.tv_weight = tv_weight

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        curves: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        l_charb = charbonnier_loss(pred, target)
        l_ssim = ssim_loss(pred, target)
        l_edge = edge_gradient_loss(pred, target)
        total = l_charb + 0.35 * l_ssim + 0.20 * l_edge
        losses = {"charb": l_charb, "ssim": l_ssim, "edge": l_edge}
        if curves is not None:
            l_tv = illumination_smoothness_loss(curves)
            total = total + self.tv_weight * l_tv
            losses["tv"] = l_tv
        losses["total"] = total
        return losses

class UnpairedObliqueLoss(nn.Module):

    def __init__(self, target_exposure: float = 0.52) -> None:
        super().__init__()
        self.target_exposure = target_exposure

    def forward(
        self,
        src: torch.Tensor,
        pred: torch.Tensor,
        curves: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        l_exp = exposure_control_loss(pred, target_level=self.target_exposure)
        l_col = color_constancy_loss(pred)
        l_tv = illumination_smoothness_loss(curves)
        l_struct = ssim_loss(pred.mean(dim=1, keepdim=True), src.mean(dim=1, keepdim=True))
        total = 1.2 * l_exp + 0.5 * l_col + 1.5 * l_tv + 0.4 * l_struct
        return {"exp": l_exp, "col": l_col, "tv": l_tv, "struct": l_struct, "total": total}
