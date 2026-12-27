from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import torch
from torch.utils.data import DataLoader, Dataset

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.config import IMAGE_EXTS, OBLIQUE_CHECKPOINT, PREVIEWS_DIR, TRAINING_DIR
from app.oblique_net import ObliqueNet
from app.losses import PairedObliqueLoss, UnpairedObliqueLoss

def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

def save_preview_grid(rows: list[torch.Tensor], out_path: Path) -> None:
    n = rows[0].shape[0]
    h, w = rows[0].shape[2], rows[0].shape[3]
    canvas = Image.new("RGB", (w * n, h * len(rows)))
    for r_idx, batch in enumerate(rows):
        arr = (batch.detach().float().clamp(0.0, 1.0).cpu().permute(0, 2, 3, 1).numpy() * 255.0).astype(np.uint8)
        for c_idx in range(n):
            canvas.paste(Image.fromarray(arr[c_idx], mode="RGB"), (c_idx * w, r_idx * h))
    canvas.save(out_path)

def random_crop_pair(a: Image.Image, b: Image.Image, size: int) -> tuple[Image.Image, Image.Image]:
    w, h = a.size
    if w < size or h < size:
        scale = max(size / w, size / h)
        nw, nh = math.ceil(w * scale), math.ceil(h * scale)
        a = a.resize((nw, nh), Image.Resampling.BICUBIC)
        b = b.resize((nw, nh), Image.Resampling.BICUBIC)
        w, h = nw, nh
    x = random.randint(0, w - size)
    y = random.randint(0, h - size)
    a = a.crop((x, y, x + size, y + size))
    b = b.crop((x, y, x + size, y + size))
    if random.random() < 0.5:
        a = a.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        b = b.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return a, b

def synthesize_phone_degradation(clean: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
    is_night = random.random() < 0.65
    src = clean

    if random.random() < 0.7:
        src = src.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.1)))

    arr = np.asarray(src.convert("RGB"), dtype=np.float32) / 255.0

    if is_night:
        gamma = random.uniform(1.8, 3.2)
        gain = random.uniform(0.35, 0.75)
        arr = np.power(np.clip(arr, 1e-6, 1.0), gamma) * gain
        noise_std = random.uniform(0.015, 0.055)
        arr = arr + np.random.normal(0.0, noise_std, arr.shape).astype(np.float32)
        cond = torch.tensor([random.uniform(0.6, 0.9), random.uniform(0.7, 1.0)], dtype=torch.float32)
    else:
        mean = arr.mean(axis=(0, 1), keepdims=True)
        arr = mean + (arr - mean) * random.uniform(0.65, 0.88)
        luma = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2])[..., None]
        arr = luma + (arr - luma) * random.uniform(0.65, 0.9)
        noise_std = random.uniform(0.004, 0.018)
        arr = arr + np.random.normal(0.0, noise_std, arr.shape).astype(np.float32)
        cond = torch.tensor([random.uniform(0.7, 1.0), random.uniform(0.1, 0.35)], dtype=torch.float32)

    arr = np.clip(arr, 0.0, 1.0)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous(), cond

class PairedDataset(Dataset):
    def __init__(self, data_dir: Path, patch_size: int = 256) -> None:
        low_dir = data_dir / "low"
        high_dir = data_dir / "high"
        if not low_dir.is_dir() or not high_dir.is_dir():
            raise FileNotFoundError(f"Expected 'low/' and 'high/' subfolders inside {data_dir}")
        high_by_stem = {p.stem: p for p in list_images(high_dir)}
        self.pairs: list[tuple[Path, Path]] = []
        for low_path in list_images(low_dir):
            high_path = high_by_stem.get(low_path.stem)
            if high_path is not None:
                self.pairs.append((low_path, high_path))
        if not self.pairs:
            raise RuntimeError(f"No matching filename stems found between {low_dir} and {high_dir}")
        self.patch_size = patch_size

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        low_p, high_p = self.pairs[idx]
        low = Image.open(low_p).convert("RGB")
        high = Image.open(high_p).convert("RGB")
        if low.size != high.size:
            high = high.resize(low.size, Image.Resampling.BICUBIC)
        low, high = random_crop_pair(low, high, self.patch_size)
        low_t = pil_to_tensor(low)
        high_t = pil_to_tensor(high)
        darkness = float(torch.clamp((0.45 - low_t.mean()) / 0.45, 0.1, 1.0))
        cond = torch.tensor([0.8, darkness], dtype=torch.float32)
        return low_t, high_t, cond

class SyntheticDataset(Dataset):
    def __init__(self, data_dir: Path, patch_size: int = 256) -> None:
        self.files = list_images(data_dir)
        if not self.files:
            raise RuntimeError(f"No images found in {data_dir}")
        self.patch_size = patch_size

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img = Image.open(self.files[idx]).convert("RGB")
        crop, _ = random_crop_pair(img, img, self.patch_size)
        target_t = pil_to_tensor(crop)
        input_t, cond = synthesize_phone_degradation(crop)
        return input_t, target_t, cond

class UnpairedNightDataset(Dataset):
    def __init__(self, data_dir: Path, patch_size: int = 256) -> None:
        self.files = list_images(data_dir)
        if not self.files:
            raise RuntimeError(f"No images found in {data_dir}")
        self.patch_size = patch_size

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img = Image.open(self.files[idx]).convert("RGB")
        crop, _ = random_crop_pair(img, img, self.patch_size)
        x = pil_to_tensor(crop)
        cond = torch.tensor([0.75, 0.90], dtype=torch.float32)
        return x, x, cond

def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred - target) ** 2).item()
    return 99.0 if mse < 1e-10 else 10.0 * math.log10(1.0 / mse)

def main() -> None:
    parser = argparse.ArgumentParser(description="Train ObliqueNet on CUDA/CPU")
    parser.add_argument("--mode", choices=["paired", "synthetic", "unpaired-night"], default="synthetic")
    parser.add_argument("--data-dir", type=Path, default=TRAINING_DIR, help="Folder of training photos")
    parser.add_argument("--out", type=Path, default=OBLIQUE_CHECKPOINT, help="Output checkpoint path")
    parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint to resume/fine-tune")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training ObliqueNet on {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    if args.mode == "paired":
        dataset: Dataset = PairedDataset(args.data_dir, patch_size=args.patch_size)
        criterion = PairedObliqueLoss()
    elif args.mode == "synthetic":
        dataset = SyntheticDataset(args.data_dir, patch_size=args.patch_size)
        criterion = PairedObliqueLoss()
    else:
        dataset = UnpairedNightDataset(args.data_dir, patch_size=args.patch_size)
        criterion = UnpairedObliqueLoss()

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=len(dataset) >= args.batch_size,
    )

    model = ObliqueNet(base_channels=args.base_channels).to(device)
    if args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state)
        print(f"Resumed weights from {args.resume}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_psnr = 0.0
        steps = 0

        for src, tgt, cond in loader:
            src = src.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            cond = cond.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                pred, aux = model(src, cond, return_aux=True)
                if args.mode == "unpaired-night":
                    losses = criterion(src, pred, aux["curves"])
                else:
                    losses = criterion(pred, tgt, aux["curves"])
                loss = losses["total"]

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            if args.mode != "unpaired-night":
                running_psnr += psnr(pred.detach().float(), tgt.float())
            steps += 1

        scheduler.step()
        avg_loss = running_loss / max(1, steps)
        avg_psnr = running_psnr / max(1, steps)
        lr_now = scheduler.get_last_lr()[0]
        psnr_str = f" | PSNR {avg_psnr:.2f} dB" if args.mode != "unpaired-night" else ""
        print(f"Epoch {epoch:03d}/{args.epochs:03d} | loss {avg_loss:.4f}{psnr_str} | lr {lr_now:.2e}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "base_channels": args.base_channels,
                    "epoch": epoch,
                    "loss": best_loss,
                    "mode": args.mode,
                },
                args.out,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            with torch.no_grad():
                n = min(4, src.shape[0])
                save_preview_grid([src[:n], pred[:n], tgt[:n]], PREVIEWS_DIR / f"epoch_{epoch:03d}.png")

    print(f"Done. Best checkpoint saved to {args.out} (loss={best_loss:.4f})")

if __name__ == "__main__":
    main()
