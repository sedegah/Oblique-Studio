from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights"

MODELS = [
    {
        "name": "face_detection_yunet_2023mar.onnx",
        "url": "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "min_bytes": 200_000,
        "is_zip": False,
    },
    {
        "name": "realesr-general-x4v3.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        "min_bytes": 4_500_000,
        "is_zip": True,
    },
    {
        "name": "realesr-general-wdn-x4v3.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
        "min_bytes": 4_500_000,
        "is_zip": True,
    },
    {
        "name": "codeformer.pth",
        "url": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
        "min_bytes": 350_000_000,
        "is_zip": True,
    },
]

def is_valid(path: Path, min_bytes: int, is_zip: bool) -> bool:
    if not path.is_file() or path.stat().st_size < min_bytes:
        return False
    if is_zip:
        try:
            with zipfile.ZipFile(path) as z:
                return len(z.namelist()) > 10
        except zipfile.BadZipFile:
            return False
    return True

def download_resumable(url: str, dest: Path) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise RuntimeError("curl is required for resumable downloads.")
    cmd = [curl, "-L", "--fail", "-C", "-", "--retry", "5", "--retry-delay", "3", "-o", str(part), url]
    print(f"Downloading {dest.name} (resumable)...")
    subprocess.run(cmd, check=True)
    part.replace(dest)

def main() -> int:
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    for item in MODELS:
        dest = WEIGHTS / item["name"]
        if is_valid(dest, item["min_bytes"], item["is_zip"]):
            print(f"[OK] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
            continue
        if dest.exists():
            print(f"[WARN] {dest.name} appears incomplete/corrupted — re-downloading...")
            dest.unlink()
        download_resumable(item["url"], dest)
        if not is_valid(dest, item["min_bytes"], item["is_zip"]):
            print(f"[ERR] {dest.name} failed integrity check after download.", file=sys.stderr)
            return 1
        print(f"[DONE] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
    print("\nAll Oblique neural weights are ready in weights/!")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
