from __future__ import annotations

import base64
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from .config import LIBRARY_DIR, WORKFLOWS_DIR
from .intelligence import analyze_image_quality, hamming_distance


def _catalog_path() -> Path:
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    return LIBRARY_DIR / "catalog.json"


def _flows_path() -> Path:
    WORKFLOWS_DIR.mkdir(parents=True, exist_ok=True)
    return WORKFLOWS_DIR / "flows.json"


def _make_thumb(img: Image.Image) -> str:
    copy = img.convert("RGB")
    copy.thumbnail((360, 360), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    copy.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def load_library() -> list[dict[str, Any]]:
    p = _catalog_path()
    if not p.is_file():
        return []
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_library(items: list[dict[str, Any]]) -> None:
    _catalog_path().write_text(json.dumps(items, indent=2), encoding="utf-8")


def add_to_library(
    img: Image.Image,
    filename: str,
    collection: str = "General",
    tags: list[str] | None = None,
    source: str = "enhance",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    item_id = uuid.uuid4().hex[:12]
    file_path = LIBRARY_DIR / f"{item_id}.png"
    img.save(file_path, format="PNG")

    analysis = analyze_image_quality(img)
    entry = {
        "id": item_id,
        "filename": filename,
        "path": str(file_path),
        "format": Path(filename).suffix.lstrip(".").upper() or "PNG",
        "width": img.width,
        "height": img.height,
        "size_bytes": file_path.stat().st_size,
        "collection": collection or "General",
        "tags": tags or [],
        "favourite": False,
        "source": source,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "quality_score": analysis["quality_score"],
        "sharpness": analysis["sharpness"],
        "face_count": analysis["face_count"],
        "verdict": analysis["verdict"],
        "dhash": analysis["dhash"],
        "metadata": metadata or {},
        "thumb": _make_thumb(img),
    }
    items = load_library()
    items.insert(0, entry)
    _save_library(items)
    return entry


def query_library(
    q: str = "",
    collection: str = "",
    favourites_only: bool = False,
    min_quality: float = 0.0,
) -> dict[str, Any]:
    items = load_library()
    all_collections = sorted({it.get("collection", "General") for it in items} | {"General", "Frame Captures", "Restored"})

    filtered = []
    ql = q.strip().lower()
    for it in items:
        if favourites_only and not it.get("favourite"):
            continue
        if collection and collection != "All" and it.get("collection") != collection:
            continue
        if float(it.get("quality_score", 0)) < min_quality:
            continue
        if ql:
            hay = f"{it.get('filename', '')} {it.get('collection', '')} {' '.join(it.get('tags', []))} {it.get('verdict', '')}".lower()
            if ql not in hay:
                continue
        filtered.append(it)

    dup_groups: list[list[str]] = []
    seen: set[str] = set()
    for i, a in enumerate(items):
        if a["id"] in seen or not a.get("dhash"):
            continue
        group = [a["id"]]
        for b in items[i + 1 :]:
            if b["id"] not in seen and b.get("dhash") and hamming_distance(a["dhash"], b["dhash"]) <= 6:
                group.append(b["id"])
                seen.add(b["id"])
        if len(group) > 1:
            seen.add(a["id"])
            dup_groups.append(group)

    return {
        "items": filtered,
        "total": len(items),
        "collections": all_collections,
        "duplicate_groups": dup_groups,
    }


def toggle_favourite(item_id: str) -> dict[str, Any]:
    items = load_library()
    for it in items:
        if it["id"] == item_id:
            it["favourite"] = not bool(it.get("favourite"))
            _save_library(items)
            return it
    raise KeyError(f"Library item not found: {item_id}")


def delete_library_item(item_id: str) -> None:
    items = load_library()
    kept = []
    for it in items:
        if it["id"] == item_id:
            try:
                Path(it["path"]).unlink(missing_ok=True)
            except Exception:
                pass
        else:
            kept.append(it)
    _save_library(kept)


DEFAULT_FLOWS: list[dict[str, Any]] = [
    {
        "id": "portrait_rescue",
        "name": "Portrait Restoration Flow",
        "description": "Denoise -> CodeFormer Face AI -> 4x Super-Resolution -> Portrait Glow",
        "nodes": [
            {"id": "ai_denoise", "label": "AI Noise Reduction", "enabled": True, "params": {"ai_denoise": 0.4}},
            {"id": "face_restore", "label": "Face Enhancement (CodeFormer)", "enabled": True, "params": {"face_restore": True, "face_fidelity": 0.72}},
            {"id": "upscale", "label": "4x Real-ESRGAN Upscale", "enabled": True, "params": {"ai_upscale": "4x"}},
            {"id": "tone", "label": "Natural Portrait Finish", "enabled": True, "params": {"clarity": 16, "vibrance": 14, "sharpen": 34}},
        ],
    },
    {
        "id": "studio_cutout",
        "name": "Product & Portrait Cutout Flow",
        "description": "Clarity Boost -> 1-Click U2-Net Transparent Cutout -> Crisp Edge Detail",
        "nodes": [
            {"id": "clarity", "label": "Auto Contrast & Clarity", "enabled": True, "params": {"contrast": 14, "clarity": 22}},
            {"id": "remove_bg", "label": "Remove Background (RGBA)", "enabled": True, "params": {"remove_bg": True}},
            {"id": "sharpen", "label": "Luminance Sharpening", "enabled": True, "params": {"sharpen": 48, "sharpen_masking": 45}},
        ],
    },
    {
        "id": "video_frame_polish",
        "name": "Video Frame to Photo Flow",
        "description": "Clean Video Compression -> 4x HD Upscale -> Cinematic Grade",
        "nodes": [
            {"id": "denoise", "label": "De-artifact & Denoise", "enabled": True, "params": {"ai_denoise": 0.45, "denoise": 24}},
            {"id": "upscale", "label": "4x Super-Resolution", "enabled": True, "params": {"ai_upscale": "4x", "face_restore": True}},
            {"id": "grade", "label": "Cinematic Contrast & Color", "enabled": True, "params": {"contrast": 18, "vibrance": 20, "highlights": -16, "shadows": 18}},
        ],
    },
]


def load_flows() -> list[dict[str, Any]]:
    p = _flows_path()
    if not p.is_file():
        return list(DEFAULT_FLOWS)
    try:
        saved = json.loads(p.read_text(encoding="utf-8"))
        return saved if saved else list(DEFAULT_FLOWS)
    except Exception:
        return list(DEFAULT_FLOWS)


def save_flow(flow: dict[str, Any]) -> list[dict[str, Any]]:
    flows = load_flows()
    fid = flow.get("id") or uuid.uuid4().hex[:10]
    flow["id"] = fid
    flows = [f for f in flows if f.get("id") != fid]
    flows.insert(0, flow)
    _flows_path().write_text(json.dumps(flows, indent=2), encoding="utf-8")
    return flows
