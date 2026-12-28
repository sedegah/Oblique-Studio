from __future__ import annotations

import base64
import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse as _BaseJSONResponse, Response
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from .config import EXPORT_DIR, FRAMES_EXPORT_DIR, VIDEO_EXTS
from .filters import FILTER_CATALOG, apply_filter_stack, load_filter_recipes, save_filter_recipe
from .frame_select import VideoSessionStore
from .intelligence import analyze_image_quality, interpret_command
from .library import (
    add_to_library,
    delete_library_item,
    load_flows,
    load_library,
    query_library,
    save_flow,
    toggle_favourite,
)
from .studio_engine import EditParams, load_all_presets, save_user_preset


class _SafeJSON(_BaseJSONResponse):
    def render(self, content: Any) -> bytes:
        def _default(o: Any) -> Any:
            if isinstance(o, np.floating):
                return float(o)
            if isinstance(o, np.integer):
                return int(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            if isinstance(o, Path):
                return str(o)
            return str(o)

        return json.dumps(content, ensure_ascii=False, separators=(",", ":"), default=_default).encode("utf-8")


class ExtractRequest(BaseModel):
    mode: str = "smart"
    interval_sec: float = 1.0
    max_frames: int = 24
    dedupe: bool = True
    in_frame: int = 0
    out_frame: int | None = None
    weights: dict[str, float] = Field(default_factory=dict)


class FrameSelectActionRequest(BaseModel):
    frame_indices: list[int] = Field(default_factory=list)
    format: str = "png"
    quality: int = 95
    collection: str = "Frame Captures"
    params: dict[str, Any] = Field(default_factory=dict)


class IntelligenceRequest(BaseModel):
    prompt: str
    params: dict[str, Any] = Field(default_factory=dict)


class FilterPreviewRequest(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict)
    stack: list[dict[str, Any]] = Field(default_factory=list)


class FilterRecipeRequest(BaseModel):
    name: str
    stack: list[dict[str, Any]] = Field(default_factory=list)


class LibraryAddDocRequest(BaseModel):
    collection: str = "General"
    tags: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)


class FlowSaveRequest(BaseModel):
    id: str = ""
    name: str
    description: str = ""
    nodes: list[dict[str, Any]] = Field(default_factory=list)


class FlowRunRequest(BaseModel):
    nodes: list[dict[str, Any]] = Field(default_factory=list)
    base_params: dict[str, Any] = Field(default_factory=dict)


class ComparisonExportRequest(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict)
    format: str = "png"


class PresetImportRequest(BaseModel):
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


def _img_to_b64(img: Image.Image, quality: int = 88) -> str:
    buf = io.BytesIO()
    if img.mode == "RGBA":
        img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    img.convert("RGB").save(buf, format="JPEG", quality=quality, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def create_roadmap_router(docs: Any, pipeline: Any, render_doc_fn: Any) -> APIRouter:
    router = APIRouter()
    videos = VideoSessionStore()

    @router.post("/api/video/upload")
    async def upload_video(file: UploadFile = File(...)) -> _SafeJSON:
        name = file.filename or "clip.mp4"
        ext = Path(name).suffix.lower()
        if ext and ext not in VIDEO_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported video format: {ext}")
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty video file")
        try:
            asset = videos.register_upload(raw, name)
            rgb, ts = videos.read_frame_rgb(asset.video_id, 0)
            metrics = analyze_image_quality(rgb)
            return _SafeJSON(
                {
                    **asset.to_meta(),
                    "first_frame": _img_to_b64(Image.fromarray(rgb), quality=84),
                    "first_timestamp": ts,
                    "first_metrics": metrics,
                }
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/video/{video_id}/frame/{frame_index}")
    def get_video_frame(video_id: str, frame_index: int) -> _SafeJSON:
        try:
            rgb, ts = videos.read_frame_rgb(video_id, frame_index)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        metrics = analyze_image_quality(rgb)
        img = Image.fromarray(rgb)
        img.thumbnail((1100, 1100), Image.Resampling.LANCZOS)
        return _SafeJSON(
            {
                "frame_index": frame_index,
                "timestamp_sec": ts,
                "image_data": _img_to_b64(img, quality=85),
                "metrics": metrics,
            }
        )

    @router.get("/api/video/list")
    def list_videos() -> _SafeJSON:
        return _SafeJSON({"videos": videos.list_videos()})

    @router.delete("/api/video/{video_id}")
    def delete_video(video_id: str) -> _SafeJSON:
        videos.delete(video_id)
        return _SafeJSON({"deleted": video_id})

    @router.get("/api/video/{video_id}/stream")
    def stream_video(video_id: str) -> FileResponse:
        try:
            asset = videos.get(video_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not asset.path.is_file():
            raise HTTPException(status_code=404, detail="Video file missing")
        ext = asset.path.suffix.lower()
        mime = {
            ".mp4": "video/mp4",
            ".m4v": "video/mp4",
            ".webm": "video/webm",
            ".mov": "video/quicktime",
            ".mkv": "video/x-matroska",
            ".avi": "video/x-msvideo",
        }.get(ext, "application/octet-stream")
        return FileResponse(str(asset.path), media_type=mime, filename=asset.filename)

    @router.post("/api/video/{video_id}/extract")
    def extract_video_frames(video_id: str, req: ExtractRequest) -> _SafeJSON:
        try:
            payload = videos.extract_candidates(
                video_id,
                mode=req.mode,
                interval_sec=req.interval_sec,
                max_frames=req.max_frames,
                dedupe=req.dedupe,
                in_frame=req.in_frame,
                out_frame=req.out_frame,
                weights=req.weights,
            )
            return _SafeJSON(payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @router.post("/api/video/{video_id}/send-to-enhance")
    def send_frame_to_enhance(video_id: str, req: FrameSelectActionRequest) -> Any:
        if not req.frame_indices:
            raise HTTPException(status_code=400, detail="Select at least one frame")
        idx = int(req.frame_indices[0])
        try:
            full_img, ts, fname = videos.get_full_res_image(video_id, idx)
            asset = videos.get(video_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        doc = docs.create(
            fname,
            full_img,
            metadata={
                "source_video": asset.filename,
                "frame_index": str(idx),
                "timestamp_sec": f"{ts:.3f}s",
            },
        )
        return render_doc_fn(doc, doc.current_params, is_preview=True)

    @router.post("/api/video/{video_id}/export-frames")
    def export_video_frames(video_id: str, req: FrameSelectActionRequest) -> _SafeJSON:
        if not req.frame_indices:
            raise HTTPException(status_code=400, detail="No frames selected")
        FRAMES_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        fmt = req.format.lower().strip()
        ext = ".png" if fmt == "png" else ".webp" if fmt == "webp" else ".jpg"
        saved = []
        for idx in req.frame_indices:
            full_img, ts, fname = videos.get_full_res_image(video_id, int(idx))
            dest = FRAMES_EXPORT_DIR / (Path(fname).stem + ext)
            if ext == ".png":
                full_img.save(dest, format="PNG", optimize=True)
            elif ext == ".webp":
                full_img.save(dest, format="WEBP", quality=int(req.quality))
            else:
                full_img.convert("RGB").save(dest, format="JPEG", quality=int(req.quality), subsampling=0)
            saved.append({"frame_index": int(idx), "timestamp_sec": ts, "path": str(dest)})
        return _SafeJSON({"saved_dir": str(FRAMES_EXPORT_DIR), "count": len(saved), "files": saved})

    @router.post("/api/video/{video_id}/batch-enhance")
    def batch_enhance_video_frames(video_id: str, req: FrameSelectActionRequest) -> _SafeJSON:
        if not req.frame_indices:
            raise HTTPException(status_code=400, detail="No frames selected")
        out_dir = EXPORT_DIR / f"VideoEnhance_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        out_dir.mkdir(parents=True, exist_ok=True)
        params = EditParams.from_dict(req.params or {"ai_upscale": "4x", "face_restore": True, "clarity": 18, "sharpen": 38})
        results = []
        for idx in req.frame_indices:
            full_img, ts, fname = videos.get_full_res_image(video_id, int(idx))
            res = pipeline.render_studio(full_img, params, is_preview=False, include_histogram=False)
            dest = out_dir / (Path(fname).stem + "-enhanced.png")
            res.image.save(dest, format="PNG", optimize=True)
            results.append({"frame_index": int(idx), "timestamp_sec": ts, "path": str(dest)})
        return _SafeJSON({"output_dir": str(out_dir), "count": len(results), "results": results})

    @router.post("/api/video/{video_id}/add-to-library")
    def add_video_frames_to_library(video_id: str, req: FrameSelectActionRequest) -> _SafeJSON:
        if not req.frame_indices:
            raise HTTPException(status_code=400, detail="No frames selected")
        asset = videos.get(video_id)
        added = []
        for idx in req.frame_indices:
            full_img, ts, fname = videos.get_full_res_image(video_id, int(idx))
            entry = add_to_library(
                full_img,
                fname,
                collection=req.collection or "Frame Captures",
                tags=["video-frame"],
                source="frame_select",
                metadata={"source_video": asset.filename, "timestamp_sec": f"{ts:.2f}s"},
            )
            added.append({"id": entry["id"], "filename": entry["filename"], "quality_score": entry["quality_score"]})
        return _SafeJSON({"count": len(added), "items": added})

    @router.get("/api/documents/{doc_id}/analyze")
    def analyze_document(doc_id: str) -> _SafeJSON:
        doc = docs.get(doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found")
        return _SafeJSON(analyze_image_quality(doc.source_preview))

    @router.post("/api/documents/{doc_id}/intelligence")
    def oblique_intelligence(doc_id: str, req: IntelligenceRequest) -> _SafeJSON:
        doc = docs.get(doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found")
        analysis = analyze_image_quality(doc.source_preview)
        plan = interpret_command(req.prompt, req.params, analysis)
        return _SafeJSON({**plan, "analysis": analysis})

    @router.get("/api/filters/catalog")
    def get_filter_catalog() -> _SafeJSON:
        return _SafeJSON({"filters": FILTER_CATALOG, "recipes": load_filter_recipes()})

    @router.post("/api/filters/recipes")
    def save_recipe(req: FilterRecipeRequest) -> _SafeJSON:
        if not req.name.strip():
            raise HTTPException(status_code=400, detail="Recipe name required")
        return _SafeJSON({"recipes": save_filter_recipe(req.name.strip(), req.stack)})

    @router.post("/api/documents/{doc_id}/filter-preview")
    def preview_filters(doc_id: str, req: FilterPreviewRequest) -> _SafeJSON:
        doc = docs.get(doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found")
        params = EditParams.from_dict(req.params)
        res = pipeline.render_studio(doc.source_preview, params, is_preview=True, include_histogram=False)
        rgb = np.asarray(res.image.convert("RGB"), dtype=np.uint8)
        filtered = apply_filter_stack(rgb, req.stack)
        return _SafeJSON({"image_data": _img_to_b64(Image.fromarray(filtered), quality=90)})

    @router.post("/api/documents/{doc_id}/export-comparison")
    def export_comparison(doc_id: str, req: ComparisonExportRequest) -> Response:
        doc = docs.get(doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found")
        params = EditParams.from_dict(req.params)
        res = pipeline.render_studio(doc.source_full, params, is_preview=False, include_histogram=False)
        after_img = res.image.convert("RGB")
        before_img = doc.source_full.convert("RGB").resize(after_img.size, Image.Resampling.LANCZOS)
        gap = 8
        canvas = Image.new("RGB", (after_img.width * 2 + gap, after_img.height), (15, 15, 19))
        canvas.paste(before_img, (0, 0))
        canvas.paste(after_img, (after_img.width + gap, 0))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([16, 16, 118, 48], fill=(15, 15, 19))
        draw.text((28, 24), "BEFORE", fill=(236, 236, 241))
        draw.rectangle([after_img.width + gap + 16, 16, after_img.width + gap + 150, 48], fill=(75, 59, 255))
        draw.text((after_img.width + gap + 28, 24), "OBLIQUE AI", fill=(255, 255, 255))

        EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        out_name = f"{Path(doc.filename).stem}-before-after.png"
        dest = EXPORT_DIR / out_name
        buf = io.BytesIO()
        canvas.save(buf, format="PNG", optimize=True)
        data = buf.getvalue()
        dest.write_bytes(data)
        return Response(
            content=data,
            media_type="image/png",
            headers={
                "Content-Disposition": f'attachment; filename="{out_name}"',
                "X-Saved-Path": str(dest),
            },
        )

    @router.get("/api/library")
    def list_library(q: str = "", collection: str = "All", favourites: bool = False, min_quality: float = 0.0) -> _SafeJSON:
        return _SafeJSON(query_library(q=q, collection=collection, favourites_only=favourites, min_quality=min_quality))

    @router.post("/api/library/add-from-doc/{doc_id}")
    def library_add_doc(doc_id: str, req: LibraryAddDocRequest) -> _SafeJSON:
        doc = docs.get(doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found")
        params = EditParams.from_dict(req.params) if req.params else doc.current_params
        res = pipeline.render_studio(doc.source_full, params, is_preview=False, include_histogram=False)
        entry = add_to_library(
            res.image,
            doc.filename,
            collection=req.collection,
            tags=req.tags,
            source="enhance",
            metadata=doc.metadata,
        )
        return _SafeJSON(entry)

    @router.post("/api/library/{item_id}/toggle-fav")
    def library_toggle_fav(item_id: str) -> _SafeJSON:
        try:
            return _SafeJSON(toggle_favourite(item_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/api/library/{item_id}/open")
    def library_open_in_enhance(item_id: str) -> Any:
        items = load_library()
        found = next((i for i in items if i["id"] == item_id), None)
        if not found or not Path(found["path"]).is_file():
            raise HTTPException(status_code=404, detail="Library image not found")
        img = Image.open(found["path"]).convert("RGB")
        doc = docs.create(found["filename"], img, metadata=found.get("metadata") or {})
        return render_doc_fn(doc, doc.current_params, is_preview=True)

    @router.delete("/api/library/{item_id}")
    def library_delete(item_id: str) -> _SafeJSON:
        delete_library_item(item_id)
        return _SafeJSON({"deleted": item_id})

    @router.get("/api/flows")
    def get_flows() -> _SafeJSON:
        return _SafeJSON({"flows": load_flows()})

    @router.post("/api/flows")
    def create_or_update_flow(req: FlowSaveRequest) -> _SafeJSON:
        return _SafeJSON({"flows": save_flow(req.model_dump())})

    @router.post("/api/flows/run/{doc_id}")
    def run_flow_on_doc(doc_id: str, req: FlowRunRequest) -> Any:
        doc = docs.get(doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found")
        merged = dict(req.base_params or doc.current_params.to_dict())
        for node in req.nodes:
            if node.get("enabled", True):
                merged.update(node.get("params") or {})
        params = EditParams.from_dict(merged)
        doc.commit(params, "Oblique Flow")
        return render_doc_fn(doc, params, is_preview=True)

    @router.get("/api/presets/export")
    def export_presets_json() -> _SafeJSON:
        return _SafeJSON({"presets": load_all_presets()})

    @router.post("/api/presets/import")
    def import_preset_json(req: PresetImportRequest) -> _SafeJSON:
        if not req.name.strip():
            raise HTTPException(status_code=400, detail="Preset name required")
        save_user_preset(req.name.strip(), EditParams.from_dict(req.params))
        return _SafeJSON({"status": "ok", "presets": load_all_presets()})

    return router
