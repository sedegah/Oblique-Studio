from __future__ import annotations

import base64
import io
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse as _BaseJSONResponse, Response


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


class JSONResponse(_BaseJSONResponse):
    def render(self, content: Any) -> bytes:
        return json.dumps(
            content,
            ensure_ascii=False,
            allow_nan=False,
            indent=None,
            separators=(",", ":"),
            default=_json_default,
        ).encode("utf-8")
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.config import (
    EXPORT_DIR,
    IMAGE_EXTS,
    LUTS_DIR,
    ORIGINALS_DIR,
    RESULTS_DIR,
    SAMPLE_METADATA,
    SAMPLES_DIR,
    WEB_DIR,
    WEB_INDEX,
    ensure_dirs,
)
from app.lens_profiles import LENS_PROFILES, match_lens_profile
from app.enhance import EnhanceOptions
from app.lut_engine import list_available_luts, load_cube_lut
from app.masking import build_rubylith_overlay
from app.pipeline import ObliquePipeline
from app.session_store import DocumentStore, ObliqueDocument
from app.studio_engine import (
    EditParams,
    _apply_geometry,
    apply_export_finishing,
    compute_auto_develop,
    compute_histogram,
    compute_wb_from_point,
    decode_image_bytes,
    delete_user_preset,
    load_all_presets,
    save_user_preset,
)

ensure_dirs()

app = FastAPI(title="Oblique")
app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")
app.mount("/assets", StaticFiles(directory=str(WEB_DIR)), name="assets")

pipeline = ObliquePipeline()
docs = DocumentStore()

import threading as _threading


def _deferred_warmup() -> None:
    time.sleep(2.5)
    try:
        pipeline.warmup_gpu()
    except Exception:
        pass


@app.on_event("startup")
def _start_deferred_warmup() -> None:
    _threading.Thread(
        target=_deferred_warmup,
        daemon=True,
        name="oblique-gpu-warmup",
    ).start()

class RenderRequest(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict)
    commit_label: str | None = None
    preview: bool = True
    interactive: bool = False
    mask_index: int | None = None

class SnapshotCreateRequest(BaseModel):
    name: str = ""
    params: dict[str, Any] = Field(default_factory=dict)

class ExportRequest(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict)
    format: str = "jpeg"
    quality: int = 95
    save_history: bool = False
    resize_preset: str = "original"
    watermark_type: str = "none"
    watermark_text: str = "OBLIQUE"
    watermark_position: str = "bottom_right"
    watermark_opacity: float = 55.0

class PresetSaveRequest(BaseModel):
    name: str
    params: dict[str, Any] = Field(default_factory=dict)

class WBSampleRequest(BaseModel):
    x: float
    y: float
    params: dict[str, Any] = Field(default_factory=dict)

class BatchFolderRequest(BaseModel):
    folder_path: str
    params: dict[str, Any] = Field(default_factory=dict)
    format: str = "jpeg"
    quality: int = 95

def _safe_stem(name: str) -> str:
    stem = Path(name).stem or "photo"
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", stem).strip("-")
    return (cleaned or "photo")[:48]

def _encode_preview_b64(img: Image.Image, quality: int = 90, subsampling: int = 0) -> str:
    buf = io.BytesIO()
    if img.mode == "RGBA":
        img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    img.save(buf, format="JPEG", quality=quality, subsampling=subsampling)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

def _encode_export(img: Image.Image, fmt: str, quality: int) -> tuple[bytes, str, str]:
    f = fmt.lower().strip()
    q = int(np.clip(quality, 50, 100))
    buf = io.BytesIO()
    if img.mode == "RGBA" and f in {"jpeg", "jpg"}:
        f = "png"
    if f == "png":
        img.save(buf, format="PNG", optimize=True)
        return buf.getvalue(), "image/png", ".png"
    if f == "webp":
        img.save(buf, format="WEBP", quality=q, method=4)
        return buf.getvalue(), "image/webp", ".webp"
    if f == "tiff":
        img.save(buf, format="TIFF", compression="tiff_deflate")
        return buf.getvalue(), "image/tiff", ".tif"
    if f == "bmp":
        img.convert("RGB").save(buf, format="BMP")
        return buf.getvalue(), "image/bmp", ".bmp"
    img.convert("RGB").save(buf, format="JPEG", quality=q, subsampling=0)
    return buf.getvalue(), "image/jpeg", ".jpg"

def _render_doc_response(
    doc: ObliqueDocument,
    params: EditParams,
    is_preview: bool = True,
    interactive: bool = False,
) -> JSONResponse:
    if params.lens_profile == "auto":
        params.lens_profile = match_lens_profile(doc.metadata)
    if interactive and is_preview:
        src = doc.source_interactive or doc.source_preview
    else:
        src = doc.source_preview if is_preview else doc.source_full
    t0 = time.perf_counter()
    try:
        res = pipeline.render_studio(
            src,
            params,
            is_preview=is_preview,
            include_histogram=True,
            interactive=interactive,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    img_b64 = (
        _encode_preview_b64(res.image, quality=80, subsampling=2)
        if interactive
        else _encode_preview_b64(res.image, quality=90, subsampling=0)
    )
    payload: dict[str, Any] = {
        "doc_id": doc.doc_id,
        "filename": doc.filename,
        "image_data": img_b64,
        "width": doc.source_preview.width if interactive else res.image.width,
        "height": doc.source_preview.height if interactive else res.image.height,
        "full_width": doc.source_full.width,
        "full_height": doc.source_full.height,
        "engine": res.engine_used,
        "upscale": res.upscale_used,
        "face_engine": res.face_engine,
        "faces_restored": res.faces_restored,
        "elapsed_ms": elapsed_ms,
        "histogram": res.histogram,
        "interactive": interactive,
    }
    if not interactive:
        payload["params"] = params.to_dict()
        payload["history"] = doc.history_payload()
        payload["snapshots"] = doc.snapshots_payload()

    return JSONResponse(payload)

@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_INDEX)

@app.get("/api/status")
def status() -> JSONResponse:
    return JSONResponse(pipeline.status())

@app.get("/api/presets")
def list_presets() -> JSONResponse:
    return JSONResponse({"presets": load_all_presets()})

@app.get("/api/lens-profiles")
def list_lens_profiles() -> JSONResponse:
    return JSONResponse({"profiles": {k: v["label"] for k, v in LENS_PROFILES.items()}})

@app.post("/api/presets")
def create_preset(req: PresetSaveRequest) -> JSONResponse:
    if not req.name.strip():
        raise HTTPException(status_code=400, detail="Preset name is required.")
    key, item = save_user_preset(req.name, req.params)
    return JSONResponse({"key": key, "preset": item, "presets": load_all_presets()})

@app.delete("/api/presets/{key}")
def remove_preset(key: str) -> JSONResponse:
    if not delete_user_preset(key):
        raise HTTPException(status_code=404, detail="Custom preset not found.")
    return JSONResponse({"deleted": key, "presets": load_all_presets()})

@app.get("/api/luts")
def get_luts() -> JSONResponse:
    return JSONResponse({"luts": list_available_luts()})

@app.post("/api/luts")
async def upload_lut(file: UploadFile = File(...)) -> JSONResponse:
    raw = await file.read()
    if not raw or not (file.filename or "").lower().endswith(".cube"):
        raise HTTPException(status_code=400, detail="Please upload a valid .cube 3D LUT file.")
    safe_name = _safe_stem(file.filename or "custom") + ".cube"
    dest = LUTS_DIR / safe_name
    dest.write_bytes(raw)
    try:
        load_cube_lut(str(dest), dest.stat().st_mtime)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid .cube LUT: {exc}") from exc
    return JSONResponse({"id": f"cube:{safe_name}", "luts": list_available_luts()})

@app.get("/api/samples")
def list_samples() -> JSONResponse:
    items = []
    for path in sorted(SAMPLES_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            meta = SAMPLE_METADATA.get(path.name, {})
            items.append(
                {
                    "filename": path.name,
                    "title": meta.get("title", path.stem.replace("-", " ").title()),
                    "preset": meta.get("preset", "oblique_studio"),
                    "tag": meta.get("tag", "Sample"),
                    "url": f"/samples/{path.name}",
                }
            )
    return JSONResponse({"samples": items})

@app.get("/api/history")
def list_saved_results(limit: int = 20) -> JSONResponse:
    files = sorted(
        (p for p in RESULTS_DIR.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[: max(1, min(limit, 50))]
    return JSONResponse(
        {
            "items": [
                {
                    "filename": p.name,
                    "url": f"/results/{p.relative_to(RESULTS_DIR).as_posix()}",
                    "size_bytes": p.stat().st_size,
                    "modified": datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat(),
                }
                for p in files
            ]
        }
    )

@app.get("/api/documents")
def list_open_documents() -> JSONResponse:
    return JSONResponse({"documents": docs.list_filmstrip()})

@app.get("/api/documents/{doc_id}")
def get_open_document(doc_id: str) -> JSONResponse:
    doc = docs.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    params = doc.current_params
    res = pipeline.render_studio(doc.source_preview, params, is_preview=True, include_histogram=True)
    faces = pipeline.inspect_faces(doc.source_preview)
    return JSONResponse(
        {
            "doc_id": doc.doc_id,
            "filename": doc.filename,
            "full_width": doc.source_full.width,
            "full_height": doc.source_full.height,
            "width": res.image.width,
            "height": res.image.height,
            "original_url": f"/api/documents/{doc.doc_id}/original",
            "image_data": _encode_preview_b64(res.image),
            "histogram": res.histogram,
            "metadata": doc.metadata,
            "faces": faces,
            "params": params.to_dict(),
            "history": doc.history_payload(),
            "snapshots": doc.snapshots_payload(),
            "filmstrip": docs.list_filmstrip(),
        }
    )

@app.post("/api/documents")
async def open_document(
    file: UploadFile | None = File(None),
    sample: str | None = Form(None),
    local_path: str | None = Form(None),
) -> JSONResponse:
    source_name = "untitled.jpg"
    if file is not None:
        raw = await file.read()
        source_name = file.filename or source_name
        if not raw:
            raise HTTPException(status_code=400, detail="Empty file")
    elif sample:
        sample_path = (SAMPLES_DIR / Path(sample).name).resolve()
        if sample_path.parent != SAMPLES_DIR.resolve() or not sample_path.is_file():
            raise HTTPException(status_code=404, detail=f"Sample not found: {sample}")
        raw = sample_path.read_bytes()
        source_name = sample_path.name
    elif local_path:
        target = Path(local_path).expanduser().resolve()
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"File not found: {local_path}")
        if target.suffix.lower() not in IMAGE_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported image type: {target.suffix}")
        raw = target.read_bytes()
        source_name = target.name
    else:
        raise HTTPException(status_code=400, detail="Provide an image 'file', 'sample', or 'local_path'.")

    try:
        img, metadata = decode_image_bytes(raw, source_name)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

    doc = docs.create(source_name, img, metadata=metadata)
    hist = compute_histogram(doc.source_preview)
    faces = pipeline.inspect_faces(doc.source_preview)
    return JSONResponse(
        {
            "doc_id": doc.doc_id,
            "filename": doc.filename,
            "full_width": doc.source_full.width,
            "full_height": doc.source_full.height,
            "width": doc.source_preview.width,
            "height": doc.source_preview.height,
            "original_url": f"/api/documents/{doc.doc_id}/original",
            "image_data": _encode_preview_b64(doc.source_preview),
            "histogram": hist,
            "metadata": doc.metadata,
            "faces": faces,
            "params": doc.current_params.to_dict(),
            "history": doc.history_payload(),
            "snapshots": doc.snapshots_payload(),
            "filmstrip": docs.list_filmstrip(),
        }
    )

@app.get("/api/documents/{doc_id}/original")
def get_original_preview(doc_id: str) -> Response:
    doc = docs.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document session expired or not found.")
    buf = io.BytesIO()
    doc.source_preview.save(buf, format="JPEG", quality=92, subsampling=0)
    return Response(content=buf.getvalue(), media_type="image/jpeg")

@app.get("/api/documents/{doc_id}/faces")
def get_document_faces(doc_id: str) -> JSONResponse:
    doc = docs.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document session expired or not found.")
    return JSONResponse({"faces": pipeline.inspect_faces(doc.source_preview)})

@app.get("/api/documents/{doc_id}/metadata")
def get_document_metadata(doc_id: str) -> JSONResponse:
    doc = docs.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document session expired or not found.")
    return JSONResponse({"metadata": doc.metadata})

@app.post("/api/documents/{doc_id}/auto-develop")
def auto_develop_document(doc_id: str) -> JSONResponse:
    doc = docs.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document session expired or not found.")
    faces = pipeline.inspect_faces(doc.source_preview)
    auto_params = compute_auto_develop(doc.source_preview, has_faces=len(faces) > 0)
    cur = doc.current_params
    auto_params.rotate_90 = cur.rotate_90
    auto_params.flip_h = cur.flip_h
    auto_params.flip_v = cur.flip_v
    auto_params.straighten = cur.straighten
    auto_params.crop_x = cur.crop_x
    auto_params.crop_y = cur.crop_y
    auto_params.crop_w = cur.crop_w
    auto_params.crop_h = cur.crop_h
    doc.commit(auto_params, "Smart Auto-Develop")
    return _render_doc_response(doc, auto_params, is_preview=True)

@app.post("/api/documents/{doc_id}/wb-sample")
def sample_white_balance(doc_id: str, req: WBSampleRequest) -> JSONResponse:
    doc = docs.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document session expired or not found.")
    temp, tint = compute_wb_from_point(doc.source_preview, req.x, req.y)
    params = EditParams.from_dict(req.params)
    params.temperature = temp
    params.tint = tint
    params.auto_wb = 0.0
    doc.commit(params, f"WB Eyedropper ({temp:+.0f}, {tint:+.0f})")
    return _render_doc_response(doc, params, is_preview=True)

@app.post("/api/documents/{doc_id}/render")
def render_document(doc_id: str, req: RenderRequest) -> JSONResponse:
    doc = docs.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document session expired or not found.")
    params = EditParams.from_dict(req.params)
    if req.commit_label:
        doc.commit(params, req.commit_label)
    return _render_doc_response(doc, params, is_preview=req.preview, interactive=req.interactive and not req.commit_label)

@app.post("/api/documents/{doc_id}/mask-overlay")
def get_mask_overlay(doc_id: str, req: RenderRequest) -> JSONResponse:
    doc = docs.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document session expired or not found.")
    params = EditParams.from_dict(req.params)
    geom_img = _apply_geometry(doc.source_preview, params)
    rgb = np.asarray(geom_img, dtype=np.float32) / 255.0
    if params.masks and req.mask_index is not None and 0 <= req.mask_index < len(params.masks):
        target_mask = params.masks[req.mask_index]
    elif params.masks:
        target_mask = params.masks[0]
    else:
        target_mask = params.mask
    rgba = build_rubylith_overlay(rgb, target_mask)
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return JSONResponse({"overlay_data": b64})

@app.post("/api/documents/{doc_id}/snapshots")
def create_snapshot(doc_id: str, req: SnapshotCreateRequest) -> JSONResponse:
    doc = docs.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document session expired or not found.")
    params = EditParams.from_dict(req.params)
    res = pipeline.render_studio(doc.source_preview, params, is_preview=True, include_histogram=False)
    img_b64 = _encode_preview_b64(res.image, quality=88)
    snap = doc.add_snapshot(req.name, params, img_b64)
    return JSONResponse({"snapshot": {"id": snap.snap_id, "name": snap.name}, "snapshots": doc.snapshots_payload()})

@app.get("/api/documents/{doc_id}/snapshots/{snap_id}/image")
def get_snapshot_image(doc_id: str, snap_id: str) -> JSONResponse:
    doc = docs.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    snap = doc.get_snapshot(snap_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="Snapshot not found.")
    return JSONResponse({"id": snap.snap_id, "name": snap.name, "image_data": snap.image_data})

@app.post("/api/documents/{doc_id}/snapshots/{snap_id}/restore")
def restore_snapshot(doc_id: str, snap_id: str) -> JSONResponse:
    doc = docs.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    snap = doc.get_snapshot(snap_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="Snapshot not found.")
    params = EditParams.from_dict(snap.params)
    doc.commit(params, f"Snapshot: {snap.name}")
    return _render_doc_response(doc, params, is_preview=True)

@app.delete("/api/documents/{doc_id}/snapshots/{snap_id}")
def delete_snapshot(doc_id: str, snap_id: str) -> JSONResponse:
    doc = docs.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    doc.delete_snapshot(snap_id)
    return JSONResponse({"snapshots": doc.snapshots_payload()})

@app.post("/api/documents/{doc_id}/project/save")
def save_project_sidecar(doc_id: str, req: RenderRequest) -> Response:
    doc = docs.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document session expired or not found.")
    params = EditParams.from_dict(req.params)
    sidecar = {
        "oblique_version": "1.0",
        "source_filename": doc.filename,
        "saved_at": datetime.now(tz=timezone.utc).isoformat(),
        "params": params.to_dict(),
    }
    raw = json.dumps(sidecar, indent=2).encode("utf-8")
    out_name = f"{_safe_stem(doc.filename)}.oblique"
    return Response(
        content=raw,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{out_name}"'},
    )

@app.post("/api/documents/{doc_id}/project/load")
async def load_project_sidecar(doc_id: str, file: UploadFile = File(...)) -> JSONResponse:
    doc = docs.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document session expired or not found.")
    raw = await file.read()
    try:
        data = json.loads(raw.decode("utf-8"))
        param_dict = data.get("params") if isinstance(data, dict) and "params" in data else data
        params = EditParams.from_dict(param_dict)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid .oblique project file: {exc}") from exc
    doc.commit(params, f"Load Project: {file.filename or 'sidecar.oblique'}")
    return _render_doc_response(doc, params, is_preview=True)

@app.post("/api/documents/{doc_id}/undo")
def undo_document(doc_id: str) -> JSONResponse:
    doc = docs.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document session expired or not found.")
    params = doc.undo()
    return _render_doc_response(doc, params, is_preview=True)

@app.post("/api/documents/{doc_id}/redo")
def redo_document(doc_id: str) -> JSONResponse:
    doc = docs.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document session expired or not found.")
    params = doc.redo()
    return _render_doc_response(doc, params, is_preview=True)

@app.post("/api/documents/{doc_id}/history/{index}")
def jump_history(doc_id: str, index: int) -> JSONResponse:
    doc = docs.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document session expired or not found.")
    params = doc.jump_to(index)
    return _render_doc_response(doc, params, is_preview=True)

@app.post("/api/documents/{doc_id}/export")
def export_document(doc_id: str, req: ExportRequest) -> Response:
    doc = docs.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document session expired or not found.")
    params = EditParams.from_dict(req.params)
    t0 = time.perf_counter()
    try:
        res = pipeline.render_studio(doc.source_full, params, is_preview=False, include_histogram=False)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    final_img = apply_export_finishing(
        res.image,
        resize_preset=req.resize_preset,
        watermark_type=req.watermark_type,
        watermark_text=req.watermark_text,
        watermark_position=req.watermark_position,
        watermark_opacity=req.watermark_opacity,
    )
    out_bytes, media, ext = _encode_export(final_img, req.format, req.quality)
    stem = _safe_stem(doc.filename)
    out_name = f"{stem}-oblique{ext}"

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    saved_path = EXPORT_DIR / out_name
    if saved_path.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_name = f"{stem}-oblique-{stamp}{ext}"
        saved_path = EXPORT_DIR / out_name
    saved_path.write_bytes(out_bytes)

    if req.save_history:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        doc.source_full.save(ORIGINALS_DIR / f"{stamp}_{stem}.jpg", format="JPEG", quality=92)
        (RESULTS_DIR / f"{stamp}_{stem}_oblique{ext}").write_bytes(out_bytes)

    return Response(
        content=out_bytes,
        media_type=media,
        headers={
            "Content-Disposition": f'attachment; filename="{out_name}"',
            "X-Saved-Path": str(saved_path),
            "X-Image-Size": f"{final_img.width}x{final_img.height}",
            "X-Enhance-Time-Ms": str(elapsed_ms),
            "X-Face-Engine": res.face_engine,
            "X-Faces-Restored": str(res.faces_restored),
        },
    )

@app.post("/api/batch/folder")
def batch_process_folder(req: BatchFolderRequest) -> JSONResponse:
    folder = Path(req.folder_path).expanduser()
    if not folder.is_dir():
        raise HTTPException(status_code=400, detail=f"Folder not found: {folder}")
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise HTTPException(status_code=400, detail=f"No supported images found in {folder}")

    params = EditParams.from_dict(req.params)
    out_dir = RESULTS_DIR / f"batch_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for path in files:
        t0 = time.perf_counter()
        try:
            img, _ = decode_image_bytes(path.read_bytes(), path.name)
            res = pipeline.render_studio(img, params, is_preview=False, include_histogram=False)
            out_bytes, _, ext = _encode_export(res.image, req.format, req.quality)
            dest = out_dir / f"{_safe_stem(path.name)}-oblique{ext}"
            dest.write_bytes(out_bytes)
            results.append(
                {
                    "filename": path.name,
                    "status": "ok",
                    "output": str(dest.relative_to(RESULTS_DIR).as_posix()),
                    "faces": res.faces_restored,
                    "ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
            )
        except Exception as exc:
            results.append({"filename": path.name, "status": "error", "error": str(exc)})

    return JSONResponse({"output_dir": str(out_dir), "total": len(files), "results": results})

@app.post("/api/batch/upload")
async def batch_process_upload(
    files: list[UploadFile] = File(...),
    params_json: str = Form("{}"),
    format: str = Form("jpeg"),
    quality: int = Form(95),
) -> JSONResponse:
    try:
        params = EditParams.from_dict(json.loads(params_json))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid params_json: {exc}") from exc

    out_dir = RESULTS_DIR / f"batch_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for f in files:
        t0 = time.perf_counter()
        try:
            raw = await f.read()
            img, _ = decode_image_bytes(raw, f.filename or "photo.jpg")
            res = pipeline.render_studio(img, params, is_preview=False, include_histogram=False)
            out_bytes, _, ext = _encode_export(res.image, format, quality)
            dest = out_dir / f"{_safe_stem(f.filename or 'photo')}-oblique{ext}"
            dest.write_bytes(out_bytes)
            results.append(
                {
                    "filename": f.filename or "photo",
                    "status": "ok",
                    "output": str(dest.relative_to(RESULTS_DIR).as_posix()),
                    "faces": res.faces_restored,
                    "ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
            )
        except Exception as exc:
            results.append({"filename": f.filename or "photo", "status": "error", "error": str(exc)})

    return JSONResponse({"output_dir": str(out_dir), "total": len(files), "results": results})

@app.post("/api/enhance")
async def enhance_endpoint(
    file: UploadFile | None = File(None),
    sample: str | None = Form(None),
    engine: str = Form("hybrid"),
    upscale: str = Form("off"),
    face_restore: bool = Form(True),
    face_fidelity: float = Form(0.65),
    ai_denoise: float = Form(0.35),
    clarity_strength: float = Form(0.68),
    lowlight_strength: float = Form(0.55),
    neon_glow: float = Form(0.28),
    denoise: float = Form(0.32),
    vibrance: float = Form(0.34),
    warmth: float = Form(0.0),
    auto_color: float = Form(0.30),
    output_format: str = Form("jpeg"),
    save_history: bool = Form(False),
) -> Response:
    source_name = "photo.jpg"
    if file is not None:
        raw = await file.read()
        source_name = file.filename or source_name
        if not raw:
            raise HTTPException(status_code=400, detail="Empty file")
    elif sample:
        sample_path = (SAMPLES_DIR / Path(sample).name).resolve()
        if sample_path.parent != SAMPLES_DIR.resolve() or not sample_path.is_file():
            raise HTTPException(status_code=404, detail=f"Sample not found: {sample}")
        raw = sample_path.read_bytes()
        source_name = sample_path.name
    else:
        raise HTTPException(status_code=400, detail="Provide either an image 'file' or a 'sample' filename.")

    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read image: {exc}") from exc

    opts = EnhanceOptions(
        clarity_strength=float(np.clip(clarity_strength, 0.0, 1.0)),
        lowlight_strength=float(np.clip(lowlight_strength, 0.0, 1.0)),
        neon_glow=float(np.clip(neon_glow, 0.0, 1.0)),
        denoise=float(np.clip(denoise, 0.0, 1.0)),
        vibrance=float(np.clip(vibrance, 0.0, 1.0)),
        warmth=float(np.clip(warmth, -1.0, 1.0)),
        auto_color=float(np.clip(auto_color, 0.0, 1.0)),
    )

    t0 = time.perf_counter()
    try:
        enhanced = pipeline.enhance(
            img,
            opts,
            engine=engine,
            upscale=upscale,
            face_restore=face_restore,
            face_fidelity=float(np.clip(face_fidelity, 0.0, 1.0)),
            ai_denoise=float(np.clip(ai_denoise, 0.0, 1.0)),
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    out_bytes, media, ext = _encode_export(enhanced.image, output_format, 95)

    if save_history:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        stem = _safe_stem(source_name)
        img.save(ORIGINALS_DIR / f"{stamp}_{stem}.jpg", format="JPEG", quality=92)
        (RESULTS_DIR / f"{stamp}_{stem}_{enhanced.engine_used}{ext}").write_bytes(out_bytes)

    return Response(
        content=out_bytes,
        media_type=media,
        headers={
            "X-Enhance-Engine": enhanced.engine_used,
            "X-Enhance-Upscale": enhanced.upscale_used,
            "X-Face-Engine": enhanced.face_engine,
            "X-Faces-Restored": str(enhanced.faces_restored),
            "X-Enhance-Time-Ms": str(elapsed_ms),
            "X-Image-Size": f"{enhanced.image.width}x{enhanced.image.height}",
        },
    )


from app.roadmap_routes import create_roadmap_router
app.include_router(create_roadmap_router(docs, pipeline, _render_doc_response))

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
