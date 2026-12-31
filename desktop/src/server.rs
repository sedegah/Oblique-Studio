use crate::config::{
    filter_catalog_json, is_supported_image_ext, lens_profiles_json, sample_metadata, AppConfig,
};
use crate::imaging::{
    apply_export_resize, build_rubylith_overlay, compute_auto_develop, compute_histogram,
    compute_wb_from_point, decode_image_bytes, encode_export, encode_preview_b64,
    process_parametric_edits,
};
use crate::onnx::OnnxEngine;
use crate::params::EditParams;
use crate::store::{
    delete_user_preset, load_all_presets, load_flows, load_library, save_library,
    save_user_preset, DocumentStore, Snapshot,
};
use axum::extract::{DefaultBodyLimit, Multipart, Path as AxumPath, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use chrono::Utc;
use image::DynamicImage;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tower_http::services::{ServeDir, ServeFile};
use uuid::Uuid;

pub struct AppState {
    pub cfg: AppConfig,
    pub onnx: OnnxEngine,
    pub docs: DocumentStore,
}

fn safe_stem(name: &str) -> String {
    let stem = std::path::Path::new(name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("photo");
    let cleaned: String = stem
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
        .collect();
    let trimmed = cleaned.trim_matches('-');
    if trimmed.is_empty() {
        "photo".into()
    } else {
        trimmed.chars().take(48).collect()
    }
}

fn run_full_render(
    state: &AppState,
    base: &DynamicImage,
    params: &EditParams,
    interactive: bool,
) -> (DynamicImage, String, String, String, usize) {
    let mut engine_used = "rust-parametric".to_string();
    let mut upscale_used = "off".to_string();
    let mut face_engine = "off".to_string();
    let mut faces_restored = 0usize;

    // 1. Apply geometry first, then Real-ESRGAN neural restoration/upscale BEFORE parametric polish
    let mut img = crate::imaging::apply_geometry(base, params);

    if !interactive {
        let up_mode = params.upscale.trim().to_ascii_lowercase();
        if up_mode == "restore" || up_mode == "2x" || up_mode == "4x" {
            let scale = match up_mode.as_str() {
                "4x" => 4.0,
                "2x" => 2.0,
                _ => 1.0, // "restore": 4x neural super-res downsampled to 1.0x via Lanczos3!
            };
            if let Ok(up) = state.onnx.upscale_realesrgan(&img, scale) {
                img = up;
                upscale_used = up_mode;
                engine_used = "realesrgan-directml".into();
            }
        }
    }

    // 2. Apply full parametric tone/color/clarity/sharpen (without re-applying geometry)
    let mut no_geom = params.clone();
    no_geom.rotate_90 = 0;
    no_geom.flip_h = false;
    no_geom.flip_v = false;
    no_geom.crop_x = 0.0;
    no_geom.crop_y = 0.0;
    no_geom.crop_w = 1.0;
    no_geom.crop_h = 1.0;
    img = process_parametric_edits(&img, &no_geom);

    // 3. Neural Face Restoration & Background Removal
    if !interactive {
        if params.face_restore {
            if let Ok((restored, count)) = state.onnx.restore_face_codeformer(&img, params.face_fidelity) {
                img = restored;
                if count > 0 {
                    face_engine = "codeformer-directml".into();
                    faces_restored = count;
                }
            }
        }
        if params.remove_bg != "off" && !params.remove_bg.is_empty() {
            if let Ok(cut) = state.onnx.remove_background_u2net(&img, &params.remove_bg) {
                img = cut;
                if engine_used == "rust-parametric" {
                    engine_used = "u2net-directml".into();
                }
            }
        }
    }

    (img, engine_used, upscale_used, face_engine, faces_restored)
}

async fn api_status(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(state.onnx.status_json())
}

async fn api_presets(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({ "presets": load_all_presets(&state.cfg) }))
}

#[derive(Deserialize)]
struct PresetSaveReq {
    name: String,
    #[serde(default)]
    params: Value,
}

async fn api_save_preset(
    State(state): State<Arc<AppState>>,
    Json(req): Json<PresetSaveReq>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let key = save_user_preset(&state.cfg, &req.name, &req.params)
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    Ok(Json(json!({ "key": key, "presets": load_all_presets(&state.cfg) })))
}

async fn api_delete_preset(
    State(state): State<Arc<AppState>>,
    AxumPath(key): AxumPath<String>,
) -> Json<Value> {
    let deleted = delete_user_preset(&state.cfg, &key);
    Json(json!({ "deleted": deleted, "presets": load_all_presets(&state.cfg) }))
}

async fn api_lens_profiles() -> Json<Value> {
    let raw = lens_profiles_json();
    let mut labels = serde_json::Map::new();
    if let Value::Object(map) = raw {
        for (k, v) in map {
            let lbl = v.get("label").and_then(|s| s.as_str()).unwrap_or(&k).to_string();
            labels.insert(k, Value::String(lbl));
        }
    }
    Json(json!({ "profiles": labels }))
}

async fn api_luts(State(state): State<Arc<AppState>>) -> Json<Value> {
    let mut luts = vec![json!({ "id": "none", "label": "None (Off)" })];
    if let Ok(entries) = fs::read_dir(&state.cfg.luts_dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("cube")).unwrap_or(false) {
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    luts.push(json!({ "id": name, "name": name, "label": name.trim_end_matches(".cube") }));
                }
            }
        }
    }
    Json(json!({ "luts": luts }))
}

async fn api_upload_lut(
    State(state): State<Arc<AppState>>,
    mut mp: Multipart,
) -> Result<Json<Value>, (StatusCode, String)> {
    while let Some(field) = mp.next_field().await.map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))? {
        if let Some(fname) = field.file_name().map(str::to_string) {
            let data = field.bytes().await.map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
            let clean = PathBuf::from(&fname)
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "custom.cube".into());
            fs::write(state.cfg.luts_dir.join(&clean), &data)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            return Ok(Json(json!({ "saved": clean })));
        }
    }
    Err((StatusCode::BAD_REQUEST, "No LUT file provided".into()))
}

async fn api_samples(State(state): State<Arc<AppState>>) -> Json<Value> {
    let samples: Vec<Value> = sample_metadata()
        .into_iter()
        .filter(|(fname, _, _, _)| state.cfg.samples_dir.join(fname).is_file())
        .map(|(fname, title, preset, tag)| {
            json!({
                "filename": fname,
                "title": title,
                "preset": preset,
                "tag": tag,
                "url": format!("/samples/{fname}")
            })
        })
        .collect();
    Json(json!({ "samples": samples }))
}

async fn api_history(State(state): State<Arc<AppState>>) -> Json<Value> {
    let mut items = Vec::new();
    if let Ok(entries) = fs::read_dir(&state.cfg.results_dir) {
        for e in entries.flatten() {
            if let Some(name) = e.file_name().to_str() {
                items.push(json!({ "filename": name, "url": format!("/results/{name}") }));
            }
        }
    }
    Json(json!({ "history": items }))
}

async fn api_list_documents(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({ "documents": state.docs.list_filmstrip() }))
}

async fn api_open_document(
    State(state): State<Arc<AppState>>,
    mut mp: Multipart,
) -> Result<Json<Value>, (StatusCode, String)> {
    let mut raw_bytes: Option<Vec<u8>> = None;
    let mut source_name = "untitled.jpg".to_string();
    let mut sample_name: Option<String> = None;
    let mut local_path: Option<String> = None;

    while let Some(field) = mp.next_field().await.map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))? {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" => {
                if let Some(f) = field.file_name() {
                    source_name = f.to_string();
                }
                let bytes = field.bytes().await.map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
                if !bytes.is_empty() {
                    raw_bytes = Some(bytes.to_vec());
                }
            }
            "sample" => {
                sample_name = Some(field.text().await.unwrap_or_default());
            }
            "local_path" => {
                local_path = Some(field.text().await.unwrap_or_default());
            }
            _ => {}
        }
    }

    let raw = if let Some(b) = raw_bytes {
        b
    } else if let Some(s) = sample_name {
        let clean = std::path::Path::new(&s)
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or((StatusCode::BAD_REQUEST, "Invalid sample".into()))?;
        let p = state.cfg.samples_dir.join(clean);
        source_name = clean.to_string();
        fs::read(&p).map_err(|_| (StatusCode::NOT_FOUND, format!("Sample not found: {clean}")))?
    } else if let Some(lp) = local_path {
        let p = PathBuf::from(&lp);
        if !p.is_file() {
            return Err((StatusCode::NOT_FOUND, format!("File not found: {lp}")));
        }
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
        if !is_supported_image_ext(ext) {
            return Err((StatusCode::BAD_REQUEST, format!("Unsupported image format: .{ext}")));
        }
        source_name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or(source_name);
        fs::read(&p).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?
    } else {
        return Err((StatusCode::BAD_REQUEST, "Provide 'file', 'sample', or 'local_path'".into()));
    };

    let img = decode_image_bytes(&raw).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let mut meta = HashMap::new();
    meta.insert("Dimensions".into(), format!("{} x {}", img.width(), img.height()));
    meta.insert("Filename".into(), source_name.clone());

    let doc = state.docs.create(source_name, img, meta);
    let hist = compute_histogram(&doc.source_preview);
    let b64 = encode_preview_b64(&doc.source_preview, 90);

    Ok(Json(json!({
        "doc_id": doc.doc_id,
        "filename": doc.filename,
        "full_width": doc.source_full.width(),
        "full_height": doc.source_full.height(),
        "width": doc.source_preview.width(),
        "height": doc.source_preview.height(),
        "original_url": format!("/api/documents/{}/original", doc.doc_id),
        "image_data": b64,
        "histogram": hist,
        "metadata": doc.metadata,
        "faces": [],
        "params": doc.current_params,
        "history": doc.history_payload(),
        "snapshots": doc.snapshots_payload(),
        "filmstrip": state.docs.list_filmstrip(),
    })))
}

async fn api_get_document(
    State(state): State<Arc<AppState>>,
    AxumPath(doc_id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let doc = state.docs.get(&doc_id).ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    let (rendered, _, _, _, _) = run_full_render(&state, &doc.source_preview, &doc.current_params, true);
    let hist = compute_histogram(&rendered);
    Ok(Json(json!({
        "doc_id": doc.doc_id,
        "filename": doc.filename,
        "full_width": doc.source_full.width(),
        "full_height": doc.source_full.height(),
        "width": rendered.width(),
        "height": rendered.height(),
        "original_url": format!("/api/documents/{}/original", doc.doc_id),
        "image_data": encode_preview_b64(&rendered, 90),
        "histogram": hist,
        "metadata": doc.metadata,
        "faces": [],
        "params": doc.current_params,
        "history": doc.history_payload(),
        "snapshots": doc.snapshots_payload(),
        "filmstrip": state.docs.list_filmstrip(),
    })))
}

async fn api_get_original(
    State(state): State<Arc<AppState>>,
    AxumPath(doc_id): AxumPath<String>,
) -> Result<Response, (StatusCode, String)> {
    let doc = state.docs.get(&doc_id).ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    let (bytes, media, _) = encode_export(&doc.source_preview, "jpeg", 90);
    Ok(([(header::CONTENT_TYPE, media)], bytes).into_response())
}

async fn api_get_faces(
    State(state): State<Arc<AppState>>,
    AxumPath(doc_id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let _ = state.docs.get(&doc_id).ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    Ok(Json(json!({ "faces": [] })))
}

async fn api_get_metadata(
    State(state): State<Arc<AppState>>,
    AxumPath(doc_id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let doc = state.docs.get(&doc_id).ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    Ok(Json(json!({ "metadata": doc.metadata })))
}

#[derive(Deserialize)]
struct RenderReq {
    #[serde(default)]
    params: Value,
    commit_label: Option<String>,
    #[serde(default = "default_true")]
    preview: bool,
    #[serde(default)]
    interactive: bool,
}

fn default_true() -> bool { true }

async fn api_render(
    State(state): State<Arc<AppState>>,
    AxumPath(doc_id): AxumPath<String>,
    Json(req): Json<RenderReq>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let t0 = Instant::now();
    let params = EditParams::from_json_patch(&req.params);
    let doc = state
        .docs
        .update(&doc_id, |d| {
            if let Some(label) = req.commit_label.clone() {
                d.commit(label, params.clone());
            } else {
                d.current_params = params.clone();
            }
            d.clone()
        })
        .ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;

    let base = if req.preview { &doc.source_preview } else { &doc.source_full };
    let (rendered, engine_used, upscale_used, face_engine, faces_restored) =
        run_full_render(&state, base, &params, req.interactive);
    let hist = compute_histogram(&rendered);
    let quality = if req.interactive { 82 } else { 90 };
    let b64 = encode_preview_b64(&rendered, quality);

    Ok(Json(json!({
        "doc_id": doc.doc_id,
        "width": rendered.width(),
        "height": rendered.height(),
        "image_data": b64,
        "histogram": hist,
        "engine_used": engine_used,
        "upscale_used": upscale_used,
        "face_engine": face_engine,
        "faces_restored": faces_restored,
        "elapsed_ms": (t0.elapsed().as_secs_f64() * 1000.0).round(),
        "interactive": req.interactive,
        "params": doc.current_params,
        "history": doc.history_payload(),
        "snapshots": doc.snapshots_payload(),
    })))
}

async fn api_auto_develop(
    State(state): State<Arc<AppState>>,
    AxumPath(doc_id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let t0 = Instant::now();
    let doc = state.docs.get(&doc_id).ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    let use_neural = state.onnx.realesrgan_available();
    let mut auto_p = compute_auto_develop(&doc.source_preview, use_neural, false);
    auto_p.rotate_90 = doc.current_params.rotate_90;
    auto_p.flip_h = doc.current_params.flip_h;
    auto_p.flip_v = doc.current_params.flip_v;
    auto_p.straighten = doc.current_params.straighten;
    auto_p.crop_x = doc.current_params.crop_x;
    auto_p.crop_y = doc.current_params.crop_y;
    auto_p.crop_w = doc.current_params.crop_w;
    auto_p.crop_h = doc.current_params.crop_h;

    let updated = state
        .docs
        .update(&doc_id, |d| {
            d.commit("Smart Auto-Develop (AI)".into(), auto_p.clone());
            d.clone()
        })
        .unwrap();
    let (rendered, engine_used, upscale_used, face_engine, faces_restored) =
        run_full_render(&state, &updated.source_preview, &auto_p, false);
    Ok(Json(json!({
        "doc_id": updated.doc_id,
        "width": rendered.width(),
        "height": rendered.height(),
        "image_data": encode_preview_b64(&rendered, 92),
        "histogram": compute_histogram(&rendered),
        "engine_used": engine_used,
        "upscale_used": upscale_used,
        "face_engine": face_engine,
        "faces_restored": faces_restored,
        "elapsed_ms": (t0.elapsed().as_secs_f64() * 1000.0).round(),
        "interactive": false,
        "params": updated.current_params,
        "history": updated.history_payload(),
        "snapshots": updated.snapshots_payload(),
    })))
}

#[derive(Deserialize)]
struct WbReq {
    x: f32,
    y: f32,
    #[serde(default)]
    params: Value,
}

async fn api_wb_sample(
    State(state): State<Arc<AppState>>,
    AxumPath(doc_id): AxumPath<String>,
    Json(req): Json<WbReq>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let t0 = Instant::now();
    let doc = state.docs.get(&doc_id).ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    let (temp, tint) = compute_wb_from_point(&doc.source_preview, req.x, req.y);
    let mut p = EditParams::from_json_patch(&req.params);
    p.temperature = temp;
    p.tint = tint;
    let updated = state
        .docs
        .update(&doc_id, |d| {
            d.commit("White Balance Sample".into(), p.clone());
            d.clone()
        })
        .unwrap();
    let (rendered, engine_used, upscale_used, face_engine, faces_restored) =
        run_full_render(&state, &updated.source_preview, &p, false);
    Ok(Json(json!({
        "doc_id": updated.doc_id,
        "width": rendered.width(),
        "height": rendered.height(),
        "temperature": temp,
        "tint": tint,
        "image_data": encode_preview_b64(&rendered, 90),
        "histogram": compute_histogram(&rendered),
        "engine_used": engine_used,
        "upscale_used": upscale_used,
        "face_engine": face_engine,
        "faces_restored": faces_restored,
        "elapsed_ms": (t0.elapsed().as_secs_f64() * 1000.0).round(),
        "interactive": false,
        "params": updated.current_params,
        "history": updated.history_payload(),
        "snapshots": updated.snapshots_payload(),
    })))
}

#[derive(Deserialize)]
struct MaskOverlayReq {
    #[serde(default)]
    params: Value,
    mask_index: Option<usize>,
}

async fn api_mask_overlay(
    State(state): State<Arc<AppState>>,
    AxumPath(doc_id): AxumPath<String>,
    Json(req): Json<MaskOverlayReq>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let doc = state.docs.get(&doc_id).ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    let p = EditParams::from_json_patch(&req.params);
    let mask = req
        .mask_index
        .and_then(|i| p.masks.get(i))
        .unwrap_or(&p.mask);
    let overlay = build_rubylith_overlay(&doc.source_preview, mask);
    Ok(Json(json!({ "overlay_data": encode_preview_b64(&overlay, 85) })))
}

async fn api_undo(
    State(state): State<Arc<AppState>>,
    AxumPath(doc_id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let doc = state
        .docs
        .update(&doc_id, |d| {
            if d.history_index > 0 {
                d.history_index -= 1;
                d.current_params = d.history[d.history_index].params.clone();
            }
            d.clone()
        })
        .ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    let (rendered, _, _, _, _) = run_full_render(&state, &doc.source_preview, &doc.current_params, true);
    Ok(Json(json!({
        "doc_id": doc.doc_id,
        "image_data": encode_preview_b64(&rendered, 90),
        "histogram": compute_histogram(&rendered),
        "params": doc.current_params,
        "history": doc.history_payload(),
        "snapshots": doc.snapshots_payload(),
    })))
}

async fn api_redo(
    State(state): State<Arc<AppState>>,
    AxumPath(doc_id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let doc = state
        .docs
        .update(&doc_id, |d| {
            if d.history_index + 1 < d.history.len() {
                d.history_index += 1;
                d.current_params = d.history[d.history_index].params.clone();
            }
            d.clone()
        })
        .ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    let (rendered, _, _, _, _) = run_full_render(&state, &doc.source_preview, &doc.current_params, true);
    Ok(Json(json!({
        "doc_id": doc.doc_id,
        "image_data": encode_preview_b64(&rendered, 90),
        "histogram": compute_histogram(&rendered),
        "params": doc.current_params,
        "history": doc.history_payload(),
        "snapshots": doc.snapshots_payload(),
    })))
}

async fn api_history_jump(
    State(state): State<Arc<AppState>>,
    AxumPath((doc_id, index)): AxumPath<(String, usize)>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let doc = state
        .docs
        .update(&doc_id, |d| {
            if index < d.history.len() {
                d.history_index = index;
                d.current_params = d.history[index].params.clone();
            }
            d.clone()
        })
        .ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    let (rendered, _, _, _, _) = run_full_render(&state, &doc.source_preview, &doc.current_params, true);
    Ok(Json(json!({
        "doc_id": doc.doc_id,
        "image_data": encode_preview_b64(&rendered, 90),
        "histogram": compute_histogram(&rendered),
        "params": doc.current_params,
        "history": doc.history_payload(),
        "snapshots": doc.snapshots_payload(),
    })))
}

#[derive(Deserialize)]
struct SnapshotCreateReq {
    #[serde(default)]
    name: String,
    #[serde(default)]
    params: Value,
}

async fn api_create_snapshot(
    State(state): State<Arc<AppState>>,
    AxumPath(doc_id): AxumPath<String>,
    Json(req): Json<SnapshotCreateReq>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let snap_id = Uuid::new_v4().simple().to_string()[..8].to_string();
    let snaps = state
        .docs
        .update(&doc_id, |d| {
            let name = if req.name.trim().is_empty() {
                format!("Snapshot {}", d.snapshots.len() + 1)
            } else {
                req.name.trim().to_string()
            };
            d.snapshots.push(Snapshot {
                id: snap_id.clone(),
                name,
                params: EditParams::from_json_patch(&req.params),
                created_at: Utc::now().to_rfc3339(),
            });
            d.snapshots_payload()
        })
        .ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    Ok(Json(json!({ "snapshots": snaps })))
}

async fn api_snapshot_image(
    State(state): State<Arc<AppState>>,
    AxumPath((doc_id, snap_id)): AxumPath<(String, String)>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let doc = state.docs.get(&doc_id).ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    let snap = doc
        .snapshots
        .iter()
        .find(|s| s.id == snap_id)
        .ok_or((StatusCode::NOT_FOUND, "Snapshot not found".into()))?;
    let (rendered, _, _, _, _) = run_full_render(&state, &doc.source_preview, &snap.params, true);
    Ok(Json(json!({ "image_data": encode_preview_b64(&rendered, 88) })))
}

async fn api_restore_snapshot(
    State(state): State<Arc<AppState>>,
    AxumPath((doc_id, snap_id)): AxumPath<(String, String)>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let doc = state
        .docs
        .update(&doc_id, |d| {
            if let Some(s) = d.snapshots.iter().find(|s| s.id == snap_id).cloned() {
                d.commit(format!("Snapshot: {}", s.name), s.params);
            }
            d.clone()
        })
        .ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    let (rendered, _, _, _, _) = run_full_render(&state, &doc.source_preview, &doc.current_params, true);
    Ok(Json(json!({
        "doc_id": doc.doc_id,
        "image_data": encode_preview_b64(&rendered, 90),
        "histogram": compute_histogram(&rendered),
        "params": doc.current_params,
        "history": doc.history_payload(),
        "snapshots": doc.snapshots_payload(),
    })))
}

async fn api_delete_snapshot(
    State(state): State<Arc<AppState>>,
    AxumPath((doc_id, snap_id)): AxumPath<(String, String)>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let snaps = state
        .docs
        .update(&doc_id, |d| {
            d.snapshots.retain(|s| s.id != snap_id);
            d.snapshots_payload()
        })
        .ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    Ok(Json(json!({ "snapshots": snaps })))
}

async fn api_project_save(
    State(state): State<Arc<AppState>>,
    AxumPath(doc_id): AxumPath<String>,
    Json(body): Json<Value>,
) -> Result<Response, (StatusCode, String)> {
    let doc = state.docs.get(&doc_id).ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    let payload = json!({
        "format": "oblique-project",
        "version": 1,
        "filename": doc.filename,
        "params": body.get("params").cloned().unwrap_or_else(|| json!(doc.current_params)),
        "saved_at": Utc::now().to_rfc3339()
    });
    let bytes = serde_json::to_vec_pretty(&payload).unwrap_or_default();
    let fname = format!("{}.oblique", safe_stem(&doc.filename));
    Ok((
        [
            (header::CONTENT_TYPE, "application/json".to_string()),
            (header::CONTENT_DISPOSITION, format!("attachment; filename=\"{fname}\"")),
        ],
        bytes,
    )
        .into_response())
}

async fn api_project_load(
    State(state): State<Arc<AppState>>,
    AxumPath(doc_id): AxumPath<String>,
    mut mp: Multipart,
) -> Result<Json<Value>, (StatusCode, String)> {
    while let Some(field) = mp.next_field().await.map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))? {
        let bytes = field.bytes().await.map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
        let val: Value = serde_json::from_slice(&bytes).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
        let params = EditParams::from_json_patch(val.get("params").unwrap_or(&val));
        let doc = state
            .docs
            .update(&doc_id, |d| {
                d.commit("Loaded Project".into(), params.clone());
                d.clone()
            })
            .ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
        let (rendered, _, _, _, _) = run_full_render(&state, &doc.source_preview, &doc.current_params, true);
        return Ok(Json(json!({
            "doc_id": doc.doc_id,
            "image_data": encode_preview_b64(&rendered, 90),
            "histogram": compute_histogram(&rendered),
            "params": doc.current_params,
            "history": doc.history_payload(),
            "snapshots": doc.snapshots_payload(),
        })));
    }
    Err((StatusCode::BAD_REQUEST, "No project file provided".into()))
}

#[derive(Deserialize)]
struct ExportReq {
    #[serde(default)]
    params: Value,
    #[serde(default = "default_jpeg")]
    format: String,
    #[serde(default = "default_quality")]
    quality: u8,
    #[serde(default)]
    save_history: bool,
    #[serde(default = "default_original")]
    resize_preset: String,
}
fn default_jpeg() -> String { "jpeg".into() }
fn default_quality() -> u8 { 95 }
fn default_original() -> String { "original".into() }

async fn api_export(
    State(state): State<Arc<AppState>>,
    AxumPath(doc_id): AxumPath<String>,
    Json(req): Json<ExportReq>,
) -> Result<Response, (StatusCode, String)> {
    let doc = state.docs.get(&doc_id).ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    let params = EditParams::from_json_patch(&req.params);
    let (rendered, _, _, _, _) = run_full_render(&state, &doc.source_full, &params, false);
    let final_img = apply_export_resize(&rendered, &req.resize_preset);
    let (bytes, media, ext) = encode_export(&final_img, &req.format, req.quality);

    let stamp = Utc::now().format("%Y%m%d-%H%M%S");
    let stem = safe_stem(&doc.filename);
    let out_name = format!("{stem}_oblique_{stamp}{ext}");
    let _ = fs::create_dir_all(&state.cfg.export_dir);
    let saved_path = state.cfg.export_dir.join(&out_name);
    let _ = fs::write(&saved_path, &bytes);
    if req.save_history {
        let _ = fs::write(state.cfg.results_dir.join(&out_name), &bytes);
    }

    Ok((
        [
            (header::CONTENT_TYPE, media.to_string()),
            (header::CONTENT_DISPOSITION, format!("attachment; filename=\"{out_name}\"")),
            (
                header::HeaderName::from_static("x-saved-path"),
                saved_path.to_string_lossy().to_string(),
            ),
        ],
        bytes,
    )
        .into_response())
}

// --- Workspaces APIs (Intelligence, Filters, Library, Flows, Video) ---

async fn api_intelligence(
    State(state): State<Arc<AppState>>,
    AxumPath(doc_id): AxumPath<String>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let doc = state.docs.get(&doc_id).ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    let prompt = body.get("prompt").and_then(|v| v.as_str()).unwrap_or("").to_lowercase();
    let mut p = compute_auto_develop(&doc.source_preview, state.onnx.realesrgan_available(), false);
    if prompt.contains("warm") || prompt.contains("golden") {
        p.temperature += 18.0;
    }
    if prompt.contains("cool") || prompt.contains("night") {
        p.temperature -= 14.0;
        p.lowlight_lift = 24.0;
    }
    if prompt.contains("bw") || prompt.contains("black") || prompt.contains("mono") {
        p.saturation = -100.0;
        p.contrast = 26.0;
    }
    if prompt.contains("sharp") || prompt.contains("crisp") {
        p.clarity = 28.0;
        p.sharpen = 36.0;
    }
    Ok(Json(json!({
        "summary": "Analyzed exposure, contrast, and color balance locally.",
        "params_patch": p,
        "suggested_params": p,
        "quality_score": 88
    })))
}

async fn api_export_comparison(
    State(state): State<Arc<AppState>>,
    AxumPath(doc_id): AxumPath<String>,
    Json(body): Json<Value>,
) -> Result<Response, (StatusCode, String)> {
    let doc = state.docs.get(&doc_id).ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    let p = body
        .get("params")
        .filter(|v| v.as_object().map(|m| !m.is_empty()).unwrap_or(false))
        .map(EditParams::from_json_patch)
        .unwrap_or_else(|| doc.current_params.clone());
    let (after_img, _, _, _, _) = run_full_render(&state, &doc.source_preview, &p, false);
    let before = doc.source_preview.resize_exact(after_img.width(), after_img.height(), image::imageops::FilterType::Triangle).to_rgb8();
    let after = after_img.to_rgb8();
    let (w, h) = (before.width(), before.height());
    let mut combo = image::ImageBuffer::<image::Rgb<u8>, Vec<u8>>::new(w * 2, h);
    for y in 0..h {
        for x in 0..w {
            combo.put_pixel(x, y, *before.get_pixel(x, y));
            combo.put_pixel(x + w, y, *after.get_pixel(x, y));
        }
    }
    let fmt = body.get("format").and_then(|v| v.as_str()).unwrap_or("png");
    let (bytes, media, ext) = encode_export(&DynamicImage::ImageRgb8(combo), fmt, 95);
    let stamp = Utc::now().format("%Y%m%d-%H%M%S");
    let out_name = format!("{}_comparison_{stamp}{ext}", safe_stem(&doc.filename));
    let _ = fs::create_dir_all(&state.cfg.export_dir);
    let saved_path = state.cfg.export_dir.join(&out_name);
    let _ = fs::write(&saved_path, &bytes);
    Ok((
        [
            (header::CONTENT_TYPE, media.to_string()),
            (header::CONTENT_DISPOSITION, format!("attachment; filename=\"{out_name}\"")),
            (
                header::HeaderName::from_static("x-saved-path"),
                saved_path.to_string_lossy().to_string(),
            ),
        ],
        bytes,
    )
        .into_response())
}

#[derive(Deserialize)]
struct BatchFolderReq {
    folder_path: String,
    #[serde(default)]
    params: Value,
    #[serde(default = "default_jpeg")]
    format: String,
    #[serde(default = "default_quality")]
    quality: u8,
}

async fn api_batch_folder(
    State(state): State<Arc<AppState>>,
    Json(req): Json<BatchFolderReq>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let dir = PathBuf::from(&req.folder_path);
    if !dir.is_dir() {
        return Err((StatusCode::BAD_REQUEST, format!("Folder not found: {}", req.folder_path)));
    }
    let params = EditParams::from_json_patch(&req.params);
    let out_dir = state.cfg.export_dir.join(format!("Batch_{}", Utc::now().format("%Y%m%d-%H%M%S")));
    let _ = fs::create_dir_all(&out_dir);
    let mut processed = 0usize;
    if let Ok(entries) = fs::read_dir(&dir) {
        for e in entries.flatten() {
            let p = e.path();
            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
            if p.is_file() && is_supported_image_ext(ext) {
                if let Ok(raw) = fs::read(&p) {
                    if let Ok(img) = decode_image_bytes(&raw) {
                        let (rendered, _, _, _, _) = run_full_render(&state, &img, &params, false);
                        let (bytes, _, out_ext) = encode_export(&rendered, &req.format, req.quality);
                        let name = format!("{}_oblique{out_ext}", safe_stem(&p.to_string_lossy()));
                        let _ = fs::write(out_dir.join(name), &bytes);
                        processed += 1;
                    }
                }
            }
        }
    }
    Ok(Json(json!({ "processed": processed, "output_dir": out_dir.to_string_lossy() })))
}

async fn api_batch_upload(
    State(state): State<Arc<AppState>>,
    mut mp: Multipart,
) -> Result<Json<Value>, (StatusCode, String)> {
    let mut params = EditParams::default();
    let mut fmt = "jpeg".to_string();
    let mut quality = 95u8;
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    while let Some(field) = mp.next_field().await.map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))? {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "params" => {
                if let Ok(t) = field.text().await {
                    if let Ok(v) = serde_json::from_str::<Value>(&t) {
                        params = EditParams::from_json_patch(&v);
                    }
                }
            }
            "format" => { fmt = field.text().await.unwrap_or_else(|_| "jpeg".into()); }
            "quality" => { quality = field.text().await.ok().and_then(|s| s.parse().ok()).unwrap_or(95); }
            _ => {
                if let Some(fname) = field.file_name().map(str::to_string) {
                    if let Ok(b) = field.bytes().await {
                        if !b.is_empty() {
                            files.push((fname, b.to_vec()));
                        }
                    }
                }
            }
        }
    }
    let out_dir = state.cfg.export_dir.join(format!("Batch_{}", Utc::now().format("%Y%m%d-%H%M%S")));
    let _ = fs::create_dir_all(&out_dir);
    let mut processed = 0usize;
    for (fname, raw) in files {
        if let Ok(img) = decode_image_bytes(&raw) {
            let (rendered, _, _, _, _) = run_full_render(&state, &img, &params, false);
            let (bytes, _, out_ext) = encode_export(&rendered, &fmt, quality);
            let out_name = format!("{}_oblique{out_ext}", safe_stem(&fname));
            let _ = fs::write(out_dir.join(out_name), &bytes);
            processed += 1;
        }
    }
    Ok(Json(json!({ "processed": processed, "output_dir": out_dir.to_string_lossy() })))
}

async fn api_save_filter_recipe(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let path = state.cfg.presets_dir.join("filter_recipes.json");
    let mut list = fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str::<Vec<Value>>(&t).ok())
        .unwrap_or_default();
    list.push(body);
    let _ = fs::write(&path, serde_json::to_string_pretty(&list).unwrap_or_default());
    Json(json!({ "saved": true, "recipes": list }))
}

async fn api_flows_run(
    State(state): State<Arc<AppState>>,
    AxumPath(doc_id): AxumPath<String>,
    Json(_body): Json<Value>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let doc = state.docs.get(&doc_id).ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    let p = compute_auto_develop(&doc.source_preview, state.onnx.realesrgan_available(), false);
    let updated = state
        .docs
        .update(&doc_id, |d| {
            d.commit("Oblique Flow".into(), p.clone());
            d.clone()
        })
        .unwrap();
    let (rendered, _, _, _, _) = run_full_render(&state, &updated.source_preview, &p, false);
    Ok(Json(json!({
        "doc_id": updated.doc_id,
        "image_data": encode_preview_b64(&rendered, 90),
        "histogram": compute_histogram(&rendered),
        "params": updated.current_params,
        "history": updated.history_payload(),
    })))
}

async fn api_filter_catalog() -> Json<Value> {
    Json(json!({ "filters": filter_catalog_json() }))
}

async fn api_filter_preview(
    State(state): State<Arc<AppState>>,
    AxumPath(doc_id): AxumPath<String>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let doc = state.docs.get(&doc_id).ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    let p = EditParams::from_json_patch(body.get("params").unwrap_or(&body));
    let rendered = process_parametric_edits(&doc.source_preview, &p);
    Ok(Json(json!({ "image_data": encode_preview_b64(&rendered, 86) })))
}

async fn api_library_list(
    State(state): State<Arc<AppState>>,
    Query(_q): Query<HashMap<String, String>>,
) -> Json<Value> {
    let items = load_library(&state.cfg);
    Json(json!({
        "items": items,
        "total": items.len(),
        "duplicate_groups": [],
        "collections": ["Recent"]
    }))
}

async fn api_library_add_from_doc(
    State(state): State<Arc<AppState>>,
    AxumPath(doc_id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let doc = state.docs.get(&doc_id).ok_or((StatusCode::NOT_FOUND, "Document not found".into()))?;
    let item_id = Uuid::new_v4().simple().to_string()[..10].to_string();
    let dest = state.cfg.library_dir.join(format!("{item_id}.jpg"));
    let (bytes, _, _) = encode_export(&doc.source_full, "jpeg", 92);
    let _ = fs::write(&dest, &bytes);
    let mut items = load_library(&state.cfg);
    let entry = json!({
        "id": item_id,
        "filename": doc.filename,
        "path": dest.to_string_lossy(),
        "thumbnail": doc.thumbnail_b64,
        "favourite": false,
        "created_at": Utc::now().to_rfc3339()
    });
    items.insert(0, entry.clone());
    save_library(&state.cfg, &items);
    Ok(Json(json!({ "item": entry, "items": items })))
}

async fn api_library_open(
    State(state): State<Arc<AppState>>,
    AxumPath(item_id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let items = load_library(&state.cfg);
    let item = items
        .iter()
        .find(|i| i.get("id").and_then(|v| v.as_str()) == Some(item_id.as_str()))
        .ok_or((StatusCode::NOT_FOUND, "Library item not found".into()))?;
    let path = item.get("path").and_then(|v| v.as_str()).ok_or((StatusCode::NOT_FOUND, "Missing path".into()))?;
    let raw = fs::read(path).map_err(|e| (StatusCode::NOT_FOUND, e.to_string()))?;
    let img = decode_image_bytes(&raw).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let fname = item.get("filename").and_then(|v| v.as_str()).unwrap_or("photo.jpg").to_string();
    let doc = state.docs.create(fname, img, HashMap::new());
    Ok(Json(json!({
        "doc_id": doc.doc_id,
        "filename": doc.filename,
        "full_width": doc.source_full.width(),
        "full_height": doc.source_full.height(),
        "width": doc.source_preview.width(),
        "height": doc.source_preview.height(),
        "original_url": format!("/api/documents/{}/original", doc.doc_id),
        "image_data": encode_preview_b64(&doc.source_preview, 90),
        "histogram": compute_histogram(&doc.source_preview),
        "metadata": doc.metadata,
        "faces": [],
        "params": doc.current_params,
        "history": doc.history_payload(),
        "snapshots": doc.snapshots_payload(),
        "filmstrip": state.docs.list_filmstrip(),
    })))
}

async fn api_library_toggle_fav(
    State(state): State<Arc<AppState>>,
    AxumPath(item_id): AxumPath<String>,
) -> Json<Value> {
    let mut items = load_library(&state.cfg);
    for it in &mut items {
        if it.get("id").and_then(|v| v.as_str()) == Some(item_id.as_str()) {
            let cur = it.get("favourite").and_then(|v| v.as_bool()).unwrap_or(false);
            it["favourite"] = json!(!cur);
        }
    }
    save_library(&state.cfg, &items);
    Json(json!({ "items": items }))
}

async fn api_library_delete(
    State(state): State<Arc<AppState>>,
    AxumPath(item_id): AxumPath<String>,
) -> Json<Value> {
    let mut items = load_library(&state.cfg);
    items.retain(|i| i.get("id").and_then(|v| v.as_str()) != Some(item_id.as_str()));
    save_library(&state.cfg, &items);
    Json(json!({ "items": items }))
}

async fn api_flows_list(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({ "flows": load_flows(&state.cfg) }))
}

async fn api_video_list() -> Json<Value> {
    Json(json!({ "videos": [] }))
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let web_index = state.cfg.web_dir.join("index.html");
    let web_dir = state.cfg.web_dir.clone();
    let samples_dir = state.cfg.samples_dir.clone();
    let results_dir = state.cfg.results_dir.clone();

    Router::new()
        .route_service("/", ServeFile::new(web_index))
        .nest_service("/assets", ServeDir::new(web_dir))
        .nest_service("/samples", ServeDir::new(samples_dir))
        .nest_service("/results", ServeDir::new(results_dir))
        .route("/api/status", get(api_status))
        .route("/api/presets", get(api_presets).post(api_save_preset))
        .route("/api/presets/:key", delete(api_delete_preset))
        .route("/api/lens-profiles", get(api_lens_profiles))
        .route("/api/luts", get(api_luts).post(api_upload_lut))
        .route("/api/samples", get(api_samples))
        .route("/api/history", get(api_history))
        .route("/api/documents", get(api_list_documents).post(api_open_document))
        .route("/api/documents/:doc_id", get(api_get_document))
        .route("/api/documents/:doc_id/original", get(api_get_original))
        .route("/api/documents/:doc_id/faces", get(api_get_faces))
        .route("/api/documents/:doc_id/metadata", get(api_get_metadata))
        .route("/api/documents/:doc_id/render", post(api_render))
        .route("/api/documents/:doc_id/auto-develop", post(api_auto_develop))
        .route("/api/documents/:doc_id/wb-sample", post(api_wb_sample))
        .route("/api/documents/:doc_id/mask-overlay", post(api_mask_overlay))
        .route("/api/documents/:doc_id/undo", post(api_undo))
        .route("/api/documents/:doc_id/redo", post(api_redo))
        .route("/api/documents/:doc_id/history/:index", post(api_history_jump))
        .route("/api/documents/:doc_id/snapshots", post(api_create_snapshot))
        .route("/api/documents/:doc_id/snapshots/:snap_id/image", get(api_snapshot_image))
        .route("/api/documents/:doc_id/snapshots/:snap_id/restore", post(api_restore_snapshot))
        .route("/api/documents/:doc_id/snapshots/:snap_id", delete(api_delete_snapshot))
        .route("/api/documents/:doc_id/project/save", post(api_project_save))
        .route("/api/documents/:doc_id/project/load", post(api_project_load))
        .route("/api/documents/:doc_id/export", post(api_export))
        .route("/api/documents/:doc_id/export-comparison", post(api_export_comparison))
        .route("/api/batch/folder", post(api_batch_folder))
        .route("/api/batch/upload", post(api_batch_upload))
        .route("/api/documents/:doc_id/intelligence", post(api_intelligence))
        .route("/api/documents/:doc_id/filter-preview", post(api_filter_preview))
        .route("/api/filters/catalog", get(api_filter_catalog))
        .route("/api/filters/recipes", post(api_save_filter_recipe))
        .route("/api/library", get(api_library_list))
        .route("/api/library/add-from-doc/:doc_id", post(api_library_add_from_doc))
        .route("/api/library/:item_id/open", post(api_library_open))
        .route("/api/library/:item_id/toggle-fav", post(api_library_toggle_fav))
        .route("/api/library/:item_id", delete(api_library_delete))
        .route("/api/flows", get(api_flows_list))
        .route("/api/flows/run/:doc_id", post(api_flows_run))
        .route("/api/video/list", get(api_video_list))
        .layer(DefaultBodyLimit::max(128 * 1024 * 1024))
        .with_state(state)
}
