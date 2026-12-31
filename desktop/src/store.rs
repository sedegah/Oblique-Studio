use crate::config::{builtin_presets_json, AppConfig};
use crate::imaging::{encode_preview_b64, make_preview};
use crate::params::EditParams;
use chrono::Utc;
use image::DynamicImage;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::sync::RwLock;
use uuid::Uuid;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HistoryEntry {
    pub label: String,
    pub params: EditParams,
    pub timestamp: String,
}

#[derive(Clone, Debug)]
pub struct Snapshot {
    pub id: String,
    pub name: String,
    pub params: EditParams,
    pub created_at: String,
}

#[derive(Clone)]
pub struct ObliqueDocument {
    pub doc_id: String,
    pub filename: String,
    pub source_full: DynamicImage,
    pub source_preview: DynamicImage,
    pub thumbnail_b64: String,
    pub metadata: HashMap<String, String>,
    pub current_params: EditParams,
    pub history: Vec<HistoryEntry>,
    pub history_index: usize,
    pub snapshots: Vec<Snapshot>,
}

impl ObliqueDocument {
    pub fn new(filename: String, full: DynamicImage, metadata: HashMap<String, String>) -> Self {
        let preview = make_preview(&full, 1600);
        let thumb = make_preview(&preview, 220);
        let thumb_b64 = encode_preview_b64(&thumb, 78);
        let default_params = EditParams::default();
        let entry = HistoryEntry {
            label: "Original".into(),
            params: default_params.clone(),
            timestamp: Utc::now().to_rfc3339(),
        };
        Self {
            doc_id: Uuid::new_v4().simple().to_string()[..12].to_string(),
            filename,
            source_full: full,
            source_preview: preview,
            thumbnail_b64: thumb_b64,
            metadata,
            current_params: default_params,
            history: vec![entry],
            history_index: 0,
            snapshots: Vec::new(),
        }
    }

    pub fn commit(&mut self, label: String, params: EditParams) {
        self.history.truncate(self.history_index + 1);
        self.history.push(HistoryEntry {
            label,
            params: params.clone(),
            timestamp: Utc::now().to_rfc3339(),
        });
        if self.history.len() > 80 {
            self.history.remove(0);
        }
        self.history_index = self.history.len() - 1;
        self.current_params = params;
    }

    pub fn history_payload(&self) -> Value {
        json!({
            "index": self.history_index,
            "can_undo": self.history_index > 0,
            "can_redo": self.history_index + 1 < self.history.len(),
            "entries": self.history.iter().enumerate().map(|(i, e)| {
                json!({ "index": i, "label": e.label, "timestamp": e.timestamp, "active": i == self.history_index })
            }).collect::<Vec<_>>()
        })
    }

    pub fn snapshots_payload(&self) -> Vec<Value> {
        self.snapshots
            .iter()
            .map(|s| {
                json!({
                    "id": s.id,
                    "name": s.name,
                    "created_at": s.created_at
                })
            })
            .collect()
    }
}

pub struct DocumentStore {
    pub docs: RwLock<HashMap<String, ObliqueDocument>>,
    pub order: RwLock<Vec<String>>,
}

impl DocumentStore {
    pub fn new() -> Self {
        Self {
            docs: RwLock::new(HashMap::new()),
            order: RwLock::new(Vec::new()),
        }
    }

    pub fn create(
        &self,
        filename: String,
        img: DynamicImage,
        metadata: HashMap<String, String>,
    ) -> ObliqueDocument {
        let doc = ObliqueDocument::new(filename, img, metadata);
        let id = doc.doc_id.clone();
        self.docs.write().unwrap().insert(id.clone(), doc.clone());
        self.order.write().unwrap().push(id);
        doc
    }

    pub fn get(&self, id: &str) -> Option<ObliqueDocument> {
        self.docs.read().unwrap().get(id).cloned()
    }

    pub fn update<F, R>(&self, id: &str, f: F) -> Option<R>
    where
        F: FnOnce(&mut ObliqueDocument) -> R,
    {
        let mut guard = self.docs.write().unwrap();
        guard.get_mut(id).map(f)
    }

    pub fn list_filmstrip(&self) -> Vec<Value> {
        let docs = self.docs.read().unwrap();
        let order = self.order.read().unwrap();
        order
            .iter()
            .filter_map(|id| docs.get(id))
            .map(|d| {
                json!({
                    "doc_id": d.doc_id,
                    "filename": d.filename,
                    "width": d.source_full.width(),
                    "height": d.source_full.height(),
                    "thumb": d.thumbnail_b64,
                    "thumbnail": d.thumbnail_b64,
                })
            })
            .collect()
    }
}

pub fn load_all_presets(cfg: &AppConfig) -> Value {
    let mut all = builtin_presets_json();
    let user_file = cfg.presets_dir.join("user_presets.json");
    if let Ok(text) = fs::read_to_string(&user_file) {
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&text) {
            for (k, v) in map {
                all.insert(k, v);
            }
        }
    }
    Value::Object(all)
}

pub fn save_user_preset(cfg: &AppConfig, name: &str, params: &Value) -> Result<String, String> {
    let key: String = name
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let key = format!("user_{}", key.trim_matches('_'));
    let user_file = cfg.presets_dir.join("user_presets.json");
    let mut map = fs::read_to_string(&user_file)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Map<String, Value>>(&t).ok())
        .unwrap_or_default();
    map.insert(
        key.clone(),
        json!({
            "label": name,
            "name": name,
            "category": "Saved",
            "builtin": false,
            "params": params
        }),
    );
    fs::write(&user_file, serde_json::to_string_pretty(&map).unwrap_or_default())
        .map_err(|e| format!("Failed to save preset: {e}"))?;
    Ok(key)
}

pub fn delete_user_preset(cfg: &AppConfig, key: &str) -> bool {
    let user_file = cfg.presets_dir.join("user_presets.json");
    let mut map = fs::read_to_string(&user_file)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Map<String, Value>>(&t).ok())
        .unwrap_or_default();
    let removed = map.remove(key).is_some();
    if removed {
        let _ = fs::write(&user_file, serde_json::to_string_pretty(&map).unwrap_or_default());
    }
    removed
}

pub fn load_library(cfg: &AppConfig) -> Vec<Value> {
    let path = cfg.library_dir.join("catalog.json");
    fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str::<Vec<Value>>(&t).ok())
        .unwrap_or_default()
}

pub fn save_library(cfg: &AppConfig, items: &[Value]) {
    let path = cfg.library_dir.join("catalog.json");
    let _ = fs::write(&path, serde_json::to_string_pretty(items).unwrap_or_default());
}

pub fn load_flows(cfg: &AppConfig) -> Vec<Value> {
    let path = cfg.workflows_dir.join("flows.json");
    fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str::<Vec<Value>>(&t).ok())
        .unwrap_or_else(|| {
            vec![json!({
                "id": "quick_polish",
                "name": "One-Click Studio Polish",
                "steps": ["auto_develop", "sharpen"],
                "params": {"exposure": 0.15, "contrast": 14.0, "shadows": 22.0, "clarity": 18.0, "vibrance": 16.0}
            })]
        })
}
