use serde_json::{json, Value};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct AppConfig {
    pub app_root: PathBuf,
    pub web_dir: PathBuf,
    pub samples_dir: PathBuf,
    pub weights_dir: PathBuf,
    pub data_dir: PathBuf,
    pub logs_dir: PathBuf,
    pub webview_dir: PathBuf,
    pub originals_dir: PathBuf,
    pub results_dir: PathBuf,
    pub presets_dir: PathBuf,
    pub luts_dir: PathBuf,
    pub library_dir: PathBuf,
    pub workflows_dir: PathBuf,
    pub frames_dir: PathBuf,
    pub export_dir: PathBuf,
    pub frames_export_dir: PathBuf,
}

impl AppConfig {
    pub fn discover() -> Self {
        let exe_path = env::current_exe().unwrap_or_else(|_| PathBuf::from("Oblique.exe"));
        let exe_dir = exe_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));

        // Locate root containing web/ and weights/ (handles MSIX root, dist\Oblique\, or dev workspace root)
        let app_root = if let Ok(r) = env::var("OBLIQUE_APP_ROOT") {
            PathBuf::from(r)
        } else if exe_dir.join("web").exists() {
            exe_dir.clone()
        } else if exe_dir.join("dist").join("Oblique").join("web").exists() {
            exe_dir.join("dist").join("Oblique")
        } else {
            exe_dir
                .parent()
                .and_then(|p| p.parent())
                .filter(|p| p.join("web").exists())
                .map(Path::to_path_buf)
                .unwrap_or_else(|| exe_dir.clone())
        };

        let local_base = env::var("LOCALAPPDATA")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                env::var("USERPROFILE")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .map(|p| PathBuf::from(p).join("AppData").join("Local"))
            })
            .unwrap_or_else(env::temp_dir)
            .join("Oblique");

        let data_dir = local_base.join("data");
        let webview_dir = local_base.join("webview2");
        let pictures = env::var("USERPROFILE")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|p| PathBuf::from(p).join("Pictures"))
            .unwrap_or_else(|| data_dir.clone());
        let export_dir = pictures.join("Oblique");

        let cfg = Self {
            web_dir: app_root.join("web"),
            samples_dir: app_root.join("web").join("samples"),
            weights_dir: app_root.join("weights"),
            logs_dir: data_dir.join("logs"),
            originals_dir: data_dir.join("originals"),
            results_dir: data_dir.join("results"),
            presets_dir: data_dir.join("presets"),
            luts_dir: data_dir.join("luts"),
            library_dir: data_dir.join("library"),
            workflows_dir: data_dir.join("workflows"),
            frames_dir: data_dir.join("frames"),
            frames_export_dir: export_dir.join("Frames"),
            export_dir,
            data_dir,
            webview_dir,
            app_root,
        };
        cfg.ensure_dirs();
        cfg
    }

    pub fn ensure_dirs(&self) {
        for dir in [
            &self.data_dir,
            &self.logs_dir,
            &self.webview_dir,
            &self.originals_dir,
            &self.results_dir,
            &self.presets_dir,
            &self.luts_dir,
            &self.library_dir,
            &self.workflows_dir,
            &self.frames_dir,
            &self.export_dir,
            &self.frames_export_dir,
        ] {
            let _ = fs::create_dir_all(dir);
        }
    }

    pub fn realesrgan_onnx(&self) -> PathBuf {
        self.weights_dir.join("realesr-general-x4v3.onnx")
    }

    pub fn codeformer_onnx(&self) -> PathBuf {
        self.weights_dir.join("codeformer.onnx")
    }

    pub fn yunet_onnx(&self) -> PathBuf {
        self.weights_dir.join("face_detection_yunet_2023mar.onnx")
    }

    pub fn u2net_onnx(&self) -> PathBuf {
        self.weights_dir.join("u2netp.onnx")
    }
}

pub fn is_supported_image_ext(ext: &str) -> bool {
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "jpg" | "jpeg" | "png" | "webp" | "bmp" | "tif" | "tiff" | "gif"
    )
}

pub fn sample_metadata() -> Vec<(&'static str, &'static str, &'static str, &'static str)> {
    vec![
        ("neon-muse.jpg", "Neon Muse", "oblique_night", "Night Portrait"),
        ("portrait-crimson.jpg", "Crimson Portrait", "oblique_portrait", "Portrait"),
        ("after-hours.jpg", "After Hours", "oblique_night", "Low Light"),
        ("city-dusk.jpg", "City Dusk", "oblique_editorial", "Cityscape"),
    ]
}

pub fn lens_profiles_json() -> Value {
    json!({
        "off": {"label": "Off (Manual Only)", "k1": 0.0, "k2": 0.0, "vignette": 0.0, "defringe": 0.0},
        "auto": {"label": "Auto-Detect from EXIF", "k1": 0.0, "k2": 0.0, "vignette": 0.0, "defringe": 0.0},
        "canon_rf_24_70_28": {"label": "Canon RF 24-70mm f/2.8L IS USM", "k1": -0.028, "k2": 0.008, "vignette": 22.0, "defringe": 12.0},
        "canon_rf_50_12": {"label": "Canon RF 50mm f/1.2L USM", "k1": -0.012, "k2": 0.003, "vignette": 28.0, "defringe": 16.0},
        "canon_rf_85_12": {"label": "Canon RF 85mm f/1.2L USM", "k1": 0.014, "k2": -0.004, "vignette": 24.0, "defringe": 14.0},
        "sony_fe_24_70_gm2": {"label": "Sony FE 24-70mm f/2.8 GM II", "k1": -0.032, "k2": 0.009, "vignette": 24.0, "defringe": 10.0},
        "sony_fe_35_14_gm": {"label": "Sony FE 35mm f/1.4 GM", "k1": -0.018, "k2": 0.005, "vignette": 26.0, "defringe": 12.0},
        "sony_fe_50_12_gm": {"label": "Sony FE 50mm f/1.2 GM", "k1": -0.010, "k2": 0.002, "vignette": 24.0, "defringe": 10.0},
        "sony_fe_85_14_gm": {"label": "Sony FE 85mm f/1.4 GM", "k1": 0.016, "k2": -0.004, "vignette": 22.0, "defringe": 18.0},
        "nikon_z_24_70_28": {"label": "Nikon NIKKOR Z 24-70mm f/2.8 S", "k1": -0.025, "k2": 0.007, "vignette": 20.0, "defringe": 10.0},
        "fuji_xf_16_55_28": {"label": "Fujifilm XF 16-55mm f/2.8 R LM WR", "k1": -0.030, "k2": 0.008, "vignette": 22.0, "defringe": 14.0},
        "sigma_35_14_art": {"label": "Sigma 35mm f/1.4 DG DN Art", "k1": -0.020, "k2": 0.006, "vignette": 26.0, "defringe": 14.0},
        "leica_summilux_50": {"label": "Leica Summilux-M 50mm f/1.4 ASPH", "k1": -0.008, "k2": 0.002, "vignette": 26.0, "defringe": 10.0},
        "iphone_main_24": {"label": "Apple iPhone Main 24mm f/1.78", "k1": -0.014, "k2": 0.004, "vignette": 12.0, "defringe": 10.0},
        "pixel_main_25": {"label": "Google Pixel Main 25mm f/1.7", "k1": -0.014, "k2": 0.004, "vignette": 12.0, "defringe": 10.0},
        "generic_wide_24": {"label": "Generic Wide Angle (16-28mm)", "k1": -0.036, "k2": 0.010, "vignette": 22.0, "defringe": 14.0},
        "generic_standard_50": {"label": "Generic Standard Prime (35-50mm)", "k1": -0.012, "k2": 0.003, "vignette": 16.0, "defringe": 10.0},
        "generic_tele_85": {"label": "Generic Portrait / Telephoto (85-200mm)", "k1": 0.018, "k2": -0.004, "vignette": 18.0, "defringe": 10.0}
    })
}

pub fn builtin_presets_json() -> serde_json::Map<String, Value> {
    let mut m = serde_json::Map::new();
    m.insert("oblique_studio".into(), json!({
        "label": "Oblique Studio", "name": "Oblique Studio", "category": "Signature", "builtin": true,
        "params": {"exposure": 0.15, "contrast": 14.0, "highlights": -16.0, "shadows": 22.0, "whites": 10.0, "blacks": -8.0, "clarity": 18.0, "vibrance": 16.0, "sharpen": 24.0}
    }));
    m.insert("oblique_night".into(), json!({
        "label": "Oblique Night", "name": "Oblique Night", "category": "Low Light", "builtin": true,
        "params": {"exposure": 0.25, "contrast": 18.0, "highlights": -28.0, "shadows": 36.0, "lowlight_lift": 32.0, "clarity": 22.0, "vibrance": 20.0, "neon_bloom": 26.0, "denoise_luma": 18.0, "split_shadow_hue": 220.0, "split_shadow_sat": 14.0}
    }));
    m.insert("oblique_portrait".into(), json!({
        "label": "Oblique Portrait", "name": "Oblique Portrait", "category": "Portrait", "builtin": true,
        "params": {"exposure": 0.12, "contrast": 8.0, "highlights": -14.0, "shadows": 18.0, "temperature": 8.0, "vibrance": 12.0, "clarity": 6.0, "texture": -6.0, "sharpen": 18.0, "vignette": -12.0}
    }));
    m.insert("oblique_editorial".into(), json!({
        "label": "Oblique Editorial", "name": "Oblique Editorial", "category": "Editorial", "builtin": true,
        "params": {"exposure": 0.05, "contrast": 22.0, "highlights": -18.0, "shadows": 10.0, "blacks": -14.0, "clarity": 26.0, "saturation": -8.0, "vibrance": 14.0, "grain_amount": 12.0}
    }));
    m.insert("oblique_cinema".into(), json!({
        "label": "Oblique Cinema", "name": "Oblique Cinema", "category": "Cinema", "builtin": true,
        "params": {"exposure": -0.05, "contrast": 20.0, "highlights": -22.0, "shadows": 14.0, "temperature": 6.0, "vibrance": 10.0, "split_shadow_hue": 205.0, "split_shadow_sat": 22.0, "split_highlight_hue": 38.0, "split_highlight_sat": 18.0, "vignette": -18.0, "grain_amount": 14.0}
    }));
    m.insert("oblique_mono".into(), json!({
        "label": "Oblique Silver Mono", "name": "Oblique Silver Mono", "category": "Monochrome", "builtin": true,
        "params": {"contrast": 28.0, "highlights": -14.0, "shadows": 14.0, "whites": 18.0, "blacks": -18.0, "saturation": -100.0, "clarity": 28.0, "grain_amount": 16.0}
    }));
    m
}

pub fn filter_catalog_json() -> Value {
    json!([
        {"id": "studio_clean", "name": "Studio Clean", "category": "Signature", "params": {"exposure": 0.12, "contrast": 12.0, "shadows": 18.0, "clarity": 16.0, "vibrance": 14.0}},
        {"id": "kodak_gold", "name": "Warm Film 200", "category": "Film", "params": {"temperature": 16.0, "contrast": 14.0, "highlights": -12.0, "shadows": 12.0, "grain_amount": 16.0, "split_highlight_hue": 42.0, "split_highlight_sat": 18.0}},
        {"id": "cinestill_night", "name": "Tungsten Night", "category": "Cinema", "params": {"temperature": -14.0, "contrast": 20.0, "highlights": -24.0, "shadows": 28.0, "neon_bloom": 34.0, "split_shadow_hue": 210.0, "split_shadow_sat": 22.0}},
        {"id": "velvet_bw", "name": "Velvet B&W", "category": "Monochrome", "params": {"saturation": -100.0, "contrast": 30.0, "blacks": -16.0, "whites": 16.0, "clarity": 24.0, "grain_amount": 18.0}},
        {"id": "crisp_hdr", "name": "Crisp Detail", "category": "Clarity", "params": {"highlights": -32.0, "shadows": 36.0, "clarity": 32.0, "dehaze": 18.0, "sharpen": 30.0}}
    ])
}
