use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

pub fn default_curve() -> Vec<[f32; 2]> {
    vec![[0.0, 0.0], [1.0, 1.0]]
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct HslBand {
    pub h: f32,
    pub s: f32,
    pub l: f32,
}

pub fn default_hsl() -> HashMap<String, HslBand> {
    let mut map = HashMap::new();
    for name in [
        "red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta",
    ] {
        map.insert(name.to_string(), HslBand::default());
    }
    map
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SelectiveMask {
    #[serde(rename = "type")]
    pub mask_type: String,
    pub invert: bool,
    pub exposure: f32,
    pub warmth: f32,
    pub clarity: f32,
    pub saturation: f32,
    pub bokeh: f32,
    pub cx: f32,
    pub cy: f32,
    pub rx: f32,
    pub ry: f32,
    pub feather: f32,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl Default for SelectiveMask {
    fn default() -> Self {
        Self {
            mask_type: "none".into(),
            invert: false,
            exposure: 0.0,
            warmth: 0.0,
            clarity: 0.0,
            saturation: 0.0,
            bokeh: 0.0,
            cx: 0.5,
            cy: 0.5,
            rx: 0.35,
            ry: 0.35,
            feather: 0.45,
            x1: 0.5,
            y1: 0.0,
            x2: 0.5,
            y2: 0.6,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct HealingSpot {
    pub x: f32,
    pub y: f32,
    pub r: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct EditParams {
    pub rotate_90: i32,
    pub flip_h: bool,
    pub flip_v: bool,
    pub straighten: f32,
    pub crop_x: f32,
    pub crop_y: f32,
    pub crop_w: f32,
    pub crop_h: f32,

    pub exposure: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub whites: f32,
    pub blacks: f32,
    pub dehaze: f32,
    pub lowlight_lift: f32,

    pub curve_rgb: Vec<[f32; 2]>,
    pub curve_r: Vec<[f32; 2]>,
    pub curve_g: Vec<[f32; 2]>,
    pub curve_b: Vec<[f32; 2]>,

    pub temperature: f32,
    pub tint: f32,
    pub vibrance: f32,
    pub saturation: f32,
    pub auto_wb: f32,
    pub split_shadow_hue: f32,
    pub split_shadow_sat: f32,
    pub split_highlight_hue: f32,
    pub split_highlight_sat: f32,

    pub hsl: HashMap<String, HslBand>,

    pub lut_name: String,
    pub lut_strength: f32,

    pub mask: SelectiveMask,
    pub masks: Vec<SelectiveMask>,

    pub texture: f32,
    pub clarity: f32,
    pub sharpen: f32,
    pub sharpen_radius: f32,
    pub sharpen_masking: f32,
    pub denoise_luma: f32,
    pub denoise_chroma: f32,
    pub neon_bloom: f32,
    pub vignette: f32,
    pub lens_profile: String,
    pub lens_distortion: f32,
    pub defringe: f32,
    pub grain_amount: f32,
    pub grain_size: f32,

    pub healing_spots: Vec<HealingSpot>,

    pub ai_engine: String,
    pub upscale: String,
    pub ai_denoise: f32,
    pub remove_bg: String,
    pub face_restore: bool,
    pub face_fidelity: f32,
    pub face_overrides: HashMap<String, Value>,
}

impl Default for EditParams {
    fn default() -> Self {
        Self {
            rotate_90: 0,
            flip_h: false,
            flip_v: false,
            straighten: 0.0,
            crop_x: 0.0,
            crop_y: 0.0,
            crop_w: 1.0,
            crop_h: 1.0,
            exposure: 0.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            dehaze: 0.0,
            lowlight_lift: 0.0,
            curve_rgb: default_curve(),
            curve_r: default_curve(),
            curve_g: default_curve(),
            curve_b: default_curve(),
            temperature: 0.0,
            tint: 0.0,
            vibrance: 0.0,
            saturation: 0.0,
            auto_wb: 0.0,
            split_shadow_hue: 215.0,
            split_shadow_sat: 0.0,
            split_highlight_hue: 38.0,
            split_highlight_sat: 0.0,
            hsl: default_hsl(),
            lut_name: "none".into(),
            lut_strength: 65.0,
            mask: SelectiveMask::default(),
            masks: Vec::new(),
            texture: 0.0,
            clarity: 0.0,
            sharpen: 0.0,
            sharpen_radius: 1.2,
            sharpen_masking: 25.0,
            denoise_luma: 0.0,
            denoise_chroma: 0.0,
            neon_bloom: 0.0,
            vignette: 0.0,
            lens_profile: "off".into(),
            lens_distortion: 0.0,
            defringe: 0.0,
            grain_amount: 0.0,
            grain_size: 1.4,
            healing_spots: Vec::new(),
            ai_engine: "instant".into(),
            upscale: "off".into(),
            ai_denoise: 35.0,
            remove_bg: "off".into(),
            face_restore: false,
            face_fidelity: 0.65,
            face_overrides: HashMap::new(),
        }
    }
}

impl EditParams {
    pub fn from_json_patch(val: &Value) -> Self {
        serde_json::from_value::<EditParams>(val.clone()).unwrap_or_default()
    }
}
