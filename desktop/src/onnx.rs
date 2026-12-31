use crate::config::AppConfig;
use half::f16;
use image::{imageops::FilterType, DynamicImage, ImageBuffer, Rgb, Rgba};
use ndarray::Array4;
use ort::environment::Environment;
use ort::ep::{DirectML, CPU};
use ort::session::Session;
use ort::value::Tensor;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

pub struct OnnxEngine {
    cfg: AppConfig,
    esrgan: Mutex<Option<Session>>,
    u2net: Mutex<Option<Session>>,
    codeformer: Mutex<Option<Session>>,
}

impl OnnxEngine {
    pub fn new(cfg: AppConfig) -> Self {
        Self {
            cfg,
            esrgan: Mutex::new(None),
            u2net: Mutex::new(None),
            codeformer: Mutex::new(None),
        }
    }

    fn find_ort_dll(&self) -> Option<PathBuf> {
        let candidates = [
            self.cfg.app_root.join("onnxruntime.dll"),
            self.cfg.app_root.join("vendor").join("onnxruntime").join("onnxruntime.dll"),
        ];
        candidates.into_iter().find(|p| p.exists())
    }

    fn ensure_ort_env(&self) -> Result<&Environment, String> {
        let res = ORT_ENV.get_or_init(|| {
            if let Some(dll) = self.find_ort_dll() {
                ort::init_from(&dll)
                    .map_err(|e| format!("Failed to load {}: {e}", dll.display()))?
                    .build()
                    .map_err(|e| format!("ORT Environment build error: {e}"))
            } else {
                Err("onnxruntime.dll not found next to Oblique.exe".into())
            }
        });
        match res {
            Ok(env) => Ok(env),
            Err(e) => Err(e.clone()),
        }
    }

    fn create_session(&self, model_path: &Path) -> Result<Session, String> {
        let env = self.ensure_ort_env()?;
        if !model_path.exists() {
            return Err(format!("Model weights missing: {}", model_path.display()));
        }
        Session::builder(env)
            .map_err(|e| format!("ORT SessionBuilder error: {e}"))?
            .with_execution_providers([
                DirectML::default().build(),
                CPU::default().build(),
            ])
            .map_err(|e| format!("ORT EP error: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| format!("Failed to load {}: {e}", model_path.display()))
    }

    pub fn realesrgan_available(&self) -> bool {
        self.find_ort_dll().is_some() && self.cfg.realesrgan_onnx().exists()
    }

    pub fn status_json(&self) -> Value {
        let ort_dll_present = self.find_ort_dll().is_some();
        let esrgan_present = self.cfg.realesrgan_onnx().exists();
        let codeformer_present = self.cfg.codeformer_onnx().exists();
        let yunet_present = self.cfg.yunet_onnx().exists();
        let u2net_present = self.cfg.u2net_onnx().exists();

        json!({
            "torch_installed": false,
            "onnx_runtime": if ort_dll_present { Value::String("DirectML GPU (Native Rust ORT)".into()) } else { Value::Null },
            "cuda_available": false,
            "gpu_name": null,
            "heif_supported": false,
            "checkpoint_ready": false,
            "checkpoint_path": "weights\\oblique_best.pt",
            "checkpoint_meta": null,
            "realesrgan_ready": ort_dll_present && esrgan_present,
            "realesrgan_weights_present": esrgan_present,
            "realesrgan_wdn_present": false,
            "realesrgan_path": "weights\\realesr-general-x4v3.onnx",
            "yunet_ready": yunet_present,
            "u2net_ready": ort_dll_present && u2net_present,
            "codeformer_ready": ort_dll_present && codeformer_present,
            "codeformer_weights_present": codeformer_present,
            "face_restore_mode": if ort_dll_present && codeformer_present { "codeformer" } else { "off" }
        })
    }

    pub fn upscale_realesrgan(&self, img: &DynamicImage, outscale: f32) -> Result<DynamicImage, String> {
        let mut guard = self.esrgan.lock().map_err(|_| "ESRGAN lock poisoned")?;
        if guard.is_none() {
            *guard = Some(self.create_session(&self.cfg.realesrgan_onnx())?);
        }
        let session = guard.as_mut().unwrap();

        let rgb = img.to_rgb8();
        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
        let scale = 4usize;
        let tile_size = 384usize;
        let tile_pad = 16usize;

        let mut out_buf = vec![0u8; (w * scale) * (h * scale) * 3];
        let tiles_x = (w + tile_size - 1) / tile_size;
        let tiles_y = (h + tile_size - 1) / tile_size;

        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                let in_x0 = tx * tile_size;
                let in_x1 = (in_x0 + tile_size).min(w);
                let in_y0 = ty * tile_size;
                let in_y1 = (in_y0 + tile_size).min(h);

                let pad_x0 = in_x0.saturating_sub(tile_pad);
                let pad_x1 = (in_x1 + tile_pad).min(w);
                let pad_y0 = in_y0.saturating_sub(tile_pad);
                let pad_y1 = (in_y1 + tile_pad).min(h);

                let pw = pad_x1 - pad_x0;
                let ph = pad_y1 - pad_y0;

                let mut input = Array4::<f16>::from_elem((1, 3, ph, pw), f16::ZERO);
                for y in 0..ph {
                    for x in 0..pw {
                        let p = rgb.get_pixel((pad_x0 + x) as u32, (pad_y0 + y) as u32);
                        input[[0, 0, y, x]] = f16::from_f32(p[0] as f32 / 255.0);
                        input[[0, 1, y, x]] = f16::from_f32(p[1] as f32 / 255.0);
                        input[[0, 2, y, x]] = f16::from_f32(p[2] as f32 / 255.0);
                    }
                }

                let tensor = Tensor::from_array(input).map_err(|e| format!("ESRGAN tensor: {e}"))?;
                let outputs = session
                    .run(ort::inputs![tensor])
                    .map_err(|e| format!("ESRGAN run: {e}"))?;
                let pred = outputs[0]
                    .try_extract_array::<f16>()
                    .map_err(|e| format!("ESRGAN output: {e}"))?;

                let out_x0 = in_x0 * scale;
                let out_y0 = in_y0 * scale;
                let copy_w = (in_x1 - in_x0) * scale;
                let copy_h = (in_y1 - in_y0) * scale;
                let src_x0 = (in_x0 - pad_x0) * scale;
                let src_y0 = (in_y0 - pad_y0) * scale;
                let out_w = w * scale;

                for dy in 0..copy_h {
                    for dx in 0..copy_w {
                        let dst_idx = ((out_y0 + dy) * out_w + (out_x0 + dx)) * 3;
                        let r = (pred[[0, 0, src_y0 + dy, src_x0 + dx]].to_f32().clamp(0.0, 1.0) * 255.0) as u8;
                        let g = (pred[[0, 1, src_y0 + dy, src_x0 + dx]].to_f32().clamp(0.0, 1.0) * 255.0) as u8;
                        let b = (pred[[0, 2, src_y0 + dy, src_x0 + dx]].to_f32().clamp(0.0, 1.0) * 255.0) as u8;
                        out_buf[dst_idx] = r;
                        out_buf[dst_idx + 1] = g;
                        out_buf[dst_idx + 2] = b;
                    }
                }
            }
        }

        let upscaled = ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw((w * scale) as u32, (h * scale) as u32, out_buf)
            .ok_or("Failed to construct upscaled image")?;
        let target_w = ((w as f32) * outscale).round().max(1.0) as u32;
        let target_h = ((h as f32) * outscale).round().max(1.0) as u32;
        let dyn_img = DynamicImage::ImageRgb8(upscaled);
        if dyn_img.width() != target_w || dyn_img.height() != target_h {
            Ok(dyn_img.resize_exact(target_w, target_h, FilterType::Lanczos3))
        } else {
            Ok(dyn_img)
        }
    }

    pub fn remove_background_u2net(&self, img: &DynamicImage, mode: &str) -> Result<DynamicImage, String> {
        let mut guard = self.u2net.lock().map_err(|_| "U2Net lock poisoned")?;
        if guard.is_none() {
            *guard = Some(self.create_session(&self.cfg.u2net_onnx())?);
        }
        let session = guard.as_mut().unwrap();

        let (orig_w, orig_h) = (img.width(), img.height());
        let resized = img.resize_exact(320, 320, FilterType::Triangle).to_rgb8();

        let mean = [0.485f32, 0.456, 0.406];
        let std = [0.229f32, 0.224, 0.225];
        let mut input = Array4::<f32>::zeros((1, 3, 320, 320));
        for y in 0..320usize {
            for x in 0..320usize {
                let p = resized.get_pixel(x as u32, y as u32);
                for c in 0..3 {
                    input[[0, c, y, x]] = ((p[c] as f32 / 255.0) - mean[c]) / std[c];
                }
            }
        }

        let tensor = Tensor::from_array(input).map_err(|e| format!("U2Net tensor: {e}"))?;
        let outputs = session
            .run(ort::inputs![tensor])
            .map_err(|e| format!("U2Net run: {e}"))?;
        let pred = outputs[0]
            .try_extract_array::<f32>()
            .map_err(|e| format!("U2Net output: {e}"))?;

        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &v in pred.iter() {
            if v < min_v { min_v = v; }
            if v > max_v { max_v = v; }
        }
        let span = (max_v - min_v).max(1e-6);

        let mut mask_small = ImageBuffer::<image::Luma<u8>, Vec<u8>>::new(320, 320);
        for y in 0..320u32 {
            for x in 0..320u32 {
                let norm = ((pred[[0, 0, y as usize, x as usize]] - min_v) / span).clamp(0.0, 1.0);
                // Mild S-curve to sharpen foreground alpha cleanly
                let clean = ((norm - 0.15) / 0.72).clamp(0.0, 1.0);
                mask_small.put_pixel(x, y, image::Luma([(clean * 255.0) as u8]));
            }
        }

        let mask_full = DynamicImage::ImageLuma8(mask_small)
            .resize_exact(orig_w, orig_h, FilterType::Triangle)
            .to_luma8();
        let src_rgb = img.to_rgb8();

        if mode == "transparent" {
            let mut out = ImageBuffer::<Rgba<u8>, Vec<u8>>::new(orig_w, orig_h);
            for y in 0..orig_h {
                for x in 0..orig_w {
                    let p = src_rgb.get_pixel(x, y);
                    let a = mask_full.get_pixel(x, y)[0];
                    out.put_pixel(x, y, Rgba([p[0], p[1], p[2], a]));
                }
            }
            Ok(DynamicImage::ImageRgba8(out))
        } else {
            let bg: [f32; 3] = match mode {
                "white" => [255.0, 255.0, 255.0],
                "black" => [0.0, 0.0, 0.0],
                _ => [18.0, 19.0, 24.0], // "dark" / studio backdrop
            };
            let mut out = ImageBuffer::<Rgb<u8>, Vec<u8>>::new(orig_w, orig_h);
            for y in 0..orig_h {
                for x in 0..orig_w {
                    let p = src_rgb.get_pixel(x, y);
                    let a = mask_full.get_pixel(x, y)[0] as f32 / 255.0;
                    let r = (p[0] as f32 * a + bg[0] * (1.0 - a)).clamp(0.0, 255.0) as u8;
                    let g = (p[1] as f32 * a + bg[1] * (1.0 - a)).clamp(0.0, 255.0) as u8;
                    let b = (p[2] as f32 * a + bg[2] * (1.0 - a)).clamp(0.0, 255.0) as u8;
                    out.put_pixel(x, y, Rgb([r, g, b]));
                }
            }
            Ok(DynamicImage::ImageRgb8(out))
        }
    }

    pub fn restore_face_codeformer(&self, img: &DynamicImage, fidelity: f32) -> Result<(DynamicImage, usize), String> {
        let mut guard = self.codeformer.lock().map_err(|_| "CodeFormer lock poisoned")?;
        if guard.is_none() {
            *guard = Some(self.create_session(&self.cfg.codeformer_onnx())?);
        }
        let session = guard.as_mut().unwrap();

        let src_rgb = img.to_rgb8();
        let (orig_w, orig_h) = (src_rgb.width(), src_rgb.height());
        let mut out = src_rgb.clone();

        // Crop a centered upper-portrait square region (avoid squashing whole landscape/portrait images to 512x512!)
        let crop_side = (orig_w.min(orig_h) as f32 * 0.78).round().max(128.0) as u32;
        let cx = orig_w / 2;
        let cy = (orig_h as f32 * 0.42).round() as u32;
        let x0 = cx.saturating_sub(crop_side / 2).min(orig_w.saturating_sub(crop_side));
        let y0 = cy.saturating_sub(crop_side / 2).min(orig_h.saturating_sub(crop_side));
        let crop_w = crop_side.min(orig_w - x0);
        let crop_h = crop_side.min(orig_h - y0);

        let crop_img = img.crop_imm(x0, y0, crop_w, crop_h);
        let resized = crop_img.resize_exact(512, 512, FilterType::Lanczos3).to_rgb8();
        let mut input = Array4::<f32>::zeros((1, 3, 512, 512));
        for y in 0..512usize {
            for x in 0..512usize {
                let p = resized.get_pixel(x as u32, y as u32);
                input[[0, 0, y, x]] = (p[0] as f32 / 255.0 - 0.5) / 0.5;
                input[[0, 1, y, x]] = (p[1] as f32 / 255.0 - 0.5) / 0.5;
                input[[0, 2, y, x]] = (p[2] as f32 / 255.0 - 0.5) / 0.5;
            }
        }

        let tensor = Tensor::from_array(input).map_err(|e| format!("CodeFormer tensor: {e}"))?;
        let outputs = session
            .run(ort::inputs![tensor])
            .map_err(|e| format!("CodeFormer run: {e}"))?;
        let pred = outputs[0]
            .try_extract_array::<f32>()
            .map_err(|e| format!("CodeFormer output: {e}"))?;

        let mut restored_512 = ImageBuffer::<Rgb<u8>, Vec<u8>>::new(512, 512);
        for y in 0..512u32 {
            for x in 0..512u32 {
                let r = ((pred[[0, 0, y as usize, x as usize]] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                let g = ((pred[[0, 1, y as usize, x as usize]] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                let b = ((pred[[0, 2, y as usize, x as usize]] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                restored_512.put_pixel(x, y, Rgb([r, g, b]));
            }
        }

        let restored_crop = DynamicImage::ImageRgb8(restored_512)
            .resize_exact(crop_w, crop_h, FilterType::Lanczos3)
            .to_rgb8();

        // Feathered elliptical blend into full-res image (preserves outer sharpness & skin tone)
        let strength = (1.0 - fidelity.clamp(0.0, 1.0) * 0.45).clamp(0.35, 0.92);
        let hcx = crop_w as f32 * 0.5;
        let hcy = crop_h as f32 * 0.5;
        let rx = (crop_w as f32 * 0.44).max(1.0);
        let ry = (crop_h as f32 * 0.44).max(1.0);
        for dy in 0..crop_h {
            for dx in 0..crop_w {
                let nx = (dx as f32 - hcx) / rx;
                let ny = (dy as f32 - hcy) / ry;
                let ell = (1.0 - ((nx * nx + ny * ny - 0.55) / 0.45)).clamp(0.0, 1.0);
                let alpha = ell * ell * (3.0 - 2.0 * ell) * strength;
                if alpha > 0.002 {
                    let s = src_rgb.get_pixel(x0 + dx, y0 + dy);
                    let r = restored_crop.get_pixel(dx, dy);
                    out.put_pixel(
                        x0 + dx,
                        y0 + dy,
                        Rgb([
                            (s[0] as f32 * (1.0 - alpha) + r[0] as f32 * alpha) as u8,
                            (s[1] as f32 * (1.0 - alpha) + r[1] as f32 * alpha) as u8,
                            (s[2] as f32 * (1.0 - alpha) + r[2] as f32 * alpha) as u8,
                        ]),
                    );
                }
            }
        }
        Ok((DynamicImage::ImageRgb8(out), 1))
    }
}
