use crate::params::{EditParams, SelectiveMask};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use image::codecs::jpeg::JpegEncoder;
use image::{imageops::FilterType, DynamicImage, ImageBuffer, ImageFormat, Rgb, Rgba};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::io::Cursor;

pub fn decode_image_bytes(raw: &[u8]) -> Result<DynamicImage, String> {
    image::load_from_memory(raw).map_err(|e| format!("Could not decode image: {e}"))
}

pub fn make_preview(img: &DynamicImage, max_dim: u32) -> DynamicImage {
    let (w, h) = (img.width(), img.height());
    if w <= max_dim && h <= max_dim {
        img.clone()
    } else {
        img.resize(max_dim, max_dim, FilterType::Triangle)
    }
}

pub fn encode_preview_b64(img: &DynamicImage, quality: u8) -> String {
    let mut buf = Vec::new();
    match img {
        DynamicImage::ImageRgba8(_) | DynamicImage::ImageRgba16(_) | DynamicImage::ImageRgba32F(_) => {
            let mut cur = Cursor::new(&mut buf);
            let _ = img.write_to(&mut cur, ImageFormat::Png);
            format!("data:image/png;base64,{}", B64.encode(&buf))
        }
        _ => {
            let rgb = img.to_rgb8();
            let mut enc = JpegEncoder::new_with_quality(&mut buf, quality);
            let _ = enc.encode_image(&rgb);
            format!("data:image/jpeg;base64,{}", B64.encode(&buf))
        }
    }
}

pub fn encode_export(img: &DynamicImage, fmt: &str, quality: u8) -> (Vec<u8>, &'static str, &'static str) {
    let has_alpha = matches!(
        img,
        DynamicImage::ImageRgba8(_) | DynamicImage::ImageRgba16(_) | DynamicImage::ImageRgba32F(_)
    );
    let mut f = fmt.trim().to_ascii_lowercase();
    if has_alpha && (f == "jpeg" || f == "jpg") {
        f = "png".into();
    }
    let mut buf = Vec::new();
    match f.as_str() {
        "png" => {
            let mut cur = Cursor::new(&mut buf);
            let _ = img.write_to(&mut cur, ImageFormat::Png);
            (buf, "image/png", ".png")
        }
        "webp" => {
            let mut cur = Cursor::new(&mut buf);
            let _ = img.write_to(&mut cur, ImageFormat::WebP);
            (buf, "image/webp", ".webp")
        }
        "tiff" | "tif" => {
            let mut cur = Cursor::new(&mut buf);
            let _ = img.write_to(&mut cur, ImageFormat::Tiff);
            (buf, "image/tiff", ".tiff")
        }
        _ => {
            let rgb = img.to_rgb8();
            let mut enc = JpegEncoder::new_with_quality(&mut buf, quality.clamp(50, 100));
            let _ = enc.encode_image(&rgb);
            (buf, "image/jpeg", ".jpg")
        }
    }
}

pub fn apply_geometry(img: &DynamicImage, p: &EditParams) -> DynamicImage {
    let mut out = img.clone();
    match ((p.rotate_90 % 360) + 360) % 360 {
        90 => out = out.rotate90(),
        180 => out = out.rotate180(),
        270 => out = out.rotate270(),
        _ => {}
    }
    if p.flip_h {
        out = out.fliph();
    }
    if p.flip_v {
        out = out.flipv();
    }
    let cx = p.crop_x.clamp(0.0, 0.98);
    let cy = p.crop_y.clamp(0.0, 0.98);
    let cw = p.crop_w.clamp(0.02, 1.0 - cx);
    let ch = p.crop_h.clamp(0.02, 1.0 - cy);
    if cx > 0.001 || cy > 0.001 || cw < 0.999 || ch < 0.999 {
        let w = out.width();
        let h = out.height();
        let x0 = ((cx * w as f32).round() as u32).min(w.saturating_sub(1));
        let y0 = ((cy * h as f32).round() as u32).min(h.saturating_sub(1));
        let rw = ((cw * w as f32).round() as u32).max(1).min(w - x0);
        let rh = ((ch * h as f32).round() as u32).max(1).min(h - y0);
        out = out.crop_imm(x0, y0, rw, rh);
    }
    out
}

fn build_curve_lut(points: &[[f32; 2]]) -> [f32; 256] {
    let mut pts: Vec<[f32; 2]> = if points.len() >= 2 {
        points.to_vec()
    } else {
        vec![[0.0, 0.0], [1.0, 1.0]]
    };
    pts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
    let mut lut = [0.0f32; 256];
    for i in 0..256 {
        let x = i as f32 / 255.0;
        let y = if x <= pts[0][0] {
            pts[0][1]
        } else if x >= pts[pts.len() - 1][0] {
            pts[pts.len() - 1][1]
        } else {
            let mut val = x;
            for w in pts.windows(2) {
                if x >= w[0][0] && x <= w[1][0] {
                    let t = (x - w[0][0]) / (w[1][0] - w[0][0]).max(1e-6);
                    val = w[0][1] + t * (w[1][1] - w[0][1]);
                    break;
                }
            }
            val
        };
        lut[i] = y.clamp(0.0, 1.0);
    }
    lut
}

fn curve_is_identity(points: &[[f32; 2]]) -> bool {
    points.len() == 2
        && (points[0][0]).abs() < 1e-4
        && (points[0][1]).abs() < 1e-4
        && (points[1][0] - 1.0).abs() < 1e-4
        && (points[1][1] - 1.0).abs() < 1e-4
}

fn sample_lut(lut: &[f32; 256], v: f32) -> f32 {
    let pos = (v.clamp(0.0, 1.0) * 255.0).clamp(0.0, 255.0);
    let i0 = pos.floor() as usize;
    let i1 = (i0 + 1).min(255);
    let frac = pos - i0 as f32;
    lut[i0] * (1.0 - frac) + lut[i1] * frac
}

fn rgb_to_hsl(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let l = 0.5 * (max + min);
    let d = max - min;
    if d < 1e-6 {
        return (0.0, 0.0, l);
    }
    let s = if l > 0.5 { d / (2.0 - max - min).max(1e-6) } else { d / (max + min).max(1e-6) };
    let mut h = if (max - r).abs() < 1e-6 {
        (g - b) / d + if g < b { 6.0 } else { 0.0 }
    } else if (max - g).abs() < 1e-6 {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    h *= 60.0;
    (h, s, l)
}

fn hue_to_rgb(p: f32, q: f32, mut t: f32) -> f32 {
    if t < 0.0 { t += 1.0; }
    if t > 1.0 { t -= 1.0; }
    if t < 1.0 / 6.0 { return p + (q - p) * 6.0 * t; }
    if t < 0.5 { return q; }
    if t < 2.0 / 3.0 { return p + (q - p) * (2.0 / 3.0 - t) * 6.0; }
    p
}

fn hsl_to_rgb(h: f32, s: f32, l: f32) -> (f32, f32, f32) {
    if s < 1e-6 {
        return (l, l, l);
    }
    let h = ((h % 360.0) + 360.0) % 360.0 / 360.0;
    let q = if l < 0.5 { l * (1.0 + s) } else { l + s - l * s };
    let p = 2.0 * l - q;
    (
        hue_to_rgb(p, q, h + 1.0 / 3.0),
        hue_to_rgb(p, q, h),
        hue_to_rgb(p, q, h - 1.0 / 3.0),
    )
}

fn eval_mask_weight(m: &SelectiveMask, nx: f32, ny: f32) -> f32 {
    let raw = match m.mask_type.as_str() {
        "radial" => {
            let dx = (nx - m.cx) / m.rx.max(0.02);
            let dy = (ny - m.cy) / m.ry.max(0.02);
            let dist = (dx * dx + dy * dy).sqrt();
            let feather = m.feather.clamp(0.05, 1.0);
            let inner = (1.0 - feather).max(0.0);
            if dist <= inner {
                1.0
            } else if dist >= 1.0 {
                0.0
            } else {
                let t = (dist - inner) / (1.0 - inner).max(1e-4);
                1.0 - (t * t * (3.0 - 2.0 * t))
            }
        }
        "linear" => {
            let vx = m.x2 - m.x1;
            let vy = m.y2 - m.y1;
            let len2 = (vx * vx + vy * vy).max(1e-5);
            let proj = ((nx - m.x1) * vx + (ny - m.y1) * vy) / len2;
            1.0 - proj.clamp(0.0, 1.0)
        }
        _ => return 0.0,
    };
    if m.invert { 1.0 - raw } else { raw }
}

pub fn process_parametric_edits(img: &DynamicImage, p: &EditParams) -> DynamicImage {
    let geom = apply_geometry(img, p);
    let rgb_img = geom.to_rgb8();
    let (w, h) = (rgb_img.width() as usize, rgb_img.height() as usize);
    let src = rgb_img.as_raw();

    // Gentle gray-world Auto WB gains (matching Python _gentle_auto_color)
    let auto_wb_amt = (p.auto_wb / 100.0).clamp(0.0, 1.0);
    let (wb_r, wb_g, wb_b) = if auto_wb_amt > 0.01 {
        let mut sr = 0.0f64;
        let mut sg = 0.0f64;
        let mut sb = 0.0f64;
        let mut n = 0u64;
        for chunk in src.chunks_exact(12) {
            sr += chunk[0] as f64;
            sg += chunk[1] as f64;
            sb += chunk[2] as f64;
            n += 1;
        }
        let n = n.max(1) as f64;
        let (mr, mg, mb) = (sr / n / 255.0, sg / n / 255.0, sb / n / 255.0);
        let gray = (mr + mg + mb) / 3.0;
        if gray > 0.04 {
            let gr = (gray / mr.max(1e-4)).clamp(0.85, 1.18) as f32;
            let gg = (gray / mg.max(1e-4)).clamp(0.85, 1.18) as f32;
            let gb = (gray / mb.max(1e-4)).clamp(0.85, 1.18) as f32;
            let mix = 0.45 * auto_wb_amt;
            (1.0 + (gr - 1.0) * mix, 1.0 + (gg - 1.0) * mix, 1.0 + (gb - 1.0) * mix)
        } else {
            (1.0, 1.0, 1.0)
        }
    } else {
        (1.0, 1.0, 1.0)
    };

    let exp_gain = 2.0f32.powf(p.exposure.clamp(-4.0, 4.0));
    let contrast = (p.contrast / 100.0).clamp(-1.0, 1.0);
    let highlights = (p.highlights / 100.0).clamp(-1.0, 1.0);
    let shadows = (p.shadows / 100.0).clamp(-1.0, 1.0);
    let whites = (p.whites / 100.0).clamp(-1.0, 1.0);
    let blacks = (p.blacks / 100.0).clamp(-1.0, 1.0);
    let dehaze = (p.dehaze / 100.0).clamp(-1.0, 1.0);
    let lowlight = (p.lowlight_lift / 100.0).clamp(0.0, 1.0);

    let temp = (p.temperature / 100.0).clamp(-1.0, 1.0);
    let tint = (p.tint / 100.0).clamp(-1.0, 1.0);
    let vibrance = (p.vibrance / 100.0).clamp(-1.0, 1.0);
    let sat = (p.saturation / 100.0).clamp(-1.0, 1.0);
    let vignette = (p.vignette / 100.0).clamp(-1.0, 1.0);
    let grain = (p.grain_amount / 100.0).clamp(0.0, 1.0);

    let use_rgb_curve = !curve_is_identity(&p.curve_rgb);
    let use_r_curve = !curve_is_identity(&p.curve_r);
    let use_g_curve = !curve_is_identity(&p.curve_g);
    let use_b_curve = !curve_is_identity(&p.curve_b);
    let lut_rgb = if use_rgb_curve { Some(build_curve_lut(&p.curve_rgb)) } else { None };
    let lut_r = if use_r_curve { Some(build_curve_lut(&p.curve_r)) } else { None };
    let lut_g = if use_g_curve { Some(build_curve_lut(&p.curve_g)) } else { None };
    let lut_b = if use_b_curve { Some(build_curve_lut(&p.curve_b)) } else { None };

    let split_s_sat = (p.split_shadow_sat / 100.0).clamp(0.0, 1.0);
    let split_h_sat = (p.split_highlight_sat / 100.0).clamp(0.0, 1.0);
    let (sr, sg, sb) = hsl_to_rgb(p.split_shadow_hue, 1.0, 0.5);
    let (hr, hg, hb) = hsl_to_rgb(p.split_highlight_hue, 1.0, 0.5);

    let hsl_centers: [(&str, f32, f32); 8] = [
        ("red", 0.0, 30.0),
        ("orange", 30.0, 28.0),
        ("yellow", 60.0, 30.0),
        ("green", 120.0, 48.0),
        ("aqua", 180.0, 36.0),
        ("blue", 228.0, 42.0),
        ("purple", 278.0, 34.0),
        ("magenta", 322.0, 36.0),
    ];
    let active_hsl: Vec<(f32, f32, f32, f32, f32)> = hsl_centers
        .iter()
        .filter_map(|(name, center, width)| {
            let b = p.hsl.get(*name)?;
            if b.h.abs() > 0.1 || b.s.abs() > 0.1 || b.l.abs() > 0.1 {
                Some((*center, *width, b.h * 0.35, b.s / 100.0, b.l / 100.0 * 0.25))
            } else {
                None
            }
        })
        .collect();

    let mut active_masks: Vec<&SelectiveMask> = Vec::new();
    if p.mask.mask_type != "none" {
        active_masks.push(&p.mask);
    }
    for m in &p.masks {
        if m.mask_type != "none" {
            active_masks.push(m);
        }
    }

    let mut out_raw = vec![0u8; w * h * 3];
    let wf = (w.max(1) - 1).max(1) as f32;
    let hf = (h.max(1) - 1).max(1) as f32;

    out_raw
        .par_chunks_mut(w * 3)
        .enumerate()
        .for_each(|(y, row_out)| {
            let ny = y as f32 / hf;
            let vy = ny * 2.0 - 1.0;
            let row_src = &src[y * w * 3..(y + 1) * w * 3];
            for x in 0..w {
                let idx = x * 3;
                let mut r = row_src[idx] as f32 / 255.0;
                let mut g = row_src[idx + 1] as f32 / 255.0;
                let mut b = row_src[idx + 2] as f32 / 255.0;

                // Exposure, Auto-WB & White Balance
                r *= exp_gain * wb_r * (1.0 + temp * 0.22 + tint * 0.08);
                g *= exp_gain * wb_g * (1.0 - tint * 0.14);
                b *= exp_gain * wb_b * (1.0 - temp * 0.22 + tint * 0.08);

                // Linear-light Lowlight lift with black anchor & highlight roll-off (matches Python enhance.py)
                if lowlight > 0.001 {
                    let s2l = |v: f32| -> f32 {
                        let c = v.clamp(0.0, 1.0);
                        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
                    };
                    let l2s = |v: f32| -> f32 {
                        let c = v.clamp(0.0, 1.0);
                        if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
                    };
                    let (lr, lg, lb) = (s2l(r), s2l(g), s2l(b));
                    let y_lin = (0.2126 * lr + 0.7152 * lg + 0.0722 * lb).clamp(0.0, 1.0);
                    let black_anchor = (y_lin / 0.015).clamp(0.35, 1.0);
                    let raw_gain = 1.0 + lowlight * 1.9 * (1.0 - y_lin).powf(2.1);
                    let gain = 1.0 + (raw_gain - 1.0) * black_anchor;
                    let roll = 1.0 / (1.0 + 0.22 * lowlight * y_lin * gain);
                    r = l2s(lr * gain * roll);
                    g = l2s(lg * gain * roll);
                    b = l2s(lb * gain * roll);
                }

                // Highlights / Shadows / Whites / Blacks
                let lum = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
                let hi_w = (lum * lum).clamp(0.0, 1.0);
                let sh_w = ((1.0 - lum) * (1.0 - lum)).clamp(0.0, 1.0);
                let tone_delta = highlights * 0.38 * hi_w
                    + shadows * 0.42 * sh_w
                    + whites * 0.22 * (hi_w * lum)
                    + blacks * 0.22 * (sh_w * (1.0 - lum));
                r += tone_delta;
                g += tone_delta;
                b += tone_delta;

                // Dehaze
                if dehaze.abs() > 0.001 {
                    let d = dehaze * 0.28;
                    r = (r - d * 0.25) / (1.0 - d * 0.25).max(0.2);
                    g = (g - d * 0.25) / (1.0 - d * 0.25).max(0.2);
                    b = (b - d * 0.25) / (1.0 - d * 0.25).max(0.2);
                }

                // Contrast (pivot 0.5)
                if contrast.abs() > 0.001 {
                    let cf = 1.0 + contrast * 0.85;
                    r = (r - 0.5) * cf + 0.5;
                    g = (g - 0.5) * cf + 0.5;
                    b = (b - 0.5) * cf + 0.5;
                }

                r = r.clamp(0.0, 1.0);
                g = g.clamp(0.0, 1.0);
                b = b.clamp(0.0, 1.0);

                // Tone curves
                if let Some(ref l) = lut_rgb {
                    r = sample_lut(l, r);
                    g = sample_lut(l, g);
                    b = sample_lut(l, b);
                }
                if let Some(ref l) = lut_r { r = sample_lut(l, r); }
                if let Some(ref l) = lut_g { g = sample_lut(l, g); }
                if let Some(ref l) = lut_b { b = sample_lut(l, b); }

                // Vibrance & Saturation
                if vibrance.abs() > 0.001 || sat.abs() > 0.001 {
                    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    let max_c = r.max(g).max(b);
                    let min_c = r.min(g).min(b);
                    let cur_s = max_c - min_c;
                    let vib_boost = vibrance * (1.0 - cur_s) * 0.85;
                    let factor = (1.0 + sat + vib_boost).max(0.0);
                    r = (luma + (r - luma) * factor).clamp(0.0, 1.0);
                    g = (luma + (g - luma) * factor).clamp(0.0, 1.0);
                    b = (luma + (b - luma) * factor).clamp(0.0, 1.0);
                }

                // 8-band HSL
                if !active_hsl.is_empty() {
                    let (mut hh, mut ss, mut ll) = rgb_to_hsl(r, g, b);
                    if ss > 0.02 {
                        let mut dh = 0.0f32;
                        let mut ds = 0.0f32;
                        let mut dl = 0.0f32;
                        for &(center, width, h_shift, s_shift, l_shift) in &active_hsl {
                            let mut dist = (hh - center).abs();
                            if dist > 180.0 { dist = 360.0 - dist; }
                            if dist < width {
                                let wgt = 1.0 - (dist / width);
                                dh += h_shift * wgt;
                                ds += s_shift * wgt;
                                dl += l_shift * wgt;
                            }
                        }
                        hh = (hh + dh + 360.0) % 360.0;
                        ss = (ss * (1.0 + ds)).clamp(0.0, 1.0);
                        ll = (ll + dl).clamp(0.0, 1.0);
                        let (nr, ng, nb) = hsl_to_rgb(hh, ss, ll);
                        r = nr;
                        g = ng;
                        b = nb;
                    }
                }

                // Split toning
                if split_s_sat > 0.001 || split_h_sat > 0.001 {
                    let lum2 = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    if split_s_sat > 0.001 {
                        let sw = (1.0 - lum2).powi(2) * split_s_sat * 0.25;
                        r = (r * (1.0 - sw) + sr * sw).clamp(0.0, 1.0);
                        g = (g * (1.0 - sw) + sg * sw).clamp(0.0, 1.0);
                        b = (b * (1.0 - sw) + sb * sw).clamp(0.0, 1.0);
                    }
                    if split_h_sat > 0.001 {
                        let hw = lum2.powi(2) * split_h_sat * 0.25;
                        r = (r * (1.0 - hw) + hr * hw).clamp(0.0, 1.0);
                        g = (g * (1.0 - hw) + hg * hw).clamp(0.0, 1.0);
                        b = (b * (1.0 - hw) + hb * hw).clamp(0.0, 1.0);
                    }
                }

                // Selective masks
                if !active_masks.is_empty() {
                    let nx = x as f32 / wf;
                    for m in &active_masks {
                        let mw = eval_mask_weight(m, nx, ny);
                        if mw > 0.001 {
                            let m_exp = 2.0f32.powf((m.exposure * mw).clamp(-3.0, 3.0));
                            let m_warm = (m.warmth / 100.0) * mw * 0.22;
                            r = (r * m_exp * (1.0 + m_warm)).clamp(0.0, 1.0);
                            g = (g * m_exp).clamp(0.0, 1.0);
                            b = (b * m_exp * (1.0 - m_warm)).clamp(0.0, 1.0);
                            if m.saturation.abs() > 0.5 {
                                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                                let sf = (1.0 + (m.saturation / 100.0) * mw).max(0.0);
                                r = (luma + (r - luma) * sf).clamp(0.0, 1.0);
                                g = (luma + (g - luma) * sf).clamp(0.0, 1.0);
                                b = (luma + (b - luma) * sf).clamp(0.0, 1.0);
                            }
                        }
                    }
                }

                // Vignette
                if vignette.abs() > 0.001 {
                    let vx = (x as f32 / wf) * 2.0 - 1.0;
                    let dist2 = (vx * vx + vy * vy) * 0.5;
                    let falloff = (dist2 - 0.18).clamp(0.0, 1.5);
                    let gain = (1.0 + vignette * 0.65 * falloff * falloff.sqrt()).clamp(0.0, 2.0);
                    r = (r * gain).clamp(0.0, 1.0);
                    g = (g * gain).clamp(0.0, 1.0);
                    b = (b * gain).clamp(0.0, 1.0);
                }

                // Film grain (fast deterministic hash)
                if grain > 0.001 {
                    let mut hval = (x as u32).wrapping_mul(374761393).wrapping_add((y as u32).wrapping_mul(668265263));
                    hval = (hval ^ (hval >> 13)).wrapping_mul(1274126177);
                    let noise = ((hval ^ (hval >> 16)) & 0xFFFF) as f32 / 32768.0 - 1.0;
                    let g_delta = noise * grain * 0.09;
                    r = (r + g_delta).clamp(0.0, 1.0);
                    g = (g + g_delta).clamp(0.0, 1.0);
                    b = (b + g_delta).clamp(0.0, 1.0);
                }

                row_out[idx] = (r * 255.0) as u8;
                row_out[idx + 1] = (g * 255.0) as u8;
                row_out[idx + 2] = (b * 255.0) as u8;
            }
        });

    let mut result = DynamicImage::ImageRgb8(
        ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(w as u32, h as u32, out_raw).unwrap(),
    );

    // Two-scale Clarity + Fine Detail Sharpen with noise threshold + gentle S-curve (matches Python enhance.py)
    let clarity_s = (p.clarity / 100.0).clamp(-1.0, 1.0);
    let sharp_s = (p.sharpen / 100.0 + p.texture / 100.0 * 0.35).clamp(-0.6, 1.5);
    if clarity_s.abs() > 0.03 {
        let mid_r = (w.min(h) as f32 / 1000.0).max(1.0) * 6.5;
        let blurred_mid = result.blur(mid_r.clamp(3.0, 12.0));
        let a_raw = result.to_rgb8();
        let b_raw = blurred_mid.to_rgb8();
        let mut buf = vec![0u8; w * h * 3];
        let a_slice = a_raw.as_raw();
        let b_slice = b_raw.as_raw();
        let gain = 0.32 * clarity_s;
        let scurve = 0.18 * clarity_s;
        buf.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
            let base = y * w * 3;
            for i in 0..(w * 3) {
                let orig = a_slice[base + i] as f32 / 255.0;
                let blur = b_slice[base + i] as f32 / 255.0;
                let mut v = (orig + (orig - blur) * gain).clamp(0.0, 1.0);
                v = (v + scurve * v * (1.0 - v) * (2.0 * v - 1.0)).clamp(0.0, 1.0);
                row[i] = (v * 255.0) as u8;
            }
        });
        result = DynamicImage::ImageRgb8(
            ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(w as u32, h as u32, buf).unwrap(),
        );
    }

    if sharp_s.abs() > 0.03 {
        let blurred_fine = result.blur(p.sharpen_radius.clamp(0.7, 2.5));
        let a_raw = result.to_rgb8();
        let b_raw = blurred_fine.to_rgb8();
        let mut sharp_buf = vec![0u8; w * h * 3];
        let a_slice = a_raw.as_raw();
        let b_slice = b_raw.as_raw();
        let thresh = (p.sharpen_masking / 100.0 * 0.02 + 0.006).clamp(0.004, 0.03);
        let gain = 0.85 * sharp_s;
        sharp_buf.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
            let base = y * w * 3;
            for i in 0..(w * 3) {
                let orig = a_slice[base + i] as f32 / 255.0;
                let blur = b_slice[base + i] as f32 / 255.0;
                let diff = orig - blur;
                let clean_diff = diff.signum() * (diff.abs() - thresh).max(0.0);
                row[i] = ((orig + clean_diff * gain).clamp(0.0, 1.0) * 255.0) as u8;
            }
        });
        result = DynamicImage::ImageRgb8(
            ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(w as u32, h as u32, sharp_buf).unwrap(),
        );
    }

    // Luma denoise (gentle blend with small Gaussian)
    if p.denoise_luma > 4.0 {
        let amt = (p.denoise_luma / 100.0 * 0.45).clamp(0.0, 0.5);
        let smooth = result.blur(1.1);
        let a = result.to_rgb8();
        let b = smooth.to_rgb8();
        let mut buf = vec![0u8; w * h * 3];
        for i in 0..(w * h * 3) {
            buf[i] = (a.as_raw()[i] as f32 * (1.0 - amt) + b.as_raw()[i] as f32 * amt) as u8;
        }
        result = DynamicImage::ImageRgb8(
            ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(w as u32, h as u32, buf).unwrap(),
        );
    }

    result
}

pub fn build_rubylith_overlay(img: &DynamicImage, m: &SelectiveMask) -> DynamicImage {
    let (w, h) = (img.width(), img.height());
    let mut out = ImageBuffer::<Rgba<u8>, Vec<u8>>::new(w, h);
    let wf = (w.max(1) - 1).max(1) as f32;
    let hf = (h.max(1) - 1).max(1) as f32;
    for y in 0..h {
        let ny = y as f32 / hf;
        for x in 0..w {
            let nx = x as f32 / wf;
            let wgt = eval_mask_weight(m, nx, ny);
            out.put_pixel(x, y, Rgba([235, 58, 72, (wgt * 145.0) as u8]));
        }
    }
    DynamicImage::ImageRgba8(out)
}

pub fn compute_histogram(img: &DynamicImage) -> Value {
    let rgb = img.to_rgb8();
    let mut r = [0u32; 256];
    let mut g = [0u32; 256];
    let mut b = [0u32; 256];
    let mut l = [0u32; 256];
    let total = (rgb.width() as usize * rgb.height() as usize).max(1) as f64;
    let mut shadow_clip = 0u64;
    let mut highlight_clip = 0u64;
    for px in rgb.pixels() {
        r[px[0] as usize] += 1;
        g[px[1] as usize] += 1;
        b[px[2] as usize] += 1;
        let lum = (0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32) as usize;
        l[lum.min(255)] += 1;
        if px[0] <= 2 && px[1] <= 2 && px[2] <= 2 {
            shadow_clip += 1;
        }
        if px[0] >= 253 && px[1] >= 253 && px[2] >= 253 {
            highlight_clip += 1;
        }
    }
    let max_v = r.iter().chain(g.iter()).chain(b.iter()).chain(l.iter()).copied().max().unwrap_or(1).max(1) as f32;
    let norm = |arr: &[u32; 256]| -> Vec<f32> {
        arr.iter()
            .map(|&v| ((v as f32 / max_v) * 1000.0).round() / 10.0)
            .collect()
    };
    json!({
        "r": norm(&r),
        "g": norm(&g),
        "b": norm(&b),
        "l": norm(&l),
        "shadow_clip_pct": ((shadow_clip as f64 / total) * 1000.0).round() / 10.0,
        "highlight_clip_pct": ((highlight_clip as f64 / total) * 1000.0).round() / 10.0,
    })
}

pub fn compute_auto_develop(img: &DynamicImage, use_neural_restore: bool, has_faces: bool) -> EditParams {
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width(), rgb.height());
    let max_side = w.max(h);

    let mut lumas: Vec<f32> = Vec::with_capacity(((w * h) / 4 + 1) as usize);
    let mut sum_r = 0.0f64;
    let mut sum_g = 0.0f64;
    let mut sum_b = 0.0f64;
    let mut sum_sat = 0.0f64;
    for px in rgb.pixels().step_by(4) {
        let r = px[0] as f32 / 255.0;
        let g = px[1] as f32 / 255.0;
        let b = px[2] as f32 / 255.0;
        lumas.push(0.2126 * r + 0.7152 * g + 0.0722 * b);
        sum_r += r as f64;
        sum_g += g as f64;
        sum_b += b as f64;
        sum_sat += (r.max(g).max(b) - r.min(g).min(b)) as f64;
    }
    let n = lumas.len().max(1) as f64;
    lumas.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pct = |q: f32| -> f32 {
        let idx = ((lumas.len().saturating_sub(1)) as f32 * q).round() as usize;
        lumas.get(idx).copied().unwrap_or(0.5)
    };
    let p5 = pct(0.05);
    let p50 = pct(0.50);
    let p95 = pct(0.95);
    let mean_l = (lumas.iter().map(|&v| v as f64).sum::<f64>() / n) as f32;

    // Fast Laplacian variance estimate for blur detection
    let mut lap_sum = 0.0f64;
    let mut lap_sq = 0.0f64;
    let mut lap_n = 0u64;
    let step = (w.min(h) / 160).max(1);
    for y in (step..(h.saturating_sub(step))).step_by(step as usize) {
        for x in (step..(w.saturating_sub(step))).step_by(step as usize) {
            let l_at = |xx: u32, yy: u32| -> f64 {
                let p = rgb.get_pixel(xx, yy);
                0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64
            };
            let v = -4.0 * l_at(x, y)
                + l_at(x - 1, y)
                + l_at(x + 1, y)
                + l_at(x, y - 1)
                + l_at(x, y + 1);
            lap_sum += v;
            lap_sq += v * v;
            lap_n += 1;
        }
    }
    let lap_mean = lap_sum / lap_n.max(1) as f64;
    let sharpness = (lap_sq / lap_n.max(1) as f64 - lap_mean * lap_mean).max(0.0);
    let is_blurry = sharpness < 140.0 || max_side < 700;

    let target_mid = if p50 < 0.28 { 0.44 } else { 0.48 };
    let ev = ((target_mid - p50) * 0.80).clamp(-0.35, 0.45);
    let is_lowlight = p50 < 0.24 || mean_l < 0.26;

    let shadows = if p5 < 0.22 { ((0.30 - p5) * 90.0).clamp(6.0, 28.0) } else { 8.0 };
    let highlights = if p95 > 0.80 { (-(p95 - 0.78) * 75.0).clamp(-24.0, -4.0) } else { -6.0 };
    let lowlight_lift = if is_lowlight { ((0.26 - p50) * 140.0).clamp(0.0, 35.0) } else { 0.0 };

    let (rm, gm, bm) = (sum_r / n, sum_g / n, sum_b / n);
    let color_spread = rm.max(gm).max(bm) - rm.min(gm).min(bm);
    let auto_wb = if color_spread > 0.12 { 0.0 } else { 16.0 };

    let dyn_range = p95 - p5;
    let contrast: f32 = if has_faces {
        if dyn_range > 0.65 { 6.0 } else { 14.0 }
    } else if dyn_range > 0.65 {
        10.0
    } else {
        18.0
    };
    let dehaze = ((p5 - 0.06) * 120.0).clamp(0.0, if has_faces { 12.0 } else { 20.0 });
    let sat_est = (sum_sat / n) as f32;
    let vibrance = ((0.36 - sat_est) * 60.0).clamp(6.0, if has_faces { 16.0 } else { 24.0 });

    let mut p = EditParams::default();
    p.exposure = (ev * 100.0).round() / 100.0;
    p.contrast = contrast.round();
    p.highlights = highlights.round();
    p.shadows = shadows.round();
    p.whites = if p95 < 0.86 { 4.0 } else { 0.0 };
    p.blacks = if p5 > 0.06 { -3.0 } else { 0.0 };
    p.dehaze = dehaze.round();
    p.lowlight_lift = lowlight_lift.round();
    p.auto_wb = auto_wb;
    p.vibrance = vibrance.round();
    p.texture = if use_neural_restore {
        if has_faces { 6.0 } else { 14.0 }
    } else if has_faces {
        18.0
    } else {
        28.0
    };
    p.clarity = if use_neural_restore {
        if has_faces { 6.0 } else { 14.0 }
    } else if has_faces {
        16.0
    } else {
        28.0
    };
    p.sharpen = if use_neural_restore {
        if has_faces { 14.0 } else { 24.0 }
    } else {
        38.0
    };
    p.sharpen_radius = 1.0;
    p.sharpen_masking = if has_faces { 48.0 } else { 22.0 };
    p.upscale = if use_neural_restore { "restore".into() } else { "off".into() };
    p.ai_denoise = if is_lowlight || is_blurry { 42.0 } else { 25.0 };
    p.face_restore = has_faces;
    p.face_fidelity = if is_blurry { 0.58 } else { 0.78 };
    p
}

pub fn compute_wb_from_point(img: &DynamicImage, nx: f32, ny: f32) -> (f32, f32) {
    let rgb = img.to_rgb8();
    let x = ((nx.clamp(0.0, 1.0) * (rgb.width().saturating_sub(1)) as f32).round() as u32).min(rgb.width().saturating_sub(1));
    let y = ((ny.clamp(0.0, 1.0) * (rgb.height().saturating_sub(1)) as f32).round() as u32).min(rgb.height().saturating_sub(1));
    let px = rgb.get_pixel(x, y);
    let r = px[0] as f32 / 255.0;
    let g = px[1] as f32 / 255.0;
    let b = px[2] as f32 / 255.0;
    let temp = ((b - r) * 110.0).clamp(-100.0, 100.0);
    let tint = ((g - 0.5 * (r + b)) * 90.0).clamp(-100.0, 100.0);
    (temp, tint)
}

pub fn apply_export_resize(img: &DynamicImage, preset: &str) -> DynamicImage {
    let max_dim = match preset {
        "web_1080" | "1080p" => Some(1920),
        "instagram" | "social_2048" => Some(2048),
        "4k" | "uhd" => Some(3840),
        "thumb" => Some(800),
        _ => None,
    };
    if let Some(m) = max_dim {
        if img.width() > m || img.height() > m {
            return img.resize(m, m, FilterType::Lanczos3);
        }
    }
    img.clone()
}
