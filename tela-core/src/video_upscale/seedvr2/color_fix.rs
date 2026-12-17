//! Host numerical reference for SeedVR2 per-frame color fix (Lab / wavelet / AdaIN / off).
//!
//! Computes in f64 internally (matching the reference CPU oracle in
//! `tests/l0/seedvr2_color_fix.cpp`) and exposes f32 HWC buffers. Formulas and
//! constants mirror `reference/tela/native/src/models/seedvr2/kernels/color_fix.cu`.

use super::config::ColorFixKind;

const WAVELET_LEVELS: i32 = 5;
const LAB_DELTA: f64 = 6.0 / 29.0;
const LAB_D65_X: f64 = 0.95047;
const LAB_D65_Z: f64 = 1.08883;
const LAB_LUM_WEIGHT: f64 = 0.8;

#[inline]
fn lab_delta3() -> f64 {
    LAB_DELTA * LAB_DELTA * LAB_DELTA
}

#[inline]
fn lab_kappa() -> f64 {
    let k = 29.0f64 / 3.0;
    k * k * k
}

fn blur_h64(src: &[f64], dst: &mut [f64], h: i32, w: i32, radius: i32) {
    let h = h as usize;
    let w = w as usize;
    for y in 0..h {
        for x in 0..w {
            let xl = x.saturating_sub(radius as usize);
            let xr = (x + radius as usize).min(w - 1);
            let row = y * w * 3;
            for c in 0..3 {
                dst[(y * w + x) * 3 + c] = 0.25 * src[row + xl * 3 + c]
                    + 0.5 * src[row + x * 3 + c]
                    + 0.25 * src[row + xr * 3 + c];
            }
        }
    }
}

fn blur_v64(src: &[f64], dst: &mut [f64], h: i32, w: i32, radius: i32) {
    let h = h as usize;
    let w = w as usize;
    for y in 0..h {
        let yt = y.saturating_sub(radius as usize);
        let yb = (y + radius as usize).min(h - 1);
        for x in 0..w {
            for c in 0..3 {
                dst[(y * w + x) * 3 + c] = 0.25 * src[(yt * w + x) * 3 + c]
                    + 0.5 * src[(y * w + x) * 3 + c]
                    + 0.25 * src[(yb * w + x) * 3 + c];
            }
        }
    }
}

fn lowpass_5_f64(src: &[f64], h: i32, w: i32) -> Vec<f64> {
    let max_safe = ((h.min(w)) / 8).max(1);
    let mut cur = src.to_vec();
    let mut tmp = vec![0.0f64; src.len()];
    let mut next = vec![0.0f64; src.len()];
    for i in 0..WAVELET_LEVELS {
        let radius = (1 << i).min(max_safe);
        blur_h64(&cur, &mut tmp, h, w, radius);
        blur_v64(&tmp, &mut next, h, w, radius);
        std::mem::swap(&mut cur, &mut next);
    }
    cur
}

fn wavelet_reconstruct_f64(content: &[f32], style: &[f32], h: i32, w: i32) -> Vec<f64> {
    let c: Vec<f64> = content.iter().map(|&v| v as f64).collect();
    let s: Vec<f64> = style.iter().map(|&v| v as f64).collect();
    let mut c_low = lowpass_5_f64(&c, h, w);
    let mut s_low = lowpass_5_f64(&s, h, w);
    let mut out = vec![0.0f64; c.len()];
    for j in 0..c.len() {
        out[j] = ((c[j] - c_low[j]) + s_low[j]).clamp(-1.0, 1.0);
    }
    let _ = (&mut c_low, &mut s_low);
    out
}

pub fn wavelet_reconstruct(content: &[f32], style: &[f32], h: i32, w: i32) -> Vec<f32> {
    wavelet_reconstruct_f64(content, style, h, w)
        .into_iter()
        .map(|v| v as f32)
        .collect()
}

pub fn lowpass_5(src: &[f32], h: i32, w: i32, out: &mut [f32]) {
    let c: Vec<f64> = src.iter().map(|&v| v as f64).collect();
    let low = lowpass_5_f64(&c, h, w);
    for i in 0..out.len() {
        out[i] = low[i] as f32;
    }
}

pub fn adain_apply(content: &[f32], style: &[f32], n_px: usize) -> Vec<f32> {
    if n_px == 0 {
        return Vec::new();
    }
    let mut params = [(0.0f64, 0.0f64, 0.0f64, 0.0f64); 3];
    for c in 0..3 {
        let mut mc = 0.0f64;
        let mut ms = 0.0f64;
        for i in 0..n_px {
            mc += content[i * 3 + c] as f64;
            ms += style[i * 3 + c] as f64;
        }
        mc /= n_px as f64;
        ms /= n_px as f64;
        let mut vc = 0.0f64;
        let mut vs = 0.0f64;
        for i in 0..n_px {
            let dc = content[i * 3 + c] as f64 - mc;
            let ds = style[i * 3 + c] as f64 - ms;
            vc += dc * dc;
            vs += ds * ds;
        }
        let sc = (vc / n_px as f64 + 1e-5).sqrt();
        let ss = (vs / n_px as f64 + 1e-5).sqrt();
        params[c] = (mc, sc, ms, ss);
    }
    let mut out = vec![0.0f32; content.len()];
    for i in 0..content.len() {
        let p = params[i % 3];
        let v = (content[i] as f64 - p.0) / p.1 * p.3 + p.2;
        out[i] = v.clamp(-1.0, 1.0) as f32;
    }
    out
}

#[inline]
pub fn srgb_to_lin(v: f32) -> f32 {
    srgb_to_lin64(v as f64) as f32
}

#[inline]
pub fn lin_to_srgb(v: f32) -> f32 {
    lin_to_srgb64(v as f64) as f32
}

#[inline]
fn srgb_to_lin64(v: f64) -> f64 {
    if v > 0.04045 {
        ((v + 0.055) / 1.055).powf(2.4)
    } else {
        v / 12.92
    }
}

#[inline]
fn lin_to_srgb64(v: f64) -> f64 {
    if v > 0.0031308 {
        v.max(0.0).powf(1.0 / 2.4) * 1.055 - 0.055
    } else {
        v * 12.92
    }
}

#[inline]
fn xyz_to_f64(v: f64) -> f64 {
    if v > lab_delta3() {
        v.cbrt()
    } else {
        (v * lab_kappa() + 16.0) / 116.0
    }
}

#[inline]
fn f64_to_xyz(f: f64) -> f64 {
    if f > LAB_DELTA {
        f * f * f
    } else {
        (f * 116.0 - 16.0) / lab_kappa()
    }
}

fn rgb_to_lab64(rgb: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = rgb.len() / 3;
    let mut l = vec![0.0f64; n];
    let mut a = vec![0.0f64; n];
    let mut b = vec![0.0f64; n];
    for i in 0..n {
        let r = srgb_to_lin64(((rgb[i * 3] + 1.0) * 0.5).clamp(0.0, 1.0));
        let g = srgb_to_lin64(((rgb[i * 3 + 1] + 1.0) * 0.5).clamp(0.0, 1.0));
        let bl = srgb_to_lin64(((rgb[i * 3 + 2] + 1.0) * 0.5).clamp(0.0, 1.0));
        let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * bl) / LAB_D65_X;
        let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * bl;
        let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * bl) / LAB_D65_Z;
        let fx = xyz_to_f64(x);
        let fy = xyz_to_f64(y);
        let fz = xyz_to_f64(z);
        l[i] = fy * 116.0 - 16.0;
        a[i] = (fx - fy) * 500.0;
        b[i] = (fy - fz) * 200.0;
    }
    (l, a, b)
}

pub fn rgb_to_lab(rgb: &[f32], l: &mut [f32], a: &mut [f32], b: &mut [f32]) {
    let rgb64: Vec<f64> = rgb.iter().map(|&v| v as f64).collect();
    let (l64, a64, b64) = rgb_to_lab64(&rgb64);
    for i in 0..l.len() {
        l[i] = l64[i] as f32;
        a[i] = a64[i] as f32;
        b[i] = b64[i] as f32;
    }
}

fn lab_to_rgb64(l: &[f64], a: &[f64], b: &[f64], rgb: &mut [f64]) {
    let n = l.len();
    for i in 0..n {
        let fy = (l[i] + 16.0) / 116.0;
        let fx = a[i] / 500.0 + fy;
        let fz = fy - b[i] / 200.0;
        let x = f64_to_xyz(fx) * LAB_D65_X;
        let y = f64_to_xyz(fy);
        let z = f64_to_xyz(fz) * LAB_D65_Z;
        let rl = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
        let gl = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
        let bl = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;
        let r = lin_to_srgb64(rl).clamp(0.0, 1.0);
        let g = lin_to_srgb64(gl).clamp(0.0, 1.0);
        let bv = lin_to_srgb64(bl).clamp(0.0, 1.0);
        rgb[i * 3] = r * 2.0 - 1.0;
        rgb[i * 3 + 1] = g * 2.0 - 1.0;
        rgb[i * 3 + 2] = bv * 2.0 - 1.0;
    }
}

pub fn lab_to_rgb(l: &[f32], a: &[f32], b: &[f32], rgb: &mut [f32]) {
    let l64: Vec<f64> = l.iter().map(|&v| v as f64).collect();
    let a64: Vec<f64> = a.iter().map(|&v| v as f64).collect();
    let b64: Vec<f64> = b.iter().map(|&v| v as f64).collect();
    let mut out = vec![0.0f64; l.len() * 3];
    lab_to_rgb64(&l64, &a64, &b64, &mut out);
    for i in 0..out.len() {
        rgb[i] = out[i] as f32;
    }
}

fn rank_match64(src: &[f64], reference: &[f64], blend_orig: f64) -> Vec<f64> {
    let n = src.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        src[a]
            .partial_cmp(&src[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut ref_sorted = reference.to_vec();
    ref_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = src.to_vec();
    for (r, &idx) in order.iter().enumerate() {
        if blend_orig > 0.0 {
            out[idx] = out[idx] * blend_orig + ref_sorted[r] * (1.0 - blend_orig);
        } else {
            out[idx] = ref_sorted[r];
        }
    }
    out
}

pub fn rank_match(src: &[f32], reference: &[f32], blend_orig: f32) -> Vec<f32> {
    let s: Vec<f64> = src.iter().map(|&v| v as f64).collect();
    let r: Vec<f64> = reference.iter().map(|&v| v as f64).collect();
    rank_match64(&s, &r, blend_orig as f64)
        .into_iter()
        .map(|v| v as f32)
        .collect()
}

pub fn lab_apply(content: &[f32], style: &[f32], h: i32, w: i32) -> Vec<f32> {
    let wav = wavelet_reconstruct_f64(content, style, h, w);
    let style64: Vec<f64> = style.iter().map(|&v| v as f64).collect();
    let (cl, ca, cb) = rgb_to_lab64(&wav);
    let (sl, sa, sb) = rgb_to_lab64(&style64);
    let ma = rank_match64(&ca, &sa, 0.0);
    let mb = rank_match64(&cb, &sb, 0.0);
    let ml = rank_match64(&cl, &sl, LAB_LUM_WEIGHT);
    let mut out64 = vec![0.0f64; wav.len()];
    lab_to_rgb64(&ml, &ma, &mb, &mut out64);
    out64.into_iter().map(|v| v as f32).collect()
}

pub fn apply_color_fix(
    content: &[f32],
    style: &[f32],
    h: i32,
    w: i32,
    kind: ColorFixKind,
) -> Vec<f32> {
    match kind {
        ColorFixKind::Off => content.to_vec(),
        ColorFixKind::Wavelet => wavelet_reconstruct(content, style, h, w),
        ColorFixKind::Adain => adain_apply(content, style, (h.max(0) as usize) * w.max(0) as usize),
        ColorFixKind::Lab => lab_apply(content, style, h, w),
    }
}
