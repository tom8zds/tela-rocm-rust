//! H3 video region inpainting math shared by the native CLI and host tests.
//!
//! This module is deliberately independent of the image canvas path in
//! `inpaint.rs`. It mirrors the reference video mask reduction, denoise
//! schedule, sampling protection equations and final pixel composite.

use crate::video::{audio_sigma, Geometry, VideoStep};
use std::collections::VecDeque;

pub const H3_LATENT_CHANNELS: usize = 24;
pub const H3_SPATIAL_STRIDE: usize = 16;
pub const H3_SPATIAL_MULTIPLE: usize = 32;
pub const VISUAL_AUG: f32 = 0.999;
pub const MAX_MASK_RADIUS: u32 = 512;
pub const MAX_AUDIO_ENCODER_STEPS: usize = 65536 / 4 - 2 * 256;
pub const FACEFIX_MIN_MP: f64 = 0.26;
pub const FACEFIX_SPATIAL_MULTIPLE: usize = 32;
pub const FACEFIX_BBOX_THRESH: f32 = 0.02;
const INWARD_FEATHER_PX: u32 = 4;
const FACEFIX_BORDER_RAMP_PX: usize = 8;
const FIT_RGB_CHANNELS: usize = 3;
const FIT_PRECISION_BITS: u32 = 32 - 8 - 2;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MaskSpec {
    pub path: String,
    pub invert: bool,
    pub grow_px: u32,
    pub feather_px: u32,
}

impl MaskSpec {
    pub fn validate(&self) -> Result<(), String> {
        if self.path.is_empty() {
            return Err("empty mask path".into());
        }
        if self.grow_px > MAX_MASK_RADIUS || self.feather_px > MAX_MASK_RADIUS {
            return Err(format!("mask radius must be 0..{MAX_MASK_RADIUS} pixels"));
        }
        Ok(())
    }
}

fn radius(text: &str) -> Result<u32, String> {
    text.parse::<u32>()
        .ok()
        .filter(|v| *v <= MAX_MASK_RADIUS)
        .ok_or_else(|| format!("mask radius must be 0..{MAX_MASK_RADIUS} pixels"))
}

/// Parse `path[:invert|:inv][:grow=N][:feather=N]`. Empty, `off`, `none`
/// and `auto` with no path mean no mask, matching the reference key parser.
pub fn parse_mask_spec(value: &str) -> Result<Option<MaskSpec>, String> {
    let low = value.to_ascii_lowercase();
    if low.is_empty() || matches!(low.as_str(), "off" | "none") {
        return Ok(None);
    }
    let sep = value.rfind(['/', '\\']);
    let base_start = sep.map_or(0, |i| i + 1);
    let tail = &value[base_start..];
    let mut parts = tail.split(':');
    let name = parts.next().unwrap_or("");
    if name.is_empty() {
        return Err("wanted path[:invert|:grow=<px>|:feather=<px>]".into());
    }
    let mut spec = MaskSpec {
        path: value[..base_start + name.len()].to_owned(),
        ..MaskSpec::default()
    };
    for raw in parts {
        if raw.is_empty() {
            continue;
        }
        let mod_low = raw.to_ascii_lowercase();
        if matches!(mod_low.as_str(), "invert" | "inv") {
            spec.invert = true;
        } else if let Some(v) = raw.get(5..).filter(|_| mod_low.starts_with("grow=")) {
            spec.grow_px = radius(v)?;
        } else if let Some(v) = raw.get(8..).filter(|_| mod_low.starts_with("feather=")) {
            spec.feather_px = radius(v)?;
        } else {
            return Err(format!(
                "unknown mask modifier '{raw}' (wanted invert, grow=<px>, feather=<px>)"
            ));
        }
    }
    spec.validate()?;
    Ok(Some(spec))
}

pub fn is_image_path(path: &str) -> bool {
    std::path::Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "bmp" | "webp"
            )
        })
}

/// H3 output frame grid: ceil to `5 + 17*k` with the reference remainder.
pub fn round_up_frames(frames: usize) -> Result<usize, String> {
    let rem = (5 + 17 - (frames % 17)) % 17;
    frames
        .checked_add(rem)
        .ok_or_else(|| "inputs: frames exceeds maximum supported value".into())
}

/// Upward-align a selected video-canvas delivery count `N` to the internal
/// H3 sampling grid `G = 5 + 17k`. Every selected frame stays in the delivered
/// canvas; only the internal grid is padded up to `G`. Automatic canvases
/// shorter than five frames are rejected.
pub fn aligned_canvas_frames(count: usize) -> Result<usize, String> {
    if count < 5 {
        return Err("video inpaint canvas needs at least 5 frames at 24 fps".into());
    }
    round_up_frames(count)
}

/// Repeat the last valid RGB24 frame until `aligned_frames` are present for
/// the internal sampling grid. Delivery remains the first `valid_frames`.
pub fn pad_last_rgb_frame(
    rgb: &mut Vec<u8>,
    valid_frames: usize,
    aligned_frames: usize,
    frame_bytes: usize,
) -> Result<(), String> {
    let expected = valid_frames
        .checked_mul(frame_bytes)
        .ok_or("inpaint: canvas frame size overflow")?;
    let padded = aligned_frames
        .checked_mul(frame_bytes)
        .ok_or("inpaint: canvas frame size overflow")?;
    if valid_frames == 0
        || frame_bytes == 0
        || aligned_frames < valid_frames
        || rgb.len() != expected
    {
        return Err("inpaint: invalid canvas frame padding".into());
    }
    let last = (valid_frames - 1) * frame_bytes..expected;
    rgb.try_reserve(padded - expected)
        .map_err(|e| format!("inpaint: canvas padding allocation: {e}"))?;
    for _ in valid_frames..aligned_frames {
        rgb.extend_from_within(last.clone());
    }
    Ok(())
}

/// Largest complete H3 frame grid that fits the joint sequence limit and the
/// gfx1100 audio encoder step limit.
pub fn max_video_frames(width: usize, height: usize) -> Result<usize, String> {
    if width == 0 || height == 0 || !width.is_multiple_of(32) || !height.is_multiple_of(32) {
        return Err("video dimensions must be positive multiples of 32".into());
    }
    let mut best = 0;
    let mut frames = 5;
    while frames <= 65535 {
        let g = Geometry::new(width, height, frames)?;
        if g.target_rows() > 65023 || g.audio_ticks > MAX_AUDIO_ENCODER_STEPS {
            break;
        }
        best = frames;
        frames += 17;
    }
    if best < 5 {
        return Err("video resolution leaves no room for a five-frame canvas".into());
    }
    Ok(best)
}

/// Causal video latent frame grouping used for spatial/temporal mask reduction.
pub fn frame_groups(frames: usize) -> Result<Vec<usize>, String> {
    if frames == 0 {
        return Err("inpaint: frame count must be positive".into());
    }
    let starts = if frames == 1 {
        vec![0]
    } else {
        let mut starts = Vec::new();
        let mut s = 0;
        while s < frames {
            starts.push(s);
            let lim = (s + 17).min(frames);
            let mut f = s + 1;
            while f < lim {
                starts.push(f);
                f += 4;
            }
            s += 17;
        }
        starts
    };
    Ok(starts)
}

fn resize_plane_bilinear(src: &[f32], sh: usize, sw: usize, dst: &mut [f32], dh: usize, dw: usize) {
    if sh == dh && sw == dw {
        dst.copy_from_slice(src);
        return;
    }
    let sy = sh as f32 / dh as f32;
    let sx = sw as f32 / dw as f32;
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0., (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        for x in 0..dw {
            let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0., (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;
            let v00 = src[y0 * sw + x0];
            let v01 = src[y0 * sw + x1];
            let v10 = src[y1 * sw + x0];
            let v11 = src[y1 * sw + x1];
            let top = v00 + wx * (v01 - v00);
            let bot = v10 + wx * (v11 - v10);
            dst[y * dw + x] = top + wy * (bot - top);
        }
    }
}

fn dilate_1d(input: &[f32], radius: usize, output: &mut [f32]) {
    let n = input.len();
    let mut deque: VecDeque<usize> = VecDeque::new();
    let mut right = 0;
    for i in 0..n {
        let hi = (i + radius).min(n - 1);
        while right <= hi {
            while deque
                .back()
                .is_some_and(|&back| input[back] <= input[right])
            {
                deque.pop_back();
            }
            deque.push_back(right);
            right += 1;
        }
        let lo = i.saturating_sub(radius);
        while deque.front().is_some_and(|&front| front < lo) {
            deque.pop_front();
        }
        output[i] = deque.front().map_or(input[i], |&front| input[front]);
    }
}

fn dilate_plane(plane: &mut [f32], h: usize, w: usize, radius: usize) {
    if radius == 0 {
        return;
    }
    let mut tmp = vec![0f32; h * w];
    for y in 0..h {
        dilate_1d(
            &plane[y * w..(y + 1) * w],
            radius,
            &mut tmp[y * w..(y + 1) * w],
        );
    }
    let mut col_in = vec![0f32; h];
    let mut col_out = vec![0f32; h];
    for x in 0..w {
        for y in 0..h {
            col_in[y] = tmp[y * w + x];
        }
        dilate_1d(&col_in, radius, &mut col_out);
        for y in 0..h {
            plane[y * w + x] = col_out[y];
        }
    }
}

fn gaussian_kernel(radius: usize) -> Vec<f32> {
    let sigma = (0.5 * radius as f64).max(0.5);
    let mut kernel = vec![0f32; 2 * radius + 1];
    let mut sum = 0f64;
    for i in -(radius as i64)..=radius as i64 {
        let w = (-0.5 * (i * i) as f64 / (sigma * sigma)).exp();
        kernel[(i + radius as i64) as usize] = w as f32;
        sum += w;
    }
    for v in &mut kernel {
        *v = (*v as f64 / sum) as f32;
    }
    kernel
}

fn blur_plane(plane: &mut [f32], h: usize, w: usize, radius: usize) {
    if radius == 0 {
        return;
    }
    let kernel = gaussian_kernel(radius);
    let mut tmp = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0f32;
            for (k, &weight) in kernel.iter().enumerate() {
                let sx =
                    (x as isize + k as isize - radius as isize).clamp(0, w as isize - 1) as usize;
                acc += weight * plane[y * w + sx];
            }
            tmp[y * w + x] = acc;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0f32;
            for (k, &weight) in kernel.iter().enumerate() {
                let sy =
                    (y as isize + k as isize - radius as isize).clamp(0, h as isize - 1) as usize;
                acc += weight * tmp[sy * w + x];
            }
            plane[y * w + x] = if acc < 1e-4 {
                0.
            } else if acc > 1. - 1e-4 {
                1.
            } else {
                acc
            };
        }
    }
}

/// Decode mask pixels to float masks for every destination frame. Static
/// masks (one source frame) repeat; short video masks hold their last frame;
/// extra source frames are ignored; rgb length mismatches are rejected.
pub fn mask_from_rgb(
    rgb: &[u8],
    src_frames: usize,
    src_h: usize,
    src_w: usize,
    dst_frames: usize,
    dst_h: usize,
    dst_w: usize,
    spec: &MaskSpec,
) -> Result<Vec<f32>, String> {
    spec.validate()?;
    if src_frames == 0 || src_h == 0 || src_w == 0 || dst_frames == 0 || dst_h == 0 || dst_w == 0 {
        return Err("inpaint: invalid mask dimensions".into());
    }
    let src_plane = src_h
        .checked_mul(src_w)
        .ok_or("inpaint: mask dimensions overflow")?;
    let dst_plane = dst_h
        .checked_mul(dst_w)
        .ok_or("inpaint: mask dimensions overflow")?;
    if rgb.len() != src_frames * src_plane * 3 {
        return Err(format!(
            "inpaint: mask rgb has {} bytes, expected {} for {} frames of {}x{}",
            rgb.len(),
            src_frames * src_plane * 3,
            src_frames,
            src_w,
            src_h
        ));
    }
    let mut gray = vec![0f32; src_plane];
    let mut out = vec![0f32; dst_frames * dst_plane];
    for f in 0..dst_frames {
        let sf = if src_frames == 1 {
            0
        } else {
            f.min(src_frames - 1)
        };
        let src = &rgb[sf * src_plane * 3..(sf + 1) * src_plane * 3];
        for (i, px) in src.as_chunks::<3>().0.iter().enumerate() {
            let luma = (0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32) / 255.;
            gray[i] = luma.clamp(0., 1.);
        }
        let dst = &mut out[f * dst_plane..(f + 1) * dst_plane];
        resize_plane_bilinear(&gray, src_h, src_w, dst, dst_h, dst_w);
        if spec.invert {
            for v in dst.iter_mut() {
                *v = 1. - *v;
            }
        }
        if spec.grow_px > 0 {
            dilate_plane(dst, dst_h, dst_w, spec.grow_px as usize);
        }
        if spec.feather_px > 0 {
            blur_plane(dst, dst_h, dst_w, spec.feather_px as usize);
        }
    }
    Ok(out)
}

pub fn has_soft_mask(mask: &[f32]) -> bool {
    mask.iter().any(|&m| m > 1e-3 && m < 1. - 1e-3)
}

/// Reduce a pixel mask `[frames, h, w]` to the H3 latent grid
/// `[24, latent_frames, h/16, w/16]` by peak pooling over each causal frame
/// group and 16x16 spatial cell, replicated across the 24 channels.
pub fn reduce_mask_to_latent(
    pixel_mask: &[f32],
    frames: usize,
    h: usize,
    w: usize,
) -> Result<Vec<f32>, String> {
    if frames == 0
        || h == 0
        || w == 0
        || !h.is_multiple_of(H3_SPATIAL_MULTIPLE)
        || !w.is_multiple_of(H3_SPATIAL_MULTIPLE)
    {
        return Err("inpaint: mask pixel dimensions must be positive multiples of 32".into());
    }
    let expected = frames
        .checked_mul(h)
        .and_then(|n| n.checked_mul(w))
        .ok_or("inpaint: mask size overflow")?;
    if pixel_mask.len() != expected {
        return Err(format!(
            "inpaint: pixel mask size mismatch ({} != {expected})",
            pixel_mask.len()
        ));
    }
    if pixel_mask.iter().any(|v| !v.is_finite()) {
        return Err("inpaint: non-finite mask value".into());
    }
    let starts = frame_groups(frames)?;
    let t_lat = starts.len();
    let h_lat = h / H3_SPATIAL_STRIDE;
    let w_lat = w / H3_SPATIAL_STRIDE;
    let plane_lat = t_lat
        .checked_mul(h_lat)
        .and_then(|n| n.checked_mul(w_lat))
        .ok_or("inpaint: latent mask size overflow")?;
    let mut reduced = vec![0f32; plane_lat];
    for (tau, &f0) in starts.iter().enumerate() {
        let f1 = starts.get(tau + 1).copied().unwrap_or(frames);
        for ly in 0..h_lat {
            for lx in 0..w_lat {
                let mut peak = 0f32;
                for f in f0..f1 {
                    let frame = &pixel_mask[f * h * w..(f + 1) * h * w];
                    for dy in 0..H3_SPATIAL_STRIDE {
                        let row =
                            &frame[(ly * H3_SPATIAL_STRIDE + dy) * w + lx * H3_SPATIAL_STRIDE..];
                        for &v in &row[..H3_SPATIAL_STRIDE] {
                            peak = peak.max(v);
                        }
                    }
                }
                reduced[(tau * h_lat + ly) * w_lat + lx] = peak.clamp(0., 1.);
            }
        }
    }
    let out_len = H3_LATENT_CHANNELS
        .checked_mul(plane_lat)
        .ok_or("inpaint: latent mask size overflow")?;
    let mut out = Vec::with_capacity(out_len);
    for _ in 0..H3_LATENT_CHANNELS {
        out.extend_from_slice(&reduced);
    }
    Ok(out)
}

/// Tela shift_sigma: map a sigma from shift `from` to shift `to`.
pub fn shift_sigma(sigma: f32, from: f32, to: f32) -> f32 {
    let base = sigma / (from + sigma * (1. - from));
    to * base / (1. + (to - 1.) * base)
}

/// Build the inpaint video sigma ladder from full-denoise base knots.
/// `denoise` must be finite and in `(0, 1]`.
pub fn denoise_sigmas(
    base_knots: &[f32],
    denoise: f32,
    shift_video: f32,
) -> Result<Vec<f32>, String> {
    if base_knots.len() < 2 {
        return Err("inpaint: base knots need at least 2 sigmas".into());
    }
    if !denoise.is_finite() || !(denoise > 0. && denoise <= 1.) {
        return Err("inpaint: denoise must be in (0, 1]".into());
    }
    let shift = if shift_video.is_finite() && shift_video > 0. {
        shift_video
    } else {
        1.
    };
    if denoise >= 1. - 1e-6 {
        return Ok(base_knots.to_vec());
    }
    let base_steps = base_knots.len() - 1;
    let wanted = (base_steps as f64 * denoise as f64 - 1e-6).ceil() as usize;
    let steps = base_steps.min(4).max(wanted);
    let t_start = shift_sigma(denoise, shift, 1.);
    let mut out = vec![0f32; steps + 1];
    out[0] = denoise;
    for (i, slot) in out.iter_mut().enumerate().take(steps).skip(1) {
        let t = t_start * (steps - i) as f32 / steps as f32;
        *slot = shift_sigma(t, 1., shift);
    }
    out[steps] = 0.;
    Ok(out)
}

/// Full video schedule for an inpaint request. The audio stream keeps the
/// requested video/audio shifts while the video ladder is shortened by
/// `denoise`.
pub fn inpaint_grid(
    base_knots: &[f32],
    denoise: f32,
    shift: [f32; 2],
) -> Result<Vec<VideoStep>, String> {
    let [sv, sa] = shift;
    if !(sv.is_finite() && sa.is_finite() && sv > 0. && sa > 0.) || !(sv / sa).is_finite() {
        return Err("inpaint: shift must be positive finite".into());
    }
    let sigmas = denoise_sigmas(base_knots, denoise, sv)?;
    let audio_scale = sv / sa;
    sigmas
        .windows(2)
        .map(|pair| {
            let (video, next) = (pair[0], pair[1]);
            let audio = audio_sigma(video, sv, sa);
            if !(video > next && next >= 0. && video <= 1. && audio > 0. && audio <= 1.) {
                return Err("inpaint: invalid sigma schedule".into());
            }
            Ok(VideoStep {
                video,
                audio,
                next,
                audio_scale,
            })
        })
        .collect()
}

pub fn noise_scaling(sigma: f32, noise: &[f32], clean: &[f32]) -> Result<Vec<f32>, String> {
    if noise.len() != clean.len() {
        return Err("inpaint: noise and clean latent size mismatch".into());
    }
    if !sigma.is_finite() {
        return Err("inpaint: non-finite noise scaling sigma".into());
    }
    Ok(noise
        .iter()
        .zip(clean)
        .map(|(&n, &c)| sigma * n + (1. - sigma) * c)
        .collect())
}

/// Forced canvas-audio model input for one step. The base latent is unscaled
/// `[32, 2, ticks]`; matching `SwapCondition::steps`, the returned buffer is
/// multiplied by `audio_scale` and the per-step audio factor before BF16
/// packing with the `audio/video` carry.
pub fn forced_audio_step(base: &[f32], step: &VideoStep) -> Vec<f32> {
    let audio_scale = step.audio_scale;
    if audio_scale == 1. {
        return base.to_vec();
    }
    let factor = (step.video / step.audio) / audio_scale;
    base.iter().map(|&x| (x * audio_scale) * factor).collect()
}

/// Host mirror of the GPU mask_input kernel for a video-only latent mask.
pub fn mask_input_host(
    x: &[f32],
    noise: &[f32],
    clean: &[f32],
    mask: &[f32],
    aug: f32,
) -> Vec<f32> {
    x.iter()
        .zip(noise)
        .zip(clean)
        .zip(mask)
        .map(|(((&v, &n), &c), &m)| {
            let injected = aug * c + (1. - aug) * n;
            m * v + (1. - m) * injected
        })
        .collect()
}

/// Host mirror of the GPU velocity mask: protected latent cells keep the
/// augmented clean input, active cells keep the unmasked head output.
pub fn velocity_mask_host(x_in: &[f32], mask: &[f32], denoised: &[f32]) -> Vec<f32> {
    x_in.iter()
        .zip(mask)
        .zip(denoised)
        .map(|((&x, &m), &d)| m * d + (1. - m) * x)
        .collect()
}

/// Host mirror of the GPU fused CFG + mask_output + Euler update.
pub fn inpaint_update_host(
    x: &[f32],
    pos: &[f32],
    neg: Option<&[f32]>,
    clean: &[f32],
    mask: &[f32],
    ratio: f32,
    cfg: f32,
    gain: f32,
) -> Vec<f32> {
    let a = ratio;
    let b = 1. - ratio;
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            let combined = match neg {
                Some(neg) if cfg > 1. => neg[i] + cfg * (pos[i] - neg[i]),
                _ => pos[i],
            };
            let m = mask[i];
            let denoised = m * combined + (1. - m) * clean[i];
            (a * v + b * denoised) * gain
        })
        .collect()
}

fn blur_alpha(mask: &[f32], h: usize, w: usize, feather_px: u32) -> Vec<f32> {
    let mut alpha = mask.to_vec();
    if feather_px > 0 {
        return alpha;
    }
    let mut blurred = alpha.clone();
    blur_plane(&mut blurred, h, w, INWARD_FEATHER_PX as usize);
    for (a, &b) in alpha.iter_mut().zip(&blurred) {
        *a = if *a <= 1e-4 {
            0.
        } else {
            ((b - 0.5) * 2.).clamp(0., 1.)
        };
    }
    alpha
}

/// Compute the pixel alpha plane for one frame. With `feather_px == 0`, the
/// reference inward feather threshold preserves protected pixels while
/// slightly eroding the mask edge; explicit feather uses the mask directly.
pub fn composite_alpha_plane(
    mask: &[f32],
    h: usize,
    w: usize,
    feather_px: u32,
) -> Result<Vec<f32>, String> {
    if mask.len() != h * w {
        return Err("inpaint: composite mask plane size mismatch".into());
    }
    Ok(blur_alpha(mask, h, w, feather_px))
}

fn blend_u8(orig: u8, gen: u8, alpha: f32) -> u8 {
    let v = alpha * gen as f32 + (1. - alpha) * orig as f32;
    (v.round() as i32).clamp(0, 255) as u8
}

pub fn composite_frame(
    orig: &[u8],
    gen: &[u8],
    mask: &[f32],
    h: usize,
    w: usize,
    feather_px: u32,
    out: &mut [u8],
) -> Result<(), String> {
    let pixels = h
        .checked_mul(w)
        .ok_or("inpaint: composite dimensions overflow")?;
    if orig.len() != pixels * 3 || gen.len() != pixels * 3 || out.len() != pixels * 3 {
        return Err("inpaint: composite frame size mismatch".into());
    }
    let alpha = composite_alpha_plane(mask, h, w, feather_px)?;
    for i in 0..pixels {
        let a = alpha[i];
        if a <= 0. {
            out[i * 3..i * 3 + 3].copy_from_slice(&orig[i * 3..i * 3 + 3]);
        } else if a >= 1. {
            out[i * 3..i * 3 + 3].copy_from_slice(&gen[i * 3..i * 3 + 3]);
        } else {
            for c in 0..3 {
                out[i * 3 + c] = blend_u8(orig[i * 3 + c], gen[i * 3 + c], a);
            }
        }
    }
    Ok(())
}

#[derive(Clone)]
pub struct PixelComposite {
    pub orig_rgb: Vec<u8>,
    pub mask: Vec<f32>,
    pub frames: usize,
    pub width: usize,
    pub height: usize,
    pub feather_px: u32,
}

impl PixelComposite {
    pub fn new(
        orig_rgb: Vec<u8>,
        mask: Vec<f32>,
        frames: usize,
        width: usize,
        height: usize,
        feather_px: u32,
    ) -> Result<Self, String> {
        let plane = width
            .checked_mul(height)
            .ok_or("inpaint: composite dimensions overflow")?;
        let frame_bytes = plane
            .checked_mul(3)
            .ok_or("inpaint: composite dimensions overflow")?;
        if frames == 0
            || width == 0
            || height == 0
            || orig_rgb.len() != frames * frame_bytes
            || mask.len() != frames * plane
            || feather_px > MAX_MASK_RADIUS
        {
            return Err("inpaint: invalid pixel composite input".into());
        }
        Ok(Self {
            orig_rgb,
            mask,
            frames,
            width,
            height,
            feather_px,
        })
    }
    pub fn apply_frame(&self, frame: usize, gen_rgb: &[u8], out: &mut [u8]) -> Result<(), String> {
        if frame >= self.frames {
            return Err("inpaint: composite frame index out of range".into());
        }
        let plane = self.width * self.height;
        let frame_bytes = plane * 3;
        composite_frame(
            &self.orig_rgb[frame * frame_bytes..(frame + 1) * frame_bytes],
            gen_rgb,
            &self.mask[frame * plane..(frame + 1) * plane],
            self.height,
            self.width,
            self.feather_px,
            out,
        )
    }
}

/// Reference cover-crop margins before Lanczos resize to the output raster.
pub fn cover_margins(width: usize, height: usize, out_w: usize, out_h: usize) -> (usize, usize) {
    if width == 0 || height == 0 || out_w == 0 || out_h == 0 {
        return (0, 0);
    }
    let old_aspect = width as f64 / height as f64;
    let new_aspect = out_w as f64 / out_h as f64;
    let mut x = 0usize;
    let mut y = 0usize;
    if old_aspect > new_aspect {
        let v = (width as f64 - width as f64 * (new_aspect / old_aspect)) / 2.;
        x = v.round_ties_even() as usize;
    } else if old_aspect < new_aspect {
        let v = (height as f64 - height as f64 * (old_aspect / new_aspect)) / 2.;
        y = v.round_ties_even() as usize;
    }
    (x.min((width - 1) / 2), y.min((height - 1) / 2))
}

/// Convert patch-major VAE rows `[t, h/32, w/32, 96]` to the channel-major
/// `[24, t, h/16, w/16]` layout expected by `Latents.video`.
pub fn patch_rows_to_channel_major(
    rows: &[f32],
    latent_frames: usize,
    h_lat: usize,
    w_lat: usize,
) -> Result<Vec<f32>, String> {
    if latent_frames == 0
        || h_lat == 0
        || w_lat == 0
        || !h_lat.is_multiple_of(2)
        || !w_lat.is_multiple_of(2)
    {
        return Err("inpaint: invalid latent spatial grid".into());
    }
    let rows_per_frame = (h_lat / 2) * (w_lat / 2);
    let expected = latent_frames * rows_per_frame * 96;
    if rows.len() != expected {
        return Err(format!(
            "inpaint: VAE row count mismatch ({} != {expected})",
            rows.len()
        ));
    }
    if rows.iter().any(|v| !v.is_finite()) {
        return Err("inpaint: non-finite VAE canvas latent".into());
    }
    let plane = h_lat * w_lat;
    let mut out = vec![0f32; H3_LATENT_CHANNELS * latent_frames * plane];
    for t in 0..latent_frames {
        let frame = &rows[t * rows_per_frame * 96..(t + 1) * rows_per_frame * 96];
        for py in 0..h_lat / 2 {
            for px in 0..w_lat / 2 {
                let row = &frame[(py * (w_lat / 2) + px) * 96..];
                let mut off = 0;
                for c in 0..H3_LATENT_CHANNELS {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let y = py * 2 + dy;
                            let x = px * 2 + dx;
                            out[(c * latent_frames + t) * plane + y * w_lat + x] = row[off];
                            off += 1;
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Reference facefix crop/render plan. `w`/`h` are the crop dimensions in
/// the full canvas and `render_w`/`render_h` are the upscaled sampling grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CropPlan {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    pub render_w: usize,
    pub render_h: usize,
    pub full_w: usize,
    pub full_h: usize,
    pub active: bool,
}

fn fit_lanczos(x: f64) -> f64 {
    let sinc = |v: f64| {
        if v == 0.0 {
            1.0
        } else {
            (v * std::f64::consts::PI).sin() / (v * std::f64::consts::PI)
        }
    };
    if (-3.0..3.0).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

struct FitTaps {
    size: usize,
    first: Vec<usize>,
    count: Vec<usize>,
    weight: Vec<i32>,
}

fn make_fit_taps(in_len: usize, out_len: usize) -> FitTaps {
    let scale = in_len as f64 / out_len as f64;
    let filterscale = scale.max(1.0);
    let support = 3.0 * filterscale;
    let size = (support.ceil() as usize) * 2 + 1;
    let mut taps = FitTaps {
        size,
        first: vec![0; out_len],
        count: vec![0; out_len],
        weight: vec![0; out_len * size],
    };
    let mut k = vec![0.0f64; size];
    let unit = (1i64 << FIT_PRECISION_BITS) as f64;
    for i in 0..out_len {
        let center = (i as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let lo = ((center - support + 0.5) as i64).max(0) as usize;
        let hi = (((center + support + 0.5) as i64).min(in_len as i64)).max(0) as usize;
        let n = hi.saturating_sub(lo);
        let mut total = 0.0;
        for (x, slot) in k.iter_mut().enumerate().take(n) {
            let value = fit_lanczos((x as f64 + lo as f64 - center + 0.5) * ss);
            *slot = value;
            total += value;
        }
        for (x, &value) in k.iter().enumerate().take(n) {
            let v = if total != 0.0 { value / total } else { value };
            let scaled = if v < 0.0 {
                -0.5 + v * unit
            } else {
                0.5 + v * unit
            };
            taps.weight[i * size + x] = scaled as i32;
        }
        taps.first[i] = lo;
        taps.count[i] = n;
    }
    taps
}

fn fit_resample_rows(
    input: &[u8],
    in_w: usize,
    rows: usize,
    taps: &FitTaps,
    out_w: usize,
    out: &mut [u8],
) {
    for y in 0..rows {
        let src = &input[y * in_w * FIT_RGB_CHANNELS..(y + 1) * in_w * FIT_RGB_CHANNELS];
        let dst = &mut out[y * out_w * FIT_RGB_CHANNELS..(y + 1) * out_w * FIT_RGB_CHANNELS];
        for x in 0..out_w {
            let weights = &taps.weight[x * taps.size..x * taps.size + taps.size];
            let first = taps.first[x];
            let count = taps.count[x];
            for c in 0..FIT_RGB_CHANNELS {
                let mut sum = 1i64 << (FIT_PRECISION_BITS - 1);
                for i in 0..count {
                    sum += src[(first + i) * FIT_RGB_CHANNELS + c] as i64 * weights[i] as i64;
                }
                dst[x * FIT_RGB_CHANNELS + c] = (sum >> FIT_PRECISION_BITS).clamp(0, 255) as u8;
            }
        }
    }
}

fn fit_resample_columns(input: &[u8], w: usize, taps: &FitTaps, out_h: usize, out: &mut [u8]) {
    let row_len = w * FIT_RGB_CHANNELS;
    for y in 0..out_h {
        let weights = &taps.weight[y * taps.size..y * taps.size + taps.size];
        let first = taps.first[y];
        let count = taps.count[y];
        let dst = &mut out[y * row_len..(y + 1) * row_len];
        for x in 0..row_len {
            let mut sum = 1i64 << (FIT_PRECISION_BITS - 1);
            for i in 0..count {
                sum += input[(first + i) * row_len + x] as i64 * weights[i] as i64;
            }
            dst[x] = (sum >> FIT_PRECISION_BITS).clamp(0, 255) as u8;
        }
    }
}

struct FitPlan {
    width: usize,
    height: usize,
    w: usize,
    h: usize,
    rows_first: bool,
    tx: Option<FitTaps>,
    ty: Option<FitTaps>,
}

fn make_fit_plan(width: usize, height: usize, w: usize, h: usize) -> FitPlan {
    let dh = height as isize - h as isize;
    let dw = width as isize - w as isize;
    let rows_first = !(dh > 0 && dh > dw * 2);
    let tx = (w != width).then(|| make_fit_taps(width, w));
    let ty = (h != height).then(|| make_fit_taps(height, h));
    FitPlan {
        width,
        height,
        w,
        h,
        rows_first,
        tx,
        ty,
    }
}

fn fit_lanczos_into(rgb: &[u8], plan: &FitPlan, out: &mut [u8]) {
    let do_x = plan.w != plan.width;
    let do_y = plan.h != plan.height;
    if !do_x && !do_y {
        out.copy_from_slice(&rgb[..plan.h * plan.w * FIT_RGB_CHANNELS]);
        return;
    }
    if !do_y {
        fit_resample_rows(
            rgb,
            plan.width,
            plan.height,
            plan.tx.as_ref().expect("x taps"),
            plan.w,
            out,
        );
        return;
    }
    if !do_x {
        fit_resample_columns(
            rgb,
            plan.width,
            plan.ty.as_ref().expect("y taps"),
            plan.h,
            out,
        );
        return;
    }
    let tx = plan.tx.as_ref().expect("x taps");
    let ty = plan.ty.as_ref().expect("y taps");
    if plan.rows_first {
        let mut mid = vec![0u8; plan.height * plan.w * FIT_RGB_CHANNELS];
        fit_resample_rows(rgb, plan.width, plan.height, tx, plan.w, &mut mid);
        fit_resample_columns(&mid, plan.w, ty, plan.h, out);
    } else {
        let mut mid = vec![0u8; plan.h * plan.width * FIT_RGB_CHANNELS];
        fit_resample_columns(rgb, plan.width, ty, plan.h, &mut mid);
        fit_resample_rows(&mid, plan.width, plan.h, tx, plan.w, out);
    }
}

/// Reference `vae::fit_sheet`: Lanczos3 resize of one RGB24 sheet. This is
/// the exact resampler used by the native facefix crop and paste-back paths.
fn fit_sheet_rgb(
    rgb: &[u8],
    width: usize,
    height: usize,
    w: usize,
    h: usize,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 || w == 0 || h == 0 {
        return Err(format!("vae fit: sheet {width}x{height} -> {w}x{h}"));
    }
    let src_len = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(FIT_RGB_CHANNELS))
        .ok_or("vae fit: sheet source size overflow")?;
    let dst_len = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(FIT_RGB_CHANNELS))
        .ok_or("vae fit: sheet output size overflow")?;
    if rgb.len() != src_len {
        return Err(format!(
            "vae fit: sheet rgb has {} bytes, expected {src_len}",
            rgb.len()
        ));
    }
    let plan = make_fit_plan(width, height, w, h);
    let mut out = vec![0u8; dst_len];
    fit_lanczos_into(rgb, &plan, &mut out);
    Ok(out)
}

fn validate_crop_plan(plan: &CropPlan) -> Result<(), String> {
    if !plan.active {
        return Err("inpaint: facefix crop plan is not active".into());
    }
    if plan.full_w == 0
        || plan.full_h == 0
        || plan.w == 0
        || plan.h == 0
        || plan.render_w == 0
        || plan.render_h == 0
    {
        return Err("inpaint: invalid facefix crop plan dimensions".into());
    }
    if plan.x.checked_add(plan.w).is_none_or(|v| v > plan.full_w)
        || plan.y.checked_add(plan.h).is_none_or(|v| v > plan.full_h)
    {
        return Err("inpaint: facefix crop exceeds the full canvas".into());
    }
    Ok(())
}

/// Reference `fit_mp_multiple`: scale `(w, h)` to about `mp * 1024 * 1024`
/// pixels and align both sides to `multiple` using round-half-to-even.
pub fn fit_mp_multiple(
    w: usize,
    h: usize,
    mp: f64,
    multiple: usize,
) -> Result<(usize, usize), String> {
    if w == 0 || h == 0 || multiple == 0 {
        return Err(
            "inpaint: facefix fit_mp_multiple needs positive dimensions and multiple".into(),
        );
    }
    if !mp.is_finite() || mp <= 0.0 {
        return Err("inpaint: facefix megapixels must be positive finite".into());
    }
    let round_to = |value: f64| -> usize {
        let units = (value / multiple as f64).round_ties_even().max(0.0);
        let aligned = units * multiple as f64;
        (aligned.min(usize::MAX as f64) as usize).max(multiple)
    };
    let scale = (mp * 1024.0 * 1024.0 / (w as f64 * h as f64)).sqrt();
    Ok((round_to(w as f64 * scale), round_to(h as f64 * scale)))
}

/// Reference `plan_facefix_crop`: find the union bounding box of mask pixels
/// above 0.02 across all frames, pad it by 50% per side, clamp to a 4:1
/// aspect ratio, align to `spatial_multiple` (minimum 64), center it in the
/// canvas, then upscale the render grid to at least 0.26 MP when needed.
pub fn plan_facefix_crop(
    pixel_mask: &[f32],
    frames: usize,
    h: usize,
    w: usize,
    explicit_mp: f64,
    spatial_multiple: usize,
) -> Result<CropPlan, String> {
    if spatial_multiple == 0 {
        return Err("inpaint: facefix spatial_multiple must be positive".into());
    }
    if frames == 0
        || h == 0
        || w == 0
        || !h.is_multiple_of(spatial_multiple)
        || !w.is_multiple_of(spatial_multiple)
    {
        return Err(format!(
            "inpaint: facefix canvas dimensions must be positive multiples of {spatial_multiple}"
        ));
    }
    let expected = frames
        .checked_mul(h)
        .and_then(|n| n.checked_mul(w))
        .ok_or("inpaint: facefix mask size overflow")?;
    if pixel_mask.len() != expected {
        return Err("inpaint: facefix mask size mismatch".into());
    }
    let (mut min_x, mut min_y) = (w as i64, h as i64);
    let (mut max_x, mut max_y) = (-1i64, -1i64);
    for f in 0..frames {
        let frame = &pixel_mask[f * h * w..(f + 1) * h * w];
        for y in 0..h {
            let row = &frame[y * w..(y + 1) * w];
            for (x, &value) in row.iter().enumerate() {
                if value > FACEFIX_BBOX_THRESH {
                    min_x = min_x.min(x as i64);
                    max_x = max_x.max(x as i64);
                    min_y = min_y.min(y as i64);
                    max_y = max_y.max(y as i64);
                }
            }
        }
    }
    if max_x < min_x || max_y < min_y {
        return Err("inpaint: mask has no active pixels (> 0.02) for --facefix".into());
    }
    let bw = max_x - min_x + 1;
    let bh = max_y - min_y + 1;
    let cx = (min_x + max_x + 1) / 2;
    let cy = (min_y + max_y + 1) / 2;
    let (wi, hi) = (w as i64, h as i64);
    let mut cw = wi.min(bw + 2 * ((0.5 * bw as f64).ceil() as i64));
    let mut ch = hi.min(bh + 2 * ((0.5 * bh as f64).ceil() as i64));
    if cw * 4 < ch {
        cw = wi.min((ch + 3) / 4);
    }
    if ch * 4 < cw {
        ch = hi.min((cw + 3) / 4);
    }
    let min_side = (64i64.max(spatial_multiple as i64)).min(wi.min(hi));
    let m = spatial_multiple as i64;
    let align = |v: i64| ((v + m - 1) / m) * m;
    cw = align(cw).clamp(min_side.min(wi), wi);
    ch = align(ch).clamp(min_side.min(hi), hi);
    let x0 = (cx - cw / 2).clamp(0, wi - cw);
    let y0 = (cy - ch / 2).clamp(0, hi - ch);
    let mut rw = cw;
    let mut rh = ch;
    let crop_mp = (cw as f64) * (ch as f64) / (1024.0 * 1024.0);
    if explicit_mp > 0.0 {
        let (a, b) = fit_mp_multiple(cw as usize, ch as usize, explicit_mp, spatial_multiple)?;
        rw = a as i64;
        rh = b as i64;
    } else if crop_mp < FACEFIX_MIN_MP {
        let (a, b) = fit_mp_multiple(cw as usize, ch as usize, FACEFIX_MIN_MP, spatial_multiple)?;
        rw = a as i64;
        rh = b as i64;
    }
    Ok(CropPlan {
        x: x0 as usize,
        y: y0 as usize,
        w: cw as usize,
        h: ch as usize,
        render_w: rw as usize,
        render_h: rh as usize,
        full_w: w,
        full_h: h,
        active: true,
    })
}

/// Crop each full-canvas RGB24 frame to the plan and resize it to the render
/// grid with the reference Lanczos3 fit_sheet resampler.
pub fn crop_and_resize_rgb(rgb: &[u8], frames: usize, plan: &CropPlan) -> Result<Vec<u8>, String> {
    validate_crop_plan(plan)?;
    if frames == 0 {
        return Err("inpaint: facefix frame count must be positive".into());
    }
    let src_frame = plan
        .full_w
        .checked_mul(plan.full_h)
        .and_then(|n| n.checked_mul(FIT_RGB_CHANNELS))
        .ok_or("inpaint: facefix source size overflow")?;
    let crop_row = plan
        .w
        .checked_mul(FIT_RGB_CHANNELS)
        .ok_or("inpaint: facefix crop size overflow")?;
    let crop_frame = plan
        .h
        .checked_mul(crop_row)
        .ok_or("inpaint: facefix crop size overflow")?;
    let out_frame = plan
        .render_w
        .checked_mul(plan.render_h)
        .and_then(|n| n.checked_mul(FIT_RGB_CHANNELS))
        .ok_or("inpaint: facefix render size overflow")?;
    let expected = frames
        .checked_mul(src_frame)
        .ok_or("inpaint: facefix source size overflow")?;
    if rgb.len() != expected {
        return Err(format!(
            "inpaint: facefix rgb has {} bytes, expected {expected}",
            rgb.len()
        ));
    }
    let out_len = frames
        .checked_mul(out_frame)
        .ok_or("inpaint: facefix render size overflow")?;
    let mut out = Vec::with_capacity(out_len);
    let mut crop_buf = vec![0u8; crop_frame];
    for f in 0..frames {
        let src = &rgb[f * src_frame..(f + 1) * src_frame];
        for y in 0..plan.h {
            let src_off = ((plan.y + y) * plan.full_w + plan.x) * FIT_RGB_CHANNELS;
            let dst_off = y * crop_row;
            crop_buf[dst_off..dst_off + crop_row]
                .copy_from_slice(&src[src_off..src_off + crop_row]);
        }
        if plan.render_w == plan.w && plan.render_h == plan.h {
            out.extend_from_slice(&crop_buf);
        } else {
            let scaled = fit_sheet_rgb(&crop_buf, plan.w, plan.h, plan.render_w, plan.render_h)?;
            out.extend_from_slice(&scaled);
        }
    }
    Ok(out)
}

/// Crop each full-canvas mask frame to the plan and resize it to the render
/// grid with bilinear sampling, matching the reference mask transform.
pub fn crop_and_resize_mask(
    mask: &[f32],
    frames: usize,
    plan: &CropPlan,
) -> Result<Vec<f32>, String> {
    validate_crop_plan(plan)?;
    if frames == 0 {
        return Err("inpaint: facefix frame count must be positive".into());
    }
    let src_frame = plan
        .full_w
        .checked_mul(plan.full_h)
        .ok_or("inpaint: facefix mask size overflow")?;
    let crop_frame = plan
        .w
        .checked_mul(plan.h)
        .ok_or("inpaint: facefix mask crop size overflow")?;
    let out_frame = plan
        .render_w
        .checked_mul(plan.render_h)
        .ok_or("inpaint: facefix render mask size overflow")?;
    let expected = frames
        .checked_mul(src_frame)
        .ok_or("inpaint: facefix mask size overflow")?;
    if mask.len() != expected {
        return Err(format!(
            "inpaint: facefix mask has {} values, expected {expected}",
            mask.len()
        ));
    }
    let out_len = frames
        .checked_mul(out_frame)
        .ok_or("inpaint: facefix render mask size overflow")?;
    let mut out = vec![0f32; out_len];
    let mut crop_buf = vec![0f32; crop_frame];
    for f in 0..frames {
        let src = &mask[f * src_frame..(f + 1) * src_frame];
        for y in 0..plan.h {
            let src_off = (plan.y + y) * plan.full_w + plan.x;
            let dst_off = y * plan.w;
            crop_buf[dst_off..dst_off + plan.w].copy_from_slice(&src[src_off..src_off + plan.w]);
        }
        let dst = &mut out[f * out_frame..(f + 1) * out_frame];
        resize_plane_bilinear(&crop_buf, plan.h, plan.w, dst, plan.render_h, plan.render_w);
    }
    Ok(out)
}

fn border_ramp(x: usize, y: usize, plan: &CropPlan) -> f32 {
    let mut r = 1.0f32;
    let ramp = FACEFIX_BORDER_RAMP_PX as f32;
    if plan.x > 0 {
        r = r.min((x + 1) as f32 / ramp);
    }
    if plan.x + plan.w < plan.full_w {
        r = r.min((plan.w - x) as f32 / ramp);
    }
    if plan.y > 0 {
        r = r.min((y + 1) as f32 / ramp);
    }
    if plan.y + plan.h < plan.full_h {
        r = r.min((plan.h - y) as f32 / ramp);
    }
    r.clamp(0.0, 1.0)
}

fn paste_back_frame(
    orig: &[u8],
    gen_crop: &[u8],
    full_mask: &[f32],
    plan: &CropPlan,
    feather_px: u32,
    out: &mut [u8],
) -> Result<(), String> {
    let full_pixels = plan
        .full_w
        .checked_mul(plan.full_h)
        .ok_or("inpaint: facefix composite size overflow")?;
    let full_bytes = full_pixels
        .checked_mul(FIT_RGB_CHANNELS)
        .ok_or("inpaint: facefix composite size overflow")?;
    let render_bytes = plan
        .render_w
        .checked_mul(plan.render_h)
        .and_then(|n| n.checked_mul(FIT_RGB_CHANNELS))
        .ok_or("inpaint: facefix composite render size overflow")?;
    if orig.len() != full_bytes
        || out.len() != full_bytes
        || full_mask.len() != full_pixels
        || gen_crop.len() != render_bytes
    {
        return Err("inpaint: facefix composite frame size mismatch".into());
    }
    let alpha = composite_alpha_plane(full_mask, plan.full_h, plan.full_w, feather_px)?;
    let scaled;
    let gen_src = if plan.render_w != plan.w || plan.render_h != plan.h {
        scaled = fit_sheet_rgb(gen_crop, plan.render_w, plan.render_h, plan.w, plan.h)?;
        scaled.as_slice()
    } else {
        gen_crop
    };
    out.copy_from_slice(orig);
    for y in 0..plan.h {
        for x in 0..plan.w {
            let gi = y * plan.w + x;
            let fi = (plan.y + y) * plan.full_w + (plan.x + x);
            let a = border_ramp(x, y, plan) * alpha[fi];
            if a <= 0.0 {
                continue;
            }
            if a >= 1.0 {
                out[3 * fi..3 * fi + 3].copy_from_slice(&gen_src[3 * gi..3 * gi + 3]);
                continue;
            }
            for c in 0..3 {
                out[3 * fi + c] = blend_u8(orig[3 * fi + c], gen_src[3 * gi + c], a);
            }
        }
    }
    Ok(())
}

/// Reference `paste_back_crop`: resize each generated render-grid frame back
/// to the crop, feather it with the full-frame mask alpha and the crop border
/// ramp, and paste it onto the original full canvas. Pixels outside the crop
/// or with zero alpha keep the original canvas bytes.
pub fn paste_back_crop(
    orig_rgb: &[u8],
    gen_crop_rgb: &[u8],
    full_mask: &[f32],
    frames: usize,
    plan: &CropPlan,
    feather_px: u32,
) -> Result<Vec<u8>, String> {
    validate_crop_plan(plan)?;
    if frames == 0 {
        return Err("inpaint: facefix frame count must be positive".into());
    }
    if feather_px > MAX_MASK_RADIUS {
        return Err(format!(
            "inpaint: mask radius must be 0..{MAX_MASK_RADIUS} pixels"
        ));
    }
    let full_pixels = plan
        .full_w
        .checked_mul(plan.full_h)
        .ok_or("inpaint: facefix composite size overflow")?;
    let full_frame = full_pixels
        .checked_mul(FIT_RGB_CHANNELS)
        .ok_or("inpaint: facefix composite size overflow")?;
    let render_frame = plan
        .render_w
        .checked_mul(plan.render_h)
        .and_then(|n| n.checked_mul(FIT_RGB_CHANNELS))
        .ok_or("inpaint: facefix composite render size overflow")?;
    let orig_len = frames
        .checked_mul(full_frame)
        .ok_or("inpaint: facefix composite size overflow")?;
    let gen_len = frames
        .checked_mul(render_frame)
        .ok_or("inpaint: facefix composite size overflow")?;
    let mask_len = frames
        .checked_mul(full_pixels)
        .ok_or("inpaint: facefix composite size overflow")?;
    if orig_rgb.len() != orig_len || gen_crop_rgb.len() != gen_len || full_mask.len() != mask_len {
        return Err("inpaint: facefix composite input size mismatch".into());
    }
    let mut out = orig_rgb.to_vec();
    for f in 0..frames {
        let orig = &orig_rgb[f * full_frame..(f + 1) * full_frame];
        let gen = &gen_crop_rgb[f * render_frame..(f + 1) * render_frame];
        let mask = &full_mask[f * full_pixels..(f + 1) * full_pixels];
        let dst = &mut out[f * full_frame..(f + 1) * full_frame];
        paste_back_frame(orig, gen, mask, plan, feather_px, dst)?;
    }
    Ok(out)
}

/// Per-frame facefix paste-back composite used by the streaming decoder.
/// Decoded frames are render-grid RGB24; `apply_frame` writes full-canvas
/// RGB24 with the plan's mask/feather/border-ramp blend.
#[derive(Clone)]
pub struct FacefixComposite {
    pub orig_rgb: Vec<u8>,
    pub mask: Vec<f32>,
    pub frames: usize,
    pub plan: CropPlan,
    pub feather_px: u32,
}

impl FacefixComposite {
    pub fn new(
        orig_rgb: Vec<u8>,
        mask: Vec<f32>,
        frames: usize,
        plan: CropPlan,
        feather_px: u32,
    ) -> Result<Self, String> {
        validate_crop_plan(&plan)?;
        if frames == 0 || feather_px > MAX_MASK_RADIUS {
            return Err("inpaint: invalid facefix pixel composite input".into());
        }
        let full_pixels = plan
            .full_w
            .checked_mul(plan.full_h)
            .ok_or("inpaint: facefix composite size overflow")?;
        let full_frame = full_pixels
            .checked_mul(FIT_RGB_CHANNELS)
            .ok_or("inpaint: facefix composite size overflow")?;
        let orig_len = frames
            .checked_mul(full_frame)
            .ok_or("inpaint: facefix composite size overflow")?;
        let mask_len = frames
            .checked_mul(full_pixels)
            .ok_or("inpaint: facefix composite size overflow")?;
        if orig_rgb.len() != orig_len || mask.len() != mask_len {
            return Err("inpaint: invalid facefix pixel composite input".into());
        }
        Ok(Self {
            orig_rgb,
            mask,
            frames,
            plan,
            feather_px,
        })
    }

    pub fn output_size(&self) -> (usize, usize) {
        (self.plan.full_w, self.plan.full_h)
    }

    pub fn apply_frame(
        &self,
        frame: usize,
        gen_crop_rgb: &[u8],
        out: &mut [u8],
    ) -> Result<(), String> {
        if frame >= self.frames {
            return Err("inpaint: facefix composite frame index out of range".into());
        }
        let full_pixels = self.plan.full_w * self.plan.full_h;
        let full_frame = full_pixels * FIT_RGB_CHANNELS;
        let orig = &self.orig_rgb[frame * full_frame..(frame + 1) * full_frame];
        let mask = &self.mask[frame * full_pixels..(frame + 1) * full_pixels];
        paste_back_frame(orig, gen_crop_rgb, mask, &self.plan, self.feather_px, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(value: &str) -> MaskSpec {
        parse_mask_spec(value).unwrap().unwrap()
    }

    #[test]
    fn mask_spec_matches_reference_grammar() {
        assert_eq!(parse_mask_spec("").unwrap(), None);
        assert_eq!(parse_mask_spec("off").unwrap(), None);
        assert_eq!(parse_mask_spec("NONE").unwrap(), None);
        let s = spec(r"C:\masks\mask.png:invert:grow=3:feather=2");
        assert_eq!(s.path, r"C:\masks\mask.png");
        assert!(s.invert);
        assert_eq!((s.grow_px, s.feather_px), (3, 2));
        assert!(spec("a.png:INV").invert);
        for bad in [
            "a.png:grow=-1",
            "a.png:feather=-2",
            "a.png:blur=3",
            "a.png:grow=513",
            ":invert",
        ] {
            assert!(parse_mask_spec(bad).is_err(), "{bad}");
        }
        // An empty modifier is ignored, matching the reference parser.
        assert_eq!(spec("a.png:").path, "a.png");
    }

    #[test]
    fn mask_rgb_handles_empty_full_invert_grow_and_feather() {
        let s = MaskSpec {
            path: "m".into(),
            ..Default::default()
        };
        assert_eq!(mask_from_rgb(&[0; 3], 1, 1, 1, 1, 1, 1, &s).unwrap(), [0.]);
        assert!((mask_from_rgb(&[255; 3], 1, 1, 1, 1, 1, 1, &s).unwrap()[0] - 1.).abs() < 1e-6);
        let inv = MaskSpec {
            invert: true,
            ..s.clone()
        };
        assert!((mask_from_rgb(&[0, 0, 0], 1, 1, 1, 1, 1, 1, &inv).unwrap()[0] - 1.).abs() < 1e-6);
        // Red luma is 0.299, green 0.587, blue 0.114.
        assert!(
            (mask_from_rgb(&[255, 0, 0], 1, 1, 1, 1, 1, 1, &s).unwrap()[0] - 0.299).abs() < 1e-4
        );
        // A single hot pixel grows by a square radius.
        let w = 17;
        let h = 13;
        let mut rgb = vec![0u8; w * h * 3];
        rgb[(4 * w + 8) * 3..(4 * w + 8) * 3 + 3].copy_from_slice(&[255, 255, 255]);
        let grown = mask_from_rgb(
            &rgb,
            1,
            h,
            w,
            1,
            h,
            w,
            &MaskSpec {
                path: "m".into(),
                grow_px: 2,
                ..Default::default()
            },
        )
        .unwrap();
        let active = grown.iter().filter(|v| **v > 0.5).count();
        assert_eq!(active, 25);
        // Feather blurs edges to soft values.
        let soft = mask_from_rgb(
            &rgb,
            1,
            h,
            w,
            1,
            h,
            w,
            &MaskSpec {
                path: "m".into(),
                feather_px: 3,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(has_soft_mask(&soft));
        // Wrong rgb length is rejected, not reinterpreted.
        assert!(mask_from_rgb(&rgb[..rgb.len() - 3], 1, h, w, 1, h, w, &s).is_err());
        assert!(mask_from_rgb(&rgb, 2, h, w, 1, h, w, &s).is_err());
        // Another destination grid checks a non-identity bilinear resize.
        let small = mask_from_rgb(&[255; 3], 1, 1, 1, 2, 4, 4, &s).unwrap();
        assert_eq!(small.len(), 32);
        assert!(small.iter().all(|v| (*v - 1.).abs() < 1e-6));
    }

    #[test]
    fn mask_alignment_repeats_static_and_holds_short_videos() {
        let s = MaskSpec {
            path: "m".into(),
            ..Default::default()
        };
        // Two source frames: frame 0 black, frame 1 white.
        let rgb = [0u8; 3 * 3 * 3]
            .iter()
            .chain([255u8; 3 * 3 * 3].iter())
            .copied()
            .collect::<Vec<_>>();
        let out = mask_from_rgb(&rgb, 2, 3, 3, 5, 3, 3, &s).unwrap();
        for f in 0..5 {
            let expected = if f == 0 { 0. } else { 1. };
            assert!(out[f * 9..(f + 1) * 9]
                .iter()
                .all(|v| (*v - expected).abs() < 1e-6));
        }
        // Static mask repeats across every requested frame.
        let out = mask_from_rgb(&[255; 3], 1, 1, 1, 4, 1, 1, &s).unwrap();
        assert_eq!(out, [1.; 4]);
        // Extra source frames are ignored (first destination frames win).
        let out = mask_from_rgb(&rgb, 2, 3, 3, 1, 3, 3, &s).unwrap();
        assert!(out.iter().all(|v| *v == 0.));
    }

    #[test]
    fn frame_groups_and_latent_reduction_preserve_temporal_cells() {
        assert_eq!(frame_groups(1).unwrap(), [0]);
        assert_eq!(frame_groups(5).unwrap(), [0, 1]);
        assert_eq!(frame_groups(22).unwrap(), [0, 1, 5, 9, 13, 17, 18]);
        assert_eq!(frame_groups(39).unwrap().len(), 12);
        assert!(frame_groups(0).is_err());
        // 5 frames, 32x64 pixels: only frame 4, top-left 16x16 cell active.
        let (frames, h, w) = (5usize, 32usize, 64usize);
        let mut mask = vec![0f32; frames * h * w];
        for y in 0..16 {
            for x in 0..16 {
                mask[4 * h * w + y * w + x] = 1.;
            }
        }
        let reduced = reduce_mask_to_latent(&mask, frames, h, w).unwrap();
        assert_eq!(reduced.len(), 24 * 2 * 2 * 4);
        // Frame 4 belongs to group start 1 (frames 1..5), i.e. tau=1.
        // Channel 0..23 replicated, spatial cell (0,0), tau 1.
        for c in 0..24 {
            // 16 values per frame, tau=1, cell (0,0).
            let base = c * 16 + 8;
            assert_eq!(reduced[base], 1., "c={c}");
            assert_eq!(reduced[base + 1], 0.);
            assert_eq!(reduced[base + 4], 0.);
        }
        // Peak over frames: activity in any group frame activates the cell.
        mask[h * w + 17 * w + 33] = 0.75;
        let reduced = reduce_mask_to_latent(&mask, frames, h, w).unwrap();
        // tau=1, spatial cell (1,2).
        let tau1 = 8 + 4 + 2;
        for c in 0..24 {
            assert!((reduced[c * 16 + tau1] - 0.75).abs() < 1e-6, "c={c}");
        }
        // Soft values survive reduction; hard values do not trigger has_soft.
        assert!(has_soft_mask(&[0., 0.75, 1.]));
        assert!(!has_soft_mask(&[0., 1e-4, 0.9995, 1.]));
        assert!(reduce_mask_to_latent(&mask[..mask.len() - 1], frames, h, w).is_err());
        assert!(reduce_mask_to_latent(&mask, frames, 30, 64).is_err());
    }

    #[test]
    fn denoise_sigmas_respect_bounds_and_step_floor() {
        let base: Vec<f32> = (0..=25).map(|i| 1. - i as f32 / 25.).collect();
        assert_eq!(denoise_sigmas(&base, 1., 6.).unwrap(), base);
        assert_eq!(denoise_sigmas(&base, 1. - 5e-7, 6.).unwrap(), base);
        for bad in [0., -0.1, 1.0001, f32::NAN, f32::INFINITY] {
            assert!(denoise_sigmas(&base, bad, 6.).is_err(), "{bad}");
        }
        assert!(denoise_sigmas(&[1.], 0.5, 6.).is_err());
        // ceil(25 * 0.5 - 1e-6) = 13.
        let half = denoise_sigmas(&base, 0.5, 6.).unwrap();
        assert_eq!(half.len(), 14);
        assert_eq!(half[0], 0.5);
        assert_eq!(*half.last().unwrap(), 0.);
        assert!(half.windows(2).all(|p| p[0] > p[1] && p[1] >= 0.));
        // Very small denoise still takes at least four steps.
        let low = denoise_sigmas(&base, 0.01, 6.).unwrap();
        assert_eq!(low.len(), 5);
        assert_eq!(low[0], 0.01);
        assert_eq!(*low.last().unwrap(), 0.);
        // Small base step counts never exceed the original step count.
        let short = denoise_sigmas(&[1., 0.5, 0.], 0.9, 6.).unwrap();
        assert_eq!(short.len(), 3);
        assert_eq!(short[0], 0.9);
    }

    #[test]
    fn inpaint_grid_keeps_audio_shift_relation() {
        let base: Vec<f32> = (0..=4).map(|i| 1. - i as f32 / 4.).collect();
        let grid = inpaint_grid(&base, 0.75, [6., 3.]).unwrap();
        assert_eq!(grid.len(), 4);
        assert_eq!(grid[0].video, 0.75);
        assert_eq!(grid.last().unwrap().next, 0.);
        assert!(grid.iter().all(|s| s.audio_scale == 2.));
        for s in &grid {
            assert!((s.audio - audio_sigma(s.video, 6., 3.)).abs() < 1e-6);
        }
        let base_audio: Vec<f32> = (0..64).map(|i| i as f32 * 0.01).collect();
        let step = VideoStep {
            video: 0.5,
            audio: audio_sigma(0.5, 6., 3.),
            next: 0.25,
            audio_scale: 2.,
        };
        let input = forced_audio_step(&base_audio, &step);
        for (a, &b) in input.iter().zip(&base_audio) {
            let expected = (b * 2.) * ((0.5 / step.audio) / 2.);
            assert!((*a - expected).abs() < 1e-6);
        }
        // With the standard shift, the model input before BF16 carry equals
        // base * sigma_v / sigma_a.
        for (a, &b) in input.iter().zip(&base_audio) {
            let expected = b * step.video / step.audio;
            assert!((*a - expected).abs() < 1e-5);
        }
        assert!(inpaint_grid(&base, 0., [6., 3.]).is_err());
        assert!(inpaint_grid(&base, 1., [0., 3.]).is_err());
    }

    #[test]
    fn sampling_equations_preserve_protected_cells() {
        let x = [0.8, 0.4, 0.2];
        let noise = [-1., 2., 3.];
        let clean = [0.1, 0.2, 0.3];
        let mask = [0., 0.5, 1.];
        let inp = mask_input_host(&x, &noise, &clean, &mask, VISUAL_AUG);
        let injected0 = VISUAL_AUG * clean[0] + (1. - VISUAL_AUG) * noise[0];
        assert!((inp[0] - injected0).abs() < 1e-6);
        assert!((inp[2] - x[2]).abs() < 1e-6);
        assert!(
            (inp[1] - (0.5 * x[1] + 0.5 * (VISUAL_AUG * clean[1] + (1. - VISUAL_AUG) * noise[1])))
                .abs()
                < 1e-6
        );
        let raw = [1.5, 2., 3.];
        let vel = velocity_mask_host(&inp, &mask, &raw);
        assert!((vel[0] - inp[0]).abs() < 1e-6);
        assert!((vel[1] - (0.5 * raw[1] + 0.5 * inp[1])).abs() < 1e-6);
        assert!((vel[2] - raw[2]).abs() < 1e-6);
        // CFG combines before mask_output, then Euler updates.
        let pos = [2., 2., 2.];
        let neg = [-1., -1., -1.];
        let out = inpaint_update_host(&x, &pos, Some(&neg), &clean, &mask, 0.5, 2., 1.);
        let combined = |i| neg[i] + 2. * (pos[i] - neg[i]);
        for i in 0..3 {
            let denoised = mask[i] * combined(i) + (1. - mask[i]) * clean[i];
            let expected = 0.5 * x[i] + 0.5 * denoised;
            assert!((out[i] - expected).abs() < 1e-6);
        }
        // All-zero mask returns clean at the final step regardless of CFG.
        let final_out =
            inpaint_update_host(&x, &pos, Some(&neg), &clean, &[0., 0., 0.], 0., 2., 1.);
        assert_eq!(final_out, clean);
    }

    #[test]
    fn composite_preserves_protected_pixels_exactly() {
        let (h, w) = (8usize, 8usize);
        let orig: Vec<u8> = (0..h * w * 3).map(|i| (i % 251) as u8).collect();
        let gen = vec![200u8; h * w * 3];
        let mut mask = vec![0f32; h * w];
        for y in 0..h {
            for x in 4..w {
                mask[y * w + x] = 1.;
            }
        }
        let mut out = vec![0u8; orig.len()];
        // Explicit feather > 0 uses the mask directly.
        composite_frame(&orig, &gen, &mask, h, w, 1, &mut out).unwrap();
        for i in 0..h * w {
            let px = &out[i * 3..i * 3 + 3];
            if i % w < 4 {
                assert_eq!(px, &orig[i * 3..i * 3 + 3]);
            } else {
                assert_eq!(px, &[200, 200, 200]);
            }
        }
        // Inward feather (feather=0) still preserves all mask-zero pixels.
        composite_frame(&orig, &gen, &mask, h, w, 0, &mut out).unwrap();
        for i in 0..h * w {
            if i % w < 4 {
                assert_eq!(&out[i * 3..i * 3 + 3], &orig[i * 3..i * 3 + 3]);
            }
        }
        // Soft alpha blends with rounding.
        let mut soft = vec![0f32; h * w];
        soft.fill(0.5);
        let px = PixelComposite::new(orig.clone(), soft, 1, w, h, 1).unwrap();
        let mut one = vec![0u8; orig.len()];
        let gen_full = vec![200u8; orig.len()];
        px.apply_frame(0, &gen_full, &mut one).unwrap();
        for c in 0..3 {
            let expected = ((0.5 * 200. + 0.5 * orig[c] as f32).round()) as u8;
            assert_eq!(one[c], expected);
        }
        assert!(composite_frame(&orig, &gen, &mask[..1], h, w, 1, &mut out).is_err());
        assert!(PixelComposite::new(orig, vec![0.; 1], 1, w, h, 1).is_err());
    }

    #[test]
    fn frame_grid_and_latent_layout_helpers() {
        for (input, out) in [
            (0, 5),
            (1, 5),
            (5, 5),
            (6, 22),
            (17, 22),
            (22, 22),
            (23, 39),
            (39, 39),
        ] {
            assert_eq!(round_up_frames(input).unwrap(), out, "{input}");
        }
        for (count, out) in [
            (5, 5),
            (6, 22),
            (21, 22),
            (22, 22),
            (24, 39),
            (39, 39),
            (107, 107),
            (120, 124),
            (124, 124),
        ] {
            assert_eq!(aligned_canvas_frames(count).unwrap(), out);
        }
        assert!(aligned_canvas_frames(4).is_err());
        // Internal padding repeats the last valid RGB24 frame only.
        let frames = vec![1u8, 2, 3, 4, 5, 6];
        let mut padded = frames[..3].to_vec();
        pad_last_rgb_frame(&mut padded, 1, 3, 3).unwrap();
        assert_eq!(padded, [1, 2, 3, 1, 2, 3, 1, 2, 3]);
        let mut wrong_len = frames.clone();
        wrong_len.push(9);
        assert!(pad_last_rgb_frame(&mut wrong_len, 2, 2, 3).is_err());
        let mut shrunk = frames[..6].to_vec();
        assert!(pad_last_rgb_frame(&mut shrunk, 2, 1, 3).is_err());
        assert!(pad_last_rgb_frame(&mut Vec::new(), 0, 0, 3).is_err());
        let max = max_video_frames(64, 64).unwrap();
        assert_eq!(max % 17, 5);
        assert!(Geometry::new(64, 64, max).unwrap().audio_ticks <= MAX_AUDIO_ENCODER_STEPS);
        assert!(max_video_frames(30, 64).is_err());
        // Two latent frames, 4x4 spatial cells, 2x2 patch rows per frame.
        let rows = [0f32; 2 * 4 * 96];
        let ch = patch_rows_to_channel_major(&rows, 2, 4, 4).unwrap();
        assert_eq!(ch.len(), 24 * 2 * 16);
        let mut rows = vec![0f32; 2 * 4 * 96];
        // Channel c, frame t, y=1, x=2 is patch (0,1) offset 1*4 + 0? row = py*2+px = 0*2+1,
        // off = c*4 + dy*2 + dx with y=1 => dy=1, x=2 => dx=0.
        // Row 1 (patch (0,1)), offset 5*4+1*2+0 = 22.
        rows[96 + 5 * 4 + 2] = 7.;
        let ch = patch_rows_to_channel_major(&rows, 2, 4, 4).unwrap();
        // Frame 0, channel 5, spatial (1,2): (5*2+0)*16 + 1*4 + 2.
        assert_eq!(ch[10 * 16 + 4 + 2], 7.);
        assert!(patch_rows_to_channel_major(&rows[..1], 2, 4, 4).is_err());
        // Cover margins crop the wider source symmetrically.
        assert_eq!(cover_margins(1920, 1080, 640, 640), (420, 0));
        assert_eq!(cover_margins(1280, 720, 1280, 736), (14, 0));
    }

    fn facefix_plan(mask: &[f32], frames: usize, h: usize, w: usize, explicit_mp: f64) -> CropPlan {
        plan_facefix_crop(mask, frames, h, w, explicit_mp, FACEFIX_SPATIAL_MULTIPLE).unwrap()
    }

    #[test]
    fn facefix_plan_matches_reference_crop_alignment_and_render_area() {
        // Single small face-like bbox in one of four frames: 20x10 at (100,100).
        let (frames, h, w) = (4usize, 256usize, 256usize);
        let mut mask = vec![0f32; frames * h * w];
        for y in 100..110 {
            for x in 100..120 {
                mask[3 * h * w + y * w + x] = 1.0;
            }
        }
        let plan = facefix_plan(&mask, frames, h, w, 0.0);
        // cw=40,ch=20 -> aligned to min side 64; centered at (110,105);
        // crop_mp < 0.26 -> fit_mp_multiple(64,64,0.26,32) = 512x512.
        assert_eq!(
            plan,
            CropPlan {
                x: 78,
                y: 73,
                w: 64,
                h: 64,
                render_w: 512,
                render_h: 512,
                full_w: 256,
                full_h: 256,
                active: true,
            }
        );

        // Active-pixel threshold is strictly greater than 0.02.
        let threshold = vec![FACEFIX_BBOX_THRESH; 256 * 256 * 2];
        let err = plan_facefix_crop(&threshold, 2, 256, 256, 0.0, 32).unwrap_err();
        assert!(err.contains("no active pixels"), "{err}");
        let mut above = vec![0f32; 256 * 256 * 2];
        above[17 * 256 + 33] = 0.021;
        let plan = facefix_plan(&above, 2, 256, 256, 0.0);
        assert!(plan.active);
        assert!(plan.x <= 33 && plan.x + plan.w > 33);
        assert!(plan.y <= 17 && plan.y + plan.h > 17);

        // Union bbox across frames merges distant activity, growing the crop
        // to the full canvas dimensions.
        let (frames, h, w) = (5usize, 256usize, 320usize);
        let mut union = vec![0f32; frames * h * w];
        union[20 * w + 10] = 0.5;
        union[4 * h * w + 150 * w + 200] = 0.9;
        let plan = facefix_plan(&union, frames, h, w, 0.0);
        assert_eq!((plan.x, plan.y, plan.w, plan.h), (0, 0, 320, 256));
        // fit_mp_multiple(320,256,0.26,32) = 576x480.
        assert_eq!((plan.render_w, plan.render_h), (576, 480));

        // 4:1 aspect clamp: tall and wide bboxes.
        let mut tall = vec![0f32; 256 * 256];
        for y in 80..160 {
            for x in 100..108 {
                tall[y * 256 + x] = 1.0;
            }
        }
        let plan = facefix_plan(&tall, 1, 256, 256, 0.0);
        assert_eq!(
            (plan.x, plan.y, plan.w, plan.h),
            (72, 40, 64, 160),
            "tall crop"
        );
        assert_eq!((plan.render_w, plan.render_h), (320, 832));
        let mut wide = vec![0f32; 256 * 256];
        for y in 100..108 {
            for x in 80..160 {
                wide[y * 256 + x] = 1.0;
            }
        }
        let plan = facefix_plan(&wide, 1, 256, 256, 0.0);
        assert_eq!(
            (plan.x, plan.y, plan.w, plan.h),
            (40, 72, 160, 64),
            "wide crop"
        );
        assert_eq!((plan.render_w, plan.render_h), (832, 320));

        // Minimum side (64), 32 alignment and canvas edge clamping.
        let mut corner = vec![0f32; 96 * 128];
        corner[0] = 1.0;
        let plan = facefix_plan(&corner, 1, 96, 128, 0.0);
        assert_eq!(
            (plan.x, plan.y, plan.w, plan.h, plan.render_w, plan.render_h),
            (0, 0, 64, 64, 512, 512)
        );
        let mut bottom_right = vec![0f32; 96 * 128];
        bottom_right[(95 * 128) + 127] = 1.0;
        let plan = facefix_plan(&bottom_right, 1, 96, 128, 0.0);
        assert_eq!((plan.x, plan.y, plan.w, plan.h), (64, 32, 64, 64));

        // Large crops keep render == crop; explicit MP overrides the floor.
        let full = vec![1f32; 1024 * 1024];
        let plan = facefix_plan(&full, 1, 1024, 1024, 0.0);
        assert_eq!((plan.render_w, plan.render_h), (1024, 1024));
        let plan = facefix_plan(&full, 1, 1024, 1024, 0.5);
        assert_eq!((plan.render_w, plan.render_h), (736, 736));
        let plan = facefix_plan(&full, 1, 1024, 1024, FACEFIX_MIN_MP);
        assert_eq!((plan.render_w, plan.render_h), (512, 512));
        assert_eq!(fit_mp_multiple(64, 64, 0.26, 32).unwrap(), (512, 512));
        assert!(fit_mp_multiple(0, 64, 0.26, 32).is_err());
        assert!(fit_mp_multiple(64, 64, 0.0, 32).is_err());
        assert!(fit_mp_multiple(64, 64, 0.26, 0).is_err());

        // Validation errors match the reference contract.
        assert!(plan_facefix_crop(&full, 1, 1024, 1024, 0.0, 0).is_err());
        assert!(plan_facefix_crop(&full, 1, 1024, 1024, 0.0, 31).is_err());
        assert!(plan_facefix_crop(&full[..full.len() - 1], 1, 1024, 1024, 0.0, 32).is_err());
    }

    fn manual_plan(
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        render_w: usize,
        render_h: usize,
        full_w: usize,
        full_h: usize,
    ) -> CropPlan {
        CropPlan {
            x,
            y,
            w,
            h,
            render_w,
            render_h,
            full_w,
            full_h,
            active: true,
        }
    }

    #[test]
    fn facefix_crop_and_resize_rgb_and_mask_follow_plan() {
        // 64x64 frames split left/right with distinct colors per frame.
        let (frames, h, w) = (3usize, 64usize, 64usize);
        let mut rgb = vec![0u8; frames * h * w * 3];
        for f in 0..frames {
            for y in 0..h {
                for x in 0..w {
                    let off = ((f * h + y) * w + x) * 3;
                    let px = &mut rgb[off..off + 3];
                    if x < 32 {
                        px.copy_from_slice(&[10, 20, 30]);
                    } else {
                        let v = 150 + f as u8 * 10;
                        px.copy_from_slice(&[v, v + 20, v + 40]);
                    }
                }
            }
        }
        let plan = manual_plan(32, 0, 32, 64, 32, 64, 64, 64);
        let cropped = crop_and_resize_rgb(&rgb, frames, &plan).unwrap();
        assert_eq!(cropped.len(), frames * 32 * 64 * 3);
        for f in 0..frames {
            let v = 150 + f as u8 * 10;
            let expected = [v, v + 20, v + 40];
            for c in cropped[f * 32 * 64 * 3..(f + 1) * 32 * 64 * 3]
                .as_chunks::<3>()
                .0
            {
                assert_eq!(*c, expected, "frame {f}");
            }
        }
        // Downscaled Lanczos3 path preserves a constant sheet.
        let solid = vec![100u8; 64 * 64 * 3];
        let plan = manual_plan(0, 0, 64, 64, 32, 32, 64, 64);
        let scaled = crop_and_resize_rgb(&solid, 1, &plan).unwrap();
        assert_eq!(scaled.len(), 32 * 32 * 3);
        assert!(scaled.iter().all(|v| (99..=101).contains(v)));
        // Invalid sizes/plans are rejected.
        assert!(crop_and_resize_rgb(&rgb[..rgb.len() - 3], frames, &plan).is_err());
        let mut inactive = plan;
        inactive.active = false;
        assert!(crop_and_resize_rgb(&solid, 1, &inactive).is_err());
        let oob = manual_plan(40, 0, 32, 64, 32, 64, 64, 64);
        assert!(crop_and_resize_rgb(&solid, 1, &oob).is_err());

        // Mask crop preserves values when render == crop and bilinearly
        // resizes when upscaling/downscaling.
        let mut mask = vec![0f32; frames * h * w];
        for f in 0..frames {
            for y in 0..h {
                for x in 32..w {
                    mask[(f * h + y) * w + x] = 1.0;
                }
            }
        }
        let plan = manual_plan(32, 0, 32, 64, 32, 64, 64, 64);
        let crop_mask = crop_and_resize_mask(&mask, frames, &plan).unwrap();
        assert_eq!(crop_mask.len(), frames * 32 * 64);
        assert!(crop_mask.iter().all(|v| *v == 1.0));
        let up = manual_plan(32, 0, 32, 64, 64, 128, 64, 64);
        let up_mask = crop_and_resize_mask(&mask[..h * w], 1, &up).unwrap();
        assert_eq!(up_mask.len(), 64 * 128);
        assert!(up_mask.iter().all(|v| (*v - 1.0).abs() < 1e-6));
        let down = manual_plan(0, 0, 64, 64, 32, 32, 64, 64);
        let down_mask = crop_and_resize_mask(&mask[..h * w], 1, &down).unwrap();
        assert_eq!(down_mask.len(), 32 * 32);
        // Bilinear downscale: the output grid samples 2x+0.5, so the
        // left-half boundary lands between output columns 15 and 16.
        for y in 0..32 {
            for x in 0..32 {
                let expected = if x < 16 { 0.0 } else { 1.0 };
                assert!((down_mask[y * 32 + x] - expected).abs() < 1e-6, "x={x}");
            }
        }
        assert!(crop_and_resize_mask(&mask[..mask.len() - 1], 1, &plan).is_err());
    }

    #[test]
    fn facefix_paste_back_preserves_protected_pixels_and_matches_reference_blend() {
        let (h, w) = (64usize, 64usize);
        let orig: Vec<u8> = (0..h * w * 3).map(|i| (i % 251) as u8).collect();
        let gen = vec![200u8; h * w * 3];
        let mut mask = vec![0f32; h * w];
        for y in 0..h {
            for x in 32..w {
                mask[y * w + x] = 1.0;
            }
        }
        let identity = manual_plan(0, 0, 64, 64, 64, 64, 64, 64);

        // Explicit feather uses the mask directly and matches composite_frame.
        let pasted = paste_back_crop(&orig, &gen, &mask, 1, &identity, 1).unwrap();
        let mut expected = vec![0u8; orig.len()];
        composite_frame(&orig, &gen, &mask, h, w, 1, &mut expected).unwrap();
        assert_eq!(pasted, expected);
        for i in 0..h * w {
            if i % w < 32 {
                assert_eq!(&pasted[i * 3..i * 3 + 3], &orig[i * 3..i * 3 + 3]);
            } else {
                assert_eq!(&pasted[i * 3..i * 3 + 3], &[200, 200, 200]);
            }
        }

        // feather=0 uses the reference inward feather and still matches the
        // full composite frame for a full-canvas plan.
        let pasted = paste_back_crop(&orig, &gen, &mask, 1, &identity, 0).unwrap();
        let mut expected = vec![0u8; orig.len()];
        composite_frame(&orig, &gen, &mask, h, w, 0, &mut expected).unwrap();
        assert_eq!(pasted, expected);
        for i in 0..h * w {
            if i % w < 32 {
                assert_eq!(&pasted[i * 3..i * 3 + 3], &orig[i * 3..i * 3 + 3]);
            }
        }
        // Soft edge exists at the inward feather boundary.
        let soft_px = &pasted[3 * (8 * w + 32)..3 * (8 * w + 32) + 3];
        assert_ne!(soft_px, &[200, 200, 200]);
        assert_ne!(soft_px, &orig[3 * (8 * w + 32)..3 * (8 * w + 32) + 3]);

        // Interior crop with render 2x upscaling: border ramp fades the crop
        // edge, zero mask pixels stay protected, outside-crop is untouched.
        let plan = manual_plan(8, 8, 32, 32, 64, 64, 64, 64);
        let gen_crop = vec![200u8; 64 * 64 * 3];
        let mut crop_mask = vec![0f32; h * w];
        for y in 8..40 {
            for x in 8..40 {
                crop_mask[y * w + x] = 1.0;
            }
        }
        let pasted = paste_back_crop(&orig, &gen_crop, &crop_mask, 1, &plan, 1).unwrap();
        // Outside crop exact.
        for y in 0..h {
            for x in 0..w {
                let inside = (8..40).contains(&x) && (8..40).contains(&y);
                let px = &pasted[(y * w + x) * 3..(y * w + x) * 3 + 3];
                if !inside {
                    assert_eq!(px, &orig[(y * w + x) * 3..(y * w + x) * 3 + 3]);
                }
            }
        }
        // Reference border ramp for local (x,y) in the 32x32 crop:
        // x0=8>0 -> (x+1)/8; x0+w=40<64 -> (32-x)/8; same for y.
        for &(lx, ly) in &[(0usize, 0usize), (1, 1), (7, 7), (15, 15), (31, 31)] {
            let fx = lx + 8;
            let fy = ly + 8;
            let rx = ((lx + 1) as f32 / 8.).min((32 - lx) as f32 / 8.);
            let ry = ((ly + 1) as f32 / 8.).min((32 - ly) as f32 / 8.);
            let a = rx.min(ry).clamp(0.0, 1.0);
            let fi = (fy * w + fx) * 3;
            let expected = blend_u8(orig[fi], 200, a);
            assert_eq!(pasted[fi], expected, "local {lx},{ly} alpha {a}");
            assert_eq!(pasted[fi + 1], blend_u8(orig[fi + 1], 200, a));
            assert_eq!(pasted[fi + 2], blend_u8(orig[fi + 2], 200, a));
        }
        // Pixel with ramp 1 (local 7,7 is alpha 1? x=7 -> min(8/8,25/8)=1;
        // y same -> fully generated).
        let fi = ((8 + 7) * w + 8 + 7) * 3;
        assert_eq!(&pasted[fi..fi + 3], &[200, 200, 200]);
        // Mask-zero pixels inside the crop stay protected.
        for y in 8..40 {
            for x in 8..24 {
                crop_mask[y * w + x] = 0.0;
            }
        }
        let protected = paste_back_crop(&orig, &gen_crop, &crop_mask, 1, &plan, 1).unwrap();
        for y in 8..40 {
            for x in 8..40 {
                let px = &protected[(y * w + x) * 3..(y * w + x) * 3 + 3];
                if x < 24 {
                    assert_eq!(px, &orig[(y * w + x) * 3..(y * w + x) * 3 + 3]);
                }
            }
        }

        // Multi-frame paste and FacefixComposite::apply_frame agree.
        let frames = 2usize;
        let orig_frames: Vec<u8> = orig
            .iter()
            .copied()
            .chain(orig.iter().map(|v| v.wrapping_add(7)))
            .collect();
        let gen_frames: Vec<u8> = std::iter::repeat_n(200u8, 64 * 64 * 3)
            .chain(std::iter::repeat_n(90u8, 64 * 64 * 3))
            .collect();
        let mask_frames: Vec<f32> = mask.iter().chain(mask.iter()).copied().collect();
        let pasted_multi = paste_back_crop(
            &orig_frames,
            &gen_frames,
            &mask_frames,
            frames,
            &identity,
            1,
        )
        .unwrap();
        let composite = FacefixComposite::new(
            orig_frames.clone(),
            mask_frames.clone(),
            frames,
            identity,
            1,
        )
        .unwrap();
        assert_eq!(composite.output_size(), (64, 64));
        let mut frame_out = vec![0u8; 64 * 64 * 3];
        composite
            .apply_frame(0, &gen_frames[..64 * 64 * 3], &mut frame_out)
            .unwrap();
        assert_eq!(&pasted_multi[..64 * 64 * 3], &frame_out[..], "frame 0");
        composite
            .apply_frame(1, &gen_frames[64 * 64 * 3..], &mut frame_out)
            .unwrap();
        assert_eq!(&pasted_multi[64 * 64 * 3..], &frame_out[..], "frame 1");
        assert!(composite
            .apply_frame(2, &gen_frames[..64 * 64 * 3], &mut frame_out)
            .is_err());
        // Size checks reject malformed inputs.
        assert!(paste_back_crop(
            &orig_frames[..orig_frames.len() - 3],
            &gen_frames,
            &mask_frames,
            frames,
            &identity,
            1
        )
        .is_err());
        assert!(FacefixComposite::new(vec![0u8; 4], vec![0f32; 4], 1, identity, 1).is_err());
    }
}
