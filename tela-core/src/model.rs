//! The MiniMax-H3 image model wrapper: packing, position grid, final layer, sampling.
//!
//! Follows `MiniMaxH3ImageModel._forward` (ComfyUI) and tela's `evaluate`:
//!
//! ```text
//! pack  = [text tokens | video patch tokens]          # one latent frame
//! h     = concat(condition_proj(text), video_patch_proj(patchify(latent)))
//! pos   = text rows at (i,0,0); video rows at (t_grid, y, x) from the 2-D frame grid
//! blocks: 50 x dit_block_forward  (mod row = t_index*3 + SEG_TAG[kind])
//! final : rmsnorm(video rows, final_norm) * (1+scale) + shift, then the PDD head bank
//! out   : -unpatchify(velocity)      (the model's velocity is negated)
//! ```
//!
//! The PDD head bank: `video_out` is `[6 * 96, 5376]`. Row block 0 is a full head, blocks
//! 1..5 are offsets from it, and a sampling step spanning grid intervals `[start, stop)`
//! uses the dt-weighted mean of the offsets it spans.

pub const LATENT_CHANNELS: usize = 24;
pub const PATCH_T: usize = 1;
pub const PATCH_H: usize = 2;
pub const PATCH_W: usize = 2;
/// `24 * 1 * 2 * 2`.
pub const VIDEO_PATCH_DIM: usize = LATENT_CHANNELS * PATCH_T * PATCH_H * PATCH_W;
/// 3x3 latent positions padded with the RoPE scale tela uses.
pub const POS_SCALE: f32 = 32.0;

/// `[3]` positions per row, text first at `(i, 0, 0)` then the video grid.
pub fn pack_positions(text_len: usize, h_lat: usize, w_lat: usize) -> Vec<[f32; 3]> {
    let mut pos = Vec::with_capacity(text_len + (h_lat / PATCH_H) * (w_lat / PATCH_W));
    for i in 0..text_len {
        pos.push([i as f32, 0.0, 0.0]);
    }
    // The target frame's time axis starts after the text span (`cursor = text_len`), not at 0:
    // `_video_t_grid(1, cursor)` returns exactly `cursor`.
    let t_origin = text_len as f32;
    let (gy, gx) = frame_grid(h_lat, w_lat);
    for y in &gy {
        for x in &gx {
            pos.push([t_origin, *y as f32, *x as f32]);
        }
    }
    pos
}

/// Per-axis coordinates over the patch grid, matching `_axis_from_sqrt_area`.
fn axis_from_sqrt_area(dim: usize, patch: usize, sqrt_area: f64) -> Vec<f64> {
    let ratio = dim as f64 / sqrt_area;
    let n = dim / patch;
    (0..n)
        .map(|i| (i as f64 * (ratio / n as f64) + (1.0 - ratio) / 2.0) * POS_SCALE as f64)
        .collect()
}

/// `(y coords, x coords)` of the frame grid.
pub fn frame_grid(h_lat: usize, w_lat: usize) -> (Vec<f64>, Vec<f64>) {
    let area = ((h_lat * w_lat) as f64).sqrt();
    (
        axis_from_sqrt_area(h_lat, PATCH_H, area),
        axis_from_sqrt_area(w_lat, PATCH_W, area),
    )
}

/// `[1, 24, 1, h_lat, w_lat]` -> `[num_patches, 96]`, matching `patchify_video`.
pub fn patchify(latent: &[f32], h_lat: usize, w_lat: usize) -> Vec<f32> {
    let (ph, pw) = (h_lat / PATCH_H, w_lat / PATCH_W);
    let mut out = vec![0.0f32; ph * pw * VIDEO_PATCH_DIM];
    for py in 0..ph {
        for px in 0..pw {
            let row = py * pw + px;
            let mut off = 0;
            for c in 0..LATENT_CHANNELS {
                for dy in 0..PATCH_H {
                    for dx in 0..PATCH_W {
                        let y = py * PATCH_H + dy;
                        let x = px * PATCH_W + dx;
                        out[row * VIDEO_PATCH_DIM + off] =
                            latent[c * h_lat * w_lat + y * w_lat + x];
                        off += 1;
                    }
                }
            }
        }
    }
    out
}

/// `[24, T, h_lat, w_lat]` -> `[T * (h_lat/2) * (w_lat/2), 96]`, matching
/// the reference `pack::patchify` for multi-frame latents.
pub fn patchify_video(latent: &[f32], t: usize, h_lat: usize, w_lat: usize) -> Vec<f32> {
    let (ph, pw) = (h_lat / PATCH_H, w_lat / PATCH_W);
    let mut out = vec![0.0f32; t * ph * pw * VIDEO_PATCH_DIM];
    let plane = h_lat * w_lat;
    let frame_stride = t * plane;
    for c in 0..LATENT_CHANNELS {
        for k in 0..t {
            let frame = c * frame_stride + k * plane;
            for y in 0..h_lat {
                for x in 0..w_lat {
                    let row = (k * ph + y / PATCH_H) * pw + x / PATCH_W;
                    let off = c * PATCH_H * PATCH_W + (y % PATCH_H) * PATCH_W + x % PATCH_W;
                    out[row * VIDEO_PATCH_DIM + off] = latent[frame + y * w_lat + x];
                }
            }
        }
    }
    out
}

/// Inverse of [`patchify_video`]: patch rows -> `[24, T, h_lat, w_lat]`.
pub fn unpatchify_video(rows: &[f32], t: usize, h_lat: usize, w_lat: usize) -> Vec<f32> {
    let (ph, pw) = (h_lat / PATCH_H, w_lat / PATCH_W);
    let mut out = vec![0.0f32; LATENT_CHANNELS * t * h_lat * w_lat];
    let plane = h_lat * w_lat;
    let frame_stride = t * plane;
    for c in 0..LATENT_CHANNELS {
        for k in 0..t {
            let frame = c * frame_stride + k * plane;
            for y in 0..h_lat {
                for x in 0..w_lat {
                    let row = (k * ph + y / PATCH_H) * pw + x / PATCH_W;
                    let off = c * PATCH_H * PATCH_W + (y % PATCH_H) * PATCH_W + x % PATCH_W;
                    out[frame + y * w_lat + x] = rows[row * VIDEO_PATCH_DIM + off];
                }
            }
        }
    }
    out
}

/// Inverse of [`patchify`] over the first `LATENT_CHANNELS` of each 96-wide row.
pub fn unpatchify(rows: &[f32], h_lat: usize, w_lat: usize) -> Vec<f32> {
    let (ph, pw) = (h_lat / PATCH_H, w_lat / PATCH_W);
    let mut out = vec![0.0f32; LATENT_CHANNELS * h_lat * w_lat];
    for py in 0..ph {
        for px in 0..pw {
            let row = py * pw + px;
            let mut off = 0;
            for c in 0..LATENT_CHANNELS {
                for dy in 0..PATCH_H {
                    for dx in 0..PATCH_W {
                        let y = py * PATCH_H + dy;
                        let x = px * PATCH_W + dx;
                        out[c * h_lat * w_lat + y * w_lat + x] =
                            rows[row * VIDEO_PATCH_DIM + off];
                        off += 1;
                    }
                }
            }
        }
    }
    out
}

/// Effective PDD head for one sampling step.
///
/// Returns, for each of the `pdd_steps` head blocks, the weight with which it contributes.
/// `head0 + sum_k w_k * head_k` is the fused head.
pub fn pdd_head_weights(grid: &[f32], start: usize, stop: usize) -> Vec<f32> {
    let n = grid.len() - 1;
    let start = start.min(n - 1);
    let stop = stop.max(start + 1).min(n);
    let dt: Vec<f32> = (start..stop).map(|k| grid[k] - grid[k + 1]).collect();
    let total: f32 = dt.iter().sum();
    // Weights are placed at their absolute head index; index 0 stays 0 (head 0 is the base).
    let mut w = vec![0.0f32; n];
    if total != 0.0 {
        for (i, k) in (start..stop).enumerate() {
            if k >= 1 {
                w[k] = dt[i] / total;
            }
        }
    }
    w
}

/// Fuse the `[pdd_steps, out, in]` head bank into a single `[out, in]` weight and bias.
pub fn fuse_pdd_head(
    w: &[f32],
    b: &[f32],
    pdd_steps: usize,
    out_dim: usize,
    in_dim: usize,
    weights: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let mut fw = w[..out_dim * in_dim].to_vec();
    let mut fb = b[..out_dim].to_vec();
    for k in 1..pdd_steps {
        let wk = weights[k];
        if wk == 0.0 {
            continue;
        }
        let base = k * out_dim * in_dim;
        for i in 0..out_dim * in_dim {
            fw[i] += wk * w[base + i];
        }
        let bbase = k * out_dim;
        for i in 0..out_dim {
            fb[i] += wk * b[bbase + i];
        }
    }
    (fw, fb)
}

/// `simple_sigmas` from tela-rocm/sampler.py (ComfyUI's `simple` scheduler).
pub fn simple_sigmas(steps: usize, shift: f64, multiplier: usize) -> Vec<f32> {
    let u: Vec<f64> = (1..=multiplier).map(|i| i as f64 / multiplier as f64).collect();
    let sig: Vec<f64> = u.iter().map(|&u| shift * u / (1.0 + (shift - 1.0) * u)).collect();
    let ss = sig.len() as f64 / steps as f64;
    let mut out: Vec<f32> = (0..steps)
        .map(|x| sig[sig.len() - 1 - (x as f64 * ss) as usize] as f32)
        .collect();
    out.push(0.0);
    out
}

/// One `res_multistep` update, in the denoised (x0) form.
///
/// `denoised` is the model's x0 prediction. Returns the next latent.
pub fn res_multistep_step(
    x: &[f32],
    denoised: &[f32],
    sigma: f32,
    sigma_next: f32,
    old: Option<(&[f32], f32, f32)>, // (old denoised, old sigma down, t_prev)
) -> Vec<f32> {
    let n = x.len();
    let mut out = vec![0.0f32; n];
    match old {
        None => {
            let dt = sigma_next - sigma;
            for i in 0..n {
                out[i] = x[i] + (x[i] - denoised[i]) / sigma * dt;
            }
        }
        Some((old_d, old_sigma_down, t_prev_sigma)) => {
            let t = -sigma.ln();
            let t_old = -old_sigma_down.ln();
            let t_next = -sigma_next.ln();
            let h = t_next - t;
            let c2 = (-t_prev_sigma.ln() - t_old) / h;
            // _phi1(t) = expm1(t)/t evaluated at t = -h, exactly like the reference.
            let phi1 = ((-h).exp() - 1.0) / -h;
            let phi2 = (phi1 - 1.0) / -h;
            let b1 = phi1 - phi2 / c2;
            let b2 = phi2 / c2;
            let decay = (-h).exp();
            for i in 0..n {
                out[i] = decay * x[i] + h * (b1 * denoised[i] + b2 * old_d[i]);
            }
        }
    }
    out
}



