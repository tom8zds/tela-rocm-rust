//! CPU reference math for RelayVSR kernels and host-side numerical baselines.
//!
//! These functions mirror the semantics of the CUDA reference in
//! `reference/tela/native/src/models/relayvsr/` but keep values in f32 with explicit
//! bf16 rounding. They back host unit tests and are not used as the inference path.

use crate::norm::to_bf16;

pub fn bf16(x: f32) -> f32 {
    to_bf16(x)
}

pub fn bf16_u16(x: f32) -> u16 {
    (to_bf16(x).to_bits() >> 16) as u16
}

pub fn u16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

pub fn silu_bf16(x: f32) -> f32 {
    bf16(x / (1.0 + (-x).exp()))
}

pub fn gelu_tanh(x: f32) -> f32 {
    const K: f32 = 0.7978845608028654;
    0.5 * x * (1.0 + (K * (x + 0.044715 * x * x * x)).tanh())
}

pub fn gelu_tanh_bf16(x: f32) -> f32 {
    bf16(gelu_tanh(x))
}

pub fn swiglu_bf16(gate: f32, up: f32) -> f32 {
    bf16((gate / (1.0 + (-gate).exp())) * up)
}

/// RMSNorm + SiLU with bf16-rounded output, matching `rms_norm_silu_kernel`.
pub fn rms_norm_silu_row(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let cols = x.len();
    assert_eq!(weight.len(), cols);
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0f32 / (ss / cols as f32 + eps).sqrt();
    (0..cols)
        .map(|c| silu_bf16(x[c] * inv * weight[c]))
        .collect()
}

/// AdaNorm with `center_mean = true`, `weight = None`, f32 shift/scale, bf16 output.
pub fn ada_norm_center_mean_row(x: &[f32], shift: &[f32], scale: &[f32], eps: f32) -> Vec<f32> {
    let cols = x.len();
    assert_eq!(shift.len(), cols);
    assert_eq!(scale.len(), cols);
    let mean: f32 = x.iter().sum::<f32>() / cols as f32;
    let ss: f32 = x.iter().map(|&v| (v - mean) * (v - mean)).sum();
    let inv = 1.0f32 / (ss / cols as f32 + eps).sqrt();
    (0..cols)
        .map(|c| bf16((x[c] - mean) * inv * (1.0 + scale[c]) + shift[c]))
        .collect()
}

/// LayerNorm with bf16 weight/bias (stored as f32 values), bf16 output.
pub fn layer_norm_row(x: &[f32], weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let cols = x.len();
    assert_eq!(weight.len(), cols);
    assert_eq!(bias.len(), cols);
    let mean: f32 = x.iter().sum::<f32>() / cols as f32;
    let ss: f32 = x.iter().map(|&v| (v - mean) * (v - mean)).sum();
    let inv = 1.0f32 / (ss / cols as f32 + eps).sqrt();
    (0..cols)
        .map(|c| bf16(((x[c] - mean) * inv) * weight[c] + bias[c]))
        .collect()
}

/// RMSNorm (no mean centering), bf16 output.
pub fn rms_norm_row(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let cols = x.len();
    assert_eq!(weight.len(), cols);
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0f32 / (ss / cols as f32 + eps).sqrt();
    (0..cols).map(|c| bf16(x[c] * inv * weight[c])).collect()
}

/// `rms_norm_add_embed`: norm result rounded to bf16, then embed added and rounded.
pub fn rms_norm_add_embed_row(
    x: &[f32],
    weight: &[f32],
    embed: Option<&[f32]>,
    eps: f32,
) -> Vec<f32> {
    let cols = x.len();
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0f32 / (ss / cols as f32 + eps).sqrt();
    (0..cols)
        .map(|c| {
            let y = bf16(x[c] * inv * weight[c]);
            match embed {
                Some(e) => bf16(y + e[c]),
                None => y,
            }
        })
        .collect()
}

/// `full_rmsnorm_rope_hd128` on a row of `dim` values with optional rope rows.
/// `rope` is `[rows][64]` pairs; when `None` no rotation is applied.
pub fn full_rmsnorm_rope_row(x: &mut [f32], weight: &[f32], rope: Option<&[[f32; 2]]>, eps: f32) {
    let dim = x.len();
    assert_eq!(weight.len(), dim);
    assert!(dim > 0 && dim % 2 == 0);
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0f32 / (ss / dim as f32 + eps).sqrt();
    let pairs = dim / 2;
    let rope_row = rope.map(|r| {
        assert_eq!(r.len(), 64);
        r
    });
    for p in 0..pairs {
        let y0 = x[2 * p] * inv * weight[2 * p];
        let y1 = x[2 * p + 1] * inv * weight[2 * p + 1];
        let (r0, r1) = match rope_row {
            Some(r) => {
                let cs = r[p & 63];
                (y0 * cs[0] - y1 * cs[1], y0 * cs[1] + y1 * cs[0])
            }
            None => (y0, y1),
        };
        x[2 * p] = bf16(r0);
        x[2 * p + 1] = bf16(r1);
    }
}

/// QKV split + Q/K RoPE + K/V per-head RMSNorm (`head_dim = 64`).
/// Input row is `[q_heads*64 + kv_heads*64 + kv_heads*64]`.
pub fn qkv_rope_norm_hd64_row(
    qkv: &[f32],
    key_norm: &[f32],
    val_norm: &[f32],
    rope_row: &[[f32; 2]],
    q_heads: usize,
    kv_heads: usize,
    eps: f32,
    k_raw_out: Option<&mut Vec<f32>>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    assert_eq!(rope_row.len(), 32);
    assert_eq!(key_norm.len(), 64);
    assert_eq!(val_norm.len(), 64);
    let q_dim = q_heads * 64;
    let kv_dim = kv_heads * 64;
    assert_eq!(qkv.len(), q_dim + 2 * kv_dim);
    let mut q_out = vec![0.0f32; q_dim];
    for h in 0..q_heads {
        for p in 0..32 {
            let a = qkv[h * 64 + 2 * p];
            let b = qkv[h * 64 + 2 * p + 1];
            let cs = rope_row[p];
            q_out[h * 64 + 2 * p] = bf16(a * cs[0] - b * cs[1]);
            q_out[h * 64 + 2 * p + 1] = bf16(a * cs[1] + b * cs[0]);
        }
    }
    let mut k_raw = vec![0.0f32; kv_dim];
    let mut k_rot = vec![0.0f32; kv_dim];
    let mut v_out = vec![0.0f32; kv_dim];
    for h in 0..kv_heads {
        let k_base = q_dim + h * 64;
        let v_base = q_dim + kv_dim + h * 64;
        let ss_k: f32 = (0..64).map(|i| qkv[k_base + i] * qkv[k_base + i]).sum();
        let inv_k = 1.0f32 / (ss_k / 64.0 + eps).sqrt();
        let ss_v: f32 = (0..64).map(|i| qkv[v_base + i] * qkv[v_base + i]).sum();
        let inv_v = 1.0f32 / (ss_v / 64.0 + eps).sqrt();
        for p in 0..32 {
            let i0 = h * 64 + 2 * p;
            let i1 = i0 + 1;
            let kn0 = bf16(qkv[k_base + 2 * p] * inv_k * key_norm[2 * p]);
            let kn1 = bf16(qkv[k_base + 2 * p + 1] * inv_k * key_norm[2 * p + 1]);
            k_raw[i0] = kn0;
            k_raw[i1] = kn1;
            let cs = rope_row[p];
            k_rot[i0] = bf16(kn0 * cs[0] - kn1 * cs[1]);
            k_rot[i1] = bf16(kn0 * cs[1] + kn1 * cs[0]);
            v_out[i0] = bf16(qkv[v_base + 2 * p] * inv_v * val_norm[2 * p]);
            v_out[i1] = bf16(qkv[v_base + 2 * p + 1] * inv_v * val_norm[2 * p + 1]);
        }
    }
    if let Some(dst) = k_raw_out {
        dst.clear();
        dst.extend_from_slice(&k_raw);
    }
    (q_out, k_rot, v_out)
}

pub fn apply_rope_hd64_row(src: &[[f32; 2]], rope_row: &[[f32; 2]]) -> Vec<[f32; 2]> {
    assert_eq!(src.len(), rope_row.len());
    src.iter()
        .zip(rope_row)
        .map(|(&v, &cs)| {
            [
                bf16(v[0] * cs[0] - v[1] * cs[1]),
                bf16(v[0] * cs[1] + v[1] * cs[0]),
            ]
        })
        .collect()
}

/// Explicit window2d attention for one query frame (`t_q = 1`), CPU reference.
/// `q` is `[H*W][q_heads*D]`; each plane is `[H*W][kv_heads*D]`.
pub fn window2d_attend_explicit(
    q: &[f32],
    planes: &[(&[f32], &[f32], i32, i32)],
    height: usize,
    width: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    clamp: bool,
) -> Vec<f32> {
    let d = head_dim as f32;
    let scale = 1.0 / d.sqrt();
    let q_stride = q_heads * head_dim;
    let kv_stride = kv_heads * head_dim;
    assert_eq!(q.len(), height * width * q_stride);
    let mut out = vec![0.0f32; q.len()];
    let gqa = q_heads / kv_heads;
    for qy in 0..height {
        for qx in 0..width {
            for qh in 0..q_heads {
                let kvh = qh / gqa;
                let qrow = &q[(qy * width + qx) * q_stride + qh * head_dim..][..head_dim];
                let mut keys: Vec<(&[f32], &[f32])> = Vec::new();
                for (k_plane, v_plane, win_h, win_w) in planes {
                    assert_eq!(k_plane.len(), height * width * kv_stride);
                    assert_eq!(v_plane.len(), height * width * kv_stride);
                    let (yl, ys) =
                        super::schedule::window1d_bounds(qy as i32, height as i32, *win_h, clamp);
                    let (xl, xs) =
                        super::schedule::window1d_bounds(qx as i32, width as i32, *win_w, clamp);
                    for ky in yl..yl + ys {
                        for kx in xl..xl + xs {
                            let idx =
                                (ky as usize * width + kx as usize) * kv_stride + kvh * head_dim;
                            keys.push((
                                &k_plane[idx..idx + head_dim],
                                &v_plane[idx..idx + head_dim],
                            ));
                        }
                    }
                }
                let mut logits: Vec<f32> = keys
                    .iter()
                    .map(|(k, _)| {
                        let dot: f32 = qrow.iter().zip(*k).map(|(a, b)| a * b).sum();
                        dot * scale
                    })
                    .collect();
                let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for l in &mut logits {
                    *l = (*l - m).exp();
                    sum += *l;
                }
                let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                let dst = &mut out[(qy * width + qx) * q_stride + qh * head_dim..][..head_dim];
                for (w, (_, v)) in logits.iter().zip(keys.iter()) {
                    let p = *w * inv;
                    for i in 0..head_dim {
                        dst[i] += p * v[i];
                    }
                }
                for v in dst.iter_mut() {
                    *v = bf16(*v);
                }
            }
        }
    }
    out
}

/// Dense full cross-attention `out[m, q_heads*D] = softmax(q k^T / sqrt(D)) v`.
pub fn full_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rows: usize,
    kv_rows: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let q_stride = q_heads * head_dim;
    let kv_stride = kv_heads * head_dim;
    assert_eq!(q.len(), rows * q_stride);
    assert_eq!(k.len(), kv_rows * kv_stride);
    assert_eq!(v.len(), kv_rows * kv_stride);
    let gqa = q_heads / kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; rows * q_stride];
    for r in 0..rows {
        for h in 0..q_heads {
            let kvh = h / gqa;
            let qrow = &q[r * q_stride + h * head_dim..][..head_dim];
            let mut logits = Vec::with_capacity(kv_rows);
            for j in 0..kv_rows {
                let krow = &k[j * kv_stride + kvh * head_dim..][..head_dim];
                let dot: f32 = qrow.iter().zip(krow).map(|(a, b)| a * b).sum();
                logits.push(dot * scale);
            }
            let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for l in &mut logits {
                *l = (*l - m).exp();
                sum += *l;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            let dst = &mut out[r * q_stride + h * head_dim..][..head_dim];
            for (j, w) in logits.iter().enumerate() {
                let p = *w * inv;
                let vrow = &v[j * kv_stride + kvh * head_dim..][..head_dim];
                for i in 0..head_dim {
                    dst[i] += p * vrow[i];
                }
            }
            for x in dst.iter_mut() {
                *x = bf16(*x);
            }
        }
    }
    out
}

/// `u8_to_lq` row layout: `[frames][h_lat][w_lat][3*unshuffle*unshuffle]`.
pub fn u8_to_lq(
    rgb_u8: &[u8],
    frames: usize,
    h_in: usize,
    w_in: usize,
    h_lat: usize,
    w_lat: usize,
    upscale_factor: i32,
) -> Result<Vec<f32>, String> {
    if upscale_factor != 2 && upscale_factor != 4 {
        return Err(format!(
            "u8_to_lq: unsupported upscale_factor {upscale_factor}"
        ));
    }
    if rgb_u8.len() != frames * h_in * w_in * 3 {
        return Err("u8_to_lq: rgb buffer size mismatch".into());
    }
    let unshuffle = (4 * upscale_factor) as usize;
    let upsample = (upscale_factor * upscale_factor / 4) as usize;
    let cols = 3 * unshuffle * unshuffle;
    let mut out = vec![0.0f32; frames * h_lat * w_lat * cols];
    for f in 0..frames {
        let plane = &rgb_u8[f * h_in * w_in * 3..][..h_in * w_in * 3];
        for ly in 0..h_lat {
            for lx in 0..w_lat {
                let row = (f * h_lat + ly) * w_lat + lx;
                for c in 0..3 {
                    for dy in 0..unshuffle {
                        for dx in 0..unshuffle {
                            let val = if upsample == 1 {
                                let sy = (ly * unshuffle + dy).min(h_in - 1);
                                let sx = (lx * unshuffle + dx).min(w_in - 1);
                                plane[(sy * w_in + sx) * 3 + c] as f32
                            } else {
                                let fy = (ly * unshuffle + dy) as f32 + 0.5;
                                let fx = (lx * unshuffle + dx) as f32 + 0.5;
                                let fy = fy / upsample as f32 - 0.5;
                                let fx = fx / upsample as f32 - 0.5;
                                let y0f = fy.floor();
                                let x0f = fx.floor();
                                let wy = fy - y0f;
                                let wx = fx - x0f;
                                let y0 = (y0f as i32).clamp(0, h_in as i32 - 1) as usize;
                                let y1 = (y0f as i32 + 1).clamp(0, h_in as i32 - 1) as usize;
                                let x0 = (x0f as i32).clamp(0, w_in as i32 - 1) as usize;
                                let x1 = (x0f as i32 + 1).clamp(0, w_in as i32 - 1) as usize;
                                let v00 = plane[(y0 * w_in + x0) * 3 + c] as f32;
                                let v01 = plane[(y0 * w_in + x1) * 3 + c] as f32;
                                let v10 = plane[(y1 * w_in + x0) * 3 + c] as f32;
                                let v11 = plane[(y1 * w_in + x1) * 3 + c] as f32;
                                let top = v00 + (v01 - v00) * wx;
                                let bot = v10 + (v11 - v10) * wx;
                                top + (bot - top) * wy
                            };
                            let norm = val * (2.0 / 255.0) - 1.0;
                            let col = c * unshuffle * unshuffle + dy * unshuffle + dx;
                            out[row * cols + col] = bf16(norm);
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Replicate-pad low-resolution RGB frame into `[h_lq, w_lq, 3]` bf16 values in [-1, 1].
pub fn u8_to_lr_padded(
    rgb_u8: &[u8],
    h_in: usize,
    w_in: usize,
    h_lq: usize,
    w_lq: usize,
) -> Result<Vec<f32>, String> {
    if h_lq < h_in || w_lq < w_in {
        return Err("u8_to_lr_padded: padded size smaller than input".into());
    }
    if rgb_u8.len() != h_in * w_in * 3 {
        return Err("u8_to_lr_padded: rgb buffer size mismatch".into());
    }
    let mut out = vec![0.0f32; h_lq * w_lq * 3];
    for y in 0..h_lq {
        let sy = y.min(h_in - 1);
        for x in 0..w_lq {
            let sx = x.min(w_in - 1);
            for c in 0..3 {
                let px = rgb_u8[(sy * w_in + sx) * 3 + c] as f32;
                out[(y * w_lq + x) * 3 + c] = bf16(px * (2.0 / 255.0) - 1.0);
            }
        }
    }
    Ok(out)
}

/// im2col for a single-frame 3x3 conv with stride/padding, output `[rows, 9*c_in]`
/// where rows are `[oh][ow]` and columns are `[tap(c_in*kh*w? )]` matching OHWI
/// weight layout `[co][kh][kw][ci]` flattened as `(kh*3+kw)*c_in + ci`.
pub fn im2col_2d(
    x: &[f32],
    h_in: usize,
    w_in: usize,
    c_in: usize,
    stride: usize,
    pad: i32,
    h_out: usize,
    w_out: usize,
    row_start: usize,
    row_count: usize,
) -> Vec<f32> {
    assert_eq!(x.len(), h_in * w_in * c_in);
    let cols = 9 * c_in;
    let row_end = (row_start + row_count).min(h_out * w_out);
    let mut out = vec![0.0f32; (row_end - row_start) * cols];
    for r in row_start..row_end {
        let oh = (r / w_out) as i32;
        let ow = (r % w_out) as i32;
        let dst = &mut out[(r - row_start) * cols..][..cols];
        for kh in 0..3i32 {
            for kw in 0..3i32 {
                let ih = oh * stride as i32 + kh - pad;
                let iw = ow * stride as i32 + kw - pad;
                let tap = (kh * 3 + kw) as usize;
                let dst_col = &mut dst[tap * c_in..][..c_in];
                if ih >= 0 && ih < h_in as i32 && iw >= 0 && iw < w_in as i32 {
                    let src = &x[((ih as usize) * w_in + iw as usize) * c_in..][..c_in];
                    dst_col.copy_from_slice(src);
                }
            }
        }
    }
    out
}

/// GELU-tanh applied with bf16 rounding input/output (in-place reference semantics).
pub fn gelu_tanh_bf16_slice(xs: &mut [f32]) {
    for x in xs {
        *x = gelu_tanh_bf16(*x);
    }
}

pub fn silu_bf16_slice(xs: &mut [f32]) {
    for x in xs {
        *x = silu_bf16(*x);
    }
}

/// In-place SwiGLU over a `[rows, 2*hidden]` slice: writes the first half with the
/// activated result; callers use the leading half.
pub fn swiglu_bf16_slice(x: &mut [f32]) {
    let half = x.len() / 2;
    for r in 0..half {
        let g = x[r];
        let u = x[half + r];
        x[r] = swiglu_bf16(g, u);
    }
}

// ---------------------------------------------------------------------------
// ConvRot INT8 math
// ---------------------------------------------------------------------------

#[inline]
fn h4(a: &mut [f32], scale: f32) {
    let k = a.len();
    let s = (a[0] + a[1]) + (a[2] + a[3]);
    let r0 = (s - 2.0 * a[3]) * scale;
    let r1 = (s - 2.0 * a[2]) * scale;
    let r2 = (s - 2.0 * a[1]) * scale;
    let r3 = (s - 2.0 * a[0]) * scale;
    let (a3, a2, a1, a0) = (a[3], a[2], a[1], a[0]);
    let _ = (a3, a2, a1, a0);
    let _ = k;
    a[0] = r0;
    a[1] = r1;
    a[2] = r2;
    a[3] = r3;
}

/// In-place 256-wide ConvRot rotation in f32, same operation order as
/// `convrot_256_inplace` (four Kronecker H4 layers, last scaled by 1/16).
pub fn rotate_convrot_256_inplace(x: &mut [f32]) {
    assert_eq!(x.len() % 256, 0);
    for base in (0..x.len()).step_by(256) {
        let b = &mut x[base..base + 256];
        for i in 0..64 {
            let idx = [i, i + 64, i + 128, i + 192];
            let vals = [b[idx[0]], b[idx[1]], b[idx[2]], b[idx[3]]];
            let mut t = vals;
            h4(&mut t, 1.0);
            for k in 0..4 {
                b[idx[k]] = t[k];
            }
        }
        for j in (0..256).step_by(64) {
            for i in 0..16 {
                let idx = [j + i, j + i + 16, j + i + 32, j + i + 48];
                let vals = [b[idx[0]], b[idx[1]], b[idx[2]], b[idx[3]]];
                let mut t = vals;
                h4(&mut t, 1.0);
                for k in 0..4 {
                    b[idx[k]] = t[k];
                }
            }
        }
        for j in (0..256).step_by(16) {
            for i in 0..4 {
                let idx = [j + i, j + i + 4, j + i + 8, j + i + 12];
                let vals = [b[idx[0]], b[idx[1]], b[idx[2]], b[idx[3]]];
                let mut t = vals;
                h4(&mut t, 1.0);
                for k in 0..4 {
                    b[idx[k]] = t[k];
                }
            }
        }
        for j in (0..256).step_by(4) {
            let mut t = [b[j], b[j + 1], b[j + 2], b[j + 3]];
            h4(&mut t, 0.0625);
            b[j..j + 4].copy_from_slice(&t);
        }
    }
}

/// Rotate + per-row symmetric int8 quantization, matching the int8 activation path:
/// `scale = max(peak, 1e-30) / 127`, codes = round-to-nearest-even(v * (127/peak)).
pub fn quantize_convrot_row(x: &[f32]) -> Result<(Vec<i8>, f32), String> {
    if x.is_empty() || x.len() % 256 != 0 {
        return Err("quantize_convrot_row: cols must be positive and divisible by 256".into());
    }
    let mut r = x.to_vec();
    rotate_convrot_256_inplace(&mut r);
    let peak = r.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    let top = peak.max(1e-30f32);
    let scale = top / 127.0f32;
    let inv = 127.0f32 / top;
    let q = r
        .iter()
        .map(|&v| (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8)
        .collect();
    Ok((q, scale))
}

/// BF16 linear epilogue mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Epilogue {
    Write,
    /// Flash VAE residual: `y = bf16(acc + bias + old)`.
    AddResidual,
    /// DiT gated residual: `delta = bf16(acc + bias); y = bf16(delta * gate + old)`.
    GateAdd,
}

/// BF16 linear CPU reference: `[m, k] @ [n, k]^T + bias`, f32 accumulate.
pub fn bf16_linear(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    epilogue: Epilogue,
    gate: Option<&[f32]>,
    residual: Option<&[f32]>,
) -> Vec<f32> {
    assert_eq!(x.len(), m * k);
    assert_eq!(w.len(), n * k);
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for o in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += x[r * k + kk] * w[o * k + kk];
            }
            let b = bias.map_or(0.0, |b| b[o]);
            let idx = r * n + o;
            out[idx] = match epilogue {
                Epilogue::Write => bf16(acc + b),
                Epilogue::AddResidual => bf16(acc + b + residual.map_or(0.0, |h| h[idx])),
                Epilogue::GateAdd => {
                    let delta = bf16(acc + b);
                    let g = gate.map_or(1.0, |g| g[o]);
                    bf16(delta * g + residual.map_or(0.0, |h| h[idx]))
                }
            };
        }
    }
    out
}

/// ConvRot INT8 linear CPU reference.
pub fn int8_convrot_linear(
    x: &[f32],
    codes: &[i8],
    weight_scale: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    epilogue: Epilogue,
    gate: Option<&[f32]>,
    residual: Option<&[f32]>,
) -> Result<Vec<f32>, String> {
    assert_eq!(x.len(), m * k);
    if codes.len() != n * k {
        return Err("int8_convrot_linear: codes size mismatch".into());
    }
    if weight_scale.len() != n {
        return Err("int8_convrot_linear: scale size mismatch".into());
    }
    let mut q = vec![0i8; m * k];
    let mut sx = vec![0.0f32; m];
    for r in 0..m {
        let (qr, s) = quantize_convrot_row(&x[r * k..(r + 1) * k])?;
        q[r * k..(r + 1) * k].copy_from_slice(&qr);
        sx[r] = s;
    }
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for o in 0..n {
            let mut acc = 0i32;
            for kk in 0..k {
                acc += q[r * k + kk] as i32 * codes[o * k + kk] as i32;
            }
            let v = (acc as f32 * sx[r]) * weight_scale[o] + bias.map_or(0.0, |b| b[o]);
            let idx = r * n + o;
            out[idx] = match epilogue {
                Epilogue::Write => bf16(v),
                Epilogue::AddResidual => bf16(
                    acc as f32 * sx[r] * weight_scale[o]
                        + bias.map_or(0.0, |b| b[o])
                        + residual.map_or(0.0, |h| h[idx]),
                ),
                Epilogue::GateAdd => {
                    let delta = bf16(v);
                    let g = gate.map_or(1.0, |g| g[o]);
                    bf16(delta * g + residual.map_or(0.0, |h| h[idx]))
                }
            };
        }
    }
    Ok(out)
}

/// Reference float rotation via the dense Hadamard matrix (used to validate
/// [`rotate_convrot_256_inplace`]).
pub fn rotate_convrot_256_dense(x: &[f32]) -> Vec<f32> {
    let h = crate::convrot::hadamard256_cached();
    let mut out = vec![0.0f32; x.len()];
    for base in (0..x.len()).step_by(256) {
        for j in 0..256 {
            let mut acc = 0.0f64;
            for i in 0..256 {
                acc += x[base + i] as f64 * h[i * 256 + j];
            }
            out[base + j] = acc as f32;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Flash VAE decode helpers
// ---------------------------------------------------------------------------

/// Bicubic taps (Keys, a=-0.75), matching `bicubic_taps<Scale>`.
pub fn bicubic_taps(scale: usize, p: i32) -> (i32, [f32; 4]) {
    const A: f32 = -0.75;
    let src = ((p as f32 + 0.5) * (1.0 / scale as f32)) - 0.5;
    let base = src.floor();
    let t = src - base;
    let u = 1.0 - t;
    let t1 = t + 1.0;
    let mut w = [0.0f32; 4];
    w[0] = ((A * t1 - 5.0 * A) * t1 + 8.0 * A) * t1 - 4.0 * A;
    w[1] = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
    w[2] = ((A + 2.0) * u - (A + 3.0)) * u * u + 1.0;
    w[3] = 1.0 - w[0] - w[1] - w[2];
    (base as i32 - 1, w)
}

pub fn eval_bicubic_pixel(
    lr_padded: &[f32],
    h_lq: usize,
    w_lq: usize,
    scale: usize,
    y: i32,
    x: i32,
) -> [f32; 3] {
    let (ky0, wy) = bicubic_taps(scale, y);
    let (kx0, wx) = bicubic_taps(scale, x);
    let mut rgb = [0.0f32; 3];
    for i in 0..4 {
        let sy = (ky0 + i as i32).clamp(0, h_lq as i32 - 1) as usize;
        let mut row = [0.0f32; 3];
        for j in 0..4 {
            let sx = (kx0 + j as i32).clamp(0, w_lq as i32 - 1) as usize;
            let px = &lr_padded[(sy * w_lq + sx) * 3..][..3];
            for c in 0..3 {
                row[c] += px[c] * wx[j];
            }
        }
        for c in 0..3 {
            rgb[c] += row[c] * wy[i];
        }
    }
    rgb
}

/// Fused residual + bicubic output conversion to RGB8:
/// `u8 = trunc(clamp((rgb + 1)/2, 0, 1) * 255 + 0.5)`.
pub fn fused_residual_bicubic_u8(
    res_tokens: Option<&[f32]>,
    lr_padded: &[f32],
    h_lat: usize,
    w_lat: usize,
    out_h: usize,
    out_w: usize,
    detail: f32,
    scale: usize,
) -> Vec<u8> {
    let h_lq = h_lat * (16 / scale);
    let w_lq = w_lat * (16 / scale);
    let mut out = vec![0u8; out_h * out_w * 3];
    for y in 0..out_h {
        for x in 0..out_w {
            let mut rgb = eval_bicubic_pixel(lr_padded, h_lq, w_lq, scale, y as i32, x as i32);
            if detail != 0.0 {
                if let Some(tokens) = res_tokens {
                    let ly = y >> 4;
                    let lx = x >> 4;
                    let sub = ((y & 15) << 4) | (x & 15);
                    let tok = &tokens[(ly * w_lat + lx) * 768..][..768];
                    rgb[0] += tok[sub] * detail;
                    rgb[1] += tok[256 + sub] * detail;
                    rgb[2] += tok[512 + sub] * detail;
                }
            }
            for c in 0..3 {
                let u = ((rgb[c] + 1.0) * 0.5).clamp(0.0, 1.0);
                out[(y * out_w + x) * 3 + c] = (u * 255.0 + 0.5).trunc() as u8;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Deterministic Philox noise (host reference matching `relayvsr.hip`)
// ---------------------------------------------------------------------------

const PHILOX_M0: u32 = 0xD251_1F53;
const PHILOX_M1: u32 = 0xCD9E_8D57;
const PHILOX_W0: u32 = 0x9E37_79B9;
const PHILOX_W1: u32 = 0xBB67_AE85;

pub fn philox4x32_10(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for round in 0..10 {
        let hi0 = ((PHILOX_M0 as u64 * ctr[0] as u64) >> 32) as u32;
        let lo0 = PHILOX_M0.wrapping_mul(ctr[0]);
        let hi1 = ((PHILOX_M1 as u64 * ctr[2] as u64) >> 32) as u32;
        let lo1 = PHILOX_M1.wrapping_mul(ctr[2]);
        ctr = [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0];
        if round < 9 {
            key[0] = key[0].wrapping_add(PHILOX_W0);
            key[1] = key[1].wrapping_add(PHILOX_W1);
        }
    }
    ctr
}

fn box_muller(x: u32, y: u32) -> [f32; 2] {
    const INV: f32 = 2.3283064e-10;
    const INV_2PI: f32 = 2.3283064e-10 * 6.2831855;
    let u = x as f32 * INV + (INV * 0.5);
    let v = y as f32 * INV_2PI + (INV_2PI * 0.5);
    let s = (-2.0f32 * u.ln()).sqrt();
    let (sn, cs) = v.sin_cos();
    [sn * s, cs * s]
}

/// Deterministic standard normal generation. The mapping uses one Philox counter per
/// 4 consecutive outputs (independent of device SM count). This differs from the CUDA
/// reference's occupancy-dependent thread stride; noise is deterministic per seed.
pub fn fill_normal_f32(out: &mut [f32], seed: u64) {
    let key = [seed as u32, (seed >> 32) as u32];
    for (i, chunk) in out.chunks_mut(4).enumerate() {
        let ctr = [0u32, 0u32, i as u32, (i >> 32) as u32];
        let w = philox4x32_10(ctr, key);
        let a = box_muller(w[0], w[1]);
        let b = box_muller(w[2], w[3]);
        chunk[0] = a[0];
        if chunk.len() > 1 {
            chunk[1] = a[1];
        }
        if chunk.len() > 2 {
            chunk[2] = b[0];
        }
        if chunk.len() > 3 {
            chunk[3] = b[1];
        }
    }
}
