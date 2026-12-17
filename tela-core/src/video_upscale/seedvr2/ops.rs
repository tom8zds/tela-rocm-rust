//! Host numerical reference for SeedVR2 DiT kernels and small helpers.
//!
//! Mirrors `reference/tela/native/src/models/seedvr2/kernels/ops.cu`,
//! `dit.cpp` embedding/MLP math and the L0 oracle in `tests/l0/seedvr2_ops.cpp`.
//! Values are kept in f32 with explicit bf16 rounding where the reference stores
//! or rounds BF16.

use super::config::*;
use super::window::WindowPlan;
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

/// Reference `build_sinusoidal_256`: 128 sin followed by 128 cos, each rounded to BF16.
pub fn sinusoidal_256(timestep: f32) -> Vec<f32> {
    let half = (K_SINUSOIDAL_DIM / 2) as usize;
    let log_max = 10000.0f64.ln();
    let mut out = vec![0.0f32; K_SINUSOIDAL_DIM as usize];
    for i in 0..half {
        let freq = (-log_max * i as f64 / half as f64).exp();
        let arg = timestep as f64 * freq;
        out[i] = bf16(arg.sin() as f32);
        out[half + i] = bf16(arg.cos() as f32);
    }
    out
}

/// Reference `stage_ada_single`: `mod[k*dim+d] = bf16(emb[d*6+k]) + bf16(param_k[d])`,
/// then `mod[1] -= 1` (attn_scale) and `mod[4] -= 1` (mlp_scale).
pub fn stage_ada(emb_6d: &[f32], params: [&[f32]; 6], dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 6 * dim];
    for d in 0..dim {
        for k in 0..6 {
            let mut v = bf16(emb_6d[d * 6 + k]) + bf16(params[k][d]);
            if k == 1 || k == 4 {
                v -= 1.0;
            }
            out[k * dim + d] = v;
        }
    }
    out
}

/// Reference `stage_vid_out_ada`: uses embedding slots 0/1 with the fixed
/// `vid_out_ada.out_shift/out_scale` parameters.
pub fn stage_vid_out_ada(
    emb_6d: &[f32],
    out_shift: &[f32],
    out_scale: &[f32],
    dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut shift = vec![0.0f32; dim];
    let mut scale = vec![0.0f32; dim];
    for d in 0..dim {
        shift[d] = bf16(emb_6d[d * 6]) + bf16(out_shift[d]);
        scale[d] = bf16(emb_6d[d * 6 + 1]) + bf16(out_scale[d]) - 1.0;
    }
    (shift, scale)
}

/// Patchify latent x + conditioning into 132-column tokens (BF16-rounded values).
/// Layout CTHW for both inputs; token order is (t, h/2, w/2).
pub fn patchify_33ch(x_cthw: &[f32], cond_cthw: &[f32], t: i32, h: i32, w: i32) -> Vec<f32> {
    let hp = h / 2;
    let wp = w / 2;
    let tokens = (t * hp * wp) as usize;
    let mut out = vec![0.0f32; tokens * K_VID_IN_PATCH_COLS as usize];
    for tok in 0..tokens {
        let pw = tok % wp as usize;
        let rem = tok / wp as usize;
        let ph = rem % hp as usize;
        let tt = rem / hp as usize;
        for sub in 0..4usize {
            let dh = sub >> 1;
            let dw = sub & 1;
            let hh = ph * 2 + dh;
            let ww = pw * 2 + dw;
            for ch in 0..33usize {
                let v = if ch < 16 {
                    let off = ((ch * t as usize + tt) * h as usize + hh) * w as usize + ww;
                    x_cthw[off]
                } else if ch < 32 {
                    let off = (((ch - 16) * t as usize + tt) * h as usize + hh) * w as usize + ww;
                    cond_cthw[off]
                } else {
                    1.0
                };
                out[tok * 132 + sub * 33 + ch] = bf16(v);
            }
        }
    }
    out
}

/// Unpatchify 64-column tokens back to 16-channel CTHW.
pub fn unpatchify_16ch(tokens: &[f32], t: i32, h: i32, w: i32) -> Vec<f32> {
    let hp = h / 2;
    let wp = w / 2;
    let total = 16usize * t as usize * h as usize * w as usize;
    let mut out = vec![0.0f32; total];
    for idx in 0..total {
        let ww = idx % w as usize;
        let mut rem = idx / w as usize;
        let hh = rem % h as usize;
        rem /= h as usize;
        let tt = rem % t as usize;
        let ch = rem / t as usize;
        let ph = hh >> 1;
        let pw = ww >> 1;
        let dh = hh & 1;
        let dw = ww & 1;
        let tok = (tt * hp as usize + ph) * wp as usize + pw;
        let col = (((dh << 1) | dw) * 16) + ch;
        out[idx] = bf16(tokens[tok * K_VID_OUT_PATCH_ROWS as usize + col]);
    }
    out
}

/// RMSNorm row with optional affine weight, BF16-rounded output (AdaNorm without shift/scale).
pub fn rms_norm_row(x: &[f32], weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let cols = x.len();
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0f32 / (ss / cols as f32 + eps).sqrt();
    (0..cols)
        .map(|c| {
            let w = weight.map_or(1.0, |w| w[c]);
            bf16(x[c] * inv * w)
        })
        .collect()
}

/// AdaNorm: `y = bf16(norm(x) * weight * (1 + scale) + shift)`, `center_mean = false`.
/// `scale` here is the staged modulation value (already `emb + param - 1`).
pub fn ada_norm_row(x: &[f32], weight: &[f32], shift: &[f32], scale: &[f32], eps: f32) -> Vec<f32> {
    let cols = x.len();
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0f32 / (ss / cols as f32 + eps).sqrt();
    (0..cols)
        .map(|c| {
            let normed = x[c] * inv * weight[c];
            bf16(normed * (1.0 + scale[c]) + shift[c])
        })
        .collect()
}

/// Linear on BF16-valued inputs/outputs (`[m,k] @ [n,k]^T + bias`, f32 accumulate).
#[allow(clippy::too_many_arguments)]
pub fn bf16_linear(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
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
            out[r * n + o] = bf16(acc + b);
        }
    }
    out
}

fn rms_head_inv(vals: &[f32], eps: f32) -> f32 {
    let ss: f32 = vals.iter().map(|&v| v * v).sum();
    1.0f32 / (ss / vals.len() as f32 + eps).sqrt()
}

/// Reference `pack_window_qkv`: gains per-head RMSNorm on Q/K, applies 3D RoPE and
/// packs rows in window order. Returns `[total_rows, 3*dim]` values rounded to BF16.
#[allow(clippy::too_many_arguments)]
pub fn pack_window_qkv(
    vid_qkv: &[f32],
    txt_qkv: &[f32],
    norm_q_vid: &[f32],
    norm_k_vid: &[f32],
    norm_q_txt: &[f32],
    norm_k_txt: &[f32],
    rope_freqs: &[f32],
    plan: &WindowPlan,
    heads: usize,
    head_dim: usize,
    rope_freqs_per_axis: usize,
    txt_len: usize,
    eps: f32,
    rope_kind: RopeKind,
) -> Vec<f32> {
    let dim = heads * head_dim;
    let rot_pairs = 3 * rope_freqs_per_axis;
    let mut out = vec![0.0f32; plan.total_rows as usize * 3 * dim];
    for (row, m) in plan.row_meta.iter().enumerate() {
        let is_txt = m.is_txt != 0;
        let src = if is_txt { txt_qkv } else { vid_qkv };
        let nq = if is_txt { norm_q_txt } else { norm_q_vid };
        let nk = if is_txt { norm_k_txt } else { norm_k_vid };
        let src_row = &src[m.src_idx as usize * 3 * dim..(m.src_idx as usize + 1) * 3 * dim];
        let dst = &mut out[row * 3 * dim..(row + 1) * 3 * dim];
        for head in 0..heads {
            let h_off = head * head_dim;
            let qraw = &src_row[h_off..h_off + head_dim];
            let kraw = &src_row[dim + h_off..dim + h_off + head_dim];
            let vraw = &src_row[2 * dim + h_off..2 * dim + h_off + head_dim];
            let iq = rms_head_inv(qraw, eps);
            let ik = rms_head_inv(kraw, eps);
            let mut q = vec![0.0f32; head_dim];
            let mut k = vec![0.0f32; head_dim];
            for d in 0..head_dim {
                q[d] = qraw[d] * iq * nq[d];
                k[d] = kraw[d] * ik * nk[d];
            }
            for p in 0..rot_pairs {
                let axis = p / rope_freqs_per_axis;
                let fi = p - axis * rope_freqs_per_axis;
                let (c, s) = match rope_kind {
                    RopeKind::MmLang3d => {
                        let pos = if is_txt {
                            m.ft as f32
                        } else if axis == 0 {
                            txt_len as f32 + m.ft as f32
                        } else if axis == 1 {
                            m.fh as f32
                        } else {
                            m.fw as f32
                        };
                        let ang = pos * rope_freqs[fi];
                        (ang.cos(), ang.sin())
                    }
                    RopeKind::Pixel3d => {
                        if is_txt {
                            (1.0f32, 0.0f32)
                        } else {
                            let idx_a = if axis == 0 {
                                m.ft
                            } else if axis == 1 {
                                m.fh
                            } else {
                                m.fw
                            };
                            let n_a = if axis == 0 {
                                m.win_t
                            } else if axis == 1 {
                                m.win_h
                            } else {
                                m.win_w
                            };
                            let pos = if n_a <= 1 {
                                -1.0f32
                            } else {
                                -1.0 + 2.0 * idx_a as f32 / (n_a - 1) as f32
                            };
                            let ang = pos * rope_freqs[fi];
                            (ang.cos(), ang.sin())
                        }
                    }
                };
                let q0 = q[2 * p];
                let q1 = q[2 * p + 1];
                let k0 = k[2 * p];
                let k1 = k[2 * p + 1];
                q[2 * p] = q0 * c - q1 * s;
                q[2 * p + 1] = q0 * s + q1 * c;
                k[2 * p] = k0 * c - k1 * s;
                k[2 * p + 1] = k0 * s + k1 * c;
            }
            for d in 0..head_dim {
                dst[h_off + d] = bf16(q[d]);
                dst[dim + h_off + d] = bf16(k[d]);
                dst[2 * dim + h_off + d] = bf16(vraw[d]);
            }
        }
    }
    out
}

/// Full per-window attention over packed QKV rows (Flash attention reference).
/// Output rows are BF16-rounded values.
pub fn window_attention_packed(
    qkv_win: &[f32],
    plan: &WindowPlan,
    heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let dim = heads * head_dim;
    let total_rows = plan.total_rows as usize;
    let mut out = vec![0.0f32; total_rows * dim];
    let inv_sqrt_d = 1.0f64 / (head_dim as f64).sqrt();
    for w in 0..plan.num_windows as usize {
        let r0 = plan.cu_seqlens[w] as usize;
        let r1 = plan.cu_seqlens[w + 1] as usize;
        let l = r1 - r0;
        for hh in 0..heads {
            let h_off = hh * head_dim;
            for qi in 0..l {
                let qrow = &qkv_win[(r0 + qi) * 3 * dim..(r0 + qi + 1) * 3 * dim];
                let mut max_s = f64::NEG_INFINITY;
                let mut scores = vec![0.0f64; l];
                for ki in 0..l {
                    let krow = &qkv_win[(r0 + ki) * 3 * dim..(r0 + ki + 1) * 3 * dim];
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += qrow[h_off + d] as f64 * krow[dim + h_off + d] as f64;
                    }
                    scores[ki] = dot * inv_sqrt_d;
                    max_s = max_s.max(scores[ki]);
                }
                let mut sum = 0.0f64;
                for s in scores.iter_mut() {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                for d in 0..head_dim {
                    let mut acc = 0.0f64;
                    for ki in 0..l {
                        let vrow = &qkv_win[(r0 + ki) * 3 * dim..(r0 + ki + 1) * 3 * dim];
                        acc += (scores[ki] / sum) * vrow[2 * dim + h_off + d] as f64;
                    }
                    out[(r0 + qi) * dim + h_off + d] = bf16(acc as f32);
                }
            }
        }
    }
    out
}

/// Reference `unpack_window_out`: scatter video rows and average text rows over windows.
pub fn unpack_window_out(
    out_win: &[f32],
    plan: &WindowPlan,
    dim: usize,
    want_txt: bool,
) -> (Vec<f32>, Vec<f32>) {
    let vid_rows = plan.vid_scatter_src.len();
    let mut vid_out = vec![0.0f32; vid_rows * dim];
    for r in 0..vid_rows {
        let src = plan.vid_scatter_src[r] as usize;
        vid_out[r * dim..(r + 1) * dim].copy_from_slice(&out_win[src * dim..(src + 1) * dim]);
    }
    let mut txt_out = Vec::new();
    if want_txt && plan.txt_len > 0 && plan.num_windows > 0 {
        let txt_len = plan.txt_len as usize;
        txt_out = vec![0.0f32; txt_len * dim];
        for r in 0..txt_len {
            for c in 0..dim {
                let mut acc = 0.0f64;
                for w in 0..plan.num_windows as usize {
                    let src = plan.txt_win_offsets[w] as usize + r;
                    acc += out_win[src * dim + c] as f64;
                }
                txt_out[r * dim + c] = bf16((acc / plan.num_windows as f64) as f32);
            }
        }
    }
    (vid_out, txt_out)
}

/// End-to-end window attention oracle (pack -> window attention -> unpack).
#[allow(clippy::too_many_arguments)]
pub fn window_attention(
    vid_qkv: &[f32],
    txt_qkv: &[f32],
    norm_q_vid: &[f32],
    norm_k_vid: &[f32],
    norm_q_txt: &[f32],
    norm_k_txt: &[f32],
    rope_freqs: &[f32],
    plan: &WindowPlan,
    heads: usize,
    head_dim: usize,
    rope_freqs_per_axis: usize,
    txt_len: usize,
    eps: f32,
    rope_kind: RopeKind,
) -> (Vec<f32>, Vec<f32>) {
    let dim = heads * head_dim;
    let packed = pack_window_qkv(
        vid_qkv,
        txt_qkv,
        norm_q_vid,
        norm_k_vid,
        norm_q_txt,
        norm_k_txt,
        rope_freqs,
        plan,
        heads,
        head_dim,
        rope_freqs_per_axis,
        txt_len,
        eps,
        rope_kind,
    );
    let out = window_attention_packed(&packed, plan, heads, head_dim);
    unpack_window_out(&out, plan, dim, true)
}

/// Pixel/rope frequencies for the 7B-style pixel_3d path.
pub fn pixel_3d_rope_freqs(n: usize) -> Vec<f32> {
    (0..n)
        .map(|k| {
            let v = if n <= 1 {
                1.0
            } else {
                1.0 + k as f64 * (127.0 / (n - 1) as f64)
            };
            (v * std::f64::consts::PI) as f32
        })
        .collect()
}

fn philox_mulhi(a: u32, b: u32) -> u32 {
    (((a as u64) * (b as u64)) >> 32) as u32
}

fn philox4x32_10(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    const M0: u32 = 0xD251_1F53;
    const M1: u32 = 0xCD9E_8D57;
    const W0: u32 = 0x9E37_79B9;
    const W1: u32 = 0xBB67_AE85;
    for round in 0..10 {
        let hi0 = philox_mulhi(M0, ctr[0]);
        let lo0 = M0.wrapping_mul(ctr[0]);
        let hi1 = philox_mulhi(M1, ctr[2]);
        let lo1 = M1.wrapping_mul(ctr[2]);
        ctr = [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0];
        if round < 9 {
            key[0] = key[0].wrapping_add(W0);
            key[1] = key[1].wrapping_add(W1);
        }
    }
    ctr
}

fn philox_add_ctr(ctr: &mut [u32; 4], inc: u64) {
    let lo = inc as u32;
    let hi = (inc >> 32) as u32;
    ctr[0] = ctr[0].wrapping_add(lo);
    let c0 = u32::from(ctr[0] < lo);
    let prev_y = ctr[1];
    ctr[1] = ctr[1].wrapping_add(hi.wrapping_add(c0));
    let c1 = u32::from(ctr[1] < prev_y || (c0 != 0 && hi == u32::MAX));
    if c1 != 0 {
        ctr[2] = ctr[2].wrapping_add(1);
        if ctr[2] == 0 {
            ctr[3] = ctr[3].wrapping_add(1);
        }
    }
}

fn philox_box_muller(x: u32, y: u32) -> (f32, f32) {
    const INV: f32 = 2.3283064e-10;
    const INV2PI: f32 = 2.3283064e-10 * 6.2831855;
    let u = x as f32 * INV + (INV * 0.5);
    let v = y as f32 * INV2PI + (INV2PI * 0.5);
    let s = (-2.0f32 * u.ln()).sqrt();
    (v.sin() * s, v.cos() * s)
}

/// Reference device grid size: `min(ceil(count/256), sms * blocks_per_sm)`.
pub fn philox_grid_x(count: usize, sms: u64, max_threads_per_sm: u64) -> u64 {
    if count == 0 {
        return 0;
    }
    let blocks_per_sm = if max_threads_per_sm >= 256 {
        max_threads_per_sm / 256
    } else {
        4
    };
    let max_grid = sms.max(1) * blocks_per_sm;
    let need_grid = (count as u64 + 255) / 256;
    need_grid.min(max_grid)
}

/// Deterministic Philox4x32-10 + Box-Muller fill matching the reference
/// `normal_philox_kernel` for a device grid of `grid_blocks` blocks of 256 threads.
/// Outputs are strided by `grid_blocks * 256` and grouped four per counter.
pub fn fill_normal_philox_ref(out: &mut [f32], seed: u64, grid_blocks: u64, scale: f32) {
    let count = out.len();
    if count == 0 || grid_blocks == 0 {
        return;
    }
    let grid_blocks = grid_blocks.min(((count as u64 + 255) / 256).max(1));
    let stride = grid_blocks * 256;
    let step = stride * 4;
    let rounded = ((count as u64 - 1) / step + 1) * step;
    let key = [seed as u32, (seed >> 32) as u32];
    for idx in 0..stride {
        let idx_u64 = idx;
        let mut ctr = [0u32, 0u32, idx_u64 as u32, (idx_u64 >> 32) as u32];
        let mut cur = philox4x32_10(ctr, key);
        let mut linear = idx_u64;
        while linear < rounded {
            let words = cur;
            let mut nxt = [0u32; 4];
            if linear + step < rounded {
                philox_add_ctr(&mut ctr, 1);
                nxt = philox4x32_10(ctr, key);
            }
            cur = nxt;
            let a = philox_box_muller(words[0], words[1]);
            let b = philox_box_muller(words[2], words[3]);
            let vals = [a.0, a.1, b.0, b.1];
            for (i, v) in vals.iter().enumerate() {
                let pos = linear + stride * i as u64;
                if pos < count as u64 {
                    out[pos as usize] = *v * scale;
                }
            }
            linear += step;
        }
    }
}

/// Deterministic Philox4x32-10 + Box-Muller normal fill mirroring the reference
/// SeedVR2 noise stream. The device grid is uncapped (`ceil(count/256)`); callers
/// that model a specific device pass `sms`/`max_threads_per_sm` via
/// [`philox_grid_x`] and [`fill_normal_philox_ref`].
pub fn fill_normal_f32(out: &mut [f32], seed: u64, scale: f32) {
    let count = out.len();
    if count == 0 {
        return;
    }
    let grid = ((count as u64 + 255) / 256).max(1);
    fill_normal_philox_ref(out, seed, grid, scale);
}
