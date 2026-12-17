//! Host numerical reference for SeedVR2 EMA VAE building blocks.
//!
//! Covers causal 3D convolution (including INITIALIZING/ACTIVE cache slices and
//! T=1 temporal collapse), group norm, 1x1 BF16 linears, mid-block attention,
//! 3D pixel shuffle, latent scaling and the temporal slice schedules exactly as
//! implemented in `reference/tela/native/src/models/seedvr2/vae.cpp` and kernels.

use super::config::*;
use crate::norm::to_bf16;

fn bf16(x: f32) -> f32 {
    to_bf16(x)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemState {
    Disabled,
    Initializing,
    Active,
}

/// One encode slice over the padded temporal pixel sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeSlice {
    pub f_start: i32,
    pub f_count: i32,
    pub state: MemState,
    pub lat_start: i32,
    pub lat_count: i32,
}

/// One decode slice over latent frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeSlice {
    pub l_start: i32,
    pub l_count: i32,
    pub state: MemState,
    pub f_start: i32,
    pub f_count: i32,
}

/// Encoder temporal slice schedule (mirrors `SeedVr2Vae::encode_tile`).
pub fn encode_slice_plan(t_pad: i32, slice_latents: i32) -> Vec<EncodeSlice> {
    let t_lat_total = (t_pad - 1) / 4 + 1;
    let split_pix = (slice_latents * 4).max(4);
    if t_pad == 1 || (t_pad - 1) <= split_pix {
        return vec![EncodeSlice {
            f_start: 0,
            f_count: t_pad,
            state: MemState::Disabled,
            lat_start: 0,
            lat_count: t_lat_total,
        }];
    }
    let mut out = Vec::new();
    let mut pos = 1;
    let mut lat_pos = 0;
    while pos < t_pad {
        let rem = t_pad - pos;
        let take = if rem <= split_pix + 3 { rem } else { split_pix };
        if lat_pos == 0 {
            let f_cnt = take + 1;
            let l_cnt = (f_cnt - 1) / 4 + 1;
            out.push(EncodeSlice {
                f_start: 0,
                f_count: f_cnt,
                state: MemState::Initializing,
                lat_start: 0,
                lat_count: l_cnt,
            });
            lat_pos += l_cnt;
        } else {
            let l_cnt = take / 4;
            out.push(EncodeSlice {
                f_start: pos,
                f_count: take,
                state: MemState::Active,
                lat_start: lat_pos,
                lat_count: l_cnt,
            });
            lat_pos += l_cnt;
        }
        pos += take;
    }
    out
}

/// Decoder temporal slice schedule (mirrors `decode_tile_slices`).
pub fn decode_slice_plan(t_lat: i32, slice_latents: i32) -> Vec<DecodeSlice> {
    let t_pix_total = ((t_lat - 1) * 4 + 1).max(1);
    let split_l = slice_latents.max(1);
    if t_lat == 1 || (t_lat - 1) <= split_l {
        return vec![DecodeSlice {
            l_start: 0,
            l_count: t_lat,
            state: MemState::Disabled,
            f_start: 0,
            f_count: t_pix_total,
        }];
    }
    let mut out = Vec::new();
    let mut pos = 1;
    let mut f_pos = 0;
    while pos < t_lat {
        let take = split_l.min(t_lat - pos);
        if f_pos == 0 {
            let l_cnt = take + 1;
            let f_cnt = (l_cnt - 1) * 4 + 1;
            out.push(DecodeSlice {
                l_start: 0,
                l_count: l_cnt,
                state: MemState::Initializing,
                f_start: 0,
                f_count: f_cnt,
            });
            f_pos += f_cnt;
        } else {
            let f_cnt = take * 4;
            out.push(DecodeSlice {
                l_start: pos,
                l_count: take,
                state: MemState::Active,
                f_start: f_pos,
                f_count: f_cnt,
            });
            f_pos += f_cnt;
        }
        pos += take;
    }
    out
}

/// Number of output frames produced by a causal conv slice.
pub fn causal_conv_out_frames(frames_in: i32, kt: i32, stride_t: i32, state: MemState) -> i32 {
    let cache_sz = kt - stride_t;
    let has_prev = state == MemState::Active && cache_sz > 0;
    let pad_t = if kt == 1 {
        0
    } else if has_prev {
        cache_sz
    } else {
        2
    };
    if kt == 1 {
        frames_in
    } else {
        (frames_in + pad_t - kt) / stride_t + 1
    }
}

/// Update a causal convolution cache slot in place, mirroring `update_gpu_cache_slot`.
pub fn update_causal_cache(
    cache: &mut [f32],
    x: &[f32],
    frames_in: usize,
    cache_sz: usize,
    frame_elems: usize,
    has_prev: bool,
) {
    if cache_sz == 0 {
        return;
    }
    let from_x = frames_in.min(cache_sz);
    let keep_prev = cache_sz - from_x;
    if keep_prev > 0 {
        if has_prev {
            let src_start = (cache_sz - keep_prev) * frame_elems;
            let moved: Vec<f32> = cache[src_start..src_start + keep_prev * frame_elems].to_vec();
            cache[..keep_prev * frame_elems].copy_from_slice(&moved);
        } else {
            let first = x[..frame_elems].to_vec();
            for k in 0..keep_prev {
                cache[k * frame_elems..(k + 1) * frame_elems].copy_from_slice(&first);
            }
        }
    }
    let src_start = (frames_in - from_x) * frame_elems;
    cache[keep_prev * frame_elems..cache_sz * frame_elems]
        .copy_from_slice(&x[src_start..src_start + from_x * frame_elems]);
}

fn collapse_t1_weights(w: &[f32], elems_per_dt: usize) -> Vec<f32> {
    (0..elems_per_dt)
        .map(|i| bf16(w[i] + w[elems_per_dt + i] + w[2 * elems_per_dt + i]))
        .collect()
}

/// Direct 3D convolution reference used by the VAE. Layouts:
/// * input/output/cache: HWC per frame (`[f][h][w][c]`), values BF16-rounded.
/// * weight: `[kt, c_out, kh, kw, c_in]` when `im2col_layout == false` or
///   `[c_out, kt, kh, kw, c_in]` when `im2col_layout == true` (encoder conv_in).
///
/// Cache holds `cache_sz = kt - stride_t` previous frames (only used when
/// `state != Disabled`). Frames beyond `frames_in` are replicated / zero-padded
/// exactly like the reference `conv3d_bf16` contract.
#[allow(clippy::too_many_arguments)]
pub fn conv3d_bf16_ref(
    x: &[f32],
    cache: Option<&[f32]>,
    w_packed: &[f32],
    bias: &[f32],
    frames_in: i32,
    h_in: i32,
    w_in: i32,
    c_in: i32,
    c_out: i32,
    kt: i32,
    stride_t: i32,
    stride_s: i32,
    pad_s: i32,
    state: MemState,
    im2col_layout: bool,
) -> Vec<f32> {
    let cache_sz = kt - stride_t;
    let has_prev = state == MemState::Active && cache_sz > 0;
    let frames_out = causal_conv_out_frames(frames_in, kt, stride_t, state);
    let pad_t = if kt == 1 {
        0
    } else if has_prev {
        cache_sz
    } else {
        2
    };
    let h_out = if stride_s == 1 { h_in } else { h_in / stride_s };
    let w_out = if stride_s == 1 { w_in } else { w_in / stride_s };
    let t1_collapse =
        frames_in == 1 && state == MemState::Disabled && kt == 3 && stride_t == 1 && !im2col_layout;
    let collapsed;
    let (w_ptr, eff_kt, eff_pad_t, eff_rep): (&[f32], i32, i32, bool) = if t1_collapse {
        let elems_per_dt = (c_out * 9 * c_in) as usize;
        collapsed = collapse_t1_weights(w_packed, elems_per_dt);
        (&collapsed, 1, 0, false)
    } else {
        (w_packed, kt, pad_t, !has_prev && kt == 3)
    };
    let f_in = frames_in as usize;
    let h = h_in as usize;
    let ww = w_in as usize;
    let ci = c_in as usize;
    let co = c_out as usize;
    let ho = h_out as usize;
    let wo = w_out as usize;

    let get_frame = |t: i32, y: usize, xx: usize, c: usize| -> f32 {
        if y >= h || xx >= ww {
            return 0.0;
        }
        if t >= 0 {
            let tf = (t as usize).min(f_in.saturating_sub(1));
            x[((tf * h + y) * ww + xx) * ci + c]
        } else if has_prev {
            let idx = t + cache_sz;
            if idx >= 0 && (idx as usize) < cache_sz as usize {
                cache.unwrap()[(((idx as usize) * h + y) * ww + xx) * ci + c]
            } else {
                0.0
            }
        } else if eff_rep {
            // replicate first frame includes t == 0
            let tf = if t < 0 { 0 } else { 0 };
            x[((tf * h + y) * ww + xx) * ci + c]
        } else {
            0.0
        }
    };

    let mut out = vec![0.0f32; (frames_out as usize) * ho * wo * co];
    for to in 0..frames_out {
        for oh in 0..ho {
            for ow in 0..wo {
                for oc in 0..co {
                    let mut acc = bias[oc];
                    for dt in 0..eff_kt {
                        let src_t = to * stride_t - eff_pad_t + dt;
                        for kh in 0..3i32 {
                            let ih = oh as i32 * stride_s - pad_s + kh;
                            for kw in 0..3i32 {
                                let iw = ow as i32 * stride_s - pad_s + kw;
                                if ih < 0 || ih >= h_in || iw < 0 || iw >= w_in {
                                    continue;
                                }
                                for ic in 0..ci {
                                    let wi = if im2col_layout {
                                        ((((oc * eff_kt as usize + dt as usize) * 3 + kh as usize)
                                            * 3
                                            + kw as usize)
                                            * ci)
                                            + ic
                                    } else {
                                        ((((dt as usize * co + oc) * 3 + kh as usize) * 3
                                            + kw as usize)
                                            * ci)
                                            + ic
                                    };
                                    let v = get_frame(src_t, ih as usize, iw as usize, ic);
                                    acc += v * w_ptr[wi];
                                }
                            }
                        }
                    }
                    out[((to as usize * ho + oh) * wo + ow) * co + oc] = bf16(acc);
                }
            }
        }
    }
    out
}

/// 1x1 BF16 linear on rows (`[rows, c_in] @ [c_out, c_in]^T + bias`), optional residual add
/// with beta=1 semantics (`out = bf16(acc + bias + residual)`).
pub fn linear_1x1_ref(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    rows: usize,
    c_in: usize,
    c_out: usize,
    residual: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * c_out];
    for r in 0..rows {
        for o in 0..c_out {
            let mut acc = 0.0f32;
            for k in 0..c_in {
                acc += x[r * c_in + k] * w[o * c_in + k];
            }
            let mut v = acc + bias[o];
            if let Some(res) = residual {
                v += res[r * c_out + o];
            }
            out[r * c_out + o] = bf16(v);
        }
    }
    out
}

/// GroupNorm over NDHWC frames (`groups` channel groups), optional SiLU, BF16 output.
#[allow(clippy::too_many_arguments)]
pub fn group_norm_ref(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    frames: i32,
    h: i32,
    w: i32,
    channels: i32,
    groups: i32,
    eps: f32,
    silu: bool,
) -> Vec<f32> {
    let f = frames as usize;
    let h = h as usize;
    let w = w as usize;
    let c = channels as usize;
    let g = groups as usize;
    let cg = c / g;
    let hw = h * w;
    let mut out = vec![0.0f32; f * hw * c];
    let inv_n = 1.0f32 / (cg * hw) as f32;
    for fi in 0..f {
        for gi in 0..g {
            let c0 = gi * cg;
            let mut mean = 0.0f32;
            for p in 0..hw {
                for ci in 0..cg {
                    mean += x[(fi * hw + p) * c + c0 + ci];
                }
            }
            mean *= inv_n;
            let mut var = 0.0f32;
            for p in 0..hw {
                for ci in 0..cg {
                    let d = x[(fi * hw + p) * c + c0 + ci] - mean;
                    var += d * d;
                }
            }
            var *= inv_n;
            let inv = 1.0f32 / (var + eps).sqrt();
            for p in 0..hw {
                for ci in 0..cg {
                    let ch = c0 + ci;
                    let mut v = (x[(fi * hw + p) * c + ch] - mean) * inv * weight[ch] + bias[ch];
                    if silu {
                        v = v / (1.0 + (-v).exp());
                    }
                    out[(fi * hw + p) * c + ch] = bf16(v);
                }
            }
        }
    }
    out
}

/// VAE mid-block attention core for one frame: QK^T scaled by 1/sqrt(ch), softmax
/// converted to BF16 probabilities, PV in f32, BF16 output. Values in `q/k/v`
/// and output are already BF16-rounded.
pub fn mid_attention_core_ref(q: &[f32], k: &[f32], v: &[f32], hw: usize, ch: usize) -> Vec<f32> {
    let scale = 1.0f32 / (ch as f32).sqrt();
    let mut out = vec![0.0f32; hw * ch];
    for qi in 0..hw {
        let mut scores = vec![0.0f32; hw];
        let mut max_s = f32::NEG_INFINITY;
        for ki in 0..hw {
            let mut dot = 0.0f32;
            for d in 0..ch {
                dot += q[qi * ch + d] * k[ki * ch + d];
            }
            scores[ki] = dot * scale;
            max_s = max_s.max(scores[ki]);
        }
        let mut sum = 0.0f32;
        for s in scores.iter_mut() {
            *s = (*s - max_s).exp();
            sum += *s;
        }
        // Reference materialises softmax probabilities as BF16 before PV.
        let probs: Vec<f32> = scores.iter().map(|s| bf16(s / sum)).collect();
        for d in 0..ch {
            let mut acc = 0.0f32;
            for ki in 0..hw {
                acc += probs[ki] * v[ki * ch + d];
            }
            out[qi * ch + d] = bf16(acc);
        }
    }
    out
}

/// Full mid attention block (group norm -> per-frame q/k/v -> attention -> to_out + residual).
#[allow(clippy::too_many_arguments)]
pub fn mid_attention_ref(
    x: &[f32],
    gn_w: &[f32],
    gn_b: &[f32],
    wq: &[f32],
    bq: &[f32],
    wk: &[f32],
    bk: &[f32],
    wv: &[f32],
    bv: &[f32],
    wo: &[f32],
    bo: &[f32],
    frames: i32,
    h: i32,
    w: i32,
    ch: i32,
) -> Vec<f32> {
    let hw = (h * w) as usize;
    let c = ch as usize;
    let normed = group_norm_ref(
        x,
        gn_w,
        gn_b,
        frames,
        h,
        w,
        ch,
        K_VAE_GROUPS,
        K_VAE_NORM_EPS,
        false,
    );
    let mut out = x.to_vec();
    let frame_elems = hw * c;
    for f in 0..frames as usize {
        let nf = &normed[f * frame_elems..(f + 1) * frame_elems];
        let q = linear_1x1_ref(nf, wq, bq, hw, c, c, None);
        let k = linear_1x1_ref(nf, wk, bk, hw, c, c, None);
        let v = linear_1x1_ref(nf, wv, bv, hw, c, c, None);
        let ctx = mid_attention_core_ref(&q, &k, &v, hw, c);
        let xf = &x[f * frame_elems..(f + 1) * frame_elems];
        let o = linear_1x1_ref(&ctx, wo, bo, hw, c, c, Some(xf));
        out[f * frame_elems..(f + 1) * frame_elems].copy_from_slice(&o);
    }
    out
}

/// 3D pixel shuffle. Input layout per input pixel: `(4*tr) * channels` contiguous
/// sub-slots; output `[frames_out, h*2, w*2, channels]`.
pub fn pixel_shuffle_3d_ref(
    src: &[f32],
    frames: i32,
    h: i32,
    w: i32,
    channels: i32,
    tr: i32,
    drop_head: bool,
) -> (Vec<f32>, i32) {
    let frames_out = frames * tr - if tr == 2 && drop_head { 1 } else { 0 };
    let ho = (h * 2) as usize;
    let wo = (w * 2) as usize;
    let ch = channels as usize;
    let h = h as usize;
    let w = w as usize;
    let in_ch_stride = (4 * tr) as usize * ch;
    let mut dst = vec![0.0f32; frames_out as usize * ho * wo * ch];
    for of in 0..frames_out {
        for oy in 0..ho {
            let ih = oy >> 1;
            let si = oy & 1;
            for ox in 0..wo {
                let iw = ox >> 1;
                let sj = ox & 1;
                let (in_f, t_phase) = if tr == 1 {
                    (of, 0)
                } else if drop_head {
                    if of == 0 {
                        (0, 0)
                    } else {
                        let shifted = of + 1;
                        (shifted >> 1, shifted & 1)
                    }
                } else {
                    (of >> 1, of & 1)
                };
                let in_c_base = ((((si * 2 + sj) as i32) * tr) + t_phase) as usize * ch;
                let s_base = ((in_f as usize * h + ih) * w + iw) * in_ch_stride + in_c_base;
                let d_base = ((of as usize * ho + oy) * wo + ox) * ch;
                dst[d_base..d_base + ch].copy_from_slice(&src[s_base..s_base + ch]);
            }
        }
    }
    (dst, frames_out)
}

/// `split_latent_mean_scale`: encoder output NDHWC 32ch -> latent CTHW 16ch * scale.
pub fn split_latent_mean_scale_ref(
    enc_out: &[f32],
    t_lat: i32,
    h_lat: i32,
    w_lat: i32,
    scale: f32,
) -> Vec<f32> {
    let t = t_lat as usize;
    let h = h_lat as usize;
    let w = w_lat as usize;
    let mut out = vec![0.0f32; 16 * t * h * w];
    for c in 0..16usize {
        for f in 0..t {
            for y in 0..h {
                for x in 0..w {
                    let s_off = ((f * h + y) * w + x) * 32 + c;
                    out[((c * t + f) * h + y) * w + x] = enc_out[s_off] * scale;
                }
            }
        }
    }
    out
}

/// `unscale_latent_to_ndhwc`: latent CTHW -> NDHWC BF16 latent / `k_vae_scale`.
pub fn unscale_latent_ndhwc_ref(
    lat_cthw: &[f32],
    t_lat: i32,
    h_lat: i32,
    w_lat: i32,
    scale: f32,
) -> Vec<f32> {
    let t = t_lat as usize;
    let h = h_lat as usize;
    let w = w_lat as usize;
    let mut out = vec![0.0f32; t * h * w * 16];
    for f in 0..t {
        for y in 0..h {
            for x in 0..w {
                for c in 0..16usize {
                    let s_off = ((c * t + f) * h + y) * w + x;
                    out[((f * h + y) * w + x) * 16 + c] = bf16(lat_cthw[s_off] * scale);
                }
            }
        }
    }
    out
}

/// `rgb_u8_to_bf16_pad`: u8 RGB frames -> normalized [-1,1] BF16 NDHWC with spatial
/// -1 padding and temporal replication of the last frame.
pub fn rgb_u8_to_bf16_pad_ref(
    rgb_u8: &[u8],
    t_in: i32,
    h_in: i32,
    w_in: i32,
    t_pad: i32,
    h_pad: i32,
    w_pad: i32,
) -> Vec<f32> {
    let (ti, hi, wi) = (t_in as usize, h_in as usize, w_in as usize);
    let (tp, hp, wp) = (t_pad as usize, h_pad as usize, w_pad as usize);
    let mut out = vec![0.0f32; tp * hp * wp * 3];
    for f in 0..tp {
        for y in 0..hp {
            for x in 0..wp {
                for c in 0..3usize {
                    let v = if y < hi && x < wi {
                        let src_f = f.min(ti - 1);
                        let off = ((src_f * hi + y) * wi + x) * 3 + c;
                        rgb_u8[off] as f32 * (2.0 / 255.0) - 1.0
                    } else {
                        -1.0
                    };
                    out[((f * hp + y) * wp + x) * 3 + c] = bf16(v);
                }
            }
        }
    }
    out
}

/// RGB u8 -> f32 normalized [-1, 1] (color-fix style image).
pub fn rgb_u8_to_f32_norm_ref(rgb_u8: &[u8], out: &mut [f32]) {
    for (i, &v) in rgb_u8.iter().enumerate() {
        out[i] = v as f32 * (2.0 / 255.0) - 1.0;
    }
}

/// f32 [-1,1] -> u8 RGB with crop and round-to-nearest-even (mirrors `rintf`).
pub fn f32_to_rgb_u8_ref(
    in_f32: &[f32],
    t: i32,
    h_in: i32,
    w_in: i32,
    h_out: i32,
    w_out: i32,
) -> Vec<u8> {
    let mut out = vec![0u8; t as usize * h_out as usize * w_out as usize * 3];
    for f in 0..t {
        for y in 0..h_out {
            for x in 0..w_out {
                for c in 0..3i32 {
                    let s_off = (((f * h_in + y) * w_in + x) * 3 + c) as usize;
                    let u01 = ((in_f32[s_off] + 1.0) * 0.5).clamp(0.0, 1.0);
                    let d_off = (((f * h_out + y) * w_out + x) * 3 + c) as usize;
                    out[d_off] = (u01 * 255.0).round_ties_even().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    out
}

/// Convenience: `K_VAE_SCALE` reciprocal used before decoder conv_in.
pub fn inv_vae_scale() -> f32 {
    1.0 / K_VAE_SCALE
}

// ---------------------------------------------------------------------------
// RGB frame resize (Lanczos3, reference `models/common/fit.cpp` `fit_frames`).
// ---------------------------------------------------------------------------

const FIT_PRECISION_BITS: i32 = 32 - 8 - 2;

#[derive(Debug, Clone)]
struct LanczosTaps {
    size: usize,
    first: Vec<i32>,
    count: Vec<i32>,
    weight: Vec<i32>,
}

fn lanczos_sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let p = x * std::f64::consts::PI;
        p.sin() / p
    }
}

fn lanczos_kernel(x: f64) -> f64 {
    if (-3.0..3.0).contains(&x) {
        lanczos_sinc(x) * lanczos_sinc(x / 3.0)
    } else {
        0.0
    }
}

fn make_taps(in_len: i32, out_len: i32) -> LanczosTaps {
    let scale = in_len as f64 / out_len as f64;
    let filterscale = scale.max(1.0);
    let support = 3.0 * filterscale;
    let size = (support.ceil() as i32) * 2 + 1;
    let size_u = size as usize;
    let mut first = vec![0i32; out_len as usize];
    let mut count = vec![0i32; out_len as usize];
    let mut weight = vec![0i32; out_len as usize * size_u];
    let mut k = vec![0f64; size_u];
    for i in 0..out_len {
        let center = (i as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let lo = ((center - support + 0.5) as i32).max(0);
        let n = ((center + support + 0.5) as i32).min(in_len) - lo;
        let mut total = 0.0f64;
        for x in 0..n as usize {
            let v = lanczos_kernel(((x as i32 + lo) as f64 - center + 0.5) * ss);
            k[x] = v;
            total += v;
        }
        for x in 0..n as usize {
            let v = if total != 0.0 { k[x] / total } else { k[x] };
            let scaled = if v < 0.0 {
                -0.5 + v * (1 << FIT_PRECISION_BITS) as f64
            } else {
                0.5 + v * (1 << FIT_PRECISION_BITS) as f64
            };
            weight[i as usize * size_u + x] = scaled as i32;
        }
        first[i as usize] = lo;
        count[i as usize] = n;
    }
    LanczosTaps {
        size: size_u,
        first,
        count,
        weight,
    }
}

fn fit_clip8(v: i32) -> u8 {
    (v >> FIT_PRECISION_BITS).clamp(0, 255) as u8
}

fn resample_rows(
    input: &[u8],
    in_w: usize,
    rows: usize,
    t: &LanczosTaps,
    out_w: usize,
    out: &mut [u8],
) {
    for y in 0..rows {
        let src = &input[y * in_w * 3..(y + 1) * in_w * 3];
        let dst = &mut out[y * out_w * 3..(y + 1) * out_w * 3];
        for x in 0..out_w {
            let k = &t.weight[x * t.size..x * t.size + t.size];
            let first = t.first[x] as usize;
            let cnt = t.count[x] as usize;
            for c in 0..3 {
                let mut sum = 1 << (FIT_PRECISION_BITS - 1);
                for i in 0..cnt {
                    sum += src[(first + i) * 3 + c] as i32 * k[i];
                }
                dst[x * 3 + c] = fit_clip8(sum);
            }
        }
    }
}

fn resample_columns(input: &[u8], w: usize, t: &LanczosTaps, out_h: usize, out: &mut [u8]) {
    let row_elems = w * 3;
    for y in 0..out_h {
        let k = &t.weight[y * t.size..y * t.size + t.size];
        let first = t.first[y] as usize;
        let cnt = t.count[y] as usize;
        let dst = &mut out[y * row_elems..(y + 1) * row_elems];
        for x in 0..row_elems {
            let mut sum = 1 << (FIT_PRECISION_BITS - 1);
            for i in 0..cnt {
                sum += input[(first + i) * row_elems + x] as i32 * k[i];
            }
            dst[x] = fit_clip8(sum);
        }
    }
}

fn lanczos_into(rgb: &[u8], width: usize, height: usize, w: usize, h: usize, out: &mut [u8]) {
    let rows_first = !(height > h && (height - h) > (width.saturating_sub(w)) * 2);
    let do_x = w != width;
    let do_y = h != height;
    if !do_x && !do_y {
        out[..h * w * 3].copy_from_slice(&rgb[..h * w * 3]);
        return;
    }
    if !do_y {
        let tx = make_taps(width as i32, w as i32);
        resample_rows(rgb, width, height, &tx, w, out);
        return;
    }
    if !do_x {
        let ty = make_taps(height as i32, h as i32);
        resample_columns(rgb, width, &ty, h, out);
        return;
    }
    let tx = make_taps(width as i32, w as i32);
    let ty = make_taps(height as i32, h as i32);
    if rows_first {
        let mut mid = vec![0u8; height * w * 3];
        resample_rows(rgb, width, height, &tx, w, &mut mid);
        resample_columns(&mid, w, &ty, h, out);
    } else {
        let mut mid = vec![0u8; h * width * 3];
        resample_columns(rgb, width, &ty, h, &mut mid);
        resample_rows(&mid, width, h, &tx, w, out);
    }
}

/// Resize packed RGB24 frames with the reference Lanczos3 filter
/// (`reference fit.cpp::fit_frames`). Returns an error message on bad shape.
pub fn fit_frames_lanczos(
    frames: &[u8],
    count: usize,
    width: usize,
    height: usize,
    w: usize,
    h: usize,
) -> Result<Vec<u8>, String> {
    if count == 0 {
        return Err("vae fit: frame count must be positive".into());
    }
    if width == 0 || height == 0 || w == 0 || h == 0 {
        return Err(format!(
            "vae fit: frames {width}x{height} -> {w}x{h} has invalid dimensions"
        ));
    }
    let in_stride = width * height * 3;
    let out_stride = w * h * 3;
    if frames.len() < count * in_stride {
        return Err("vae fit: input buffer too small".into());
    }
    if width == w && height == h {
        return Ok(frames[..count * out_stride].to_vec());
    }
    let mut out = vec![0u8; count * out_stride];
    for f in 0..count {
        let src = &frames[f * in_stride..(f + 1) * in_stride];
        lanczos_into(
            src,
            width,
            height,
            w,
            h,
            &mut out[f * out_stride..(f + 1) * out_stride],
        );
    }
    Ok(out)
}
