//! Schedules, RoPE layouts and tiling/window arithmetic for RelayVSR.

use super::config::*;
use crate::norm::to_bf16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashWindow {
    pub first: usize,
    pub last: usize,
    /// Whether output frames are emitted for this window. First window emits all,
    /// later windows skip `first` (emitted by the previous window).
    pub emit_first: bool,
}

impl FlashWindow {
    pub fn should_emit(&self, frame: usize) -> bool {
        frame >= self.first && frame <= self.last && (self.emit_first || frame > self.first)
    }
    pub fn emitted_frames(&self) -> usize {
        if self.last < self.first {
            0
        } else {
            self.last - self.first + 1 - usize::from(!self.emit_first)
        }
    }
}

/// Keyframe indices for RelayVSR: every `interval` frames plus the final frame.
pub fn relay_keyframes(frames: usize, interval: usize) -> Result<Vec<usize>, String> {
    if frames == 0 || interval == 0 {
        return Err("relay_keyframes: frames and interval must be positive".into());
    }
    let mut kf = Vec::new();
    let mut f = 0usize;
    while f + 1 < frames {
        kf.push(f);
        f = f.saturating_add(interval);
    }
    kf.push(frames - 1);
    Ok(kf)
}

/// Latent size for an input `height x width`: ceil to the latent stride and round to even.
pub fn relay_latent_size(
    height: usize,
    width: usize,
    latent_stride: i32,
) -> Result<(usize, usize), String> {
    if height == 0 || width == 0 || latent_stride <= 0 {
        return Err("relay_latent_size: non-positive dims".into());
    }
    let stride = latent_stride as usize * 2;
    let h_lat = ((height + stride - 1) / stride) * 2;
    let w_lat = ((width + stride - 1) / stride) * 2;
    Ok((h_lat, w_lat))
}

/// Number of keyframes processed per DiT chunk (clamped to at least one).
pub fn relay_chunk_size(num_keyframes: usize, hp: usize, wp: usize) -> Result<usize, String> {
    if num_keyframes == 0 || hp == 0 || wp == 0 {
        return Err("relay_chunk_size: non-positive dims".into());
    }
    let tokens = hp
        .checked_mul(wp)
        .ok_or_else(|| "relay_chunk_size: token overflow".to_string())?;
    let chunk = (WAN_CHUNK_TOKENS as usize / tokens).max(1);
    if num_keyframes <= chunk + WAN_CACHE_KEYFRAMES as usize {
        Ok(num_keyframes)
    } else {
        Ok(chunk)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCacheUpdate {
    /// Number of past frames used by the attention of this chunk.
    pub past: usize,
    /// Number of newest current frames stored into the cache.
    pub store_new: usize,
    /// Number of oldest cached frames retained (copied down to slot 0).
    pub keep_old: usize,
    /// Source cache frame index of the retained suffix.
    pub src0: usize,
    /// Destination frame index for the newly stored frames.
    pub dst_offset: usize,
    /// First source frame of the current chunk that gets stored.
    pub src_frame0: usize,
}

/// KV cache shift parameters for a chunk starting at `start` with `fc` frames.
/// `multi_chunk` controls whether the cache exists at all (only multi-chunk forwards store).
pub fn kv_cache_update(start: usize, fc: usize, multi_chunk: bool) -> KvCacheUpdate {
    let past = start.min((WAN_CONTEXT_FRAMES - 1) as usize);
    let max_past = (WAN_CONTEXT_FRAMES - 1) as usize;
    if !multi_chunk {
        return KvCacheUpdate {
            past: 0,
            store_new: 0,
            keep_old: 0,
            src0: 0,
            dst_offset: 0,
            src_frame0: fc,
        };
    }
    let store_new = fc.min(max_past);
    let keep_old = past.min(max_past - store_new);
    let src0 = past - keep_old;
    KvCacheUpdate {
        past,
        store_new,
        keep_old,
        src0,
        dst_offset: keep_old,
        src_frame0: fc - store_new,
    }
}

/// Emit-only (no separate cache store) helper for caller convenience:
/// returns `(past, store_kv)`.
pub fn kv_past_and_store(
    start: usize,
    end: usize,
    k_frames: usize,
    multi_chunk: bool,
) -> (usize, bool) {
    let past = start.min((WAN_CONTEXT_FRAMES - 1) as usize);
    let store_kv = multi_chunk && end < k_frames;
    let _ = (past, store_kv);
    (past, multi_chunk && end < k_frames)
}

/// Flash VAE decoding windows over the global keyframes.
pub fn flash_decode_windows(keyframes: &[usize]) -> Result<Vec<FlashWindow>, String> {
    if keyframes.is_empty() {
        return Err("flash_decode_windows: empty keyframes".into());
    }
    for w in keyframes.windows(2) {
        if w[1] <= w[0] {
            return Err("flash_decode_windows: keyframes must be strictly increasing".into());
        }
    }
    let num_kf = keyframes.len();
    let num_windows = if num_kf > 1 { num_kf - 1 } else { 1 };
    let mut out = Vec::with_capacity(num_windows);
    for win in 0..num_windows {
        let first = keyframes[win];
        let last = if num_kf > 1 {
            keyframes[win + 1]
        } else {
            keyframes[0]
        };
        out.push(FlashWindow {
            first,
            last,
            emit_first: win == 0,
        });
    }
    Ok(out)
}

/// `sinusoidal_embedding_1d`: half cos, half sin, using f64 powers/angles cast to f32.
pub fn sinusoidal_embedding_1d_f32(dim: usize, position: f32) -> Result<Vec<f32>, String> {
    if dim == 0 || dim % 2 != 0 {
        return Err("sinusoidal_embedding_1d: dim must be positive even".into());
    }
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    let pos = position as f64;
    for i in 0..half {
        let omega = 10000f64.powf(-(i as f64) / (half as f64));
        let arg = pos * omega;
        out[i] = arg.cos() as f32;
        out[half + i] = arg.sin() as f32;
    }
    Ok(out)
}

pub fn sinusoidal_embedding_1d_bf16(dim: usize, position: f32) -> Result<Vec<u16>, String> {
    Ok(sinusoidal_embedding_1d_f32(dim, position)?
        .into_iter()
        .map(|v| (to_bf16(v).to_bits() >> 16) as u16)
        .collect())
}

fn axis_omegas(axis_dim: usize, theta: f64) -> Vec<f64> {
    let pairs = axis_dim / 2;
    (0..pairs)
        .map(|i| 1.0 / theta.powf(2.0 * i as f64 / axis_dim as f64))
        .collect()
}

fn emit_rope_3d<F>(
    frames: usize,
    hp: usize,
    wp: usize,
    axes: [usize; 3],
    theta: f64,
    t_fn: F,
) -> Vec<[f32; 2]>
where
    F: Fn(usize) -> f64,
{
    let om_t = axis_omegas(axes[0], theta);
    let om_h = axis_omegas(axes[1], theta);
    let om_w = axis_omegas(axes[2], theta);
    let pt = om_t.len();
    let ph = om_h.len();
    let pw = om_w.len();
    let pairs = pt + ph + pw;
    let mut out = vec![[0.0f32; 2]; frames * hp * wp * pairs];
    let mut dst = 0usize;
    for t in 0..frames {
        let tv = t_fn(t);
        let rt: Vec<[f32; 2]> = om_t
            .iter()
            .map(|&o| {
                let a = tv * o;
                [a.cos() as f32, a.sin() as f32]
            })
            .collect();
        for h in 0..hp {
            let rh: Vec<[f32; 2]> = om_h
                .iter()
                .map(|&o| {
                    let a = h as f64 * o;
                    [a.cos() as f32, a.sin() as f32]
                })
                .collect();
            for w in 0..wp {
                out[dst..dst + pt].copy_from_slice(&rt);
                out[dst + pt..dst + pt + ph].copy_from_slice(&rh);
                for (i, &o) in om_w.iter().enumerate() {
                    let a = w as f64 * o;
                    out[dst + pt + ph + i] = [a.cos() as f32, a.sin() as f32];
                }
                dst += pairs;
            }
        }
    }
    out
}

/// DiT 3D RoPE table, row-major `[frames * hp * wp][64]` float2 (cos, sin).
pub fn build_dit_rope_3d(frames: usize, hp: usize, wp: usize) -> Result<Vec<[f32; 2]>, String> {
    if frames == 0 || hp == 0 || wp == 0 {
        return Err("build_dit_rope_3d: non-positive dims".into());
    }
    Ok(emit_rope_3d(
        frames,
        hp,
        wp,
        [
            DIT_ROPE_AXES[0] as usize,
            DIT_ROPE_AXES[1] as usize,
            DIT_ROPE_AXES[2] as usize,
        ],
        ROPE_THETA,
        |t| t as f64,
    ))
}

/// Flash VAE 3D RoPE table for a fixed temporal coordinate (`0` current, `-1` past),
/// row-major `[h_lat * w_lat][32]` float2.
pub fn build_flash_rope_3d(
    t_val: i32,
    h_lat: usize,
    w_lat: usize,
) -> Result<Vec<[f32; 2]>, String> {
    if h_lat == 0 || w_lat == 0 {
        return Err("build_flash_rope_3d: non-positive dims".into());
    }
    Ok(emit_rope_3d(
        1,
        h_lat,
        w_lat,
        [
            FLASH_ROPE_AXES[0] as usize,
            FLASH_ROPE_AXES[1] as usize,
            FLASH_ROPE_AXES[2] as usize,
        ],
        ROPE_THETA,
        |_| t_val as f64,
    ))
}

/// Convert conv OIHW `[co, ci, kh, kw]` into OHWI `[co, kh, kw, ci]` byte-for-byte (bf16 bits).
pub fn transpose_conv2d_oihw_to_ohwi_u16(
    src: &[u16],
    c_out: usize,
    c_in: usize,
    kh: usize,
    kw: usize,
) -> Vec<u16> {
    assert_eq!(src.len(), c_out * c_in * kh * kw);
    let mut dst = vec![0u16; src.len()];
    for co in 0..c_out {
        for ci in 0..c_in {
            for y in 0..kh {
                for x in 0..kw {
                    let s = ((co * c_in + ci) * kh + y) * kw + x;
                    let d = ((co * kh + y) * kw + x) * c_in + ci;
                    dst[d] = src[s];
                }
            }
        }
    }
    dst
}

/// Window bounds on one spatial dimension, matching `window2d.cu`.
/// Returns `(lo, span)` so key coordinates are `lo <= k < lo + span`.
pub fn window1d_bounds(q: i32, dim: i32, raw_win: i32, clamp: bool) -> (i32, i32) {
    let w = if clamp { raw_win.min(dim) } else { raw_win };
    let half = w >> 1;
    if clamp {
        let max_lo = (dim - w).max(0);
        let lo = (q - half).clamp(0, max_lo.max(0));
        (lo, w)
    } else {
        let lo = (q - half).max(0);
        let hi = (q - half + w).min(dim);
        (lo, (hi - lo).max(0))
    }
}

/// Window rectangle `(y_lo, y_span, x_lo, x_span)` for a query at `(qy, qx)`.
pub fn window2d_bounds(
    qy: i32,
    qx: i32,
    height: i32,
    width: i32,
    win_h: i32,
    win_w: i32,
    clamp: bool,
) -> (i32, i32, i32, i32) {
    let (yl, ys) = window1d_bounds(qy, height, win_h, clamp);
    let (xl, xs) = window1d_bounds(qx, width, win_w, clamp);
    (yl, ys, xl, xs)
}
