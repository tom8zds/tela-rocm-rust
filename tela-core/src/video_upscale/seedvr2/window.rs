//! SeedVR2 windowing, temporal chunking and spatial tiling schedules.
//!
//! Direct port of `reference/tela/native/src/models/seedvr2/window.cpp`.

use super::config::*;
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WindowSlice {
    pub t0: i32,
    pub t1: i32,
    pub h0: i32,
    pub h1: i32,
    pub w0: i32,
    pub w1: i32,
}

impl WindowSlice {
    pub fn ft(&self) -> i32 {
        self.t1 - self.t0
    }
    pub fn fh(&self) -> i32 {
        self.h1 - self.h0
    }
    pub fn fw(&self) -> i32 {
        self.w1 - self.w0
    }
    pub fn tokens(&self) -> i32 {
        self.ft() * self.fh() * self.fw()
    }
}

/// Row metadata packed for GPU kernels (matches reference `WindowRowMeta` field order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct WindowRowMeta {
    pub src_idx: i32,
    pub ft: i16,
    pub fh: i16,
    pub fw: i16,
    pub win_t: i16,
    pub win_h: i16,
    pub win_w: i16,
    pub is_txt: i16,
    pub pad: i16,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WindowPlan {
    pub t: i32,
    pub h: i32,
    pub w: i32,
    pub txt_len: i32,
    pub shifted: bool,
    pub num_windows: i32,
    pub total_rows: i32,
    pub windows: Vec<WindowSlice>,
    pub cu_seqlens: Vec<i32>,
    pub row_meta: Vec<WindowRowMeta>,
    pub vid_scatter_src: Vec<i32>,
    pub txt_win_offsets: Vec<i32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TemporalChunk {
    pub start: i32,
    pub len: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TileRange {
    pub y0: i32,
    pub y1: i32,
    pub x0: i32,
    pub x1: i32,
}

pub fn round_half_to_even(v: f64) -> i32 {
    let fl = v.floor();
    let frac = v - fl;
    if frac < 0.5 {
        fl as i32
    } else if frac > 0.5 {
        (fl + 1.0) as i32
    } else {
        let n = fl as i64;
        (if n & 1 == 0 { n } else { n + 1 }) as i32
    }
}

pub fn pad_spatial_dims(h: i32, w: i32, factor: i32) -> (i32, i32) {
    let pad_h = (factor - (h % factor)) % factor;
    let pad_w = (factor - (w % factor)) % factor;
    (h + pad_h, w + pad_w)
}

pub fn pad_temporal_frames(frames: i32) -> i32 {
    if frames <= 1 {
        return frames.max(0);
    }
    if frames <= 4 {
        return 5;
    }
    let rem = (frames - 1) % 4;
    if rem == 0 {
        frames
    } else {
        frames + (4 - rem)
    }
}

pub fn make_windows(t: i32, h: i32, w: i32, shifted: bool) -> Vec<WindowSlice> {
    if t <= 0 || h <= 0 || w <= 0 {
        return Vec::new();
    }
    let scale = ((K_720P_REF_AREA as f64) / (h as f64 * w as f64)).sqrt();
    let resized_h = (round_half_to_even(h as f64 * scale)).max(1);
    let resized_w = (round_half_to_even(w as f64 * scale)).max(1);
    let wh = ((resized_h + K_WIN_NH - 1) / K_WIN_NH).max(1);
    let ww = ((resized_w + K_WIN_NW - 1) / K_WIN_NW).max(1);
    let wt = ((t.min(K_MAX_TEMPORAL_WINDOW) + K_WIN_NT - 1) / K_WIN_NT).max(1);

    let mut out = Vec::new();
    if !shifted {
        let nt = (t + wt - 1) / wt;
        let nh = (h + wh - 1) / wh;
        let nw = (w + ww - 1) / ww;
        for iw in 0..nw {
            let w0 = iw * ww;
            let w1 = ((iw + 1) * ww).min(w);
            if w1 <= w0 {
                continue;
            }
            for ih in 0..nh {
                let h0 = ih * wh;
                let h1 = ((ih + 1) * wh).min(h);
                if h1 <= h0 {
                    continue;
                }
                for it in 0..nt {
                    let t0 = it * wt;
                    let t1 = ((it + 1) * wt).min(t);
                    if t1 <= t0 {
                        continue;
                    }
                    out.push(WindowSlice {
                        t0,
                        t1,
                        h0,
                        h1,
                        w0,
                        w1,
                    });
                }
            }
        }
        return out;
    }

    let st = if wt < t { 0.5 } else { 0.0 };
    let sh = if wh < h { 0.5 } else { 0.0 };
    let sw = if ww < w { 0.5 } else { 0.0 };
    let nt = if st > 0.0 {
        ((t as f64 - st) / wt as f64).ceil() as i32 + 1
    } else {
        1
    };
    let nh = if sh > 0.0 {
        ((h as f64 - sh) / wh as f64).ceil() as i32 + 1
    } else {
        1
    };
    let nw = if sw > 0.0 {
        ((w as f64 - sw) / ww as f64).ceil() as i32 + 1
    } else {
        1
    };
    for iw in 0..nw {
        let w0 = ((iw as f64 - sw) * ww as f64) as i32;
        let w0 = w0.max(0);
        let w1 = (((iw as f64 - sw + 1.0) * ww as f64) as i32).min(w);
        if w1 <= w0 {
            continue;
        }
        for ih in 0..nh {
            let h0 = (((ih as f64 - sh) * wh as f64) as i32).max(0);
            let h1 = (((ih as f64 - sh + 1.0) * wh as f64) as i32).min(h);
            if h1 <= h0 {
                continue;
            }
            for it in 0..nt {
                let t0 = (((it as f64 - st) * wt as f64) as i32).max(0);
                let t1 = (((it as f64 - st + 1.0) * wt as f64) as i32).min(t);
                if t1 <= t0 {
                    continue;
                }
                out.push(WindowSlice {
                    t0,
                    t1,
                    h0,
                    h1,
                    w0,
                    w1,
                });
            }
        }
    }
    out
}

pub fn build_window_plan(t: i32, h: i32, w: i32, txt_len: i32, shifted: bool) -> WindowPlan {
    let mut plan = WindowPlan {
        t,
        h,
        w,
        txt_len,
        shifted,
        ..WindowPlan::default()
    };
    if txt_len <= 0 || t <= 0 || h <= 0 || w <= 0 {
        return plan;
    }
    plan.windows = make_windows(t, h, w, shifted);
    plan.num_windows = plan.windows.len() as i32;
    let total_vid = t * h * w;
    plan.total_rows = total_vid + plan.num_windows * txt_len;
    plan.cu_seqlens.reserve(plan.num_windows as usize + 1);
    plan.row_meta.reserve(plan.total_rows as usize);
    plan.vid_scatter_src.resize(total_vid as usize, -1);
    plan.txt_win_offsets.reserve(plan.num_windows as usize);
    let mut cursor = 0i32;
    plan.cu_seqlens.push(0);
    for ws in &plan.windows {
        let wt = ws.ft() as i16;
        let wh = ws.fh() as i16;
        let ww = ws.fw() as i16;
        for tt in ws.t0..ws.t1 {
            for hh in ws.h0..ws.h1 {
                for wwi in ws.w0..ws.w1 {
                    let orig_idx = (tt * h + hh) * w + wwi;
                    plan.vid_scatter_src[orig_idx as usize] = cursor;
                    plan.row_meta.push(WindowRowMeta {
                        src_idx: orig_idx,
                        ft: (tt - ws.t0) as i16,
                        fh: (hh - ws.h0) as i16,
                        fw: (wwi - ws.w0) as i16,
                        win_t: wt,
                        win_h: wh,
                        win_w: ww,
                        is_txt: 0,
                        pad: 0,
                    });
                    cursor += 1;
                }
            }
        }
        plan.txt_win_offsets.push(cursor);
        for p in 0..txt_len {
            plan.row_meta.push(WindowRowMeta {
                src_idx: p,
                ft: p as i16,
                fh: 0,
                fw: 0,
                win_t: txt_len as i16,
                win_h: 0,
                win_w: 0,
                is_txt: 1,
                pad: 0,
            });
            cursor += 1;
        }
        plan.cu_seqlens.push(cursor);
    }
    plan
}

pub fn make_temporal_chunks(
    t_lat: i32,
    batch_frames: i32,
    overlap: i32,
    effective_overlap: &mut i32,
) -> Vec<TemporalChunk> {
    *effective_overlap = 0;
    if t_lat <= 0 || overlap < 0 {
        return Vec::new();
    }
    let t_pixel = 4 * (t_lat - 1) + 1;
    if batch_frames <= 0 || t_pixel <= batch_frames {
        return vec![TemporalChunk {
            start: 0,
            len: t_lat,
        }];
    }
    if (batch_frames - 1) % 4 != 0 {
        return Vec::new();
    }
    let chunk_lat = (batch_frames - 1) / 4 + 1;
    *effective_overlap = overlap.min(chunk_lat - 1);
    let step = chunk_lat - *effective_overlap;
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < t_lat {
        let end = (start + chunk_lat).min(t_lat);
        chunks.push(TemporalChunk {
            start,
            len: end - start,
        });
        if end >= t_lat {
            break;
        }
        start += step;
    }
    chunks
}

pub fn hann_crossfade_weights(fade: i32) -> Vec<f32> {
    if fade <= 0 {
        return Vec::new();
    }
    if fade == 1 {
        return vec![1.0];
    }
    let mut w = Vec::with_capacity(fade as usize);
    for i in 0..fade {
        let t = i as f64 / (fade - 1) as f64;
        let ramp = ((t - 1.0 / 3.0) / (1.0 / 3.0)).clamp(0.0, 1.0);
        w.push((0.5 + 0.5 * (PI * ramp).cos()) as f32);
    }
    w
}

fn round_up(v: usize, align: usize) -> usize {
    if align <= 1 {
        v
    } else {
        v.div_ceil(align) * align
    }
}

fn build_grid_tiles(h: i32, w: i32, ny: i32, nx: i32, ov: i32, align: i32) -> Vec<TileRange> {
    let axis_ranges = |len: i32, n: i32| -> Vec<(i32, i32)> {
        let mut out = Vec::new();
        if n <= 1 {
            out.push((0, len));
            return out;
        }
        let eff_ov = ov.min((len / (n + 1)).max(0));
        let ti = len.min(round_up(
            ((len + (n - 1) * eff_ov + n - 1) / n) as usize,
            align.max(1) as usize,
        ) as i32);
        let stride = (ti - eff_ov).max(align);
        let mut p0 = 0;
        while p0 < len {
            let mut start = p0;
            let p1 = (start + ti).min(len);
            if start > 0 && (p1 - start) <= eff_ov {
                break;
            }
            if p1 == len && start > 0 {
                let aligned_len = round_up((p1 - start) as usize, align.max(1) as usize) as i32;
                start = (len - aligned_len).max(0);
            }
            out.push((start, p1));
            if p1 >= len {
                break;
            }
            p0 += stride;
        }
        out
    };
    let ys = axis_ranges(h, ny);
    let xs = axis_ranges(w, nx);
    let mut out = Vec::with_capacity(ys.len() * xs.len());
    for &(y0, y1) in &ys {
        for &(x0, x1) in &xs {
            out.push(TileRange { y0, y1, x0, x1 });
        }
    }
    out
}

fn make_cosine_ramp(steps: i32) -> Vec<f32> {
    if steps <= 0 {
        return Vec::new();
    }
    if steps == 1 {
        return vec![0.0];
    }
    (0..steps)
        .map(|i| {
            let t = i as f64 / (steps - 1) as f64;
            (0.5 - 0.5 * (t * PI).cos()) as f32
        })
        .collect()
}

pub fn build_tile_ranges(
    h: i32,
    w: i32,
    ti_h: i32,
    ti_w: i32,
    ov_h: i32,
    ov_w: i32,
) -> Vec<TileRange> {
    let stride_h = (ti_h - ov_h).max(1);
    let stride_w = (ti_w - ov_w).max(1);
    let mut out = Vec::new();
    let mut y0 = 0;
    while y0 < h {
        let y1 = (y0 + ti_h).min(h);
        if y0 > 0 && (y1 - y0) <= ov_h {
            y0 += stride_h;
            continue;
        }
        let mut x0 = 0;
        while x0 < w {
            let x1 = (x0 + ti_w).min(w);
            if !(x0 > 0 && (x1 - x0) <= ov_w) {
                out.push(TileRange { y0, y1, x0, x1 });
            }
            x0 += stride_w;
        }
        y0 += stride_h;
    }
    out
}

pub fn pick_auto_tile_grid(
    h: i32,
    w: i32,
    ov: i32,
    align: i32,
    budget_bytes: usize,
    measure_tile_bytes: &dyn Fn(i32, i32) -> usize,
) -> Vec<TileRange> {
    if measure_tile_bytes(h, w) <= budget_bytes {
        return vec![TileRange {
            y0: 0,
            y1: h,
            x0: 0,
            x1: w,
        }];
    }
    struct Cand {
        area: usize,
        n_tiles: usize,
        tiles: Vec<TileRange>,
        max_h: i32,
        max_w: i32,
    }
    let mut cands = Vec::new();
    for ny in 1..=8 {
        for nx in 1..=8 {
            if ny == 1 && nx == 1 {
                continue;
            }
            let tiles = build_grid_tiles(h, w, ny, nx, ov, align);
            let mut area = 0usize;
            let mut mh = 0i32;
            let mut mw = 0i32;
            for t in &tiles {
                mh = mh.max(t.y1 - t.y0);
                mw = mw.max(t.x1 - t.x0);
                area += ((t.y1 - t.y0) as usize) * ((t.x1 - t.x0) as usize);
            }
            let n_tiles = tiles.len();
            cands.push(Cand {
                area,
                n_tiles,
                tiles,
                max_h: mh,
                max_w: mw,
            });
        }
    }
    cands.sort_by(|a, b| a.area.cmp(&b.area).then_with(|| a.n_tiles.cmp(&b.n_tiles)));
    for c in cands {
        if measure_tile_bytes(c.max_h, c.max_w) <= budget_bytes {
            return c.tiles;
        }
    }
    let ti = (align * 4).max(256);
    build_tile_ranges(h, w, ti, ti, ov.min(ti - align), ov.min(ti - align))
}

#[allow(clippy::too_many_arguments)]
pub fn accumulate_tile_weights(
    tile_h: i32,
    tile_w: i32,
    ys: i32,
    xs: i32,
    has_top: bool,
    has_bottom: bool,
    has_left: bool,
    has_right: bool,
    full_w: i32,
    blend_ov: i32,
    wh: &mut Vec<f32>,
    ww: &mut Vec<f32>,
    weight_acc: &mut [f32],
) {
    let cur_ov_h = blend_ov.min(tile_h / 2);
    let cur_ov_w = blend_ov.min(tile_w / 2);
    wh.clear();
    wh.resize(tile_h as usize, 1.0);
    ww.clear();
    ww.resize(tile_w as usize, 1.0);
    if cur_ov_h > 0 {
        let r = make_cosine_ramp(cur_ov_h);
        if has_top {
            wh[..cur_ov_h as usize].copy_from_slice(&r);
        }
        if has_bottom {
            for i in 0..cur_ov_h as usize {
                wh[(tile_h as usize - cur_ov_h as usize) + i] = 1.0 - r[i];
            }
        }
    }
    if cur_ov_w > 0 {
        let r = make_cosine_ramp(cur_ov_w);
        if has_left {
            ww[..cur_ov_w as usize].copy_from_slice(&r);
        }
        if has_right {
            for i in 0..cur_ov_w as usize {
                ww[(tile_w as usize - cur_ov_w as usize) + i] = 1.0 - r[i];
            }
        }
    }
    for y in 0..tile_h as usize {
        let wy = wh[y];
        let row = (ys as usize + y) * full_w as usize + xs as usize;
        for x in 0..tile_w as usize {
            weight_acc[row + x] += wy * ww[x];
        }
    }
}
