//! H3 INT8 video VAE. Batch linear projections within a strip but keep
//! independent 7-token temporal windows and attention domains per tile.
use crate::{
    hip_error,
    vae_gpu::{f16_bits, hip_vae_attn, hip_vae_gemm, hip_vae_qkv_rope, split_tiles},
    video_execution::VideoExecution,
    DeviceBuffer as Buf,
};
use std::{ffi::c_void, ptr::null};
use tela_core::{
    video::{inspect_video_vae, Geometry},
    MappedSafeTensors,
};
type Result<T> = std::result::Result<T, String>;
type In = *const c_void;
type Out = *mut c_void;
const D: usize = 2048;
const WINDOW: usize = 7;
const FRAMES: usize = 22;
extern "C" {
    fn tela_vd_project_async(a: In, b: In, acc: *mut f32, rows: i32) -> i32;
    fn tela_vd_prepare_half(x: In, q: Out, sx: Out, rows: i32, k: i32) -> i32;
    fn tela_vd_prepare_row(x: In, q: Out, sx: Out, rows: i32, k: i32) -> i32;
    fn hip_convrot_prepare_enqueue(
        x: *const f32,
        h: *const f64,
        xr: *mut f64,
        m: i32,
        k: i32,
        q: Out,
        sx: *mut f32,
    ) -> i32;
    fn hip_convrot_gemm_i8_pipeline_enqueue(
        q: In,
        codes: In,
        acc: Out,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    fn hip_video_attn4(q: In, k: In, v: In, out: Out, rows: i32, native: i32) -> i32;
    fn tela_vd_linear(
        x: In,
        w: In,
        sx: In,
        sw: In,
        bias: In,
        y: Out,
        residual: In,
        m: i32,
        n: i32,
        k: i32,
        mode: i32,
    ) -> i32;
    fn tela_vd_embed(z: In, p: In, x: Out, cells: i32) -> i32;
    fn tela_vd_norm(x: In, w: In, b: In, y: Out, rows: i32) -> i32;
    fn tela_vd_finish(
        a: In,
        sx: In,
        sw: In,
        b: In,
        y: Out,
        scale: In,
        m: i32,
        n: i32,
        mode: i32,
    ) -> i32;
    fn tela_vd_widen(x: In, y: Out, n: i32) -> i32;
    fn tela_vd_pixels(proj: In, b: In, out: Out, h: i32, w: i32) -> i32;
}
fn check(rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(hip_error(rc))
    }
}
fn floats(st: &MappedSafeTensors, key: &str, n: usize) -> Result<Vec<f32>> {
    let v = st.f32_any(key).map_err(|e| e.to_string())?;
    if v.len() != n {
        return Err(format!("wrong length for {key}"));
    }
    Ok(v)
}
struct Linear {
    w: Buf,
    scale: Buf,
    bias: Buf,
    n: usize,
    k: usize,
}
struct Layer {
    qkv: Linear,
    out: Linear,
    w1: Linear,
    w2: Linear,
    n1: Buf,
    n2: Buf,
    s1: Buf,
    s2: Buf,
}
struct Decoder {
    embed: Buf,
    layers: Vec<Layer>,
    norm: Buf,
    bias: Buf,
    proj: Buf,
    proj_bias: Buf,
}
struct Work {
    m: usize,
    sync: bool,
    attn4: bool,
    ck: bool,
    dpp: bool,
    fused: bool,
    direct_half: bool,
    src: Buf,
    xr: Option<Buf>,
    codes: Buf,
    sx: Buf,
    acc: Buf,
}
// CK attention is scoped to one tile. Norm and linear layers use the
// entire batch. In the direct path only the two normalized inputs use src.
fn source_bytes(rows: usize, batch: usize, direct: bool, ck: bool) -> Result<usize> {
    let width = if direct { D } else { 8192 };
    let attention = if ck {
        crate::video_kitchen::vae_bytes(rows)?
    } else {
        0
    };
    Ok((rows * batch * width * 4).max(attention))
}
impl Work {
    fn new(rows: usize, batch: usize, execution: VideoExecution) -> Result<Self> {
        let m = rows * batch;
        let direct_half = execution.is_accelerated() && execution.vae_row && !execution.vae_sync;
        Ok(Self {
            m,
            sync: execution.vae_sync,
            attn4: execution.vae_attn4,
            ck: execution.vae_ck,
            dpp: execution.vae_dpp,
            fused: execution.vae_fused,
            direct_half,
            src: Buf::new(source_bytes(rows, batch, direct_half, execution.vae_ck)?)?,
            xr: (!execution.vae_row)
                .then(|| Buf::new(m * 8192 * 8))
                .transpose()?,
            codes: Buf::new(m * 8192)?,
            sx: Buf::new(m * 4)?,
            // The final FP16 pixel projection still writes 3072 floats per cell.
            acc: Buf::new(m * if execution.vae_fused { 3072 } else { 16384 } * 4)?,
        })
    }
    fn apply(
        &self,
        l: &Linear,
        x: &Buf,
        norm: Option<&Buf>,
        y: &Buf,
        residual: Option<&Buf>,
    ) -> Result<()> {
        let (m, k, n) = (self.m as i32, l.k as i32, l.n as i32);
        let mode = if residual.is_some() {
            1
        } else if n == 16384 {
            2
        } else {
            0
        };
        if x.bytes < self.m * l.k * 2 || y.bytes < self.m * l.n * if mode == 2 { 1 } else { 2 } {
            return Err("short video VAE buffer".into());
        }
        unsafe {
            if self.direct_half && norm.is_none() {
                check(tela_vd_prepare_half(
                    x.ptr,
                    self.codes.ptr,
                    self.sx.ptr,
                    m,
                    k,
                ))?;
            } else {
                if self.src.bytes < self.m * l.k * 4 || (norm.is_some() && l.k != D) {
                    return Err("short video VAE normalization buffer".into());
                }
                if let Some(weight) = norm {
                    check(tela_vd_norm(x.ptr, weight.ptr, null(), self.src.ptr, m))?;
                } else {
                    check(tela_vd_widen(x.ptr, self.src.ptr, m * k))?;
                }
                if let Some(xr) = &self.xr {
                    let prepare = if self.sync {
                        crate::hip_convrot_prepare
                    } else {
                        hip_convrot_prepare_enqueue
                    };
                    check(prepare(
                        self.src.ptr.cast(),
                        null(),
                        xr.ptr.cast(),
                        m,
                        k,
                        self.codes.ptr,
                        self.sx.ptr.cast(),
                    ))?;
                } else {
                    check(tela_vd_prepare_row(
                        self.src.ptr,
                        self.codes.ptr,
                        self.sx.ptr,
                        m,
                        k,
                    ))?;
                }
            }
            if self.fused {
                return check(tela_vd_linear(
                    self.codes.ptr,
                    l.w.ptr,
                    self.sx.ptr,
                    l.scale.ptr,
                    l.bias.ptr,
                    y.ptr,
                    residual.map_or(null(), |v| v.ptr),
                    m,
                    n,
                    k,
                    mode,
                ));
            }
            if self.acc.bytes < self.m * l.n * 4 {
                return Err("short video VAE accumulator".into());
            }
            let gemm = if self.sync {
                crate::hip_convrot_gemm_i8_pipeline
            } else {
                hip_convrot_gemm_i8_pipeline_enqueue
            };
            check(gemm(self.codes.ptr, l.w.ptr, self.acc.ptr, m, n, k))?;
            check(tela_vd_finish(
                self.acc.ptr,
                self.sx.ptr,
                l.scale.ptr,
                l.bias.ptr,
                y.ptr,
                residual.map_or(null(), |v| v.ptr),
                m,
                n,
                mode,
            ))
        }
    }
}
impl Decoder {
    fn load(st: &MappedSafeTensors) -> Result<Self> {
        inspect_video_vae(st)?;
        let mut params = Vec::new();
        for (key, n) in [
            ("latents_mean", 24),
            ("latents_std", 24),
            ("post_quant_conv.weight", 24 * 24),
            ("post_quant_conv.bias", 24),
            ("decoder.x_embedder.weight", D * 24),
            ("decoder.x_embedder.bias", D),
            ("decoder.register_tokens", 4 * D),
        ] {
            params.extend(floats(st, key, n)?);
        }
        let vector = |key: &str, n| Buf::upload(&floats(st, key, n)?);
        let mut layers = Vec::new();
        for i in 0..36 {
            let p = format!("decoder.transformer_blocks.{i}");
            let load = |name: &str, n, k| -> Result<Linear> {
                let base = format!("{p}.{name}");
                let w = st
                    .bytes(&format!("{base}.weight"))
                    .map_err(|e| e.to_string())?;
                Ok(Linear {
                    n,
                    k,
                    w: Buf::upload(w)?,
                    scale: vector(&format!("{base}.weight_scale"), n)?,
                    bias: vector(&format!("{base}.bias"), n)?,
                })
            };
            layers.push(Layer {
                qkv: load("attn.to_qkv", 6144, D)?,
                out: load("attn.to_out", D, D)?,
                w1: load("ff.w1", 16384, D)?,
                w2: load("ff.w2", D, 8192)?,
                n1: vector(&format!("{p}.norm1.weight"), D)?,
                n2: vector(&format!("{p}.norm2.weight"), D)?,
                s1: vector(&format!("{p}.scale1"), D)?,
                s2: vector(&format!("{p}.scale2"), D)?,
            });
        }
        let proj = floats(st, "decoder.proj_out.weight", 3072 * D)?
            .into_iter()
            .map(f16_bits)
            .collect::<Vec<_>>();
        Ok(Self {
            embed: Buf::upload(&params)?,
            layers,
            norm: vector("decoder.norm_out.weight", D)?,
            bias: vector("decoder.norm_out.bias", D)?,
            proj: Buf::upload(&proj)?,
            proj_bias: vector("decoder.proj_out.bias", 3072)?,
        })
    }
    #[cfg(test)]
    fn tile(&self, z_data: &[f32], tile: &mut TileWork, out: &mut [f32]) -> Result<()> {
        self.batch(z_data, tile, 1, out)
    }
    fn batch(
        &self,
        z_data: &[f32],
        tile: &mut TileWork,
        batch: usize,
        out: &mut [f32],
    ) -> Result<()> {
        if batch == 0 || batch > tile.capacity {
            return Err("video VAE batch exceeds allocation".into());
        }
        let TileWork {
            h,
            w,
            work,
            z,
            cos,
            sin,
            x,
            qkv,
            q,
            k,
            v,
            attn,
            mlp,
            rgb,
            ..
        } = tile;
        let (h, w) = (*h, *w);
        let cells = WINDOW * h * w;
        let rows = cells + 5;
        let pixels = FRAMES * h * 16 * w * 16 * 3;
        if z_data.len() != batch * 24 * cells || out.len() != batch * pixels {
            return Err("invalid video tile data".into());
        }
        work.m = batch * rows;
        z.write_slice(0, z_data)?;
        for i in 0..batch {
            // Allocation is sized for capacity tiles. Each QKV input contains
            // its own five suffix positions and gets the same local RoPE table.
            check(unsafe {
                tela_vd_embed(
                    z.ptr.byte_add(i * 24 * cells * 4),
                    self.embed.ptr,
                    x.ptr.byte_add(i * rows * D * 2),
                    cells as i32,
                )
            })?;
        }
        for layer in &self.layers {
            work.apply(&layer.qkv, x, Some(&layer.n1), qkv, None)?;
            for i in 0..batch {
                // Q/K/V and quantization workspace are reused on the same stream.
                // Attention never uses rows belonging to another tile.
                let offset = i * rows * D * 2;
                unsafe {
                    check(hip_vae_qkv_rope(
                        qkv.ptr.byte_add(3 * offset),
                        cos.ptr.cast(),
                        sin.ptr.cast(),
                        q.ptr.cast(),
                        k.ptr.cast(),
                        v.ptr,
                        rows as i32,
                        32,
                        64,
                        24,
                        1e-5,
                    ))?;
                    if work.ck {
                        crate::video_kitchen::vae_at(q, k, v, attn, &mut work.src, rows, i)?;
                    } else if work.attn4 {
                        check(hip_video_attn4(
                            q.ptr,
                            k.ptr,
                            v.ptr,
                            attn.ptr.byte_add(offset),
                            rows as i32,
                            i32::from(work.dpp),
                        ))?;
                    } else {
                        check(hip_vae_attn(
                            q.ptr.cast(),
                            k.ptr.cast(),
                            v.ptr,
                            attn.ptr.byte_add(offset),
                            rows as i32,
                            32,
                            64,
                            0.125,
                        ))?;
                    }
                }
            }
            work.apply(&layer.out, attn, None, x, Some(&layer.s1))?;
            work.apply(&layer.w1, x, Some(&layer.n2), mlp, None)?;
            work.apply(&layer.w2, mlp, None, x, Some(&layer.s2))?;
        }
        unsafe {
            // Pack only patch rows into the dead attention allocation. The
            // final GEMM sees no register tokens or cross-tile padding.
            for i in 0..batch {
                check(tela_vd_norm(
                    x.ptr.byte_add(i * rows * D * 2),
                    self.norm.ptr,
                    self.bias.ptr,
                    attn.ptr.byte_add(i * cells * D * 2),
                    cells as i32,
                ))?;
            }
            let count = (batch * cells) as i32;
            if tile.capacity > 1 && !work.sync {
                check(tela_vd_project_async(
                    attn.ptr,
                    self.proj.ptr,
                    work.acc.ptr.cast(),
                    count,
                ))?;
            } else {
                check(hip_vae_gemm(
                    attn.ptr,
                    self.proj.ptr,
                    work.acc.ptr.cast(),
                    count,
                    3072,
                    D as i32,
                ))?;
            }
            for i in 0..batch {
                check(tela_vd_pixels(
                    work.acc.ptr.byte_add(i * cells * 3072 * 4),
                    self.proj_bias.ptr,
                    rgb.ptr.byte_add(i * pixels * 4),
                    (h * 16) as i32,
                    (w * 16) as i32,
                ))?;
            }
        }
        rgb.download(out)?;
        if !out.iter().all(|v| v.is_finite()) {
            return Err("nonfinite video VAE pixels".into());
        }
        Ok(())
    }
}
// Every spatial tile, including the rightmost and bottommost, has the
// same extent. Reuse allocations and position tables across time as well.
struct TileWork {
    capacity: usize,
    h: usize,
    w: usize,
    work: Work,
    z: Buf,
    cos: Buf,
    sin: Buf,
    x: Buf,
    qkv: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    attn: Buf,
    mlp: Buf,
    rgb: Buf,
}
impl TileWork {
    #[cfg(test)]
    fn new(h: usize, w: usize, execution: VideoExecution) -> Result<Self> {
        Self::allocate(h, w, 1, execution)
    }
    fn allocate(h: usize, w: usize, capacity: usize, execution: VideoExecution) -> Result<Self> {
        if !(1..=4).contains(&capacity) || !(1..=16).contains(&h) || !(1..=16).contains(&w) {
            return Err("invalid video tile size".into());
        }
        let cells = WINDOW * h * w;
        let rows = cells + 5;
        let (cos, sin) = rope(h, w);
        Ok(Self {
            capacity,
            h,
            w,
            work: Work::new(rows, capacity, execution)?,
            z: Buf::new(capacity * 24 * cells * 4)?,
            cos: Buf::upload(&cos)?,
            sin: Buf::upload(&sin)?,
            x: Buf::new(capacity * rows * D * 2)?,
            qkv: Buf::new(capacity * rows * D * 3 * 2)?,
            q: Buf::new(rows * D * 4)?,
            k: Buf::new(rows * D * 4)?,
            v: Buf::new(rows * D * 2)?,
            attn: Buf::new(capacity * rows * D * 2)?,
            mlp: Buf::new(capacity * rows * 8192 * 2)?,
            rgb: Buf::new(capacity * FRAMES * h * 16 * w * 16 * 3 * 4)?,
        })
    }
}
// Upper bound per full tile including the unoptimized FP64 rotation and
// unfused accumulators. Single-tile Q/K/V and small RoPE tables are shared.
fn batch_size(columns: usize, limit: usize, free: u64) -> usize {
    let slots = (free.saturating_sub(2 << 30) / (448 << 20)) as usize;
    // Prefer an even split, e.g. 3+3 instead of 4+2 at 1312 px.
    let cap = limit.clamp(1, 4).min(columns).min(slots.max(1));
    columns.div_ceil(columns.div_ceil(cap))
}
fn workspace(h: usize, w: usize, columns: usize, execution: VideoExecution) -> Result<TileWork> {
    let limit = execution.vae_batch_limit();
    let max = if limit == 1 {
        1
    } else {
        batch_size(columns, limit, crate::vram_info().0)
    };
    for n in (1..=max).rev() {
        match TileWork::allocate(h, w, n, execution) {
            Ok(work) => return Ok(work),
            Err(err) if n > 1 => eprintln!("VAE batch {n} unavailable, trying fewer tiles: {err}"),
            Err(err) => return Err(err),
        }
    }
    Err("empty VAE grid".into())
}
fn rope(h: usize, w: usize) -> (Vec<f32>, Vec<f32>) {
    let cells = WINDOW * h * w;
    let mut cos = vec![1.; (cells + 5) * 24];
    let mut sin = vec![0.; cos.len()];
    for i in 0..cells {
        let xyz = [(i / (h * w), WINDOW), (i / w % h, h), (i % w, w)];
        for (a, (v, dim)) in xyz.into_iter().enumerate() {
            let pos = 2. * ((v as f32 + 0.5) / dim as f32) - 1.;
            for p in 0..8 {
                let angle = std::f32::consts::TAU * pos * 100f32.powf(-(p as f32) / 8.);
                let idx = i * 24 + a * 8 + p;
                cos[idx] = angle.cos();
                sin[idx] = angle.sin();
            }
        }
    }
    (cos, sin)
}
fn window_indices(t: usize, start: usize) -> [usize; WINDOW] {
    std::array::from_fn(|i| (start + i).min(t - 1))
}
fn blend(old: f32, new: f32, index: usize, length: usize) -> f32 {
    if index >= length {
        new
    } else {
        let a = index as f32 / length as f32;
        old * (1. - a) + new * a
    }
}
// Blend only real overlaps. A direct copy of the remaining contiguous
// span also ensures old buffer contents never leak into the next tile.
fn horizontal(strip: &mut [f32], tile: &[f32], width: usize, left: usize, tw: usize, ox: usize) {
    for (dst, src) in strip
        .chunks_exact_mut(width * 3)
        .zip(tile.chunks_exact(tw * 3))
    {
        let row = &mut dst[left * 3..(left + tw) * 3];
        for x in 0..ox {
            for c in 0..3 {
                let i = x * 3 + c;
                row[i] = blend(row[i], src[i], x, ox);
            }
        }
        row[ox * 3..].copy_from_slice(&src[ox * 3..]);
    }
}
fn vertical(
    canvas: &mut [f32],
    strip: &[f32],
    width: usize,
    height: usize,
    top: usize,
    th: usize,
    oy: usize,
) {
    let stride = width * 3;
    for (frame, src) in canvas
        .chunks_exact_mut(height * stride)
        .zip(strip.chunks_exact(th * stride))
    {
        let dst = &mut frame[top * stride..(top + th) * stride];
        for y in 0..oy {
            for i in y * stride..(y + 1) * stride {
                dst[i] = blend(dst[i], src[i], y, oy);
            }
        }
        dst[oy * stride..].copy_from_slice(&src[oy * stride..]);
    }
}
fn temporal(canvas: &mut [f32], overlap: &[f32], stride: usize) {
    for (f, (new, old)) in canvas
        .chunks_exact_mut(stride)
        .zip(overlap.chunks_exact(stride))
        .enumerate()
    {
        for (dst, &v) in new.iter_mut().zip(old) {
            *dst = blend(v, *dst, f, 5);
        }
    }
}
#[inline]
fn rgb_channel(value: f32, c: usize) -> u8 {
    ((value * [0.229, 0.224, 0.225][c] + [0.485, 0.456, 0.406][c]).clamp(0., 1.) * 255.)
        .round_ties_even() as u8
}

/// Emit packed RGB24, one frame at a time. Retain the last five frames for
/// blending with the next 17-frame window. Trim to the requested duration.
pub fn decode(
    st: &MappedSafeTensors,
    g: &Geometry,
    z: &[f32],
    frames: usize,
    emit: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    decode_with(st, g, z, frames, VideoExecution::from_env()?, emit)
}

pub fn decode_with(
    st: &MappedSafeTensors,
    g: &Geometry,
    z: &[f32],
    frames: usize,
    execution: VideoExecution,
    emit: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    decode_profiled(st, g, z, frames, execution, emit).map(|_| ())
}
#[derive(Default)]
pub struct DecodeStats {
    pub tiles: usize,
    pub batches: usize,
    pub capacity: usize,
    pub tile_ms: f64,
    pub setup_ms: f64,
}
pub(crate) fn decode_profiled(
    st: &MappedSafeTensors,
    g: &Geometry,
    z: &[f32],
    frames: usize,
    execution: VideoExecution,
    mut emit: impl FnMut(&[u8]) -> Result<()>,
) -> Result<DecodeStats> {
    let (w, h, t) = (g.width, g.height, g.latent_frames);
    if frames == 0 || frames > g.frames || z.len() != g.video_rows * 96 || t < 2 || (t - 2) % 5 != 0
    {
        return Err("invalid video latent".into());
    }
    let start = std::time::Instant::now();
    let decoder = Decoder::load(st)?;
    let (ys, xs) = (split_tiles(h, 32, 256, 16), split_tiles(w, 32, 256, 16));
    let (th, tw) = (ys.len, xs.len);
    let stride = w * h * 3;
    let mut workspace = workspace(th / 16, tw / 16, xs.starts.len(), execution)?;
    let batch = workspace.capacity;
    let tile_len = FRAMES * th * tw * 3;
    let mut cropped = Vec::with_capacity(batch * 24 * WINDOW * th * tw / 256);
    let mut tile = vec![0f32; batch * tile_len];
    let mut strip = vec![0f32; FRAMES * th * w * 3];
    let mut canvas = vec![0f32; FRAMES * stride];
    let mut overlap = Vec::with_capacity(5 * stride);
    let mut rgb = vec![0u8; stride];
    let mut sent = 0;
    let chunks = ((t - 2) / 5).max(1);
    let init = start.elapsed();
    let mut device_time = std::time::Duration::ZERO;
    let mut tiles = 0;
    let mut batches = 0;
    eprintln!(
        "Video VAE setup {init:.2?}, grid {}x{}x{chunks} batch={batch} sync={} attn4={} dpp={} fused={} ck_int8={} row_quant={}",
        xs.starts.len(),
        ys.starts.len(),
        workspace.work.sync,
        workspace.work.attn4,
        workspace.work.attn4 && workspace.work.dpp,
        workspace.work.fused,
        workspace.work.ck,
        workspace.work.xr.is_none()
    );
    for chunk in 0..chunks {
        // The first tile in each strip and first strip in the canvas
        // fully overwrite their destination before any overlap is blended.
        for (iy, &top) in ys.starts.iter().enumerate() {
            let oy = if iy == 0 { 0 } else { ys.overlap[iy - 1] };
            for (group, starts) in xs.starts.chunks(batch).enumerate() {
                cropped.clear();
                for &left in starts {
                    for c in 0..24 {
                        for tt in window_indices(t, chunk * 5) {
                            for y in 0..th / 16 {
                                let off =
                                    ((c * t + tt) * (h / 16) + top / 16 + y) * (w / 16) + left / 16;
                                cropped.extend_from_slice(&z[off..off + tw / 16]);
                            }
                        }
                    }
                }
                let tile_start = std::time::Instant::now();
                let images = &mut tile[..starts.len() * tile_len];
                decoder.batch(&cropped, &mut workspace, starts.len(), images)?;
                device_time += tile_start.elapsed();
                tiles += starts.len();
                batches += 1;
                for (i, (&left, image)) in
                    starts.iter().zip(images.chunks_exact(tile_len)).enumerate()
                {
                    let ix = group * batch + i;
                    let ox = if ix == 0 { 0 } else { xs.overlap[ix - 1] };
                    horizontal(&mut strip, image, w, left, tw, ox);
                }
                eprintln!(
                    "Video VAE chunk {}/{} tile {}/{}",
                    chunk + 1,
                    chunks,
                    iy * xs.starts.len() + group * batch + starts.len(),
                    ys.starts.len() * xs.starts.len()
                );
            }
            vertical(&mut canvas, &strip, w, h, top, th, oy);
        }
        temporal(&mut canvas, &overlap, stride);
        let keep = if chunk + 1 == chunks { FRAMES } else { 17 };
        for frame in canvas.chunks_exact(stride).take(keep.min(frames - sent)) {
            for (pixel, dst) in frame.chunks_exact(3).zip(rgb.chunks_exact_mut(3)) {
                for c in 0..3 {
                    dst[c] = rgb_channel(pixel[c], c);
                }
            }
            emit(&rgb)?;
            sent += 1;
        }
        if sent == frames {
            break;
        }
        overlap.clear();
        overlap.extend_from_slice(&canvas[17 * stride..]);
    }
    eprintln!("Video VAE {tiles} tiles incl. transfers {device_time:.2?}, other incl. stitching and pipe {:.2?}",start.elapsed().saturating_sub(init+device_time));
    if sent != frames {
        return Err("decoded frame count mismatch".into());
    }
    Ok(DecodeStats {
        tiles,
        batches,
        capacity: batch,
        tile_ms: device_time.as_secs_f64() * 1e3,
        setup_ms: init.as_secs_f64() * 1e3,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compact_source_covers_batched_norm_and_single_tile_attention() -> Result<()> {
        for rows in [33, 173, 1797] {
            for batch in 1..=4 {
                let old = source_bytes(rows, batch, false, false)?;
                let direct = source_bytes(rows, batch, true, false)?;
                assert_eq!(direct, rows * batch * D * 4);
                assert_eq!(old, 4 * direct);
                if env!("TELA_COMPILED_ARCH") == "gfx1100" {
                    let compact = source_bytes(rows, batch, true, true)?;
                    assert!(compact >= direct && compact >= crate::video_kitchen::vae_bytes(rows)?);
                    if rows == 1797 && batch == 3 {
                        assert_eq!(old - compact, 132_489_216);
                    }
                }
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "idle gfx1100, compare FP16 row inputs with widened inputs and guards"]
    fn direct_half_matches_widened_row() -> Result<()> {
        crate::select_device(0)?;
        for (k, m) in [
            (2048usize, 1usize),
            (2048, 173),
            (8192, 33),
            (2048, 1797 * 3),
            (8192, 1797 * 3),
        ] {
            let n = m * k;
            // Cycle all finite half encodings including signed zero and subnormals.
            let src = Buf::upload(
                &(0..n)
                    .map(|i| {
                        let v = (i.wrapping_mul(137)) as u16;
                        if v & 0x7c00 == 0x7c00 {
                            0
                        } else {
                            v
                        }
                    })
                    .collect::<Vec<_>>(),
            )?;
            let wide = Buf::new(n * 4)?;
            let mut expected = None;
            for direct in [false, true] {
                let codes = Buf::upload(&vec![0xaau8; n + 128])?;
                let scales = Buf::upload(&vec![0xffffffffu32; m + 32])?;
                unsafe {
                    if direct {
                        check(tela_vd_prepare_half(
                            src.ptr, codes.ptr, scales.ptr, m as i32, k as i32,
                        ))?;
                    } else {
                        check(tela_vd_widen(src.ptr, wide.ptr, n as i32))?;
                        check(tela_vd_prepare_row(
                            wide.ptr, codes.ptr, scales.ptr, m as i32, k as i32,
                        ))?;
                    }
                }
                let mut q = vec![0u8; n + 128];
                let mut sx = vec![0u32; m + 32];
                codes.download(&mut q)?;
                scales.download(&mut sx)?;
                assert_eq!(&q[n..], &[0xaa; 128]);
                assert_eq!(&sx[m..], &[0xffffffff; 32]);
                assert!(sx[..m]
                    .iter()
                    .all(|&bits| f32::from_bits(bits).is_finite() && f32::from_bits(bits) > 0.));
                if let Some((a, b)) = &expected {
                    assert!(a == &q && b == &sx, "FP16 row mismatch m={m} k={k}");
                } else {
                    expected = Some((q, sx));
                }
            }
        }
        Ok(())
    }
    #[test]
    fn batch_grid_and_tail_limits() {
        assert_eq!(batch_size(6, 4, 8 << 30), 3);
        assert_eq!(batch_size(4, 4, 8 << 30), 4);
        assert_eq!(batch_size(6, 4, 1 << 30), 1);
        assert_eq!(batch_size(1, 4, 8 << 30), 1);
        for n in 1..=20 {
            for cap in 1..=4 {
                let b = batch_size(n, cap, 8 << 30);
                assert!((1..=cap).contains(&b));
                assert_eq!(n.div_ceil(b), n.div_ceil(cap));
            }
        }
    }
    #[test]
    #[ignore = "idle gfx1100 with TELA_VIDEO_VAE, compare independent inputs across batches"]
    fn batched_projection_parity() -> std::result::Result<(), Box<dyn std::error::Error>> {
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(std::env::var("TELA_VIDEO_VAE")?)?;
        let decoder = Decoder::load(&st)?;
        for (h, w, b) in [(4, 6, 4), (16, 16, 3)] {
            let input = 24 * WINDOW * h * w;
            let output = FRAMES * h * 16 * w * 16 * 3;
            let z: Vec<_> = (0..b * input)
                .map(|i| ((i * 17 % 191) as f32 - 95.) / 128.)
                .collect();
            for ck in [false, true] {
                let policy = VideoExecution {
                    vae_ck: ck,
                    vae_row: true,
                    vae_fused: true,
                    vae_attn4: !ck,
                    vae_dpp: !ck,
                    ..Default::default()
                };
                let mut one = TileWork::new(h, w, policy)?;
                let mut many = TileWork::allocate(
                    h,
                    w,
                    b,
                    VideoExecution {
                        preset: crate::video_execution::VideoPreset::LightXFast,
                        ..policy
                    },
                )?;
                assert!(many.work.direct_half && !one.work.direct_half);
                let mut expected = vec![0.; b * output];
                let mut actual = expected.clone();
                for (src, dst) in z.chunks_exact(input).zip(expected.chunks_exact_mut(output)) {
                    decoder.tile(src, &mut one, dst)?;
                }
                for n in [b, 1, b - 1] {
                    decoder.batch(&z[..n * input], &mut many, n, &mut actual[..n * output])?;
                    assert!(actual[..n * output]
                        .iter()
                        .zip(&expected)
                        .all(|(x, y)| x.to_bits() == y.to_bits()));
                }
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "idle gfx1100, real TELA_VIDEO_VAE; compare three-tile batches including transfers"]
    fn direct_half_batch_pair() -> std::result::Result<(), Box<dyn std::error::Error>> {
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(std::env::var("TELA_VIDEO_VAE")?)?;
        let decoder = Decoder::load(&st)?;
        let fast = VideoExecution::default().accelerated()?;
        let old = VideoExecution {
            preset: crate::video_execution::VideoPreset::Default,
            ..fast
        };
        let mut work = [
            TileWork::allocate(16, 16, 3, old)?,
            TileWork::allocate(16, 16, 3, fast)?,
        ];
        let input = (0..3 * 24 * WINDOW * 16 * 16)
            .map(|i| ((i * 17 % 191) as f32 - 95.) / 128.)
            .collect::<Vec<_>>();
        let mut outputs: [Vec<f32>; 2] =
            std::array::from_fn(|_| vec![0.; 3 * FRAMES * 256 * 256 * 3]);
        let mut times: [Vec<f64>; 2] = Default::default();
        for r in 0..12 {
            for i in [r % 2, 1 - r % 2] {
                let start = std::time::Instant::now();
                decoder.batch(&input, &mut work[i], 3, &mut outputs[i])?;
                if r >= 2 {
                    times[i].push(start.elapsed().as_secs_f64() * 1e3);
                }
            }
            assert!(outputs[0]
                .iter()
                .zip(&outputs[1])
                .all(|(x, y)| x.to_bits() == y.to_bits()));
        }
        eprintln!(
            "TPES_VAE_DIRECT_HALF {}",
            serde_json::json!({"before_ms":crate::events::stats(&times[0]),"after_ms":crate::events::stats(&times[1]),"exact":true,"batch":3,"saved_bytes":work[0].work.src.bytes-work[1].work.src.bytes})
        );
        Ok(())
    }
    #[test]
    fn reused_stitching_matches_per_pixel_blends() {
        for (w, h) in [(64, 64), (320, 288), (512, 320), (1312, 736), (736, 1312)] {
            let (ys, xs) = (split_tiles(h, 32, 256, 16), split_tiles(w, 32, 256, 16));
            if w == 1312 {
                assert_eq!(xs.starts.len() * ys.starts.len() * 7, 168);
            }
            // Scale down by the latent stride, keeping exact tile boundaries.
            let (w, h, tw, th) = (w / 16, h / 16, xs.len / 16, ys.len / 16);
            let stride = w * h * 3;
            let mut canvas = vec![f32::NAN; FRAMES * stride];
            let mut strip = vec![f32::NAN; FRAMES * th * w * 3];
            let mut overlap = Vec::new();
            for chunk in 0..3 {
                let mut expected = vec![0.; canvas.len()];
                for (iy, &top) in ys.starts.iter().enumerate() {
                    let top = top / 16;
                    let oy = if iy == 0 { 0 } else { ys.overlap[iy - 1] / 16 };
                    let mut old = vec![0.; strip.len()];
                    for (ix, &left) in xs.starts.iter().enumerate() {
                        let left = left / 16;
                        let ox = if ix == 0 { 0 } else { xs.overlap[ix - 1] / 16 };
                        let tile: Vec<_> = (0..FRAMES * th * tw * 3)
                            .map(|i| ((i * 73 + ix + iy * 9 + chunk * 89) % 241) as f32 / 33.)
                            .collect();
                        horizontal(&mut strip, &tile, w, left, tw, ox);
                        for (i, &v) in tile.iter().enumerate() {
                            let x = i / 3 % tw;
                            let j = (i / 3 / tw * w + left + x) * 3 + i % 3;
                            old[j] = blend(old[j], v, x, ox);
                        }
                    }
                    vertical(&mut canvas, &strip, w, h, top, th, oy);
                    for (i, &v) in old.iter().enumerate() {
                        let y = i / (w * 3) % th;
                        let j = (i / (th * w * 3) * h + top + y) * w * 3 + i % (w * 3);
                        expected[j] = blend(expected[j], v, y, oy);
                    }
                }
                temporal(&mut canvas, &overlap, stride);
                for (i, &v) in overlap.iter().enumerate() {
                    expected[i] = blend(v, expected[i], i / stride, 5);
                }
                assert!(
                    canvas
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{w}x{h} chunk {chunk}"
                );
                overlap.clear();
                overlap.extend_from_slice(&canvas[17 * stride..]);
            }
        }
    }
    #[test]
    fn fused_swiglu_pairs_gate_and_up_once_on_partial_tiles() {
        // Match the LDS weight row and WMMA store mapping in vd_linear<2>.
        let n = 16384usize;
        for rows in [1usize, 173, 1797] {
            let mut seen = vec![false; rows * (n / 2)];
            for tile in 0..rows.div_ceil(128) {
                for block in 0..n / 128 {
                    let input = |local: usize| {
                        block * 64 + local / 64 * 32 + local % 32 + local / 32 % 2 * (n / 2)
                    };
                    for t in 0..256 {
                        let wave = t / 32;
                        let lane = t % 16;
                        for j in 0..2 {
                            let slot = (wave % 2) * 64 + lane + 16 * j;
                            let c = block * 64 + (wave % 2) * 32 + lane + 16 * j;
                            assert_eq!((input(slot), input(slot + 32)), (c, c + n / 2));
                            for u in 0..16 {
                                let r = tile * 128 + wave / 2 * 32 + 2 * u + (t / 16) % 2;
                                if r < rows {
                                    assert!(!std::mem::replace(&mut seen[r * (n / 2) + c], true));
                                }
                            }
                        }
                    }
                }
            }
            assert!(seen.into_iter().all(|b| b));
        }
    }
    #[test]
    #[ignore = "requires an idle ROCm GPU and TELA_VIDEO_VAE"]
    fn tile_decode_parity() -> std::result::Result<(), Box<dyn std::error::Error>> {
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(std::env::var("TELA_VIDEO_VAE")?)?;
        let decoder = Decoder::load(&st)?;
        for (h, w) in [(4, 6), (16, 16)] {
            let mut tile = TileWork::new(h, w, VideoExecution::default())?;
            let mut out = vec![0f32; FRAMES * h * 16 * w * 16 * 3];
            let z: Vec<_> = (0..24 * WINDOW * h * w)
                .map(|i| ((i * 17 % 191) as f32 - 95.) / 128.)
                .collect();
            let mut refs = Vec::new();
            for (sync, attn4, dpp, fused) in [
                (true, false, false, false),
                (false, false, false, false),
                (false, true, false, false),
                (false, true, true, false),
                (false, true, false, true),
                (false, true, true, true),
            ] {
                if (dpp || fused) && env!("TELA_COMPILED_ARCH") != "gfx1100" {
                    continue;
                }
                if fused != tile.work.fused {
                    drop(tile);
                    let policy = VideoExecution {
                        vae_fused: fused,
                        ..VideoExecution::default()
                    };
                    tile = TileWork::new(h, w, policy)?;
                }
                tile.work.dpp = dpp;
                tile.work.sync = sync;
                tile.work.attn4 = attn4;
                // Poison the reused state with another latent before each run.
                decoder.tile(&vec![0f32; z.len()], &mut tile, &mut out)?;
                let mut ms = Vec::new();
                for _ in 0..3 {
                    let start = std::time::Instant::now();
                    decoder.tile(&z, &mut tile, &mut out)?;
                    ms.push(start.elapsed().as_secs_f64() * 1000.);
                    if refs.is_empty() {
                        refs = out.clone();
                    }
                    if let Some(i) = refs
                        .iter()
                        .zip(&out)
                        .position(|(a, b)| a.to_bits() != b.to_bits())
                    {
                        return Err(format!(
                            "different VAE pixel {i}, {h}x{w}, sync={sync} attn4={attn4} dpp={dpp} fused={fused}"
                        )
                        .into());
                    }
                }
                ms.sort_by(f64::total_cmp);
                eprintln!(
                    "video VAE {}x{} sync={sync} attn4={attn4} dpp={dpp} fused={fused} ms={ms:.3?} exact=true",
                    w * 16,
                    h * 16
                );
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "idle gfx1100, no weights"]
    fn decoder_row_quant() -> Result<()> {
        use crate::events::{stats, Events};
        crate::select_device(0)?;
        let timer = Events::<2>::new()?;
        for k in [2048usize, 8192] {
            for m in [1usize, 12, 173, 1797] {
                let n = m * k;
                let mut state = 17u32;
                let data: Vec<_> = (0..n)
                    .map(|i| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        match i / k % 13 {
                            0 => 0.,
                            1 => {
                                if i % k == k - 1 {
                                    -1.
                                } else {
                                    0.
                                }
                            }
                            2 => 1e-35,
                            3 => {
                                if i % 2 == 0 {
                                    0.03125
                                } else {
                                    1.
                                }
                            }
                            _ => ((state >> 8) as f32 - 8388608.) / 4194304.,
                        }
                    })
                    .collect();
                let x = Buf::upload(&data)?;
                drop(data);
                let xr = Buf::new(n * 8)?;
                let q = [
                    Buf::upload(&vec![0xaau8; n + 128])?,
                    Buf::upload(&vec![0xaau8; n + 128])?,
                ];
                let scale = [
                    Buf::upload(&vec![0x7fc10000u32; m + 32])?,
                    Buf::upload(&vec![0x7fc10000u32; m + 32])?,
                ];
                let mut times: [Vec<f64>; 2] = Default::default();
                for rep in 0..if m == 1797 { 25 } else { 1 } {
                    for i in [rep % 2, 1 - rep % 2] {
                        timer.mark(0)?;
                        unsafe {
                            check(if i == 0 {
                                hip_convrot_prepare_enqueue(
                                    x.ptr.cast(),
                                    null(),
                                    xr.ptr.cast(),
                                    m as i32,
                                    k as i32,
                                    q[i].ptr,
                                    scale[i].ptr.cast(),
                                )
                            } else {
                                tela_vd_prepare_row(
                                    x.ptr,
                                    q[i].ptr,
                                    scale[i].ptr,
                                    m as i32,
                                    k as i32,
                                )
                            })?;
                        }
                        timer.mark(1)?;
                        timer.finish()?;
                        if rep >= 5 {
                            times[i].push(timer.ms(0, 1)?);
                        }
                    }
                }
                let mut reference = vec![0u8; n + 128];
                let mut actual = reference.clone();
                q[0].download(&mut reference)?;
                q[1].download(&mut actual)?;
                if let Some(i) = reference.iter().zip(&actual).position(|(a, b)| a != b) {
                    return Err(format!(
                        "row codes differ m={m} k={k} index={i} {} vs {}",
                        reference[i], actual[i]
                    ));
                }
                assert!(actual[n..].iter().all(|&x| x == 0xaa));
                let mut a = vec![0u32; m + 32];
                let mut b = a.clone();
                scale[0].download(&mut a)?;
                scale[1].download(&mut b)?;
                assert_eq!(a, b, "scale mismatch m={m} k={k}");
                assert!(b[..m]
                    .iter()
                    .all(|&v| f32::from_bits(v).is_finite() && f32::from_bits(v) > 0.));
                assert!(b[m..].iter().all(|&v| v == 0x7fc10000));
                if m == 1797 {
                    eprintln!(
                        "TPES_VAE_ROW {}",
                        serde_json::json!({"rows":m,"k":k,"warmup":5,"runs":20,"exact":true,"split_ms":stats(&times[0]),"row_ms":stats(&times[1])})
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "idle gfx1100, mixed FP32 Q/K and FP16 V, no weights"]
    fn kitchen_decoder_heads() -> Result<()> {
        use crate::vae_gpu::f16_to_f32;
        crate::select_device(0)?;
        for rows in [12usize, 63, 64, 65, 127, 128, 129, 256, 257, 1797] {
            let n = rows * D;
            let q = Buf::upload(&vec![0f32; n])?;
            let k = Buf::upload(
                &(0..n)
                    .map(|i| ((i * 37) % 197) as f32 / 53. - 2.)
                    .collect::<Vec<_>>(),
            )?;
            let pattern: Vec<_> = (0..D)
                .map(|i| {
                    f16_bits(((i % 64 + 1) as f32 / 64.) * if (i / 64) % 2 == 0 { 1. } else { -1. })
                })
                .collect();
            let v = Buf::upload(&pattern.repeat(rows))?;
            let bytes = crate::video_kitchen::vae_bytes(rows)?;
            let mut scratch = Buf::new(bytes + 256)?;
            scratch.write_at(bytes, &[0x5a; 256])?;
            let mut result = vec![0x7e01u16; n + 128];
            let mut out = Buf::upload(&result)?;
            crate::video_kitchen::vae_at(&q, &k, &v, &mut out, &mut scratch, rows, 0)?;
            out.download(&mut result)?;
            let mut tail = [0u8; 256];
            scratch.download_at(bytes, &mut tail)?;
            if tail != [0x5a; 256] || result[n..].iter().any(|&x| x != 0x7e01) {
                return Err(format!("D64 memory guard at {rows}"));
            }
            for (i, &bits) in result[..n].iter().enumerate() {
                let want = f16_to_f32(pattern[i % D]);
                let got = f16_to_f32(bits);
                if !got.is_finite() || (got - want).abs() > want.abs() * 0.01 {
                    return Err(format!("D64 {rows} at {i}: {got} vs {want}"));
                }
            }
        }
        Ok(())
    }

    // A full VAE window from the five-second shape. Both paths use the
    // same 36 layers and synthetic latent. Report actual pixel error rather
    // than treating INT8 attention as bit-exact with the DPP reference.
    #[test]
    #[ignore = "idle gfx1100 and TELA_VIDEO_VAE"]
    fn kitchen_decoder_window() -> std::result::Result<(), Box<dyn std::error::Error>> {
        compare_decoder_window(false)
    }

    #[test]
    #[ignore = "idle gfx1100 and TELA_VIDEO_VAE"]
    fn row_decoder_window() -> std::result::Result<(), Box<dyn std::error::Error>> {
        compare_decoder_window(true)
    }

    fn compare_decoder_window(
        row_only: bool,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        if std::env::var_os("TELA_BLOCK_TRACE").is_some() {
            return Err("unset TELA_BLOCK_TRACE".into());
        }
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(std::env::var("TELA_VIDEO_VAE")?)?;
        let decoder = Decoder::load(&st)?;
        let baseline = VideoExecution {
            vae_attn4: true,
            vae_dpp: true,
            vae_fused: true,
            ..Default::default()
        };
        let candidate = if row_only {
            VideoExecution {
                vae_row: true,
                ..baseline
            }
        } else {
            VideoExecution {
                vae_ck: true,
                vae_attn4: false,
                vae_dpp: false,
                ..baseline
            }
        };
        let mut tiles = [
            TileWork::new(16, 16, baseline)?,
            TileWork::new(16, 16, candidate)?,
        ];
        let z: Vec<_> = (0..24 * WINDOW * 16 * 16)
            .map(|i| ((i * 17 % 191) as f32 - 95.) / 128.)
            .collect();
        let mut rgb = [
            vec![0f32; FRAMES * 256 * 256 * 3],
            vec![0f32; FRAMES * 256 * 256 * 3],
        ];
        let mut times: [Vec<f64>; 2] = Default::default();
        let mut first: [Option<Vec<f32>>; 2] = Default::default();
        for rep in 0..25 {
            for i in [rep % 2, 1 - rep % 2] {
                let start = std::time::Instant::now();
                decoder.tile(&z, &mut tiles[i], &mut rgb[i])?;
                let ms = start.elapsed().as_secs_f64() * 1000.;
                if rep >= 5 {
                    times[i].push(ms);
                }
                if rep == 0 {
                    first[i] = Some(rgb[i].clone());
                }
                if rep == 24
                    && first[i]
                        .as_ref()
                        .unwrap()
                        .iter()
                        .zip(&rgb[i])
                        .any(|(a, b)| a.to_bits() != b.to_bits())
                {
                    return Err(format!("unstable video VAE mode {i}").into());
                }
            }
        }
        if row_only {
            if let Some(index) = rgb[0]
                .iter()
                .zip(&rgb[1])
                .position(|(x, y)| x.to_bits() != y.to_bits())
            {
                return Err(format!("row decoder differs at FP32 pixel component {index}").into());
            }
            assert!(tiles[1].work.xr.is_none());
            eprintln!(
                "TPES_VAE_ROW_WINDOW {}",
                serde_json::json!({
                    "shape":[1312,736,120],"window":[256,256,22],"rows":tiles[0].work.m,"layers":36,
                    "runs":20,"warmup":5,"synthetic_latent":true,"timing":"wall_including_tile_transfers",
                    "split_ms":crate::events::stats(&times[0]),"row_ms":crate::events::stats(&times[1]),
                    "stable":true,"exact":true,"elements":rgb[0].len(),"saved_bytes":tiles[0].work.xr.as_ref().unwrap().bytes
                })
            );
            return Ok(());
        }
        let (mut norm, mut err, mut abs, mut sq, mut peak) = (0f64, 0f64, 0u64, 0u64, 0u8);
        for (i, (&a, &b)) in rgb[0].iter().zip(&rgb[1]).enumerate() {
            norm += (a as f64).powi(2);
            err += (a as f64 - b as f64).powi(2);
            let d = rgb_channel(a, i % 3).abs_diff(rgb_channel(b, i % 3));
            peak = peak.max(d);
            abs += u64::from(d);
            sq += u64::from(d).pow(2);
        }
        let n = rgb[0].len() as f64;
        if norm == 0. || !err.is_finite() {
            return Err("invalid video VAE comparison".into());
        }
        eprintln!(
            "TPES_CK_VAE {}",
            serde_json::json!({
                "shape":[1312,736,120],"window":[256,256,22],"rows":tiles[0].work.m,"layers":36,"heads":32,"head_dim":64,
                "runs":20,"warmup":5,"synthetic_latent":true,"timing":"wall_including_tile_transfers",
                "dpp_ms":crate::events::stats(&times[0]),"ck_int8_ms":crate::events::stats(&times[1]),
                "stable":true,"relative_l2":(err/norm).sqrt(),"rgb_mae":abs as f64/n,"rgb_max":peak,
                "rgb_psnr_db":(sq>0).then(||10.*(255.*255.*n/sq as f64).log10()),"rgb_exact":sq==0
            })
        );
        Ok(())
    }

    #[test]
    fn temporal_windows() {
        assert_eq!(window_indices(2, 0), [0, 1, 1, 1, 1, 1, 1]);
        assert_eq!(window_indices(12, 5), [5, 6, 7, 8, 9, 10, 11]);
        for f in [5, 22, 39, 73, 124] {
            let g = Geometry::new(128, 96, f).unwrap();
            let n = ((g.latent_frames - 2) / 5).max(1);
            assert_eq!(f, (n * 17 + 5).min(g.frames));
        }
        assert_eq!(blend(2., 7., 0, 5), 2.);
        assert_eq!(blend(2., 7., 4, 5), 6.);
    }
    #[test]
    fn suffix_has_no_position() {
        let (c, s) = rope(4, 6);
        assert!(c[c.len() - 120..].iter().all(|v| *v == 1.));
        assert!(s[s.len() - 120..].iter().all(|v| *v == 0.));
        assert_ne!(s[0], s[24 * 24]);
    }
}
