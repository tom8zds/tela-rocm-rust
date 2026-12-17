//! GPU image-VAE decoder.
//!
//! Same math as [`tela_core::vae::vae_decode`], with FP16 inputs and FP32 FMA
//! accumulation. Activations stay in device memory. Buffers hold bf16-rounded values
//! in fp16 storage, which is what the CPU reference produces at each stage boundary.
//!
//! ```text
//! z    = latent * std + mean            (device)
//! tok  = post_quant(z)                   (device, fused 24x24 projection)
//! x    = [ x_embed(tok) | reg4 | mask ]  (device, fp16)
//! for each layer:
//!     x += out_proj(attn(rope(qkv(rmsnorm(x, n1))))) * scale1
//!     x += w2(swiglu(w1(rmsnorm(x, n2)))) * scale2
//! px   = proj_out(layernorm(x[:patches], norm_out))
//! img  = unpatchify(px) -> [3, 16*h_lat, 16*w_lat], de-normalised
//! ```

use std::os::raw::{c_int, c_void};

use tela_core::linear_bf16::LinearBf16;
use tela_core::norm::to_bf16;
use tela_core::vae::{
    VaeDecoderWeights, VAE_DIM, VAE_HEADS, VAE_HEAD_DIM, VAE_LATENT_CHANNELS, VAE_PATCH, VAE_PROJ,
    VAE_REG, VAE_ROPE_PAIRS, VAE_SUFFIX,
};

use crate::DeviceBuffer;

extern "C" {
    fn hip_vae_post_quant(
        z: *const c_void,
        params: *const c_void,
        out: *mut c_void,
        cells: c_int,
    ) -> c_int;
    pub(crate) fn hip_vae_gemm(
        a: *const c_void,
        b: *const c_void,
        acc: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
    ) -> c_int;
    fn hip_vae_gemm_epilogue(
        acc: *const f32,
        bias: *const f32,
        out: *mut c_void,
        m: c_int,
        n: c_int,
    ) -> c_int;
    fn hip_image_vae_linear(
        a: *const c_void,
        b: *const c_void,
        bias: *const f32,
        out: *mut c_void,
        acc: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
    ) -> c_int;
    fn hip_vae_rms_norm(
        x: *const c_void,
        w: *const f32,
        out: *mut c_void,
        rows: c_int,
        cols: c_int,
        eps: f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hip_vae_qkv_rope(
        qkv: *const c_void,
        cos: *const f32,
        sin: *const f32,
        q: *mut f32,
        k: *mut f32,
        v: *mut c_void,
        seq: c_int,
        heads: c_int,
        dim: c_int,
        rot_pairs: c_int,
        eps: f32,
    ) -> c_int;
    pub(crate) fn hip_vae_attn(
        q: *const f32,
        k: *const f32,
        v: *const c_void,
        out: *mut c_void,
        seq: c_int,
        heads: c_int,
        dim: c_int,
        scale: f32,
    ) -> c_int;
    fn hip_vae_swiglu(gu: *const c_void, out: *mut c_void, n: i64, inner: c_int) -> c_int;
    fn hip_vae_scale_residual(
        x: *mut c_void,
        y: *const c_void,
        scale: *const f32,
        total: i64,
        cols: c_int,
    ) -> c_int;
    fn hip_vae_layer_norm(
        x: *const c_void,
        w: *const f32,
        b: *const f32,
        out: *mut c_void,
        rows: c_int,
        cols: c_int,
        eps: f32,
    ) -> c_int;
    fn hip_vae_unpatchify(
        px: *const c_void,
        img: *mut f32,
        patches: c_int,
        w_lat: c_int,
        h_lat: c_int,
        patch: c_int,
        proj: c_int,
    ) -> c_int;
}

fn check(rc: c_int, what: &str) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("{what} failed: {rc}"))
    }
}

fn ctx<T>(r: Result<T, String>, what: &str) -> Result<T, String> {
    r.map_err(|e| format!("{what}: {e}"))
}

/// IEEE f32 -> f16 bits, round-to-nearest-even. Values that came from the fp16 checkpoint
/// round-trip exactly.
pub fn f16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = 14 - e;
        let half = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let mut h = half as u16;
        if rem > halfway || (rem == halfway && (h & 1) == 1) {
            h += 1;
        }
        return sign | h;
    }
    let mut h = (mant >> 13) as u16;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
        if h == 0x400 {
            return sign | (((e as u16) + 1) << 10);
        }
    }
    sign | ((e as u16) << 10) | h
}

/// Inverse of [`f16_bits`], for test comparisons.
fn download_f16(buf: &DeviceBuffer, n: usize) -> Result<Vec<f32>, String> {
    let mut bits = vec![0u16; n];
    buf.download(&mut bits)?;
    Ok(bits.iter().map(|&b| f16_to_f32(b)).collect())
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x3ff) as f32;
    match exp {
        0 => sign * mant * 2f32.powi(-24),
        31 => {
            if mant == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + mant / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// Test hook: run one fp16 GEMM (with bias, bf16-rounded output) through the real kernels.
/// Returns the result as f32.
pub fn gemm_probe(m: usize, n: usize, k: usize, seed: u32) -> Result<(Vec<f32>, Vec<f32>), String> {
    let mut s = seed | 1;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        (s as f32 / u32::MAX as f32 - 0.5) * 2.0
    };
    let a: Vec<u16> = (0..m * k).map(|_| f16_bits(rnd())).collect();
    let b: Vec<u16> = (0..n * k).map(|_| f16_bits(rnd())).collect();
    let bias: Vec<f32> = (0..n).map(|_| rnd()).collect();

    let d_a = DeviceBuffer::upload(&a)?;
    let d_b = DeviceBuffer::upload(&b)?;
    let d_bias = DeviceBuffer::upload(&bias)?;
    let acc = DeviceBuffer::new(m * n * 4)?;
    let out = DeviceBuffer::new(m * n * 2)?;
    let rc = unsafe {
        hip_vae_gemm(
            d_a.ptr,
            d_b.ptr,
            acc.ptr as *mut f32,
            m as c_int,
            n as c_int,
            k as c_int,
        )
    };
    check(rc, "probe gemm")?;
    let rc = unsafe {
        hip_vae_gemm_epilogue(
            acc.ptr as *const f32,
            d_bias.ptr as *const f32,
            out.ptr,
            m as c_int,
            n as c_int,
        )
    };
    check(rc, "probe epilogue")?;
    let mut res = vec![0u16; m * n];
    out.download(&mut res)?;
    let gpu = res.iter().map(|&h| f16_to_f32(h)).collect::<Vec<_>>();

    // Reference on the same f16-rounded operands.
    let af: Vec<f32> = a.iter().map(|&h| f16_to_f32(h)).collect();
    let bf: Vec<f32> = b.iter().map(|&h| f16_to_f32(h)).collect();
    let mut cpu = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += af[i * k + kk] * bf[j * k + kk];
            }
            cpu[i * n + j] = to_bf16(acc + bias[j]);
        }
    }
    Ok((gpu, cpu))
}

fn f16_slice(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f16_bits(x)).collect()
}

/// A device-resident linear with fp16 weights; `k_pad` rounds K up to the fragment depth.
struct GpuLinear {
    w: DeviceBuffer,
    bias: Option<DeviceBuffer>,
    n: usize,
    k_pad: usize,
}

impl GpuLinear {
    fn upload(l: &LinearBf16) -> Result<Self, String> {
        let k_pad = l.k.div_ceil(16) * 16;
        let mut w = vec![0u16; l.n * k_pad];
        for o in 0..l.n {
            for kk in 0..l.k {
                w[o * k_pad + kk] = f16_bits(l.w[o * l.k + kk]);
            }
        }
        Ok(Self {
            w: DeviceBuffer::upload(&w)?,
            bias: match &l.b {
                Some(b) => Some(DeviceBuffer::upload(b)?),
                None => None,
            },
            n: l.n,
            k_pad,
        })
    }

    fn bias_ptr(&self) -> *const f32 {
        self.bias
            .as_ref()
            .map_or(std::ptr::null(), |b| b.ptr as *const f32)
    }
}

struct GpuVaeLayer {
    qkv: GpuLinear,
    out_proj: GpuLinear,
    w1: GpuLinear,
    w2: GpuLinear,
    norm1: DeviceBuffer,
    norm2: DeviceBuffer,
    scale1: Option<DeviceBuffer>,
    scale2: Option<DeviceBuffer>,
}

/// A 1-D tile plan in pixels: starts, tile length, and the overlap between neighbours.
pub(crate) struct TilePlan {
    pub(crate) starts: Vec<usize>,
    pub(crate) len: usize,
    pub(crate) overlap: Vec<usize>,
}

/// Same arithmetic as tela's `split_tiles` (models/common/tile.cpp).
pub(crate) fn split_tiles(
    input_len: usize,
    overlap_min: usize,
    tile_px: usize,
    ratio: usize,
) -> TilePlan {
    if tile_px >= input_len {
        return TilePlan {
            starts: vec![0],
            len: input_len,
            overlap: Vec::new(),
        };
    }
    let mut n = input_len.div_ceil(tile_px);
    loop {
        let overlaps = vec![overlap_min; n - 1];
        let total: usize = overlaps.iter().sum::<usize>() + input_len;
        if total <= tile_px * n {
            let remaining = tile_px * n - total;
            let mut overlaps = overlaps;
            for i in 0..remaining / ratio {
                overlaps[i % (n - 1)] += ratio;
            }
            let mut starts = vec![0usize; n];
            for i in 0..n - 1 {
                starts[i + 1] = starts[i] + tile_px - overlaps[i];
            }
            return TilePlan {
                starts,
                len: tile_px,
                overlap: overlaps,
            };
        }
        n += 1;
    }
}

/// Each axis uses one tile size throughout a decode. Keep the overlapping
/// strips in FP32 until the same vertical-then-horizontal blends are complete.
fn stitch_tiles(
    py: &TilePlan,
    px: &TilePlan,
    mut decode: impl FnMut(usize, usize, &mut [f32]) -> Result<(), String>,
) -> Result<Vec<f32>, String> {
    let (th, tw) = (py.len, px.len);
    let (h, w) = (
        py.starts.last().unwrap() + th,
        px.starts.last().unwrap() + tw,
    );
    let mut canvas = vec![0.; 3 * h * w];
    let mut img = vec![0.; 3 * th * tw];
    let mut above = Vec::new();
    let mut below = Vec::new();
    let mut left = Vec::new();
    let blend = |a: f32, b: f32, i: usize, ov: usize| {
        let t = i as f32 / ov as f32;
        a * (1. - t) + b * t
    };
    for (i, &y0) in py.starts.iter().enumerate() {
        let top = if i == 0 { 0 } else { py.overlap[i - 1] };
        let bottom = py.overlap.get(i).copied().unwrap_or(0);
        let keep_h = th - bottom;
        below.resize(3 * bottom * w, 0.);
        for (j, &x0) in px.starts.iter().enumerate() {
            decode(y0, x0, &mut img)?;
            let prev = if j == 0 { 0 } else { px.overlap[j - 1] };
            let next = px.overlap.get(j).copied().unwrap_or(0);
            let keep_w = tw - next;
            for c in 0..3 {
                for y in 0..th {
                    let start = (c * th + y) * tw;
                    let row = &mut img[start..start + tw];
                    if y < top {
                        let src = (c * top + y) * w + x0;
                        for x in 0..tw {
                            row[x] = blend(above[src + x], row[x], y, top);
                        }
                    }
                    for x in 0..prev {
                        row[x] = blend(left[(c * th + y) * prev + x], row[x], x, prev);
                    }
                    let dst = if y < keep_h {
                        let offset = (c * h + y0 + y) * w + x0;
                        &mut canvas[offset..offset + keep_w]
                    } else {
                        let offset = (c * bottom + y - keep_h) * w + x0;
                        &mut below[offset..offset + keep_w]
                    };
                    dst.copy_from_slice(&row[..keep_w]);
                }
            }
            left.clear();
            if next != 0 {
                for row in img.chunks_exact(tw) {
                    left.extend_from_slice(&row[keep_w..]);
                }
            }
        }
        std::mem::swap(&mut above, &mut below);
    }
    Ok(canvas)
}

/// Model-free count, using the same geometry as the actual VAE decoder.
pub fn decode_tile_count(width: usize, height: usize) -> usize {
    let tiles = |n| split_tiles(n, 64, 256, VAE_PATCH).starts.len();
    tiles(width) * tiles(height)
}

/// The reference path also remains available for stage-by-stage comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageVaeMode {
    Sync,
    Queued,
    Fused,
}
impl ImageVaeMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Sync => "sync",
            Self::Queued => "queued",
            Self::Fused => "fused",
        }
    }
    fn resolve(w: &VaeDecoderWeights) -> Result<Self, String> {
        // Guard automatic fusion by the actual shape of the decoded checkpoint.
        // Fixtures and custom heads still have the original SIMT implementation.
        let supported = cfg!(windows)
            && env!("TELA_COMPILED_ARCH") == "gfx1100"
            && w.layers.len() == 24
            && (w.x_embed.n, w.x_embed.k) == (1024, 24)
            && (w.proj_out.n, w.proj_out.k) == (768, 1024)
            && w.layers.iter().all(|l| {
                [
                    (l.qkv.n, l.qkv.k),
                    (l.out_proj.n, l.out_proj.k),
                    (l.w1.n, l.w1.k),
                    (l.w2.n, l.w2.k),
                ] == [(3072, 1024), (1024, 1024), (8192, 1024), (1024, 4096)]
            });
        let setting = std::env::var_os("TELA_IMAGE_VAE_LINEAR");
        Self::select(
            setting
                .as_deref()
                .map(|s| s.to_str().ok_or("invalid TELA_IMAGE_VAE_LINEAR"))
                .transpose()?,
            supported,
        )
    }
    fn select(setting: Option<&str>, supported: bool) -> Result<Self, String> {
        match setting {
            None | Some("auto") => Ok(if supported { Self::Fused } else { Self::Sync }),
            Some("sync") => Ok(Self::Sync),
            Some("queued") => Ok(Self::Queued),
            Some("fused") => Ok(Self::Fused),
            _ => Err("TELA_IMAGE_VAE_LINEAR expects auto, sync, queued or fused".into()),
        }
    }
}

/// VAE weights resident on the device (about 0.6 GiB).
pub struct GpuVae {
    mode: ImageVaeMode,
    post_quant: DeviceBuffer,
    x_embed: GpuLinear,
    proj_out: GpuLinear,
    layers: Vec<GpuVaeLayer>,
    norm_out_w: DeviceBuffer,
    norm_out_b: DeviceBuffer,
    reg_tokens: Vec<f32>,
    mask_token: Vec<f32>,
    inner: usize,
}

// Fixed geometry for every tile in one decode, including the last row/column.
// Each kernel writes all live rows before they are consumed. Padding is never read.
struct TileScratch {
    shape: (usize, usize),
    input: DeviceBuffer,
    d_z: DeviceBuffer,
    x: DeviceBuffer,
    normed: DeviceBuffer,
    qkv: DeviceBuffer,
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    attn: DeviceBuffer,
    branch: DeviceBuffer,
    gu: DeviceBuffer,
    mid: DeviceBuffer,
    acc: Option<DeviceBuffer>,
    px: DeviceBuffer,
    img: DeviceBuffer,
    d_cos: DeviceBuffer,
    d_sin: DeviceBuffer,
    suffix: Vec<u16>,
}
impl TileScratch {
    fn new(vae: &GpuVae, h: usize, w: usize) -> Result<Self, String> {
        if !(1..=16).contains(&h) || !(1..=16).contains(&w) {
            return Err("invalid VAE tile size".into());
        }
        let patches = h * w;
        let seq = patches + VAE_SUFFIX;
        let padded = seq.next_multiple_of(64);
        let hidden = padded * VAE_DIM;
        let inner = vae.inner;
        let mut suffix = f16_slice(&vae.reg_tokens);
        suffix.extend_from_slice(&f16_slice(&vae.mask_token));
        if suffix.len() != VAE_SUFFIX * VAE_DIM {
            return Err("invalid VAE suffix".into());
        }
        let (cos, sin): (Vec<_>, Vec<_>) = tela_core::vae::vae_rope2d(h, w).into_iter().unzip();
        if cos.len() != seq * VAE_ROPE_PAIRS {
            return Err("invalid VAE rotation table".into());
        }
        Ok(Self {
            shape: (h, w),
            input: DeviceBuffer::new(patches * VAE_LATENT_CHANNELS * 4)?,
            d_z: DeviceBuffer::new(patches * 32 * 2)?,
            x: DeviceBuffer::new(hidden * 2)?,
            normed: DeviceBuffer::new(hidden * 2)?,
            qkv: DeviceBuffer::new(hidden * 3 * 2)?,
            q: DeviceBuffer::new(hidden * 4)?,
            k: DeviceBuffer::new(hidden * 4)?,
            v: DeviceBuffer::new(hidden * 2)?,
            attn: DeviceBuffer::new(hidden * 2)?,
            branch: DeviceBuffer::new(hidden * 2)?,
            gu: DeviceBuffer::new(padded * 2 * inner * 2)?,
            mid: DeviceBuffer::new(padded * inner * 2)?,
            acc: if vae.mode == ImageVaeMode::Fused {
                None
            } else {
                Some(DeviceBuffer::new(
                    padded * (2 * inner).max(3 * VAE_DIM).max(VAE_PROJ) * 4,
                )?)
            },
            px: DeviceBuffer::new(patches * VAE_PROJ * 2)?,
            img: DeviceBuffer::new(patches * VAE_PROJ * 4)?,
            d_cos: DeviceBuffer::upload(&cos)?,
            d_sin: DeviceBuffer::upload(&sin)?,
            suffix,
        })
    }
}

impl GpuVae {
    pub fn upload(w: &VaeDecoderWeights) -> Result<Self, String> {
        Self::upload_with_progress(w, |_, _| {})
    }

    pub fn upload_with_progress(
        w: &VaeDecoderWeights,
        mut progress: impl FnMut(usize, usize),
    ) -> Result<Self, String> {
        let mode = ImageVaeMode::resolve(w)?;
        let mut layers = Vec::with_capacity(w.layers.len());
        for l in &w.layers {
            layers.push(GpuVaeLayer {
                qkv: GpuLinear::upload(&l.qkv)?,
                out_proj: GpuLinear::upload(&l.out_proj)?,
                w1: GpuLinear::upload(&l.w1)?,
                w2: GpuLinear::upload(&l.w2)?,
                norm1: DeviceBuffer::upload(&l.norm1)?,
                norm2: DeviceBuffer::upload(&l.norm2)?,
                scale1: match &l.scale1 {
                    Some(s) => Some(DeviceBuffer::upload(s)?),
                    None => None,
                },
                scale2: match &l.scale2 {
                    Some(s) => Some(DeviceBuffer::upload(s)?),
                    None => None,
                },
            });
            progress(layers.len(), w.layers.len());
        }
        let inner = w.layers.first().map_or(4096, |l| l.w1.n / 2);
        if w.latents_mean.len() != 24
            || w.latents_std.len() != 24
            || w.post_quant.w.len() != 24 * 24
            || w.post_quant.b.as_ref().is_some_and(|b| b.len() != 24)
        {
            return Err("expected a 24-channel VAE projection".into());
        }
        let mut params = w.latents_mean.clone();
        params.extend_from_slice(&w.latents_std);
        params.extend_from_slice(&w.post_quant.w);
        params.extend_from_slice(w.post_quant.b.as_deref().unwrap_or(&[0.; 24]));
        Ok(Self {
            mode,
            post_quant: DeviceBuffer::upload(&params)?,
            x_embed: GpuLinear::upload(&w.x_embed)?,
            proj_out: GpuLinear::upload(&w.proj_out)?,
            layers,
            norm_out_w: DeviceBuffer::upload(&w.norm_out_w)?,
            norm_out_b: DeviceBuffer::upload(&w.norm_out_b)?,
            reg_tokens: w.reg_tokens.clone(),
            mask_token: w.mask_token.clone(),
            inner,
        })
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn mode(&self) -> ImageVaeMode {
        self.mode
    }

    /// For isolated, serial A/B probes. Each decode creates its own workspace.
    pub fn set_mode(&mut self, mode: ImageVaeMode) {
        self.mode = mode;
    }

    fn gemm(
        &self,
        lin: &GpuLinear,
        x: &DeviceBuffer,
        rows: usize,
        out: &mut DeviceBuffer,
        workspace: &mut Option<DeviceBuffer>,
    ) -> Result<(), String> {
        Self::linear(self.mode, lin, x, rows, out, workspace.as_mut())
    }
    fn linear(
        mode: ImageVaeMode,
        lin: &GpuLinear,
        x: &DeviceBuffer,
        rows: usize,
        out: &mut DeviceBuffer,
        acc: Option<&mut DeviceBuffer>,
    ) -> Result<(), String> {
        let (n, k) = (lin.n, lin.k_pad);
        if !(1..=320).contains(&rows)
            || !(1..=65536).contains(&n)
            || !(16..=65536).contains(&k)
            || k % 16 != 0
            || x.bytes < rows * k * 2
            || lin.w.bytes < n * k * 2
            || out.bytes < rows * n * 2
            || lin.bias.as_ref().is_some_and(|b| b.bytes < n * 4)
            || (mode == ImageVaeMode::Fused && n % 64 != 0)
            || (mode != ImageVaeMode::Fused && acc.as_ref().is_none_or(|a| a.bytes < rows * n * 4))
        {
            return Err(format!(
                "invalid VAE projection shape or capacity {rows}x{n}x{k}"
            ));
        }
        if mode != ImageVaeMode::Sync {
            let tmp = if mode == ImageVaeMode::Fused {
                std::ptr::null_mut()
            } else {
                acc.unwrap().ptr.cast()
            };
            let rc = unsafe {
                hip_image_vae_linear(
                    x.ptr,
                    lin.w.ptr,
                    lin.bias_ptr(),
                    out.ptr,
                    tmp,
                    rows as i32,
                    n as i32,
                    k as i32,
                )
            };
            return check(rc, "image VAE linear");
        }
        let acc = acc.unwrap();
        let rc = unsafe {
            hip_vae_gemm(
                x.ptr,
                lin.w.ptr,
                acc.ptr as *mut f32,
                rows as c_int,
                lin.n as c_int,
                lin.k_pad as c_int,
            )
        };
        check(rc, "vae gemm")?;
        let rc = unsafe {
            hip_vae_gemm_epilogue(
                acc.ptr as *const f32,
                lin.bias_ptr(),
                out.ptr,
                rows as c_int,
                lin.n as c_int,
            )
        };
        check(rc, "vae gemm epilogue")
    }

    /// Decode `[24, h_lat*w_lat]` latents to `[3, 16*h_lat, 16*w_lat]` pixels in `[0, 1]`.
    pub fn decode(
        &self,
        latent: &[f32],
        h_lat: usize,
        w_lat: usize,
        n_layers: usize,
        eps: f32,
    ) -> Result<Vec<f32>, String> {
        self.decode_with_progress(latent, h_lat, w_lat, n_layers, eps, |_, _| {})
    }

    /// Notify after each decoded tile, including the single-tile case.
    pub fn decode_with_progress(
        &self,
        latent: &[f32],
        h_lat: usize,
        w_lat: usize,
        n_layers: usize,
        eps: f32,
        mut progress: impl FnMut(usize, usize),
    ) -> Result<Vec<f32>, String> {
        let py = split_tiles(h_lat * VAE_PATCH, 64, 256, VAE_PATCH);
        let px = split_tiles(w_lat * VAE_PATCH, 64, 256, VAE_PATCH);
        if py.starts.len() == 1 && px.starts.len() == 1 {
            let (img, _) =
                self.decode_tile_impl(latent, h_lat, w_lat, n_layers, eps, false, None)?;
            progress(1, 1);
            return Ok(img);
        }
        self.decode_tiled(latent, h_lat, w_lat, n_layers, eps, &py, &px, &mut progress)
    }

    /// Same decode, but also return the per-token `proj_out` result: `(px, img)`.
    pub fn decode_px(
        &self,
        latent: &[f32],
        h_lat: usize,
        w_lat: usize,
        n_layers: usize,
        eps: f32,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        if split_tiles(h_lat * VAE_PATCH, 64, 256, VAE_PATCH)
            .starts
            .len()
            > 1
            || split_tiles(w_lat * VAE_PATCH, 64, 256, VAE_PATCH)
                .starts
                .len()
                > 1
        {
            return Err("decode_px: single-tile latents only".into());
        }
        let (img, px) = self.decode_tile_impl(latent, h_lat, w_lat, n_layers, eps, true, None)?;
        Ok((px, img))
    }

    /// Debug hook: `(x after embed, x after each layer, px, img)`.
    #[allow(clippy::type_complexity)]
    pub fn decode_stages(
        &self,
        latent: &[f32],
        h_lat: usize,
        w_lat: usize,
        n_layers: usize,
        eps: f32,
    ) -> Result<(Vec<Vec<f32>>, Vec<f32>, Vec<f32>), String> {
        if split_tiles(h_lat * VAE_PATCH, 64, 256, VAE_PATCH)
            .starts
            .len()
            > 1
            || split_tiles(w_lat * VAE_PATCH, 64, 256, VAE_PATCH)
                .starts
                .len()
                > 1
        {
            return Err("decode_stages: single-tile latents only".into());
        }
        let mut stages = Vec::new();
        let (img, px) =
            self.decode_tile_impl(latent, h_lat, w_lat, n_layers, eps, true, Some(&mut stages))?;
        Ok((stages, px, img))
    }

    /// Spatial tiled decode, matching tela's `split_tiles` and ComfyUI's `tiled_decode`:
    /// 256px tiles with 64px linear cross-fades between neighbours.
    fn decode_tiled(
        &self,
        latent: &[f32],
        h_lat: usize,
        w_lat: usize,
        n_layers: usize,
        eps: f32,
        py: &TilePlan,
        px: &TilePlan,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Vec<f32>, String> {
        let (th, tw) = (py.len / VAE_PATCH, px.len / VAE_PATCH);
        let mut scratch = TileScratch::new(self, th, tw)?;
        let mut tile = vec![0.; VAE_LATENT_CHANNELS * th * tw];
        let total = py.starts.len() * px.starts.len();
        let mut done = 0;
        stitch_tiles(py, px, |y0, x0, img| {
            for c in 0..VAE_LATENT_CHANNELS {
                for y in 0..th {
                    let src = (c * h_lat + y0 / VAE_PATCH + y) * w_lat + x0 / VAE_PATCH;
                    let dst = (c * th + y) * tw;
                    tile[dst..dst + tw].copy_from_slice(&latent[src..src + tw]);
                }
            }
            self.decode_into(&tile, &mut scratch, n_layers, eps, img, None)?;
            done += 1;
            progress(done, total);
            Ok(())
        })
    }

    fn decode_tile_impl(
        &self,
        latent: &[f32],
        h_lat: usize,
        w_lat: usize,
        n_layers: usize,
        eps: f32,
        want_px: bool,
        stages: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let mut scratch = TileScratch::new(self, h_lat, w_lat)?;
        let mut out = vec![0.0; 3 * h_lat * VAE_PATCH * w_lat * VAE_PATCH];
        self.decode_into(latent, &mut scratch, n_layers, eps, &mut out, stages)?;
        let px = if want_px {
            download_f16(&scratch.px, h_lat * w_lat * VAE_PROJ)?
        } else {
            Vec::new()
        };
        Ok((out, px))
    }

    fn decode_into(
        &self,
        latent: &[f32],
        scratch: &mut TileScratch,
        n_layers: usize,
        eps: f32,
        out: &mut [f32],
        mut stages: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<(), String> {
        let (h_lat, w_lat) = scratch.shape;
        let (dim, heads, hd, inner) = (VAE_DIM, VAE_HEADS, VAE_HEAD_DIM, self.inner);
        let num_patches = h_lat * w_lat;
        let seq = num_patches + VAE_SUFFIX;
        if latent.len() != VAE_LATENT_CHANNELS * num_patches || out.len() != num_patches * VAE_PROJ
        {
            return Err("VAE tile shape mismatch".into());
        }
        let TileScratch {
            input,
            d_z,
            x,
            normed,
            qkv,
            q,
            k,
            v,
            attn,
            branch,
            gu,
            mid,
            acc,
            px,
            img,
            d_cos,
            d_sin,
            suffix,
            ..
        } = scratch;
        input.write_slice(0, latent)?;
        let rc = unsafe {
            hip_vae_post_quant(
                input.ptr,
                self.post_quant.ptr,
                d_z.ptr,
                num_patches as c_int,
            )
        };
        check(rc, "vae post quant")?;
        self.gemm(&self.x_embed, d_z, num_patches, x, acc)?;
        // The transformer mutates the register and mask tokens on every tile.
        x.write_slice(num_patches * dim * 2, suffix)?;
        if let Some(st) = stages.as_deref_mut() {
            st.push(ctx(download_f16(x, seq * dim), "download x0")?);
        }
        let scale = 1.0f32 / (hd as f32).sqrt();
        let layers = n_layers.min(self.layers.len());
        for layer in self.layers.iter().take(layers) {
            let rc = unsafe {
                hip_vae_rms_norm(
                    x.ptr,
                    layer.norm1.ptr as *const f32,
                    normed.ptr,
                    seq as c_int,
                    dim as c_int,
                    eps,
                )
            };
            check(rc, "vae rms norm 1")?;

            self.gemm(&layer.qkv, normed, seq, qkv, acc)?;

            let rc = unsafe {
                hip_vae_qkv_rope(
                    qkv.ptr,
                    d_cos.ptr as *const f32,
                    d_sin.ptr as *const f32,
                    q.ptr as *mut f32,
                    k.ptr as *mut f32,
                    v.ptr,
                    seq as c_int,
                    heads as c_int,
                    hd as c_int,
                    VAE_ROPE_PAIRS as c_int,
                    eps,
                )
            };
            check(rc, "vae qkv rope")?;

            let rc = unsafe {
                hip_vae_attn(
                    q.ptr as *const f32,
                    k.ptr as *const f32,
                    v.ptr,
                    attn.ptr,
                    seq as c_int,
                    heads as c_int,
                    hd as c_int,
                    scale,
                )
            };
            check(rc, "vae attention")?;

            self.gemm(&layer.out_proj, attn, seq, branch, acc)?;
            let sc = layer
                .scale1
                .as_ref()
                .map_or(std::ptr::null(), |s| s.ptr as *const f32);
            let rc = unsafe {
                hip_vae_scale_residual(x.ptr, branch.ptr, sc, (seq * dim) as i64, dim as c_int)
            };
            check(rc, "vae residual 1")?;

            let rc = unsafe {
                hip_vae_rms_norm(
                    x.ptr,
                    layer.norm2.ptr as *const f32,
                    normed.ptr,
                    seq as c_int,
                    dim as c_int,
                    eps,
                )
            };
            check(rc, "vae rms norm 2")?;

            self.gemm(&layer.w1, normed, seq, gu, acc)?;
            let rc =
                unsafe { hip_vae_swiglu(gu.ptr, mid.ptr, (seq * inner) as i64, inner as c_int) };
            check(rc, "vae swiglu")?;
            self.gemm(&layer.w2, mid, seq, branch, acc)?;
            let sc = layer
                .scale2
                .as_ref()
                .map_or(std::ptr::null(), |s| s.ptr as *const f32);
            let rc = unsafe {
                hip_vae_scale_residual(x.ptr, branch.ptr, sc, (seq * dim) as i64, dim as c_int)
            };
            check(rc, "vae residual 2")?;
            if let Some(st) = stages.as_deref_mut() {
                st.push(ctx(download_f16(x, seq * dim), "download x")?);
            }
        }

        let rc = unsafe {
            hip_vae_layer_norm(
                x.ptr,
                self.norm_out_w.ptr as *const f32,
                self.norm_out_b.ptr as *const f32,
                normed.ptr,
                num_patches as c_int,
                dim as c_int,
                eps,
            )
        };
        check(rc, "vae head norm")?;
        self.gemm(&self.proj_out, normed, num_patches, px, acc)?;

        let rc = unsafe {
            hip_vae_unpatchify(
                px.ptr,
                img.ptr as *mut f32,
                num_patches as c_int,
                w_lat as c_int,
                h_lat as c_int,
                VAE_PATCH as c_int,
                VAE_PROJ as c_int,
            )
        };
        check(rc, "vae unpatchify")?;

        ctx(img.download(out), "download image")
    }
}

#[allow(dead_code)]
fn _assert_dims() {
    // The kernels assume these; keep the constants honest.
    assert_eq!(VAE_HEADS * VAE_HEAD_DIM, VAE_DIM);
    assert_eq!(VAE_REG + 1, VAE_SUFFIX);
}

#[cfg(test)]
mod tile_tests {
    use super::*;
    // FNV over FP32 bit patterns from the original crop-and-blend implementation.
    // Each tile has different values, including at four-way intersections.
    fn check_join(w: usize, h: usize, tiles: usize, expected: u64) {
        let px = split_tiles(w, 64, 256, 16);
        let py = split_tiles(h, 64, 256, 16);
        let mut count = 0;
        let got = stitch_tiles(&py, &px, |y, x, out| {
            count += 1;
            let mut seed = (y * 9973 + x + 1) as u32;
            for v in out {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = seed as f32 / u32::MAX as f32;
            }
            Ok(())
        })
        .unwrap();
        assert_eq!((got.len(), count), (w * h * 3, tiles));
        assert_eq!(decode_tile_count(w, h), tiles);
        let hash = got.iter().fold(0xcbf29ce484222325u64, |h, x| {
            (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3)
        });
        assert_eq!(hash, expected, "{w}x{h}");
    }
    #[test]
    fn stitch_parity() {
        check_join(64, 288, 2, 0x478ad374830560ec);
        check_join(320, 128, 2, 0xa3cb72cea9c8a2ae);
        check_join(288, 288, 4, 0x3af22a2ce3de0d47);
        check_join(992, 608, 15, 0xdf546df36186899a);
    }
    #[test]
    #[ignore = "host-only large canvas stitching, about 200 MiB peak"]
    fn poster_stitch_parity() {
        check_join(1088, 1920, 60, 0x6539835a9df96f74);
        check_join(1536, 2720, 112, 0xd6fd8fca436dee96);
        check_join(2144, 3808, 220, 0x7dbdef5585ad6b48);
        check_join(2816, 2816, 225, 0x994b8b8c52c61b5e);
        check_join(4320, 1856, 230, 0x374669b612f825e4);
        check_join(3072, 5440, 448, 0xd92fbcec369ed5cd);
        check_join(4096, 4096, 441, 0xd25b8d5146646e4a);
        check_join(6112, 2624, 448, 0x4cd615903a4210d1);
    }
}

#[cfg(test)]
mod image_linear_tests {
    use super::*;
    use crate::events::{stats, Events};
    use ImageVaeMode::*;

    #[test]
    fn automatic_fusion_requires_a_supported_decoder_and_respects_overrides() {
        for supported in [true, false] {
            for flag in [None, Some("auto")] {
                assert_eq!(
                    ImageVaeMode::select(flag, supported).unwrap(),
                    if supported { Fused } else { Sync }
                );
            }
            for mode in [Sync, Queued, Fused] {
                assert_eq!(
                    ImageVaeMode::select(Some(mode.name()), supported).unwrap(),
                    mode
                );
            }
            assert!(ImageVaeMode::select(Some("typo"), supported).is_err());
        }
    }

    #[test]
    fn tile_grid_covers_suffix_and_projection_tails_once() {
        // Match the 256-thread HIP mapping. Each thread owns 16 results.
        for m in [1, 5, 31, 63, 64, 65, 165, 256, 261] {
            let mut hits = vec![0u8; m * 64];
            for row in (0..m).step_by(64) {
                for t in 0..256 {
                    for i in 0..4 {
                        let y = row + t / 16 + 16 * i;
                        if y < m {
                            for j in 0..4 {
                                hits[y * 64 + t % 16 + j * 16] += 1;
                            }
                        }
                    }
                }
            }
            assert!(hits.iter().all(|&v| v == 1));
        }
    }

    #[test]
    #[ignore = "requires an idle gfx1100 GPU"]
    fn image_vae_projection_parity() -> Result<(), String> {
        crate::select_device(0)?;
        let timer = Events::<2>::new()?;
        let mut seed = 12345u32;
        let mut random = |n| {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    f16_bits(((seed >> 16) as f32 - 32768.) / 65536.)
                })
                .collect::<Vec<_>>()
        };
        for (m, n, k, with_bias) in [
            (1, 64, 16, false),
            (63, 128, 32, true),
            (64, 128, 48, false),
            (65, 64, 64, true),
            (256, VAE_DIM, 32, true),
            (261, 3 * VAE_DIM, VAE_DIM, true),
            (261, VAE_DIM, VAE_DIM, true),
            (261, 8192, VAE_DIM, true),
            (261, VAE_DIM, 4096, true),
            (256, VAE_PROJ, VAE_DIM, true),
        ] {
            let x = DeviceBuffer::upload(&random(m * k))?;
            let lin = GpuLinear {
                n,
                k_pad: k,
                w: DeviceBuffer::upload(&random(n * k))?,
                bias: if with_bias {
                    Some(DeviceBuffer::upload(
                        &(0..n).map(|c| (c as f32 - 63.) / 8192.).collect::<Vec<_>>(),
                    )?)
                } else {
                    None
                },
            };
            let mut acc = DeviceBuffer::new(m * n * 4)?;
            let guard = vec![0x7e01u16; (m.next_multiple_of(64) + 1) * n];
            let mut results = [
                DeviceBuffer::upload(&guard)?,
                DeviceBuffer::upload(&guard)?,
                DeviceBuffer::upload(&guard)?,
            ];
            let mut latencies = [Vec::new(), Vec::new(), Vec::new()];
            let modes = [Sync, Queued, Fused];
            for rep in 0..25 {
                for j in 0..3 {
                    let i = (j + rep) % 3;
                    timer.mark(0)?;
                    GpuVae::linear(
                        modes[i],
                        &lin,
                        &x,
                        m,
                        &mut results[i],
                        (i != 2).then_some(&mut acc),
                    )?;
                    timer.mark(1)?;
                    timer.finish()?;
                    if rep >= 5 {
                        latencies[i].push(timer.ms(0, 1)?);
                    }
                }
            }
            let mut expected = Vec::new();
            for (i, out) in results.iter().enumerate() {
                let mut bits = vec![0u16; guard.len()];
                out.download(&mut bits)?;
                assert!(bits[..m * n].iter().all(|&v| v & 0x7c00 != 0x7c00));
                assert!(bits[m * n..] == guard[m * n..]);
                if i == 0 {
                    expected = bits;
                } else {
                    assert!(bits == expected, "VAE {m}x{n}x{k} {:?}", modes[i]);
                }
            }
            for (i, samples) in latencies.iter().enumerate() {
                if samples.iter().all(|&t| t > 0.) {
                    println!(
                        "TPES_VAE_LINEAR_V02 {}",
                        serde_json::json!({"mode":modes[i].name(),"m":m,"n":n,"k":k,"exact":true,"warmup":5,"hip_event_ms":stats(samples)})
                    );
                } else if m >= 256 {
                    return Err("unresolved VAE timing interval".into());
                }
            }
        }
        Ok(())
    }
}
