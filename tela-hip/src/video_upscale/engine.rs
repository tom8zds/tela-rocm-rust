//! RelayVSR inference engine (DiT + per-frame Flash VAE) on the HIP kernels.
//!
//! `prepare` is host-only and performs every model/shape/budget check before any
//! device allocation. `upscale_video` runs the two sequential phases:
//!
//! 1. DiT: keyframe u8 -> latent preprocessing -> 30 blocks with INT8-ConvRot or
//!    BF16 linears -> flow head -> host BF16 `z0` cache (all DiT buffers dropped).
//! 2. Flash VAE: per-window condition encoding and per-frame decoding into RGB u8.
//!
//! Every allocation is charged to a ledger whose limit is the corresponding host
//! planner bucket, so the actual device footprint never exceeds `MemoryPlan`.

use std::ffi::c_void;
use std::path::{Path, PathBuf};

use bytemuck::cast_slice;
use tela_core::safetensors::MappedSafeTensors;
use tela_core::video_upscale::relayvsr::*;

use super::ffi::*;
use super::weights::{concat_bf16_rows, read_bf16_u16, read_f32, read_i8_bytes, read_scale_rows};
use crate::DeviceBuffer;

/// Host-side validated RelayVSR configuration and memory plan.
#[derive(Debug, Clone)]
pub struct Prepared {
    pub arch: ArchConfig,
    pub flash: FlashConfig,
    pub fmt: WeightFormat,
    pub on_the_fly: bool,
    pub plan: MemoryPlan,
    pub checkpoint: PathBuf,
    pub vae: PathBuf,
    pub interval: usize,
    pub detail: f32,
    pub seed: u64,
    pub h_in: usize,
    pub w_in: usize,
    pub frames: usize,
    pub out_h: usize,
    pub out_w: usize,
}

/// Callback interface between the engine and the media front end.
///
/// `fetch_frame` must return `h_in * w_in * 3` RGB24 bytes for any frame index
/// (`fetch_frame` is called again for keyframes at Flash window boundaries).
pub trait VideoIo {
    fn fetch_frame(&mut self, index: usize, dst: &mut [u8]) -> Result<(), String>;
    fn emit_frame(&mut self, index: usize, src: &[u8]) -> Result<(), String>;
    fn progress(&mut self, _stage: &str, _done: usize, _total: usize) {}
}

fn chk(rc: i32, what: &str) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!(
            "RelayVSR kernel {what} failed: {}",
            crate::hip_error(rc)
        ))
    }
}

/// Probe the DiT + Flash VAE checkpoints, validate the requested scale/quantisation
/// and compute the VRAM plan. No HIP calls are made here.
pub fn prepare(
    checkpoint: &Path,
    vae: &Path,
    opts: &RelayOptions,
    h_in: usize,
    w_in: usize,
    frames: usize,
    input_seed: u64,
    budget_bytes: Option<u64>,
) -> Result<Prepared, String> {
    if h_in == 0 || w_in == 0 || frames == 0 {
        return Err("relayvsr: video dimensions and frame count must be positive".into());
    }
    // Keep kernel `int` arguments and host byte-size arithmetic well inside range.
    if h_in > 1 << 20 || w_in > 1 << 20 || frames > 1 << 24 {
        return Err(format!(
            "relayvsr: video shape {w_in}x{h_in}x{frames} is too large for this implementation"
        ));
    }
    if opts.interval <= 0 {
        return Err("relayvsr: keyframe interval must be positive".into());
    }
    let dit_st = MappedSafeTensors::open(checkpoint).map_err(|e| {
        format!(
            "relayvsr: failed to open checkpoint {}: {e}",
            checkpoint.display()
        )
    })?;
    let arch = probe_arch(&dit_st)
        .map_err(|e| format!("relayvsr: checkpoint {}: {e}", checkpoint.display()))?
        .ok_or_else(|| {
            format!(
                "relayvsr: {} is not a RelayVSR checkpoint (missing lq_proj_in/positive_conditioning/head markers)",
                checkpoint.display()
            )
        })?;
    check_scale_match(opts, arch.upscale_factor).map_err(|e| e.to_string())?;
    let (fmt, on_the_fly) = resolve_weight_format(&arch, opts).map_err(|e| e.to_string())?;

    let vae_st = MappedSafeTensors::open(vae)
        .map_err(|e| format!("relayvsr: failed to open Flash VAE {}: {e}", vae.display()))?;
    let flash = probe_flash_config(&vae_st, arch.upscale_factor)
        .map_err(|e| format!("relayvsr: Flash VAE {}: {e}", vae.display()))?;

    let interval = opts.interval as usize;
    let plan = plan_for_budget(
        &arch,
        &flash,
        fmt,
        h_in,
        w_in,
        frames,
        interval,
        budget_bytes,
    )
    .map_err(|e| format!("relayvsr: {e}"))?;

    let scale = arch.upscale_factor as usize;
    let out_h = h_in
        .checked_mul(scale)
        .ok_or_else(|| "relayvsr: output height overflow".to_string())?;
    let out_w = w_in
        .checked_mul(scale)
        .ok_or_else(|| "relayvsr: output width overflow".to_string())?;
    let i32_max = i32::MAX as usize;
    for (name, value) in [
        ("h_in", h_in),
        ("w_in", w_in),
        ("frames", frames),
        ("keyframes", plan.keyframes),
        ("h_lat", plan.h_lat),
        ("w_lat", plan.w_lat),
        ("hp", plan.hp),
        ("wp", plan.wp),
        ("rows_max", plan.rows_max),
        ("out_h", out_h),
        ("out_w", out_w),
        ("dim", arch.dim as usize),
        ("ffn_dim", arch.ffn_dim as usize),
        ("depth", arch.depth as usize),
        ("text_len", arch.text_len as usize),
        ("chunk_frames", plan.chunk_frames),
    ] {
        if value > i32_max {
            return Err(format!(
                "relayvsr: {name}={value} exceeds the supported 32-bit range"
            ));
        }
    }
    let h_lat = plan.h_lat;
    let w_lat = plan.w_lat;
    let h_lq = h_lat
        .checked_mul(flash.latent_stride as usize)
        .ok_or_else(|| "relayvsr: latent padding height overflow".to_string())?;
    let w_lq = w_lat
        .checked_mul(flash.latent_stride as usize)
        .ok_or_else(|| "relayvsr: latent padding width overflow".to_string())?;
    for (name, value) in [("h_lq", h_lq), ("w_lq", w_lq)] {
        if value > i32_max {
            return Err(format!(
                "relayvsr: {name}={value} exceeds the supported 32-bit range"
            ));
        }
    }
    if h_lq % 4 != 0 || w_lq % 4 != 0 {
        return Err("relayvsr: internal Flash VAE spatial stride must divide by 4".into());
    }
    let _ = (
        h_in.checked_mul(w_in).and_then(|v| v.checked_mul(3)),
        out_h.checked_mul(out_w).and_then(|v| v.checked_mul(3)),
    );
    if h_in
        .checked_mul(w_in)
        .and_then(|v| v.checked_mul(3))
        .is_none()
        || out_h
            .checked_mul(out_w)
            .and_then(|v| v.checked_mul(3))
            .is_none()
    {
        return Err("relayvsr: frame byte size overflow".into());
    }

    let seed = opts.seed.unwrap_or(input_seed);
    Ok(Prepared {
        arch,
        flash,
        fmt,
        on_the_fly,
        plan,
        checkpoint: checkpoint.to_path_buf(),
        vae: vae.to_path_buf(),
        interval,
        detail: opts.detail,
        seed,
        h_in,
        w_in,
        frames,
        out_h,
        out_w,
    })
}

impl Prepared {
    pub fn keyframes(&self) -> Result<Vec<usize>, String> {
        relay_keyframes(self.frames, self.interval)
    }

    /// Fail before any allocation when the device does not have the planned peak.
    pub fn check_device_free(&self) -> Result<(), String> {
        let (free, total) = crate::vram_info();
        if free == 0 || total == 0 {
            return Err("relayvsr: unable to query HIP device memory".into());
        }
        if free < self.plan.peak_bytes {
            return Err(format!(
                "insufficient free VRAM for RelayVSR: plan requires {} MiB peak (DiT {} MiB, Flash VAE {} MiB, reserve {} MiB), device has {} MiB free of {} MiB",
                self.plan.peak_bytes >> 20,
                self.plan.dit_total_bytes >> 20,
                self.plan.flash_total_bytes >> 20,
                WORKSPACE_RESERVE_BYTES >> 20,
                free >> 20,
                total >> 20,
            ));
        }
        Ok(())
    }
}

struct Ledger {
    used: u64,
    limit: u64,
    label: &'static str,
}

impl Ledger {
    fn new(limit: u64, label: &'static str) -> Self {
        Self {
            used: 0,
            limit,
            label,
        }
    }
    fn alloc(&mut self, bytes: usize, what: &str) -> Result<DeviceBuffer, String> {
        let b = bytes as u64;
        let next = self
            .used
            .checked_add(b)
            .ok_or_else(|| format!("RelayVSR {} ledger overflow for {what}", self.label))?;
        if next > self.limit {
            return Err(format!(
                "RelayVSR internal {} allocation ledger exceeded ({} + {} > {}) while allocating {what}",
                self.label, self.used, b, self.limit
            ));
        }
        let buf = DeviceBuffer::new(bytes)
            .map_err(|e| format!("RelayVSR {what} allocation of {bytes} bytes failed: {e}"))?;
        self.used = next;
        Ok(buf)
    }
    fn upload_bytes(&mut self, bytes: &[u8], what: &str) -> Result<DeviceBuffer, String> {
        let buf = self.alloc(bytes.len(), what)?;
        if !bytes.is_empty() {
            buf.write_at(0, bytes)
                .map_err(|e| format!("RelayVSR upload {what}: {e}"))?;
        }
        Ok(buf)
    }
    fn check(&self, label: &str) -> Result<(), String> {
        if self.used > self.limit {
            Err(format!(
                "RelayVSR {label} ledger exceeded: {} > {}",
                self.used, self.limit
            ))
        } else {
            Ok(())
        }
    }
}

#[inline]
fn ptr(buf: &DeviceBuffer) -> *mut c_void {
    buf.ptr
}
#[inline]
fn cptr(buf: &DeviceBuffer) -> *const c_void {
    buf.ptr.cast_const()
}
#[inline]
fn at(buf: &DeviceBuffer, byte_off: usize) -> *mut c_void {
    debug_assert!(byte_off <= buf.bytes);
    unsafe { buf.ptr.cast::<u8>().add(byte_off).cast() }
}
#[inline]
fn c_at(buf: &DeviceBuffer, byte_off: usize) -> *const c_void {
    at(buf, byte_off) as *const c_void
}
#[inline]
fn p_add(p: *mut c_void, byte_off: usize) -> *mut c_void {
    unsafe { p.cast::<u8>().add(byte_off).cast() }
}
#[inline]
fn null_mut() -> *mut c_void {
    std::ptr::null_mut()
}
#[inline]
fn null_c() -> *const c_void {
    std::ptr::null()
}

fn up_bf16(
    st: &MappedSafeTensors,
    name: &str,
    ledger: &mut Ledger,
    what: &str,
) -> Result<DeviceBuffer, String> {
    let v = read_bf16_u16(st, name)?;
    ledger.upload_bytes(cast_slice(&v), what)
}

fn up_f32(
    st: &MappedSafeTensors,
    name: &str,
    ledger: &mut Ledger,
    what: &str,
) -> Result<DeviceBuffer, String> {
    let v = read_f32(st, name)?;
    ledger.upload_bytes(cast_slice(&v), what)
}

struct Bf16Linear {
    w: DeviceBuffer,
    b: Option<DeviceBuffer>,
}

impl Bf16Linear {
    fn bias(&self) -> *const c_void {
        self.b.as_ref().map(cptr).unwrap_or(null_c())
    }
}

fn load_bf16_linear(
    st: &MappedSafeTensors,
    stem: &str,
    rows: usize,
    cols: usize,
    with_bias: bool,
    ledger: &mut Ledger,
    what: &str,
) -> Result<Bf16Linear, String> {
    let weight_name = format!("{stem}.weight");
    let w = up_bf16(st, &weight_name, ledger, &format!("{what} weight"))?;
    if w.bytes != rows * cols * 2 {
        return Err(format!("{what}: weight byte size mismatch"));
    }
    let b = if with_bias {
        let bias_name = format!("{stem}.bias");
        let buf = up_bf16(st, &bias_name, ledger, &format!("{what} bias"))?;
        if buf.bytes != rows * 2 {
            return Err(format!("{what}: bias byte size mismatch"));
        }
        Some(buf)
    } else {
        None
    };
    Ok(Bf16Linear { w, b })
}

fn load_qkv_linear(
    st: &MappedSafeTensors,
    q_stem: &str,
    k_stem: &str,
    v_stem: &str,
    d: usize,
    kv_dim: usize,
    ledger: &mut Ledger,
    what: &str,
) -> Result<Bf16Linear, String> {
    let qw = read_bf16_u16(st, &format!("{q_stem}.weight"))?;
    let kw = read_bf16_u16(st, &format!("{k_stem}.weight"))?;
    let vw = read_bf16_u16(st, &format!("{v_stem}.weight"))?;
    if qw.len() != d * d || kw.len() != kv_dim * d || vw.len() != kv_dim * d {
        return Err(format!("{what}: fused QKV weight shapes mismatch"));
    }
    let wv = concat_bf16_rows(&[&qw, &kw, &vw]);
    let w = ledger.upload_bytes(cast_slice(&wv), &format!("{what} weight"))?;
    let qb = read_bf16_u16(st, &format!("{q_stem}.bias"))?;
    let kb = read_bf16_u16(st, &format!("{k_stem}.bias"))?;
    let vb = read_bf16_u16(st, &format!("{v_stem}.bias"))?;
    if qb.len() != d || kb.len() != kv_dim || vb.len() != kv_dim {
        return Err(format!("{what}: fused QKV bias shapes mismatch"));
    }
    let bv = concat_bf16_rows(&[&qb, &kb, &vb]);
    let b = ledger.upload_bytes(cast_slice(&bv), &format!("{what} bias"))?;
    Ok(Bf16Linear { w, b: Some(b) })
}

enum DitLinear {
    Bf16 {
        w: DeviceBuffer,
        b: DeviceBuffer,
    },
    Int8 {
        w: DeviceBuffer,
        scale: DeviceBuffer,
        b: DeviceBuffer,
    },
}

impl DitLinear {
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        x: *const c_void,
        sx: *const c_void,
        out: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        mode: i32,
        gate: *const c_void,
        residual: *const c_void,
    ) -> Result<(), String> {
        match self {
            DitLinear::Bf16 { w, b } => chk(
                unsafe {
                    relay_gemm_bf16(
                        x,
                        cptr(w),
                        cptr(b),
                        null_c(),
                        out,
                        m as i32,
                        n as i32,
                        k as i32,
                        mode,
                        gate,
                        residual,
                    )
                },
                "gemm_bf16",
            ),
            DitLinear::Int8 { w, scale, b } => {
                if sx.is_null() {
                    return Err("internal: INT8 linear requires activation scale".into());
                }
                chk(
                    unsafe {
                        relay_gemm_int8(
                            x,
                            cptr(w),
                            sx,
                            cptr(scale),
                            cptr(b),
                            out,
                            m as i32,
                            n as i32,
                            k as i32,
                            mode,
                            gate,
                            residual,
                        )
                    },
                    "gemm_int8",
                )
            }
        }
    }
}

fn load_dit_linear(
    st: &MappedSafeTensors,
    stem: &str,
    rows: usize,
    cols: usize,
    ckpt_fmt: WeightFormat,
    target_fmt: WeightFormat,
    on_the_fly: bool,
    ledger: &mut Ledger,
    load_scratch: Option<&DeviceBuffer>,
    what: &str,
) -> Result<DitLinear, String> {
    let b = up_bf16(st, &format!("{stem}.bias"), ledger, &format!("{what} bias"))?;
    if b.bytes != rows * 2 {
        return Err(format!("{what}: bias byte size mismatch"));
    }
    match target_fmt {
        WeightFormat::Bf16 => {
            let w = up_bf16(
                st,
                &format!("{stem}.weight"),
                ledger,
                &format!("{what} weight"),
            )?;
            if w.bytes != rows * cols * 2 {
                return Err(format!("{what}: BF16 weight byte size mismatch"));
            }
            Ok(DitLinear::Bf16 { w, b })
        }
        WeightFormat::Int8 => {
            if ckpt_fmt == WeightFormat::Int8 {
                let raw = read_i8_bytes(st, &format!("{stem}.weight"))?;
                if raw.len() != rows * cols {
                    return Err(format!("{what}: INT8 weight byte size mismatch"));
                }
                let w = ledger.upload_bytes(raw, &format!("{what} int8 weight"))?;
                let scales = read_scale_rows(st, &format!("{stem}.weight_scale"), rows)?;
                let scale = ledger
                    .upload_bytes(cast_slice(&scales), &format!("{what} int8 weight scale"))?;
                Ok(DitLinear::Int8 { w, scale, b })
            } else {
                if !on_the_fly {
                    return Err("internal: INT8 target from float checkpoint requires on-the-fly quantisation".into());
                }
                let scratch = load_scratch
                    .ok_or_else(|| "internal: missing on-the-fly weight scratch".to_string())?;
                let weight = read_bf16_u16(st, &format!("{stem}.weight"))?;
                if weight.len() != rows * cols {
                    return Err(format!("{what}: float weight size mismatch"));
                }
                if weight.len() * 2 > scratch.bytes {
                    return Err(format!("{what}: weight exceeds on-the-fly scratch"));
                }
                scratch
                    .write_at(0, cast_slice(&weight))
                    .map_err(|e| format!("{what}: upload float weight to scratch: {e}"))?;
                let w = ledger.alloc(rows * cols, &format!("{what} int8 weight"))?;
                let scale = ledger.alloc(rows * 4, &format!("{what} int8 weight scale"))?;
                chk(
                    unsafe {
                        relay_convrot_quant_bf16(
                            cptr(scratch),
                            rows as i32,
                            cols as i32,
                            0,
                            ptr(&w),
                            ptr(&scale),
                        )
                    },
                    "convrot_quant_weight",
                )?;
                // The scratch buffer is reused by the next linear weight.
                crate::try_device_wait()?;
                Ok(DitLinear::Int8 { w, scale, b })
            }
        }
    }
}

struct DitFixed {
    pos_cond: DeviceBuffer,
    lq_conv1_w: DeviceBuffer,
    lq_conv1_b: DeviceBuffer,
    lq_norm1: DeviceBuffer,
    lq_conv2_w: DeviceBuffer,
    lq_conv2_b: DeviceBuffer,
    lq_norm2: DeviceBuffer,
    lq_linear_w: DeviceBuffer,
    lq_linear_b: DeviceBuffer,
    patch_w: DeviceBuffer,
    patch_b: DeviceBuffer,
    text_emb0_w: DeviceBuffer,
    text_emb0_b: DeviceBuffer,
    text_emb2_w: DeviceBuffer,
    text_emb2_b: DeviceBuffer,
    time_emb0_w: DeviceBuffer,
    time_emb0_b: DeviceBuffer,
    time_emb2_w: DeviceBuffer,
    time_emb2_b: DeviceBuffer,
    time_proj_w: DeviceBuffer,
    time_proj_b: DeviceBuffer,
    head_mod: DeviceBuffer,
    head_w: DeviceBuffer,
    head_b: DeviceBuffer,
}

struct DitBlock {
    modulation: DeviceBuffer,
    sa_norm_q: DeviceBuffer,
    sa_norm_k: DeviceBuffer,
    ca_norm_q: DeviceBuffer,
    ca_norm_k: DeviceBuffer,
    norm3_w: DeviceBuffer,
    norm3_b: DeviceBuffer,
    sa_q: DitLinear,
    sa_k: DitLinear,
    sa_v: DitLinear,
    sa_o: DitLinear,
    ca_q: DitLinear,
    ca_k: DitLinear,
    ca_v: DitLinear,
    ca_o: DitLinear,
    ffn0: DitLinear,
    ffn2: DitLinear,
}

fn load_dit_fixed(
    st: &MappedSafeTensors,
    arch: &ArchConfig,
    ledger: &mut Ledger,
) -> Result<DitFixed, String> {
    let pfx = arch.prefix.as_str();
    let p = |n: &str| format!("{pfx}{n}");
    let d = arch.dim as usize;
    let lq1 = arch.lq_hidden1 as usize;
    let lq2 = arch.lq_hidden2 as usize;
    let c_in = arch.lq_conv1_in();
    let text_dim = arch.text_dim as usize;
    let freq = arch.freq_dim as usize;
    let out_ch = arch.out_channels as usize;

    let pos_cond = up_bf16(
        st,
        &p("positive_conditioning"),
        ledger,
        "positive_conditioning",
    )?;
    let lq_conv1_w = up_bf16(st, &p("lq_proj_in.conv1.weight"), ledger, "lq_conv1 weight")?;
    let lq_conv1_b = up_bf16(st, &p("lq_proj_in.conv1.bias"), ledger, "lq_conv1 bias")?;
    let lq_norm1 = up_bf16(st, &p("lq_proj_in.norm1.weight"), ledger, "lq_norm1")?;

    let conv2_src = read_bf16_u16(st, &p("lq_proj_in.conv2.weight"))?;
    if conv2_src.len() != lq2 * lq1 * 9 {
        return Err("lq_conv2 weight size mismatch".into());
    }
    let conv2_ohwi = transpose_conv2d_oihw_to_ohwi_u16(&conv2_src, lq2, lq1, 3, 3);
    let lq_conv2_w = ledger.upload_bytes(cast_slice(&conv2_ohwi), "lq_conv2 weight")?;
    let lq_conv2_b = up_f32(st, &p("lq_proj_in.conv2.bias"), ledger, "lq_conv2 bias")?;
    let lq_norm2 = up_bf16(st, &p("lq_proj_in.norm2.weight"), ledger, "lq_norm2")?;
    let lq_linear_w = up_bf16(
        st,
        &p("lq_proj_in.linear.weight"),
        ledger,
        "lq_linear weight",
    )?;
    let lq_linear_b = up_bf16(st, &p("lq_proj_in.linear.bias"), ledger, "lq_linear bias")?;

    let patch_w = up_f32(
        st,
        &p("patch_embedding.weight"),
        ledger,
        "patch_embedding weight",
    )?;
    let patch_b = up_f32(
        st,
        &p("patch_embedding.bias"),
        ledger,
        "patch_embedding bias",
    )?;
    if patch_w.bytes != d * 48 * 4 * 4 || patch_b.bytes != d * 4 {
        return Err("patch_embedding f32 byte size mismatch".into());
    }

    let text_emb0_w = up_bf16(
        st,
        &p("text_embedding.0.weight"),
        ledger,
        "text_embedding.0 weight",
    )?;
    let text_emb0_b = up_bf16(
        st,
        &p("text_embedding.0.bias"),
        ledger,
        "text_embedding.0 bias",
    )?;
    let text_emb2_w = up_bf16(
        st,
        &p("text_embedding.2.weight"),
        ledger,
        "text_embedding.2 weight",
    )?;
    let text_emb2_b = up_bf16(
        st,
        &p("text_embedding.2.bias"),
        ledger,
        "text_embedding.2 bias",
    )?;
    let time_emb0_w = up_bf16(
        st,
        &p("time_embedding.0.weight"),
        ledger,
        "time_embedding.0 weight",
    )?;
    let time_emb0_b = up_bf16(
        st,
        &p("time_embedding.0.bias"),
        ledger,
        "time_embedding.0 bias",
    )?;
    let time_emb2_w = up_bf16(
        st,
        &p("time_embedding.2.weight"),
        ledger,
        "time_embedding.2 weight",
    )?;
    let time_emb2_b = up_bf16(
        st,
        &p("time_embedding.2.bias"),
        ledger,
        "time_embedding.2 bias",
    )?;
    let time_proj_w = up_bf16(
        st,
        &p("time_projection.1.weight"),
        ledger,
        "time_projection.1 weight",
    )?;
    let time_proj_b = up_bf16(
        st,
        &p("time_projection.1.bias"),
        ledger,
        "time_projection.1 bias",
    )?;
    let head_mod = up_bf16(st, &p("head.modulation"), ledger, "head modulation")?;
    let head_w = up_bf16(st, &p("head.head.weight"), ledger, "head weight")?;
    let head_b = up_bf16(st, &p("head.head.bias"), ledger, "head bias")?;

    if pos_cond.bytes != arch.text_len as usize * text_dim * 2
        || lq_conv1_w.bytes != lq1 * c_in * 2
        || lq_conv1_b.bytes != lq1 * 2
        || lq_norm1.bytes != lq1 * 2
        || lq_conv2_w.bytes != lq2 * lq1 * 9 * 2
        || lq_conv2_b.bytes != lq2 * 4
        || lq_norm2.bytes != lq2 * 2
        || lq_linear_w.bytes != d * lq2 * 2
        || lq_linear_b.bytes != d * 2
        || text_emb0_w.bytes != d * text_dim * 2
        || text_emb0_b.bytes != d * 2
        || text_emb2_w.bytes != d * d * 2
        || text_emb2_b.bytes != d * 2
        || time_emb0_w.bytes != d * freq * 2
        || time_emb0_b.bytes != d * 2
        || time_emb2_w.bytes != d * d * 2
        || time_emb2_b.bytes != d * 2
        || time_proj_w.bytes != 6 * d * d * 2
        || time_proj_b.bytes != 6 * d * 2
        || head_mod.bytes != 2 * d * 2
        || head_w.bytes != 4 * out_ch * d * 2
        || head_b.bytes != 4 * out_ch * 2
    {
        return Err("RelayVSR DiT fixed weight byte size mismatch".into());
    }
    Ok(DitFixed {
        pos_cond,
        lq_conv1_w,
        lq_conv1_b,
        lq_norm1,
        lq_conv2_w,
        lq_conv2_b,
        lq_norm2,
        lq_linear_w,
        lq_linear_b,
        patch_w,
        patch_b,
        text_emb0_w,
        text_emb0_b,
        text_emb2_w,
        text_emb2_b,
        time_emb0_w,
        time_emb0_b,
        time_emb2_w,
        time_emb2_b,
        time_proj_w,
        time_proj_b,
        head_mod,
        head_w,
        head_b,
    })
}

fn load_dit_blocks(
    st: &MappedSafeTensors,
    arch: &ArchConfig,
    fmt: WeightFormat,
    on_the_fly: bool,
    ledger: &mut Ledger,
    load_scratch: Option<&DeviceBuffer>,
) -> Result<Vec<DitBlock>, String> {
    let pfx = arch.prefix.as_str();
    let d = arch.dim as usize;
    let ffn = arch.ffn_dim as usize;
    let mut blocks = Vec::with_capacity(arch.depth as usize);
    for i in 0..arch.depth as usize {
        let bp = format!("{pfx}blocks.{i}.");
        let p = |n: &str| format!("{bp}{n}");
        let modulation = up_bf16(st, &p("modulation"), ledger, "block modulation")?;
        let sa_norm_q = up_bf16(st, &p("self_attn.norm_q.weight"), ledger, "sa_norm_q")?;
        let sa_norm_k = up_bf16(st, &p("self_attn.norm_k.weight"), ledger, "sa_norm_k")?;
        let ca_norm_q = up_bf16(st, &p("cross_attn.norm_q.weight"), ledger, "ca_norm_q")?;
        let ca_norm_k = up_bf16(st, &p("cross_attn.norm_k.weight"), ledger, "ca_norm_k")?;
        let norm3_w = up_bf16(st, &p("norm3.weight"), ledger, "norm3 weight")?;
        let norm3_b = up_bf16(st, &p("norm3.bias"), ledger, "norm3 bias")?;
        if modulation.bytes != 6 * d * 2
            || sa_norm_q.bytes != d * 2
            || sa_norm_k.bytes != d * 2
            || ca_norm_q.bytes != d * 2
            || ca_norm_k.bytes != d * 2
            || norm3_w.bytes != d * 2
            || norm3_b.bytes != d * 2
        {
            return Err(format!("block {i}: norm/modulation byte size mismatch"));
        }
        let load = |stem: &str,
                    rows: usize,
                    cols: usize,
                    ledger: &mut Ledger|
         -> Result<DitLinear, String> {
            let stem_full = format!("{bp}{stem}");
            load_dit_linear(
                st,
                &stem_full,
                rows,
                cols,
                arch.weight_format,
                fmt,
                on_the_fly,
                ledger,
                load_scratch,
                &stem_full,
            )
        };
        let sa_q = load("self_attn.q", d, d, ledger)?;
        let sa_k = load("self_attn.k", d, d, ledger)?;
        let sa_v = load("self_attn.v", d, d, ledger)?;
        let sa_o = load("self_attn.o", d, d, ledger)?;
        let ca_q = load("cross_attn.q", d, d, ledger)?;
        let ca_k = load("cross_attn.k", d, d, ledger)?;
        let ca_v = load("cross_attn.v", d, d, ledger)?;
        let ca_o = load("cross_attn.o", d, d, ledger)?;
        let ffn0 = load("ffn.0", ffn, d, ledger)?;
        let ffn2 = load("ffn.2", d, ffn, ledger)?;
        blocks.push(DitBlock {
            modulation,
            sa_norm_q,
            sa_norm_k,
            ca_norm_q,
            ca_norm_k,
            norm3_w,
            norm3_b,
            sa_q,
            sa_k,
            sa_v,
            sa_o,
            ca_q,
            ca_k,
            ca_v,
            ca_o,
            ffn0,
            ffn2,
        });
    }
    Ok(blocks)
}

struct DitWorkspace {
    hidden: DeviceBuffer,
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    sa_out: DeviceBuffer,
    k_c: DeviceBuffer,
    v_c: DeviceBuffer,
    head_out: DeviceBuffer,
    coded: Option<DeviceBuffer>,
    coded_sx: Option<DeviceBuffer>,
    coded2: Option<DeviceBuffer>,
    coded2_sx: Option<DeviceBuffer>,
    load_scratch: Option<DeviceBuffer>,
    fc1: DeviceBuffer,
    lq_unshuf: DeviceBuffer,
    lq_c1: DeviceBuffer,
    lq_c2: DeviceBuffer,
    patch_in: DeviceBuffer,
    im2col: DeviceBuffer,
    k_past: Option<DeviceBuffer>,
    v_past: Option<DeviceBuffer>,
}

struct DitKvState {
    buf: DeviceBuffer,
    code_bytes: usize,
    scale_bytes: usize,
}

impl DitKvState {
    fn frame_code_bytes(hw: usize, heads: usize) -> usize {
        // 128 values per (position, head) row.
        hw * heads * 128
    }
    fn frame_scale_bytes(hw: usize, heads: usize) -> usize {
        hw * heads * 2
    }
}

fn alloc_dit_workspace(
    arch: &ArchConfig,
    fmt: WeightFormat,
    on_the_fly: bool,
    plan: &MemoryPlan,
    ledger: &mut Ledger,
    state_ledger: &mut Ledger,
) -> Result<(DitWorkspace, Vec<DitKvState>), String> {
    let d = arch.dim as usize;
    let ffn = arch.ffn_dim as usize;
    let lq1 = arch.lq_hidden1 as usize;
    let lq2 = arch.lq_hidden2 as usize;
    let lq_c_in = arch.lq_conv1_in();
    let text_len = arch.text_len as usize;
    let out_ch = arch.out_channels as usize;
    let rows_max = plan.rows_max;
    let lq_rows = plan.chunk_frames * plan.h_lat * plan.w_lat;
    let fc_chunk = plan.mlp_chunk.min(rows_max.max(1));
    let coded_rows = rows_max.max(text_len);

    let hidden = ledger.alloc(rows_max * d * 2, "hidden")?;
    let q = ledger.alloc(rows_max * d * 2, "q")?;
    let k = ledger.alloc(rows_max * d * 2, "k")?;
    let v = ledger.alloc(rows_max * d * 2, "v")?;
    let sa_out = ledger.alloc(rows_max * d * 2, "sa_out")?;
    let k_c = ledger.alloc(text_len * d * 2, "k_c")?;
    let v_c = ledger.alloc(text_len * d * 2, "v_c")?;
    let head_out = ledger.alloc(rows_max * 4 * out_ch * 2, "head_out")?;

    let (coded, coded_sx, coded2, coded2_sx, load_scratch) = if fmt == WeightFormat::Int8 {
        let coded = Some(ledger.alloc(coded_rows * d, "coded activation")?);
        let coded_sx = Some(ledger.alloc(coded_rows * 4, "coded activation scale")?);
        let width = ffn.max(d);
        let coded2 = Some(ledger.alloc(fc_chunk * width, "ffn coded activation")?);
        let coded2_sx = Some(ledger.alloc(fc_chunk * 4, "ffn coded activation scale")?);
        let load_scratch = if on_the_fly {
            Some(ledger.alloc((d * d).max(ffn * d) * 2, "on-the-fly weight scratch")?)
        } else {
            None
        };
        (coded, coded_sx, coded2, coded2_sx, load_scratch)
    } else {
        (None, None, None, None, None)
    };

    let fc1 = ledger.alloc(fc_chunk * ffn * 2, "fc1 output")?;
    let lq_unshuf = ledger.alloc(lq_rows * lq_c_in * 2, "lq unshuffle")?;
    let lq_c1 = ledger.alloc(lq_rows * lq1 * 2, "lq conv1")?;
    let lq_c2 = ledger.alloc(rows_max * lq2 * 2, "lq conv2")?;
    let patch_in = ledger.alloc(rows_max * 4 * out_ch * 4, "patch input")?;
    let im2col = ledger.alloc(plan.dit_im2col_rows * 9 * lq1 * 2, "dit im2col")?;
    let (k_past, v_past) = if plan.multi_chunk {
        let past_rows = (WAN_CONTEXT_FRAMES as usize - 1) * plan.hp * plan.wp;
        (
            Some(ledger.alloc(past_rows * d * 2, "k past")?),
            Some(ledger.alloc(past_rows * d * 2, "v past")?),
        )
    } else {
        (None, None)
    };

    let mut states = Vec::new();
    if plan.multi_chunk {
        let hw = plan.hp * plan.wp;
        let code_frame = hw * d;
        let scale_frame = hw * arch.heads as usize * 2;
        let code_bytes = 3 * code_frame;
        let scale_bytes = 3 * scale_frame;
        let block_bytes = 2 * code_bytes + 2 * scale_bytes;
        for _ in 0..arch.depth as usize {
            let buf = state_ledger.alloc(block_bytes, "DiT KV cache")?;
            states.push(DitKvState {
                buf,
                code_bytes,
                scale_bytes,
            });
        }
    }

    Ok((
        DitWorkspace {
            hidden,
            q,
            k,
            v,
            sa_out,
            k_c,
            v_c,
            head_out,
            coded,
            coded_sx,
            coded2,
            coded2_sx,
            load_scratch,
            fc1,
            lq_unshuf,
            lq_c1,
            lq_c2,
            patch_in,
            im2col,
            k_past,
            v_past,
        },
        states,
    ))
}

#[allow(clippy::too_many_arguments)]
fn dit_block_forward(
    arch: &ArchConfig,
    fmt: WeightFormat,
    blk: &DitBlock,
    ws: &DitWorkspace,
    state: Option<&DitKvState>,
    context_ptr: *const c_void,
    chunk_rope: *const c_void,
    mods_ptr: *mut c_void,
    hidden_ptr: *mut c_void,
    rows: usize,
    fc: usize,
    hp: usize,
    wp: usize,
    past: usize,
    store_kv: bool,
    kv_up: KvCacheUpdate,
    mlp_chunk: usize,
) -> Result<(), String> {
    let d = arch.dim as usize;
    let ffn = arch.ffn_dim as usize;
    let heads = arch.heads as usize;
    let text_len = arch.text_len as usize;
    let eps = DIT_NORM_EPS;
    let q_ptr = ptr(&ws.q);
    let k_ptr = ptr(&ws.k);
    let v_ptr = ptr(&ws.v);
    let sa_ptr = ptr(&ws.sa_out);
    let kc_ptr = ptr(&ws.k_c);
    let vc_ptr = ptr(&ws.v_c);

    let shift0 = mods_ptr;
    let scale0 = p_add(mods_ptr, d * 4);
    let gate_o = p_add(mods_ptr, 2 * d * 4);
    let ffn_shift = p_add(mods_ptr, 3 * d * 4);
    let ffn_scale = p_add(mods_ptr, 4 * d * 4);
    let ffn_gate = p_add(mods_ptr, 5 * d * 4);

    let is_int8 = matches!(fmt, WeightFormat::Int8);
    let coded_ptr = if is_int8 {
        ptr(ws.coded.as_ref().ok_or("internal: missing coded buffer")?)
    } else {
        null_mut()
    };
    let coded_sx_ptr = if is_int8 {
        ptr(ws
            .coded_sx
            .as_ref()
            .ok_or("internal: missing coded scale buffer")?)
    } else {
        null_mut()
    };
    let x_sa: *const c_void = if is_int8 { coded_ptr } else { sa_ptr };
    let sx_sa: *const c_void = if is_int8 { coded_sx_ptr } else { null_c() };

    // ---- self attention ----
    chk(
        unsafe {
            relay_ada_norm_center(
                hidden_ptr,
                shift0,
                scale0,
                sa_ptr,
                rows as i32,
                d as i32,
                eps,
            )
        },
        "dit self-attn ada_norm",
    )?;
    if is_int8 {
        chk(
            unsafe {
                relay_convrot_quant_bf16(sa_ptr, rows as i32, d as i32, 0, coded_ptr, coded_sx_ptr)
            },
            "dit self-attn quantize",
        )?;
    }
    blk.sa_q
        .run(x_sa, sx_sa, q_ptr, rows, d, d, 0, null_c(), null_c())?;
    blk.sa_k
        .run(x_sa, sx_sa, k_ptr, rows, d, d, 0, null_c(), null_c())?;
    blk.sa_v
        .run(x_sa, sx_sa, v_ptr, rows, d, d, 0, null_c(), null_c())?;
    chk(
        unsafe {
            relay_full_rmsnorm_rope_hd128(
                q_ptr,
                cptr(&blk.sa_norm_q),
                chunk_rope,
                rows as i32,
                d as i32,
                eps,
            )
        },
        "dit self-attn q norm rope",
    )?;
    chk(
        unsafe {
            relay_full_rmsnorm_rope_hd128(
                k_ptr,
                cptr(&blk.sa_norm_k),
                chunk_rope,
                rows as i32,
                d as i32,
                eps,
            )
        },
        "dit self-attn k norm rope",
    )?;
    let (kp_ptr, vp_ptr) = if past > 0 {
        let st = state.ok_or("internal: missing KV cache state")?;
        let hw = hp * wp;
        let k_past = ws
            .k_past
            .as_ref()
            .ok_or("internal: missing k_past buffer")?;
        let v_past = ws
            .v_past
            .as_ref()
            .ok_or("internal: missing v_past buffer")?;
        chk(
            unsafe {
                relay_kv_cache_dequantize(
                    c_at(&st.buf, 0),
                    c_at(&st.buf, 2 * st.code_bytes),
                    c_at(&st.buf, st.code_bytes),
                    c_at(&st.buf, 2 * st.code_bytes + st.scale_bytes),
                    ptr(k_past),
                    ptr(v_past),
                    past as i32,
                    hw as i32,
                    heads as i32,
                )
            },
            "dit kv dequantize",
        )?;
        (cptr(k_past), cptr(v_past))
    } else {
        (null_c(), null_c())
    };
    chk(
        unsafe {
            relay_attn_window_hd128_dit(
                cptr(&ws.q),
                cptr(&ws.k),
                cptr(&ws.v),
                kp_ptr,
                vp_ptr,
                sa_ptr,
                fc as i32,
                past as i32,
                hp as i32,
                wp as i32,
                heads as i32,
                WAN_WIN_H,
                WAN_WIN_W,
                WAN_CONTEXT_FRAMES,
            )
        },
        "dit self-attn window",
    )?;
    if store_kv {
        let st = state.ok_or("internal: missing KV cache state")?;
        let hw = hp * wp;
        let frame_code = DitKvState::frame_code_bytes(hw, heads);
        let frame_scale = DitKvState::frame_scale_bytes(hw, heads);
        for f in 0..kv_up.keep_old {
            let src_f = kv_up.src0 + f;
            for (base, is_scale, frame_bytes) in [
                (0usize, false, frame_code),
                (st.code_bytes, false, frame_code),
                (2 * st.code_bytes, true, frame_scale),
                (2 * st.code_bytes + st.scale_bytes, true, frame_scale),
            ] {
                let _ = is_scale;
                let dst_off = base + f * frame_bytes;
                let src_off = base + src_f * frame_bytes;
                chk(
                    unsafe {
                        relay_copy_bytes(
                            at(&st.buf, dst_off),
                            c_at(&st.buf, src_off),
                            frame_bytes as i64,
                        )
                    },
                    "dit kv shift copy",
                )?;
            }
        }
        chk(
            unsafe {
                relay_kv_cache_quantize(
                    cptr(&ws.k),
                    cptr(&ws.v),
                    at(&st.buf, 0),
                    at(&st.buf, 2 * st.code_bytes),
                    at(&st.buf, st.code_bytes),
                    at(&st.buf, 2 * st.code_bytes + st.scale_bytes),
                    fc as i32,
                    kv_up.store_new as i32,
                    kv_up.dst_offset as i32,
                    hw as i32,
                    heads as i32,
                )
            },
            "dit kv quantize",
        )?;
    }
    if is_int8 {
        chk(
            unsafe {
                relay_convrot_quant_bf16(sa_ptr, rows as i32, d as i32, 0, coded_ptr, coded_sx_ptr)
            },
            "dit self-attn out quantize",
        )?;
    }
    blk.sa_o
        .run(x_sa, sx_sa, hidden_ptr, rows, d, d, 2, gate_o, hidden_ptr)?;

    // ---- cross attention ----
    chk(
        unsafe {
            relay_layer_norm(
                hidden_ptr,
                cptr(&blk.norm3_w),
                cptr(&blk.norm3_b),
                sa_ptr,
                rows as i32,
                d as i32,
                eps,
            )
        },
        "dit cross-attn layer_norm",
    )?;
    if is_int8 {
        chk(
            unsafe {
                relay_convrot_quant_bf16(sa_ptr, rows as i32, d as i32, 0, coded_ptr, coded_sx_ptr)
            },
            "dit cross-attn q quantize",
        )?;
    }
    blk.ca_q
        .run(x_sa, sx_sa, q_ptr, rows, d, d, 0, null_c(), null_c())?;
    if is_int8 {
        chk(
            unsafe {
                relay_convrot_quant_bf16(
                    context_ptr,
                    text_len as i32,
                    d as i32,
                    0,
                    coded_ptr,
                    coded_sx_ptr,
                )
            },
            "dit cross-attn context quantize",
        )?;
    }
    let ctx_x: *const c_void = if is_int8 { coded_ptr } else { context_ptr };
    let ctx_sx: *const c_void = if is_int8 { coded_sx_ptr } else { null_c() };
    blk.ca_k
        .run(ctx_x, ctx_sx, kc_ptr, text_len, d, d, 0, null_c(), null_c())?;
    blk.ca_v
        .run(ctx_x, ctx_sx, vc_ptr, text_len, d, d, 0, null_c(), null_c())?;
    chk(
        unsafe {
            relay_full_rmsnorm_rope_hd128(
                q_ptr,
                cptr(&blk.ca_norm_q),
                null_c(),
                rows as i32,
                d as i32,
                eps,
            )
        },
        "dit cross-attn q norm",
    )?;
    chk(
        unsafe {
            relay_full_rmsnorm_rope_hd128(
                kc_ptr,
                cptr(&blk.ca_norm_k),
                null_c(),
                text_len as i32,
                d as i32,
                eps,
            )
        },
        "dit cross-attn k norm",
    )?;
    chk(
        unsafe {
            relay_attn_dense_hd128(
                cptr(&ws.q),
                cptr(&ws.k_c),
                cptr(&ws.v_c),
                sa_ptr,
                rows as i32,
                text_len as i32,
                heads as i32,
            )
        },
        "dit cross-attn dense",
    )?;
    if is_int8 {
        chk(
            unsafe {
                relay_convrot_quant_bf16(sa_ptr, rows as i32, d as i32, 0, coded_ptr, coded_sx_ptr)
            },
            "dit cross-attn out quantize",
        )?;
    }
    blk.ca_o
        .run(x_sa, sx_sa, hidden_ptr, rows, d, d, 2, null_c(), hidden_ptr)?;

    // ---- FFN (chunked, GELU-tanh) ----
    let fc1_ptr = ptr(&ws.fc1);
    let coded2_ptr = if is_int8 {
        ptr(ws
            .coded2
            .as_ref()
            .ok_or("internal: missing coded2 buffer")?)
    } else {
        null_mut()
    };
    let coded2_sx_ptr = if is_int8 {
        ptr(ws
            .coded2_sx
            .as_ref()
            .ok_or("internal: missing coded2 scale buffer")?)
    } else {
        null_mut()
    };
    let step = mlp_chunk.max(1);
    let mut r0 = 0usize;
    while r0 < rows {
        let n = step.min(rows - r0);
        let hidden_slice = p_add(hidden_ptr, r0 * d * 2);
        chk(
            unsafe {
                relay_ada_norm_center(
                    hidden_slice,
                    ffn_shift,
                    ffn_scale,
                    sa_ptr,
                    n as i32,
                    d as i32,
                    eps,
                )
            },
            "dit ffn ada_norm",
        )?;
        if is_int8 {
            chk(
                unsafe {
                    relay_convrot_quant_bf16(
                        sa_ptr,
                        n as i32,
                        d as i32,
                        0,
                        coded2_ptr,
                        coded2_sx_ptr,
                    )
                },
                "dit ffn input quantize",
            )?;
            blk.ffn0.run(
                coded2_ptr,
                coded2_sx_ptr as *const c_void,
                fc1_ptr,
                n,
                ffn,
                d,
                0,
                null_c(),
                null_c(),
            )?;
            chk(
                unsafe {
                    relay_convrot_quant_bf16(
                        fc1_ptr,
                        n as i32,
                        ffn as i32,
                        1,
                        coded2_ptr,
                        coded2_sx_ptr,
                    )
                },
                "dit ffn gelu quantize",
            )?;
            blk.ffn2.run(
                coded2_ptr,
                coded2_sx_ptr as *const c_void,
                hidden_slice,
                n,
                d,
                ffn,
                2,
                ffn_gate,
                hidden_slice,
            )?;
        } else {
            blk.ffn0
                .run(sa_ptr, null_c(), fc1_ptr, n, ffn, d, 0, null_c(), null_c())?;
            chk(
                unsafe { relay_gelu_inplace(fc1_ptr, (n * ffn) as i64) },
                "dit ffn gelu",
            )?;
            blk.ffn2.run(
                fc1_ptr,
                null_c(),
                hidden_slice,
                n,
                d,
                ffn,
                2,
                ffn_gate,
                hidden_slice,
            )?;
        }
        r0 += n;
    }
    Ok(())
}

fn run_dit_phase(p: &Prepared, io: &mut dyn VideoIo) -> Result<Vec<u16>, String> {
    let host = run_dit_allocations(p, io)?;
    // All DiT buffers have been dropped by now; make sure the device is idle
    // before the Flash VAE phase allocates its weights.
    crate::try_device_wait()?;
    Ok(host)
}

fn run_dit_allocations(p: &Prepared, io_in: &mut dyn VideoIo) -> Result<Vec<u16>, String> {
    let arch = &p.arch;
    let d = arch.dim as usize;
    let lq1 = arch.lq_hidden1 as usize;
    let lq2 = arch.lq_hidden2 as usize;
    let lq_c_in = arch.lq_conv1_in();
    let text_len = arch.text_len as usize;
    let text_dim = arch.text_dim as usize;
    let freq = arch.freq_dim as usize;
    let out_ch = arch.out_channels as usize;
    let plan = &p.plan;
    let h_lat = plan.h_lat;
    let w_lat = plan.w_lat;
    let hp = plan.hp;
    let wp = plan.wp;
    let scale = arch.upscale_factor as usize;

    let mut w_ledger = Ledger::new(plan.dit_weights_bytes, "DiT weights");
    let mut ws_ledger = Ledger::new(plan.dit_workspace_bytes, "DiT workspace");
    let mut io_ledger = Ledger::new(plan.dit_io_bytes, "DiT I/O");
    let mut state_ledger = Ledger::new(plan.dit_state_bytes, "DiT KV state");

    let (workspace, states) = alloc_dit_workspace(
        arch,
        p.fmt,
        p.on_the_fly,
        plan,
        &mut ws_ledger,
        &mut state_ledger,
    )?;
    let dit_st = MappedSafeTensors::open(&p.checkpoint).map_err(|e| {
        format!(
            "relayvsr: reopen checkpoint {}: {e}",
            p.checkpoint.display()
        )
    })?;
    let fixed = load_dit_fixed(&dit_st, arch, &mut w_ledger)?;
    let blocks = load_dit_blocks(
        &dit_st,
        arch,
        p.fmt,
        p.on_the_fly,
        &mut w_ledger,
        workspace.load_scratch.as_ref(),
    )?;
    w_ledger.check("DiT weights")?;
    ws_ledger.check("DiT workspace")?;
    state_ledger.check("DiT KV state")?;

    let keyframes = relay_keyframes(p.frames, p.interval)?;
    if keyframes.len() != plan.keyframes {
        return Err("relayvsr: internal keyframe count mismatch".into());
    }
    let num_kf = keyframes.len();
    let z_elems = num_kf * h_lat * w_lat * out_ch;
    let rope_rows = num_kf * hp * wp;
    let frame_bytes = p.h_in * p.w_in * 3;

    struct DitIo {
        kf_rgb: DeviceBuffer,
        x1: DeviceBuffer,
        z0: DeviceBuffer,
        rope: DeviceBuffer,
        t_sin: DeviceBuffer,
        e_dev: DeviceBuffer,
        e0_dev: DeviceBuffer,
        context: DeviceBuffer,
        mods: DeviceBuffer,
        head_shift: DeviceBuffer,
        head_scale: DeviceBuffer,
    }
    let kf_rgb = io_ledger.alloc(num_kf * frame_bytes, "keyframe RGB")?;
    let x1 = io_ledger.alloc(z_elems * 4, "x1 noise")?;
    let z0 = io_ledger.alloc(z_elems * 2, "z0 output")?;
    let rope_host = build_dit_rope_3d(num_kf, hp, wp)?;
    if rope_host.len() != rope_rows * arch.rope_pairs() {
        return Err("relayvsr: internal DiT RoPE table size mismatch".into());
    }
    let rope = io_ledger.upload_bytes(cast_slice(&rope_host), "DiT RoPE table")?;
    let t_sin_host = sinusoidal_embedding_1d_bf16(freq, FLOW_TIMESTEP)?;
    let t_sin = io_ledger.upload_bytes(cast_slice(&t_sin_host), "t_sin")?;
    let e_dev = io_ledger.alloc(d * 2, "e_dev")?;
    let e0_dev = io_ledger.alloc(6 * d * 2, "e0_dev")?;
    let context = io_ledger.alloc(text_len * d * 2, "context")?;
    let mods = io_ledger.alloc(arch.depth as usize * 6 * d * 4, "staged modulations")?;
    let head_shift = io_ledger.alloc(d * 4, "head shift")?;
    let head_scale = io_ledger.alloc(d * 4, "head scale")?;
    let io_bufs = DitIo {
        kf_rgb,
        x1,
        z0,
        rope,
        t_sin,
        e_dev,
        e0_dev,
        context,
        mods,
        head_shift,
        head_scale,
    };
    io_ledger.check("DiT I/O")?;

    // Upload keyframe pixels before the first chunk.
    let mut frame_buf = vec![0u8; frame_bytes];
    for (i, &frame) in keyframes.iter().enumerate() {
        io_in.fetch_frame(frame, &mut frame_buf)?;
        io_bufs
            .kf_rgb
            .write_at(i * frame_bytes, &frame_buf)
            .map_err(|e| format!("relayvsr: upload keyframe {frame}: {e}"))?;
    }

    let hidden_ptr = ptr(&workspace.hidden);
    let sa_ptr = ptr(&workspace.sa_out);
    let kc_ptr = ptr(&workspace.k_c);
    let head_out_ptr = ptr(&workspace.head_out);

    // x1 ~ N(0, 1) with Philox (seed mapping documented in the module notes).
    chk(
        unsafe { relay_fill_normal_f32(ptr(&io_bufs.x1), z_elems as i64, p.seed) },
        "fill_normal",
    )?;

    // Time-conditioning embeddings.
    chk(
        unsafe {
            relay_gemm_bf16(
                cptr(&io_bufs.t_sin),
                cptr(&fixed.time_emb0_w),
                cptr(&fixed.time_emb0_b),
                null_c(),
                hidden_ptr,
                1,
                d as i32,
                freq as i32,
                0,
                null_c(),
                null_c(),
            )
        },
        "time_emb0",
    )?;
    chk(
        unsafe { relay_silu_inplace(hidden_ptr, d as i64) },
        "time_emb0 silu",
    )?;
    chk(
        unsafe {
            relay_gemm_bf16(
                hidden_ptr,
                cptr(&fixed.time_emb2_w),
                cptr(&fixed.time_emb2_b),
                null_c(),
                ptr(&io_bufs.e_dev),
                1,
                d as i32,
                d as i32,
                0,
                null_c(),
                null_c(),
            )
        },
        "time_emb2",
    )?;
    chk(
        unsafe { relay_copy_bytes(hidden_ptr, cptr(&io_bufs.e_dev), (d * 2) as i64) },
        "e_dev copy",
    )?;
    chk(
        unsafe { relay_silu_inplace(hidden_ptr, d as i64) },
        "time silu",
    )?;
    chk(
        unsafe {
            relay_gemm_bf16(
                hidden_ptr,
                cptr(&fixed.time_proj_w),
                cptr(&fixed.time_proj_b),
                null_c(),
                ptr(&io_bufs.e0_dev),
                1,
                6 * d as i32,
                d as i32,
                0,
                null_c(),
                null_c(),
            )
        },
        "time_projection",
    )?;

    // Text conditioning context.
    chk(
        unsafe {
            relay_gemm_bf16(
                cptr(&fixed.pos_cond),
                cptr(&fixed.text_emb0_w),
                cptr(&fixed.text_emb0_b),
                null_c(),
                kc_ptr,
                text_len as i32,
                d as i32,
                text_dim as i32,
                0,
                null_c(),
                null_c(),
            )
        },
        "text_emb0",
    )?;
    chk(
        unsafe { relay_gelu_inplace(kc_ptr, (text_len * d) as i64) },
        "text gelu",
    )?;
    chk(
        unsafe {
            relay_gemm_bf16(
                kc_ptr,
                cptr(&fixed.text_emb2_w),
                cptr(&fixed.text_emb2_b),
                null_c(),
                ptr(&io_bufs.context),
                text_len as i32,
                d as i32,
                d as i32,
                0,
                null_c(),
                null_c(),
            )
        },
        "text_emb2",
    )?;

    // Stage all per-block AdaNorm modulations once per forward.
    for (i, blk) in blocks.iter().enumerate() {
        chk(
            unsafe {
                relay_stage_block_mod(
                    cptr(&io_bufs.e0_dev),
                    cptr(&blk.modulation),
                    at(&io_bufs.mods, i * 6 * d * 4),
                    (6 * d) as i32,
                )
            },
            "stage block modulation",
        )?;
    }
    chk(
        unsafe {
            relay_stage_head_mod(
                cptr(&io_bufs.e_dev),
                cptr(&fixed.head_mod),
                ptr(&io_bufs.head_shift),
                ptr(&io_bufs.head_scale),
                d as i32,
            )
        },
        "stage head modulation",
    )?;

    let chunk = plan.chunk_frames.max(1);
    let mut start = 0usize;
    while start < num_kf {
        let fc = chunk.min(num_kf - start);
        let end = start + fc;
        let rows = fc * hp * wp;
        let lq_rows = fc * h_lat * w_lat;
        let past = start.min(WAN_CONTEXT_FRAMES as usize - 1);
        let store_kv = end < num_kf;
        let kv_up = kv_cache_update(start, fc, plan.multi_chunk);
        if store_kv && !plan.multi_chunk {
            return Err("relayvsr: internal KV store without multi-chunk plan".into());
        }

        // Pixel unshuffle / bilinear embed into the DiT input width.
        chk(
            unsafe {
                relay_u8_to_lq(
                    c_at(&io_bufs.kf_rgb, start * frame_bytes),
                    ptr(&workspace.lq_unshuf),
                    fc as i32,
                    p.h_in as i32,
                    p.w_in as i32,
                    h_lat as i32,
                    w_lat as i32,
                    scale as i32,
                )
            },
            "u8_to_lq",
        )?;
        chk(
            unsafe {
                relay_gemm_bf16(
                    cptr(&workspace.lq_unshuf),
                    cptr(&fixed.lq_conv1_w),
                    cptr(&fixed.lq_conv1_b),
                    null_c(),
                    ptr(&workspace.lq_c1),
                    lq_rows as i32,
                    lq1 as i32,
                    lq_c_in as i32,
                    0,
                    null_c(),
                    null_c(),
                )
            },
            "lq_conv1",
        )?;
        chk(
            unsafe {
                relay_rms_norm_silu(
                    cptr(&workspace.lq_c1),
                    cptr(&fixed.lq_norm1),
                    ptr(&workspace.lq_c1),
                    lq_rows as i32,
                    lq1 as i32,
                    DIT_NORM_EPS,
                )
            },
            "lq_norm1",
        )?;

        // lq_proj_in.conv2 (3x3, stride 2, pad 1), chunked over token rows.
        let conv_step = plan.conv_chunk.max(1);
        let mut r0 = 0usize;
        while r0 < rows {
            let rc = conv_step.min(rows - r0);
            chk(
                unsafe {
                    relay_im2col_2d_bf16(
                        cptr(&workspace.lq_c1),
                        ptr(&workspace.im2col),
                        fc as i32,
                        h_lat as i32,
                        w_lat as i32,
                        lq1 as i32,
                        2,
                        1,
                        hp as i32,
                        wp as i32,
                        r0 as i32,
                        rc as i32,
                    )
                },
                "dit conv2 im2col",
            )?;
            chk(
                unsafe {
                    relay_gemm_bf16(
                        cptr(&workspace.im2col),
                        cptr(&fixed.lq_conv2_w),
                        null_c(),
                        cptr(&fixed.lq_conv2_b),
                        at(&workspace.lq_c2, r0 * lq2 * 2),
                        rc as i32,
                        lq2 as i32,
                        (9 * lq1) as i32,
                        0,
                        null_c(),
                        null_c(),
                    )
                },
                "dit conv2 gemm",
            )?;
            r0 += rc;
        }
        chk(
            unsafe {
                relay_rms_norm_silu(
                    cptr(&workspace.lq_c2),
                    cptr(&fixed.lq_norm2),
                    ptr(&workspace.lq_c2),
                    rows as i32,
                    lq2 as i32,
                    DIT_NORM_EPS,
                )
            },
            "lq_norm2",
        )?;
        chk(
            unsafe {
                relay_gemm_bf16(
                    cptr(&workspace.lq_c2),
                    cptr(&fixed.lq_linear_w),
                    cptr(&fixed.lq_linear_b),
                    null_c(),
                    hidden_ptr,
                    rows as i32,
                    d as i32,
                    lq2 as i32,
                    0,
                    null_c(),
                    null_c(),
                )
            },
            "lq_linear",
        )?;

        chk(
            unsafe {
                relay_patch_gather_2x2_f32(
                    cptr(&io_bufs.x1),
                    ptr(&workspace.patch_in),
                    num_kf as i32,
                    start as i32,
                    fc as i32,
                    h_lat as i32,
                    w_lat as i32,
                    out_ch as i32,
                )
            },
            "patch_gather",
        )?;
        chk(
            unsafe {
                relay_patch_embed_add(
                    cptr(&workspace.patch_in),
                    cptr(&fixed.patch_w),
                    cptr(&fixed.patch_b),
                    hidden_ptr,
                    rows as i32,
                    d as i32,
                )
            },
            "patch_embedding",
        )?;

        let chunk_rope = c_at(&io_bufs.rope, start * hp * wp * arch.rope_pairs() * 8);
        for (i, blk) in blocks.iter().enumerate() {
            let state = if plan.multi_chunk {
                Some(&states[i])
            } else {
                None
            };
            dit_block_forward(
                arch,
                p.fmt,
                blk,
                &workspace,
                state,
                cptr(&io_bufs.context),
                chunk_rope,
                at(&io_bufs.mods, i * 6 * d * 4),
                hidden_ptr,
                rows,
                fc,
                hp,
                wp,
                past,
                store_kv,
                kv_up,
                plan.mlp_chunk,
            )?;
            io_in.progress("dit", start + i + 1, num_kf + arch.depth as usize);
            let _ = i;
        }

        chk(
            unsafe {
                relay_ada_norm_center(
                    hidden_ptr,
                    cptr(&io_bufs.head_shift),
                    cptr(&io_bufs.head_scale),
                    sa_ptr,
                    rows as i32,
                    d as i32,
                    DIT_NORM_EPS,
                )
            },
            "head ada_norm",
        )?;
        chk(
            unsafe {
                relay_gemm_bf16(
                    sa_ptr,
                    cptr(&fixed.head_w),
                    cptr(&fixed.head_b),
                    null_c(),
                    head_out_ptr,
                    rows as i32,
                    (4 * out_ch) as i32,
                    d as i32,
                    0,
                    null_c(),
                    null_c(),
                )
            },
            "head projection",
        )?;
        chk(
            unsafe {
                relay_unpatchify_flow(
                    head_out_ptr,
                    cptr(&io_bufs.x1),
                    ptr(&io_bufs.z0),
                    num_kf as i32,
                    start as i32,
                    fc as i32,
                    h_lat as i32,
                    w_lat as i32,
                    out_ch as i32,
                )
            },
            "unpatchify_flow",
        )?;
        start = end;
    }

    crate::try_device_wait()?;
    let mut z0_host = vec![0u16; z_elems];
    io_bufs
        .z0
        .download(&mut z0_host)
        .map_err(|e| format!("relayvsr: download z0: {e}"))?;
    Ok(z0_host)
}

struct FlashBlock {
    attn_norm: DeviceBuffer,
    ffn_norm: DeviceBuffer,
    qkv: Bf16Linear,
    cond_qkv: Bf16Linear,
    key_norm: DeviceBuffer,
    value_norm: DeviceBuffer,
    output: Bf16Linear,
    gate_up: Bf16Linear,
    down: Bf16Linear,
}

struct FlashWeights {
    conv0_w: DeviceBuffer,
    conv0_b: DeviceBuffer,
    conv2_w: DeviceBuffer,
    conv2_b: DeviceBuffer,
    conv4_w: DeviceBuffer,
    conv4_b: DeviceBuffer,
    lr_conv6: Bf16Linear,
    lr_norm: DeviceBuffer,
    cond_proj: Bf16Linear,
    cond_norm: DeviceBuffer,
    video_embed: DeviceBuffer,
    cond_embed: DeviceBuffer,
    spatial_head: Bf16Linear,
    residual_proj: Bf16Linear,
    blocks: Vec<FlashBlock>,
}

fn load_conv_ohwi(
    st: &MappedSafeTensors,
    name: &str,
    c_out: usize,
    c_in: usize,
    ledger: &mut Ledger,
    what: &str,
) -> Result<DeviceBuffer, String> {
    let src = read_bf16_u16(st, name)?;
    if src.len() != c_out * c_in * 9 {
        return Err(format!("{what}: conv weight size mismatch"));
    }
    let dst = transpose_conv2d_oihw_to_ohwi_u16(&src, c_out, c_in, 3, 3);
    ledger.upload_bytes(cast_slice(&dst), what)
}

fn load_flash_weights(
    st: &MappedSafeTensors,
    cfg: &FlashConfig,
    ledger: &mut Ledger,
) -> Result<FlashWeights, String> {
    let d = cfg.dim as usize;
    let kv = cfg.kv_dim();
    let hd = cfg.hidden_dim as usize;
    let sh = cfg.spatial_head_dim as usize;
    let conv0_w = load_conv_ohwi(
        st,
        "lr_encoder.layers.0.weight",
        64,
        3,
        ledger,
        "flash conv0 w",
    )?;
    let conv0_b = up_f32(st, "lr_encoder.layers.0.bias", ledger, "flash conv0 bias")?;
    let conv2_w = load_conv_ohwi(
        st,
        "lr_encoder.layers.2.weight",
        128,
        64,
        ledger,
        "flash conv2 w",
    )?;
    let conv2_b = up_f32(st, "lr_encoder.layers.2.bias", ledger, "flash conv2 bias")?;
    let conv4_w = load_conv_ohwi(
        st,
        "lr_encoder.layers.4.weight",
        128,
        128,
        ledger,
        "flash conv4 w",
    )?;
    let conv4_b = up_f32(st, "lr_encoder.layers.4.bias", ledger, "flash conv4 bias")?;
    if conv0_b.bytes != 64 * 4 || conv2_b.bytes != 128 * 4 || conv4_b.bytes != 128 * 4 {
        return Err("flash conv bias byte size mismatch".into());
    }
    let lr_conv6 = load_bf16_linear(
        st,
        "lr_encoder.layers.6",
        d,
        128,
        true,
        ledger,
        "flash lr_conv6",
    )?;
    let lr_norm = up_bf16(st, "lr_encoder.norm.weight", ledger, "flash lr_norm")?;
    let cond_proj = load_bf16_linear(
        st,
        "condition_encoder.projection",
        d,
        cfg.latent_channels as usize,
        true,
        ledger,
        "flash cond_proj",
    )?;
    let cond_norm = up_bf16(
        st,
        "condition_encoder.norm.weight",
        ledger,
        "flash cond_norm",
    )?;
    let video_embed = up_bf16(
        st,
        "video_type_embedding",
        ledger,
        "flash video_type_embedding",
    )?;
    let cond_embed = up_bf16(
        st,
        "condition_type_embedding",
        ledger,
        "flash condition_type_embedding",
    )?;
    if lr_norm.bytes != d * 2
        || cond_norm.bytes != d * 2
        || video_embed.bytes != d * 2
        || cond_embed.bytes != d * 2
    {
        return Err("flash norm/type embedding byte size mismatch".into());
    }
    let spatial_head = load_bf16_linear(
        st,
        "spatial_head.0",
        sh,
        d,
        true,
        ledger,
        "flash spatial_head",
    )?;
    let residual_proj = load_bf16_linear(
        st,
        "residual_projection",
        FLASH_RESIDUAL_CHANNELS as usize,
        sh,
        true,
        ledger,
        "flash residual_projection",
    )?;
    let mut blocks = Vec::with_capacity(cfg.depth as usize);
    for i in 0..cfg.depth as usize {
        let bp = format!("backbone.blocks.{i}.");
        let p = |n: &str| format!("{bp}{n}");
        let attn_norm = up_bf16(st, &p("attention_norm.weight"), ledger, "flash attn_norm")?;
        let ffn_norm = up_bf16(st, &p("feed_forward_norm.weight"), ledger, "flash ffn_norm")?;
        let qkv = load_qkv_linear(
            st,
            &p("attention.query"),
            &p("attention.key"),
            &p("attention.value"),
            d,
            kv,
            ledger,
            "flash qkv",
        )?;
        let cond_qkv = load_qkv_linear(
            st,
            &p("attention.query"),
            &p("attention.condition_key"),
            &p("attention.condition_value"),
            d,
            kv,
            ledger,
            "flash cond_qkv",
        )?;
        let key_norm = up_bf16(
            st,
            &p("attention.key_norm.weight"),
            ledger,
            "flash key_norm",
        )?;
        let value_norm = up_bf16(
            st,
            &p("attention.value_norm.weight"),
            ledger,
            "flash value_norm",
        )?;
        let output = load_bf16_linear(
            st,
            &p("attention.output"),
            d,
            d,
            true,
            ledger,
            "flash output",
        )?;
        let gate_up = load_bf16_linear(
            st,
            &p("feed_forward.gate_up_proj"),
            2 * hd,
            d,
            false,
            ledger,
            "flash gate_up",
        )?;
        let down = load_bf16_linear(
            st,
            &p("feed_forward.down"),
            d,
            hd,
            false,
            ledger,
            "flash down",
        )?;
        if attn_norm.bytes != d * 2
            || ffn_norm.bytes != d * 2
            || key_norm.bytes != cfg.head_dim as usize * 2
            || value_norm.bytes != cfg.head_dim as usize * 2
        {
            return Err(format!("flash block {i}: norm byte size mismatch"));
        }
        blocks.push(FlashBlock {
            attn_norm,
            ffn_norm,
            qkv,
            cond_qkv,
            key_norm,
            value_norm,
            output,
            gate_up,
            down,
        });
    }
    Ok(FlashWeights {
        conv0_w,
        conv0_b,
        conv2_w,
        conv2_b,
        conv4_w,
        conv4_b,
        lr_conv6,
        lr_norm,
        cond_proj,
        cond_norm,
        video_embed,
        cond_embed,
        spatial_head,
        residual_proj,
        blocks,
    })
}

struct FlashSlots {
    k: Vec<DeviceBuffer>,
    v: Vec<DeviceBuffer>,
}

struct FlashState {
    rope_curr: DeviceBuffer,
    rope_past: DeviceBuffer,
    z0_kf: DeviceBuffer,
    u8_in: DeviceBuffer,
    lr_padded: DeviceBuffer,
    u8_out: DeviceBuffer,
    cond: Vec<FlashSlots>,
    hist: Vec<FlashSlots>,
}

struct FlashScratch {
    x: DeviceBuffer,
    qkv: DeviceBuffer,
    q: DeviceBuffer,
    k_curr_rot: DeviceBuffer,
    k_past_rot: DeviceBuffer,
    u_y: DeviceBuffer,
    c0: DeviceBuffer,
    c2: DeviceBuffer,
    c4: DeviceBuffer,
    im2col: DeviceBuffer,
    spatial: DeviceBuffer,
    residual: DeviceBuffer,
    ffn_norm: DeviceBuffer,
    gate_up: DeviceBuffer,
    swiglu: DeviceBuffer,
}

fn alloc_flash_state(p: &Prepared, ledger: &mut Ledger) -> Result<FlashState, String> {
    let cfg = &p.flash;
    let plan = &p.plan;
    let rows = plan.h_lat * plan.w_lat;
    let h_lq = plan.h_lat * cfg.latent_stride as usize;
    let w_lq = plan.w_lat * cfg.latent_stride as usize;
    let fkv = cfg.kv_dim();
    let pair_bytes = rows * (cfg.head_dim as usize / 2) * 8;
    let rope_curr_host = build_flash_rope_3d(0, plan.h_lat, plan.w_lat)?;
    let rope_past_host = build_flash_rope_3d(-1, plan.h_lat, plan.w_lat)?;
    if rope_curr_host.len() * 8 != pair_bytes || rope_past_host.len() * 8 != pair_bytes {
        return Err("relayvsr: internal Flash RoPE table size mismatch".into());
    }
    let rope_curr = ledger.upload_bytes(cast_slice(&rope_curr_host), "flash rope current")?;
    let rope_past = ledger.upload_bytes(cast_slice(&rope_past_host), "flash rope past")?;
    let z0_kf = ledger.alloc(rows * cfg.latent_channels as usize * 2, "flash z0 keyframe")?;
    let u8_in = ledger.alloc(p.h_in * p.w_in * 3, "flash u8 input")?;
    let lr_padded = ledger.alloc(h_lq * w_lq * 3 * 2, "flash lr_padded")?;
    let u8_out = ledger.alloc(p.out_h * p.out_w * 3, "flash u8 output")?;
    let slot_bytes = rows * fkv * 2;
    let alloc_slots = |ledger: &mut Ledger, what: &str| -> Result<FlashSlots, String> {
        let mut k = Vec::with_capacity(cfg.depth as usize);
        let mut v = Vec::with_capacity(cfg.depth as usize);
        for _ in 0..cfg.depth as usize {
            k.push(ledger.alloc(slot_bytes, what)?);
            v.push(ledger.alloc(slot_bytes, what)?);
        }
        Ok(FlashSlots { k, v })
    };
    let mut cond = Vec::with_capacity(2);
    let mut hist = Vec::with_capacity(2);
    for _ in 0..2 {
        cond.push(alloc_slots(ledger, "flash cond slot")?);
        hist.push(alloc_slots(ledger, "flash hist slot")?);
    }
    Ok(FlashState {
        rope_curr,
        rope_past,
        z0_kf,
        u8_in,
        lr_padded,
        u8_out,
        cond,
        hist,
    })
}

fn alloc_flash_scratch(p: &Prepared, ledger: &mut Ledger) -> Result<FlashScratch, String> {
    let cfg = &p.flash;
    let plan = &p.plan;
    let d = cfg.dim as usize;
    let kv = cfg.kv_dim();
    let hd = cfg.hidden_dim as usize;
    let sh = cfg.spatial_head_dim as usize;
    let rows = plan.h_lat * plan.w_lat;
    let h_lq = plan.h_lat * cfg.latent_stride as usize;
    let w_lq = plan.w_lat * cfg.latent_stride as usize;
    let h1 = h_lq / 2;
    let w1 = w_lq / 2;
    let h2 = h1 / 2;
    let w2 = w1 / 2;
    let fchunk = plan.flash_mlp_chunk.min(rows.max(1));
    Ok(FlashScratch {
        x: ledger.alloc(rows * d * 2, "flash x")?,
        qkv: ledger.alloc(rows * (d + 2 * kv) * 2, "flash qkv")?,
        q: ledger.alloc(rows * d * 2, "flash q")?,
        k_curr_rot: ledger.alloc(rows * kv * 2, "flash k_curr_rot")?,
        k_past_rot: ledger.alloc(rows * kv * 2, "flash k_past_rot")?,
        u_y: ledger.alloc(rows * d * 2, "flash u/y")?,
        c0: ledger.alloc(h1 * w1 * 64 * 2, "flash c0")?,
        c2: ledger.alloc(h2 * w2 * 128 * 2, "flash c2")?,
        c4: ledger.alloc(rows * 128 * 2, "flash c4")?,
        im2col: ledger.alloc(plan.flash_im2col_rows * 9 * 128 * 2, "flash im2col")?,
        spatial: ledger.alloc(rows * sh * 2, "flash spatial head")?,
        residual: ledger.alloc(
            rows * FLASH_RESIDUAL_CHANNELS as usize * 2,
            "flash residual",
        )?,
        ffn_norm: ledger.alloc(fchunk * d * 2, "flash ffn norm")?,
        gate_up: ledger.alloc(fchunk * 2 * hd * 2, "flash gate_up")?,
        swiglu: ledger.alloc(fchunk * hd * 2, "flash swiglu")?,
    })
}

#[allow(clippy::too_many_arguments)]
fn flash_mlp(
    blk: &FlashBlock,
    ws: &FlashScratch,
    x: *mut c_void,
    rms_weight: &DeviceBuffer,
    rows: usize,
    d: usize,
    hd: usize,
    eps: f32,
    step: usize,
) -> Result<(), String> {
    let step = step.max(1);
    let mut r0 = 0usize;
    while r0 < rows {
        let n = step.min(rows - r0);
        let x_slice = p_add(x, r0 * d * 2);
        chk(
            unsafe {
                relay_rms_norm_bf16(
                    x_slice,
                    cptr(rms_weight),
                    ptr(&ws.ffn_norm),
                    n as i32,
                    d as i32,
                    eps,
                )
            },
            "flash ffn rms_norm",
        )?;
        chk(
            unsafe {
                relay_gemm_bf16(
                    cptr(&ws.ffn_norm),
                    cptr(&blk.gate_up.w),
                    null_c(),
                    null_c(),
                    ptr(&ws.gate_up),
                    n as i32,
                    (2 * hd) as i32,
                    d as i32,
                    0,
                    null_c(),
                    null_c(),
                )
            },
            "flash gate_up",
        )?;
        chk(
            unsafe { relay_swiglu(cptr(&ws.gate_up), ptr(&ws.swiglu), n as i32, hd as i32) },
            "flash swiglu",
        )?;
        chk(
            unsafe {
                relay_gemm_bf16(
                    cptr(&ws.swiglu),
                    cptr(&blk.down.w),
                    null_c(),
                    null_c(),
                    x_slice,
                    n as i32,
                    d as i32,
                    hd as i32,
                    1,
                    null_c(),
                    x_slice,
                )
            },
            "flash down",
        )?;
        r0 += n;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn flash_cond_block(
    cfg: &FlashConfig,
    blk: &FlashBlock,
    ws: &FlashScratch,
    state: &FlashState,
    slot: usize,
    blk_idx: usize,
    rows: usize,
    h_lat: usize,
    w_lat: usize,
    cond_win_h: i32,
    cond_win_w: i32,
    step: usize,
) -> Result<(), String> {
    let d = cfg.dim as usize;
    let kv_dim = cfg.kv_dim();
    let hd = cfg.hidden_dim as usize;
    let q_heads = cfg.num_heads as usize;
    let kv_heads = cfg.kv_groups as usize;
    let qkv_rows = d + 2 * kv_dim;
    let x_ptr = ptr(&ws.x);
    let eps = cfg.eps;

    chk(
        unsafe {
            relay_rms_norm_bf16(
                x_ptr,
                cptr(&blk.attn_norm),
                ptr(&ws.u_y),
                rows as i32,
                d as i32,
                eps,
            )
        },
        "flash cond attn_norm",
    )?;
    chk(
        unsafe {
            relay_gemm_bf16(
                cptr(&ws.u_y),
                cptr(&blk.cond_qkv.w),
                blk.cond_qkv.bias(),
                null_c(),
                ptr(&ws.qkv),
                rows as i32,
                qkv_rows as i32,
                d as i32,
                0,
                null_c(),
                null_c(),
            )
        },
        "flash cond qkv",
    )?;
    chk(
        unsafe {
            relay_q_rope_hd64(
                cptr(&ws.qkv),
                cptr(&state.rope_curr),
                ptr(&ws.q),
                rows as i32,
                q_heads as i32,
                qkv_rows as i32,
            )
        },
        "flash cond q rope",
    )?;
    let k_dst = &state.cond[slot].k[blk_idx];
    let v_dst = &state.cond[slot].v[blk_idx];
    chk(
        unsafe {
            relay_kv_norm_rope_hd64(
                at(&ws.qkv, d * 2),
                at(&ws.qkv, (d + kv_dim) * 2),
                cptr(&blk.key_norm),
                cptr(&blk.value_norm),
                cptr(&state.rope_curr),
                null_mut(),
                ptr(k_dst),
                ptr(v_dst),
                rows as i32,
                kv_heads as i32,
                qkv_rows as i32,
                eps,
            )
        },
        "flash cond kv norm rope",
    )?;
    chk(
        unsafe {
            relay_attn_window_hd64(
                cptr(&ws.q),
                ptr(&ws.u_y),
                rows as i32,
                h_lat as i32,
                w_lat as i32,
                q_heads as i32,
                kv_heads as i32,
                cptr(k_dst),
                cptr(v_dst),
                cond_win_h,
                cond_win_w,
                null_c(),
                null_c(),
                0,
                0,
                null_c(),
                null_c(),
                0,
                0,
                null_c(),
                null_c(),
                0,
                0,
                1,
                0,
            )
        },
        "flash cond attention",
    )?;
    chk(
        unsafe {
            relay_gemm_bf16(
                cptr(&ws.u_y),
                cptr(&blk.output.w),
                blk.output.bias(),
                null_c(),
                x_ptr,
                rows as i32,
                d as i32,
                d as i32,
                1,
                null_c(),
                x_ptr,
            )
        },
        "flash cond output",
    )?;
    flash_mlp(blk, ws, x_ptr, &blk.ffn_norm, rows, d, hd, eps, step)
}

#[allow(clippy::too_many_arguments)]
fn flash_video_block(
    cfg: &FlashConfig,
    blk: &FlashBlock,
    ws: &FlashScratch,
    state: &FlashState,
    blk_idx: usize,
    rows: usize,
    h_lat: usize,
    w_lat: usize,
    cond_start: usize,
    cond_end: usize,
    hist_in: usize,
    hist_out: usize,
    has_past: bool,
    cond_win_h: i32,
    cond_win_w: i32,
    vid_win_h: i32,
    vid_win_w: i32,
    step: usize,
) -> Result<(), String> {
    let d = cfg.dim as usize;
    let kv_dim = cfg.kv_dim();
    let hd = cfg.hidden_dim as usize;
    let q_heads = cfg.num_heads as usize;
    let kv_heads = cfg.kv_groups as usize;
    let qkv_rows = d + 2 * kv_dim;
    let eps = cfg.eps;
    let x_ptr = ptr(&ws.x);

    chk(
        unsafe {
            relay_rms_norm_bf16(
                x_ptr,
                cptr(&blk.attn_norm),
                ptr(&ws.u_y),
                rows as i32,
                d as i32,
                eps,
            )
        },
        "flash video attn_norm",
    )?;
    chk(
        unsafe {
            relay_gemm_bf16(
                cptr(&ws.u_y),
                cptr(&blk.qkv.w),
                blk.qkv.bias(),
                null_c(),
                ptr(&ws.qkv),
                rows as i32,
                qkv_rows as i32,
                d as i32,
                0,
                null_c(),
                null_c(),
            )
        },
        "flash video qkv",
    )?;
    chk(
        unsafe {
            relay_q_rope_hd64(
                cptr(&ws.qkv),
                cptr(&state.rope_curr),
                ptr(&ws.q),
                rows as i32,
                q_heads as i32,
                qkv_rows as i32,
            )
        },
        "flash video q rope",
    )?;
    let k_raw_dst = &state.hist[hist_out].k[blk_idx];
    let v_dst = &state.hist[hist_out].v[blk_idx];
    chk(
        unsafe {
            relay_kv_norm_rope_hd64(
                at(&ws.qkv, d * 2),
                at(&ws.qkv, (d + kv_dim) * 2),
                cptr(&blk.key_norm),
                cptr(&blk.value_norm),
                cptr(&state.rope_curr),
                ptr(k_raw_dst),
                ptr(&ws.k_curr_rot),
                ptr(v_dst),
                rows as i32,
                kv_heads as i32,
                qkv_rows as i32,
                eps,
            )
        },
        "flash video kv norm rope",
    )?;
    if has_past {
        chk(
            unsafe {
                relay_apply_rope_hd64(
                    cptr(&state.hist[hist_in].k[blk_idx]),
                    cptr(&state.rope_past),
                    ptr(&ws.k_past_rot),
                    rows as i32,
                    kv_heads as i32,
                )
            },
            "flash past rope",
        )?;
    }
    let ck0 = &state.cond[cond_start].k[blk_idx];
    let cv0 = &state.cond[cond_start].v[blk_idx];
    let ck1 = &state.cond[cond_end].k[blk_idx];
    let cv1 = &state.cond[cond_end].v[blk_idx];
    let vh_k = &state.hist[hist_in].v[blk_idx];
    let (k2, v2, wh2, ww2, k3, v3, wh3, ww3, nplanes) = if has_past {
        (
            cptr(&ws.k_past_rot),
            cptr(vh_k),
            vid_win_h,
            vid_win_w,
            cptr(&ws.k_curr_rot),
            cptr(v_dst),
            vid_win_h,
            vid_win_w,
            4,
        )
    } else {
        (
            cptr(&ws.k_curr_rot),
            cptr(v_dst),
            vid_win_h,
            vid_win_w,
            null_c(),
            null_c(),
            0,
            0,
            3,
        )
    };
    chk(
        unsafe {
            relay_attn_window_hd64(
                cptr(&ws.q),
                ptr(&ws.u_y),
                rows as i32,
                h_lat as i32,
                w_lat as i32,
                q_heads as i32,
                kv_heads as i32,
                cptr(ck0),
                cptr(cv0),
                cond_win_h,
                cond_win_w,
                cptr(ck1),
                cptr(cv1),
                cond_win_h,
                cond_win_w,
                k2,
                v2,
                wh2,
                ww2,
                k3,
                v3,
                wh3,
                ww3,
                nplanes,
                0,
            )
        },
        "flash video attention",
    )?;
    chk(
        unsafe {
            relay_gemm_bf16(
                cptr(&ws.u_y),
                cptr(&blk.output.w),
                blk.output.bias(),
                null_c(),
                x_ptr,
                rows as i32,
                d as i32,
                d as i32,
                1,
                null_c(),
                x_ptr,
            )
        },
        "flash video output",
    )?;
    flash_mlp(blk, ws, x_ptr, &blk.ffn_norm, rows, d, hd, eps, step)
}

#[allow(clippy::too_many_arguments)]
fn flash_prepare_condition(
    p: &Prepared,
    w: &FlashWeights,
    ws: &FlashScratch,
    state: &FlashState,
    z0_host: &[u16],
    kf_idx: usize,
    slot: usize,
) -> Result<(), String> {
    let cfg = &p.flash;
    let plan = &p.plan;
    let d = cfg.dim as usize;
    let rows = plan.h_lat * plan.w_lat;
    let channels = cfg.latent_channels as usize;
    let begin = kf_idx * rows * channels;
    let end = begin + rows * channels;
    if end > z0_host.len() {
        return Err("relayvsr: internal z0 keyframe slice out of range".into());
    }
    state
        .z0_kf
        .write_at(0, cast_slice(&z0_host[begin..end]))
        .map_err(|e| format!("relayvsr: upload z0 keyframe {kf_idx}: {e}"))?;
    chk(
        unsafe {
            relay_gemm_bf16(
                cptr(&state.z0_kf),
                cptr(&w.cond_proj.w),
                w.cond_proj.bias(),
                null_c(),
                ptr(&ws.x),
                rows as i32,
                d as i32,
                channels as i32,
                0,
                null_c(),
                null_c(),
            )
        },
        "flash cond_proj",
    )?;
    chk(
        unsafe {
            relay_rms_norm_add_embed(
                cptr(&ws.x),
                cptr(&w.cond_norm),
                cptr(&w.cond_embed),
                ptr(&ws.x),
                rows as i32,
                d as i32,
                cfg.eps,
            )
        },
        "flash cond norm",
    )?;
    let step = plan.flash_mlp_chunk.max(1);
    for (i, blk) in w.blocks.iter().enumerate() {
        flash_cond_block(
            cfg,
            blk,
            ws,
            state,
            slot,
            i,
            rows,
            plan.h_lat,
            plan.w_lat,
            cfg.cond_win_h,
            cfg.cond_win_w,
            step,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn flash_decode_frame(
    p: &Prepared,
    w: &FlashWeights,
    ws: &FlashScratch,
    state: &FlashState,
    cond_start: usize,
    cond_end: usize,
    hist_in_slot: usize,
    has_past: bool,
    emit: bool,
) -> Result<(), String> {
    let cfg = &p.flash;
    let plan = &p.plan;
    let d = cfg.dim as usize;
    let sh = cfg.spatial_head_dim as usize;
    let rows = plan.h_lat * plan.w_lat;
    let h_lq = plan.h_lat * cfg.latent_stride as usize;
    let w_lq = plan.w_lat * cfg.latent_stride as usize;
    let h1 = h_lq / 2;
    let w1 = w_lq / 2;
    let h2 = h1 / 2;
    let w2 = w1 / 2;
    let rows2 = h2 * w2;
    let stride4 = cfg.latent_stride / 4;
    let step = plan.flash_mlp_chunk.max(1);

    // lr_encoder conv0 (3 -> 64, stride 2, fused SiLU).
    chk(
        unsafe {
            relay_conv2d_3ch_s2_silu(
                cptr(&state.lr_padded),
                cptr(&w.conv0_w),
                cptr(&w.conv0_b),
                ptr(&ws.c0),
                h_lq as i32,
                w_lq as i32,
            )
        },
        "flash conv0",
    )?;
    let conv_step = plan.conv_chunk.max(1);
    // lr_encoder conv2 (64 -> 128, stride 2, pad 1) + SiLU.
    let mut r0 = 0usize;
    while r0 < rows2 {
        let rc = conv_step.min(rows2 - r0);
        chk(
            unsafe {
                relay_im2col_2d_bf16(
                    cptr(&ws.c0),
                    ptr(&ws.im2col),
                    1,
                    h1 as i32,
                    w1 as i32,
                    64,
                    2,
                    1,
                    h2 as i32,
                    w2 as i32,
                    r0 as i32,
                    rc as i32,
                )
            },
            "flash conv2 im2col",
        )?;
        chk(
            unsafe {
                relay_gemm_bf16(
                    cptr(&ws.im2col),
                    cptr(&w.conv2_w),
                    null_c(),
                    cptr(&w.conv2_b),
                    at(&ws.c2, r0 * 128 * 2),
                    rc as i32,
                    128,
                    9 * 64,
                    0,
                    null_c(),
                    null_c(),
                )
            },
            "flash conv2 gemm",
        )?;
        r0 += rc;
    }
    chk(
        unsafe { relay_silu_inplace(ptr(&ws.c2), (rows2 * 128) as i64) },
        "flash conv2 silu",
    )?;
    // lr_encoder conv4 (128 -> 128, stride latent_stride/4, pad 1) + SiLU.
    let mut r0 = 0usize;
    while r0 < rows {
        let rc = conv_step.min(rows - r0);
        chk(
            unsafe {
                relay_im2col_2d_bf16(
                    cptr(&ws.c2),
                    ptr(&ws.im2col),
                    1,
                    h2 as i32,
                    w2 as i32,
                    128,
                    stride4 as i32,
                    1,
                    plan.h_lat as i32,
                    plan.w_lat as i32,
                    r0 as i32,
                    rc as i32,
                )
            },
            "flash conv4 im2col",
        )?;
        chk(
            unsafe {
                relay_gemm_bf16(
                    cptr(&ws.im2col),
                    cptr(&w.conv4_w),
                    null_c(),
                    cptr(&w.conv4_b),
                    at(&ws.c4, r0 * 128 * 2),
                    rc as i32,
                    128,
                    9 * 128,
                    0,
                    null_c(),
                    null_c(),
                )
            },
            "flash conv4 gemm",
        )?;
        r0 += rc;
    }
    chk(
        unsafe { relay_silu_inplace(ptr(&ws.c4), (rows * 128) as i64) },
        "flash conv4 silu",
    )?;
    chk(
        unsafe {
            relay_gemm_bf16(
                cptr(&ws.c4),
                cptr(&w.lr_conv6.w),
                w.lr_conv6.bias(),
                null_c(),
                ptr(&ws.x),
                rows as i32,
                d as i32,
                128,
                0,
                null_c(),
                null_c(),
            )
        },
        "flash lr_conv6",
    )?;
    chk(
        unsafe {
            relay_rms_norm_add_embed(
                cptr(&ws.x),
                cptr(&w.lr_norm),
                cptr(&w.video_embed),
                ptr(&ws.x),
                rows as i32,
                d as i32,
                cfg.eps,
            )
        },
        "flash lr norm",
    )?;

    let hist_out_slot = hist_in_slot ^ 1;
    for (i, blk) in w.blocks.iter().enumerate() {
        flash_video_block(
            cfg,
            blk,
            ws,
            state,
            i,
            rows,
            plan.h_lat,
            plan.w_lat,
            cond_start,
            cond_end,
            hist_in_slot,
            hist_out_slot,
            has_past,
            cfg.cond_win_h,
            cfg.cond_win_w,
            cfg.vid_win_h,
            cfg.vid_win_w,
            step,
        )?;
    }

    if emit {
        chk(
            unsafe {
                relay_gemm_bf16(
                    cptr(&ws.x),
                    cptr(&w.spatial_head.w),
                    w.spatial_head.bias(),
                    null_c(),
                    ptr(&ws.spatial),
                    rows as i32,
                    sh as i32,
                    d as i32,
                    0,
                    null_c(),
                    null_c(),
                )
            },
            "flash spatial_head",
        )?;
        chk(
            unsafe { relay_silu_inplace(ptr(&ws.spatial), (rows * sh) as i64) },
            "flash spatial silu",
        )?;
        chk(
            unsafe {
                relay_gemm_bf16(
                    cptr(&ws.spatial),
                    cptr(&w.residual_proj.w),
                    w.residual_proj.bias(),
                    null_c(),
                    ptr(&ws.residual),
                    rows as i32,
                    FLASH_RESIDUAL_CHANNELS,
                    sh as i32,
                    0,
                    null_c(),
                    null_c(),
                )
            },
            "flash residual_proj",
        )?;
        chk(
            unsafe {
                relay_fused_residual_bicubic_u8(
                    cptr(&ws.residual),
                    cptr(&state.lr_padded),
                    ptr(&state.u8_out),
                    plan.h_lat as i32,
                    plan.w_lat as i32,
                    p.out_h as i32,
                    p.out_w as i32,
                    p.detail,
                    cfg.upscale_factor,
                )
            },
            "flash bicubic output",
        )?;
    }
    Ok(())
}

fn run_flash_phase(p: &Prepared, z0_host: &[u16], io: &mut dyn VideoIo) -> Result<(), String> {
    let cfg = &p.flash;
    let plan = &p.plan;
    let mut w_ledger = Ledger::new(plan.flash_weights_bytes, "Flash VAE weights");
    let mut state_ledger = Ledger::new(plan.flash_state_bytes, "Flash VAE state");
    let mut scratch_ledger = Ledger::new(plan.flash_scratch_bytes, "Flash VAE scratch");

    let vae_st = MappedSafeTensors::open(&p.vae)
        .map_err(|e| format!("relayvsr: reopen Flash VAE {}: {e}", p.vae.display()))?;
    let weights = load_flash_weights(&vae_st, cfg, &mut w_ledger)?;
    let state = alloc_flash_state(p, &mut state_ledger)?;
    let scratch = alloc_flash_scratch(p, &mut scratch_ledger)?;
    w_ledger.check("Flash VAE weights")?;
    state_ledger.check("Flash VAE state")?;
    scratch_ledger.check("Flash VAE scratch")?;

    let keyframes = relay_keyframes(p.frames, p.interval)?;
    let windows = flash_decode_windows(&keyframes)?;
    let rows = plan.h_lat * plan.w_lat;
    if z0_host.len() != keyframes.len() * rows * cfg.latent_channels as usize {
        return Err("relayvsr: internal z0 host buffer size mismatch".into());
    }

    let h_lq = plan.h_lat * cfg.latent_stride as usize;
    let w_lq = plan.w_lat * cfg.latent_stride as usize;
    let in_frame_bytes = p.h_in * p.w_in * 3;
    let out_frame_bytes = p.out_h * p.out_w * 3;
    let mut fetch_buf = vec![0u8; in_frame_bytes];
    let mut out_buf = vec![0u8; out_frame_bytes];

    let mut start_slot = 0usize;
    flash_prepare_condition(p, &weights, &scratch, &state, z0_host, 0, start_slot)?;
    let mut emitted = 0usize;
    for (win_idx, win) in windows.iter().enumerate() {
        let mut end_slot = start_slot;
        if keyframes.len() > 1 {
            end_slot = start_slot ^ 1;
            flash_prepare_condition(
                p,
                &weights,
                &scratch,
                &state,
                z0_host,
                win_idx + 1,
                end_slot,
            )?;
        }
        let mut hist_in_slot = 0usize;
        let mut has_past = false;
        for frame in win.first..=win.last {
            io.fetch_frame(frame, &mut fetch_buf)?;
            state
                .u8_in
                .write_at(0, &fetch_buf)
                .map_err(|e| format!("relayvsr: upload frame {frame}: {e}"))?;
            chk(
                unsafe {
                    relay_u8_to_lr_padded(
                        cptr(&state.u8_in),
                        ptr(&state.lr_padded),
                        1,
                        p.h_in as i32,
                        p.w_in as i32,
                        h_lq as i32,
                        w_lq as i32,
                    )
                },
                "flash u8_to_lr_padded",
            )?;
            let emit = win.should_emit(frame);
            flash_decode_frame(
                p,
                &weights,
                &scratch,
                &state,
                start_slot,
                end_slot,
                hist_in_slot,
                has_past,
                emit,
            )?;
            if emit {
                crate::try_device_wait()?;
                state
                    .u8_out
                    .download(&mut out_buf)
                    .map_err(|e| format!("relayvsr: download frame {frame}: {e}"))?;
                io.emit_frame(frame, &out_buf)?;
                emitted += 1;
                io.progress("flash", emitted, p.frames);
            }
            hist_in_slot ^= 1;
            has_past = true;
        }
        start_slot = end_slot;
    }
    if emitted != p.frames {
        return Err(format!(
            "relayvsr: internal emitted frame count mismatch ({emitted} != {})",
            p.frames
        ));
    }
    crate::try_device_wait()?;
    Ok(())
}

/// Run full RelayVSR video upscaling after [`prepare`] and device selection.
///
/// The DiT phase copies its keyframe latent result to host and releases every DiT
/// buffer before the Flash VAE phase loads its weights.
pub fn upscale_video(p: &Prepared, io: &mut dyn VideoIo) -> Result<(), String> {
    p.check_device_free()?;
    let z0_host = run_dit_phase(p, io)?;
    let result = run_flash_phase(p, &z0_host, io);
    crate::try_device_wait()?;
    result
}
