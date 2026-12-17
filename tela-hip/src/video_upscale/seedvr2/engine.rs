//! SeedVR2 3B standalone video and still-image (single-frame, T=1) super-resolution engine.
//!
//! `prepare` is host-only (probe, weight-format resolution, memory plan, device
//! free check). `upscale_video` runs the EMA VAE encoder, temporal-chunked
//! windowed DiT sampler with Euler x0, EMA VAE decoder with spatial tiling, then
//! per-frame color fix and RGB24 emission.

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::time::Instant;

use tela_core::safetensors::MappedSafeTensors;
use tela_core::video_upscale::seedvr2::*;

use super::ffi::*;
use super::weights::*;
use crate::video_upscale::VideoIo;
use crate::DeviceBuffer;

const DEFAULT_PLANNABLE_BYTES: u64 = 16 << 30;

/// Host-side validated SeedVR2 configuration, weight format and memory plan.
#[derive(Debug, Clone)]
pub struct Prepared {
    pub arch: ArchConfig,
    pub fmt: WeightFormat,
    pub on_the_fly: bool,
    pub plan: SeedVr2Plan,
    pub checkpoint: PathBuf,
    pub vae: PathBuf,
    pub opts: SeedVr2Options,
    pub seed: u64,
    pub h_in: usize,
    pub w_in: usize,
    pub frames: usize,
    pub target_h: usize,
    pub target_w: usize,
    pub out_h: usize,
    pub out_w: usize,
    pub usable_bytes: u64,
}

impl Prepared {
    /// Fail before any allocation when the device does not have the planned peak.
    pub fn check_device_free(&self) -> Result<(), String> {
        let (free, total) = crate::vram_info();
        if free == 0 || total == 0 {
            return Err("seedvr2: unable to query HIP device memory".into());
        }
        if free < self.plan.peak_bytes {
            return Err(format!(
                "insufficient free VRAM for SeedVR2: plan requires {} MiB peak (DiT {} MiB, VAE {} MiB), device has {} MiB free of {} MiB",
                self.plan.peak_bytes >> 20,
                self.plan.dit_peak_bytes >> 20,
                self.plan.vae_phase_peak_bytes >> 20,
                free >> 20,
                total >> 20,
            ));
        }
        Ok(())
    }
}

/// Probe DiT + EMA VAE checkpoints, validate every weight tensor, resolve the
/// weight format and compute the memory/tiling/temporal-chunk plan. No HIP calls.
#[allow(clippy::too_many_arguments)]
pub fn prepare(
    checkpoint: &Path,
    vae: &Path,
    opts: &SeedVr2Options,
    h_in: usize,
    w_in: usize,
    frames: usize,
    input_seed: u64,
    budget_bytes: Option<u64>,
) -> Result<Prepared, String> {
    if h_in == 0 || w_in == 0 || frames == 0 {
        return Err("seedvr2: input dimensions and frame count must be positive".into());
    }
    if h_in > (1 << 20) || w_in > (1 << 20) || frames > (1 << 22) {
        return Err(format!(
            "seedvr2: input shape {w_in}x{h_in}x{frames} is too large for this implementation"
        ));
    }
    check_scale_supported(opts.scale).map_err(|e| e.to_string())?;
    if opts.steps < 1 {
        return Err("seedvr2: steps must be positive".into());
    }
    if opts.cfg > 1.0 {
        return Err("seedvr2: CFG > 1 is not supported in the standalone upscaler path".into());
    }
    if opts.steps != DEFAULT_STEPS {
        return Err(
            "seedvr2: only the default single sampling step is supported in the standalone upscaler path"
                .into(),
        );
    }
    let dit_st = MappedSafeTensors::open(checkpoint).map_err(|e| {
        format!(
            "seedvr2: failed to open checkpoint {}: {e}",
            checkpoint.display()
        )
    })?;
    let arch = probe_arch(&dit_st)
        .map_err(|e| format!("seedvr2: checkpoint {}: {e}", checkpoint.display()))?
        .ok_or_else(|| {
            format!(
                "seedvr2: {} is not a SeedVR2 checkpoint (missing vid_in/positive_conditioning markers)",
                checkpoint.display()
            )
        })?;
    validate_dit_tensors(&dit_st, &arch)
        .map_err(|e| format!("seedvr2: checkpoint {}: {e}", checkpoint.display()))?;
    if arch.head_dim != 128 {
        return Err(format!(
            "seedvr2: unsupported head_dim {} (the HIP attention/pack kernels require head_dim=128)",
            arch.head_dim
        ));
    }
    let (fmt, otf) = resolve_weight_format(&arch, opts).map_err(|e| e.to_string())?;

    let vae_st = MappedSafeTensors::open(vae)
        .map_err(|e| format!("seedvr2: failed to open EMA VAE {}: {e}", vae.display()))?;
    validate_vae_tensors(&vae_st)
        .map_err(|e| format!("seedvr2: EMA VAE {}: {e}", vae.display()))?;

    let usable = budget_bytes.unwrap_or(DEFAULT_PLANNABLE_BYTES);
    let plan = plan_memory(
        &arch,
        opts,
        w_in as i32,
        h_in as i32,
        frames as i32,
        fmt,
        otf,
        usable,
    )
    .map_err(|e| e.to_string())?;
    if !plan.within_budget {
        return Err(format!(
            "seedvr2: preflight plan peak {} MiB exceeds the usable VRAM budget {} MiB (increase --vram-budget, lower tile size, or use a shorter clip)",
            plan.peak_bytes >> 20,
            usable >> 20
        ));
    }
    let x2 = 2.0f64;
    let target_w = ((w_in as f64) * x2).round().max(2.0) as usize;
    let target_h = ((h_in as f64) * x2).round().max(2.0) as usize;
    if target_w != plan.target_w as usize || target_h != plan.target_h as usize {
        return Err("seedvr2: internal target dimension mismatch with plan".into());
    }
    let out_h = plan.out_h as usize;
    let out_w = plan.out_w as usize;
    let i32_max = i32::MAX as usize;
    for (name, v) in [
        ("h_in", h_in),
        ("w_in", w_in),
        ("frames", frames),
        ("target_h", target_h),
        ("target_w", target_w),
        ("out_h", out_h),
        ("out_w", out_w),
        ("h_pad", plan.h_pad as usize),
        ("w_pad", plan.w_pad as usize),
        ("t_pad", plan.t_pad as usize),
        ("h_lat", plan.h_lat as usize),
        ("w_lat", plan.w_lat as usize),
        ("t_lat", plan.t_lat as usize),
    ] {
        if v > i32_max {
            return Err(format!(
                "seedvr2: {name}={v} exceeds the 32-bit kernel range"
            ));
        }
    }
    let seed = opts.seed.unwrap_or(input_seed);
    Ok(Prepared {
        arch,
        fmt,
        on_the_fly: otf,
        plan,
        checkpoint: checkpoint.to_path_buf(),
        vae: vae.to_path_buf(),
        opts: opts.clone(),
        seed,
        h_in,
        w_in,
        frames,
        target_h,
        target_w,
        out_h,
        out_w,
        usable_bytes: usable,
    })
}

#[inline]
fn chk(rc: i32, what: &str) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!(
            "SeedVR2 kernel {what} failed: {}",
            crate::hip_error(rc)
        ))
    }
}

#[inline]
fn ptr(b: &DeviceBuffer) -> *mut c_void {
    b.ptr
}
#[inline]
fn cptr(b: &DeviceBuffer) -> *const c_void {
    b.ptr.cast_const()
}
#[inline]
fn null_c() -> *const c_void {
    std::ptr::null()
}
#[inline]
fn null_f32() -> *const f32 {
    std::ptr::null()
}
#[inline]
fn off_c(base: *const c_void, off: u64) -> *const c_void {
    unsafe { base.cast::<u8>().add(off as usize).cast() }
}
#[inline]
fn off_mut(base: *mut c_void, off: usize) -> *mut c_void {
    unsafe { base.cast::<u8>().add(off).cast() }
}

fn alloc_bytes(bytes: usize, what: &str) -> Result<DeviceBuffer, String> {
    DeviceBuffer::new(bytes).map_err(|e| format!("SeedVR2 {what} allocation ({bytes} bytes): {e}"))
}
fn alloc_bf16_elems(elems: usize, what: &str) -> Result<DeviceBuffer, String> {
    alloc_bytes(elems.max(1) * 2, what)
}
fn alloc_f32_elems(elems: usize, what: &str) -> Result<DeviceBuffer, String> {
    alloc_bytes(elems.max(1) * 4, what)
}
fn upload_bytes(bytes: &[u8], what: &str) -> Result<DeviceBuffer, String> {
    let b = alloc_bytes(bytes.len(), what)?;
    if !bytes.is_empty() {
        b.write_at(0, bytes)
            .map_err(|e| format!("SeedVR2 upload {what}: {e}"))?;
    }
    Ok(b)
}
fn upload_f32_slice(v: &[f32], what: &str) -> Result<DeviceBuffer, String> {
    let b = alloc_f32_elems(v.len(), what)?;
    if !v.is_empty() {
        b.write_at(0, bytemuck::cast_slice(v))
            .map_err(|e| format!("SeedVR2 upload {what}: {e}"))?;
    }
    Ok(b)
}

// ---------------------------------------------------------------------------
// DiT runtime
// ---------------------------------------------------------------------------
struct PlanGpu {
    row_meta: DeviceBuffer,
    cu: DeviceBuffer,
    scatter: DeviceBuffer,
    txt_off: DeviceBuffer,
    row_seg: DeviceBuffer,
    total_rows: i32,
    vid_rows: i32,
    num_windows: i32,
}

impl PlanGpu {
    fn build(plan: &WindowPlan) -> Result<Self, String> {
        // Serialize WindowRowMeta (20 bytes: i32 + 8 x i16) for the HIP pack kernel.
        let mut meta_bytes = Vec::with_capacity(plan.row_meta.len() * 20);
        for m in &plan.row_meta {
            meta_bytes.extend_from_slice(&m.src_idx.to_le_bytes());
            for v in [m.ft, m.fh, m.fw, m.win_t, m.win_h, m.win_w, m.is_txt, m.pad] {
                meta_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let mut row_seg = vec![0i32; plan.total_rows as usize];
        for w in 0..plan.num_windows as usize {
            let a = plan.cu_seqlens[w] as usize;
            let b = plan.cu_seqlens[w + 1] as usize;
            for x in row_seg[a..b].iter_mut() {
                *x = w as i32;
            }
        }
        let vid_rows = plan.vid_scatter_src.len() as i32;
        Ok(Self {
            row_meta: upload_bytes(&meta_bytes, "window row_meta")?,
            cu: upload_bytes(bytemuck::cast_slice(&plan.cu_seqlens), "window cu_seqlens")?,
            scatter: upload_bytes(
                bytemuck::cast_slice(&plan.vid_scatter_src),
                "window scatter",
            )?,
            txt_off: upload_bytes(
                bytemuck::cast_slice(&plan.txt_win_offsets),
                "window txt offsets",
            )?,
            row_seg: upload_bytes(bytemuck::cast_slice(&row_seg), "window row_seg")?,
            total_rows: plan.total_rows,
            vid_rows,
            num_windows: plan.num_windows,
        })
    }
}

struct WindowDev {
    even: PlanGpu,
    odd: PlanGpu,
}

impl WindowDev {
    fn new(t_lat: i32, h_lat: i32, w_lat: i32, txt_len: i32) -> Result<Self, String> {
        let hp = (h_lat / 2).max(1);
        let wp = (w_lat / 2).max(1);
        let even_p = build_window_plan(t_lat, hp, wp, txt_len, false);
        let odd_p = build_window_plan(t_lat, hp, wp, txt_len, true);
        Ok(Self {
            even: PlanGpu::build(&even_p)?,
            odd: PlanGpu::build(&odd_p)?,
        })
    }
    fn for_block(&self, i: i32) -> &PlanGpu {
        if (i & 1) == 0 {
            &self.even
        } else {
            &self.odd
        }
    }
}

struct DitRuntime {
    st: MappedSafeTensors,
    arch: ArchConfig,
    fmt: WeightFormat,
    fixed: DitFixedW,
    layouts: Vec<BlockLayout>,
    resident: Vec<DeviceBuffer>,
    ring: Vec<DeviceBuffer>,
    temp: Option<QuantScratch>,
}

impl DitRuntime {
    fn load(p: &Prepared, st: MappedSafeTensors) -> Result<Self, String> {
        let arch = p.arch.clone();
        let fixed = DitFixedW::load(&st, &arch)?;
        let layouts = block_layouts(&arch, p.fmt);
        let depth = arch.depth as usize;
        let resident_n = (p.plan.resident_blocks.max(0) as usize).min(depth);
        let max_blk = layouts.iter().map(|l| l.bytes).max().unwrap_or(0) as usize;
        let temp = if p.on_the_fly {
            let d = arch.dim as usize;
            let h = arch.mlp_hidden as usize;
            let fc1 = arch.fc1_rows() as usize;
            let max_elems = (3 * d * d).max(d * d).max(fc1 * d).max(d * h);
            let max_rows = (3 * d).max(fc1).max(d).max(h);
            Some(QuantScratch::new(max_elems, max_rows)?)
        } else {
            None
        };
        let mut resident = Vec::with_capacity(resident_n);
        for i in 0..resident_n {
            let buf = alloc_bytes(layouts[i].bytes as usize, "DiT block")?;
            load_block_into(
                &st,
                &arch,
                p.fmt,
                p.on_the_fly,
                i as i32,
                &layouts[i],
                &buf,
                temp.as_ref(),
            )?;
            resident.push(buf);
        }
        let mut ring = Vec::new();
        if resident_n < depth {
            let slots = (p.plan.ring_slots.max(1) as usize).max(1);
            for _ in 0..slots {
                ring.push(alloc_bytes(max_blk, "DiT ring slot")?);
            }
        }
        Ok(Self {
            st,
            arch,
            fmt: p.fmt,
            fixed,
            layouts,
            resident,
            ring,
            temp,
        })
    }

    fn fixed_linear(
        &self,
        x: *const c_void,
        w: &DeviceBuffer,
        b: &DeviceBuffer,
        out: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        what: &str,
    ) -> Result<(), String> {
        chk(
            unsafe {
                relay_gemm_bf16(
                    x,
                    cptr(w),
                    cptr(b),
                    null_c(),
                    out,
                    m,
                    n,
                    k,
                    0,
                    null_c(),
                    null_c(),
                )
            },
            what,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn block_linear(
        &self,
        x: *const c_void,
        w: *const c_void,
        sc: *const c_void,
        bias: *const c_void,
        out: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        mode: i32,
        gate: *const f32,
        residual: *const c_void,
        qbuf: &DeviceBuffer,
        sxbuf: &DeviceBuffer,
        what: &str,
    ) -> Result<(), String> {
        if m <= 0 || n <= 0 || k <= 0 {
            return Ok(());
        }
        match self.fmt {
            WeightFormat::Bf16 => chk(
                unsafe {
                    relay_gemm_bf16(
                        x,
                        w,
                        bias,
                        null_c(),
                        out,
                        m,
                        n,
                        k,
                        mode,
                        gate.cast(),
                        residual,
                    )
                },
                what,
            ),
            WeightFormat::Int8 => {
                if k % 256 != 0 {
                    return Err(format!(
                        "seedvr2: INT8 activation quantization requires k ({k}) divisible by 256 ({what})"
                    ));
                }
                let qb = qbuf;
                let sb = sxbuf;
                chk(
                    unsafe { relay_convrot_quant_bf16(x, m, k, 0, qb.ptr, sb.ptr) },
                    "convrot_quant_bf16(act)",
                )?;
                chk(
                    unsafe {
                        relay_gemm_int8(
                            qb.ptr,
                            w,
                            sb.ptr,
                            sc,
                            bias,
                            out,
                            m,
                            n,
                            k,
                            mode,
                            gate.cast(),
                            residual,
                        )
                    },
                    what,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mlp_add(
        &self,
        blk_base: *const c_void,
        off: &BranchOffsets,
        hidden: &DeviceBuffer,
        rows: usize,
        normed: &DeviceBuffer,
        mods: *const f32,
        qbuf: &DeviceBuffer,
        sxbuf: &DeviceBuffer,
        fc1buf: &DeviceBuffer,
        actbuf: &DeviceBuffer,
        chunk: usize,
        what: &str,
    ) -> Result<(), String> {
        let d = self.arch.dim;
        let h = self.arch.mlp_hidden;
        let fc1_rows = self.arch.fc1_rows();
        let swiglu = self.arch.mlp_kind == MlpKind::Swiglu;
        let has_bias = off.has_mlp_bias;
        let fc1_w = off_c(blk_base, off.fc1_w);
        let fc1_sc = off_c(blk_base, off.fc1_scale);
        let fc1_bias = if has_bias {
            off_c(blk_base, off.fc1_bias)
        } else {
            null_c()
        };
        let fc2_w = off_c(blk_base, off.fc2_w);
        let fc2_sc = off_c(blk_base, off.fc2_scale);
        let fc2_bias = if has_bias {
            off_c(blk_base, off.fc2_bias)
        } else {
            null_c()
        };
        let mut r0 = 0usize;
        while r0 < rows {
            let m = chunk.min(rows - r0) as i32;
            let x_ptr = off_c(cptr(normed), (r0 * d as usize * 2) as u64);
            self.block_linear(
                x_ptr,
                fc1_w,
                fc1_sc,
                fc1_bias,
                ptr(fc1buf),
                m,
                fc1_rows,
                d,
                0,
                null_f32(),
                null_c(),
                qbuf,
                sxbuf,
                what,
            )?;
            let (act_ptr, act_k) = if swiglu {
                chk(
                    unsafe { relay_swiglu(cptr(fc1buf), ptr(actbuf), m, h) },
                    "swiglu",
                )?;
                (cptr(actbuf), h)
            } else {
                chk(
                    unsafe { relay_gelu_inplace(ptr(fc1buf), m as i64 * h as i64) },
                    "gelu_inplace",
                )?;
                (cptr(fc1buf), h)
            };
            let res_ptr = off_c(cptr(hidden), (r0 * d as usize * 2) as u64);
            let out_ptr = off_mut(ptr(hidden), r0 * d as usize * 2);
            let gate = unsafe { mods.add(5 * d as usize) };
            self.block_linear(
                act_ptr, fc2_w, fc2_sc, fc2_bias, out_ptr, m, d, act_k, 2, gate, res_ptr, qbuf,
                sxbuf, what,
            )?;
            r0 += m as usize;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_block(
        &self,
        i: i32,
        blk_base: *const c_void,
        layout: &BlockLayout,
        mod_v: &DeviceBuffer,
        mod_t: &DeviceBuffer,
        vid: &DeviceBuffer,
        txt: &DeviceBuffer,
        win: &WindowDev,
        txt_len: i32,
        vr: usize,
        scratch: &DitScratch,
    ) -> Result<(), String> {
        let d = self.arch.dim;
        let heads = self.arch.heads;
        let dia = self.arch.depth - 1 == i;
        let bv = &layout.vid;
        let bt = if layout.shared {
            &layout.vid
        } else {
            &layout.txt
        };
        let mt_ptr: *const f32 = if layout.shared {
            ptr(mod_v).cast::<f32>()
        } else {
            ptr(mod_t).cast::<f32>()
        };
        let mv_ptr: *const f32 = ptr(mod_v).cast::<f32>();
        let plan = win.for_block(i);

        // Stage per-branch modulation (per block; no per-layer logging).
        let p = |off: u64| off_c(blk_base, off);
        chk(
            unsafe {
                seedvr2_stage_ada(
                    cptr(&scratch.emb6),
                    p(bv.attn_shift),
                    p(bv.attn_scale),
                    p(bv.attn_gate),
                    p(bv.mlp_shift),
                    p(bv.mlp_scale),
                    p(bv.mlp_gate),
                    ptr(mod_v).cast::<f32>(),
                    d,
                )
            },
            "stage_ada(vid)",
        )?;
        if !layout.shared {
            chk(
                unsafe {
                    seedvr2_stage_ada(
                        cptr(&scratch.emb6),
                        p(layout.txt.attn_shift),
                        p(layout.txt.attn_scale),
                        p(layout.txt.attn_gate),
                        p(layout.txt.mlp_shift),
                        p(layout.txt.mlp_scale),
                        p(layout.txt.mlp_gate),
                        ptr(mod_t).cast::<f32>(),
                        d,
                    )
                },
                "stage_ada(txt)",
            )?;
        }

        // Attention input norms.
        chk(
            unsafe {
                seedvr2_ada_norm(
                    cptr(vid),
                    cptr(&self.fixed.ones),
                    mv_ptr,
                    mv_ptr.add(d as usize),
                    ptr(&scratch.norm_v),
                    vr as i32,
                    d,
                    K_NORM_EPS,
                )
            },
            "ada_norm(vid_attn)",
        )?;
        if layout.last_vid_only {
            chk(
                unsafe {
                    relay_rms_norm_bf16(
                        cptr(txt),
                        cptr(&self.fixed.ones),
                        ptr(&scratch.norm_t),
                        txt_len,
                        d,
                        K_NORM_EPS,
                    )
                },
                "rms_norm(txt_attn)",
            )?;
        } else {
            chk(
                unsafe {
                    seedvr2_ada_norm(
                        cptr(txt),
                        cptr(&self.fixed.ones),
                        mt_ptr,
                        mt_ptr.add(d as usize),
                        ptr(&scratch.norm_t),
                        txt_len,
                        d,
                        K_NORM_EPS,
                    )
                },
                "ada_norm(txt_attn)",
            )?;
        }

        // QKV projections.
        self.block_linear(
            cptr(&scratch.norm_v),
            p(bv.qkv_w),
            p(bv.qkv_scale),
            null_c(),
            ptr(&scratch.qkv_v),
            vr as i32,
            3 * d,
            d,
            0,
            null_f32(),
            null_c(),
            &scratch.qbuf,
            &scratch.sxbuf,
            "qkv_v",
        )?;
        self.block_linear(
            cptr(&scratch.norm_t),
            p(bt.qkv_w),
            p(bt.qkv_scale),
            null_c(),
            ptr(&scratch.qkv_t),
            txt_len,
            3 * d,
            d,
            0,
            null_f32(),
            null_c(),
            &scratch.qbuf,
            &scratch.sxbuf,
            "qkv_t",
        )?;

        let rope_kind = match self.arch.rope_kind {
            RopeKind::MmLang3d => 0,
            RopeKind::Pixel3d => 1,
        };
        let nq_t_ptr = if layout.shared {
            p(bv.norm_q)
        } else {
            p(layout.txt.norm_q)
        };
        let nk_t_ptr = if layout.shared {
            p(bv.norm_k)
        } else {
            p(layout.txt.norm_k)
        };
        chk(
            unsafe {
                seedvr2_pack_qkv(
                    cptr(&scratch.qkv_v),
                    cptr(&scratch.qkv_t),
                    p(bv.norm_q),
                    p(bv.norm_k),
                    nq_t_ptr,
                    nk_t_ptr,
                    cptr(&self.fixed.freqs).cast::<f32>(),
                    cptr(&plan.row_meta),
                    ptr(&scratch.qkv_win),
                    plan.total_rows,
                    heads,
                    self.arch.rope_freqs_per_axis,
                    txt_len,
                    rope_kind,
                    K_NORM_EPS,
                )
            },
            "pack_window_qkv",
        )?;
        chk(
            unsafe {
                seedvr2_attn_packed(
                    cptr(&scratch.qkv_win),
                    ptr(&scratch.out_win),
                    cptr(&plan.row_seg).cast::<i32>(),
                    cptr(&plan.cu).cast::<i32>(),
                    plan.total_rows,
                    heads,
                )
            },
            "attn_packed",
        )?;
        chk(
            unsafe {
                seedvr2_unpack_vid(
                    cptr(&scratch.out_win),
                    ptr(&scratch.vid_attn),
                    cptr(&plan.scatter).cast::<i32>(),
                    plan.vid_rows,
                    d,
                )
            },
            "unpack_vid",
        )?;
        if !dia {
            chk(
                unsafe {
                    seedvr2_unpack_txt(
                        cptr(&scratch.out_win),
                        ptr(&scratch.txt_attn),
                        cptr(&plan.txt_off).cast::<i32>(),
                        txt_len,
                        plan.num_windows,
                        d,
                    )
                },
                "unpack_txt",
            )?;
        }

        // Attention projections with gate-add residual.
        let out_bias_v = p(bv.out_bias);
        self.block_linear(
            cptr(&scratch.vid_attn),
            p(bv.out_w),
            p(bv.out_scale),
            out_bias_v,
            ptr(vid),
            vr as i32,
            d,
            d,
            2,
            unsafe { mv_ptr.add(2 * d as usize) },
            cptr(vid),
            &scratch.qbuf,
            &scratch.sxbuf,
            "proj_out_v",
        )?;
        if !dia {
            self.block_linear(
                cptr(&scratch.txt_attn),
                p(bt.out_w),
                p(bt.out_scale),
                p(bt.out_bias),
                ptr(txt),
                txt_len,
                d,
                d,
                2,
                unsafe { mt_ptr.add(2 * d as usize) },
                cptr(txt),
                &scratch.qbuf,
                &scratch.sxbuf,
                "proj_out_t",
            )?;
        }

        // MLP (vid, then optional txt).
        chk(
            unsafe {
                seedvr2_ada_norm(
                    cptr(vid),
                    cptr(&self.fixed.ones),
                    mv_ptr.add(3 * d as usize),
                    mv_ptr.add(4 * d as usize),
                    ptr(&scratch.norm_v),
                    vr as i32,
                    d,
                    K_NORM_EPS,
                )
            },
            "ada_norm(vid_mlp)",
        )?;
        self.mlp_add(
            blk_base,
            bv,
            vid,
            vr,
            &scratch.norm_v,
            mv_ptr,
            &scratch.qbuf,
            &scratch.sxbuf,
            &scratch.fc1buf,
            &scratch.actbuf,
            scratch.chunk,
            "mlp_v",
        )?;
        if !dia {
            chk(
                unsafe {
                    seedvr2_ada_norm(
                        cptr(txt),
                        cptr(&self.fixed.ones),
                        mt_ptr.add(3 * d as usize),
                        mt_ptr.add(4 * d as usize),
                        ptr(&scratch.norm_t),
                        txt_len,
                        d,
                        K_NORM_EPS,
                    )
                },
                "ada_norm(txt_mlp)",
            )?;
            self.mlp_add(
                blk_base,
                bt,
                txt,
                txt_len as usize,
                &scratch.norm_t,
                mt_ptr,
                &scratch.qbuf,
                &scratch.sxbuf,
                &scratch.fc1buf,
                &scratch.actbuf,
                scratch.chunk,
                "mlp_t",
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x_cthw: &DeviceBuffer,
        cond_cthw: &DeviceBuffer,
        v_out: &DeviceBuffer,
        t_lat: i32,
        h_lat: i32,
        w_lat: i32,
        timestep: f32,
        win: &WindowDev,
    ) -> Result<(), String> {
        let d = self.arch.dim;
        let h = self.arch.mlp_hidden;
        let fc1_rows = self.arch.fc1_rows();
        let txt_len = self.arch.pos_txt_len;
        let vr = t_lat * (h_lat / 2) * (w_lat / 2);
        let total_rows = win.even.total_rows;
        let vr_u = vr as usize;
        let tl_u = txt_len as usize;

        // Input projection.
        let vid_patch = alloc_bf16_elems(vr_u * K_VID_IN_PATCH_COLS as usize, "vid_patch")?;
        chk(
            unsafe {
                seedvr2_patchify(
                    cptr(x_cthw).cast::<f32>(),
                    cptr(cond_cthw).cast::<f32>(),
                    ptr(&vid_patch),
                    t_lat,
                    h_lat,
                    w_lat,
                )
            },
            "patchify",
        )?;
        let vid = alloc_bf16_elems(vr_u * d as usize, "vid tokens")?;
        self.fixed_linear(
            cptr(&vid_patch),
            &self.fixed.vid_in_w,
            &self.fixed.vid_in_b,
            ptr(&vid),
            vr,
            d,
            K_VID_IN_PATCH_COLS,
            "vid_in",
        )?;
        drop(vid_patch);
        let txt = alloc_bf16_elems(tl_u * d as usize, "txt tokens")?;
        self.fixed_linear(
            cptr(&self.fixed.pos_cond),
            &self.fixed.txt_in_w,
            &self.fixed.txt_in_b,
            ptr(&txt),
            txt_len,
            d,
            K_TXT_IN_DIM,
            "txt_in",
        )?;

        // Timestep embedding: sinusoidal -> 3-line MLP with SiLU.
        let sin_f = sinusoidal_256(timestep);
        let sin_u16: Vec<u16> = sin_f.iter().map(|&v| bf16_u16(v)).collect();
        let sin_buf = upload_bytes(bytemuck::cast_slice(&sin_u16), "t_sin")?;
        let h1 = alloc_bf16_elems(d as usize, "emb h1")?;
        self.fixed_linear(
            cptr(&sin_buf),
            &self.fixed.emb_in_w,
            &self.fixed.emb_in_b,
            ptr(&h1),
            1,
            d,
            K_SINUSOIDAL_DIM,
            "emb_in",
        )?;
        chk(
            unsafe { relay_silu_inplace(ptr(&h1), d as i64) },
            "silu(h1)",
        )?;
        let h2 = alloc_bf16_elems(d as usize, "emb h2")?;
        self.fixed_linear(
            cptr(&h1),
            &self.fixed.emb_hid_w,
            &self.fixed.emb_hid_b,
            ptr(&h2),
            1,
            d,
            d,
            "emb_hid",
        )?;
        chk(
            unsafe { relay_silu_inplace(ptr(&h2), d as i64) },
            "silu(h2)",
        )?;
        drop(h1);
        drop(sin_buf);
        let emb6 = alloc_bf16_elems(6 * d as usize, "emb_6d")?;
        self.fixed_linear(
            cptr(&h2),
            &self.fixed.emb_out_w,
            &self.fixed.emb_out_b,
            ptr(&emb6),
            1,
            6 * d,
            d,
            "emb_out",
        )?;
        drop(h2);

        // Scratch buffers for all blocks in this forward.
        let chunk = 2048usize;
        let max_rows = vr_u.max(tl_u).max(chunk);
        let max_k = (d as usize).max(h as usize);
        let (qbuf, sxbuf) = if self.fmt == WeightFormat::Int8 {
            (
                alloc_bytes(max_rows * max_k, "act quant codes")?,
                alloc_f32_elems(max_rows, "act quant scales")?,
            )
        } else {
            (
                alloc_bytes(4, "qbuf dummy")?,
                alloc_bytes(4, "sxbuf dummy")?,
            )
        };
        let scratch = DitScratch {
            emb6,
            mod_v: alloc_f32_elems(6 * d as usize, "mod_v")?,
            mod_t: alloc_f32_elems(6 * d as usize, "mod_t")?,
            norm_v: alloc_bf16_elems(vr_u * d as usize, "norm_v")?,
            norm_t: alloc_bf16_elems(tl_u * d as usize, "norm_t")?,
            qkv_v: alloc_bf16_elems(vr_u * 3 * d as usize, "qkv_v")?,
            qkv_t: alloc_bf16_elems(tl_u * 3 * d as usize, "qkv_t")?,
            qkv_win: alloc_bf16_elems(total_rows as usize * 3 * d as usize, "qkv_win")?,
            out_win: alloc_bf16_elems(total_rows as usize * d as usize, "out_win")?,
            vid_attn: alloc_bf16_elems(vr_u * d as usize, "vid_attn")?,
            txt_attn: alloc_bf16_elems(tl_u * d as usize, "txt_attn")?,
            qbuf,
            sxbuf,
            fc1buf: alloc_bf16_elems(chunk * fc1_rows as usize, "mlp fc1")?,
            actbuf: alloc_bf16_elems(chunk * h as usize, "mlp act")?,
            vid_out_shift: alloc_f32_elems(d as usize, "vid_out_shift")?,
            vid_out_scale: alloc_f32_elems(d as usize, "vid_out_scale")?,
            chunk,
        };

        // Blocks.
        let depth = self.arch.depth;
        for i in 0..depth {
            let layout = &self.layouts[i as usize];
            let blk_buf: &DeviceBuffer = if (i as usize) < self.resident.len() {
                &self.resident[i as usize]
            } else {
                let slot = (i as usize - self.resident.len()) % self.ring.len();
                load_block_into(
                    &self.st,
                    &self.arch,
                    self.fmt,
                    self.on_the_fly_flag(),
                    i,
                    layout,
                    &self.ring[slot],
                    self.temp.as_ref(),
                )?;
                &self.ring[slot]
            };
            self.run_block(
                i,
                cptr(blk_buf),
                layout,
                &scratch.mod_v,
                &scratch.mod_t,
                &vid,
                &txt,
                win,
                txt_len,
                vr_u,
                &scratch,
            )?;
        }

        // Output head.
        let vid_out_tok = alloc_bf16_elems(vr_u * K_VID_OUT_PATCH_ROWS as usize, "vid_out_tok")?;
        if self.arch.has_vid_out_norm {
            chk(
                unsafe {
                    seedvr2_stage_vid_out_ada(
                        cptr(&scratch.emb6),
                        cptr(self.fixed.vid_out_shift.as_ref().unwrap()),
                        cptr(self.fixed.vid_out_scale.as_ref().unwrap()),
                        ptr(&scratch.vid_out_shift).cast::<f32>(),
                        ptr(&scratch.vid_out_scale).cast::<f32>(),
                        d,
                    )
                },
                "stage_vid_out_ada",
            )?;
            chk(
                unsafe {
                    seedvr2_ada_norm(
                        cptr(&vid),
                        cptr(self.fixed.vid_out_norm.as_ref().unwrap()),
                        ptr(&scratch.vid_out_shift).cast::<f32>(),
                        ptr(&scratch.vid_out_scale).cast::<f32>(),
                        ptr(&scratch.norm_v),
                        vr,
                        d,
                        K_NORM_EPS,
                    )
                },
                "ada_norm(vid_out)",
            )?;
            self.fixed_linear(
                cptr(&scratch.norm_v),
                &self.fixed.vid_out_w,
                &self.fixed.vid_out_b,
                ptr(&vid_out_tok),
                vr,
                K_VID_OUT_PATCH_ROWS,
                d,
                "vid_out",
            )?;
        } else {
            self.fixed_linear(
                cptr(&vid),
                &self.fixed.vid_out_w,
                &self.fixed.vid_out_b,
                ptr(&vid_out_tok),
                vr,
                K_VID_OUT_PATCH_ROWS,
                d,
                "vid_out",
            )?;
        }
        chk(
            unsafe {
                seedvr2_unpatchify(
                    cptr(&vid_out_tok),
                    ptr(v_out).cast::<f32>(),
                    t_lat,
                    h_lat,
                    w_lat,
                )
            },
            "unpatchify",
        )?;
        drop(scratch);
        Ok(())
    }

    fn on_the_fly_flag(&self) -> bool {
        self.temp.is_some()
    }
}

struct DitScratch {
    emb6: DeviceBuffer,
    mod_v: DeviceBuffer,
    mod_t: DeviceBuffer,
    norm_v: DeviceBuffer,
    norm_t: DeviceBuffer,
    qkv_v: DeviceBuffer,
    qkv_t: DeviceBuffer,
    qkv_win: DeviceBuffer,
    out_win: DeviceBuffer,
    vid_attn: DeviceBuffer,
    txt_attn: DeviceBuffer,
    qbuf: DeviceBuffer,
    sxbuf: DeviceBuffer,
    fc1buf: DeviceBuffer,
    actbuf: DeviceBuffer,
    vid_out_shift: DeviceBuffer,
    vid_out_scale: DeviceBuffer,
    chunk: usize,
}

// ---------------------------------------------------------------------------
// EMA VAE runtime
// ---------------------------------------------------------------------------
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FeatDims {
    pub f: i32,
    pub h: i32,
    pub w: i32,
    pub c: i32,
}

struct Feat {
    buf: DeviceBuffer,
    dims: FeatDims,
}

impl Feat {
    fn new(dims: FeatDims, what: &str) -> Result<Self, String> {
        let elems = (dims.f.max(0) as usize)
            .saturating_mul(dims.h.max(0) as usize)
            .saturating_mul(dims.w.max(0) as usize)
            .saturating_mul(dims.c.max(0) as usize);
        Ok(Self {
            buf: alloc_bf16_elems(elems, what)?,
            dims,
        })
    }
}

// ---------------------------------------------------------------------------
// VAE host shape flow (shared by runtime forward and offline shape tests)
// ---------------------------------------------------------------------------
pub(crate) fn check_norm_dims(channels: i32, dims: FeatDims, what: &str) -> Result<(), String> {
    if channels != dims.c {
        return Err(format!(
            "seedvr2 {what}: group norm channels {} != feature channels {}",
            channels, dims.c
        ));
    }
    if channels <= 0 || channels % K_VAE_GROUPS != 0 {
        return Err(format!(
            "seedvr2 {what}: group norm channels {channels} not divisible by {K_VAE_GROUPS}"
        ));
    }
    Ok(())
}

/// Validate a conv's input channel count against the current feature channels.
pub(crate) fn check_conv_input(
    conv: &VaeConvDims,
    dims: FeatDims,
    what: &str,
) -> Result<(), String> {
    if conv.c_in != dims.c {
        return Err(format!(
            "seedvr2 {what}: conv c_in {} != feature channels {}",
            conv.c_in, dims.c
        ));
    }
    Ok(())
}

/// Validate a 1x1x1 linear conv and propagate its output channel count.
pub(crate) fn linear_out_dims(
    conv: &VaeConvDims,
    dims: FeatDims,
    what: &str,
) -> Result<FeatDims, String> {
    check_conv_input(conv, dims, what)?;
    if !conv.is_1x1() {
        return Err(format!(
            "seedvr2 {what}: expected 1x1x1 linear conv, got {}x{}x{}",
            conv.kt, conv.kh, conv.kw
        ));
    }
    Ok(FeatDims {
        f: dims.f,
        h: dims.h,
        w: dims.w,
        c: conv.c_out,
    })
}

/// Validate a causal 3D conv input and propagate channels/frames/spatial dims.
pub(crate) fn conv_out_dims(
    conv: &VaeConvDims,
    dims: FeatDims,
    stride_t: i32,
    stride_s: i32,
    state: MemState,
    what: &str,
) -> Result<FeatDims, String> {
    check_conv_input(conv, dims, what)?;
    let is_1x1 = conv.is_1x1();
    if !is_1x1 && !(conv.kh == 3 && conv.kw == 3 && (conv.kt == 1 || conv.kt == 3)) {
        return Err(format!(
            "seedvr2 {what}: unsupported conv kernel {}x{}x{}",
            conv.kt, conv.kh, conv.kw
        ));
    }
    if is_1x1 && (stride_t != 1 || stride_s != 1) {
        return Err(format!("seedvr2 {what}: 1x1 conv with unsupported stride"));
    }
    let frames_out = causal_conv_out_frames(dims.f, conv.kt, stride_t, state);
    let h_out = if stride_s == 1 {
        dims.h
    } else {
        dims.h / stride_s
    };
    let w_out = if stride_s == 1 {
        dims.w
    } else {
        dims.w / stride_s
    };
    if frames_out <= 0 || h_out <= 0 || w_out <= 0 {
        return Err(format!(
            "seedvr2 {what}: feature dimensions collapsed to {}x{}x{}x{}",
            frames_out, h_out, w_out, conv.c_out
        ));
    }
    Ok(FeatDims {
        f: frames_out,
        h: h_out,
        w: w_out,
        c: conv.c_out,
    })
}

pub(crate) struct ResnetDimsFlow {
    pub conv1_out: FeatDims,
    pub conv2_out: FeatDims,
}

/// Propagate a VAE resnet's feature channels through norm1 -> conv1 -> norm2 ->
/// conv2 (plus the optional 1x1 shortcut), rejecting stale feature channels.
pub(crate) fn resnet_dims_flow(
    r: &VaeResnetDims,
    x: FeatDims,
    state: MemState,
    what: &str,
) -> Result<ResnetDimsFlow, String> {
    check_norm_dims(r.norm1_c, x, &format!("{what}.norm1"))?;
    let conv1_out = conv_out_dims(&r.conv1, x, 1, 1, state, &format!("{what}.conv1"))?;
    check_norm_dims(r.norm2_c, conv1_out, &format!("{what}.norm2"))?;
    let conv2_out = conv_out_dims(&r.conv2, conv1_out, 1, 1, state, &format!("{what}.conv2"))?;
    if let Some(sc) = &r.shortcut {
        let sc_out = linear_out_dims(sc, x, &format!("{what}.shortcut"))?;
        if sc_out != conv2_out {
            return Err(format!(
                "seedvr2 {what}: shortcut output ({},{},{},{}) != conv2 output ({},{},{},{})",
                sc_out.f,
                sc_out.h,
                sc_out.w,
                sc_out.c,
                conv2_out.f,
                conv2_out.h,
                conv2_out.w,
                conv2_out.c
            ));
        }
    } else if conv2_out != x {
        return Err(format!(
            "seedvr2 {what}: residual feature ({},{},{},{}) != conv2 output ({},{},{},{})",
            x.f, x.h, x.w, x.c, conv2_out.f, conv2_out.h, conv2_out.w, conv2_out.c
        ));
    }
    Ok(ResnetDimsFlow {
        conv1_out,
        conv2_out,
    })
}

pub(crate) fn resnet_forward_dims(
    r: &VaeResnetDims,
    x: FeatDims,
    state: MemState,
    what: &str,
) -> Result<FeatDims, String> {
    Ok(resnet_dims_flow(r, x, state, what)?.conv2_out)
}

/// Validate the mid-block spatial attention projections and residual shape.
pub(crate) fn mid_attn_dims_flow(
    a: &VaeMidAttnDims,
    x: FeatDims,
    what: &str,
) -> Result<FeatDims, String> {
    check_norm_dims(a.norm_c, x, &format!("{what}.norm"))?;
    if x.c > 512 {
        return Err(format!(
            "seedvr2 {what}: mid attention channels {} exceed kernel capacity 512",
            x.c
        ));
    }
    for (name, conv) in [("q", &a.to_q), ("k", &a.to_k), ("v", &a.to_v)] {
        let out = linear_out_dims(conv, x, &format!("{what}.{name}"))?;
        if out != x {
            return Err(format!(
                "seedvr2 {what}.{name}: projection output ({},{},{},{}) != feature shape ({},{},{},{})",
                out.f, out.h, out.w, out.c, x.f, x.h, x.w, x.c
            ));
        }
    }
    let out = linear_out_dims(&a.to_out, x, &format!("{what}.out"))?;
    if out != x {
        return Err(format!(
            "seedvr2 {what}.out: output ({},{},{},{}) != residual feature shape ({},{},{},{})",
            out.f, out.h, out.w, out.c, x.f, x.h, x.w, x.c
        ));
    }
    Ok(out)
}

pub(crate) fn mid_forward_dims(
    m: &VaeMidDims,
    x: FeatDims,
    state: MemState,
    what: &str,
) -> Result<FeatDims, String> {
    let a = resnet_forward_dims(&m.resnet0, x, state, &format!("{what}.r0"))?;
    let b = mid_attn_dims_flow(&m.attn, a, &format!("{what}.attn"))?;
    resnet_forward_dims(&m.resnet1, b, state, &format!("{what}.r1"))
}

pub(crate) struct UpsampleDimsFlow {
    pub shuffled: FeatDims,
    pub out: FeatDims,
}

/// Validate a decoder pixel-shuffle upsampler (1x1 upscale_conv -> 3D pixel
/// shuffle -> 3x3 conv) and propagate its spatial/channel dimensions.
#[allow(clippy::too_many_arguments)]
pub(crate) fn upsample_dims_flow(
    up: &VaeConvDims,
    conv: &VaeConvDims,
    cur: FeatDims,
    tr: i32,
    drop_head: bool,
    state: MemState,
    what: &str,
) -> Result<UpsampleDimsFlow, String> {
    if tr != 1 && tr != 2 {
        return Err(format!(
            "seedvr2 {what}: unsupported temporal upsample factor {tr}"
        ));
    }
    let up_out = linear_out_dims(up, cur, &format!("{what}.upscale"))?;
    let sub = 4 * tr;
    if up_out.c <= 0 || up_out.c % sub != 0 {
        return Err(format!(
            "seedvr2 {what}.upscale: output channels {} not divisible by 4*tr ({sub})",
            up_out.c
        ));
    }
    let c_out = up_out.c / sub;
    let next_f = cur.f * tr - if tr == 2 && drop_head { 1 } else { 0 };
    if next_f <= 0 {
        return Err(format!(
            "seedvr2 {what}.upscale: temporal upsample produced {next_f} frames"
        ));
    }
    let shuffled = FeatDims {
        f: next_f,
        h: cur.h * 2,
        w: cur.w * 2,
        c: c_out,
    };
    let out = conv_out_dims(conv, shuffled, 1, 1, state, &format!("{what}.conv"))?;
    Ok(UpsampleDimsFlow { shuffled, out })
}

/// Walk the full EMA VAE encoder channel/spatial/temporal shape flow. This is
/// the host-side counterpart of `run_encoder_slice` and shares its per-layer
/// dimension checkers.
pub(crate) fn encoder_forward_dims(
    enc: &VaeEncoderDims,
    x: FeatDims,
    state: MemState,
) -> Result<FeatDims, String> {
    let mut cur = conv_out_dims(&enc.conv_in, x, 1, 1, state, "enc.conv_in")?;
    for (bi, blk) in enc.down.iter().enumerate() {
        cur = resnet_forward_dims(&blk.resnets[0], cur, state, &format!("enc.down{bi}.r0"))?;
        cur = resnet_forward_dims(&blk.resnets[1], cur, state, &format!("enc.down{bi}.r1"))?;
        if blk.has_downsample {
            let ds = blk
                .downsample
                .as_ref()
                .ok_or_else(|| format!("seedvr2 enc.down{bi}: missing downsample conv weights"))?;
            let st_t = if blk.temporal_down { 2 } else { 1 };
            cur = conv_out_dims(ds, cur, st_t, 2, state, &format!("enc.down{bi}.downsample"))?;
        } else if blk.downsample.is_some() {
            return Err(format!(
                "seedvr2 enc.down{bi}: unexpected downsample conv weights"
            ));
        }
    }
    cur = mid_forward_dims(&enc.mid, cur, state, "enc.mid")?;
    check_norm_dims(enc.norm_out_c, cur, "enc.norm_out")?;
    cur = conv_out_dims(&enc.conv_out, cur, 1, 1, state, "enc.conv_out")?;
    if cur.c != 2 * K_LATENT_CHANNELS {
        return Err(format!(
            "seedvr2 enc.conv_out: expected {} output channels for split latent, got {}",
            2 * K_LATENT_CHANNELS,
            cur.c
        ));
    }
    Ok(cur)
}

/// Walk the full EMA VAE decoder channel/spatial/temporal shape flow. This is
/// the host-side counterpart of `run_decoder_slice`.
pub(crate) fn decoder_forward_dims(
    dec: &VaeDecoderDims,
    z: FeatDims,
    state: MemState,
) -> Result<FeatDims, String> {
    let mut cur = conv_out_dims(&dec.conv_in, z, 1, 1, state, "dec.conv_in")?;
    cur = mid_forward_dims(&dec.mid, cur, state, "dec.mid")?;
    for (bi, blk) in dec.up.iter().enumerate() {
        for (ri, r) in blk.resnets.iter().enumerate() {
            cur = resnet_forward_dims(r, cur, state, &format!("dec.up{bi}.r{ri}"))?;
        }
        if blk.has_upsample {
            let up = blk
                .upscale_conv
                .as_ref()
                .ok_or_else(|| format!("seedvr2 dec.up{bi}: missing upscale_conv weights"))?;
            let conv = blk
                .conv
                .as_ref()
                .ok_or_else(|| format!("seedvr2 dec.up{bi}: missing upsample conv weights"))?;
            let tr = if blk.temporal_up { 2 } else { 1 };
            let drop_head = blk.temporal_up && state != MemState::Active;
            cur = upsample_dims_flow(up, conv, cur, tr, drop_head, state, &format!("dec.up{bi}"))?
                .out;
        } else if blk.upscale_conv.is_some() || blk.conv.is_some() {
            return Err(format!(
                "seedvr2 dec.up{bi}: unexpected upsample conv weights"
            ));
        }
    }
    check_norm_dims(dec.norm_out_c, cur, "dec.norm_out")?;
    cur = conv_out_dims(&dec.conv_out, cur, 1, 1, state, "dec.conv_out")?;
    if cur.c != 3 {
        return Err(format!(
            "seedvr2 dec.conv_out: expected 3 output channels, got {}",
            cur.c
        ));
    }
    Ok(cur)
}

struct CausalCache {
    slots: Vec<Option<DeviceBuffer>>,
    cursor: usize,
    save: bool,
}

impl CausalCache {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            cursor: 0,
            save: true,
        }
    }
    fn begin_slice(&mut self) {
        self.cursor = 0;
    }
    fn next_slot(
        &mut self,
        use_cache: bool,
        bytes: usize,
        what: &str,
    ) -> Result<Option<usize>, String> {
        if !use_cache {
            return Ok(None);
        }
        let idx = self.cursor;
        self.cursor += 1;
        if idx >= self.slots.len() {
            self.slots.resize_with(idx + 1, || None);
        }
        if self.slots[idx].is_none() {
            self.slots[idx] = Some(alloc_bytes(bytes, what)?);
        } else if self.slots[idx].as_ref().unwrap().bytes < bytes {
            return Err(format!(
                "seedvr2: causal cache slot {idx} too small ({} < {bytes})",
                self.slots[idx].as_ref().unwrap().bytes
            ));
        }
        Ok(Some(idx))
    }
}

fn run_group_norm(x: &Feat, norm: &VaeNormW, silu: bool, what: &str) -> Result<Feat, String> {
    check_norm_dims(norm.channels, x.dims, what)?;
    let out = Feat::new(x.dims, what)?;
    let hw = x.dims.h * x.dims.w;
    chk(
        unsafe {
            seedvr2_group_norm(
                cptr(&x.buf),
                cptr(&norm.w).cast::<f32>(),
                cptr(&norm.b).cast::<f32>(),
                ptr(&out.buf),
                x.dims.f,
                hw,
                x.dims.c,
                K_VAE_GROUPS,
                K_VAE_NORM_EPS,
                silu as i32,
            )
        },
        what,
    )?;
    Ok(out)
}

fn run_linear1x1(
    conv: &VaeConvW,
    x: &Feat,
    residual: Option<&DeviceBuffer>,
    what: &str,
) -> Result<Feat, String> {
    let out_dims = linear_out_dims(&conv.dims(), x.dims, what)?;
    let rows = out_dims.f * out_dims.h * out_dims.w;
    let out = alloc_bf16_elems(rows as usize * out_dims.c as usize, what)?;
    let mode = if residual.is_some() { 1 } else { 0 };
    chk(
        unsafe {
            relay_gemm_bf16(
                cptr(&x.buf),
                cptr(&conv.w),
                null_c(),
                cptr(&conv.b),
                ptr(&out),
                rows,
                conv.c_out,
                conv.c_in,
                mode,
                null_c(),
                residual.map(cptr).unwrap_or(null_c()),
            )
        },
        what,
    )?;
    Ok(Feat {
        buf: out,
        dims: out_dims,
    })
}

fn run_mid_attn(attn: &VaeMidAttnW, x: &Feat, what: &str) -> Result<Feat, String> {
    let out_dims = mid_attn_dims_flow(&attn.dims(), x.dims, what)?;
    let normed = run_group_norm(x, &attn.group_norm, false, &format!("{what}.norm"))?;
    let q = run_linear1x1(&attn.to_q, &normed, None, &format!("{what}.q"))?;
    let k = run_linear1x1(&attn.to_k, &normed, None, &format!("{what}.k"))?;
    let v = run_linear1x1(&attn.to_v, &normed, None, &format!("{what}.v"))?;
    drop(normed);
    let hw = x.dims.h * x.dims.w;
    let ctx = Feat::new(x.dims, &format!("{what}.ctx"))?;
    chk(
        unsafe {
            seedvr2_mid_attn(
                cptr(&q.buf),
                cptr(&k.buf),
                cptr(&v.buf),
                ptr(&ctx.buf),
                x.dims.f,
                hw,
                x.dims.c,
            )
        },
        what,
    )?;
    drop(q);
    drop(k);
    drop(v);
    let out = run_linear1x1(&attn.to_out, &ctx, Some(&x.buf), &format!("{what}.out"))?;
    drop(ctx);
    if out.dims != out_dims {
        return Err(format!(
            "seedvr2 {what}: internal attention output shape {:?} != planned {:?}",
            out.dims, out_dims
        ));
    }
    Ok(out)
}

fn run_vae_mid(
    mid: &VaeMidW,
    x: Feat,
    state: MemState,
    cache: &mut CausalCache,
    what: &str,
) -> Result<Feat, String> {
    let expected = mid_forward_dims(&mid.dims(), x.dims, state, what)?;
    let a = run_resnet(&mid.resnet0, x, state, cache, &format!("{what}.r0"))?;
    let b = run_mid_attn(&mid.attn, &a, &format!("{what}.attn"))?;
    drop(a);
    let out = run_resnet(&mid.resnet1, b, state, cache, &format!("{what}.r1"))?;
    if out.dims != expected {
        return Err(format!(
            "seedvr2 {what}: internal mid output shape {:?} != planned {:?}",
            out.dims, expected
        ));
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run_causal_conv(
    conv: &VaeConvW,
    x: *const c_void,
    dims: FeatDims,
    stride_t: i32,
    stride_s: i32,
    pad_s: i32,
    state: MemState,
    cache: &mut CausalCache,
    residual: Option<*const c_void>,
    what: &str,
) -> Result<Feat, String> {
    let out_dims = conv_out_dims(&conv.dims(), dims, stride_t, stride_s, state, what)?;
    if conv.kt == 1 && conv.kh == 1 && conv.kw == 1 {
        let out = Feat::new(out_dims, what)?;
        let rows = dims.f * dims.h * dims.w;
        let mode = if residual.is_some() { 1 } else { 0 };
        chk(
            unsafe {
                relay_gemm_bf16(
                    x,
                    cptr(&conv.w),
                    null_c(),
                    cptr(&conv.b),
                    ptr(&out.buf),
                    rows,
                    conv.c_out,
                    conv.c_in,
                    mode,
                    null_c(),
                    residual.unwrap_or(null_c()),
                )
            },
            what,
        )?;
        return Ok(out);
    }
    let cache_sz = conv.kt - stride_t;
    let use_cache = cache_sz > 0 && state != MemState::Disabled;
    let has_prev = state == MemState::Active && cache_sz > 0;
    let pad_t = if conv.kt == 1 {
        0
    } else if has_prev {
        cache_sz
    } else {
        2
    };
    let frames_out = out_dims.f;
    let h_out = out_dims.h;
    let w_out = out_dims.w;
    let hw_out = (h_out as i64) * (w_out as i64);
    let rows_out = (frames_out as i64) * hw_out;
    let frame_elems = (dims.h as i64) * (dims.w as i64) * (conv.c_in as i64);
    let cache_bytes = (cache_sz.max(0) as usize) * (frame_elems as usize) * 2;
    let slot_idx = cache.next_slot(use_cache, cache_bytes, what)?;
    let cache_ptr = slot_idx
        .and_then(|i| cache.slots[i].as_ref())
        .map(|b| cptr(b))
        .unwrap_or(null_c());
    let t1_collapse = dims.f == 1
        && state == MemState::Disabled
        && conv.kt == 3
        && stride_t == 1
        && !conv.im2col_layout;
    let collapsed = if t1_collapse {
        let elems = (conv.c_out as usize) * 9 * (conv.c_in as usize);
        let b = alloc_bf16_elems(elems, "conv t1 collapsed weights")?;
        chk(
            unsafe { seedvr2_collapse_t1(cptr(&conv.w), ptr(&b), conv.c_out, conv.c_in) },
            "collapse_t1",
        )?;
        Some(b)
    } else {
        None
    };
    let eff_w = collapsed.as_ref().unwrap_or(&conv.w);
    let eff_kt = if t1_collapse { 1 } else { conv.kt };
    let eff_pad_t = if t1_collapse { 0 } else { pad_t };
    let eff_rep = if !t1_collapse && !has_prev && conv.kt == 3 {
        1
    } else {
        0
    };
    let k_cols = eff_kt * 9 * conv.c_in;
    let out = Feat::new(out_dims, what)?;
    if rows_out > 0 {
        const COL_CAP_BYTES: usize = 256 << 20;
        let max_rows_cap = (COL_CAP_BYTES / (k_cols as usize * 2)).max(1);
        let chunk_rows = max_rows_cap.min(rows_out as usize).max(1);
        let col = alloc_bytes(chunk_rows * k_cols as usize * 2, "conv im2col")?;
        let mode = if residual.is_some() { 1 } else { 0 };
        let c_len = if has_prev { cache_sz } else { 0 };
        let mut r0 = 0usize;
        while r0 < rows_out as usize {
            let cnt = chunk_rows.min(rows_out as usize - r0);
            chk(
                unsafe {
                    seedvr2_im2col_3d(
                        x,
                        cache_ptr,
                        ptr(&col),
                        r0 as i32,
                        cnt as i32,
                        dims.f,
                        c_len,
                        dims.h,
                        dims.w,
                        conv.c_in,
                        eff_kt,
                        stride_t,
                        eff_pad_t,
                        eff_rep,
                        stride_s,
                        pad_s,
                        h_out,
                        w_out,
                    )
                },
                "im2col_3d",
            )?;
            let out_off = r0 * conv.c_out as usize * 2;
            let out_ptr = off_mut(ptr(&out.buf), out_off);
            let res_ptr = residual.map(|r| off_mut(r as *mut c_void, out_off) as *const c_void);
            chk(
                unsafe {
                    relay_gemm_bf16(
                        cptr(&col),
                        cptr(eff_w),
                        null_c(),
                        cptr(&conv.b),
                        out_ptr,
                        cnt as i32,
                        conv.c_out,
                        k_cols,
                        mode,
                        null_c(),
                        res_ptr.unwrap_or(null_c()),
                    )
                },
                what,
            )?;
            r0 += cnt;
        }
    }
    drop(collapsed);
    if use_cache && cache.save {
        if let Some(i) = slot_idx {
            let tmp = alloc_bytes(cache_bytes, "cache update")?;
            let slot_ptr = cache.slots[i].as_ref().unwrap().ptr;
            chk(
                unsafe {
                    seedvr2_cache_update(
                        ptr(&tmp),
                        slot_ptr.cast_const(),
                        x,
                        dims.f,
                        cache_sz,
                        frame_elems,
                        if has_prev { 1 } else { 0 },
                    )
                },
                "cache_update",
            )?;
            chk(
                unsafe { relay_copy_bytes(slot_ptr, cptr(&tmp), cache_bytes as i64) },
                "cache_copy",
            )?;
        }
    }
    Ok(out)
}

fn run_resnet(
    r: &VaeResnetW,
    x: Feat,
    state: MemState,
    cache: &mut CausalCache,
    what: &str,
) -> Result<Feat, String> {
    let dims = x.dims;
    let flow = resnet_dims_flow(&r.dims(), dims, state, what)?;
    let shortcut = match (&r.shortcut, r.has_shortcut) {
        (Some(sc), _) => Some(run_linear1x1(sc, &x, None, &format!("{what}.shortcut"))?),
        (None, false) => None,
        (None, true) => {
            return Err(format!(
                "seedvr2 {what}: has_shortcut set without shortcut weights"
            ))
        }
    };
    let norm1 = run_group_norm(&x, &r.norm1, true, &format!("{what}.norm1"))?;
    let h2 = run_causal_conv(
        &r.conv1,
        cptr(&norm1.buf),
        dims,
        1,
        1,
        1,
        state,
        cache,
        None,
        &format!("{what}.conv1"),
    )?;
    drop(norm1);
    if h2.dims != flow.conv1_out {
        return Err(format!(
            "seedvr2 {what}.conv1: output shape {:?} != planned {:?}",
            h2.dims, flow.conv1_out
        ));
    }
    let norm2 = run_group_norm(&h2, &r.norm2, true, &format!("{what}.norm2"))?;
    drop(h2);
    let res_ptr = if let Some(s) = &shortcut {
        cptr(&s.buf)
    } else {
        cptr(&x.buf)
    };
    let out = run_causal_conv(
        &r.conv2,
        cptr(&norm2.buf),
        norm2.dims,
        1,
        1,
        1,
        state,
        cache,
        Some(res_ptr),
        &format!("{what}.conv2"),
    )?;
    drop(norm2);
    drop(shortcut);
    drop(x);
    if out.dims != flow.conv2_out {
        return Err(format!(
            "seedvr2 {what}.conv2: output shape {:?} != planned {:?}",
            out.dims, flow.conv2_out
        ));
    }
    Ok(out)
}

fn run_encoder_slice(
    enc: &VaeEncoderW,
    slice_u8: &[u8],
    f_real: i32,
    f_pad_slice: i32,
    tile_h: i32,
    tile_w: i32,
    state: MemState,
    cache: &mut CausalCache,
) -> Result<Vec<f32>, String> {
    let u8_bytes = f_real as usize * tile_h as usize * tile_w as usize * 3;
    if slice_u8.len() < u8_bytes {
        return Err("seedvr2: encoder slice buffer too small".into());
    }
    let u8_dev = upload_bytes(&slice_u8[..u8_bytes], "encode slice rgb")?;
    let x_dims = FeatDims {
        f: f_pad_slice,
        h: tile_h,
        w: tile_w,
        c: 3,
    };
    let expected_out = encoder_forward_dims(&enc.dims(), x_dims, state)?;
    let x_rgb = Feat {
        buf: alloc_bf16_elems(
            f_pad_slice as usize * tile_h as usize * tile_w as usize * 3,
            "encode rgb pad",
        )?,
        dims: x_dims,
    };
    chk(
        unsafe {
            seedvr2_rgb_u8_to_bf16_pad(
                cptr(&u8_dev),
                ptr(&x_rgb.buf),
                f_real,
                tile_h,
                tile_w,
                f_pad_slice,
                tile_h,
                tile_w,
            )
        },
        "rgb_u8_to_bf16_pad",
    )?;
    drop(u8_dev);
    let mut cur = run_causal_conv(
        &enc.conv_in,
        cptr(&x_rgb.buf),
        x_rgb.dims,
        1,
        1,
        1,
        state,
        cache,
        None,
        "enc.conv_in",
    )?;
    drop(x_rgb);
    for (bi, blk) in enc.down.iter().enumerate() {
        cur = run_resnet(
            &blk.resnets[0],
            cur,
            state,
            cache,
            &format!("enc.down{bi}.r0"),
        )?;
        cur = run_resnet(
            &blk.resnets[1],
            cur,
            state,
            cache,
            &format!("enc.down{bi}.r1"),
        )?;
        if blk.has_downsample {
            let st_t = if blk.temporal_down { 2 } else { 1 };
            let ds = blk
                .downsample
                .as_ref()
                .ok_or_else(|| format!("seedvr2 enc.down{bi}: missing downsample conv weights"))?;
            let next = run_causal_conv(
                ds,
                cptr(&cur.buf),
                cur.dims,
                st_t,
                2,
                0,
                state,
                cache,
                None,
                &format!("enc.down{bi}.downsample"),
            )?;
            drop(cur);
            cur = next;
        }
    }
    cur = run_vae_mid(&enc.mid, cur, state, cache, "enc.mid")?;
    let norm = run_group_norm(&cur, &enc.norm_out, true, "enc.norm_out")?;
    drop(cur);
    let out = run_causal_conv(
        &enc.conv_out,
        cptr(&norm.buf),
        norm.dims,
        1,
        1,
        1,
        state,
        cache,
        None,
        "enc.conv_out",
    )?;
    drop(norm);
    if out.dims != expected_out {
        return Err(format!(
            "seedvr2 enc.conv_out: output shape {:?} != planned {:?}",
            out.dims, expected_out
        ));
    }
    let lat_elems = 16usize * out.dims.f as usize * out.dims.h as usize * out.dims.w as usize;
    let lat = alloc_f32_elems(lat_elems, "encode latent")?;
    chk(
        unsafe {
            seedvr2_split_latent(
                cptr(&out.buf),
                ptr(&lat).cast::<f32>(),
                out.dims.f,
                out.dims.h,
                out.dims.w,
                K_VAE_SCALE,
            )
        },
        "split_latent",
    )?;
    let mut host = vec![0f32; lat_elems];
    lat.download(&mut host)
        .map_err(|e| format!("SeedVR2 download latent: {e}"))?;
    Ok(host)
}

#[allow(clippy::too_many_arguments)]
fn encode_tile(
    enc: &VaeEncoderW,
    rgb: &[u8],
    src_h: i32,
    src_w: i32,
    y0: i32,
    x0: i32,
    t_in: i32,
    tile_h: i32,
    tile_w: i32,
    t_pad: i32,
    slice_lat: i32,
) -> Result<Vec<f32>, String> {
    let t_lat_total = (t_pad - 1) / 4 + 1;
    let h_lat = tile_h / 8;
    let w_lat = tile_w / 8;
    let hw_l = (h_lat * w_lat) as usize;
    let mut lat_out = vec![0f32; 16 * t_lat_total as usize * hw_l];
    let slices = encode_slice_plan(t_pad, slice_lat);
    let mut cache = CausalCache::new();
    for (si, sl) in slices.iter().enumerate() {
        cache.begin_slice();
        cache.save = si + 1 < slices.len();
        let f_real = 1.max((t_in - sl.f_start).min(sl.f_count));
        let mut tile_u8 = vec![0u8; f_real as usize * tile_h as usize * tile_w as usize * 3];
        let copy_w = tile_w.min(src_w - x0);
        if copy_w > 0 {
            for fi in 0..f_real {
                let src_f = (sl.f_start + fi).min(t_in - 1);
                for y in 0..tile_h {
                    let gy = y0 + y;
                    if gy >= src_h {
                        break;
                    }
                    let src_off = (((src_f as usize) * src_h as usize + gy as usize)
                        * src_w as usize
                        + x0 as usize)
                        * 3;
                    let dst_off =
                        ((fi as usize * tile_h as usize + y as usize) * tile_w as usize) * 3;
                    let n = copy_w as usize * 3;
                    tile_u8[dst_off..dst_off + n].copy_from_slice(&rgb[src_off..src_off + n]);
                }
            }
        }
        let slice_lat_host = run_encoder_slice(
            enc, &tile_u8, f_real, sl.f_count, tile_h, tile_w, sl.state, &mut cache,
        )?;
        let l_cnt = sl.lat_count as usize;
        for ch in 0..16usize {
            let s_off = ch * l_cnt * hw_l;
            let d_off = (ch * t_lat_total as usize + sl.lat_start as usize) * hw_l;
            lat_out[d_off..d_off + l_cnt * hw_l]
                .copy_from_slice(&slice_lat_host[s_off..s_off + l_cnt * hw_l]);
        }
    }
    Ok(lat_out)
}

fn encode_vae(
    enc: &VaeEncoderW,
    rgb: &[u8],
    t_in: i32,
    h_in: i32,
    w_in: i32,
    tile_px: i32,
    tile_overlap: i32,
    usable: u64,
) -> Result<Vec<f32>, String> {
    let (h_pad, w_pad) = pad_spatial_dims(h_in, w_in, 16);
    let t_pad = pad_temporal_frames(t_in);
    let t_lat = (t_pad - 1) / 4 + 1;
    let h_lat = h_pad / 8;
    let w_lat = w_pad / 8;
    let (tiles, slice_lat) = pick_encode_tiles(h_pad, w_pad, t_pad, tile_px, tile_overlap, usable);
    if tiles.len() <= 1 {
        return encode_tile(
            enc, rgb, h_in, w_in, 0, 0, t_in, h_pad, w_pad, t_pad, slice_lat,
        );
    }
    let mut ov = (tile_overlap / 8).max(0) * 8;
    if tile_px > 0 {
        let ti = ((tile_px / 16) * 16).max(64);
        ov = ov.min(ti - 16);
    }
    let blend_ov = ov / 8;
    let hw_l = (h_lat * w_lat) as usize;
    let mut accum = vec![0f32; 16 * t_lat as usize * hw_l];
    let mut weight_acc = vec![0f32; hw_l];
    for tr in tiles {
        let th = tr.y1 - tr.y0;
        let tw = tr.x1 - tr.x0;
        let buf = encode_tile(
            enc, rgb, h_in, w_in, tr.y0, tr.x0, t_in, th, tw, t_pad, slice_lat,
        )?;
        let th_l = th / 8;
        let tw_l = tw / 8;
        let ys = tr.y0 / 8;
        let xs = tr.x0 / 8;
        let mut wh = Vec::new();
        let mut ww = Vec::new();
        accumulate_tile_weights(
            th_l,
            tw_l,
            ys,
            xs,
            tr.y0 > 0,
            tr.y1 < h_pad,
            tr.x0 > 0,
            tr.x1 < w_pad,
            w_lat,
            blend_ov,
            &mut wh,
            &mut ww,
            &mut weight_acc,
        );
        for ch in 0..16usize {
            for f in 0..t_lat as usize {
                for y in 0..th_l as usize {
                    let wy = wh[y];
                    let s_row = ((ch * t_lat as usize + f) * th_l as usize + y) * tw_l as usize;
                    let d_row = ((ch * t_lat as usize + f) * h_lat as usize + (ys as usize + y))
                        * w_lat as usize
                        + xs as usize;
                    for x in 0..tw_l as usize {
                        accum[d_row + x] += buf[s_row + x] * (wy * ww[x]);
                    }
                }
            }
        }
    }
    for ch in 0..16usize {
        for f in 0..t_lat as usize {
            for y in 0..h_lat as usize {
                for x in 0..w_lat as usize {
                    let idx = ((ch * t_lat as usize + f) * h_lat as usize + y) * w_lat as usize + x;
                    accum[idx] /= weight_acc[y * w_lat as usize + x].max(1e-6);
                }
            }
        }
    }
    Ok(accum)
}

fn run_decoder_slice(
    dec: &VaeDecoderW,
    lat_slice_host: &[f32],
    th_lat: i32,
    tw_lat: i32,
    l_cnt: i32,
    state: MemState,
    cache: &mut CausalCache,
) -> Result<Vec<f32>, String> {
    let lat_elems = 16usize * l_cnt as usize * th_lat as usize * tw_lat as usize;
    if lat_slice_host.len() != lat_elems {
        return Err("seedvr2: decoder latent slice size mismatch".into());
    }
    let z_dims = FeatDims {
        f: l_cnt,
        h: th_lat,
        w: tw_lat,
        c: 16,
    };
    let expected_out = decoder_forward_dims(&dec.dims(), z_dims, state)?;
    let lat_dev = upload_f32_slice(lat_slice_host, "decoder lat")?;
    let z = alloc_bf16_elems(lat_elems, "decoder latent bf16")?;
    chk(
        unsafe {
            seedvr2_unscale_latent(
                cptr(&lat_dev).cast::<f32>(),
                ptr(&z),
                l_cnt,
                th_lat,
                tw_lat,
                1.0 / K_VAE_SCALE,
            )
        },
        "unscale_latent",
    )?;
    drop(lat_dev);
    let mut cur = Feat {
        buf: z,
        dims: z_dims,
    };
    let next = run_causal_conv(
        &dec.conv_in,
        cptr(&cur.buf),
        cur.dims,
        1,
        1,
        1,
        state,
        cache,
        None,
        "dec.conv_in",
    )?;
    drop(cur);
    cur = next;
    cur = run_vae_mid(&dec.mid, cur, state, cache, "dec.mid")?;
    for (bi, blk) in dec.up.iter().enumerate() {
        for (ri, r) in blk.resnets.iter().enumerate() {
            cur = run_resnet(r, cur, state, cache, &format!("dec.up{bi}.r{ri}"))?;
        }
        if blk.has_upsample {
            let tr = if blk.temporal_up { 2 } else { 1 };
            let drop_head = blk.temporal_up && state != MemState::Active;
            let up = blk
                .upscale_conv
                .as_ref()
                .ok_or_else(|| format!("seedvr2 dec.up{bi}: missing upscale_conv weights"))?;
            let conv = blk
                .conv
                .as_ref()
                .ok_or_else(|| format!("seedvr2 dec.up{bi}: missing upsample conv weights"))?;
            let flow = upsample_dims_flow(
                &up.dims(),
                &conv.dims(),
                cur.dims,
                tr,
                drop_head,
                state,
                &format!("dec.up{bi}"),
            )?;
            let expanded = run_linear1x1(up, &cur, None, &format!("dec.up{bi}.upscale"))?;
            let next_elems = flow.shuffled.f as usize
                * flow.shuffled.h as usize
                * flow.shuffled.w as usize
                * flow.shuffled.c as usize;
            let shuffled = alloc_bf16_elems(next_elems, "decoder pixel shuffle")?;
            chk(
                unsafe {
                    seedvr2_pixel_shuffle_3d(
                        cptr(&expanded.buf),
                        ptr(&shuffled),
                        flow.shuffled.f,
                        cur.dims.h,
                        cur.dims.w,
                        flow.shuffled.c,
                        tr,
                        drop_head as i32,
                    )
                },
                "pixel_shuffle_3d",
            )?;
            drop(expanded);
            drop(cur);
            cur = run_causal_conv(
                conv,
                cptr(&shuffled),
                flow.shuffled,
                1,
                1,
                1,
                state,
                cache,
                None,
                &format!("dec.up{bi}.conv"),
            )?;
            drop(shuffled);
            if cur.dims != flow.out {
                return Err(format!(
                    "seedvr2 dec.up{bi}.conv: output shape {:?} != planned {:?}",
                    cur.dims, flow.out
                ));
            }
        }
    }
    let norm = run_group_norm(&cur, &dec.norm_out, true, "dec.norm_out")?;
    drop(cur);
    let out = run_causal_conv(
        &dec.conv_out,
        cptr(&norm.buf),
        norm.dims,
        1,
        1,
        1,
        state,
        cache,
        None,
        "dec.conv_out",
    )?;
    drop(norm);
    if out.dims != expected_out {
        return Err(format!(
            "seedvr2 dec.conv_out: output shape {:?} != planned {:?}",
            out.dims, expected_out
        ));
    }
    let elems =
        out.dims.f as usize * out.dims.h as usize * out.dims.w as usize * out.dims.c as usize;
    let mut raw = vec![0u16; elems];
    out.buf
        .download(&mut raw)
        .map_err(|e| format!("SeedVR2 download decoded pixels: {e}"))?;
    Ok(raw.into_iter().map(u16_to_f32).collect())
}

#[allow(clippy::too_many_arguments)]
fn decode_tile_slices<F: FnMut(i32, i32, &[f32])>(
    dec: &VaeDecoderW,
    lat: &[f32],
    full_h_lat: i32,
    full_w_lat: i32,
    ly0: i32,
    lx0: i32,
    t_lat: i32,
    th_lat: i32,
    tw_lat: i32,
    slice_lat: i32,
    mut on_slice: F,
) -> Result<(), String> {
    let slices = decode_slice_plan(t_lat, slice_lat);
    let mut cache = CausalCache::new();
    let th_pix = th_lat * 8;
    let tw_pix = tw_lat * 8;
    let hw_l = th_lat as usize * tw_lat as usize;
    for (si, sl) in slices.iter().enumerate() {
        cache.begin_slice();
        cache.save = si + 1 < slices.len();
        let l_cnt = sl.l_count;
        let mut lat_slice = vec![0f32; 16 * l_cnt as usize * hw_l];
        for ch in 0..16usize {
            for fi in 0..l_cnt as usize {
                for y in 0..th_lat as usize {
                    let s_off = ((ch * t_lat as usize + (sl.l_start as usize + fi))
                        * full_h_lat as usize
                        + (ly0 as usize + y))
                        * full_w_lat as usize
                        + lx0 as usize;
                    let d_off =
                        ((ch * l_cnt as usize + fi) * th_lat as usize + y) * tw_lat as usize;
                    lat_slice[d_off..d_off + tw_lat as usize]
                        .copy_from_slice(&lat[s_off..s_off + tw_lat as usize]);
                }
            }
        }
        let pix = run_decoder_slice(dec, &lat_slice, th_lat, tw_lat, l_cnt, sl.state, &mut cache)?;
        let expect = sl.f_count as usize * th_pix as usize * tw_pix as usize * 3;
        if pix.len() != expect {
            return Err(format!(
                "seedvr2 decoder slice produced {} values, expected {expect}",
                pix.len()
            ));
        }
        on_slice(sl.f_start, sl.f_count, &pix);
    }
    Ok(())
}

fn decode_vae(
    dec: &VaeDecoderW,
    lat: &[f32],
    t_lat: i32,
    h_lat: i32,
    w_lat: i32,
    t_out: i32,
    h_out: i32,
    w_out: i32,
    tile_px: i32,
    tile_overlap: i32,
    usable: u64,
) -> Result<Vec<f32>, String> {
    let h_pad = h_lat * 8;
    let w_pad = w_lat * 8;
    let t_pix_pad = ((t_lat - 1) * 4 + 1).max(1);
    if t_out > t_pix_pad || h_out > h_pad || w_out > w_pad {
        return Err("seedvr2 decoder crop exceeds decoded dimensions".into());
    }
    let tiles = pick_decode_tiles(h_lat, w_lat, t_lat, tile_px, tile_overlap, usable);
    let slice_lat = 1;
    let frame_elems = h_pad as usize * w_pad as usize * 3;
    let mut full_pad = vec![0f32; t_pix_pad as usize * frame_elems];
    if tiles.len() <= 1 {
        decode_tile_slices(
            dec,
            lat,
            h_lat,
            w_lat,
            0,
            0,
            t_lat,
            h_lat,
            w_lat,
            slice_lat,
            |f_start, f_count, slice_host| {
                let start = f_start as usize * frame_elems;
                let n = f_count as usize * frame_elems;
                full_pad[start..start + n].copy_from_slice(&slice_host[..n]);
            },
        )?;
    } else {
        let mut ov_l = (tile_overlap / 8).max(0);
        if tile_px > 0 {
            let ti_l = (tile_px / 8).max(8);
            ov_l = ov_l.min(ti_l - 2);
        }
        let blend_ov = ov_l * 8;
        let mut weight_acc = vec![0f32; h_pad as usize * w_pad as usize];
        for tr in tiles {
            let th_l = tr.y1 - tr.y0;
            let tw_l = tr.x1 - tr.x0;
            let th = th_l * 8;
            let tw = tw_l * 8;
            let ys = tr.y0 * 8;
            let xs = tr.x0 * 8;
            let mut wh = Vec::new();
            let mut ww = Vec::new();
            accumulate_tile_weights(
                th,
                tw,
                ys,
                xs,
                tr.y0 > 0,
                tr.y1 < h_lat,
                tr.x0 > 0,
                tr.x1 < w_lat,
                w_pad,
                blend_ov,
                &mut wh,
                &mut ww,
                &mut weight_acc,
            );
            decode_tile_slices(
                dec,
                lat,
                h_lat,
                w_lat,
                tr.y0,
                tr.x0,
                t_lat,
                th_l,
                tw_l,
                slice_lat,
                |f_start, f_count, slice_host| {
                    for fi in 0..f_count as usize {
                        let f = f_start as usize + fi;
                        for y in 0..th as usize {
                            let wy = wh[y];
                            let s_row = (fi * th as usize + y) * tw as usize * 3;
                            let d_base = ((f * h_pad as usize + (ys as usize + y))
                                * w_pad as usize
                                + xs as usize)
                                * 3;
                            for x in 0..tw as usize {
                                let wv = wy * ww[x];
                                let s = s_row + x * 3;
                                let d = d_base + x * 3;
                                full_pad[d] += slice_host[s] * wv;
                                full_pad[d + 1] += slice_host[s + 1] * wv;
                                full_pad[d + 2] += slice_host[s + 2] * wv;
                            }
                        }
                    }
                },
            )?;
        }
        for f in 0..t_pix_pad as usize {
            for y in 0..h_pad as usize {
                for x in 0..w_pad as usize {
                    let inv = 1.0 / weight_acc[y * w_pad as usize + x].max(1e-6);
                    let base = (f * h_pad as usize * w_pad as usize + y * w_pad as usize + x) * 3;
                    full_pad[base] *= inv;
                    full_pad[base + 1] *= inv;
                    full_pad[base + 2] *= inv;
                }
            }
        }
    }
    if t_out == t_pix_pad && h_out == h_pad && w_out == w_pad {
        return Ok(full_pad);
    }
    let mut cropped = vec![0f32; t_out as usize * h_out as usize * w_out as usize * 3];
    for f in 0..t_out as usize {
        for y in 0..h_out as usize {
            let s = ((f * h_pad as usize + y) * w_pad as usize) * 3;
            let d = ((f * h_out as usize + y) * w_out as usize) * 3;
            let n = w_out as usize * 3;
            cropped[d..d + n].copy_from_slice(&full_pad[s..s + n]);
        }
    }
    Ok(cropped)
}

// ---------------------------------------------------------------------------
// Top-level video pipeline
// ---------------------------------------------------------------------------
pub fn upscale_video(p: &Prepared, io: &mut dyn VideoIo) -> Result<(), String> {
    p.check_device_free()?;
    let (free0, total_vram) = crate::vram_info();
    let mut peak_used = total_vram.saturating_sub(free0);
    let sample_peak = |peak: &mut u64| {
        let (free, total) = crate::vram_info();
        if total > 0 {
            *peak = (*peak).max(total.saturating_sub(free));
        }
    };
    let t_total = Instant::now();

    // Fit input frames to target resolution (Lanczos3).
    io.progress("encode", 0, 1);
    let t_fit = Instant::now();
    let in_frame_bytes = p.h_in * p.w_in * 3;
    let target_frame_bytes = p.target_h * p.target_w * 3;
    let mut resized = vec![0u8; p.frames * target_frame_bytes];
    let mut src = vec![0u8; in_frame_bytes];
    for f in 0..p.frames {
        src.fill(0);
        io.fetch_frame(f, &mut src)?;
        let r = fit_frames_lanczos(&src, 1, p.w_in, p.h_in, p.target_w, p.target_h)?;
        resized[f * target_frame_bytes..(f + 1) * target_frame_bytes].copy_from_slice(&r);
    }
    let fit_ms = t_fit.elapsed().as_secs_f64() * 1000.0;

    let vae_st = MappedSafeTensors::open(&p.vae)
        .map_err(|e| format!("seedvr2: failed to open EMA VAE {}: {e}", p.vae.display()))?;
    let t_enc = Instant::now();
    let vae_usable = p
        .usable_bytes
        .saturating_sub(p.plan.ring_bytes.min(p.usable_bytes / 4));
    let z_cond = {
        let enc = VaeEncoderW::load(&vae_st)?;
        encode_vae(
            &enc,
            &resized,
            p.frames as i32,
            p.target_h as i32,
            p.target_w as i32,
            p.opts.tile_size,
            p.opts.tile_overlap,
            vae_usable,
        )?
    };
    sample_peak(&mut peak_used);
    let encode_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
    io.progress("encode", 1, 1);

    let t_lat = p.plan.t_lat;
    let h_lat = p.plan.h_lat;
    let w_lat = p.plan.w_lat;
    let hw_l = (h_lat as usize) * (w_lat as usize);
    let chunks = p.plan.temporal_chunks.clone();
    let eff_overlap = p.plan.effective_overlap;
    let t_samp = Instant::now();
    let z_merged = {
        let dit_st = MappedSafeTensors::open(&p.checkpoint).map_err(|e| {
            format!(
                "seedvr2: failed to open checkpoint {}: {e}",
                p.checkpoint.display()
            )
        })?;
        let dit = DitRuntime::load(p, dit_st)?;
        sample_peak(&mut peak_used);
        let mut z_merged = vec![0f32; K_LATENT_CHANNELS as usize * t_lat as usize * hw_l];
        let mut filled = 0i32;
        for (ci, ch) in chunks.iter().enumerate() {
            let chunk_elems = K_LATENT_CHANNELS as usize * ch.len as usize * hw_l;
            let mut cond_host = vec![0f32; chunk_elems];
            for c in 0..K_LATENT_CHANNELS as usize {
                let s = (c * t_lat as usize + ch.start as usize) * hw_l;
                let d = c * ch.len as usize * hw_l;
                cond_host[d..d + ch.len as usize * hw_l]
                    .copy_from_slice(&z_cond[s..s + ch.len as usize * hw_l]);
            }
            let cond_dev = upload_f32_slice(&cond_host, "cond chunk")?;
            let x_dev = alloc_f32_elems(chunk_elems, "x chunk")?;
            chk(
                unsafe {
                    seedvr2_fill_normal_f32(
                        ptr(&x_dev).cast::<f32>(),
                        chunk_elems as i64,
                        p.seed.wrapping_add(ci as u64),
                    )
                },
                "fill_normal",
            )?;
            if p.opts.noise_scale != 1.0 {
                chk(
                    unsafe {
                        seedvr2_scale_f32(
                            ptr(&x_dev).cast::<f32>(),
                            chunk_elems as i64,
                            p.opts.noise_scale,
                        )
                    },
                    "noise_scale",
                )?;
            }
            let v_dev = alloc_f32_elems(chunk_elems, "v chunk")?;
            let win = WindowDev::new(ch.len, h_lat, w_lat, p.arch.pos_txt_len)?;
            let steps = p.opts.steps.max(1);
            for k in 0..steps {
                let sigma = (steps - k) as f32 / steps as f32;
                let sigma_next = (steps - k - 1) as f32 / steps as f32;
                let dt = sigma_next - sigma;
                let timestep = sigma * 1000.0;
                dit.forward(
                    &x_dev, &cond_dev, &v_dev, ch.len, h_lat, w_lat, timestep, &win,
                )?;
                chk(
                    unsafe {
                        seedvr2_scale_add_f32(
                            ptr(&x_dev).cast::<f32>(),
                            cptr(&v_dev).cast::<f32>(),
                            chunk_elems as i64,
                            dt,
                        )
                    },
                    "euler_step",
                )?;
            }
            drop(cond_dev);
            drop(v_dev);
            drop(win);
            let mut chunk_out = vec![0f32; chunk_elems];
            x_dev
                .download(&mut chunk_out)
                .map_err(|e| format!("SeedVR2 download x chunk: {e}"))?;
            if ci == 0 {
                for c in 0..K_LATENT_CHANNELS as usize {
                    let d = c * t_lat as usize * hw_l;
                    let s = c * ch.len as usize * hw_l;
                    z_merged[d..d + ch.len as usize * hw_l]
                        .copy_from_slice(&chunk_out[s..s + ch.len as usize * hw_l]);
                }
                filled = ch.len;
            } else {
                let fade = if eff_overlap > 0 {
                    (filled - ch.start).min(ch.len)
                } else {
                    0
                };
                let w_prev = hann_crossfade_weights(fade);
                for c in 0..K_LATENT_CHANNELS as usize {
                    let dst_c = &mut z_merged[c * t_lat as usize * hw_l..];
                    let src_c = &chunk_out[c * ch.len as usize * hw_l..];
                    for fi in 0..fade as usize {
                        let wp = w_prev[fi];
                        let wn = 1.0 - wp;
                        let dm = &mut dst_c[(ch.start as usize + fi) * hw_l..][..hw_l];
                        let sm = &src_c[fi * hw_l..][..hw_l];
                        for pidx in 0..hw_l {
                            dm[pidx] = dm[pidx] * wp + sm[pidx] * wn;
                        }
                    }
                    if ch.len > fade {
                        let n = (ch.len - fade) as usize * hw_l;
                        let ds = (ch.start + fade) as usize * hw_l;
                        let ss = fade as usize * hw_l;
                        dst_c[ds..ds + n].copy_from_slice(&src_c[ss..ss + n]);
                    }
                }
                filled = ch.start + ch.len;
            }
            sample_peak(&mut peak_used);
            io.progress("sample", ci + 1, chunks.len());
        }
        z_merged
    };
    sample_peak(&mut peak_used);
    let sample_ms = t_samp.elapsed().as_secs_f64() * 1000.0;

    io.progress("decode", 0, 1);
    let t_dec = Instant::now();
    let dec_f32 = {
        let dec = VaeDecoderW::load(&vae_st)?;
        decode_vae(
            &dec,
            &z_merged,
            t_lat,
            h_lat,
            w_lat,
            p.frames as i32,
            p.target_h as i32,
            p.target_w as i32,
            p.opts.tile_size,
            p.opts.tile_overlap,
            vae_usable,
        )?
    };
    drop(vae_st);
    sample_peak(&mut peak_used);
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

    // Color fix + crop + RGB24 emission (host reference path).
    let target_elems = p.target_h * p.target_w * 3;
    let mut style_f = vec![0f32; target_elems];
    for f in 0..p.frames {
        if dec_f32.len() < (f + 1) * target_elems {
            return Err(format!(
                "seedvr2: decoded frame count {} is shorter than input frames {}",
                dec_f32.len() / target_elems,
                p.frames
            ));
        }
        let content = &dec_f32[f * target_elems..(f + 1) * target_elems];
        rgb_u8_to_f32_norm_ref(
            &resized[f * target_frame_bytes..(f + 1) * target_frame_bytes],
            &mut style_f,
        );
        let fixed = apply_color_fix(
            content,
            &style_f,
            p.target_h as i32,
            p.target_w as i32,
            p.opts.color_fix,
        );
        let out_u8 = f32_to_rgb_u8_ref(
            &fixed,
            1,
            p.target_h as i32,
            p.target_w as i32,
            p.out_h as i32,
            p.out_w as i32,
        );
        io.emit_frame(f, &out_u8)?;
    }
    io.progress("decode", 1, 1);
    let _ = crate::try_device_wait();
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "SeedVR2 profile: plan_peak={}MiB measured_peak={}MiB fit={:.1}ms encode={:.1}ms sample={:.1}ms decode={:.1}ms total={:.1}ms",
        p.plan.peak_bytes >> 20,
        peak_used >> 20,
        fit_ms,
        encode_ms,
        sample_ms,
        decode_ms,
        total_ms
    );
    Ok(())
}
