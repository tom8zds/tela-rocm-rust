//! One DiT block, executed entirely on the device.
//!
//! Mirrors `tela_core::block::dit_block_forward` but every intermediate stays in VRAM:
//!
//! ```text
//! normed = ada_norm(h, norm1, shift1, scale1)        // per-row modulation slot
//! qkv    = qkv_proj(normed)                          // int8 convrot, epilogue on device
//! q,k,v  = split3(qkv)
//! q,k    = qk_norm_rope(q, k)                        // per-head RMSNorm + split-half RoPE
//! attn   = attention(q, k, v)                        // 56 heads x 128, unmasked
//! branch = out_proj(attn)
//! h     += branch * gate1                            // bf16 rounded
//! normed = ada_norm(h, norm2, shift2, scale2)
//! act    = swiglu(fc1(normed))                       // gated MLP
//! branch = fc2(act)
//! h     += branch * gate2
//! ```

mod image;
mod image_gemm;
mod projection_trace;
mod rdna2;
mod tiled;
#[cfg(test)]
pub(crate) use tiled::VideoNorm;
pub(crate) use tiled::VideoRope;
pub use image::ImagePlan;
mod video;
pub(crate) use video::VideoPlan;

use crate::{
    device_ada_norm, device_attn, device_copy, device_epilogue, device_gated_residual,
    device_qk_norm_rope, device_swiglu, DeviceBuffer, GpuConvRotWeights,
};

pub const HIDDEN: usize = 5376;
pub const QKV_DIM: usize = 21504;
pub const INNER: usize = 7168;
pub const FFN: usize = 14336;
pub const HEADS: usize = 56;
pub const HEAD_DIM: usize = 128;
pub const ROT_DIM: usize = 96;

/// Six AdaLN vectors for the current block and noise level. Weights vary
/// across blocks even when their sigma and the first output value agree.
pub struct BlockModulation {
    staging: Vec<f32>,
    shift1: DeviceBuffer,
    scale1: DeviceBuffer,
    gate1: DeviceBuffer,
    shift2: DeviceBuffer,
    scale2: DeviceBuffer,
    gate2: DeviceBuffer,
}

mod modulation;
pub use modulation::ModulationAudit;

/// Per-block normalisation weights (bf16): tiny, kept on the device in every form.
pub struct BlockNorms {
    /// `[hidden]`
    pub norm1: DeviceBuffer,
    pub norm2: DeviceBuffer,
    /// `[head_dim]`
    pub q_norm: DeviceBuffer,
    pub k_norm: DeviceBuffer,
}

/// The four int8 convrot projections of a block.
pub struct Int8Weights {
    pub qkv: GpuConvRotWeights,
    pub out_proj: GpuConvRotWeights,
    pub fc1: GpuConvRotWeights,
    pub fc2: GpuConvRotWeights,
}

impl Int8Weights {
    pub fn device_bytes(&self) -> usize {
        self.qkv.device_bytes() + self.out_proj.device_bytes() + self.fc1.device_bytes() + self.fc2.device_bytes()
    }
}

/// The same four projections kept in the checkpoint's packed 4-bit form: half the bytes, so
/// twice as many blocks fit in VRAM. Expanded on demand into [`WeightStaging`].
pub struct PackedWeights {
    pub codebook: DeviceBuffer,
    pub qkv: crate::PackedW4a8,
    pub out_proj: crate::PackedW4a8,
    pub fc1: crate::PackedW4a8,
    pub fc2: crate::PackedW4a8,
}

impl PackedWeights {
    pub fn device_bytes(&self) -> usize {
        self.qkv.device_bytes() + self.out_proj.device_bytes() + self.fc1.device_bytes() + self.fc2.device_bytes() + 64
    }

    /// Expand into int8 right before use (a few ms of VRAM bandwidth per block).
    pub fn materialize_into(&self, st: &mut WeightStaging) -> Result<(), String> {
        self.qkv.materialize(&self.codebook, &mut st.0.qkv)?;
        self.out_proj.materialize(&self.codebook, &mut st.0.out_proj)?;
        self.fc1.materialize(&self.codebook, &mut st.0.fc1)?;
        self.fc2.materialize(&self.codebook, &mut st.0.fc2)?;
        Ok(())
    }
}

/// One block's int8 projections, used as the expansion target for packed blocks.
pub struct WeightStaging(pub Int8Weights);

impl WeightStaging {
    /// Allocate the four int8 projection buffers (`[n, k]` codes + `[n]` scales each).
    pub fn new(scratch: std::sync::Arc<crate::DeviceScratch>) -> Result<Self, String> {
        use crate::GpuConvRotWeights as W;
        Ok(Self(Int8Weights {
            qkv: W::empty(QKV_DIM, HIDDEN, scratch.clone())?,
            out_proj: W::empty(HIDDEN, INNER, scratch.clone())?,
            fc1: W::empty(2 * FFN, HIDDEN, scratch.clone())?,
            fc2: W::empty(HIDDEN, FFN, scratch)?,
        }))
    }
}

/// The weights of one block, resident on the device.
pub enum BlockBody {
    Int8(Int8Weights),
    Packed(PackedWeights),
    Video(Box<[crate::video_int4::VideoLinear; 4]>),
}

pub struct DevBlockWeights {
    pub norms: BlockNorms,
    pub body: BlockBody,
}

impl DevBlockWeights {
    /// Bytes this block occupies on the device.
    pub fn device_bytes(&self) -> usize {
        match &self.body {
            BlockBody::Int8(i) => i.device_bytes(),
            BlockBody::Packed(p) => p.device_bytes(),
            BlockBody::Video(p) => p.iter().map(|w| w.device_bytes()).sum(),
        }
    }

    /// True when the block needs expanding before it can run.
    pub fn needs_materialize(&self) -> bool {
        matches!(self.body, BlockBody::Packed(_))
    }
}

/// Dense attention over the 56 x 128-channel image and video DiT heads.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub enum Attention {
    #[default]
    Bf16,
    Bf16Wmma,
    Bf16Compensated,
    Int8,
    KitchenRdna2,
    // Video-only. The shared image FromStr deliberately omits these.
    KitchenInt8,
    KitchenInt8Tiled,
    KitchenSol,
    KitchenSolTiled,
}
impl Attention {
    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Bf16Wmma => "bf16-wmma",
            Self::Bf16Compensated => "bf16-compensated",
            Self::Int8 => "int8",
            Self::KitchenRdna2 => "ck-rdna2",
            Self::KitchenInt8 => "ck-int8",
            Self::KitchenInt8Tiled => "ck-int8-tiled",
            Self::KitchenSol => "ck-sol",
            Self::KitchenSolTiled => "ck-sol-tiled",
        }
    }
}
impl std::str::FromStr for Attention {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "bf16" => Ok(Self::Bf16),
            "bf16-wmma" => Ok(Self::Bf16Wmma),
            "bf16-compensated" => Ok(Self::Bf16Compensated),
            "int8" => Ok(Self::Int8),
            "ck-rdna2" => Ok(Self::KitchenRdna2),
            _ => Err(format!("unsupported DiT attention: {value}")),
        }
    }
}

/// Resolve the DiT kernels once per scratch allocation. Only the standard
/// image runner can assume the fixed H4 basis when the user supplies no flags.
#[derive(Clone, Copy, Debug)]
pub struct DitKernels {
    pub fast_rotation: bool,
    pub fused_projection: bool,
    pub attention: Attention,
    pub gemm: crate::GemmKernel,
}

fn optimized_image_target() -> bool {
    cfg!(windows) && env!("TELA_COMPILED_ARCH") == "gfx1100"
}

impl DitKernels {
    pub fn for_image() -> Self {
        Self::from_env(optimized_image_target())
    }

    fn from_env(optimized: bool) -> Self {
        let mut kernels =
            Self::resolve(optimized, |name| std::env::var(name).ok().map(|v| v == "1"));
        kernels.gemm = kernels.gemm.native();
        kernels
    }

    fn resolve(optimized: bool, setting: impl Fn(&str) -> Option<bool>) -> Self {
        let flag = |name: &str, default| setting(name).unwrap_or(default);
        let register = flag("TELA_REG_GEMM", false);
        let gemm = if flag("TELA_PIPELINE_GEMM", optimized && !register) {
            crate::GemmKernel::Pipeline
        } else if register {
            crate::GemmKernel::Register
        } else {
            crate::GemmKernel::Wmma
        };
        Self {
            fast_rotation: flag("TELA_FAST_ROT", optimized),
            fused_projection: optimized && gemm == crate::GemmKernel::Pipeline
                && flag("TELA_IMAGE_FUSED_GEMM", true),
            // Only the Windows gfx1100 image runner opts into dense BF16 WMMA.
            // Explicit request modes are applied last, including legacy BF16.
            attention: if flag("TELA_INT8_ATTN", false) {
                Attention::Int8
            } else if optimized && flag("TELA_IMAGE_WMMA_ATTN", true) {
                Attention::Bf16Wmma
            } else {
                Attention::Bf16
            },
            gemm,
        }
    }
}

/// Reusable device scratch for one block at a given row count.
pub struct DevBlockScratch {
    image: Option<ImageBuffers>,
    trace_phases: bool,
    image_reuse_v: bool,
    image_rdna2: bool,
    direct_tiles: bool,
    #[cfg(test)]
    pub(crate) video_norm: VideoNorm,
    pub(crate) video_rope: VideoRope,
    pub(crate) video_mods: Option<BlockModulation>,
    pub(crate) staged_scales: bool,
    pub(crate) video_prefetch: bool,
    ck_packing: crate::video_kitchen::Packing,
    pub(crate) video_region: crate::video_kitchen::Region,
    #[cfg(test)]
    pub(crate) capture_video_attention: bool,
    #[cfg(test)]
    pub(crate) measure_sol_routes: bool,
    #[cfg(test)]
    pub(crate) sol_fraction: Option<f64>,
    // Optional layer-major counts for untimed multi-block comparisons.
    #[cfg(test)]
    pub(crate) sol_counts: Option<Vec<i32>>,
    pub kernels: DitKernels,
    pub rows: usize,
    normed: DeviceBuffer,
    qkv: DeviceBuffer,
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    attn: Option<DeviceBuffer>,
    q_i8: DeviceBuffer,
    xr: DeviceBuffer,
    sx: DeviceBuffer,
    // None: image rotation storage is reused as the GEMM accumulator.
    acc: Option<DeviceBuffer>,
}

// In compact image and video modes the QKV projection is reused as gate/up, Q as the
// activation output and K as the branch after attention has consumed it.
struct ImageBuffers {
    branch: DeviceBuffer,
    act: DeviceBuffer,
    act_out: DeviceBuffer,
    up: DeviceBuffer,
    /// `fc1` output, `[rows_padded, 2*FFN]` bf16. Kept in the scratch: allocating it per
    /// block cost a `hipMalloc`/free pair on every one of the 300 block runs per image.
    gu: DeviceBuffer,
}

/// Per-phase timing, enabled by `TELA_BLOCK_TRACE=1`; see [`block_trace_dump`].
static PHASE_NS: [std::sync::atomic::AtomicU64; 13] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];
const TRACE_PHASES: [&str; 13] = [
    "expand", "norm1", "qkv", "attn", "oproj", "norm2", "fc1", "act", "fc2", "split+rope",
    "residual", "copy", "fn-total",
];

fn trace_on() -> bool {
    std::env::var("TELA_BLOCK_TRACE").is_ok()
}

fn mark(slot: usize, at: Option<std::time::Instant>) {
    if let Some(at) = at {
        PHASE_NS[slot].fetch_add(at.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

// Resolve tracing with the workspace. With tracing disabled there are no
// environment lookups, clock reads or device fences in the phase markers.
fn mark_device(slot: usize, at: Option<std::time::Instant>) -> Result<(), String> {
    if at.is_some() {
        crate::try_device_wait()?;
        mark(slot, at);
    }
    Ok(())
}

/// Record time spent outside the block, for example in a host transfer.
pub fn trace_mark(slot: usize, at: std::time::Instant) {
    mark(slot, trace_on().then_some(at));
}

/// Reset once per isolated diagnostic request, including after an earlier error.
pub fn begin_image_trace() -> Result<(), String> {
    block_trace_reset();
    projection_trace::reset();
    projection_trace::start()
}

pub(crate) fn block_trace_reset() {
    for phase in &PHASE_NS {
        phase.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Print accumulated per-phase block time (only meaningful with `TELA_BLOCK_TRACE=1`).
pub fn block_trace_dump(runs: u64) {
    let mut total = 0u64;
    let mut phases = serde_json::json!({});
    for (i, name) in TRACE_PHASES.iter().enumerate() {
        let ns = PHASE_NS[i].swap(0, std::sync::atomic::Ordering::Relaxed);
        if *name != "fn-total" {
            total += ns;
        }
        phases[*name] = serde_json::json!(ns as f64 / 1e6 / runs.max(1) as f64);
        println!("  block {name:>6}: {:>7.3} ms/block", ns as f64 / 1e6 / runs.max(1) as f64);
    }
    projection_trace::report(runs, &phases);
    println!("  block summed: {:>7.3} ms/block", total as f64 / 1e6 / runs.max(1) as f64);
}

const BF16: usize = 2;
const F32: usize = 4;

/// Widest GEMM output the block runs: `fc1` (2*FFN) is wider than `qkv` (QKV_DIM).
const ACC_DIM: usize = if QKV_DIM > 2 * FFN { QKV_DIM } else { 2 * FFN };
/// Widest GEMM input: `fc2` consumes FFN (14336), wider than `hidden` and `inner`.
const MAX_K: usize = if HIDDEN > FFN { if HIDDEN > INNER { HIDDEN } else { INNER } } else if FFN > INNER { FFN } else { INNER };

/// Optional stage exports for numerical diagnosis.
///
/// Every buffer is exactly `[rows, cols]` (no GEMM padding) and holds the same value the
/// corresponding CPU stage holds, so a device run and a `tela_core::block::dit_block_forward`
/// run can be compared stage by stage. Populating it costs one device copy per stage.
pub struct DevBlockTrace {
    pub rows: usize,
    pub msa: DeviceBuffer,
    pub qkv: DeviceBuffer,
    pub attn: DeviceBuffer,
    pub proj: DeviceBuffer,
    pub h_attn: DeviceBuffer,
    pub h2: DeviceBuffer,
    pub fc1: DeviceBuffer,
    pub act: DeviceBuffer,
    pub mlp: DeviceBuffer,
    pub h_out: DeviceBuffer,
}

impl DevBlockTrace {
    pub fn new(rows: usize) -> Result<Self, String> {
        let h = rows * HIDDEN;
        Ok(Self {
            rows,
            msa: DeviceBuffer::new(h * BF16)?,
            qkv: DeviceBuffer::new(rows * QKV_DIM * BF16)?,
            attn: DeviceBuffer::new(rows * INNER * BF16)?,
            proj: DeviceBuffer::new(h * BF16)?,
            h_attn: DeviceBuffer::new(h * BF16)?,
            h2: DeviceBuffer::new(h * BF16)?,
            fc1: DeviceBuffer::new(rows * 2 * FFN * BF16)?,
            act: DeviceBuffer::new(rows * FFN * BF16)?,
            mlp: DeviceBuffer::new(h * BF16)?,
            h_out: DeviceBuffer::new(h * BF16)?,
        })
    }
}

impl DevBlockScratch {
    /// Request-local buffers in `new`, including padded GEMM rows.
    pub fn bytes_for_rows(rows: usize) -> usize {
        let bf16 = 2 * HIDDEN + QKV_DIM + 4 * INNER + 5 * FFN;
        rows.div_ceil(64) * 64 * (bf16 * BF16 + 9 * MAX_K + F32 + ACC_DIM * F32)
    }

    /// Upper bound when no row tiling is requested.
    pub fn video_bytes_for_rows(rows: usize) -> usize {
        let bf16 = HIDDEN + 3 * FFN + 3 * INNER;
        rows.div_ceil(64) * 64 * (bf16 * BF16 + MAX_K + (MAX_K / 64 + 64 + 1) * F32)
    }

    pub fn new(rows: usize) -> Result<Self, String> {
        Self::for_image(ImagePlan::new(rows, false)?)
    }
    pub fn for_image(image: ImagePlan) -> Result<Self, String> {
        Self::allocate(image, None)
    }
    pub(crate) fn set_video_rows(&mut self, rows: usize) -> Result<(), String> {
        if self.image.is_some() || self.acc.is_none() || !(1..=65535).contains(&rows) || rows * INNER * BF16 > self.k.bytes {
            return Err("video workspace capacity exceeded".into());
        }
        self.rows = rows;
        Ok(())
    }
    #[cfg(test)]
    pub(crate) fn video(rows: usize) -> Result<Self, String> {
        Self::with_plan(rows, VideoPlan::new(rows,0)?)
    }
    pub(crate) fn with_plan(rows: usize, plan: VideoPlan) -> Result<Self, String> {
        if !(1..=65535).contains(&rows) || rows.next_multiple_of(64) != plan.rows {
            return Err("video workspace row count mismatch".into());
        }
        Self::allocate(ImagePlan::new(rows, false)?, Some(plan))
    }
    // Both buffers are dead while embedding inputs or projecting the final
    // prediction. The K buffer spans every row even with projection tiling.
    pub(crate) fn stream_temp(&mut self) -> (&mut DeviceBuffer, &mut DeviceBuffer) {
        (&mut self.qkv, &mut self.k)
    }

    fn allocate(image: ImagePlan, plan: Option<VideoPlan>) -> Result<Self, String> {
        let video_only = plan.is_some();
        let rows = image.rows();
        let rp = image.padded_rows();
        let tile = plan.map_or(image.tile_rows(), |p| p.tile);
        let n = tile * HIDDEN;
        let inner = rp * INNER;
        Ok(Self {
            image: if video_only || image.compact() { None } else { Some(ImageBuffers {
                branch: DeviceBuffer::new(n * BF16)?,
                act: DeviceBuffer::new(rp * FFN * BF16)?,
                act_out: DeviceBuffer::new(rp * FFN * BF16)?,
                up: DeviceBuffer::new(rp * FFN * BF16)?,
                gu: DeviceBuffer::new(rp * 2 * FFN * BF16)?,
            }) },
            trace_phases: trace_on(),
            image_reuse_v: !video_only && image.reuse_v(),
            image_rdna2: !video_only && image.rdna2,
            direct_tiles: !video_only && image.direct_tiles(),
            #[cfg(test)]
            video_norm: VideoNorm::Copy,
            video_rope: VideoRope::Split,
            video_mods: None,
            staged_scales: false,
            video_prefetch: false,
            ck_packing: plan.map(|p| p.ck_packing).unwrap_or_default(),
            video_region: Default::default(),
            #[cfg(test)]
            capture_video_attention:false,
            #[cfg(test)]
            measure_sol_routes:false,
            #[cfg(test)]
            sol_fraction:None,
            #[cfg(test)]
            sol_counts:None,
            kernels: if video_only {
                DitKernels {fast_rotation:false,fused_projection:false,attention:Attention::Bf16,gemm:crate::GemmKernel::Wmma}
            } else {DitKernels::from_env(false)},
            rows,
            normed: DeviceBuffer::new(n * BF16)?,
            qkv: DeviceBuffer::new(plan.map_or(image.qkv_bytes(), |p| p.shared))?,
            q: DeviceBuffer::new(plan.map_or(image.q_bytes(), |p| p.q))?,
            k: DeviceBuffer::new(inner * BF16)?,
            v: DeviceBuffer::new(inner * BF16)?,
            attn: if plan.map_or(image.reuse_v(), |p| p.reuse_v) { None } else { Some(DeviceBuffer::new(inner * BF16)?) },
            q_i8: DeviceBuffer::new(tile * MAX_K)?,
            xr: DeviceBuffer::new(if video_only { tile * MAX_K / 64 * F32 } else { image.rotation_bytes() })?,
            sx: DeviceBuffer::new(tile * F32)?,
            acc: if image.compact() { None } else { Some(DeviceBuffer::new(tile * if video_only { 64 } else { ACC_DIM } * F32)?) },
        })
    }
}

impl DevBlockScratch {
    #[cfg(test)]
    pub(crate) fn captured_video_qkv(&mut self)->(&DeviceBuffer,&DeviceBuffer,&mut DeviceBuffer,&mut DeviceBuffer){
        assert!(self.capture_video_attention);
        (&self.q,&self.k,&mut self.v,&mut self.qkv)
    }
    fn attend(&mut self) -> Result<(), String> {
        let _timer = crate::video_timing::Interval::begin(crate::video_timing::Phase::Attention);
        let rows = self.rows;
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let _t = self.trace_phases.then(std::time::Instant::now);
        match (&mut self.attn, self.kernels.attention) {
            (out, Attention::KitchenRdna2) => {
                if !self.image_rdna2 {
                    return Err("ck-rdna2 requires its H3 image workspace".into());
                }
                rdna2::run(
                    &self.q,
                    &self.k,
                    &self.v,
                    out.as_mut().ok_or("ck-rdna2 requires separate output")?,
                    &mut self.qkv,
                    rows,
                )?;
            }
            (out, mode @ (Attention::KitchenInt8 | Attention::KitchenInt8Tiled | Attention::KitchenSol | Attention::KitchenSolTiled)) => {
                if self.image.is_some() || self.acc.is_none() {return Err("Comfy Kitchen requires video workspace".into());}
                let kernel = crate::video_kitchen::Kernel::for_attention(mode).ok_or("invalid video attention")?;
                use crate::video_kitchen::{Packing, Query};
                let q = match self.ck_packing {
                    Packing::KvLive => Query::ConsumeLive(&mut self.q),
                    Packing::Kv => Query::ConsumeBoth(&mut self.q),
                    Packing::V => Query::Consume(&mut self.q),
                    Packing::Separate => Query::Preserve(&self.q),
                };
                crate::video_kitchen::run(kernel, q, &self.k, &mut self.v, out.as_mut(), &mut self.qkv, rows, HEADS, self.video_region)?;
                // Diagnostic warmup only. The MLP will overwrite the routing
                // table when it reclaims QKV after the attention projection.
                #[cfg(test)]
                if self.measure_sol_routes && kernel.routed() {
                    let (fraction, counts) = crate::video_kitchen::routed_counts(
                        &self.qkv, rows, HEADS, self.video_region, self.ck_packing,
                    )?;
                    self.sol_fraction = Some(fraction);
                    if let Some(history) = &mut self.sol_counts {
                        history.extend_from_slice(&counts);
                    }
                }
            }
            (None, mode) if self.image_reuse_v => {
                if !matches!(mode, Attention::Bf16Wmma | Attention::Bf16Compensated) {
                    return Err("image scratch requires BF16 WMMA attention".into());
                }
                crate::attn_bf16::replace_v(&self.q, &self.k, &mut self.v, &mut self.xr, rows, HEADS, scale, mode == Attention::Bf16Compensated)?;
            }
            (None, Attention::Int8) => {
                crate::attn_int8::replace_v(&self.q, &self.k, &mut self.v, &mut self.qkv, rows, HEADS, scale, self.staged_scales)?;
            }
            (None, Attention::Bf16Wmma) if self.image.is_none() => {
                crate::attn_bf16::video_replace_v(&self.q, &self.k, &mut self.v, &mut self.qkv, rows, HEADS, scale, self.video_prefetch)?;
            }
            (None, _) => return Err("reusing V requires packed INT8 or BF16 WMMA attention".into()),
            (Some(out), Attention::Bf16Compensated) => {
                crate::attn_bf16::run_compensated(&self.q, &self.k, &self.v, out, &mut self.qkv, rows, HEADS, scale)?;
            }
            (Some(out), Attention::Bf16Wmma) => {
                let run = if self.video_prefetch {crate::attn_bf16::prefetch} else {crate::attn_bf16::run};
                run(&self.q, &self.k, &self.v, out, &mut self.qkv, rows, HEADS, scale)?;
            }
            (Some(out), Attention::Int8) => {
                let work = if self.image.is_none() { &mut self.qkv } else { &mut self.xr };
                let run = if self.staged_scales {crate::attn_int8::run_staged} else {crate::attn_int8::run};
                run(&self.q, &self.k, &self.v, out, work, rows, HEADS, scale)?;
            }
            (Some(out), Attention::Bf16) => device_attn(&self.q, &self.k, &self.v, out, rows, HEADS, HEAD_DIM, scale)?,
        }
        mark_device(3, _t)?;
        Ok(())
    }
}

fn packed_swiglu(gu: &DeviceBuffer, act_out: &mut DeviceBuffer, rows: usize) -> Result<(), String> {
    extern "C" {
        fn hip_packed_swiglu(gu: *const std::ffi::c_void, out: *mut std::ffi::c_void, rows: i32, width: i32) -> i32;
    }
    let rc = unsafe { hip_packed_swiglu(gu.ptr, act_out.ptr, rows as i32, FFN as i32) };
    if rc != 0 { return Err(format!("packed SwiGLU failed: {rc}")); }
    Ok(())
}

/// Run one block on the device. `h` is bf16 `[rows, hidden]` and is updated in place.
///
/// `modulation` is host `[modalities, 6*hidden]` (shift1, scale1, gate1, shift2, scale2,
/// gate2) and `mod_index` is the device `[rows]` int32 slot per row.
#[allow(clippy::too_many_arguments)]
pub fn dev_block_forward(
    h: &mut DeviceBuffer,
    w: &DevBlockWeights,
    staging: Option<&mut WeightStaging>,
    s: &mut DevBlockScratch,
    mods: &BlockModulation,
    mod_index: &DeviceBuffer,
    cos: &DeviceBuffer,
    sin: &DeviceBuffer,
    hadamard: Option<&DeviceBuffer>,
    mut trace: Option<&mut DevBlockTrace>,
    eps: f32,
) -> Result<(), String> {
    if s.video_rope != VideoRope::Split && !matches!(w.body, BlockBody::Video(_)) {
        return Err("video split/RoPE requires a video projection".into());
    }
    if s.acc.is_none() && matches!(w.body, BlockBody::Video(_)) {
        return Err("image rotation reuse is incompatible with video rank compensation".into());
    }
    if s.image.is_none() && s.acc.is_some() && !matches!(w.body, BlockBody::Video(_)) {
        return Err("compact video workspace requires grouped INT4".into());
    }
    let rows = s.rows;
    let hidden = HIDDEN;
    let stride = 6 * hidden;

    let clock = s.trace_phases;
    let _t_fn = clock.then(std::time::Instant::now);
    let _te = clock.then(std::time::Instant::now);
    let projections = match &w.body {
        BlockBody::Video(p) => ProjectionSet::Video(p),
        BlockBody::Int8(i) => ProjectionSet::Int8(i),
        BlockBody::Packed(p) => {
            let st = staging.ok_or("a packed block needs weight staging")?;
            p.materialize_into(st)?;
            ProjectionSet::Int8(&st.0)
        }
    };
    mark_device(0, _te)?;
    if rows * HIDDEN * BF16 > s.normed.bytes {
        if trace.is_some() {return Err("stage exports require an unchunked workspace".into());}
        return tiled::forward(h, &projections, &w.norms, s, mods, mod_index, cos, sin, hadamard, eps, _t_fn);
    }

    // modulation is laid out per slot; the kernels take [modalities, cols] starting at the
    // parameter's own offset inside the 6*hidden stride.
    let _ = stride;
    let (shift1, scale1, gate1) = (&mods.shift1, &mods.scale1, &mods.gate1);
    let (shift2, scale2, gate2) = (&mods.shift2, &mods.scale2, &mods.gate2);

    // ---- attention half
    let _t = clock.then(std::time::Instant::now);
    device_copy(h, &mut s.normed, rows * hidden)?;
    mark_device(11, _t)?;
    let _t = clock.then(std::time::Instant::now);
    device_ada_norm(&mut s.normed, None, None, eps, &w.norms.norm1, shift1, scale1, rows, hidden, Some(mod_index))?;
    mark_device(1, _t)?;

    let _t = clock.then(std::time::Instant::now);
    let y = projections.apply(0, &s.normed, &mut s.qkv, &mut s.q_i8, &mut s.xr, &mut s.sx, &mut s.acc, rows, hadamard, s.kernels)?;
    mark_device(2, _t)?;
    debug_assert_eq!(y, QKV_DIM);
    if let Some(t) = trace.as_deref_mut() {
        device_copy(&s.normed, &mut t.msa, rows * hidden)?;
        device_copy(&s.qkv, &mut t.qkv, rows * QKV_DIM)?;
    }

    let _t = clock.then(std::time::Instant::now);
    if s.video_rope == VideoRope::Split {
        crate::device_split3(&s.qkv, &mut s.q, &mut s.k, &mut s.v, rows, INNER)?;
        device_qk_norm_rope(&mut s.q, &w.norms.q_norm, cos, sin, eps, rows, HEADS, ROT_DIM)?;
        device_qk_norm_rope(&mut s.k, &w.norms.k_norm, cos, sin, eps, rows, HEADS, ROT_DIM)?;
    } else {
        tiled::fused_qkv(s, &w.norms, cos, sin, 0, rows, eps)?;
    }
    mark_device(9, _t)?;
    s.attend()?;
    if let Some(t) = trace.as_deref_mut() {
        device_copy(s.attn.as_ref().unwrap_or(&s.v), &mut t.attn, rows * INNER)?;
    }

    let _t = clock.then(std::time::Instant::now);
    let branch = match &mut s.image { Some(img) => &mut img.branch, None => &mut s.k };
    projections.apply(1, s.attn.as_ref().unwrap_or(&s.v), branch, &mut s.q_i8, &mut s.xr, &mut s.sx, &mut s.acc, rows, hadamard, s.kernels)?;
    mark_device(4, _t)?;
    if let Some(t) = trace.as_deref_mut() {
        device_copy(branch, &mut t.proj, rows * hidden)?;
    }
    let _t = clock.then(std::time::Instant::now);
    device_gated_residual(h, branch, gate1, rows, hidden, Some(mod_index))?;
    mark_device(10, _t)?;
    if let Some(t) = trace.as_deref_mut() {
        device_copy(h, &mut t.h_attn, rows * hidden)?;
    }

    // ---- mlp half
    let _t = clock.then(std::time::Instant::now);
    device_copy(h, &mut s.normed, rows * hidden)?;
    mark_device(11, _t)?;
    let _t = clock.then(std::time::Instant::now);
    device_ada_norm(&mut s.normed, None, None, eps, &w.norms.norm2, shift2, scale2, rows, hidden, Some(mod_index))?;
    mark_device(5, _t)?;
    if let Some(t) = trace.as_deref_mut() {
        device_copy(&s.normed, &mut t.h2, rows * hidden)?;
    }

    // fc1 -> [rows, 2*ffn] split into gate/up
    let (gu, act_out, split, branch) = match &mut s.image {
        Some(img) => (&mut img.gu, &mut img.act_out, Some((&mut img.act, &mut img.up)), &mut img.branch),
        None => (&mut s.qkv, &mut s.q, None, &mut s.k),
    };
    let _t = clock.then(std::time::Instant::now);
    projections.apply(2, &s.normed, gu, &mut s.q_i8, &mut s.xr, &mut s.sx, &mut s.acc, rows, hadamard, s.kernels)?;
    mark_device(6, _t)?;
    if let Some(t) = trace.as_deref_mut() {
        device_copy(gu, &mut t.fc1, rows * 2 * FFN)?;
    }
    // gate = gu[:, 0..ffn], up = gu[:, ffn..2*ffn]
    let _t = clock.then(std::time::Instant::now);
    if let Some((gate, up)) = split {
        split2(gu, gate, up, rows, FFN)?;
        device_swiglu(gate, up, act_out, rows * FFN)?;
    } else {
        packed_swiglu(gu, act_out, rows)?;
    }
    mark_device(7, _t)?;
    if let Some(t) = trace.as_deref_mut() {
        device_copy(act_out, &mut t.act, rows * FFN)?;
    }
    let _t = clock.then(std::time::Instant::now);
    projections.apply(3, act_out, branch, &mut s.q_i8, &mut s.xr, &mut s.sx, &mut s.acc, rows, hadamard, s.kernels)?;
    mark_device(8, _t)?;
    if let Some(t) = trace.as_deref_mut() {
        device_copy(branch, &mut t.mlp, rows * hidden)?;
    }
    let _t = clock.then(std::time::Instant::now);
    device_gated_residual(h, branch, gate2, rows, hidden, Some(mod_index))?;
    mark_device(10, _t)?;
    if let Some(t) = trace.as_deref_mut() {
        device_copy(h, &mut t.h_out, rows * hidden)?;
    }
    mark(12, _t_fn);
    Ok(())
}

// Reuse the same attention, residual, SwiGLU and modulation math for both
// image and video. The latter uses the dead rotation/accumulator buffers for
// its per-group scales and rank compensation, without an INT8 expansion.
enum ProjectionSet<'a> {
    Int8(&'a Int8Weights),
    Video(&'a [crate::video_int4::VideoLinear; 4]),
}
impl ProjectionSet<'_> {
    #[allow(clippy::too_many_arguments)]
    fn apply(
        &self,
        index: usize,
        x: &DeviceBuffer,
        out: &mut DeviceBuffer,
        q: &mut DeviceBuffer,
        xr: &mut DeviceBuffer,
        sx: &mut DeviceBuffer,
        acc: &mut Option<DeviceBuffer>,
        rows: usize,
        hadamard: Option<&DeviceBuffer>,
        kernels: DitKernels,
    ) -> Result<usize, String> {
        self.apply_rows(
            index, x, out, q, xr, sx, acc, rows, hadamard, kernels, 0, false,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn apply_rows(
        &self,
        index: usize,
        x: &DeviceBuffer,
        out: &mut DeviceBuffer,
        q: &mut DeviceBuffer,
        xr: &mut DeviceBuffer,
        sx: &mut DeviceBuffer,
        acc: &mut Option<DeviceBuffer>,
        rows: usize,
        hadamard: Option<&DeviceBuffer>,
        kernels: DitKernels,
        first: usize,
        queued: bool,
    ) -> Result<usize, String> {
        match self {
            Self::Int8(w) => {
                let weights = [&w.qkv, &w.out_proj, &w.fc1, &w.fc2];
                gemm(
                    weights[index],
                    x,
                    out,
                    q,
                    xr,
                    sx,
                    acc.as_mut(),
                    rows,
                    hadamard.ok_or("missing image ConvRot basis")?,
                    kernels,
                    first,
                    queued,
                )
            }
            Self::Video(w) => w[index].project_rows(
                x,
                first,
                out,
                rows,
                q,
                xr,
                acc.as_ref().ok_or("missing rank workspace")?,
            ),
        }
    }
}

/// Rotate+quantize, int8 GEMM, epilogue: `out = x @ W^T` in bf16, all on the device.
#[allow(clippy::too_many_arguments)]
fn gemm(
    w: &GpuConvRotWeights,
    x: &DeviceBuffer,
    out: &mut DeviceBuffer,
    q: &mut DeviceBuffer,
    xr: &mut DeviceBuffer,
    sx: &mut DeviceBuffer,
    acc: Option<&mut DeviceBuffer>,
    rows: usize,
    hadamard: &DeviceBuffer,
    kernels: DitKernels,
    first: usize,
    queued: bool,
) -> Result<usize, String> {
    if w.plain {
        if std::env::var("TELA_TRACE_PLAIN").is_ok() {
            eprintln!("plain gemm n={} k={} rows={}", w.n, w.k, rows);
        }
        crate::prepare_plain_rows(x, first, q, sx, rows, w.k)?;
    } else if projection_trace::enabled() {
        projection_trace::prepare(
            x,
            xr,
            q,
            sx,
            (!kernels.fast_rotation).then_some(hadamard),
            rows,
            w.k,
            first,
        )?;
    } else {
        crate::prepare_image_rows(
            x,
            first,
            xr,
            q,
            sx,
            (!kernels.fast_rotation).then_some(hadamard),
            rows,
            w.k,
            None,
            queued,
        )?;
    }
    if kernels.fused_projection {
        image_gemm::run(q, w, sx, out, rows)?;
        return Ok(w.n);
    }
    // The INT8 codes and per-row scales are the only live results of prepare.
    // Both kernels use the default stream; no pointer aliases a live input.
    let acc = acc.unwrap_or(xr);
    let active = kernels.gemm.projection_rows(rows);
    if acc.bytes < active * w.n * F32
        || out.bytes < active * w.n * BF16
        || q.bytes < active * w.k
        || sx.bytes < active * F32
    {
        return Err("short image projection workspace".into());
    }
    unsafe {
        let rc = kernels.gemm.launcher()(
            q.ptr,
            w.codes_ptr(),
            acc.ptr,
            active as std::os::raw::c_int,
            w.n as std::os::raw::c_int,
            w.k as std::os::raw::c_int,
        );
        if rc != 0 {
            return Err(format!("{:?} gemm failed: {rc}", kernels.gemm));
        }
    }
    device_epilogue(acc, sx, w.scale_buf(), None, out, active, w.n)?;
    Ok(w.n)
}

/// Split `[rows, 2*w]` into two `[rows, w]` halves.
fn split2(src: &DeviceBuffer, a: &mut DeviceBuffer, b: &mut DeviceBuffer, rows: usize, w: usize) -> Result<(), String> {
    // reuse split3's semantics with a two-way split: copy halves with a strided kernel
    crate::device_split2(src, a, b, rows, w)
}


