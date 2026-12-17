//! H3 video sampling. Keep branch conditions, stream latents, sampler updates
//! and the final projections on the GPU for the lifetime of a request.
use crate::{
    dev_block::{DevBlockScratch, VideoPlan, HIDDEN},
    hip_error,
    video_block::{JointLayout, VideoBlock},
    video_execution::{Chunk, VideoExecution},
    video_kitchen::Packing,
    DeviceBuffer,
};
use std::{ffi::c_void, sync::Arc};
use tela_core::{
    video::{Geometry, VideoDit, BLOCKS},
    MappedSafeTensors,
};

mod dub;
mod extend;
mod pika;
mod ref2va;
mod step_cache;
mod swap;
mod swap_memory;
pub use dub::{audio_update_args, blend_fixed_video, sample_dub, DubSample};
pub(crate) use extend::ExtendBranches;
pub(crate) use ref2va::{sample_ref2va, Ref2vaSample};
pub use step_cache::StepCache;
pub(crate) use swap::{sample_edit, sample_swap, EditSample, SwapReport, SwapSample};

type In = *const c_void;
type Out = *mut c_void;
type Result<T> = std::result::Result<T, String>;
extern "C" {
    fn tela_video_euler(
        x: Out,
        pos: In,
        neg: In,
        count: i32,
        a: f32,
        b: f32,
        cfg: f32,
        gain: f32,
        invalid: Out,
    ) -> i32;
    fn tela_video_final_modulation(curve: *const f32, weight: In, bias: In, output: Out) -> i32;
    fn tela_video_middle_frame(video: In, preview: Out, frames: i32, area: i32) -> i32;
    fn tela_video_embed(
        x: In,
        w: In,
        b: In,
        h: Out,
        packed: Out,
        projected: Out,
        rows: i32,
        width: i32,
        channels: i32,
        carry: f32,
        tile: i32,
    ) -> i32;
    fn tela_video_head(
        h: In,
        norm: In,
        affine: In,
        w: In,
        b: In,
        x: In,
        y: Out,
        temp: Out,
        rows_out: Out,
        rows: i32,
        width: i32,
        channels: i32,
        sv: f32,
        sa: f32,
        scale: f32,
        tile: i32,
    ) -> i32;
}
fn checked(code: i32) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(hip_error(code))
    }
}
fn bits(v: f32) -> u16 {
    (tela_core::to_bf16(v).to_bits() >> 16) as u16
}

pub struct Latents {
    /// Channel-first [24, latent_frames, H/16, W/16].
    pub video: Vec<f32>,
    /// Channel-first [32, 2, ticks].
    pub audio: Vec<f32>,
}
/// Optional sampling hooks for H3 video region inpainting. The ordinary
/// generation path leaves this `None` and keeps its existing kernels.
#[derive(Clone, Copy)]
pub(crate) struct InpaintSampling<'a> {
    pub clean_video: &'a [f32],
    pub mask_video: Option<&'a [f32]>,
    /// Unscaled canvas audio base latent; `Some` locks audio to this canvas.
    pub audio_base: Option<&'a [f32]>,
    pub grid: &'a [tela_core::video::VideoStep],
    pub aug: f32,
}
/// Explicit grid and canvas for one stage of a latent-upscaler two-stage run.
#[derive(Clone, Copy)]
pub(crate) struct StageSampling<'a> {
    /// Sigma ladder to execute. Stage-1 early stop passes only its run steps.
    pub grid: &'a [tela_core::video::VideoStep],
    /// Return the CFG-combined clean prediction of the last step without
    /// updating the latent (stage-1 split stop).
    pub early_stop: bool,
    /// Channel-first `[24, T, H, W]` clean video canvas for stage 2.
    pub clean_video: Option<&'a [f32]>,
    /// Unscaled `[32, 2, ticks]` clean audio canvas for stage 2.
    pub clean_audio_unscaled: Option<&'a [f32]>,
    /// Pin the audio stream to `clean_audio_unscaled` (refine stage 2).
    pub locked_audio: bool,
    /// First 1-based global step index minus one for progress events.
    pub step_offset: usize,
    /// Global progress denominator (0 keeps the stage-local step count).
    pub total_steps: usize,
    /// Full schedule step count used by the step-cache gate.
    pub schedule_steps: usize,
}
#[derive(Clone, Copy)]
pub struct Timestep {
    pub video: f32,
    pub audio: f32,
    pub audio_scale: f32,
}
// Keep full geometry for pack/unpack, but split independent FP32 projections
// when compact CK scratch cannot hold all rows. Align interior GEMM tiles.
fn stream_tile(rows: usize, bytes: usize) -> Result<i32> {
    let capacity = bytes / (HIDDEN * 4);
    let n = if capacity >= rows {
        rows
    } else {
        capacity / 16 * 16
    };
    if n == 0 || rows > 65535 {
        return Err("invalid stream projection capacity".into());
    }
    Ok(n as i32)
}
// A stream owns its fixed projections, current latent and one clean prediction
// per CFG branch. Its offset depends on the selected prompt, not on the step.
struct Stream {
    rows: usize,
    channels: usize,
    latent: DeviceBuffer,
    /// Optional masked model input for inpaint; ordinary streams read `latent`.
    input: Option<DeviceBuffer>,
    positive: DeviceBuffer,
    negative: Option<DeviceBuffer>,
    embed_w: DeviceBuffer,
    embed_b: DeviceBuffer,
    head_w: DeviceBuffer,
    head_b: DeviceBuffer,
}
impl Stream {
    fn new(
        st: &MappedSafeTensors,
        model: &VideoDit,
        kind: &str,
        rows: usize,
        x: &[f32],
        guided: bool,
    ) -> Result<Self> {
        let channels = if kind == "video" { 96 } else { 32 };
        if x.len() != rows * channels {
            return Err(format!("incorrect {kind} latent dimensions"));
        }
        let get = |name: &str, n| values(st, model, name, n);
        let matrix = |name: &str| {
            DeviceBuffer::upload(
                &get(name, HIDDEN * channels)?
                    .into_iter()
                    .map(bits)
                    .collect::<Vec<_>>(),
            )
        };
        let bias: Vec<_> = get(&format!("{kind}_patch_proj.bias"), HIDDEN)?
            .into_iter()
            .map(tela_core::to_bf16)
            .collect();
        let bytes = x.len() * 4;
        Ok(Self {
            rows,
            channels,
            latent: DeviceBuffer::upload(x)?,
            input: None,
            positive: DeviceBuffer::new(bytes)?,
            negative: guided.then(|| DeviceBuffer::new(bytes)).transpose()?,
            embed_w: matrix(&format!("{kind}_patch_proj.weight"))?,
            embed_b: DeviceBuffer::upload(&bias)?,
            head_w: matrix(&format!("final_layer.{kind}_out.weight"))?,
            head_b: DeviceBuffer::upload(&get(&format!("final_layer.{kind}_out.bias"), channels)?)?,
        })
    }
    fn hidden(&self, h: &DeviceBuffer, offset: usize) -> Result<Out> {
        if (offset + self.rows) * HIDDEN * 2 > h.bytes {
            return Err("invalid video stream offset".into());
        }
        Ok(unsafe { h.ptr.cast::<u16>().add(offset * HIDDEN).cast() })
    }
    fn enable_input(&mut self) -> Result<()> {
        if self.input.is_none() {
            self.input = Some(DeviceBuffer::new(self.latent.bytes)?);
        }
        Ok(())
    }
    fn source_ptr(&self) -> In {
        self.input.as_ref().unwrap_or(&self.latent).ptr as *const c_void
    }
    fn embed(
        &self,
        h: &mut DeviceBuffer,
        offset: usize,
        width: usize,
        carry: f32,
        scratch: &mut DevBlockScratch,
    ) -> Result<()> {
        let (projected, packed) = scratch.stream_temp();
        if packed.bytes < self.latent.bytes {
            return Err("insufficient video embedding workspace".into());
        }
        let source = self.source_ptr();
        checked(unsafe {
            tela_video_embed(
                source,
                self.embed_w.ptr,
                self.embed_b.ptr,
                self.hidden(h, offset)?,
                packed.ptr,
                projected.ptr,
                self.rows as i32,
                width as i32,
                self.channels as i32,
                carry,
                stream_tile(self.rows, projected.bytes)?,
            )
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn head(
        &mut self,
        h: &DeviceBuffer,
        offset: usize,
        norm: &DeviceBuffer,
        affine: &DeviceBuffer,
        width: usize,
        t: Timestep,
        scratch: &mut DevBlockScratch,
        negative: bool,
    ) -> Result<()> {
        let (temp, rows) = scratch.stream_temp();
        if rows.bytes < self.latent.bytes {
            return Err("insufficient video head workspace".into());
        }
        let input = self.hidden(h, offset)?;
        let source = self.source_ptr();
        let output = if negative {
            self.negative
                .as_mut()
                .ok_or("missing negative video prediction")?
        } else {
            &mut self.positive
        };
        checked(unsafe {
            tela_video_head(
                input,
                norm.ptr,
                affine.ptr,
                self.head_w.ptr,
                self.head_b.ptr,
                source,
                output.ptr,
                temp.ptr,
                rows.ptr,
                self.rows as i32,
                width as i32,
                self.channels as i32,
                t.video,
                t.audio,
                t.audio_scale,
                stream_tile(self.rows, temp.bytes)?,
            )
        })
    }
    fn update(
        &mut self,
        ratio: f64,
        cfg: f32,
        gain: f32,
        invalid: &mut DeviceBuffer,
    ) -> Result<()> {
        checked(unsafe {
            tela_video_euler(
                self.latent.ptr,
                self.positive.ptr,
                self.negative
                    .as_ref()
                    .filter(|_| cfg > 1.)
                    .map_or(std::ptr::null(), |v| v.ptr),
                (self.latent.bytes / 4) as i32,
                ratio as f32,
                (1. - ratio) as f32,
                cfg,
                gain,
                invalid.ptr,
            )
        })
    }
}

fn values(st: &MappedSafeTensors, model: &VideoDit, name: &str, n: usize) -> Result<Vec<f32>> {
    let v = st
        .f32_any(&model.tensor_name(st, name)?)
        .map_err(|e| e.to_string())?;
    if v.len() != n {
        return Err(format!("invalid {name} size"));
    }
    Ok(v)
}

fn download_finite(buffer: &DeviceBuffer) -> Result<Vec<f32>> {
    let mut v = vec![0f32; buffer.bytes / 4];
    buffer.download(&mut v)?;
    if !v.iter().all(|x| x.is_finite()) {
        return Err("non-finite video model output".into());
    }
    Ok(v)
}

struct Condition {
    forced_audio: bool,
    layout: Arc<JointLayout>,
    layout_no_kf: Option<Arc<JointLayout>>,
    keyframe_until: f32,
    keyframe_video_rows: usize,
    text: DeviceBuffer,
    references: Option<Arc<DeviceBuffer>>,
    audio_references: Option<Arc<DeviceBuffer>>,
}
impl Condition {
    fn new(
        st: &MappedSafeTensors,
        model: &VideoDit,
        g: &Geometry,
        text: &[f32],
        other: Option<&Self>,
    ) -> Result<Self> {
        let rows = text.len() / HIDDEN;
        let layout = match other.filter(|v| v.text.bytes == text.len() * 2) {
            Some(v) => v.layout.clone(),
            None => Arc::new(JointLayout::new(st, model, g, rows)?),
        };
        Ok(Self {
            layout,
            layout_no_kf: None,
            keyframe_until: 0.,
            keyframe_video_rows: 0,
            forced_audio: false,
            references: None,
            audio_references: None,
            text: DeviceBuffer::upload(&text.iter().copied().map(bits).collect::<Vec<_>>())?,
        })
    }
    fn active_layout(&self, sigma: f32) -> (&JointLayout, usize) {
        if self.keyframe_until > 0. && self.layout_no_kf.is_some() && sigma < self.keyframe_until {
            (
                self.layout_no_kf.as_deref().expect("checked layout"),
                self.keyframe_video_rows,
            )
        } else {
            (&self.layout, 0)
        }
    }
}

/// Prefix tags are branch-specific. The fixed video-VAE rows are shared
/// even when the positive and negative text lengths differ.
pub(crate) struct PictureBranches<'a> {
    pub encoded: &'a tela_core::video_condition::EncodedPictures,
    pub positive: &'a [i32],
    pub negative: Option<&'a [i32]>,
}
impl PictureBranches<'_> {
    fn rows(&self, g: &Geometry, text: &[f32], neg: Option<&[f32]>) -> Result<usize> {
        let plan = self.encoded.plan();
        let target = plan.target();
        if (g.width, g.height, g.frames) != (target.width, target.height, target.frames)
            || self.positive.len() * HIDDEN != text.len()
            || self.negative.map(|tags| tags.len() * HIDDEN) != neg.map(|v| v.len())
            || self.encoded.patches().len() != plan.rows() * 96
        {
            return Err("video image conditions do not match target or CFG branches".into());
        }
        let max = self
            .positive
            .len()
            .max(self.negative.map_or(0, |x| x.len()));
        plan.joint_rows(max)
    }
    fn upload(
        &self,
        st: &MappedSafeTensors,
        model: &VideoDit,
        text: &[f32],
        neg: Option<&[f32]>,
    ) -> Result<(Condition, Option<Condition>)> {
        let patches = Arc::new(DeviceBuffer::upload(self.encoded.patches())?);
        let branch = |data: &[f32], tags: &[i32]| -> Result<Condition> {
            Ok(Condition {
                forced_audio: false,
                layout: Arc::new(JointLayout::pictures(st, model, self.encoded.plan(), tags)?),
                layout_no_kf: None,
                keyframe_until: 0.,
                keyframe_video_rows: 0,
                text: DeviceBuffer::upload(&data.iter().copied().map(bits).collect::<Vec<_>>())?,
                references: Some(patches.clone()),
                audio_references: None,
            })
        };
        Ok((
            branch(text, self.positive)?,
            neg.zip(self.negative)
                .map(|(x, t)| branch(x, t))
                .transpose()?,
        ))
    }
}

/// Conditioning carried into the shared video sampler. `None` keeps the
/// original text/target layout, `Pictures` keeps FL2VA/Ref2VA unchanged and
/// `Extend` adds temporal continuation reference rows.
pub(crate) enum Conditioning<'a> {
    None,
    Pictures(PictureBranches<'a>),
    Extend(ExtendBranches<'a>),
}

fn sequence_rows(g: &Geometry, text: &[f32], neg: Option<&[f32]>) -> Result<usize> {
    let geo = Geometry::new(g.width, g.height, g.frames)?;
    if (geo.video_rows, geo.audio_ticks, geo.latent_frames)
        != (g.video_rows, g.audio_ticks, g.latent_frames)
    {
        return Err("invalid video grid".into());
    }
    let mut max_rows = 0;
    for prompt in std::iter::once(text).chain(neg) {
        if prompt.is_empty() || prompt.len() % HIDDEN != 0 {
            return Err("invalid video conditioning".into());
        }
        max_rows = max_rows.max(prompt.len() / HIDDEN);
    }
    let rows = g.target_rows() + max_rows;
    if rows > 65535 {
        return Err("invalid video sequence".into());
    }
    Ok(rows)
}

struct FinalLayer {
    norm: DeviceBuffer,
    weight: DeviceBuffer,
    bias: DeviceBuffer,
    affine: DeviceBuffer,
}
impl FinalLayer {
    fn new(st: &MappedSafeTensors, model: &VideoDit) -> Result<Self> {
        let get = |key: &str, n| values(st, model, key, n);
        Ok(Self {
            norm: DeviceBuffer::upload(
                &get("final_layer.norm.weight", HIDDEN)?
                    .into_iter()
                    .map(bits)
                    .collect::<Vec<_>>(),
            )?,
            weight: DeviceBuffer::upload(&get(
                "final_layer.adaln_proj.linear.weight",
                HIDDEN * 2 * 8,
            )?)?,
            bias: DeviceBuffer::upload(&get("final_layer.adaln_proj.linear.bias", HIDDEN * 2)?)?,
            affine: DeviceBuffer::new(HIDDEN * 2 * 4)?,
        })
    }
    fn project(&mut self, curve: [f32; 8]) -> Result<()> {
        checked(unsafe {
            tela_video_final_modulation(
                curve.as_ptr(),
                self.weight.ptr,
                self.bias.ptr,
                self.affine.ptr,
            )
        })
    }
}

pub use crate::dev_block::Attention as VideoAttention;

// Resident projections, four BF16 norm vectors and the FP32 AdaLN
// weight/bias. Round the largest block up to a whole MiB.
fn slot_bytes(model: &VideoDit) -> Result<usize> {
    Ok(slot_capacity(&block_payloads(model)?))
}

fn slot_capacity(payloads: &[usize; BLOCKS]) -> usize {
    payloads.iter().max().unwrap().next_multiple_of(1 << 20)
}

// Unrounded H2D bytes per block for the unaccelerated, adapter-free path.
fn block_payloads(model: &VideoDit) -> Result<[usize; BLOCKS]> {
    if model.layers.len() != 4 * BLOCKS {
        return Err("incomplete video layers".into());
    }
    let mut payloads = [0; BLOCKS];
    for (payload, layer) in payloads.iter_mut().zip(model.layers.as_chunks::<4>().0) {
        let mut bytes = 2 * (2 * HIDDEN + 2 * 128) + 3 * 6 * HIDDEN * 9 * 4;
        for (p, (_, n, k)) in layer.iter().zip(tela_core::video::LINEARS) {
            if (p.n, p.k) != (n, k)
                || !matches!(p.group, 64 | 128 | 256)
                || !(8..=64).contains(&p.rank)
            {
                return Err("invalid video layer for VRAM planning".into());
            }
            bytes += n * k / 2 + 2 * n * (k / p.group) + 2 * k + 2 * p.rank * (k + n);
        }
        *payload = bytes;
    }
    Ok(payloads)
}

fn retained(slots: usize) -> Option<usize> {
    if slots >= BLOCKS {
        Some(BLOCKS)
    } else {
        slots.checked_sub(1)
    }
}

// Input and output projections borrow QKV storage outside the block loop.
// Count hidden BF16 rows, both 48-channel FP32 angle tables, modulation
// indices, latent and two prediction buffers (at most 96 channels each).
// The 512 MiB allowance also covers the second position table (<=25 MiB),
// both 1536-token multimodal prompts, final projection weights and transfer workspaces.
fn working_bytes(plan: VideoPlan) -> usize {
    plan.bytes() + plan.rows * (HIDDEN * 2 + 2 * 48 * 4 + 4 + 3 * 96 * 4) + (512 << 20)
}

/// Payload and admission estimates for a single joint sequence. Describes
/// the DiT stage only. Text, reference encoding and VAE run separately.
pub struct VideoMemory {
    pub tile_rows: usize,
    pub scratch_bytes: usize,
    pub ck_compact: bool,
    pub ck_packing: &'static str,
    pub shared_bytes: usize,
    pub working_bytes: usize,
    pub slot_bytes: usize,
    pub free_for_full_residency: usize,
}
const VIDEO_RESERVE: usize = 2 << 30;
impl VideoMemory {
    fn planned(slot_bytes: usize, plan: VideoPlan) -> Self {
        let working_bytes = working_bytes(plan);
        Self {
            tile_rows: plan.tile,
            scratch_bytes: plan.bytes(),
            ck_compact: plan.ck_packing.compact(),
            ck_packing: plan.ck_packing.name(),
            shared_bytes: plan.shared,
            working_bytes,
            slot_bytes,
            free_for_full_residency: VIDEO_RESERVE + working_bytes + slot_bytes * BLOCKS,
        }
    }
    pub fn estimate(
        model: &VideoDit,
        rows: usize,
        chunk: usize,
        reuse_packed_v: bool,
    ) -> Result<Self> {
        let plan = VideoPlan::new(rows, chunk)?;
        Ok(Self::planned(
            slot_bytes(model)?,
            if reuse_packed_v {
                plan.reuse_packed_v()
            } else {
                plan
            },
        ))
    }
    pub fn automatic(
        model: &VideoDit,
        rows: usize,
        reuse_packed_v: bool,
        free: usize,
        limit: Option<usize>,
    ) -> Result<Self> {
        Ok(Self::choose(
            model,
            rows,
            reuse_packed_v,
            free,
            limit,
            Chunk::Auto,
            0,
            Packing::Separate,
            0,
        )?
        .1)
    }
    /// Use the same attention workspace and reuse policy as production. In
    /// particular SOL also needs the per-head block lists and pooled terms.
    pub fn for_attention(
        model: &VideoDit,
        rows: usize,
        attention: VideoAttention,
        free: usize,
        limit: Option<usize>,
        execution: VideoExecution,
    ) -> Result<Self> {
        Ok(Self::attention_plan(model, rows, attention, free, limit, execution)?.1)
    }
    fn attention_plan(
        model: &VideoDit,
        rows: usize,
        attention: VideoAttention,
        free: usize,
        limit: Option<usize>,
        execution: VideoExecution,
    ) -> Result<(VideoPlan, Self)> {
        execution.validate_model(model)?;
        let kitchen = crate::video_kitchen::Kernel::for_attention(attention);
        let reuse = attention == VideoAttention::Int8
            || ((attention == VideoAttention::Bf16Wmma || kitchen.is_some()) && execution.reuse_v);
        // Between blocks QKV is dead. Reserve enough capacity to pack one
        // projection directly from the same buffer, even on small shapes.
        let packing = execution.ck_packing.effective(kitchen);
        let mut extra = kitchen
            .map(|k| {
                k.plan(rows, crate::dev_block::HEADS, packing)
                    .map(|(size, _)| size)
            })
            .transpose()?
            .unwrap_or(0)
            .max(execution.panel_bytes());
        // Early dense and later routed steps share Q, K, V and scratch.
        // Size both before reserving resident weights, even for a short tail.
        if attention == VideoAttention::KitchenSolTiled && execution.preset.dense_steps(rows) > 0 {
            let dense = crate::video_kitchen::Kernel::DenseTiled;
            extra = extra.max(
                dense
                    .plan(
                        rows,
                        crate::dev_block::HEADS,
                        packing.effective(Some(dense)),
                    )?
                    .0,
            );
        }
        Self::choose(
            model,
            rows,
            reuse,
            free,
            limit,
            execution.chunk,
            extra,
            packing,
            execution.lora_block_bytes,
        )
    }
    // Ordinarily retain the largest tile on ties. Compact CK prefers a smaller
    // workspace down to 4096 rows when residency is equal. Smaller tiles are
    // still allowed to win on residency, never on footprint alone.
    #[allow(clippy::too_many_arguments)]
    fn choose(
        model: &VideoDit,
        rows: usize,
        reuse_packed_v: bool,
        free: usize,
        limit: Option<usize>,
        chunk: Chunk,
        attention_bytes: usize,
        packing: Packing,
        lora_bytes: usize,
    ) -> Result<(VideoPlan, Self)> {
        let slot = (slot_bytes(model)? + lora_bytes).next_multiple_of(1 << 20);
        let compact = packing.compact();
        let candidate = |n| -> Result<(VideoPlan, Self)> {
            let plan = VideoPlan::new(rows, n)?.with_workspace(attention_bytes, packing);
            let plan = if reuse_packed_v {
                plan.reuse_packed_v()
            } else {
                plan
            };
            Ok((plan, Self::planned(slot, plan)))
        };
        if let Chunk::Fixed(n) = chunk {
            return candidate(n);
        }
        let mut best = candidate(0)?;
        let mut keep = best.1.resident_blocks(free, limit);
        for n in [16384, 8192, 4096, 2048, 1024] {
            if keep == Some(BLOCKS) && (!compact || n < 4096) {
                break;
            }
            if n >= rows {
                continue;
            }
            let next = candidate(n)?;
            let count = next.1.resident_blocks(free, limit);
            if count > keep
                || (compact
                    && count.is_some()
                    && count == keep
                    && n >= 4096
                    && next.1.working_bytes < best.1.working_bytes)
            {
                best = next;
                keep = count;
            }
        }
        Ok(best)
    }
    /// Planning-only Windows 16 GiB scenario, using the same policy as a
    /// live render. A None result keeps the standard resident_blocks plan.
    pub fn windows_fast_prefix(
        &self,
        model: &VideoDit,
        free: usize,
        total: usize,
        limit: Option<usize>,
        execution: VideoExecution,
    ) -> Option<usize> {
        self.slot_plan(model, free, total, limit, execution).0
    }
    fn slot_plan(
        &self,
        model: &VideoDit,
        free: usize,
        total: usize,
        limit: Option<usize>,
        execution: VideoExecution,
    ) -> (Option<usize>, &'static str) {
        // The 7900 GRE pressure control kept new tail allocations fast with
        // 42 live weight sets. Reserve an extra 1.5 GiB on the measured
        // Windows configuration. The dynamic slot is already in the budget.
        if !execution.is_accelerated() || !execution.pinned {
            return (None, "standard");
        }
        if !execution.preset.is_czx() && (!execution.lora_packed || execution.lora_block_bytes == 0)
        {
            return (None, "no_packed_adapter");
        }
        if limit.is_some() {
            return (None, "explicit_budget");
        }
        if !(15 << 30..=16 << 30).contains(&total) || free > total {
            return (None, "device_capacity");
        }
        if free < 15 << 30 {
            return (None, "free_below_15g");
        }
        let Some(normal) = self.resident_blocks(free, limit) else {
            return (None, "no_capacity");
        };
        if normal == BLOCKS {
            return (None, "fully_resident");
        }
        let Some(guarded) = self.resident_blocks(free.saturating_sub(1536 << 20), limit) else {
            return (None, "no_capacity");
        };
        if guarded == 0 || guarded >= normal || model.layers.len() != BLOCKS * 4 {
            return (None, "no_capacity");
        }
        let mut blocks = model.layers[guarded * 4..].chunks_exact(4);
        let Some(first) = blocks.next() else {
            return (None, "no_capacity");
        };
        if !blocks.all(|row| {
            row.iter()
                .zip(first)
                .all(|(x, y)| (x.n, x.k, x.rank, x.group) == (y.n, y.k, y.rank, y.group))
        }) {
            return (None, "mixed_layout");
        }
        (Some(guarded), "early_reuse")
    }
    pub fn resident_blocks(&self, free: usize, limit: Option<usize>) -> Option<usize> {
        let cap = free
            .saturating_sub(VIDEO_RESERVE)
            .min(limit.unwrap_or(usize::MAX));
        retained(cap.saturating_sub(self.working_bytes) / self.slot_bytes)
    }
}

/// The moving workspace and the streaming slot are budgeted separately from
/// the reusable prefix. Always release the cache before loading the codecs.
#[derive(Default)]
struct BlockCache {
    adapter: Option<Arc<crate::video_lora::Adapter>>,
    blocks: Vec<VideoBlock>,
    stream_slot: Option<(usize, VideoBlock)>,
    early_slot: bool,
    slot_policy: &'static str,
    free_at_plan: usize,
    plan: Option<VideoPlan>,
    execution: VideoExecution,
    attention: VideoAttention,
    limit: usize,
    pub loads: usize,
    pub hits: usize,
}
impl BlockCache {
    fn attach_adapter(&self, block: &mut VideoBlock, index: usize) -> Result<()> {
        if let Some(adapter) = &self.adapter {
            if self.execution.lora_packed {
                block.attach_packed(
                    &adapter.packed_block(index)?,
                    self.execution.lora_kernel,
                    None,
                )?;
            } else {
                block.attach_lora(adapter, index, self.execution.lora_kernel)?;
            }
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn planned(
        rows: usize,
        model: &VideoDit,
        attention: VideoAttention,
        vram: Option<usize>,
        execution: VideoExecution,
        history_bytes: usize,
        can_preload: bool,
        capacity: impl FnOnce() -> (u64, u64),
    ) -> Result<Self> {
        if !(1..=65535).contains(&rows) {
            return Err("invalid video sequence".into());
        }
        let (free, total) = capacity();
        // Reserve history from both physical capacity and the user's cap.
        let free = (free as usize).saturating_sub(history_bytes);
        let limit = vram.map(|v| v.saturating_sub(history_bytes));
        let (plan, budget) =
            VideoMemory::attention_plan(model, rows, attention, free, limit, execution)?;
        let (early, slot_policy) = if !execution.is_accelerated() {
            (None, "standard")
        } else if !cfg!(windows) {
            (None, "non_windows")
        } else if !can_preload || attention != VideoAttention::KitchenSolTiled {
            (None, "not_preloadable")
        } else {
            budget.slot_plan(model, free, total as usize, limit, execution)
        };
        let count = early
            .or_else(|| budget.resident_blocks(free, limit))
            .ok_or_else(|| format!("insufficient video VRAM budget for {rows} rows"))?;
        eprintln!(
            "Video VRAM {} MiB free, {} MiB working, retaining {count}/50 blocks ({} MiB per slot), attention {:?}, rows={rows} tile={}",
            (free+history_bytes) >> 20, (budget.working_bytes+history_bytes) >> 20, budget.slot_bytes >> 20, attention, plan.tile
        );
        Ok(Self {
            limit: count,
            early_slot: early.is_some(),
            slot_policy,
            free_at_plan: free + history_bytes,
            attention,
            execution,
            plan: Some(plan),
            ..Self::default()
        })
    }
}
// The caller supplies the layout for each branch. Buffers remain live until
// both CFG predictions have been consumed and the final latents downloaded.
struct Denoiser<'a> {
    st: &'a MappedSafeTensors,
    model: &'a VideoDit,
    audio: Stream,
    video: Stream,
    head: FinalLayer,
    width: usize,
    hidden: DeviceBuffer,
    scratch: DevBlockScratch,
    cache: BlockCache,
    inpaint: Option<InpaintState>,
    locked_audio: Option<Vec<f32>>,
}

struct InpaintState {
    noise_video: DeviceBuffer,
    clean_video: DeviceBuffer,
    mask_video: Option<DeviceBuffer>,
    audio_base: Option<Vec<f32>>,
    aug: f32,
}
enum BlockEvent {
    Load,
    Loaded,
    Forward,
    Forwarded,
}

impl<'a> Denoiser<'a> {
    fn new(
        st: &'a MappedSafeTensors,
        model: &'a VideoDit,
        g: &Geometry,
        x: &Latents,
        rows: usize,
        guided: bool,
        cache: BlockCache,
    ) -> Result<Self> {
        let mut scratch = match cache.plan {
            Some(plan) => DevBlockScratch::with_plan(rows, plan)?,
            None => {
                let mut plan = VideoPlan::new(rows, cache.execution.diagnostic_chunk())?;
                plan.shared = plan.shared.max(cache.execution.panel_bytes());
                DevBlockScratch::with_plan(rows, plan)?
            }
        };
        scratch.video_rope = cache.execution.rope;
        scratch.staged_scales = cache.execution.staged_scales;
        scratch.video_prefetch = cache.execution.attn_prefetch;
        scratch.kernels.attention = cache.attention;
        Ok(Self {
            st,
            model,
            width: g.width / 16,
            audio: Stream::new(st, model, "audio", g.audio_ticks * 2, &x.audio, guided)?,
            video: Stream::new(st, model, "video", g.video_rows, &x.video, guided)?,
            head: FinalLayer::new(st, model)?,
            hidden: DeviceBuffer::new(rows * HIDDEN * 2)?,
            scratch,
            cache,
            inpaint: None,
            locked_audio: None,
        })
    }
    fn enable_locked_audio(&mut self, base: &[f32]) -> Result<()> {
        let audio_floats = self.audio.latent.bytes / 4;
        if base.len() != audio_floats || !base.iter().all(|v| v.is_finite()) {
            return Err("invalid locked audio latent".into());
        }
        self.audio.enable_input()?;
        self.locked_audio = Some(base.to_vec());
        Ok(())
    }
    fn enable_inpaint(
        &mut self,
        noise_video: &[f32],
        clean_video: &[f32],
        mask_video: Option<&[f32]>,
        audio_base: Option<&[f32]>,
        aug: f32,
    ) -> Result<()> {
        let video_floats = self.video.latent.bytes / 4;
        let audio_floats = self.audio.latent.bytes / 4;
        if noise_video.len() != video_floats
            || clean_video.len() != video_floats
            || mask_video.is_some_and(|m| m.len() != video_floats)
            || audio_base.is_some_and(|a| a.len() != audio_floats)
            || !aug.is_finite()
            || !(0. ..=1.).contains(&aug)
        {
            return Err("invalid inpaint sampling inputs".into());
        }
        if mask_video.is_some() {
            self.video.enable_input()?;
        }
        if audio_base.is_some() {
            self.audio.enable_input()?;
        }
        let state = InpaintState {
            noise_video: DeviceBuffer::upload(noise_video)?,
            clean_video: DeviceBuffer::upload(clean_video)?,
            mask_video: mask_video.map(DeviceBuffer::upload).transpose()?,
            audio_base: audio_base.map(|v| v.to_vec()),
            aug,
        };
        self.inpaint = Some(state);
        Ok(())
    }
    fn prepare_inpaint(&mut self, step: &tela_core::video::VideoStep) -> Result<()> {
        let Self {
            inpaint,
            video,
            audio,
            locked_audio,
            ..
        } = self;
        if let Some(state) = inpaint.as_ref() {
            if let (Some(mask), Some(input)) = (&state.mask_video, video.input.as_mut()) {
                crate::video_inpaint::mask_input(
                    &video.latent,
                    &state.noise_video,
                    &state.clean_video,
                    mask,
                    input,
                    state.aug,
                )?;
            }
            if let (Some(base), Some(input)) = (&state.audio_base, audio.input.as_mut()) {
                let values = tela_core::video_inpaint::forced_audio_step(base, step);
                input.write_slice(0, &values)?;
            }
        }
        if let (Some(base), Some(input)) = (locked_audio.as_ref(), audio.input.as_mut()) {
            let values = tela_core::video_inpaint::forced_audio_step(base, step);
            input.write_slice(0, &values)?;
        }
        Ok(())
    }
    fn mask_prediction(&mut self, negative: bool) -> Result<()> {
        let Self { inpaint, video, .. } = self;
        let Some(state) = inpaint.as_ref() else {
            return Ok(());
        };
        let Some(mask) = &state.mask_video else {
            return Ok(());
        };
        let input = video
            .input
            .as_ref()
            .ok_or("missing inpaint video input buffer")?;
        let denoised = if negative {
            video
                .negative
                .as_mut()
                .ok_or("missing negative video prediction")?
        } else {
            &mut video.positive
        };
        crate::video_inpaint::velocity_mask(input, mask, denoised)
    }
    fn update_video(
        &mut self,
        ratio: f64,
        cfg: f32,
        gain: f32,
        invalid: &mut DeviceBuffer,
    ) -> Result<()> {
        if self
            .inpaint
            .as_ref()
            .is_some_and(|state| state.mask_video.is_some())
        {
            let Self { inpaint, video, .. } = self;
            let state = inpaint.as_ref().expect("checked mask state");
            let mask = state.mask_video.as_ref().expect("checked mask buffer");
            return crate::video_inpaint::euler_update(
                &mut video.latent,
                &video.positive,
                video.negative.as_ref().filter(|_| cfg > 1.),
                &state.clean_video,
                mask,
                ratio,
                cfg,
                gain,
                invalid,
            );
        }
        self.video.update(ratio, cfg, gain, invalid)
    }
    fn load_block(&mut self, index: usize) -> Result<VideoBlock> {
        let mut block = VideoBlock::upload_staged(
            self.st,
            self.model,
            index,
            self.cache.execution,
            None,
            Some(self.scratch.stream_temp().0),
        )?;
        self.cache.attach_adapter(&mut block, index)?;
        Ok(block)
    }
    fn preload(&mut self, path: &std::path::Path) -> Result<()> {
        let packed = self
            .cache
            .adapter
            .as_deref()
            .filter(|_| self.cache.execution.lora_packed);
        let mut blocks = crate::video_preload::load(
            path,
            self.st,
            self.model,
            self.cache.execution,
            self.cache.limit,
            self.scratch.stream_temp().0,
            packed,
        )?;
        if !self.cache.execution.lora_packed {
            for (index, block) in blocks.iter_mut().enumerate() {
                self.cache.attach_adapter(block, index)?;
            }
        }
        self.cache.blocks = blocks;
        Ok(())
    }
    /// Allocate before the resident prefix so the repeatedly read weights
    /// occupy an early slot. The first use needs no second host transfer.
    fn preload_slot(&mut self, path: &std::path::Path) -> Result<()> {
        let first = self.cache.limit;
        if first >= BLOCKS
            || !self.cache.execution.is_accelerated()
            || self.cache.adapter.is_none() != self.cache.execution.preset.is_czx()
            || !self.cache.blocks.is_empty()
            || self.cache.stream_slot.is_some()
        {
            return Err("invalid fast slot state".into());
        }
        self.cache.stream_slot = Some((first, self.load_block(first)?));
        self.preload(path)
    }
    fn refresh_slot(&mut self, index: usize) -> Result<()> {
        let (_, slot) = self.cache.stream_slot.take().ok_or("missing fast slot")?;
        let adapter = self.cache.adapter.as_deref();
        let slot = slot.refill_fast(
            self.st,
            self.model,
            index,
            adapter,
            self.scratch.stream_temp().0,
        )?;
        self.cache.stream_slot = Some((index, slot));
        Ok(())
    }
    fn embed_inputs(&mut self, prompt: &Condition, t: Timestep) -> Result<()> {
        if !(t.video > 0. && t.video <= 1. && t.audio > 0. && t.audio <= 1.)
            || !t.audio_scale.is_finite()
            || t.audio_scale <= 0.
        {
            return Err("invalid video sigma".into());
        }
        let (layout, skip_rows) = prompt.active_layout(t.video);
        let audio_start = prompt.text.bytes / (HIDDEN * 2);
        let video_start = audio_start + self.audio.rows;
        self.scratch.set_video_rows(layout.rows())?;
        self.scratch.video_region = crate::video_kitchen::Region {
            start: video_start,
            end: video_start + self.video.rows,
        };
        crate::device_copy(&prompt.text, &mut self.hidden, prompt.text.bytes / 2)?;
        let carry = if t.audio_scale == 1. {
            1.
        } else {
            t.audio / t.video.max(1e-6)
        };
        self.audio.embed(
            &mut self.hidden,
            audio_start,
            self.width,
            carry,
            &mut self.scratch,
        )?;
        self.video.embed(
            &mut self.hidden,
            video_start,
            self.width,
            1.,
            &mut self.scratch,
        )?;
        let first = video_start + self.video.rows;
        let visual_n = layout.visual_reference_rows();
        let audio_n = layout.audio_reference_rows();
        if first
            .checked_add(visual_n)
            .and_then(|n| n.checked_add(audio_n))
            != Some(layout.rows())
        {
            return Err("invalid reference row layout".into());
        }
        let full_visual = prompt.layout.visual_reference_rows();
        if visual_n > 0 {
            let patches = prompt
                .references
                .as_ref()
                .ok_or("missing video reference patches")?;
            if skip_rows.checked_add(visual_n) != Some(full_visual)
                || patches.bytes != full_visual * 96 * 4
                || self.hidden.bytes < layout.rows() * HIDDEN * 2
            {
                return Err("invalid reference embedding workspace".into());
            }
            let (temp, packed) = self.scratch.stream_temp();
            if packed.bytes < visual_n * 96 * 4 {
                return Err("invalid reference embedding workspace".into());
            }
            checked(unsafe {
                tela_video_embed(
                    patches.ptr.byte_add(skip_rows * 96 * 4),
                    self.video.embed_w.ptr,
                    self.video.embed_b.ptr,
                    self.hidden.ptr.byte_add(first * HIDDEN * 2),
                    packed.ptr,
                    temp.ptr,
                    visual_n as i32,
                    0,
                    96,
                    1.,
                    stream_tile(visual_n, temp.bytes)?,
                )
            })?;
        } else if skip_rows != 0 || full_visual != 0 {
            return Err("invalid reference row layout".into());
        }
        if audio_n > 0 {
            let patches = prompt
                .audio_references
                .as_ref()
                .ok_or("missing audio reference patches")?;
            if patches.bytes != audio_n * 32 * 4 || self.hidden.bytes < layout.rows() * HIDDEN * 2 {
                return Err("invalid audio reference embedding workspace".into());
            }
            let first_audio = first + visual_n;
            let (temp, packed) = self.scratch.stream_temp();
            if packed.bytes < audio_n * 32 * 4 {
                return Err("invalid audio reference embedding workspace".into());
            }
            checked(unsafe {
                tela_video_embed(
                    patches.ptr,
                    self.audio.embed_w.ptr,
                    self.audio.embed_b.ptr,
                    self.hidden.ptr.byte_add(first_audio * HIDDEN * 2),
                    packed.ptr,
                    temp.ptr,
                    audio_n as i32,
                    0,
                    32,
                    1.,
                    stream_tile(audio_n, temp.bytes)?,
                )
            })?;
        } else if prompt.audio_references.is_some() {
            return Err("audio reference patches without rows".into());
        }
        Ok(())
    }
    fn predict(
        &mut self,
        prompt: &Condition,
        negative: bool,
        t: Timestep,
        progress: impl FnMut(usize),
    ) -> Result<()> {
        self.predict_observed(prompt, negative, t, progress, |_| {})
    }
    // Swap has no preload or fast stream slot. Observe its ordinary uploads
    // separately from layer submission. Other callers use a zero-sized no-op.
    fn predict_observed(
        &mut self,
        prompt: &Condition,
        negative: bool,
        t: Timestep,
        mut progress: impl FnMut(usize),
        mut observe: impl FnMut(BlockEvent),
    ) -> Result<()> {
        self.embed_inputs(prompt, t)?;
        let (layout, _) = prompt.active_layout(t.video);
        for index in 0..BLOCKS {
            let streamed;
            let block = if index < self.cache.blocks.len() {
                self.cache.hits += 1;
                &self.cache.blocks[index]
            } else if index >= self.cache.limit && self.cache.stream_slot.is_some() {
                if self
                    .cache
                    .stream_slot
                    .as_ref()
                    .is_some_and(|(tag, _)| *tag == index)
                {
                    self.cache.hits += 1;
                } else {
                    self.cache.loads += 1;
                    self.refresh_slot(index)?;
                }
                &self
                    .cache
                    .stream_slot
                    .as_ref()
                    .ok_or("missing refreshed slot")?
                    .1
            } else {
                self.cache.loads += 1;
                observe(BlockEvent::Load);
                let b = self.load_block(index)?;
                observe(BlockEvent::Loaded);
                if index < self.cache.limit {
                    self.cache.blocks.push(b);
                    &self.cache.blocks[index]
                } else {
                    streamed = b;
                    &streamed
                }
            };
            observe(BlockEvent::Forward);
            let layer = crate::video_timing::Layer::enter(index, negative);
            block.forward(
                &mut self.hidden,
                layout,
                &mut self.scratch,
                t.video,
                if prompt.forced_audio { 0. } else { t.audio },
            )?;
            drop(layer);
            observe(BlockEvent::Forwarded);
            progress(index + 1);
        }
        self.project_heads(prompt, negative, t)?;
        self.mask_prediction(negative)
    }
    fn project_heads(&mut self, prompt: &Condition, negative: bool, t: Timestep) -> Result<()> {
        let (layout, _) = prompt.active_layout(t.video);
        let audio_start = prompt.text.bytes / (HIDDEN * 2);
        let video_start = audio_start + self.audio.rows;
        self.head.project(layout.curve(t.video))?;
        self.video.head(
            &self.hidden,
            video_start,
            &self.head.norm,
            &self.head.affine,
            self.width,
            t,
            &mut self.scratch,
            negative,
        )?;
        if prompt.forced_audio {
            return Ok(());
        }
        if t.audio != t.video {
            self.head.project(layout.curve(t.audio))?;
        }
        self.audio.head(
            &self.hidden,
            audio_start,
            &self.head.norm,
            &self.head.affine,
            self.width,
            t,
            &mut self.scratch,
            negative,
        )
    }
}

pub fn evaluate(
    st: &MappedSafeTensors,
    model: &VideoDit,
    g: &Geometry,
    text: &[f32],
    x: &Latents,
    t: Timestep,
    progress: impl FnMut(usize),
) -> Result<Latents> {
    let execution = VideoExecution::from_env()?;
    execution.validate_model(model)?;
    let rows = sequence_rows(g, text, None)?;
    let mut runner = Denoiser::new(
        st,
        model,
        g,
        x,
        rows,
        false,
        BlockCache {
            execution,
            ..Default::default()
        },
    )?;
    let prompt = Condition::new(st, model, g, text, None)?;
    runner.predict(&prompt, false, t, progress)?;
    Ok(Latents {
        video: download_finite(&runner.video.positive)?,
        audio: download_finite(&runner.audio.positive)?,
    })
}

/// One diagnostic evaluation. Reference patches are fixed, never projected
/// through an output head or mistaken for additional target latent frames.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_remake(
    st: &MappedSafeTensors,
    model: &VideoDit,
    visual: &tela_core::remake::VisualCondition,
    text: &[f32],
    x: &Latents,
    t: Timestep,
    attention: VideoAttention,
    progress: impl FnMut(usize),
) -> Result<Latents> {
    let plan = visual.plan();
    let g = plan.target();
    if text.len() != plan.text() * HIDDEN || visual.patches().len() != plan.reference_rows() * 96 {
        return Err("Remake condition length mismatch".into());
    }
    let execution = VideoExecution::from_env()?;
    let (free, _) = crate::vram_info();
    let (workspace, budget) = VideoMemory::attention_plan(
        model,
        plan.rows(),
        attention,
        free as usize,
        None,
        execution,
    )?;
    if budget.resident_blocks(free as usize, None).is_none() {
        return Err("not enough VRAM for Remake evaluation".into());
    }
    // No weight residency across evaluations is needed for a single probe.
    let cache = BlockCache {
        execution,
        plan: Some(workspace),
        attention,
        ..Default::default()
    };
    let mut runner = Denoiser::new(st, model, &g, x, plan.rows(), false, cache)?;
    let prompt = Condition::remake(st, model, visual, text, false)?;
    runner.predict(&prompt, false, t, progress)?;
    Ok(Latents {
        video: download_finite(&runner.video.positive)?,
        audio: download_finite(&runner.audio.positive)?,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Observation {
    /// Return only timing and sigma. The observer receives an empty slice.
    Progress,
    /// Return the middle frame from each of the 24 positive latent channels.
    Middle,
    /// Compatibility mode for clients inspecting the full positive prediction.
    Full,
}
impl Observation {
    fn len(self, g: &Geometry) -> usize {
        match self {
            Self::Progress => 0,
            Self::Middle => 24 * (g.width / 16) * (g.height / 16),
            Self::Full => g.video_rows * 96,
        }
    }
    fn read(self, runner: &mut Denoiser<'_>, g: &Geometry, out: &mut [f32]) -> Result<()> {
        match self {
            Self::Progress => Ok(()),
            Self::Full => runner.video.positive.download(out),
            Self::Middle => {
                let area = (g.width / 16) * (g.height / 16);
                let (_, temp) = runner.scratch.stream_temp();
                if temp.bytes < 24 * area * 4
                    || runner.video.positive.bytes != 24 * g.latent_frames * area * 4
                {
                    return Err("invalid video preview workspace".into());
                }
                checked(unsafe {
                    tela_video_middle_frame(
                        runner.video.positive.ptr,
                        temp.ptr,
                        g.latent_frames as i32,
                        area as i32,
                    )
                })?;
                temp.download(out)
            }
        }
    }
}

/// Live progress from the sampling loop. `Block` is a host-side submission
/// callback (queue activity); only `Step` follows the sampler's readback and
/// counts as a completed step.
#[derive(Clone, Copy, Debug)]
pub struct PlanInfo {
    pub rows: usize,
    pub resident_blocks: usize,
    pub total_blocks: usize,
    pub stream_bytes: usize,
    pub vram_free_bytes: u64,
    pub vram_total_bytes: u64,
    pub is_spark: bool,
    pub spark_topk: f32,
    pub steps: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct StepInfo<'a> {
    /// 1-based completed step count.
    pub step: usize,
    pub steps: usize,
    pub sigma: f32,
    /// Positive prediction middle frame, planar [24, latent_h, latent_w].
    /// Empty when preview pixels were not requested.
    pub preview: &'a [f32],
    pub step_ms: std::time::Duration,
    /// Latent preview grid dimensions (width/16, height/16 of the stage).
    pub latent_w: usize,
    pub latent_h: usize,
}

#[derive(Clone, Copy, Debug)]
pub enum ProgressEvent<'a> {
    Plan(PlanInfo),
    Block {
        step: usize,
        steps: usize,
        block: usize,
        blocks: usize,
    },
    Step(StepInfo<'a>),
    SampleDone {
        sampling_time: std::time::Duration,
    },
}

fn stream_bytes_for(model: &VideoDit, resident: usize) -> usize {
    block_payloads(model)
        .map(|payloads| payloads[resident.min(BLOCKS)..].iter().sum())
        .unwrap_or(0)
}

fn plan_info(
    model: &VideoDit,
    rows: usize,
    resident: usize,
    steps: usize,
    is_spark: bool,
    spark_topk: f32,
) -> PlanInfo {
    let (free, total) = crate::vram_info();
    PlanInfo {
        rows,
        resident_blocks: resident,
        total_blocks: BLOCKS,
        stream_bytes: stream_bytes_for(model, resident),
        vram_free_bytes: free,
        vram_total_bytes: total,
        is_spark,
        spark_topk,
        steps,
    }
}

#[derive(Clone, Copy)]
pub struct SampleOptions {
    pub steps: usize,
    pub seed: u64,
    pub shift: [f32; 2],
    pub cfg: f32,
    pub vram: Option<usize>,
    pub attention: VideoAttention,
}
#[allow(clippy::too_many_arguments)]
pub fn sample(
    st: &MappedSafeTensors,
    model: &VideoDit,
    g: &Geometry,
    text: &[f32],
    negative: Option<&[f32]>,
    opt: SampleOptions,
    observe: impl FnMut(usize, f32, &[f32], std::time::Duration),
) -> Result<Latents> {
    sample_observed(
        st,
        model,
        g,
        text,
        negative,
        opt,
        Observation::Full,
        observe,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn sample_observed(
    st: &MappedSafeTensors,
    model: &VideoDit,
    g: &Geometry,
    text: &[f32],
    negative: Option<&[f32]>,
    opt: SampleOptions,
    observation: Observation,
    observe: impl FnMut(usize, f32, &[f32], std::time::Duration),
) -> Result<Latents> {
    let mut observe = observe;
    sample_with(
        st,
        model,
        g,
        text,
        negative,
        opt,
        observation,
        VideoExecution::from_env()?,
        Conditioning::None,
        None,
        None,
        None,
        None,
        &mut VideoProfile::default(),
        |event| {
            if let ProgressEvent::Step(step) = event {
                observe(step.step, step.sigma, step.preview, step.step_ms);
            }
        },
    )
}

#[derive(Default)]
pub(crate) struct VideoProfile {
    pub rows: usize,
    pub tile: usize,
    pub retained: usize,
    pub reuse_v: bool,
    pub ck_packing: Packing,
    pub scratch_bytes: usize,
    pub preloaded: usize,
    pub stream_slot: bool,
    pub slot_policy: &'static str,
    pub free_at_plan: usize,
    pub dense_steps: usize,
    pub step_hits: Vec<usize>,
    pub step_loads: Vec<usize>,
    pub step_attention: Vec<&'static str>,
    pub preload: std::time::Duration,
    pub blocks_loaded: usize,
    pub blocks_reused: usize,
    pub full_steps: usize,
    pub cached_steps: Vec<usize>,
    pub step_cache_bytes: usize,
    pub steps: Vec<f64>,
    pub gpu_events: bool,
    pub gpu_samples: Vec<serde_json::Value>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_with(
    st: &MappedSafeTensors,
    model: &VideoDit,
    g: &Geometry,
    text: &[f32],
    negative: Option<&[f32]>,
    opt: SampleOptions,
    observation: Observation,
    execution: VideoExecution,
    conditioning: Conditioning<'_>,
    checkpoint: Option<&std::path::Path>,
    adapter: Option<Arc<crate::video_lora::Adapter>>,
    inpaint: Option<InpaintSampling<'_>>,
    stage: Option<StageSampling<'_>>,
    profile: &mut VideoProfile,
    mut on_event: impl FnMut(ProgressEvent<'_>),
) -> Result<Latents> {
    use tela_core::video::{euler_grid, noise};
    let pika = adapter
        .as_ref()
        .is_some_and(|x| x.recipe() == crate::video_lora::Recipe::Pika);
    execution
        .preset
        .check_fast(adapter.as_ref().map(|a| a.recipe()), opt.attention)?;
    if let Some(st) = stage {
        if inpaint.is_some() || matches!(conditioning, Conditioning::Extend(_)) {
            return Err("video stage sampling cannot combine with inpaint or extend".into());
        }
        if pika {
            return Err("latent-upscaler does not support Pika LCM sampling".into());
        }
        if execution.step_cache != StepCache::Off {
            return Err("latent-upscaler requires --step-cache off".into());
        }
        if st.grid.is_empty() || st.schedule_steps == 0 {
            return Err("video stage schedule is empty".into());
        }
        let video_floats = g.video_rows * 96;
        let audio_floats = g.audio_ticks * 64;
        if st
            .clean_video
            .is_some_and(|v| v.len() != video_floats || !v.iter().all(|x| x.is_finite()))
            || st
                .clean_audio_unscaled
                .is_some_and(|v| v.len() != audio_floats || !v.iter().all(|x| x.is_finite()))
            || (st.locked_audio && st.clean_audio_unscaled.is_none())
        {
            return Err("invalid latent-upscaler stage canvas".into());
        }
    }
    let grid = if let Some(st) = stage {
        let scale = st.grid[0].audio_scale;
        if !scale.is_finite() || scale <= 0. {
            return Err("invalid latent-upscaler stage audio scale".into());
        }
        for (index, step) in st.grid.iter().enumerate() {
            if !step.video.is_finite()
                || !step.audio.is_finite()
                || !step.next.is_finite()
                || !step.audio_scale.is_finite()
                || !(step.video > step.next && step.next >= 0. && step.video <= 1.)
                || !(step.audio > 0. && step.audio <= 1.)
                || step.audio_scale != scale
            {
                return Err(format!(
                    "invalid latent-upscaler schedule step {}",
                    index + 1
                ));
            }
        }
        if !st.early_stop && st.grid.last().is_none_or(|step| step.next != 0.) {
            return Err("latent-upscaler stage schedule must end at sigma 0".into());
        }
        st.grid.to_vec()
    } else if let Some(inp) = inpaint {
        if adapter.is_some()
            || !matches!(conditioning, Conditioning::None)
            || execution.preset != crate::video_execution::VideoPreset::Default
            || execution.step_cache != StepCache::Off
        {
            return Err(
                "video inpaint requires the default preset, Euler sampling and no adapter, pictures or step cache"
                    .into(),
            );
        }
        if inp.grid.is_empty() {
            return Err("video inpaint schedule is empty".into());
        }
        let scale = inp.grid[0].audio_scale;
        if !scale.is_finite() || scale <= 0. {
            return Err("invalid inpaint audio scale".into());
        }
        for (index, step) in inp.grid.iter().enumerate() {
            if !step.video.is_finite()
                || !step.audio.is_finite()
                || !step.next.is_finite()
                || !step.audio_scale.is_finite()
                || !(step.video > step.next && step.next >= 0. && step.video <= 1.)
                || !(step.audio > 0. && step.audio <= 1.)
                || step.audio_scale != scale
            {
                return Err(format!("invalid inpaint schedule step {}", index + 1));
            }
        }
        if inp.grid.last().is_none_or(|step| step.next != 0.) {
            return Err("inpaint schedule must end at sigma 0".into());
        }
        inp.grid.to_vec()
    } else if execution.preset.is_czx() {
        if adapter.is_some()
            || opt.steps != 15
            || opt.shift != tela_core::video::CZX_SHIFT
            || opt.cfg != 1.
            || execution.step_cache != StepCache::Off
        {
            return Err("invalid CZX 15 request".into());
        }
        tela_core::video::czx_grid().to_vec()
    } else if pika {
        if opt.steps != 6
            || opt.shift != tela_core::video::PIKA_SHIFT
            || opt.cfg != 1.
            || execution.step_cache != StepCache::Off
            || matches!(conditioning, Conditioning::None)
        {
            return Err("invalid Pika Ref2VA LCM request".into());
        }
        tela_core::video::pika_grid().to_vec()
    } else {
        euler_grid(opt.steps, opt.shift[0], opt.shift[1])?
    };
    let total_steps = grid.len();
    let early_stop = stage.is_some_and(|st| st.early_stop);
    let event_offset = stage.map_or(0, |st| st.step_offset);
    let event_steps = stage.map_or(total_steps, |st| {
        if st.total_steps > 0 {
            st.total_steps
        } else {
            total_steps
        }
    });
    let gate_steps = stage.map_or(total_steps, |st| st.schedule_steps.max(total_steps));
    if let Some(inp) = inpaint {
        let video_floats = g.video_rows * 96;
        let audio_floats = g.audio_ticks * 64;
        if inp.clean_video.len() != video_floats
            || inp.mask_video.is_some_and(|m| m.len() != video_floats)
            || inp.audio_base.is_some_and(|a| a.len() != audio_floats)
            || !inp.clean_video.iter().all(|v| v.is_finite())
            || inp
                .mask_video
                .is_some_and(|m| m.iter().any(|v| !v.is_finite() || !(0. ..=1.).contains(v)))
            || inp
                .audio_base
                .is_some_and(|a| !a.iter().all(|v| v.is_finite()))
            || !inp.aug.is_finite()
            || !(0. ..=1.).contains(&inp.aug)
        {
            return Err("invalid inpaint latent inputs or mask".into());
        }
    }
    if !opt.cfg.is_finite() || opt.cfg < 1. || (opt.cfg > 1.) != negative.is_some() {
        return Err("CFG > 1 requires a negative prompt".into());
    }
    let target_rows = sequence_rows(g, text, negative)?;
    let rows = match &conditioning {
        Conditioning::None => target_rows,
        Conditioning::Pictures(p) => p.rows(g, text, negative)?,
        Conditioning::Extend(e) => e.rows(g, text, negative)?,
    };
    let policy = execution.step_cache;
    policy.validate()?;
    let history_bytes = policy.bytes(g.video_rows * 96, g.audio_ticks * 64, gate_steps);
    if execution.lora_block_bytes != adapter.as_ref().map_or(0, |a| a.block_bytes()) {
        return Err("LoRA allocation plan does not match adapter".into());
    }
    let mut cache = BlockCache::planned(
        rows,
        model,
        opt.attention,
        opt.vram,
        execution,
        history_bytes,
        checkpoint.is_some(),
        crate::vram_info,
    )?;
    cache.adapter = adapter;
    let mut history =
        step_cache::Cache::new(policy, g.video_rows * 96, g.audio_ticks * 64, gate_steps)?;
    *profile = VideoProfile {
        step_cache_bytes: history_bytes,
        ..Default::default()
    };
    let noise_video = noise(g.video_rows * 96, 0, opt.seed);
    let noise_audio = noise(g.audio_ticks * 64, 1, opt.seed);
    let mut pending_noise = None;
    let mut pending_locked_audio = None;
    let (video_x, audio_x) = if let Some(st) = stage {
        let first = grid[0].video;
        let video = match st.clean_video {
            Some(clean) => tela_core::video_inpaint::noise_scaling(first, &noise_video, clean)?,
            None => {
                let zeros = vec![0f32; noise_video.len()];
                tela_core::video_inpaint::noise_scaling(first, &noise_video, &zeros)?
            }
        };
        let audio = match st.clean_audio_unscaled {
            Some(base) => {
                let scale = grid[0].audio_scale;
                let clean: Vec<f32> = base.iter().map(|v| *v * scale).collect();
                tela_core::video_inpaint::noise_scaling(first, &noise_audio, &clean)?
            }
            None => {
                let zeros = vec![0f32; noise_audio.len()];
                tela_core::video_inpaint::noise_scaling(first, &noise_audio, &zeros)?
            }
        };
        if st.locked_audio {
            pending_locked_audio = st.clean_audio_unscaled;
        }
        (video, audio)
    } else if let Some(inp) = inpaint {
        let first = grid[0].video;
        let video = tela_core::video_inpaint::noise_scaling(first, &noise_video, inp.clean_video)?;
        let audio = match inp.audio_base {
            Some(base) => {
                let scale = grid[0].audio_scale;
                let clean: Vec<f32> = base.iter().map(|v| *v * scale).collect();
                tela_core::video_inpaint::noise_scaling(first, &noise_audio, &clean)?
            }
            None => {
                let zeros = vec![0f32; noise_audio.len()];
                tela_core::video_inpaint::noise_scaling(first, &noise_audio, &zeros)?
            }
        };
        pending_noise = Some(noise_video);
        (video, audio)
    } else {
        (noise_video, noise_audio)
    };
    let x = Latents {
        video: video_x,
        audio: audio_x,
    };
    let mut runner = Denoiser::new(st, model, g, &x, rows, negative.is_some(), cache)?;
    if let Some(base) = pending_locked_audio {
        runner.enable_locked_audio(base)?;
    }
    if let Some(inp) = inpaint {
        runner.enable_inpaint(
            pending_noise.as_deref().ok_or("missing inpaint noise")?,
            inp.clean_video,
            inp.mask_video,
            inp.audio_base,
            inp.aug,
        )?;
    }
    drop(x);
    let (mut pos, mut neg) = match &conditioning {
        Conditioning::None => {
            let pos = Condition::new(st, model, g, text, None)?;
            let neg = negative
                .map(|text| Condition::new(st, model, g, text, Some(&pos)))
                .transpose()?;
            (pos, neg)
        }
        Conditioning::Pictures(images) => images.upload(st, model, text, negative)?,
        Conditioning::Extend(images) => images.upload(st, model, text, negative)?,
    };
    let locked_audio = inpaint.is_some_and(|inp| inp.audio_base.is_some())
        || stage.is_some_and(|st| st.locked_audio);
    if locked_audio {
        pos.forced_audio = true;
        if let Some(neg) = neg.as_mut() {
            neg.forced_audio = true;
        }
    }
    profile.rows = rows;
    let plan = runner.cache.plan.ok_or("missing video workspace plan")?;
    profile.tile = plan.tile;
    profile.reuse_v = plan.reuse_v;
    profile.ck_packing = plan.ck_packing;
    profile.scratch_bytes = plan.bytes();
    profile.retained = runner.cache.limit;
    profile.slot_policy = runner.cache.slot_policy;
    profile.free_at_plan = runner.cache.free_at_plan;
    profile.dense_steps = execution.preset.dense_steps(rows);
    // Match the measured allocation order. The block-local modulation
    // buffers live across all layers, including the first streamed pass.
    if runner.cache.early_slot {
        runner.scratch.video_mods = Some(crate::dev_block::BlockModulation::video()?);
    }
    // The flag starts clear and aborts this request on the first bad step.
    let mut invalid = DeviceBuffer::upload(&[0u32])?;
    if let Some(path) = checkpoint.filter(|_| execution.pinned) {
        let before = std::time::Instant::now();
        if runner.cache.early_slot {
            runner.preload_slot(path)?;
        } else {
            runner.preload(path)?;
        }
        profile.preload = before.elapsed();
        profile.stream_slot = runner.cache.stream_slot.is_some();
        profile.preloaded = runner.cache.blocks.len() + usize::from(profile.stream_slot);
    }
    let capture =
        crate::video_timing::Capture::start(rows, plan.tile, execution.lora_block_bytes != 0);
    profile.gpu_events = capture.active();
    eprintln!("Video runtime preset={} slot_policy={} stream_slot={} resident_limit={} preloaded={} dense_steps={} gpu_events={}",execution.preset.name(),profile.slot_policy,profile.stream_slot,profile.retained,profile.preloaded,profile.dense_steps,profile.gpu_events);
    let mut pixels = vec![0f32; observation.len(g)];
    eprintln!("Video sampler resident, observation={observation:?}, readback={} bytes/step, CFG branches={}",pixels.len()*4+4,1+usize::from(neg.is_some()));
    on_event(ProgressEvent::Plan(plan_info(
        model,
        rows,
        runner.cache.limit,
        event_steps,
        false,
        0.2,
    )));
    for (i, s) in grid.iter().enumerate() {
        let global_step = i + 1 + event_offset;
        let start = std::time::Instant::now();
        let (hits, loads) = (runner.cache.hits, runner.cache.loads);
        if profile.dense_steps > 0 {
            let mode = if i < profile.dense_steps {
                VideoAttention::KitchenInt8Tiled
            } else {
                VideoAttention::KitchenSolTiled
            };
            runner
                .scratch
                .select_video_attention(mode, plan.ck_packing)?;
        }
        let t = Timestep {
            video: s.video,
            audio: s.audio,
            audio_scale: s.audio_scale,
        };
        let mut progress = |b: usize| {
            if b.is_multiple_of(10) {
                eprintln!("Video DiT {}/{} blocks {b}/50", global_step, event_steps);
                on_event(ProgressEvent::Block {
                    step: global_step,
                    steps: event_steps,
                    block: b,
                    blocks: BLOCKS,
                });
            }
        };
        let stop_here = early_stop && i + 1 == total_steps;
        let (reuse, metric) = if stop_here {
            (false, None)
        } else {
            history.decide(i, gate_steps)
        };
        if reuse {
            // Taylor uses the last two CFG-combined full predictions. Both
            // history buffers stay immutable across consecutive forecasts.
            if policy.alpha().is_some() {
                history.forecast([&mut runner.video.positive, &mut runner.audio.positive])?;
            }
            profile.cached_steps.push(i + 1);
        } else {
            if inpaint.is_some() || locked_audio {
                runner.prepare_inpaint(s)?;
            }
            runner.predict(&pos, false, t, &mut progress)?;
            if let Some(ref neg) = neg {
                runner.predict(neg, true, t, &mut progress)?;
            }
            profile.full_steps += 1;
            if i + 1 < total_steps {
                history.snapshot(&runner.video, &runner.audio, opt.cfg)?;
            }
        }
        if let Some(threshold) = policy.threshold() {
            let action = if !reuse {
                "compute"
            } else if policy.alpha().is_some() {
                "forecast"
            } else {
                "reuse"
            };
            eprintln!("Video step_cache step={}/{} mode={} action={action} previous_av_l1={metric:?} threshold={threshold}",i+1,total_steps,policy.name());
        }
        if !stop_here {
            if pika {
                // K spans at least rows*7168 BF16 values, enough for either
                // stream. Synchronous H2D copies serialize its reuse.
                let (_, temp) = runner.scratch.stream_temp();
                pika::update(
                    &mut runner.video.latent,
                    &runner.video.positive,
                    temp,
                    i,
                    opt.seed,
                    false,
                    &mut invalid,
                )?;
                pika::update(
                    &mut runner.audio.latent,
                    &runner.audio.positive,
                    temp,
                    i,
                    opt.seed,
                    true,
                    &mut invalid,
                )?;
            } else {
                let ratio = s.next as f64 / s.video as f64;
                // Forecast already has CFG applied; ignore the stale negative branch.
                let cfg = if reuse && policy.alpha().is_some() {
                    1.
                } else {
                    opt.cfg
                };
                runner.update_video(ratio, cfg, 1., &mut invalid)?;
                if !locked_audio {
                    runner.audio.update(
                        ratio,
                        cfg,
                        if s.next == 0. { 1. / s.audio_scale } else { 1. },
                        &mut invalid,
                    )?;
                }
            }
            let mut status = [0u32];
            invalid.download(&mut status)?;
            if status[0] != 0 {
                return Err(format!(
                    "nonfinite prediction or sampler result at video step {}",
                    global_step
                ));
            }
        }
        if let Some(data) = capture.collect(i + 1, start.elapsed().as_secs_f64() * 1000.) {
            profile.gpu_samples.push(data);
        }
        observation.read(&mut runner, g, &mut pixels)?;
        let dt = start.elapsed();
        profile.steps.push(dt.as_secs_f64() * 1e3);
        profile.step_hits.push(runner.cache.hits - hits);
        profile.step_loads.push(runner.cache.loads - loads);
        profile.step_attention.push(if reuse {
            "cached"
        } else {
            runner.scratch.kernels.attention.name()
        });
        drop(progress);
        on_event(ProgressEvent::Step(StepInfo {
            step: global_step,
            steps: event_steps,
            sigma: s.video,
            preview: &pixels,
            step_ms: dt,
            latent_w: g.width / 16,
            latent_h: g.height / 16,
        }));
        eprintln!(
            "Video {}/{} sigma {:.6} audio {:.6} time {:.2?} cache {} hits {} loads attention={} step_hits={} step_loads={}",
            global_step,
            event_steps,
            s.video,
            s.audio,
            dt,
            runner.cache.hits,
            runner.cache.loads,
            profile.step_attention[i],
            profile.step_hits[i],
            profile.step_loads[i]
        );
    }
    let nfe = profile.full_steps * (1 + usize::from(neg.is_some()));
    if runner.cache.hits + runner.cache.loads != nfe * BLOCKS
        || profile.full_steps + profile.cached_steps.len() != total_steps
    {
        return Err("inconsistent video evaluation accounting".into());
    }
    eprintln!("Video step_cache={} steps={} full_steps={} cached_steps={} nfe={} block_calls={} history_bytes={history_bytes}",policy.name(),total_steps,profile.full_steps,profile.cached_steps.len(),nfe,nfe*BLOCKS);
    profile.blocks_loaded = runner.cache.loads;
    profile.blocks_reused = runner.cache.hits;
    if early_stop {
        let combine = |pos: Vec<f32>, neg: Option<Vec<f32>>| -> Vec<f32> {
            match neg {
                Some(neg) if opt.cfg != 1. => pos
                    .iter()
                    .zip(&neg)
                    .map(|(&p, &n)| n + opt.cfg * (p - n))
                    .collect(),
                _ => pos,
            }
        };
        let pos_v = download_finite(&runner.video.positive)?;
        let pos_a = download_finite(&runner.audio.positive)?;
        let neg_v = runner
            .video
            .negative
            .as_ref()
            .map(download_finite)
            .transpose()?;
        let neg_a = runner
            .audio
            .negative
            .as_ref()
            .map(download_finite)
            .transpose()?;
        let scale = grid[0].audio_scale;
        return Ok(Latents {
            video: combine(pos_v, neg_v),
            // The head returns audio scaled by audio_scale like the reference
            // sampler; convert it to the unscaled engine canvas convention.
            audio: combine(pos_a, neg_a)
                .into_iter()
                .map(|v| v / scale)
                .collect(),
        });
    }
    let audio = if let Some(base) = stage
        .and_then(|st| {
            if st.locked_audio {
                st.clean_audio_unscaled
            } else {
                None
            }
        })
        .or_else(|| inpaint.and_then(|inp| inp.audio_base))
    {
        base.to_vec()
    } else {
        download_finite(&runner.audio.latent)?
    };
    Ok(Latents {
        video: download_finite(&runner.video.latent)?,
        audio,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tela_core::video::{Projection, LINEARS};
    #[test]
    fn visual_cfg_uses_longer_prefix_and_rejects_mismatched_tags() -> Result<()> {
        use tela_core::{
            video_condition::{FrameRole, Picture, Pictures},
            video_encoder::Clip,
        };
        let g = Geometry::new(64, 64, 24)?;
        let p = Pictures::new(
            g,
            24,
            vec![Picture {
                role: FrameRole::Last,
                clip: Clip::new(64, 64, 1)?,
            }],
        )?;
        let encoded = p.condition(vec![vec![1.; 4 * 96]], 321)?;
        let a = vec![0.; 7 * HIDDEN];
        let b = vec![0.; 11 * HIDDEN];
        let v = PictureBranches {
            encoded: &encoded,
            positive: &[1; 7],
            negative: Some(&[1; 11]),
        };
        assert_eq!(v.rows(&g, &a, Some(&b))?, g.target_rows() + 11 + 4);
        assert!(v.rows(&g, &a, None).is_err());
        assert!(v.rows(&g, &b, Some(&a)).is_err());
        assert!(v.rows(&Geometry::new(96, 64, 24)?, &a, Some(&b)).is_err());
        Ok(())
    }
    #[test]
    fn observation_and_cfg_capacity() {
        let one = vec![0.; HIDDEN];
        let longer = vec![0.; HIDDEN * 17];
        let g = Geometry::new(1312, 736, 120).unwrap();
        assert_eq!(sequence_rows(&g, &one, Some(&longer)).unwrap(), 35322);
        assert_eq!(sequence_rows(&g, &longer, Some(&one)).unwrap(), 35322);
        assert!(sequence_rows(&g, &one, Some(&[])).is_err());
        assert!(sequence_rows(&g, &one[..HIDDEN - 1], None).is_err());
        assert!(sequence_rows(&Geometry::new(1312, 736, 240).unwrap(), &one, None).is_err());
        assert_eq!(Observation::Progress.len(&g), 0);
        assert_eq!(Observation::Middle.len(&g), 24 * 82 * 46);
        assert_eq!(Observation::Full.len(&g), 37 * 24 * 82 * 46);
        let mut broken = g;
        broken.video_rows -= 1;
        assert!(sequence_rows(&broken, &one, None).is_err());
    }

    #[test]
    #[ignore = "requires an idle ROCm GPU"]
    fn stream_kernels() -> Result<()> {
        use crate::edit_gpu::OutputOps;
        use tela_core::image_model::OutputDevice;
        crate::select_device(0)?;
        for (frames, area) in [(2, 16), (7, 33), (37, 82 * 46), (37, 46 * 82)] {
            let host: Vec<f32> = (0..24 * frames * area).map(|i| i as f32).collect();
            let input = DeviceBuffer::upload(&host)?;
            let preview = DeviceBuffer::new(24 * area * 4)?;
            checked(unsafe {
                tela_video_middle_frame(input.ptr, preview.ptr, frames as i32, area as i32)
            })?;
            let actual = download_finite(&preview)?;
            for (c, part) in actual.chunks_exact(area).enumerate() {
                let start = (c * frames + frames / 2) * area;
                assert_eq!(part, &host[start..start + area]);
            }
        }
        let len = 257;
        let latent = DeviceBuffer::upload(&vec![1f32; len])?;
        let pos = DeviceBuffer::upload(&vec![2f32; len])?;
        let neg = DeviceBuffer::upload(&vec![-1f32; len])?;
        let bad = DeviceBuffer::upload(&[0u32])?;
        for (negative, want) in [(std::ptr::null(), 1.5f32), (neg.ptr as In, 3.25f32)] {
            checked(unsafe {
                tela_video_euler(
                    latent.ptr, pos.ptr, negative, len as i32, 0.5, 0.5, 2., 1., bad.ptr,
                )
            })?;
            assert!(download_finite(&latent)?.iter().all(|v| *v == want));
        }
        let mut status = [0u32];
        bad.download(&mut status)?;
        assert_eq!(status, [0]);
        neg.write_at((len - 1) * 4, &f32::NAN.to_ne_bytes())?;
        checked(unsafe {
            tela_video_euler(
                latent.ptr, pos.ptr, neg.ptr, len as i32, 0., 1., 2., 0.5, bad.ptr,
            )
        })?;
        bad.download(&mut status)?;
        assert_eq!(status, [1]);
        let curve = [1., -1., 0.3, 0.6, 0.8, 1.5, -0.5, 0.125];
        let w: Vec<_> = (0..2 * HIDDEN * 8)
            .map(|i| (i % 61) as f32 / 33. - 1.)
            .collect();
        let b: Vec<_> = (0..2 * HIDDEN).map(|i| (i % 17) as f32 / 16.).collect();
        let expected = OutputOps.project(&curve, &w, &b)?;
        let weight = DeviceBuffer::upload(&w)?;
        let bias = DeviceBuffer::upload(&b)?;
        let out = DeviceBuffer::new(2 * HIDDEN * 4)?;
        checked(unsafe {
            tela_video_final_modulation(curve.as_ptr(), weight.ptr, bias.ptr, out.ptr)
        })?;
        assert_eq!(expected, download_finite(&out)?);
        Ok(())
    }

    #[test]
    #[ignore = "requires an idle ROCm GPU and TELA_VIDEO_DIT"]
    fn resident_cfg_and_preview() -> std::result::Result<(), Box<dyn std::error::Error>> {
        use tela_core::video::noise;
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(std::env::var("TELA_VIDEO_DIT")?)?;
        let model = VideoDit::inspect(&st)?;
        let g = Geometry::new(64, 64, 5)?;
        let pos = noise(3 * HIDDEN, 2, 81);
        let neg = noise(9 * HIDDEN, 3, 81);
        let opt = SampleOptions {
            steps: 2,
            seed: 12345,
            shift: [6., 3.],
            cfg: 2.,
            vram: None,
            attention: VideoAttention::Bf16,
        };
        let mut previews = Vec::new();
        let expected = sample(&st, &model, &g, &pos, Some(&neg), opt, |_, _, full, _| {
            let area = g.width / 16 * (g.height / 16);
            let start = g.latent_frames / 2 * area;
            previews.push(
                full.chunks_exact(g.latent_frames * area)
                    .flat_map(|ch| ch[start..start + area].iter().copied())
                    .collect::<Vec<_>>(),
            );
        })?;
        for view in [Observation::Middle, Observation::Progress] {
            let mut seen = 0;
            let got = sample_observed(
                &st,
                &model,
                &g,
                &pos,
                Some(&neg),
                opt,
                view,
                |step, _, values, _| {
                    if view == Observation::Middle {
                        assert_eq!(values, previews[step - 1]);
                    } else {
                        assert!(values.is_empty());
                    }
                    seen += 1;
                },
            )?;
            assert_eq!(seen, opt.steps);
            for (a, b) in [(&expected.video, &got.video), (&expected.audio, &got.audio)] {
                assert_eq!(a.len(), b.len());
                assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
            }
        }
        Ok(())
    }

    #[test]
    fn stream_projection_tiles_fit_and_preserve_the_full_path() {
        let stride = HIDDEN * 4;
        for rows in [1, 16, 17, 414, 34891, 35337, 65535] {
            assert_eq!(stream_tile(rows, rows * stride).unwrap() as usize, rows);
            for bytes in [16 * stride, 17 * stride, 515057760, 623178416] {
                let tile = stream_tile(rows, bytes).unwrap() as usize;
                assert!(tile * stride <= bytes && tile <= rows && (tile == rows || tile % 16 == 0));
                let sum: usize = (0..rows).step_by(tile).map(|i| tile.min(rows - i)).sum();
                assert_eq!(sum, rows);
            }
        }
        assert!(stream_tile(17, 15 * stride).is_err());
        assert!(stream_tile(0, stride).is_err());
        assert!(stream_tile(65536, stride).is_err());
    }

    fn grouped_video_model() -> VideoDit {
        let layers = (0..BLOCKS)
            .flat_map(|_| {
                LINEARS.map(|(_, n, k)| Projection {
                    prefix: String::new(),
                    n,
                    k,
                    group: 256,
                    rank: 32,
                })
            })
            .collect();
        VideoDit {
            root: String::new(),
            layers,
            groups: Default::default(),
            ranks: Default::default(),
        }
    }

    #[test]
    fn activation_panels_check_even_the_last_streamed_projection() {
        use crate::video_int4::Kernel;
        let mut model = grouped_video_model();
        let policy = VideoExecution {
            kernel: Kernel::PanelsQS,
            ..Default::default()
        };
        let plan = |model: &VideoDit, execution| {
            VideoMemory::for_attention(
                model,
                35337,
                VideoAttention::Bf16Wmma,
                16 << 30,
                None,
                execution,
            )
        };
        // Validate the actual per-projection descriptors, not a summary set.
        model.groups.insert(256);
        assert!(plan(&model, policy).is_ok());
        for group in [64, 128] {
            model.layers.last_mut().unwrap().group = group;
            let error = policy.validate_model(&model).unwrap_err();
            assert!(error.contains("block 49 mlp.fc2") && error.contains("rank4x4"));
            assert!(plan(&model, policy).is_err());
            for kernel in [Kernel::Rank4x4, Kernel::Panels] {
                assert!(plan(&model, VideoExecution { kernel, ..policy }).is_ok());
            }
        }
        model.layers.pop();
        assert!(policy.validate_model(&model).is_err());
    }

    #[test]
    fn panel_transfer_budgets() {
        if env!("TELA_COMPILED_ARCH") != "gfx1100" {
            return;
        }
        use crate::video_int4::Kernel;
        let model = grouped_video_model();
        for (mode, shared, scratch) in [
            (VideoAttention::Bf16Wmma, 776_982_528, 2_406_617_088usize),
            (VideoAttention::KitchenInt8Tiled, 515_057_760, 2_144_692_320),
            (VideoAttention::KitchenSolTiled, 623_178_416, 2_252_812_976),
        ] {
            for kernel in [Kernel::Rank4x4, Kernel::PanelsQS] {
                let policy = VideoExecution {
                    kernel,
                    reuse_v: true,
                    chunk: Chunk::Fixed(4096),
                    ck_packing: (mode != VideoAttention::Bf16Wmma).into(),
                    ..VideoExecution::default()
                };
                let (plan, budget) =
                    VideoMemory::attention_plan(&model, 35337, mode, 16 << 30, None, policy)
                        .unwrap();
                assert_eq!((plan.shared, budget.scratch_bytes), (shared, scratch));
                assert_eq!(budget.slot_bytes, 196 << 20);
                assert!(plan.reuse_v && plan.shared >= policy.panel_bytes());
            }
        }
    }

    #[test]
    fn dual_ck_policy_covers_short_cfg_branches_and_packing_scratch() -> Result<()> {
        if env!("TELA_COMPILED_ARCH") != "gfx1100" {
            return Ok(());
        }
        let model = grouped_video_model();
        for mode in [
            VideoAttention::KitchenInt8,
            VideoAttention::KitchenInt8Tiled,
            VideoAttention::KitchenSol,
            VideoAttention::KitchenSolTiled,
        ] {
            let ck = crate::video_kitchen::Kernel::for_attention(mode).unwrap();
            for rows in [1usize, 65, 4095, 4096, 4097, 35337, 36313, 65535] {
                for reuse_v in [false, true] {
                    let exec = VideoExecution {
                        kernel: crate::video_int4::Kernel::PanelsQS,
                        ck_packing: Packing::Kv,
                        chunk: Chunk::Fixed(4096),
                        reuse_v,
                        ..Default::default()
                    };
                    let (plan, budget) =
                        VideoMemory::attention_plan(&model, rows, mode, 16 << 30, None, exec)?;
                    assert_eq!(plan.ck_packing, Packing::Kv);
                    assert!(budget.ck_compact && budget.ck_packing == "kv");
                    assert_eq!(plan.reuse_v, reuse_v && rows > 4096);
                    assert!(plan.shared >= exec.panel_bytes());
                    assert!(plan.shared >= plan.tile * 28672 * 2);
                    for branch in [rows, rows.saturating_sub(511).max(1)] {
                        assert!(plan.q >= 2 * branch.next_multiple_of(64) * 7168);
                        assert!(plan.shared >= ck.plan(branch, 56, Packing::Kv)?.0);
                    }
                    assert_eq!(budget.scratch_bytes, plan.bytes());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn live_sol_policy_uses_effective_layout_for_admission_and_dispatch() -> Result<()> {
        if env!("TELA_COMPILED_ARCH") != "gfx1100" {
            return Ok(());
        }
        let model = grouped_video_model();
        for mode in [
            VideoAttention::KitchenInt8,
            VideoAttention::KitchenInt8Tiled,
            VideoAttention::KitchenSol,
            VideoAttention::KitchenSolTiled,
        ] {
            let ck = crate::video_kitchen::Kernel::for_attention(mode).unwrap();
            let effective = if ck.routed() {
                Packing::KvLive
            } else {
                Packing::Kv
            };
            for rows in [1usize, 65, 4095, 4096, 4097, 35337, 36313, 65535] {
                for reuse_v in [false, true] {
                    for chunk in [Chunk::Fixed(4096), Chunk::Fixed(16384), Chunk::Auto] {
                        let make = |ck_packing| {
                            VideoMemory::attention_plan(
                                &model,
                                rows,
                                mode,
                                16 << 30,
                                None,
                                VideoExecution {
                                    kernel: crate::video_int4::Kernel::PanelsQS,
                                    ck_packing,
                                    chunk,
                                    reuse_v,
                                    ..Default::default()
                                },
                            )
                        };
                        let (plan, budget) = make(Packing::KvLive)?;
                        let (_, base) = make(Packing::Kv)?;
                        assert_eq!(plan.ck_packing, effective);
                        assert_eq!(budget.ck_packing, effective.name());
                        assert!(budget.ck_compact);
                        assert_eq!(plan.reuse_v, reuse_v && plan.tile < plan.rows);
                        assert!(plan.shared >= 77_070_336 && plan.shared >= plan.tile * 28672 * 2);
                        for branch in [rows, rows.saturating_sub(511).max(1)] {
                            assert!(plan.shared >= ck.plan(branch, 56, effective)?.0);
                            assert!(plan.q >= 2 * branch.next_multiple_of(64) * 7168);
                        }
                        assert_eq!(budget.scratch_bytes, plan.bytes());
                        if !ck.routed() || chunk == Chunk::Fixed(16384) {
                            assert_eq!(budget.scratch_bytes, base.scratch_bytes);
                        } else if chunk == Chunk::Fixed(4096) && matches!(rows, 35337 | 36313) {
                            assert_eq!(base.scratch_bytes - budget.scratch_bytes, 33_116_160);
                            assert_eq!(base.shared_bytes - budget.shared_bytes, 33_116_160);
                            assert_eq!(
                                budget.free_for_full_residency + 33_116_160,
                                base.free_for_full_residency
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn live_sol_auto_spends_savings_on_tile_or_residency() -> Result<()> {
        if env!("TELA_COMPILED_ARCH") != "gfx1100" {
            return Ok(());
        }
        let model = grouped_video_model();
        // Same 31.58 MiB delta, two outcomes: a larger tile at equal
        // residency, or fewer streamed blocks with a smaller tile.
        for (rows, free_mib, old, new) in [
            (35337, 14650, (2048, 50), (4096, 50)),
            (36313, 14710, (2048, 50), (4096, 50)),
            (35337, 14573, (4096, 48), (1024, 50)),
            (36313, 14633, (4096, 48), (1024, 50)),
        ] {
            let free = free_mib << 20;
            for (ck_packing, expected) in [(Packing::Kv, old), (Packing::KvLive, new)] {
                let execution = VideoExecution {
                    ck_packing,
                    reuse_v: true,
                    kernel: crate::video_int4::Kernel::PanelsQS,
                    ..Default::default()
                };
                for (available, limit) in [(free, None), (16 << 30, Some(free - VIDEO_RESERVE))] {
                    let budget = VideoMemory::for_attention(
                        &model,
                        rows,
                        VideoAttention::KitchenSolTiled,
                        available,
                        limit,
                        execution,
                    )?;
                    assert_eq!(
                        (
                            budget.tile_rows,
                            budget.resident_blocks(available, limit).unwrap()
                        ),
                        expected
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn dual_ck_auto_recovers_full_residency_at_the_4096_boundary() -> Result<()> {
        if env!("TELA_COMPILED_ARCH") != "gfx1100" {
            return Ok(());
        }
        let model = grouped_video_model();
        // At these free-memory levels V alone can recover one slot by
        // shrinking the projection tile, but still needs a streaming slot.
        for (rows, free_mib, old_tile) in [(35337, 14682, 2048), (36313, 14742, 1024)] {
            let free = free_mib << 20;
            for (ck_packing, tile, keep) in [(Packing::V, old_tile, 48), (Packing::Kv, 4096, 50)] {
                let execution = VideoExecution {
                    ck_packing,
                    reuse_v: true,
                    kernel: crate::video_int4::Kernel::PanelsQS,
                    ..Default::default()
                };
                let (plan, budget) = VideoMemory::attention_plan(
                    &model,
                    rows,
                    VideoAttention::KitchenSolTiled,
                    free,
                    None,
                    execution,
                )?;
                assert_eq!((plan.ck_packing, plan.tile), (ck_packing, tile));
                assert_eq!(budget.resident_blocks(free, None), Some(keep));
                // The same capacity after reserve, supplied explicitly as
                // a VRAM limit, must make the same choice on a larger card.
                let limit = Some(free - VIDEO_RESERVE);
                let limited = VideoMemory::for_attention(
                    &model,
                    rows,
                    VideoAttention::KitchenSolTiled,
                    16 << 30,
                    limit,
                    execution,
                )?;
                assert_eq!(limited.tile_rows, tile);
                assert_eq!(limited.resident_blocks(16 << 30, limit), Some(keep));
            }
        }
        Ok(())
    }

    #[test]
    fn dual_ck_residency_thresholds() -> Result<()> {
        if env!("TELA_COMPILED_ARCH") != "gfx1100" {
            return Ok(());
        }
        let model = grouped_video_model();
        let free = 16usize << 30;
        for (rows, mode, before_mib, after_mib) in [
            (35337, VideoAttention::KitchenInt8Tiled, 14821, 14579),
            (35337, VideoAttention::KitchenSolTiled, 14924, 14682),
            (36313, VideoAttention::KitchenInt8Tiled, 14885, 14637),
            (36313, VideoAttention::KitchenSolTiled, 14990, 14742),
        ] {
            let budget = |ck_packing, chunk| -> Result<VideoMemory> {
                VideoMemory::for_attention(
                    &model,
                    rows,
                    mode,
                    free,
                    None,
                    VideoExecution {
                        ck_packing,
                        chunk,
                        reuse_v: true,
                        ..Default::default()
                    },
                )
            };
            let before = budget(Packing::V, Chunk::Fixed(4096))?;
            let after = budget(Packing::Kv, Chunk::Fixed(4096))?;
            assert_eq!((before.ck_packing, after.ck_packing), ("v", "kv"));
            let auto = budget(Packing::Kv, Chunk::Auto)?;
            assert_eq!(
                (auto.tile_rows, auto.scratch_bytes),
                (4096, after.scratch_bytes)
            );
            let threshold = after.free_for_full_residency;
            assert_eq!(before.free_for_full_residency.div_ceil(1 << 20), before_mib);
            assert_eq!(threshold.div_ceil(1 << 20), after_mib);
            assert_eq!(after.resident_blocks(threshold, None), Some(50));
            assert_eq!(after.resident_blocks(threshold - 1, None), Some(48));
            assert!(before.resident_blocks(threshold, None) < Some(50));
            assert_eq!(after.slot_bytes, before.slot_bytes);
            // Once FC1 dominates both layouts the savings disappear.
            assert_eq!(
                budget(Packing::Kv, Chunk::Fixed(16384))?.scratch_bytes,
                budget(Packing::V, Chunk::Fixed(16384))?.scratch_bytes
            );
        }
        Ok(())
    }

    #[test]
    fn fast_workspace_covers_dense_and_routed_steps() -> Result<()> {
        use crate::{video_execution::VideoPreset, video_kitchen::Kernel};
        if env!("TELA_COMPILED_ARCH") != "gfx1100" {
            return Ok(());
        }
        let model = grouped_video_model();
        for preset in [VideoPreset::PikaFast, VideoPreset::CzxFast] {
            let mut execution = VideoExecution::default().with_preset(preset)?;
            if preset == VideoPreset::PikaFast {
                execution.lora_block_bytes = 37_617_664;
            }
            for rows in [65, 4095, 4097, 12287, 12288, 35437, 36313, 65535] {
                let (plan, b) = VideoMemory::attention_plan(
                    &model,
                    rows,
                    VideoAttention::KitchenSolTiled,
                    16180 << 20,
                    None,
                    execution,
                )?;
                assert_eq!(plan.ck_packing, Packing::KvLive);
                assert_eq!(
                    plan.ck_packing.effective(Some(Kernel::DenseTiled)),
                    Packing::Kv
                );
                for k in [Kernel::DenseTiled, Kernel::SolTiled] {
                    let (bytes, _) = k.plan(
                        rows,
                        crate::dev_block::HEADS,
                        plan.ck_packing.effective(Some(k)),
                    )?;
                    assert!(bytes <= plan.shared);
                }
                if rows == 35437 {
                    assert_eq!(b.scratch_bytes, 1969673952);
                    let (n, reason) = b.slot_plan(&model, 16180 << 20, 16 << 30, None, execution);
                    if preset == VideoPreset::PikaFast {
                        assert_eq!((n, reason), (Some(41), "early_reuse"));
                    } else {
                        assert_eq!((n, reason), (None, "fully_resident"));
                        assert_eq!(b.slot_bytes, 196 << 20);
                    }
                    assert_eq!(
                        b.slot_plan(&model, 16180 << 20, 16 << 30, Some(12 << 30), execution)
                            .1,
                        "explicit_budget"
                    );
                    assert_eq!(
                        b.slot_plan(&model, 14 << 30, 16 << 30, None, execution).1,
                        "free_below_15g"
                    );
                }
            }
        }
        Ok(())
    }
    #[test]
    fn fast_prefix_matches_glass_pressure_control_and_preserves_manual_caps() {
        let mut model = grouped_video_model();
        let mut b = VideoMemory::planned(232 << 20, VideoPlan::new(35437, 4096).unwrap());
        b.working_bytes = 2_942_370_016;
        let free = 16_965_894_144;
        let execution = VideoExecution {
            preset: crate::video_execution::VideoPreset::LightXFast,
            pinned: true,
            lora_packed: true,
            lora_block_bytes: 37_617_664,
            ..Default::default()
        };
        assert_eq!(
            b.windows_fast_prefix(&model, free, 16 << 30, None, execution),
            Some(41)
        );
        assert_eq!(
            b.windows_fast_prefix(
                &model,
                free,
                16 << 30,
                None,
                VideoExecution {
                    pinned: false,
                    ..execution
                }
            ),
            None
        );
        assert_eq!(b.resident_blocks(free, None), Some(47));
        for (available, total, cap) in [
            (free, 16 << 30, Some(10 << 30)),
            (8 << 30, 16 << 30, None),
            (24 << 30, 16 << 30, None),
            (free, 24 << 30, None),
        ] {
            assert_eq!(
                b.windows_fast_prefix(&model, available, total, cap, execution),
                None
            );
        }
        assert_eq!(
            b.windows_fast_prefix(
                &model,
                free,
                16 << 30,
                None,
                VideoExecution {
                    preset: crate::video_execution::VideoPreset::Default,
                    ..execution
                }
            ),
            None
        );
        model.layers[199].rank = 16;
        assert_eq!(
            b.windows_fast_prefix(&model, free, 16 << 30, None, execution),
            None
        );
        model.layers[199].rank = 32;
        b.working_bytes = 1200 << 20;
        assert_eq!(
            b.windows_fast_prefix(&model, free, 16 << 30, None, execution),
            None
        );
        b.working_bytes = 4000 << 20;
        assert_eq!(
            b.windows_fast_prefix(&model, free, 16 << 30, None, execution),
            Some(36)
        );
    }
    #[test]
    fn video_vram_slots() {
        let mut model = grouped_video_model();
        let slot = slot_bytes(&model).unwrap();
        assert_eq!(slot, 196 << 20);
        assert_eq!(retained(0), None);
        assert_eq!(retained(1), Some(0));
        assert_eq!(retained(49), Some(48));
        assert_eq!(retained(50), Some(50));
        let rows = Geometry::new(1280, 736, 72).unwrap().target_rows() + 8;
        let working = working_bytes(VideoPlan::new(rows, 0).unwrap());
        assert!(working + slot * BLOCKS + (2 << 30) <= 16218usize << 20);
        let rows = Geometry::new(1312, 736, 120).unwrap().target_rows() + 8;
        assert_eq!(rows, 35313);
        let free = 16218 << 20;
        for (m, off, full) in [
            (rows, 39, 50),
            (45000, 31, 50),
            (52000, 26, 48),
            (53000, 25, 48),
            (65535, 15, 43),
        ] {
            let orig = VideoMemory::estimate(&model, m, 0, true).unwrap();
            let tiled = VideoMemory::estimate(&model, m, 4096, true).unwrap();
            assert_eq!(orig.resident_blocks(free, None), Some(off));
            assert_eq!(tiled.resident_blocks(free, None), Some(full));
            assert_eq!(
                tiled.resident_blocks(tiled.free_for_full_residency, None),
                Some(50)
            );
            assert_eq!(
                tiled.resident_blocks(tiled.free_for_full_residency - 1, None),
                Some(48)
            );
            assert_eq!(
                tiled.resident_blocks(free, Some(tiled.working_bytes + slot - 1)),
                None
            );
        }
        for (m, int8, tile, keep) in [
            (20492, true, 20544, 50),
            (35313, false, 16384, 50),
            (45000, false, 4096, 48),
            (45000, true, 16384, 50),
            (52000, true, 8192, 48),
        ] {
            let auto = VideoMemory::automatic(&model, m, int8, free, None).unwrap();
            assert_eq!(
                (auto.tile_rows, auto.resident_blocks(free, None)),
                (tile, Some(keep))
            );
            let fixed = VideoMemory::choose(
                &model,
                m,
                int8,
                free,
                None,
                Chunk::Fixed(4096),
                0,
                Packing::Separate,
                0,
            )
            .unwrap()
            .1;
            assert_eq!(fixed.tile_rows, 4096);
        }
        for m in [11178, 35313, 45000, 65535] {
            for limit in [0, 4 << 30, 8 << 30, 12 << 30, 16 << 30] {
                let a = VideoMemory::automatic(&model, m, true, free, Some(limit)).unwrap();
                for tile in [0, 16384, 8192, 4096, 2048, 1024] {
                    let fixed = VideoMemory::estimate(&model, m, tile, true).unwrap();
                    assert!(
                        a.resident_blocks(free, Some(limit))
                            >= fixed.resident_blocks(free, Some(limit))
                    );
                }
            }
        }
        if env!("TELA_COMPILED_ARCH") == "gfx1100" {
            for mode in [
                VideoAttention::KitchenInt8,
                VideoAttention::KitchenInt8Tiled,
                VideoAttention::KitchenSol,
                VideoAttention::KitchenSolTiled,
            ] {
                let kernel = crate::video_kitchen::Kernel::for_attention(mode).unwrap();
                let mut previous = 0;
                for reuse_v in [true, false] {
                    let policy = VideoExecution {
                        reuse_v,
                        chunk: Chunk::Fixed(4096),
                        ..VideoExecution::default()
                    };
                    let (p, b) =
                        VideoMemory::attention_plan(&model, 35337, mode, free, None, policy)
                            .unwrap();
                    assert_eq!(p.reuse_v, reuse_v);
                    assert!(p.shared >= kernel.bytes(35337).unwrap());
                    assert!(p.shared >= kernel.bytes(35311).unwrap());
                    assert_eq!(b.scratch_bytes, p.bytes());
                    if !reuse_v {
                        assert_eq!(p.bytes() - previous, 507379712);
                    }
                    let compact = VideoExecution {
                        ck_packing: Packing::V,
                        ..policy
                    };
                    let (small, reduced) =
                        VideoMemory::attention_plan(&model, 35337, mode, free, None, compact)
                            .unwrap();
                    assert!(small.ck_packing == Packing::V && reduced.ck_compact);
                    assert_eq!(small.reuse_v, reuse_v);
                    assert_eq!(small.shared, kernel.compact_bytes(35337).unwrap());
                    assert!(small.q >= 35392 * 7168 && small.shared >= 4096 * 28672 * 2);
                    // DensePlan is slightly smaller than the legacy generic
                    // INT8 reserve. Count the actual buffer delta separately.
                    assert_eq!(kernel.bytes(35337).unwrap() - small.shared, 253_689_856);
                    assert_eq!(
                        b.working_bytes - reduced.working_bytes,
                        p.shared - small.shared
                    );
                    assert!(b.working_bytes - reduced.working_bytes >= 253_689_856);
                    assert!(stream_tile(34891, small.shared).unwrap() < 34891);
                    assert_eq!(reduced.slot_bytes, b.slot_bytes);
                    let auto = VideoExecution {
                        chunk: Chunk::Auto,
                        ..compact
                    };
                    let (a, ab) =
                        VideoMemory::attention_plan(&model, 35337, mode, free, None, auto).unwrap();
                    assert_eq!(a.tile, 4096);
                    assert_eq!(ab.resident_blocks(free, None), Some(50));
                    let fixed = VideoExecution {
                        chunk: Chunk::Fixed(16384),
                        ..auto
                    };
                    let (f, _) =
                        VideoMemory::attention_plan(&model, 35337, mode, free, None, fixed)
                            .unwrap();
                    assert_eq!(f.tile, 16384);
                    assert_eq!(f.shared, 16384 * 28672 * 2);
                    let limit = Some(reduced.working_bytes + 50 * slot);
                    assert_eq!(reduced.resident_blocks(free, limit), Some(50));
                    assert!(b.resident_blocks(free, limit) < Some(50));
                    previous = p.bytes();
                }
            }
        }
        let ordinary = VideoExecution {
            chunk: Chunk::Fixed(4096),
            ..VideoExecution::default()
        };
        let packed = VideoExecution {
            kernel: crate::video_int4::Kernel::Panels,
            ..ordinary
        };
        assert_eq!(packed.panel_bytes(), 77_070_336);
        for m in [1, 193, 35337, 65535] {
            let plan = |exec| {
                VideoMemory::attention_plan(&model, m, VideoAttention::Bf16Wmma, free, None, exec)
                    .unwrap()
            };
            let (p, b) = plan(packed);
            let (old, base) = plan(ordinary);
            assert_eq!(p.shared, old.shared.max(packed.panel_bytes()));
            assert_eq!(b.slot_bytes, base.slot_bytes);
            if m == 35337 {
                assert_eq!(b.working_bytes, base.working_bytes);
            }
        }
        for mode in [
            VideoAttention::Int8,
            VideoAttention::Bf16,
            VideoAttention::Bf16Wmma,
        ] {
            let plan = |ck_packing| {
                VideoMemory::for_attention(
                    &model,
                    35337,
                    mode,
                    free,
                    None,
                    VideoExecution {
                        ck_packing,
                        ..packed
                    },
                )
                .unwrap()
            };
            for layout in [Packing::V, Packing::Kv, Packing::KvLive] {
                let effective = plan(layout);
                assert_eq!(
                    effective.working_bytes,
                    plan(Packing::Separate).working_bytes
                );
                assert!(!effective.ck_compact);
                assert_eq!(effective.ck_packing, "separate");
            }
        }
        model.layers[199].rank = 64;
        model.layers[199].group = 64;
        assert!(slot_bytes(&model).unwrap() > slot);
    }
}

#[cfg(test)]
pub(crate) mod kitchen_tests;
