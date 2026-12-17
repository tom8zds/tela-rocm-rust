//! A text- or image-conditioned video request independent of CLI parsing and media containers.
//! The caller supplies the shared H3 prompt encoder. It is consumed before
//! sampling, so prompt caches and mappings can be released before DiT load.
pub use crate::video_forward::{PlanInfo, ProgressEvent, StepInfo};
use crate::{
    audio_decode,
    edit_gpu::{encode_visual, encode_visual_pair, VisionFeatures},
    video_decode,
    video_encode::Encoder,
    video_execution::VideoExecution,
    video_forward::{self, Observation, SampleOptions},
};
use std::{
    path::Path,
    time::{Duration, Instant},
};
use tela_core::latent_upscaler::{
    plan_two_stage_schedule, resolve_upscale_target_size, LatentUpscaleMode, LatentUpscalerSpec,
    SplitScheduleRequest,
};
use tela_core::{
    ref2va::{Ref2vaAudioGeometry, Ref2vaCondition, Ref2vaTiming, REF2VA_KNOTS, REF2VA_SCHEDULE},
    reference::VisionPrompt,
    remake::{
        RemakeEngine, SwapCondition, SwapTiming, EDIT_KNOTS, EDIT_SCHEDULE, REF2VA_SHIFT,
        SWAP_KNOTS,
    },
    tokenizer::BpeTokenizer,
    video::{self, Geometry, VideoDit},
    video_condition::{EncodedPictures, Pictures, MAX_PREFIX},
    video_encoder::Clip,
    video_inpaint::{FacefixComposite, PixelComposite},
    MappedSafeTensors,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub struct VideoSource<'a> {
    pub dit: &'a Path,
    pub video_vae: &'a Path,
    pub audio_vae: Option<&'a Path>,
    pub tokenizer: &'a Path,
}

pub struct VideoRequest<'a> {
    pub grid: Geometry,
    pub frames: usize,
    pub prompt: &'a str,
    pub negative: Option<&'a str>,
    pub sample: SampleOptions,
    pub observation: Observation,
    pub execution: VideoExecution,
}
impl VideoRequest<'_> {
    pub fn validate(&self) -> Result<()> {
        self.validate_base()?;
        video::euler_grid(
            self.sample.steps,
            self.sample.shift[0],
            self.sample.shift[1],
        )?;
        Ok(())
    }
    fn validate_base(&self) -> Result<()> {
        let g = Geometry::new(self.grid.width, self.grid.height, self.frames)?;
        if g.width.min(g.height) < 64
            || g.width.max(g.height) > 4096
            || g.target_rows() > 65023
            || (g.frames, g.latent_frames, g.video_rows, g.audio_ticks)
                != (
                    self.grid.frames,
                    self.grid.latent_frames,
                    self.grid.video_rows,
                    self.grid.audio_ticks,
                )
        {
            return Err("invalid video grid, duration or sequence length".into());
        }
        if self.prompt.trim().is_empty() || self.negative.is_some_and(|s| s.trim().is_empty()) {
            return Err("expected nonempty video prompt".into());
        }
        if !self.sample.cfg.is_finite()
            || self.sample.cfg < 1.
            || (self.sample.cfg > 1.) != self.negative.is_some()
        {
            return Err("CFG > 1 requires a negative prompt".into());
        }
        Ok(())
    }
}

/// Extra latent-upscaler request carried through the ordinary video path.
pub struct LatentUpscaleRequest<'a> {
    pub checkpoint: &'a Path,
    pub spec: &'a LatentUpscalerSpec,
    /// Explicit `--knots` list (or a fixed preset ladder) for split mode.
    pub explicit_knots: Option<&'a [f32]>,
    /// Resolved base sigma list for refine/upscale-only; empty derives the
    /// usual Euler schedule from `sample.steps` and shifts.
    pub base_knots: &'a [f32],
}

/// Streaming pixel composite applied after video decode. `Full` blends on the
/// sampling canvas grid; `Facefix` resizes each render-grid frame back onto
/// the full canvas crop with mask/feather/border-ramp blending.
pub enum InpaintComposite {
    Full(PixelComposite),
    Facefix(FacefixComposite),
}

impl InpaintComposite {
    fn frames(&self) -> usize {
        match self {
            Self::Full(composite) => composite.frames,
            Self::Facefix(composite) => composite.frames,
        }
    }
    fn output_frame_bytes(&self) -> Result<usize> {
        let (w, h) = match self {
            Self::Full(composite) => (composite.width, composite.height),
            Self::Facefix(composite) => composite.output_size(),
        };
        w.checked_mul(h)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| "inpaint composite frame size overflow".into())
    }
    fn apply_frame(&self, frame: usize, gen_rgb: &[u8], out: &mut [u8]) -> Result<()> {
        match self {
            Self::Full(composite) => composite.apply_frame(frame, gen_rgb, out)?,
            Self::Facefix(composite) => composite.apply_frame(frame, gen_rgb, out)?,
        }
        Ok(())
    }
}

/// Extra canvas, mask and locked-audio inputs for H3 video region inpainting.
pub struct InpaintInput<'a> {
    /// Channel-first canvas latent `[24, T, H/16, W/16]`.
    pub clean_video: &'a [f32],
    /// Reduced latent mask `[24, T, H/16, W/16]`, or `None` for no mask.
    pub mask_video: Option<&'a [f32]>,
    /// Unscaled `[32, 2, ticks]` latent of the canvas soundtrack. `Some`
    /// locks audio to this canvas and delivers `delivered_pcm` unchanged.
    pub audio_base: Option<&'a [f32]>,
    /// Original 32 kHz stereo interleaved canvas PCM for locked audio.
    pub delivered_pcm: Option<Vec<f32>>,
    /// Requested denoise strength in `(0, 1]`.
    pub denoise: f32,
    /// Streaming pixel composite applied after video decode.
    pub composite: Option<InpaintComposite>,
}
impl InpaintInput<'_> {
    fn validate(&self, frames: usize, g: Geometry) -> Result<()> {
        if !self.denoise.is_finite() || !(self.denoise > 0. && self.denoise <= 1.) {
            return Err("inpaint denoise must be in (0, 1]".into());
        }
        if frames < 2
            || frames > g.frames
            || tela_core::video_inpaint::round_up_frames(frames)? != g.frames
        {
            return Err(
                "video inpaint requires 2 or more delivery frames within the 5 + 17k sampling grid"
                    .into(),
            );
        }
        let video_floats = g
            .video_rows
            .checked_mul(96)
            .ok_or("inpaint video latent size overflow")?;
        let audio_floats = g
            .audio_ticks
            .checked_mul(64)
            .ok_or("inpaint audio latent size overflow")?;
        if self.clean_video.len() != video_floats || !self.clean_video.iter().all(|v| v.is_finite())
        {
            return Err("invalid inpaint canvas latent".into());
        }
        if let Some(mask) = self.mask_video {
            if mask.len() != video_floats
                || mask
                    .iter()
                    .any(|v| !v.is_finite() || !(0. ..=1.).contains(v))
            {
                return Err("invalid reduced inpaint latent mask".into());
            }
        }
        match (self.audio_base, &self.delivered_pcm) {
            (Some(base), Some(pcm)) => {
                if base.len() != audio_floats || !base.iter().all(|v| v.is_finite()) {
                    return Err("invalid inpaint canvas audio latent".into());
                }
                if pcm.is_empty() || pcm.len() % 2 != 0 || !pcm.iter().all(|v| v.is_finite()) {
                    return Err("invalid inpaint delivered PCM".into());
                }
                let target_samples = (frames * 32000 + 12) / 24;
                if pcm.len() / 2 != target_samples {
                    return Err(
                        "inpaint delivered PCM must match the delivered video duration".into(),
                    );
                }
            }
            (None, None) => {}
            _ => return Err("inpaint audio base and delivered PCM must be paired".into()),
        }
        match &self.composite {
            Some(InpaintComposite::Full(composite)) => {
                if self.mask_video.is_none()
                    || composite.frames != frames
                    || composite.width != g.width
                    || composite.height != g.height
                {
                    return Err("inpaint pixel composite does not match the canvas grid".into());
                }
            }
            Some(InpaintComposite::Facefix(composite)) => {
                if self.mask_video.is_none()
                    || composite.frames != frames
                    || !composite.plan.active
                    || composite.plan.render_w != g.width
                    || composite.plan.render_h != g.height
                {
                    return Err("inpaint facefix composite does not match the canvas grid".into());
                }
            }
            None => {
                if self.mask_video.is_some() {
                    return Err("masked video inpaint requires a pixel composite".into());
                }
            }
        }
        Ok(())
    }
}

/// A sampled video owns only its latent grid and video decoder mapping.
/// Audio is interleaved 32 kHz stereo, already trimmed to the output duration.
pub struct SampledVideo {
    vae: MappedSafeTensors,
    grid: Geometry,
    frames: usize,
    video: Vec<f32>,
    audio: Option<Vec<f32>>,
    composite: Option<InpaintComposite>,
    execution: VideoExecution,
    pub sampling_time: Duration,
    pub profile: serde_json::Value,
    pub audio_time: Duration,
}
impl SampledVideo {
    pub fn audio(&self) -> Option<&[f32]> {
        self.audio.as_deref()
    }
    pub fn dimensions(&self) -> (usize, usize, usize) {
        (self.grid.width, self.grid.height, self.frames)
    }
    /// Emit packed RGB24 in presentation order. No full decoded clip is held.
    pub fn stream(self, emit: impl FnMut(&[u8]) -> std::result::Result<(), String>) -> Result<()> {
        self.stream_profiled(emit).map(|_| ())
    }
    pub fn stream_profiled(
        self,
        mut emit: impl FnMut(&[u8]) -> std::result::Result<(), String>,
    ) -> Result<video_decode::DecodeStats> {
        let Self {
            vae,
            grid,
            frames,
            video,
            composite,
            execution,
            ..
        } = self;
        let frame_bytes = grid.width * grid.height * 3;
        let output_bytes = composite
            .as_ref()
            .map(InpaintComposite::output_frame_bytes)
            .transpose()?;
        let mut out = Vec::new();
        let mut index = 0usize;
        let result = video_decode::decode_profiled(&vae, &grid, &video, frames, execution, |rgb| {
            if let Some(composite) = &composite {
                if rgb.len() != frame_bytes {
                    return Err("inpaint decoded frame size mismatch".into());
                }
                let need = output_bytes.unwrap_or(0);
                if out.len() != need {
                    out.resize(need, 0);
                }
                composite
                    .apply_frame(index, rgb, &mut out)
                    .map_err(|e| e.to_string())?;
                index += 1;
                emit(&out)
            } else {
                index += 1;
                emit(rgb)
            }
        });
        let stats = result?;
        if let Some(composite) = &composite {
            if index != composite.frames() {
                return Err("inpaint decoded frame count mismatch".into());
            }
        }
        Ok(stats)
    }
}
/// Only the explicit CLI Swap path constructs this model. The official name
/// selects the role, while VideoDit checks the complete grouped INT4 layout.
pub struct SwapModel {
    st: MappedSafeTensors,
    model: VideoDit,
    execution: VideoExecution,
}

pub struct SwapInput<'a> {
    pub timing: SwapTiming,
    pub video_vae: MappedSafeTensors,
    pub condition: SwapCondition,
    pub text: &'a [f32],
    pub pcm: Vec<f32>,
    pub seed: u64,
    pub attention: video_forward::VideoAttention,
}

impl SwapModel {
    pub fn check_name(path: &Path) -> Result<()> {
        let expected = "viggle-remake-swap-int4.safetensors";
        if !path
            .file_name()
            .and_then(|v| v.to_str())
            .is_some_and(|v| v.eq_ignore_ascii_case(expected))
        {
            return Err(format!("remake-swap requires --checkpoint {expected}").into());
        }
        Ok(())
    }
    pub fn open(path: &Path) -> Result<Self> {
        Self::check_name(path)?;
        let resolved = path.canonicalize()?;
        Self::check_name(&resolved)?;
        let st = MappedSafeTensors::open(resolved)?;
        let model = VideoDit::inspect(&st)?;
        let execution = VideoExecution::from_env()?;
        execution.validate_model(&model)?;
        Ok(Self {
            st,
            model,
            execution,
        })
    }
    pub fn weights(&self) -> &MappedSafeTensors {
        &self.st
    }
    fn validate_grid(input: &SwapInput<'_>) -> Result<()> {
        let g = input.timing.grid();
        let plan = input.condition.visual().plan();
        let target = plan.target();
        if (g.width, g.height, g.frames) != (target.width, target.height, target.frames) {
            return Err("Swap timing and visual grid mismatch".into());
        }
        Ok(())
    }
    /// Diagnostic only. A prefix has neither a video latent nor a decoder.
    pub fn timing(self, input: SwapInput<'_>) -> Result<serde_json::Value> {
        Self::validate_grid(&input)?;
        input.timing.validate_pcm(&input.pcm)?;
        let video_forward::SwapReport(report) = video_forward::sample_swap(
            &self.st,
            &self.model,
            &input,
            self.execution,
            false,
            |_| {},
        )?;
        Ok(report)
    }
    pub fn sample(self, input: SwapInput<'_>) -> Result<SampledVideo> {
        self.sample_observed(input, false, |_| {})
    }
    pub fn sample_observed(
        self,
        mut input: SwapInput<'_>,
        preview: bool,
        mut on_event: impl FnMut(ProgressEvent<'_>),
    ) -> Result<SampledVideo> {
        Self::validate_grid(&input)?;
        let g = input.timing.grid();
        let plan = input.condition.visual().plan();
        let pcm = input.timing.delivery_pcm(std::mem::take(&mut input.pcm))?;
        let start = Instant::now();
        let sampled: video_forward::SwapSample = video_forward::sample_swap(
            &self.st,
            &self.model,
            &input,
            self.execution,
            preview,
            &mut on_event,
        )?;
        let sampling_time = start.elapsed();
        let result = SampledVideo {
            vae: input.video_vae,
            grid: g,
            frames: input.timing.frames(),
            video: sampled.video,
            audio: Some(pcm),
            composite: None,
            execution: self.execution,
            sampling_time,
            profile: serde_json::json!({
                "workflow":"remake-swap", "sampler":"euler", "cfg":1,
                "knots":SWAP_KNOTS, "evaluations":SWAP_KNOTS.len()-1,
                "attention":sampled.attention.name(), "forced_audio":true, "seed":input.seed,
                "video_rope":sampled.execution.rope_name(), "video_gemm":sampled.execution.gemm_name(),
                "ck_packing":sampled.workspace.ck_packing.name(), "reuse_v":sampled.workspace.reuse_v,
                "tile_rows":sampled.workspace.tile, "scratch_bytes":sampled.workspace.bytes(),
                "joint_rows":plan.rows(), "text_rows":plan.text(), "target_rows":g.target_rows(),
                "target_size":[g.width, g.height], "guide_size":plan.guide().size(), "guide_rows":plan.guide().rows(),
                "references":plan.sheets().len(), "sheet_rows":plan.sheets().iter().map(|c| c.rows()).collect::<Vec<_>>(),
                "frames":input.timing.frames(), "sampling_frames":g.frames,
                "audio_ticks":g.audio_ticks, "encoder_steps":input.timing.encoder_steps(),
                "audio_samples":input.timing.output_samples(),
                "sampling_ms":sampling_time.as_millis(), "step_ms":sampled.step_ms,
            }),
            // No audio decoding. Delivery uses the original interleaved PCM.
            audio_time: Duration::ZERO,
        };
        on_event(ProgressEvent::SampleDone { sampling_time });
        Ok(result)
    }
}

/// Dedicated Viggle Edit INT4 model. The edit checkpoint must not be
/// renamed or replaced by the Swap checkpoint.
pub struct EditModel {
    st: MappedSafeTensors,
    model: VideoDit,
    execution: VideoExecution,
}

pub struct EditInput<'a> {
    pub timing: SwapTiming,
    pub video_vae: MappedSafeTensors,
    pub condition: SwapCondition,
    pub text: &'a [f32],
    pub pcm: Vec<f32>,
    pub seed: u64,
    pub attention: video_forward::VideoAttention,
    pub keyframe_until: f32,
}

impl EditModel {
    pub fn check_name(path: &Path) -> Result<()> {
        RemakeEngine::ViggleEdit.check_checkpoint(path)?;
        Ok(())
    }
    pub fn open(path: &Path) -> Result<Self> {
        Self::check_name(path)?;
        let resolved = path.canonicalize()?;
        Self::check_name(&resolved)?;
        let st = MappedSafeTensors::open(resolved)?;
        let model = VideoDit::inspect(&st)?;
        let execution = VideoExecution::from_env()?;
        execution.validate_model(&model)?;
        Ok(Self {
            st,
            model,
            execution,
        })
    }
    pub fn weights(&self) -> &MappedSafeTensors {
        &self.st
    }
    fn validate_input(input: &EditInput<'_>) -> Result<()> {
        let g = input.timing.grid();
        let plan = input.condition.visual().plan();
        let target = plan.target();
        if (g.width, g.height, g.frames) != (target.width, target.height, target.frames) {
            return Err("Edit timing and visual grid mismatch".into());
        }
        if input.condition.schedule() != EDIT_SCHEDULE {
            return Err("Edit requires the dedicated six-step edit schedule".into());
        }
        if !input.keyframe_until.is_finite() || !(0. ..=1.).contains(&input.keyframe_until) {
            return Err("keyframe_until must be in [0, 1]".into());
        }
        Ok(())
    }
    pub fn sample(self, input: EditInput<'_>) -> Result<SampledVideo> {
        self.sample_observed(input, false, |_| {})
    }
    pub fn sample_observed(
        self,
        mut input: EditInput<'_>,
        preview: bool,
        mut on_event: impl FnMut(ProgressEvent<'_>),
    ) -> Result<SampledVideo> {
        Self::validate_input(&input)?;
        let g = input.timing.grid();
        let plan = input.condition.visual().plan();
        let pcm = input.timing.delivery_pcm(std::mem::take(&mut input.pcm))?;
        let start = Instant::now();
        let sampled: video_forward::EditSample = video_forward::sample_edit(
            &self.st,
            &self.model,
            &input,
            self.execution,
            preview,
            &mut on_event,
        )?;
        let sampling_time = start.elapsed();
        let keyframes: Vec<_> = plan
            .keyframes()
            .iter()
            .map(|k| serde_json::json!({"frame": k.frame, "rows": k.clip.rows(), "size": k.clip.size()}))
            .collect();
        let dropped_steps = if plan.keyframes().is_empty() || input.keyframe_until <= 0. {
            0
        } else {
            EDIT_KNOTS[..EDIT_KNOTS.len() - 1]
                .iter()
                .filter(|&&sigma| sigma < input.keyframe_until)
                .count()
        };
        let result = SampledVideo {
            vae: input.video_vae,
            grid: g,
            frames: input.timing.frames(),
            video: sampled.video,
            audio: Some(pcm),
            composite: None,
            execution: self.execution,
            sampling_time,
            profile: serde_json::json!({
                "workflow":"viggle-edit", "route":"viggle_edit",
                "sampler":"euler", "cfg":1,
                "knots":EDIT_KNOTS, "evaluations":EDIT_KNOTS.len()-1,
                "attention":sampled.attention.name(), "forced_audio":true, "seed":input.seed,
                "video_rope":sampled.execution.rope_name(), "video_gemm":sampled.execution.gemm_name(),
                "ck_packing":sampled.workspace.ck_packing.name(), "reuse_v":sampled.workspace.reuse_v,
                "tile_rows":sampled.workspace.tile, "scratch_bytes":sampled.workspace.bytes(),
                "joint_rows":plan.rows(), "joint_rows_no_kf":plan.rows_without_keyframes(),
                "keyframe_rows":plan.keyframe_rows(), "keyframes":keyframes,
                "keyframe_until":input.keyframe_until,
                "keyframe_dropped_steps":dropped_steps,
                "keyframe_kept_steps":EDIT_KNOTS.len()-1-dropped_steps,
                "text_rows":plan.text(), "target_rows":g.target_rows(),
                "target_size":[g.width, g.height], "guide_size":plan.guide().size(), "guide_rows":plan.guide().rows(),
                "references":plan.sheets().len(), "sheet_rows":plan.sheets().iter().map(|c| c.rows()).collect::<Vec<_>>(),
                "frames":input.timing.frames(), "sampling_frames":g.frames,
                "audio_ticks":g.audio_ticks, "encoder_steps":input.timing.encoder_steps(),
                "audio_samples":input.timing.output_samples(),
                "sampling_ms":sampling_time.as_millis(), "step_ms":sampled.step_ms,
            }),
            audio_time: Duration::ZERO,
        };
        on_event(ProgressEvent::SampleDone { sampling_time });
        Ok(result)
    }
}

/// Dedicated Exp2VA route model: official Ref2VA INT4 checkpoint with the
/// required Pika Flex LoRA. The base 25-step path is intentionally absent.
pub struct Ref2vaModel {
    st: MappedSafeTensors,
    model: VideoDit,
    execution: VideoExecution,
    adapter: std::sync::Arc<crate::video_lora::Adapter>,
}
pub struct Ref2vaInput<'a> {
    pub timing: Ref2vaTiming,
    pub video_vae: MappedSafeTensors,
    pub condition: Ref2vaCondition,
    pub text: &'a [f32],
    pub tags: &'a [i32],
    /// Source-rate audio cut geometry used for reference and target rows.
    pub audio: Ref2vaAudioGeometry,
    /// Sample rate of the delivered original stereo PCM.
    pub audio_rate: usize,
    /// Delivered stereo interleaved original PCM, cut to target duration.
    pub pcm: Vec<f32>,
    pub seed: u64,
    pub attention: video_forward::VideoAttention,
}
impl Ref2vaModel {
    pub fn check_name(path: &Path) -> Result<()> {
        RemakeEngine::Ref2va.check_checkpoint(path)?;
        Ok(())
    }
    pub fn open(path: &Path, adapter: std::sync::Arc<crate::video_lora::Adapter>) -> Result<Self> {
        Self::check_name(path)?;
        let resolved = path.canonicalize()?;
        Self::check_name(&resolved)?;
        if adapter.recipe() != crate::video_lora::Recipe::Pika {
            return Err("ref2va requires --lora pika_h3_flex_ref2va_v1_bf16.safetensors; base 25-step Ref2VA is not enabled".into());
        }
        let st = MappedSafeTensors::open(resolved)?;
        let model = VideoDit::inspect(&st)?;
        let execution = VideoExecution::from_env()?;
        if execution.preset != crate::video_execution::VideoPreset::Default
            || execution.step_cache != video_forward::StepCache::Off
        {
            return Err("Ref2VA disallows video presets and step cache".into());
        }
        execution.validate_model(&model)?;
        adapter.recipe().check(
            6,
            video::PIKA_SHIFT,
            1.,
            video_forward::StepCache::Off,
            Some("ref2va"),
        )?;
        adapter.check_base(path, &st, &model)?;
        execution.validate_adapter(&adapter)?;
        let execution = execution.with_adapter_budget(&adapter);
        Ok(Self {
            st,
            model,
            execution,
            adapter,
        })
    }
    pub fn weights(&self) -> &MappedSafeTensors {
        &self.st
    }
    pub fn adapter(&self) -> &std::sync::Arc<crate::video_lora::Adapter> {
        &self.adapter
    }
    fn validate_input(input: &Ref2vaInput<'_>) -> Result<()> {
        let g = input.timing.grid();
        let plan = input.condition.plan();
        let target = plan.target();
        if (g.width, g.height, g.frames) != (target.width, target.height, target.frames) {
            return Err("Ref2VA timing and visual grid mismatch".into());
        }
        if input.condition.schedule() != REF2VA_SCHEDULE {
            return Err("Ref2VA requires the Pika Flex six-step LCM schedule".into());
        }
        if input.tags.len() != plan.text() || input.tags.iter().any(|&t| !matches!(t, 0 | 1)) {
            return Err("Ref2VA prompt tags must match the text rows".into());
        }
        let expected = input
            .timing
            .source_audio(input.audio.cut, input.audio_rate, 2)?;
        if expected != input.audio || input.audio.reference_t != plan.ref_audio_t() {
            return Err("Ref2VA reference audio crop does not match the plan".into());
        }
        let delivered = input
            .timing
            .source_cut_limit(input.audio_rate)?
            .min(input.timing.requested_source_samples(input.audio_rate)?);
        let delivered = input.audio.cut.min(delivered);
        if input.pcm.len() != delivered * 2 || !input.pcm.iter().all(|v| v.is_finite()) {
            return Err("invalid Ref2VA delivered original PCM".into());
        }
        if !input.pcm.iter().any(|&v| v != 0.) {
            return Err("silent Ref2VA guide audio".into());
        }
        Ok(())
    }
    pub fn sample(self, input: Ref2vaInput<'_>) -> Result<SampledVideo> {
        self.sample_observed(input, false, |_| {})
    }
    pub fn sample_observed(
        self,
        mut input: Ref2vaInput<'_>,
        preview: bool,
        mut on_event: impl FnMut(ProgressEvent<'_>),
    ) -> Result<SampledVideo> {
        Self::validate_input(&input)?;
        let g = input.timing.grid();
        let plan = input.condition.plan();
        let audio = input.audio;
        let pcm = std::mem::take(&mut input.pcm);
        let delivery_samples = pcm.len() / 2;
        let start = Instant::now();
        let sampled: video_forward::Ref2vaSample = video_forward::sample_ref2va(
            &self.st,
            &self.model,
            &input,
            self.execution,
            self.adapter.clone(),
            preview,
            &mut on_event,
        )?;
        let sampling_time = start.elapsed();
        let guide = plan.guide();
        let mut profile = serde_json::json!({
            "workflow":"ref2va", "route":"ref2va",
            "sampler":"lcm", "cfg":1,
            "knots":REF2VA_KNOTS, "evaluations":REF2VA_KNOTS.len()-1, "shift":REF2VA_SHIFT,
            "attention":sampled.attention.name(), "forced_audio":true, "seed":input.seed,
            "video_rope":sampled.execution.rope_name(), "video_gemm":sampled.execution.gemm_name(),
            "ck_packing":sampled.workspace.ck_packing.name(), "reuse_v":sampled.workspace.reuse_v,
            "tile_rows":sampled.workspace.tile, "scratch_bytes":sampled.workspace.bytes(),
            "frames":input.timing.frames(), "sampling_frames":g.frames,
            "sampling_ms":sampling_time.as_millis(), "step_ms":sampled.step_ms,
        });
        let details = serde_json::json!({
            "joint_rows":plan.rows(), "text_rows":plan.text(), "target_rows":g.target_rows(),
            "target_size":[g.width, g.height], "guide_size":guide.size(),
            "guide_frames":guide.frames(), "guide_rows":guide.rows(),
            "references":plan.sheets().len(),
            "sheet_rows":plan.sheets().iter().map(|c| c.rows()).collect::<Vec<_>>(),
        });
        let audio_lora = serde_json::json!({
            "audio_source_rate":input.audio_rate,
            "audio_ref_steps":plan.ref_audio_t(),
            "audio_ref_offset":audio.reference_offset,
            "audio_cut":audio.cut,
            "audio_wave_samples":audio.wave_samples,
            "audio_ref_rows":plan.audio_reference_rows(),
            "audio_ticks":g.audio_ticks,
            "audio_target_crop_steps":g.audio_ticks,
            "audio_reference_crop_steps":plan.ref_audio_t(),
            "audio_samples":delivery_samples,
            "requested_audio_samples":input.timing.requested_source_samples(input.audio_rate)?,
            "lora": {
                "name":self.adapter.variant,
                "recipe":self.adapter.recipe().name(),
                "strength":self.adapter.strength(),
                "block_bytes":self.adapter.block_bytes(),
            },
        });
        if let Some(dst) = profile.as_object_mut() {
            for other in [details, audio_lora] {
                if let Some(src) = other.as_object() {
                    for (k, v) in src {
                        dst.insert(k.clone(), v.clone());
                    }
                }
            }
        }
        let result = SampledVideo {
            vae: input.video_vae,
            grid: g,
            frames: input.timing.frames(),
            video: sampled.video,
            audio: Some(pcm),
            composite: None,
            execution: sampled.execution,
            sampling_time,
            profile,
            audio_time: Duration::ZERO,
        };
        on_event(ProgressEvent::SampleDone { sampling_time });
        Ok(result)
    }
}

/// Allow about 2 dB of headroom for AAC reconstruction overshoot. Apply
/// one gain to both channels and never raise an already quiet track.
fn pcm_headroom(samples: &mut [f32]) -> f32 {
    let peak = samples.iter().fold(0f32, |v, x| v.max(x.abs()));
    if peak <= 0.7943282 {
        return 1.;
    }
    let gain = 0.7943282 / peak;
    for x in samples {
        *x *= gain;
    }
    gain
}
fn align_pcm(mut samples: Vec<f32>, frames: usize) -> Vec<f32> {
    let count = (frames * 32000 + 12) / 24;
    samples.resize(count * 2, 0.);
    samples
}

/// Images are already oriented, fitted RGB24. Only the Qwen branch can
/// use a smaller grid. Causal video latents keep the full planned geometry.
pub struct PictureInput {
    pub rgb: image::RgbImage,
    pub vision: Option<image::RgbImage>,
    /// Original decoded pixels for FL2VA keyframes, refitted at a stage-2
    /// target resolution without resampling the stage-1 raster.
    pub source_rgb: Option<image::RgbImage>,
}
pub struct GuideInput {
    pub rgb: Vec<u8>,
    pub vision_size: (usize, usize),
}
struct Feature {
    label: String,
    visual: VisionFeatures,
    audio_tag: bool,
}
pub struct VideoPictures<'a> {
    pub guide: Option<GuideInput>,
    pub plan: Pictures,
    pub images: Vec<PictureInput>,
    pub text_encoder: &'a Path,
}
fn make_prompt(
    tokenizer: &BpeTokenizer,
    instruction: &str,
    features: &[Feature],
) -> Result<VisionPrompt> {
    let mut prompt = VisionPrompt::default();
    for item in features {
        let x = &item.visual;
        if item.audio_tag {
            prompt.text(&tokenizer.encode("<Audio 1>: "));
        }
        if let Some(time) = item.label.strip_prefix("<Video 1>: ") {
            prompt.text(&tokenizer.encode("<Video 1>: "));
            prompt.text(&tokenizer.encode(time));
        } else {
            prompt.text(&tokenizer.encode(&item.label));
        }
        prompt.picture_shared(x.grid[0], x.grid[1], x.merged.clone(), x.deep.clone())?;
    }
    let ids = tokenizer.encode(instruction);
    if !(1..=512).contains(&ids.len()) {
        return Err("expected 1..512 video instruction tokens".into());
    }
    prompt.text(&ids);
    if prompt.ids.len() > MAX_PREFIX {
        return Err("video prompt with pictures exceeds 1536 tokens".into());
    }
    Ok(prompt)
}
impl VideoPictures<'_> {
    /// Build the same picture condition and prompt without entering the
    /// sampler or loading the output codecs in a single-evaluation probe.
    #[cfg(test)]
    pub(crate) fn probe_prompt(
        self,
        vae: &MappedSafeTensors,
        seed: u64,
        tokenizer: &BpeTokenizer,
        instruction: &str,
    ) -> Result<(EncodedPictures, VisionPrompt)> {
        let (pictures, features) = self.encode(vae, seed)?;
        Ok((pictures, make_prompt(tokenizer, instruction, &features)?))
    }

    fn encode(
        &self,
        vae: &MappedSafeTensors,
        seed: u64,
    ) -> Result<(EncodedPictures, Vec<Feature>)> {
        let offset = usize::from(self.guide.is_some());
        let plan_guide = self
            .plan
            .inputs()
            .first()
            .is_some_and(|p| p.role == tela_core::video_condition::FrameRole::Guide);
        if self.images.len() + offset != self.plan.inputs().len()
            || self.guide.is_some() != plan_guide
        {
            return Err("video picture count mismatch".into());
        }
        let start = Instant::now();
        let mut latents = Vec::new();
        let encoder = if self.guide.is_some() || !self.images.is_empty() {
            Some(Encoder::load(vae)?)
        } else {
            None
        };
        if let Some(guide) = &self.guide {
            let clip = self.plan.inputs()[0].clip;
            let (qw, qh) = guide.vision_size;
            if guide.rgb.len() != clip.frame_bytes() * clip.frames()
                || [qw, qh]
                    .iter()
                    .any(|n| !(32..=4096).contains(n) || n % 32 != 0)
                || qw * qh > 1024 * 1024
            {
                return Err("invalid Ref2VA video geometry".into());
            }
            let data = encoder.as_ref().expect("guide requires encoder").encode(
                clip,
                guide.rgb.as_slice(),
                |i, n| eprintln!("Video guide VAE {i}/{n}"),
            )?;
            eprintln!(
                "Video reference frames={} latent_frames={} rows={}",
                clip.frames(),
                clip.latent_frames(),
                clip.rows()
            );
            latents.push(data);
        }
        for (i, (pic, input)) in self.plan.inputs()[offset..]
            .iter()
            .zip(&self.images)
            .enumerate()
        {
            let (w, h) = pic.clip.size();
            if input.rgb.dimensions() != (w as u32, h as u32) {
                return Err("video picture grid mismatch".into());
            }
            let latent = encoder.as_ref().expect("pictures require encoder").encode(
                pic.clip,
                &input.rgb.as_raw()[..],
                |_, _| {},
            )?;
            eprintln!(
                "Video VAE conditioning {}/{} {:?} {w}x{h} rows={}",
                i + 1,
                self.images.len(),
                pic.role,
                pic.clip.rows()
            );
            latents.push(latent);
        }
        drop(encoder);
        let condition = self.plan.clone().condition(latents, seed)?;
        let te = MappedSafeTensors::open(self.text_encoder)?;
        let mut features = Vec::new();
        for (i, input) in self.images.iter().enumerate() {
            let img = input.vision.as_ref().unwrap_or(&input.rgb);
            let (w, h) = img.dimensions();
            let f = encode_visual(img.as_raw(), h as usize, w as usize, &te)?;
            eprintln!(
                "Video vision {}/{} {w}x{h} rows={}",
                i + 1,
                self.images.len(),
                f.grid[0] * f.grid[1]
            );
            features.push(Feature {
                label: format!("<Picture {}>: ", i + 1),
                visual: f,
                audio_tag: false,
            });
        }
        if let Some(guide) = &self.guide {
            let clip = condition.plan().inputs()[0].clip;
            let (w, h) = clip.size();
            let (qw, qh) = guide.vision_size;
            let get_frame = |i: usize| -> Vec<u8> {
                let n = clip.frame_bytes();
                let bytes = guide.rgb[i * n..(i + 1) * n].to_vec();
                if (qw, qh) == (w, h) {
                    return bytes;
                }
                let frame = image::RgbImage::from_raw(w as u32, h as u32, bytes).unwrap();
                image::imageops::resize(
                    &frame,
                    qw as u32,
                    qh as u32,
                    image::imageops::FilterType::Lanczos3,
                )
                .into_raw()
            };
            for first in (0..clip.frames()).step_by(24) {
                let second = if first + 12 < clip.frames() {
                    first + 12
                } else {
                    first
                };
                let time = (first + second) as f64 / 48.;
                let label = format!(
                    "{}<{time:.1} seconds>",
                    if first == 0 { "<Video 1>: " } else { "" }
                );
                let visual =
                    encode_visual_pair(&get_frame(first), &get_frame(second), qh, qw, &te)?;
                eprintln!(
                    "Video guide vision frames={first},{second} time={time:.1} rows={}",
                    visual.grid[0] * visual.grid[1]
                );
                features.push(Feature {
                    label,
                    visual,
                    audio_tag: false,
                });
            }
        }
        eprintln!("Video picture inputs encoded in {:.2?}", start.elapsed());
        Ok((condition, features))
    }

    /// Rebuild stage-2 VAE condition rows for a latent-upscaler target grid.
    /// Sheet and guide latents are reused from stage 1; keyframes are refitted
    /// from their original pixels at the new grid and all rows are augmented
    /// with the stage-2 seed, mirroring the reference handoff.
    fn encode_stage2(
        &self,
        vae: &MappedSafeTensors,
        g2: Geometry,
        frames: usize,
        seed: u64,
        stage1: &EncodedPictures,
    ) -> Result<EncodedPictures> {
        use tela_core::video_condition::{FrameRole, Picture, Pictures};
        let raw = stage1.raw_latents();
        let inputs1 = self.plan.inputs();
        let offset = usize::from(self.guide.is_some());
        if raw.len() != inputs1.len() || self.images.len() + offset != inputs1.len() {
            return Err("stage-2 picture state mismatch".into());
        }
        let mut inputs = Vec::with_capacity(inputs1.len());
        let mut latents = Vec::with_capacity(inputs1.len());
        let mut encoder: Option<Encoder> = None;
        let mut image_index = 0usize;
        for (index, pic) in inputs1.iter().enumerate() {
            match pic.role {
                FrameRole::Guide => {
                    inputs.push(*pic);
                    latents.push(raw[index].clone());
                }
                FrameRole::First | FrameRole::Last => {
                    let input = self
                        .images
                        .get(image_index)
                        .ok_or("missing stage-2 keyframe image")?;
                    image_index += 1;
                    let clip = Clip::new(g2.width, g2.height, 1)?;
                    let source = input.source_rgb.as_ref().unwrap_or(&input.rgb);
                    let rgb = image::DynamicImage::ImageRgb8(source.clone())
                        .resize_to_fill(
                            g2.width as u32,
                            g2.height as u32,
                            image::imageops::FilterType::Lanczos3,
                        )
                        .into_rgb8();
                    let enc = match &encoder {
                        Some(enc) => enc,
                        None => {
                            encoder = Some(Encoder::load(vae)?);
                            encoder.as_ref().expect("just loaded")
                        }
                    };
                    let latent = enc.encode(clip, &rgb.as_raw()[..], |_, _| {})?;
                    inputs.push(Picture {
                        role: pic.role,
                        clip,
                    });
                    latents.push(latent);
                }
                FrameRole::Sheet => {
                    image_index += 1;
                    inputs.push(*pic);
                    latents.push(raw[index].clone());
                }
            }
        }
        if image_index != self.images.len() {
            return Err("stage-2 picture count mismatch".into());
        }
        drop(encoder);
        let refmods = self.plan.refmods().to_vec();
        let plan = Pictures::new_with_refmods(g2, frames, inputs, refmods)?;
        plan.condition(latents, seed).map_err(|e| e.into())
    }
}

/// Ref2VA VAE inputs and Qwen prompt pieces. Images are fitted RGB24;
/// optional smaller vision rasters are chosen by the caller's vision budget.
pub struct Ref2vaSheet {
    pub clip: Clip,
    pub rgb: image::RgbImage,
    pub vision: Option<image::RgbImage>,
}
pub struct Ref2vaPictures<'a> {
    pub guide_clip: Clip,
    pub guide_rgb: Vec<u8>,
    pub guide_vision_size: (usize, usize),
    pub soundtrack: bool,
    pub sheets: Vec<Ref2vaSheet>,
    pub text_encoder: &'a Path,
}

fn guide_pair_specs(frames: usize) -> Vec<(usize, usize, f64)> {
    (0..frames)
        .step_by(24)
        .map(|first| {
            let second = if first + 12 < frames {
                first + 12
            } else {
                first
            };
            (first, second, (first + second) as f64 / 48.)
        })
        .collect()
}

fn ref2va_vision_count(size: (usize, usize)) -> Result<usize> {
    let (w, h) = size;
    if [w, h]
        .iter()
        .any(|d| !(32..=4096).contains(d) || d % 32 != 0)
        || (w / 32) * (h / 32) > 1024
    {
        return Err("invalid Ref2VA vision grid".into());
    }
    Ok((w / 32) * (h / 32))
}

/// Token count of the Qwen prompt before running any vision encoder.
/// Mirrors make_prompt's separate label/time tokenization. The instruction
/// alone is limited to 1..=512 tokens; the returned complete multimodal
/// prefix is limited to 1..=MAX_PREFIX and is what `Ref2va::new` expects.
pub fn ref2va_prompt_rows(
    tokenizer: &BpeTokenizer,
    instruction: &str,
    guide_frames: usize,
    guide_vision_size: (usize, usize),
    soundtrack: bool,
    sheet_vision_sizes: &[(usize, usize)],
) -> Result<usize> {
    let mut n = 0;
    for (i, &size) in sheet_vision_sizes.iter().enumerate() {
        n += tokenizer.encode(&format!("<Picture {}>: ", i + 1)).len();
        n += 2 + ref2va_vision_count(size)?;
    }
    let guide_count = ref2va_vision_count(guide_vision_size)?;
    for (index, (_, _, time)) in guide_pair_specs(guide_frames).into_iter().enumerate() {
        if index == 0 {
            if soundtrack {
                n += tokenizer.encode("<Audio 1>: ").len();
            }
            n += tokenizer.encode("<Video 1>: ").len();
            n += tokenizer.encode(&format!("<{time:.1} seconds>")).len();
        } else {
            n += tokenizer.encode(&format!("<{time:.1} seconds>")).len();
        }
        n += 2 + guide_count;
    }
    let ids = tokenizer.encode(instruction);
    if !(1..=512).contains(&ids.len()) {
        return Err("expected 1..512 video instruction tokens".into());
    }
    n += ids.len();
    if !(1..=MAX_PREFIX).contains(&n) {
        return Err("video prompt with pictures exceeds 1536 tokens".into());
    }
    Ok(n)
}

impl Ref2vaPictures<'_> {
    /// Encode fitted guide/sheet pixels with the video VAE and build the
    /// Qwen prompt with sheets first, then <Audio 1> and paired guide frames.
    /// Noise augmentation and layout ordering happen in core `Ref2va`.
    pub fn encode(
        self,
        vae: &MappedSafeTensors,
        tokenizer: &BpeTokenizer,
        instruction: &str,
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>, VisionPrompt)> {
        if self.sheets.is_empty() || self.sheets.len() > 9 {
            return Err("Ref2VA requires 1..9 reference images".into());
        }
        let (gw, gh) = self.guide_clip.size();
        if self.guide_rgb.len() != self.guide_clip.frame_bytes() * self.guide_clip.frames() {
            return Err("invalid Ref2VA guide pixel buffer".into());
        }
        let (qw, qh) = self.guide_vision_size;
        ref2va_vision_count((qw, qh))?;
        for sheet in &self.sheets {
            let (w, h) = sheet.clip.size();
            if sheet.clip.frames() != 1 || sheet.rgb.dimensions() != (w as u32, h as u32) {
                return Err("Ref2VA sheet grid mismatch".into());
            }
            let img = sheet.vision.as_ref().unwrap_or(&sheet.rgb);
            ref2va_vision_count((img.width() as usize, img.height() as usize))?;
        }
        let start = Instant::now();
        let encoder = Encoder::load(vae)?;
        let guide_latent = encoder.encode(self.guide_clip, self.guide_rgb.as_slice(), |i, n| {
            eprintln!("Ref2VA guide VAE {i}/{n}")
        })?;
        eprintln!(
            "Ref2VA guide frames={} latent_frames={} rows={}",
            self.guide_clip.frames(),
            self.guide_clip.latent_frames(),
            self.guide_clip.rows()
        );
        let mut sheet_latents = Vec::with_capacity(self.sheets.len());
        for (i, sheet) in self.sheets.iter().enumerate() {
            let latent = encoder.encode(sheet.clip, &sheet.rgb.as_raw()[..], |_, _| {})?;
            eprintln!(
                "Ref2VA sheet VAE {}/{} {}x{} rows={}",
                i + 1,
                self.sheets.len(),
                sheet.clip.size().0,
                sheet.clip.size().1,
                sheet.clip.rows()
            );
            sheet_latents.push(latent);
        }
        drop(encoder);
        let te = MappedSafeTensors::open(self.text_encoder)?;
        let mut features = Vec::new();
        for (i, sheet) in self.sheets.iter().enumerate() {
            let img = sheet.vision.as_ref().unwrap_or(&sheet.rgb);
            let (w, h) = img.dimensions();
            let f = encode_visual(img.as_raw(), h as usize, w as usize, &te)?;
            eprintln!(
                "Ref2VA sheet vision {}/{} {w}x{h} rows={}",
                i + 1,
                self.sheets.len(),
                f.grid[0] * f.grid[1]
            );
            features.push(Feature {
                label: format!("<Picture {}>: ", i + 1),
                visual: f,
                audio_tag: false,
            });
        }
        let frame_bytes = (gw * gh * 3) as usize;
        let get_frame = |i: usize| -> Vec<u8> {
            let bytes = self.guide_rgb[i * frame_bytes..(i + 1) * frame_bytes].to_vec();
            if (qw, qh) == (gw, gh) {
                return bytes;
            }
            let frame = image::RgbImage::from_raw(gw as u32, gh as u32, bytes).unwrap();
            image::imageops::resize(
                &frame,
                qw as u32,
                qh as u32,
                image::imageops::FilterType::Lanczos3,
            )
            .into_raw()
        };
        for (index, (first, second, time)) in guide_pair_specs(self.guide_clip.frames())
            .into_iter()
            .enumerate()
        {
            let label = format!(
                "{}<{time:.1} seconds>",
                if first == 0 { "<Video 1>: " } else { "" }
            );
            let visual = encode_visual_pair(&get_frame(first), &get_frame(second), qh, qw, &te)?;
            eprintln!(
                "Ref2VA guide vision frames={first},{second} time={time:.1} rows={}",
                visual.grid[0] * visual.grid[1]
            );
            features.push(Feature {
                label,
                visual,
                audio_tag: self.soundtrack && index == 0,
            });
        }
        let prompt = make_prompt(tokenizer, instruction, &features)?;
        eprintln!("Ref2VA picture inputs encoded in {:.2?}", start.elapsed());
        Ok((guide_latent, sheet_latents, prompt))
    }
}

pub fn generate(
    source: VideoSource<'_>,
    request: VideoRequest<'_>,
    encode: impl FnMut(&MappedSafeTensors, &VisionPrompt) -> Result<Vec<f32>>,
    observe: impl FnMut(usize, f32, &[f32], Duration, Duration),
) -> Result<SampledVideo> {
    generate_with_pictures(source, request, None, encode, observe)
}

pub fn generate_with_pictures(
    source: VideoSource<'_>,
    request: VideoRequest<'_>,
    pictures: Option<VideoPictures<'_>>,
    mut encode: impl FnMut(&MappedSafeTensors, &VisionPrompt) -> Result<Vec<f32>>,
    observe: impl FnMut(usize, f32, &[f32], Duration, Duration),
) -> Result<SampledVideo> {
    generate_with_adapter(
        source,
        request,
        pictures,
        None,
        |dit, prompt, _| encode(dit, prompt),
        observe,
    )
}

/// Pass the same verified adapter to the refiner and all 50 DiT blocks.
pub fn generate_with_adapter(
    source: VideoSource<'_>,
    request: VideoRequest<'_>,
    pictures: Option<VideoPictures<'_>>,
    adapter: Option<std::sync::Arc<crate::video_lora::Adapter>>,
    encode: impl FnMut(
        &MappedSafeTensors,
        &VisionPrompt,
        Option<&crate::video_lora::Adapter>,
    ) -> Result<Vec<f32>>,
    observe: impl FnMut(usize, f32, &[f32], Duration, Duration),
) -> Result<SampledVideo> {
    generate_with_adapter_observed(source, request, pictures, adapter, encode, observe, |_| {})
}

/// Same sampling path with structured progress events for the terminal HUD.
/// `observe` keeps the public step callback unchanged.
pub fn generate_with_adapter_observed(
    source: VideoSource<'_>,
    request: VideoRequest<'_>,
    pictures: Option<VideoPictures<'_>>,
    adapter: Option<std::sync::Arc<crate::video_lora::Adapter>>,
    encode: impl FnMut(
        &MappedSafeTensors,
        &VisionPrompt,
        Option<&crate::video_lora::Adapter>,
    ) -> Result<Vec<f32>>,
    observe: impl FnMut(usize, f32, &[f32], Duration, Duration),
    on_event: impl FnMut(ProgressEvent<'_>),
) -> Result<SampledVideo> {
    generate_conditioned(
        source,
        request,
        Mode::Pictures(pictures),
        adapter,
        None,
        encode,
        observe,
        on_event,
    )
}

/// Same sampling path as [`generate_with_adapter`] with a two-stage latent
/// upscaler handoff (`split`, `refine`, or `upscale_only`).
pub fn generate_with_latent_upscaler(
    source: VideoSource<'_>,
    request: VideoRequest<'_>,
    pictures: Option<VideoPictures<'_>>,
    adapter: Option<std::sync::Arc<crate::video_lora::Adapter>>,
    latent: LatentUpscaleRequest<'_>,
    encode: impl FnMut(
        &MappedSafeTensors,
        &VisionPrompt,
        Option<&crate::video_lora::Adapter>,
    ) -> Result<Vec<f32>>,
    observe: impl FnMut(usize, f32, &[f32], Duration, Duration),
) -> Result<SampledVideo> {
    generate_conditioned(
        source,
        request,
        Mode::Pictures(pictures),
        adapter,
        Some(latent),
        encode,
        observe,
        |_| {},
    )
}

/// [`generate_with_latent_upscaler`] with structured progress events for the
/// terminal HUD; step numbers run across both stages.
pub fn generate_with_latent_upscaler_observed(
    source: VideoSource<'_>,
    request: VideoRequest<'_>,
    pictures: Option<VideoPictures<'_>>,
    adapter: Option<std::sync::Arc<crate::video_lora::Adapter>>,
    latent: LatentUpscaleRequest<'_>,
    encode: impl FnMut(
        &MappedSafeTensors,
        &VisionPrompt,
        Option<&crate::video_lora::Adapter>,
    ) -> Result<Vec<f32>>,
    observe: impl FnMut(usize, f32, &[f32], Duration, Duration),
    on_event: impl FnMut(ProgressEvent<'_>),
) -> Result<SampledVideo> {
    generate_conditioned(
        source,
        request,
        Mode::Pictures(pictures),
        adapter,
        Some(latent),
        encode,
        observe,
        on_event,
    )
}

/// Sample an H3 video inpaint request. Adapters, reference pictures, video
/// presets and step caches are deliberately rejected; only the default Euler
/// DiT path and the three inpaint protection kernels are used.
pub fn generate_inpaint_with_adapter(
    source: VideoSource<'_>,
    request: VideoRequest<'_>,
    inpaint: InpaintInput<'_>,
    mut encode: impl FnMut(&MappedSafeTensors, &VisionPrompt) -> Result<Vec<f32>>,
    observe: impl FnMut(usize, f32, &[f32], Duration, Duration),
) -> Result<SampledVideo> {
    generate_conditioned(
        source,
        request,
        Mode::Inpaint(inpaint),
        None,
        None,
        |dit, prompt, _| encode(dit, prompt),
        observe,
        |_| {},
    )
}

pub struct ExtendAudioInput {
    /// Polyphase-resampled planar 32 kHz stereo prefix wave.
    pub wave: Vec<f32>,
    pub wave_samples: usize,
    /// First 32 kHz sample of the complete-step context window.
    pub first_sample: usize,
}

/// Raw continuation context prepared on the host before model execution.
pub struct ExtendPictures {
    pub timing: tela_core::video_extend::ExtendTiming,
    pub context_rgb: Vec<u8>,
    pub audio: Option<ExtendAudioInput>,
}

enum Mode<'a> {
    Pictures(Option<VideoPictures<'a>>),
    Extend(ExtendPictures),
    Inpaint(InpaintInput<'a>),
}

fn align_pcm_to(mut samples: Vec<f32>, count: usize) -> Vec<f32> {
    samples.resize(count * 2, 0.);
    samples
}

/// Native continuation conditioning. The model samples all requested target
/// frames while the encoded tail context and optional audio reference rows
/// stay fixed at their temporal positions.
pub fn generate_extend(
    source: VideoSource<'_>,
    request: VideoRequest<'_>,
    extend: ExtendPictures,
    encode: impl FnMut(
        &MappedSafeTensors,
        &VisionPrompt,
        Option<&crate::video_lora::Adapter>,
    ) -> Result<Vec<f32>>,
    observe: impl FnMut(usize, f32, &[f32], Duration, Duration),
) -> Result<SampledVideo> {
    generate_conditioned(
        source,
        request,
        Mode::Extend(extend),
        None,
        None,
        encode,
        observe,
        |_| {},
    )
}

#[derive(Debug)]
pub(crate) struct PreparedLatentStage {
    pub(crate) plan: tela_core::latent_upscaler::TwoStagePlan,
    pub(crate) g2: Geometry,
    pub(crate) stage1_grid: Vec<tela_core::video::VideoStep>,
    pub(crate) stage2_grid: Vec<tela_core::video::VideoStep>,
    pub(crate) early_stop: bool,
    pub(crate) total_steps: usize,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_latent_stage(
    spec: &LatentUpscalerSpec,
    checkpoint: &Path,
    explicit_knots: Option<&[f32]>,
    base_knots: &[f32],
    steps: usize,
    shift: [f32; 2],
    g: Geometry,
    preset_is_czx: bool,
) -> Result<PreparedLatentStage> {
    if !spec.active() {
        return Err("latent-upscaler request is inactive".into());
    }
    if ![shift[0], shift[1]]
        .iter()
        .all(|v| v.is_finite() && *v > 0.)
        || !(shift[0] / shift[1]).is_finite()
    {
        return Err("latent-upscaler: shift must be positive finite".into());
    }
    if explicit_knots.is_some_and(|k| k.len() < 2) {
        return Err("latent-upscaler: knots needs at least 2 sigmas".into());
    }
    let explicit = explicit_knots.filter(|k| k.len() >= 2);
    let plan = if spec.mode == LatentUpscaleMode::Split {
        let req = SplitScheduleRequest {
            explicit_knots: explicit,
            steps: if explicit.is_some() { 0 } else { steps },
            shift_video: shift[0],
            sampler_is_piflow: false,
            head_is_plain: true,
        };
        plan_two_stage_schedule(spec, &req, base_knots)?
    } else {
        let base = if !base_knots.is_empty() {
            base_knots.to_vec()
        } else if let Some(k) = explicit {
            k.to_vec()
        } else if preset_is_czx {
            video::CZX_KNOTS.to_vec()
        } else {
            let steps = if steps == 0 { 25 } else { steps };
            let grid = video::euler_grid(steps, shift[0], shift[1])?;
            let mut knots: Vec<f32> = grid.iter().map(|step| step.video).collect();
            knots.push(
                grid.last()
                    .ok_or("latent-upscaler: empty base schedule")?
                    .next,
            );
            knots
        };
        let req = SplitScheduleRequest {
            explicit_knots: None,
            steps: 0,
            shift_video: shift[0],
            sampler_is_piflow: false,
            head_is_plain: true,
        };
        plan_two_stage_schedule(spec, &req, &base)?
    };
    let stage1_full = plan
        .stage1_grid(shift)
        .map_err(|e| format!("latent-upscaler: {e}"))?;
    let (stage1_grid, early_stop) = if plan.stage1_stop_after_step > 0 {
        let stop = plan.stage1_stop_after_step;
        if stop >= stage1_full.len() {
            return Err(format!(
                "latent-upscaler: stop-after-step={stop} must be < total steps ({})",
                stage1_full.len()
            )
            .into());
        }
        (stage1_full[..stop].to_vec(), true)
    } else {
        (stage1_full, false)
    };
    if !early_stop && stage1_grid.last().is_none_or(|step| step.next != 0.) {
        return Err("latent-upscaler: stage-1 schedule must end at sigma 0".into());
    }
    let stage2_grid = if spec.mode == LatentUpscaleMode::UpscaleOnly {
        Vec::new()
    } else {
        let grid = plan
            .stage2_grid(shift)
            .map_err(|e| format!("latent-upscaler: {e}"))?;
        if grid.is_empty() {
            return Err("latent-upscaler: stage-2 schedule is empty".into());
        }
        if grid.last().is_none_or(|step| step.next != 0.) {
            return Err("latent-upscaler: stage-2 schedule must end at sigma 0".into());
        }
        grid
    };
    let (tw, th) = resolve_upscale_target_size(spec, g.width, g.height);
    if tw == 0 || th == 0 || tw % 32 != 0 || th % 32 != 0 {
        return Err(format!(
            "latent-upscaler: target size {tw}x{th} must be positive multiples of 32"
        )
        .into());
    }
    let g2 = Geometry::new(tw, th, g.frames)
        .map_err(|e| format!("latent-upscaler: invalid target size {tw}x{th}: {e}"))?;
    if g2.width.min(g2.height) < 64 || g2.width.max(g2.height) > 4096 || g2.target_rows() > 65023 {
        return Err(format!(
            "latent-upscaler: target size {tw}x{th} exceeds the video sequence or spatial bounds"
        )
        .into());
    }
    if g2.frames != g.frames
        || g2.latent_frames != g.latent_frames
        || g2.audio_ticks != g.audio_ticks
    {
        return Err("latent-upscaler: target size must preserve frame geometry".into());
    }
    if (tw, th) != (g.width, g.height) {
        tela_core::latent_upscaler::probe_path(checkpoint)
            .map_err(|e| format!("latent-upscaler: {e}"))?;
    }
    let total_steps = stage1_grid.len() + stage2_grid.len();
    Ok(PreparedLatentStage {
        plan,
        g2,
        stage1_grid,
        stage2_grid,
        early_stop,
        total_steps,
    })
}

fn merge_stage_profiles(
    mut a: video_forward::VideoProfile,
    mut b: video_forward::VideoProfile,
) -> video_forward::VideoProfile {
    let offset = a.steps.len();
    a.rows = b.rows;
    a.tile = b.tile;
    a.retained = b.retained;
    a.reuse_v = b.reuse_v;
    a.ck_packing = b.ck_packing;
    a.scratch_bytes = b.scratch_bytes;
    a.preloaded += b.preloaded;
    a.stream_slot = b.stream_slot;
    a.slot_policy = b.slot_policy;
    a.free_at_plan = b.free_at_plan;
    a.dense_steps = b.dense_steps;
    a.step_cache_bytes += b.step_cache_bytes;
    a.full_steps += b.full_steps;
    a.cached_steps
        .extend(b.cached_steps.drain(..).map(|s| s + offset));
    a.step_hits.append(&mut b.step_hits);
    a.step_loads.append(&mut b.step_loads);
    a.step_attention.append(&mut b.step_attention);
    a.steps.append(&mut b.steps);
    a.preload += b.preload;
    a.blocks_loaded += b.blocks_loaded;
    a.blocks_reused += b.blocks_reused;
    a.gpu_events |= b.gpu_events;
    a.gpu_samples.append(&mut b.gpu_samples);
    a
}

#[allow(clippy::too_many_arguments)]
fn sample_latent_stage<'a>(
    dit: &MappedSafeTensors,
    model: &VideoDit,
    source_dit: &Path,
    g: &Geometry,
    positive: &[f32],
    negative: Option<&[f32]>,
    opt: SampleOptions,
    observation: Observation,
    execution: VideoExecution,
    conditioning: video_forward::Conditioning<'a>,
    adapter: Option<std::sync::Arc<crate::video_lora::Adapter>>,
    stage: video_forward::StageSampling<'a>,
    profile: &mut video_forward::VideoProfile,
    observe: &mut impl FnMut(usize, f32, &[f32], Duration, Duration),
    on_event: &mut impl FnMut(ProgressEvent<'_>),
    before: Instant,
) -> Result<video_forward::Latents> {
    Ok(video_forward::sample_with(
        dit,
        model,
        g,
        positive,
        negative,
        opt,
        observation,
        execution,
        conditioning,
        Some(source_dit),
        adapter,
        None,
        Some(stage),
        profile,
        |event| {
            if let ProgressEvent::Step(step) = event {
                observe(
                    step.step,
                    step.sigma,
                    step.preview,
                    step.step_ms,
                    before.elapsed(),
                );
            }
            on_event(event);
        },
    )?)
}

fn generate_conditioned(
    source: VideoSource<'_>,
    mut request: VideoRequest<'_>,
    mode: Mode<'_>,
    adapter: Option<std::sync::Arc<crate::video_lora::Adapter>>,
    latent_upscale: Option<LatentUpscaleRequest<'_>>,
    mut encode: impl FnMut(
        &MappedSafeTensors,
        &VisionPrompt,
        Option<&crate::video_lora::Adapter>,
    ) -> Result<Vec<f32>>,
    mut observe: impl FnMut(usize, f32, &[f32], Duration, Duration),
    mut on_event: impl FnMut(ProgressEvent<'_>),
) -> Result<SampledVideo> {
    if latent_upscale.is_some() {
        request.validate_base()?;
    } else {
        request.validate()?;
    }
    let g = request.grid;
    let (mode, mut inpaint) = match mode {
        Mode::Inpaint(inp) => (Mode::Pictures(None), Some(inp)),
        other => (other, None),
    };
    let extend_mode = matches!(mode, Mode::Extend(_));
    if latent_upscale.is_some()
        && (extend_mode
            || inpaint.is_some()
            || request.execution.step_cache != video_forward::StepCache::Off)
    {
        return Err(
            "latent-upscaler cannot combine with video extend, inpaint or --step-cache".into(),
        );
    }
    if extend_mode
        && (adapter.is_some()
            || request.execution.preset != crate::video_execution::VideoPreset::Default
            || request.execution.step_cache != video_forward::StepCache::Off
            || request.execution.lora_block_bytes != 0)
    {
        return Err("video extend disallows video presets, adapters and step caches".into());
    }
    let picture_roles = match &mode {
        Mode::Pictures(Some(p)) => {
            let raw_refs = p.plan.inputs().iter().any(|v| {
                matches!(
                    v.role,
                    tela_core::video_condition::FrameRole::Sheet
                        | tela_core::video_condition::FrameRole::Guide
                )
            });
            let keyframes = p.plan.inputs().iter().any(|v| {
                matches!(
                    v.role,
                    tela_core::video_condition::FrameRole::First
                        | tela_core::video_condition::FrameRole::Last
                )
            });
            raw_refs || (!p.plan.refmods().is_empty() && !keyframes)
        }
        Mode::Pictures(None) | Mode::Extend(_) | Mode::Inpaint(_) => false,
    };
    if let Some(inp) = &inpaint {
        if adapter.is_some()
            || request.execution.preset != crate::video_execution::VideoPreset::Default
            || request.execution.step_cache != video_forward::StepCache::Off
            || request.execution.lora_block_bytes != 0
        {
            return Err(
                "video inpaint supports only the default Euler preset without adapters, pictures or step cache"
                    .into(),
            );
        }
        inp.validate(request.frames, g)?;
    }
    let latent_plan = match &latent_upscale {
        Some(lu) => Some(prepare_latent_stage(
            lu.spec,
            lu.checkpoint,
            lu.explicit_knots,
            lu.base_knots,
            request.sample.steps,
            request.sample.shift,
            g,
            request.execution.preset.is_czx(),
        )?),
        None => None,
    };
    let inpaint_grid = if let Some(inp) = &inpaint {
        let base = video::euler_grid(
            request.sample.steps,
            request.sample.shift[0],
            request.sample.shift[1],
        )?;
        let mut knots = base.iter().map(|step| step.video).collect::<Vec<_>>();
        knots.push(base.last().ok_or("empty inpaint base schedule")?.next);
        Some(tela_core::video_inpaint::inpaint_grid(
            &knots,
            inp.denoise,
            request.sample.shift,
        )?)
    } else {
        None
    };
    if request.execution.preset.is_czx()
        && (adapter.is_some()
            || request.sample.steps != 15
            || request.sample.shift != video::CZX_SHIFT
            || request.sample.cfg != 1.
            || !source
                .dit
                .file_name()
                .and_then(|v| v.to_str())
                .is_some_and(|n| {
                    let n = n.to_ascii_lowercase();
                    n.contains("fl2va") && !n.contains("ref2va")
                })
            || picture_roles)
    {
        return Err("CZX requires FL2VA without an adapter or Ref2VA references".into());
    }
    request.execution.preset.check_fast(
        adapter.as_ref().map(|x| x.recipe()),
        request.sample.attention,
    )?;
    let vae = MappedSafeTensors::open(source.video_vae)?;
    video::inspect_video_vae(&vae)?;
    let mut audio_vae = source.audio_vae.map(MappedSafeTensors::open).transpose()?;
    if let Some(codec) = &audio_vae {
        video::inspect_audio_vae(codec)?;
    }
    let dit = MappedSafeTensors::open(source.dit)?;
    let model = VideoDit::inspect(&dit)?;
    request.execution.validate_model(&model)?;
    if latent_upscale.is_some()
        && adapter
            .as_ref()
            .is_some_and(|a| a.recipe() == crate::video_lora::Recipe::Pika)
    {
        return Err("latent-upscaler does not support Pika LCM sampling".into());
    }
    if let Some(lora) = &adapter {
        let references = matches!(mode, Mode::Extend(_)) || picture_roles;
        let has_pictures = matches!(mode, Mode::Pictures(Some(_)));
        lora.check_base(source.dit, &dit, &model)?;
        request.execution.validate_adapter(lora)?;
        lora.recipe().check(
            request.sample.steps,
            request.sample.shift,
            request.sample.cfg,
            request.execution.step_cache,
            if references {
                Some("ref2va")
            } else if has_pictures {
                Some("fl2va")
            } else {
                None
            },
        )?;
        request.execution = request.execution.with_adapter_budget(lora);
    }
    let tokenizer = BpeTokenizer::from_dir(source.tokenizer)?;
    let clock = Instant::now();
    let mut visual: Option<EncodedPictures> = None;
    let mut extend_condition: Option<tela_core::video_extend::ExtendCondition> = None;
    let mut extend_timing: Option<tela_core::video_extend::ExtendTiming> = None;
    let (pos, neg) = match &mode {
        Mode::Pictures(pictures) => {
            let mut features = Vec::new();
            let encoded = match pictures {
                Some(p) => {
                    let (c, v) = p.encode(&vae, request.sample.seed)?;
                    features = v;
                    Some(c)
                }
                None => None,
            };
            let pos = make_prompt(&tokenizer, request.prompt, &features)?;
            let neg = request
                .negative
                .map(|s| make_prompt(&tokenizer, s, &features))
                .transpose()?;
            visual = encoded;
            (pos, neg)
        }
        Mode::Inpaint(_) => unreachable!("inpaint mode is converted before prompt setup"),
        Mode::Extend(extend) => {
            let timing = extend.timing;
            let context = timing.context_clip()?;
            if extend.context_rgb.len() != context.frame_bytes() * context.frames() {
                return Err("invalid extend context pixel buffer".into());
            }
            let mut audio_rows = None;
            let mut ref_audio_t = 0;
            if let Some(audio) = &extend.audio {
                let codec = audio_vae
                    .as_ref()
                    .ok_or("video extend audio context requires --audio-vae")?;
                let steps = timing.ref_audio_steps()?;
                let latent = crate::audio_encode::encode_ref2va_wave(
                    codec,
                    &audio.wave,
                    audio.wave_samples,
                    audio.first_sample,
                    steps,
                    steps,
                )?;
                audio_rows = Some(tela_core::ref2va::reference_audio_rows(&latent, steps)?);
                ref_audio_t = steps;
            }
            let plan = tela_core::video_extend::ExtendPlan::new(timing, ref_audio_t)?;
            let pos = make_prompt(&tokenizer, request.prompt, &[])?;
            let neg = request
                .negative
                .map(|s| make_prompt(&tokenizer, s, &[]))
                .transpose()?;
            for p in std::iter::once(&pos).chain(neg.as_ref()) {
                eprintln!(
                    "Video extend joint rows={} prefix={} references={} target={}",
                    plan.joint_rows(p.ids.len())?,
                    p.ids.len(),
                    plan.fixed_rows(),
                    g.target_rows()
                );
            }
            let encoder = Encoder::load(&vae)?;
            let context_latent = encoder.encode(context, &extend.context_rgb[..], |i, n| {
                eprintln!("Video extend context VAE {i}/{n}")
            })?;
            drop(encoder);
            let condition = plan.condition(context_latent, audio_rows, request.sample.seed)?;
            extend_timing = Some(timing);
            extend_condition = Some(condition);
            (pos, neg)
        }
    };
    drop(tokenizer);
    if let Some(condition) = &extend_condition {
        let plan = condition.plan();
        let timing = plan.timing();
        eprintln!(
            "Video extend known_prefix={} context={} source={:?} timeline={:?} at={} delivery={} sampling_frames={} audio_ref_steps={}",
            timing.prefix_frames(),
            timing.context_frames(),
            timing.context_source_range(),
            timing.context_timeline_range(),
            timing.at(),
            timing.frames(),
            timing.grid().frames,
            plan.ref_audio_t()
        );
    }
    let visual_time = clock.elapsed();
    let text_start = Instant::now();
    let positive = encode(&dit, &pos, adapter.as_deref())?;
    let negative = neg
        .as_ref()
        .map(|p| encode(&dit, p, adapter.as_deref()))
        .transpose()?;
    let pos_tags = pos.tags;
    let neg_tags = neg.map(|p| p.tags);
    drop((encode, pos.spans));
    let text_time = text_start.elapsed();
    let mut profile = video_forward::VideoProfile::default();
    let before = Instant::now();
    let ms = |t: Duration| t.as_secs_f64() * 1e3;
    let mut final_g = g;
    let mut stage2_reference_rows: Option<usize> = None;
    let mut latent_report: Option<serde_json::Value> = None;
    let latent = if let Some(stage_plan) = &latent_plan {
        let lu = latent_upscale
            .as_ref()
            .expect("latent stage plan requires request");
        let mut p1 = video_forward::VideoProfile::default();
        let stage1_cond = match &visual {
            Some(encoded) => {
                video_forward::Conditioning::Pictures(video_forward::PictureBranches {
                    encoded,
                    positive: &pos_tags,
                    negative: neg_tags.as_deref(),
                })
            }
            None => video_forward::Conditioning::None,
        };
        let stage1 = sample_latent_stage(
            &dit,
            &model,
            source.dit,
            &g,
            &positive,
            negative.as_deref(),
            request.sample,
            request.observation,
            request.execution,
            stage1_cond,
            adapter.clone(),
            video_forward::StageSampling {
                grid: &stage_plan.stage1_grid,
                early_stop: stage_plan.early_stop,
                clean_video: None,
                clean_audio_unscaled: None,
                locked_audio: false,
                step_offset: 0,
                total_steps: stage_plan.total_steps,
                schedule_steps: stage_plan.total_steps,
            },
            &mut p1,
            &mut observe,
            &mut on_event,
            before,
        )?;
        let (t, h1, w1) = (g.latent_frames, g.height / 16, g.width / 16);
        let (h2, w2) = (stage_plan.g2.height / 16, stage_plan.g2.width / 16);
        let up_start = Instant::now();
        let video_up = crate::latent_upscaler::upscale(
            lu.checkpoint,
            &stage1.video,
            t,
            h1,
            w1,
            h2,
            w2,
            &crate::latent_upscaler::UpscaleExecOptions::default(),
        )?;
        let upscale_time = up_start.elapsed();
        eprintln!(
            "Latent upscaler mode={} checkpoint={} src={}x{} dst={}x{} t={} ms={:.1}",
            lu.spec.mode.as_str(),
            lu.checkpoint.display(),
            w1 * 16,
            h1 * 16,
            w2 * 16,
            h2 * 16,
            t,
            ms(upscale_time)
        );
        let stage2 = if lu.spec.mode == LatentUpscaleMode::UpscaleOnly {
            None
        } else {
            let g2 = stage_plan.g2;
            let seed2 = request.sample.seed.wrapping_add(1);
            let stage2_visual = match &mode {
                Mode::Pictures(Some(p)) => Some(
                    p.encode_stage2(
                        &vae,
                        g2,
                        request.frames,
                        seed2,
                        visual
                            .as_ref()
                            .ok_or("missing stage-1 picture conditions")?,
                    )?,
                ),
                Mode::Pictures(None) => None,
                _ => return Err("latent-upscaler supports only video text/picture modes".into()),
            };
            stage2_reference_rows = stage2_visual.as_ref().map(|v| v.plan().rows());
            let locked_audio = lu.spec.mode == LatentUpscaleMode::Refine && audio_vae.is_some();
            let clean_audio = (audio_vae.is_some() && !stage1.audio.is_empty())
                .then_some(stage1.audio.as_slice());
            let mut sample2 = request.sample;
            sample2.seed = seed2;
            let cond2 = match &stage2_visual {
                Some(encoded) => {
                    video_forward::Conditioning::Pictures(video_forward::PictureBranches {
                        encoded,
                        positive: &pos_tags,
                        negative: neg_tags.as_deref(),
                    })
                }
                None => video_forward::Conditioning::None,
            };
            let mut p2 = video_forward::VideoProfile::default();
            let latents = sample_latent_stage(
                &dit,
                &model,
                source.dit,
                &g2,
                &positive,
                negative.as_deref(),
                sample2,
                request.observation,
                request.execution,
                cond2,
                adapter.clone(),
                video_forward::StageSampling {
                    grid: &stage_plan.stage2_grid,
                    early_stop: false,
                    clean_video: Some(&video_up),
                    clean_audio_unscaled: clean_audio,
                    locked_audio,
                    step_offset: stage_plan.stage1_grid.len(),
                    total_steps: stage_plan.total_steps,
                    schedule_steps: stage_plan.total_steps,
                },
                &mut p2,
                &mut observe,
                &mut on_event,
                before,
            )?;
            Some((latents, p2, seed2, locked_audio))
        };
        let (latents, merged, stage2_seed, locked_audio) = match stage2 {
            Some((latents, p2, seed2, locked)) => {
                (latents, merge_stage_profiles(p1, p2), Some(seed2), locked)
            }
            None => (
                video_forward::Latents {
                    video: video_up,
                    audio: stage1.audio,
                },
                p1,
                None,
                false,
            ),
        };
        final_g = stage_plan.g2;
        profile = merged;
        latent_report = Some(serde_json::json!({
            "mode": lu.spec.mode.as_str(),
            "checkpoint": lu.checkpoint.display().to_string(),
            "source_size": [g.width, g.height],
            "target_size": [stage_plan.g2.width, stage_plan.g2.height],
            "source_latent": [g.latent_frames, g.height / 16, g.width / 16],
            "target_latent": [stage_plan.g2.latent_frames, stage_plan.g2.height / 16, stage_plan.g2.width / 16],
            "stage1_steps": stage_plan.stage1_grid.len(),
            "stage2_steps": stage_plan.stage2_grid.len(),
            "stage1_seed": request.sample.seed,
            "stage2_seed": stage2_seed,
            "split_sigma": stage_plan.plan.split_sigma,
            "denoise": if lu.spec.mode == LatentUpscaleMode::Refine { Some(lu.spec.denoise) } else { None },
            "locked_audio_stage2": locked_audio,
            "upscale_ms": ms(upscale_time),
        }));
        latents
    } else {
        let conditioning = if let Some(condition) = &extend_condition {
            video_forward::Conditioning::Extend(video_forward::ExtendBranches {
                condition,
                positive: &pos_tags,
                negative: neg_tags.as_deref(),
            })
        } else if let Some(encoded) = &visual {
            video_forward::Conditioning::Pictures(video_forward::PictureBranches {
                encoded,
                positive: &pos_tags,
                negative: neg_tags.as_deref(),
            })
        } else {
            video_forward::Conditioning::None
        };
        let sampling = inpaint.as_ref().map(|inp| video_forward::InpaintSampling {
            clean_video: inp.clean_video,
            mask_video: inp.mask_video,
            audio_base: inp.audio_base,
            grid: inpaint_grid
                .as_deref()
                .expect("inpaint grid exists with inpaint input"),
            aug: tela_core::video_inpaint::VISUAL_AUG,
        });
        video_forward::sample_with(
            &dit,
            &model,
            &g,
            &positive,
            negative.as_deref(),
            request.sample,
            request.observation,
            request.execution,
            conditioning,
            Some(source.dit),
            adapter.clone(),
            sampling,
            None,
            &mut profile,
            |event| {
                if let ProgressEvent::Step(step) = event {
                    observe(
                        step.step,
                        step.sigma,
                        step.preview,
                        step.step_ms,
                        before.elapsed(),
                    );
                }
                on_event(event);
            },
        )?
    };
    let sampling_time = before.elapsed();
    on_event(ProgressEvent::SampleDone { sampling_time });
    let gpu_samples = std::mem::take(&mut profile.gpu_samples);
    let (reference_rows, reference_input) = if let Some(condition) = &extend_condition {
        (condition.plan().fixed_rows(), true)
    } else {
        (
            stage2_reference_rows.unwrap_or_else(|| visual.as_ref().map_or(0, |v| v.plan().rows())),
            visual.is_some() || stage2_reference_rows.is_some(),
        )
    };
    let mut report = serde_json::json!({
        "rows":profile.rows, "tile_rows":profile.tile, "resident_limit":profile.retained, "reuse_v":profile.reuse_v,
        "ck_compact":profile.ck_packing.compact(),"ck_packing":profile.ck_packing.name(),"scratch_bytes":profile.scratch_bytes,
        "positive_rows":pos_tags.len(), "negative_rows":neg_tags.as_ref().map(Vec::len),
        "reference_rows":reference_rows,
        "step_cache":request.execution.step_cache.name(),"step_cache_thresh":request.execution.step_cache.threshold(),
        "full_steps":profile.full_steps,"cached_steps":profile.cached_steps.len(),"cached_step_indices":profile.cached_steps,
        "actual_nfe":profile.full_steps*(1+usize::from(request.sample.cfg>1.)),"step_cache_bytes":profile.step_cache_bytes,
        "stream_slot":profile.stream_slot,"preloaded":profile.preloaded, "block_loads":profile.blocks_loaded, "block_hits":profile.blocks_reused,
        "input_vision_ms":ms(visual_time), "conditioning_ms":ms(text_time),
        "preload_ms":ms(profile.preload), "step_ms":profile.steps,
        "sampling_including_preload_ms":ms(sampling_time),
        "sampling_excluding_preload_ms":ms(sampling_time.saturating_sub(profile.preload)),
        "gemm":request.execution.gemm_name(),
        "attention":request.sample.attention.name(),
        "attn_prefetch":request.execution.attn_prefetch && request.sample.attention==video_forward::VideoAttention::Bf16Wmma,
        "vae_ck_int8":request.execution.vae_ck, "vae_row":request.execution.vae_row,
        "vae_attn4":request.execution.vae_attn4, "vae_fused":request.execution.vae_fused,
        "vae_dpp":request.execution.vae_attn4 && request.execution.vae_dpp,
        "block_trace":std::env::var_os("TELA_BLOCK_TRACE").is_some(),
        "cfg":request.sample.cfg, "steps":request.sample.steps, "seed":request.sample.seed,
        "shift":request.sample.shift, "reference_input":reference_input
    });
    if let Some(latent) = &latent_report {
        report["latent_upscaler"] = latent.clone();
    }
    if let Some(condition) = &extend_condition {
        let plan = condition.plan();
        let timing = plan.timing();
        let (src_start, src_end) = timing.context_source_range();
        let (timeline_start, timeline_end) = timing.context_timeline_range();
        let (delivery_start, delivery_end) = timing.delivery_source_range()?;
        report["workflow"] = serde_json::json!("extend");
        report["extend"] = serde_json::json!({
            "known_prefix_frames": timing.prefix_frames(),
            "known_prefix_source_range": [0, timing.prefix_frames()],
            "context_frames": timing.context_frames(),
            "context_source_range": [src_start, src_end],
            "context_timeline_range": [timeline_start, timeline_end],
            "context_end": timing.context_end(),
            "at": timing.at(),
            "delivery_frames": timing.frames(),
            "delivery_source_range": [delivery_start, delivery_end],
            "sampling_frames": timing.grid().frames,
            "target_size": [g.width, g.height],
            "visual_reference_rows": plan.visual_reference_rows(),
            "audio_reference_steps": plan.ref_audio_t(),
            "audio_reference_rows": plan.audio_reference_rows(),
            "audio_context": plan.ref_audio_t() > 0,
            "context_audio_first_sample": if plan.ref_audio_t() > 0 { Some(timing.context_audio_first_sample()?) } else { None },
            "context_audio_end_sample": timing.context_audio_end_sample()?,
            "delivery_audio_samples": timing.delivery_audio_samples()?,
        });
    }
    if let Some(inp) = &inpaint {
        report["inpaint"] = serde_json::json!(true);
        report["inpaint_denoise"] = serde_json::json!(inp.denoise);
        report["inpaint_sampling_steps"] =
            serde_json::json!(inpaint_grid.as_ref().map_or(0, Vec::len));
        report["inpaint_mask"] = serde_json::json!(inp.mask_video.is_some());
        report["inpaint_audio"] = serde_json::json!(if inp.audio_base.is_some() {
            "locked_canvas"
        } else {
            "generated_or_none"
        });
        report["inpaint_diff_diffusion"] = serde_json::json!("off");
        report["inpaint_row_timestep_pinning"] = serde_json::json!(false);
        report["inpaint_composite"] = serde_json::json!(inp.composite.is_some());
        report["inpaint_delivered_frames"] = serde_json::json!(request.frames);
        report["inpaint_sampling_frames"] = serde_json::json!(g.frames);
    }
    report["slot_policy"] = serde_json::json!(profile.slot_policy);
    report["free_at_plan_bytes"] = serde_json::json!(profile.free_at_plan);
    report["gpu_event_capture"] = serde_json::json!(profile.gpu_events);
    report["step_hits"] = serde_json::json!(profile.step_hits);
    report["step_loads"] = serde_json::json!(profile.step_loads);
    report["step_attention"] = serde_json::json!(profile.step_attention);
    if request.execution.preset.is_czx() {
        report["knots"] = serde_json::json!(video::CZX_KNOTS);
        report["sampler"] = serde_json::json!("euler");
        report["schedule"] = serde_json::json!("czx15");
    }
    if !gpu_samples.is_empty() {
        report["sampled_gpu_layers"] = serde_json::Value::Array(gpu_samples);
    }
    report["accelerated"] = serde_json::json!(request.execution.is_accelerated());
    if request.execution.is_accelerated() {
        report["dense_warmup_steps"] = serde_json::json!(profile.dense_steps);
        report["fast_preset"] = serde_json::json!(request.execution.preset.name());
        if adapter.is_some() {
            report["wmma_local_fence"] = serde_json::json!(
                request.execution.lora_kernel == crate::video_lora::BranchKernel::WmmaLocal
            );
        }
        report["compact_panels"] = serde_json::json!(true);
        report["packed_weight_scales"] = serde_json::json!(true);
        report["vae_direct_half"] = serde_json::json!(true);
    }
    if let Some(alpha) = request.execution.step_cache.alpha() {
        report["step_cache_alpha"] = serde_json::json!(alpha);
    }
    report["video_rope"] = serde_json::json!(request.execution.rope_name());
    if let Some(lora) = adapter {
        report["video_adapter"] = serde_json::json!(lora.recipe().name());
        report["sampler"] = serde_json::json!(lora.recipe().sampler());
        if lora.recipe() == crate::video_lora::Recipe::Pika {
            report["knots"] = serde_json::json!(video::PIKA_KNOTS);
            report["step_noise_pairs"] = serde_json::json!(5);
        }
        report["adapter_transfer"] = serde_json::json!(request.execution.lora_transfer_name());
        report["adapter_gemm"] = serde_json::json!(request.execution.lora_gemm_name());
        report["adapter_file"] = serde_json::json!(lora.variant);
        report["adapter_strength"] = serde_json::json!(lora.strength());
        report["adapter_block_bytes"] = serde_json::json!(lora.block_bytes());
    }
    let delivery_audio = extend_timing
        .map(|timing| timing.delivery_audio_samples())
        .transpose()?;
    drop((model, dit, positive, negative, visual, extend_condition));
    eprintln!(
        "Video sampling {sampling_time:.2?}, decoding {} frames",
        request.frames
    );
    let start = Instant::now();
    let decode_generated = |codec: MappedSafeTensors| -> Result<Vec<f32>> {
        let samples = audio_decode::decode(&codec, &latent.audio, final_g.audio_ticks)?;
        let mut audio = match delivery_audio {
            Some(count) => align_pcm_to(samples, count),
            None => align_pcm(samples, request.frames),
        };
        let gain = pcm_headroom(&mut audio);
        eprintln!("Video AAC input gain={gain:.6}");
        Ok(audio)
    };
    let audio = if inpaint.as_ref().is_some_and(|inp| inp.audio_base.is_some()) {
        Some(
            inpaint
                .as_mut()
                .and_then(|inp| inp.delivered_pcm.take())
                .ok_or("missing locked inpaint audio PCM")?,
        )
    } else if let Some(codec) = audio_vae.take() {
        Some(decode_generated(codec)?)
    } else {
        None
    };
    let composite = inpaint.as_mut().and_then(|inp| inp.composite.take());
    // A manually constrained DiT must not be followed by an unconstrained
    // decoder batch. Reserve 3.25 GiB for decoder weights and setup.
    if let Some(limit) = request.sample.vram {
        request.execution.vae_batch = request
            .execution
            .vae_batch_limit()
            .min((limit.saturating_sub(3328 << 20) / (448 << 20)).max(1));
    }
    Ok(SampledVideo {
        vae,
        grid: final_g,
        frames: request.frames,
        video: latent.video,
        audio,
        composite,
        execution: request.execution,
        sampling_time,
        profile: report,
        audio_time: start.elapsed(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tela_core::video::VideoStep;
    use tela_core::video_inpaint::PixelComposite;

    fn inpaint_fixture(
        g: Geometry,
        mask: bool,
        locked: bool,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let video = g.video_rows * 96;
        let audio = g.audio_ticks * 64;
        let clean = vec![0.25f32; video];
        let latent_mask = vec![0.5f32; video];
        let audio_base = vec![0.1f32; audio];
        let samples = (g.frames * 32000 + 12) / 24;
        let pcm = vec![0.0f32; if locked { samples * 2 } else { 0 }];
        let _ = mask;
        (clean, latent_mask, audio_base, pcm)
    }

    #[test]
    fn inpaint_input_validation_rejects_bad_lengths_ranges_and_audio_pairs() {
        let g = Geometry::new(64, 64, 5).unwrap();
        let (clean, latent_mask, audio_base, pcm) = inpaint_fixture(g, true, true);
        let owned_orig = vec![0u8; g.frames * 64 * 64 * 3];
        let owned_mask = vec![0.0f32; g.frames * 64 * 64];
        let composite = PixelComposite::new(owned_orig, owned_mask, g.frames, 64, 64, 0).unwrap();
        let mut input = InpaintInput {
            clean_video: &clean,
            mask_video: Some(&latent_mask),
            audio_base: Some(&audio_base),
            delivered_pcm: Some(pcm),
            denoise: 0.5,
            composite: Some(InpaintComposite::Full(composite)),
        };
        input.validate(g.frames, g).unwrap();
        // Denoise boundaries.
        for bad in [0., -0.1, 1.0001, f32::NAN, f32::INFINITY] {
            input.denoise = bad;
            assert!(input.validate(g.frames, g).is_err(), "{bad}");
        }
        input.denoise = 1.0;
        input.validate(g.frames, g).unwrap();
        // Non-grid frame count.
        assert!(input.validate(6, g).is_err());
        // Wrong latent/mask/audio lengths.
        let short_clean = vec![0f32; clean.len() - 1];
        let original = input.clean_video;
        input.clean_video = &short_clean;
        assert!(input.validate(g.frames, g).is_err());
        input.clean_video = original;
        let bad_mask = vec![1.5f32; latent_mask.len()];
        let original_mask = input.mask_video;
        input.mask_video = Some(&bad_mask);
        assert!(input.validate(g.frames, g).is_err());
        input.mask_video = original_mask;
        let nan_mask = vec![f32::NAN; latent_mask.len()];
        input.mask_video = Some(&nan_mask);
        assert!(input.validate(g.frames, g).is_err());
        input.mask_video = original_mask;
        let short_audio = vec![0f32; audio_base.len() - 1];
        let original_audio = input.audio_base;
        input.audio_base = Some(&short_audio);
        assert!(input.validate(g.frames, g).is_err());
        input.audio_base = original_audio;
        // Paired locked audio PCM checks.
        let saved_pcm = input.delivered_pcm.take();
        assert!(input.validate(g.frames, g).is_err());
        input.delivered_pcm = Some(vec![0.5; 3]);
        assert!(input.validate(g.frames, g).is_err());
        input.delivered_pcm = Some(vec![0.5; ((g.frames * 32000 + 12) / 24 + 1) * 2]);
        assert!(input.validate(g.frames, g).is_err());
        input.delivered_pcm = Some(vec![0.5; ((g.frames * 32000 + 12) / 24 - 1) * 2]);
        assert!(input.validate(g.frames, g).is_err());
        input.delivered_pcm = saved_pcm;
        input.audio_base = None;
        assert!(input.validate(g.frames, g).is_err());
        input.audio_base = original_audio;
        // Mask requires a matching pixel composite; no mask rejects composite.
        let saved_composite = input.composite.take();
        assert!(input.validate(g.frames, g).is_err());
        input.composite = saved_composite;
        input.mask_video = None;
        assert!(input.validate(g.frames, g).is_err());
        input.composite = None;
        input.validate(g.frames, g).unwrap();
    }

    #[test]
    fn inpaint_schedule_and_geometry_helpers_cover_limits() {
        // Engine schedule reconstructs shorter denoise ladders from Euler knots.
        let base = video::euler_grid(4, 6., 3.).unwrap();
        let mut knots = base.iter().map(|s| s.video).collect::<Vec<_>>();
        knots.push(base.last().unwrap().next);
        let full = tela_core::video_inpaint::inpaint_grid(&knots, 1., [6., 3.]).unwrap();
        assert_eq!(full.len(), 4);
        assert!(full
            .iter()
            .all(|s: &VideoStep| s.next >= 0. && s.video > s.next));
        let half = tela_core::video_inpaint::inpaint_grid(&knots, 0.5, [6., 3.]).unwrap();
        assert!(half.len() >= 2 && half.len() <= full.len());
        assert_eq!(half[0].video, 0.5);
        // Geometry limits: too-large canvas frame counts are rejected by max_video_frames.
        let max = tela_core::video_inpaint::max_video_frames(1280, 736).unwrap();
        assert!(Geometry::new(1280, 736, max).unwrap().target_rows() <= 65023);
        assert!(tela_core::video_inpaint::max_video_frames(640, 470).is_err());
        assert!(tela_core::video_inpaint::round_up_frames(24).unwrap() == 39);
        for (selected, grid) in [(6, 22), (39, 39), (107, 107), (120, 124), (124, 124)] {
            assert_eq!(
                tela_core::video_inpaint::aligned_canvas_frames(selected).unwrap(),
                grid,
                "{selected}"
            );
        }
    }

    #[test]
    fn inpaint_delivery_frames_may_be_below_the_sampling_grid() {
        let g = Geometry::new(64, 64, 6).unwrap();
        assert_eq!(g.frames, 22);
        let delivered = 6usize;
        let video = g.video_rows * 96;
        let audio = g.audio_ticks * 64;
        let clean = vec![0.25f32; video];
        let latent_mask = vec![0.5f32; video];
        let audio_base = vec![0.1f32; audio];
        let samples = (delivered * 32000 + 12) / 24;
        let pcm = vec![0.0f32; samples * 2];
        let composite = PixelComposite::new(
            vec![0u8; delivered * 64 * 64 * 3],
            vec![0.0f32; delivered * 64 * 64],
            delivered,
            64,
            64,
            0,
        )
        .unwrap();
        let mut input = InpaintInput {
            clean_video: &clean,
            mask_video: Some(&latent_mask),
            audio_base: Some(&audio_base),
            delivered_pcm: Some(pcm),
            denoise: 1.0,
            composite: Some(InpaintComposite::Full(composite)),
        };
        input.validate(delivered, g).unwrap();
        assert!(input.validate(23, g).is_err());
        assert!(input.validate(1, g).is_err());
        // Full-grid PCM is longer than the delivered video and is rejected.
        let saved = input.delivered_pcm.take();
        input.delivered_pcm = Some(vec![0.0f32; ((g.frames * 32000 + 12) / 24) * 2]);
        assert!(input.validate(delivered, g).is_err());
        input.delivered_pcm = Some(vec![0.0f32; (samples - 1) * 2]);
        assert!(input.validate(delivered, g).is_err());
        input.delivered_pcm = saved;
        // Composite must cover exactly the delivered frames.
        let full_composite = PixelComposite::new(
            vec![0u8; g.frames * 64 * 64 * 3],
            vec![0.0f32; g.frames * 64 * 64],
            g.frames,
            64,
            64,
            0,
        )
        .unwrap();
        let saved_composite = input.composite.take();
        input.composite = Some(InpaintComposite::Full(full_composite));
        assert!(input.validate(delivered, g).is_err());
        input.composite = saved_composite;
    }

    #[test]
    fn inpaint_facefix_composite_validation_and_output_grid() {
        use tela_core::video_inpaint::{CropPlan, FacefixComposite};
        let g = Geometry::new(64, 128, 6).unwrap();
        assert_eq!(g.frames, 22);
        let delivered = 6usize;
        let (clean, latent_mask, _, _) = inpaint_fixture(g, true, false);
        let plan = CropPlan {
            x: 8,
            y: 16,
            w: 64,
            h: 64,
            render_w: 64,
            render_h: 128,
            full_w: 128,
            full_h: 128,
            active: true,
        };
        let composite = FacefixComposite::new(
            vec![0u8; delivered * 128 * 128 * 3],
            vec![0.25f32; delivered * 128 * 128],
            delivered,
            plan,
            0,
        )
        .unwrap();
        assert_eq!(composite.output_size(), (128, 128));
        let wrapped = InpaintComposite::Facefix(composite);
        assert_eq!(wrapped.frames(), delivered);
        assert_eq!(wrapped.output_frame_bytes().unwrap(), 128 * 128 * 3);
        let mut input = InpaintInput {
            clean_video: &clean,
            mask_video: Some(&latent_mask),
            audio_base: None,
            delivered_pcm: None,
            denoise: 0.65,
            composite: Some(wrapped),
        };
        input.validate(delivered, g).unwrap();
        // The render grid must match the sampling geometry.
        let wrong_plan = CropPlan {
            render_w: 32,
            render_h: 128,
            ..plan
        };
        let wrong = FacefixComposite::new(
            vec![0u8; delivered * 128 * 128 * 3],
            vec![0.25f32; delivered * 128 * 128],
            delivered,
            wrong_plan,
            0,
        )
        .unwrap();
        input.composite = Some(InpaintComposite::Facefix(wrong));
        assert!(input.validate(delivered, g).is_err());
        // Frame counts must match the delivery count.
        let wrong_frames = FacefixComposite::new(
            vec![0u8; g.frames * 128 * 128 * 3],
            vec![0.25f32; g.frames * 128 * 128],
            g.frames,
            plan,
            0,
        )
        .unwrap();
        input.composite = Some(InpaintComposite::Facefix(wrong_frames));
        assert!(input.validate(delivered, g).is_err());
        // Masked facefix still requires a composite.
        input.composite = None;
        assert!(input.validate(delivered, g).is_err());
    }

    use tela_core::{
        ref2va::{Ref2va, Ref2vaTiming},
        video_condition::Picture,
    };

    const FULL_REFERENCE_PROMPT: &str = "Replace the performer in <Video 1> with the person in <Picture 1>. Preserve the movement, camera and background.";

    fn ref2va_tokenizer() -> BpeTokenizer {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../reference/tela/native/assets/qwen2-tokenizer");
        BpeTokenizer::from_dir(dir).expect("bundled qwen2 tokenizer")
    }

    fn digit_tokens(count: usize) -> String {
        "0".repeat(count)
    }

    #[test]
    fn ref2va_prompt_rows_bounds_instruction_and_total_prefix() -> Result<()> {
        let tokenizer = ref2va_tokenizer();
        assert_eq!(tokenizer.encode("0").len(), 1);
        let small = |instruction: &str| {
            ref2va_prompt_rows(&tokenizer, instruction, 5, (32, 32), true, &[(32, 32)])
        };
        let fixed = small("0")? - 1;
        assert!(fixed < 512, "fixed={fixed}");
        for total in [512usize, 513] {
            let need = total - fixed;
            assert!((1..=512).contains(&need), "fixed={fixed} need={need}");
            let instruction = digit_tokens(need);
            assert_eq!(tokenizer.encode(&instruction).len(), need);
            assert_eq!(small(&instruction)?, total);
        }
        assert_eq!(small(&digit_tokens(512))?, fixed + 512);
        let error = small(&digit_tokens(513)).unwrap_err().to_string();
        assert!(
            error.contains("expected 1..512 video instruction tokens"),
            "{error}"
        );
        assert!(small("").is_err());

        let big = |instruction: &str| {
            ref2va_prompt_rows(&tokenizer, instruction, 5, (1024, 1024), true, &[(32, 32)])
        };
        let fixed = big("0")? - 1;
        let need = MAX_PREFIX - fixed;
        assert!((2..=512).contains(&need), "fixed={fixed} need={need}");
        assert_eq!(big(&digit_tokens(need))?, MAX_PREFIX);
        let error = big(&digit_tokens(need + 1)).unwrap_err().to_string();
        assert!(
            error.contains("video prompt with pictures exceeds 1536 tokens"),
            "{error}"
        );

        for bad in [
            (0usize, 32usize),
            (31, 32),
            (32, 31),
            (4096, 4096),
            (4128, 32),
        ] {
            assert!(
                ref2va_prompt_rows(&tokenizer, "0", 5, bad, true, &[(32, 32)]).is_err(),
                "{bad:?}"
            );
            assert!(
                ref2va_prompt_rows(&tokenizer, "0", 5, (32, 32), true, &[bad]).is_err(),
                "{bad:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn ref2va_prompt_rows_and_plan_accept_full_reference_prefix() -> Result<()> {
        let tokenizer = ref2va_tokenizer();
        let timing = Ref2vaTiming::new(736, 1312, 39)?;
        let g = timing.grid();
        assert_eq!((g.frames, g.target_rows()), (39, 11446));
        let guide = Clip::new(384, 704, 39)?;
        let sheet = Picture::reference(3328, 2496, (g.width * g.height) as f64)?;
        assert_eq!(
            (guide.rows(), sheet.clip.size(), sheet.clip.rows()),
            (3168, (1120, 864), 945)
        );
        let source = timing.source_cut_limit(32_000)?;
        let audio = timing.source_audio(source, 32_000, 2)?;
        assert_eq!(audio.reference_t, 65);
        let text_rows = ref2va_prompt_rows(
            &tokenizer,
            FULL_REFERENCE_PROMPT,
            guide.frames(),
            (384, 704),
            true,
            &[(640, 512)],
        )?;
        assert!(
            text_rows > 512,
            "multimodal prefix {text_rows} should exceed the instruction bound"
        );
        assert!(text_rows <= MAX_PREFIX, "prefix {text_rows}");
        let plan = Ref2va::new(g, text_rows, guide, vec![sheet.clip], audio.reference_t)?;
        assert_eq!(plan.text(), text_rows);
        assert_eq!(plan.visual_reference_rows(), 3168 + 945);
        assert_eq!(plan.audio_reference_rows(), 130);
        assert_eq!(plan.rows(), text_rows + 11446 + 3168 + 945 + 130);
        Ok(())
    }

    #[test]
    fn swap_requires_dedicated_checkpoint() {
        assert!(
            SwapModel::check_name(Path::new("dit/viggle-remake-swap-int4.safetensors")).is_ok()
        );
        for file in [
            "auto",
            "minimax-h3-ref2va-int4.safetensors",
            "minimax-h3-fl2va-int4.safetensors",
            "viggle-remake-edit-int4.safetensors",
            "viggle-remake-swap-int8.safetensors",
            "viggle-remake-swap-nvfp4.safetensors",
            "viggle-remake-swap-int4.safetensors:branch",
        ] {
            assert!(SwapModel::check_name(Path::new(file)).is_err(), "{file}");
        }
    }
    #[test]
    fn ref2va_requires_dedicated_checkpoint_and_guide_pair_timing() {
        assert!(
            Ref2vaModel::check_name(Path::new("dit/minimax-h3-ref2va-int4.safetensors")).is_ok()
        );
        for wrong in [
            "minimax-h3-fl2va-int4.safetensors",
            "viggle-remake-swap-int4.safetensors",
            "viggle-remake-edit-int4.safetensors",
            "auto",
            "minimax-h3-ref2va-int4.safetensors.bak",
        ] {
            assert!(
                Ref2vaModel::check_name(Path::new(wrong)).is_err(),
                "{wrong}"
            );
        }
        // 24-frame pairs of 12-frame samples: first label has <Video 1>,
        // subsequent labels only the 0.5 s midpoint time tag.
        assert_eq!(guide_pair_specs(5), vec![(0, 0, 0.)]);
        assert_eq!(guide_pair_specs(22), vec![(0, 12, 0.25)]);
        assert_eq!(guide_pair_specs(39), vec![(0, 12, 0.25), (24, 36, 1.25)]);
        assert_eq!(
            guide_pair_specs(73),
            vec![(0, 12, 0.25), (24, 36, 1.25), (48, 60, 2.25), (72, 72, 3.0)]
        );
    }

    #[test]
    fn edit_requires_dedicated_checkpoint_not_swap_or_ref2va() {
        assert!(
            EditModel::check_name(Path::new("dit/viggle-remake-edit-int4.safetensors")).is_ok()
        );
        for file in [
            "auto",
            "viggle-remake-swap-int4.safetensors",
            "minimax-h3-ref2va-int4.safetensors",
            "viggle-remake-edit-int8.safetensors",
            "viggle-remake-edit-int4.safetensors:branch",
        ] {
            assert!(EditModel::check_name(Path::new(file)).is_err(), "{file}");
        }
    }

    #[test]
    fn aac_headroom_preserves_stereo_balance_and_quiet_samples() {
        let mut quiet = [0., 0., -0.22, 0.1];
        let copy = quiet;
        assert_eq!(pcm_headroom(&mut quiet), 1.);
        assert_eq!(quiet, copy);
        let mut loud = [-1.35, 0.675, 0., 0.9];
        let gain = pcm_headroom(&mut loud);
        assert!(gain < 1. && gain > 0.);
        assert!(loud.iter().all(|s| s.abs() <= 0.794329));
        assert_eq!(loud[0], -2. * loud[1]);
    }
    #[test]
    fn audio_delivery_length_and_channels() {
        for (frames, count) in [(5, 6667), (22, 29333), (24, 32000), (120, 160000)] {
            let output = align_pcm(vec![0.125, -0.25], frames);
            assert_eq!(output.len(), 2 * count);
            assert_eq!(&output[..4], &[0.125, -0.25, 0., 0.]);
            assert_eq!(align_pcm(vec![1.; 2 * count + 4], frames).len(), 2 * count);
        }
    }
    #[test]
    fn geometry_and_cfg_fail_before_model_loading() {
        let mut req = VideoRequest {
            grid: Geometry::new(1312, 736, 120).unwrap(),
            frames: 120,
            prompt: "cat",
            negative: None,
            sample: SampleOptions {
                steps: 25,
                seed: 12345,
                shift: [6., 3.],
                cfg: 1.,
                vram: None,
                attention: Default::default(),
            },
            observation: Observation::Progress,
            execution: Default::default(),
        };
        req.validate().unwrap();
        req.sample.cfg = 2.;
        assert!(req.validate().is_err());
        req.negative = Some("blur");
        req.validate().unwrap();
        req.frames = 125;
        assert!(req.validate().is_err());
        req.frames = 120;
        req.grid.video_rows += 1;
        assert!(req.validate().is_err());
    }
    #[test]
    fn stage2_preserves_refmods_without_vae_for_refmod_only() {
        let root =
            std::env::temp_dir().join(format!("tela-stage2-refmod-{}", getrandom::u64().unwrap()));
        std::fs::create_dir_all(&root).unwrap();
        let empty = root.join("empty.safetensors");
        let header = b"{}";
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        std::fs::write(&empty, bytes).unwrap();
        let vae = MappedSafeTensors::open(&empty).unwrap();
        let g = Geometry::new(64, 64, 22).unwrap();
        let rm = tela_core::video_condition::RefModVisual::checked(
            tela_core::refmod::Kind::Image,
            1,
            4,
            4,
            vec![0.25f32; 24 * 16],
        )
        .unwrap();
        let plan = Pictures::new_with_refmods(g, 22, vec![], vec![rm]).unwrap();
        let stage1 = plan.clone().condition(vec![], 7).unwrap();
        let pictures = VideoPictures {
            guide: None,
            plan,
            images: vec![],
            text_encoder: &empty,
        };
        let g2 = Geometry::new(128, 128, 22).unwrap();
        let stage2 = pictures.encode_stage2(&vae, g2, 22, 8, &stage1).unwrap();
        assert_eq!(stage2.plan().refmods().len(), 1);
        assert_eq!(stage2.plan().rows(), stage1.plan().rows());
        assert!(stage2.raw_latents().is_empty());
        assert_eq!(stage2.patches().len(), stage2.plan().rows() * 96);
        assert_ne!(stage2.patches(), stage1.patches());
        let _ = std::fs::remove_dir_all(root);
    }
}
