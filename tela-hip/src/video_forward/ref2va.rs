//! Classic Ref2VA route: Pika Flex six-step LCM with forced guide audio,
//! full Qwen reference sheets/guide and reference audio rows.
use super::*;
use crate::video_generation::Ref2vaInput;
use crate::video_lora::Adapter;
use std::sync::Arc;
use std::time::Instant;
use tela_core::{
    ref2va::{Ref2vaCondition, REF2VA_SCHEDULE},
    video::PIKA_KNOTS,
};

impl Condition {
    pub(super) fn ref2va(
        st: &MappedSafeTensors,
        model: &VideoDit,
        fixed: &Ref2vaCondition,
        text: &[f32],
        tags: &[i32],
        forced_audio: bool,
    ) -> Result<Self> {
        let layout = Arc::new(JointLayout::ref2va(st, model, fixed.plan(), tags)?);
        let references = DeviceBuffer::upload(fixed.patches())?;
        let audio_references = DeviceBuffer::upload(fixed.audio_patches())?;
        Ok(Self {
            forced_audio,
            layout,
            layout_no_kf: None,
            keyframe_until: 0.,
            keyframe_video_rows: 0,
            text: DeviceBuffer::upload(&text.iter().copied().map(bits).collect::<Vec<_>>())?,
            references: Some(Arc::new(references)),
            audio_references: Some(Arc::new(audio_references)),
        })
    }
}

// Ref2VA keeps the explicit Pika Flex schedule; no presets or step caches.
pub(super) fn ref2va_execution(
    mut execution: VideoExecution,
    attention: VideoAttention,
) -> Result<VideoExecution> {
    if execution.preset != crate::video_execution::VideoPreset::Default
        || execution.step_cache != StepCache::Off
    {
        return Err("Ref2VA disallows video presets and step cache".into());
    }
    match attention {
        VideoAttention::Bf16 | VideoAttention::Bf16Wmma | VideoAttention::Int8 => (),
        VideoAttention::KitchenInt8Tiled => {
            if env!("TELA_COMPILED_ARCH") != "gfx1100" {
                return Err("Ref2VA ck-int8-tiled requires gfx1100".into());
            }
            execution.rope = crate::dev_block::VideoRope::Wave;
            execution.ck_packing = Packing::Kv;
            execution.reuse_v = true;
        }
        _ => return Err("unsupported Ref2VA attention, dense kernels only".into()),
    }
    Ok(execution)
}

pub(crate) struct Ref2vaSample {
    pub video: Vec<f32>,
    pub step_ms: [u128; PIKA_KNOTS.len() - 1],
    pub attention: VideoAttention,
    pub execution: VideoExecution,
    pub workspace: VideoPlan,
}

pub(crate) fn sample_ref2va(
    st: &MappedSafeTensors,
    model: &VideoDit,
    input: &Ref2vaInput<'_>,
    execution: VideoExecution,
    adapter: Arc<Adapter>,
    preview: bool,
    mut on_event: impl FnMut(ProgressEvent<'_>),
) -> Result<Ref2vaSample> {
    let fixed = &input.condition;
    if fixed.schedule() != REF2VA_SCHEDULE {
        return Err("Ref2VA requires the Pika Flex six-step LCM schedule".into());
    }
    let plan = fixed.plan();
    let g = plan.target();
    let text = input.text;
    if text.len() != plan.text() * HIDDEN || !text.iter().all(|v| v.is_finite()) {
        return Err("invalid Ref2VA text conditioning".into());
    }
    let execution = ref2va_execution(execution, input.attention)?;
    if execution.lora_block_bytes != adapter.block_bytes() {
        return Err("Ref2VA LoRA allocation plan does not match adapter".into());
    }
    let rows = plan.rows();
    let mut cache = BlockCache::planned(
        rows,
        model,
        input.attention,
        None,
        execution,
        0,
        false,
        crate::vram_info,
    )?;
    cache.adapter = Some(adapter);
    let prompt = Condition::ref2va(st, model, fixed, text, input.tags, true)?;
    let x = Latents {
        video: tela_core::video::noise(g.video_rows * 96, 0, input.seed),
        audio: vec![0.; g.audio_ticks * 64],
    };
    let mut runner = Denoiser::new(st, model, &g, &x, rows, false, cache)?;
    drop(x);
    let mut invalid = DeviceBuffer::upload(&[0u32])?;
    let mut step_ms = [0; PIKA_KNOTS.len() - 1];
    let schedule = fixed.steps();
    if schedule.len() != PIKA_KNOTS.len() - 1 {
        return Err("invalid Ref2VA schedule".into());
    }
    let steps = PIKA_KNOTS.len() - 1;
    on_event(ProgressEvent::Plan(super::plan_info(
        model,
        rows,
        runner.cache.limit,
        steps,
        false,
        0.2,
    )));
    for (i, step) in schedule.enumerate() {
        let start = Instant::now();
        let s = step.sigma;
        // pack_rows applies the second BF16-rounded carry, exactly as Swap.
        runner.audio.latent.write_slice(0, &step.audio)?;
        let t = Timestep {
            video: s.video,
            audio: s.audio,
            audio_scale: s.audio_scale,
        };
        {
            let progress = |block: usize| {
                if block.is_multiple_of(10) {
                    eprintln!(
                        "Ref2VA {}/6 sigma={:.6} block {block}/{BLOCKS}",
                        i + 1,
                        s.video
                    );
                    on_event(ProgressEvent::Block {
                        step: i + 1,
                        steps,
                        block,
                        blocks: BLOCKS,
                    });
                }
            };
            runner.predict(&prompt, false, t, progress)?;
        }
        // Pika LCM updates only the video latent; forced audio is fixed rows.
        let (_, temp) = runner.scratch.stream_temp();
        pika::update(
            &mut runner.video.latent,
            &runner.video.positive,
            temp,
            i,
            input.seed,
            false,
            &mut invalid,
        )?;
        let mut status = [0u32];
        invalid.download(&mut status)?;
        if status[0] != 0 {
            return Err(format!("nonfinite Ref2VA result at step {}", i + 1));
        }
        let elapsed = start.elapsed();
        step_ms[i] = elapsed.as_millis();
        if runner.cache.hits + runner.cache.loads != (i + 1) * BLOCKS {
            return Err("incomplete Ref2VA evaluations".into());
        }
        let mut pixels = Vec::new();
        if preview {
            pixels.resize(Observation::Middle.len(&g), 0.0);
            Observation::Middle.read(&mut runner, &g, &mut pixels)?;
        }
        on_event(ProgressEvent::Step(StepInfo {
            step: i + 1,
            steps,
            sigma: s.video,
            preview: &pixels,
            step_ms: elapsed,
            latent_w: g.width / 16,
            latent_h: g.height / 16,
        }));
    }
    Ok(Ref2vaSample {
        video: download_finite(&runner.video.latent)?,
        step_ms,
        attention: runner.scratch.kernels.attention,
        execution: runner.cache.execution,
        workspace: runner.cache.plan.ok_or("missing Ref2VA workspace plan")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video_execution::VideoPreset;

    #[test]
    fn ref2va_execution_keeps_dense_attention_and_pika_schedule_gates() -> Result<()> {
        let base = VideoExecution::default();
        for mode in [
            VideoAttention::Bf16,
            VideoAttention::Bf16Wmma,
            VideoAttention::Int8,
        ] {
            assert_eq!(ref2va_execution(base, mode)?, base);
        }
        for mode in [
            VideoAttention::KitchenSol,
            VideoAttention::KitchenSolTiled,
            VideoAttention::KitchenInt8,
            VideoAttention::Bf16Compensated,
        ] {
            assert!(ref2va_execution(base, mode).is_err());
        }
        assert!(ref2va_execution(
            VideoExecution {
                preset: VideoPreset::PikaFast,
                ..base
            },
            VideoAttention::Bf16
        )
        .is_err());
        assert!(ref2va_execution(
            base.with_step_cache(StepCache::Tea(0.2))?,
            VideoAttention::Bf16
        )
        .is_err());
        let mode = VideoAttention::KitchenInt8Tiled;
        if env!("TELA_COMPILED_ARCH") != "gfx1100" {
            assert!(ref2va_execution(base, mode).is_err());
            return Ok(());
        }
        let ck = ref2va_execution(base, mode)?;
        assert_eq!(ck.rope_name(), "wave");
        assert_eq!(ck.ck_packing, Packing::Kv);
        assert!(ck.reuse_v);
        Ok(())
    }
}
