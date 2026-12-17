//! H3 native video-conditioned dub. The source video latent is pinned as the
//! clean reference (slot 3, video weights, H3 visual pin curve), every model
//! input keeps the native augmented video blend, and only the audio latent is
//! updated through Euler/CFG. No video latent update or video decoder is used.
use super::*;
use crate::video_execution::VideoPreset;
use tela_core::remake::VISUAL_AUG;
use tela_core::video::{noise, VideoStep};

/// Public sampler report for the dub route. All sizes are scalar so the
/// binary target does not depend on crate-internal workspace types.
pub struct DubSample {
    pub audio: Vec<f32>,
    pub step_ms: Vec<f64>,
    pub evaluations: usize,
    pub rows: usize,
    pub tile_rows: usize,
    pub scratch_bytes: usize,
    pub resident_limit: usize,
    pub slot_policy: &'static str,
    pub free_at_plan: usize,
    pub blocks_loaded: usize,
    pub blocks_reused: usize,
    pub attention: VideoAttention,
    pub execution: VideoExecution,
    pub video_rows: usize,
    pub audio_ticks: usize,
}

/// Native `mask_input` video injection: `aug * clean + (1 - aug) * noise`.
/// The noise is the video noise stream (0) and is constant for every step.
pub fn blend_fixed_video(
    clean: &[f32],
    noise: &[f32],
    aug: f32,
) -> std::result::Result<Vec<f32>, String> {
    if clean.is_empty() || clean.len() != noise.len() {
        return Err("invalid dub video latent dimensions".into());
    }
    if !aug.is_finite() || !(0.0..=1.0).contains(&aug) {
        return Err("invalid visual augmentation".into());
    }
    if !clean.iter().all(|v| v.is_finite()) || !noise.iter().all(|v| v.is_finite()) {
        return Err("non-finite dub video conditioning".into());
    }
    let keep = aug;
    let add = 1.0f32 - aug;
    Ok(clean
        .iter()
        .zip(noise)
        .map(|(&c, &n)| (keep * c) + (add * n))
        .collect())
}

/// Audio-only Euler update arguments for one schedule step. The last step
/// applies the audio scale gain, exactly as the joint sampler does.
pub fn audio_update_args(step: &VideoStep, cfg: f32) -> (f64, f32, f32) {
    let ratio = step.next as f64 / step.video as f64;
    let gain = if step.next == 0. {
        1.0 / step.audio_scale
    } else {
        1.0
    };
    (ratio, cfg, gain)
}

fn dub_execution(execution: VideoExecution) -> Result<VideoExecution> {
    if execution.preset != VideoPreset::Default
        || execution.step_cache != StepCache::Off
        || execution.lora_block_bytes != 0
    {
        return Err("Dub disallows video presets, adapters and step cache".into());
    }
    Ok(execution)
}

impl Condition {
    fn dub(
        st: &MappedSafeTensors,
        model: &VideoDit,
        g: &Geometry,
        text: &[f32],
        other: Option<&Self>,
    ) -> Result<Self> {
        if text.is_empty()
            || !text.len().is_multiple_of(HIDDEN)
            || !text.iter().all(|v| v.is_finite())
        {
            return Err("invalid Dub text conditioning".into());
        }
        let rows = text.len() / HIDDEN;
        let layout = match other.filter(|v| v.text.bytes == text.len() * 2) {
            Some(v) => v.layout.clone(),
            None => Arc::new(JointLayout::dub(st, model, g, rows)?),
        };
        if layout.rows() != rows + g.target_rows() {
            return Err("invalid Dub layout".into());
        }
        Ok(Self {
            forced_audio: false,
            layout,
            layout_no_kf: None,
            keyframe_until: 0.,
            keyframe_video_rows: 0,
            text: DeviceBuffer::upload(&text.iter().copied().map(bits).collect::<Vec<_>>())?,
            references: None,
            audio_references: None,
        })
    }
}

/// Render a new audio latent conditioned on a fixed clean video latent.
///
/// `clean_video` is channel-first `[24, latent_frames, H/16, W/16]`, matching
/// `Latents::video`. The returned `DubSample::audio` is channel-first
/// `[32, 2, audio_ticks]` ready for `tela_hip::audio_decode::decode`.
#[allow(clippy::too_many_arguments)]
pub fn sample_dub(
    st: &MappedSafeTensors,
    model: &VideoDit,
    g: &Geometry,
    text: &[f32],
    negative: Option<&[f32]>,
    clean_video: &[f32],
    opt: SampleOptions,
    execution: VideoExecution,
) -> std::result::Result<DubSample, String> {
    let execution = dub_execution(execution)?;
    execution.validate_model(model)?;
    execution.preset.check_fast(None, opt.attention)?;
    let grid = tela_core::video::euler_grid(opt.steps, opt.shift[0], opt.shift[1])?;
    if !opt.cfg.is_finite() || opt.cfg < 1. || (opt.cfg > 1.) != negative.is_some() {
        return Err("CFG > 1 requires a negative prompt".into());
    }
    let rows = sequence_rows(g, text, negative)?;
    if clean_video.len() != g.video_rows * 96 {
        return Err("incorrect Dub video latent dimensions".into());
    }
    let video_noise = noise(g.video_rows * 96, 0, opt.seed);
    let fixed_video = blend_fixed_video(clean_video, &video_noise, VISUAL_AUG)?;
    drop(video_noise);
    let x = Latents {
        video: fixed_video,
        audio: noise(g.audio_ticks * 64, 1, opt.seed),
    };
    let policy = execution.step_cache;
    policy.validate()?;
    let history_bytes = policy.bytes(g.video_rows * 96, g.audio_ticks * 64, opt.steps);
    let cache = BlockCache::planned(
        rows,
        model,
        opt.attention,
        opt.vram,
        execution,
        history_bytes,
        false,
        crate::vram_info,
    )?;
    let mut runner = Denoiser::new(st, model, g, &x, rows, negative.is_some(), cache)?;
    drop(x);
    let pos = Condition::dub(st, model, g, text, None)?;
    let neg = negative
        .map(|text| Condition::dub(st, model, g, text, Some(&pos)))
        .transpose()?;
    let mut invalid = DeviceBuffer::upload(&[0u32])?;
    let mut step_ms = Vec::with_capacity(opt.steps);
    for (i, s) in grid.iter().enumerate() {
        let start = std::time::Instant::now();
        let (hits, loads) = (runner.cache.hits, runner.cache.loads);
        let t = Timestep {
            video: s.video,
            audio: s.audio,
            audio_scale: s.audio_scale,
        };
        let progress = |b: usize| {
            if b.is_multiple_of(10) {
                eprintln!(
                    "Dub {}/{} sigma {:.6} blocks {b}/{}",
                    i + 1,
                    opt.steps,
                    s.video,
                    BLOCKS
                );
            }
        };
        runner.predict(&pos, false, t, progress)?;
        if let Some(ref neg) = neg {
            runner.predict(neg, true, t, progress)?;
        }
        // Only the audio latent moves. The video stream stays at the fixed
        // augmented clean input, which is what native mask_video=0 presents
        // to every model evaluation.
        let (ratio, cfg, gain) = audio_update_args(s, opt.cfg);
        runner.audio.update(ratio, cfg, gain, &mut invalid)?;
        let mut status = [0u32];
        invalid.download(&mut status)?;
        if status[0] != 0 {
            return Err(format!(
                "nonfinite prediction or sampler result at dub step {}",
                i + 1
            ));
        }
        let dt = start.elapsed();
        step_ms.push(dt.as_secs_f64() * 1e3);
        eprintln!(
            "Dub {}/{} sigma {:.6} audio {:.6} time {:.2?} cache hits {} loads {}",
            i + 1,
            opt.steps,
            s.video,
            s.audio,
            dt,
            runner.cache.hits - hits,
            runner.cache.loads - loads
        );
    }
    let evaluations = opt.steps * (1 + usize::from(neg.is_some()));
    if runner.cache.hits + runner.cache.loads != evaluations * BLOCKS {
        return Err("inconsistent dub evaluation accounting".into());
    }
    let plan = runner.cache.plan.ok_or("missing Dub workspace plan")?;
    let sample = DubSample {
        audio: download_finite(&runner.audio.latent)?,
        step_ms,
        evaluations,
        rows,
        tile_rows: plan.tile,
        scratch_bytes: plan.bytes(),
        resident_limit: runner.cache.limit,
        slot_policy: runner.cache.slot_policy,
        free_at_plan: runner.cache.free_at_plan,
        blocks_loaded: runner.cache.loads,
        blocks_reused: runner.cache.hits,
        attention: runner.scratch.kernels.attention,
        execution: runner.cache.execution,
        video_rows: g.video_rows,
        audio_ticks: g.audio_ticks,
    };
    Ok(sample)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video_block::dub_layout;
    use tela_core::video::{euler_grid, Geometry};

    #[test]
    fn fixed_video_blend_matches_native_mask_input() {
        let clean = [1.0f32, -2.0, 0.5, 0.0];
        let noise = [0.25f32, 0.5, -1.0, 2.0];
        let out = blend_fixed_video(&clean, &noise, VISUAL_AUG).unwrap();
        let add = 1.0f32 - VISUAL_AUG;
        for i in 0..clean.len() {
            let expected = (VISUAL_AUG * clean[i]) + (add * noise[i]);
            assert_eq!(out[i], expected);
        }
        assert!(blend_fixed_video(&clean, &noise[..2], VISUAL_AUG).is_err());
        assert!(blend_fixed_video(&[], &[], VISUAL_AUG).is_err());
        assert!(blend_fixed_video(&[f32::NAN], &[0.], VISUAL_AUG).is_err());
        assert!(blend_fixed_video(&[1.], &[0.], f32::NAN).is_err());
    }

    #[test]
    fn dub_layout_pins_video_rows_in_slot_three() {
        let g = Geometry::new(64, 64, 5).unwrap();
        assert_eq!(g.audio_ticks, 8);
        assert_eq!(g.video_rows, 8);
        let (slots, positions) = dub_layout(&g, 3).unwrap();
        assert_eq!(slots.len(), 3 + g.target_rows());
        assert_eq!(positions.len(), slots.len());
        assert!(slots[..3].iter().all(|&s| s == 1));
        assert!(slots[3..3 + 2 * g.audio_ticks].iter().all(|&s| s == 2));
        assert!(slots[3 + 2 * g.audio_ticks..].iter().all(|&s| s == 3));
        assert_eq!(&positions[..3], &[[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]]);
        let expected: Vec<_> = g.positions(3.0).collect();
        assert_eq!(&positions[3..], expected.as_slice());
        assert!(dub_layout(&g, 0).is_err());
        let mut broken = g;
        broken.video_rows += 1;
        assert!(dub_layout(&broken, 3).is_err());
        let big = Geometry::new(4096, 4096, 100).unwrap();
        assert!(dub_layout(&big, 1).is_err());
    }

    #[test]
    fn audio_update_only_matches_cfg_and_last_gain() {
        let grid = euler_grid(3, 6.0, 3.0).unwrap();
        let clean = vec![0.4f32, -0.7, 1.2, 0.1];
        let video_noise = noise(clean.len(), 0, 17);
        let fixed = blend_fixed_video(&clean, &video_noise, VISUAL_AUG).unwrap();
        let fixed_before = fixed.clone();
        let mut audio = noise(16, 1, 17);
        assert_ne!(audio, noise(16, 0, 17));
        let audio_pos: Vec<f32> = (0..16).map(|i| (i as f32 * 0.13).sin()).collect();
        let audio_neg: Vec<f32> = (0..16).map(|i| -(i as f32 * 0.07).cos()).collect();
        let cfg = 2.5f32;
        for (i, step) in grid.iter().enumerate() {
            // The model always sees the same fixed video rows, never an updated
            // video latent. Audio prediction branches stay independent.
            assert_eq!(fixed, fixed_before);
            let (ratio, c, gain) = audio_update_args(step, cfg);
            assert_eq!(c, cfg);
            if i + 1 == grid.len() {
                assert_eq!(gain, 1.0 / step.audio_scale);
                assert_eq!(step.next, 0.0);
            } else {
                assert_eq!(gain, 1.0);
            }
            for (x, (&p, &n)) in audio.iter_mut().zip(audio_pos.iter().zip(&audio_neg)) {
                let clean_pred = n + c * (p - n);
                let expected = ((ratio as f32) * *x + (1.0 - ratio as f32) * clean_pred) * gain;
                *x = expected;
            }
            // A CPU reference for video would move these rows; dub must not.
            let mut wrong_video = fixed.clone();
            for (x, &p) in wrong_video.iter_mut().zip(audio_pos.iter()) {
                let rr = ratio as f32;
                *x = (rr * *x + (1.0 - rr) * p) * gain;
            }
            assert_ne!(wrong_video, fixed);
        }
        assert_eq!(fixed, fixed_before);
        assert!(audio.iter().all(|v| v.is_finite()));
        let cfg_one: Vec<f32> = grid
            .iter()
            .map(|s| {
                let (_, _, gain) = audio_update_args(s, 1.0);
                gain
            })
            .collect();
        assert_eq!(
            cfg_one.last().copied(),
            Some(1.0 / grid.last().unwrap().audio_scale)
        );
        assert!(cfg_one[..cfg_one.len() - 1].iter().all(|&g| g == 1.0));
    }

    #[test]
    fn dub_execution_gate_rejects_presets_cache_and_adapters() {
        assert!(dub_execution(VideoExecution::default()).is_ok());
        assert!(dub_execution(VideoExecution {
            preset: VideoPreset::Czx,
            ..VideoExecution::default()
        })
        .is_err());
        assert!(dub_execution(VideoExecution {
            step_cache: StepCache::Tea(StepCache::DEFAULT_THRESHOLD),
            ..VideoExecution::default()
        })
        .is_err());
        assert!(dub_execution(VideoExecution {
            lora_block_bytes: 16,
            ..VideoExecution::default()
        })
        .is_err());
    }

    #[test]
    #[ignore = "requires idle gfx1100, TELA_VIDEO_DIT and a gfx1100 build; no media"]
    fn dub_audio_only_device_contract() -> std::result::Result<(), Box<dyn std::error::Error>> {
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(std::env::var("TELA_VIDEO_DIT")?)?;
        let model = VideoDit::inspect(&st)?;
        let g = Geometry::new(64, 64, 5)?;
        let text = vec![0f32; HIDDEN];
        let clean = vec![0f32; g.video_rows * 96];
        let opt = SampleOptions {
            steps: 2,
            seed: 1,
            shift: [6., 3.],
            cfg: 1.,
            vram: None,
            attention: VideoAttention::Bf16,
        };
        let sample = sample_dub(
            &st,
            &model,
            &g,
            &text,
            None,
            &clean,
            opt,
            VideoExecution::default(),
        )?;
        assert_eq!(sample.audio.len(), g.audio_ticks * 64);
        assert_eq!(sample.evaluations, 2);
        assert_eq!(sample.blocks_loaded + sample.blocks_reused, 2 * BLOCKS);
        assert!(sample.audio.iter().all(|v| v.is_finite()));
        Ok(())
    }
}
