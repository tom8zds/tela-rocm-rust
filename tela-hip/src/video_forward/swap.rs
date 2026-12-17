//! Viggle Remake Swap only. Reuse the joint blocks and video Euler kernel,
//! without allocating a CFG branch, predicting sound, or updating fixed rows.
use super::*;
use crate::video_generation::SwapInput;
use std::time::Instant;
use tela_core::remake::{
    SwapCondition, SwapStep, VisualCondition, EDIT_KNOTS, EDIT_SCHEDULE, SWAP_KNOTS,
};

mod timing;

impl Condition {
    pub(super) fn remake(
        st: &MappedSafeTensors,
        model: &VideoDit,
        visual: &VisualCondition,
        text: &[f32],
        forced_audio: bool,
    ) -> Result<Self> {
        Ok(Self {
            forced_audio,
            layout: Arc::new(JointLayout::remake(st, model, visual.plan())?),
            layout_no_kf: None,
            keyframe_until: 0.,
            keyframe_video_rows: 0,
            text: DeviceBuffer::upload(&text.iter().copied().map(bits).collect::<Vec<_>>())?,
            references: Some(Arc::new(DeviceBuffer::upload(visual.patches())?)),
            audio_references: None,
        })
    }
    /// Edit layouts include keyframes until sigma drops below keyframe_until.
    /// The full and released layouts share one reference patch buffer:
    /// released steps skip the leading keyframe rows.
    pub(super) fn remake_edit(
        st: &MappedSafeTensors,
        model: &VideoDit,
        visual: &VisualCondition,
        text: &[f32],
        forced_audio: bool,
        keyframe_until: f32,
    ) -> Result<Self> {
        if !keyframe_until.is_finite() || !(0. ..=1.).contains(&keyframe_until) {
            return Err("keyframe_until must be in [0, 1]".into());
        }
        let plan = visual.plan();
        let layout = Arc::new(JointLayout::remake_layout(st, model, plan, true)?);
        let (layout_no_kf, keyframe_video_rows) =
            if !plan.keyframes().is_empty() && keyframe_until > 0. {
                (
                    Some(Arc::new(JointLayout::remake_layout(
                        st, model, plan, false,
                    )?)),
                    plan.keyframe_rows(),
                )
            } else {
                (None, 0)
            };
        Ok(Self {
            forced_audio,
            layout,
            layout_no_kf,
            keyframe_until,
            keyframe_video_rows,
            text: DeviceBuffer::upload(&text.iter().copied().map(bits).collect::<Vec<_>>())?,
            references: Some(Arc::new(DeviceBuffer::upload(visual.patches())?)),
            audio_references: None,
        })
    }
}

// Only the new Swap route owns these three settings. Preserve the caller's
// projection chunk policy (including auto admission), GEMM and decoder.
pub(super) fn swap_execution(
    mut execution: VideoExecution,
    attention: VideoAttention,
) -> Result<VideoExecution> {
    if execution.preset != crate::video_execution::VideoPreset::Default
        || execution.lora_block_bytes != 0
        || execution.step_cache != StepCache::Off
    {
        return Err("Swap disallows video presets, adapters and step cache".into());
    }
    match attention {
        VideoAttention::Bf16 | VideoAttention::Bf16Wmma | VideoAttention::Int8 => (),
        VideoAttention::KitchenInt8Tiled => {
            if env!("TELA_COMPILED_ARCH") != "gfx1100" {
                return Err("Swap ck-int8-tiled requires gfx1100".into());
            }
            // Fuse split + Q/K RMSNorm + RoPE at the global tile offset.
            // Dense CK consumes all Q before packing V and K into its halves.
            // The planner only aliases the output with V for tiled projections.
            execution.rope = crate::dev_block::VideoRope::Wave;
            execution.ck_packing = Packing::Kv;
            execution.reuse_v = true;
        }
        _ => return Err("unsupported Swap attention, dense kernels only".into()),
    }
    Ok(execution)
}

pub(crate) struct SwapSample {
    pub video: Vec<f32>,
    pub step_ms: [u128; SWAP_KNOTS.len() - 1],
    pub attention: VideoAttention,
    pub execution: VideoExecution,
    pub workspace: VideoPlan,
}

const FULL: usize = SWAP_KNOTS.len() - 1;
const PREFIX: usize = 2;

pub(crate) struct SwapReport(pub serde_json::Value);

// The return type selects both the loop bound and the only allowed terminal
// operation. In particular, the report path cannot return a partial latent.
pub(crate) trait SwapOutput: Sized {
    const TIMING: bool;
    fn finish(
        download: impl FnOnce() -> Result<SwapSample>,
        report: impl FnOnce() -> Result<serde_json::Value>,
    ) -> Result<Self>;
}
impl SwapOutput for SwapSample {
    const TIMING: bool = false;
    fn finish(
        download: impl FnOnce() -> Result<SwapSample>,
        _: impl FnOnce() -> Result<serde_json::Value>,
    ) -> Result<Self> {
        download()
    }
}
impl SwapOutput for SwapReport {
    const TIMING: bool = true;
    fn finish(
        _: impl FnOnce() -> Result<SwapSample>,
        report: impl FnOnce() -> Result<serde_json::Value>,
    ) -> Result<Self> {
        report().map(Self)
    }
}

// Take a prefix of the actual schedule, including its per-step audio. Only
// successful Euler readbacks count. Never construct a shorter sigma grid.
fn drive<O: SwapOutput>(
    fixed: &SwapCondition,
    mut evaluate: impl FnMut(usize, SwapStep<'_>) -> Result<(u32, usize)>,
) -> Result<()> {
    let steps = if O::TIMING { PREFIX } else { FULL };
    let schedule = fixed.steps();
    if schedule.len() != FULL {
        return Err("invalid Swap schedule".into());
    }
    for (i, step) in schedule.take(steps).enumerate() {
        let (invalid, calls) = evaluate(i, step)?;
        if invalid != 0 {
            return Err(format!("nonfinite Swap result at step {}", i + 1));
        }
        if calls != (i + 1) * BLOCKS {
            return Err("incomplete Swap evaluations".into());
        }
    }
    Ok(())
}

pub(crate) fn sample_swap<O: SwapOutput>(
    st: &MappedSafeTensors,
    model: &VideoDit,
    input: &SwapInput<'_>,
    execution: VideoExecution,
    preview: bool,
    mut on_event: impl FnMut(ProgressEvent<'_>),
) -> Result<O> {
    let started = O::TIMING.then(Instant::now);
    let fixed = &input.condition;
    let (text, seed, attention) = (input.text, input.seed, input.attention);
    let plan = fixed.visual().plan();
    let g = plan.target();
    if text.len() != plan.text() * HIDDEN || !text.iter().all(|v| v.is_finite()) {
        return Err("invalid Swap text conditioning".into());
    }
    let rows = plan.rows();
    let memory = std::env::var_os("TELA_SWAP_MEMORY");
    let memory = memory.as_deref().map(|s| s.to_string_lossy());
    let cache = BlockCache::planned_swap(
        rows,
        model,
        attention,
        execution,
        memory.as_deref(),
        crate::vram_info,
    )?;
    let prompt = Condition::remake(st, model, fixed.visual(), text, true)?;
    let x = Latents {
        video: tela_core::video::noise(g.video_rows * 96, 0, seed),
        audio: vec![0.; g.audio_ticks * 64],
    };
    let mut runner = Denoiser::new(st, model, &g, &x, rows, false, cache)?;
    drop(x);
    let mut invalid = DeviceBuffer::upload(&[0u32])?;
    let mut step_ms = [0; SWAP_KNOTS.len() - 1];
    let mut trace = started.map(|start| timing::Trace::new(start, &runner.cache, rows));
    if !O::TIMING {
        on_event(ProgressEvent::Plan(super::plan_info(
            model,
            rows,
            runner.cache.limit,
            FULL,
            false,
            0.2,
        )));
    }
    drive::<O>(fixed, |i, step| {
        let start = Instant::now();
        let s = step.sigma;
        // pack_rows in video_io.hip applies the second, BF16-rounded carry.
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
                        "Swap {}/6 sigma={:.6} block {block}/{BLOCKS}",
                        i + 1,
                        s.video
                    );
                    if !O::TIMING {
                        on_event(ProgressEvent::Block {
                            step: i + 1,
                            steps: FULL,
                            block,
                            blocks: BLOCKS,
                        });
                    }
                }
            };
            if let Some(trace) = &mut trace {
                runner
                    .predict_observed(&prompt, false, t, progress, |event| trace.observe(event))?;
            } else {
                runner.predict(&prompt, false, t, progress)?;
            }
        }
        runner
            .video
            .update(s.next as f64 / s.video as f64, 1., 1., &mut invalid)?;
        let mut status = [0u32];
        // The existing finite check already waits for Euler. No timing fence.
        invalid.download(&mut status)?;
        let elapsed = start.elapsed();
        if let Some(trace) = &mut trace {
            trace.readback(i, elapsed, &runner.cache);
        } else {
            step_ms[i] = elapsed.as_millis();
        }
        if !O::TIMING && status[0] == 0 {
            let mut pixels = Vec::new();
            if preview {
                pixels.resize(Observation::Middle.len(&g), 0.0);
                Observation::Middle.read(&mut runner, &g, &mut pixels)?;
            }
            on_event(ProgressEvent::Step(StepInfo {
                step: i + 1,
                steps: FULL,
                sigma: s.video,
                preview: &pixels,
                step_ms: elapsed,
                latent_w: g.width / 16,
                latent_h: g.height / 16,
            }));
        }
        Ok((status[0], runner.cache.hits + runner.cache.loads))
    })?;
    O::finish(
        || {
            Ok(SwapSample {
                video: download_finite(&runner.video.latent)?,
                step_ms,
                attention: runner.scratch.kernels.attention,
                execution: runner.cache.execution,
                workspace: runner.cache.plan.ok_or("missing Swap workspace plan")?,
            })
        },
        || {
            trace.ok_or("missing Swap trace")?.finish(
                input,
                &runner.cache,
                model,
                memory.as_deref(),
            )
        },
    )
}

pub(crate) struct EditSample {
    pub video: Vec<f32>,
    pub step_ms: [u128; EDIT_KNOTS.len() - 1],
    pub attention: VideoAttention,
    pub execution: VideoExecution,
    pub workspace: VideoPlan,
}

/// Viggle Edit uses the dedicated edit ladder and optional keyframe pins.
/// The condition is fixed; only keyframe layout release changes per sigma.
pub(crate) fn sample_edit(
    st: &MappedSafeTensors,
    model: &VideoDit,
    input: &crate::video_generation::EditInput<'_>,
    execution: VideoExecution,
    preview: bool,
    mut on_event: impl FnMut(ProgressEvent<'_>),
) -> Result<EditSample> {
    let fixed = &input.condition;
    if fixed.schedule() != EDIT_SCHEDULE {
        return Err("Edit requires the dedicated six-step edit schedule".into());
    }
    let plan = fixed.visual().plan();
    let g = plan.target();
    let text = input.text;
    if text.len() != plan.text() * HIDDEN || !text.iter().all(|v| v.is_finite()) {
        return Err("invalid Edit text conditioning".into());
    }
    if !input.keyframe_until.is_finite() || !(0. ..=1.).contains(&input.keyframe_until) {
        return Err("keyframe_until must be in [0, 1]".into());
    }
    let rows = plan.rows();
    let memory = std::env::var_os("TELA_SWAP_MEMORY");
    let memory = memory.as_deref().map(|s| s.to_string_lossy());
    let cache = BlockCache::planned_swap(
        rows,
        model,
        input.attention,
        execution,
        memory.as_deref(),
        crate::vram_info,
    )?;
    let prompt =
        Condition::remake_edit(st, model, fixed.visual(), text, true, input.keyframe_until)?;
    let x = Latents {
        video: tela_core::video::noise(g.video_rows * 96, 0, input.seed),
        audio: vec![0.; g.audio_ticks * 64],
    };
    let mut runner = Denoiser::new(st, model, &g, &x, rows, false, cache)?;
    drop(x);
    let mut invalid = DeviceBuffer::upload(&[0u32])?;
    let mut step_ms = [0; EDIT_KNOTS.len() - 1];
    let schedule = fixed.steps();
    if schedule.len() != EDIT_KNOTS.len() - 1 {
        return Err("invalid Edit schedule".into());
    }
    let steps = EDIT_KNOTS.len() - 1;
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
                        "Edit {}/6 sigma={:.6} block {block}/{BLOCKS}",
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
        runner
            .video
            .update(s.next as f64 / s.video as f64, 1., 1., &mut invalid)?;
        let mut status = [0u32];
        invalid.download(&mut status)?;
        if status[0] != 0 {
            return Err(format!("nonfinite Edit result at step {}", i + 1));
        }
        let elapsed = start.elapsed();
        step_ms[i] = elapsed.as_millis();
        if runner.cache.hits + runner.cache.loads != (i + 1) * BLOCKS {
            return Err("incomplete Edit evaluations".into());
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
    Ok(EditSample {
        video: download_finite(&runner.video.latent)?,
        step_ms,
        attention: runner.scratch.kernels.attention,
        execution: runner.cache.execution,
        workspace: runner.cache.plan.ok_or("missing Edit workspace plan")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{dev_block::HEADS, video_execution::VideoPreset, video_kitchen::Kernel};
    use tela_core::{
        remake::{Remake, SwapTiming},
        video::{Projection, LINEARS},
    };

    #[test]
    fn timing_never_downloads_a_video() -> Result<()> {
        let report =
            SwapReport::finish(|| panic!("latent download"), || Ok(serde_json::json!(42)))?;
        assert_eq!(report.0, 42);
        assert!(SwapSample::finish(|| Err("download".into()), || panic!("timing")).is_err());
        Ok(())
    }

    #[test]
    fn timing_prefix_keeps_euler_audio_and_finite_checks() -> Result<()> {
        let g = SwapTiming::new(64, 64, 22)?.grid();
        let plan = Remake::plan(g, 3, None, &[(64, 64)])?;
        let inputs = plan
            .inputs()
            .map(|clip| vec![0.5; clip.rows() * 96])
            .collect();
        let fixed =
            SwapCondition::new(plan.condition(inputs, 17)?, vec![0.25; g.audio_ticks * 64])?;
        let mut full = Vec::new();
        drive::<SwapSample>(&fixed, |i, step| {
            full.push((step.sigma.video, step.sigma.next, step.audio));
            Ok((0, (i + 1) * BLOCKS))
        })?;
        assert_eq!(full.len() * BLOCKS, 300);
        let mut calls = 0;
        drive::<SwapReport>(&fixed, |i, step| {
            assert!(std::ptr::eq(step.visual, fixed.visual()));
            assert_eq!((step.sigma.video, step.sigma.next, step.audio), full[i]);
            calls += BLOCKS;
            Ok((0, calls))
        })?;
        assert_eq!(calls, 100);
        assert_eq!(
            (full[0].0, full[0].1, full[1].0, full[1].1),
            (1., 0.990476, 0.990476, 0.965243)
        );
        for fail in [0, 1] {
            let mut checks = 0;
            let error = drive::<SwapReport>(&fixed, |i, _| {
                checks += 1;
                Ok((u32::from(i == fail), (i + 1) * BLOCKS))
            })
            .unwrap_err();
            assert_eq!(checks, fail + 1);
            assert!(error.contains("nonfinite"));
        }
        assert!(drive::<SwapReport>(&fixed, |i, _| Ok((0, (i + 1) * BLOCKS - i))).is_err());
        Ok(())
    }

    #[test]
    fn swap_preserves_dense_baselines_and_rejects_routing_or_skips() -> Result<()> {
        let base = VideoExecution {
            chunk: Chunk::Fixed(8192),
            ..Default::default()
        };
        for mode in [
            VideoAttention::Bf16,
            VideoAttention::Bf16Wmma,
            VideoAttention::Int8,
        ] {
            assert_eq!(swap_execution(base, mode)?, base);
        }
        for mode in [
            VideoAttention::KitchenSol,
            VideoAttention::KitchenSolTiled,
            VideoAttention::KitchenInt8,
            VideoAttention::Bf16Compensated,
        ] {
            assert!(swap_execution(base, mode).is_err());
        }
        let mode = VideoAttention::KitchenInt8Tiled;
        for bad in [
            VideoExecution {
                preset: VideoPreset::PikaFast,
                ..base
            },
            VideoExecution {
                lora_block_bytes: 1,
                ..base
            },
            base.with_step_cache(StepCache::Tea(0.22))?,
        ] {
            assert!(swap_execution(bad, mode).is_err());
        }
        if env!("TELA_COMPILED_ARCH") != "gfx1100" {
            assert!(swap_execution(base, mode).is_err());
            return Ok(());
        }
        let fast = swap_execution(base, mode)?;
        assert_eq!(fast.rope_name(), "wave");
        assert_eq!(fast.ck_packing, Packing::Kv);
        assert!(fast.reuse_v);
        assert_eq!(
            VideoExecution {
                rope: base.rope,
                ck_packing: base.ck_packing,
                reuse_v: base.reuse_v,
                ..fast
            },
            base
        );
        Ok(())
    }

    #[test]
    fn swap_joint_rows_keep_mixed_tiles_and_all_sheets_dense() -> Result<()> {
        let timing = SwapTiming::new(736, 1312, 39)?;
        let g = timing.grid();
        let sheet = (3328, 2496);
        let mode = VideoAttention::KitchenInt8Tiled;
        let kernel = Kernel::for_attention(mode).unwrap();
        assert_eq!(kernel, Kernel::DenseTiled);
        assert!(!kernel.routed());
        for (mp, size, guide_rows, rows) in [
            (None, (736, 1312), 11316, 23525),
            (Some(0.28), (416, 736), 3588, 15797),
        ] {
            let plan = Remake::plan(g, 50, mp, &[sheet])?;
            assert_eq!(plan.guide().size(), size);
            assert_eq!(plan.guide().rows(), guide_rows);
            assert_eq!(plan.sheets()[0].rows(), 713);
            assert_eq!(plan.rows(), rows);
            assert_eq!(
                (
                    plan.target().width,
                    plan.target().height,
                    plan.guide().frames()
                ),
                (736, 1312, 39)
            );
            assert_eq!((g.audio_ticks, timing.output_samples()), (65, 52000));
            let start = plan.text() + g.audio_ticks * 2;
            let end = start + g.video_rows;
            assert_eq!(
                (start, end, end + plan.reference_rows()),
                (180, 11496, rows)
            );
            // Tiles 2 and 179 straddle audio/video and video/guide respectively.
            assert_eq!((start.div_ceil(64), end / 64), (3, 179));
            let multi = Remake::plan(g, 50, mp, &[sheet, (512, 512)])?;
            assert_eq!(multi.rows(), rows + 529);
            assert_eq!(
                multi.sheets().iter().map(|s| s.rows()).collect::<Vec<_>>(),
                [713, 529]
            );
            if env!("TELA_COMPILED_ARCH") == "gfx1100" {
                for n in [rows, multi.rows()] {
                    let (bytes, routes) = kernel.plan(n, HEADS, Packing::Kv)?;
                    assert_eq!(routes, 0);
                    assert!(bytes >= n * HEADS * 128);
                }
            }
        }
        for bad in [0., -1., f64::NAN, f64::INFINITY, 8.] {
            assert!(Remake::plan(g, 50, Some(bad), &[sheet]).is_err());
        }
        Ok(())
    }

    #[test]
    fn swap_compact_workspace_and_admission() -> Result<()> {
        if env!("TELA_COMPILED_ARCH") != "gfx1100" {
            return Ok(());
        }
        let model = VideoDit {
            root: String::new(),
            layers: (0..BLOCKS)
                .flat_map(|_| {
                    LINEARS.map(|(_, n, k)| Projection {
                        prefix: String::new(),
                        n,
                        k,
                        group: 256,
                        rank: 32,
                    })
                })
                .collect(),
            groups: Default::default(),
            ranks: Default::default(),
        };
        let base = VideoExecution {
            kernel: crate::video_int4::Kernel::Rank4x4,
            reuse_v: true,
            ..Default::default()
        };
        let free = 16218 << 20;
        for rows in [23525, 15797] {
            let mode = VideoAttention::KitchenInt8Tiled;
            let fast = swap_execution(base, mode)?;
            let (plan, compact) =
                VideoMemory::attention_plan(&model, rows, mode, free, None, fast)?;
            assert_eq!(
                (plan.tile, plan.ck_packing, plan.reuse_v),
                (4096, Packing::Kv, true)
            );
            assert!(plan.q >= 2 * rows.next_multiple_of(64) * HEADS * 128);
            assert!(plan.shared >= Kernel::DenseTiled.plan(rows, HEADS, Packing::Kv)?.0);
            let separate = VideoMemory::for_attention(
                &model,
                rows,
                mode,
                free,
                None,
                VideoExecution {
                    ck_packing: Packing::Separate,
                    chunk: Chunk::Fixed(plan.tile),
                    ..fast
                },
            )?;
            assert!(compact.scratch_bytes < separate.scratch_bytes);
            let short = VideoMemory::for_attention(&model, rows, mode, VIDEO_RESERVE, None, fast)?;
            assert_eq!(short.resident_blocks(VIDEO_RESERVE, None), None);
            let minimum = compact.working_bytes + compact.slot_bytes;
            assert_eq!(compact.resident_blocks(free, Some(minimum - 1)), None);
            assert_eq!(compact.resident_blocks(free, Some(minimum)), Some(0));
            for attention in [
                VideoAttention::Bf16,
                VideoAttention::Bf16Wmma,
                VideoAttention::Int8,
                mode,
            ] {
                let budget = VideoMemory::for_attention(
                    &model,
                    rows,
                    attention,
                    free,
                    None,
                    swap_execution(base, attention)?,
                )?;
                eprintln!(
                    "{} rows={rows} tile={} scratch={} working={} slot={} separate_ck_4096={}",
                    attention.name(),
                    budget.tile_rows,
                    budget.scratch_bytes,
                    budget.working_bytes,
                    budget.slot_bytes,
                    separate.scratch_bytes
                );
            }
        }
        Ok(())
    }
}
