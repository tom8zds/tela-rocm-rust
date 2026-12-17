//! Paired first-block measurements on real FL2VA activations. Preserve the
//! production streaming path, including use of dead QKV storage for packing.
use super::*;
use crate::video_int4::Kernel as Gemm;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const WARMUP: usize = 5;
const RUNS: usize = 20;
const NAMES: [&str; 4] = [
    "resident_rank",
    "resident_qs",
    "streamed_rank",
    "streamed_qs",
];

#[derive(Default)]
struct Samples {
    forward: Vec<f64>,
    wall: Vec<f64>,
}

struct Pair<'a> {
    execution: [VideoExecution; 2],
    resident: [Vec<VideoBlock>; 2],
    layout: &'a JointLayout,
    step: Timestep,
    timer: Events<2>,
    output: DeviceBuffer,
}

impl Pair<'_> {
    // Reset and drain the input copy outside both clocks. Only the wall
    // interval includes allocation, H2D, optional pack and streamed drop.
    fn run(&mut self, runner: &mut Denoiser<'_>, layer: usize, case: usize) -> Result<(f64, f64)> {
        crate::device_copy(
            &runner.hidden,
            &mut self.output,
            self.layout.rows() * HIDDEN,
        )?;
        crate::try_device_wait()?;
        let start = Instant::now();
        let i = case % 2;
        let streamed = if case >= 2 {
            Some(VideoBlock::upload_staged(
                runner.st,
                runner.model,
                layer,
                self.execution[i],
                None,
                Some(runner.scratch.stream_temp().0),
            )?)
        } else {
            None
        };
        let block = streamed.as_ref().unwrap_or(&self.resident[i][layer]);
        self.timer.mark(0)?;
        block.forward(
            &mut self.output,
            self.layout,
            &mut runner.scratch,
            self.step.video,
            self.step.audio,
        )?;
        self.timer.mark(1)?;
        self.timer.finish()?;
        drop(streamed);
        let wall = start.elapsed().as_secs_f64() * 1000.;
        let forward = self.timer.ms(0, 1)?;
        if forward <= 0. || !wall.is_finite() || wall <= 0. {
            return Err(format!("invalid {} interval {forward}/{wall}", NAMES[case]));
        }
        Ok((forward, wall))
    }

    // Route readback synchronizes in the middle of a block. Enable it only
    // on unreported passes. Compare the fraction, not a claim of list identity.
    fn check(
        &mut self,
        runner: &mut Denoiser<'_>,
        layer: usize,
        expected: &mut [u16],
        actual: &mut [u16],
        prior: Option<f64>,
    ) -> Result<f64> {
        let routed = runner.cache.attention == Attention::KitchenSolTiled;
        runner.scratch.measure_sol_routes = routed;
        let mut fraction = prior;
        for (case, name) in NAMES.iter().enumerate() {
            runner.scratch.sol_fraction = None;
            self.run(runner, layer, case)?;
            self.output.download(actual)?;
            let current = if routed {
                runner
                    .scratch
                    .sol_fraction
                    .ok_or("missing SOL route fraction")?
            } else {
                1.
            };
            if !(current > 0. && current <= 1.) || fraction.is_some_and(|f| f != current) {
                return Err(format!("{name} layer {layer} changed coverage"));
            }
            if fraction.is_none() {
                if actual.iter().any(|x| x & 0x7f80 == 0x7f80) {
                    return Err(format!("nonfinite Rank4x4 layer {layer}"));
                }
                expected.copy_from_slice(actual);
                fraction = Some(current);
            } else if let Some(at) = actual.iter().zip(expected.iter()).position(|(a, b)| a != b) {
                return Err(format!(
                    "{name} {:?} layer {layer} changed BF16 at {at}",
                    runner.cache.attention
                ));
            }
        }
        runner.scratch.measure_sol_routes = false;
        fraction.ok_or_else(|| "missing Rank4x4 reference".into())
    }
}

#[test]
#[ignore = "idle gfx1100, TELA_VIDEO_DIT, TELA_TEXT_ENCODER and TELA_TOKENIZER"]
fn walking_cat_panel_transfer() -> TestResult<()> {
    if env::var_os("TELA_BLOCK_TRACE").is_some() || env::var_os("TELA_SYNC_BLOCK").is_some() {
        return Err("disable tracing and block synchronization".into());
    }
    let series = SystemTime::now()
        .duration_since(UNIX_EPOCH)?
        .as_nanos()
        .to_string();
    crate::select_device(0)?;
    let path =
        std::path::PathBuf::from(env::var_os("TELA_VIDEO_DIT").ok_or("missing TELA_VIDEO_DIT")?);
    let st = MappedSafeTensors::open(&path)?;
    let model = VideoDit::inspect(&st)?;
    if model.layers.iter().take(8).any(|p| p.group != 256) {
        return Err("activation panel comparison requires group 256".into());
    }
    let g = Geometry::new(1312, 736, 120)?;
    let text = cat_condition(&st)?;
    let cond = Condition::new(&st, &model, &g, &text, None)?;
    let rows = cond.layout.rows();
    assert_eq!(rows, 35337);
    let n = rows * HIDDEN;
    let latent = Latents {
        video: noise(g.video_rows * 96, 0, 12345),
        audio: noise(g.audio_ticks * 64, 1, 12345),
    };
    let first = tela_core::video::euler_grid(25, 6., 3.)?[0];
    let step = Timestep {
        video: first.video,
        audio: first.audio,
        audio_scale: first.audio_scale,
    };
    let mut reference = vec![0u16; n];
    let mut actual = vec![0u16; n];
    for attention in [
        Attention::KitchenSolTiled,
        Attention::KitchenInt8Tiled,
        Attention::Bf16Wmma,
    ] {
        let execution = [Gemm::Rank4x4, Gemm::PanelsQS].map(|kernel| VideoExecution {
            kernel,
            chunk: Chunk::Fixed(4096),
            reuse_v: true,
            pinned: true,
            attn_prefetch: true,
            ck_packing: (attention != Attention::Bf16Wmma).into(),
            ..VideoExecution::default()
        });
        let free = crate::vram_info().0 as usize;
        let (plan, budget) =
            VideoMemory::attention_plan(&model, rows, attention, free, None, execution[0])?;
        let (qs, other) =
            VideoMemory::attention_plan(&model, rows, attention, free, None, execution[1])?;
        assert!(plan.reuse_v && qs.reuse_v && plan.tile == 4096 && qs.tile == plan.tile);
        assert_eq!(plan.ck_packing, execution[0].ck_packing);
        assert_eq!(qs.ck_packing, plan.ck_packing);
        assert_eq!(
            (qs.shared, other.scratch_bytes, other.slot_bytes),
            (plan.shared, budget.scratch_bytes, budget.slot_bytes)
        );
        assert!(plan.shared >= execution[1].panel_bytes());
        // Two layers per resident kernel, one transient block, one hidden copy.
        if budget.working_bytes + 5 * budget.slot_bytes + 2 * n + VIDEO_RESERVE > free {
            return Err("insufficient free VRAM for paired activation comparison".into());
        }
        let mut runner = Denoiser::new(
            &st,
            &model,
            &g,
            &latent,
            rows,
            false,
            BlockCache {
                plan: Some(plan),
                execution: execution[0],
                attention,
                ..Default::default()
            },
        )?;
        let allocated = runner.scratch.video_allocations();
        assert_eq!(allocated, (budget.scratch_bytes, plan.shared));
        let mut load = |policy| {
            crate::video_preload::load(
                &path,
                &st,
                &model,
                policy,
                2,
                runner.scratch.stream_temp().0,
                None,
            )
        };
        let resident = [load(execution[0])?, load(execution[1])?];
        if resident.iter().any(|b| b.len() != 2) {
            return Err("both resident kernels require pinned preload".into());
        }
        let mut pair = Pair {
            execution,
            resident,
            layout: &cond.layout,
            step,
            timer: Events::new()?,
            output: DeviceBuffer::new(2 * n)?,
        };
        runner.embed_inputs(&cond, step)?;
        let first_fraction = pair.check(&mut runner, 0, &mut reference, &mut actual, None)?;
        let mut times: [Samples; 4] = Default::default();
        for rep in 0..WARMUP + RUNS {
            for case in crate::events::balanced_four(rep) {
                let (forward, wall) = pair.run(&mut runner, 0, case)?;
                if rep >= WARMUP {
                    times[case].forward.push(forward);
                    times[case].wall.push(wall);
                }
                // Check the actual unsynchronized route path too. The
                // readback begins only after both clocks have stopped.
                if rep + 1 == WARMUP + RUNS {
                    pair.output.download(&mut actual)?;
                    if let Some(at) = actual.iter().zip(&reference).position(|(a, b)| a != b) {
                        return Err(format!(
                            "timed {} {attention:?} layer 0 changed BF16 at {at}",
                            NAMES[case]
                        )
                        .into());
                    }
                }
            }
        }
        pair.check(
            &mut runner,
            0,
            &mut reference,
            &mut actual,
            Some(first_fraction),
        )?;
        // Last verified output is bit-identical to the resident Rank4x4
        // reference for this attention. Preserve that trajectory into layer 1.
        crate::device_copy(&pair.output, &mut runner.hidden, n)?;
        let second_fraction = pair.check(&mut runner, 1, &mut reference, &mut actual, None)?;
        assert_eq!(allocated, runner.scratch.video_allocations());
        let mut report = serde_json::json!({
            "series":series, "input":"fl2va-cat-seed12345-step1-same-attention", "shape":[1312,736,120], "padded":g.frames,
            "rows":rows, "tile":plan.tile, "elements":n, "attention":attention.name(), "reuse_v":plan.reuse_v,
            "compact":plan.ck_packing.compact(), "scratch_bytes":allocated.0, "shared_bytes":allocated.1,
            "baseline":"Rank4x4", "candidate":"PanelsQS", "group":256, "preloaded_per_kernel":2,
            "timed_layer":0, "verified_passes_by_layer":[3,1], "timed_output_checked":true, "exact":true, "fractions":[first_fraction,second_fraction],
            "warmup":WARMUP, "runs":RUNS, "order":"balanced4", "streamed_wall_includes_upload_and_drop":true
        });
        for (name, samples) in NAMES.iter().zip(&times) {
            report[*name] = serde_json::json!({"forward_hip_ms":stats(&samples.forward),"wall_ms":stats(&samples.wall)});
        }
        eprintln!("TPES_CK_PANEL_TRANSFER {report}");
    }
    Ok(())
}
