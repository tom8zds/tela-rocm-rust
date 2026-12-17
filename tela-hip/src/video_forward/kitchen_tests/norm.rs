//! Fixed real first-step activations, one resident block and a single
//! workspace shared by every method. No readback in the measured forward.
use super::*;
use crate::{
    dev_block::{VideoNorm, VideoRope},
    events::balanced_four,
    video_int4::Kernel as Gemm,
};

#[test]
#[ignore = "idle gfx1100, FL2VA INT4, INT8 Qwen and tokenizer"]
fn walking_cat_norm() -> TestResult<()> {
    compare_block(false)
}

#[test]
#[ignore = "idle gfx1100, FL2VA INT4, INT8 Qwen and tokenizer"]
fn walking_cat_split_rope() -> TestResult<()> {
    compare_block(true)
}

// Capture the three tensors before CK consumes Q and overwrites V. Keep
// just one host-side reference and compare the candidates in short slices.
fn check_qkv(
    runner: &mut Denoiser<'_>,
    block: &VideoBlock,
    layout: &JointLayout,
    output: &mut DeviceBuffer,
    step: tela_core::video::VideoStep,
) -> TestResult<()> {
    let len = layout.rows() * INNER;
    let mut reference = vec![0u16; 3 * len];
    let mut part = vec![0u16; 256 * INNER];
    runner.scratch.capture_video_attention = true;
    for mode in VideoRope::ALL {
        runner.scratch.video_rope = mode;
        crate::device_copy(&runner.hidden, output, layout.rows() * HIDDEN)?;
        block.forward(output, layout, &mut runner.scratch, step.video, step.audio)?;
        let (q, k, v, _) = runner.scratch.captured_video_qkv();
        for (i, buf) in [q, k, &*v].into_iter().enumerate() {
            let expected = &mut reference[i * len..(i + 1) * len];
            if mode == VideoRope::Split {
                buf.download(expected)?;
                if expected.iter().any(|x| x & 0x7f80 == 0x7f80) {
                    return Err(format!("invalid split operand {i}").into());
                }
            } else {
                for start in (0..len).step_by(part.len()) {
                    let n = part.len().min(len - start);
                    buf.download_at(2 * start, &mut part[..n])?;
                    if let Some(at) = part[..n]
                        .iter()
                        .zip(&expected[start..start + n])
                        .position(|(a, b)| a != b)
                    {
                        return Err(
                            format!("{mode:?} operand {i} differs at {}", start + at).into()
                        );
                    }
                }
            }
        }
    }
    runner.scratch.capture_video_attention = false;
    Ok(())
}

// Only the selected stage changes. The other keeps the original kernels.
fn compare_block(rope: bool) -> TestResult<()> {
    if env::var_os("TELA_BLOCK_TRACE").is_some() || env::var_os("TELA_SYNC_BLOCK").is_some() {
        return Err("disable tracing and block sync for block measurements".into());
    }
    crate::select_device(0)?;
    let st = MappedSafeTensors::open(env::var("TELA_VIDEO_DIT")?)?;
    let model = VideoDit::inspect(&st)?;
    let g = Geometry::new(1312, 736, 120)?;
    let execution = VideoExecution {
        kernel: Gemm::PanelsQS,
        chunk: Chunk::Fixed(4096),
        reuse_v: true,
        ck_packing: Packing::KvLive,
        ..Default::default()
    };
    execution.validate_model(&model)?;
    let cond = Condition::new(&st, &model, &g, &cat_condition(&st)?, None)?;
    let rows = cond.layout.rows();
    assert_eq!(rows, 35337);
    let n = rows * HIDDEN;
    let attention = Attention::KitchenSolTiled;
    let free = crate::vram_info().0 as usize;
    let (plan, budget) =
        VideoMemory::attention_plan(&model, rows, attention, free, None, execution)?;
    assert!(plan.ck_packing == Packing::KvLive && plan.tile == 4096 && plan.reuse_v);
    if budget.working_bytes + budget.slot_bytes + 2 * n + VIDEO_RESERVE > free {
        return Err("insufficient idle VRAM for paired block test".into());
    }
    let latent = Latents {
        video: noise(g.video_rows * 96, 0, 12345),
        audio: noise(g.audio_ticks * 64, 1, 12345),
    };
    let mut runner = Denoiser::new(
        &st,
        &model,
        &g,
        &latent,
        rows,
        false,
        BlockCache {
            execution,
            attention,
            plan: Some(plan),
            ..Default::default()
        },
    )?;
    let step = tela_core::video::euler_grid(25, 6., 3.)?[0];
    runner.embed_inputs(
        &cond,
        Timestep {
            video: step.video,
            audio: step.audio,
            audio_scale: step.audio_scale,
        },
    )?;
    let block = VideoBlock::upload_staged(
        &st,
        &model,
        0,
        execution,
        None,
        Some(runner.scratch.stream_temp().0),
    )?;
    let mut output = DeviceBuffer::new(2 * n)?;
    if rope {
        check_qkv(&mut runner, &block, &cond.layout, &mut output, step)?;
    }
    let names = if rope {
        VideoRope::ALL.map(|mode| format!("{mode:?}"))
    } else {
        VideoNorm::ALL.map(|mode| format!("{mode:?}"))
    };
    let mut expected = vec![0u16; n];
    let mut actual = vec![0u16; n];
    let mut counts = Vec::new();
    let timer = Events::<2>::new()?;
    let mut times: [Vec<f64>; 4] = Default::default();
    for pass in 0..=26 {
        let check_routes = pass == 0 || pass == 26;
        let order = if check_routes {
            [0, 1, 2, 3]
        } else {
            balanced_four(pass - 1)
        };
        for i in order {
            let mode = &names[i];
            let s = &mut runner.scratch;
            if rope {
                s.video_rope = VideoRope::ALL[i];
            } else {
                s.video_norm = VideoNorm::ALL[i];
            }
            s.measure_sol_routes = check_routes;
            s.sol_counts = check_routes.then(Vec::new);
            crate::device_copy(&runner.hidden, &mut output, n)?;
            timer.mark(0)?;
            block.forward(&mut output, &cond.layout, s, step.video, step.audio)?;
            timer.mark(1)?;
            timer.finish()?;
            if !check_routes && pass > 5 {
                let ms = timer.ms(0, 1)?;
                if ms <= 0. {
                    return Err(format!("invalid {mode:?} block interval").into());
                }
                times[i].push(ms);
            }
            if check_routes {
                let seen = s.sol_counts.take().ok_or("missing SOL count history")?;
                assert_eq!(seen.len(), HEADS * rows.div_ceil(64));
                if pass == 0 && i == 0 {
                    counts = seen;
                } else if counts != seen {
                    return Err(format!("{mode:?} changed SOL counts at pass {pass}").into());
                }
            }
            if check_routes || pass == 25 {
                output.download(&mut actual)?;
                if pass == 0 && i == 0 {
                    if actual.iter().any(|x| x & 0x7f80 == 0x7f80) {
                        return Err("nonfinite block reference".into());
                    }
                    expected.copy_from_slice(&actual);
                } else if let Some(at) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
                    return Err(format!("{mode:?} pass {pass} differs at BF16 index {at}").into());
                }
            }
        }
    }
    let (allocated, shared) = runner.scratch.video_allocations();
    assert_eq!((allocated, shared), (budget.scratch_bytes, plan.shared));
    let mut record = serde_json::json!({"input":"fl2va-cat-seed12345-step1-block0","shape":[1312,736,120],"padded":g.frames,
        "rows":rows,"width":HIDDEN,"tile":plan.tile,"attention":attention.name(),"gemm":execution.gemm_name(),
        "ck_packing":plan.ck_packing.name(),"reuse_v":plan.reuse_v,"scratch_bytes":allocated,"elements":n,
        "route_counts":counts.len(),"visits":counts.iter().sum::<i32>(),"counts_exact":true,"exact":true,
        "verified_passes":3,"timed_checked":true,"warmup":5,"runs":20,"order":"balanced4"});
    for (name, series) in names.iter().zip(&times) {
        record[name.as_str()] = stats(series);
    }
    if rope {
        record["heads"] = serde_json::json!(HEADS);
        record["dim"] = serde_json::json!(HEAD_DIM);
        record["rot_dim"] = serde_json::json!(crate::dev_block::ROT_DIM);
        record["elements_per_operand"] = serde_json::json!(rows * INNER);
        record["qkv_exact"] = serde_json::json!(true);
        record["normalization"] = serde_json::json!("Copy");
        eprintln!("TPES_CK_ROPE_BLOCK {record}");
    } else {
        eprintln!("TPES_CK_NORM_BLOCK {record}");
    }
    Ok(())
}
