//! Real FL2VA and LightX2V at the first sigma. No Euler updates or media.
use super::*;
use crate::{video_int4::Kernel as Gemm, video_lora::Adapter};

struct Fixture {
    checkpoint: std::path::PathBuf,
    dit: MappedSafeTensors,
    model: VideoDit,
    lora: Arc<Adapter>,
    cond: Condition,
    latent: Latents,
    step: Timestep,
}

fn fixture(g: Geometry) -> TestResult<Fixture> {
    fixture_with(g, CAT, 32, 12345)
}
fn fixture_with(g: Geometry, instruction: &str, tokens: usize, seed: u64) -> TestResult<Fixture> {
    let path = |k| {
        env::var_os(k)
            .map(std::path::PathBuf::from)
            .ok_or("missing LightX2V fixture")
    };
    let checkpoint = path("TELA_VIDEO_DIT")?;
    let dit = MappedSafeTensors::open(&checkpoint)?;
    let model = VideoDit::inspect(&dit)?;
    let lora = Arc::new(Adapter::open(&path("TELA_VIDEO_LORA")?, 1.)?);
    assert_eq!(lora.recipe(), crate::video_lora::Recipe::LightX2V);
    lora.check_base(&checkpoint, &dit, &model)?;
    let tokenizer = BpeTokenizer::from_dir(path("TELA_TOKENIZER")?)?;
    let mut prompt = VisionPrompt::default();
    prompt.text(&tokenizer.encode(instruction));
    assert_eq!(prompt.ids.len(), tokens);
    crate::select_device(0)?;
    if crate::vram_info().0 < 8u64 << 30 {
        return Err("insufficient idle VRAM".into());
    }
    let text = encode_with_adapter(&dit, &prompt, Some(&lora))?;
    assert!(text.iter().all(|v| v.is_finite()) && text.iter().any(|&v| v != 0.));
    let cond = Condition::new(&dit, &model, &g, &text, None)?;
    let latent = Latents {
        video: noise(g.video_rows * 96, 0, seed),
        audio: noise(g.audio_ticks * 64, 1, seed),
    };
    let first = tela_core::video::euler_grid(8, 6., 3.)?[0];
    let step = Timestep {
        video: first.video,
        audio: first.audio,
        audio_scale: first.audio_scale,
    };
    Ok(Fixture {
        checkpoint,
        dit,
        model,
        lora,
        cond,
        latent,
        step,
    })
}

#[test]
#[ignore = "idle gfx1100, TELA_VIDEO_DIT, TELA_VIDEO_LORA, TELA_TEXT_ENCODER, TELA_TOKENIZER"]
fn lightx2v_first_sigma() -> TestResult<()> {
    let g = Geometry::new(128, 128, 5)?;
    let Fixture {
        checkpoint,
        dit,
        model,
        lora,
        cond,
        latent,
        step,
    } = fixture(g)?;
    let rows = cond.layout.rows();
    assert_eq!(rows, 80);
    let attention = Attention::Bf16Wmma;
    let run = |limit: usize| -> TestResult<_> {
        let execution = VideoExecution {
            kernel: Gemm::Rank4x4,
            chunk: Chunk::Fixed(64),
            reuse_v: true,
            pinned: limit != 0,
            ..Default::default()
        }
        .with_adapter_budget(&lora);
        let free = crate::vram_info().0 as usize;
        let (plan, budget) =
            VideoMemory::attention_plan(&model, rows, attention, free, None, execution)?;
        assert!(plan.reuse_v && plan.tile == 64 && budget.slot_bytes == 232 << 20);
        assert!(budget.working_bytes + 3 * budget.slot_bytes + VIDEO_RESERVE < free);
        let cache = BlockCache {
            adapter: Some(lora.clone()),
            limit,
            attention,
            execution,
            plan: Some(plan),
            ..Default::default()
        };
        let mut runner = Denoiser::new(&dit, &model, &g, &latent, rows, false, cache)?;
        runner.preload(&checkpoint)?;
        assert_eq!(runner.cache.blocks.len(), limit);
        assert_eq!(
            runner.scratch.video_allocations(),
            (budget.scratch_bytes, plan.shared)
        );
        runner.predict(&cond, false, step, |_| {})?;
        assert_eq!(
            (runner.cache.hits, runner.cache.loads),
            (limit, BLOCKS - limit)
        );
        let mut hidden = vec![0u16; rows * HIDDEN];
        runner.hidden.download(&mut hidden)?;
        assert!(hidden.iter().all(|x| x & 0x7f80 != 0x7f80));
        let prediction = |b: &DeviceBuffer| -> Result<Vec<u32>> {
            let out = download_finite(b)?;
            assert!(out.iter().any(|&v| v != 0.));
            Ok(out.into_iter().map(f32::to_bits).collect())
        };
        Ok((
            hidden,
            prediction(&runner.video.positive)?,
            prediction(&runner.audio.positive)?,
        ))
    };
    let streamed = run(0)?;
    let pinned = run(2)?;
    assert!(streamed == pinned, "LightX2V preload/streaming mismatch");
    eprintln!("TPES_LIGHTX_FIRST rows={rows} tile=64 hidden={} video={} audio={} preload=2 stream=48 full_stream=50 exact=true",pinned.0.len(),pinned.1.len(),pinned.2.len());
    Ok(())
}

// All four passes start with the same Turbo-refined conditioning. Off removes
// only the four DiT branch calls, so it is a cost control, not a base model
// quality reference. SOL routes are checked within each output family.
#[test]
#[ignore = "idle gfx1100, real FL2VA, LightX2V, INT8 Qwen and tokenizer, resident first block only"]
fn lightx2v_block_cost() -> TestResult<()> {
    use crate::{events::balanced_four, video_lora::BranchKernel as Probe};
    if env::var_os("TELA_BLOCK_TRACE").is_some() || env::var_os("TELA_SYNC_BLOCK").is_some() {
        return Err("disable block tracing and synchronization".into());
    }
    let g = Geometry::new(1312, 736, 120)?;
    let Fixture {
        dit,
        model,
        lora,
        cond,
        latent,
        step,
        ..
    } = fixture(g)?;
    let rows = cond.layout.rows();
    assert_eq!(rows, 35337);
    let n = rows * HIDDEN;
    let attention = Attention::KitchenSolTiled;
    let execution = VideoExecution {
        kernel: Gemm::PanelsQS,
        chunk: Chunk::Fixed(4096),
        reuse_v: true,
        ck_packing: Packing::KvLive,
        ..Default::default()
    }
    .with_adapter_budget(&lora);
    let free = crate::vram_info().0 as usize;
    let (plan, budget) =
        VideoMemory::attention_plan(&model, rows, attention, free, None, execution)?;
    assert!(plan.reuse_v && plan.tile == 4096 && plan.ck_packing == Packing::KvLive);
    if budget.working_bytes + budget.slot_bytes + 2 * n + VIDEO_RESERVE > free {
        return Err("insufficient idle VRAM for LightX2V first block".into());
    }
    let cache = BlockCache {
        execution,
        attention,
        plan: Some(plan),
        ..Default::default()
    };
    let mut runner = Denoiser::new(&dit, &model, &g, &latent, rows, false, cache)?;
    runner.embed_inputs(&cond, step)?;
    let mut block = VideoBlock::upload_staged(
        &dit,
        &model,
        0,
        execution,
        None,
        Some(runner.scratch.stream_temp().0),
    )?;
    block.attach_lora(&lora, 0, execution.lora_kernel)?;
    let mut output = DeviceBuffer::new(n * 2)?;
    let probes = [
        Probe::Ordered,
        Probe::Vector64,
        Probe::Vector128,
        Probe::Off,
    ];
    let mut times: [Vec<f64>; 4] = Default::default();
    let mut counts: [Vec<i32>; 2] = Default::default();
    let mut reference = [vec![0u16; n], vec![0u16; n]];
    let mut actual = vec![0u16; n];
    let timer = Events::<2>::new()?;
    for pass in 0..=26 {
        let audit = pass == 0 || pass == 26;
        for i in if audit {
            [0, 1, 2, 3]
        } else {
            balanced_four(pass - 1)
        } {
            let probe = probes[i];
            block.set_branch_probe(probe)?;
            let group = usize::from(probe == Probe::Off);
            let s = &mut runner.scratch;
            s.measure_sol_routes = audit;
            s.sol_counts = audit.then(Vec::new);
            crate::device_copy(&runner.hidden, &mut output, n)?;
            timer.mark(0)?;
            block.forward(&mut output, &cond.layout, s, step.video, step.audio)?;
            timer.mark(1)?;
            timer.finish()?;
            if (6..=25).contains(&pass) {
                let ms = timer.ms(0, 1)?;
                if ms <= 0. {
                    return Err("invalid LightX2V interval".into());
                }
                times[i].push(ms);
            }
            let capture = pass == 0 && matches!(probe, Probe::Ordered | Probe::Off);
            if audit {
                let seen = s.sol_counts.take().ok_or("missing SOL counts")?;
                assert_eq!(seen.len(), HEADS * rows.div_ceil(64));
                if capture {
                    counts[group] = seen;
                } else if seen != counts[group] {
                    return Err(format!("{probe:?} changed SOL counts").into());
                }
            }
            if audit || pass == 25 {
                output.download(&mut actual)?;
                if capture {
                    if actual.iter().any(|x| x & 0x7f80 == 0x7f80) {
                        return Err("nonfinite first block".into());
                    }
                    reference[group].copy_from_slice(&actual);
                } else if let Some(at) = actual
                    .iter()
                    .zip(&reference[group])
                    .position(|(a, b)| a != b)
                {
                    return Err(format!("{probe:?} pass={pass} mismatch at {at}").into());
                }
            }
        }
    }
    let changed = reference[0]
        .iter()
        .zip(&reference[1])
        .filter(|(a, b)| a != b)
        .count();
    assert!(changed > 0);
    let allocated = runner.scratch.video_allocations();
    assert_eq!(allocated, (budget.scratch_bytes, plan.shared));
    let mut report = serde_json::json!({"input":"lightx2v-fl2va-cat-seed12345-step1-block0","shape":[1312,736,120],"padded":g.frames,
        "rows":rows,"tile":plan.tile,"elements":n,"attention":attention.name(),"gemm":execution.gemm_name(),"ck_packing":plan.ck_packing.name(),
        "reuse_v":plan.reuse_v,"scratch_bytes":allocated.0,"adapter":lora.variant,"strength":lora.strength(),"adapter_block_bytes":lora.block_bytes(),
        "refiner_always_on":true,"branch_changed":changed,"route_counts":counts[0].len(),"visits":counts[0].iter().sum::<i32>(),"off_visits":counts[1].iter().sum::<i32>(),
        "counts_exact":true,"exact":true,"verified_passes":3,"timed_checked":true,"warmup":5,"runs":20,"order":"balanced4"});
    for (probe, samples) in probes.iter().zip(times.iter()) {
        report[format!("{probe:?}")] = stats(samples);
    }
    eprintln!("TPES_LIGHTX_BLOCK {report}");
    Ok(())
}

/// Same first sigma and production weight policy on both sides. Includes
/// input embedding, streamed uploads, 50 blocks and the audio/video heads.
/// The first use of a block may include page faults. Not a render timing.
#[test]
#[ignore = "idle gfx1100, FL2VA v1 LightX2V, INT8 Qwen, first sigma only"]
fn lightx2v_combined_sigma() -> TestResult<()> {
    use crate::{dev_block::VideoRope, video_lora::BranchKernel};
    use std::time::Instant;
    if env::var_os("TELA_BLOCK_TRACE").is_some() || env::var_os("TELA_SYNC_BLOCK").is_some() {
        return Err("disable block tracing and synchronization".into());
    }
    let selected = VideoExecution::from_env()?;
    if selected.kernel != Gemm::PanelsQS
        || selected.rope != VideoRope::Wave
        || selected.lora_kernel != BranchKernel::Vector128
        || selected.chunk != Chunk::Fixed(4096)
        || !selected.pinned
        || !selected.reuse_v
        || selected.ck_packing != Packing::KvLive
    {
        return Err(
            "expected panels-qs, wave, vector128, 4096, pinned, reuse V, CK compact 3".into(),
        );
    }
    let g = Geometry::new(1312, 736, 120)?;
    let Fixture {
        checkpoint,
        dit,
        model,
        lora,
        cond,
        latent,
        step,
    } = fixture(g)?;
    let rows = cond.layout.rows();
    assert_eq!(rows, 35337);
    let attention = Attention::KitchenSolTiled;
    let selected = selected.with_adapter_budget(&lora);
    let base = VideoExecution {
        rope: VideoRope::Split,
        lora_kernel: BranchKernel::Ordered,
        ..selected
    };
    let run = |execution: VideoExecution| -> TestResult<_> {
        let free = crate::vram_info().0 as usize;
        let (plan, budget) =
            VideoMemory::attention_plan(&model, rows, attention, free, None, execution)?;
        assert!(
            plan.reuse_v
                && plan.tile == 4096
                && plan.ck_packing == Packing::KvLive
                && budget.slot_bytes == 232 << 20
        );
        if budget.working_bytes + 3 * budget.slot_bytes + VIDEO_RESERVE > free {
            return Err("insufficient free VRAM for paired first sigma".into());
        }
        // A fixed prefix bounds memory and keeps the two halves comparable.
        let cache = BlockCache {
            limit: 2,
            attention,
            execution,
            plan: Some(plan),
            adapter: Some(lora.clone()),
            ..Default::default()
        };
        let mut runner = Denoiser::new(&dit, &model, &g, &latent, rows, false, cache)?;
        runner.preload(&checkpoint)?;
        assert_eq!(runner.cache.blocks.len(), 2);
        assert_eq!(runner.scratch.video_rope, execution.rope);
        let allocated = runner.scratch.video_allocations();
        assert_eq!(allocated, (budget.scratch_bytes, plan.shared));
        crate::try_device_wait()?;
        let start = Instant::now();
        runner.predict(&cond, false, step, |_| {})?;
        crate::try_device_wait()?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        assert_eq!((runner.cache.hits, runner.cache.loads), (2, 48));
        let mut hidden = vec![0u16; rows * HIDDEN];
        runner.hidden.download(&mut hidden)?;
        assert!(hidden.iter().all(|x| x & 0x7f80 != 0x7f80));
        let prediction = |b: &DeviceBuffer| -> Result<Vec<u32>> {
            let values = download_finite(b)?;
            assert!(values.iter().any(|&v| v != 0.));
            Ok(values.into_iter().map(f32::to_bits).collect())
        };
        let video = prediction(&runner.video.positive)?;
        let audio = prediction(&runner.audio.positive)?;
        assert_eq!((video.len(), audio.len()), (3349536, 13248));
        Ok((hidden, video, audio, ms, allocated.0))
    };
    let a = run(base)?;
    let b = run(selected)?;
    assert_eq!(a.4, b.4);
    assert!(a.0 == b.0, "50-layer hidden state mismatch");
    assert!(a.1 == b.1, "video prediction mismatch");
    assert!(a.2 == b.2, "audio prediction mismatch");
    eprintln!("TPES_LIGHTX_SIGMA rows={rows} tile=4096 blocks=50 preload=2 stream=48 hidden={} video={} audio={} scratch_bytes={} ordered_split_ms={:.3} vector128_wave_ms={:.3} exact=true",a.0.len(),a.1.len(),a.2.len(),a.4,a.3,b.3);
    Ok(())
}

/// Compare both kernels on the same resident weights, advancing one shared
/// trajectory only after the two outputs match. AB/BA across successive
/// layers separates the calculation from checkpoint reads and first touch.
#[test]
#[ignore = "idle gfx1100, FL2VA v1 LightX2V, INT8 Qwen, paired first-sigma blocks"]
fn lightx2v_paired_layers() -> TestResult<()> {
    use crate::{dev_block::VideoRope, video_lora::BranchKernel};
    if env::var_os("TELA_BLOCK_TRACE").is_some() || env::var_os("TELA_SYNC_BLOCK").is_some() {
        return Err("disable block tracing and synchronization".into());
    }
    let g = Geometry::new(1312, 736, 120)?;
    let Fixture {
        dit,
        model,
        lora,
        cond,
        latent,
        step,
        ..
    } = fixture(g)?;
    let rows = cond.layout.rows();
    assert_eq!(rows, 35337);
    let n = rows * HIDDEN;
    let attention = Attention::KitchenSolTiled;
    let execution = VideoExecution {
        kernel: Gemm::PanelsQS,
        chunk: Chunk::Fixed(4096),
        reuse_v: true,
        ck_packing: Packing::KvLive,
        ..Default::default()
    }
    .with_adapter_budget(&lora);
    let free = crate::vram_info().0 as usize;
    let (plan, budget) =
        VideoMemory::attention_plan(&model, rows, attention, free, None, execution)?;
    assert!(plan.reuse_v && plan.tile == 4096 && plan.ck_packing == Packing::KvLive);
    if budget.working_bytes + budget.slot_bytes + 4 * n + VIDEO_RESERVE > free {
        return Err("insufficient idle VRAM for paired layers".into());
    }
    let cache = BlockCache {
        execution,
        attention,
        plan: Some(plan),
        ..Default::default()
    };
    let mut runner = Denoiser::new(&dit, &model, &g, &latent, rows, false, cache)?;
    runner.embed_inputs(&cond, step)?;
    let mut outputs = [DeviceBuffer::new(2 * n)?, DeviceBuffer::new(2 * n)?];
    let mut a = vec![0u16; n];
    let mut b = vec![0u16; n];
    let mut samples = [Vec::with_capacity(BLOCKS), Vec::with_capacity(BLOCKS)];
    let timer = Events::<2>::new()?;
    let variants = [
        (BranchKernel::Ordered, VideoRope::Split),
        (BranchKernel::Vector128, VideoRope::Wave),
    ];
    for layer in 0..BLOCKS {
        let mut block = VideoBlock::upload_staged(
            &dit,
            &model,
            layer,
            execution,
            None,
            Some(runner.scratch.stream_temp().0),
        )?;
        block.attach_lora(&lora, layer, execution.lora_kernel)?;
        // Warm both implementations on the same first-layer input. Every
        // measured layer gets a fresh copy regardless of its slot or order.
        let order = if layer == 0 {
            &[1, 0, 0, 1][..]
        } else if layer % 2 == 0 {
            &[0, 1][..]
        } else {
            &[1, 0][..]
        };
        for (slot, &i) in order.iter().enumerate() {
            let (branch, rope) = variants[i];
            block.set_branch_probe(branch)?;
            runner.scratch.video_rope = rope;
            crate::device_copy(&runner.hidden, &mut outputs[i], n)?;
            timer.mark(0)?;
            block.forward(
                &mut outputs[i],
                &cond.layout,
                &mut runner.scratch,
                step.video,
                step.audio,
            )?;
            timer.mark(1)?;
            timer.finish()?;
            if slot + 2 >= order.len() {
                let ms = timer.ms(0, 1)?;
                if ms <= 0. {
                    return Err("invalid paired layer time".into());
                }
                samples[i].push(ms);
            }
        }
        outputs[0].download(&mut a)?;
        outputs[1].download(&mut b)?;
        if let Some(at) = a
            .iter()
            .zip(&b)
            .position(|(&x, &y)| x != y || x & 0x7f80 == 0x7f80)
        {
            return Err(format!(
                "layer={layer} BF16 index={at} ordered={:04x} vector={:04x}",
                a[at], b[at]
            )
            .into());
        }
        std::mem::swap(&mut runner.hidden, &mut outputs[0]);
    }
    assert!(samples.iter().all(|s| s.len() == BLOCKS));
    assert_eq!(
        runner.scratch.video_allocations(),
        (budget.scratch_bytes, plan.shared)
    );
    let report = serde_json::json!({"input":"lightx2v-fl2va-cat-seed12345-step1","shape":[1312,736,120],"padded":g.frames,"rows":rows,"tile":plan.tile,
        "elements_per_layer":n,"layers":BLOCKS,"order":"even-ordered-first","warmup_pairs":1,"exact":true,"shared_weights":true,
        "adapter":lora.variant,"strength":lora.strength(),"attention":attention.name(),"gemm":execution.gemm_name(),"ck_packing":plan.ck_packing.name(),
        "scratch_bytes":budget.scratch_bytes,"reuse_v":plan.reuse_v,"ordered_split_ms":samples[0],"vector128_wave_ms":samples[1]});
    eprintln!("TPES_LIGHTX_LAYERS {report}");
    Ok(())
}

/// Two real FL2VA layers, no Qwen or media. Isolate upload/allocation
/// wall time from compute and verify each block on fixed BF16 inputs.
#[test]
#[ignore = "idle gfx1100, TELA_VIDEO_DIT and TELA_VIDEO_LORA, two blocks only"]
fn lightx2v_transfer() -> TestResult<()> {
    use crate::{measure::Scope, video_lora::BranchKernel};
    use std::time::Instant;
    let file = |k| {
        env::var_os(k)
            .map(std::path::PathBuf::from)
            .ok_or("missing adapter transfer fixture")
    };
    let checkpoint = file("TELA_VIDEO_DIT")?;
    let dit = MappedSafeTensors::open(&checkpoint)?;
    let model = VideoDit::inspect(&dit)?;
    let adapter = Arc::new(Adapter::open(&file("TELA_VIDEO_LORA")?, 1.)?);
    assert_eq!(adapter.recipe(), crate::video_lora::Recipe::LightX2V);
    adapter.check_base(&checkpoint, &dit, &model)?;
    adapter.check_packed()?;
    crate::select_device(0)?;
    let g = Geometry::new(128, 128, 5)?;
    let layout = JointLayout::new(&dit, &model, &g, 32)?;
    let rows = layout.rows();
    assert_eq!(rows, 80);
    let attention = Attention::Bf16Wmma;
    let execution = VideoExecution {
        kernel: Gemm::Rank4x4,
        chunk: Chunk::Fixed(64),
        lora_kernel: BranchKernel::Vector128,
        reuse_v: true,
        pinned: true,
        ..Default::default()
    }
    .with_adapter_budget(&adapter);
    let free = crate::vram_info().0 as usize;
    let (plan, budget) =
        VideoMemory::attention_plan(&model, rows, attention, free, None, execution)?;
    if free < budget.working_bytes + 3 * budget.slot_bytes + VIDEO_RESERVE {
        return Err("insufficient idle VRAM for upload probe".into());
    }
    let latent = Latents {
        video: noise(g.video_rows * 96, 0, 12345),
        audio: noise(g.audio_ticks * 64, 1, 12345),
    };
    let cache = BlockCache {
        execution,
        attention,
        adapter: Some(adapter.clone()),
        limit: 2,
        plan: Some(plan),
        ..Default::default()
    };
    let mut runner = Denoiser::new(&dit, &model, &g, &latent, rows, false, cache)?;
    let input = DeviceBuffer::upload(
        &noise(rows * HIDDEN, 0, 12345)
            .into_iter()
            .map(bits)
            .collect::<Vec<_>>(),
    )?;
    let mut expected = [Vec::new(), Vec::new()];
    let mut actual = vec![0u16; rows * HIDDEN];
    let mut results = serde_json::json!({"layers":2,"rows":rows,"elements":rows*HIDDEN*2,"warmup":2,"runs":10,"order":"AB/BA","adapter_bytes":2*adapter.block_bytes(),"exact":true});
    for pinned in [false, true] {
        let mut wall: [Vec<f64>; 2] = Default::default();
        let mut copies = [0; 2];
        let mut bytes = [0; 2];
        for rep in 0..12 {
            for j in [rep % 2, 1 - rep % 2] {
                runner.cache.execution.lora_packed = j == 1;
                runner.cache.execution.pinned = pinned;
                runner.cache.blocks.clear();
                crate::try_device_wait()?;
                let scope = Scope::start();
                let before = Instant::now();
                if pinned {
                    runner.preload(&checkpoint)?;
                } else {
                    for i in 0..2 {
                        let block = runner.load_block(i)?;
                        runner.cache.blocks.push(block);
                    }
                }
                crate::try_device_wait()?;
                let ms = before.elapsed().as_secs_f64() * 1e3;
                let measured = scope.snapshot();
                drop(scope);
                assert_eq!(runner.cache.blocks.len(), 2);
                if rep == 0 {
                    copies[j] = measured.h2d_calls;
                    bytes[j] = measured.h2d;
                }
                assert_eq!((measured.h2d_calls, measured.h2d), (copies[j], bytes[j]));
                if rep >= 2 {
                    wall[j].push(ms);
                }
                if rep == 0 || rep == 11 {
                    for (i, block) in runner.cache.blocks.iter().enumerate() {
                        crate::device_copy(&input, &mut runner.hidden, rows * HIDDEN)?;
                        block.forward(&mut runner.hidden, &layout, &mut runner.scratch, 1., 1.)?;
                        runner.hidden.download(&mut actual)?;
                        if expected[i].is_empty() {
                            assert!(actual.iter().all(|x| x & 0x7f80 != 0x7f80));
                            expected[i] = actual.clone();
                        } else if let Some(at) =
                            actual.iter().zip(&expected[i]).position(|(a, b)| a != b)
                        {
                            return Err(format!(
                                "transfer mismatch pinned={pinned} mode={j} layer={i} index={at}"
                            )
                            .into());
                        }
                    }
                }
            }
        }
        assert_eq!(copies[0], copies[1] + 14);
        assert_eq!(bytes[0], bytes[1]);
        assert!(bytes[0] > 2 * adapter.block_bytes() as u64);
        results[if pinned { "preload" } else { "on_demand" }] = serde_json::json!({"h2d_calls":copies,"h2d_bytes":bytes[0],"separate_ms":wall[0],"block_ms":wall[1]});
    }
    eprintln!("TPES_LIGHTX_TRANSFER {results}");
    Ok(())
}

pub(super) fn glass_instruction() -> TestResult<String> {
    use sha2::{Digest, Sha256};
    for k in [
        "TELA_BLOCK_TRACE",
        "TELA_SYNC_BLOCK",
        "TELA_VIDEO_GPU_EVENTS",
    ] {
        if env::var_os(k).is_some() {
            return Err(format!("unset {k} for paired blocks").into());
        }
    }
    let file = env::var_os("TELA_GLASS_PROMPT").ok_or("missing original glass file")?;
    let raw = std::fs::read_to_string(file)?;
    if raw.len() != 603
        || !Sha256::digest(raw.as_bytes())
            .starts_with(&[0xce, 0xf1, 0x74, 0x67, 0xa6, 0x66, 0x28, 0xac])
    {
        return Err("unexpected glass file size or digest prefix".into());
    }
    let text = raw
        .trim_start_matches('\u{feff}')
        .trim_end_matches(['\n', '\r']);
    Ok(text.to_owned())
}
fn glass_fixture() -> TestResult<(Geometry, Fixture)> {
    let text = glass_instruction()?;
    let g = Geometry::new(1312, 736, 120)?;
    let fixture = fixture_with(g, &text, 132, 435040828)?;
    assert_eq!(fixture.lora.variant, crate::video_lora::LIGHTX_NAMES[0]);
    assert_eq!(fixture.cond.layout.rows(), 35437);
    Ok((g, fixture))
}

/// First block only. Same real condition, noise, packed factors and reset
/// input for all four paths. No media, model changes or per-launch waits.
#[test]
#[ignore = "idle gfx1100, original TELA_GLASS_PROMPT and LightX2V fixture"]
fn glass_block_pair() -> TestResult<()> {
    use crate::{
        events::balanced_four,
        video_lora::BranchKernel,
        video_timing::{Capture, Layer},
    };
    let (g, fixture) = glass_fixture()?;
    let Fixture {
        dit,
        model,
        lora,
        cond,
        latent,
        step,
        ..
    } = fixture;
    let rows = cond.layout.rows();
    let n = rows * HIDDEN;
    let attention = Attention::KitchenSolTiled;
    let execution = VideoExecution::default()
        .accelerated()?
        .with_adapter_budget(&lora);
    execution.validate_model(&model)?;
    execution.validate_adapter(&lora)?;
    let free = crate::vram_info().0 as usize;
    let (plan, budget) =
        VideoMemory::attention_plan(&model, rows, attention, free, None, execution)?;
    assert!(plan.reuse_v && plan.tile == 4096 && plan.ck_packing == Packing::KvLive);
    if budget.working_bytes + budget.slot_bytes + 2 * n + VIDEO_RESERVE > free {
        return Err("insufficient VRAM for paired blocks".into());
    }
    let cache = BlockCache {
        execution,
        attention,
        plan: Some(plan),
        adapter: Some(lora),
        ..Default::default()
    };
    let mut runner = Denoiser::new(&dit, &model, &g, &latent, rows, false, cache)?;
    runner.embed_inputs(&cond, step)?;
    let mut block = runner.load_block(0)?;
    let mut y = DeviceBuffer::new(2 * n)?;
    let mut reference = vec![0u16; n];
    let mut actual = vec![0u16; n];
    let timer = Events::<2>::new()?;
    let mut events: [Vec<f64>; 4] = Default::default();
    let mut wall: [Vec<f64>; 4] = Default::default();
    // Compare prior WMMA, local fence alone, local+compact and the cost
    // of dense profiling on local. Only the last case records 74 pairs.
    for rep in 0..16 {
        for i in balanced_four(rep) {
            block.set_branch_probe(if i == 0 {
                BranchKernel::WmmaBf16
            } else {
                BranchKernel::WmmaLocal
            })?;
            block.compact_probe(i == 2);
            crate::device_copy(&runner.hidden, &mut y, n)?;
            let capture = (i == 3).then(|| Capture::create(rows, plan.tile, true));
            assert_eq!(capture.as_ref().is_some_and(Capture::active), i == 3);
            crate::try_device_wait()?;
            let start = std::time::Instant::now();
            timer.mark(0)?;
            let layer = Layer::enter(0, false);
            block.forward(
                &mut y,
                &cond.layout,
                &mut runner.scratch,
                step.video,
                step.audio,
            )?;
            drop(layer);
            timer.mark(1)?;
            timer.finish()?;
            let elapsed = start.elapsed().as_secs_f64() * 1e3;
            let ms = timer.ms(0, 1)?;
            assert!(
                ms > 0. && ms <= elapsed * 1.02 + 0.1,
                "event {ms} wall {elapsed}"
            );
            if rep >= 4 {
                events[i].push(ms);
                wall[i].push(elapsed);
            }
            if let Some(capture) = capture {
                capture.audit_first_layer()?;
            }
            if rep == 0 || rep == 15 {
                y.download(&mut actual)?;
                if rep == 0 && i == 0 {
                    assert!(
                        actual.iter().all(|v| v & 0x7f80 != 0x7f80)
                            && actual.iter().any(|v| v & 0x7fff != 0)
                    );
                    reference.copy_from_slice(&actual);
                } else if let Some(idx) = actual.iter().zip(&reference).position(|(a, b)| a != b) {
                    return Err(format!("glass block changed at {idx} mode {i} pass {rep}").into());
                }
            }
        }
    }
    let wins = |a: usize, b: usize| wall[a].iter().zip(&wall[b]).filter(|(x, y)| x < y).count();
    eprintln!(
        "TPES_GLASS_BLOCK {}",
        serde_json::json!({"order":["wmma","local","local_compact","local_events"],"rows":rows,"elements":n,"warmup":4,"runs":12,"event_ms":events.each_ref().map(|v|stats(v)),"wall_ms":wall.each_ref().map(|v|stats(v)),"compact_beats_local":wins(2,1),"compact_beats_original":wins(2,0),"exact":true})
    );
    Ok(())
}

// Test the post-preload headroom, never overriding an explicit memory cap.
// The original 512 MiB catch-all was for allocations not yet made. Require
// both a conservative bound from the initial snapshot and a fresh driver
// reading, with 64 MiB extra in addition to the unchanged 2 GiB reserve.
const EXTRA: usize = 64 << 20;
fn tail_fits(
    budget: &VideoMemory,
    initial: usize,
    live: usize,
    prefix: usize,
    limit: Option<usize>,
) -> bool {
    if limit.is_some() || !(BLOCKS - 3..=BLOCKS - 2).contains(&prefix) {
        return false;
    }
    let remaining = (BLOCKS - prefix) * budget.slot_bytes;
    let fixed = budget.working_bytes.saturating_sub(512 << 20);
    live >= VIDEO_RESERVE + EXTRA + remaining
        && initial >= VIDEO_RESERVE + EXTRA + fixed + BLOCKS * budget.slot_bytes
}
#[test]
fn tail_residency_preserves_reserve_and_caps() {
    let b = VideoMemory::planned(232 << 20, VideoPlan::new(35437, 4096).unwrap());
    let required = b.free_for_full_residency - (512 << 20) + EXTRA;
    for prefix in [47, 48] {
        let live = VIDEO_RESERVE + EXTRA + (50 - prefix) * b.slot_bytes;
        assert!(tail_fits(&b, required, live, prefix, None));
        assert!(!tail_fits(&b, required - 1, live, prefix, None));
        assert!(!tail_fits(&b, required, live - 1, prefix, None));
        assert!(!tail_fits(&b, required, live, prefix, Some(required)));
        assert!(!tail_fits(&b, required, 0, prefix, None));
    }
    for prefix in [0, 46, 49, 50] {
        assert!(!tail_fits(&b, usize::MAX, usize::MAX, prefix, None));
    }
}

struct TailAudit<'a> {
    runner: Denoiser<'a>,
    initial: usize,
    budget: VideoMemory,
    _invalid: DeviceBuffer,
}
fn free() -> usize {
    crate::vram_info().0 as usize
}
fn preloaded_glass<'a>(g: &Geometry, fixture: &'a Fixture) -> TestResult<TailAudit<'a>> {
    use std::time::Instant;
    let Fixture {
        dit,
        model,
        lora,
        cond,
        checkpoint,
        latent,
        ..
    } = fixture;
    let rows = cond.layout.rows();
    let attention = Attention::KitchenSolTiled;
    let execution = VideoExecution::default()
        .accelerated()?
        .with_adapter_budget(lora);
    execution.validate_model(model)?;
    execution.validate_adapter(lora)?;
    let initial = free();
    let (plan, budget) =
        VideoMemory::attention_plan(model, rows, attention, initial, None, execution)?;
    let planned = budget
        .resident_blocks(initial, None)
        .ok_or("missing video budget")?;
    if planned < 47 {
        return Err(format!("only {planned} retained slots, skip tail test").into());
    }
    let prefix = 47;
    let cache = BlockCache {
        execution,
        attention,
        limit: prefix,
        adapter: Some(lora.clone()),
        plan: Some(plan),
        ..Default::default()
    };
    let mut runner = Denoiser::new(dit, model, g, latent, rows, false, cache)?;
    runner.scratch.video_mods = Some(crate::dev_block::BlockModulation::video()?);
    let invalid = DeviceBuffer::upload(&[0u32])?;
    crate::try_device_wait()?;
    let before = free();
    if before < VIDEO_RESERVE + EXTRA + (prefix + 1) * budget.slot_bytes {
        return Err("insufficient VRAM before preload".into());
    }
    let start = Instant::now();
    runner.preload(checkpoint)?;
    crate::try_device_wait()?;
    let preload_ms = start.elapsed().as_secs_f64() * 1000.;
    assert_eq!(runner.cache.blocks.len(), prefix);
    let live = free();
    eprintln!(
        "TPES_GLASS_TAIL_BUDGET {}",
        serde_json::json!({"rows":rows,"planned":planned,"initial":initial,"before_preload":before,"after_preload":live,"working":budget.working_bytes,"slot":budget.slot_bytes,"reserve":VIDEO_RESERVE,"extra":EXTRA,"prefix":prefix,"preload_ms":preload_ms,"fits":tail_fits(&budget,initial,live,prefix,None)})
    );
    Ok(TailAudit {
        runner,
        initial,
        budget,
        _invalid: invalid,
    })
}

/// Tail weights applied separately to the *same* freshly embedded glass
/// input. Not a real step trajectory. No extra full hidden buffer on GPU.
#[test]
#[ignore = "idle gfx1100 16GiB, original TELA_GLASS_PROMPT, 47+3 preload audit"]
fn glass_tail_residency() -> TestResult<()> {
    use sha2::{Digest, Sha256};
    use std::time::Instant;
    let (g, fixture) = glass_fixture()?;
    let TailAudit {
        mut runner,
        initial,
        budget,
        _invalid,
    } = preloaded_glass(&g, &fixture)?;
    let Fixture { cond, step, .. } = &fixture;
    let rows = cond.layout.rows();
    let prefix = runner.cache.blocks.len();
    let mut expected = [None; 3];
    let mut out = vec![0u16; rows * HIDDEN];
    let mut observations = Vec::new();
    let mut final_live = 0;
    // Stream first, then preload once for repeated calls, then release the
    // extra slots and repeat the stream control. Cold loads are separate.
    for phase in ["cold", "stream", "resident", "stream_after"] {
        let resident = phase == "resident";
        if resident {
            let available = free();
            if !tail_fits(&budget, initial, available, prefix, None) {
                eprintln!("TPES_GLASS_TAIL_SKIPPED live={available} insufficient headroom");
                break;
            }
            let start = Instant::now();
            for layer in prefix..BLOCKS {
                if free() < VIDEO_RESERVE + EXTRA + (BLOCKS - layer) * budget.slot_bytes {
                    return Err("headroom dropped before tail upload".into());
                }
                let block = runner.load_block(layer)?;
                runner.cache.blocks.push(block);
            }
            crate::try_device_wait()?;
            let ms = start.elapsed().as_secs_f64() * 1000.;
            final_live = free();
            eprintln!("TPES_GLASS_TAIL_PROMOTE elapsed_ms={ms} live={final_live}");
            if final_live < VIDEO_RESERVE + EXTRA {
                return Err("headroom dropped after tail upload".into());
            }
        }
        for rep in 0..if resident {
            4
        } else if phase == "cold" {
            1
        } else {
            2
        } {
            for index in prefix..BLOCKS {
                runner.embed_inputs(cond, *step)?;
                crate::try_device_wait()?;
                let room = free();
                if room < VIDEO_RESERVE + if resident { 0 } else { budget.slot_bytes } {
                    return Err("low VRAM at tail boundary".into());
                }
                let clock = Instant::now();
                let streamed = if resident {
                    None
                } else {
                    let b = runner.load_block(index)?;
                    crate::try_device_wait()?;
                    Some(b)
                };
                let layer = streamed
                    .as_ref()
                    .unwrap_or_else(|| &runner.cache.blocks[index]);
                let loaded = Instant::now();
                layer.forward(
                    &mut runner.hidden,
                    &cond.layout,
                    &mut runner.scratch,
                    step.video,
                    step.audio,
                )?;
                crate::try_device_wait()?;
                let done = Instant::now();
                drop(streamed);
                let end = Instant::now();
                let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1000.;
                observations.push(serde_json::json!([
                    phase,
                    rep,
                    index,
                    ms(clock, loaded),
                    ms(loaded, done),
                    ms(done, end),
                    ms(clock, end)
                ]));
                runner.hidden.download(&mut out)?;
                assert!(
                    out.iter().all(|v| v & 0x7f80 != 0x7f80) && out.iter().any(|v| v & 0x7fff != 0)
                );
                let digest: [u8; 32] = Sha256::digest(bytemuck::cast_slice(&out)).into();
                let previous = expected[index - prefix].get_or_insert(digest);
                assert_eq!(
                    *previous, digest,
                    "stream / resident output differs layer {index}"
                );
            }
        }
        runner.cache.blocks.truncate(prefix);
    }
    eprintln!(
        "TPES_GLASS_TAIL {}",
        serde_json::json!({"resident_live":final_live,"exact":true,"promoted":final_live!=0,"columns":["phase","rep","layer","load_ms","forward_ms","release_ms","wall_ms"],"samples":observations})
    );
    Ok(())
}

/// Keep the same allocations for block 0 and block 49 while shedding the
/// middle blocks. One extra transient block 49 controls for placement and
/// first use. All three forwards see the same live weight count and input.
#[test]
#[ignore = "idle gfx1100 16GiB, TELA_GLASS_PROMPT, simultaneous WDDM counters recommended"]
fn glass_pressure_ladder() -> TestResult<()> {
    use sha2::{Digest, Sha256};
    use std::time::Instant;
    let (g, fixture) = glass_fixture()?;
    let TailAudit {
        mut runner,
        budget,
        _invalid,
        ..
    } = preloaded_glass(&g, &fixture)?;
    let cond = &fixture.cond;
    let step = fixture.step;
    let check = || -> TestResult<()> {
        if free() < VIDEO_RESERVE + EXTRA + budget.slot_bytes {
            return Err("insufficient room for pressure control".into());
        }
        Ok(())
    };
    check()?;
    let fixed = runner.load_block(49)?;
    crate::try_device_wait()?;
    let mut expected = [None; 2];
    let mut out = vec![0u16; cond.layout.rows() * HIDDEN];
    for prefix in [46, 44, 40, 1] {
        runner.cache.blocks.truncate(prefix);
        assert_eq!(runner.cache.blocks.len(), prefix);
        for rep in 0..3 {
            check()?;
            let clock = Instant::now();
            let fresh = runner.load_block(49)?;
            crate::try_device_wait()?;
            let load = clock.elapsed().as_secs_f64() * 1e3;
            let live = free();
            if live < VIDEO_RESERVE + EXTRA {
                return Err("low VRAM at pressure boundary".into());
            }
            let mut times = [0.; 3];
            for j in 0..3 {
                let i = (j + rep) % 3;
                runner.embed_inputs(cond, step)?;
                crate::try_device_wait()?;
                let block = [&runner.cache.blocks[0], &fixed, &fresh][i];
                let start = Instant::now();
                block.forward(
                    &mut runner.hidden,
                    &cond.layout,
                    &mut runner.scratch,
                    step.video,
                    step.audio,
                )?;
                crate::try_device_wait()?;
                times[i] = start.elapsed().as_secs_f64() * 1000.;
                runner.hidden.download(&mut out)?;
                assert!(
                    out.iter().all(|v| v & 0x7f80 != 0x7f80) && out.iter().any(|v| v & 0x7fff != 0)
                );
                let digest: [u8; 32] = Sha256::digest(bytemuck::cast_slice(&out)).into();
                assert_eq!(
                    *expected[usize::from(i != 0)].get_or_insert(digest),
                    digest,
                    "changed block {i} prefix {prefix}"
                );
            }
            eprintln!(
                "TPES_GLASS_PRESSURE {}",
                serde_json::json!({"blocks":prefix+2,"rep":rep,"live_bytes":live,"load_ms":load,"order":["fixed0","fixed49","fresh49"],"wall_ms":times,"exact":true})
            );
        }
    }
    Ok(())
}

// Hold the same total layer count in both cases: a reusable slot allocated
// before the prefix, and a temporary allocation after the prefix. The same
// slot cycles through distinct sets of weights in multiple orders.
#[test]
#[ignore = "idle gfx1100 16GiB, glass input and 46+2 live weight sets"]
fn glass_stream_slot_pair() -> TestResult<()> {
    use crate::measure::Scope;
    use sha2::{Digest, Sha256};
    use std::time::Instant;
    let (g, fixture) = glass_fixture()?;
    let Fixture {
        dit,
        model,
        lora,
        cond,
        latent,
        step,
        checkpoint,
    } = &fixture;
    let rows = cond.layout.rows();
    let execution = VideoExecution::default()
        .accelerated()?
        .with_adapter_budget(lora);
    execution.validate_model(model)?;
    execution.validate_adapter(lora)?;
    let attention = Attention::KitchenSolTiled;
    let initial = free();
    let (plan, budget) =
        VideoMemory::attention_plan(model, rows, attention, initial, None, execution)?;
    if budget.resident_blocks(initial, None).is_none_or(|n| n < 47) {
        return Err("insufficient room for slot test".into());
    }
    let cache = BlockCache {
        execution,
        attention,
        plan: Some(plan),
        limit: 46,
        adapter: Some(lora.clone()),
        ..Default::default()
    };
    let mut runner = Denoiser::new(dit, model, &g, latent, rows, false, cache)?;
    runner.scratch.video_mods = Some(crate::dev_block::BlockModulation::video()?);
    if free() < VIDEO_RESERVE + EXTRA + 48 * budget.slot_bytes {
        return Err("insufficient live memory for slot comparison".into());
    }
    let mut slot = runner.load_block(49)?;
    runner.preload(checkpoint)?;
    assert_eq!(runner.cache.blocks.len(), 46);
    let mut data = vec![0u16; rows * HIDDEN];
    let mut expected = [None; 3];
    let millis = |a: Instant| a.elapsed().as_secs_f64() * 1e3;
    let mut samples = Vec::new();
    for prefix in [46, 40] {
        runner.cache.blocks.truncate(prefix);
        for rep in 0..4 {
            for id in 0..3 {
                let index = 47 + (id + rep / 2) % 3;
                if free() < VIDEO_RESERVE + EXTRA + budget.slot_bytes {
                    return Err("insufficient remaining slot memory".into());
                }
                // Counterbalance page-cache order independently of compute order.
                let mut fresh = None;
                let mut load = [0.; 2];
                let mut metrics = [crate::measure::Counters::default(); 2];
                for i in [rep / 2, 1 - rep / 2] {
                    let scope = Scope::start();
                    let start = Instant::now();
                    if i == 0 {
                        fresh = Some(runner.load_block(index)?);
                    } else {
                        slot = slot.refill_fast(
                            dit,
                            model,
                            index,
                            Some(lora),
                            runner.scratch.stream_temp().0,
                        )?;
                    }
                    crate::try_device_wait()?;
                    load[i] = millis(start);
                    metrics[i] = scope.snapshot();
                }
                let fresh = fresh.ok_or("missing fresh control")?;
                let [a, b] = metrics;
                assert_eq!([a.device_alloc_calls, b.device_alloc_calls], [27, 0]);
                assert_eq!(a.h2d_calls, 27);
                assert_eq!((a.h2d, a.h2d_calls), (b.h2d, b.h2d_calls));
                let [fresh_ms, refill_ms] = load;
                let live = free();
                if live < VIDEO_RESERVE + EXTRA {
                    return Err("slot comparison exceeded available memory".into());
                }
                let mut wall = [0.; 2];
                for i in [rep % 2, 1 - rep % 2] {
                    runner.embed_inputs(cond, *step)?;
                    crate::try_device_wait()?;
                    let block = [&fresh, &slot][i];
                    let start = Instant::now();
                    block.forward(
                        &mut runner.hidden,
                        &cond.layout,
                        &mut runner.scratch,
                        step.video,
                        step.audio,
                    )?;
                    crate::try_device_wait()?;
                    wall[i] = millis(start);
                    runner.hidden.download(&mut data)?;
                    assert!(
                        data.iter().all(|v| v & 0x7f80 != 0x7f80)
                            && data.iter().any(|v| v & 0x7fff != 0)
                    );
                    let digest: [u8; 32] = Sha256::digest(bytemuck::cast_slice(&data)).into();
                    assert_eq!(
                        *expected[index - 47].get_or_insert(digest),
                        digest,
                        "changed block {index} rep {rep} mode {i}"
                    );
                }
                samples.push(serde_json::json!([
                    prefix + 2,
                    rep,
                    index,
                    live,
                    fresh_ms,
                    refill_ms,
                    wall[0],
                    wall[1],
                    a.h2d
                ]));
            }
        }
    }
    eprintln!(
        "TPES_GLASS_SLOT {}",
        serde_json::json!({"exact":true,"allocations":[27,0],"columns":["active","rep","index","free","new_load","reuse_load","new_compute","reuse_compute","h2d_bytes"],"samples":samples})
    );
    Ok(())
}

/// Matched first sigma only. Real 50-layer trajectories from the exact same
/// condition and noise. No Euler update or encoding of output media.
#[test]
#[ignore = "idle gfx1100 16GiB, glass pressure pair, two first-sigma evaluations"]
fn glass_first_sigma_pressure_pair() -> TestResult<()> {
    use crate::measure::Scope;
    use sha2::{Digest, Sha256};
    use std::time::Instant;
    let (g, fixture) = glass_fixture()?;
    let Fixture {
        dit,
        model,
        lora,
        cond,
        latent,
        step,
        checkpoint,
    } = &fixture;
    let rows = cond.layout.rows();
    let attention = Attention::KitchenSolTiled;
    let execution = VideoExecution::default()
        .accelerated()?
        .with_adapter_budget(lora);
    execution.validate_model(model)?;
    execution.validate_adapter(lora)?;
    let initial = free();
    let (plan, budget) =
        VideoMemory::attention_plan(model, rows, attention, initial, None, execution)?;
    let old = budget
        .resident_blocks(initial, None)
        .ok_or("missing budget")?;
    let new = budget
        .windows_fast_prefix(
            model,
            initial,
            crate::vram_info().1 as usize,
            None,
            execution,
        )
        .ok_or("no 16GiB pressure candidate")?;
    assert_eq!((old, new), (47, 41));
    let run = |limit: usize, reuse: bool| -> TestResult<_> {
        let current = free();
        if current < VIDEO_RESERVE + budget.working_bytes + (limit + 1) * budget.slot_bytes {
            return Err("insufficient VRAM for first sigma comparison".into());
        }
        let cache = BlockCache {
            execution,
            attention,
            plan: Some(plan),
            limit,
            adapter: Some(lora.clone()),
            ..Default::default()
        };
        let mut runner = Denoiser::new(dit, model, &g, latent, rows, false, cache)?;
        runner.scratch.video_mods = Some(crate::dev_block::BlockModulation::video()?);
        let _invalid = DeviceBuffer::upload(&[0u32])?;
        let start = Instant::now();
        if reuse {
            runner.preload_slot(checkpoint)?;
        } else {
            runner.preload(checkpoint)?;
        }
        crate::try_device_wait()?;
        let preload_ms = start.elapsed().as_secs_f64() * 1000.;
        assert_eq!(runner.cache.blocks.len(), limit);
        let before = free();
        if before < VIDEO_RESERVE + EXTRA + if reuse { 0 } else { budget.slot_bytes } {
            return Err("insufficient VRAM after preload".into());
        }
        let scope = Scope::start();
        let start = Instant::now();
        runner.predict(cond, false, *step, |_| {})?;
        crate::try_device_wait()?;
        let wall_ms = start.elapsed().as_secs_f64() * 1000.;
        let counters = scope.snapshot();
        drop(scope);
        let after = free();
        let hits = limit + usize::from(reuse);
        assert_eq!(
            (runner.cache.hits, runner.cache.loads),
            (hits, BLOCKS - hits)
        );
        assert_eq!(
            counters.device_alloc_calls,
            if reuse {
                0
            } else {
                27 * (BLOCKS - hits) as u64
            }
        );
        let mut hidden = vec![0u16; rows * HIDDEN];
        runner.hidden.download(&mut hidden)?;
        assert!(
            hidden.iter().all(|x| x & 0x7f80 != 0x7f80) && hidden.iter().any(|x| x & 0x7fff != 0)
        );
        let digest = |buf: &DeviceBuffer| -> TestResult<[u8; 32]> {
            let values = download_finite(buf)?;
            assert!(values.iter().any(|x| *x != 0.));
            Ok(Sha256::digest(bytemuck::cast_slice(&values)).into())
        };
        let hashes: [[u8; 32]; 3] = [
            Sha256::digest(bytemuck::cast_slice(&hidden)).into(),
            digest(&runner.video.positive)?,
            digest(&runner.audio.positive)?,
        ];
        eprintln!(
            "TPES_GLASS_SIGMA {}",
            serde_json::json!({"prefix":limit,"reused_slot":reuse,"preload_ms":preload_ms,"predict_ms":wall_ms,"before":before,"after":after,"initial":current,"hits":hits,"loads":BLOCKS-hits,"allocs":counters.device_alloc_calls,"h2d":counters.h2d,"h2d_calls":counters.h2d_calls})
        );
        Ok(hashes)
    };
    let baseline = run(old, false)?;
    let guarded = run(new, true)?;
    assert!(baseline == guarded, "hidden/video/audio hashes disagree");
    eprintln!("TPES_GLASS_SIGMA_EXACT rows={rows} blocks=50 hidden=true video=true audio=true");
    Ok(())
}
