//! One Ref2VA timestep, no Euler update. Use two in-memory test patterns,
//! production visual/text conditioning, and one live block workspace.
use super::*;
use crate::{
    video_generation::{PictureInput, VideoPictures},
    video_int4::Kernel as Gemm,
};
use std::path::Path;
use tela_core::video_condition::{Picture, Pictures, MAX_PREFIX};

const SEED: u64 = 12345;

pub(super) fn sheets(g: Geometry, te: &Path) -> Result<VideoPictures<'_>> {
    test_sheets(g, te, 120, [(640, 384), (384, 640)])
}
fn test_sheets(
    g: Geometry,
    te: &Path,
    frames: usize,
    sizes: [(u32, u32); 2],
) -> Result<VideoPictures<'_>> {
    let mut inputs = Vec::new();
    let mut images = Vec::new();
    for (w, h) in sizes {
        let sheet = Picture::reference(w as usize, h as usize, (w * h) as f64)?;
        let rgb = image::RgbImage::from_fn(w, h, |x, y| {
            image::Rgb([
                (255 * x / (w - 1)) as u8,
                (255 * y / (h - 1)) as u8,
                if (x / 64 + y / 64) % 2 == 0 { 32 } else { 224 },
            ])
        });
        inputs.push(sheet);
        images.push(PictureInput {
            rgb,
            vision: None,
            source_rgb: None,
        });
    }
    Ok(VideoPictures {
        plan: Pictures::new(g, frames, inputs)?,
        images,
        guide: None,
        text_encoder: te,
    })
}

#[test]
fn ref2va_sheets_prefix_and_tails() -> Result<()> {
    let g = Geometry::new(1312, 736, 120)?;
    let v = sheets(g, Path::new(""))?;
    assert_eq!(v.plan.rows(), 480);
    for (input, sheet) in v.images.iter().zip(v.plan.inputs()) {
        let (w, h) = sheet.clip.size();
        assert_eq!(input.rgb.dimensions(), (w as u32, h as u32));
        assert_eq!(sheet.clip.rows(), 240);
    }
    // 480 visual tokens, 4 delimiters and the 32 instruction tokens
    // already exceed 512, before the tokenizer adds the two labels.
    for prefix in [516, 528, MAX_PREFIX] {
        let mut tags = vec![1; prefix];
        tags[..484].fill(0);
        let (slots, positions) = v.plan.layout(&tags)?;
        let rows = v.plan.joint_rows(prefix)?;
        assert_eq!(rows, prefix + 35305 + 480);
        assert_eq!(positions.len(), rows);
        assert!(slots[prefix..prefix + 414].iter().all(|&x| x == 2));
        assert!(slots[prefix + 414..rows - 480].iter().all(|&x| x == 0));
        assert!(slots[rows - 480..].iter().all(|&x| x == 3));
    }
    Ok(())
}

struct Prediction {
    hidden: Vec<u16>,
    video: Vec<u32>,
    audio: Vec<u32>,
    counts: Vec<i32>,
    allocated: (usize, usize),
}

#[test]
#[ignore = "idle gfx1100, Ref2VA INT4, video VAE, INT8 Qwen, tokenizer and panels-qs"]
fn ref2va_panels_qs() -> TestResult<()> {
    compare(Packing::V)
}

#[test]
#[ignore = "idle gfx1100, Ref2VA INT4, video VAE, INT8 Qwen, tokenizer, panels-qs and dual CK"]
fn ref2va_dual_workspace() -> TestResult<()> {
    compare(Packing::Kv)
}

#[test]
#[ignore = "idle gfx1100, Ref2VA INT4, video VAE, INT8 Qwen, tokenizer, panels-qs and live SOL"]
fn ref2va_sol_live_workspace() -> TestResult<()> {
    compare(Packing::KvLive)
}

// Change exactly one variable: the GEMM or the attention workspace.
// All cases exercise the production cache policy.
fn compare(packing: Packing) -> TestResult<()> {
    let selected = VideoExecution::from_env()?;
    if selected.kernel != Gemm::PanelsQS
        || selected.chunk != Chunk::Fixed(4096)
        || !selected.pinned
        || !selected.reuse_v
        || selected.ck_packing != packing
    {
        return Err(format!(
            "expected panels-qs, 4096 rows, pinned, reuse V and CK packing {}",
            packing.name()
        )
        .into());
    }
    let path =
        std::path::PathBuf::from(env::var_os("TELA_VIDEO_DIT").ok_or("missing Ref2VA checkpoint")?);
    if !path.file_name().is_some_and(|name| {
        name.to_string_lossy()
            .to_ascii_lowercase()
            .contains("ref2va")
    }) {
        return Err("expected a named Ref2VA INT4 checkpoint".into());
    }
    let dit = MappedSafeTensors::open(&path)?;
    let model = VideoDit::inspect(&dit)?;
    selected.validate_model(&model)?;
    let g = Geometry::new(1312, 736, 120)?;
    let tokenizer =
        BpeTokenizer::from_dir(env::var_os("TELA_TOKENIZER").ok_or("missing tokenizer")?)?;
    assert_eq!(tokenizer.encode(CAT).len(), 32);
    crate::select_device(0)?;
    if crate::vram_info().0 < 8u64 << 30 {
        return Err("insufficient idle VRAM for Ref2VA condition".into());
    }
    let (encoded, prompt) = {
        let vae =
            MappedSafeTensors::open(env::var_os("TELA_VIDEO_VAE").ok_or("missing video VAE")?)?;
        let te = env::var_os("TELA_TEXT_ENCODER").ok_or("missing INT8 Qwen")?;
        sheets(g, Path::new(&te))?.probe_prompt(&vae, SEED, &tokenizer, CAT)?
    };
    let prefix = prompt.ids.len();
    assert_eq!(prompt.spans.len(), 2);
    assert_eq!(prompt.tags.iter().filter(|&&t| t == 0).count(), 484);
    assert!((517..=MAX_PREFIX).contains(&prefix));
    assert_eq!(encoded.plan().rows(), 480);
    let text = encode_condition(&dit, &prompt)?;
    let branches = PictureBranches {
        encoded: &encoded,
        positive: &prompt.tags,
        negative: None,
    };
    let rows = branches.rows(&g, &text, None)?;
    assert_eq!(rows, prefix + g.target_rows() + 480);
    let (cond, _) = branches.upload(&dit, &model, &text, None)?;
    drop((text, prompt, encoded, tokenizer));
    let latent = Latents {
        video: noise(g.video_rows * 96, 0, SEED),
        audio: noise(g.audio_ticks * 64, 1, SEED),
    };
    let first = tela_core::video::euler_grid(25, 6., 3.)?[0];
    let step = Timestep {
        video: first.video,
        audio: first.audio,
        audio_scale: first.audio_scale,
    };
    let attention = Attention::KitchenSolTiled;
    let blocks_per_head = rows.div_ceil(64);
    let per_layer = HEADS * blocks_per_head;
    let run = |execution: VideoExecution| -> TestResult<Prediction> {
        let free = crate::vram_info().0 as usize;
        let (plan, budget) =
            VideoMemory::attention_plan(&model, rows, attention, free, None, execution)?;
        assert!(plan.ck_packing == execution.ck_packing && plan.reuse_v && plan.tile == 4096);
        if budget.working_bytes + 3 * budget.slot_bytes + VIDEO_RESERVE > free {
            return Err("insufficient free VRAM for two resident and one streamed block".into());
        }
        let mut runner = Denoiser::new(
            &dit,
            &model,
            &g,
            &latent,
            rows,
            false,
            BlockCache {
                limit: 2,
                attention,
                execution,
                plan: Some(plan),
                ..Default::default()
            },
        )?;
        let allocated = runner.scratch.video_allocations();
        assert_eq!(allocated, (budget.scratch_bytes, plan.shared));
        runner.cache.blocks = crate::video_preload::load(
            &path,
            &dit,
            &model,
            execution,
            2,
            runner.scratch.stream_temp().0,
            None,
        )?;
        assert_eq!(runner.cache.blocks.len(), 2);
        // Each call to attend checks full route counts for prefix, suffix
        // and mixed queries. This synchronizes and is not a speed benchmark.
        runner.scratch.measure_sol_routes = true;
        runner.scratch.sol_counts = Some(Vec::with_capacity(BLOCKS * per_layer));
        runner.predict(&cond, false, step, |_| {})?;
        assert_eq!((runner.cache.hits, runner.cache.loads), (2, BLOCKS - 2));
        assert_eq!(
            runner.scratch.video_region,
            Region {
                start: prefix + 414,
                end: rows - 480
            }
        );
        let counts = runner
            .scratch
            .sol_counts
            .take()
            .ok_or("missing SOL counts")?;
        assert_eq!(counts.len(), BLOCKS * per_layer);
        let mut hidden = vec![0u16; rows * HIDDEN];
        runner.hidden.download(&mut hidden)?;
        if hidden.iter().any(|x| x & 0x7f80 == 0x7f80) {
            return Err("nonfinite Ref2VA hidden state".into());
        }
        let output = |b: &DeviceBuffer| -> Result<Vec<u32>> {
            Ok(download_finite(b)?.into_iter().map(f32::to_bits).collect())
        };
        let video = output(&runner.video.positive)?;
        let audio = output(&runner.audio.positive)?;
        assert_eq!((video.len(), audio.len()), (34891 * 96, 414 * 32));
        Ok(Prediction {
            hidden,
            video,
            audio,
            counts,
            allocated,
        })
    };
    let (label, kernel, ck_packing, saved) = match packing {
        Packing::V => ("TPES_CK_REF_PANELS", Gemm::Rank4x4, Packing::V, 0),
        Packing::Kv => (
            "TPES_CK_REF_DUAL",
            Gemm::PanelsQS,
            Packing::V,
            blocks_per_head * 64 * INNER,
        ),
        Packing::KvLive => {
            // This fixture always has enough routed-list capacity for the
            // full preprocess scratch. No production byte count is reused.
            let pools = blocks_per_head.next_multiple_of(64);
            let scratch = INNER * 4 * (pools + 2);
            assert!(HEADS * blocks_per_head * (blocks_per_head * 2 + 4) >= scratch);
            (
                "TPES_CK_REF_SOL_LIVE",
                Gemm::PanelsQS,
                Packing::Kv,
                INNER * 4 * (pools + 1) + scratch,
            )
        }
        Packing::Separate => return Err("missing Ref2VA workspace candidate".into()),
    };
    let baseline = VideoExecution {
        kernel,
        ck_packing,
        ..selected
    };
    let base = run(baseline)?;
    let qs = run(selected)?;
    assert_eq!(base.allocated.0.checked_sub(qs.allocated.0), Some(saved));
    assert_eq!(base.allocated.1.checked_sub(qs.allocated.1), Some(saved));
    if let Some(i) = base.counts.iter().zip(&qs.counts).position(|(a, b)| a != b) {
        return Err(format!(
            "SOL count changed at layer {} head {} query block {}",
            i / per_layer,
            i % per_layer / blocks_per_head,
            i % blocks_per_head
        )
        .into());
    }
    let visits: Vec<i64> = qs
        .counts
        .chunks_exact(per_layer)
        .map(|layer| layer.iter().map(|&n| i64::from(n)).sum())
        .collect();
    if let Some(i) = base.hidden.iter().zip(&qs.hidden).position(|(a, b)| a != b) {
        return Err(format!("Ref2VA final BF16 state differs at {i}").into());
    }
    for (name, a, b) in [
        ("video", &base.video, &qs.video),
        ("audio", &base.audio, &qs.audio),
    ] {
        if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
            return Err(format!("Ref2VA {name} head differs at {i}").into());
        }
    }
    eprintln!(
        "{label} {}",
        serde_json::json!({
            "shape":[1312,736,120], "padded":g.frames, "input":"ref2va-two-test-patterns-cat-seed12345-step1",
            "rows":rows,"prefix_rows":prefix,"reference_rows":480,"vision_tokens":480,"layers":BLOCKS,
            "attention":attention.name(),"baseline":baseline.gemm_name(),"candidate":selected.gemm_name(),"tile":4096,
            "baseline_packing":baseline.ck_packing.name(),"ck_packing":selected.ck_packing.name(),
            "baseline_scratch_bytes":base.allocated.0,"baseline_shared_bytes":base.allocated.1,"saved_bytes":saved,
            "baseline_io_tile":stream_tile(g.video_rows,base.allocated.1)?,"io_tile":stream_tile(g.video_rows,qs.allocated.1)?,
            "preloaded":2,"streamed":BLOCKS-2,"compact":true,"reuse_v":true,"scratch_bytes":qs.allocated.0,"shared_bytes":qs.allocated.1,
            "layer_visits":visits,"route_counts":qs.counts.len(),"counts_exact":true,"hidden_values":qs.hidden.len(),"video_values":qs.video.len(),"audio_values":qs.audio.len(),
            "hidden_exact":true,"video_exact":true,"audio_exact":true,"route_counts_checked":true,"euler_updates":0
        })
    );
    Ok(())
}

/// Small genuine Ref2VA + Pika v1 comparison. Use the same two synthetic
/// pictures and exact token refiner for both DiT runs. Stop before the update.
#[test]
#[ignore = "idle gfx1100, Ref2VA INT4, Pika v1, video VAE, Qwen INT8 and tokenizer"]
fn pika_first_sigma() -> TestResult<()> {
    use crate::{
        dev_block::VideoRope,
        video_lora::{Adapter, BranchKernel, Recipe},
    };
    let path = |name| {
        env::var_os(name)
            .map(std::path::PathBuf::from)
            .ok_or("missing Ref2VA fixture")
    };
    let checkpoint = path("TELA_VIDEO_DIT")?;
    let dit = MappedSafeTensors::open(&checkpoint)?;
    let model = VideoDit::inspect(&dit)?;
    let adapter = Arc::new(Adapter::open(&path("TELA_VIDEO_LORA")?, 1.)?);
    assert_eq!(adapter.recipe(), Recipe::Pika);
    adapter.check_base(&checkpoint, &dit, &model)?;
    let g = Geometry::new(128, 128, 5)?;
    let tokenizer = BpeTokenizer::from_dir(path("TELA_TOKENIZER")?)?;
    let te = path("TELA_TEXT_ENCODER")?;
    crate::select_device(0)?;
    if crate::vram_info().0 < 8u64 << 30 {
        return Err("insufficient idle VRAM for Ref2VA Pika probe".into());
    }
    let (encoded, prompt) = {
        let vae = MappedSafeTensors::open(path("TELA_VIDEO_VAE")?)?;
        test_sheets(g, &te, 5, [(128, 96), (96, 128)])?.probe_prompt(&vae, SEED, &tokenizer, CAT)?
    };
    assert_eq!(prompt.spans.len(), 2);
    assert_eq!(encoded.plan().rows(), 24);
    let text = encode_with_adapter(&dit, &prompt, Some(&adapter))?;
    assert!(text.iter().all(|x| x.is_finite()) && text.iter().any(|&x| x != 0.));
    let branches = PictureBranches {
        encoded: &encoded,
        positive: &prompt.tags,
        negative: None,
    };
    let rows = branches.rows(&g, &text, None)?;
    let (cond, _) = branches.upload(&dit, &model, &text, None)?;
    let latent = Latents {
        video: noise(g.video_rows * 96, 0, SEED),
        audio: noise(g.audio_ticks * 64, 1, SEED),
    };
    let first = tela_core::video::pika_grid()[0];
    let step = Timestep {
        video: first.video,
        audio: first.audio,
        audio_scale: first.audio_scale,
    };
    assert_eq!(step.audio_scale, 4.);
    let attention = Attention::Bf16Wmma;
    let run = |rope, lora_kernel| -> TestResult<_> {
        let execution = VideoExecution {
            kernel: Gemm::Rank4x4,
            chunk: Chunk::Fixed(64),
            reuse_v: true,
            pinned: true,
            rope,
            lora_kernel,
            ..Default::default()
        }
        .with_adapter_budget(&adapter);
        let free = crate::vram_info().0 as usize;
        let (plan, budget) =
            VideoMemory::attention_plan(&model, rows, attention, free, None, execution)?;
        assert!(plan.tile == 64 && plan.reuse_v && budget.slot_bytes == 232 << 20);
        if budget.working_bytes + 3 * budget.slot_bytes + VIDEO_RESERVE > free {
            return Err("insufficient free VRAM for Pika comparison".into());
        }
        let cache = BlockCache {
            execution,
            attention,
            limit: 2,
            plan: Some(plan),
            adapter: Some(adapter.clone()),
            ..Default::default()
        };
        let mut runner = Denoiser::new(&dit, &model, &g, &latent, rows, false, cache)?;
        runner.preload(&checkpoint)?;
        assert_eq!(runner.cache.blocks.len(), 2);
        runner.predict(&cond, false, step, |_| {})?;
        assert_eq!((runner.cache.hits, runner.cache.loads), (2, 48));
        let mut hidden = vec![0u16; rows * HIDDEN];
        runner.hidden.download(&mut hidden)?;
        assert!(hidden.iter().all(|x| x & 0x7f80 != 0x7f80));
        let output = |b: &DeviceBuffer| -> Result<Vec<u32>> {
            let v = download_finite(b)?;
            assert!(v.iter().any(|&x| x != 0.));
            Ok(v.into_iter().map(f32::to_bits).collect())
        };
        Ok((
            hidden,
            output(&runner.video.positive)?,
            output(&runner.audio.positive)?,
        ))
    };
    let a = run(VideoRope::Split, BranchKernel::Ordered)?;
    let b = run(VideoRope::Wave, BranchKernel::Vector128)?;
    assert!(a == b, "Pika first-sigma prediction mismatch");
    assert_eq!((a.1.len(), a.2.len()), (3072, 512));
    eprintln!("TPES_PIKA_FIRST rows={rows} tile=64 sheets=2 patches=24 blocks=50 preload=2 stream=48 hidden={} video={} audio={} exact=true",a.0.len(),a.1.len(),a.2.len());
    Ok(())
}
