//! Verify each phase against a fresh upload of the same layer and kernel.
//! This is a placement/transition check, not a 50-layer trajectory or timing.
use super::*;
use crate::{
    video_execution::VideoPreset,
    video_lora::{Adapter, Recipe},
};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

#[test]
#[ignore = "idle gfx1100, original TELA_GLASS_PROMPT, FL2VA INT4, Qwen INT8 and tokenizer"]
fn glass_czx_fast_blocks() -> TestResult<()> {
    check(VideoPreset::CzxFast)
}

#[test]
#[ignore = "idle gfx1100, original TELA_GLASS_PROMPT, Ref2VA INT4, Pika v1, VAE, Qwen INT8 and tokenizer"]
fn glass_pika_fast_blocks() -> TestResult<()> {
    check(VideoPreset::PikaFast)
}

fn check(preset: VideoPreset) -> TestResult<()> {
    let path = |k| {
        env::var_os(k)
            .map(PathBuf::from)
            .ok_or("missing staged fixture")
    };
    let seed = 435040828;
    let text = lightx::glass_instruction()?;
    let g = Geometry::new(1312, 736, 120)?;
    let checkpoint = path("TELA_VIDEO_DIT")?;
    preset.check_base(&checkpoint)?;
    let dit = MappedSafeTensors::open(&checkpoint)?;
    let model = VideoDit::inspect(&dit)?;
    let mut execution = VideoExecution::default().with_preset(preset)?;
    execution.validate_model(&model)?;
    let tokenizer = BpeTokenizer::from_dir(path("TELA_TOKENIZER")?)?;
    let ids = tokenizer.encode(&text);
    assert_eq!(ids.len(), 132);
    crate::select_device(0)?;
    if crate::vram_info().0 < 8u64 << 30 {
        return Err("insufficient idle memory".into());
    }
    let (adapter, cond, grid) = if preset == VideoPreset::PikaFast {
        let lora = Arc::new(Adapter::open(&path("TELA_VIDEO_LORA")?, 1.)?);
        assert_eq!(lora.recipe(), Recipe::Pika);
        lora.check_base(&checkpoint, &dit, &model)?;
        execution.validate_adapter(&lora)?;
        execution = execution.with_adapter_budget(&lora);
        let (encoded, prompt) = {
            let vae = MappedSafeTensors::open(path("TELA_VIDEO_VAE")?)?;
            reference_panels::sheets(g, &path("TELA_TEXT_ENCODER")?)?
                .probe_prompt(&vae, seed, &tokenizer, &text)?
        };
        assert_eq!(encoded.plan().rows(), 480);
        assert_eq!(prompt.spans.len(), 2);
        let features = encode_with_adapter(&dit, &prompt, Some(&lora))?;
        let pictures = PictureBranches {
            encoded: &encoded,
            positive: &prompt.tags,
            negative: None,
        };
        pictures.rows(&g, &features, None)?;
        let (cond, _) = pictures.upload(&dit, &model, &features, None)?;
        (Some(lora), cond, tela_core::video::pika_grid().to_vec())
    } else {
        let mut prompt = VisionPrompt::default();
        prompt.text(&ids);
        let features = encode_condition(&dit, &prompt)?;
        (
            None,
            Condition::new(&dit, &model, &g, &features, None)?,
            tela_core::video::czx_grid().to_vec(),
        )
    };
    let rows = cond.layout.rows();
    let warm = preset.dense_steps(rows);
    assert!(warm > 0 && warm < grid.len());
    let attention = Attention::KitchenSolTiled;
    preset.check_fast(adapter.as_ref().map(|a| a.recipe()), attention)?;
    let free = crate::vram_info().0 as usize;
    let (plan, budget) =
        VideoMemory::attention_plan(&model, rows, attention, free, None, execution)?;
    if free < VIDEO_RESERVE + budget.working_bytes + 2 * budget.slot_bytes {
        return Err("insufficient memory for staged control".into());
    }
    let cache = BlockCache {
        execution,
        plan: Some(plan),
        attention,
        adapter,
        ..Default::default()
    };
    let latent = Latents {
        video: noise(g.video_rows * 96, 0, seed),
        audio: noise(g.audio_ticks * 64, 1, seed),
    };
    let mut runner = Denoiser::new(&dit, &model, &g, &latent, rows, false, cache)?;
    let mut out = vec![0u16; rows * HIDDEN];
    runner.cache.stream_slot = Some((0, runner.load_block(0)?));
    // Straddle the first routed step, then return to the dense layout to
    // expose stale K/V views. Reset the input noise before each forward.
    let mut first_dense = None;
    for (index, step) in [(1, warm - 1), (2, warm), (1, warm - 1)] {
        let t = grid[step];
        let sigma = Timestep {
            video: t.video,
            audio: t.audio,
            audio_scale: t.audio_scale,
        };
        let mode = if step < warm {
            Attention::KitchenInt8Tiled
        } else {
            attention
        };
        runner
            .scratch
            .select_video_attention(mode, plan.ck_packing)?;
        let scope = crate::measure::Scope::start();
        runner.refresh_slot(index)?;
        assert_eq!(scope.snapshot().device_alloc_calls, 0);
        drop(scope);
        let fresh = runner.load_block(index)?;
        let mut reference = None;
        for reuse in [false, true] {
            runner.embed_inputs(&cond, sigma)?;
            let block = if reuse {
                &runner.cache.stream_slot.as_ref().unwrap().1
            } else {
                &fresh
            };
            runner.scratch.measure_sol_routes = mode == attention;
            runner.scratch.sol_counts = Some(Vec::new());
            block.forward(
                &mut runner.hidden,
                &cond.layout,
                &mut runner.scratch,
                sigma.video,
                sigma.audio,
            )?;
            let counts = runner.scratch.sol_counts.take().unwrap();
            assert_eq!(
                counts.len(),
                if mode == attention {
                    HEADS * rows.div_ceil(64)
                } else {
                    0
                }
            );
            runner.hidden.download(&mut out)?;
            assert!(
                out.iter().all(|v| v & 0x7f80 != 0x7f80) && out.iter().any(|v| v & 0x7fff != 0)
            );
            let digest = Sha256::digest(bytemuck::cast_slice(&out));
            if step < warm {
                assert_eq!(
                    *first_dense.get_or_insert(digest),
                    digest,
                    "dense output changed after routed step"
                );
            }
            if let Some((expected, routes)) = reference.take() {
                assert!(
                    digest == expected && counts == routes,
                    "slot output or routes differ"
                );
            } else {
                reference = Some((digest, counts));
            }
        }
    }
    eprintln!(
        "TPES_GLASS_STAGED preset={} rows={rows} dense={warm} checks=3 exact=true",
        preset.name()
    );
    Ok(())
}
