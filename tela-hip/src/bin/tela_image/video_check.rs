//! Read-only inventory of a video stack. No image or video is rendered here.
use super::{session::Result, str_arg, studio};
use serde_json::json;
use tela_core::{
    video::{self, Geometry, VideoDit},
    MappedSafeTensors,
};

// Optional scenario for planning only. The extra row count can be taken
// from an upstream job log. This never claims to ingest reference media.
fn memory_scenario(
    args: &[String],
    g: &Geometry,
    model: &VideoDit,
    adapter: Option<&tela_hip::video_lora::Adapter>,
) -> Result<serde_json::Value> {
    use tela_hip::video_forward::VideoMemory;
    let preset = super::video::Preset::parse(
        str_arg(args, "--video-preset").as_deref(),
        adapter.map(|a| a.recipe()),
    )?;
    let mut execution = preset.execution(tela_hip::video_forward::StepCache::Off)?;
    if let Some(lora) = adapter {
        execution.validate_adapter(lora)?;
        execution = execution.with_adapter_budget(lora);
    }
    execution.validate_model(model)?;
    let number = |k: &str, default: usize| -> Result<usize> {
        Ok(str_arg(args, k)
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(default))
    };
    let text = number("--text-rows", 8)?;
    let extra = number("--extra-rows", 0)?;
    // With fixed reference patches, --text-rows is the complete Qwen
    // prefix (text, delimiters and vision tokens), not just the instruction.
    let prefix_limit = if extra == 0 {
        512
    } else {
        tela_core::video_condition::MAX_PREFIX
    };
    if !(1..=prefix_limit).contains(&text) {
        return Err(format!("expected 1..{prefix_limit} prefix rows").into());
    }
    let m = g
        .target_rows()
        .checked_add(text)
        .and_then(|v| v.checked_add(extra))
        .ok_or("video row count overflow")?;
    let free_mib = number("--free-mib", 0)?;
    let free = free_mib
        .checked_mul(1 << 20)
        .ok_or("free memory overflow")?;
    let mut report = json!({"gemm":execution.gemm_name(),"vae_attention":execution.vae_attention_name(),"video_rope":execution.rope_name(),"joint_rows":m,"text_rows":text,"extra_rows":extra,"references_encoded":false,
        "fits_row_limit":m<=65535 && g.target_rows()<=65023});
    report["vae_batch_limit"] = json!(execution.vae_batch_limit());
    report["pre_smoothed_down"] = json!(execution.is_accelerated());
    if execution.is_accelerated() {
        report["selected_attention"] = json!("ck-sol-tiled");
        report["dense_warmup_steps"] = json!(preset.dense_steps(m));
        if adapter.is_some() {
            report["wmma_local_fence"] = json!(true);
        }
        report["compact_panels"] = json!(true);
        report["packed_weight_scales"] = json!(true);
        report["vae_direct_half"] = json!(true);
    }
    if let Some(kernel) = execution.lora_gemm_name() {
        report["adapter_gemm"] = json!(kernel);
        report["adapter_transfer"] = json!(execution.lora_transfer_name());
    }
    if m <= 65535 && g.target_rows() <= 65023 {
        let scenario = |plan: VideoMemory| {
            let mut s = json!({"tile_rows":plan.tile_rows,"scratch_bytes":plan.scratch_bytes,"working_bytes":plan.working_bytes,
                "ck_compact":plan.ck_compact,"ck_packing":plan.ck_packing,"shared_bytes":plan.shared_bytes,
                "slot_bytes":plan.slot_bytes,"free_mib_for_all_blocks":plan.free_for_full_residency.div_ceil(1<<20)});
            if free_mib != 0 {
                let keep = plan.resident_blocks(free, None);
                s["fits_one_slot"] = json!(keep.is_some());
                s["resident_blocks"] = json!(keep);
            }
            s
        };
        if adapter.is_some() {
            report["base_scenarios_exclude_adapter"] = json!(true);
            report["configured"] = json!({});
        }
        if free_mib != 0 {
            report["assumed_free_mib"] = json!(free_mib);
            report["auto_bf16"] = scenario(VideoMemory::automatic(model, m, false, free, None)?);
            report["auto_bf16_wmma_reuse_v"] =
                scenario(VideoMemory::automatic(model, m, true, free, None)?);
            report["auto_bf16_wmma"] = if execution.wmma_reuses_v() {
                report["auto_bf16_wmma_reuse_v"].clone()
            } else {
                report["auto_bf16"].clone()
            };
        }
        if free_mib != 0 || adapter.is_some() {
            if env!("TELA_COMPILED_ARCH") == "gfx1100" {
                use tela_hip::video_forward::VideoAttention;
                for mode in [
                    VideoAttention::Bf16Wmma,
                    VideoAttention::KitchenInt8,
                    VideoAttention::KitchenInt8Tiled,
                    VideoAttention::KitchenSol,
                    VideoAttention::KitchenSolTiled,
                ] {
                    let plan = VideoMemory::for_attention(model, m, mode, free, None, execution)?;
                    if mode == VideoAttention::KitchenSolTiled && free_mib != 0 {
                        if let Some(prefix) =
                            plan.windows_fast_prefix(model, free, 16 << 30, None, execution)
                        {
                            report["windows_16g_auto"] = json!({"resident_limit":prefix,"stream_slot":true,"preloaded":prefix+1,"active_slots":prefix+1});
                        }
                    }
                    report["configured"][mode.name()] = scenario(plan);
                }
            }
            if free_mib != 0 {
                report["auto_int8"] = scenario(VideoMemory::automatic(model, m, true, free, None)?);
            }
        }
        report["full"] = scenario(VideoMemory::estimate(model, m, 0, false)?);
        report["chunk_4096"] = scenario(VideoMemory::estimate(model, m, 4096, false)?);
        report["chunk_4096_int8"] = scenario(VideoMemory::estimate(model, m, 4096, true)?);
    }
    Ok(report)
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    for pair in args[2..].chunks(2) {
        if !seen.insert(&pair[0]) {
            return Err(format!("duplicate {}", pair[0]).into());
        }
        if pair.len() != 2
            || !matches!(
                pair[0].as_str(),
                "--models"
                    | "--checkpoint"
                    | "--video-preset"
                    | "--lora"
                    | "--video-vae"
                    | "--audio-vae"
                    | "--size"
                    | "--frames"
                    | "--text-rows"
                    | "--extra-rows"
                    | "--free-mib"
            )
            || pair[1].starts_with("--")
        {
            return Err(format!("unknown or incomplete video-check option {}", pair[0]).into());
        }
    }
    let size = str_arg(args, "--size").unwrap_or_else(|| "512x512".into());
    let (w, h) = size.split_once('x').ok_or("expected --size WIDTHxHEIGHT")?;
    let requested = str_arg(args, "--frames")
        .as_deref()
        .unwrap_or("120")
        .parse()?;
    let g = super::video::grid(w.parse()?, h.parse()?, requested)?;
    let open = |flag, env, folder, defaults: &[&str]| -> Result<MappedSafeTensors> {
        let file = studio::model_path(args, flag, env, folder, defaults)?;
        Ok(MappedSafeTensors::open(file)?)
    };
    let spec = super::video::lora_spec(&str_arg(args, "--lora").unwrap_or_else(|| "none".into()))?;
    let adapter = super::video::open_adapter(args, &spec)?;
    let preset = super::video::Preset::parse(
        str_arg(args, "--video-preset").as_deref(),
        adapter.as_ref().map(|a| a.recipe()),
    )?;
    let defaults: &[&str] = match adapter.as_ref().map(|a| a.recipe()) {
        Some(tela_hip::video_lora::Recipe::Pika) => &["minimax-h3-ref2va-int4.safetensors"],
        Some(tela_hip::video_lora::Recipe::LightX2V) => &["minimax-h3-fl2va-int4.safetensors"],
        None if preset.is_czx() => &["minimax-h3-fl2va-int4.safetensors"],
        None => &[
            "minimax-h3-fl2va-int4.safetensors",
            "minimax-h3-ref2va-int4.safetensors",
        ],
    };
    let dit_path = studio::model_path(
        args,
        "--checkpoint",
        "TELA_VIDEO_DIT",
        "diffusion_models",
        defaults,
    )?;
    preset.check_base(&dit_path)?;
    let dit = MappedSafeTensors::open(&dit_path)?;
    let model = VideoDit::inspect(&dit)?;
    if let Some(lora) = &adapter {
        lora.check_base(&dit_path, &dit, &model)?;
    }
    let vae = open(
        "--video-vae",
        "TELA_VIDEO_VAE",
        "vae",
        &["minimax_h3_video_vae_int8_convrot.safetensors"],
    )?;
    video::inspect_video_vae(&vae)?;
    let encoder = tela_core::video_encoder::inspect(&vae)?;
    let audio = open(
        "--audio-vae",
        "TELA_AUDIO_VAE",
        "vae",
        &["minimax_h3_audio_vae_fp32.safetensors"],
    )?;
    video::inspect_audio_vae(&audio)?;
    let inventory = |st: &MappedSafeTensors| json!({"tensors":st.tensor_count(),"payload_bytes":st.payload_bytes()});
    let report = json!({
        "video_preset":str_arg(args,"--video-preset"),"czx_knots":preset.is_czx().then_some(video::CZX_KNOTS),
        "ok":true,"video_render":false,"dit":inventory(&dit),"video_vae":inventory(&vae),"audio_vae":inventory(&audio),
        "root":model.root,"first_projection":model.layers[0].prefix,"layout":"signed_int4_walsh","projections":model.layers.len(),"groups":model.groups,"ranks":model.ranks,
        "video_encoder":{"convolutions":encoder.len(),"group_norms":encoder.iter().filter(|l| l.norm.is_some()).count()},
        "video_adapter":adapter.as_ref().map(|lora|json!({"kind":lora.recipe().name(),"sampler":lora.recipe().sampler(),"steps":lora.recipe().steps(),"shift":lora.recipe().shift(),"file":lora.variant,"strength":lora.strength(),"apply":"branch","tensors":lora.tensor_count(),"projections":208,"refiner_projections":8,"block_bytes":lora.block_bytes(),"payload_bytes":lora.payload_bytes()})),
        "dit_memory_estimate":memory_scenario(args,&g,&model,adapter.as_deref())?,
        "target":{"size":size,"sampling_size":format!("{}x{}",g.width,g.height),"requested_frames":requested,"frames":g.frames,"fps":24,"latent_frames":g.latent_frames,
                  "video_rows":g.video_rows,"audio_ticks":g.audio_ticks,"audio_rows":g.audio_ticks*2,"rows":g.target_rows()}
    });
    println!("{report}");
    Ok(())
}

/// The probe intentionally runs one evaluation at sigma=1 on a tiny sequence.
/// It writes no media, and is not a replacement for `render --frames N`.
pub(super) fn probe(args: &[String]) -> Result<()> {
    use super::{encode_prompt, ram::HostCache, BpeTokenizer, VisionPrompt};
    use std::time::Instant;
    use tela_core::noise::Noise;
    use tela_hip::video_forward::{evaluate, Latents, Timestep};
    for pair in args[2..].chunks(2) {
        if pair.len() != 2
            || !matches!(
                pair[0].as_str(),
                "--checkpoint"
                    | "--models"
                    | "--text-encoder"
                    | "--tokenizer"
                    | "--seed"
                    | "--device"
                    | "--prompt"
            )
            || pair[1].starts_with("--")
        {
            return Err(format!("invalid video-probe option {}", pair[0]).into());
        }
    }
    let seed = str_arg(args, "--seed")
        .as_deref()
        .unwrap_or("12345")
        .parse::<u64>()?;
    let prompt = str_arg(args, "--prompt")
        .filter(|p| !p.trim().is_empty())
        .ok_or("video-probe requires --prompt")?;
    let g = Geometry::new(64, 64, 5)?;
    let file = studio::model_path(
        args,
        "--checkpoint",
        "TELA_VIDEO_DIT",
        "diffusion_models",
        &[],
    )?;
    let st = MappedSafeTensors::open(file)?;
    let model = VideoDit::inspect(&st)?;
    tela_hip::video_execution::VideoExecution::from_env()?.validate_model(&model)?;
    let te = studio::model_path(
        args,
        "--text-encoder",
        "TELA_TEXT_ENCODER",
        "text_encoders",
        &["qwen3vl_32b_minimax_h3_int8_convrot.safetensors"],
    )?;
    let tokenizer = BpeTokenizer::from_dir(studio::tokenizer(args)?)?;
    let mut vision = VisionPrompt::default();
    vision.text(&tokenizer.encode(&prompt));
    if !(1..=512).contains(&vision.ids.len()) {
        return Err("expected 1..512 prompt tokens".into());
    }
    studio::select_device(args)?;
    let start = Instant::now();
    let text = encode_prompt(
        &te,
        &st,
        50,
        &vision,
        &mut HostCache::from_args(&["--ram-budget".into(), "0".into()], false)?,
        0,
    )?;
    let text_ms = start.elapsed().as_millis() as u64;
    let mut v = Noise::Gaussian(seed).generate(g.video_rows * 96 + g.audio_ticks * 64);
    let audio = v.split_off(g.video_rows * 96);
    let noise = Latents { video: v, audio };
    let t = Timestep {
        video: 1.,
        audio: 1.,
        audio_scale: 1.,
    };
    let start = Instant::now();
    let out = evaluate(&st, &model, &g, &text, &noise, t, |i| {
        if i % 10 == 0 {
            eprintln!("Video DiT {i}/50");
        }
    })?;
    let forward_ms = start.elapsed().as_millis() as u64;
    let report = json!({"ok":true,"video_render":false,"evaluations":1,"blocks":video::BLOCKS,
        "size":"64x64","frames":5,"sigma":1.0,"seed":seed,"text_rows":vision.ids.len(),
        "conditioning_ms":text_ms,"forward_ms":forward_ms,
        "video":summary(&noise.video,&out.video,&[24,g.latent_frames,g.height/16,g.width/16])?,
        "audio":summary(&noise.audio,&out.audio,&[32,2,g.audio_ticks])?});
    println!("{report}");
    Ok(())
}
pub(super) fn summary(src: &[f32], values: &[f32], shape: &[usize]) -> Result<serde_json::Value> {
    use sha2::{Digest, Sha256};
    if values.len() != shape.iter().product::<usize>()
        || values.len() != src.len()
        || values.is_empty()
        || values.iter().any(|v| !v.is_finite())
        || values == src
    {
        return Err("invalid, unchanged or nonfinite joint prediction".into());
    }
    let mut hash = Sha256::new();
    for v in values {
        hash.update(v.to_le_bytes());
    }
    let min = values.iter().copied().fold(f32::INFINITY, f32::min);
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if min == max {
        return Err("constant joint prediction".into());
    }
    Ok(json!({"shape":shape,"min":min,"max":max,"sha256":format!("{:x}",hash.finalize())}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn five_second_memory_report() {
        let g = Geometry::new(1312, 736, 120).unwrap();
        let layers = (0..video::BLOCKS)
            .flat_map(|_| {
                video::LINEARS.map(|(_, n, k)| video::Projection {
                    prefix: String::new(),
                    n,
                    k,
                    group: 256,
                    rank: 32,
                })
            })
            .collect();
        let model = VideoDit {
            layers,
            root: String::new(),
            groups: Default::default(),
            ranks: Default::default(),
        };
        let check = |flags: &str| {
            memory_scenario(
                &flags
                    .split_whitespace()
                    .map(str::to_owned)
                    .collect::<Vec<_>>(),
                &g,
                &model,
                None,
            )
        };
        let base = check("").unwrap();
        assert_eq!(base["joint_rows"], 35313);
        assert_eq!(
            base["gemm"],
            tela_hip::video_execution::VideoExecution::from_env()
                .unwrap()
                .gemm_name()
        );
        if env!("TELA_COMPILED_ARCH") == "gfx1100" {
            let cat = check("--text-rows 32 --free-mib 16218").unwrap();
            assert_eq!(cat["joint_rows"], 35337);
            assert_eq!(cat["configured"]["bf16-wmma"]["ck_packing"], "separate");
            let compact = std::env::var("TELA_VIDEO_CK_COMPACT");
            for mode in ["ck-int8", "ck-int8-tiled", "ck-sol", "ck-sol-tiled"] {
                let packing = match compact.as_deref() {
                    Ok("1") => "v",
                    Ok("3") if mode.starts_with("ck-sol") => "kv-live",
                    Ok("2" | "3") => "kv",
                    _ => "separate",
                };
                let plan = &cat["configured"][mode];
                assert_eq!(plan["ck_packing"], packing);
                assert_eq!(plan["ck_compact"], packing != "separate");
            }
            assert_eq!(
                cat["configured"]["ck-int8"],
                cat["configured"]["ck-int8-tiled"]
            );
            for mode in [
                "bf16-wmma",
                "ck-int8",
                "ck-int8-tiled",
                "ck-sol",
                "ck-sol-tiled",
            ] {
                assert!(cat["configured"][mode]["working_bytes"].as_u64().unwrap() > 0);
                assert_eq!(cat["configured"][mode]["fits_one_slot"], true);
            }
        }
        assert!(base["full"].get("resident_blocks").is_none());
        let m = check("--extra-rows 9687 --free-mib 16218").unwrap();
        assert_eq!(m["joint_rows"], 45000);
        assert_eq!(m["full"]["resident_blocks"], 31);
        assert_eq!(m["chunk_4096_int8"]["resident_blocks"], 50);
        assert_eq!(m["references_encoded"], false);
        assert_eq!(m["auto_bf16"]["tile_rows"], 4096);
        assert_eq!(m["auto_bf16"]["resident_blocks"], 48);
        assert_eq!(m["auto_int8"]["tile_rows"], 16384);
        assert_eq!(m["auto_int8"]["resident_blocks"], 50);
        assert!(base.get("auto_int8").is_none());
        assert_eq!(
            check("--extra-rows 40000").unwrap()["fits_row_limit"],
            false
        );
        assert!(check("--text-rows 0").is_err());
        assert!(check("--text-rows 512").is_ok());
        assert!(check("--text-rows 513").is_err());
        let visual = check("--text-rows 528 --extra-rows 480 --free-mib 16218").unwrap();
        assert_eq!(visual["joint_rows"], 36313);
        assert_eq!(visual["references_encoded"], false);
        assert!(check("--text-rows 1536 --extra-rows 480").is_ok());
        assert!(check("--text-rows 1537 --extra-rows 480").is_err());
        assert_eq!(
            check("--text-rows 1536 --extra-rows 28695").unwrap()["fits_row_limit"],
            false
        );
        assert!(check("--extra-rows -1").is_err());
    }
    #[test]
    fn rejects_invalid_latents() {
        let src = [1., 2.];
        for values in [[f32::INFINITY, 2.], [1., 2.], [3., 3.], [f32::NAN, 0.]] {
            assert!(summary(&src, &values, &[1, 2]).is_err());
        }
        assert!(summary(&src, &[3., 1.], &[2, 2]).is_err());
        assert_eq!(summary(&src, &[3., 1.], &[2]).unwrap()["min"], 1.);
    }
}
