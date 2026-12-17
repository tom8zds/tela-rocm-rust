//! First-step Q/K/V from the real walking-cat prompt. The first projection
//! and RoPE use production code. No sampling updates or media are requested.
mod lightx;
mod norm;
mod panels;
mod reference_panels;
mod staged;

use super::*;
use crate::edit_gpu::qwen_weights::{ranges, Ranges};
use crate::{
    dev_block::{Attention, HEADS, HEAD_DIM, INNER},
    events::{stats, Events},
    video_kitchen::{self, Kernel, Query, Region},
};
use std::{
    env,
    fs::File,
    io::{Read, Seek, SeekFrom},
};
use tela_core::{
    reference::VisionPrompt, safetensors::bf16_to_f32, tokenizer::BpeTokenizer, video::noise,
};
type TestResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub(crate) const CAT: &str = "A single orange tabby cat walks steadily from left to right across a garden path, full body, natural gait, steady camera, soft outdoor ambience.";

// One reusable layer, not a second mapping of all 50 layers. Only the small
// norm/scale tensors and selected embedding rows are accessed through mmap.
#[derive(Default)]
struct CatWeights([Arc<Vec<i8>>; 7]);
impl CatWeights {
    fn load(&mut self, file: &mut (impl Read + Seek), spans: &Ranges) -> Result<Vec<Arc<Vec<i8>>>> {
        let mut order = [0, 1, 2, 3, 4, 5, 6];
        order.sort_unstable_by_key(|&i| spans[i].0);
        for i in order {
            let (offset, bytes) = spans[i];
            let data = Arc::get_mut(&mut self.0[i]).ok_or("Qwen layer still in use")?;
            data.resize(bytes, 0);
            file.seek(SeekFrom::Start(offset as u64))
                .and_then(|_| file.read_exact(bytemuck::cast_slice_mut(data.as_mut_slice())))
                .map_err(|e| format!("reading Qwen slot {i}: {e}"))?;
        }
        Ok(self.0.to_vec())
    }
}

#[test]
fn cat_weights_reuse_in_file_order() {
    use std::io::Cursor;
    let mut file = Cursor::new((0..=255u8).collect::<Vec<_>>());
    let mut slots = CatWeights::default();
    let mut spans = std::array::from_fn(|i| ((6 - i) * 9, i + 1));
    let a = slots.load(&mut file, &spans).unwrap();
    assert!(slots.load(&mut file, &spans).is_err());
    let ptrs: Vec<_> = a.iter().map(|v| v.as_ptr()).collect();
    drop(a);
    for (off, _) in &mut spans {
        *off += 128;
    }
    let b = slots.load(&mut file, &spans).unwrap();
    for (i, &(offset, bytes)) in spans.iter().enumerate() {
        assert_eq!(b[i].as_ptr(), ptrs[i]);
        assert_eq!(
            bytemuck::cast_slice::<i8, u8>(&b[i]),
            &file.get_ref()[offset..offset + bytes]
        );
    }
    drop(b);
    spans[2] = (255, 2);
    assert!(slots.load(&mut file, &spans).is_err());
}

fn cat_condition(dit: &MappedSafeTensors) -> TestResult<Vec<f32>> {
    let tokenizer = BpeTokenizer::from_dir(std::path::Path::new(&env::var("TELA_TOKENIZER")?))?;
    let mut prompt = VisionPrompt::default();
    prompt.text(&tokenizer.encode(CAT));
    if prompt.ids.len() != 32 {
        return Err(format!("expected 32 tokens, got {}", prompt.ids.len()).into());
    }
    encode_condition(dit, &prompt)
}

fn encode_condition(dit: &MappedSafeTensors, prompt: &VisionPrompt) -> TestResult<Vec<f32>> {
    encode_with_adapter(dit, prompt, None)
}

fn encode_with_adapter(
    dit: &MappedSafeTensors,
    prompt: &VisionPrompt,
    adapter: Option<&crate::video_lora::Adapter>,
) -> TestResult<Vec<f32>> {
    let path = env::var_os("TELA_TEXT_ENCODER").ok_or("missing TELA_TEXT_ENCODER")?;
    let te = MappedSafeTensors::open(&path)?;
    let mut file = File::open(&path)?;
    let name = "model.embed_tokens.weight";
    let meta = te.meta(name)?;
    if meta.dtype != tela_core::Dtype::BF16 || meta.shape.len() != 2 || meta.shape[1] != 5120 {
        return Err("expected INT8 Qwen3-VL with BF16 embeddings".into());
    }
    let raw = te.bytes(name)?;
    let mut embeds = Vec::with_capacity(prompt.ids.len() * 5120);
    for &id in &prompt.ids {
        let start = id as usize * 5120 * 2;
        let row = raw.get(start..start + 5120 * 2).ok_or("invalid token id")?;
        embeds.extend(
            row.chunks_exact(2)
                .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))),
        );
    }
    let layers = ranges(&te, 50)?;
    let mut weights = CatWeights::default();
    Ok(crate::edit_gpu::encode_with_video_lora(
        &embeds,
        prompt,
        &te,
        dit,
        layers.len(),
        |i| weights.load(&mut file, &layers[i]),
        adapter,
    )?)
}

#[test]
#[ignore = "idle gfx1100, TELA_VIDEO_DIT, TELA_TEXT_ENCODER and TELA_TOKENIZER"]
fn walking_cat_attention() -> TestResult<()> {
    compare_attention(
        [
            Attention::Bf16Wmma,
            Attention::KitchenInt8,
            Attention::KitchenSol,
        ],
        false,
    )
}

#[test]
#[ignore = "idle gfx1100, TELA_VIDEO_DIT, TELA_TEXT_ENCODER and TELA_TOKENIZER"]
fn walking_cat_sol_layout() -> TestResult<()> {
    compare_attention([Attention::KitchenSol, Attention::KitchenSolTiled], true)
}

#[test]
#[ignore = "idle gfx1100, TELA_VIDEO_DIT, TELA_TEXT_ENCODER and TELA_TOKENIZER"]
fn walking_cat_dense_layout() -> TestResult<()> {
    compare_attention([Attention::KitchenInt8, Attention::KitchenInt8Tiled], true)
}

fn compare_attention<const N: usize>(
    modes: [Attention; N],
    same_layout_math: bool,
) -> TestResult<()> {
    if env::var_os("TELA_BLOCK_TRACE").is_some() {
        return Err("unset TELA_BLOCK_TRACE for event runs".into());
    }
    crate::select_device(0)?;
    let st = MappedSafeTensors::open(env::var("TELA_VIDEO_DIT")?)?;
    let model = VideoDit::inspect(&st)?;
    let (mut runner, cond, step) = first_step(&st, &model)?;
    let rows = cond.layout.rows();
    let execution = runner.cache.execution;
    let block = VideoBlock::upload_with(&st, &model, 0, execution)?;
    runner.scratch.capture_video_attention = true;
    block.forward(
        &mut runner.hidden,
        &cond.layout,
        &mut runner.scratch,
        step.video,
        step.audio,
    )?;
    crate::try_device_wait()?;
    let region = runner.scratch.video_region;
    assert_eq!(
        region,
        Region {
            start: 446,
            end: 35337
        }
    );
    let (q, k, v, scratch) = runner.scratch.captured_video_qkv();
    let n = rows * INNER;
    let poison = vec![0x7fc1u16; n + 256];
    let mut outputs = (0..N)
        .map(|_| DeviceBuffer::upload(&poison))
        .collect::<Result<Vec<_>>>()?;
    drop(poison);
    let timer = Events::<2>::new()?;
    let mut times: [Vec<f64>; N] = std::array::from_fn(|_| Vec::with_capacity(20));
    let mut routed = None;
    for rep in 0..25 {
        for j in 0..N {
            let i = (j + rep) % N;
            timer.mark(0)?;
            if let Some(mode) = Kernel::for_attention(modes[i]) {
                video_kitchen::run(
                    mode,
                    Query::Preserve(q),
                    k,
                    v,
                    Some(&mut outputs[i]),
                    scratch,
                    rows,
                    HEADS,
                    region,
                )?;
            } else {
                crate::attn_bf16::prefetch(
                    q,
                    k,
                    v,
                    &mut outputs[i],
                    scratch,
                    rows,
                    HEADS,
                    1. / (HEAD_DIM as f32).sqrt(),
                )?;
            }
            timer.mark(1)?;
            timer.finish()?;
            if rep >= 5 {
                let ms = timer.ms(0, 1)?;
                if ms <= 0. {
                    return Err("unresolved HIP time".into());
                }
                times[i].push(ms);
            }
            if matches!(modes[i], Attention::KitchenSol | Attention::KitchenSolTiled)
                && (rep == 0 || rep == 24)
            {
                let fraction = video_kitchen::routed_fraction(scratch, rows, HEADS, region, false)?;
                if routed
                    .replace(fraction)
                    .is_some_and(|prior| prior != fraction)
                {
                    return Err("unstable SOL routing".into());
                }
            }
        }
    }
    let mut reference = vec![0u16; n + 256];
    outputs[0].download(&mut reference)?;
    if reference[..n].iter().any(|x| x & 0x7f80 == 0x7f80) {
        return Err("nonfinite baseline".into());
    }
    let mut got = vec![0u16; n + 256];
    for (i, mode) in modes.into_iter().enumerate() {
        outputs[i].download(&mut got)?;
        if got[n..].iter().any(|&v| v != 0x7fc1) || got[..n].iter().any(|v| v & 0x7f80 == 0x7f80) {
            return Err(format!("{mode:?} output guard or nonfinite value").into());
        }
        if same_layout_math {
            if let Some(index) = got.iter().zip(&reference).position(|(a, b)| a != b) {
                return Err(format!(
                    "{mode:?} layout differs at {index}: {} vs {}",
                    reference[index], got[index]
                )
                .into());
            }
            continue;
        }
        let quality = crate::attention_probe::errors(&reference[..n], &got[..n]);
        let prefix = region.start * INNER;
        let prefix_quality = crate::attention_probe::errors(&reference[..prefix], &got[..prefix]);
        eprintln!(
            "TPES_CK_ATTN {}",
            serde_json::json!({"shape":[1312,736,120],"rows":rows,"heads":HEADS,"padded":124,"input":"fl2va-cat-seed12345-step1-block0-post-rope","gemm":format!("{:?}",execution.kernel),"mode":mode.name(),"runs":20,"warmup":5,"hip_ms":stats(&times[i]),"quality_vs_bf16_wmma":quality,"prefix_quality":prefix_quality,"exact_block_fraction":if mode==Attention::KitchenSol{routed}else{Some(1.)},"workspace_bytes":Kernel::for_attention(mode).map(|m|m.bytes(rows)).transpose()?.unwrap_or(rows.next_multiple_of(32)*INNER*2)})
        );
    }
    if same_layout_math {
        let baseline = stats(&times[0]);
        let tiled = stats(&times[1]);
        let dense = modes[0] == Attention::KitchenInt8;
        let label = if dense {
            "TPES_CK_DENSE_LAYOUT"
        } else {
            "TPES_CK_LAYOUT"
        };
        let fraction = if dense {
            1.
        } else {
            routed.ok_or("missing SOL route count")?
        };
        eprintln!(
            "{label} {}",
            serde_json::json!({
                "shape":[1312,736,120],"padded":124,"rows":rows,"heads":HEADS,"elements":n,
                "input":"fl2va-cat-seed12345-step1-block0-post-rope","gemm":format!("{:?}",execution.kernel),
                "exact_block_fraction":fraction,"warmup":5,"runs":20,"exact":true,
                "baseline":modes[0].name(),"tiled":modes[1].name(),
                "baseline_ms":baseline,"tiled_ms":tiled
            })
        );
    }
    Ok(())
}

/// A comparison against all-key SOL separates attention quantization from
/// the pooled tail error. All variants see the exact same Q/K/V.
#[test]
#[ignore = "idle gfx1100, TELA_VIDEO_DIT, TELA_TEXT_ENCODER and TELA_TOKENIZER"]
fn walking_cat_sol_thresholds() -> TestResult<()> {
    use crate::attention_probe::errors;
    if env::var_os("TELA_BLOCK_TRACE").is_some() {
        return Err("unset TELA_BLOCK_TRACE for event runs".into());
    }
    crate::select_device(0)?;
    let st = MappedSafeTensors::open(env::var("TELA_VIDEO_DIT")?)?;
    let model = VideoDit::inspect(&st)?;
    let (mut runner, cond, step) = first_step(&st, &model)?;
    let rows = cond.layout.rows();
    let block = VideoBlock::upload_with(&st, &model, 0, runner.cache.execution)?;
    runner.scratch.capture_video_attention = true;
    block.forward(
        &mut runner.hidden,
        &cond.layout,
        &mut runner.scratch,
        step.video,
        step.audio,
    )?;
    crate::try_device_wait()?;
    let region = runner.scratch.video_region;
    let (q, k, v, scratch) = runner.scratch.captured_video_qkv();
    let n = rows * INNER;
    let mut reference = vec![0x7fc1u16; n + 256];
    let mut out = DeviceBuffer::upload(&reference)?;
    crate::attn_bf16::prefetch(
        q,
        k,
        v,
        &mut out,
        scratch,
        rows,
        HEADS,
        1. / (HEAD_DIM as f32).sqrt(),
    )?;
    out.download(&mut reference)?;
    let check_output = |data: &[u16]| -> Result<()> {
        if data[n..].iter().any(|&v| v != 0x7fc1) || data[..n].iter().any(|v| v & 0x7f80 == 0x7f80)
        {
            return Err("invalid SOL threshold output or guard".into());
        }
        Ok(())
    };
    check_output(&reference)?;
    let variants = [None, Some(0.), Some(0.5), Some(1.)];
    let mut times: [Vec<f64>; 4] = Default::default();
    let mut coverage = [0.; 4];
    let timer = Events::<2>::new()?;
    let mut run = |i: usize, out: &mut DeviceBuffer| -> Result<f64> {
        timer.mark(0)?;
        video_kitchen::run_routed(
            Kernel::Sol,
            Query::Preserve(q),
            k,
            v,
            Some(out),
            scratch,
            rows,
            HEADS,
            region,
            variants[i],
        )?;
        timer.mark(1)?;
        timer.finish()?;
        let ms = timer.ms(0, 1)?;
        if ms <= 0. {
            return Err("invalid SOL timing".into());
        }
        Ok(ms)
    };
    for rep in 0..25 {
        for offset in 0..4 {
            let i = (rep + offset) % 4;
            let ms = run(i, &mut out)?;
            if rep >= 5 {
                times[i].push(ms);
            }
        }
    }
    drop(run);
    let mut dense = Vec::new();
    let mut got = vec![0x7fc1u16; n + 256];
    for (i, &tau) in variants.iter().enumerate() {
        // Poison the output between methods. These checks run after timing.
        got.fill(0x7fc1);
        out.write_slice(0, &got)?;
        video_kitchen::run_routed(
            Kernel::Sol,
            Query::Preserve(q),
            k,
            v,
            Some(&mut out),
            scratch,
            rows,
            HEADS,
            region,
            tau,
        )?;
        out.download(&mut got)?;
        check_output(&got)?;
        coverage[i] = video_kitchen::routed_fraction(scratch, rows, HEADS, region, false)?;
        if i == 0 {
            assert_eq!(coverage[i], 1.);
            dense = got.clone();
        } else if coverage[i] > coverage[i - 1] {
            return Err("nonmonotonic SOL block count".into());
        }
        let protected = region.start.div_ceil(64) * 64 * INNER;
        if got[..protected] != dense[..protected] {
            return Err("SOL threshold changed protected queries".into());
        }
        eprintln!(
            "TPES_CK_TAU {}",
            serde_json::json!({
                "shape":[1312,736,120],"padded":124,"rows":rows,"heads":HEADS,"input":"fl2va-cat-seed12345-step1-block0-post-rope",
                "tau":tau,"all_keys":tau.is_none(),"warmup":5,"runs":20,"hip_ms":stats(&times[i]),
                "exact_block_fraction":coverage[i],"protected_rows":protected/INNER,"protected_exact":true,
                "quality_vs_bf16_wmma":errors(&reference[..n],&got[..n]),"quality_vs_sol_all_keys":errors(&dense[..n],&got[..n])
            })
        );
    }
    Ok(())
}

fn first_step<'a>(
    st: &'a MappedSafeTensors,
    model: &'a VideoDit,
) -> TestResult<(Denoiser<'a>, Condition, tela_core::video::VideoStep)> {
    let g = Geometry::new(1312, 736, 120)?;
    let text = cat_condition(st)?;
    let cond = Condition::new(st, model, &g, &text, None)?;
    let rows = cond.layout.rows();
    assert_eq!(rows, 35337);
    let execution = VideoExecution::from_env()?;
    let mut plan = VideoPlan::new(rows, 4096)?.reuse_packed_v();
    for kernel in [Kernel::Dense, Kernel::Sol] {
        plan.shared = plan.shared.max(kernel.bytes(rows)?);
    }
    if working_bytes(plan) + slot_bytes(model)? + 3 * rows * INNER * 2 + VIDEO_RESERVE
        > crate::vram_info().0 as usize
    {
        return Err("not enough free VRAM for comparison".into());
    }
    let latent = Latents {
        video: noise(g.video_rows * 96, 0, 12345),
        audio: noise(g.audio_ticks * 64, 1, 12345),
    };
    let mut runner = Denoiser::new(
        st,
        model,
        &g,
        &latent,
        rows,
        false,
        BlockCache {
            plan: Some(plan),
            execution,
            attention: Attention::Bf16Wmma,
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
    Ok((runner, cond, step))
}

/// Keep the layer input identical for every method. Continue the trajectory
/// with the BF16 reference result. Only the resident block is inside Events.
#[test]
#[ignore = "idle gfx1100, TELA_VIDEO_DIT, TELA_TEXT_ENCODER and TELA_TOKENIZER"]
fn walking_cat_depths() -> TestResult<()> {
    if env::var_os("TELA_BLOCK_TRACE").is_some() {
        return Err("unset TELA_BLOCK_TRACE for event runs".into());
    }
    crate::select_device(0)?;
    let st = MappedSafeTensors::open(env::var("TELA_VIDEO_DIT")?)?;
    let model = VideoDit::inspect(&st)?;
    let (mut runner, cond, step) = first_step(&st, &model)?;
    let rows = cond.layout.rows();
    let n = rows * HIDDEN;
    let modes = [
        Attention::Bf16Wmma,
        Attention::KitchenInt8,
        Attention::KitchenSol,
    ];
    let timer = Events::<2>::new()?;
    let mut candidate = DeviceBuffer::new(n * 2)?;
    let mut input = DeviceBuffer::new(n * 2)?;
    let mut expected = vec![0u16; n];
    let mut got = vec![0u16; n];
    for index in 0..BLOCKS {
        let block = VideoBlock::upload_with(&st, &model, index, runner.cache.execution)?;
        runner.scratch.kernels.attention = Attention::Bf16Wmma;
        let test = matches!(index, 0 | 24 | 49);
        if test {
            crate::device_copy(&runner.hidden, &mut input, n)?;
        }
        block.forward(
            &mut runner.hidden,
            &cond.layout,
            &mut runner.scratch,
            step.video,
            step.audio,
        )?;
        if !test {
            continue;
        }
        runner.hidden.download(&mut expected)?;
        if expected.iter().any(|x| x & 0x7f80 == 0x7f80) {
            return Err(format!("invalid baseline at layer {index}").into());
        }
        let mut times: [Vec<f64>; 3] = Default::default();
        let mut quality: [serde_json::Value; 3] = Default::default();
        runner.scratch.sol_fraction = None;
        for rep in 0..8 {
            for offset in 0..3 {
                let i = (rep + offset) % 3;
                crate::device_copy(&input, &mut candidate, n)?;
                runner.scratch.kernels.attention = modes[i];
                runner.scratch.measure_sol_routes = rep == 0 && modes[i] == Attention::KitchenSol;
                timer.mark(0)?;
                block.forward(
                    &mut candidate,
                    &cond.layout,
                    &mut runner.scratch,
                    step.video,
                    step.audio,
                )?;
                timer.mark(1)?;
                timer.finish()?;
                if rep >= 3 {
                    times[i].push(timer.ms(0, 1)?);
                }
                if rep == 7 {
                    candidate.download(&mut got)?;
                    if got.iter().any(|x| x & 0x7f80 == 0x7f80) || (i == 0 && got != expected) {
                        return Err(format!(
                            "invalid or unstable output at layer {index} {:?}",
                            modes[i]
                        )
                        .into());
                    }
                    let error = |a: usize, b: usize| {
                        crate::attention_probe::errors(
                            &expected[a * HIDDEN..b * HIDDEN],
                            &got[a * HIDDEN..b * HIDDEN],
                        )
                    };
                    let start = runner.scratch.video_region.start;
                    quality[i] = serde_json::json!({"text":error(0,32),"audio":error(32,start),"video":error(start,rows)});
                }
            }
        }
        let fraction = runner
            .scratch
            .sol_fraction
            .ok_or("missing SOL route count")?;
        for (i, mode) in modes.iter().enumerate() {
            eprintln!(
                "TPES_CK_BLOCK {}",
                serde_json::json!({"shape":[1312,736,120],"rows":rows,"padded":124,"layer":index,"input":"fl2va-cat-seed12345-step1-bf16-wmma-trajectory","attention":mode.name(),"exact_block_fraction":if *mode==Attention::KitchenSol{fraction}else{1.},"kernel":format!("{:?}",runner.cache.execution.kernel),"tile":4096,"reuse_v":true,"runs":5,"warmup":3,"hip_ms":stats(&times[i]),"relative_to_bf16_wmma":quality[i]})
            );
        }
    }
    Ok(())
}

/// Compare weight storage independently of attention numerics. Use a new
/// streamed upload between forwards so it overwrites the same QKV scratch
/// that the prior block used for attention and the MLP. Only the Vector +
/// BF16 result advances the reference trajectory to the next layer.
#[test]
#[ignore = "idle gfx1100, TELA_VIDEO_DIT, TELA_TEXT_ENCODER and TELA_TOKENIZER"]
fn walking_cat_staged_panels() -> TestResult<()> {
    use crate::video_int4::Kernel as Gemm;
    crate::select_device(0)?;
    let path =
        std::path::PathBuf::from(env::var_os("TELA_VIDEO_DIT").ok_or("missing TELA_VIDEO_DIT")?);
    let st = MappedSafeTensors::open(&path)?;
    let model = VideoDit::inspect(&st)?;
    let (mut runner, cond, step) = first_step(&st, &model)?;
    let rows = cond.layout.rows();
    let n = rows * HIDDEN;
    let plan = runner.cache.plan.ok_or("missing workspace plan")?;
    if !plan.reuse_v || !runner.scratch.video_prefetch {
        return Err("expected tiled V reuse and BF16 WMMA prefetch".into());
    }
    // Two preloaded blocks plus one ordinary and one candidate block. Allow
    // a temporary raw projection for the non-staged upload on top of that.
    let panels = VideoExecution {
        kernel: Gemm::Panels,
        pinned: true,
        ..runner.cache.execution
    };
    if 4 * slot_bytes(&model)? + panels.panel_bytes() + 2 * n + VIDEO_RESERVE
        > crate::vram_info().0 as usize
    {
        return Err("insufficient free VRAM for paired panel probe".into());
    }
    let pinned = crate::video_preload::load(
        &path,
        &st,
        &model,
        panels,
        2,
        runner.scratch.stream_temp().0,
        None,
    )?;
    if pinned.len() != 2 {
        return Err("pinned preload unavailable".into());
    }
    let mut output = DeviceBuffer::new(n * 2)?;
    let mut reference = vec![0u16; n];
    let mut actual = vec![0u16; n];
    for (layer, resident) in pinned.iter().enumerate() {
        let vector = VideoBlock::upload_with(
            &st,
            &model,
            layer,
            VideoExecution {
                kernel: Gemm::Vector,
                ..panels
            },
        )?;
        // Finish with BF16 so the next layer takes the dense BF16 trajectory.
        for (attention, tiled) in [
            (Attention::KitchenInt8, Attention::KitchenInt8Tiled),
            (Attention::KitchenSol, Attention::KitchenSolTiled),
            (Attention::Bf16Wmma, Attention::Bf16Wmma),
        ] {
            let mut run = |block: &VideoBlock,
                           mode: Attention,
                           scratch: &mut DevBlockScratch,
                           dst: &mut [u16]|
             -> Result<()> {
                crate::device_copy(&runner.hidden, &mut output, n)?;
                scratch.kernels.attention = mode;
                block.forward(&mut output, &cond.layout, scratch, step.video, step.audio)?;
                output.download(dst)?;
                Ok(())
            };
            run(&vector, attention, &mut runner.scratch, &mut reference)?;
            if reference.iter().any(|x| x & 0x7f80 == 0x7f80) {
                return Err(format!("nonfinite reference at {layer} {attention:?}").into());
            }
            let mut compare = |block: &VideoBlock,
                               mode: Attention,
                               scratch: &mut DevBlockScratch,
                               source: &str|
             -> Result<()> {
                run(block, mode, scratch, &mut actual)?;
                if let Some(at) = actual.iter().zip(&reference).position(|(a, b)| a != b) {
                    return Err(format!(
                        "{source} layer={layer} {mode:?} differs at {at}: {} vs {}",
                        actual[at], reference[at]
                    ));
                }
                Ok(())
            };
            {
                let rank = VideoBlock::upload_with(
                    &st,
                    &model,
                    layer,
                    VideoExecution {
                        kernel: Gemm::Rank4x4,
                        ..panels
                    },
                )?;
                compare(&rank, attention, &mut runner.scratch, "rank4x4")?;
            }
            compare(resident, attention, &mut runner.scratch, "pinned panels")?;
            if attention != tiled {
                compare(
                    resident,
                    tiled,
                    &mut runner.scratch,
                    "pinned panels + tiled V",
                )?;
            }
            let streamed = VideoBlock::upload_staged(
                &st,
                &model,
                layer,
                panels,
                None,
                Some(runner.scratch.stream_temp().0),
            )?;
            compare(&streamed, tiled, &mut runner.scratch, "streamed panels")?;
            eprintln!(
                "TPES_CK_STAGED {}",
                serde_json::json!({
                    "input":"fl2va-cat-seed12345-step1-bf16-wmma-trajectory","shape":[1312,736,120],"padded":124,
                    "rows":rows,"layer":layer,"tile":plan.tile,"reuse_v":plan.reuse_v,"preloaded":pinned.len(),
                    "attention":attention.name(),"candidate_attention":tiled.name(),"elements":n,"exact":true,
                    "baseline":"Vector","rank4x4":true,"panels_pinned":true,"panels_streamed":true
                })
            );
        }
        // The final streamed result is bit-identical to the Vector baseline.
        crate::device_copy(&output, &mut runner.hidden, n)?;
    }
    Ok(())
}

/// Exercise the actual input/output projection widths without a sampling
/// update. The final heads deliberately consume the first block's result,
/// not a 50-block prediction. Only one GPU workspace is live at a time.
#[test]
#[ignore = "idle gfx1100, TELA_VIDEO_DIT, TELA_TEXT_ENCODER and TELA_TOKENIZER"]
fn walking_cat_compact() -> TestResult<()> {
    compare_workspace(Packing::V)
}

#[test]
#[ignore = "idle gfx1100, TELA_VIDEO_DIT, TELA_TEXT_ENCODER and TELA_TOKENIZER"]
fn walking_cat_dual_workspace() -> TestResult<()> {
    compare_workspace(Packing::Kv)
}

#[test]
#[ignore = "idle gfx1100, TELA_VIDEO_DIT, TELA_TEXT_ENCODER and TELA_TOKENIZER"]
fn walking_cat_sol_live_workspace() -> TestResult<()> {
    compare_workspace(Packing::KvLive)
}

// Compare only adjacent layouts. No GEMM change within a pair.
fn compare_workspace(target: Packing) -> TestResult<()> {
    use crate::video_int4::Kernel as Gemm;
    let (baseline, label) = match target {
        Packing::V => (Packing::Separate, "TPES_CK_COMPACT"),
        Packing::Kv => (Packing::V, "TPES_CK_DUAL"),
        Packing::KvLive => (Packing::Kv, "TPES_CK_SOL_LIVE"),
        Packing::Separate => return Err("missing compact candidate".into()),
    };
    let dual = target != Packing::V;
    crate::select_device(0)?;
    let st = MappedSafeTensors::open(env::var("TELA_VIDEO_DIT")?)?;
    let model = VideoDit::inspect(&st)?;
    let g = Geometry::new(1312, 736, 120)?;
    let text = cat_condition(&st)?;
    let cond = Condition::new(&st, &model, &g, &text, None)?;
    let rows = cond.layout.rows();
    assert_eq!(rows, 35337);
    let base = VideoExecution {
        chunk: Chunk::Fixed(4096),
        reuse_v: true,
        kernel: if dual { Gemm::PanelsQS } else { Gemm::Panels },
        ..VideoExecution::from_env()?
    };
    base.validate_model(&model)?;
    let latent = Latents {
        video: noise(g.video_rows * 96, 0, 12345),
        audio: noise(g.audio_ticks * 64, 1, 12345),
    };
    let step = tela_core::video::euler_grid(25, 6., 3.)?[0];
    let t = Timestep {
        video: step.video,
        audio: step.audio,
        audio_scale: step.audio_scale,
    };
    let mut expected = vec![0u16; rows * HIDDEN];
    let mut actual = vec![0u16; rows * HIDDEN];
    for attention in [
        Attention::KitchenInt8,
        Attention::KitchenInt8Tiled,
        Attention::KitchenSol,
        Attention::KitchenSolTiled,
    ] {
        let ck = Kernel::for_attention(attention).unwrap();
        if target == Packing::KvLive && !ck.routed() {
            continue;
        }
        let mut old_bytes = 0;
        let mut old_shared = 0;
        let mut old_tile = 0;
        let mut counts = None;
        let mut embedded = vec![0u16; rows * HIDDEN];
        let mut video = Vec::new();
        let mut audio = Vec::new();
        let mut routes = None;
        for ck_packing in [baseline, target] {
            let candidate = ck_packing == target;
            let execution = VideoExecution { ck_packing, ..base };
            let free = crate::vram_info().0 as usize;
            let (plan, budget) =
                VideoMemory::attention_plan(&model, rows, attention, free, None, execution)?;
            if budget.resident_blocks(free, None).is_none() {
                return Err("not enough free VRAM for one CK block".into());
            }
            assert_eq!(plan.ck_packing, ck_packing);
            assert!(plan.reuse_v && plan.tile == 4096);
            let tile = stream_tile(g.video_rows, plan.shared)? as usize;
            assert_eq!(tile < g.video_rows, ck_packing.compact());
            let mut runner = Denoiser::new(
                &st,
                &model,
                &g,
                &latent,
                rows,
                false,
                BlockCache {
                    plan: Some(plan),
                    execution,
                    attention,
                    ..Default::default()
                },
            )?;
            let (allocated, shared) = runner.scratch.video_allocations();
            assert_eq!((allocated, shared), (budget.scratch_bytes, plan.shared));
            runner.embed_inputs(&cond, t)?;
            runner.hidden.download(&mut actual)?;
            if !candidate {
                embedded.copy_from_slice(&actual);
            } else if actual != embedded {
                return Err(format!("{attention:?} compact input projection changed").into());
            }
            let block = VideoBlock::upload_staged(
                &st,
                &model,
                0,
                execution,
                None,
                Some(runner.scratch.stream_temp().0),
            )?;
            runner.scratch.measure_sol_routes = ck.routed();
            if dual && ck.routed() {
                runner.scratch.sol_counts = Some(Vec::new());
            }
            block.forward(
                &mut runner.hidden,
                &cond.layout,
                &mut runner.scratch,
                t.video,
                t.audio,
            )?;
            runner.hidden.download(&mut actual)?;
            if actual.iter().any(|x| x & 0x7f80 == 0x7f80) {
                return Err("nonfinite video block".into());
            }
            runner.project_heads(&cond, false, t)?;
            let output = |b: &DeviceBuffer| -> Result<Vec<u32>> {
                Ok(download_finite(b)?.into_iter().map(f32::to_bits).collect())
            };
            if !candidate {
                old_bytes = allocated;
                old_shared = shared;
                old_tile = tile;
                counts = runner.scratch.sol_counts.take();
                routes = runner.scratch.sol_fraction;
                expected.copy_from_slice(&actual);
                video = output(&runner.video.positive)?;
                audio = output(&runner.audio.positive)?;
                continue;
            }
            if let Some(i) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
                return Err(format!("{attention:?} compact block changed at {i}").into());
            }
            if output(&runner.video.positive)? != video
                || output(&runner.audio.positive)? != audio
                || counts != runner.scratch.sol_counts
                || routes != runner.scratch.sol_fraction
            {
                return Err(format!("{attention:?} compact heads or routing changed").into());
            }
            assert_eq!(routes.is_some(), runner.scratch.measure_sol_routes);
            let saved = old_bytes.checked_sub(allocated).ok_or("scratch grew")?;
            assert_eq!(saved, old_shared - shared);
            if dual {
                let expected_saving = if target == Packing::KvLive {
                    33_116_160
                } else if ck.routed() {
                    35392 * INNER
                } else {
                    rows * INNER
                };
                assert_eq!(saved, expected_saving);
                assert_eq!(
                    counts.as_ref().map(Vec::len),
                    ck.routed().then_some(HEADS * rows.div_ceil(64))
                );
            } else {
                assert!(saved >= 35392 * INNER);
            }
            eprintln!(
                "{label} {}",
                serde_json::json!({
                    "shape":[1312,736,120],"padded":124,"rows":rows,"input":"fl2va-cat-seed12345-step1-block0-with-heads",
                    "attention":attention.name(),"kernel":execution.gemm_name(),"reuse_v":true,"tile":plan.tile,"io_tile":tile,
                    "baseline_io_tile":old_tile,"baseline_reuses_q":baseline.compact(),"packed_k_in_q":dual,
                    "baseline_packing":baseline.name(),"ck_packing":target.name(),
                    "route_counts_checked":counts.as_ref().map_or(0, Vec::len),
                    "embedding_exact":true,"block_exact":true,"heads_exact":true,"elements":actual.len(),
                    "video_values":video.len(),"audio_values":audio.len(),"exact_block_fraction":routes.unwrap_or(1.),
                    "baseline_bytes":old_bytes,"compact_bytes":allocated,"baseline_shared_bytes":old_shared,
                    "compact_shared_bytes":shared,"allocations_checked":true,"saved_bytes":saved
                })
            );
        }
    }
    Ok(())
}

/// Keep all keys in raster order. Compare routing at the same two tau
/// values on identical post-RoPE tensors. Map upload and readback are outside
/// events; the gather, centroid computation and output scatter are timed.
#[test]
#[ignore = "idle gfx1100, TELA_VIDEO_DIT, TELA_TEXT_ENCODER and TELA_TOKENIZER"]
fn walking_cat_sol_spatial() -> TestResult<()> {
    use crate::{attention_probe::errors, video_kitchen::spatial::Spatial};
    if ["TELA_BLOCK_TRACE", "TELA_SYNC_BLOCK"]
        .iter()
        .any(|s| env::var_os(s).is_some())
    {
        return Err("unset block tracing and synchronization for event runs".into());
    }
    crate::select_device(0)?;
    let st = MappedSafeTensors::open(env::var("TELA_VIDEO_DIT")?)?;
    let model = VideoDit::inspect(&st)?;
    let (mut runner, cond, step) = first_step(&st, &model)?;
    let rows = cond.layout.rows();
    let kernel = runner.cache.execution.kernel;
    let block = VideoBlock::upload_with(&st, &model, 0, runner.cache.execution)?;
    runner.scratch.capture_video_attention = true;
    block.forward(
        &mut runner.hidden,
        &cond.layout,
        &mut runner.scratch,
        step.video,
        step.audio,
    )?;
    crate::try_device_wait()?;
    let region = runner.scratch.video_region;
    assert_eq!(
        region,
        Region {
            start: 446,
            end: 35337
        }
    );
    let (q, k, v, scratch) = runner.scratch.captured_video_qkv();
    let maps = [
        None,
        Some(Spatial::new(rows, region, 41, 23, 4)?),
        Some(Spatial::new(rows, region, 41, 23, 8)?),
    ];
    let n = rows * INNER;
    let guard = 0x7fc1u16;
    let mut bf = vec![guard; n + 256];
    let mut out = DeviceBuffer::upload(&bf)?;
    let check = |x: &[u16]| -> Result<()> {
        if x[..n].iter().any(|&v| v & 0x7f80 == 0x7f80) || x[n..].iter().any(|&v| v != guard) {
            return Err("invalid spatial result or guard".into());
        }
        Ok(())
    };
    crate::attn_bf16::prefetch(
        q,
        k,
        v,
        &mut out,
        scratch,
        rows,
        HEADS,
        1. / (HEAD_DIM as f32).sqrt(),
    )?;
    out.download(&mut bf)?;
    check(&bf)?;
    let mut got = vec![guard; n + 256];
    let mut all = Vec::new();
    let mut launch = |i: usize,
                      tau: Option<f32>,
                      out: &mut DeviceBuffer,
                      scratch: &mut DeviceBuffer|
     -> Result<()> {
        let query = match &maps[i] {
            None => Query::Preserve(q),
            Some(map) => Query::Spatial(q, map),
        };
        video_kitchen::run_routed(
            Kernel::SolTiled,
            query,
            k,
            v,
            Some(out),
            scratch,
            rows,
            HEADS,
            region,
            tau,
        )
    };
    for i in 0..3 {
        got.fill(guard);
        out.write_slice(0, &got)?;
        launch(i, None, &mut out, scratch)?;
        out.download(&mut got)?;
        check(&got)?;
        assert_eq!(
            video_kitchen::routed_fraction(scratch, rows, HEADS, region, false)?,
            1.
        );
        if i == 0 {
            all = got.clone();
        } else if got != all {
            return Err(format!("spatial all-key control differs at variant {i}").into());
        }
    }
    let timer = Events::<2>::new()?;
    let mut times: [Vec<f64>; 6] = Default::default();
    let tau = |i: usize| if i < 3 { 0.5 } else { 1. };
    let mut fractions = [0.; 6];
    for rep in 0..25 {
        for j in 0..6 {
            let i = (rep + j) % 6;
            timer.mark(0)?;
            launch(i % 3, Some(tau(i)), &mut out, scratch)?;
            timer.mark(1)?;
            timer.finish()?;
            if rep == 0 {
                fractions[i] = video_kitchen::routed_fraction(scratch, rows, HEADS, region, false)?;
            }
            if rep >= 5 {
                let ms = timer.ms(0, 1)?;
                if ms <= 0. {
                    return Err("unresolved SOL spatial interval".into());
                }
                times[i].push(ms);
            }
        }
    }
    let protected = region.start.next_multiple_of(64) * INNER;
    for i in 0..6 {
        got.fill(guard);
        out.write_slice(0, &got)?;
        launch(i % 3, Some(tau(i)), &mut out, scratch)?;
        out.download(&mut got)?;
        check(&got)?;
        let fraction = video_kitchen::spatial::verify_routes(
            scratch,
            rows,
            HEADS,
            region,
            maps[i % 3].as_ref(),
        )?;
        if fraction != fractions[i]
            || (i >= 3 && fraction > fractions[i - 3])
            || got[..protected] != all[..protected]
        {
            return Err(
                format!("spatial coverage or protected output invalid for variant {i}").into(),
            );
        }
        let first = region.start * INNER;
        eprintln!(
            "TPES_CK_SPATIAL {}",
            serde_json::json!({
                "shape":[1312,736,120],"padded":124,"rows":rows,"heads":HEADS,"input":"fl2va-cat-seed12345-step1-block0-post-rope",
                "gemm":format!("{kernel:?}"),"attention":"ck-sol-tiled","band":([0,4,8][i%3]),"tau":tau(i),"map_bytes":maps[i%3].as_ref().map_or(0,Spatial::bytes),
                "all_keys_exact":true,"routes_checked":true,"protected_exact":true,"protected_rows":protected/INNER,"elements":n,
                "warmup":5,"runs":20,"hip_ms":stats(&times[i]),"exact_block_fraction":fraction,
                "video_vs_bf16_wmma":errors(&bf[first..n],&got[first..n]),"video_vs_sol_all_keys":errors(&all[first..n],&got[first..n])
            })
        );
    }
    Ok(())
}

/// Adapt on 512 target rows only. The full SOL and BF16 controls are for
/// offline verification: neither is passed to the timed adaptive kernels.
#[test]
#[ignore = "idle gfx1100, TELA_VIDEO_DIT, TELA_TEXT_ENCODER and TELA_TOKENIZER"]
fn walking_cat_sol_heads() -> TestResult<()> {
    compare_head_budgets(HeadProbe::Full)
}

#[test]
#[ignore = "idle gfx1100, TELA_VIDEO_DIT, TELA_TEXT_ENCODER and TELA_TOKENIZER"]
fn walking_cat_sol_tiers() -> TestResult<()> {
    compare_head_budgets(HeadProbe::Tiers)
}

#[test]
#[ignore = "idle gfx1100, TELA_VIDEO_DIT, TELA_TEXT_ENCODER and TELA_TOKENIZER"]
fn walking_cat_sol_pilot_depths() -> TestResult<()> {
    compare_head_budgets(HeadProbe::Depths)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HeadProbe {
    Full,
    Tiers,
    Depths,
}

fn compare_head_budgets(probe: HeadProbe) -> TestResult<()> {
    if ["TELA_BLOCK_TRACE", "TELA_SYNC_BLOCK"]
        .iter()
        .any(|s| env::var_os(s).is_some())
    {
        return Err("disable block tracing and synchronization".into());
    }
    crate::select_device(0)?;
    let st = MappedSafeTensors::open(env::var("TELA_VIDEO_DIT")?)?;
    let model = VideoDit::inspect(&st)?;
    let (mut runner, cond, step) = first_step(&st, &model)?;
    let last = if probe == HeadProbe::Depths {
        BLOCKS - 1
    } else {
        0
    };
    // Tiled capture returns after RoPE, before either residual write. The
    // probes write to a separate attention output, never to hidden or QKV.
    if runner
        .cache
        .plan
        .is_none_or(|plan| plan.tile >= cond.layout.rows())
    {
        return Err("head probe requires a tiled read-only QKV capture".into());
    }
    for layer in 0..=last {
        let block = VideoBlock::upload_with(&st, &model, layer, runner.cache.execution)?;
        if matches!(layer, 0 | 24 | 49) {
            runner.scratch.capture_video_attention = true;
            block.forward(
                &mut runner.hidden,
                &cond.layout,
                &mut runner.scratch,
                step.video,
                step.audio,
            )?;
            crate::try_device_wait()?;
            probe_head_layer(&mut runner, cond.layout.rows(), probe, layer)?;
            runner.scratch.capture_video_attention = false;
        }
        if layer < last {
            runner.scratch.kernels.attention = Attention::Bf16Wmma;
            block.forward(
                &mut runner.hidden,
                &cond.layout,
                &mut runner.scratch,
                step.video,
                step.audio,
            )?;
        }
    }
    Ok(())
}

fn probe_head_layer(
    runner: &mut Denoiser<'_>,
    rows: usize,
    probe: HeadProbe,
    layer: usize,
) -> TestResult<()> {
    use crate::video_kitchen::{heads, spatial};
    let kernel = runner.cache.execution.kernel;
    let tiered = probe != HeadProbe::Full;
    let region = runner.scratch.video_region;
    assert_eq!(
        region,
        Region {
            start: 446,
            end: 35337
        }
    );
    let blocks = heads::blocks(rows, region)?;
    let (q, k, v, work) = runner.scratch.captured_video_qkv();
    let n = rows * INNER;
    let guard = 0x7fc1u16;
    let mut got = vec![guard; n + 256];
    let mut out = DeviceBuffer::upload(&got)?;
    let mut meta = DeviceBuffer::new(HEADS * 8 + 256)?;
    meta.write_at(HEADS * 8, &[0x67; 256])?;
    let check = |data: &[u16]| -> Result<()> {
        if data[n..].iter().any(|&x| x != guard) || data[..n].iter().any(|x| x & 0x7f80 == 0x7f80) {
            return Err("bad head pilot guard or output".into());
        }
        Ok(())
    };
    crate::attn_bf16::prefetch(
        q,
        k,
        v,
        &mut out,
        work,
        rows,
        HEADS,
        1. / (HEAD_DIM as f32).sqrt(),
    )?;
    out.download(&mut got)?;
    check(&got)?;
    let bf = got[..n].to_vec();
    got.fill(guard);
    out.write_slice(0, &got)?;
    video_kitchen::run_routed(
        Kernel::SolTiled,
        Query::Preserve(q),
        k,
        v,
        Some(&mut out),
        work,
        rows,
        HEADS,
        region,
        None,
    )?;
    out.download(&mut got)?;
    check(&got)?;
    assert_eq!(spatial::verify_routes(work, rows, HEADS, region, None)?, 1.);
    let all = got[..n].to_vec();
    // (initial tau, selected heads, selected heads at tau=0, pilot blocks). None on
    // an adaptive entry means all-key promotion rather than re-routing.
    // The first three tier entries are also the per-head bitwise controls.
    let variants: &[(f32, usize, Option<usize>, usize)] = match probe {
        HeadProbe::Depths => &[
            (1., 0, None, 0),
            (0.5, 0, None, 0),
            (0., 0, None, 0),
            (1., 32, Some(12), 2),
            (1., 32, Some(12), 4),
            (1., 32, Some(12), 8),
        ],
        HeadProbe::Tiers => &[
            (1., 0, None, 0),
            (0.5, 0, None, 0),
            (0., 0, None, 0),
            (1., 12, Some(12), 8),
            (1., 32, Some(0), 8),
            (1., 32, Some(12), 8),
        ],
        HeadProbe::Full => &[
            (1., 0, None, 0),
            (1., 4, None, 8),
            (1., 8, None, 8),
            (0.5, 0, None, 0),
        ],
    };
    let label = match probe {
        HeadProbe::Full => "TPES_CK_HEADS",
        HeadProbe::Tiers => "TPES_CK_TIERS",
        HeadProbe::Depths => "TPES_CK_PILOT_DEPTH",
    };
    let input = if probe == HeadProbe::Depths {
        "fl2va-cat-seed12345-step1-bf16-wmma-trajectory"
    } else {
        "fl2va-cat-seed12345-step1-block0-post-rope"
    };
    let timer = Events::<2>::new()?;
    let mut intervals = vec![Vec::<f64>::new(); variants.len()];
    let mut launch = |i: usize,
                      work: &mut DeviceBuffer,
                      out: &mut DeviceBuffer,
                      meta: &mut DeviceBuffer|
     -> Result<()> {
        let (tau, budget, zero, samples) = variants[i];
        let query = if budget == 0 {
            Query::Preserve(q)
        } else {
            Query::Pilot {
                q,
                budget,
                zero,
                samples,
                stats: meta,
            }
        };
        video_kitchen::run_routed(
            Kernel::SolTiled,
            query,
            k,
            v,
            Some(out),
            work,
            rows,
            HEADS,
            region,
            Some(tau),
        )
    };
    let mut initial = vec![Vec::<u32>::new(); variants.len()];
    for rep in 0..25 {
        for j in 0..variants.len() {
            let i = (rep + j) % variants.len();
            timer.mark(0)?;
            launch(i, work, &mut out, &mut meta)?;
            timer.mark(1)?;
            timer.finish()?;
            if rep == 0 && variants[i].1 != 0 {
                initial[i].resize(HEADS * 2, 0);
                meta.download(&mut initial[i])?;
            }
            if rep >= 5 {
                let ms = timer.ms(0, 1)?;
                if ms <= 0. {
                    return Err("unresolved head pilot event".into());
                }
                intervals[i].push(ms);
            }
        }
    }
    let mut controls: [heads::Uniform; 3] = Default::default();
    let (mut sampled, mut held) = (Vec::new(), Vec::new());
    for (i, &(tau, budget, zero, samples)) in variants.iter().enumerate() {
        got.fill(guard);
        out.write_slice(0, &got)?;
        launch(i, work, &mut out, &mut meta)?;
        out.download(&mut got)?;
        check(&got)?;
        let data = &got[..n];
        let fraction = spatial::verify_routes(work, rows, HEADS, region, None)?;
        let counts = heads::counts(work, rows, HEADS)?;
        let protected = region.start.next_multiple_of(64) * INNER;
        if data[..protected] != all[..protected] {
            return Err("head pilot changed protected queries".into());
        }
        if i == 0 || (tiered && i < 3) {
            controls[i] = heads::Uniform {
                data: data.to_vec(),
                counts: counts.clone(),
            };
        }
        // Keep the original head-selection error separate from the actual
        // residual error: lower thresholds need not eliminate the whole tail.
        let routing_sse = if i == 0 {
            (sampled, held, _) = heads::energies(&all, data, HEADS, region)?;
            Some(held.iter().sum::<f64>())
        } else if tiered {
            Some(
                heads::energies(&all, data, HEADS, region)?
                    .1
                    .iter()
                    .sum::<f64>(),
            )
        } else {
            None
        };
        let active: Vec<_> = if samples == 0 {
            Vec::new()
        } else {
            heads::slots(samples)?
                .iter()
                .map(|&slot| blocks[slot])
                .collect()
        };
        let picked = if budget != 0 {
            let mut last = vec![0u32; 2 * HEADS];
            meta.download(&mut last)?;
            if last != initial[i] {
                return Err("unstable pilot scores or masks".into());
            }
            let subset;
            let scores = if samples == 8 {
                &sampled
            } else {
                subset = heads::pilot_scores(&all, &controls[0].data, HEADS, region, samples)?;
                &subset
            };
            let picked = heads::selected(&meta, scores, budget, zero.unwrap_or(0))?;
            if let Some(z) = zero {
                heads::verify_tiers(&controls, data, &counts, HEADS, &picked, z)?;
            } else {
                heads::verify_mix(
                    &controls[0].data,
                    &all,
                    data,
                    &controls[0].counts,
                    &counts,
                    HEADS,
                    &picked,
                )?;
            }
            picked
        } else {
            Vec::new()
        };
        let (_, errors, norm) = heads::energies(&bf, data, HEADS, region)?;
        if norm <= 0. {
            return Err("missing held-out video norm".into());
        }
        let held_l2 = (errors.iter().sum::<f64>() / norm).sqrt();
        // Each calibration query block evaluates both the original sparse
        // list and the full list, before the regular pass over all queries.
        let groups = rows.div_ceil(64);
        let pilot_pairs = if budget == 0 {
            0usize
        } else {
            controls[0]
                .counts
                .chunks_exact(groups)
                .map(|c| {
                    active
                        .iter()
                        .map(|&b| c[b] as usize + groups)
                        .sum::<usize>()
                })
                .sum()
        };
        let extra = pilot_pairs as f64 / (HEADS * groups * groups) as f64;
        eprintln!(
            "{label} {}",
            serde_json::json!({
                "input":input,"layer":layer,"active_blocks":active,"pilot_pairs":pilot_pairs,"shape":[1312,736,120],"padded":124,"rows":rows,"heads":HEADS,
                "attention":"ck-sol-tiled","gemm":format!("{kernel:?}"),"tau":tau,"budget":budget,"selected":picked,"zero_heads":zero,
                "sample_blocks":blocks,"held_out_rows":region.end-region.start-512,"protected_rows":protected/INNER,"protected_exact":true,
                "routes_checked":true,"mix_checked":budget!=0,"metadata_bytes":if budget==0 {0}else{HEADS*8},"warmup":5,"runs":20,"hip_ms":stats(&intervals[i]),
                "exact_block_fraction":fraction,"pilot_extra_fraction":extra,"total_block_fraction":fraction+extra,
                "held_out_l2_vs_bf16":held_l2,"held_out_routing_sse_share":heads::share(&held,&picked),
                "best_possible_sse_share":heads::best_share(&held,budget),"held_out_routing_sse":routing_sse,
                "video_vs_bf16_wmma":crate::attention_probe::errors(&bf[region.start*INNER..],&data[region.start*INNER..])
            })
        );
    }
    Ok(())
}

/// Identical quantization, route and reduction order. Only the tiled SOL
/// exact-pass load schedule changes. All methods share one output allocation.
#[test]
#[ignore = "idle gfx1100, TELA_VIDEO_DIT, TELA_TEXT_ENCODER and TELA_TOKENIZER"]
fn walking_cat_sol_staging() -> TestResult<()> {
    compare_sol_schedules(false)
}

#[test]
#[ignore = "idle gfx1100, TELA_VIDEO_DIT, TELA_TEXT_ENCODER and TELA_TOKENIZER"]
fn walking_cat_sol_dispatch() -> TestResult<()> {
    compare_sol_schedules(true)
}

fn compare_sol_schedules(dispatch: bool) -> TestResult<()> {
    use crate::video_kitchen::{spatial, staging};
    let modes = if dispatch {
        staging::DISPATCH
    } else {
        staging::MODES
    };
    let mut schedules = [[staging::DispatchStats::default(); 3]; 2];
    if ["TELA_BLOCK_TRACE", "TELA_SYNC_BLOCK"]
        .iter()
        .any(|key| env::var_os(key).is_some())
    {
        return Err("disable block tracing and synchronization".into());
    }
    crate::select_device(0)?;
    let st = MappedSafeTensors::open(env::var("TELA_VIDEO_DIT")?)?;
    let model = VideoDit::inspect(&st)?;
    let (mut runner, cond, step) = first_step(&st, &model)?;
    let rows = cond.layout.rows();
    let execution = runner.cache.execution;
    let block = VideoBlock::upload_with(&st, &model, 0, execution)?;
    runner.scratch.capture_video_attention = true;
    block.forward(
        &mut runner.hidden,
        &cond.layout,
        &mut runner.scratch,
        step.video,
        step.audio,
    )?;
    crate::try_device_wait()?;
    let region = runner.scratch.video_region;
    assert_eq!(
        region,
        Region {
            start: 446,
            end: 35337
        }
    );
    let (q, k, v, work) = runner.scratch.captured_video_qkv();
    let n = rows * INNER;
    let guard = 0x7fc1u16;
    let mut got = vec![guard; n + 256];
    let mut out = DeviceBuffer::upload(&got)?;
    let tau = [1.0f32, 0.5];
    let bytes = Kernel::SolTiled.bytes(rows)?;
    for mode in modes {
        assert_eq!(mode.bytes(rows)?, bytes);
    }
    let mut launch = |t: usize, m: usize, out: &mut DeviceBuffer, work: &mut DeviceBuffer| {
        video_kitchen::run_routed(
            modes[m],
            Query::Preserve(q),
            k,
            v,
            Some(out),
            work,
            rows,
            HEADS,
            region,
            Some(tau[t]),
        )
    };
    let mut controls: [Option<(Vec<u16>, spatial::Routes)>; 2] = Default::default();
    let timer = Events::<2>::new()?;
    let mut times: [[Vec<f64>; 3]; 2] = Default::default();
    // Validate all six cases before warmup and again after the event run.
    // Keep the same reference between checks to catch unstable results.
    for pass in 0..=26 {
        let verify = pass == 0 || pass == 26;
        for j in 0..6 {
            let idx = if verify { j } else { (pass - 1 + j) % 6 };
            let (t, m) = (idx / 3, idx % 3);
            if verify {
                got.fill(guard);
                out.write_slice(0, &got)?;
                launch(t, m, &mut out, work)?;
                out.download(&mut got)?;
                if got[..n].iter().any(|x| x & 0x7f80 == 0x7f80)
                    || got[n..].iter().any(|&x| x != guard)
                {
                    return Err(
                        format!("invalid staging output {:?} tau={}", modes[m], tau[t]).into(),
                    );
                }
                let routes = spatial::route_snapshot(work, rows, HEADS, region, None, false)?;
                let schedule =
                    staging::verify_dispatch(modes[m], work, rows, HEADS, false, &routes)?;
                if pass == 0 {
                    schedules[t][m] = schedule;
                } else if schedules[t][m] != schedule {
                    return Err("unstable SOL dispatch order".into());
                }
                if let Some((reference, list)) = &controls[t] {
                    if *list != routes {
                        return Err(
                            format!("SOL route changed {:?} tau={}", modes[m], tau[t]).into()
                        );
                    }
                    if let Some(at) = reference.iter().zip(&got).position(|(a, b)| a != b) {
                        return Err(format!(
                            "SOL staging {:?} tau={} mismatch at {at}",
                            modes[m], tau[t]
                        )
                        .into());
                    }
                } else {
                    assert_eq!(m, 0);
                    controls[t] = Some((got[..n].to_vec(), routes));
                }
            } else {
                timer.mark(0)?;
                launch(t, m, &mut out, work)?;
                timer.mark(1)?;
                timer.finish()?;
                if pass > 5 {
                    let ms = timer.ms(0, 1)?;
                    if ms <= 0. {
                        return Err("unresolved SOL staging timing".into());
                    }
                    times[t][m].push(ms);
                }
            }
        }
    }
    for (t, control) in controls.into_iter().enumerate() {
        let (_, routes) = control.ok_or("missing SOL staging control")?;
        let mut result = serde_json::json!({
            "shape":[1312,736,120],"padded":124,"rows":rows,"heads":HEADS,"elements":n,
            "input":"fl2va-cat-seed12345-step1-block0-post-rope","gemm":format!("{:?}",execution.kernel),
            "attention":"ck-sol-tiled","tau":tau[t],"exact_block_fraction":routes.fraction,
            "workspace_bytes":bytes,"exact":true,"routes_exact":true,"verified_passes":2,
            "warmup":5,"runs":20,"baseline_ms":stats(&times[t][0])
        });
        if dispatch {
            let jobs = HEADS * rows.div_ceil(64);
            result["jobs"] = serde_json::json!(jobs);
            result["table_bytes"] = serde_json::json!(jobs * 4);
            result["order_exact"] = serde_json::json!(true);
            let visits = schedules[t][0].visits;
            for (name, schedule) in ["baseline", "head", "group8"].into_iter().zip(schedules[t]) {
                if schedule.visits != visits {
                    return Err("SOL dispatch changed total key visits".into());
                }
                result[format!("{name}_moved")] = serde_json::json!(schedule.moved);
                result[format!("{name}_tail_visits")] = serde_json::json!(schedule.tail);
                result[format!("{name}_visits")] = serde_json::json!(schedule.visits);
            }
            result["head_ms"] = stats(&times[t][1]);
            result["group8_ms"] = stats(&times[t][2]);
            eprintln!("TPES_CK_DISPATCH {result}");
        } else {
            result["batch_ms"] = stats(&times[t][1]);
            result["prefetch_ms"] = stats(&times[t][2]);
            eprintln!("TPES_CK_STAGING {result}");
        }
    }
    Ok(())
}
