//! tela-image: prompt -> PNG, streaming every weight group through VRAM.
//!
//!   set TELA_IMAGE_DIT / TELA_IMAGE_VAE / TELA_TEXT_ENCODER / TELA_TOKENIZER
//!   cargo run --release --bin tela-image -- --prompt "a cat" --size 128 --out cat.png
//!
//! The host budget retains text weight projections across requests. DiT blocks
//! and the GPU VAE stay resident while the next phase has room.

#[path = "tela_image/prompt_cache.rs"]
mod prompt_cache;
#[path = "tela_image/text_stream.rs"]
mod text_stream;
#[path = "tela_image/ram.rs"]
mod ram;
#[path = "tela_image/daemon.rs"]
mod daemon;
#[path = "tela_image/edit.rs"]
mod edit;
#[path = "tela_image/canvas.rs"]
mod canvas;
#[path = "tela_image/request.rs"]
mod request;
#[path = "tela_image/residency.rs"]
mod residency;
use residency::{Phase, Sweep};
use request::{ImageRequest, LocalOptions, LocalRequest};
#[path = "tela_image/session.rs"]
mod session;
#[path = "tela_image/studio.rs"]
mod studio;
#[path = "tela_image/resident.rs"]
mod resident;
#[path = "tela_image/image_check.rs"]
mod image_check;
#[path = "tela_image/video_check.rs"]
mod video_check;
#[path = "tela_image/remake.rs"]
mod remake;
#[path = "tela_image/refmod.rs"]
mod refmod;
#[path = "tela_image/remake_routes.rs"]
mod remake_routes;
#[path = "tela_image/video_guide.rs"]
mod video_guide;
#[path = "tela_image/video_pictures.rs"]
mod video_pictures;
#[path = "tela_image/video_extend.rs"]
mod video_extend;
#[path = "tela_image/video.rs"]
mod video;
#[path = "tela_image/video_inpaint.rs"]
mod video_inpaint;
#[path = "tela_image/video_dub.rs"]
mod video_dub;
#[path = "tela_image/video_upscale.rs"]
mod video_upscale;
use session::Session;
#[path = "tela_image/dit_stream.rs"]
mod dit_stream;
#[path = "tela_image/preload.rs"]
mod preload;
#[path = "tela_image/profile.rs"]
mod profile;
#[path = "tela_image/progress.rs"]
mod progress;
use progress::{Meter, Preview};

use std::path::Path;
use std::time::{Duration, Instant};

use tela_core::image_model::{image_forward_conditioned, ImageModelWeights};
use tela_core::linear_bf16::LinearBf16;
use tela_core::schedule::Forecast;
use tela_core::safetensors::bf16_to_f32;
use tela_core::reference::{ImageLayout, VisionPrompt};
use tela_core::tokenizer::BpeTokenizer;
use tela_core::vae::{
    VaeDecoderWeights, VaeLayerWeights, VAE_DIM, VAE_PROJ, DEFAULT_LATENTS_MEAN,
    DEFAULT_LATENTS_STD,
};
use tela_core::MappedSafeTensors;
use tela_hip::dev_block::{
    dev_block_forward, BlockBody, BlockNorms, DevBlockScratch, DevBlockWeights, Int8Weights,
    PackedWeights, WeightStaging,
};
use tela_hip::{DeviceScratch, GpuConvRotWeights, VramBudget};

const SPECS: [(&str, usize, usize); 4] = [
    ("attn.qkv_proj", 21504, 5376),
    ("attn.out_proj", 5376, 7168),
    ("mlp.fc1", 28672, 5376),
    ("mlp.fc2", 5376, 14336),
];

fn image_reserve_bytes() -> usize {
    std::env::var("TELA_VRAM_RESERVE_MB").ok()
        .and_then(|v| v.parse::<usize>().ok()?.checked_mul(1 << 20)).unwrap_or(6144 << 20)
}

fn block_payload(keep_packed: bool) -> usize {
    if keep_packed {
        SPECS.iter().map(|&(_, n, k)| n * k / 2 + n * k / 16 + 4 * n).sum()
    } else {
        SPECS.iter().map(|&(_, n, k)| n * k).sum()
    }
}

fn weight_bytes(n:usize,k:usize,w4a8:bool)->usize {
    n * k / if w4a8 { 2 } else { 1 }
}

fn str_arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn bf16_lin(st: &MappedSafeTensors, w: &str, b: &str, n: usize, k: usize) -> LinearBf16 {
    LinearBf16::new(st.f32_any(w).unwrap(), Some(st.f32_any(b).unwrap()), n, k)
}

/// Gather `ids.len()` rows of a `[vocab, 5120]` bf16 embedding table out of the mapping.
fn gather_embeddings(st: &MappedSafeTensors, name: &str, ids: &[u32], dim: usize) -> session::Result<Vec<f32>> {
    let meta = st.meta(name)?;
    if meta.dtype != tela_core::Dtype::BF16 || meta.shape.len() != 2 || meta.shape[1] != dim {
        return Err(format!("expected a BF16 embedding table with {dim} columns").into());
    }
    let raw = st.bytes(name)?;
    let mut out = vec![0.0f32; ids.len() * dim];
    for (r, &id) in ids.iter().enumerate() {
        if id as usize >= meta.shape[0] {
            return Err(format!("token {id} is outside the text encoder vocabulary").into());
        }
        let base = id as usize * dim * 2;
        for c in 0..dim {
            let lo = raw[base + c * 2];
            let hi = raw[base + c * 2 + 1];
            out[r * dim + c] = bf16_to_f32(u16::from_le_bytes([lo, hi]));
        }
    }
    Ok(out)
}

// Keep the tower and refiner allocations local, releasing them before DiT preload.
fn encode_prompt(
    te_path: &Path,
    dit: &MappedSafeTensors,
    n_te: usize,
    prompt: &VisionPrompt,
    ram: &mut ram::HostCache,
    dit_used: usize,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    text_stream::encode(te_path, dit, n_te, prompt, ram, dit_used, text_stream::Mode::resolve()?)
}

fn open_model(name: &str, path: &Path) -> Result<MappedSafeTensors, Box<dyn std::error::Error>> {
    let start = Instant::now();
    eprintln!("  Opening {name}  {}", path.display());
    let model = MappedSafeTensors::open(path)?;
    eprintln!("  Mapped {name}  {:.2} GiB  {:.2}s", model.payload_bytes() as f64 / 1073741824., start.elapsed().as_secs_f64());
    Ok(model)
}

pub fn main() -> Result<(),Box<dyn std::error::Error>> {
    use std::io::BufRead;
    let wall = Instant::now();
    let Some(args) = studio::dispatch(std::env::args().collect())? else { return Ok(()); };
    if args.get(1).is_some_and(|v| matches!(v.as_str(), "serve" | "daemon")) || args.iter().any(|v| v == "--daemon") {
        return daemon::run(args);
    }
    if args.get(1).is_some_and(|v| v == "--studio-session") {
        return resident::run();
    }
    let resident = args.iter().any(|v| v == "--session");
    if resident && args.iter().any(|s| matches!(s.as_str(), "--dump-latent" | "--preview-dir" | "--out")) {
        return Err("in --session specify output paths in each JSON request".into());
    }
    let defaults = LocalOptions::from_cli(&args)?;
    if !resident {
        let request=defaults.validate()?;
        let mut state=Session::open(false,&args)?;
        return render(&mut state,&request,wall).map(|_|());
    }
    let mut state = Session::open(true, &args)?;
    log("session ready | one JSON request per line | exit or EOF to stop");
    for (idx, line) in std::io::stdin().lock().lines().enumerate() {
        let line = line?;
        let line = line.trim().trim_start_matches('\u{feff}');
        if line == "exit" { break; }
        if line.is_empty() { continue; }
        let id = idx + 1;
        let request = match session::request(line, &defaults) {
            Ok(request) => request,
            Err(e) => { log(format!("session request={id} rejected {e}")); continue; }
        };
        let start = Instant::now();
        log(format!("session request={id} start"));
        render(&mut state, &request, start)?;
        log(format!("session request={id} complete elapsed={:.3}s resident_mib={:.0}",
            start.elapsed().as_secs_f64(), state.memory.device_bytes() as f64 / 1048576.0));
    }
    Ok(())
}

struct Image {
    width: usize,
    height: usize,
    bytes: Vec<u8>,
}

fn render(state: &mut Session, req: &LocalRequest, wall: Instant) -> session::Result<Option<serde_json::Value>> {
    let mut profile=profile::Profile::new(wall,&state.memory,&req.image);
    profile.mark("startup");
    let pictures = tela_hip::measure::timed(|c| &mut c.reference_preprocess, || {
        req.refs.iter().map(|p| edit::read_image(p)).collect::<session::Result<Vec<_>>>()
    })?;
    let canvas=canvas::Input::local(req)?;
    profile.mark("inputs");
    let image = generate(state, &req.image, &mut profile, &pictures,canvas.as_ref(),req.features.as_deref())?;
    std::fs::write(&req.out, image.bytes)?;
    profile.mark("write");
    println!("wrote {} ({}x{})",req.out, image.width, image.height);
    Ok(profile.finish(&state.memory))
}

// Optional wall-time pacing for image blocks and decode tiles. The device
// can still draw full power while a kernel runs. No extra fences by default.
fn image_duty_percent(value: &str) -> Result<u32, &'static str> {
    value
        .parse::<u32>()
        .ok()
        .filter(|p| (1..=100).contains(p))
        .ok_or("TELA_IMAGE_DUTY_PERCENT expects an integer from 1 to 100")
}

fn image_pause(elapsed: Duration, percent: u32) -> Duration {
    elapsed * (100 - percent) / percent
}

#[test]
fn image_pacing() {
    assert_eq!(
        image_pause(Duration::from_millis(400), 40),
        Duration::from_millis(600)
    );
    assert_eq!(image_pause(Duration::from_secs(1), 100), Duration::ZERO);
    assert_eq!(image_duty_percent("40"), Ok(40));
    for bad in ["", "0", "-1", "101", "40%"] {
        assert!(image_duty_percent(bad).is_err());
    }
}

#[cfg(tela_gfx1030)]
fn check_image_flags(enabled: impl Fn(&str) -> bool) -> Result<(), String> {
    for name in [
        "TELA_PIPELINE_GEMM",
        "TELA_REG_GEMM",
        "TELA_IMAGE_FUSED_GEMM",
        "TELA_IMAGE_WMMA_ATTN",
        "TELA_INT8_ATTN",
    ] {
        if enabled(name) {
            return Err(format!(
                "{name}=1 requires gfx1100. Unset it for gfx1030 DOT4 and BF16 attention."
            ));
        }
    }
    Ok(())
}

#[cfg(tela_gfx1030)]
#[test]
fn gfx1030_rejects_explicit_wmma_flags() {
    assert!(check_image_flags(|_| false).is_ok());
    for flag in [
        "TELA_PIPELINE_GEMM",
        "TELA_IMAGE_WMMA_ATTN",
        "TELA_REG_GEMM",
        "TELA_INT8_ATTN",
        "TELA_IMAGE_FUSED_GEMM",
    ] {
        assert!(check_image_flags(|key| key == flag)
            .unwrap_err()
            .contains(flag));
    }
}

fn generate(state: &mut Session, req: &ImageRequest, profile: &mut profile::Profile, pictures: &[Vec<u8>],
            canvas_input: Option<&canvas::Input>,features:Option<&str>) -> session::Result<Image> {
    #[cfg(tela_gfx1030)]
    check_image_flags(|key| std::env::var(key).as_deref() == Ok("1"))?;
    if let Some(mode) = req.attention {
        request::check_attention(
            mode,
            !pictures.is_empty() || features.is_some() || canvas_input.is_some(),
        )?;
    }
    let duty = match std::env::var("TELA_IMAGE_DUTY_PERCENT") {
        Ok(value) => image_duty_percent(&value)?,
        Err(std::env::VarError::NotPresent) => 100,
        Err(e) => return Err(e.into()),
    };
    if duty < 100 {
        log(format!(
            "Image pacing enabled: DiT and VAE duty target {duty}%"
        ));
        profile.record("image_duty_percent", || serde_json::json!(duty));
    }
    let wall=profile.wall;
    profile.record("canvas",||serde_json::json!(canvas_input.is_some()));
    let (width,height)=(req.width,req.height);
    let (schedule,forecast,noise)=(req.schedule,req.forecast,req.noise);
    let steps = schedule.steps();
    let canvas=canvas_input.map(|c|canvas::Canvas::prepare(c,width,height,&req.differential)).transpose()?;
    if let Some(c)=canvas.as_ref().filter(|c|c.unchanged()) {
        if req.dump_latent.is_some(){
            let latent=c.latent(state)?;
            dump_latent(req,&latent)?;
        }
        log("canvas mask is black: preserving the full canvas");
        profile.mark("canvas_bypass");
        let png=encode_png(c.original.as_raw(),width,height)?;
        profile.mark("png");
        return Ok(png);
    }
    let mut preview=Preview::open(&req.preview,width/16,height/16)?;
    let (n_blocks,n_te,n_vae_arg)=(req.blocks,req.te_layers,req.vae_layers);

    eprintln!("\nMiniMax H3  |  {width}x{height}  |  {noise}  |  {n_blocks} blocks x {steps} steps");
    eprintln!("[1/5] Tokenizer and GPU");
    state.memory.refresh();
    let clean=canvas.as_ref().map(|c|c.latent(state)).transpose()?;
    let anchor=canvas.as_ref().zip(clean.as_deref()).map(|(c,z)|c.anchor(z));
    if let Some(a)=anchor{a.validate(24 * (height/16) * (width/16))?;}
    // A canvas affects denoising only. With no references its text condition
    // is identical to the same standalone prompt, including the disk cache.
    profile.mark("canvas_setup");
    let sizing=req.ref_area_mp.map(edit::ReferenceSize::Area).unwrap_or(edit::ReferenceSize::Edge(req.ref_edge));
    let (vision, references, edit_key) = edit::prepare(state, sizing, features, pictures, &req.prompt, noise, n_te)?;
    profile.mark("references_and_tokens");
    let ids = &vision.ids;
    println!("conditioning tokens={} pictures={}", ids.len(), references.len());
    if ids.is_empty() || ids.len() > 1536 {
        return Err("expected 1..1536 text and visual tokens".into());
    }

    let h_lat = height / 16;
    let w_lat = width / 16;
    let ref_rows: usize = references.iter().map(|r| r.height * r.width / 4).sum();
    let mut kernels = tela_hip::dev_block::DitKernels::for_image();
    kernels.attention = req.attention.unwrap_or(kernels.attention);
    let plan = image_check::plan(width,height,ids.len(),ref_rows,canvas.is_some())?
        .for_attention(kernels.attention);
    let dev_rows = plan.rows();
    let sweep_mode=image_check::SweepMode::resolve()?;
    let automatic=sweep_mode==image_check::SweepMode::Auto;
    let is_w4a8=state.dit.has("blocks.0.attn.qkv_proj.weight_codebook");
    let keep_packed=is_w4a8 && std::env::var("TELA_W4A8_PACKED").map(|v|v!="0").unwrap_or(true);
    let eligible=studio::automatic_area_target() && h_lat*w_lat/4>=studio::AREA_MIN_PATCHES
        && kernels.attention==tela_hip::dev_block::Attention::Bf16Wmma
        && image_check::auto_candidate(plan,references.len(),canvas.is_some(),n_blocks,steps,keep_packed);
    let candidate=sweep_mode.candidate(ids.len()+ref_rows,h_lat,w_lat,n_blocks,eligible)?;
    let requested=candidate.map_or(0,|s|s.extra_bytes());
    profile.layout(&vision,&references,h_lat*w_lat/4,plan);
    // WDDM reserves a slice for the desktop and `hipMemGetInfo` reports the whole budget
    // (dedicated + shared), which is far more than is actually free. Keep a wide margin so
    // allocations never spill into system memory over PCIe.
    let budget = VramBudget::query(Some(image_reserve_bytes() as u64)).map_err(|e| format!("budget: {e}"))?;
    println!(
        "VRAM {:.0} MiB (driver budget), {:.0} MiB reserved, {:.0} MiB planning budget",
        budget.total as f64 / 1048576.0,
        budget.reserve as f64 / 1048576.0,
        budget.available() as f64 / 1048576.0
    );

    profile.mark("preflight");
    eprintln!("[2/5] Prompt conditioning");
    let start = Instant::now();
    state.memory.refresh();
    let text_refined = if let Some(key) = edit_key {
        if let Some(hit) = state.memory.host.condition(&key) {
            log("edit_condition_cache=hit");
            hit
        } else {
            log("edit_condition_cache=miss");
            state.memory.enter(Phase::Text);
            let host_bytes=state.memory.host_bytes();
            let text = std::sync::Arc::new(encode_prompt(&state.te_path, &state.dit, n_te, &vision,
                &mut state.memory.host, host_bytes)?);
            if state.memory.resident { state.memory.host.remember_condition(key, text.clone(), state.memory.host_bytes()); }
            text
        }
    } else if let Some(text) = state.memory.host.prompt(ids) {
        log("prompt_cache=memory_hit");
        text
    } else {
        // The tower streams one layer at a time. Make room for the refiner before a miss.
        state.memory.enter(Phase::Text);
        let host_bytes = state.memory.host_bytes();
        let mut encode = || encode_prompt(&state.te_path, &state.dit, n_te, &vision, &mut state.memory.host, host_bytes);
        let text = match std::env::var_os("TELA_PROMPT_CACHE_DIR").filter(|p| !p.is_empty()) {
            Some(dir) => match prompt_cache::Entry::new(Path::new(&dir), &state.te_path, &state.dit_path, n_te, ids) {
                Ok(cache) => cache.get_or_encode(encode)?,
                Err(e) => { eprintln!("prompt_cache=disabled {e}"); encode()? }
            },
            None => encode()?,
        };
        let text = std::sync::Arc::new(text);
        if state.memory.resident { state.memory.host.remember(ids, &text, host_bytes); }
        text
    };
    profile.mark("conditioning");
    profile.conditioning(&text_refined,&references);
    if profile.enabled() && !references.is_empty() { profile.mark("condition_digest"); }
    // Scratch is request-local. Budget its padded rows before allocating on a warm GPU.
    state.memory.enter(Phase::Sampling(plan,if automatic {0} else {requested}));
    state.memory.refresh();
    let dit = &state.dit;
    let dit_path = &state.dit_path;
    log(format!("prompt conditioning in {:?}", start.elapsed()));

    // ---- 4. DiT sampling, one block resident at a time ---------------------
    eprintln!("[3/5] DiT weights and device buffers");
    let weights = ImageModelWeights {
        video_patch_proj: tela_hip::edit_gpu::patch_projection(dit)?,
        blocks: Vec::new(),
        block_adaln: Vec::new(),
        final_norm: dit.f32_any("final_layer.norm.weight").unwrap(),
        final_adaln_w: dit.f32_any("final_layer.adaln_proj.linear.weight").unwrap(),
        final_adaln_b: dit.f32_any("final_layer.adaln_proj.linear.bias").unwrap(),
        video_out_w: dit.f32_any("final_layer.video_out.weight").unwrap(),
        video_out_b: dit.f32_any("final_layer.video_out.bias").unwrap(),
        curve_table: dit.f32_any("adaln_t_table").unwrap(),
        inv_freq: dit.f32_any("rope.inv_freq").unwrap(),
    };
    let dit_scratch = DeviceScratch::new();

    log(format!(
        "DiT {width}x{height} {noise} tokens={} blocks={n_blocks} w4a8={is_w4a8} fast_rot={} int8_attn={} gemm={:?} attention={} fused_projection={} compact={} tile_rows={}",
        ids.len(), kernels.fast_rotation, kernels.attention == tela_hip::dev_block::Attention::Int8, kernels.gemm, kernels.attention.name(),
        kernels.fused_projection, plan.compact(), plan.tile_rows()
    ));
    profile.kernels(kernels,is_w4a8,keep_packed);
    // ---- block inventory ---------------------------------------------------
    // Per-projection `(tensor prefix, n, k)` in the order the byte chunks appear.

    // ---- device state for the block sweep ----------------------------------
    let mut scratch = DevBlockScratch::for_image(plan)?;
    scratch.kernels = kernels;
    let mut dev_scratch = Some(scratch);
    let mut layout = ImageLayout::new(&vision.tags, &references, h_lat, w_lat, &weights.video_patch_proj)?;
    layout.pin_target=anchor.is_some();
    let dev_mod_index = tela_hip::DeviceBuffer::upload(&layout.mod_index)?;
    let mut slots=layout.mod_index.clone();
    let angles = tela_core::block::rope_angles(&layout.positions, &weights.inv_freq);
    let cos: Vec<f32> = angles.iter().map(|&a| tela_core::norm::to_bf16(a.cos())).collect();
    let sin: Vec<f32> = angles.iter().map(|&a| tela_core::norm::to_bf16(a.sin())).collect();
    let dev_cos = Some(tela_hip::DeviceBuffer::upload(&cos)?);
    let dev_sin = Some(tela_hip::DeviceBuffer::upload(&sin)?);
    let dev_had = Some(tela_hip::DeviceBuffer::upload(tela_core::convrot::hadamard256_cached())?);

    // ---- weight cache budget ------------------------------------------------
    // int8 blocks hold one byte per weight; packed W4A8 holds half a byte plus the per-group
    // scales (k/16 bytes) and the per-row scale (4 bytes).
    let per_block_on_device = block_payload(keep_packed);
    let block_disk_bytes: usize = SPECS.iter().map(|&(_, n, k)| weight_bytes(n, k, is_w4a8)).sum();
    let resident=state.memory.resident;
    let mut sweep=Sweep{plan,extra:0,steps,blocks:n_blocks,device_bytes:per_block_on_device,
        disk_bytes:block_disk_bytes,limit:req.vram_limit};
    let device_shape=candidate.filter(|s|!automatic || (s.supports_compact(dit) &&
        sweep.preserves_slots(budget.live().0 as usize,state.memory.device_bytes(),budget.reserve as usize,requested)));
    sweep.extra=device_shape.map_or(0,|s|s.extra_bytes());
    let mode=device_shape.map_or("off",|s|s.mode());
    profile.record("device_sweep",||serde_json::json!(mode));
    profile.record("device_sweep_extra_bytes",||serde_json::json!(sweep.extra));
    let mut device_sweep=device_shape.map(|s|tela_hip::edit_gpu::ImageSweep::upload(s,dit,&weights,&text_refined,&layout)).transpose()?;
    log(format!("Image device_sweep={mode} extra_bytes={}",sweep.extra));
    let wcache=state.memory.sampling(&budget,sweep)?;
    let (vram_budget,host_limit)=(wcache.vram_budget(),wcache.host_limit());
    let before = wcache.stats();
    let read_mode = dit_stream::Mode::resolve(keep_packed)?;
    println!(
        "weight cache: {:.1} GiB VRAM / {:.1} GiB host",
        vram_budget as f64 / (1u64 << 30) as f64,
        host_limit as f64 / (1u64 << 30) as f64
    );

    let source=preload::Source::open(dit_path,dit,n_blocks,is_w4a8,block_disk_bytes)?;
    let next_key = |i: usize, n: usize| if i + 1 < n { i + 1 } else { 0 };

    let upload_dev_from = |i: usize, host: Option<&[u8]>| {
        upload_image_block(dit, i, host, is_w4a8, keep_packed, &dit_scratch)
    };

    // Reuse storage, but refresh the values for every layer and sigma.
    let mut d_mods: Option<tela_hip::dev_block::BlockModulation> = None;
    // Keep the BF16 staging slice and device hidden buffer for all six steps.
    let elements=dev_rows * tela_hip::dev_block::HIDDEN;
    let mut h_bits = if device_sweep.is_some() { Vec::new() } else {vec![0u16; elements]};
    let mut d_h_reuse = tela_hip::DeviceBuffer::new(elements * 2)?;
    // One shared int8 expansion target for packed blocks (400 MB, reused every block).
    let mut staging_opt = if keep_packed {
        Some(WeightStaging::new(dit_scratch.clone()).expect("weight staging"))
    } else {
        None
    };
    // Load every block up front when the whole set fits: the first sweep would otherwise
    // interleave 200 MB reads with the block math and stall it. Blocks that do not fit stay
    // on the streaming path below.
    profile.mark("dit_setup");
    let t_pre = Instant::now();
    let reused = (0..n_blocks).filter(|i| wcache.is_resident(i)).count();
    if resident { log(format!("session reused={reused}/{n_blocks} DiT blocks")); }
    let mut preload_meter = Meter::new("DiT preload");
    // An additional in-flight source block is a transient allocation, not RAM
    // cache payload. Never queue it under memory pressure or by default.
    let overlap = std::env::var("TELA_IMAGE_PRELOAD_AHEAD").is_ok_and(|v|v=="1")
        && ram::available().is_some_and(|free|free >= (4usize<<30) + 2*block_disk_bytes);
    let transfer_start = profile.transfers();
    let preload=preload::load(
        wcache,n_blocks,per_block_on_device,dit_path,read_mode,&source,overlap,
        |i| dit_stream::Layout::block(dit,i,is_w4a8,keep_packed),
        |i,host,layout| upload_from(dit,i,host,layout,is_w4a8,keep_packed,&dit_scratch),
        |done,total|preload_meter.update(done,total,done*block_disk_bytes))?;
    let transfer_end = profile.transfers();
    let preloaded = preload.loaded;
    if preloaded > 0 {
        log(format!("preloaded {preloaded}/{n_blocks} blocks in {:?}", t_pre.elapsed()));
    }
    if preloaded + reused < n_blocks {
        eprintln!("  Streaming {} remaining blocks during sampling", n_blocks - preloaded - reused);
    }
    let read_stats=preload.reader.as_ref();
    let reader=match read_stats {Some(r) if r.pinned=>"pinned",Some(r) if r.lanes==2=>"parallel",Some(_)=>"ordered",_=>"original"};
    if preloaded > 0 {
        log(format!("DiT preload reader={reader} projection_MiB={:.1} wait_ms={} build_upload_ms={}",
            (preloaded * block_disk_bytes) as f64 / 1048576., preload.wait.as_millis(),preload.upload.as_millis()));
    }
    profile.mark("dit_preload");
    let after_preload=wcache.stats();
    profile.record("weights",||serde_json::json!({
        "block_payload_bytes":per_block_on_device,"source_block_bytes":block_disk_bytes,
        "budget_bytes":vram_budget,"reserve_bytes":budget.reserve,"sweep_margin_bytes":budget.reserve.saturating_sub(3<<30),
        "reused":reused,"preloaded":preloaded,"resident_at_start":reused+preloaded,
        "preload_ahead":overlap && read_stats.is_none(),"preload_queued":preload.queued,
        "preload_reader":reader,"preload_reader_requested":format!("{read_mode:?}").to_ascii_lowercase(),
        "preload_projection_bytes":preloaded*block_disk_bytes,
        "preload_read_bytes":read_stats.map_or((after_preload.source_loads-before.source_loads)*block_disk_bytes as u64,|r|r.bytes as u64),
        "preload_reads_auxiliary":read_stats.is_some(),"preload_lanes":read_stats.map_or(usize::from(after_preload.source_loads>before.source_loads),|r|r.lanes),
        "preload_reader_us":read_stats.map(|r|r.read.as_micros()),"preload_resize_us":read_stats.map(|r|r.resize.as_micros()),
        "preload_seeks":read_stats.map(|r|r.seeks),"preload_allocations":read_stats.map(|r|r.allocations),
        "preload_reused_bytes":read_stats.map(|r|r.reused),
        "preload_source_wait_us":preload.wait.as_micros(),"preload_upload_us":preload.upload.as_micros(),
        "preload_source_loads":after_preload.source_loads-before.source_loads,
        "preload_host_hits":after_preload.host_hits-before.host_hits
    }));
    if let Some((a,b))=transfer_start.zip(transfer_end) {
        profile.record("preload_transfers",||serde_json::json!({
            "h2d_bytes":b.h2d-a.h2d,"hip_malloc_us":(b.device_alloc-a.device_alloc).as_micros(),
            "pinned_alloc_us":(b.pinned_alloc-a.pinned_alloc).as_micros(),
            "pinned_stage_us":(b.pinned_stage-a.pinned_stage).as_micros(),
            "hip_memcpy_h2d_us":(b.copy_h2d-a.copy_h2d).as_micros()
        }));
    }
    let mut host_ns = 0u128;
    let mut ensure_ns = 0u128;
    let mut fwd_ns = 0u128;
    let mut host_calls = 0u64;
    let current_step = std::cell::Cell::new(0usize);
    let mut modulation_audit=(profile.enabled() && device_sweep.is_none()).then(tela_hip::dev_block::ModulationAudit::default);
    let mut block_meter = Meter::new("DiT");
    if std::env::var("TELA_BLOCK_TRACE").is_ok() { tela_hip::dev_block::begin_image_trace()?; }
    let mut bypass_events = profile.enabled().then(Vec::new);
    let mut seen_bypasses = after_preload.bypasses;
    let mut block_wall_us = profile.enabled().then(||Vec::with_capacity(steps*n_blocks));
    let sync_block=std::env::var("TELA_SYNC_BLOCK").is_ok();
    let mut run_block = |d_h:&mut tela_hip::DeviceBuffer, scratch:&mut DevBlockScratch,
                         i:usize, mods:&tela_hip::dev_block::BlockModulation, eps:f32| {
        let t_runner = std::time::Instant::now();
        if i == 0 {
            let step = current_step.get();
            block_meter = Meter::new(format!("DiT {step}/{steps} blocks"));
            block_meter.update(0, n_blocks, 0);
        }
        host_calls += 1;
        {
            // Pick the next block that will miss, before borrowing the cache.
            let mut next = next_key(i, n_blocks);
            for _ in 0..n_blocks {
                if !wcache.is_resident(&next) && !wcache.has_host_copy(&next) {
                    break;
                }
                next = next_key(next, n_blocks);
            }
            let prefetch_next = next != i && (next > i || current_step.get() < steps)
                && !wcache.is_resident(&next) && !wcache.has_host_copy(&next);
            let t_ensure = std::time::Instant::now();
            let w: &mut DevBlockWeights = wcache
                .ensure(
                    i,
                    per_block_on_device,
                    || source.read(i),
                    |host| upload_dev_from(i, host),
                )
                .expect("block cache");
            ensure_ns += t_ensure.elapsed().as_nanos();
            // Issue the next block's read before the block math runs, so the disk wait
            // overlaps the compute instead of stacking on top of it.
            // The producer reads the next miss while this block's math runs.
            if prefetch_next { source.queue(next); }
            let t_fwd = std::time::Instant::now();
            if sync_block {
                tela_hip::device_wait();
            }
            dev_block_forward(d_h, w, staging_opt.as_mut(), scratch, mods,
                &dev_mod_index, dev_cos.as_ref().unwrap(),
                dev_sin.as_ref().unwrap(), dev_had.as_ref(), None, eps).expect("device block");
            fwd_ns += t_fwd.elapsed().as_nanos();
        }
        if let Some(events) = &mut bypass_events {
            let b = wcache.stats().bypasses;
            if b != seen_bypasses {events.push((current_step.get(), i)); seen_bypasses = b;}
        }
        if duty < 100 {
            tela_hip::try_device_wait().expect("wait for image block before pause");
            std::thread::sleep(image_pause(t_runner.elapsed(), duty));
        } else if sync_block {
            tela_hip::device_wait();
        }
        let dt = t_runner.elapsed();
        host_ns += dt.as_nanos();
        if let Some(times) = &mut block_wall_us { times.push(dt.as_micros()); }
        block_meter.update(i + 1, n_blocks, 0);
    };

    let mut adaln_cache: std::collections::HashMap<usize, std::sync::Arc<(Vec<f32>, Vec<f32>)>> =
        std::collections::HashMap::new();
    eprintln!("[4/5] Sampling  {dev_rows} rows  {noise}  solver={:?} forecast={forecast:?}", schedule.solver);
    let sampling_start=profile.transfers();
    let t2 = Instant::now();
    let step_start = std::cell::Cell::new(t2);
    let mut step_times = profile.enabled().then(||Vec::with_capacity(steps));
    let mut evaluations = 0usize;
    let x0 = schedule.sample_with_anchor(noise.generate(24 * h_lat * w_lat), anchor, |x, step| {
        evaluations += 1;
        current_step.set(step.number);
        if let Some(a)=anchor {
            slots[layout.target_start..].copy_from_slice(&a.target_slots(w_lat,schedule.threshold(step.number-1)));
            dev_mod_index.write_slice(0,&slots).expect("update canvas modulation slots");
        }
        step_start.set(Instant::now());
        let scratch = dev_scratch.as_mut().expect("device scratch");
        if let Some(device)=&mut device_sweep {
            return device.evaluate(x,&weights.curve_table,step.sigma,step.last_head,&mut d_h_reuse,scratch,1e-5,
                |h,workspace,i,mods|run_block(h,workspace,i,mods,1e-5)).expect("resident image step");
        }
        let mut runner=|h:&mut [f32],rows:usize,i:usize,table:&[f32],eps:f32| {
            assert_eq!(rows,dev_rows);
            if i==0 {
                assert_eq!(h.len(),h_bits.len());
                for (bits,&v) in h_bits.iter_mut().zip(h.iter()) {
                    *bits=(tela_core::norm::to_bf16(v).to_bits()>>16) as u16;
                }
                d_h_reuse.write_slice(0,&h_bits).expect("upload h");
            }
            if let Some(audit)=&mut modulation_audit {audit.observe(table);}
            let mods=match d_mods.as_mut() {
                Some(m)=>{m.write(table).expect("modulation write");m},
                None=>d_mods.insert(tela_hip::dev_block::BlockModulation::new(table).expect("modulation")),
            };
            run_block(&mut d_h_reuse,scratch,i,mods,eps);
            if i+1==n_blocks {
                d_h_reuse.download(&mut h_bits).expect("download h");
                for (dst,src) in h.iter_mut().zip(h_bits.iter()) {*dst=f32::from_bits((*src as u32)<<16);}
            }
        };
        image_forward_conditioned(
            x, h_lat, w_lat, &text_refined, ids.len(), step.sigma, step.last_head, &weights, n_blocks,
            |i| {
                // The device runner owns the block weights; only the (small) adaLN projection
                // weights are fixed per block. Re-evaluate the projection at every sigma.
                let e = adaln_cache.entry(i).or_insert_with(|| {
                    let p = format!("blocks.{i}.");
                    std::sync::Arc::new((
                        dit.f32_any(&format!("{p}adaln_proj.linear.weight")).unwrap().to_vec(),
                        dit.f32_any(&format!("{p}adaln_proj.linear.bias")).unwrap().to_vec(),
                    ))
                });
                (None, e.clone())
            },
            Some(&mut runner), 1e-5, &layout, Some(&tela_hip::edit_gpu::OutputOps),
        )
    }, |report, denoised| {
        let step = report.step;
        if forecast != Forecast::Off {
            let action = if report.predicted { "predict" } else { "compute" };
            log(format!("forecast step={} action={action} previous_rel_l1={:?} measured_rel_l1={:?}",
                step.number, report.previous_error, report.measured_error));
        }
        let elapsed = step_start.get().elapsed();
        if let Some(times) = &mut step_times {
            times.push(serde_json::json!({"number":step.number,"sigma":step.sigma,"compute_us":elapsed.as_micros(),"predicted":report.predicted}));
        }
        preview.step(step.number, steps, step.sigma, denoised, elapsed, t2.elapsed());
        step_start.set(Instant::now());
    });
    let sample_time = t2.elapsed();
    profile.mark("sampling");
    if let Some((a,b))=sampling_start.zip(profile.transfers()) {
        profile.record("sampling_transfers",||serde_json::json!({"h2d_bytes":b.h2d-a.h2d,"d2h_bytes":b.d2h-a.d2h}));
    }
    profile.record("steps_detail",||serde_json::json!(step_times));
    profile.record("block_host_us",||serde_json::json!(block_wall_us));
    profile.record("sweep",||{
        let end=wcache.stats();
        serde_json::json!({"evaluations":evaluations,"block_calls":host_calls,
          "modulation_first_value_collisions":modulation_audit.as_ref().map(|a|a.collisions()),
          "ensure_us":ensure_ns/1000,"source_loads":end.source_loads-after_preload.source_loads,
          "host_hits":end.host_hits-after_preload.host_hits,"vram_hits":end.vram_hits-after_preload.vram_hits,
          "bypasses":end.bypasses-after_preload.bypasses,"bypass_step_block":bypass_events,
          "demotions":end.demotions-after_preload.demotions,"host_evictions":end.host_evictions-after_preload.host_evictions,
          "resident_at_end":(0..n_blocks).filter(|i|wcache.is_resident(i)).count()})
    });
    source.finish()?;
    // Return per-render tensors before allocating the decoder, retaining only reusable blocks.
    drop((device_sweep, dev_scratch, d_h_reuse, h_bits, d_mods, staging_opt, dev_mod_index, dev_cos, dev_sin, dev_had));
    wcache.release_bypass();
    if std::env::var("TELA_BLOCK_TRACE").is_ok() {
        tela_hip::dev_block::block_trace_dump(host_calls);
        let runs = host_calls.max(1) as f64;
        println!("  runner total: {:.3} ms/block over {} calls", host_ns as f64 / 1e6 / runs, host_calls);
        println!("    cache ensure: {:.3} ms/block", ensure_ns as f64 / 1e6 / runs);
        println!("    block fwd:    {:.3} ms/block", fwd_ns as f64 / 1e6 / runs);
        println!("    other:        {:.3} ms/block", (host_ns - ensure_ns - fwd_ns) as f64 / 1e6 / runs);
    }
    {
        let st = wcache.stats();
        log(format!(
            "sampling ({n_blocks} blocks x {evaluations} evaluations, {steps} steps) in {:?}  cache: {} vram hits, {} host hits, {} disk loads, {} demotions",
            sample_time, st.vram_hits - before.vram_hits, st.host_hits - before.host_hits,
            st.source_loads - before.source_loads, st.demotions - before.demotions
        ));
    }
    {
        let n = x0.len() / 24;
        let mean_all: f64 = x0.iter().map(|&v| v as f64).sum::<f64>() / x0.len() as f64;
        let var_all: f64 = x0.iter().map(|&v| (v as f64 - mean_all).powi(2)).sum::<f64>() / x0.len() as f64;
        let mn = x0.iter().cloned().fold(f32::INFINITY, f32::min);
        let mx = x0.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        log(format!("x0: mean={mean_all:.4} std={:.4} min={mn:.3} max={mx:.3}", var_all.sqrt()));
        let mut cs = String::new();
        for c in 0..6 {
            let ch: f64 = (0..n).map(|p| x0[c * n + p] as f64).sum::<f64>() / n as f64;
            let cv: f64 = (0..n).map(|p| (x0[c * n + p] as f64 - ch).powi(2)).sum::<f64>() / n as f64;
            cs.push_str(&format!("c{c}:{:.2}/{:.2} ", ch, cv.sqrt()));
        }
        log(format!("x0 per-channel mean/std: {cs}"));
        log(format!("vae expects mean[0..6]={:?}", &DEFAULT_LATENTS_MEAN[..6]));
        log(format!("vae expects std [0..6]={:?}", &DEFAULT_LATENTS_STD[..6]));
    }
    profile.record("quality",||{
        use sha2::{Digest,Sha256};
        let bytes: &[u8] = bytemuck::cast_slice(&x0);
        serde_json::json!({"latent_sha256":format!("{:x}",Sha256::digest(bytes)),
            "nan_count":x0.iter().filter(|v|v.is_nan()).count(),"inf_count":x0.iter().filter(|v|v.is_infinite()).count()})
    });
    dump_latent(req,&x0)?;
    tela_hip::vram_mark("after sampling");

    // ---- 5. image VAE ------------------------------------------------------
    eprintln!("[5/5] VAE and PNG output");
    profile.mark("dit_cleanup");
    let gv = state.memory.decoder(&state.vae_path,n_vae_arg)?;
    log(format!("Image VAE linear={} layers={}",gv.mode().name(),gv.num_layers()));
    profile.mark("vae_setup");
    profile.record("vae_mode",||serde_json::json!(gv.mode().name()));
    let mut decode = Meter::new("VAE decode tiles");
    let mut tiles=0;
    let mut tile_start = Instant::now();
    let img = gv.decode_with_progress(&x0, h_lat, w_lat, gv.num_layers(), 1e-5, |n, total| {
        tiles=total;
        // decode_into has already downloaded this tile to the host.
        if duty < 100 && n < total {
            std::thread::sleep(image_pause(tile_start.elapsed(), duty));
            tile_start = Instant::now();
        }
        decode.update(n, total, 0)
    })?;
    profile.mark("vae_decode");
    profile.record("vae_tiles",||serde_json::json!(tiles));
    state.memory.log_usage();
    let (h, w) = (h_lat * 16, w_lat * 16);
    let mut buf = vec![0u8; h * w * 3];
    for c in 0..3 {
        for i in 0..h * w {
            buf[i * 3 + c] = (img[c * h * w + i] * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    if let Some(c)=canvas { c.composite(&mut buf); }
    profile.mark("pixels");
    let result=encode_png(&buf,w,h)?;
    profile.mark("png");
    eprintln!("  Done  {w}x{h}  total {:.2}s  sampling {:.2}s", wall.elapsed().as_secs_f64(), sample_time.as_secs_f64());
    Ok(result)
}

fn dump_latent(req:&ImageRequest,x:&[f32])->session::Result<()> {
    if let Some(path) = &req.dump_latent {
        let bytes:Vec<u8>=x.iter().flat_map(|v|v.to_le_bytes()).collect();
        std::fs::write(&path, &bytes)?;
        log(format!("wrote latent {path} ({} floats)", x.len()));
    }
    Ok(())
}

fn encode_png(buf:&[u8],w:usize,h:usize)->session::Result<Image>{
    let mut bytes = Vec::new();
    let mut enc = png::Encoder::new(&mut bytes, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut png = enc.write_header()?;
    png.write_image_data(buf)?;
    png.finish()?;
    Ok(Image {width: w, height: h, bytes})
}

fn load_vae(path: &Path, n_vae_arg: usize) -> session::Result<tela_hip::vae_gpu::GpuVae> {
    let vae = open_model("Image VAE", path)?;
    let d = "decoder.";
    // Auto-detect the decoder depth unless the caller pinned it.
    let n_vae = if n_vae_arg > 0 {
        n_vae_arg
    } else {
        let mut i = 0usize;
        while vae.meta(&format!("{d}transformer_blocks.{i}.attn.to_qkv.weight")).is_ok() {
            i += 1;
        }
        i
    };
    println!("vae decoder blocks: {n_vae}");
    let mut vae_meter = Meter::new("VAE load layers");
    vae_meter.update(0, n_vae, 0);
    let mut layers = Vec::new();
    for i in 0..n_vae {
        let p = format!("{d}transformer_blocks.{i}.");
        layers.push(VaeLayerWeights {
            qkv: bf16_lin(&vae, &format!("{p}attn.to_qkv.weight"), &format!("{p}attn.to_qkv.bias"), 3 * VAE_DIM, VAE_DIM),
            out_proj: bf16_lin(&vae, &format!("{p}attn.to_out.weight"), &format!("{p}attn.to_out.bias"), VAE_DIM, VAE_DIM),
            w1: bf16_lin(&vae, &format!("{p}ff.w1.weight"), &format!("{p}ff.w1.bias"), 8192, VAE_DIM),
            w2: bf16_lin(&vae, &format!("{p}ff.w2.weight"), &format!("{p}ff.w2.bias"), VAE_DIM, 4096),
            norm1: vae.f32_any(&format!("{p}norm1.weight")).unwrap(),
            norm2: vae.f32_any(&format!("{p}norm2.weight")).unwrap(),
            // LayerScale: the checkpoint's values are ~5e-3, so leaving them out multiplies
            // every residual branch by ~200 and the decoder turns into noise.
            scale1: Some(vae.f32_any(&format!("{p}scale1")).unwrap()),
            scale2: Some(vae.f32_any(&format!("{p}scale2")).unwrap()),
        });
        vae_meter.update(i + 1, n_vae, 0);
    }
    let vw = VaeDecoderWeights {
        post_quant: LinearBf16::new(
            vae.f32_any("post_quant_conv.weight").unwrap(),
            Some(vae.f32_any("post_quant_conv.bias").unwrap()),
            24,
            24,
        ),
        x_embed: bf16_lin(&vae, &format!("{d}x_embedder.weight"), &format!("{d}x_embedder.bias"), VAE_DIM, 24),
        reg_tokens: vae.f32_any(&format!("{d}register_tokens")).unwrap(),
        mask_token: vae.f32_any(&format!("{d}mask_token")).unwrap(),
        layers,
        norm_out_w: vae.f32_any(&format!("{d}norm_out.weight")).unwrap(),
        norm_out_b: vae.f32_any(&format!("{d}norm_out.bias")).unwrap(),
        proj_out: bf16_lin(&vae, &format!("{d}proj_out.weight"), &format!("{d}proj_out.bias"), VAE_PROJ, VAE_DIM),
        latents_mean: DEFAULT_LATENTS_MEAN.to_vec(),
        latents_std: DEFAULT_LATENTS_STD.to_vec(),
    };
    let mut upload = Meter::new("VAE upload");
    upload.update(0, n_vae, 0);
    let gv = tela_hip::vae_gpu::GpuVae::upload_with_progress(&vw, |n, total| upload.update(n, total, 0))?;
    Ok(gv)
}

/// Print + flush, so redirected logs show progress live instead of at process exit.
fn log(msg: impl AsRef<str>) {
    use std::io::Write;
    let mut out = std::io::stdout();
    let _ = writeln!(out, "{}", msg.as_ref());
    let _ = out.flush();
}

/// Shared by the production weight cache and the opt-in tiled block parity probe.
fn upload_image_block(dit: &MappedSafeTensors, i: usize, host: Option<&[u8]>,
                      is_w4a8: bool, keep_packed: bool, dit_scratch: &std::sync::Arc<DeviceScratch>) -> DevBlockWeights {
    upload_from(dit,i,host,None,is_w4a8,keep_packed,dit_scratch)
}

fn upload_from<'a>(dit: &'a MappedSafeTensors, i: usize, host: Option<&'a [u8]>,
                   layout: Option<&dit_stream::Layout>, is_w4a8: bool, keep_packed: bool,
                   dit_scratch: &std::sync::Arc<DeviceScratch>) -> DevBlockWeights {
    // Ordinary host cache entries contain the four main weights only. A
    // complete staging block is private to preload and never enters this cache.
    let raw = |key:&str| -> &'a [u8] {
        if let Some(layout)=layout {layout.get(host.unwrap(),key)} else {dit.bytes(key).unwrap()}
    };
    let floats = |key:&str| dit.f32_from_bytes(key,raw(key));
    let codes = |key:&str,size:usize,at:&mut usize| -> &'a [u8] {
        if layout.is_some() {raw(key)} else {chunk_bytes(host,dit,key,size,at)}
    };
    let to_bits = |v: Vec<f32>| -> Vec<u16> {
        v.iter().map(|&x| tela_core::norm::to_bf16(x).to_bits().wrapping_shr(16) as u16).collect()
    };
    let p = format!("blocks.{i}.");
    let mut at = 0usize;
    let norms = BlockNorms {
        norm1: tela_hip::DeviceBuffer::upload(&to_bits(floats(&format!("{p}norm1.weight")).unwrap())).unwrap(),
        norm2: tela_hip::DeviceBuffer::upload(&to_bits(floats(&format!("{p}norm2.weight")).unwrap())).unwrap(),
        q_norm: tela_hip::DeviceBuffer::upload(&to_bits(floats(&format!("{p}attn.q_norm.weight")).unwrap())).unwrap(),
        k_norm: tela_hip::DeviceBuffer::upload(&to_bits(floats(&format!("{p}attn.k_norm.weight")).unwrap())).unwrap(),
    };
    let body = if is_w4a8 && keep_packed {
        let load = |t: usize, n: usize, k: usize, at: &mut usize| {
            let base = format!("{p}{}.", SPECS[t].0);
            let size = weight_bytes(n, k, is_w4a8);
            let bytes = codes(&format!("{base}weight"), size, at);
            let sc = floats(&format!("{base}weight_s_channel")).unwrap();
            let rel = raw(&format!("{base}weight_s_rel"));
            let load=if layout.is_some_and(|l|l.direct) {tela_hip::PackedW4a8::load_direct} else {tela_hip::PackedW4a8::load};
            load(bytes, &sc, rel, n, k, 16).unwrap()
        };
        let mut a = 0usize;
        let qkv = load(0, 21504, 5376, &mut a);
        let out_proj = load(1, 5376, 7168, &mut a);
        let fc1 = load(2, 28672, 5376, &mut a);
        let fc2 = load(3, 5376, 14336, &mut a);
        let codebook = floats(&format!("{p}attn.qkv_proj.weight_codebook")).unwrap();
        BlockBody::Packed(PackedWeights {
            codebook: tela_hip::DeviceBuffer::upload(&codebook).unwrap(),
            qkv, out_proj, fc1, fc2,
        })
    } else if is_w4a8 {
        let mut up = |t: usize, n: usize, k: usize| -> GpuConvRotWeights {
            let base = format!("{p}{}.", SPECS[t].0);
            let size = weight_bytes(n, k, is_w4a8);
            let bytes = codes(&format!("{base}weight"), size, &mut at);
            let cb = floats(&format!("{base}weight_codebook")).unwrap();
            let sc = floats(&format!("{base}weight_s_channel")).unwrap();
            let rel = raw(&format!("{base}weight_s_rel"));
            let packed = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i8, bytes.len()) };
            GpuConvRotWeights::from_w4a8(packed, &cb, &sc, rel, n, k, 16, dit_scratch.clone()).unwrap()
        };
        BlockBody::Int8(Int8Weights {
            qkv: up(0, 21504, 5376),
            out_proj: up(1, 5376, 7168),
            fc1: up(2, 28672, 5376),
            fc2: up(3, 5376, 14336),
        })
    } else {
        let mut up = |t: usize, n: usize, k: usize| -> GpuConvRotWeights {
            let base = format!("{p}{}.", SPECS[t].0);
            let size = weight_bytes(n, k, is_w4a8);
            let bytes = codes(&format!("{base}weight"), size, &mut at);
            let codes = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i8, bytes.len()) };
            let scale = if layout.is_some() { floats(&format!("{base}weight_scale")).unwrap() } else { dit.f32(&format!("{base}weight_scale")).unwrap() };
            GpuConvRotWeights::upload(codes, scale, n, k).unwrap()
        };
        BlockBody::Int8(Int8Weights {
            qkv: up(0, 21504, 5376),
            out_proj: up(1, 5376, 7168),
            fc1: up(2, 28672, 5376),
            fc2: up(3, 5376, 14336),
        })
    };
    DevBlockWeights { norms, body }
}

/// Borrow the next projection's weight bytes, either from the read-ahead buffer or the mapping.
fn chunk_bytes<'a>(
    host: Option<&'a [u8]>,
    dit: &'a tela_core::safetensors::MappedSafeTensors,
    name: &str,
    size: usize,
    at: &mut usize,
) -> &'a [u8] {
    let bytes = match host {
        Some(h) => &h[*at..*at + size],
        None => dit.bytes(name).unwrap(),
    };
    *at += size;
    bytes
}

#[test]
fn dit_read_and_upload_lengths_match_checkpoint_headers() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../reference/fixtures");
    for (format, packed) in [("int8", false), ("w4a8", true)] {
        let data = std::fs::read(fixtures.join(format!("h3_image_{format}_header.json"))).unwrap();
        let meta: serde_json::Value = serde_json::from_slice(&data).unwrap();
        for (name, n, k) in SPECS {
            let tensor = &meta["tensors"][format!("blocks.0.{name}.weight")];
            assert_eq!(tensor["dtype"], "I8");
            let shape=tensor["shape"].as_array().unwrap();
            let bytes=shape.iter().map(|d|d.as_u64().unwrap() as usize).product::<usize>();
            assert_eq!(weight_bytes(n,k,packed), bytes, "{format} {name}");
        }
    }
}
