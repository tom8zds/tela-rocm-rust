//! Native CLI contract used by Tela-H3-Studio. Only advertise implemented engines.
use super::{request::LocalOptions, session::Result, str_arg};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const HELP: &str = "tela render --models DIR --checkpoint FILE --image-vae FILE --text-encoder FILE
  --prompt TEXT|@FILE --size WIDTHxHEIGHT --seed N --steps 6 --sampler euler
  --frames 1 --audio none --ref FILE[:0.92mp] --ref-edge 320 --preview on|off -o FILE.png
  --ref-sizing auto|legacy|area   (auto: Windows gfx1100 single-reference posters use area; --ref-edge overrides auto)
  --canvas FILE [--mask FILE[:invert][:grow=N][:feather=N]] --denoise 0.75 --diff-diffusion auto
  --device N --ram-budget auto|8gb --vram-budget auto|12gb --quant dit=w4a8 --quant text=int8
  [--quant attn=auto|bf16|bf16-wmma|bf16-compensated|int8|ck-rdna2]  (image default bf16-wmma on Windows gfx1100, bf16 elsewhere)
  --quant attn=ck-rdna2 is experimental, Linux gfx1030 H3 text-to-image only (also native and --session).
  tela render --models DIR --checkpoint VIDEO_INT4 --text-encoder INT8 --video-vae FILE
  --prompt TEXT|@FILE --size 256x256 --frames 24 --steps 25 --sampler euler --shift 6/3
  Video 1280x720 and 720x1280 use a centered crop from 1280x736 and 736x1280.
  [--quant attn=bf16|bf16-wmma|int8|ck-int8|ck-int8-tiled|ck-sol|ck-sol-tiled]  (default bf16-wmma on Windows gfx1100, bf16 elsewhere)
  Experimental gfx1100 video adapters replace the base sampler settings. Choose one.
  FL2VA --lora minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors:1:branch --sampler euler --steps 8 --shift 6/3
  Ref2VA --ref IMAGE --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1:branch --sampler lcm --steps 6 --shift 12/3
  --video-preset lightx-fast (gfx1100, LightX2V 8 steps, experimental SOL + accelerated decoder)
  --video-preset czx15 (FL2VA Euler 15, fixed progressive sigmas, no LoRA, no Spark)
  --video-preset czx15-fast (gfx1100, same CZX schedule, CK dense warmup then SOL)
  --video-preset pika-fast (gfx1100, Ref2VA Pika v1 LCM 6, CK dense warmup then SOL)
  Named presets require CFG 1 and --step-cache off.
  Use --steps 6 or --knots 1,0.972973,0.923077,0.8,0.571429,0.333333,0 for Pika, never both.
  [--step-cache off|tea|taylor] [--step-cache-thresh 0.22] [--step-cache-alpha -0.15] (approximate, default off)
  gfx1100 opt-in: TELA_VIDEO_VAE_ATTN=ck-int8, TELA_VIDEO_LORA_GEMM=wmma-bf16 (approximate DiT only)
  ck-int8* and ck-sol* are experimental gfx1100 video modes. Both ck-sol variants use approximate block routing.
  --cfg 1 [--prompt-neg TEXT] [--preview on|off|auto|ansi|ascii] --audio generate|none [--audio-vae FILE] [--ffmpeg FILE] -o FILE.mp4
  tela render --dub VIDEO --prompt TEXT|@FILE --audio generate [--size WxH] [--video-vae FILE] [--audio-vae FILE]
  --dub generates a new soundtrack and copies the source H.264/HEVC MP4/MOV video stream losslessly (-c:v copy).
  --dub is exclusive with --extend, --frames, --lora (only none), video presets, step cache, first/last/ref/canvas and upscalers.
  Video inpaint (gfx1100, default Euler preset only):
  --canvas VIDEO [--mask IMAGE|VIDEO[:invert][:grow=N][:feather=N]] [--denoise F in (0,1]]
  [--diff-diffusion auto|off] [--audio auto|canvas|generate|none] [--size WxH] [--frames N]
  [--facefix [on|off]]
  --facefix crops the mask union bbox (active > 0.02 across all frames) padded 50% per side,
  clamped to 4:1, aligned to 32 (minimum 64) and rendered at >= 0.26 MP, then pastes the
  decoded crop back onto the full canvas with the mask/feather alpha and an 8 px border ramp.
  --facefix requires --canvas VIDEO and --mask, rejects --remake/--first-frame/--last-frame/
  --pins/--ref, and --megapixels is unsupported (fixed 0.26 MP minimum). --facefix off equals
  ordinary inpaint. Example: tela render --canvas clip.mp4 --mask face.png:feather=12 --facefix
  --denoise 0.65 --audio clip.mp4 -o facefix.mp4
  --canvas must be a video file (image canvases keep the still-image route). Omitted --size uses
  round32(canvas). Omitted --frames delivers all 24 fps selected frames; explicit --frames N needs
  N selected source frames. Sampling uses the internal G=5+17k ceiling with last canvas/mask frame
  and audio-tail padding only; delivered video, composite and locked audio are trimmed to N.
  auto audio locks the canvas soundtrack; generate synthesizes audio; none mutes. --diff-diffusion
  on and auto with a soft latent mask are rejected because per-row timestep modulation is unavailable.
  --mask images support PNG/JPEG/WebP; video masks hold their last frame when shorter than the canvas.
  FL2VA: [--first-frame IMAGE] [--last-frame IMAGE] (at least 5 delivered frames)
  Ref2VA: --ref IMAGE[:0.92mp|:WxH|:match] (repeat in picture order, up to 9)
  Ref2VA: --ref VIDEO[:0.23mp] [--ffprobe FILE] (one visual guide, no source audio)
  Visual RefMod (standard FL2VA/Ref2VA): --refmod <name|path>[:strength[:copies]] (repeatable; none/off clears;
  strength 0..1 default 1; copies 1..10 default 1; bare names resolve refmods/NAME.safetensors). RefMods add
  visual reference rows in reference order after raw guide and before raw sheets; audio RefMods, remake,
  inpaint, extend, dub and chained --upscaler reject --refmod. refmod_device_validated is false until real GPU
  checks. Example: tela render --checkpoint ... --prompt ... --size 256x256 --frames 24 --refmod hero:0.8:2 -o out.mp4
  tela refmod --ref IMAGE|VIDEO[:WxH|:Xmp|:match|:max] (repeatable, visual sources only, up to 256)
    -o NAME|PATH [--name NAME] [--concept TYPE] [--concept-type TYPE] [--description TEXT] [--mask PNG]
    [--retention 0..1|fully_preserved|partially_preserved|attribute_transfer|weak_reference]
    [--frames N] [--dtype f32|f16|bf16] [--size WxH|Xmp] [--models DIR] [--device N]
    [--video-vae FILE] [--text-encoder FILE] [--audio-vae FILE] [--quant PART=TYPE ...]
    [--vram-budget auto|Ngb|Nmb] [--ram-budget auto|Ngb|Nmb] [--spill-dir DIR]
    [--qkv-chunk auto|off|N] [--preload-codecs on|off|auto]
    --video-vae overrides the Video VAE used for encoding (bare names search <root>/vae/); the other
    common model/codec flags are accepted and validated for Studio build-service compatibility.
    Bare -o names write $TELA_MODELS/refmods/NAME.safetensors (or --models/refmods/ when --models is given);
    explicit paths write there. One source writes v4 safetensors; multiple sources write a v5 bundle with
    refmod_meta metadata. Audio sources and :w/:prompt modifiers are rejected. Example:
    tela refmod --ref ref.png:0.92mp --concept character -o hero
  Extend: --extend <path>[:<frames>][:at=<idx>][:no-audio] (continuous tail context, default 0 aligned 5+17k)
  Extend rejects :soft, --lora, --video-preset, step cache, keyframes and --ref.
  Latent upscaler: --latent-upscaler <name|path|off>[:<S1>+<S2>|:denoise=<d>][:split=<sigma>][:size=WxH|x<scale>]
  Bare names resolve in latent_upscale_models/. split samples S1 steps, upscales the latent, then samples S2
  (needs --steps S1+S2 or matching --knots); refine runs the full schedule, upscales, then denoises the latent
  canvas; bare/upscale_only samples fully then upscales the latent only. Target defaults to 2x rounded to 32.
  Split/refine reject --extend, --dub, --canvas, --upscaler, Pika LCM and non-off step cache; split also rejects
  windowed/stop-after/resume flows. Latent upscaler device_validated is false until real GPU checks.
  Video routes --canvas VIDEO, --extend, --dub, --upscaler and --latent-upscaler are mutually exclusive; image --canvas stays on
  the still-image route. All four routes are CPU/offline verified only; device_validated is false until real GPU checks.
  tela doctor --json [--device N] [--models DIR]
  tela serve --listen 127.0.0.1:8765
  tela --studio-session (local JSON lines, protocol 1)
  tela remake-swap --stage check|render --swap-engine viggle_swap|viggle_edit|ref2va
    --guide VIDEO --ref IMAGE [--ref IMAGE ...] --size WxH --frames N --prompt TEXT -o NEW.mp4
    --checkpoint FILE [--fit exact|cover] [--pins SPEC] [--keyframe-until F] [--guide-mp MP]
    [--lora pika_h3_flex_ref2va_v1_bf16.safetensors[:strength][:branch]]
    [--models DIR] [--text-encoder FILE] [--video-vae FILE] [--audio-vae FILE] [--tokenizer DIR]
    [--quant attn=bf16|bf16-wmma|int8|ck-int8-tiled] [--seed N] [--device N]
    [--ffmpeg FILE] [--ffprobe FILE] [--preview on|off|auto|ansi|ascii]
    --stage timing is diagnostic only and rejects -o
  Default viggle_swap: viggle-remake-swap-int4.safetensors, 1..16 refs, --fit, optional timing.
  viggle_edit: viggle-remake-edit-int4.safetensors, 1..16 refs, --fit, --pins, --keyframe-until.
  ref2va: minimax-h3-ref2va-int4.safetensors, required Pika --lora, 1..9 image refs, no --fit/--pins.
  tela remake-swap requires a gfx1100 build; check and render both require a new -o FILE.mp4 path
  tela remake-probe --stage plan|encode|forward --guide FILE --ref IMAGE [--ref IMAGE ...] [--guide-mp 0.28]
    --size 64x64 --frames 5 [--checkpoint INT4 --prompt TEXT] (diagnostic only, no media)
  tela render -i VIDEO --upscaler relayvsr[:x2|x4][:quant=auto|int8|bf16][:detail=0..1][:interval=N][:seed=N][:vae=FILE]
    -o NEW.mp4 [--models DIR] [--vae FILE] [--seed N] [--vram-budget auto|12gb] [--crf 16]
    [--pix-fmt yuv420p|yuv444p] [--ffmpeg FILE] [--ffprobe FILE] [--device N]
    Standalone RelayVSR video upscaling (x2/x4, INT8-ConvRot/BF16); preserves FPS and audio.
  tela render -i face.png --upscaler relayvsr -o face_2x.png
  tela render -i IMAGE --upscaler relayvsr[:x2|x4][:quant=auto|int8|bf16][:detail=0..1][:interval=N][:seed=N][:vae=FILE]
    -o NEW.png|NEW.jpg|NEW.jpeg|NEW.webp [--models DIR] [--vae FILE] [--seed N]
    [--vram-budget auto|12gb] [--device N] (--ffmpeg/--ffprobe accepted and ignored;
    --crf/--pix-fmt/--frames/--audio rejected)
    Standalone RelayVSR x2/x4 still-image upscaling for PNG/JPEG/WebP RGB8 input (single-frame DiT
    keyframe + single-frame Flash VAE; interval has no effect on one frame); decoded/encoded
    in-process without ffmpeg. RelayVSR device_validated is false until real GPU validation
    completes (video and still image).
  tela render -i VIDEO --upscaler seedvr2[:x2][:vae=FILE][:quant=auto|int8|bf16]
    [:color-fix=lab|wavelet|adain|off][:batch=N][:overlap=N][:tile=N][:tile-overlap=N][:noise=F][:seed=N]
    -o NEW.mp4 [--models DIR] [--vae FILE] [--seed N] [--vram-budget auto|12gb] [--crf 16]
    [--pix-fmt yuv420p|yuv444p] [--ffmpeg FILE] [--ffprobe FILE] [--device N]
    Standalone SeedVR2 3B x2 video upscaling (EMA VAE + windowed DiT); preserves FPS and audio.
  tela render -i face.png --upscaler seedvr2-3b -o face_2x.png
  tela render -i IMAGE --upscaler seedvr2-3b[:x2][:vae=FILE][:quant=auto|int8|bf16]
    [:color-fix=lab|wavelet|adain|off][:tile=N][:tile-overlap=N][:noise=F][:seed=N]
    -o NEW.png|NEW.jpg|NEW.jpeg|NEW.webp [--models DIR] [--vae FILE] [--seed N]
    [--vram-budget auto|12gb] [--device N] (--ffmpeg/--ffprobe accepted and ignored;
    --crf/--pix-fmt/--frames/--audio rejected)
    Standalone SeedVR2 3B x2 still-image upscaling for PNG/JPEG/WebP RGB8 input (same modifiers as video;
    batch/overlap have no effect on one frame); decoded/encoded in-process without ffmpeg.
    SeedVR2 7B and video/image path mixing are rejected;
    SeedVR2 device_validated is false until real 3B GPU validation completes (video and still image).
  tela render --checkpoint VIDEO_DIT --prompt TEXT --size WxH --frames N
    --upscaler relayvsr[:x2|x4][:quant=auto|int8|bf16][:detail=0..1][:interval=N][:seed=N][:vae=FILE]
    -o out_2x.mp4
  tela render --checkpoint VIDEO_DIT --prompt TEXT --size WxH --frames N
    --upscaler seedvr2[:x2][:vae=FILE][:quant=auto|int8|bf16]
    [:color-fix=lab|wavelet|adain|off][:batch=N][:overlap=N][:tile=N][:tile-overlap=N][:noise=F][:seed=N]
    -o out_2x.mp4
    Chained video generation + pixel upscaling in one call: standard FL2VA (text/first/last frame) and
    Ref2VA generation pass decoded RGB frames and generated audio directly to RelayVSR (x2/x4) or SeedVR2 3B
    (x2); the base generator is deloaded before upscaling and one final H.264/AAC MP4 is encoded (no
    intermediate lossy MP4). --upscaler off|none disables chaining. Chained upscaling is exclusive with
    --latent-upscaler, --extend, --dub and --canvas; image generation, SeedVR2 7B and other routes are
    rejected. Chained device_validated is false until real GPU checks.
    Example: tela render --checkpoint ... --prompt ... --size ... --frames ... --upscaler relayvsr -o out_2x.mp4
  tela video-probe --checkpoint FILE --prompt TEXT [--seed N] (one 64x64 five-frame evaluation, no media)
  tela image-check --size WIDTHxHEIGHT [--condition-tokens N --reference-rows N --canvas on|off --free-mib N --vram-budget 12gb] (geometry only)
  tela video-check --models DIR --checkpoint FILE [--video-vae FILE --audio-vae FILE] [--size 1312x736 --frames 120]
  [--lora FILE[:strength[:branch]]] [--text-rows 8 --extra-rows 0 --free-mib N] (DiT memory estimate only)
Swap with forced guide audio is exclusive to remake-swap. RelayVSR video and still-image, SeedVR2 3B video
and SeedVR2 3B still-image (PNG/JPEG/WebP) standalone super-resolution and chained video generation +
RelayVSR/SeedVR2 3B upscaling are supported (chained, RelayVSR and SeedVR2 device validation pending);
SeedVR2 7B is unavailable.";

pub(super) fn roots(args: &[String]) -> Vec<PathBuf> {
    if let Some(root) = str_arg(args, "--models") {
        return vec![root.into()];
    }
    let mut dirs = Vec::new();
    for var in ["TELA_MODELS", "COMFYUI_MODELS"] {
        if let Some(value) = std::env::var_os(var).filter(|v| !v.is_empty() && v != "off") {
            for path in std::env::split_paths(&value) {
                if !path.as_os_str().is_empty() && !dirs.contains(&path) {
                    dirs.push(path);
                }
            }
        }
    }
    dirs
}
pub(super) fn find_file(dirs: &[PathBuf], folder: &str, spec: &str) -> Option<PathBuf> {
    let file = PathBuf::from(spec);
    if file.is_absolute() {
        return file.is_file().then_some(file);
    }
    for dir in dirs {
        for candidate in [dir.join(folder).join(&file), dir.join(&file)] {
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    file.is_file().then_some(file)
}
pub(super) const SWAP_CHECKPOINT: &str = "viggle-remake-swap-int4.safetensors";
pub(super) const SWAP_TEXT_ENCODER: &str = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors";
pub(super) const SWAP_VIDEO_VAE: &str = "minimax_h3_video_vae_int8_convrot.safetensors";
pub(super) const SWAP_AUDIO_VAE: &str = "minimax_h3_audio_vae_fp32.safetensors";

struct ModelSpec<'a> {
    flag: &'a str,
    env: &'a str,
    folder: &'a str,
    defaults: &'a [&'a str],
}

fn model_path_from(
    dirs: &[PathBuf],
    explicit: Option<&str>,
    has_models: bool,
    env_path: Option<&Path>,
    spec: ModelSpec<'_>,
) -> Result<PathBuf> {
    let ModelSpec {
        flag,
        env,
        folder,
        defaults,
    } = spec;
    if let Some(spec) = explicit.filter(|s| *s != "auto") {
        return find_file(dirs, folder, spec)
            .ok_or_else(|| format!("{flag} file not found: {spec}").into());
    }
    if has_models {
        if let Some(path) = defaults
            .iter()
            .find_map(|name| find_file(dirs, folder, name))
        {
            return Ok(path);
        }
    }
    if let Some(path) = env_path.filter(|p| !p.as_os_str().is_empty()) {
        return Ok(path.to_path_buf());
    }
    defaults
        .iter()
        .find_map(|name| find_file(dirs, folder, name))
        .ok_or_else(|| format!("set {env} or supply {flag} under {folder}").into())
}
pub fn model_path_with(
    args: &[String],
    flag: &str,
    env: &str,
    folder: &str,
    defaults: &[&str],
    env_lookup: &dyn Fn(&str) -> Option<PathBuf>,
) -> Result<PathBuf> {
    let dirs = roots(args);
    let env_path = env_lookup(env);
    model_path_from(
        &dirs,
        str_arg(args, flag).as_deref(),
        str_arg(args, "--models").is_some(),
        env_path.as_deref(),
        ModelSpec {
            flag,
            env,
            folder,
            defaults,
        },
    )
}
pub fn model_path(
    args: &[String],
    flag: &str,
    env: &str,
    folder: &str,
    defaults: &[&str],
) -> Result<PathBuf> {
    model_path_with(args, flag, env, folder, defaults, &|key| {
        std::env::var_os(key).map(PathBuf::from)
    })
}
pub fn tokenizer_with(
    args: &[String],
    env_lookup: &dyn Fn(&str) -> Option<PathBuf>,
) -> Result<PathBuf> {
    if let Some(dir) = str_arg(args, "--tokenizer")
        .map(PathBuf::from)
        .or_else(|| env_lookup("TELA_TOKENIZER").filter(|p| !p.as_os_str().is_empty()))
    {
        return Ok(dir);
    }
    roots(args)
        .iter()
        .flat_map(|root| {
            [
                root.join("text_encoders/qwen25_tokenizer"),
                root.join("../comfy/text_encoders/qwen25_tokenizer"),
            ]
        })
        .find(|dir| dir.join("vocab.json").is_file() && dir.join("merges.txt").is_file())
        .ok_or_else(|| "set TELA_TOKENIZER to the qwen25_tokenizer directory".into())
}
pub fn tokenizer(args: &[String]) -> Result<PathBuf> {
    tokenizer_with(args, &|key| std::env::var_os(key).map(PathBuf::from))
}

pub(super) fn swap_platform_supported(compiled_arch: &str, device_arch: &str) -> bool {
    compiled_arch == "gfx1100" && device_arch == "gfx1100"
}
pub(super) fn swap_build_supported(compiled_arch: &str) -> bool {
    compiled_arch == "gfx1100"
}
pub(super) fn require_swap_build() -> Result<()> {
    if swap_build_supported(env!("TELA_COMPILED_ARCH")) {
        Ok(())
    } else {
        Err("remake-swap requires a gfx1100 build".into())
    }
}
const SWAP_ENGINES: [&str; 3] = ["viggle_swap", "viggle_edit", "ref2va"];
fn swap_capabilities(compiled_arch: &str, device_arch: &str) -> Value {
    let supported = swap_platform_supported(compiled_arch, device_arch);
    let (engines, attention) = if supported {
        (
            json!(SWAP_ENGINES),
            json!(["bf16", "bf16-wmma", "int8", "ck-int8-tiled"]),
        )
    } else {
        (json!([]), json!([]))
    };
    json!({
        "swap": supported,
        "swap_engines": engines,
        "swap_attention": attention,
        "swap_cli": "remake-swap",
    })
}

/// Same validation as `remake-swap` preflight, shared with doctor model probing.
pub(super) fn check_swap_checkpoint(path: &Path) -> Result<tela_core::video::VideoDit> {
    tela_hip::video_generation::SwapModel::check_name(path)?;
    let resolved = path.canonicalize()?;
    tela_hip::video_generation::SwapModel::check_name(&resolved)?;
    let st = tela_core::MappedSafeTensors::open(resolved)?;
    Ok(tela_core::video::VideoDit::inspect(&st)?)
}
pub(super) fn check_remake_checkpoint(
    engine: tela_core::remake::RemakeEngine,
    path: &Path,
) -> Result<tela_core::video::VideoDit> {
    use tela_core::remake::RemakeEngine;
    if engine == RemakeEngine::ViggleSwap {
        return check_swap_checkpoint(path);
    }
    let check = |path: &Path| -> Result<()> {
        match engine {
            RemakeEngine::ViggleEdit => tela_hip::video_generation::EditModel::check_name(path)?,
            RemakeEngine::Ref2va => tela_hip::video_generation::Ref2vaModel::check_name(path)?,
            RemakeEngine::ViggleSwap => unreachable!(),
        }
        Ok(())
    };
    check(path)?;
    let resolved = path.canonicalize()?;
    check(&resolved)?;
    let st = tela_core::MappedSafeTensors::open(resolved)?;
    Ok(tela_core::video::VideoDit::inspect(&st)?)
}
pub(super) fn check_ref2va_lora(path: &Path) -> Result<tela_hip::video_lora::Adapter> {
    let adapter = tela_hip::video_lora::Adapter::open(path, 1.0)?;
    if adapter.recipe() != tela_hip::video_lora::Recipe::Pika {
        return Err("ref2va requires the Pika Flex Ref2VA 6-step adapter".into());
    }
    Ok(adapter)
}
pub(super) fn check_swap_text_encoder(path: &Path) -> Result<()> {
    let st = tela_core::MappedSafeTensors::open(path)?;
    tela_hip::edit_gpu::qwen_weights::ranges(&st, 50)?;
    Ok(())
}
pub(super) fn check_swap_video_vae(path: &Path) -> Result<tela_core::MappedSafeTensors> {
    let st = tela_core::MappedSafeTensors::open(path)?;
    tela_core::video::inspect_video_vae(&st)?;
    tela_core::video_encoder::inspect(&st)?;
    Ok(st)
}
pub(super) fn check_swap_audio_vae(path: &Path) -> Result<tela_core::MappedSafeTensors> {
    let st = tela_core::MappedSafeTensors::open(path)?;
    tela_core::video::inspect_audio_vae(&st)?;
    Ok(st)
}
pub(super) fn check_tokenizer_dir(path: &Path) -> Result<()> {
    super::BpeTokenizer::from_dir(path)?;
    Ok(())
}

const SWAP_ASSETS: [&str; 5] = [
    "checkpoint",
    "text_encoder",
    "video_vae",
    "audio_vae",
    "tokenizer",
];
const EDIT_ASSETS: [&str; 5] = [
    "checkpoint",
    "text_encoder",
    "video_vae",
    "audio_vae",
    "tokenizer",
];
const REF2VA_ASSETS: [&str; 6] = [
    "checkpoint",
    "lora",
    "text_encoder",
    "video_vae",
    "audio_vae",
    "tokenizer",
];
fn probe_swap_asset(
    expected: &str,
    expects_dir: bool,
    result: Result<PathBuf>,
    validate: impl FnOnce(&Path) -> Result<Value>,
) -> Value {
    let path = match result {
        Ok(path) => path,
        Err(error) => {
            return json!({"status":"missing","expected":expected,"error":error.to_string()})
        }
    };
    let exists = if expects_dir {
        path.is_dir()
    } else {
        path.is_file()
    };
    if !exists {
        return json!({"status":"missing","expected":expected,"path":path});
    }
    match validate(&path) {
        Ok(extra) => {
            let mut record = json!({"status":"ok","path":path});
            if let (Some(dst), Some(src)) = (record.as_object_mut(), extra.as_object()) {
                for (key, value) in src {
                    dst.insert(key.clone(), value.clone());
                }
            }
            record
        }
        Err(error) => json!({"status":"invalid","path":path,"error":error.to_string()}),
    }
}
fn resolve_probe_arg(
    args: &[String],
    dirs: &[PathBuf],
    has_models: bool,
    env_lookup: &dyn Fn(&str) -> Option<PathBuf>,
    flag: &str,
    env: &str,
    folder: &str,
    defaults: &[&str],
) -> Result<PathBuf> {
    let explicit = str_arg(args, flag);
    let env_path = env_lookup(env);
    model_path_from(
        dirs,
        explicit.as_deref(),
        has_models,
        env_path.as_deref(),
        ModelSpec {
            flag,
            env,
            folder,
            defaults,
        },
    )
}
fn probe_checkpoint_asset(
    engine: tela_core::remake::RemakeEngine,
    args: &[String],
    dirs: &[PathBuf],
    has_models: bool,
    env_lookup: &dyn Fn(&str) -> Option<PathBuf>,
) -> Value {
    let expected = engine.checkpoint();
    probe_swap_asset(
        expected,
        false,
        resolve_probe_arg(
            args,
            dirs,
            has_models,
            env_lookup,
            "--checkpoint",
            "TELA_VIDEO_DIT",
            "diffusion_models",
            &[expected],
        ),
        |path| {
            let model = check_remake_checkpoint(engine, path)?;
            Ok(json!({
                "layout": "signed_int4_walsh",
                "groups": model.groups,
                "ranks": model.ranks,
            }))
        },
    )
}
fn probe_common_assets(
    args: &[String],
    dirs: &[PathBuf],
    has_models: bool,
    env_lookup: &dyn Fn(&str) -> Option<PathBuf>,
) -> serde_json::Map<String, Value> {
    let mut assets = serde_json::Map::new();
    assets.insert(
        "text_encoder".into(),
        probe_swap_asset(
            SWAP_TEXT_ENCODER,
            false,
            resolve_probe_arg(
                args,
                dirs,
                has_models,
                env_lookup,
                "--text-encoder",
                "TELA_TEXT_ENCODER",
                "text_encoders",
                &[SWAP_TEXT_ENCODER],
            ),
            |path| {
                check_swap_text_encoder(path)?;
                Ok(json!({}))
            },
        ),
    );
    assets.insert(
        "video_vae".into(),
        probe_swap_asset(
            SWAP_VIDEO_VAE,
            false,
            resolve_probe_arg(
                args,
                dirs,
                has_models,
                env_lookup,
                "--video-vae",
                "TELA_VIDEO_VAE",
                "vae",
                &[SWAP_VIDEO_VAE],
            ),
            |path| {
                check_swap_video_vae(path)?;
                Ok(json!({}))
            },
        ),
    );
    assets.insert(
        "audio_vae".into(),
        probe_swap_asset(
            SWAP_AUDIO_VAE,
            false,
            resolve_probe_arg(
                args,
                dirs,
                has_models,
                env_lookup,
                "--audio-vae",
                "TELA_AUDIO_VAE",
                "vae",
                &[SWAP_AUDIO_VAE],
            ),
            |path| {
                check_swap_audio_vae(path)?;
                Ok(json!({}))
            },
        ),
    );
    assets.insert(
        "tokenizer".into(),
        probe_swap_asset(
            "text_encoders/qwen25_tokenizer",
            true,
            tokenizer_with(args, env_lookup),
            |path| {
                check_tokenizer_dir(path)?;
                Ok(json!({}))
            },
        ),
    );
    assets
}
fn lora_file_argument(raw: &str) -> &str {
    let spec = raw.strip_suffix(":branch").unwrap_or(raw);
    match spec.rsplit_once(':') {
        Some((path, value))
            if path.to_ascii_lowercase().ends_with(".safetensors")
                && value.parse::<f32>().is_ok() =>
        {
            path
        }
        _ => spec,
    }
}
fn resolve_ref2va_lora(args: &[String], dirs: &[PathBuf]) -> Result<PathBuf> {
    let default = tela_hip::video_lora::PIKA_NAME;
    if let Some(raw) = str_arg(args, "--lora") {
        if raw == "none" {
            return Err(format!("ref2va requires --lora {default}").into());
        }
        let spec = lora_file_argument(&raw);
        if spec.trim().is_empty() {
            return Err("empty ref2va --lora".into());
        }
        return find_file(dirs, "loras", spec)
            .ok_or_else(|| format!("--lora file not found: {spec}").into());
    }
    find_file(dirs, "loras", default)
        .ok_or_else(|| format!("supply loras/{default} under --models or pass --lora").into())
}
fn engine_probe_summary(
    engine: tela_core::remake::RemakeEngine,
    compiled_arch: &str,
    device_arch: &str,
    assets: serde_json::Map<String, Value>,
    asset_names: &[&str],
) -> Value {
    let supported = swap_platform_supported(compiled_arch, device_arch);
    let mut issues = Vec::new();
    if !supported {
        issues.push(format!(
            "platform: {} requires ROCm gfx1100 (build={compiled_arch}, device={device_arch})",
            engine.name()
        ));
    }
    for name in asset_names {
        let Some(asset) = assets.get(*name) else {
            issues.push(format!("{name}: missing"));
            continue;
        };
        if asset["status"] != "ok" {
            let detail = asset["error"]
                .as_str()
                .or_else(|| asset["path"].as_str())
                .or_else(|| asset["expected"].as_str())
                .unwrap_or("unavailable");
            issues.push(format!("{name}: {detail}"));
        }
    }
    json!({
        "engine": engine.name(),
        "cli": "remake-swap",
        "supported": supported,
        "ready": supported && issues.is_empty(),
        "assets": assets,
        "issues": issues,
        "contract": engine.contract(),
    })
}
fn probe_swap_models(
    args: &[String],
    dirs: &[PathBuf],
    compiled_arch: &str,
    device_arch: &str,
    env_lookup: &dyn Fn(&str) -> Option<PathBuf>,
) -> Value {
    use tela_core::remake::RemakeEngine;
    let has_models = str_arg(args, "--models").is_some();
    let common = probe_common_assets(args, dirs, has_models, env_lookup);
    let with_common = |mut assets: serde_json::Map<String, Value>| {
        for name in ["text_encoder", "video_vae", "audio_vae", "tokenizer"] {
            assets.insert(name.into(), common[name].clone());
        }
        assets
    };
    let mut swap_assets = serde_json::Map::new();
    swap_assets.insert(
        "checkpoint".into(),
        probe_checkpoint_asset(RemakeEngine::ViggleSwap, args, dirs, has_models, env_lookup),
    );
    let swap_assets = with_common(swap_assets);
    let mut edit_assets = serde_json::Map::new();
    edit_assets.insert(
        "checkpoint".into(),
        probe_checkpoint_asset(RemakeEngine::ViggleEdit, args, dirs, has_models, env_lookup),
    );
    let edit_assets = with_common(edit_assets);
    let mut ref2va_assets = serde_json::Map::new();
    ref2va_assets.insert(
        "checkpoint".into(),
        probe_checkpoint_asset(RemakeEngine::Ref2va, args, dirs, has_models, env_lookup),
    );
    ref2va_assets.insert(
        "lora".into(),
        probe_swap_asset(
            tela_hip::video_lora::PIKA_NAME,
            false,
            resolve_ref2va_lora(args, dirs),
            |path| {
                let adapter = check_ref2va_lora(path)?;
                Ok(json!({
                    "recipe": adapter.recipe().name(),
                    "tensors": adapter.tensor_count(),
                    "block_bytes": adapter.block_bytes(),
                }))
            },
        ),
    );
    let ref2va_assets = with_common(ref2va_assets);
    let swap_summary = swap_probe_summary(compiled_arch, device_arch, swap_assets);
    let edit_summary = engine_probe_summary(
        RemakeEngine::ViggleEdit,
        compiled_arch,
        device_arch,
        edit_assets,
        &EDIT_ASSETS,
    );
    let ref2va_summary = engine_probe_summary(
        RemakeEngine::Ref2va,
        compiled_arch,
        device_arch,
        ref2va_assets,
        &REF2VA_ASSETS,
    );
    let mut report = swap_summary.clone();
    report["engines"] = json!({
        "viggle_swap": swap_summary,
        "viggle_edit": edit_summary,
        "ref2va": ref2va_summary,
    });
    report
}
fn swap_probe_summary(
    compiled_arch: &str,
    device_arch: &str,
    assets: serde_json::Map<String, Value>,
) -> Value {
    engine_probe_summary(
        tela_core::remake::RemakeEngine::ViggleSwap,
        compiled_arch,
        device_arch,
        assets,
        &SWAP_ASSETS,
    )
}
fn checkpoint_engine(path: &Path) -> Option<tela_core::remake::RemakeEngine> {
    use tela_core::remake::RemakeEngine;
    let name = path.file_name()?.to_str()?;
    if name.eq_ignore_ascii_case(SWAP_CHECKPOINT) {
        return Some(RemakeEngine::ViggleSwap);
    }
    [RemakeEngine::ViggleEdit, RemakeEngine::Ref2va]
        .into_iter()
        .find(|engine| name.eq_ignore_ascii_case(engine.checkpoint()))
}

pub fn select_device(args: &[String]) -> Result<i32> {
    let device = match str_arg(args, "--device") {
        Some(v) if !v.starts_with("--") => v.parse::<i32>()?,
        _ => 0,
    };
    if device < 0 {
        return Err("invalid device ordinal".into());
    }
    tela_hip::select_device(device)?;
    Ok(device)
}
fn still_image_capabilities() -> Value {
    json!({
        "targets": ["video", "image"],
        "relayvsr_image": true,
        "image_supported_models": ["relayvsr", "seedvr2"],
        "image_flag_scope": "relayvsr",
        "image_note": "image=true is the legacy RelayVSR image flag; relayvsr_image=true advertises RelayVSR x2/x4 still images and seedvr2_image=true advertises SeedVR2 3B still images (both png/jpg/jpeg/webp)",
        "relayvsr_image_formats": ["png", "jpg", "jpeg", "webp"],
        "relayvsr_image_modes": [2, 4],
        "relayvsr_image_modifiers": ["x2", "x4", "quant", "detail", "interval", "vae", "seed"],
        "relayvsr_image_single_frame": true,
        "relayvsr_image_no_audio": true,
        "relayvsr_image_cli": "tela render -i face.png --upscaler relayvsr -o face_2x.png",
        "relayvsr_image_device_validated": false,
        "seedvr2_image": true,
        "seedvr2_image_formats": ["png", "jpg", "jpeg", "webp"],
        "seedvr2_image_modes": ["x2"],
        "seedvr2_image_modifiers": ["x2", "vae", "quant", "color-fix", "tile", "tile-overlap", "noise", "seed"],
        "seedvr2_image_single_frame": true,
        "seedvr2_image_no_audio": true,
        "seedvr2_image_cli": "tela render -i face.png --upscaler seedvr2-3b -o face_2x.png",
        "seedvr2_image_device_validated": false
    })
}

fn video_upscale_capability() -> Value {
    // Kept as two json! literals so the macro expansion stays below the
    // default recursion limit; the merged object is the public contract.
    let mut cap = json!({
        "available": true,
        "target": "video",
        "models": ["relayvsr", "seedvr2"],
        "aliases": ["relayvsr", "relayvsr-x2", "relayvsr-x4", "seedvr2", "seedvr2-3b", "seedvr2_3b"],
        "scales": [2, 4],
        "weights": ["int8_convrot", "bf16"],
        "quant": ["auto", "int8", "bf16"],
        "standalone": true,
        "chained": true,
        "chained_models": ["relayvsr", "seedvr2-3b"],
        "chained_upscalers": {"relayvsr": [2, 4], "seedvr2-3b": [2]},
        "chained_generation_only_video": true,
        "chained_routes": ["text_to_video", "fl2va", "ref2va"],
        "chained_audio": "preserve_generated",
        "chained_intermediate_lossy": false,
        "chained_device_validated": false,
        "chained_cli": "tela render --checkpoint ... --prompt ... --size ... --frames ... --upscaler relayvsr -o out_2x.mp4",
        // Legacy flat `image` flag reports RelayVSR still-image support (true).
        "image": true,
        "seedvr2": true,
        "seedvr2_models": ["seedvr2-3b"],
        "seedvr2_aliases": ["seedvr2", "seedvr2-3b", "seedvr2_3b"],
        "seedvr2_scales": [2],
        "seedvr2_weights": ["int8_convrot", "bf16"],
        "seedvr2_quant": ["auto", "int8", "bf16"],
        "seedvr2_color_fix": ["lab", "wavelet", "adain", "off"],
        "seedvr2_7b": false,
        "seedvr2_chained": true,
        "seedvr2_device_validated": false,
        "seedvr2_cli": "tela render -i VIDEO --upscaler seedvr2 -o NEW.mp4",
        "preserve_fps": true,
        "preserve_audio": true,
        "audio_codec": "aac",
        "output_format": "mp4",
        "pix_fmt": ["yuv420p", "yuv444p"],
        "vram_budget": true,
        "device_validated": false,
        "cli": "tela render -i VIDEO --upscaler relayvsr -o NEW.mp4"
    });
    if let (Some(dst), Some(src)) = (cap.as_object_mut(), still_image_capabilities().as_object()) {
        for (key, value) in src {
            dst.insert(key.clone(), value.clone());
        }
    }
    cap
}

fn refmod_capabilities() -> Value {
    json!({
        "refmod": true,
        "refmod_build": true,
        "refmod_render": true,
        "refmod_visual": true,
        "refmod_audio": false,
        "refmod_device_validated": false,
        "refmod_formats": ["v4", "v5"],
        "refmod_dtypes": ["f32", "f16", "bf16"],
        "refmod_max_bundle_members": tela_core::refmod::MAX_BUNDLE_MEMBERS,
        "refmod_max_copies": tela_core::refmod::MAX_COPIES,
        "refmod_folder": "refmods",
        "refmod_supported_routes": ["FL2VA", "Ref2VA"],
        "refmod_rejected_routes": ["audio_refmod", "remake", "inpaint", "extend", "dub", "chained_upscaler"],
        "refmod_cli": "tela refmod --ref IMAGE|VIDEO[:WxH|:Xmp|:match|:max] -o NAME|PATH",
        "refmod_render_cli": "--refmod <name|path>[:strength[:copies]]"
    })
}

fn apply_refmod_capabilities(caps: &mut Value) {
    if let (Some(dst), Some(src)) = (caps.as_object_mut(), refmod_capabilities().as_object()) {
        for (key, value) in src {
            dst.insert(key.clone(), value.clone());
        }
    }
}

fn latent_upscaler_capabilities() -> Value {
    json!({
        "latent_upscaler": true,
        "latent_upscaler_device_validated": false,
        "latent_upscaler_modes": ["split", "refine", "upscale_only"],
        "latent_upscaler_weights": ["f16", "bf16", "f32"],
        "latent_upscaler_models": [
            "h3_upscaler_lms_v0.1",
            "minimax_h3_latent_upscaler_3d_conv_v1_bf16"
        ],
        "latent_upscaler_folder": "latent_upscale_models",
        "latent_upscaler_cli": "--latent-upscaler <name|path|off>[:<S1>+<S2>|:denoise=<d>][:split=<sigma>][:size=WxH|x<scale>]"
    })
}

fn apply_latent_upscaler_capabilities(caps: &mut Value) {
    if let (Some(dst), Some(src)) = (
        caps.as_object_mut(),
        latent_upscaler_capabilities().as_object(),
    ) {
        for (key, value) in src {
            dst.insert(key.clone(), value.clone());
        }
    }
}

fn has_upscaler_input(args: &[String]) -> bool {
    args.iter().any(|v| v == "-i" || v == "--input")
}

fn upscaler_value(args: &[String]) -> Option<&str> {
    args.windows(2)
        .find(|pair| pair[0] == "--upscaler")
        .map(|pair| pair[1].as_str())
}

fn upscaler_disabled(args: &[String]) -> bool {
    matches!(upscaler_value(args), Some(v) if v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("none"))
}

/// Generation-side options that distinguish a chained `tela render --upscaler`
/// request from standalone `tela render -i VIDEO --upscaler ...`.
fn is_chained_upscale_args(args: &[String]) -> bool {
    upscaler_value(args).is_some()
        && !upscaler_disabled(args)
        && !has_upscaler_input(args)
        && args.iter().any(|v| {
            matches!(
                v.as_str(),
                "--prompt"
                    | "--checkpoint"
                    | "--size"
                    | "--frames"
                    | "--steps"
                    | "--first-frame"
                    | "--last-frame"
                    | "--ref"
                    | "--refmod"
                    | "--video-vae"
                    | "--audio-vae"
                    | "--text-encoder"
                    | "--tokenizer"
                    | "--lora"
                    | "--video-preset"
                    | "--latent-upscaler"
                    | "--extend"
                    | "--canvas"
                    | "--dub"
                    | "--knots"
                    | "--shift"
                    | "--cfg"
                    | "--audio"
            )
        })
}

fn is_standalone_upscale_args(args: &[String]) -> bool {
    has_upscaler_input(args)
        || (upscaler_value(args).is_some()
            && !upscaler_disabled(args)
            && !is_chained_upscale_args(args))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RenderRoute {
    StandaloneUpscale,
    Dub,
    Video,
    Image,
}

fn render_route(args: &[String]) -> RenderRoute {
    if is_standalone_upscale_args(args) {
        return RenderRoute::StandaloneUpscale;
    }
    if args
        .chunks(2)
        .any(|p| p.first().is_some_and(|v| v == "--dub"))
    {
        return RenderRoute::Dub;
    }
    if args.iter().any(|v| v == "--extend")
        || is_video_render(args)
        || is_chained_upscale_args(args)
    {
        return RenderRoute::Video;
    }
    RenderRoute::Image
}

/// Preview/HUD contract advertised to Studio. `video_hud_v1` covers the
/// ordinary video render path and all three remake-swap render routes.
fn preview_capabilities() -> Value {
    json!({"video_preview": true, "video_hud_v1": true})
}

fn apply_preview_capabilities(caps: &mut Value) {
    if let (Some(dst), Some(src)) = (caps.as_object_mut(), preview_capabilities().as_object()) {
        for (key, value) in src {
            dst.insert(key.clone(), value.clone());
        }
    }
}

fn doctor(args: &[String]) -> Result<()> {
    let device = select_device(args)?;
    let (free, total) = tela_hip::vram_info();
    let gpus: Vec<Value> = tela_hip::visible_devices()?
        .into_iter()
        .map(|gpu| {
            let mut item = json!({
                "device":gpu.ordinal, "name":gpu.name, "cc":0, "support":"rocm",
                "arch":gpu.arch, "vram_total_mb":gpu.total_bytes >> 20,
            });
            if let Some(luid) = gpu.adapter_luid {
                item["adapter_luid"] = json!(format!("{luid:016x}"));
            }
            if gpu.ordinal == device && total != 0 {
                item["vram_free_mb"] = json!(free >> 20);
                item["vram_total_mb"] = json!(total >> 20);
            }
            item
        })
        .collect();
    let selected = gpus
        .get(device as usize)
        .ok_or("selected HIP device is unavailable")?;
    let device_arch = selected["arch"].as_str().unwrap_or("");
    let dirs = roots(args);
    let mut checkpoints = Vec::<Value>::new();
    for dir in &dirs {
        if let Ok(entries) = std::fs::read_dir(dir.join("diffusion_models")) {
            for path in entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|s| s == "safetensors"))
            {
                let Ok(st) = tela_core::MappedSafeTensors::open(&path) else {
                    continue;
                };
                if let Ok(model) = tela_core::video::VideoDit::inspect(&st) {
                    let filename = path.file_name().unwrap_or_default().to_string_lossy();
                    if let Some(engine) = checkpoint_engine(&path).filter(|engine| {
                        path.canonicalize()
                            .ok()
                            .is_some_and(|p| checkpoint_engine(&p) == Some(*engine))
                    }) {
                        checkpoints.push(json!({"filename":filename,
                            "path":path,"role":"swap","engine":engine.name(),"cli":"remake-swap",
                            "layout":"signed_int4_walsh","groups":model.groups,"ranks":model.ranks}));
                    } else {
                        checkpoints.push(json!({"filename":filename,
                            "path":path,"role":"video","layout":"signed_int4_walsh","groups":model.groups,"ranks":model.ranks}));
                    }
                } else if st.has("adaln_t_table")
                    && st.has("video_patch_proj.weight")
                    && !st.has("audio_patch_proj.weight")
                {
                    checkpoints.push(json!({"filename":path.file_name().unwrap_or_default().to_string_lossy(),"path":path,"role":"image"}));
                }
            }
        }
    }
    let swap_probe = probe_swap_models(
        args,
        &dirs,
        env!("TELA_COMPILED_ARCH"),
        device_arch,
        &|key| std::env::var_os(key).map(PathBuf::from),
    );
    #[cfg(tela_gfx1030)]
    super::check_image_flags(|key| std::env::var(key).as_deref() == Ok("1"))?;
    let image_attention = super::request::image_attention_modes(
        env!("TELA_COMPILED_ARCH"),
        device_arch,
        cfg!(target_os = "linux"),
    );
    let image_default = tela_hip::dev_block::DitKernels::for_image()
        .attention
        .name();
    let video_attention: &[&str] = if env!("TELA_COMPILED_ARCH") == "gfx1100" {
        &["bf16", "bf16-wmma"]
    } else {
        &["bf16"]
    };
    let mut caps = json!({"studio_session":1,"image":true,"image_edit":true,"image_attention":image_attention,"image_attention_default":image_attention.contains(&image_default).then_some(image_default),"image_max_edit_patches":super::image_check::MAX_PATCHES,"image_canvas_max_side":super::image_check::MAX_SIDE,"image_chunking":true,"image_ref_sizing":["auto","legacy","area"],"image_ref_area_min_patches":automatic_area_target().then_some(AREA_MIN_PATCHES),"video":true,"text_to_video":true,"video_audio":true,
        "video_attention_default":super::video::default_attention().name(),
        "video_attention":video_attention,"video_czx15":true,
        "video_lightx2v_fl2va_8step":env!("TELA_COMPILED_ARCH")=="gfx1100",
        "video_step_cache":["off","tea","taylor"],"video_taylor_alpha":tela_hip::video_forward::StepCache::DEFAULT_ALPHA,"video_step_cache_default_threshold":tela_hip::video_forward::StepCache::DEFAULT_THRESHOLD,
        "video_dit_quant":["int4"],"video_sampler":["euler"],"video_fps":24,"image_to_video":true,"video_keyframes":true,"reference_to_video":true,"video_max_reference_images":tela_core::video_condition::MAX_SHEETS,"video_reference_files":true,"upscale":false,"inpaint":true,"facefix":false,
        "video_dub":super::video_dub::supported(env!("TELA_COMPILED_ARCH")),
        "video_dub_device_validated":false,
        "text_quant":["int8"],"dit_quant":["w4a8","int8"],"ram_budget":true});
    caps["video_upscale"] = video_upscale_capability();
    apply_refmod_capabilities(&mut caps);
    apply_latent_upscaler_capabilities(&mut caps);
    apply_preview_capabilities(&mut caps);
    if env!("TELA_COMPILED_ARCH") == "gfx1100" {
        caps["video_lightx_fast"] = json!(true);
        caps["video_czx15_fast"] = json!(true);
        caps["video_pika_fast"] = json!(true);
        caps["video_vae_attention"] = json!(["original", "ck-int8"]);
        caps["video_lora_gemm"] = json!(["ordered", "vector128", "wmma-bf16"]);
        caps["video_attention"] = json!(["bf16", "bf16-wmma", "ck-int8-tiled", "ck-sol-tiled"]);
        caps["video_pika_ref2va_6step"] = json!(true);
        caps["video_sampler"] = json!(["euler", "lcm"]);
    }
    caps["video_inpaint"] = json!(video_inpaint_enabled(env!("TELA_COMPILED_ARCH")));
    caps["video_inpaint_device_validated"] = json!(false);
    caps["video_inpaint_mask_formats"] = json!(["png", "jpg", "jpeg", "webp", "video"]);
    caps["video_inpaint_diff_diffusion"] = json!(["auto", "off"]);
    caps["video_inpaint_audio"] = json!(["auto", "canvas", "forced", "generate", "none"]);
    caps["video_inpaint_per_row_timestep"] = json!(false);
    caps["video_inpaint_delivery_frames"] = json!("requested N or all selected 24 fps frames");
    caps["video_inpaint_sampling_frames"] =
        json!("5 + 17k ceiling of delivered N; padded for sampling only");
    caps["video_inpaint_trimmed_to_delivered"] = json!(true);
    apply_video_inpaint_facefix_capabilities(
        &mut caps,
        video_inpaint_enabled(env!("TELA_COMPILED_ARCH")),
    );
    let swap_caps = swap_capabilities(env!("TELA_COMPILED_ARCH"), device_arch);
    if let Some(swap) = swap_caps.as_object() {
        for (key, value) in swap {
            caps[key.as_str()] = value.clone();
        }
    }
    caps["video_extend"] = super::video_extend::capability();
    let report = json!({"ok":true,"version":env!("CARGO_PKG_VERSION"),"backend":"rocm","abi_version":0,
        "build":{"backend":"rocm","arch":env!("TELA_COMPILED_ARCH")},
        "gpu":selected, "gpu_count":gpus.len(), "gpus":gpus,
        "host":{"os":std::env::consts::OS,"ram_avail_mb":super::ram::available().unwrap_or_default()>>20},
        "models":{"roots":dirs,"write_dir":dirs.first(),"checkpoints":checkpoints,"swap":swap_probe},
        "media":{"codec_gazer":false},"capabilities":caps});
    println!("{report}");
    Ok(())
}

fn reference(spec: &str) -> Result<(String, Option<f64>)> {
    // Preserve the drive prefix on Windows. Studio appends a per-image area cap.
    if let Some((path, suffix)) = spec.rsplit_once(':') {
        if let Some(mp) = suffix.strip_suffix("mp") {
            let cap = mp.parse::<f64>()?;
            if cap <= 0. || !cap.is_finite() {
                return Err("invalid reference area".into());
            }
            if cap * 1024. * 1024. < 4096. {
                return Err("reference area is smaller than 64x64".into());
            }
            return Ok((path.to_string(), Some(cap)));
        }
    }
    Ok((spec.to_owned(), None))
}
/// Studio's wire format is a sequence of flag/value pairs. Keep model
/// selection separate so render values never become process arguments.
pub(super) struct StudioImage {
    pub startup: Vec<String>,
    pub request: LocalOptions,
}
// Studio's largest 8 MP preset is 8,160 patches, its smallest 16 MP
// preset is 14,400. Pick an aligned 12 Mi-pixel boundary between them.
pub(super) const AREA_MIN_PATCHES: usize = 12 * 1024;
pub(super) fn automatic_area_target() -> bool {
    cfg!(windows) && env!("TELA_COMPILED_ARCH") == "gfx1100"
}

pub(super) fn translate(args: &[String]) -> Result<StudioImage> {
    translate_for_target(args, automatic_area_target())
}
fn translate_for_target(args: &[String], target: bool) -> Result<StudioImage> {
    let mut startup = Vec::new();
    let mut request = LocalOptions::default();
    let mut cap = 1024;
    let mut first_area = None;
    let mut area_mode = None;
    let mut seen = std::collections::HashSet::<&str>::new();
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let v = it
            .next()
            .filter(|v| !v.is_empty() && !v.starts_with("--"))
            .ok_or_else(|| format!("missing value for {flag}"))?;
        let key = match flag.as_str() {
            "-o" | "--output" => "--out",
            k => k,
        };
        // The previous CLI adapter used the first scalar occurrence. Keep
        // that behavior explicitly, including width/height vs size order.
        if !matches!(
            key,
            "--ref"
                | "--quant"
                | "--size"
                | "--frames"
                | "--sampler"
                | "--cfg"
                | "--audio"
                | "--lora"
                | "--cuda-graph"
                | "--preload-codecs"
                | "--ref-cache"
                | "--ref-vlm-drop"
                | "--spark"
                | "--qkv-chunk"
        ) && !seen.insert(key)
        {
            continue;
        }
        let image = &mut request.image;
        match key {
            "--size" => {
                let (w, h) = v.split_once(['x', 'X']).unwrap_or((v, v));
                let (w, h) = (w.parse::<usize>()?, h.parse::<usize>()?);
                if !(1..=16384).contains(&w) || !(1..=16384).contains(&h) {
                    return Err("invalid image dimensions".into());
                }
                if seen.insert("--width") {
                    image.width = w;
                }
                if seen.insert("--height") {
                    image.height = h;
                }
            }
            "--width" => image.width = v.parse()?,
            "--height" => image.height = v.parse()?,
            "--prompt" => {
                let text = if let Some(file) = v.strip_prefix('@') {
                    std::fs::read_to_string(file)?
                        .trim_start_matches('\u{feff}')
                        .trim_end_matches(['\r', '\n'])
                        .to_owned()
                } else {
                    v.clone()
                };
                if text.is_empty() || text.starts_with("--") {
                    return Err("invalid image prompt".into());
                }
                image.prompt = text;
            }
            "--ref" => {
                let (path, area) = reference(v)?;
                if path.is_empty() {
                    return Err("empty reference path".into());
                }
                if request.refs.is_empty() {
                    first_area = area;
                }
                if let Some(mp) = area {
                    cap = cap.min(((mp * 1_000_000.).sqrt() / 32.).floor().min(32.) as u32 * 32);
                }
                request.refs.push(path);
            }
            "--seed" if v == "-1" => {
                image.seed = getrandom::u64().map_err(|_| "random seed unavailable")?
            }
            "--seed" => image.seed = v.parse()?,
            "--steps" => image.steps = v.parse()?,
            "--out" => {
                if !Path::new(v)
                    .extension()
                    .is_some_and(|x| x.eq_ignore_ascii_case("png"))
                {
                    return Err("H3 Image output must be PNG".into());
                }
                request.out = Some(v.clone());
            }
            "--sampler" if matches!(v.as_str(), "euler" | "res_multistep") => {
                if seen.insert("--solver") {
                    image.solver = v.clone();
                }
            }
            "--quant" if v.starts_with("attn=") => {
                super::request::set_attention(&mut image.attention, &v[5..])?;
            }
            "--quant"
                if matches!(
                    v.as_str(),
                    "dit=w4a8" | "dit=int8" | "dit=auto" | "text=int8" | "text=auto"
                ) || v.starts_with("vae-video-") =>
            {
                ()
            }
            "--models" | "--checkpoint" | "--image-vae" | "--text-encoder" | "--tokenizer"
            | "--ram-budget" | "--device" => startup.extend([flag.clone(), v.clone()]),
            "--vram-budget" if v != "auto" => {
                image.vram_limit = Some(super::ram::parse_limit(v, 0)?)
            }
            "--vram-budget" => (),
            "--preview" => image.preview.mode = Some(v.clone()),
            "--preview-dir" => image.preview.dir = Some(v.into()),
            "--dump-latent" => image.dump_latent = Some(v.clone()),
            "--ref-edge" => image.ref_edge = v.parse()?,
            "--ref-sizing" => {
                area_mode = match v.as_str() {
                    "area" => Some(true),
                    "legacy" => Some(false),
                    "auto" => None,
                    _ => return Err("--ref-sizing expects auto, legacy or area".into()),
                }
            }
            "--noise" => image.noise = v.clone(),
            "--canvas" => request.canvas = Some(v.clone()),
            "--mask" => request.mask = Some(v.clone()),
            "--denoise" => image.denoise = Some(v.parse()?),
            "--diff-diffusion" => image.differential = Some(v.clone()),
            "--frames" if v == "1" => (),
            "--audio" | "--lora" if v == "none" => (),
            "--cfg" if v.parse::<f32>() == Ok(1.) => (),
            "--cuda-graph" | "--preload-codecs" | "--ref-cache" | "--ref-vlm-drop" | "--spark"
                if matches!(v.as_str(), "off" | "auto") =>
            {
                ()
            }
            "--qkv-chunk" | "--sampler" if v == "auto" => (),
            "--video-vae" | "--video-vae-decode" | "--audio-vae" => (),
            "--upscaler" if matches!(v.as_str(), "off" | "none") => (),
            "--upscaler" => {
                return Err(format!("{flag} {v} is unavailable for still-image rendering (chained upscaling supports video generation only)").into())
            }
            "--refmod" => {
                return Err(format!("{flag} {v} is unavailable for still-image rendering (visual RefMods need standard video generation)").into())
            }
            "--frames" | "--first" | "--last" | "--shots" | "--remake" | "-i" => {
                return Err(format!("{flag} {v} is unavailable for still-image rendering").into())
            }
            _ => return Err(format!("unsupported H3 Image option {flag} {v}").into()),
        }
    }
    if !seen.contains("--prompt") {
        return Err("render requires --prompt".into());
    }
    let poster = target
        && request.refs.len() == 1
        && request.canvas.is_none()
        && !seen.contains("--ref-edge")
        && first_area.is_none_or(|mp| mp <= 1.)
        && request
            .image
            .width
            .div_ceil(32)
            .saturating_mul(request.image.height.div_ceil(32))
            >= AREA_MIN_PATCHES;
    if area_mode.is_none() && poster {
        request.image.ref_area_mp = Some(first_area.unwrap_or(0.92));
    } else if area_mode == Some(true) {
        if request.refs.len() != 1 || seen.contains("--ref-edge") {
            return Err("--ref-sizing area requires one --ref FILE:Xmp and no --ref-edge".into());
        }
        request.image.ref_area_mp =
            Some(first_area.ok_or("--ref-sizing area needs --ref FILE:Xmp")?);
    } else if cap < 64 {
        return Err("legacy reference edge is smaller than 64".into());
    } else if cap < 1024 {
        request.image.ref_edge = request.image.ref_edge.min(cap);
    }
    Ok(StudioImage { startup, request })
}

fn video_inpaint_enabled(compiled_arch: &str) -> bool {
    compiled_arch == "gfx1100"
}

fn video_inpaint_facefix_capabilities(enabled: bool) -> Value {
    json!({
        "video_inpaint_facefix": enabled,
        "video_inpaint_facefix_min_mp": tela_core::video_inpaint::FACEFIX_MIN_MP,
        "video_inpaint_facefix_spatial_multiple": tela_core::video_inpaint::FACEFIX_SPATIAL_MULTIPLE,
        "video_inpaint_facefix_explicit_megapixels": false,
        "video_inpaint_facefix_device_validated": false,
    })
}

fn apply_video_inpaint_facefix_capabilities(caps: &mut Value, enabled: bool) {
    if let (Some(dst), Some(src)) = (
        caps.as_object_mut(),
        video_inpaint_facefix_capabilities(enabled).as_object(),
    ) {
        for (key, value) in src {
            dst.insert(key.clone(), value.clone());
        }
    }
}

fn is_video_render(args: &[String]) -> bool {
    args.get(2..).unwrap_or(&[]).chunks(2).any(|pair| {
        pair.len() == 2
            && (pair[0] == "--frames" && pair[1] != "1"
                || pair[0] == "--canvas" && !tela_core::video_inpaint::is_image_path(&pair[1])
                || pair[0] == "--latent-upscaler"
                || pair[0] == "--refmod"
                || pair[0] == "--facefix")
    })
}

pub fn dispatch(args: Vec<String>) -> Result<Option<Vec<String>>> {
    match args.get(1).map(String::as_str) {
        Some("--version" | "version") => {
            println!("tela {}-rocm (tela-rocm-rust)", env!("CARGO_PKG_VERSION"))
        }
        Some("--help" | "help" | "-h") => println!("{HELP}"),
        Some("doctor") => doctor(&args)?,
        Some("image-check") => super::image_check::run(&args)?,
        Some("video-check") => super::video_check::run(&args)?,
        Some("video-probe") => super::video_check::probe(&args)?,
        Some("refmod") if args.iter().any(|v| v == "--help" || v == "-h") => {
            println!("{HELP}")
        }
        Some("refmod") => super::refmod::run(&args)?,
        Some("remake-swap") => super::remake::run_swap(&args)?,
        Some("remake-probe") => super::remake::run(&args)?,
        Some("render") if args.iter().any(|v| v == "--help" || v == "-h") => println!("{HELP}"),
        Some("render") => match render_route(&args) {
            RenderRoute::StandaloneUpscale => super::video_upscale::run(&args)?,
            RenderRoute::Dub => super::video_dub::run(&args)?,
            RenderRoute::Video => super::video::run(&args)?,
            RenderRoute::Image => {
                let start = std::time::Instant::now();
                let job = translate(&args[2..])?;
                let request = job.request.validate()?;
                let mut session = super::Session::open(false, &job.startup)?;
                super::render(&mut session, &request, start)?;
            }
        },
        Some(cmd) if !cmd.starts_with('-') && !matches!(cmd, "serve" | "daemon") => {
            return Err(format!("unsupported tela command {cmd}").into())
        }
        _ => return Ok(Some(args)),
    }
    Ok(None)
}

pub fn validate_models(
    dit: &tela_core::MappedSafeTensors,
    te_path: &Path,
    vae_path: &Path,
) -> Result<()> {
    use tela_core::{Dtype, MappedSafeTensors};
    let check = |st: &MappedSafeTensors, name: &str, dims: &[usize], dtype: Dtype| -> Result<()> {
        let meta = st.meta(name)?;
        if meta.shape != dims || meta.dtype != dtype {
            return Err(format!("unsupported {name}: {:?} {:?}", meta.shape, meta.dtype).into());
        }
        Ok(())
    };
    check(dit, "adaln_t_table", &[1025, 8], Dtype::F32)?;
    let packed = dit.has("blocks.0.attn.qkv_proj.weight_codebook");
    check(
        dit,
        "blocks.0.attn.qkv_proj.weight",
        &[21504, if packed { 2688 } else { 5376 }],
        Dtype::I8,
    )?;
    let te = MappedSafeTensors::open(te_path)?;
    check(
        &te,
        "model.layers.0.self_attn.q_proj.weight",
        &[8192, 5120],
        Dtype::I8,
    )?;
    let vae = MappedSafeTensors::open(vae_path)?;
    check(&vae, "decoder.x_embedder.weight", &[1024, 24], Dtype::F16)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parse(s: &str) -> Result<StudioImage> {
        translate(
            &s.split_whitespace()
                .skip(2)
                .map(str::to_owned)
                .collect::<Vec<_>>(),
        )
    }
    #[test]
    fn video_inpaint_dispatch_and_capability_leave_image_route_intact() {
        assert!(video_inpaint_enabled("gfx1100"));
        assert!(!video_inpaint_enabled("gfx906"));
        assert!(!is_video_render(&args(
            "tela render --canvas frame.png --mask mask.png --denoise 0.5 --diff-diffusion off --frames 1 --prompt hi -o out.png"
        )));
        assert!(!is_video_render(&args(
            "tela render --canvas frame.jpg --denoise 0.5 --prompt hi -o out.png"
        )));
        assert!(is_video_render(&args(
            "tela render --canvas clip.mp4 --mask mask.png --denoise 0.5 --prompt hi -o out.mp4"
        )));
        assert!(is_video_render(&args(
            "tela render --canvas clip.mov --frames 1 --prompt hi -o out.mp4"
        )));
        // FaceFix-only and bare-toggle invocations route to video inpaint so
        // the CLI reports the missing canvas/mask instead of the image route.
        assert!(is_video_render(&args(
            "tela render --facefix --prompt hi -o out.mp4"
        )));
        assert!(is_video_render(&args(
            "tela render --canvas frame.png --mask m.png --facefix --prompt hi -o out.mp4"
        )));
        assert!(is_video_render(&args(
            "tela render --canvas clip.mp4 --mask m.png --facefix --prompt hi -o out.mp4"
        )));
        // Existing video non-inpaint routing is unchanged.
        assert!(is_video_render(&args(
            "tela render --prompt cat --size 256x256 --frames 24 -o movie.mp4"
        )));
        assert!(!is_video_render(&args(
            "tela render --prompt hi --frames 1 -o out.png"
        )));
        // Old image canvas parse still accepts the image-only options.
        assert!(parse(
            "tela render --canvas frame.png --mask mask.png:invert --denoise 0.5 --diff-diffusion auto --prompt hi -o out.png"
        )
        .is_ok());
    }

    #[test]
    fn combined_video_routes_reject_conflicts_and_report_unvalidated_capabilities() {
        let reject = |line: &str, needle: &str| {
            let err = dispatch(args(line)).unwrap_err().to_string();
            assert!(err.contains(needle), "{line}: {err}");
        };
        for (line, needle) in [
            (
                "tela render --canvas clip.mp4 --extend clip.mp4 --prompt p -o out.mp4",
                "--extend",
            ),
            (
                "tela render --canvas clip.mp4 --dub clip.mp4 --prompt p -o out.mp4",
                "--canvas",
            ),
            (
                "tela render --canvas clip.mp4 --upscaler relayvsr --prompt p -o out.mp4",
                "--canvas",
            ),
            (
                "tela render --extend clip.mp4 --dub clip.mp4 --prompt p -o out.mp4",
                "mutually exclusive",
            ),
            (
                "tela render --extend clip.mp4 --upscaler relayvsr --prompt p -o out.mp4",
                "--extend",
            ),
            (
                "tela render --dub clip.mp4 --upscaler relayvsr --prompt p -o out.mp4",
                "--dub",
            ),
            (
                "tela render --upscaler relayvsr -i frame.png -o out.mp4",
                "image upscaling",
            ),
            (
                "tela render --canvas frame.png --frames 24 --prompt p -o out.mp4",
                "image canvases",
            ),
            (
                "tela render --canvas clip.mp4 --frames 1 --prompt p -o out.mp4",
                "--frames >= 2",
            ),
            (
                "tela render --extend clip.mp4:soft --prompt p -o out.mp4",
                ":soft",
            ),
            (
                "tela render --dub clip.mp4 --audio none --prompt p -o out.mp4",
                "always generates",
            ),
            (
                "tela render --canvas clip.mp4 --diff-diffusion on --prompt p -o out.mp4",
                "unsupported",
            ),
            (
                "tela render --upscaler relayvsr --frames 24 -i clip.mp4 -o out.mp4",
                "--frames",
            ),
            (
                "tela render --upscaler relayvsr -i clip.mp4 --vram-budget 12tb -o out.mp4",
                "budget",
            ),
        ] {
            reject(line, needle);
        }
        // Image canvases with one frame keep the still-image route and parse.
        assert!(!is_video_render(&args(
            "tela render --canvas frame.png --mask mask.png --denoise 0.5 --diff-diffusion auto --frames 1 --prompt p -o out.png"
        )));
        assert!(parse(
            "tela render --canvas frame.png --mask mask.png:invert --denoise 0.5 --diff-diffusion auto --frames 1 --prompt p -o out.png"
        )
        .is_ok());
        // Doctor reports implemented routes without claiming device validation.
        assert_eq!(video_upscale_capability()["device_validated"], json!(false));
        let extend = super::super::video_extend::capability();
        assert_eq!(extend["device_validated"], json!(false));
        assert_eq!(extend["default_enabled"], json!(false));
        assert_eq!(extend["soft"], json!(false));
        assert!(HELP.contains("device_validated is false"));
        assert!(HELP.contains("mutually exclusive"));
        for needle in [
            "--canvas VIDEO",
            "--extend <path>",
            "--dub VIDEO",
            "--upscaler relayvsr",
            "--facefix [on|off]",
            "0.26 MP",
            "--facefix off equals",
        ] {
            assert!(HELP.contains(needle), "{needle}");
        }
        let enabled = video_inpaint_facefix_capabilities(true);
        assert_eq!(enabled["video_inpaint_facefix"], json!(true));
        assert_eq!(enabled["video_inpaint_facefix_min_mp"], json!(0.26));
        assert_eq!(enabled["video_inpaint_facefix_spatial_multiple"], json!(32));
        assert_eq!(
            enabled["video_inpaint_facefix_explicit_megapixels"],
            json!(false)
        );
        assert_eq!(
            enabled["video_inpaint_facefix_device_validated"],
            json!(false)
        );
        let disabled = video_inpaint_facefix_capabilities(false);
        assert_eq!(disabled["video_inpaint_facefix"], json!(false));
        let mut caps = json!({"video_inpaint": true});
        apply_video_inpaint_facefix_capabilities(&mut caps, true);
        assert_eq!(caps["video_inpaint"], json!(true));
        assert_eq!(caps["video_inpaint_facefix"], json!(true));
    }

    fn args(line: &str) -> Vec<String> {
        line.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn rdna2_image_cli_is_explicit_and_text_only() {
        let cmd = "tela render --prompt hi --quant attn=ck-rdna2";
        let job = parse(cmd);
        if cfg!(all(tela_gfx1030, target_os = "linux")) {
            assert_eq!(
                job.unwrap()
                    .request
                    .validate()
                    .unwrap()
                    .image
                    .attention
                    .unwrap()
                    .name(),
                "ck-rdna2"
            );
            assert!(parse(&format!("{cmd} --ref x"))
                .unwrap()
                .request
                .validate()
                .is_err());
        } else {
            assert!(job.is_err());
        }
        assert!(parse(&format!("{cmd} --quant attn=bf16")).is_err());
        assert!(parse("tela render --prompt hi --quant attn=ck-sol").is_err());
        assert!(HELP.contains("--quant attn=ck-rdna2"));
    }

    #[test]
    fn explicit_attention_overrides_automatic_selection() {
        use tela_hip::dev_block::Attention::*;
        for (flag, expected) in [
            ("bf16", Some(Bf16)),
            ("int8", Some(Int8)),
            ("bf16-wmma", Some(Bf16Wmma)),
            ("bf16-compensated", Some(Bf16Compensated)),
            ("auto", None),
        ] {
            if env!("TELA_COMPILED_ARCH") != "gfx1100"
                && matches!(expected, Some(Int8 | Bf16Wmma | Bf16Compensated))
            {
                assert!(parse(&format!("tela render --prompt hi --quant attn={flag}")).is_err());
                continue;
            }
            let job = parse(&format!("tela render --prompt hi --quant attn={flag}")).unwrap();
            assert_eq!(job.request.validate().unwrap().image.attention, expected);
        }
        assert!(parse("tela render --prompt hi --quant attn=int8 --quant attn=bf16").is_err());
        assert!(parse("tela render --prompt hi --quant attn=bf16-wmma --quant attn=int8").is_err());
        assert!(parse("tela render --prompt hi --quant attn=fp8").is_err());
    }
    #[test]
    fn studio_image_render() {
        let a=parse("tela render --device 0 --models model-root --checkpoint example.safetensors --image-vae auto --quant dit=w4a8 --quant text=int8 --quant vae-video-dec=int8 --cuda-graph auto --qkv-chunk auto --ram-budget 8gb --vram-budget 12gb --size 1088x1920 --frames 1 --audio none --cfg 1.0 --sampler euler --steps 6 --seed 0 --ref cat.png:0.92mp --ref fox.png:0.92mp --preview on --prompt 猫与狐狸 -o 合照.png").unwrap();
        assert_eq!(str_arg(&a.startup, "--device").as_deref(), Some("0"));
        assert!(!a.startup.iter().any(|v| v == "--prompt"));
        let req = a.request.validate().unwrap();
        assert_eq!((req.image.width, req.image.height), (1088, 1920));
        assert_eq!(
            req.image.schedule.solver,
            tela_core::schedule::Solver::Euler
        );
        assert_eq!(req.out, "合照.png");
        assert_eq!(req.refs, ["cat.png", "fox.png"]);
    }
    #[test]
    fn studio_precedence_reference_caps_and_protocol_boundaries() {
        let a=parse("tela render --width 768 --size 512x384 --height 128 --ref a:0.04mp --ref-edge 512 --prompt hi --seed 17 --seed 18").unwrap();
        let req = a.request.validate().unwrap();
        assert_eq!((req.image.width, req.image.height), (768, 384));
        assert_eq!(req.image.ref_edge, 192);
        assert_eq!(req.image.noise, tela_core::noise::Noise::Gaussian(17));
        assert!(parse("tela render --prompt --device 0").is_err());
        assert!(parse("tela render --prompt hi --frames 1 --frames 2").is_err());
        assert!(parse("tela render --prompt hi --lora none --lora unsupported").is_err());
    }
    #[test]
    fn single_reference_area_is_explicit_and_per_request() {
        let validate = |args: &str| {
            parse(&format!(
                "tela render --size 3072x5440 --prompt edit {args}"
            ))?
            .request
            .validate()
        };
        let a = validate(r"--ref C:\a.png:0.92mp --ref-sizing area").unwrap();
        assert_eq!(a.refs, [r"C:\a.png"]);
        assert_eq!(a.image.ref_area_mp, Some(0.92));
        let b = validate("--ref a.png:0.92mp --ref-sizing legacy").unwrap();
        assert_eq!((b.image.ref_edge, b.image.ref_area_mp), (320, None));
        for flags in [
            "--ref a.png",
            "--ref a:2mp",
            "--ref a:0.5mp --ref b",
            "--ref a:0.92mp --ref-edge 320",
            "",
        ] {
            assert!(validate(&format!("--ref-sizing area {flags}")).is_err());
        }
    }
    #[test]
    fn automatic_poster_area_keeps_smaller_edits_and_overrides() {
        let resolve =
            |target: bool, size: &str, refs: &str| -> Result<super::super::ImageRequest> {
                let args = format!("--size {size} --prompt edit {refs}")
                    .split_whitespace()
                    .map(str::to_owned)
                    .collect::<Vec<_>>();
                Ok(translate_for_target(&args, target)?
                    .request
                    .validate()?
                    .image)
            };
        let auto = "--ref a.png:0.92mp";
        for size in [
            "1536x2720",
            "3072x5440",
            "2144x3808",
            "3456x4608",
            "4608x3456",
            "5120x2880",
            "6112x2624",
            "4096x4096",
            "2816x2816",
            "2432x3264",
            "3264x2432",
            "3840x2176",
            "4320x1856",
            "4096x3040",
            "4096x3041",
        ] {
            let r = resolve(true, size, auto).unwrap();
            let large = matches!(
                size,
                "3072x5440"
                    | "3456x4608"
                    | "4608x3456"
                    | "5120x2880"
                    | "6112x2624"
                    | "4096x4096"
                    | "4096x3041"
            );
            assert_eq!(r.ref_area_mp, large.then_some(0.92), "{size}");
            assert_eq!(resolve(false, size, auto).unwrap().ref_area_mp, None);
        }
        for args in [
            "--ref a --canvas base.png",
            "--ref a --ref b",
            "--ref a:0.92mp --ref-sizing legacy",
            "--ref a:0.92mp --ref-edge 320",
            "--ref a:1.2mp",
            "",
        ] {
            assert_eq!(
                resolve(true, "3072x5440", args).unwrap().ref_area_mp,
                None,
                "{args}"
            );
        }
        assert_eq!(
            resolve(true, "3072x5440", "--ref a").unwrap().ref_area_mp,
            Some(0.92)
        );
        assert_eq!(
            resolve(true, "3072x5440", "--ref a:0.5mp --ref-sizing auto")
                .unwrap()
                .ref_area_mp,
            Some(0.5)
        );
        assert_eq!(
            resolve(true, "3072x5440", "--ref-edge 768 --ref a:0.92mp")
                .unwrap()
                .ref_edge,
            768
        );
        assert_eq!(
            resolve(true, "2144x3808", "--ref a:0.92mp --ref-sizing area")
                .unwrap()
                .ref_area_mp,
            Some(0.92)
        );
    }
    #[test]
    fn reads_utf8_prompt_and_nested_models() {
        let root = std::env::temp_dir().join(format!(
            "tela-studio-{}-{}",
            std::process::id(),
            getrandom::u64().unwrap()
        ));
        let folder = root.join("diffusion_models/子目录");
        std::fs::create_dir_all(&folder).unwrap();
        let model = folder.join("alternate.safetensors");
        std::fs::write(&model, []).unwrap();
        let text = root.join("prompt file.txt");
        std::fs::write(&text, "\u{feff}猫在窗边\r\n").unwrap();
        let args = vec![
            "tela".into(),
            "render".into(),
            "--models".into(),
            root.to_string_lossy().into_owned(),
            "--checkpoint".into(),
            "子目录/alternate.safetensors".into(),
            "--prompt".into(),
            format!("@{}", text.display()),
        ];
        let cli = translate(&args[2..]).unwrap();
        assert_eq!(cli.request.image.prompt, "猫在窗边");
        assert_eq!(
            model_path(
                &cli.startup,
                "--checkpoint",
                "TELA_IMAGE_DIT",
                "diffusion_models",
                &[]
            )
            .unwrap(),
            model
        );
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn never_substitute_a_still_for_an_unsupported_workflow() {
        for flag in [
            "--frames 124",
            "--remake on",
            "--facefix on",
            "--upscaler seedvr2",
            "--quant text=int4",
            "--lora x.safetensors",
            "--cfg 5",
        ] {
            assert!(
                parse(&format!("tela render {flag} --prompt test -o out.png")).is_err(),
                "{flag}"
            );
        }
    }
    fn empty_safetensors() -> Vec<u8> {
        let header = b"{}";
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes
    }
    fn temp_root(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "tela-{tag}-{}-{}",
            std::process::id(),
            getrandom::u64().unwrap()
        ));
        std::fs::create_dir_all(&root).unwrap();
        root
    }
    #[test]
    fn legacy_model_path_and_tokenizer_resolution_stay_unchanged() {
        let root = temp_root("legacy-paths");
        let folder = root.join("diffusion_models");
        std::fs::create_dir_all(&folder).unwrap();
        let default = folder.join("video.safetensors");
        let alternate = root.join("alternate.safetensors");
        std::fs::write(&default, []).unwrap();
        std::fs::write(&alternate, []).unwrap();
        let args = |extra: &str| -> Vec<String> {
            format!("tela render --models {} {extra}", root.display())
                .split_whitespace()
                .map(str::to_owned)
                .collect()
        };
        let defaults = &["video.safetensors"];
        assert_eq!(
            model_path(
                &args(""),
                "--checkpoint",
                "TELA_VIDEO_DIT",
                "diffusion_models",
                defaults
            )
            .unwrap(),
            default
        );
        assert_eq!(
            model_path(
                &args(&format!("--checkpoint {}", alternate.display())),
                "--checkpoint",
                "TELA_VIDEO_DIT",
                "diffusion_models",
                defaults
            )
            .unwrap(),
            alternate
        );
        let tokenizer = root.join("text_encoders/qwen25_tokenizer");
        std::fs::create_dir_all(&tokenizer).unwrap();
        std::fs::write(tokenizer.join("vocab.json"), "{}").unwrap();
        std::fs::write(tokenizer.join("merges.txt"), "").unwrap();
        let no_env = |_: &str| None;
        assert_eq!(tokenizer_with(&args(""), &no_env).unwrap(), tokenizer);
        let explicit = root.join("explicit-tokenizer");
        std::fs::create_dir_all(&explicit).unwrap();
        assert_eq!(
            tokenizer_with(
                &args(&format!("--tokenizer {}", explicit.display())),
                &no_env
            )
            .unwrap(),
            explicit
        );
        let env_tokenizer = root.join("env-tokenizer");
        let env = |key: &str| (key == "TELA_TOKENIZER").then(|| env_tokenizer.clone());
        assert_eq!(tokenizer_with(&args(""), &env).unwrap(), env_tokenizer);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn swap_capabilities_limited_to_compatible_rocm_gfx1100() {
        let caps = swap_capabilities("gfx1100", "gfx1100");
        assert_eq!(caps["swap"], true);
        assert_eq!(
            caps["swap_engines"],
            json!(["viggle_swap", "viggle_edit", "ref2va"])
        );
        assert_eq!(
            caps["swap_attention"],
            json!(["bf16", "bf16-wmma", "int8", "ck-int8-tiled"])
        );
        assert_eq!(caps["swap_cli"], "remake-swap");
        for (build, device) in [
            ("gfx1100", "gfx1030"),
            ("gfx1030", "gfx1030"),
            ("gfx1030", "gfx1100"),
            ("gfx1100", ""),
        ] {
            let caps = swap_capabilities(build, device);
            assert_eq!(caps["swap"], false, "{build}/{device}");
            assert_eq!(caps["swap_engines"], json!([]), "{build}/{device}");
            assert_eq!(caps["swap_attention"], json!([]), "{build}/{device}");
            assert_eq!(caps["swap_cli"], "remake-swap", "{build}/{device}");
            assert!(!swap_platform_supported(build, device));
        }
    }
    #[test]
    fn preview_hud_capability_is_advertised_for_video_and_remake_routes() {
        let mut caps = json!({"video": true});
        apply_preview_capabilities(&mut caps);
        assert_eq!(caps["video_preview"], true);
        assert_eq!(caps["video_hud_v1"], true);
        assert!(HELP.contains("--preview on|off|auto|ansi|ascii"));
    }
    #[test]
    fn swap_help_documents_model_paths_and_preflight_contract() {
        for needle in [
            "remake-swap --stage check|render",
            "--text-encoder FILE",
            "--video-vae FILE",
            "--audio-vae FILE",
            "--tokenizer DIR",
            "attn=bf16|bf16-wmma|int8|ck-int8-tiled",
            "new -o FILE.mp4",
            "gfx1100",
            "--swap-engine viggle_swap|viggle_edit|ref2va",
            "viggle-remake-edit-int4.safetensors",
            "pika_h3_flex_ref2va_v1_bf16.safetensors",
            "1..9 image refs",
        ] {
            assert!(HELP.contains(needle), "{needle}");
        }
    }
    #[test]
    fn swap_model_probe_separates_capability_from_missing_models() {
        let root = temp_root("swap-missing");
        let args = vec![
            "tela".to_string(),
            "doctor".into(),
            "--models".into(),
            root.to_string_lossy().into_owned(),
        ];
        let report = probe_swap_models(&args, &[root.clone()], "gfx1100", "gfx1100", &|_| None);
        assert_eq!(report["supported"], true);
        assert_eq!(report["ready"], false);
        for name in SWAP_ASSETS {
            assert_eq!(report["assets"][name]["status"], "missing", "{name}");
        }
        let issues = report["issues"].as_array().unwrap();
        assert_eq!(issues.len(), SWAP_ASSETS.len());
        for name in SWAP_ASSETS {
            assert!(
                issues
                    .iter()
                    .any(|v| v.as_str().unwrap().starts_with(&format!("{name}: "))),
                "{name}"
            );
        }
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn swap_model_probe_rejects_wrong_architecture_and_edit_models() {
        let root = temp_root("swap-invalid");
        for folder in ["diffusion_models", "text_encoders/qwen25_tokenizer", "vae"] {
            std::fs::create_dir_all(root.join(folder)).unwrap();
        }
        for file in [
            "diffusion_models/viggle-remake-swap-int4.safetensors",
            "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            "vae/minimax_h3_video_vae_int8_convrot.safetensors",
            "vae/minimax_h3_audio_vae_fp32.safetensors",
        ] {
            std::fs::write(root.join(file), empty_safetensors()).unwrap();
        }
        std::fs::write(root.join("text_encoders/qwen25_tokenizer/vocab.json"), "{").unwrap();
        std::fs::write(root.join("text_encoders/qwen25_tokenizer/merges.txt"), "").unwrap();
        let args = vec![
            "tela".to_string(),
            "doctor".into(),
            "--models".into(),
            root.to_string_lossy().into_owned(),
        ];
        let report = probe_swap_models(&args, &[root.clone()], "gfx1100", "gfx1100", &|_| None);
        assert_eq!(report["supported"], true);
        assert_eq!(report["ready"], false);
        for name in SWAP_ASSETS {
            assert_eq!(report["assets"][name]["status"], "invalid", "{name}");
            assert!(report["assets"][name]["error"].as_str().is_some(), "{name}");
        }
        let checkpoint = report["assets"]["checkpoint"]["error"].as_str().unwrap();
        assert!(checkpoint.contains("adaln_t_table"), "{checkpoint}");
        let text = report["assets"]["text_encoder"]["error"].as_str().unwrap();
        assert!(text.contains("model.layers.0"), "{text}");
        let wrong = probe_swap_models(&args, &[root.clone()], "gfx1100", "gfx1030", &|_| None);
        assert_eq!(wrong["supported"], false);
        assert_eq!(wrong["ready"], false);
        assert!(wrong["issues"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str().unwrap().starts_with("platform: ")));
        for name in [
            "viggle-remake-edit-int4.safetensors",
            "minimax-h3-ref2va-int4.safetensors",
        ] {
            let path = root.join("diffusion_models").join(name);
            std::fs::write(&path, empty_safetensors()).unwrap();
            let args = vec![
                "tela".to_string(),
                "doctor".into(),
                "--models".into(),
                root.to_string_lossy().into_owned(),
                "--checkpoint".into(),
                path.to_string_lossy().into_owned(),
            ];
            let refused =
                probe_swap_models(&args, &[root.clone()], "gfx1100", "gfx1100", &|_| None);
            assert_eq!(refused["ready"], false);
            assert_eq!(refused["assets"]["checkpoint"]["status"], "invalid");
            assert!(refused["assets"]["checkpoint"]["error"]
                .as_str()
                .unwrap()
                .contains("remake-swap requires --checkpoint viggle-remake-swap-int4.safetensors"));
        }
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn swap_probe_ready_requires_supported_platform_and_all_assets() {
        let mut assets = serde_json::Map::new();
        for name in SWAP_ASSETS {
            assets.insert(name.into(), json!({"status":"ok"}));
        }
        let ready = swap_probe_summary("gfx1100", "gfx1100", assets.clone());
        assert_eq!(ready["ready"], true);
        assert_eq!(ready["issues"], json!([]));
        let wrong = swap_probe_summary("gfx1100", "gfx1030", assets.clone());
        assert_eq!(wrong["supported"], false);
        assert_eq!(wrong["ready"], false);
        let mut missing = assets;
        missing.insert(
            "audio_vae".into(),
            json!({"status":"missing","expected":SWAP_AUDIO_VAE}),
        );
        let incomplete = swap_probe_summary("gfx1100", "gfx1100", missing);
        assert_eq!(incomplete["ready"], false);
        assert!(incomplete["issues"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str().unwrap().contains("audio_vae")));
    }
    #[test]
    fn swap_probe_uses_explicit_flags_then_models_then_env() {
        let root = temp_root("swap-resolve");
        std::fs::create_dir_all(root.join("text_encoders")).unwrap();
        let default_te = root.join("text_encoders").join(SWAP_TEXT_ENCODER);
        let explicit_te = root.join("explicit.safetensors");
        let env_te = root.join("env.safetensors");
        for path in [&default_te, &explicit_te, &env_te] {
            std::fs::write(path, empty_safetensors()).unwrap();
        }
        let base = vec![
            "tela".to_string(),
            "doctor".into(),
            "--models".into(),
            root.to_string_lossy().into_owned(),
        ];
        let env = |key: &str| (key == "TELA_TEXT_ENCODER").then(|| env_te.clone());
        let report = probe_swap_models(&base, &[root.clone()], "gfx1100", "gfx1100", &env);
        assert_eq!(
            report["assets"]["text_encoder"]["path"].as_str(),
            Some(default_te.to_string_lossy().as_ref())
        );
        let mut explicit = base.clone();
        explicit.extend([
            "--text-encoder".to_string(),
            explicit_te.to_string_lossy().into_owned(),
        ]);
        let report = probe_swap_models(&explicit, &[root.clone()], "gfx1100", "gfx1100", &env);
        assert_eq!(
            report["assets"]["text_encoder"]["path"].as_str(),
            Some(explicit_te.to_string_lossy().as_ref())
        );
        let bare = temp_root("swap-env");
        let bare_args = vec![
            "tela".to_string(),
            "doctor".into(),
            "--models".into(),
            bare.to_string_lossy().into_owned(),
        ];
        let report = probe_swap_models(&bare_args, &[bare.clone()], "gfx1100", "gfx1100", &env);
        assert_eq!(
            report["assets"]["text_encoder"]["path"].as_str(),
            Some(env_te.to_string_lossy().as_ref())
        );
        assert_eq!(report["assets"]["text_encoder"]["status"], "invalid");
        let tokenizer = root.join("tok");
        std::fs::create_dir_all(&tokenizer).unwrap();
        std::fs::write(tokenizer.join("vocab.json"), "{}").unwrap();
        std::fs::write(tokenizer.join("merges.txt"), "").unwrap();
        let tok_args = vec![
            "tela".to_string(),
            "doctor".into(),
            "--tokenizer".into(),
            tokenizer.to_string_lossy().into_owned(),
        ];
        let report = probe_swap_models(&tok_args, &[], "gfx1100", "gfx1100", &|_| None);
        assert_eq!(report["assets"]["tokenizer"]["status"], "ok");
        assert_eq!(
            report["assets"]["tokenizer"]["path"].as_str(),
            Some(tokenizer.to_string_lossy().as_ref())
        );
        std::fs::remove_dir_all(root).unwrap();
        std::fs::remove_dir_all(bare).unwrap();
    }
    #[test]
    fn swap_probe_reports_all_engine_assets_and_lora_without_claiming_ready() {
        let root = temp_root("swap-routes-missing");
        let args = vec![
            "tela".to_string(),
            "doctor".into(),
            "--models".into(),
            root.to_string_lossy().into_owned(),
        ];
        let report = probe_swap_models(&args, &[root.clone()], "gfx1100", "gfx1100", &|_| None);
        assert_eq!(report["engine"], "viggle_swap");
        assert_eq!(report["supported"], true);
        assert_eq!(report["ready"], false);
        let engines = report["engines"].as_object().unwrap();
        assert_eq!(
            engines.keys().cloned().collect::<Vec<_>>(),
            ["ref2va", "viggle_edit", "viggle_swap"]
        );
        for engine in ["viggle_swap", "viggle_edit", "ref2va"] {
            let entry = &report["engines"][engine];
            assert_eq!(entry["engine"], engine);
            assert_eq!(entry["cli"], "remake-swap");
            assert_eq!(entry["supported"], true);
            assert_eq!(entry["ready"], false);
            assert_eq!(entry["contract"]["engine"], engine);
            assert_eq!(entry["contract"]["capabilities"]["stages"][0], "check");
            assert!(entry["issues"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v.as_str().unwrap().starts_with("checkpoint: ")));
        }
        for name in EDIT_ASSETS {
            assert_eq!(
                report["engines"]["viggle_edit"]["assets"][name]["status"], "missing",
                "{name}"
            );
        }
        for name in REF2VA_ASSETS {
            assert_eq!(
                report["engines"]["ref2va"]["assets"][name]["status"], "missing",
                "{name}"
            );
        }
        assert_eq!(
            report["engines"]["viggle_edit"]["assets"]["checkpoint"]["expected"],
            "viggle-remake-edit-int4.safetensors"
        );
        assert_eq!(
            report["engines"]["ref2va"]["assets"]["checkpoint"]["expected"],
            "minimax-h3-ref2va-int4.safetensors"
        );
        assert_eq!(
            report["engines"]["ref2va"]["assets"]["lora"]["expected"],
            tela_hip::video_lora::PIKA_NAME
        );
        assert!(report["engines"]["ref2va"]["issues"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str().unwrap().starts_with("lora: ")));
        let wrong = probe_swap_models(&args, &[root.clone()], "gfx1100", "gfx1030", &|_| None);
        for engine in ["viggle_swap", "viggle_edit", "ref2va"] {
            let entry = &wrong["engines"][engine];
            assert_eq!(entry["supported"], false, "{engine}");
            assert_eq!(entry["ready"], false, "{engine}");
            assert!(entry["issues"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v.as_str().unwrap().starts_with("platform: ")));
        }
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn route_checkpoint_preflight_rejects_other_route_names_without_swap_check() {
        use tela_core::remake::RemakeEngine;
        let root = temp_root("route-checkpoints");
        for engine in [
            RemakeEngine::ViggleSwap,
            RemakeEngine::ViggleEdit,
            RemakeEngine::Ref2va,
        ] {
            let path = root.join(engine.checkpoint());
            std::fs::write(&path, empty_safetensors()).unwrap();
            let err = check_remake_checkpoint(engine, &path)
                .unwrap_err()
                .to_string();
            assert!(err.contains("adaln_t_table"), "{}: {err}", engine.name());
            let wrong = [
                RemakeEngine::ViggleSwap,
                RemakeEngine::ViggleEdit,
                RemakeEngine::Ref2va,
            ]
            .into_iter()
            .find(|other| *other != engine)
            .unwrap();
            let other_path = root.join(wrong.checkpoint());
            std::fs::write(&other_path, empty_safetensors()).unwrap();
            let err = check_remake_checkpoint(engine, &other_path)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains(engine.checkpoint()),
                "{} accepted {}: {err}",
                engine.name(),
                wrong.name()
            );
            assert_eq!(checkpoint_engine(&path), Some(engine));
        }
        for (folder, name) in [
            ("diffusion_models", "VIGGLE-REMAKE-EDIT-INT4.SAFETENSORS"),
            ("diffusion_models", "minimax-h3-ref2va-int4.safetensors"),
            ("diffusion_models", "viggle-remake-swap-int4.safetensors"),
        ] {
            std::fs::create_dir_all(root.join(folder)).unwrap();
            let path = root.join(folder).join(name);
            std::fs::write(&path, empty_safetensors()).unwrap();
            assert!(checkpoint_engine(&path).is_some(), "{name}");
        }
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn route_model_probe_uses_each_route_checkpoint_validation() {
        let root = temp_root("route-probe-checkpoint");
        std::fs::create_dir_all(root.join("diffusion_models")).unwrap();
        let swap = root.join("diffusion_models").join(SWAP_CHECKPOINT);
        let edit = root
            .join("diffusion_models")
            .join("viggle-remake-edit-int4.safetensors");
        let ref2va = root
            .join("diffusion_models")
            .join("minimax-h3-ref2va-int4.safetensors");
        for path in [&swap, &edit, &ref2va] {
            std::fs::write(path, empty_safetensors()).unwrap();
        }
        let args = |checkpoint: &Path| {
            vec![
                "tela".to_string(),
                "doctor".into(),
                "--models".into(),
                root.to_string_lossy().into_owned(),
                "--checkpoint".into(),
                checkpoint.to_string_lossy().into_owned(),
            ]
        };
        let report =
            probe_swap_models(&args(&edit), &[root.clone()], "gfx1100", "gfx1100", &|_| {
                None
            });
        let error = report["engines"]["viggle_edit"]["assets"]["checkpoint"]["error"]
            .as_str()
            .unwrap();
        assert!(error.contains("adaln_t_table"), "{error}");
        assert!(report["assets"]["checkpoint"]["error"]
            .as_str()
            .unwrap()
            .contains("remake-swap requires --checkpoint viggle-remake-swap-int4.safetensors"));
        assert!(report["engines"]["ref2va"]["assets"]["checkpoint"]["error"]
            .as_str()
            .unwrap()
            .contains("ref2va requires --checkpoint minimax-h3-ref2va-int4.safetensors"));
        let report = probe_swap_models(
            &args(&ref2va),
            &[root.clone()],
            "gfx1100",
            "gfx1100",
            &|_| None,
        );
        let error = report["engines"]["ref2va"]["assets"]["checkpoint"]["error"]
            .as_str()
            .unwrap();
        assert!(error.contains("adaln_t_table"), "{error}");
        assert!(
            report["engines"]["viggle_edit"]["assets"]["checkpoint"]["error"]
                .as_str()
                .unwrap()
                .contains("viggle_edit requires --checkpoint viggle-remake-edit-int4.safetensors")
        );
        // Without an explicit checkpoint each route probes its own default file.
        let defaults = vec![
            "tela".to_string(),
            "doctor".into(),
            "--models".into(),
            root.to_string_lossy().into_owned(),
        ];
        let report = probe_swap_models(&defaults, &[root.clone()], "gfx1100", "gfx1100", &|_| None);
        for (engine, path) in [
            ("viggle_swap", &swap),
            ("viggle_edit", &edit),
            ("ref2va", &ref2va),
        ] {
            let asset = &report["engines"][engine]["assets"]["checkpoint"];
            assert_eq!(
                asset["path"].as_str(),
                Some(path.to_string_lossy().as_ref())
            );
            assert_eq!(asset["status"], "invalid");
            assert!(asset["error"].as_str().unwrap().contains("adaln_t_table"));
        }
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn ref2va_lora_probe_requires_pika_adapters_and_respects_explicit_flag() {
        let root = temp_root("ref2va-lora");
        std::fs::create_dir_all(root.join("loras")).unwrap();
        let lora = root.join("loras").join(tela_hip::video_lora::PIKA_NAME);
        std::fs::write(&lora, empty_safetensors()).unwrap();
        let args = vec![
            "tela".to_string(),
            "doctor".into(),
            "--models".into(),
            root.to_string_lossy().into_owned(),
        ];
        let report = probe_swap_models(&args, &[root.clone()], "gfx1100", "gfx1100", &|_| None);
        let asset = &report["engines"]["ref2va"]["assets"]["lora"];
        assert_eq!(asset["status"], "invalid");
        assert!(asset["error"].as_str().is_some());
        assert_eq!(
            asset["path"].as_str(),
            Some(lora.to_string_lossy().as_ref())
        );
        let wrong = root
            .join("loras")
            .join("minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors");
        std::fs::write(&wrong, empty_safetensors()).unwrap();
        let explicit_args = vec![
            "tela".to_string(),
            "doctor".into(),
            "--lora".into(),
            format!("{}:0.5:branch", wrong.to_string_lossy()),
        ];
        let report = probe_swap_models(
            &explicit_args,
            &[root.clone()],
            "gfx1100",
            "gfx1100",
            &|_| None,
        );
        let asset = &report["engines"]["ref2va"]["assets"]["lora"];
        assert_eq!(asset["status"], "invalid");
        assert!(asset["error"].as_str().unwrap().contains("expected all"));
        let none_args = vec![
            "tela".to_string(),
            "doctor".into(),
            "--lora".into(),
            "none".into(),
        ];
        let report =
            probe_swap_models(&none_args, &[root.clone()], "gfx1100", "gfx1100", &|_| None);
        assert_eq!(
            report["engines"]["ref2va"]["assets"]["lora"]["status"],
            "missing"
        );
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn dub_help_capability_and_dispatch_are_wired() {
        assert!(HELP.contains("--dub"));
        assert!(super::super::video_dub::supported("gfx1100"));
        assert!(!super::super::video_dub::supported("gfx1030"));
        let root = temp_root("dub-dispatch");
        let out = root.join("out.mp4");
        let missing = root.join("missing.mp4");
        let args = vec![
            "tela".to_owned(),
            "render".into(),
            "--dub".into(),
            missing.to_string_lossy().into_owned(),
            "--prompt".into(),
            "rain".into(),
            "-o".into(),
            out.to_string_lossy().into_owned(),
        ];
        let err = dispatch(args).unwrap_err().to_string();
        assert!(err.contains("missing local source video"), "{err}");
        let err = dispatch(vec!["tela".to_owned(), "render".into(), "--dub".into()])
            .unwrap_err()
            .to_string();
        assert!(err.contains("missing value"), "{err}");
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn engine_probe_summary_separates_readiness_from_support() {
        use tela_core::remake::RemakeEngine;
        for (engine, names) in [
            (RemakeEngine::ViggleSwap, &SWAP_ASSETS[..]),
            (RemakeEngine::ViggleEdit, &EDIT_ASSETS[..]),
            (RemakeEngine::Ref2va, &REF2VA_ASSETS[..]),
        ] {
            let mut assets = serde_json::Map::new();
            for name in names {
                assets.insert((*name).into(), json!({"status":"ok"}));
            }
            let ready = engine_probe_summary(engine, "gfx1100", "gfx1100", assets.clone(), names);
            assert_eq!(ready["engine"], engine.name());
            assert_eq!(ready["cli"], "remake-swap");
            assert_eq!(ready["supported"], true);
            assert_eq!(ready["ready"], true);
            assert_eq!(ready["issues"], json!([]));
            assert_eq!(ready["contract"], engine.contract());
            let wrong = engine_probe_summary(engine, "gfx1030", "gfx1100", assets, names);
            assert_eq!(wrong["supported"], false);
            assert_eq!(wrong["ready"], false);
        }
    }
    #[test]
    fn relayvsr_standalone_dispatch_and_capability_advertise_video_and_image() {
        let has = |s: &str| {
            is_standalone_upscale_args(
                &s.split_whitespace().map(str::to_string).collect::<Vec<_>>(),
            )
        };
        assert!(has("render -i clip.mp4 --upscaler relayvsr -o new.mp4"));
        assert!(has("render --upscaler relayvsr -i clip.mp4 -o new.mp4"));
        assert!(has(
            "render --input clip.mp4 --upscaler relayvsr -o new.mp4"
        ));
        assert!(has("render -i clip.mp4 --upscaler seedvr2 -o new.mp4"));
        assert!(has(
            "render --input clip.mp4 --upscaler seedvr2-3b:x2:quant=auto -o new.mp4"
        ));
        assert!(has(
            "render -i face.png --upscaler seedvr2-3b -o face_2x.png"
        ));
        assert!(has("render -i face.png --upscaler relayvsr -o face_2x.png"));
        assert!(has(
            "render --input face.jpg --upscaler relayvsr-x4:detail=0.5 -o out.webp"
        ));
        assert!(!has(
            "render --prompt cat --size 256x256 --frames 1 -o out.png"
        ));
        assert!(!has(
            "render --prompt cat --size 256x256 --frames 24 -o out.mp4"
        ));

        let cap = video_upscale_capability();
        assert_eq!(cap["available"], true);
        // `target` stays "video" for legacy Studio consumers; `targets` lists both routes.
        assert_eq!(cap["target"], "video");
        assert_eq!(cap["targets"], json!(["video", "image"]));
        assert_eq!(cap["models"], json!(["relayvsr", "seedvr2"]));
        assert_eq!(cap["scales"], json!([2, 4]));
        assert_eq!(cap["seedvr2_models"], json!(["seedvr2-3b"]));
        assert_eq!(cap["seedvr2_scales"], json!([2]));
        assert_eq!(cap["seedvr2_device_validated"], false);
        assert_eq!(cap["seedvr2_7b"], false);
        assert_eq!(cap["weights"], json!(["int8_convrot", "bf16"]));
        assert_eq!(cap["standalone"], true);
        assert_eq!(cap["device_validated"], false);
        assert_eq!(cap["chained"], true);
        assert_eq!(cap["chained_models"], json!(["relayvsr", "seedvr2-3b"]));
        assert_eq!(
            cap["chained_upscalers"],
            json!({"relayvsr": [2, 4], "seedvr2-3b": [2]})
        );
        assert_eq!(cap["chained_generation_only_video"], true);
        assert_eq!(
            cap["chained_routes"],
            json!(["text_to_video", "fl2va", "ref2va"])
        );
        assert_eq!(cap["chained_intermediate_lossy"], false);
        assert_eq!(cap["chained_device_validated"], false);
        assert_eq!(cap["seedvr2_chained"], true);
        assert_eq!(
            cap["chained_cli"],
            "tela render --checkpoint ... --prompt ... --size ... --frames ... --upscaler relayvsr -o out_2x.mp4"
        );
        // Legacy `image` flag now reports RelayVSR still-image support (true);
        // both RelayVSR and SeedVR2 advertise dedicated still-image fields.
        assert_eq!(cap["image"], true);
        assert_eq!(cap["relayvsr_image"], true);
        assert_eq!(
            cap["image_supported_models"],
            json!(["relayvsr", "seedvr2"])
        );
        assert_eq!(cap["image_flag_scope"], "relayvsr");
        assert!(cap["image_note"]
            .as_str()
            .unwrap()
            .contains("relayvsr_image"));
        assert!(cap["image_note"]
            .as_str()
            .unwrap()
            .contains("seedvr2_image"));
        assert_eq!(
            cap["relayvsr_image_formats"],
            json!(["png", "jpg", "jpeg", "webp"])
        );
        assert_eq!(cap["relayvsr_image_modes"], json!([2, 4]));
        assert_eq!(
            cap["relayvsr_image_modifiers"],
            json!(["x2", "x4", "quant", "detail", "interval", "vae", "seed"])
        );
        assert_eq!(cap["relayvsr_image_single_frame"], true);
        assert_eq!(cap["relayvsr_image_no_audio"], true);
        assert_eq!(
            cap["relayvsr_image_cli"],
            "tela render -i face.png --upscaler relayvsr -o face_2x.png"
        );
        assert_eq!(cap["relayvsr_image_device_validated"], false);
        assert_eq!(cap["seedvr2"], true);
        assert_eq!(cap["seedvr2_image"], true);
        assert_eq!(
            cap["seedvr2_image_formats"],
            json!(["png", "jpg", "jpeg", "webp"])
        );
        assert_eq!(cap["seedvr2_image_modes"], json!(["x2"]));
        assert_eq!(cap["seedvr2_image_device_validated"], false);
        assert_eq!(
            cap["seedvr2_image_cli"],
            "tela render -i face.png --upscaler seedvr2-3b -o face_2x.png"
        );
        assert_eq!(cap["preserve_fps"], true);
        assert_eq!(cap["preserve_audio"], true);
        assert_eq!(cap["output_format"], "mp4");
        assert_eq!(
            cap["cli"],
            "tela render -i VIDEO --upscaler relayvsr -o NEW.mp4"
        );
        for needle in [
            "tela render -i VIDEO --upscaler relayvsr",
            "Standalone RelayVSR video upscaling",
            "Standalone RelayVSR x2/x4 still-image upscaling",
            "tela render -i face.png --upscaler relayvsr -o face_2x.png",
            "Standalone SeedVR2 3B x2 video upscaling",
            "Standalone SeedVR2 3B x2 still-image upscaling",
            "tela render -i face.png --upscaler seedvr2-3b -o face_2x.png",
            "RelayVSR video and still-image, SeedVR2 3B video",
            "and SeedVR2 3B still-image (PNG/JPEG/WebP) standalone super-resolution and chained video generation",
            "Chained video generation + pixel upscaling in one call",
            "--upscaler off|none disables chaining",
            "Example: tela render --checkpoint ... --prompt ... --size ... --frames ... --upscaler relayvsr -o out_2x.mp4",
            "SeedVR2 7B is unavailable",
            "SeedVR2 7B and video/image path mixing are rejected",
        ] {
            assert!(HELP.contains(needle), "{needle}");
        }
        // The legacy broad capability stays false; only video_upscale is claimed.
        assert!(HELP.contains("upscale"));
    }

    #[test]
    fn still_image_upscale_route_dispatches_to_standalone_upscaler() {
        let err = dispatch(args(
            "tela render -i face.png --upscaler seedvr2-3b -o face_2x.png",
        ))
        .unwrap_err()
        .to_string();
        assert!(err.contains("input image not found"), "{err}");
        let err = dispatch(args(
            "tela render -i face.png --upscaler seedvr2-3b -o face_2x.mp4",
        ))
        .unwrap_err()
        .to_string();
        assert!(err.contains("image upscaling output must be"), "{err}");
        let err = dispatch(args(
            "tela render -i face.png --upscaler relayvsr -o face_2x.png",
        ))
        .unwrap_err()
        .to_string();
        assert!(err.contains("input image not found"), "{err}");
        let err = dispatch(args(
            "tela render -i face.png --upscaler relayvsr -o face_2x.mp4",
        ))
        .unwrap_err()
        .to_string();
        assert!(err.contains("image upscaling output must be"), "{err}");
        let err = dispatch(args(
            "tela render -i clip.mp4 --upscaler relayvsr -o face_2x.png",
        ))
        .unwrap_err()
        .to_string();
        assert!(err.contains(".mp4"), "{err}");
    }

    #[test]
    fn latent_upscaler_help_capabilities_and_route_conflicts_are_wired() {
        for needle in [
            "--latent-upscaler",
            "latent_upscale_models",
            "split samples S1 steps",
            "refine runs the full schedule",
            "upscale_only",
        ] {
            assert!(HELP.contains(needle), "{needle}");
        }
        let mut caps = json!({"video": true, "upscale": false});
        apply_latent_upscaler_capabilities(&mut caps);
        assert_eq!(caps["video"], json!(true));
        assert_eq!(caps["upscale"], json!(false));
        assert_eq!(caps["latent_upscaler"], json!(true));
        assert_eq!(caps["latent_upscaler_device_validated"], json!(false));
        assert_eq!(
            caps["latent_upscaler_modes"],
            json!(["split", "refine", "upscale_only"])
        );
        assert_eq!(
            caps["latent_upscaler_weights"],
            json!(["f16", "bf16", "f32"])
        );
        assert_eq!(
            caps["latent_upscaler_models"],
            json!([
                "h3_upscaler_lms_v0.1",
                "minimax_h3_latent_upscaler_3d_conv_v1_bf16"
            ])
        );
        assert_eq!(
            caps["latent_upscaler_folder"],
            json!("latent_upscale_models")
        );

        assert!(is_video_render(&args(
            "tela render --latent-upscaler h3_upscaler_lms_v0.1 --prompt p --frames 1 -o out.mp4"
        )));
        assert!(is_standalone_upscale_args(&args(
            "render -i clip.mp4 --upscaler relayvsr -o new.mp4"
        )));
        let root = temp_root("latent-conflicts");
        let reject = |line: &str, needle: &str| {
            let err = dispatch(args(line)).unwrap_err().to_string();
            assert!(err.contains(needle), "{line}: {err}");
        };
        for (line, needle) in [
            (
                "tela render --canvas clip.mp4 --latent-upscaler model.safetensors --prompt p -o out.mp4",
                "latent-upscaler cannot be combined with video inpaint",
            ),
            (
                "tela render --extend clip.mp4 --latent-upscaler model.safetensors --prompt p -o out.mp4",
                "latent-upscaler: cannot be combined with --extend",
            ),
            (
                "tela render --dub clip.mp4 --latent-upscaler model.safetensors --prompt p -o out.mp4",
                "dub disallows video modifier --latent-upscaler",
            ),
            (
                "tela render --upscaler relayvsr -i clip.mp4 --latent-upscaler model.safetensors -o out.mp4",
                "latent-upscaler cannot be combined with pixel --upscaler",
            ),
        ] {
            reject(line, needle);
        }
        let missing = format!(
            "tela render --latent-upscaler missing.safetensors --models {} --prompt p --size 256x160 --frames 24 -o out.mp4",
            root.display()
        );
        reject(&missing, "checkpoint not found");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn chained_upscale_routes_capabilities_and_conflicts_are_wired() {
        let route = |line: &str| {
            let full = args(line);
            render_route(&full)
        };
        for line in [
            "tela render --checkpoint ckpt.safetensors --prompt cat --size 256x160 --frames 24 --upscaler relayvsr -o out_2x.mp4",
            "tela render --checkpoint ckpt.safetensors --prompt cat --size 256x160 --frames 24 --upscaler relayvsr-x4 -o out_2x.mp4",
            "tela render --checkpoint ckpt.safetensors --prompt cat --size 256x160 --frames 24 --upscaler seedvr2-3b -o out_2x.mp4",
            "tela render --prompt cat --size 256x160 --frames 24 --upscaler off -o out.mp4",
            "tela render --prompt cat --size 256x160 --frames 24 --upscaler none -o out.mp4",
            "tela render --prompt cat --size 256x160 --upscaler relayvsr -o out_2x.mp4",
        ] {
            assert_eq!(route(line), RenderRoute::Video, "{line}");
        }
        assert_eq!(
            route("tela render -i clip.mp4 --upscaler relayvsr -o out_2x.mp4"),
            RenderRoute::StandaloneUpscale
        );
        assert_eq!(
            route("tela render --upscaler relayvsr --frames 24 -i clip.mp4 -o out.mp4"),
            RenderRoute::StandaloneUpscale
        );
        assert_eq!(
            route("tela render --prompt cat --size 256x160 --frames 24 -o out.mp4"),
            RenderRoute::Video
        );
        assert_eq!(
            route("tela render --prompt cat --size 256x160 --frames 1 -o out.png"),
            RenderRoute::Image
        );
        // --upscaler off/none keeps the still-image route unchanged.
        assert!(parse(
            "tela render --prompt cat --size 256x256 --frames 1 --upscaler off -o out.png"
        )
        .is_ok());
        assert!(parse(
            "tela render --prompt cat --size 256x256 --frames 1 --upscaler none -o out.png"
        )
        .is_ok());
        let reject = |line: &str, needle: &str| {
            let err = dispatch(args(line)).unwrap_err().to_string();
            assert!(err.contains(needle), "{line}: {err}");
        };
        for (line, needle) in [
            (
                "tela render --canvas clip.mp4 --upscaler relayvsr --prompt p -o out.mp4",
                "cannot be combined with video inpaint",
            ),
            (
                "tela render --extend clip.mp4 --upscaler relayvsr --prompt p -o out.mp4",
                "cannot be combined with --extend",
            ),
            (
                "tela render --dub clip.mp4 --upscaler relayvsr --prompt p -o out.mp4",
                "--dub disallows video modifier --upscaler",
            ),
            (
                "tela render --prompt p --size 256x160 --frames 24 --latent-upscaler m.safetensors --upscaler relayvsr -o out.mp4",
                "--latent-upscaler",
            ),
            (
                "tela render --prompt p --size 256x160 --frames 24 --upscaler seedvr2-7b -o out.mp4",
                "SeedVR2 7B",
            ),
            (
                "tela render --prompt p --size 256x160 --frames 24 --upscaler relayvsr -o out.png",
                "video generation only",
            ),
        ] {
            reject(line, needle);
        }
        let cap = video_upscale_capability();
        assert_eq!(cap["chained"], true);
        assert_eq!(cap["seedvr2_chained"], true);
        assert_eq!(cap["chained_device_validated"], false);
        assert_eq!(cap["device_validated"], false);
    }

    #[test]
    fn integrated_batch_capabilities_combine_chained_images_and_facefix() {
        let mut caps = json!({
            "video_inpaint": true,
            "video_inpaint_device_validated": false,
            "video_inpaint_mask_formats": ["png", "jpg", "jpeg", "webp", "video"],
        });
        caps["video_upscale"] = video_upscale_capability();
        apply_video_inpaint_facefix_capabilities(&mut caps, video_inpaint_enabled("gfx1100"));

        let up = &caps["video_upscale"];
        assert_eq!(up["available"], true);
        assert_eq!(up["target"], "video");
        assert_eq!(up["targets"], json!(["video", "image"]));
        assert_eq!(up["models"], json!(["relayvsr", "seedvr2"]));
        assert_eq!(up["standalone"], true);
        assert_eq!(up["image"], true);
        assert_eq!(up["seedvr2"], true);
        assert_eq!(up["seedvr2_7b"], false);
        assert_eq!(up["device_validated"], false);
        assert_eq!(up["chained"], true);
        assert_eq!(up["chained_models"], json!(["relayvsr", "seedvr2-3b"]));
        assert_eq!(
            up["chained_upscalers"],
            json!({"relayvsr": [2, 4], "seedvr2-3b": [2]})
        );
        assert_eq!(up["chained_generation_only_video"], true);
        assert_eq!(up["chained_device_validated"], false);
        assert_eq!(up["seedvr2_chained"], true);
        assert_eq!(up["relayvsr_image"], true);
        assert_eq!(up["image_supported_models"], json!(["relayvsr", "seedvr2"]));
        assert_eq!(
            up["relayvsr_image_formats"],
            json!(["png", "jpg", "jpeg", "webp"])
        );
        assert_eq!(up["relayvsr_image_modes"], json!([2, 4]));
        assert_eq!(
            up["relayvsr_image_modifiers"],
            json!(["x2", "x4", "quant", "detail", "interval", "vae", "seed"])
        );
        assert_eq!(
            up["relayvsr_image_cli"],
            "tela render -i face.png --upscaler relayvsr -o face_2x.png"
        );
        assert_eq!(up["relayvsr_image_device_validated"], false);
        assert_eq!(up["seedvr2_image"], true);
        assert_eq!(
            up["seedvr2_image_formats"],
            json!(["png", "jpg", "jpeg", "webp"])
        );
        assert_eq!(up["seedvr2_image_modes"], json!(["x2"]));
        assert_eq!(
            up["seedvr2_image_cli"],
            "tela render -i face.png --upscaler seedvr2-3b -o face_2x.png"
        );
        assert_eq!(up["seedvr2_image_device_validated"], false);
        assert_eq!(up["preserve_fps"], true);
        assert_eq!(up["preserve_audio"], true);

        // FaceFix fields are added alongside the existing inpaint contract.
        assert_eq!(caps["video_inpaint"], true);
        assert_eq!(caps["video_inpaint_device_validated"], false);
        assert_eq!(
            caps["video_inpaint_mask_formats"],
            json!(["png", "jpg", "jpeg", "webp", "video"])
        );
        assert_eq!(caps["video_inpaint_facefix"], true);
        assert_eq!(caps["video_inpaint_facefix_min_mp"], 0.26);
        assert_eq!(caps["video_inpaint_facefix_spatial_multiple"], 32);
        assert_eq!(caps["video_inpaint_facefix_explicit_megapixels"], false);
        assert_eq!(caps["video_inpaint_facefix_device_validated"], false);
    }

    #[test]
    fn integrated_batch_help_lists_all_features_without_stale_rejections() {
        for needle in [
            "tela render -i face.png --upscaler relayvsr -o face_2x.png",
            "Standalone RelayVSR x2/x4 still-image upscaling",
            "tela render -i face.png --upscaler seedvr2-3b -o face_2x.png",
            "Standalone SeedVR2 3B x2 still-image upscaling",
            "tela render --checkpoint ... --prompt ... --size ... --frames ... --upscaler relayvsr -o out_2x.mp4",
            "Chained video generation + pixel upscaling in one call",
            "[--facefix [on|off]]",
            "Example: tela render --canvas clip.mp4 --mask face.png:feather=12 --facefix",
            "SeedVR2 7B is unavailable",
            "SeedVR2 7B and video/image path mixing are rejected",
            "Chained upscaling is exclusive with",
            "Video routes --canvas VIDEO, --extend, --dub, --upscaler and --latent-upscaler are mutually exclusive",
        ] {
            assert!(HELP.contains(needle), "{needle}");
        }
        for stale in [
            "RelayVSR image upscaling, SeedVR2 7B and chained upscaling are unavailable",
            "SeedVR2 7B, RelayVSR image upscaling, chained upscaling and video/image path mixing are rejected",
            "video-only RelayVSR upscaling",
        ] {
            assert!(!HELP.contains(stale), "{stale}");
        }
    }

    #[test]
    fn integrated_batch_cli_routes_and_conflicts_coexist() {
        let route = |line: &str| render_route(&args(line));
        for line in [
            "tela render --checkpoint ckpt.safetensors --prompt cat --size 256x160 --frames 24 --upscaler relayvsr -o out_2x.mp4",
            "tela render --checkpoint ckpt.safetensors --prompt cat --size 256x160 --frames 24 --upscaler seedvr2-3b -o out_2x.mp4",
            "tela render --canvas clip.mp4 --mask face.png --facefix --denoise 0.65 --audio clip.mp4 -o fixed.mp4",
            "tela render --prompt cat --size 256x160 --frames 24 -o out.mp4",
        ] {
            assert_eq!(route(line), RenderRoute::Video, "{line}");
        }
        for line in [
            "tela render -i face.png --upscaler relayvsr:x2 -o face_2x.png",
            "tela render -i face.webp --upscaler relayvsr-x4:detail=0.5 -o face_4x.webp",
            "tela render -i face.jpg --upscaler seedvr2-3b -o face_2x.jpg",
            "tela render -i clip.mp4 --upscaler relayvsr -o new.mp4",
            "tela render -i clip.mp4 --upscaler seedvr2 -o new.mp4",
        ] {
            assert_eq!(route(line), RenderRoute::StandaloneUpscale, "{line}");
        }
        assert_eq!(
            route("tela render --prompt cat --size 256x256 --frames 1 -o out.png"),
            RenderRoute::Image
        );
        assert_eq!(
            route("tela render --prompt cat --size 256x256 --frames 1 --upscaler off -o out.png"),
            RenderRoute::Image
        );

        let reject = |line: &str, needle: &str| {
            let err = dispatch(args(line)).unwrap_err().to_string();
            assert!(err.contains(needle), "{line}: {err}");
        };
        reject(
            "tela render -i face.png --upscaler relayvsr -o face_2x.png",
            "input image not found",
        );
        reject(
            "tela render -i face.png --upscaler seedvr2-3b -o face_2x.mp4",
            "image upscaling output must be",
        );
        reject(
            "tela render -i clip.mp4 --upscaler relayvsr -o face_2x.png",
            ".mp4",
        );
        reject(
            "tela render --prompt p --size 256x160 --frames 24 --upscaler relayvsr -o out.png",
            "video generation only",
        );
        reject(
            "tela render --prompt p --size 256x160 --frames 24 --latent-upscaler m.safetensors --upscaler relayvsr -o out.mp4",
            "--latent-upscaler",
        );
        reject(
            "tela render --prompt p --size 256x160 --frames 24 --upscaler seedvr2-7b -o out.mp4",
            "SeedVR2 7B",
        );
        reject(
            "tela render --facefix --prompt hi -o out.mp4",
            "video inpaint requires --canvas VIDEO",
        );
        reject(
            "tela render --canvas clip.mp4 --facefix --denoise 0.5 --prompt p -o out.mp4",
            "--facefix requires --mask",
        );
    }
    #[test]
    fn refmod_help_capabilities_and_routes_are_wired() -> Result<()> {
        for needle in [
            "tela refmod --ref IMAGE|VIDEO[:WxH|:Xmp|:match|:max]",
            "--refmod <name|path>[:strength[:copies]]",
            "Visual RefMod (standard FL2VA/Ref2VA)",
            "--refmod hero:0.8:2 -o out.mp4",
            "Audio sources and :w/:prompt modifiers are rejected",
            "refmod_device_validated is false",
        ] {
            assert!(HELP.contains(needle), "{needle}");
        }
        let caps = refmod_capabilities();
        assert_eq!(caps["refmod"], true);
        assert_eq!(caps["refmod_build"], true);
        assert_eq!(caps["refmod_render"], true);
        assert_eq!(caps["refmod_visual"], true);
        assert_eq!(caps["refmod_audio"], false);
        assert_eq!(caps["refmod_device_validated"], false);
        assert_eq!(caps["refmod_formats"], json!(["v4", "v5"]));
        assert_eq!(caps["refmod_dtypes"], json!(["f32", "f16", "bf16"]));
        assert_eq!(caps["refmod_max_bundle_members"], 256);
        assert_eq!(caps["refmod_max_copies"], 10);
        assert_eq!(caps["refmod_folder"], "refmods");
        let mut merged = json!({"video": true});
        apply_refmod_capabilities(&mut merged);
        assert_eq!(merged["refmod_build"], true);
        assert_eq!(merged["video"], true);
        // --refmod routes to standard video generation, and the still-image
        // parser rejects it with a readable reason instead of falling through.
        for line in [
            "tela render --prompt cat --size 256x256 --frames 24 --refmod hero -o out.mp4",
            "tela render --prompt cat --size 256x256 --frames 24 --refmod hero --upscaler relayvsr -o out.mp4",
            "tela render --prompt cat --size 256x256 --frames 1 --refmod hero -o out.mp4",
        ] {
            assert_eq!(render_route(&args(line)), RenderRoute::Video, "{line}");
        }
        let err =
            parse("tela render --prompt cat --size 256x256 --frames 1 --refmod hero -o out.png")
                .err()
                .unwrap()
                .to_string();
        assert!(
            err.contains("unavailable for still-image rendering"),
            "{err}"
        );
        assert!(err.contains("--refmod"), "{err}");
        // `tela refmod` is dispatched and rejects unknown options.
        assert!(dispatch(args("tela refmod --help")).is_ok());
        let err = dispatch(args("tela refmod --bogus x -o out"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("unsupported refmod option --bogus"), "{err}");
        Ok(())
    }
}
