//! Base H3 audio/video generation. FFmpeg receives only decoded RGB and optional stereo PCM.
use super::{
    progress::video_hud::{self, HudConfig, HudPlan, VideoHud},
    ram,
    session::Result,
    str_arg, studio, text_stream,
};
use std::{
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};
use tela_core::latent_upscaler::{
    knots_to_grid, parse_latent_upscaler_cli, plan_two_stage_schedule, resolve_upscale_target_size,
    LatentUpscaleMode, LatentUpscalerSpec, SplitScheduleRequest,
};
use tela_core::video::{self, Geometry};
use tela_hip::{
    video_forward::{Observation, SampleOptions, StepCache, VideoAttention},
    video_generation::{self, VideoRequest, VideoSource},
    video_lora::Recipe,
};

pub(super) fn default_attention() -> VideoAttention {
    if cfg!(windows) && env!("TELA_COMPILED_ARCH") == "gfx1100" {
        VideoAttention::Bf16Wmma
    } else {
        VideoAttention::Bf16
    }
}

/// The 720p delivery raster is centered on the next complete patch row.
/// Other sizes retain the usual strict 32-pixel grid validation.
pub(super) fn grid(w: usize, h: usize, frames: usize) -> Result<Geometry> {
    let (iw, ih) = match (w, h) {
        (1280, 720) => (1280, 736),
        (720, 1280) => (736, 1280),
        _ => (w, h),
    };
    Ok(Geometry::new(iw, ih, frames)?)
}

pub(super) use tela_hip::video_execution::VideoPreset as Preset;
struct LatentJob {
    spec: tela_core::latent_upscaler::LatentUpscalerSpec,
    checkpoint: PathBuf,
    explicit_knots: Option<Vec<f32>>,
    base_knots: Vec<f32>,
    target_g: Geometry,
    total_steps: usize,
}
struct Job {
    preset: Preset,
    pictures: super::video_pictures::Inputs,
    g: Geometry,
    output_size: (usize, usize),
    frames: usize,
    prompt: String,
    neg: Option<String>,
    out: PathBuf,
    ffmpeg: PathBuf,
    audio: bool,
    crf: u8,
    pix_fmt: String,
    opt: SampleOptions,
    step_cache: StepCache,
    lora: Option<(String, f32)>,
    extend: Option<tela_core::video_extend::ExtendSpec>,
    latent: Option<LatentJob>,
    upscaler: Option<super::video_upscale::ChainedUpscaler>,
}
impl Job {
    fn crop_filter(&self) -> Option<String> {
        if self.latent.is_some() {
            return None;
        }
        let (w, h) = self.output_size;
        let (iw, ih) = (self.g.width, self.g.height);
        ((w, h) != (iw, ih)).then(|| format!("crop={w}:{h}:{}:{}", (iw - w) / 2, (ih - h) / 2))
    }
    fn final_grid(&self) -> Geometry {
        self.latent
            .as_ref()
            .map_or(self.g, |latent| latent.target_g)
    }
}
pub(super) fn text(value: &str) -> Result<String> {
    let value = if let Some(file) = value.strip_prefix('@') {
        std::fs::read_to_string(file)?
    } else {
        value.into()
    };
    let value = value
        .trim_start_matches('\u{feff}')
        .trim_end_matches(['\n', '\r']);
    if value.trim().is_empty() {
        return Err("expected nonempty video prompt".into());
    }
    Ok(value.into())
}
// Strip suffixes from the right without treating a drive letter as a scale.
pub(super) fn lora_spec(raw: &str) -> Result<Option<(String, f32)>> {
    if raw == "none" {
        return Ok(None);
    }
    let spec = raw.strip_suffix(":branch").unwrap_or(raw);
    let (path, strength) = match spec.rsplit_once(':') {
        Some((p, num)) if p.to_ascii_lowercase().ends_with(".safetensors") => {
            (p, num.parse::<f32>()?)
        }
        _ => (spec, 1.),
    };
    let (recipe, _) = Recipe::identify(path)?;
    recipe.factor(strength)?;
    Ok(Some((path.to_owned(), strength)))
}
pub(super) fn open_adapter(
    args: &[String],
    spec: &Option<(String, f32)>,
) -> Result<Option<std::sync::Arc<tela_hip::video_lora::Adapter>>> {
    let Some((name, strength)) = spec else {
        return Ok(None);
    };
    let path =
        studio::find_file(&studio::roots(args), "loras", name).ok_or("video adapter not found")?;
    Ok(Some(std::sync::Arc::new(
        tela_hip::video_lora::Adapter::open(&path, *strength)?,
    )))
}

fn latent_error(e: String) -> std::io::Error {
    if e.starts_with("latent-upscaler:") {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, e)
    } else {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("latent-upscaler: {e}"),
        )
    }
}

fn grid_knots(steps: usize, shift: [f32; 2]) -> Result<Vec<f32>> {
    let grid = video::euler_grid(steps, shift[0], shift[1])?;
    let mut knots: Vec<f32> = grid.iter().map(|step| step.video).collect();
    knots.push(grid.last().ok_or("empty video schedule")?.next);
    Ok(knots)
}

fn build_latent_job(
    args: &[String],
    spec: LatentUpscalerSpec,
    user_knots: Option<&[f32]>,
    steps: usize,
    shift: [f32; 2],
    czx: bool,
    g: Geometry,
) -> Result<LatentJob> {
    let roots = studio::roots(args);
    let checkpoint = studio::find_file(&roots, "latent_upscale_models", &spec.checkpoint)
        .ok_or_else(|| {
            format!(
                "latent-upscaler: checkpoint not found: {} (place it under latent_upscale_models/)",
                spec.checkpoint
            )
        })?;
    let split_explicit = if spec.mode == LatentUpscaleMode::Split {
        match user_knots {
            Some(knots) => Some(knots.to_vec()),
            None if czx => Some(video::CZX_KNOTS.to_vec()),
            None => None,
        }
    } else {
        None
    };
    let base_knots = match spec.mode {
        LatentUpscaleMode::Split => Vec::new(),
        LatentUpscaleMode::Refine | LatentUpscaleMode::UpscaleOnly => match user_knots {
            Some(knots) => knots.to_vec(),
            None if czx => video::CZX_KNOTS.to_vec(),
            None => grid_knots(steps, shift)?,
        },
    };
    let req = SplitScheduleRequest {
        explicit_knots: split_explicit.as_deref(),
        steps: if split_explicit.is_some() { 0 } else { steps },
        shift_video: shift[0],
        sampler_is_piflow: false,
        head_is_plain: true,
    };
    let plan = plan_two_stage_schedule(&spec, &req, &base_knots).map_err(latent_error)?;
    let total_steps = match spec.mode {
        LatentUpscaleMode::Split => spec.stage1_steps + spec.stage2_steps,
        LatentUpscaleMode::Refine | LatentUpscaleMode::UpscaleOnly => {
            plan.stage1_steps + plan.stage2_steps
        }
    };
    match spec.mode {
        LatentUpscaleMode::Split => {
            let stage1_full = plan.stage1_grid(shift).map_err(latent_error)?;
            let stop = plan.stage1_stop_after_step;
            if stop == 0 || stop >= stage1_full.len() {
                return Err(latent_error(format!(
                    "stop-after-step={stop} must be < total steps ({})",
                    stage1_full.len()
                ))
                .into());
            }
            if !stage1_full[..stop]
                .iter()
                .all(|s| s.video.is_finite() && s.audio.is_finite() && s.next.is_finite())
            {
                return Err(latent_error("invalid stage-1 sigma schedule".into()).into());
            }
            let stage2 = plan.stage2_grid(shift).map_err(latent_error)?;
            if stage2.is_empty() || stage2.last().is_none_or(|step| step.next != 0.) {
                return Err(latent_error("stage-2 schedule must end at sigma 0".into()).into());
            }
        }
        LatentUpscaleMode::Refine | LatentUpscaleMode::UpscaleOnly => {
            let stage1 = plan.stage1_grid(shift).map_err(latent_error)?;
            if stage1.is_empty() || stage1.last().is_none_or(|step| step.next != 0.) {
                return Err(latent_error("stage-1 schedule must end at sigma 0".into()).into());
            }
            if spec.mode == LatentUpscaleMode::Refine {
                let stage2 = plan.stage2_grid(shift).map_err(latent_error)?;
                if stage2.is_empty() || stage2.last().is_none_or(|step| step.next != 0.) {
                    return Err(latent_error("stage-2 schedule must end at sigma 0".into()).into());
                }
            }
            knots_to_grid(&base_knots, shift).map_err(latent_error)?;
        }
    }
    let (tw, th) = resolve_upscale_target_size(&spec, g.width, g.height);
    if tw == 0 || th == 0 || tw % 32 != 0 || th % 32 != 0 {
        return Err(latent_error(format!(
            "target size {tw}x{th} must be positive multiples of 32"
        ))
        .into());
    }
    let g2 = Geometry::new(tw, th, g.frames)?;
    if g2.width.min(g2.height) < 64 || g2.width.max(g2.height) > 4096 || g2.target_rows() > 65023 {
        return Err(latent_error(format!(
            "target size {tw}x{th} exceeds the video sequence or spatial bounds"
        ))
        .into());
    }
    if g2.frames != g.frames
        || g2.latent_frames != g.latent_frames
        || g2.audio_ticks != g.audio_ticks
    {
        return Err(latent_error("target size must preserve frame geometry".into()).into());
    }
    Ok(LatentJob {
        spec,
        checkpoint,
        explicit_knots: split_explicit,
        base_knots,
        target_g: g2,
        total_steps,
    })
}

fn parse(args: &[String]) -> Result<Job> {
    let mut pictures = super::video_pictures::Inputs::default();
    let mut attention = None;
    let mut seen = std::collections::HashSet::new();
    let mut out = None;
    let mut extend = None;
    let mut latent_raw: Option<&str> = None;
    let mut upscaler_raw: Option<&str> = None;
    if args.iter().any(|v| v == "--extend") && args.iter().any(|v| v == "--dub") {
        return Err("--extend and --dub are mutually exclusive".into());
    }
    for pair in args[2..].chunks(2) {
        if pair.len() != 2 || pair[1].starts_with("--") {
            return Err(format!("missing value for {}", pair[0]).into());
        }
        let (key, v) = (pair[0].as_str(), pair[1].as_str());
        if !matches!(key, "--quant" | "--ref" | "--refmod") && !seen.insert(key) {
            return Err(format!("duplicate {key}").into());
        }
        match key {
            "--first-frame" => pictures.first = Some(v.to_owned()),
            "--last-frame" => pictures.last = Some(v.to_owned()),
            "--ref" => pictures.refs.push(v.to_owned()),
            "--refmod" => {
                let low = v.to_ascii_lowercase();
                if low == "none" || low == "off" {
                    pictures.refmods.clear();
                } else {
                    pictures.refmods.push(tela_core::refmod::parse_spec(v)?);
                }
            }
            "--latent-upscaler" => latent_raw = Some(v),
            "--upscaler" => upscaler_raw = Some(v),
            "--audio-vae"
            | "--crf"
            | "--models"
            | "--device"
            | "--prompt"
            | "--prompt-neg"
            | "--text-encoder"
            | "--tokenizer"
            | "--video-preset"
            | "--video-vae"
            | "--checkpoint"
            | "--seed"
            | "--steps"
            | "--knots"
            | "--cfg"
            | "--size"
            | "--frames"
            | "--vram-budget"
            | "--ram-budget"
            | "--shift"
            | "--ffmpeg"
            | "--ffprobe"
            | "--step-cache"
            | "--step-cache-alpha"
            | "--step-cache-thresh" => (),
            "-o" | "--output" | "--out" if out.is_none() => out = Some(PathBuf::from(v)),
            "--extend" => {
                let spec = tela_core::video_extend::ExtendSpec::parse(v)?;
                spec.validate()?;
                extend = Some(spec);
            }
            "--sampler" if matches!(v, "auto" | "euler" | "lcm") => (),
            "--quant" if v.starts_with("attn=") => {
                let mode = match v {
                    "attn=bf16" => VideoAttention::Bf16,
                    "attn=bf16-wmma" => VideoAttention::Bf16Wmma,
                    "attn=int8" => VideoAttention::Int8,
                    "attn=ck-int8" if env!("TELA_COMPILED_ARCH") == "gfx1100" => {
                        VideoAttention::KitchenInt8
                    }
                    "attn=ck-int8-tiled" if env!("TELA_COMPILED_ARCH") == "gfx1100" => {
                        VideoAttention::KitchenInt8Tiled
                    }
                    "attn=ck-sol" if env!("TELA_COMPILED_ARCH") == "gfx1100" => {
                        VideoAttention::KitchenSol
                    }
                    "attn=ck-sol-tiled" if env!("TELA_COMPILED_ARCH") == "gfx1100" => {
                        VideoAttention::KitchenSolTiled
                    }
                    _ => return Err(format!("unsupported video attention {v}").into()),
                };
                if attention.replace(mode).is_some() {
                    return Err("duplicate video attention option".into());
                }
            }
            "--quant"
                if matches!(
                    v,
                    "dit=w4a8" | "dit=auto" | "text=int8" | "vae-video-dec=int8"
                ) =>
            {
                ()
            }
            "--audio" if matches!(v, "generate" | "none" | "auto") => (),
            "--lora" => (),
            "--pix-fmt" if matches!(v, "yuv420p" | "yuv444p") => (),
            "--preview" if matches!(v, "on" | "off" | "auto" | "ascii" | "ansi") => (),
            "--preview-dir" => (),
            _ => return Err(format!("unsupported H3 video option {key} {v}").into()),
        }
    }
    let out = out.ok_or("video render requires -o FILE.mp4")?;
    let chained = upscaler_raw
        .map(super::video_upscale::parse_chained_spec)
        .transpose()?
        .flatten();
    if chained.is_some() && !pictures.refmods.is_empty() {
        return Err(
            "--refmod cannot be combined with chained --upscaler upscaling; visual RefMods support standard FL2VA/Ref2VA generation only"
                .into(),
        );
    }
    if !out
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("mp4"))
    {
        if chained.is_some() {
            return Err(format!(
                "chained --upscaler upscaling supports video generation only and requires a .mp4 output (got {})",
                out.display()
            )
            .into());
        }
        return Err("expected .mp4 output".into());
    }
    let latent_spec = latent_raw
        .map(parse_latent_upscaler_cli)
        .transpose()?
        .flatten();
    let latent_active = latent_spec.is_some();
    if latent_active && chained.is_some() {
        return Err(
            "--upscaler cannot be combined with --latent-upscaler; use one upscaling stage or run --upscaler standalone"
                .into(),
        );
    }
    let get = |k, d: &str| str_arg(args, k).unwrap_or_else(|| d.into());
    let size = get("--size", "256x256").to_lowercase();
    let (w, h) = size.split_once('x').ok_or("use --size WIDTHxHEIGHT")?;
    let frames = get("--frames", "22").parse()?;
    let output_size = (w.parse()?, h.parse()?);
    if !pictures.refmods.is_empty() && frames <= 1 {
        return Err(
            "--refmod requires video generation with --frames > 1; 2D image generation cannot use visual RefMods"
                .into(),
        );
    }
    if chained.is_some() && frames <= 1 {
        return Err(
            "chained --upscaler upscaling requires a video with frames > 1; 2D image generation cannot be chained with video upscaling"
                .into(),
        );
    }
    let g = grid(output_size.0, output_size.1, frames)?;
    if g.width.min(g.height) < 64 || g.width.max(g.height) > 4096 || g.target_rows() > 65023 {
        return Err("video exceeds the joint sequence or spatial bounds".into());
    }
    let seed = match get("--seed", "-1").as_str() {
        "-1" => getrandom::u64().map_err(|_| "random seed unavailable")?,
        s => s.parse()?,
    };
    let lora = lora_spec(&get("--lora", "none"))?;
    let recipe = lora
        .as_ref()
        .map(|(name, _)| Recipe::identify(name).map(|x| x.0))
        .transpose()?;
    let preset = Preset::parse(str_arg(args, "--video-preset").as_deref(), recipe)?;
    let czx = preset.is_czx();
    if preset.is_fast() {
        if attention.is_some_and(|a| a != VideoAttention::KitchenSolTiled) {
            return Err("fast presets select their own attention".into());
        }
        attention = Some(VideoAttention::KitchenSolTiled);
    }
    let pika = recipe == Some(Recipe::Pika);
    let sampler = get("--sampler", "auto");
    if sampler != "auto" && sampler != recipe.map_or("euler", Recipe::sampler) {
        return Err("use LCM only with Pika Flex Ref2VA and Euler otherwise".into());
    }
    let user_knots = if let Some(raw) = str_arg(args, "--knots") {
        let knots = raw
            .split(',')
            .map(|s| s.trim().parse::<f32>())
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if seen.contains("--steps") {
            return Err(if latent_active {
                "latent-upscaler: --knots cannot be combined with --steps".into()
            } else {
                "--knots requires the matching CZX or Pika ladder without --steps".into()
            });
        }
        if latent_active {
            if knots.len() < 2 {
                return Err("latent-upscaler: knots needs at least 2 sigmas".into());
            }
        } else if !(pika && knots == video::PIKA_KNOTS || czx && knots == video::CZX_KNOTS) {
            return Err("--knots requires the matching CZX or Pika ladder without --steps".into());
        }
        Some(knots)
    } else {
        None
    };
    let steps = str_arg(args, "--steps")
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or_else(|| {
            if czx {
                15
            } else {
                recipe.map_or(25, Recipe::steps)
            }
        });
    let step_cache = StepCache::parse_options(
        &get("--step-cache", "off"),
        str_arg(args, "--step-cache-thresh")
            .map(|v| v.parse::<f32>())
            .transpose()?,
        str_arg(args, "--step-cache-alpha")
            .map(|v| v.parse::<f32>())
            .transpose()?,
    )?;
    let shifts = get("--shift", if pika || czx { "12/3" } else { "6/3" });
    let (sv, sa) = shifts.split_once('/').ok_or("use --shift video/audio")?;
    let shift = [sv.parse()?, sa.parse()?];
    if !pika {
        video::euler_grid(steps, shift[0], shift[1])?;
    }
    let cfg = get("--cfg", "1").parse::<f32>()?;
    let neg = str_arg(args, "--prompt-neg")
        .as_deref()
        .map(text)
        .transpose()?;
    if !cfg.is_finite() || cfg < 1. || (cfg > 1.) != neg.is_some() {
        return Err("use --cfg 1 or --cfg >1 with --prompt-neg".into());
    }
    let vram = str_arg(args, "--vram-budget")
        .filter(|s| s != "auto")
        .map(|v| ram::parse_limit(&v, 0))
        .transpose()?;
    let ffmpeg = str_arg(args, "--ffmpeg")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("TELA_FFMPEG").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("ffmpeg"));
    let crf = get("--crf", "16").parse::<u8>()?;
    if crf > 51 {
        return Err("--crf expects 0..51".into());
    }
    pictures.validate(frames)?;
    if czx
        && (steps != 15
            || shift != video::CZX_SHIFT
            || cfg != 1.
            || step_cache != StepCache::Off
            || pictures.role() == Some("ref2va"))
    {
        return Err(
            "CZX 15 requires Euler, shift 12/3, CFG 1, no step cache and FL2VA inputs".into(),
        );
    }
    if let Some(recipe) = recipe {
        recipe.check(steps, shift, cfg, step_cache, pictures.role())?;
    }
    if let Some(path) = str_arg(args, "--checkpoint") {
        pictures.check_model(Path::new(&path))?;
        if path != "auto" {
            preset.check_base(Path::new(&path))?;
        }
    }
    let extend = match extend {
        Some(spec) => {
            if chained.is_some() {
                return Err(
                    "--upscaler cannot be combined with --extend (chained upscaling supports standard FL2VA/Ref2VA generation only)"
                        .into(),
                );
            }
            if latent_active {
                return Err("latent-upscaler: cannot be combined with --extend".into());
            }
            if !pictures.refmods.is_empty() {
                return Err(
                    "--refmod cannot be combined with --extend; visual RefMods support standard FL2VA/Ref2VA generation only"
                        .into(),
                );
            }
            if pictures.role().is_some() {
                return Err("--extend cannot combine with FL2VA keyframes or Ref2VA --ref".into());
            }
            if lora.is_some() {
                return Err("--extend does not support --lora".into());
            }
            if preset != Preset::Default {
                return Err("--extend does not support video presets".into());
            }
            if step_cache != StepCache::Off {
                return Err("--extend requires --step-cache off".into());
            }
            Some(spec)
        }
        None => None,
    };
    let latent = match latent_spec {
        Some(spec) => {
            if pika {
                return Err("latent-upscaler does not support Pika LCM sampling".into());
            }
            if step_cache != StepCache::Off {
                return Err("latent-upscaler requires --step-cache off".into());
            }
            Some(build_latent_job(
                args,
                spec,
                user_knots.as_deref(),
                steps,
                shift,
                czx,
                g,
            )?)
        }
        None => None,
    };
    let output_size = latent.as_ref().map_or(output_size, |latent| {
        (latent.target_g.width, latent.target_g.height)
    });
    Ok(Job {
        preset,
        lora,
        step_cache,
        pictures,
        extend,
        latent,
        upscaler: chained,
        audio: get("--audio", "generate") != "none",
        crf,
        pix_fmt: get("--pix-fmt", "yuv420p"),
        g,
        output_size,
        frames,
        prompt: text(&get("--prompt", ""))?,
        neg,
        out,
        ffmpeg,
        opt: SampleOptions {
            steps,
            seed,
            shift,
            cfg,
            vram,
            attention: attention.unwrap_or_else(default_attention),
        },
    })
}

struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
fn raw_frames_file(out: &Path) -> Result<Temp> {
    let nonce = getrandom::u64().map_err(|_| "temporary file id unavailable")?;
    Ok(Temp(out.with_file_name(format!(".tela-{nonce:016x}.rgb"))))
}

/// Center-crop a packed RGB24 frame to the delivered raster (720p grid crop).
fn crop_center_rgb(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    out_w: usize,
    out_h: usize,
    dst: &mut Vec<u8>,
) -> std::result::Result<(), String> {
    if out_w == 0 || out_h == 0 || out_w > src_w || out_h > src_h {
        return Err("invalid crop raster for generated frame".into());
    }
    let row_bytes = out_w * 3;
    let x0 = (src_w - out_w) / 2;
    let y0 = (src_h - out_h) / 2;
    dst.clear();
    dst.reserve(out_w * out_h * 3);
    for y in 0..out_h {
        let start = ((y + y0) * src_w + x0) * 3;
        dst.extend_from_slice(&src[start..start + row_bytes]);
    }
    Ok(())
}

fn audio_file(out: &Path, samples: &[f32]) -> Result<Temp> {
    let nonce = getrandom::u64().map_err(|_| "temporary file id unavailable")?;
    let path = out.with_file_name(format!(".tela-{nonce:016x}.f32le"));
    let file = std::fs::File::create_new(&path)?;
    let temp = Temp(path);
    let mut writer = std::io::BufWriter::new(file);
    #[cfg(target_endian = "little")]
    writer.write_all(bytemuck::cast_slice(samples))?;
    #[cfg(target_endian = "big")]
    for v in samples {
        writer.write_all(&v.to_le_bytes())?;
    }
    writer.flush()?;
    Ok(temp)
}
fn encode_mp4(
    job: &Job,
    audio: Option<&Temp>,
    stream: impl FnOnce(&mut dyn FnMut(&[u8]) -> std::result::Result<(), String>) -> Result<()>,
) -> Result<()> {
    mux_mp4(
        Mp4 {
            g: job.final_grid(),
            frames: job.frames,
            out: &job.out,
            ffmpeg: &job.ffmpeg,
            crop: job.crop_filter(),
            crf: job.crf,
            pix_fmt: &job.pix_fmt,
            audio_rate: 32000,
        },
        audio,
        stream,
        |_| Ok(()),
    )
}

struct Mp4<'a> {
    g: Geometry,
    frames: usize,
    out: &'a Path,
    ffmpeg: &'a Path,
    crop: Option<String>,
    crf: u8,
    pix_fmt: &'a str,
    audio_rate: usize,
}

pub(super) fn write_swap(
    sampled: video_generation::SampledVideo,
    out: &Path,
    ffmpeg: &Path,
    verify: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    write_swap_at_rate(sampled, out, ffmpeg, 32000, verify)
}

/// Explicit Remake routes may deliver the original stereo PCM at its source
/// sample rate; the legacy Swap path keeps its fixed 32 kHz pipeline.
pub(super) fn write_swap_at_rate(
    sampled: video_generation::SampledVideo,
    out: &Path,
    ffmpeg: &Path,
    audio_rate: usize,
    verify: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    if audio_rate == 0 || audio_rate > 384_000 {
        return Err("invalid Remake audio sample rate".into());
    }
    let (w, h, frames) = sampled.dimensions();
    let audio = audio_file(out, sampled.audio().ok_or("missing original Swap audio")?)?;
    mux_mp4(
        Mp4 {
            g: Geometry::new(w, h, frames)?,
            frames,
            out,
            ffmpeg,
            crop: None,
            crf: 16,
            pix_fmt: "yuv420p",
            audio_rate,
        },
        Some(&audio),
        |emit| sampled.stream(emit),
        verify,
    )
}

/// Mux an inpaint stream with the same atomic publish, FFmpeg flags and
/// optional 32 kHz stereo AAC path as the ordinary video renderer.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_inpaint_mp4(
    out: &Path,
    ffmpeg: &Path,
    g: Geometry,
    frames: usize,
    crf: u8,
    pix_fmt: &str,
    audio: Option<&[f32]>,
    stream: impl FnOnce(&mut dyn FnMut(&[u8]) -> std::result::Result<(), String>) -> Result<()>,
    verify: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    let temp = audio.map(|samples| audio_file(out, samples)).transpose()?;
    mux_mp4(
        Mp4 {
            g,
            frames,
            out,
            ffmpeg,
            crop: None,
            crf,
            pix_fmt,
            audio_rate: 32000,
        },
        temp.as_ref(),
        stream,
        verify,
    )
}

fn mux_mp4(
    job: Mp4<'_>,
    audio: Option<&Temp>,
    stream: impl FnOnce(&mut dyn FnMut(&[u8]) -> std::result::Result<(), String>) -> Result<()>,
    verify: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    let g = &job.g;
    let out = job.out;
    let nonce = getrandom::u64().map_err(|_| "temporary file id unavailable")?;
    let temp = Temp(out.with_file_name(format!(".tela-{nonce:016x}.mp4")));
    let mut command = Command::new(job.ffmpeg);
    command.args([
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        &format!("{}x{}", g.width, g.height),
        "-framerate",
        "24",
        "-i",
        "pipe:0",
    ]);
    if let Some(pcm) = audio {
        let rate = job.audio_rate.to_string();
        command
            .args(["-f", "f32le", "-ar", &rate, "-ac", "2", "-i"])
            .arg(&pcm.0)
            .args([
                "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "160k",
            ]);
    } else {
        command.arg("-an");
    }
    if let Some(filter) = job.crop {
        command.args(["-vf", &filter]);
    }
    let mut child = command
        .args([
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            &job.crf.to_string(),
            "-pix_fmt",
            job.pix_fmt,
            "-movflags",
            "+faststart",
        ])
        .arg(&temp.0)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()?;
    let mut input = child.stdin.take().ok_or("missing FFmpeg input pipe")?;
    let mut emitted = 0;
    let result = stream(&mut |rgb| {
        if emitted >= job.frames || rgb.len() != g.width * g.height * 3 {
            return Err("invalid RGB frame count or size".into());
        }
        emitted += 1;
        input
            .write_all(rgb)
            .map_err(|e| format!("FFmpeg input: {e}"))
    });
    drop(input);
    let status = child.wait()?;
    result?;
    if emitted != job.frames {
        return Err("incomplete video stream".into());
    }
    if !status.success() || temp.0.metadata()?.len() == 0 {
        return Err(format!("FFmpeg failed {status}").into());
    }
    verify(&temp.0)?;
    publish(&temp.0, out)?;
    Ok(())
}

// A render may run for minutes. Another process can create the requested
// path after the initial preflight. Publish atomically without replacing it.
#[cfg(not(windows))]
fn publish(tmp: &Path, out: &Path) -> std::io::Result<()> {
    std::fs::hard_link(tmp, out)
}
#[cfg(windows)]
fn publish(tmp: &Path, out: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    let wide = |p: &Path| -> std::io::Result<Vec<u16>> {
        let mut v: Vec<_> = p.as_os_str().encode_wide().collect();
        if v.contains(&0) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "NUL in media path",
            ));
        }
        v.push(0);
        Ok(v)
    };
    let (from, to) = (wide(tmp)?, wide(out)?);
    // Both strings are NUL-terminated and remain live for this synchronous call.
    if unsafe { windows_sys::Win32::Storage::FileSystem::MoveFileW(from.as_ptr(), to.as_ptr()) }
        == 0
    {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_condition(
    te_path: &Path,
    dit_path: &Path,
    st: &tela_core::MappedSafeTensors,
    prompt: &tela_core::reference::VisionPrompt,
    lora: Option<&tela_hip::video_lora::Adapter>,
    host: &mut ram::HostCache,
    cache_dir: Option<&Path>,
    status: &mut Vec<&'static str>,
) -> Result<Vec<f32>> {
    let mut encode = || {
        text_stream::encode_with_lora(
            te_path,
            st,
            50,
            prompt,
            host,
            0,
            text_stream::Mode::resolve()?,
            lora,
        )
    };
    let Some(dir) = cache_dir else {
        status.push(if lora.is_some() {
            "adapter-bypass"
        } else {
            "off"
        });
        return encode();
    };
    let entry =
        super::prompt_cache::Entry::video(dir, te_path, dit_path, 50, prompt).and_then(|base| {
            match lora {
                None => Ok(base),
                Some(lora) => {
                    Ok(base
                        .with_refiner(lora.refiner_fingerprint().map_err(std::io::Error::other)?))
                }
            }
        });
    let entry = match entry {
        Ok(entry) => entry,
        Err(e) => {
            eprintln!("video prompt cache disabled: {e}");
            status.push(if lora.is_some() {
                "adapter-unavailable"
            } else {
                "unavailable"
            });
            return encode();
        }
    };
    let mut hit = true;
    let result = entry.get_or_encode(|| {
        hit = false;
        encode()
    });
    status.push(match (lora.is_some(), hit) {
        (true, true) => "adapter-hit",
        (true, false) => "adapter-miss",
        (false, true) => "hit",
        (false, false) => "miss",
    });
    result
}

pub(super) fn check_mux(out: &Path, ffmpeg: &Path, audio: bool) -> Result<()> {
    if out.exists() {
        return Err("video output already exists".into());
    }
    let enc = Command::new(ffmpeg)
        .args(["-hide_banner", "-encoders"])
        .output()
        .map_err(|e| format!("FFmpeg unavailable: {e}"))?;
    if !enc.status.success() || !String::from_utf8_lossy(&enc.stdout).contains("libx264 ") {
        return Err("FFmpeg needs libx264 for H.264 video".into());
    }
    if audio
        && !String::from_utf8_lossy(&enc.stdout)
            .split_whitespace()
            .any(|s| s == "aac")
    {
        return Err("FFmpeg needs an AAC encoder".into());
    }
    Ok(())
}

pub(super) fn run(args: &[String]) -> Result<()> {
    if super::video_inpaint::is_inpaint_invocation(args) {
        return super::video_inpaint::run(args);
    }
    let start = Instant::now();
    let job = parse(args)?;
    let refmod_blocks = job.pictures.load_refmods(&studio::roots(args))?;
    let total_steps = job
        .latent
        .as_ref()
        .map_or(job.opt.steps, |latent| latent.total_steps);
    let mut preview = super::Preview::new(args, job.g.width / 16, job.g.height / 16)?;
    check_mux(&job.out, &job.ffmpeg, job.audio)?;
    let chained_prepared = match &job.upscaler {
        Some(spec) => {
            let roots = studio::roots(args);
            let prepared = super::video_upscale::prepare_chained(
                spec,
                &roots,
                job.output_size.0,
                job.output_size.1,
                job.frames,
                job.opt.seed,
                job.opt.vram.map(|bytes| bytes as u64),
            )?;
            let budget = job
                .opt
                .vram
                .map_or_else(|| "auto".to_owned(), |bytes| format!("{} MiB", bytes >> 20));
            eprintln!(
                "Chained plan generator={} {}x{} frames={} steps={} seed={} upscaler={} scale=x{} output={}x{} {} budget={}",
                job.pictures.name(),
                job.g.width,
                job.g.height,
                job.frames,
                total_steps,
                job.opt.seed,
                prepared.family_name(),
                prepared.scale(),
                prepared.out_w(),
                prepared.out_h(),
                prepared.plan_summary(),
                budget
            );
            Some(prepared)
        }
        None => None,
    };
    let prepared_extend = match &job.extend {
        Some(spec) => {
            let probe = super::video_extend::ffprobe_path(args, &job.ffmpeg);
            Some(super::video_extend::prepare(
                &super::video_extend::PrepareInput {
                    spec,
                    grid: job.g,
                    frames: job.frames,
                    audio: job.audio,
                    ffmpeg: &job.ffmpeg,
                    ffprobe: &probe,
                },
            )?)
        }
        None => None,
    };
    let extend_report = prepared_extend.as_ref().map(|p| p.report.clone());
    let audio_vae = if job.audio {
        Some(studio::model_path(
            args,
            "--audio-vae",
            "TELA_AUDIO_VAE",
            "vae",
            &["minimax_h3_audio_vae_fp32.safetensors"],
        )?)
    } else {
        None
    };
    let video_vae = studio::model_path(
        args,
        "--video-vae",
        "TELA_VIDEO_VAE",
        "vae",
        &["minimax_h3_video_vae_int8_convrot.safetensors"],
    )?;
    let defaults: &[&str] = match job.pictures.role() {
        Some("ref2va") => &["minimax-h3-ref2va-int4.safetensors"],
        Some(_) => &["minimax-h3-fl2va-int4.safetensors"],
        None if job.preset != Preset::Default => &["minimax-h3-fl2va-int4.safetensors"],
        None => &[
            "minimax-h3-fl2va-int4.safetensors",
            "minimax-h3-ref2va-int4.safetensors",
        ],
    };
    let dit = studio::model_path(
        args,
        "--checkpoint",
        "TELA_VIDEO_DIT",
        "diffusion_models",
        defaults,
    )?;
    job.pictures.check_model(&dit)?;
    job.preset.check_base(&dit)?;
    let adapter = open_adapter(args, &job.lora)?;
    let te = studio::model_path(
        args,
        "--text-encoder",
        "TELA_TEXT_ENCODER",
        "text_encoders",
        &["qwen3vl_32b_minimax_h3_int8_convrot.safetensors"],
    )?;
    let tokenizer = studio::tokenizer(args)?;
    let execution = job.preset.execution(job.step_cache)?;
    eprintln!("Video policy {execution:?}");
    let ffprobe = str_arg(args, "--ffprobe").map(PathBuf::from);
    let pictures = job.pictures.read_with_refmods(
        job.g,
        job.frames,
        &te,
        &job.ffmpeg,
        ffprobe.as_deref(),
        refmod_blocks,
    )?;
    let device = studio::select_device(args)?;
    if let Some(report) = &extend_report {
        eprintln!(
            "H3 EXTEND known_prefix={} context={} source={} delivery={} sampling_frames={} audio_context={}",
            report["prefix_frames"],
            report["context_frames"],
            report["context_source_range"],
            report["delivery_frames"],
            report["sampling_frames"],
            report["audio"]["context"]
        );
    }
    let mut hud = if preview.wants_hud() {
        let (gpu_name, arch) = video_hud::device_identity(device);
        Some(VideoHud::open(HudConfig {
            output_name: video_hud::output_name(Some(&job.out)),
            width: job.g.width,
            height: job.g.height,
            latent_w: job.g.width / 16,
            latent_h: job.g.height / 16,
            frames: job.frames,
            steps: total_steps,
            total_blocks: 50,
            quant: "INT4".into(),
            gpu_name,
            arch,
            vram_budget_bytes: job.opt.vram.unwrap_or(0),
            is_spark: false,
            term_cols: 0,
            term_rows: 0,
            compute_branches: if job.opt.cfg > 1.0 { 2 } else { 1 },
            compute_estimate: job.step_cache == StepCache::Off,
        }))
    } else {
        None
    };
    eprintln!(
        "H3 {} {}x{} frames={} padded={} seed={} {} steps={} shift={}/{} CFG={}",
        job.pictures.name(),
        job.g.width,
        job.g.height,
        job.frames,
        job.g.frames,
        job.opt.seed,
        adapter.as_ref().map_or("euler", |a| a.recipe().sampler()),
        job.opt.steps,
        job.opt.shift[0],
        job.opt.shift[1],
        job.opt.cfg
    );
    if let Some(filter) = job.crop_filter() {
        eprintln!("Video output filter {filter}");
    }
    if let Some(latent) = &job.latent {
        eprintln!(
            "Latent upscaler mode={} checkpoint={} base={}x{} target={}x{} steps={}",
            latent.spec.mode.as_str(),
            latent.checkpoint.display(),
            job.g.width,
            job.g.height,
            latent.target_g.width,
            latent.target_g.height,
            latent.total_steps
        );
    }
    let latent_request = job
        .latent
        .as_ref()
        .map(|latent| video_generation::LatentUpscaleRequest {
            checkpoint: &latent.checkpoint,
            spec: &latent.spec,
            explicit_knots: latent.explicit_knots.as_deref(),
            base_knots: &latent.base_knots,
        });
    let mut host = ram::HostCache::from_args(args, false)?;
    let source = VideoSource {
        dit: &dit,
        video_vae: &video_vae,
        audio_vae: audio_vae.as_deref(),
        tokenizer: &tokenizer,
    };
    let request = VideoRequest {
        grid: job.g,
        frames: job.frames,
        prompt: &job.prompt,
        negative: job.neg.as_deref(),
        sample: job.opt,
        execution,
        observation: if preview.wants_pixels() {
            Observation::Middle
        } else {
            Observation::Progress
        },
    };
    let te_path = te.clone();
    let dit_path = dit.as_path();
    let cache_dir = std::env::var_os("TELA_PROMPT_CACHE_DIR")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let mut cache_status = Vec::new();
    let status = &mut cache_status;
    // Preview rate and ETA refer to DiT steps. The outer clock also covers
    // allocation and preload, both already reported by the stage profile.
    let mut step_time = std::time::Duration::ZERO;
    let sampled = if let Some(prepared) = prepared_extend {
        video_generation::generate_extend(
            source,
            request,
            prepared.into_pictures(),
            move |st, prompt, lora| {
                encode_condition(
                    &te_path,
                    dit_path,
                    st,
                    prompt,
                    lora,
                    &mut host,
                    cache_dir.as_deref(),
                    status,
                )
            },
            |step, sigma, thumbnail, dt, _wall| {
                step_time += dt;
                preview.step(step, job.opt.steps, sigma, thumbnail, dt, step_time)
            },
        )?
    } else {
        let mut seen_plan = false;
        let on_event = |event: video_generation::ProgressEvent<'_>| match event {
            video_generation::ProgressEvent::Plan(info) => {
                if let Some(hud) = &hud {
                    if seen_plan {
                        hud.replan(HudPlan::from_info(info));
                    } else {
                        hud.plan(HudPlan::from_info(info));
                    }
                }
                seen_plan = true;
            }
            video_generation::ProgressEvent::Block {
                step,
                steps,
                block,
                blocks,
            } => {
                if let Some(hud) = &hud {
                    hud.block_submitted(step, steps, block, blocks);
                }
            }
            video_generation::ProgressEvent::Step(step) => {
                preview.set_grid(step.latent_w * 16, step.latent_h * 16);
                if let Some(hud) = &hud {
                    hud.stage(
                        step.latent_w * 16,
                        step.latent_h * 16,
                        step.latent_w,
                        step.latent_h,
                    );
                    hud.step_done(
                        step.step,
                        step.steps,
                        step.sigma,
                        step.preview,
                        step.step_ms,
                    );
                    if preview.has_dir() {
                        preview.write_step_dir(step.step, step.preview);
                    }
                } else {
                    step_time += step.step_ms;
                    preview.step(
                        step.step,
                        step.steps,
                        step.sigma,
                        step.preview,
                        step.step_ms,
                        step_time,
                    );
                }
            }
            video_generation::ProgressEvent::SampleDone { sampling_time } => {
                if let Some(hud) = &hud {
                    hud.sample_done(sampling_time);
                }
            }
        };
        if let Some(latent) = latent_request {
            video_generation::generate_with_latent_upscaler_observed(
                source,
                request,
                pictures,
                adapter,
                latent,
                move |st, prompt, lora| {
                    encode_condition(
                        &te_path,
                        dit_path,
                        st,
                        prompt,
                        lora,
                        &mut host,
                        cache_dir.as_deref(),
                        status,
                    )
                },
                |_, _, _, _, _| {},
                on_event,
            )?
        } else {
            video_generation::generate_with_adapter_observed(
                source,
                request,
                pictures,
                adapter,
                move |st, prompt, lora| {
                    encode_condition(
                        &te_path,
                        dit_path,
                        st,
                        prompt,
                        lora,
                        &mut host,
                        cache_dir.as_deref(),
                        status,
                    )
                },
                |_, _, _, _, _| {},
                on_event,
            )?
        }
    };
    let mut profile = sampled.profile.clone();
    let sampling_time = sampled.sampling_time;
    let decode = Instant::now();
    let audio_time = sampled.audio_time;
    let audio = if let Some(samples) = sampled.audio() {
        let peak = samples.iter().fold(0f32, |v, x| v.max(x.abs()));
        eprintln!(
            "Audio 32000 Hz stereo samples={} peak={peak:.6} decode {audio_time:.2?}",
            samples.len() / 2
        );
        Some(audio_file(&job.out, samples)?)
    } else {
        None
    };
    let final_size = chained_prepared
        .as_ref()
        .map_or(job.output_size, |prepared| {
            (prepared.out_w(), prepared.out_h())
        });
    let mut stats = tela_hip::video_decode::DecodeStats::default();
    let mut chained_timing: Option<(std::time::Duration, std::time::Duration, u64, u64, u64)> =
        None;
    if let Some(prepared) = &chained_prepared {
        let (free_before, _) = tela_hip::vram_info();
        let raw = raw_frames_file(&job.out)?;
        let (out_w, out_h) = job.output_size;
        let (src_w, src_h) = (job.g.width, job.g.height);
        if out_w == 0 || out_h == 0 || out_w > src_w || out_h > src_h {
            return Err("chained upscaling generator output size is invalid".into());
        }
        let crop = (out_w, out_h) != (src_w, src_h);
        let mut emitted = 0usize;
        {
            let file = std::fs::File::create_new(&raw.0)?;
            let mut writer = std::io::BufWriter::new(file);
            let mut crop_buf = Vec::new();
            let stream_result = sampled.stream_profiled(|rgb| {
                if emitted >= job.frames || rgb.len() != src_w * src_h * 3 {
                    return Err("invalid generated RGB frame count or size".into());
                }
                emitted += 1;
                if crop {
                    crop_center_rgb(rgb, src_w, src_h, out_w, out_h, &mut crop_buf)?;
                    writer
                        .write_all(&crop_buf)
                        .map_err(|e| format!("chained raw frame handoff: {e}"))
                } else {
                    writer
                        .write_all(rgb)
                        .map_err(|e| format!("chained raw frame handoff: {e}"))
                }
            });
            stats = stream_result?;
            writer.flush()?;
        }
        if emitted != job.frames {
            return Err("incomplete generated video stream".into());
        }
        let decode_done = Instant::now();
        // Generation owns no persistent pipeline here; its DiT and VAE device
        // buffers are freed as they are dropped. Drop the remaining generator
        // mappings/host state explicitly and report the reclaimed VRAM before
        // the upscaler allocates its weights.
        drop(tokenizer);
        drop(audio_vae);
        drop(video_vae);
        drop(dit);
        drop(te);
        let (free_after, _) = tela_hip::vram_info();
        let freed_mib = free_after.saturating_sub(free_before) >> 20;
        eprintln!(
            "Chained upscaler deloaded base generator (release_vram): base_generator_deloaded=true upscaler_deload_base_mib={freed_mib} free_vram_mib={}",
            free_after >> 20
        );
        let upscale_start = Instant::now();
        let mut backend = super::video_upscale::HipChainedBackend { device };
        let stage = super::video_upscale::ChainedStageInput {
            raw_frames: &raw.0,
            audio_pcm: audio.as_ref().map(|temp| temp.0.as_path()),
            audio_rate: 32000,
            out: &job.out,
            ffmpeg: &job.ffmpeg,
            fps: "24/1",
            crf: job.crf,
            pix_fmt: &job.pix_fmt,
        };
        super::video_upscale::run_chained_stage(prepared, &stage, &mut backend)?;
        chained_timing = Some((
            decode_done.duration_since(decode),
            upscale_start.elapsed(),
            freed_mib,
            free_before,
            free_after,
        ));
        drop(raw);
    } else {
        encode_mp4(&job, audio.as_ref(), |emit| {
            stats = sampled.stream_profiled(emit)?;
            Ok(())
        })?;
    }
    if let Some(hud) = &mut hud {
        hud.finish_success();
    }
    if std::env::var("TELA_VIDEO_PROFILE").as_deref() == Ok("1") {
        profile["vae_tiles"] = serde_json::json!(stats.tiles);
        profile["vae_batches"] = serde_json::json!(stats.batches);
        profile["vae_batch_capacity"] = serde_json::json!(stats.capacity);
        profile["vae_tiles_ms"] = serde_json::json!(stats.tile_ms);
        profile["vae_setup_ms"] = serde_json::json!(stats.setup_ms);
        profile["prompt_cache"] = serde_json::json!(cache_status);
        profile["audio_decode_ms"] = serde_json::json!(audio_time.as_secs_f64() * 1e3);
        profile["video_decode_and_mux_ms"] =
            serde_json::json!(decode.elapsed().as_secs_f64() * 1e3);
        profile["total_ms"] = serde_json::json!(start.elapsed().as_secs_f64() * 1e3);
        profile["crf"] = serde_json::json!(job.crf);
        profile["pix_fmt"] = serde_json::json!(job.pix_fmt);
        profile["workflow"] = serde_json::json!(if job.extend.is_some() {
            "EXTEND"
        } else {
            job.pictures.name()
        });
        profile["size"] = serde_json::json!(final_size);
        profile["frames"] = serde_json::json!(job.frames);
        profile["padded_frames"] = serde_json::json!(job.final_grid().frames);
        profile["audio"] = serde_json::json!(job.audio);
        if let Some(report) = &extend_report {
            profile["extend_input"] = report.clone();
        }
        if let (
            Some(prepared),
            Some((decode_capture, upscale_encode, freed_mib, free_before, free_after)),
        ) = (&chained_prepared, chained_timing)
        {
            profile["generator_size"] = serde_json::json!(job.output_size);
            profile["chained"] = serde_json::json!({
                "upscaler": prepared.family_name(),
                "checkpoint": prepared.checkpoint().display().to_string(),
                "scale": prepared.scale(),
                "generator_size": [job.output_size.0, job.output_size.1],
                "output_size": [prepared.out_w(), prepared.out_h()],
                "frames": job.frames,
                "fps": 24,
                "audio": job.audio,
                "plan_peak_mib": prepared.peak_bytes() >> 20,
                "generator_deloaded": true,
                "deload_mode": "release_vram",
                "free_vram_before_mib": free_before >> 20,
                "free_vram_after_mib": free_after >> 20,
                "deloaded_mib": freed_mib,
                "sampling_ms": sampling_time.as_secs_f64() * 1e3,
                "decode_capture_ms": decode_capture.as_secs_f64() * 1e3,
                "upscale_encode_ms": upscale_encode.as_secs_f64() * 1e3,
            });
        }
        println!("TELA_VIDEO_PROFILE_V1 {profile}");
    }
    eprintln!(
        "Done {}x{} {} frames 24 fps decode {:.2?} total {:.2?}",
        final_size.0,
        final_size.1,
        job.frames,
        decode.elapsed() + audio_time,
        start.elapsed()
    );
    if let (Some(prepared), Some((decode_capture, upscale_encode, freed_mib, _, _))) =
        (&chained_prepared, chained_timing)
    {
        eprintln!(
            "Chained summary upscaler={} scale=x{} generator={}x{} output={}x{} frames={} sampling={:.2?} decode_capture={:.2?} deload_mib={} upscale_encode={:.2?} total={:.2?}",
            prepared.family_name(),
            prepared.scale(),
            job.output_size.0,
            job.output_size.1,
            prepared.out_w(),
            prepared.out_h(),
            job.frames,
            sampling_time,
            decode_capture,
            freed_mib,
            upscale_encode,
            start.elapsed()
        );
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn job(flags: &str) -> Result<Job> {
        parse(
            &format!("tela render --prompt cat --size 256x160 --frames 24 -o movie.mp4 {flags}")
                .split_whitespace()
                .map(str::to_owned)
                .collect::<Vec<_>>(),
        )
    }
    #[test]
    fn publishing_cannot_replace_a_later_file() -> Result<()> {
        let root = std::env::temp_dir().join(format!("tela-publish-{}", getrandom::u64().unwrap()));
        std::fs::create_dir(&root)?;
        let tmp = root.join("new.mp4");
        let out = root.join("已有.mp4");
        std::fs::write(&tmp, b"new")?;
        std::fs::write(&out, b"old")?;
        assert!(publish(&tmp, &out).is_err());
        assert_eq!(std::fs::read(&out)?, b"old");
        assert_eq!(std::fs::read(&tmp)?, b"new");
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
    #[test]
    #[ignore = "requires FFmpeg and ffprobe, no GPU or checkpoints"]
    fn streaming_mp4_and_interrupted_output() -> Result<()> {
        let root = std::env::temp_dir().join(format!("tela-mux-{}", getrandom::u64().unwrap()));
        std::fs::create_dir(&root)?;
        let mut j = job("--audio generate")?;
        j.out = root.join("test.mp4");
        let samples: Vec<_> = (0..64000)
            .map(|i| ((i / 2) as f32 * 0.1).sin() * 0.3)
            .collect();
        let audio = audio_file(&j.out, &samples)?;
        let mut frame = vec![0u8; j.g.width * j.g.height * 3];
        encode_mp4(&j, Some(&audio), |emit| {
            for i in 0..j.frames {
                frame.fill((10 * i) as u8);
                emit(&frame)?;
            }
            Ok(())
        })?;
        drop(audio);
        let report = Command::new("ffprobe")
            .args(["-v", "error", "-show_streams", "-of", "json"])
            .arg(&j.out)
            .output()?;
        assert!(report.status.success());
        let info: serde_json::Value = serde_json::from_slice(&report.stdout)?;
        let streams = info["streams"].as_array().unwrap();
        assert_eq!(streams.len(), 2);
        assert_eq!(streams[0]["codec_name"], "h264");
        assert_eq!(streams[0]["nb_frames"], "24");
        assert_eq!(streams[1]["codec_name"], "aac");
        assert_eq!(streams[1]["channels"], 2);
        assert_eq!(streams[1]["sample_rate"], "32000");
        for stream in streams {
            assert!((stream["duration"].as_str().unwrap().parse::<f64>()? - 1.).abs() < 0.002);
        }
        j.out = root.join("cancel.mp4");
        let failure = encode_mp4(&j, None, |emit| {
            emit(&frame)?;
            Err("decode cancelled".into())
        });
        assert_eq!(failure.unwrap_err().to_string(), "decode cancelled");
        assert!(!j.out.exists());
        assert!(encode_mp4(&j, None, |emit| {
            emit(&frame)?;
            Ok(())
        })
        .is_err());
        assert!(encode_mp4(&j, None, |emit| {
            emit(&[0])?;
            Ok(())
        })
        .is_err());
        assert_eq!(std::fs::read_dir(&root)?.count(), 1);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
    #[test]
    fn video_render_preview_modes_and_legacy_cli() -> Result<()> {
        for mode in ["on", "off", "auto", "ansi", "ascii"] {
            let args: Vec<String> = format!(
                "tela render --prompt cat --size 256x160 --frames 24 -o movie.mp4 --preview {mode}"
            )
            .split_whitespace()
            .map(str::to_owned)
            .collect();
            let j = parse(&args)?;
            let p = super::super::Preview::new(&args, j.g.width / 16, j.g.height / 16)?;
            match mode {
                "on" | "ansi" => assert!(p.wants_hud() && p.wants_pixels(), "{mode}"),
                "ascii" => assert!(!p.wants_hud() && p.wants_pixels(), "{mode}"),
                "off" => assert!(!p.wants_hud() && !p.wants_pixels(), "{mode}"),
                "auto" => {
                    if std::io::IsTerminal::is_terminal(&std::io::stderr()) {
                        assert!(p.wants_hud());
                    } else {
                        assert!(!p.wants_hud() && !p.wants_pixels());
                    }
                }
                _ => unreachable!(),
            }
        }
        let legacy = job("")?;
        assert_eq!(legacy.opt.steps, 25);
        let legacy_args: Vec<String> =
            "tela render --prompt cat --size 256x160 --frames 24 -o movie.mp4"
                .split_whitespace()
                .map(str::to_owned)
                .collect();
        assert!(super::super::Preview::new(&legacy_args, 16, 10).is_ok());
        let bad: Vec<String> =
            "tela render --prompt cat --size 256x160 --frames 24 -o movie.mp4 --preview bogus"
                .split_whitespace()
                .map(str::to_owned)
                .collect();
        let err = match parse(&bad) {
            Ok(_) => panic!("invalid preview mode accepted"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("--preview"), "{err}");
        Ok(())
    }

    #[test]
    fn video_720p_crop_is_centered() {
        for (size, filter, shape) in [
            ("1280x720", Some("crop=1280:720:0:8"), (1280, 736)),
            ("720x1280", Some("crop=720:1280:8:0"), (736, 1280)),
            ("1280x736", None, (1280, 736)),
        ] {
            let args = format!("tela render --prompt cat --size {size} --frames 72 -o movie.mp4");
            let j = parse(
                &args
                    .split_whitespace()
                    .map(str::to_owned)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            assert_eq!((j.g.width, j.g.height), shape);
            assert_eq!(j.crop_filter().as_deref(), filter);
            assert_eq!(j.g.target_rows(), 20484);
        }
        assert!(grid(1280, 718, 72).is_err());
        assert!(grid(1281, 720, 72).is_err());
    }
    #[test]
    fn conditioned_video_flags_and_model_routing() -> Result<()> {
        for (flags, mode) in [
            ("--first-frame a", "I2VA"),
            ("--last-frame z", "L2VA"),
            ("--last-frame z --first-frame a", "FL2VA"),
            ("--ref a --ref b:0.5mp", "Ref2VA"),
        ] {
            let j = job(flags)?;
            assert_eq!(j.pictures.name(), mode);
            assert_eq!(j.opt.steps, 25);
            assert_eq!(j.g.frames, 39);
        }
        Ok(())
    }
    #[test]
    #[ignore = "idle gfx1100, FL2VA + LightX2V + Qwen INT8. Only prompt conditioning, no sampling"]
    fn lightx_prompt_cache_replay() -> Result<()> {
        let path = |k| {
            std::env::var_os(k)
                .map(PathBuf::from)
                .ok_or("missing LightX2V fixture")
        };
        let dit_path = path("TELA_VIDEO_DIT")?;
        let te_path = path("TELA_TEXT_ENCODER")?;
        let file = path("TELA_VIDEO_LORA")?;
        let dit = tela_core::MappedSafeTensors::open(&dit_path)?;
        let model = video::VideoDit::inspect(&dit)?;
        let tokenizer = tela_core::tokenizer::BpeTokenizer::from_dir(path("TELA_TOKENIZER")?)?;
        let mut prompt = tela_core::reference::VisionPrompt::default();
        prompt.text(&tokenizer.encode("A single orange tabby cat walks steadily from left to right across a garden path, full body, natural gait, steady camera, soft outdoor ambience."));
        assert_eq!(prompt.ids.len(), 32);
        tela_hip::select_device(0)?;
        if tela_hip::vram_info().0 < 8u64 << 30 {
            return Err("insufficient idle VRAM".into());
        }
        let dir = std::env::temp_dir().join(format!(
            "tela-lightx-{:016x}",
            getrandom::u64().map_err(|_| "missing nonce")?
        ));
        std::fs::create_dir(&dir)?;
        struct CacheDir(PathBuf);
        impl Drop for CacheDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = CacheDir(dir.clone());
        let run = |hit: bool| -> Result<_> {
            let mut ram = ram::HostCache::from_args(&["--ram-budget".into(), "0".into()], false)?;
            let lora = tela_hip::video_lora::Adapter::open(&file, 1.)?;
            assert_eq!(lora.recipe(), Recipe::LightX2V);
            lora.check_base(&dit_path, &dit, &model)?;
            let mut status = vec![];
            let start = Instant::now();
            let text = encode_condition(
                &te_path,
                &dit_path,
                &dit,
                &prompt,
                Some(&lora),
                &mut ram,
                Some(&dir),
                &mut status,
            )?;
            let elapsed = start.elapsed().as_secs_f64() * 1000.;
            assert_eq!(
                status,
                if hit {
                    ["adapter-hit"]
                } else {
                    ["adapter-miss"]
                }
            );
            assert_eq!(ram.read_bytes, if hit { 0 } else { 24_379_392_000 });
            assert_eq!(text.len(), 32 * 5376);
            assert!(text.iter().all(|x| x.is_finite()) && text.iter().any(|&x| x != 0.));
            Ok((text, elapsed, ram.read_bytes))
        };
        let (expected, miss, read) = run(false)?;
        let (actual, hit, hit_read) = run(true)?;
        assert!(actual
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        eprintln!("TPES_LIGHTX_CONDITION tokens=32 values={} miss_ms={miss:.3} hit_ms={hit:.3} miss_projection_bytes={read} hit_projection_bytes={hit_read} exact=true",actual.len());
        Ok(())
    }

    #[test]
    fn lightx_video_recipe_has_its_own_euler_contract() {
        for name in tela_hip::video_lora::LIGHTX_NAMES {
            assert_eq!(
                lora_spec(&format!(r"C:\models\loras\{name}:0.75:branch"))
                    .unwrap()
                    .unwrap()
                    .1,
                0.75
            );
            if env!("TELA_COMPILED_ARCH") == "gfx1100" {
                let j = job(&format!("--lora {name}:1.0:branch")).unwrap();
                assert_eq!(j.opt.steps, 8);
                assert_eq!(j.opt.shift, [6., 3.]);
                assert_eq!(j.step_cache, StepCache::Off);
                assert!(job(&format!("--lora {name} --first-frame a --last-frame b")).is_ok());
            }
            for bad in [
                "--step-cache tea",
                "--steps 25",
                "--shift 12/3",
                "--ref image.png",
                "--cfg 2 --prompt-neg blur",
                "--lora none",
            ] {
                assert!(job(&format!("--lora {name} {bad}")).is_err());
            }
            for tail in [":0:branch", ":inf:branch", ":1:fold", ":1:ref", ":NaN"] {
                assert!(lora_spec(&format!("{name}{tail}")).is_err());
            }
        }
        assert!(lora_spec("minimax_h3_turbo_4STEPS_comfyui.safetensors").is_err());
    }

    #[test]
    fn pika_is_a_distinct_ref2va_lcm_recipe() {
        let name = tela_hip::video_lora::PIKA_NAME;
        let knots = "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0";
        let flags = format!("--ref a.png --lora {name}:1:branch");
        if env!("TELA_COMPILED_ARCH") == "gfx1100" {
            for extra in [
                String::new(),
                "--sampler lcm --steps 6".into(),
                format!("--sampler lcm --knots {knots}"),
            ] {
                let j = job(&format!("{flags} {extra}")).unwrap();
                assert_eq!(j.opt.steps, 6);
                assert_eq!(j.opt.shift, [12., 3.]);
                assert_eq!(j.step_cache, StepCache::Off);
            }
        }
        for bad in [
            "--shift 6/3",
            "--sampler euler",
            "--steps 8",
            "--step-cache tea",
            "--cfg 2 --prompt-neg fog",
            "--knots 1,0.5,0",
            "--checkpoint minimax-h3-fl2va-int4.safetensors",
        ] {
            assert!(job(&format!("{flags} {bad}")).is_err());
        }
        assert!(job(&format!("{flags} --steps 6 --knots {knots}")).is_err());
        assert!(job(&format!("--lora {name}")).is_err());
        assert!(job(&format!("--lora {name} --first-frame a.png")).is_err());
        assert!(job("--sampler lcm --ref a.png").is_err());
        assert!(job(&format!("--knots {knots}")).is_err());
    }

    #[test]
    fn tea_cli_is_explicit_and_checks_thresholds() {
        assert_eq!(
            job("--step-cache taylor --step-cache-alpha -0.3 --step-cache-thresh 0.25")
                .unwrap()
                .step_cache,
            StepCache::Taylor {
                alpha: -0.3,
                threshold: 0.25
            }
        );
        assert!(job(&format!(
            "--step-cache taylor --lora {}",
            tela_hip::video_lora::LIGHTX_NAMES[0]
        ))
        .is_err());
        assert_eq!(job("").unwrap().step_cache, StepCache::Off);
        assert_eq!(job("--step-cache off").unwrap().step_cache, StepCache::Off);
        assert_eq!(
            job("--step-cache tea").unwrap().step_cache,
            StepCache::Tea(0.22)
        );
        assert_eq!(
            job("--step-cache tea --step-cache-thresh 0.15 --ref a.png")
                .unwrap()
                .step_cache,
            StepCache::Tea(0.15)
        );
        for flags in [
            "--step-cache tea --step-cache-thresh NaN",
            "--step-cache tea --step-cache-thresh inf",
            "--step-cache tea --step-cache-thresh 0",
            "--step-cache-thresh 0.3",
            "--step-cache tea --step-cache off",
            "--step-cache reuse+tea",
            "--step-cache taylor --step-cache-alpha 2.001",
            "--step-cache taylor --step-cache-alpha -1.1",
            "--step-cache taylor --step-cache-alpha NaN",
            "--step-cache tea --step-cache-alpha 0",
            "--step-cache-alpha 1",
        ] {
            assert!(job(flags).is_err(), "{flags}");
        }
    }
    #[test]
    fn named_video_presets_validate_the_whole_request() -> Result<()> {
        let czx = job("--video-preset czx15")?;
        assert_eq!(czx.opt.steps, 15);
        assert_eq!(czx.opt.shift, [12., 3.]);
        assert_eq!(job("--steps 15")?.preset, Preset::Default);
        let file = tela_hip::video_lora::LIGHTX_NAMES[0];
        let fast = format!("--video-preset lightx-fast --lora {file}");
        if env!("TELA_COMPILED_ARCH") == "gfx1100" {
            let j = job(&fast)?;
            assert_eq!(j.opt.attention, VideoAttention::KitchenSolTiled);
            assert_eq!(j.opt.steps, 8);
        } else {
            let err = job(&fast).err().unwrap().to_string();
            assert!(err.contains("fast H3 presets require gfx1100"), "{err}");
        }
        for bad in [
            "--steps 8",
            "--shift 6/3",
            "--step-cache tea",
            "--ref a.png",
            "--checkpoint ref2va.safetensors",
            "--sampler lcm",
        ] {
            assert!(job(&format!("--video-preset czx15 {bad}")).is_err());
        }
        assert!(job("--video-preset lightx-fast").is_err());
        assert!(job(&format!("{fast} --quant attn=bf16")).is_err());
        assert!(job(&format!("--video-preset czx15 --lora {file}")).is_err());
        Ok(())
    }
    #[test]
    fn fast_pika_and_czx_keep_their_schedules_and_roles() -> Result<()> {
        let pika = tela_hip::video_lora::PIKA_NAME;
        let light = tela_hip::video_lora::LIGHTX_NAMES[0];
        let p = format!("--video-preset pika-fast --ref a.png --lora {pika}:1:branch");
        let c = "--video-preset czx15-fast";
        if env!("TELA_COMPILED_ARCH") != "gfx1100" {
            assert!(job(&p).is_err());
            assert!(job(c).is_err());
            return Ok(());
        }
        for (flags, preset, steps, knots) in [
            (&*p, Preset::PikaFast, 6, video::PIKA_KNOTS.as_slice()),
            (c, Preset::CzxFast, 15, video::CZX_KNOTS.as_slice()),
        ] {
            let grid = knots
                .iter()
                .map(f32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            for extra in [
                String::new(),
                format!("--steps {steps}"),
                format!("--knots {grid}"),
                "--quant attn=ck-sol-tiled".to_string(),
            ] {
                let j = job(&format!("{flags} {extra}"))?;
                assert_eq!(j.preset, preset);
                assert_eq!(j.opt.steps, steps);
                assert_eq!(j.opt.cfg, 1.);
                assert_eq!(j.opt.shift, [12., 3.]);
                assert_eq!(j.opt.attention, VideoAttention::KitchenSolTiled);
                let execution = preset.execution(j.step_cache)?;
                assert!(execution.is_accelerated());
                assert_eq!(execution.vae_attention_name(), "ck-int8");
            }
            for extra in [
                "--quant attn=bf16",
                "--shift 6/3",
                "--steps 8",
                "--step-cache tea",
                "--step-cache taylor",
                "--cfg 2 --prompt-neg x",
                "--knots 1,0",
            ] {
                assert!(job(&format!("{flags} {extra}")).is_err(), "{extra}");
            }
            assert!(job(&format!("{flags} --steps {steps} --knots {grid}")).is_err());
        }
        assert!(job(&format!("{c} --first-frame x --last-frame y")).is_ok());
        for flags in [
            format!("{c} --ref x"),
            format!("{c} --lora {light}"),
            format!("{c} --checkpoint ref2va.safetensors"),
            format!("{p} --checkpoint fl2va.safetensors"),
            format!("--video-preset pika-fast --lora {pika}"),
            format!("--video-preset pika-fast --ref x --lora {light}"),
            format!("--video-preset lightx-fast --ref x --lora {pika}"),
            format!("{p} --sampler euler"),
            format!("{c} --sampler lcm"),
        ] {
            assert!(job(&flags).is_err(), "{flags}");
        }
        Ok(())
    }
    #[test]
    fn video_plan_defaults_and_rejections() {
        let j = job("--audio none").unwrap();
        assert!(!j.audio);
        assert!(job("--audio generate").unwrap().audio);
        assert_eq!(j.frames, 24);
        assert_eq!(j.g.frames, 39);
        assert_eq!(j.opt.steps, 25);
        assert_eq!(j.opt.attention, default_attention());
        assert_eq!(
            job("--quant attn=bf16").unwrap().opt.attention,
            VideoAttention::Bf16
        );
        assert_eq!(
            job("--quant attn=bf16-wmma").unwrap().opt.attention,
            VideoAttention::Bf16Wmma
        );
        assert_eq!(
            job("--quant text=int8 --quant attn=int8")
                .unwrap()
                .opt
                .attention,
            VideoAttention::Int8
        );
        assert!(job("--quant attn=int8 --quant attn=bf16").is_err());
        assert!(job("--quant attn=fp8").is_err());
        for mode in ["ck-sol", "ck-int8", "ck-int8-tiled", "ck-sol-tiled"] {
            let j = job(&format!("--quant attn={mode}"));
            if env!("TELA_COMPILED_ARCH") == "gfx1100" {
                let j = j.unwrap();
                assert_eq!(j.opt.attention.name(), mode);
                assert_eq!(j.opt.steps, 25);
            } else {
                assert!(j.is_err());
            }
        }
        assert_eq!(j.opt.shift, [6., 3.]);
        for flags in [
            "--audio forced",
            "--crf 52",
            "--ref a.png --first-frame x",
            "--first-frame a --first-frame b",
            "--first-frame a --checkpoint ref2va.safetensors",
            "--ref x --checkpoint fl2va.safetensors",
            "--ref a --ref b --ref c --ref d --ref e --ref f --ref g --ref h --ref i --ref j",
            "--steps 0",
            "--shift 6/0",
            "--lora p",
            "--cfg 2",
            "--upscaler x",
            "--sampler lcm",
        ] {
            assert!(job(flags).is_err(), "{flags}");
        }
        assert!(job("--seed 42 --cfg 2.5 --prompt-neg blur").is_ok());
    }
    #[test]
    fn extend_parse_and_conflicts_preserve_existing_render() -> Result<()> {
        let base = [
            "tela",
            "render",
            "--prompt",
            "cat",
            "--size",
            "256x160",
            "--frames",
            "24",
            "--audio",
            "none",
            "-o",
            "movie.mp4",
        ];
        let with = |flex: &[&str]| -> Result<Job> {
            let mut args: Vec<String> = base.iter().map(|s| (*s).to_owned()).collect();
            args.extend(flex.iter().map(|s| (*s).to_owned()));
            parse(&args)
        };
        let j = with(&["--extend", "前续 clip:take 1.mp4:22:at=-6:no-audio"])?;
        let spec = j.extend.as_ref().ok_or("missing parsed extend")?;
        assert_eq!(spec.path, "前续 clip:take 1.mp4");
        assert_eq!(spec.frames, 22);
        assert_eq!(spec.at, Some(-6));
        assert!(spec.no_audio);
        assert_eq!(j.frames, 24);
        assert_eq!(j.g.frames, 39);
        // Existing workflows still parse unchanged.
        let plain = with(&[])?;
        assert!(plain.extend.is_none());
        assert_eq!(plain.pictures.name(), "T2V");
        for bad in [
            vec!["--extend", "clip.mp4:soft"],
            vec!["--extend", "clip.mp4:at=bad"],
            vec!["--extend", "clip.mp4:22", "--first-frame", "a.png"],
            vec!["--extend", "clip.mp4:22", "--last-frame", "a.png"],
            vec!["--extend", "clip.mp4:22", "--ref", "a.png"],
            vec!["--extend", "clip.mp4:22", "--video-preset", "czx15"],
            vec!["--extend", "clip.mp4:22", "--step-cache", "tea"],
            vec!["--extend", "clip.mp4:22", "--dub", "other.mp4"],
        ] {
            assert!(with(&bad).is_err(), "{bad:?}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires idle gfx1100, H3 checkpoints, FFmpeg and TELA_EXTEND_INPUT; device acceptance only"]
    fn extend_gfx1100_acceptance() -> Result<()> {
        let required = |key: &str| -> Result<String> {
            std::env::var(key).map_err(|_| format!("missing {key}").into())
        };
        let input = required("TELA_EXTEND_INPUT")?;
        let models = required("TELA_MODELS")?;
        let tokenizer = required("TELA_TOKENIZER")?;
        let out = std::env::temp_dir().join(format!(
            "tela-extend-device-{:016x}.mp4",
            getrandom::u64().map_err(|_| "missing nonce")?
        ));
        let _ = std::fs::remove_file(&out);
        let spec = format!("{input}:22:at=0");
        let args = vec![
            "tela".to_owned(),
            "render".to_owned(),
            "--models".to_owned(),
            models,
            "--tokenizer".to_owned(),
            tokenizer,
            "--extend".to_owned(),
            spec,
            "--prompt".to_owned(),
            "Continue the clip with consistent motion, camera and ambience.".to_owned(),
            "--size".to_owned(),
            std::env::var("TELA_EXTEND_SIZE").unwrap_or_else(|_| "256x160".to_owned()),
            "--frames".to_owned(),
            std::env::var("TELA_EXTEND_FRAMES").unwrap_or_else(|_| "24".to_owned()),
            "--steps".to_owned(),
            "2".to_owned(),
            "--seed".to_owned(),
            "12345".to_owned(),
            "-o".to_owned(),
            out.to_string_lossy().into_owned(),
        ];
        let job = parse(&args)?;
        let result = run(&args);
        let probe = if result.is_ok() {
            let ffprobe = super::super::video_extend::ffprobe_path(&args, Path::new("ffmpeg"));
            let output = Command::new(ffprobe)
                .args([
                    "-v",
                    "error",
                    "-count_frames",
                    "-show_entries",
                    "stream=codec_type,codec_name,width,height,nb_read_frames,avg_frame_rate,sample_rate,channels",
                    "-of",
                    "json",
                ])
                .arg(&out)
                .output()?;
            if !output.status.success() {
                Err("device acceptance output probe failed".into())
            } else {
                let info: serde_json::Value = serde_json::from_slice(&output.stdout)?;
                let streams = info["streams"]
                    .as_array()
                    .ok_or("missing device acceptance streams")?;
                let video = streams
                    .iter()
                    .find(|s| s["codec_type"] == "video")
                    .ok_or("missing device acceptance video")?;
                let frames = video["nb_read_frames"]
                    .as_str()
                    .and_then(|v| v.parse::<usize>().ok());
                if video["codec_name"] != "h264"
                    || video["width"] != job.output_size.0
                    || video["height"] != job.output_size.1
                    || video["avg_frame_rate"] != "24/1"
                    || frames != Some(job.frames)
                {
                    Err("device acceptance video failed format or frame checks".into())
                } else if job.audio
                    && !streams.iter().any(|s| {
                        s["codec_type"] == "audio"
                            && s["codec_name"] == "aac"
                            && s["sample_rate"] == "32000"
                            && s["channels"] == 2
                    })
                {
                    Err("device acceptance audio failed format checks".into())
                } else {
                    Ok(())
                }
            }
        } else {
            Ok(())
        };
        let _ = std::fs::remove_file(&out);
        result?;
        probe
    }
    #[test]
    #[ignore = "requires FFmpeg and ffprobe, no GPU or checkpoints"]
    fn extend_cpu_synthetic_preflight_and_mp4_delivery() -> Result<()> {
        let (ffmpeg, ffprobe) = super::super::video_extend::test_ffmpeg()?;
        let root = std::env::temp_dir().join(format!("tela-ext-out-{}", getrandom::u64().unwrap()));
        std::fs::create_dir(&root)?;
        let prefix = root.join("前续 clip:take 1.mp4");
        let status = Command::new(&ffmpeg)
            .args([
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=96x64:rate=24:duration=1.25",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=1.25",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
            ])
            .arg(&prefix)
            .status()?;
        assert!(status.success());
        let out = root.join("续写 输出.mp4");
        let extend = format!("{}:22:at=-6", prefix.display());
        let args: Vec<String> = vec![
            "tela".into(),
            "render".into(),
            "--prompt".into(),
            "cat".into(),
            "--size".into(),
            "96x64".into(),
            "--frames".into(),
            "24".into(),
            "--audio".into(),
            "generate".into(),
            "--ffmpeg".into(),
            ffmpeg.to_string_lossy().into_owned(),
            "--ffprobe".into(),
            ffprobe.to_string_lossy().into_owned(),
            "--extend".into(),
            extend,
            "-o".into(),
            out.to_string_lossy().into_owned(),
        ];
        let job = parse(&args)?;
        check_mux(&job.out, &job.ffmpeg, job.audio)?;
        let probe = super::super::video_extend::ffprobe_path(&args, &job.ffmpeg);
        let prepared =
            super::super::video_extend::prepare(&super::super::video_extend::PrepareInput {
                spec: job.extend.as_ref().unwrap(),
                grid: job.g,
                frames: job.frames,
                audio: job.audio,
                ffmpeg: &job.ffmpeg,
                ffprobe: &probe,
            })?;
        let timing = prepared.timing;
        assert_eq!(timing.prefix_frames(), 30);
        assert_eq!(timing.context_frames(), 22);
        assert_eq!(prepared.report["audio"]["context"], true);
        let samples = timing.delivery_audio_samples()?;
        // Synthetic generated continuation: distinct frames and audio for
        // the delivered boundary-oriented sample count.
        let generated: Vec<f32> = (0..samples * 2)
            .map(|i| ((i / 2) as f32 * 0.01).sin() * 0.2)
            .collect();
        let temp_audio = audio_file(&job.out, &generated)?;
        let mut frame = vec![0u8; job.g.width * job.g.height * 3];
        encode_mp4(&job, Some(&temp_audio), |emit| {
            for i in 0..job.frames {
                frame.fill((10 * i) as u8);
                emit(&frame)?;
            }
            Ok(())
        })?;
        drop(temp_audio);
        let report = Command::new(&ffprobe)
            .args([
                "-v",
                "error",
                "-count_frames",
                "-show_entries",
                "stream=codec_type,codec_name,width,height,sample_rate,channels,duration,nb_read_frames,avg_frame_rate",
                "-of",
                "json",
            ])
            .arg(&out)
            .output()?;
        assert!(report.status.success());
        assert!(report.stderr.is_empty());
        let info: serde_json::Value = serde_json::from_slice(&report.stdout)?;
        super::super::video_extend::verify_delivery(&info, timing, samples)?;
        // The prefix remains untouched and the delivered file has exactly
        // the requested frames and boundary sample count.
        assert_eq!(info["streams"][0]["nb_read_frames"].as_str(), Some("24"));
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    struct LatentModels(PathBuf);
    impl Drop for LatentModels {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn latent_models() -> LatentModels {
        let root = std::env::temp_dir().join(format!(
            "tela-lu-cli-{}-{}",
            std::process::id(),
            getrandom::u64().unwrap()
        ));
        let folder = root.join("latent_upscale_models");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("ckpt.safetensors"), b"stub").unwrap();
        LatentModels(root)
    }

    #[test]
    fn latent_upscaler_cli_modes_targets_schedules_and_conflicts() -> Result<()> {
        let models = latent_models();
        let root = models.0.display();
        let with_models = |flags: &str| format!("--models {root} {flags}");

        // Split mode: 6+2 steps, default 2x target and output size.
        let split = job(&with_models(
            "--latent-upscaler ckpt.safetensors:6+2 --steps 8",
        ))?;
        let lu = split.latent.as_ref().unwrap();
        assert_eq!(lu.spec.mode, LatentUpscaleMode::Split);
        assert_eq!(lu.spec.stage1_steps, 6);
        assert_eq!(lu.spec.stage2_steps, 2);
        assert_eq!(lu.total_steps, 8);
        assert_eq!((lu.target_g.width, lu.target_g.height), (512, 320));
        assert_eq!(split.output_size, (512, 320));
        assert_eq!(
            (split.final_grid().width, split.final_grid().height),
            (512, 320)
        );
        assert!(split.crop_filter().is_none());
        assert!(lu.explicit_knots.is_none());
        assert!(lu.base_knots.is_empty());

        // Split explicit sigma override.
        let explicit_sigma = job(&with_models(
            "--latent-upscaler ckpt.safetensors:6+2:split=0.01 --steps 8",
        ))?;
        let lu = explicit_sigma.latent.as_ref().unwrap();
        assert!((lu.spec.split_sigma - 0.01).abs() < 1e-6);
        assert_eq!(lu.total_steps, 8);
        assert!(job(&with_models(
            "--latent-upscaler ckpt.safetensors:6+2:split=0.99 --steps 8"
        ))
        .is_err());

        // Split step count must match S1+S2.
        for (flags, needle) in [
            (
                "--latent-upscaler ckpt.safetensors:6+2 --steps 7",
                "--steps 7 does not match 6+2=8",
            ),
            (
                "--latent-upscaler ckpt.safetensors:6+2",
                "does not match 6+2=8",
            ),
        ] {
            let err = job(&with_models(flags)).err().unwrap().to_string();
            assert!(err.contains(needle), "{flags}: {err}");
        }

        // Split with explicit knots: the list length supplies the step count.
        let knots = job(&with_models(
            "--latent-upscaler ckpt.safetensors:2+1 --knots 1,0.8,0.4,0",
        ))?;
        let lu = knots.latent.as_ref().unwrap();
        assert_eq!(lu.spec.mode, LatentUpscaleMode::Split);
        assert_eq!(lu.total_steps, 3);
        assert_eq!(
            lu.explicit_knots.as_deref(),
            Some(&[1.0, 0.8, 0.4, 0.0][..])
        );
        assert!(lu.base_knots.is_empty());
        let err = job(&with_models(
            "--latent-upscaler ckpt.safetensors:2+1 --knots 1,0.9,0",
        ))
        .err()
        .unwrap()
        .to_string();
        assert!(
            err.contains("explicit --knots has 2 steps, expected 2+1=3"),
            "{err}"
        );

        // Refine mode: full base ladder plus a denoise ladder over the upscaled latent.
        let refine = job(&with_models(
            "--latent-upscaler ckpt.safetensors:denoise=0.5 --steps 4",
        ))?;
        let lu = refine.latent.as_ref().unwrap();
        assert_eq!(lu.spec.mode, LatentUpscaleMode::Refine);
        assert_eq!(lu.base_knots.len(), 5);
        assert_eq!(lu.total_steps, 8);
        assert_eq!((lu.target_g.width, lu.target_g.height), (512, 320));
        assert_eq!(refine.output_size, (512, 320));
        let refine_size = job(&with_models(
            "--latent-upscaler ckpt.safetensors:denoise=0.5:size=320x192 --steps 4",
        ))?;
        let lu = refine_size.latent.as_ref().unwrap();
        assert_eq!((lu.target_g.width, lu.target_g.height), (320, 192));
        assert_eq!(refine_size.output_size, (320, 192));
        let refine_scale = job(&with_models(
            "--latent-upscaler ckpt.safetensors:denoise=0.5:x1.5 --steps 4",
        ))?;
        let lu = refine_scale.latent.as_ref().unwrap();
        assert_eq!((lu.target_g.width, lu.target_g.height), (384, 256));
        assert_eq!(refine_scale.output_size, (384, 256));

        // Upscale-only: sample fully, then upscale without a second stage.
        let upscale_only = job(&with_models("--latent-upscaler ckpt.safetensors"))?;
        let lu = upscale_only.latent.as_ref().unwrap();
        assert_eq!(lu.spec.mode, LatentUpscaleMode::UpscaleOnly);
        assert_eq!(lu.base_knots.len(), 26);
        assert_eq!(lu.total_steps, 25);
        assert_eq!((lu.target_g.width, lu.target_g.height), (512, 320));
        let explicit = job(&with_models(
            "--latent-upscaler ckpt.safetensors:size=640x384 --steps 5",
        ))?;
        let lu = explicit.latent.as_ref().unwrap();
        assert_eq!((lu.target_g.width, lu.target_g.height), (640, 384));
        assert_eq!(explicit.output_size, (640, 384));
        assert_eq!(lu.total_steps, 5);

        // off/none preserve the ordinary route and the 720p delivery crop.
        for value in ["off", "none"] {
            let plain = job(&format!("--latent-upscaler {value}"))?;
            assert!(plain.latent.is_none());
            assert_eq!(plain.output_size, (256, 160));
            assert!(plain.crop_filter().is_none());
        }
        let legacy_720: Vec<String> =
            "tela render --prompt cat --size 1280x720 --frames 24 -o movie.mp4"
                .split_whitespace()
                .map(str::to_owned)
                .collect();
        let legacy_720 = parse(&legacy_720)?;
        assert_eq!((legacy_720.g.width, legacy_720.g.height), (1280, 736));
        assert_eq!(legacy_720.output_size, (1280, 720));
        assert_eq!(
            legacy_720.crop_filter().as_deref(),
            Some("crop=1280:720:0:8")
        );
        let latent_720: Vec<String> = format!(
            "tela render --prompt cat --size 1280x720 --frames 24 -o movie.mp4 --models {root} --latent-upscaler ckpt.safetensors"
        )
        .split_whitespace()
        .map(str::to_owned)
        .collect();
        let latent_720 = parse(&latent_720)?;
        let lu = latent_720.latent.as_ref().unwrap();
        assert_eq!((lu.target_g.width, lu.target_g.height), (2560, 1472));
        assert_eq!(latent_720.output_size, (2560, 1472));
        assert!(latent_720.crop_filter().is_none());

        // Checkpoint resolution and target bounds fail before model loading.
        let err = job(&format!(
            "--models {root} --latent-upscaler missing.safetensors"
        ))
        .err()
        .unwrap()
        .to_string();
        assert!(err.contains("checkpoint not found"), "{err}");
        let err = job(&with_models(
            "--latent-upscaler ckpt.safetensors:size=32x64",
        ))
        .err()
        .unwrap()
        .to_string();
        assert!(err.contains("target size 32x64"), "{err}");

        // Modifier conflicts.
        for (flags, needle) in [
            (
                "--latent-upscaler ckpt.safetensors --extend clip.mp4",
                "cannot be combined with --extend",
            ),
            (
                "--latent-upscaler ckpt.safetensors --step-cache tea",
                "requires --step-cache off",
            ),
            (
                "--latent-upscaler ckpt.safetensors --knots 1,0.5,0 --steps 2",
                "--knots cannot be combined with --steps",
            ),
            (
                "--latent-upscaler ckpt.safetensors --knots 1",
                "knots needs at least 2 sigmas",
            ),
        ] {
            let err = job(&with_models(flags)).err().unwrap().to_string();
            assert!(err.contains(needle), "{flags}: {err}");
        }
        let pika = format!(
            "--ref a.png --lora {}:1:branch --latent-upscaler ckpt.safetensors",
            tela_hip::video_lora::PIKA_NAME
        );
        let err = job(&with_models(&pika)).err().unwrap().to_string();
        let expected = if env!("TELA_COMPILED_ARCH") == "gfx1100" {
            "does not support Pika LCM sampling"
        } else {
            "video BF16 branch requires gfx1100"
        };
        assert!(err.contains(expected), "{err}");
        Ok(())
    }

    #[test]
    fn chained_upscaler_cli_matrix_conflicts_and_off_semantics() -> Result<()> {
        use super::super::video_upscale::ChainedUpscaler;
        use tela_core::video_upscale::relayvsr::QuantRequest;
        use tela_core::video_upscale::seedvr2::{ColorFixKind, WeightFormat};

        let relay = job("--upscaler relayvsr")?;
        match relay.upscaler.as_ref().unwrap() {
            ChainedUpscaler::Relay(o) => {
                assert_eq!(o.checkpoint, "relayvsr");
                assert_eq!(o.scale, None);
                assert_eq!(o.detail, 1.0);
                assert_eq!(o.interval, 15);
                assert_eq!(o.quant, QuantRequest::Auto);
                assert!(!o.explicit_model);
            }
            other => panic!("unexpected {other:?}"),
        }
        let relay_x4 = job(
            "--upscaler relayvsr-x4:detail=0.25:interval=7:seed=42:quant=bf16:vae=custom.safetensors",
        )?;
        match relay_x4.upscaler.as_ref().unwrap() {
            ChainedUpscaler::Relay(o) => {
                assert_eq!(o.checkpoint, "relayvsr-x4");
                assert_eq!(o.scale, Some(4));
                assert_eq!(o.detail, 0.25);
                assert_eq!(o.interval, 7);
                assert_eq!(o.seed, Some(42));
                assert_eq!(o.quant, QuantRequest::Bf16);
                assert_eq!(o.vae.as_deref(), Some("custom.safetensors"));
                assert!(!o.explicit_model);
            }
            other => panic!("unexpected {other:?}"),
        }
        for spec in [
            "relayvsr-x2",
            "relayvsr_x2",
            "relayvsr_x4",
            "relayvsr_x2_lightx2v_int8_convrot.safetensors",
            "relayvsr_x4_lightx2v_bf16.safetensors:x4",
            "/models/relayvsr_x2.safetensors:detail=0.5",
        ] {
            let j = job(&format!("--upscaler {spec}"))?;
            assert!(matches!(
                j.upscaler.as_ref().unwrap(),
                ChainedUpscaler::Relay(_)
            ));
        }
        let explicit = job("--upscaler relayvsr_x2_lightx2v_int8_convrot.safetensors")?;
        match explicit.upscaler.as_ref().unwrap() {
            ChainedUpscaler::Relay(o) => {
                assert!(o.explicit_model);
                assert_eq!(
                    o.checkpoint,
                    "relayvsr_x2_lightx2v_int8_convrot.safetensors"
                );
            }
            other => panic!("unexpected {other:?}"),
        }

        let seed = job("--upscaler seedvr2")?;
        match seed.upscaler.as_ref().unwrap() {
            ChainedUpscaler::SeedVr2(o) => {
                assert_eq!(o.checkpoint, "seedvr2");
                assert!(!o.explicit_model);
                assert_eq!(o.scale, 2.0);
                assert_eq!(o.color_fix, ColorFixKind::Lab);
                assert_eq!(o.batch_frames, 0);
                assert_eq!(o.temporal_overlap, 2);
                assert_eq!(o.tile_size, 0);
                assert_eq!(o.tile_overlap, 64);
                assert_eq!(o.noise_scale, 1.0);
                assert_eq!(o.quant, None);
            }
            other => panic!("unexpected {other:?}"),
        }
        for alias in ["seedvr2-3b", "seedvr2_3b", "seedvr2-3b:x2"] {
            let j = job(&format!("--upscaler {alias}"))?;
            assert!(matches!(
                j.upscaler.as_ref().unwrap(),
                ChainedUpscaler::SeedVr2(_)
            ));
        }
        let seed_mods = job(
            "--upscaler seedvr2-3b:x2:quant=int8:color-fix=wavelet:batch=5:overlap=3:tile=128:tile-overlap=16:noise=0.5:vae=custom.safetensors:seed=42",
        )?;
        match seed_mods.upscaler.as_ref().unwrap() {
            ChainedUpscaler::SeedVr2(o) => {
                assert_eq!(o.scale, 2.0);
                assert_eq!(o.quant, Some(WeightFormat::Int8));
                assert_eq!(o.color_fix, ColorFixKind::Wavelet);
                assert_eq!(o.batch_frames, 5);
                assert_eq!(o.temporal_overlap, 3);
                assert_eq!(o.tile_size, 128);
                assert_eq!(o.tile_overlap, 16);
                assert_eq!(o.noise_scale, 0.5);
                assert_eq!(o.vae.as_deref(), Some("custom.safetensors"));
                assert_eq!(o.seed, Some(42));
            }
            other => panic!("unexpected {other:?}"),
        }
        let seed_file = job("--upscaler seedvr2_3b_int8_convrot.safetensors")?;
        match seed_file.upscaler.as_ref().unwrap() {
            ChainedUpscaler::SeedVr2(o) => {
                assert!(o.explicit_model);
                assert_eq!(o.checkpoint, "seedvr2_3b_int8_convrot.safetensors");
            }
            other => panic!("unexpected {other:?}"),
        }

        // off/none disable chaining exactly like omitting --upscaler.
        for value in ["off", "none"] {
            let plain = job(&format!("--upscaler {value}"))?;
            assert!(plain.upscaler.is_none());
            assert_eq!(plain.output_size, (256, 160));
        }

        // Explicit rejections.
        let parse_line = |line: &str| -> Result<Job> {
            parse(
                &line
                    .split_whitespace()
                    .map(str::to_owned)
                    .collect::<Vec<_>>(),
            )
        };
        let err = parse_line(
            "tela render --prompt cat --size 256x160 --frames 24 --upscaler relayvsr -o out.png",
        )
        .err()
        .unwrap()
        .to_string();
        assert!(err.contains("video generation only"), "{err}");
        let err = parse_line(
            "tela render --prompt cat --size 256x160 --frames 1 --upscaler relayvsr -o out.mp4",
        )
        .err()
        .unwrap()
        .to_string();
        assert!(err.contains("frames > 1"), "{err}");
        for bad in [
            "--upscaler seedvr2-7b",
            "--upscaler seedvr2_7b",
            "--upscaler seedvr2-7b-sharp",
            "--upscaler /models/seedvr2_7b_sharp_fp16.safetensors:x2",
            "--upscaler relayvsr:x3",
            "--upscaler relayvsr-x1",
            "--upscaler seedvr2:x4",
            "--upscaler seedvr2:x1",
            "--upscaler relayvsr:color-fix=lab",
            "--upscaler seedvr2:detail=0.5",
            "--upscaler seedvr2:batch=2",
            "--upscaler relayvsr:quant=fp8",
            "--upscaler relayvsr --upscaler seedvr2",
            "--upscaler",
        ] {
            assert!(job(bad).is_err(), "{bad}");
        }
        let err = job("--upscaler seedvr2-7b").err().unwrap().to_string();
        assert!(err.contains("SeedVR2 7B"), "{err}");

        // Conflicts with latent upscaling and extend; off/none stay inert.
        let models = latent_models();
        let with_models = |flags: &str| job(&format!("--models {} {flags}", models.0.display()));
        let err = with_models("--latent-upscaler ckpt.safetensors --upscaler relayvsr")
            .err()
            .unwrap()
            .to_string();
        assert!(
            err.contains("cannot be combined with --latent-upscaler"),
            "{err}"
        );
        assert!(
            with_models("--latent-upscaler ckpt.safetensors --upscaler off")
                .unwrap()
                .latent
                .is_some()
        );
        assert!(with_models("--latent-upscaler off --upscaler relayvsr")
            .unwrap()
            .upscaler
            .is_some());
        let err = job("--extend clip.mp4:22 --upscaler relayvsr")
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("cannot be combined with --extend"), "{err}");
        assert!(job("--extend clip.mp4:22 --upscaler off")
            .unwrap()
            .extend
            .is_some());
        Ok(())
    }

    #[test]
    fn chained_center_crop_matches_delivered_raster() {
        let (sw, sh, ow, oh) = (8, 6, 8, 4);
        let mut src = vec![0u8; sw * sh * 3];
        for y in 0..sh {
            for x in 0..sw {
                let idx = (y * sw + x) * 3;
                src[idx] = y as u8;
                src[idx + 1] = x as u8;
                src[idx + 2] = 9;
            }
        }
        let mut dst = Vec::new();
        crop_center_rgb(&src, sw, sh, ow, oh, &mut dst).unwrap();
        assert_eq!(dst.len(), ow * oh * 3);
        for y in 0..oh {
            for x in 0..ow {
                let idx = (y * ow + x) * 3;
                assert_eq!(dst[idx], (y + 1) as u8);
                assert_eq!(dst[idx + 1], x as u8);
                assert_eq!(dst[idx + 2], 9);
            }
        }
        assert!(crop_center_rgb(&src, sw, sh, 9, 4, &mut dst).is_err());
        assert!(crop_center_rgb(&src, sw, sh, 8, 7, &mut dst).is_err());
    }
    fn parse_video_args(line: &str) -> Result<Job> {
        parse(
            &line
                .split_whitespace()
                .map(str::to_owned)
                .collect::<Vec<_>>(),
        )
    }
    #[test]
    fn refmod_render_parses_repeat_clear_and_paths_with_spaces() -> Result<()> {
        let j = job("--refmod hero:0.5:2 --refmod style")?;
        assert_eq!(j.pictures.refmods.len(), 2);
        assert_eq!(j.pictures.refmods[0].path, PathBuf::from("hero"));
        assert_eq!(j.pictures.refmods[0].strength, 0.5);
        assert_eq!(j.pictures.refmods[0].copies, 2);
        assert_eq!(j.pictures.refmods[1].path, PathBuf::from("style"));
        assert_eq!(j.pictures.refmods[1].strength, 1.0);
        assert_eq!(j.pictures.refmods[1].copies, 1);
        assert_eq!(j.pictures.role(), Some("ref2va"));
        assert_eq!(j.pictures.name(), "Ref2VA");
        // Paths with spaces and drive prefixes stay intact.
        let base = [
            "tela",
            "render",
            "--prompt",
            "cat",
            "--size",
            "256x160",
            "--frames",
            "24",
            "-o",
            "movie.mp4",
        ];
        let mut args: Vec<String> = base.iter().map(|s| (*s).to_owned()).collect();
        args.extend([
            "--refmod".into(),
            r"C:\models with space\hero ref.safetensors:0.25:3".into(),
        ]);
        let j = parse(&args)?;
        assert_eq!(
            j.pictures.refmods[0].path,
            PathBuf::from(r"C:\models with space\hero ref.safetensors")
        );
        assert_eq!(j.pictures.refmods[0].strength, 0.25);
        assert_eq!(j.pictures.refmods[0].copies, 3);
        // none/off clear earlier specs; later specs accumulate again.
        let j = job("--refmod a --refmod b:0.8 --refmod none --refmod c:1:4")?;
        assert_eq!(j.pictures.refmods.len(), 1);
        assert_eq!(j.pictures.refmods[0].path, PathBuf::from("c"));
        assert_eq!(j.pictures.refmods[0].copies, 4);
        for clear in ["off", "OFF", "none", "None"] {
            let j = job(&format!("--refmod a --refmod {clear}"))?;
            assert!(j.pictures.refmods.is_empty(), "{clear}");
            assert_eq!(j.pictures.role(), None);
        }
        // Shared parsing with --ref and keyframes.
        let j = job("--ref hero.png --refmod hero:1:1")?;
        assert_eq!(j.pictures.refs.len(), 1);
        assert_eq!(j.pictures.refmods.len(), 1);
        let j = job("--first-frame a.png --refmod hero")?;
        assert_eq!(j.pictures.role(), Some("fl2va"));
        assert_eq!(j.pictures.name(), "I2VA");
        let models = latent_models();
        let j = job(&format!(
            "--models {} --refmod hero --latent-upscaler ckpt.safetensors",
            models.0.display()
        ))?;
        assert_eq!(j.pictures.refmods.len(), 1);
        assert!(j.latent.is_some());
        // Invalid values and syntax fail readably.
        for bad in [
            "--refmod hero:1.5",
            "--refmod hero:-0.1",
            "--refmod hero:NaN",
            "--refmod hero:1:0",
            "--refmod hero:1:11",
            "--refmod hero:1:2:3",
            "--refmod hero:not-a-number",
            "--refmod",
        ] {
            let err = job(bad).err().expect("error").to_string();
            assert!(
                err.contains("missing value") || err.contains("refmod="),
                "{bad}: {err}"
            );
        }
        Ok(())
    }
    #[test]
    fn refmod_render_rejects_non_standard_routes_and_allows_standard() -> Result<()> {
        // Chained pixel upscaling and extend reject RefMods.
        let err = job("--refmod hero --upscaler relayvsr")
            .err()
            .unwrap()
            .to_string();
        assert!(
            err.contains("--refmod cannot be combined with chained --upscaler"),
            "{err}"
        );
        let err = job("--extend clip.mp4:22 --refmod hero")
            .err()
            .unwrap()
            .to_string();
        assert!(
            err.contains("--refmod cannot be combined with --extend"),
            "{err}"
        );
        let err = parse_video_args(
            "tela render --prompt cat --size 256x256 --frames 1 --refmod hero -o movie.mp4",
        )
        .err()
        .unwrap()
        .to_string();
        assert!(
            err.contains("--refmod requires video generation with --frames > 1"),
            "{err}"
        );
        // Without --refmod the existing routes and behavior are unchanged.
        let plain = job("")?;
        assert!(plain.pictures.refmods.is_empty());
        assert_eq!(plain.pictures.name(), "T2V");
        assert!(job("--upscaler relayvsr")?.upscaler.is_some());
        assert!(job("--extend clip.mp4:22")?.extend.is_some());
        assert!(job("--first-frame a.png --last-frame b.png")?
            .pictures
            .refmods
            .is_empty());
        Ok(())
    }
}
