//! Explicit Remake engine routes layered on the measured Swap workflow.
//! `remake.rs` keeps the original viggle_swap parser and render path intact;
//! this module owns the dedicated viggle_edit and ref2va routes.
use super::{
    edit, encode_prompt,
    progress::{
        video_hud::{self, HudConfig, RoutePreview, VideoHud},
        Mode,
    },
    ram::HostCache,
    session::Result,
    studio, video, BpeTokenizer, VisionPrompt,
};
use image::imageops::FilterType;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{hash_map::Entry, HashMap},
    io::Read,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};
use tela_core::{
    ref2va::{Ref2va, Ref2vaTiming},
    remake::{
        parse_pins, ForcedSchedule, Keyframe, Remake, RemakeEngine, SwapCondition, SwapTiming,
        EDIT_SCHEDULE, KEYFRAME_UNTIL_DEFAULT,
    },
    video_condition::Picture,
    video_encoder::Clip,
    MappedSafeTensors,
};
use tela_hip::{
    video_encode::Encoder,
    video_forward::VideoAttention,
    video_generation::{
        ref2va_prompt_rows, EditInput, EditModel, Ref2vaInput, Ref2vaModel, Ref2vaPictures,
        Ref2vaSheet,
    },
    video_lora::{Adapter, Recipe},
};

/// Read an explicit `--swap-engine` value while preserving pair parsing.
/// Absence selects the legacy viggle_swap path without touching it.
pub(super) fn engine(args: &[String]) -> Result<Option<RemakeEngine>> {
    let mut found = None;
    let mut i = 2;
    while i < args.len() {
        let key = args[i].as_str();
        let value = args
            .get(i + 1)
            .ok_or_else(|| format!("missing value for {key}"))?;
        if key == "--swap-engine" {
            if found.is_some() {
                return Err("duplicate --swap-engine".into());
            }
            found = Some(RemakeEngine::parse(value)?);
        }
        i += 2;
    }
    Ok(found)
}

/// Strip an explicit default `--swap-engine viggle_swap` pair so the
/// original parser sees exactly its legacy argument list.
pub(super) fn strip_default_engine(args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        if i >= 2 && args[i] == "--swap-engine" {
            i += 2;
            continue;
        }
        out.push(args[i].clone());
        i += 1;
    }
    out
}

#[derive(Debug)]
struct RouteOptions<'a> {
    engine: RemakeEngine,
    flags: HashMap<&'a str, &'a str>,
    refs: Vec<&'a str>,
}
impl<'a> RouteOptions<'a> {
    fn parse(args: &'a [String], engine: RemakeEngine) -> Result<Self> {
        if engine == RemakeEngine::ViggleSwap {
            return Err("internal error: viggle_swap uses the legacy options parser".into());
        }
        let mut flags = HashMap::new();
        let mut refs = Vec::new();
        let mut pairs = args[2..].chunks_exact(2);
        while let Some(pair) = pairs.next() {
            let key = pair[0].as_str();
            if pair.len() != 2 || pair[1].starts_with("--") || pair[1].trim().is_empty() {
                return Err(format!("missing value for {key}").into());
            }
            let value = pair[1].as_str();
            if key == "--swap-engine" {
                if value != engine.name() {
                    return Err(
                        format!("--swap-engine mismatch: expected {}", engine.name()).into(),
                    );
                }
                continue;
            }
            if key == "--ref" {
                refs.push(value);
                continue;
            }
            if key == "--refmod" {
                return Err(
                    "remake does not support --refmod yet; visual RefMods are available on standard FL2VA/Ref2VA generation only"
                        .into(),
                );
            }
            let allowed = match engine {
                RemakeEngine::ViggleEdit => matches!(
                    key,
                    "-o" | "--audio-vae"
                        | "--ffprobe"
                        | "--fit"
                        | "--stage"
                        | "--models"
                        | "--video-vae"
                        | "--guide"
                        | "--guide-mp"
                        | "--ffmpeg"
                        | "--size"
                        | "--frames"
                        | "--device"
                        | "--seed"
                        | "--checkpoint"
                        | "--prompt"
                        | "--text-encoder"
                        | "--tokenizer"
                        | "--quant"
                        | "--pins"
                        | "--keyframe-until"
                        | "--preview"
                ),
                RemakeEngine::Ref2va => matches!(
                    key,
                    "-o" | "--audio-vae"
                        | "--ffprobe"
                        | "--stage"
                        | "--models"
                        | "--video-vae"
                        | "--guide"
                        | "--guide-mp"
                        | "--ffmpeg"
                        | "--size"
                        | "--frames"
                        | "--device"
                        | "--seed"
                        | "--checkpoint"
                        | "--prompt"
                        | "--text-encoder"
                        | "--tokenizer"
                        | "--quant"
                        | "--lora"
                        | "--preview"
                ),
                RemakeEngine::ViggleSwap => false,
            };
            if !allowed {
                return Err(format!("unknown {} option {key}", engine.name()).into());
            }
            match flags.entry(key) {
                Entry::Vacant(e) => {
                    e.insert(value);
                }
                _ => return Err(format!("duplicate {key}").into()),
            }
        }
        if !args[2..].len().is_multiple_of(2) {
            return Err(format!("missing value for {}", args.last().unwrap()).into());
        }
        let opt = Self {
            engine,
            flags,
            refs,
        };
        let stage = opt.get("--stage", "render");
        match engine {
            RemakeEngine::ViggleEdit => {
                if stage == "timing" {
                    return Err(
                        "viggle_edit does not support --stage timing; timing is exclusive to viggle_swap"
                            .into(),
                    );
                }
                if !(1..=16).contains(&opt.refs.len())
                    || !matches!(stage, "render" | "check")
                    || !matches!(opt.get("--fit", "exact"), "exact" | "cover")
                {
                    return Err("viggle_edit needs 1..16 ordered --ref images, --fit exact|cover and --stage check|render".into());
                }
                if opt.flags.contains_key("--keyframe-until") {
                    parse_keyframe_until(opt.get("--keyframe-until", ""))?;
                }
            }
            RemakeEngine::Ref2va => {
                if stage == "timing" {
                    return Err(
                        "ref2va does not support --stage timing; timing is exclusive to viggle_swap"
                            .into(),
                    );
                }
                if !(1..=9).contains(&opt.refs.len()) || !matches!(stage, "render" | "check") {
                    return Err(
                        "ref2va needs 1..9 ordered --ref images and --stage check|render".into(),
                    );
                }
                opt.guide_mp()?;
                for spec in &opt.refs {
                    let (path, _) = ref2va_reference(spec, 1.)?;
                    if path.trim().is_empty() {
                        return Err("empty Ref2VA reference path".into());
                    }
                    if super::video_guide::is_video(path) {
                        return Err(
                            "Ref2VA --ref accepts full-reference images only; pass the driving video with --guide"
                                .into(),
                        );
                    }
                }
                if opt.flags.contains_key("--lora") {
                    opt.ref2va_lora()?;
                }
            }
            RemakeEngine::ViggleSwap => unreachable!(),
        }
        for key in ["--guide", "--size", "--frames", "--checkpoint", "--prompt"] {
            if !opt.flags.contains_key(key) {
                return Err(format!("missing {} {key}", engine.name()).into());
            }
        }
        if engine == RemakeEngine::Ref2va && !opt.flags.contains_key("--lora") {
            return Err(
                "missing ref2va --lora pika_h3_flex_ref2va_v1_bf16.safetensors[:strength][:branch]; base 25-step Ref2VA is not enabled"
                    .into(),
            );
        }
        engine.check_checkpoint(Path::new(opt.get("--checkpoint", "")))?;
        if !Path::new(opt.get("-o", ""))
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("mp4"))
        {
            return Err(format!("{} requires -o FILE.mp4", engine.name()).into());
        }
        Ok(opt)
    }
    fn get(&self, key: &str, default: &'a str) -> &'a str {
        self.flags.get(key).copied().unwrap_or(default)
    }
    fn preview_mode(&self) -> Result<Mode> {
        Ok(video_hud::mode_from_flag(
            self.flags.get("--preview").copied(),
        )?)
    }
    fn ffmpeg(&self) -> PathBuf {
        self.flags
            .get("--ffmpeg")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("TELA_FFMPEG").map(PathBuf::from))
            .unwrap_or_else(|| "ffmpeg".into())
    }
    fn attention(&self) -> Result<VideoAttention> {
        match self.get("--quant", "attn=bf16") {
            "attn=bf16" => Ok(VideoAttention::Bf16),
            "attn=bf16-wmma" => Ok(VideoAttention::Bf16Wmma),
            "attn=int8" => Ok(VideoAttention::Int8),
            "attn=ck-int8-tiled" if env!("TELA_COMPILED_ARCH") == "gfx1100" => {
                Ok(VideoAttention::KitchenInt8Tiled)
            }
            "attn=ck-int8-tiled" => {
                Err(format!("{} ck-int8-tiled requires gfx1100", self.engine.name()).into())
            }
            _ => Err(format!(
                "{} expects --quant attn=bf16|bf16-wmma|int8|ck-int8-tiled",
                self.engine.name()
            )
            .into()),
        }
    }
    fn guide_mp(&self) -> Result<f64> {
        let mp = match self.flags.get("--guide-mp") {
            Some(raw) => raw.parse::<f64>()?,
            None => 0.23,
        };
        if !mp.is_finite() || mp <= 0. {
            return Err("Ref2VA --guide-mp must be positive and finite".into());
        }
        Ok(mp)
    }
    fn ref2va_lora(&self) -> Result<(String, f32)> {
        let raw = self
            .flags
            .get("--lora")
            .copied()
            .ok_or("missing ref2va --lora pika_h3_flex_ref2va_v1_bf16.safetensors[:strength][:branch]; base 25-step Ref2VA is not enabled")?;
        let hint = "ref2va requires --lora pika_h3_flex_ref2va_v1_bf16.safetensors[:strength][:branch]; base 25-step Ref2VA is not enabled";
        if raw == "none" {
            return Err(hint.into());
        }
        let spec = video::lora_spec(raw).map_err(|e| format!("{hint}: {e}"))?;
        let Some((name, strength)) = spec else {
            return Err(hint.into());
        };
        let (recipe, _) = Recipe::identify(&name).map_err(|e| format!("{hint}: {e}"))?;
        if recipe != Recipe::Pika {
            return Err(hint.into());
        }
        Ok((name, strength))
    }
    fn plan(
        &self,
        g: tela_core::video::Geometry,
        text_rows: usize,
        pins: &[Option<usize>],
    ) -> Result<(Remake, Vec<Vec<u8>>, Vec<(usize, usize)>)> {
        let guide_mp = self
            .flags
            .get("--guide-mp")
            .map(|s| s.parse::<f64>())
            .transpose()?;
        let mut images = Vec::new();
        let mut dims = Vec::new();
        for file in &self.refs {
            let bytes = edit::read_image(file)?;
            let image = edit::decode_image(&bytes)?;
            dims.push((image.width() as usize, image.height() as usize));
            images.push(bytes);
        }
        let plan = Remake::plan_pinned(g, text_rows, guide_mp, &dims, pins)?;
        Ok((plan, images, dims))
    }
}

fn parse_keyframe_until(value: &str) -> Result<f32> {
    let v: f32 = value.parse()?;
    if !v.is_finite() || !(0. ..=1.).contains(&v) {
        return Err("--keyframe-until must be in [0, 1]".into());
    }
    Ok(v)
}

fn with_video_filter<T>(
    ffmpeg: &Path,
    path: &Path,
    frames: usize,
    filter: &str,
    read: impl FnOnce(&mut dyn Read) -> Result<T>,
) -> Result<T> {
    super::remake::with_video_filter(ffmpeg, path, frames, filter, read)
}

fn streams(probe: &Path, path: &Path, count: bool) -> Result<Value> {
    let mut cmd = Command::new(probe);
    cmd.args(["-v", "error", "-protocol_whitelist", "file,pipe"]);
    if count {
        cmd.arg("-count_frames");
    }
    let result = cmd
        .args([
            "-show_entries",
            "stream=codec_type,codec_name,width,height,sample_rate,channels,start_time,duration,nb_read_frames,avg_frame_rate:stream_tags=rotate:stream_side_data=rotation",
            "-of",
            "json",
        ])
        .arg(path.canonicalize()?)
        .stdin(Stdio::null())
        .output()?;
    if !result.status.success() || !result.stderr.is_empty() {
        return Err("ffprobe failed to read Remake media".into());
    }
    Ok(serde_json::from_slice(&result.stdout)?)
}

fn av(info: &Value) -> Result<(&Value, &Value)> {
    let streams = info["streams"].as_array().ok_or("missing media streams")?;
    let find = |kind: &str| streams.iter().find(|s| s["codec_type"] == kind);
    let v = find("video").ok_or("Remake requires a video stream")?;
    let a = find("audio").ok_or("Remake requires a soundtrack")?;
    let start = |s: &Value| {
        s["start_time"]
            .as_str()
            .and_then(|t| t.parse::<f64>().ok())
            .filter(|t| t.is_finite())
    };
    let delta =
        start(v).ok_or("missing video timestamp")? - start(a).ok_or("missing audio timestamp")?;
    if delta.abs() > 0.001 || !matches!(a["channels"].as_u64(), Some(1 | 2)) {
        return Err(
            "Remake requires synchronized mono or stereo audio (start offset <= 1 ms)".into(),
        );
    }
    Ok((v, a))
}

fn guide_filter(info: &Value, plan: &Remake, cover: bool) -> Result<String> {
    let (v, a) = av(info)?;
    for stream in [v, a] {
        if let Some(duration) = stream["duration"]
            .as_str()
            .and_then(|s| s.parse::<f64>().ok())
        {
            if !duration.is_finite() || duration + 0.001 < plan.target().frames as f64 / 24. {
                return Err(format!(
                    "Remake requires both guide streams to cover {} frames at 24 fps",
                    plan.target().frames
                )
                .into());
            }
        }
    }
    let axis = |key: &str| {
        v[key]
            .as_u64()
            .filter(|n| (1..=32768).contains(n))
            .ok_or("invalid guide size")
    };
    let (mut w, mut h) = (axis("width")?, axis("height")?);
    let rotation = v["side_data_list"]
        .as_array()
        .and_then(|data| data.iter().find_map(|s| s["rotation"].as_i64()))
        .or_else(|| v["tags"]["rotate"].as_str()?.parse().ok())
        .unwrap_or(0);
    if rotation.rem_euclid(180) == 90 {
        std::mem::swap(&mut w, &mut h);
    }
    let (gw, gh) = plan.guide().size();
    if cover {
        Ok(format!("fps=24,scale={gw}:{gh}:force_original_aspect_ratio=increase:flags=lanczos,crop={gw}:{gh}"))
    } else if w * plan.target().height as u64 == h * plan.target().width as u64 {
        Ok(format!("fps=24,scale={gw}:{gh}:flags=lanczos"))
    } else {
        Err("guide aspect ratio differs from output, match --size or explicitly use --fit cover for a center crop".into())
    }
}

fn decode_pcm(ffmpeg: &Path, guide: &Path, n: usize, mono: bool) -> Result<Vec<f32>> {
    let stereo = if mono { "pan=stereo|c0=c0|c1=c0," } else { "" };
    let result = Command::new(ffmpeg)
        .args([
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
        ])
        .arg(guide.canonicalize()?)
        .args([
            "-map",
            "0:a:0",
            "-vn",
            "-sn",
            "-dn",
            "-af",
            &format!("{stereo}aresample=32000,atrim=end_sample={n}"),
            "-ac",
            "2",
            "-ar",
            "32000",
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .output()?;
    if !result.status.success() || !result.stderr.is_empty() {
        return Err("Remake guide audio decode failed".into());
    }
    parse_pcm(&result.stdout, n)
}

fn validate_delivered_audio(pcm: &[f32], channels: usize, delivered: usize) -> Result<()> {
    if delivered == 0
        || channels == 0
        || pcm.len() < delivered.saturating_mul(channels)
        || !pcm[..delivered * channels].iter().any(|&v| v != 0.)
    {
        return Err("silent Ref2VA guide audio".into());
    }
    Ok(())
}

fn parse_pcm(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if bytes.len() != n * 8 {
        return Err(
            format!("incomplete Remake guide audio, need {n} stereo samples at 32 kHz").into(),
        );
    }
    let pcm = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect::<Vec<_>>();
    if !pcm.iter().all(|x| x.is_finite()) {
        return Err("nonfinite decoded PCM".into());
    }
    Ok(pcm)
}

fn read_pcm(ffmpeg: &Path, guide: &Path, timing: SwapTiming, mono: bool) -> Result<Vec<f32>> {
    let pcm = decode_pcm(ffmpeg, guide, timing.guide_samples(), mono)?;
    timing.validate_pcm(&pcm)?;
    Ok(pcm)
}

fn verify_mp4(info: &Value, timing: SwapTiming) -> Result<()> {
    let (v, a) = av(info)?;
    let g = timing.grid();
    let duration = timing.frames() as f64 / 24.;
    let matches_duration = |s: &Value| {
        s["duration"]
            .as_str()
            .and_then(|t| t.parse::<f64>().ok())
            .is_some_and(|t| (t - duration).abs() <= 0.002)
    };
    let decoded = |s: &Value| {
        s["nb_read_frames"]
            .as_str()
            .and_then(|s| s.parse::<usize>().ok())
    };
    let packets = timing.output_samples().div_ceil(1024);
    if v["codec_name"] != "h264"
        || v["width"] != g.width
        || v["height"] != g.height
        || v["avg_frame_rate"] != "24/1"
        || decoded(v) != Some(timing.frames())
        || a["codec_name"] != "aac"
        || a["sample_rate"] != "32000"
        || a["channels"] != 2
        || decoded(a).is_none_or(|n| n.abs_diff(packets) > 1)
        || !matches_duration(v)
        || !matches_duration(a)
    {
        return Err("Remake MP4 failed decoded frame count, format or A/V duration checks".into());
    }
    Ok(())
}

fn digest(values: &[f32]) -> String {
    format!("{:x}", Sha256::digest(bytemuck::cast_slice(values)))
}
fn describe(clip: Clip) -> Value {
    json!({"size":clip.size(),"frames":clip.frames(),"latent_frames":clip.latent_frames(),"rows":clip.rows(),"workspace_bytes":Encoder::workspace_bytes(clip)})
}
fn describe_keyframe(k: &Keyframe) -> Value {
    json!({
        "frame": k.frame, "image": k.image, "size": k.clip.size(),
        "frames": k.clip.frames(), "latent_frames": k.clip.latent_frames(),
        "rows": k.clip.rows(), "workspace_bytes": Encoder::workspace_bytes(k.clip),
    })
}

fn checkpoint_path(args: &[String]) -> Result<PathBuf> {
    studio::model_path(
        args,
        "--checkpoint",
        "TELA_VIDEO_DIT",
        "diffusion_models",
        &[],
    )
}
fn text_encoder_path(args: &[String]) -> Result<PathBuf> {
    let path = studio::model_path(
        args,
        "--text-encoder",
        "TELA_TEXT_ENCODER",
        "text_encoders",
        &[studio::SWAP_TEXT_ENCODER],
    )?;
    studio::check_swap_text_encoder(&path)?;
    Ok(path)
}
fn video_vae(args: &[String]) -> Result<MappedSafeTensors> {
    let path = studio::model_path(
        args,
        "--video-vae",
        "TELA_VIDEO_VAE",
        "vae",
        &[studio::SWAP_VIDEO_VAE],
    )?;
    studio::check_swap_video_vae(&path)
}
fn audio_vae(args: &[String]) -> Result<MappedSafeTensors> {
    let path = studio::model_path(
        args,
        "--audio-vae",
        "TELA_AUDIO_VAE",
        "vae",
        &[studio::SWAP_AUDIO_VAE],
    )?;
    studio::check_swap_audio_vae(&path)
}
fn encode_text(te: &Path, st: &MappedSafeTensors, prompt: &VisionPrompt) -> Result<Vec<f32>> {
    encode_prompt(
        te,
        st,
        50,
        prompt,
        &mut HostCache::from_args(&["--ram-budget".into(), "0".into()], false)?,
        0,
    )
}

fn encode_visual_edit(
    vae: &MappedSafeTensors,
    plan: Remake,
    images: Vec<Vec<u8>>,
    seed: u64,
    mut report: Option<&mut Value>,
    guide: impl FnOnce(Clip, &Encoder) -> Result<Vec<f32>>,
) -> Result<tela_core::remake::VisualCondition> {
    let start = Instant::now();
    let encoder = Encoder::load(vae)?;
    tela_hip::try_device_wait()?;
    if let Some(report) = report.as_deref_mut() {
        report["encoder_load_ms"] = json!(start.elapsed().as_millis());
        report["encoder_weight_bytes"] = json!(encoder.weight_bytes());
    }
    let mut keyframe_inputs = Vec::with_capacity(plan.keyframes().len());
    for (i, kf) in plan.keyframes().iter().enumerate() {
        let start = Instant::now();
        let (w, h) = kf.clip.size();
        let raw = images
            .get(kf.image)
            .ok_or("missing pinned reference image")?;
        let img = edit::decode_image(raw)?
            .resize_to_fill(w as u32, h as u32, FilterType::Lanczos3)
            .into_rgb8();
        let z = encoder.encode(kf.clip, &img.as_raw()[..], |_, _| {})?;
        if let Some(report) = report.as_deref_mut() {
            report["keyframes"][i]["decode_encode_ms"] = json!(start.elapsed().as_millis());
            report["keyframes"][i]["sha256"] = json!(digest(&z));
        }
        keyframe_inputs.push(z);
    }
    let start = Instant::now();
    let guide_z = guide(plan.guide(), &encoder)?;
    if let Some(report) = report.as_deref_mut() {
        report["guide"]["decode_encode_ms"] = json!(start.elapsed().as_millis());
        report["guide"]["sha256"] = json!(digest(&guide_z));
    }
    let mut sheet_inputs = Vec::with_capacity(plan.sheets().len());
    for (i, (&clip, raw)) in plan.sheets().iter().zip(images).enumerate() {
        let start = Instant::now();
        let (w, h) = clip.size();
        let img = edit::decode_image(&raw)?
            .resize_exact(w as u32, h as u32, FilterType::Lanczos3)
            .into_rgb8();
        let z = encoder.encode(clip, &img.as_raw()[..], |_, _| {})?;
        if let Some(report) = report.as_deref_mut() {
            report["sheets"][i]["decode_encode_ms"] = json!(start.elapsed().as_millis());
            report["sheets"][i]["sha256"] = json!(digest(&z));
        }
        sheet_inputs.push(z);
    }
    drop(encoder);
    let mut inputs = keyframe_inputs;
    inputs.push(guide_z);
    inputs.extend(sheet_inputs);
    Ok(plan.condition(inputs, seed)?)
}

fn audit_fields(
    engine: RemakeEngine,
    attention: VideoAttention,
    pins: &[Option<usize>],
    keyframe_until: Option<f32>,
) -> Value {
    let schedule: ForcedSchedule = engine.schedule();
    json!({
        "swap_engine": engine.name(),
        "route_contract": engine.contract(),
        "attention": attention.name(),
        "sampler": schedule.sampler.name(),
        "cfg": 1,
        "knots": schedule.knots,
        "shift": schedule.shift,
        "forced_audio": true,
        "pins": pins.iter().map(|p| p.map_or(Value::Null, |n| json!(n))).collect::<Vec<_>>(),
        "keyframe_until": keyframe_until.map(|v| format!("{v}").parse::<f64>().unwrap()),
        "lora": Value::Null,
    })
}

#[derive(Debug)]
struct Ref2vaRouteImage {
    clip: Clip,
    fitted: image::RgbImage,
    vision_size: (usize, usize),
}

fn ref2va_reference<'a>(spec: &'a str, default_area: f64) -> Result<(&'a str, f64)> {
    let Some((file, suffix)) = spec.rsplit_once(':') else {
        return Ok((spec, default_area));
    };
    if file.len() == 1 && suffix.starts_with(['\\', '/']) {
        return Ok((spec, default_area));
    }
    if file.is_empty() {
        return Err("empty Ref2VA reference path".into());
    }
    let area = if let Some(mp) = suffix.strip_suffix("mp") {
        mp.parse::<f64>()? * 1024. * 1024.
    } else if let Some((w, h)) = suffix.split_once('x') {
        w.parse::<u32>()? as f64 * h.parse::<u32>()? as f64
    } else if suffix == "match" {
        default_area
    } else {
        return Err("Ref2VA expects an image optionally followed by :Xmp, :WxH or :match".into());
    };
    if !area.is_finite() || area <= 0. {
        return Err("invalid Ref2VA image area".into());
    }
    Ok((file, area))
}

fn ref2va_vision_grid(w: usize, h: usize, budget: usize) -> (usize, usize) {
    let (x, y) = (w / 32, h / 32);
    if x * y <= budget {
        return (w, h);
    }
    let scale = (budget as f64 / (x * y) as f64).sqrt();
    let (mut a, mut b) = (
        (x as f64 * scale).round().max(1.) as usize,
        (y as f64 * scale).round().max(1.) as usize,
    );
    while a * b > budget {
        if a > 1 && (b == 1 || a * y >= b * x) {
            a -= 1;
        } else {
            b -= 1;
        }
    }
    (32 * a, 32 * b)
}

fn ref2va_vision_budget(references: usize, guide_frames: usize) -> Result<usize> {
    let blocks = references + guide_frames.div_ceil(24);
    (1024 / blocks)
        .checked_sub(12)
        .filter(|v| *v >= 1)
        .ok_or("too many Ref2VA vision blocks".into())
}

fn decode_pcm_native(
    ffmpeg: &Path,
    guide: &Path,
    max_frames: usize,
    channels: usize,
    rate: usize,
) -> Result<Vec<f32>> {
    let limit = max_frames
        .checked_mul(channels)
        .and_then(|n| n.checked_mul(4))
        .ok_or("Ref2VA guide audio length overflow")?;
    let channels_str = channels.to_string();
    let rate_str = rate.to_string();
    let result = Command::new(ffmpeg)
        .args([
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
        ])
        .arg(guide.canonicalize()?)
        .args([
            "-map",
            "0:a:0",
            "-vn",
            "-sn",
            "-dn",
            "-af",
            &format!("atrim=end_sample={max_frames}"),
            "-ac",
            &channels_str,
            "-ar",
            &rate_str,
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .output()?;
    if !result.status.success() || !result.stderr.is_empty() {
        return Err("Ref2VA guide audio decode failed".into());
    }
    let stride = channels * 4;
    if result.stdout.len() % stride != 0 || result.stdout.len() > limit {
        return Err("invalid decoded Ref2VA guide audio length".into());
    }
    let pcm = result
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect::<Vec<_>>();
    if !pcm.iter().all(|v| v.is_finite()) {
        return Err("nonfinite decoded Ref2VA PCM".into());
    }
    Ok(pcm)
}

struct Ref2vaSourceAudio {
    channels: usize,
    rate: usize,
}

fn ref2va_av(info: &Value) -> Result<Ref2vaSourceAudio> {
    let streams = info["streams"]
        .as_array()
        .ok_or("missing Ref2VA media streams")?;
    let find = |kind: &str| streams.iter().find(|s| s["codec_type"] == kind);
    let v = find("video").ok_or("Ref2VA requires a driving video stream")?;
    let a = find("audio").ok_or("Ref2VA requires a driving soundtrack")?;
    let start = |s: &Value| {
        s["start_time"]
            .as_str()
            .and_then(|t| t.parse::<f64>().ok())
            .filter(|t| t.is_finite())
    };
    let delta = start(v).ok_or("missing Ref2VA video timestamp")?
        - start(a).ok_or("missing Ref2VA audio timestamp")?;
    let channels = a["channels"]
        .as_u64()
        .filter(|n| matches!(n, 1 | 2))
        .ok_or(
            "Ref2VA requires synchronized mono or stereo driving audio (start offset <= 1 ms)",
        )?;
    let rate = a["sample_rate"]
        .as_str()
        .and_then(|s| s.parse::<usize>().ok())
        .or_else(|| {
            a["sample_rate"]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
        })
        .filter(|r| *r > 0 && *r <= 1_000_000)
        .ok_or("Ref2VA requires a valid driving audio sample rate")?;
    if delta.abs() > 0.001 {
        return Err(
            "Ref2VA requires synchronized mono or stereo driving audio (start offset <= 1 ms)"
                .into(),
        );
    }
    Ok(Ref2vaSourceAudio {
        channels: channels as usize,
        rate,
    })
}

fn verify_ref2va_mp4(
    info: &Value,
    timing: Ref2vaTiming,
    delivered_samples: usize,
    audio_rate: usize,
) -> Result<()> {
    let streams = info["streams"]
        .as_array()
        .ok_or("missing Ref2VA media streams")?;
    let find = |kind: &str| streams.iter().find(|s| s["codec_type"] == kind);
    let v = find("video").ok_or("missing Ref2VA output video")?;
    let a = find("audio").ok_or("missing Ref2VA output audio")?;
    let g = timing.grid();
    let video_duration = timing.frames() as f64 / 24.;
    let audio_duration = delivered_samples as f64 / audio_rate as f64;
    let duration_matches = |s: &Value, wanted: f64| {
        s["duration"]
            .as_str()
            .and_then(|t| t.parse::<f64>().ok())
            .is_some_and(|t| (t - wanted).abs() <= 0.002)
    };
    let decoded = |s: &Value| {
        s["nb_read_frames"]
            .as_str()
            .and_then(|s| s.parse::<usize>().ok())
    };
    let packets = delivered_samples.div_ceil(1024);
    if audio_rate == 0
        || v["codec_name"] != "h264"
        || v["width"] != g.width
        || v["height"] != g.height
        || v["avg_frame_rate"] != "24/1"
        || decoded(v) != Some(timing.frames())
        || !duration_matches(v, video_duration)
        || a["codec_name"] != "aac"
        || a["sample_rate"] != audio_rate.to_string()
        || a["channels"] != 2
        || decoded(a).is_none_or(|n| n.abs_diff(packets) > 1)
        || !duration_matches(a, audio_duration)
    {
        return Err("Ref2VA MP4 failed decoded frame count, format or A/V duration checks".into());
    }
    Ok(())
}

fn ref2va_lora_audit(
    attention: VideoAttention,
    variant: &str,
    recipe: &str,
    strength: f32,
    block_bytes: usize,
) -> Value {
    let mut audit = audit_fields(RemakeEngine::Ref2va, attention, &[], None);
    if let Some(obj) = audit.as_object_mut() {
        obj.insert(
            "lora".into(),
            json!({
                "name": variant,
                "recipe": recipe,
                "strength": strength,
                "block_bytes": block_bytes,
            }),
        );
    }
    audit
}

fn ref2va_audit(attention: VideoAttention, adapter: &Adapter) -> Value {
    ref2va_lora_audit(
        attention,
        adapter.variant,
        adapter.recipe().name(),
        adapter.strength(),
        adapter.block_bytes(),
    )
}

pub(super) fn run(args: &[String], engine: RemakeEngine) -> Result<()> {
    match engine {
        RemakeEngine::ViggleEdit => run_edit(args),
        RemakeEngine::Ref2va => run_ref2va(args),
        RemakeEngine::ViggleSwap => Err("viggle_swap uses the legacy parser".into()),
    }
}

fn run_edit(args: &[String]) -> Result<()> {
    let start = Instant::now();
    let opt = RouteOptions::parse(args, RemakeEngine::ViggleEdit)?;
    let preview_mode = opt.preview_mode()?;
    let out = opt.flags.get("-o").map(Path::new);
    if let Some(out) = out {
        if out
            .parent()
            .is_some_and(|p| !p.as_os_str().is_empty() && !p.is_dir())
            || out.try_exists()?
        {
            return Err("expected a new Remake output path in an existing directory".into());
        }
    }
    let (w, h) = opt
        .get("--size", "")
        .split_once('x')
        .ok_or("use --size WIDTHxHEIGHT")?;
    let timing = SwapTiming::new(w.parse()?, h.parse()?, opt.get("--frames", "").parse()?)?;
    let g = timing.grid();
    if timing.encoder_steps() > 65536 / 4 - 2 * 256 {
        return Err("Remake exceeds 15872 gfx1100 audio encoder steps".into());
    }
    if opt.get("--device", "0").parse::<i32>()? < 0 {
        return Err("invalid Remake device".into());
    }
    let seed = opt.get("--seed", "12345").parse::<u64>()?;
    let attention = opt.attention()?;
    let pins = match opt.flags.get("--pins") {
        Some(spec) => parse_pins(spec, opt.refs.len(), g.frames)?,
        None => Vec::new(),
    };
    let keyframe_until = match opt.flags.get("--keyframe-until") {
        Some(v) => parse_keyframe_until(v)?,
        None => KEYFRAME_UNTIL_DEFAULT,
    };
    let guide = Path::new(opt.get("--guide", ""));
    if !guide.is_file() {
        return Err("missing local Remake guide".into());
    }
    studio::require_swap_build()?;
    let ffmpeg = opt.ffmpeg();
    let probe = opt
        .flags
        .get("--ffprobe")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("TELA_FFPROBE").map(PathBuf::from))
        .unwrap_or_else(|| {
            ffmpeg.with_file_name(if cfg!(windows) {
                "ffprobe.exe"
            } else {
                "ffprobe"
            })
        });
    if let Some(out) = out {
        video::check_mux(out, &ffmpeg, true)?;
    }
    let text = video::text(opt.get("--prompt", ""))?;
    let bpe = BpeTokenizer::from_dir(studio::tokenizer(args)?)?;
    let mut prompt = VisionPrompt::default();
    for segment in timing.prefix(opt.refs.len()) {
        prompt.text(&bpe.encode(&segment));
    }
    prompt.text(&bpe.encode(&text));
    let (plan, images, _) = opt.plan(g, prompt.ids.len(), &pins)?;
    let info = streams(&probe, guide, false)?;
    let filter = guide_filter(&info, &plan, opt.get("--fit", "exact") == "cover")?;
    eprintln!(
        "Viggle Edit uses first {} frames at 24 fps ({} delivered), {} guide samples/channel, filter={filter}",
        g.frames,
        timing.frames(),
        timing.guide_samples()
    );
    with_video_filter(&ffmpeg, guide, g.frames, "fps=24,scale=2:2", |reader| {
        let mut bytes = vec![0; g.frames * 12];
        reader.read_exact(&mut bytes).map_err(|_| {
            format!(
                "Viggle Edit needs {} actual guide frames at 24 fps for {} output frames",
                g.frames,
                timing.frames()
            )
        })?;
        Ok(())
    })?;
    let pcm = read_pcm(&ffmpeg, guide, timing, av(&info)?.1["channels"] == 1)?;
    let model = EditModel::open(&checkpoint_path(args)?)?;
    let te = text_encoder_path(args)?;
    let vae = video_vae(args)?;
    let codec = audio_vae(args)?;
    let preflight_ms = start.elapsed().as_millis();
    if opt.get("--stage", "render") == "check" {
        let audit = audit_fields(
            RemakeEngine::ViggleEdit,
            attention,
            &pins,
            Some(keyframe_until),
        );
        let mut check = json!({
            "ok":true, "stage":"check", "seed":seed,
            "video_render":false, "evaluations":0, "preflight_ms":preflight_ms,
            "requested_frames":timing.frames(), "sampling_frames":g.frames,
            "audio_ticks":g.audio_ticks, "encoder_steps":timing.encoder_steps(),
            "guide_samples":timing.guide_samples(), "output_samples":timing.output_samples(),
            "target_size":[g.width, g.height], "target_rows":g.target_rows(),
            "text_rows":plan.text(), "joint_rows":plan.rows(),
            "joint_rows_no_kf":plan.rows_without_keyframes(),
            "keyframe_rows":plan.keyframe_rows(),
            "guide":describe(plan.guide()),
            "sheets":plan.sheets().iter().copied().map(describe).collect::<Vec<_>>(),
            "keyframes":plan.keyframes().iter().map(describe_keyframe).collect::<Vec<_>>(),
        });
        merge_audit(&mut check, audit);
        println!("{check}");
        return Ok(());
    }
    let device = studio::select_device(args)?;
    let mut ui = {
        let hud = if preview_mode == Mode::Ansi {
            let (gpu_name, arch) = video_hud::device_identity(device);
            Some(VideoHud::open(HudConfig {
                output_name: video_hud::output_name(out),
                width: g.width,
                height: g.height,
                latent_w: g.width / 16,
                latent_h: g.height / 16,
                frames: timing.frames(),
                steps: 6,
                total_blocks: 50,
                quant: "INT4".into(),
                gpu_name,
                arch,
                vram_budget_bytes: 0,
                is_spark: false,
                term_cols: 0,
                term_rows: 0,
                compute_branches: 1,
                compute_estimate: true,
            }))
        } else {
            None
        };
        RoutePreview::new(hud, preview_mode, g.width / 16, g.height / 16)
    };
    let audio_start = Instant::now();
    let audio =
        tela_hip::audio_encode::encode_remake(&codec, &pcm, timing.encoder_steps(), g.audio_ticks)?;
    let audio_ms = audio_start.elapsed().as_millis();
    drop(codec);
    let visual_start = Instant::now();
    let mut guide_ms = 0;
    let visual = encode_visual_edit(&vae, plan, images, seed, None, |clip, encoder| {
        let guide_start = Instant::now();
        let patches = with_video_filter(&ffmpeg, guide, clip.frames(), &filter, |reader| {
            Ok(encoder.encode(clip, reader, |i, n| eprintln!("Guide VAE {i}/{n}"))?)
        })?;
        guide_ms = guide_start.elapsed().as_millis();
        Ok(patches)
    })?;
    let visual_ms = visual_start.elapsed().as_millis();
    let condition = SwapCondition::with_schedule(visual, audio, EDIT_SCHEDULE)?;
    let text_start = Instant::now();
    let text = encode_text(&te, model.weights(), &prompt)?;
    let text_ms = text_start.elapsed().as_millis();
    let input = EditInput {
        timing,
        video_vae: vae,
        condition,
        text: &text,
        pcm,
        seed,
        attention,
        keyframe_until,
    };
    let sampled = {
        let want_pixels = ui.want_pixels();
        let ui_ref = &mut ui;
        model.sample_observed(input, want_pixels, |ev| ui_ref.event(ev))?
    };
    let mut report = sampled.profile.clone();
    let audit = audit_fields(
        RemakeEngine::ViggleEdit,
        attention,
        &pins,
        Some(keyframe_until),
    );
    merge_audit(&mut report, audit);
    let delivery_start = Instant::now();
    video::write_swap(sampled, out.expect("checked"), &ffmpeg, |path| {
        verify_mp4(&streams(&probe, path, true)?, timing)
    })?;
    ui.finish_success();
    report["delivery_ms"] = json!(delivery_start.elapsed().as_millis());
    report["preflight_ms"] = json!(preflight_ms);
    report["audio_encode_ms"] = json!(audio_ms);
    report["visual_ms"] = json!(visual_ms);
    report["guide_decode_encode_ms"] = json!(guide_ms);
    report["text_ms"] = json!(text_ms);
    report["ok"] = json!(true);
    report["video_render"] = json!(true);
    report["elapsed_ms"] = json!(start.elapsed().as_millis());
    println!("{report}");
    Ok(())
}

fn run_ref2va(args: &[String]) -> Result<()> {
    let start = Instant::now();
    let opt = RouteOptions::parse(args, RemakeEngine::Ref2va)?;
    let preview_mode = opt.preview_mode()?;
    let out = opt.flags.get("-o").map(Path::new);
    if let Some(out) = out {
        if out
            .parent()
            .is_some_and(|p| !p.as_os_str().is_empty() && !p.is_dir())
            || out.try_exists()?
        {
            return Err("expected a new Remake output path in an existing directory".into());
        }
    }
    let (w, h) = opt
        .get("--size", "")
        .split_once('x')
        .ok_or("use --size WIDTHxHEIGHT")?;
    let timing = Ref2vaTiming::new(w.parse()?, h.parse()?, opt.get("--frames", "").parse()?)?;
    let g = timing.grid();
    if g.audio_ticks > 65536 / 4 - 2 * 256 {
        return Err("Ref2VA exceeds 15872 gfx1100 audio encoder steps".into());
    }
    if opt.get("--device", "0").parse::<i32>()? < 0 {
        return Err("invalid Remake device".into());
    }
    let seed = opt.get("--seed", "12345").parse::<u64>()?;
    let attention = opt.attention()?;
    let lora_spec = opt.ref2va_lora()?;
    let guide_mp = opt.guide_mp()?;
    let guide_area = guide_mp * 1024. * 1024.;
    let guide_str = opt.get("--guide", "");
    if !Path::new(guide_str).is_file() {
        return Err("missing local Ref2VA guide".into());
    }
    studio::require_swap_build()?;
    let ffmpeg = opt.ffmpeg();
    let probe = opt
        .flags
        .get("--ffprobe")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("TELA_FFPROBE").map(PathBuf::from))
        .unwrap_or_else(|| {
            ffmpeg.with_file_name(if cfg!(windows) {
                "ffprobe.exe"
            } else {
                "ffprobe"
            })
        });
    let out = out.ok_or("ref2va requires -o FILE.mp4")?;
    video::check_mux(out, &ffmpeg, true)?;
    let text = video::text(opt.get("--prompt", ""))?;
    let bpe = BpeTokenizer::from_dir(studio::tokenizer(args)?)?;
    let target_area = (g.width * g.height) as f64;
    let mut images = Vec::with_capacity(opt.refs.len());
    for spec in &opt.refs {
        let (path, area) = ref2va_reference(spec, target_area)?;
        if !Path::new(path).is_file() {
            return Err(format!("missing Ref2VA reference image: {path}").into());
        }
        let raw = edit::read_image(path)?;
        let original = edit::decode_image(&raw)?;
        let pic = Picture::reference(original.width() as usize, original.height() as usize, area)?;
        let clip = pic.clip;
        let (cw, ch) = clip.size();
        let fitted = original
            .resize_exact(cw as u32, ch as u32, FilterType::Lanczos3)
            .into_rgb8();
        images.push(Ref2vaRouteImage {
            clip,
            fitted,
            vision_size: (cw, ch),
        });
    }
    let sheet_rows: usize = images.iter().map(|i| i.clip.rows()).sum();
    let info = streams(&probe, Path::new(guide_str), false)?;
    let audio_info = ref2va_av(&info)?;
    let max_source = timing.source_cut_limit(audio_info.rate)?;
    let pcm = decode_pcm_native(
        &ffmpeg,
        Path::new(guide_str),
        max_source,
        audio_info.channels,
        audio_info.rate,
    )?;
    let source_frames = pcm.len() / audio_info.channels;
    let audio_geom = timing.source_audio(source_frames, audio_info.rate, audio_info.channels)?;
    let requested_audio = timing.requested_source_samples(audio_info.rate)?;
    let delivered_samples = audio_geom.cut.min(requested_audio);
    validate_delivered_audio(&pcm, audio_info.channels, delivered_samples)?;
    let delivered_pcm = if audio_info.channels == 2 {
        pcm[..2 * delivered_samples].to_vec()
    } else {
        let mut stereo = Vec::with_capacity(2 * delivered_samples);
        for &v in &pcm[..delivered_samples] {
            stereo.extend_from_slice(&[v, v]);
        }
        stereo
    };
    let source_cut = &pcm[..audio_info.channels * audio_geom.cut];
    let (wave, wave_samples) = tela_hip::audio_encode::resample_polyphase(
        source_cut,
        audio_geom.cut,
        audio_info.channels,
        audio_info.rate,
        2,
        32000,
    )?;
    if wave_samples != audio_geom.wave_samples {
        return Err("Ref2VA resampled audio geometry mismatch".into());
    }
    let other_rows = sheet_rows
        .checked_add(2 * audio_geom.reference_t)
        .ok_or("Ref2VA reference rows overflow")?;
    let (guide_pic, guide_data) =
        super::video_guide::read(guide_str, guide_area, g, &ffmpeg, Some(&probe), other_rows)?;
    let guide_clip = guide_pic.clip;
    let budget = ref2va_vision_budget(images.len(), guide_clip.frames())?;
    let (gw, gh) = guide_clip.size();
    let guide_vision_size = ref2va_vision_grid(gw, gh, budget);
    for img in &mut images {
        let (cw, ch) = img.clip.size();
        img.vision_size = ref2va_vision_grid(cw, ch, budget);
    }
    let sheet_vision_sizes: Vec<_> = images.iter().map(|i| i.vision_size).collect();
    let text_rows = ref2va_prompt_rows(
        &bpe,
        &text,
        guide_clip.frames(),
        guide_vision_size,
        true,
        &sheet_vision_sizes,
    )?;
    let plan = Ref2va::new(
        g,
        text_rows,
        guide_clip,
        images.iter().map(|i| i.clip).collect(),
        audio_geom.reference_t,
    )?;
    let adapter = video::open_adapter(args, &Some(lora_spec))?
        .ok_or("ref2va requires --lora pika_h3_flex_ref2va_v1_bf16.safetensors")?;
    let checkpoint = checkpoint_path(args)?;
    let model = Ref2vaModel::open(&checkpoint, adapter)?;
    let te = text_encoder_path(args)?;
    let vae = video_vae(args)?;
    let codec = audio_vae(args)?;
    let preflight_ms = start.elapsed().as_millis();
    let audit = ref2va_audit(attention, model.adapter());
    if opt.get("--stage", "render") == "check" {
        let mut check = json!({
            "ok":true, "stage":"check", "seed":seed,
            "video_render":false, "evaluations":0, "preflight_ms":preflight_ms,
            "requested_frames":timing.frames(), "sampling_frames":g.frames,
            "audio_ticks":g.audio_ticks,
            "audio_source_rate":audio_info.rate,
            "audio_source_channels":audio_info.channels,
            "audio_target_crop_steps":g.audio_ticks,
            "audio_ref_steps":audio_geom.reference_t,
            "audio_ref_offset":audio_geom.reference_offset,
            "audio_cut":audio_geom.cut,
            "audio_wave_samples":audio_geom.wave_samples,
            "audio_samples":delivered_samples,
            "requested_audio_samples":requested_audio,
            "audio_encoder_steps_limit":15872,
            "target_size":[g.width, g.height], "target_rows":g.target_rows(),
            "text_rows":text_rows, "joint_rows":plan.rows(),
            "guide":{
                "size":guide_clip.size(), "frames":guide_clip.frames(),
                "latent_frames":guide_clip.latent_frames(), "rows":guide_clip.rows(),
                "workspace_bytes":Encoder::workspace_bytes(guide_clip),
                "vision_size":guide_vision_size,
            },
            "sheets":images.iter().map(|i| json!({
                "size":i.clip.size(), "frames":i.clip.frames(),
                "latent_frames":i.clip.latent_frames(), "rows":i.clip.rows(),
                "workspace_bytes":Encoder::workspace_bytes(i.clip),
                "vision_size":i.vision_size,
            })).collect::<Vec<_>>(),
            "references":images.len(), "guide_mp":guide_mp, "soundtrack":true,
        });
        merge_audit(&mut check, audit);
        println!("{check}");
        return Ok(());
    }
    let device = studio::select_device(args)?;
    let mut ui = {
        let hud = if preview_mode == Mode::Ansi {
            let (gpu_name, arch) = video_hud::device_identity(device);
            Some(VideoHud::open(HudConfig {
                output_name: video_hud::output_name(Some(out)),
                width: g.width,
                height: g.height,
                latent_w: g.width / 16,
                latent_h: g.height / 16,
                frames: timing.frames(),
                steps: 6,
                total_blocks: 50,
                quant: "INT4".into(),
                gpu_name,
                arch,
                vram_budget_bytes: 0,
                is_spark: false,
                term_cols: 0,
                term_rows: 0,
                compute_branches: 1,
                compute_estimate: true,
            }))
        } else {
            None
        };
        RoutePreview::new(hud, preview_mode, g.width / 16, g.height / 16)
    };
    let audio_start = Instant::now();
    let target_audio = tela_hip::audio_encode::encode_ref2va_wave(
        &codec,
        &wave,
        audio_geom.wave_samples,
        0,
        g.audio_ticks,
        g.audio_ticks,
    )?;
    let ref_audio_latent = tela_hip::audio_encode::encode_ref2va_wave(
        &codec,
        &wave,
        audio_geom.wave_samples,
        audio_geom.reference_offset,
        audio_geom.reference_t,
        audio_geom.reference_t,
    )?;
    let audio_ms = audio_start.elapsed().as_millis();
    drop(codec);
    let visual_start = Instant::now();
    let sheets = images
        .into_iter()
        .map(|img| {
            let (cw, ch) = img.clip.size();
            let vision = if img.vision_size != (cw, ch) {
                eprintln!(
                    "Ref2VA vision preview {cw}x{ch} -> {:?}, VAE geometry unchanged",
                    img.vision_size
                );
                Some(image::imageops::resize(
                    &img.fitted,
                    img.vision_size.0 as u32,
                    img.vision_size.1 as u32,
                    FilterType::Lanczos3,
                ))
            } else {
                None
            };
            Ref2vaSheet {
                clip: img.clip,
                rgb: img.fitted,
                vision,
            }
        })
        .collect();
    let pictures = Ref2vaPictures {
        guide_clip,
        guide_rgb: guide_data.rgb,
        guide_vision_size,
        soundtrack: true,
        sheets,
        text_encoder: &te,
    };
    let (guide_latent, sheet_latents, prompt) = pictures.encode(&vae, &bpe, &text)?;
    if prompt.ids.len() != text_rows {
        return Err("Ref2VA prompt token count changed after vision encoding".into());
    }
    let visual_ms = visual_start.elapsed().as_millis();
    let condition = plan.condition(
        guide_latent,
        sheet_latents,
        &ref_audio_latent,
        target_audio,
        seed,
    )?;
    let text_start = Instant::now();
    let mut host = HostCache::from_args(&["--ram-budget".into(), "0".into()], false)?;
    let text_states = super::text_stream::encode_with_lora(
        &te,
        model.weights(),
        50,
        &prompt,
        &mut host,
        0,
        super::text_stream::Mode::resolve()?,
        Some(&**model.adapter()),
    )?;
    let text_ms = text_start.elapsed().as_millis();
    let input = Ref2vaInput {
        timing,
        video_vae: vae,
        condition,
        text: &text_states,
        tags: &prompt.tags,
        audio: audio_geom,
        audio_rate: audio_info.rate,
        pcm: delivered_pcm,
        seed,
        attention,
    };
    let sampled = {
        let want_pixels = ui.want_pixels();
        let ui_ref = &mut ui;
        model.sample_observed(input, want_pixels, |ev| ui_ref.event(ev))?
    };
    let mut report = sampled.profile.clone();
    merge_audit(&mut report, audit);
    let delivery_start = Instant::now();
    video::write_swap_at_rate(sampled, out, &ffmpeg, audio_info.rate, |path| {
        verify_ref2va_mp4(
            &streams(&probe, path, true)?,
            timing,
            delivered_samples,
            audio_info.rate,
        )
    })?;
    ui.finish_success();
    report["delivery_ms"] = json!(delivery_start.elapsed().as_millis());
    report["preflight_ms"] = json!(preflight_ms);
    report["audio_ms"] = json!(audio_ms);
    report["visual_ms"] = json!(visual_ms);
    report["text_ms"] = json!(text_ms);
    report["guide_mp"] = json!(guide_mp);
    report["ok"] = json!(true);
    report["video_render"] = json!(true);
    report["elapsed_ms"] = json!(start.elapsed().as_millis());
    println!("{report}");
    Ok(())
}

fn merge_audit(report: &mut Value, audit: Value) {
    if let (Some(report), Some(audit)) = (report.as_object_mut(), audit.as_object()) {
        for (k, v) in audit {
            report.insert(k.clone(), v.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tela_core::remake::EDIT_KNOTS;
    fn empty_safetensors() -> Vec<u8> {
        let header = b"{}";
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes
    }
    fn edit_args(extra: &str) -> Vec<String> {
        format!("tela remake-swap --swap-engine viggle_edit --guide drive.mp4 --ref a.png --ref b.png --size 64x64 --frames 22 --checkpoint viggle-remake-edit-int4.safetensors --prompt edit -o out.mp4 {extra}")
            .split_whitespace()
            .map(str::to_owned)
            .collect()
    }
    #[test]
    fn engine_selection_is_explicit_and_default_preserved() -> Result<()> {
        let legacy: Vec<String> = "tela remake-swap --guide a --ref b --size 64x64 --frames 22 --checkpoint viggle-remake-swap-int4.safetensors --prompt x -o o.mp4"
            .split_whitespace()
            .map(str::to_owned)
            .collect();
        assert_eq!(engine(&legacy)?, None);
        let edit = edit_args("");
        assert_eq!(engine(&edit)?, Some(RemakeEngine::ViggleEdit));
        let swap = "tela remake-swap --swap-engine viggle_swap --guide a --ref b --size 64x64 --frames 22 --checkpoint viggle-remake-swap-int4.safetensors --prompt x -o o.mp4"
            .split_whitespace()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        assert_eq!(engine(&swap)?, Some(RemakeEngine::ViggleSwap));
        assert_eq!(
            strip_default_engine(&swap),
            swap.iter()
                .enumerate()
                .filter(|(i, _)| !matches!(i, 2 | 3))
                .map(|(_, v)| v.clone())
                .collect::<Vec<_>>()
        );
        for bad in [
            "--swap-engine nope",
            "--swap-engine ref2va --swap-engine viggle_edit",
            "--swap-engine",
        ] {
            let mut args = legacy.clone();
            args.extend(bad.split_whitespace().map(str::to_owned));
            assert!(engine(&args).is_err(), "{bad}");
        }
        Ok(())
    }
    #[test]
    fn edit_options_validate_route_specific_contract() -> Result<()> {
        let args = edit_args(
            "--pins none,12 --keyframe-until 0.85 --fit cover --guide-mp 0.3 --quant attn=int8",
        );
        let opt = RouteOptions::parse(&args, RemakeEngine::ViggleEdit)?;
        assert_eq!(opt.engine, RemakeEngine::ViggleEdit);
        assert_eq!(opt.refs, ["a.png", "b.png"]);
        assert_eq!(opt.get("--pins", ""), "none,12");
        assert_eq!(parse_keyframe_until(opt.get("--keyframe-until", ""))?, 0.85);
        assert_eq!(opt.attention()?.name(), "int8");
        for bad in [
            "--stage timing",
            "--stage plan",
            "--fit stretch",
            "--pins 0,22",
            "--keyframe-until 1.5",
            "--keyframe-until NaN",
            "--lora x",
            "--text-rows 2",
            "--cfg 2",
            "--steps 2",
            "--swap-engine viggle_swap",
            "--quant attn=ck-sol",
        ] {
            let mut a = edit_args("");
            a.extend(bad.split_whitespace().map(str::to_owned));
            let parsed = RouteOptions::parse(&a, RemakeEngine::ViggleEdit);
            if bad == "--pins 0,22" {
                // Parsing succeeds; pin validation happens once timing grid is known.
                let opt = parsed?;
                assert!(parse_pins(opt.get("--pins", ""), opt.refs.len(), 22).is_err());
            } else if bad == "--keyframe-until 1.5" || bad == "--keyframe-until NaN" {
                assert!(parsed.is_err(), "{bad}");
            } else if bad == "--quant attn=ck-sol" {
                let opt = parsed?;
                assert!(opt.attention().is_err());
            } else {
                assert!(parsed.is_err(), "{bad}");
            }
        }
        let wrong = edit_args("")
            .into_iter()
            .map(|v| {
                if v == "viggle-remake-edit-int4.safetensors" {
                    "viggle-remake-swap-int4.safetensors".into()
                } else {
                    v
                }
            })
            .collect::<Vec<_>>();
        assert!(RouteOptions::parse(&wrong, RemakeEngine::ViggleEdit)
            .unwrap_err()
            .to_string()
            .contains("viggle-remake-edit-int4.safetensors"));
        let mut missing = edit_args("");
        let at = missing.iter().position(|v| v == "--guide").unwrap();
        missing.drain(at..at + 2);
        assert!(RouteOptions::parse(&missing, RemakeEngine::ViggleEdit).is_err());
        let mut timing_args = edit_args("--stage timing");
        timing_args.retain(|v| v != "-o" && v != "out.mp4");
        assert!(RouteOptions::parse(&timing_args, RemakeEngine::ViggleEdit)
            .unwrap_err()
            .to_string()
            .contains("timing is exclusive to viggle_swap"));
        Ok(())
    }
    #[test]
    fn edit_and_ref2va_preview_flags_are_optional_and_validated() -> Result<()> {
        for engine in [RemakeEngine::ViggleEdit, RemakeEngine::Ref2va] {
            let make = |extra: &str| match engine {
                RemakeEngine::ViggleEdit => edit_args(extra),
                RemakeEngine::Ref2va => ref2va_args(extra),
                RemakeEngine::ViggleSwap => unreachable!(),
            };
            for mode in ["on", "off", "auto", "ansi", "ascii"] {
                let args = make(&format!("--preview {mode}"));
                let opt = RouteOptions::parse(&args, engine)?;
                assert_eq!(opt.get("--preview", "auto"), mode);
                let resolved = opt.preview_mode()?;
                match mode {
                    "on" | "ansi" => assert_eq!(resolved, Mode::Ansi),
                    "off" => assert_eq!(resolved, Mode::Off),
                    "ascii" => assert_eq!(resolved, Mode::Ascii),
                    "auto" => assert!(matches!(resolved, Mode::Off | Mode::Ansi | Mode::Ascii)),
                    _ => unreachable!(),
                }
            }
            let legacy = make("");
            assert!(RouteOptions::parse(&legacy, engine)?.preview_mode().is_ok());
            let check = make("--stage check");
            assert!(RouteOptions::parse(&check, engine)?.preview_mode().is_ok());
            let bad = make("--preview bogus");
            let opt = RouteOptions::parse(&bad, engine)?;
            let err = opt.preview_mode().unwrap_err().to_string();
            assert!(err.contains("--preview"), "{err}");
        }
        Ok(())
    }

    #[test]
    fn edit_check_rejects_missing_guide_before_device_selection() -> Result<()> {
        let mut args = edit_args("--pins 0,12");
        let guide = args.iter_mut().find(|v| v.as_str() == "drive.mp4").unwrap();
        *guide = "missing-dir/no-guide.mp4".into();
        let out = args.iter_mut().find(|v| v.as_str() == "out.mp4").unwrap();
        *out = format!(
            "remake-edit-missing-guide-{}-{}.mp4",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let error = run_edit(&args).unwrap_err();
        assert!(error.to_string().contains("missing local Remake guide"));
        *args.iter_mut().find(|v| v.as_str() == "64x64").unwrap() = "64x64".into();
        *args.iter_mut().find(|v| v.as_str() == "22").unwrap() = "9600".into();
        assert!(run_edit(&args).unwrap_err().to_string().contains("15872"));
        Ok(())
    }
    fn ref2va_args(extra: &str) -> Vec<String> {
        format!("tela remake-swap --swap-engine ref2va --guide drive.mp4 --ref a.png --ref b.png --size 64x64 --frames 22 --checkpoint minimax-h3-ref2va-int4.safetensors --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1:branch --prompt swap -o out.mp4 {extra}")
            .split_whitespace()
            .map(str::to_owned)
            .collect()
    }
    #[test]
    fn ref2va_options_validate_route_contract() -> Result<()> {
        let mut clean = ref2va_args("");
        let lora_at = clean.iter().position(|v| v == "--lora").unwrap();
        clean[lora_at + 1] = "pika_h3_flex_ref2va_v1_bf16.safetensors:0.5:branch".into();
        clean.extend([
            "--guide-mp".into(),
            "0.3".into(),
            "--quant".into(),
            "attn=int8".into(),
            "--stage".into(),
            "check".into(),
        ]);
        let opt = RouteOptions::parse(&clean, RemakeEngine::Ref2va)?;
        assert_eq!(opt.engine, RemakeEngine::Ref2va);
        assert_eq!(opt.refs, ["a.png", "b.png"]);
        assert_eq!(opt.guide_mp()?, 0.3);
        assert_eq!(opt.attention()?.name(), "int8");
        assert_eq!(opt.get("--stage", "render"), "check");
        let (name, strength) = opt.ref2va_lora()?;
        assert_eq!(name, "pika_h3_flex_ref2va_v1_bf16.safetensors");
        assert_eq!(strength, 0.5);
        assert_eq!(engine(&clean)?, Some(RemakeEngine::Ref2va));
        let default_args = ref2va_args("");
        let default_lora = RouteOptions::parse(&default_args, RemakeEngine::Ref2va)?;
        assert_eq!(
            default_lora.ref2va_lora()?,
            ("pika_h3_flex_ref2va_v1_bf16.safetensors".into(), 1.)
        );
        assert_eq!(default_lora.guide_mp()?, 0.23);
        assert_eq!(default_lora.attention()?.name(), "bf16");

        for (extra, want) in [
            ("--stage timing", "timing is exclusive to viggle_swap"),
            ("--stage plan", "1..9 ordered --ref images"),
            ("--pins none", "unknown ref2va option"),
            ("--keyframe-until 0.9", "unknown ref2va option"),
            ("--fit cover", "unknown ref2va option"),
            ("--lora none", "base 25-step Ref2VA is not enabled"),
            (
                "--lora other.safetensors",
                "base 25-step Ref2VA is not enabled",
            ),
            (
                "--lora pika_h3_flex_ref2va_v1_bf16.safetensors:0:branch",
                "base 25-step Ref2VA is not enabled",
            ),
            (
                "--lora pika_h3_flex_ref2va_v1_bf16.safetensors:-1:branch",
                "base 25-step Ref2VA is not enabled",
            ),
            ("--guide-mp 0", "positive and finite"),
            ("--guide-mp NaN", "positive and finite"),
            ("--guide-mp inf", "positive and finite"),
            ("--swap-engine viggle_edit", "--swap-engine mismatch"),
        ] {
            let mut a = ref2va_args("");
            if extra.starts_with("--lora ") {
                let at = a.iter().position(|v| v == "--lora").unwrap();
                a[at + 1] = extra["--lora ".len()..].into();
            } else if extra.starts_with("--guide-mp ") {
                a.extend(extra.split_whitespace().map(str::to_owned));
            } else {
                a.extend(extra.split_whitespace().map(str::to_owned));
            }
            let err = RouteOptions::parse(&a, RemakeEngine::Ref2va)
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default();
            assert!(err.contains(want), "{extra}: {err}");
        }
        let mut bad_lora = ref2va_args("");
        let at = bad_lora.iter().position(|v| v == "--lora").unwrap();
        bad_lora[at + 1] = "minimax_h3_flv_turbo_8step_v1.0_768p_comfyui_bf16.safetensors".into();
        assert!(RouteOptions::parse(&bad_lora, RemakeEngine::Ref2va)
            .unwrap_err()
            .to_string()
            .contains("base 25-step Ref2VA is not enabled"));
        let mut no_lora = ref2va_args("");
        let at = no_lora.iter().position(|v| v == "--lora").unwrap();
        no_lora.drain(at..at + 2);
        assert!(RouteOptions::parse(&no_lora, RemakeEngine::Ref2va)
            .unwrap_err()
            .to_string()
            .contains("base 25-step Ref2VA is not enabled"));
        let mut wrong = ref2va_args("");
        let at = wrong.iter().position(|v| v == "--checkpoint").unwrap();
        wrong[at + 1] = "minimax-h3-ref2va-int8.safetensors".into();
        assert!(RouteOptions::parse(&wrong, RemakeEngine::Ref2va)
            .unwrap_err()
            .to_string()
            .contains("minimax-h3-ref2va-int4.safetensors"));
        let mut video_ref = ref2va_args("");
        video_ref[7] = "clip.mp4".into();
        assert!(RouteOptions::parse(&video_ref, RemakeEngine::Ref2va)
            .unwrap_err()
            .to_string()
            .contains("full-reference images only"));
        let mut ten_refs = ref2va_args("");
        for i in 0..8 {
            ten_refs.extend(["--ref".into(), format!("r{i}.png")]);
        }
        assert!(RouteOptions::parse(&ten_refs, RemakeEngine::Ref2va).is_err());
        let mut no_prompt = ref2va_args("");
        let at = no_prompt.iter().position(|v| v == "--prompt").unwrap();
        no_prompt.drain(at..at + 2);
        assert!(RouteOptions::parse(&no_prompt, RemakeEngine::Ref2va)
            .unwrap_err()
            .to_string()
            .contains("missing ref2va --prompt"));
        let mut duplicate_guide = ref2va_args("");
        duplicate_guide.extend(["--guide".into(), "other.mp4".into()]);
        assert!(RouteOptions::parse(&duplicate_guide, RemakeEngine::Ref2va)
            .unwrap_err()
            .to_string()
            .contains("duplicate --guide"));
        let mut bad_out = ref2va_args("");
        let at = bad_out.iter().position(|v| v == "-o").unwrap();
        bad_out[at + 1] = "out.mkv".into();
        assert!(RouteOptions::parse(&bad_out, RemakeEngine::Ref2va)
            .unwrap_err()
            .to_string()
            .contains("-o FILE.mp4"));
        let bad_attention = ref2va_args("--quant attn=ck-sol");
        let opt = RouteOptions::parse(&bad_attention, RemakeEngine::Ref2va)?;
        assert!(opt.attention().is_err());
        Ok(())
    }
    #[test]
    fn ref2va_check_rejects_missing_guide_before_device_selection() -> Result<()> {
        let mut args = ref2va_args("");
        let guide = args.iter_mut().find(|v| v.as_str() == "drive.mp4").unwrap();
        *guide = "missing-dir/no-guide.mp4".into();
        let out = args.iter_mut().find(|v| v.as_str() == "out.mp4").unwrap();
        *out = format!(
            "remake-ref2va-missing-guide-{}-{}.mp4",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let error = run_ref2va(&args).unwrap_err();
        assert!(error.to_string().contains("missing local Ref2VA guide"));
        *args.iter_mut().find(|v| v.as_str() == "22").unwrap() = "9600".into();
        let error = run_ref2va(&args).unwrap_err();
        assert!(error.to_string().contains("15872"), "{error}");
        let device = ref2va_args("--device -1");
        assert!(run_ref2va(&device)
            .unwrap_err()
            .to_string()
            .contains("invalid Remake device"));
        Ok(())
    }
    #[test]
    fn ref2va_audit_contract_and_vision_helpers() -> Result<()> {
        let audit = ref2va_lora_audit(
            VideoAttention::Int8,
            "pika_h3_flex_ref2va_v1_bf16.safetensors",
            "pika-flex-ref2va-v1-6step",
            0.5,
            37_617_664,
        );
        assert_eq!(audit["swap_engine"], "ref2va");
        assert_eq!(audit["sampler"], "lcm");
        assert_eq!(audit["cfg"], 1);
        assert_eq!(audit["shift"], serde_json::json!([12., 3.]));
        assert_eq!(
            audit["knots"],
            serde_json::json!(tela_core::remake::REF2VA_KNOTS)
        );
        assert_eq!(audit["forced_audio"], true);
        assert_eq!(audit["attention"], "int8");
        assert_eq!(audit["pins"], serde_json::json!([]));
        assert_eq!(audit["keyframe_until"], Value::Null);
        assert_eq!(
            audit["lora"]["name"],
            "pika_h3_flex_ref2va_v1_bf16.safetensors"
        );
        assert_eq!(audit["lora"]["recipe"], "pika-flex-ref2va-v1-6step");
        assert_eq!(audit["lora"]["strength"], 0.5);
        assert_eq!(audit["lora"]["block_bytes"], 37_617_664);
        let c = &audit["route_contract"];
        assert_eq!(c["engine"], "ref2va");
        assert_eq!(c["checkpoint"], "minimax-h3-ref2va-int4.safetensors");
        assert_eq!(c["lora"]["required"], true);
        assert_eq!(c["lora"]["name"], "pika_h3_flex_ref2va_v1_bf16.safetensors");
        assert_eq!(c["capabilities"]["lora"], true);
        assert_eq!(c["capabilities"]["pins"], false);
        assert_eq!(c["capabilities"]["keyframe_until"], false);
        assert_eq!(c["capabilities"]["timing"], false);
        assert_eq!(c["capabilities"]["guide_mp"], true);
        assert_eq!(c["capabilities"]["fit"], false);
        assert_eq!(c["steps"], 6);
        assert!(c["audio_requirement"].as_str().unwrap().contains("source"));
        for bad in ["ck-sol", "ck-sol-tiled", "int8", "bf16", "auto", "ck-int8"] {
            let mut a = ref2va_args(&format!("--quant attn={bad}"));
            let opt = RouteOptions::parse(&a, RemakeEngine::Ref2va)?;
            if bad == "int8" || bad == "bf16" {
                assert!(opt.attention().is_ok());
            } else {
                assert!(opt.attention().is_err(), "{bad}");
            }
            a.clear();
        }
        assert_eq!(ref2va_vision_budget(1, 22)?, 500);
        assert_eq!(ref2va_vision_budget(2, 22)?, 329);
        assert_eq!(ref2va_vision_grid(32, 32, 500), (32, 32));
        let (vw, vh) = ref2va_vision_grid(1024, 1024, 500);
        assert!(vw % 32 == 0 && vh % 32 == 0 && (vw / 32) * (vh / 32) <= 500);
        assert!(ref2va_vision_budget(9, 24 * 70).is_err());
        assert_eq!(ref2va_reference("a.png", 1000.)?, ("a.png", 1000.));
        assert_eq!(ref2va_reference("a.png:match", 1000.)?, ("a.png", 1000.));
        assert_eq!(
            ref2va_reference("a.png:0.5mp", 1000.)?,
            ("a.png", 0.5 * 1024. * 1024.)
        );
        assert_eq!(
            ref2va_reference("a.png:640x480", 1000.)?,
            ("a.png", 307200.)
        );
        assert_eq!(
            ref2va_reference("C:\\dir\\a.png", 1000.)?,
            ("C:\\dir\\a.png", 1000.)
        );
        for bad in [
            "a.png:bogus",
            ":0.5mp",
            "a.png:0mp",
            "a.png:0x0",
            "a.png:10x",
        ] {
            assert!(ref2va_reference(bad, 1000.).is_err(), "{bad}");
        }
        Ok(())
    }
    #[test]
    fn ref2va_source_audio_and_mp4_verification_contracts() -> Result<()> {
        let timing = Ref2vaTiming::new(64, 64, 22)?;
        let valid = json!({
            "streams": [
                {"codec_type":"video","codec_name":"h264","width":64,"height":64,
                 "start_time":"0.000","duration":"0.9167","avg_frame_rate":"24/1","nb_read_frames":"22"},
                {"codec_type":"audio","codec_name":"aac","sample_rate":"48000","channels":2,
                 "start_time":"0.000","duration":"0.9167","nb_read_frames":"43"}
            ]
        });
        verify_ref2va_mp4(&valid, timing, 44000, 48000)?;
        // A short source soundtrack delivers a shorter audio track.
        let short = json!({
            "streams": [
                {"codec_type":"video","codec_name":"h264","width":64,"height":64,
                 "start_time":"0.000","duration":"0.9167","avg_frame_rate":"24/1","nb_read_frames":"22"},
                {"codec_type":"audio","codec_name":"aac","sample_rate":"44100","channels":2,
                 "start_time":"0.000","duration":"0.25","nb_read_frames":"12"}
            ]
        });
        verify_ref2va_mp4(&short, timing, 11025, 44100)?;
        for (stream, field, value) in [
            (0, "codec_name", json!("hevc")),
            (0, "width", json!(128)),
            (0, "height", json!(32)),
            (0, "avg_frame_rate", json!("25/1")),
            (0, "nb_read_frames", json!("21")),
            (0, "duration", json!("1.5")),
            (1, "codec_name", json!("pcm")),
            (1, "sample_rate", json!("32000")),
            (1, "channels", json!(1)),
            (1, "nb_read_frames", json!("41")),
            (1, "duration", json!("0.5")),
        ] {
            let mut info = valid.clone();
            info["streams"][stream][field] = value.clone();
            assert!(
                verify_ref2va_mp4(&info, timing, 44000, 48000).is_err(),
                "{stream} {field} {value}"
            );
        }
        assert!(verify_ref2va_mp4(&valid, timing, 44000, 0).is_err());

        let av = |video_start: &str, audio_start: &str, channels: u64, rate: Value| {
            json!({"streams":[
                {"codec_type":"video","width":64,"height":64,"start_time":video_start},
                {"codec_type":"audio","start_time":audio_start,"channels":channels,"sample_rate":rate}
            ]})
        };
        let source = ref2va_av(&av("0.0", "0.0005", 1, json!("48000")))?;
        assert_eq!((source.channels, source.rate), (1, 48000));
        let source = ref2va_av(&av("0.0", "0.0", 2, json!(44100)))?;
        assert_eq!((source.channels, source.rate), (2, 44100));
        for bad in [
            av("0.0", "0.002", 2, json!("48000")),
            av("0.0", "0.0", 3, json!("48000")),
            av("0.0", "0.0", 0, json!("48000")),
            av("0.0", "0.0", 2, json!("0")),
            av("0.0", "0.0", 2, json!("bad")),
            av("0.0", "0.0", 2, json!(null)),
            json!({"streams":[{"codec_type":"video","start_time":"0.0"}]}),
        ] {
            assert!(ref2va_av(&bad).is_err());
        }
        let g = timing.grid();
        let geom = timing.source_audio(44000 + 1000, 48000, 2)?;
        assert_eq!(
            (
                g.frames,
                g.audio_ticks,
                geom.cut,
                geom.wave_samples,
                geom.reference_t,
                geom.reference_offset
            ),
            (22, 37, 44000, 29334, 36, 267)
        );
        Ok(())
    }
    #[test]
    fn routes_distinguish_requested_and_grid_frames_and_limits() -> Result<()> {
        let with_frames = |mut args: Vec<String>, frames: usize| {
            let at = args.iter().position(|v| v == "--frames").unwrap();
            args[at + 1] = frames.to_string();
            args
        };
        for (requested, sampling) in [(39, 39), (107, 107), (120, 124), (124, 124)] {
            let edit_raw = with_frames(edit_args(""), requested);
            let edit = RouteOptions::parse(&edit_raw, RemakeEngine::ViggleEdit)?;
            let timing = SwapTiming::new(64, 64, requested)?;
            assert_eq!(
                (timing.frames(), timing.grid().frames),
                (requested, sampling)
            );
            assert_eq!(edit.get("--frames", ""), requested.to_string());
            let ref2va_raw = with_frames(ref2va_args(""), requested);
            let ref2va = RouteOptions::parse(&ref2va_raw, RemakeEngine::Ref2va)?;
            let rt = Ref2vaTiming::new(64, 64, requested)?;
            assert_eq!((rt.frames(), rt.grid().frames), (requested, sampling));
            assert_eq!(ref2va.get("--frames", ""), requested.to_string());
            let st = SwapTiming::new(128, 96, requested)?;
            assert_eq!((st.frames(), st.grid().frames), (requested, sampling));
            assert!(parse_pins(&format!("none,{}", sampling - 1), 2, sampling).is_ok());
            assert!(parse_pins(&format!("none,{sampling}"), 2, sampling).is_err());
        }
        let mut nine = ref2va_args("");
        for i in 2..9 {
            nine.extend(["--ref".into(), format!("r{i}.png")]);
        }
        assert!(RouteOptions::parse(&nine, RemakeEngine::Ref2va).is_ok());
        nine.extend(["--ref".into(), "r9.png".into()]);
        assert!(RouteOptions::parse(&nine, RemakeEngine::Ref2va).is_err());
        let mut edit16 = edit_args("");
        for i in 2..16 {
            edit16.extend(["--ref".into(), format!("r{i}.png")]);
        }
        assert!(RouteOptions::parse(&edit16, RemakeEngine::ViggleEdit).is_ok());
        edit16.extend(["--ref".into(), "r16.png".into()]);
        assert!(RouteOptions::parse(&edit16, RemakeEngine::ViggleEdit).is_err());
        Ok(())
    }
    #[test]
    fn ref2va_delivered_audio_rejects_silence_and_incomplete_lengths() {
        assert!(validate_delivered_audio(&[0.25, -0.5], 2, 1).is_ok());
        assert!(validate_delivered_audio(&[0.25], 1, 1).is_ok());
        for (pcm, channels, delivered) in [
            (&[0.0, 0.0, 0.0, 0.0][..], 2, 2),
            (&[0.25, -0.5][..], 2, 2),
            (&[0.25, -0.5][..], 0, 1),
            (&[0.25, -0.5][..], 2, 0),
        ] {
            assert!(
                validate_delivered_audio(pcm, channels, delivered).is_err(),
                "{pcm:?} {channels} {delivered}"
            );
        }
    }
    #[test]
    fn new_routes_use_shared_explicit_model_paths_and_preflight_checks() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "tela-routes-models-{}-{}",
            std::process::id(),
            getrandom::u64().unwrap()
        ));
        for folder in ["text_encoders", "vae"] {
            std::fs::create_dir_all(root.join(folder)).unwrap();
        }
        let header = |name: &str, folder: &str| {
            let path = root.join(folder).join(name);
            std::fs::write(&path, empty_safetensors()).unwrap();
            path
        };
        let te = header(studio::SWAP_TEXT_ENCODER, "text_encoders");
        let vae = header(studio::SWAP_VIDEO_VAE, "vae");
        let audio = header(studio::SWAP_AUDIO_VAE, "vae");
        let checkpoint = root.join("edit.safetensors");
        std::fs::write(&checkpoint, empty_safetensors()).unwrap();
        let mut args = edit_args("");
        let models = root.to_string_lossy().into_owned();
        let at = args.iter().position(|v| v == "--models");
        if let Some(at) = at {
            args[at + 1] = models.clone();
        } else {
            args.extend(["--models".into(), models]);
        }
        let at = args.iter().position(|v| v == "--checkpoint").unwrap();
        args[at + 1] = checkpoint.to_string_lossy().into_owned();
        assert_eq!(checkpoint_path(&args)?, checkpoint);
        assert_eq!(
            studio::model_path(
                &args,
                "--text-encoder",
                "TELA_TEXT_ENCODER",
                "text_encoders",
                &[studio::SWAP_TEXT_ENCODER]
            )?,
            te
        );
        assert_eq!(
            studio::model_path(
                &args,
                "--video-vae",
                "TELA_VIDEO_VAE",
                "vae",
                &[studio::SWAP_VIDEO_VAE]
            )?,
            vae
        );
        assert_eq!(
            studio::model_path(
                &args,
                "--audio-vae",
                "TELA_AUDIO_VAE",
                "vae",
                &[studio::SWAP_AUDIO_VAE]
            )?,
            audio
        );
        assert!(text_encoder_path(&args)
            .unwrap_err()
            .to_string()
            .contains("model.layers.0"));
        let video_err = video_vae(&args).err().unwrap().to_string();
        assert!(
            video_err.contains("tensor not found") || video_err.contains("decoder"),
            "{video_err}"
        );
        assert!(!audio_vae(&args).err().unwrap().to_string().is_empty());
        // Explicit paths override --models defaults for every shared asset.
        let explicit_te = header("explicit-te.safetensors", "text_encoders");
        let explicit_vae = header("explicit-vae.safetensors", "vae");
        let explicit_audio = header("explicit-audio.safetensors", "vae");
        args.extend([
            "--text-encoder".into(),
            explicit_te.to_string_lossy().into_owned(),
            "--video-vae".into(),
            explicit_vae.to_string_lossy().into_owned(),
            "--audio-vae".into(),
            explicit_audio.to_string_lossy().into_owned(),
        ]);
        assert_eq!(
            studio::model_path(
                &args,
                "--text-encoder",
                "TELA_TEXT_ENCODER",
                "text_encoders",
                &[studio::SWAP_TEXT_ENCODER]
            )?,
            explicit_te
        );
        assert_eq!(
            studio::model_path(
                &args,
                "--video-vae",
                "TELA_VIDEO_VAE",
                "vae",
                &[studio::SWAP_VIDEO_VAE]
            )?,
            explicit_vae
        );
        assert_eq!(
            studio::model_path(
                &args,
                "--audio-vae",
                "TELA_AUDIO_VAE",
                "vae",
                &[studio::SWAP_AUDIO_VAE]
            )?,
            explicit_audio
        );
        std::fs::remove_dir_all(root).unwrap();
        Ok(())
    }
    #[test]
    fn route_audits_match_contract_fields_for_check_and_render() -> Result<()> {
        for (engine, attention, pins, keyframe_until) in [
            (RemakeEngine::ViggleSwap, VideoAttention::Bf16, vec![], None),
            (
                RemakeEngine::ViggleEdit,
                VideoAttention::Int8,
                vec![None, Some(4)],
                Some(0.8),
            ),
            (RemakeEngine::Ref2va, VideoAttention::Bf16Wmma, vec![], None),
        ] {
            let audit = audit_fields(engine, attention, &pins, keyframe_until);
            assert_eq!(audit["swap_engine"], engine.name());
            let contract = engine.contract();
            assert_eq!(audit["route_contract"], contract);
            assert_eq!(audit["attention"], attention.name());
            assert_eq!(audit["sampler"], contract["sampler"]);
            assert_eq!(audit["cfg"].as_f64(), contract["cfg"].as_f64());
            assert_eq!(audit["knots"], contract["knots"]);
            assert_eq!(audit["shift"], contract["shift"]);
            assert_eq!(audit["forced_audio"], contract["forced_audio"]);
            match keyframe_until {
                Some(v) => {
                    assert!((audit["keyframe_until"].as_f64().unwrap() - f64::from(v)).abs() < 1e-6)
                }
                None => assert_eq!(audit["keyframe_until"], Value::Null),
            }
            assert_eq!(
                contract["capabilities"]["stages"],
                if engine == RemakeEngine::ViggleSwap {
                    json!(["check", "render", "timing"])
                } else {
                    json!(["check", "render"])
                }
            );
            let mut report = json!({"workflow":"test","frames":107,"sampling_frames":107});
            merge_audit(&mut report, audit.clone());
            for key in [
                "swap_engine",
                "route_contract",
                "attention",
                "sampler",
                "cfg",
                "knots",
                "shift",
                "forced_audio",
                "pins",
                "keyframe_until",
                "lora",
            ] {
                assert_eq!(report[key], audit[key], "{key}");
            }
            assert_eq!(report["workflow"], "test");
            assert_eq!(report["frames"], 107);
        }
        Ok(())
    }
    #[test]
    fn edit_audit_contains_route_contract_and_pins() -> Result<()> {
        let pins = vec![None, Some(12)];
        let audit = audit_fields(
            RemakeEngine::ViggleEdit,
            VideoAttention::Bf16,
            &pins,
            Some(0.9),
        );
        assert_eq!(audit["swap_engine"], "viggle_edit");
        assert_eq!(audit["sampler"], "euler");
        assert_eq!(audit["forced_audio"], true);
        assert_eq!(audit["knots"], serde_json::json!(EDIT_KNOTS));
        assert_eq!(audit["pins"], serde_json::json!([null, 12]));
        assert_eq!(audit["keyframe_until"], 0.9);
        assert_eq!(
            audit["route_contract"]["capabilities"]["keyframe_until"],
            true
        );
        assert_eq!(audit["lora"], Value::Null);
        assert_eq!(
            audit["route_contract"]["checkpoint"],
            "viggle-remake-edit-int4.safetensors"
        );
        assert_eq!(audit["route_contract"]["capabilities"]["pins"], true);
        Ok(())
    }
    #[test]
    fn ref2va_synthetic_preflight_accepts_39_frame_full_reference_prefix() -> Result<()> {
        let timing = Ref2vaTiming::new(736, 1312, 39)?;
        let g = timing.grid();
        let guide_area = 0.28 * 1024. * 1024.;
        let ((fw, fh), (gw, gh)) = super::super::video_guide::grids(736, 1312, guide_area)?;
        assert_eq!(((fw, fh), (gw, gh)), ((400, 720), (384, 704)));
        let guide = Clip::new(gw, gh, 39)?;
        let (_, area) = ref2va_reference("Dama.png", (g.width * g.height) as f64)?;
        let sheet = Picture::reference(3328, 2496, area)?;
        assert_eq!(sheet.clip.size(), (1120, 864));
        let budget = ref2va_vision_budget(1, guide.frames())?;
        assert_eq!(budget, 329);
        let guide_vision = ref2va_vision_grid(gw, gh, budget);
        let sheet_vision = ref2va_vision_grid(sheet.clip.size().0, sheet.clip.size().1, budget);
        assert_eq!((guide_vision, sheet_vision), ((384, 704), (640, 512)));
        let tokenizer_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../reference/tela/native/assets/qwen2-tokenizer");
        let tokenizer = BpeTokenizer::from_dir(tokenizer_dir)?;
        let prompt = "Replace the performer in <Video 1> with the person in <Picture 1>. Preserve the movement, camera and background.";
        let text_rows = ref2va_prompt_rows(
            &tokenizer,
            prompt,
            guide.frames(),
            guide_vision,
            true,
            &[sheet_vision],
        )?;
        assert!(text_rows > 512, "{text_rows}");
        let source = timing.source_audio(timing.source_cut_limit(32_000)?, 32_000, 2)?;
        let plan = Ref2va::new(g, text_rows, guide, vec![sheet.clip], source.reference_t)?;
        assert_eq!(plan.rows(), text_rows + 11446 + 3168 + 945 + 130);
        Ok(())
    }
    #[test]
    fn refmod_is_rejected_for_all_remake_engines() {
        let edit = edit_args("--refmod hero");
        let err = super::RouteOptions::parse(&edit, RemakeEngine::ViggleEdit)
            .err()
            .unwrap()
            .to_string();
        assert!(
            err.contains("remake does not support --refmod yet"),
            "{err}"
        );
        assert!(err.contains("standard FL2VA/Ref2VA"), "{err}");
        let ref2va: Vec<String> = "tela remake-swap --swap-engine ref2va --guide drive.mp4 --ref a.png --size 64x64 --frames 22 --checkpoint minimax-h3-ref2va-int4.safetensors --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1:branch --prompt swap -o out.mp4 --refmod hero"
            .split_whitespace()
            .map(str::to_owned)
            .collect();
        let err = super::RouteOptions::parse(&ref2va, RemakeEngine::Ref2va)
            .err()
            .unwrap()
            .to_string();
        assert!(
            err.contains("remake does not support --refmod yet"),
            "{err}"
        );
        assert!(err.contains("standard FL2VA/Ref2VA"), "{err}");
        // viggle_swap uses the legacy parser covered in remake::tests.
    }
}
