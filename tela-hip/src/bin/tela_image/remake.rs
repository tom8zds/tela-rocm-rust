//! Remake diagnostic stages and the separate explicit Viggle Swap path.
use super::{
    edit, encode_prompt,
    progress::{
        video_hud::{self, HudConfig, RoutePreview, VideoHud},
        Mode,
    },
    ram::HostCache,
    session::Result,
    studio, video, video_check, BpeTokenizer, VisionPrompt,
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
    remake::{Remake, SwapCondition, SwapTiming},
    video::{noise, VideoDit},
    video_encoder::Clip,
    MappedSafeTensors,
};
use tela_hip::{
    video_encode::Encoder,
    video_forward::{self, Latents, Timestep, VideoAttention},
    video_generation::{SwapInput, SwapModel},
};

struct Options<'a> {
    flags: HashMap<&'a str, &'a str>,
    refs: Vec<&'a str>,
}
impl<'a> Options<'a> {
    fn parse(args: &'a [String]) -> Result<Self> {
        let swap = args[1] == "remake-swap";
        let mut flags = HashMap::new();
        let mut refs = Vec::new();
        for pair in args[2..].chunks(2) {
            let key = pair[0].as_str();
            if pair.len() != 2 || pair[1].starts_with("--") || pair[1].trim().is_empty() {
                return Err(format!("missing value for {key}").into());
            }
            let value = pair[1].as_str();
            if key == "--refmod" {
                return Err(
                    "remake does not support --refmod yet; visual RefMods are available on standard FL2VA/Ref2VA generation only"
                        .into(),
                );
            }
            match key {
                "--ref" => {
                    refs.push(value);
                    continue;
                }
                "-o" | "--audio-vae" | "--ffprobe" | "--fit" if swap => (),
                "--preview" if swap => (),
                "--stage" | "--models" | "--video-vae" | "--guide" | "--guide-mp" | "--ffmpeg"
                | "--size" | "--frames" | "--device" | "--seed" | "--text-rows"
                | "--checkpoint" | "--prompt" | "--text-encoder" | "--tokenizer" | "--quant" => (),
                _ => return Err(format!("unknown {} option {key}", args[1]).into()),
            }
            match flags.entry(key) {
                Entry::Vacant(e) => {
                    e.insert(value);
                }
                _ => return Err(format!("duplicate {key}").into()),
            }
        }
        let opt = Self { flags, refs };
        if swap {
            if !(1..=16).contains(&opt.refs.len())
                || !matches!(opt.get("--stage", "render"), "render" | "check" | "timing")
                || !matches!(opt.get("--fit", "exact"), "exact" | "cover")
                || opt.flags.contains_key("--text-rows")
            {
                return Err("Swap needs 1..16 ordered --ref images, --fit exact|cover and --stage check|render|timing".into());
            }
            for key in ["--guide", "--size", "--frames", "--checkpoint", "--prompt"] {
                if !opt.flags.contains_key(key) {
                    return Err(format!("missing Swap {key}").into());
                }
            }
            SwapModel::check_name(Path::new(opt.get("--checkpoint", "")))?;
            if opt.get("--stage", "render") == "timing" {
                if opt.flags.contains_key("-o") {
                    return Err("Swap --stage timing does not accept -o".into());
                }
            } else if !Path::new(opt.get("-o", ""))
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("mp4"))
            {
                return Err("Swap requires -o FILE.mp4".into());
            }
            return Ok(opt);
        }
        let stage = opt.get("--stage", "encode");
        if !matches!(stage, "plan" | "encode" | "forward") || !(1..=16).contains(&opt.refs.len()) {
            return Err("use --stage plan|encode|forward with 1..16 --ref images".into());
        }
        if stage != "plan" && !opt.flags.contains_key("--guide") {
            return Err("missing --guide video".into());
        }
        if stage == "forward" {
            if !opt.flags.contains_key("--prompt")
                || !opt.flags.contains_key("--checkpoint")
                || opt.flags.contains_key("--text-rows")
                || opt.get("--checkpoint", "") == "auto"
            {
                return Err(
                    "forward needs an explicit INT4 --checkpoint and --prompt, not --text-rows"
                        .into(),
                );
            }
        } else if [
            "--checkpoint",
            "--prompt",
            "--text-encoder",
            "--tokenizer",
            "--quant",
        ]
        .iter()
        .any(|k| opt.flags.contains_key(k))
        {
            return Err("DiT and text options require --stage forward".into());
        }
        Ok(opt)
    }
    fn get(&self, key: &str, default: &'a str) -> &'a str {
        self.flags.get(key).copied().unwrap_or(default)
    }
}

/// One local video stream, resampled to 24 fps. Do not loop a short source,
/// use an audio stream as a picture, or let the child inherit interactive stdin.
fn with_guide<T>(
    ffmpeg: &Path,
    path: &Path,
    clip: Clip,
    frames: usize,
    read: impl FnOnce(&mut dyn Read) -> Result<T>,
) -> Result<T> {
    let (w, h) = clip.size();
    with_video_filter(
        ffmpeg,
        path,
        frames,
        &format!("fps=24,scale={w}:{h}:flags=lanczos"),
        read,
    )
}
pub(super) fn with_video_filter<T>(
    ffmpeg: &Path,
    path: &Path,
    frames: usize,
    filter: &str,
    read: impl FnOnce(&mut dyn Read) -> Result<T>,
) -> Result<T> {
    let path = std::fs::canonicalize(path)?;
    if !path.is_file() {
        return Err("guide must be a local video file".into());
    }
    let mut child = Command::new(ffmpeg)
        .args([
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
        ])
        .arg(path)
        .args([
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-vf",
            filter,
            "-frames:v",
            &frames.to_string(),
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut stdout = child.stdout.take().expect("piped stdout");
    let result = read(&mut stdout);
    drop(stdout);
    if result.is_err() {
        let _ = child.kill();
    }
    let status = child.wait()?;
    let data = result?;
    if !status.success() {
        return Err(format!("guide decode failed: {status}").into());
    }
    Ok(data)
}
/// Probe the same first video and audio streams that FFmpeg maps. Count
/// decoded frames on the temporary MP4 before publishing it.
fn streams(probe: &Path, path: &Path, count: bool) -> Result<Value> {
    let mut cmd = Command::new(probe);
    cmd.args(["-v", "error", "-protocol_whitelist", "file,pipe"]);
    if count {
        cmd.arg("-count_frames");
    }
    let result = cmd.args(["-show_entries", "stream=codec_type,codec_name,width,height,sample_rate,channels,start_time,duration,nb_read_frames,avg_frame_rate:stream_tags=rotate:stream_side_data=rotation", "-of", "json"])
        .arg(path.canonicalize()?).stdin(Stdio::null()).output()?;
    if !result.status.success() || !result.stderr.is_empty() {
        return Err("ffprobe failed to read Swap media".into());
    }
    Ok(serde_json::from_slice(&result.stdout)?)
}

fn av(info: &Value) -> Result<(&Value, &Value)> {
    let streams = info["streams"].as_array().ok_or("missing media streams")?;
    let find = |kind: &str| streams.iter().find(|s| s["codec_type"] == kind);
    let v = find("video").ok_or("Swap requires a video stream")?;
    let a = find("audio").ok_or("Swap requires a soundtrack")?;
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
            "Swap requires synchronized mono or stereo audio (start offset <= 1 ms)".into(),
        );
    }
    Ok((v, a))
}

fn guide_filter(info: &Value, plan: &Remake, cover: bool) -> Result<String> {
    let (v, a) = av(info)?;
    // Decoders can emit the padding of the final AAC packet. Check signalled
    // durations as well as decoded lengths when the format provides them.
    for stream in [v, a] {
        if let Some(duration) = stream["duration"]
            .as_str()
            .and_then(|s| s.parse::<f64>().ok())
        {
            if !duration.is_finite() || duration + 0.001 < plan.target().frames as f64 / 24. {
                return Err(format!(
                    "Swap requires both guide streams to cover {} frames at 24 fps",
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

fn read_pcm(ffmpeg: &Path, guide: &Path, timing: SwapTiming, mono: bool) -> Result<Vec<f32>> {
    let pcm = decode_pcm(ffmpeg, guide, timing.guide_samples(), mono)?;
    timing.validate_pcm(&pcm)?;
    Ok(pcm)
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
        return Err("Swap guide audio decode failed".into());
    }
    parse_pcm(&result.stdout, n)
}

fn parse_pcm(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if bytes.len() != n * 8 {
        return Err(
            format!("incomplete Swap guide audio, need {n} stereo samples at 32 kHz").into(),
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
    // FFmpeg's native AAC-LC encoder uses 1024 samples per frame. The
    // container can signal priming and trim the final partial packet.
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
        return Err("Swap MP4 failed decoded frame count, format or A/V duration checks".into());
    }
    Ok(())
}

fn digest(values: &[f32]) -> String {
    format!("{:x}", Sha256::digest(bytemuck::cast_slice(values)))
}
fn describe(clip: Clip) -> Value {
    json!({"size":clip.size(),"frames":clip.frames(),"latent_frames":clip.latent_frames(),"rows":clip.rows(),"workspace_bytes":Encoder::workspace_bytes(clip)})
}

impl Options<'_> {
    // Only parsed check/render requests have an output capability. The same
    // option guards filesystem checks, mux probing and final delivery.
    fn swap_output(&self) -> Option<&Path> {
        self.flags.get("-o").map(Path::new)
    }
    fn ffmpeg(&self) -> PathBuf {
        self.flags
            .get("--ffmpeg")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("TELA_FFMPEG").map(PathBuf::from))
            .unwrap_or_else(|| "ffmpeg".into())
    }
    fn attention(&self) -> Result<VideoAttention> {
        Ok(match self.get("--quant", "attn=bf16") {
            "attn=bf16" => VideoAttention::Bf16,
            "attn=bf16-wmma" => VideoAttention::Bf16Wmma,
            "attn=int8" => VideoAttention::Int8,
            _ => return Err("expected --quant attn=bf16|bf16-wmma|int8".into()),
        })
    }
    fn swap_attention(&self) -> Result<VideoAttention> {
        match self.get("--quant", "attn=bf16") {
            "attn=ck-int8-tiled" if env!("TELA_COMPILED_ARCH") == "gfx1100" => {
                Ok(VideoAttention::KitchenInt8Tiled)
            }
            "attn=ck-int8-tiled" => Err("Swap ck-int8-tiled requires gfx1100".into()),
            _ => self
                .attention()
                .map_err(|_| "Swap expects --quant attn=bf16|bf16-wmma|int8|ck-int8-tiled".into()),
        }
    }
    fn plan(
        &self,
        g: tela_core::video::Geometry,
        text_rows: usize,
    ) -> Result<(Remake, Vec<Vec<u8>>)> {
        let guide_mp = self
            .flags
            .get("--guide-mp")
            .map(|s| s.parse::<f64>())
            .transpose()?;
        // Keep only compressed source images between preflight and VAE processing.
        let mut images = Vec::new();
        let mut dims = Vec::new();
        for file in &self.refs {
            let bytes = edit::read_image(file)?;
            let image = edit::decode_image(&bytes)?;
            dims.push((image.width() as usize, image.height() as usize));
            images.push(bytes);
        }
        let plan = Remake::plan(g, text_rows, guide_mp, &dims)?;
        Ok((plan, images))
    }
}
fn text_path_with(args: &[String], env: &dyn Fn(&str) -> Option<PathBuf>) -> Result<PathBuf> {
    studio::model_path_with(
        args,
        "--text-encoder",
        "TELA_TEXT_ENCODER",
        "text_encoders",
        &[studio::SWAP_TEXT_ENCODER],
        env,
    )
}
fn text_path(args: &[String]) -> Result<PathBuf> {
    text_path_with(args, &|key| std::env::var_os(key).map(PathBuf::from))
}
fn video_vae_with(
    args: &[String],
    env: &dyn Fn(&str) -> Option<PathBuf>,
) -> Result<MappedSafeTensors> {
    let path = studio::model_path_with(
        args,
        "--video-vae",
        "TELA_VIDEO_VAE",
        "vae",
        &[studio::SWAP_VIDEO_VAE],
        env,
    )?;
    Ok(MappedSafeTensors::open(path)?)
}
fn video_vae(args: &[String]) -> Result<MappedSafeTensors> {
    video_vae_with(args, &|key| std::env::var_os(key).map(PathBuf::from))
}
struct SwapModels {
    model: SwapModel,
    text_encoder: PathBuf,
    video_vae: MappedSafeTensors,
    audio_vae: MappedSafeTensors,
}
fn swap_models_with(args: &[String], env: &dyn Fn(&str) -> Option<PathBuf>) -> Result<SwapModels> {
    let checkpoint = studio::model_path_with(
        args,
        "--checkpoint",
        "TELA_VIDEO_DIT",
        "diffusion_models",
        &[],
        env,
    )?;
    let model = SwapModel::open(&checkpoint)?;
    let text_encoder = text_path_with(args, env)?;
    studio::check_swap_text_encoder(&text_encoder)?;
    let vae = studio::check_swap_video_vae(&studio::model_path_with(
        args,
        "--video-vae",
        "TELA_VIDEO_VAE",
        "vae",
        &[studio::SWAP_VIDEO_VAE],
        env,
    )?)?;
    let codec = studio::check_swap_audio_vae(&studio::model_path_with(
        args,
        "--audio-vae",
        "TELA_AUDIO_VAE",
        "vae",
        &[studio::SWAP_AUDIO_VAE],
        env,
    )?)?;
    Ok(SwapModels {
        model,
        text_encoder,
        video_vae: vae,
        audio_vae: codec,
    })
}
fn encode_visual(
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
    let start = Instant::now();
    let z = guide(plan.guide(), &encoder)?;
    if let Some(report) = report.as_deref_mut() {
        report["guide"]["decode_encode_ms"] = json!(start.elapsed().as_millis());
        report["guide"]["sha256"] = json!(digest(&z));
    }
    let mut inputs = vec![z];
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
        inputs.push(z);
    }
    drop(encoder);
    Ok(plan.condition(inputs, seed)?)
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

pub(super) fn run_swap(args: &[String]) -> Result<()> {
    if let Some(engine) = super::remake_routes::engine(args)? {
        if engine != tela_core::remake::RemakeEngine::ViggleSwap {
            return super::remake_routes::run(args, engine);
        }
        let clean = super::remake_routes::strip_default_engine(args);
        return run_swap_legacy(&clean);
    }
    run_swap_legacy(args)
}

fn run_swap_legacy(args: &[String]) -> Result<()> {
    let start = Instant::now();
    let opt = Options::parse(args)?;
    let preview_mode = video_hud::mode_from_args(args)?;
    let check = opt.get("--stage", "render") == "check";
    let out = opt.swap_output();
    if let Some(out) = out {
        if out
            .parent()
            .is_some_and(|p| !p.as_os_str().is_empty() && !p.is_dir())
            || out.try_exists()?
        {
            return Err("expected a new Swap output path in an existing directory".into());
        }
    }
    let (w, h) = opt
        .get("--size", "")
        .split_once('x')
        .ok_or("use --size WIDTHxHEIGHT")?;
    let timing = SwapTiming::new(w.parse()?, h.parse()?, opt.get("--frames", "").parse()?)?;
    let g = timing.grid();
    // Same gfx1100 LDS bound as audio_encode::steps_for (FP32 scores and
    // two 256-element arrays). Reject during --stage check as well.
    if timing.encoder_steps() > 65536 / 4 - 2 * 256 {
        return Err("Swap exceeds 15872 gfx1100 audio encoder steps".into());
    }
    if opt.get("--device", "0").parse::<i32>()? < 0 {
        return Err("invalid Swap device".into());
    }
    let seed = opt.get("--seed", "12345").parse::<u64>()?;
    let attention = opt.swap_attention()?;
    let guide = Path::new(opt.get("--guide", ""));
    if !guide.is_file() {
        return Err("missing local Swap guide".into());
    }
    if env!("TELA_COMPILED_ARCH") != "gfx1100" {
        return Err("remake-swap requires a gfx1100 build".into());
    }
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
    let (plan, images) = opt.plan(g, prompt.ids.len())?;
    let info = streams(&probe, guide, false)?;
    let filter = guide_filter(&info, &plan, opt.get("--fit", "exact") == "cover")?;
    eprintln!("Swap uses first {} frames at 24 fps ({} delivered), {} guide samples/channel, filter={filter}",g.frames,timing.frames(),timing.guide_samples());
    // Check the real 24 fps prefix before loading any GPU weights. `fps` does
    // not loop or clone a tail to reach -frames:v.
    with_video_filter(&ffmpeg, guide, g.frames, "fps=24,scale=2:2", |reader| {
        let mut bytes = vec![0; g.frames * 12];
        reader.read_exact(&mut bytes).map_err(|_| {
            format!(
                "Swap needs {} actual guide frames at 24 fps for {} output frames",
                g.frames,
                timing.frames()
            )
        })?;
        Ok(())
    })?;
    let pcm = read_pcm(&ffmpeg, guide, timing, av(&info)?.1["channels"] == 1)?;
    let SwapModels {
        model,
        text_encoder: te,
        video_vae: vae,
        audio_vae: codec,
    } = swap_models_with(args, &|key| std::env::var_os(key).map(PathBuf::from))?;
    let preflight_ms = start.elapsed().as_millis();
    if check {
        println!(
            "{}",
            json!({
                "ok":true, "stage":"check", "attention":attention.name(), "seed":seed,
                "video_render":false, "evaluations":0, "preflight_ms":preflight_ms,
                "requested_frames":timing.frames(), "sampling_frames":g.frames,
                "audio_ticks":g.audio_ticks, "encoder_steps":timing.encoder_steps(),
                "guide_samples":timing.guide_samples(), "output_samples":timing.output_samples(),
                "target_size":[g.width, g.height], "target_rows":g.target_rows(),
                "text_rows":plan.text(), "joint_rows":plan.rows(), "guide":describe(plan.guide()),
                "sheets":plan.sheets().iter().copied().map(describe).collect::<Vec<_>>()
            })
        );
        return Ok(());
    }
    let device = studio::select_device(args)?;
    let mut ui = if out.is_some() {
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
        Some(RoutePreview::new(
            hud,
            preview_mode,
            g.width / 16,
            g.height / 16,
        ))
    } else {
        None
    };
    let audio_start = Instant::now();
    // Only the codec pads the filtered wave. The original, unpadded pairs
    // remain available for the independent delivery track.
    let audio =
        tela_hip::audio_encode::encode_remake(&codec, &pcm, timing.encoder_steps(), g.audio_ticks)?;
    let audio_ms = audio_start.elapsed().as_millis();
    drop(codec);
    let visual_start = Instant::now();
    let mut guide_ms = 0;
    let visual = encode_visual(&vae, plan, images, seed, None, |clip, encoder| {
        let guide_start = Instant::now();
        let patches = with_video_filter(&ffmpeg, guide, clip.frames(), &filter, |reader| {
            Ok(encoder.encode(clip, reader, |i, n| eprintln!("Guide VAE {i}/{n}"))?)
        })?;
        guide_ms = guide_start.elapsed().as_millis();
        Ok(patches)
    })?;
    let visual_ms = visual_start.elapsed().as_millis();
    let condition = SwapCondition::new(visual, audio)?;
    let text_start = Instant::now();
    let text = encode_text(&te, model.weights(), &prompt)?;
    let text_ms = text_start.elapsed().as_millis();
    let input = SwapInput {
        timing,
        video_vae: vae,
        condition,
        text: &text,
        pcm,
        seed,
        attention,
    };
    let Some(out) = out else {
        println!("{}", model.timing(input)?);
        return Ok(());
    };
    let sampled = {
        let ui_ref = ui.as_mut().expect("render progress");
        let want_pixels = ui_ref.want_pixels();
        model.sample_observed(input, want_pixels, |ev| ui_ref.event(ev))?
    };
    let mut report = sampled.profile.clone();
    let delivery_start = Instant::now();
    video::write_swap(sampled, out, &ffmpeg, |path| {
        verify_mp4(&streams(&probe, path, true)?, timing)
    })?;
    if let Some(ui) = ui.as_mut() {
        ui.finish_success();
    }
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

pub(super) fn run(args: &[String]) -> Result<()> {
    let opt = Options::parse(args)?;
    let stage = opt.get("--stage", "encode");
    let (w, h) = opt
        .get("--size", "64x64")
        .split_once('x')
        .ok_or("use --size WIDTHxHEIGHT")?;
    let frames: usize = opt.get("--frames", "5").parse()?;
    let g = video::grid(w.parse()?, h.parse()?, frames)?;
    let seed = opt.get("--seed", "12345").parse::<u64>()?;
    let attention = opt.attention()?;
    let mut prompt = VisionPrompt::default();
    let text_rows = if stage == "forward" {
        let bpe = BpeTokenizer::from_dir(studio::tokenizer(args)?)?;
        let text = video::text(opt.get("--prompt", ""))?;
        if text.trim().is_empty() {
            return Err("expected nonempty prompt".into());
        }
        prompt.text(&bpe.encode(&text));
        prompt.ids.len()
    } else {
        opt.get("--text-rows", "8").parse()?
    };
    let (plan, images) = opt.plan(g, text_rows)?;
    let mut report = json!({"ok":true,"stage":stage,"video_render":false,"forced_audio":false,"evaluations":0,
        "target_size":[g.width,g.height],"requested_frames":frames,"sampling_frames":g.frames,"text_rows":text_rows,"joint_rows":plan.rows(),"references_encoded":false,
        "guide":describe(plan.guide()),"sheets":plan.sheets().iter().copied().map(describe).collect::<Vec<_>>()});
    if stage == "plan" {
        println!("{report}");
        return Ok(());
    }
    let guide = Path::new(opt.get("--guide", ""));
    if !guide.is_file() {
        return Err("missing guide video".into());
    }
    let ffmpeg = opt.ffmpeg();
    let dit = if stage == "forward" {
        let st = MappedSafeTensors::open(studio::model_path(
            args,
            "--checkpoint",
            "TELA_VIDEO_DIT",
            "diffusion_models",
            &[],
        )?)?;
        let model = VideoDit::inspect(&st)?;
        tela_hip::video_execution::VideoExecution::from_env()?.validate_model(&model)?;
        let te = text_path(args)?;
        Some((st, model, te))
    } else {
        None
    };
    let vae = video_vae(args)?;
    studio::select_device(args)?;
    let condition = encode_visual(
        &vae,
        plan,
        images,
        seed,
        Some(&mut report),
        |clip, encoder| {
            with_guide(&ffmpeg, guide, clip, clip.frames(), |reader| {
                Ok(encoder.encode(clip, reader, |i, n| eprintln!("Guide VAE {i}/{n}"))?)
            })
        },
    )?;
    drop(vae);
    report["references_encoded"] = json!(true);
    report["condition_sha256"] = json!(digest(condition.patches()));
    if let Some((st, model, te)) = dit {
        let start = Instant::now();
        let text = encode_text(&te, &st, &prompt)?;
        report["text_ms"] = json!(start.elapsed().as_millis());
        let x = Latents {
            video: noise(g.video_rows * 96, 0, seed),
            audio: noise(g.audio_ticks * 64, 1, seed),
        };
        let t = Timestep {
            video: 1.,
            audio: 1.,
            audio_scale: 1.,
        };
        let start = Instant::now();
        let out = video_forward::evaluate_remake(
            &st,
            &model,
            &condition,
            &text,
            &x,
            t,
            attention,
            |i| {
                if i % 10 == 0 {
                    eprintln!("Remake probe {i}/50");
                }
            },
        )?;
        report["forward_ms"] = json!(start.elapsed().as_millis());
        report["evaluations"] = json!(1);
        report["attention"] = json!(format!("{attention:?}"));
        report["video"] = video_check::summary(
            &x.video,
            &out.video,
            &[24, g.latent_frames, g.height / 16, g.width / 16],
        )?;
        report["audio"] = video_check::summary(&x.audio, &out.audio, &[32, 2, g.audio_ticks])?;
    }
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn flags(s: &str) -> Vec<String> {
        format!("tela remake-probe {s}")
            .split_whitespace()
            .map(str::to_owned)
            .collect()
    }
    fn swap_args(extra: &str) -> Vec<String> {
        format!("tela remake-swap --guide drive.mp4 --ref b.png --ref a.png --size 128x96 --frames 120 --checkpoint viggle-remake-swap-int4.safetensors --prompt replace -o out.mp4 {extra}")
            .split_whitespace().map(str::to_owned).collect()
    }
    #[test]
    fn timing_is_explicit_and_has_no_output_or_mux_target() -> Result<()> {
        for stage in ["", "--stage check", "--stage render"] {
            let mut args = swap_args(stage);
            assert_eq!(
                Options::parse(&args)?.swap_output(),
                Some(Path::new("out.mp4"))
            );
            args.retain(|v| !matches!(v.as_str(), "-o" | "out.mp4"));
            assert!(Options::parse(&args).is_err());
        }
        let mut args = swap_args("--stage timing");
        assert!(Options::parse(&args).is_err());
        args.retain(|v| !matches!(v.as_str(), "-o" | "out.mp4"));
        let opt = Options::parse(&args)?;
        assert_eq!(opt.swap_output(), None);
        assert_eq!(opt.swap_attention()?, VideoAttention::Bf16);
        for bad in [
            "--stage render",
            "--steps 2",
            "--output x.mp4",
            "-o x.json",
            "--cfg 2",
        ] {
            let mut invalid = args.clone();
            invalid.extend(bad.split_whitespace().map(str::to_owned));
            assert!(Options::parse(&invalid).is_err());
        }
        assert!(Options::parse(&flags("--stage timing --guide a --ref b")).is_err());
        Ok(())
    }

    #[test]
    fn swap_preview_flag_is_optional_and_validated() -> Result<()> {
        for mode in ["on", "off", "auto", "ansi", "ascii"] {
            let args = swap_args(&format!("--preview {mode}"));
            let opt = Options::parse(&args)?;
            assert_eq!(opt.get("--preview", "auto"), mode);
            let resolved = video_hud::mode_from_args(&args)?;
            match mode {
                "on" | "ansi" => assert_eq!(resolved, Mode::Ansi),
                "off" => assert_eq!(resolved, Mode::Off),
                "ascii" => assert_eq!(resolved, Mode::Ascii),
                "auto" => assert!(matches!(resolved, Mode::Off | Mode::Ansi | Mode::Ascii)),
                _ => unreachable!(),
            }
        }
        let legacy = swap_args("");
        assert!(Options::parse(&legacy)?.swap_output().is_some());
        assert!(video_hud::mode_from_args(&legacy).is_ok());
        let check = swap_args("--stage check");
        assert!(Options::parse(&check)?.swap_output().is_some());
        assert!(video_hud::mode_from_args(&check).is_ok());
        let mut timing = swap_args("--stage timing");
        timing.retain(|v| !matches!(v.as_str(), "-o" | "out.mp4"));
        assert_eq!(Options::parse(&timing)?.swap_output(), None);
        assert!(video_hud::mode_from_args(&timing).is_ok());
        let bad = swap_args("--preview bogus");
        assert!(Options::parse(&bad).is_ok());
        let err = video_hud::mode_from_args(&bad).unwrap_err();
        assert!(err.contains("--preview"), "{err}");
        Ok(())
    }

    #[test]
    fn swap_check_and_render_reject_incomplete_inputs_before_device_selection() {
        for stage in ["check", "render"] {
            let mut args = swap_args(&format!("--stage {stage}"));
            let guide = args.iter_mut().find(|v| v.as_str() == "drive.mp4").unwrap();
            *guide = "missing-dir/no-guide.mp4".into();
            let out = args.iter_mut().find(|v| v.as_str() == "out.mp4").unwrap();
            *out = std::env::current_exe()
                .unwrap()
                .with_file_name(format!("swap-{}.mp4", getrandom::u64().unwrap()))
                .to_string_lossy()
                .into_owned();
            let error = run_swap(&args).unwrap_err();
            assert!(error.to_string().contains("missing local Swap guide"));
            *args.iter_mut().find(|v| v.as_str() == "128x96").unwrap() = "64x64".into();
            *args.iter_mut().find(|v| v.as_str() == "120").unwrap() = "9600".into();
            assert!(run_swap(&args).unwrap_err().to_string().contains("15872"));
        }
    }
    #[test]
    fn swap_dense_attention_is_opt_in_and_probe_stays_unchanged() -> Result<()> {
        assert_eq!(
            Options::parse(&swap_args(""))?.swap_attention()?,
            VideoAttention::Bf16
        );
        for mode in ["bf16", "bf16-wmma", "int8", "ck-int8-tiled"] {
            let args = swap_args(&format!("--quant attn={mode}"));
            let opt = Options::parse(&args)?;
            if mode == "ck-int8-tiled" && env!("TELA_COMPILED_ARCH") != "gfx1100" {
                assert!(opt.swap_attention().is_err());
            } else {
                assert_eq!(opt.swap_attention()?.name(), mode);
            }
        }
        for mode in ["ck-sol", "ck-sol-tiled", "ck-int8", "spark", "auto"] {
            let args = swap_args(&format!("--quant attn={mode}"));
            assert!(Options::parse(&args)?.swap_attention().is_err());
        }
        let args = flags("--stage forward --ref a --guide g --prompt p --checkpoint c --quant attn=ck-int8-tiled");
        assert!(Options::parse(&args)?.attention().is_err());
        Ok(())
    }

    #[test]
    fn swap_is_explicit_and_rejects_incompatible_workflows() {
        let mut bad = swap_args("");
        *bad.last_mut().unwrap() = "out.png".into();
        assert!(Options::parse(&bad).is_err());
        let mut bad = swap_args("");
        let model = bad
            .iter_mut()
            .find(|s| s.ends_with(".safetensors"))
            .unwrap();
        *model = "minimax-h3-ref2va-int4.safetensors".into();
        assert!(Options::parse(&bad).is_err());
        let args = swap_args("--stage check --fit cover --guide-mp 0.28");
        let opt = Options::parse(&args).unwrap();
        assert_eq!(opt.refs, ["b.png", "a.png"]);
        for s in [
            "--stage forward",
            "--stage plan",
            "--text-rows 1",
            "--fit stretch",
            "--guide other.mp4",
            "--steps 6",
            "--cfg 1",
            "--lora a",
            "--preset pika",
            "--pins 1",
            "--audio generate",
            "--audio none",
            "--prompt-neg test",
            "--first-frame x",
            "--step-cache tea",
            "--shift 6/3",
            "--ref",
        ] {
            assert!(Options::parse(&swap_args(s)).is_err(), "{s}");
        }
        for key in [
            "--guide",
            "--prompt",
            "--checkpoint",
            "--frames",
            "--size",
            "-o",
        ] {
            let mut args = swap_args("");
            let at = args.iter().position(|s| s == key).unwrap();
            args.drain(at..at + 2);
            assert!(Options::parse(&args).is_err(), "{key}");
        }
        assert!(Options::parse(&swap_args(&"--ref x ".repeat(15))).is_err());
        assert!(Options::parse(&swap_args("--quant attn=ck-sol"))
            .unwrap()
            .swap_attention()
            .is_err());
        assert!(Options::parse(&flags("--stage plan --ref a -o out.mp4")).is_err());
    }
    #[test]
    fn swap_pcm_is_exact_little_endian_interleaved_stereo() {
        let timing = SwapTiming::new(64, 64, 22).unwrap();
        let mut raw = [0.25f32.to_le_bytes(), (-0.5f32).to_le_bytes()]
            .concat()
            .repeat(timing.guide_samples());
        let pcm = parse_pcm(&raw, timing.guide_samples()).unwrap();
        assert_eq!(&pcm[..4], &[0.25, -0.5, 0.25, -0.5]);
        assert!(parse_pcm(&raw[..raw.len() - 1], timing.guide_samples()).is_err());
        raw[..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(parse_pcm(&raw, timing.guide_samples()).is_err());
        raw.fill(0);
        assert!(timing
            .validate_pcm(&parse_pcm(&raw, timing.guide_samples()).unwrap())
            .is_err());
    }
    // Report sample-aligned similarity, not hashes: AAC is lossy. Compare each
    // channel independently so a swap or muted side cannot hide in a downmix.
    fn check_soundtrack(source: &[f32], decoded: &[f32]) -> Result<()> {
        if source.len() != decoded.len() || !source.len().is_multiple_of(2) || source.is_empty() {
            return Err("mismatched audio sample counts".into());
        }
        for side in 0..2 {
            let (mut power, mut output, mut cross) = (0., 0., 0.);
            for (&a, &b) in source.iter().zip(decoded).skip(side).step_by(2) {
                let (a, b) = (f64::from(a), f64::from(b));
                power += a * a;
                output += b * b;
                cross += a * b;
            }
            let correlation = cross / (power * output).sqrt();
            let gain = (output / power).sqrt();
            eprintln!("channel={side} zero_lag={correlation:.6} rms_ratio={gain:.6}");
            if !(correlation >= 0.98 && (0.90..=1.10).contains(&gain)) {
                return Err("decoded soundtrack content, alignment or gain mismatch".into());
            }
        }
        Ok(())
    }

    #[test]
    fn swap_soundtrack_check_rejects_delay_mixdown_and_gain_changes() {
        let original: Vec<f32> = (0..3200)
            .flat_map(|i| {
                let t = i as f32 * std::f32::consts::TAU / 32000.;
                [(t * 440.).sin(), 0.7 * (t * 733.).cos()]
            })
            .collect();
        assert!(check_soundtrack(&original, &original).is_ok());
        let mut delayed = original.clone();
        delayed.rotate_right(2 * 32);
        assert!(check_soundtrack(&original, &delayed).is_err());
        let mut mono = original.clone();
        for lr in mono.as_chunks_mut::<2>().0 {
            lr[1] = lr[0];
        }
        assert!(check_soundtrack(&original, &mono).is_err());
        assert!(check_soundtrack(
            &original,
            &original.iter().map(|x| x * 0.75).collect::<Vec<_>>()
        )
        .is_err());
    }

    #[test]
    #[ignore = "requires an authorized guide and completed Swap MP4, FFmpeg and ffprobe"]
    fn swap_decoded_mp4_matches_guide_soundtrack() -> Result<()> {
        let guide = PathBuf::from(std::env::var("TELA_SWAP_GUIDE")?);
        let movie = PathBuf::from(std::env::var("TELA_SWAP_MP4")?);
        let size = std::env::var("TELA_SWAP_SIZE")?;
        let (w, h) = size.split_once('x').ok_or("expected WIDTHxHEIGHT")?;
        let timing = SwapTiming::new(
            w.parse()?,
            h.parse()?,
            std::env::var("TELA_SWAP_FRAMES")?.parse()?,
        )?;
        let ffmpeg = Path::new("ffmpeg");
        let probe = Path::new("ffprobe");
        verify_mp4(&streams(probe, &movie, true)?, timing)?;
        let mono = av(&streams(probe, &guide, false)?)?.1["channels"] == 1;
        let original = read_pcm(ffmpeg, &guide, timing, mono)?;
        let delivered = timing.output_samples();
        let decoded = decode_pcm(ffmpeg, &movie, delivered, false)?;
        eprintln!("frames={} samples/channel={delivered}", timing.frames());
        check_soundtrack(&original[..delivered * 2], &decoded)
    }
    fn media() -> Value {
        json!({"streams":[
            {"codec_type":"video","width":128,"height":96,"start_time":"0.0","duration":"5.0","avg_frame_rate":"24/1","codec_name":"h264","nb_read_frames":"120"},
            {"codec_type":"audio","channels":2,"sample_rate":"32000","start_time":"0.0","duration":"5.0","codec_name":"aac","nb_read_frames":"157"}
        ]})
    }
    #[test]
    fn swap_portrait_uses_one_multiview_sheet_and_explicit_fit() -> Result<()> {
        let args: Vec<_> = "tela remake-swap --stage check --guide drive.mp4 --ref sheet.png --size 288x512 --frames 39 --checkpoint viggle-remake-swap-int4.safetensors --prompt replace -o out.mp4"
            .split_whitespace().map(str::to_owned).collect();
        let opt = Options::parse(&args)?;
        assert_eq!(opt.refs, ["sheet.png"]);
        let timing = SwapTiming::new(288, 512, 39)?;
        assert_eq!(
            timing.prefix(opt.refs.len()),
            [
                "<Video 1>: ",
                "<0.2 seconds>",
                "<1.2 seconds>",
                "<Picture 1>: "
            ]
        );
        let plan = Remake::plan(timing.grid(), 8, None, &[(1536, 512)])?;
        assert_eq!(plan.sheets().len(), 1);
        assert_eq!(plan.sheets()[0].size(), (864, 288));
        let mut info = media();
        let v = &mut info["streams"][0];
        v["width"] = json!(1920);
        v["height"] = json!(1080);
        v["side_data_list"] = json!([{"rotation": -90}]);
        assert_eq!(
            guide_filter(&info, &plan, false)?,
            "fps=24,scale=288:512:flags=lanczos"
        );
        info["streams"][0]["height"] = json!(1024);
        assert!(guide_filter(&info, &plan, false).is_err());
        assert!(guide_filter(&info, &plan, true)?.ends_with("crop=288:512"));
        Ok(())
    }
    #[test]
    fn swap_guide_needs_synchronized_sound_and_explicit_crop() {
        let g = SwapTiming::new(128, 96, 120).unwrap().grid();
        let p = Remake::plan(g, 8, None, &[(1, 1)]).unwrap();
        let mut info = media();
        assert!(guide_filter(&info, &p, false).is_err());
        info["streams"][0]["duration"] = json!("5.166667");
        assert!(guide_filter(&info, &p, false).is_err());
        info["streams"][1]["duration"] = json!("5.166667");
        assert_eq!(
            guide_filter(&info, &p, false).unwrap(),
            "fps=24,scale=128:96:flags=lanczos"
        );
        info["streams"][0]["height"] = json!(72);
        assert!(guide_filter(&info, &p, false).is_err());
        assert!(guide_filter(&info, &p, true)
            .unwrap()
            .contains("crop=128:96"));
        info["streams"][1]["start_time"] = json!("0.12");
        assert!(av(&info).is_err());
        info["streams"][1]["start_time"] = json!("0");
        info["streams"][1]["channels"] = json!(6);
        assert!(av(&info).is_err());
        info["streams"].as_array_mut().unwrap().pop();
        assert!(av(&info).is_err());
        assert!(av(&json!({"streams":[media()["streams"][1]]})).is_err());
    }
    #[test]
    fn swap_publish_requires_decoded_frames_and_original_duration() {
        let timing = SwapTiming::new(128, 96, 120).unwrap();
        verify_mp4(&media(), timing).unwrap();
        for (index, field, bad) in [
            (0, "nb_read_frames", "119"),
            (0, "nb_read_frames", "124"),
            (1, "nb_read_frames", "0"),
            (1, "nb_read_frames", "17"),
            (0, "avg_frame_rate", "25/1"),
            (0, "codec_name", "hevc"),
            (1, "codec_name", "mp3"),
            (1, "sample_rate", "48000"),
            (1, "duration", "4.9"),
            (0, "duration", "5.16667"),
            (1, "start_time", "0.033"),
        ] {
            let mut info = media();
            info["streams"][index][field] = json!(bad);
            assert!(verify_mp4(&info, timing).is_err(), "{field} {bad}");
        }
    }
    #[test]
    fn explicit_remake_stages_and_ordered_images() {
        let args = flags("--stage plan --ref b.png --ref a.png --guide-mp 0.28");
        assert_eq!(Options::parse(&args).unwrap().refs, ["b.png", "a.png"]);
        for s in [
            "--ref a.png",
            "--guide a.mp4",
            "--ref x --guide x --stage render",
            "--ref a --guide x --guide y",
            "--ref a --guide x --audio generate",
            "--ref a --guide x --stage forward --prompt x",
            "--ref a --guide x --stage forward --checkpoint m --prompt x --text-rows 5",
            "--ref a --guide x --checkpoint m",
            "--stage plan --ref a --steps 6",
            "--stage plan --ref a --frames",
        ] {
            assert!(Options::parse(&flags(s)).is_err(), "{s}");
        }
    }
    #[test]
    #[ignore = "needs FFmpeg, no weights or GPU"]
    fn guide_reader_resamples_and_reaps() -> Result<()> {
        let root = std::env::temp_dir().join(format!("tela-guide-{}", getrandom::u64().unwrap()));
        std::fs::create_dir(&root)?;
        let src = root.join("短片 test.mp4");
        let ffmpeg = Path::new("ffmpeg");
        let ok = Command::new(ffmpeg)
            .args([
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=96x64:rate=30:duration=1",
                "-c:v",
                "libx264",
            ])
            .arg(&src)
            .status()?;
        assert!(ok.success());
        let clip = Clip::new(64, 32, 24)?;
        let bytes = with_guide(ffmpeg, &src, clip, clip.frames(), |r| {
            let mut buf = Vec::new();
            r.read_to_end(&mut buf)?;
            Ok(buf)
        })?;
        let n = clip.frame_bytes();
        assert_eq!(bytes.len(), 24 * n);
        assert_ne!(&bytes[..n], &bytes[23 * n..]);
        let too_long = with_guide(ffmpeg, &src, Clip::new(64, 32, 39)?, 39, |r| {
            Ok(r.read_exact(&mut vec![0u8; 39 * n])?)
        });
        assert!(too_long.is_err());
        let stopped: Result<()> = with_guide(ffmpeg, &src, clip, clip.frames(), |_| {
            Err("interrupted".into())
        });
        assert_eq!(stopped.unwrap_err().to_string(), "interrupted");
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
    fn empty_safetensors() -> Vec<u8> {
        let header = b"{}";
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes
    }
    fn model_args(pairs: &[(&str, &str)]) -> Vec<String> {
        let mut args = vec!["tela".to_owned(), "remake-swap".to_owned()];
        for (key, value) in pairs {
            args.push((*key).into());
            args.push((*value).into());
        }
        args
    }
    #[test]
    fn swap_cli_accepts_explicit_model_paths_and_rejects_edit_names() -> Result<()> {
        let args = swap_args(
            "--stage check --text-encoder te.safetensors --video-vae vae.safetensors --audio-vae audio.safetensors --tokenizer tok --models root",
        );
        let opt = Options::parse(&args)?;
        assert_eq!(opt.get("--text-encoder", ""), "te.safetensors");
        assert_eq!(opt.get("--video-vae", ""), "vae.safetensors");
        assert_eq!(opt.get("--audio-vae", ""), "audio.safetensors");
        assert_eq!(opt.get("--tokenizer", ""), "tok");
        assert_eq!(opt.get("--models", ""), "root");
        let mut bad = swap_args("");
        let model = bad
            .iter_mut()
            .find(|s| s.ends_with(".safetensors"))
            .unwrap();
        *model = "viggle-remake-edit-int4.safetensors".into();
        assert!(Options::parse(&bad).is_err());
        Ok(())
    }
    #[test]
    fn swap_text_encoder_flag_models_and_environment_interoperate() {
        let root = std::env::temp_dir().join(format!(
            "tela-swap-te-{}-{}",
            std::process::id(),
            getrandom::u64().unwrap()
        ));
        let models = root.join("models");
        let enc = models.join("text_encoders");
        std::fs::create_dir_all(&enc).unwrap();
        let default_te = enc.join(studio::SWAP_TEXT_ENCODER);
        let explicit_te = root.join("explicit.safetensors");
        let env_te = root.join("env.safetensors");
        for path in [&default_te, &explicit_te, &env_te] {
            std::fs::write(path, empty_safetensors()).unwrap();
        }
        let no_env = |_: &str| None;
        let models_arg = models.to_string_lossy().into_owned();
        let by_models = model_args(&[("--models", &models_arg)]);
        assert_eq!(text_path_with(&by_models, &no_env).unwrap(), default_te);
        let explicit_arg = explicit_te.to_string_lossy().into_owned();
        let by_flag = model_args(&[("--models", &models_arg), ("--text-encoder", &explicit_arg)]);
        assert_eq!(text_path_with(&by_flag, &no_env).unwrap(), explicit_te);
        let env_only = |key: &str| (key == "TELA_TEXT_ENCODER").then(|| env_te.clone());
        let root_arg = root.to_string_lossy().into_owned();
        let bare = model_args(&[("--models", &root_arg)]);
        assert_eq!(text_path_with(&bare, &env_only).unwrap(), env_te);
        let err = text_path_with(&bare, &no_env).unwrap_err().to_string();
        assert!(
            err.contains("TELA_TEXT_ENCODER") && err.contains("--text-encoder"),
            "{err}"
        );
        let err = studio::check_swap_text_encoder(&explicit_te)
            .unwrap_err()
            .to_string();
        assert!(err.contains("model.layers.0"), "{err}");
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn swap_model_preflight_rejects_missing_and_wrong_architecture_without_gpu() {
        let root = std::env::temp_dir().join(format!(
            "tela-swap-models-{}-{}",
            std::process::id(),
            getrandom::u64().unwrap()
        ));
        std::fs::create_dir(&root).unwrap();
        let no_env = |_: &str| None;
        let missing = root.join("absent.safetensors");
        let missing_arg = missing.to_string_lossy().into_owned();
        let args = model_args(&[("--checkpoint", &missing_arg)]);
        let err = swap_models_with(&args, &no_env).err().unwrap().to_string();
        assert!(err.contains("--checkpoint file not found"), "{err}");
        for name in [
            "viggle-remake-edit-int4.safetensors",
            "minimax-h3-ref2va-int4.safetensors",
        ] {
            let path = root.join(name);
            std::fs::write(&path, empty_safetensors()).unwrap();
            let value = path.to_string_lossy().into_owned();
            let args = model_args(&[("--checkpoint", &value)]);
            let err = swap_models_with(&args, &no_env).err().unwrap().to_string();
            assert!(
                err.contains(
                    "remake-swap requires --checkpoint viggle-remake-swap-int4.safetensors"
                ),
                "{err}"
            );
        }
        let swap = root.join("viggle-remake-swap-int4.safetensors");
        let swap_arg = swap.to_string_lossy().into_owned();
        let args = model_args(&[("--checkpoint", &swap_arg)]);
        std::fs::write(&swap, empty_safetensors()).unwrap();
        let err = swap_models_with(&args, &no_env).err().unwrap().to_string();
        assert!(err.contains("missing video tensor adaln_t_table"), "{err}");
        std::fs::write(&swap, b"not safetensors").unwrap();
        let err = swap_models_with(&args, &no_env).err().unwrap().to_string();
        assert!(err.contains("header") || err.contains("short"), "{err}");
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn swap_check_and_render_require_new_output_path_and_gfx1100_build() {
        let dir = std::env::temp_dir().join(format!(
            "tela-swap-out-{}-{}",
            std::process::id(),
            getrandom::u64().unwrap()
        ));
        std::fs::create_dir(&dir).unwrap();
        let existing = dir.join("exists.mp4");
        std::fs::write(&existing, b"occupied").unwrap();
        for stage in ["check", "render"] {
            let mut args = swap_args(&format!("--stage {stage}"));
            let out = args.iter().position(|v| v == "out.mp4").unwrap();
            args[out] = existing.to_string_lossy().into_owned();
            let err = run_swap(&args).unwrap_err().to_string();
            assert!(err.contains("new Swap output path"), "{stage}: {err}");
            let mut args = swap_args(&format!("--stage {stage}"));
            let out = args.iter().position(|v| v == "out.mp4").unwrap();
            args[out] = dir
                .join("missing-dir/out.mp4")
                .to_string_lossy()
                .into_owned();
            let err = run_swap(&args).unwrap_err().to_string();
            assert!(err.contains("new Swap output path"), "{stage}: {err}");
        }
        let guide = dir.join("guide.mp4");
        std::fs::write(&guide, b"x").unwrap();
        let mut args = swap_args("--stage check");
        let at = args.iter().position(|v| v == "drive.mp4").unwrap();
        args[at] = guide.to_string_lossy().into_owned();
        let out = args.iter().position(|v| v == "out.mp4").unwrap();
        args[out] = dir.join("new.mp4").to_string_lossy().into_owned();
        let err = run_swap(&args).unwrap_err().to_string();
        if env!("TELA_COMPILED_ARCH") == "gfx1100" {
            assert!(!err.contains("requires a gfx1100 build"), "{err}");
        } else {
            assert!(err.contains("requires a gfx1100 build"), "{err}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn refmod_is_rejected_with_readable_error() {
        for call in [
            flags("--stage plan --ref a --guide g --refmod hero"),
            swap_args("--refmod hero"),
        ] {
            let err = Options::parse(&call).err().unwrap().to_string();
            assert!(
                err.contains("remake does not support --refmod yet"),
                "{err}"
            );
            assert!(err.contains("standard FL2VA/Ref2VA"), "{err}");
        }
    }
}
