//! Lossless H3 video dubbing (`tela render --dub VIDEO`).
//!
//! The source video is condition input only. Its coded stream is copied into
//! the MP4 output (`-c:v copy`) and a newly sampled H3 audio latent is decoded
//! and re-encoded as AAC. There is no original-audio copy, TTS, silence or
//! FFmpeg-only fallback path.
use super::{encode_prompt, ram, session::Result, studio, video, BpeTokenizer, VisionPrompt};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};
use tela_core::{
    video::{self as core_video, Geometry, VideoDit},
    video_encoder::Clip,
    MappedSafeTensors,
};
use tela_hip::{
    audio_decode,
    video_encode::Encoder,
    video_execution::VideoPreset,
    video_forward::{SampleOptions, StepCache, VideoAttention},
};

pub(super) fn supported(compiled_arch: &str) -> bool {
    compiled_arch == "gfx1100"
}

const AUDIO_RATE: usize = 32000;
const MAX_JOINT_ROWS: usize = 65535;
const MAX_TARGET_ROWS: usize = 65023;

#[derive(Debug, Clone)]
struct DubJob {
    source: PathBuf,
    out: PathBuf,
    prompt: String,
    negative: Option<String>,
    size: Option<(usize, usize)>,
    steps: usize,
    seed: u64,
    shift: [f32; 2],
    cfg: f32,
    vram: Option<usize>,
    attention: VideoAttention,
    ffmpeg: PathBuf,
    ffprobe: Option<PathBuf>,
}

fn parse_attention(v: &str) -> Result<VideoAttention> {
    match v {
        "attn=bf16" => Ok(VideoAttention::Bf16),
        "attn=bf16-wmma" => Ok(VideoAttention::Bf16Wmma),
        "attn=int8" => Ok(VideoAttention::Int8),
        "attn=ck-int8" if env!("TELA_COMPILED_ARCH") == "gfx1100" => {
            Ok(VideoAttention::KitchenInt8)
        }
        "attn=ck-int8-tiled" if env!("TELA_COMPILED_ARCH") == "gfx1100" => {
            Ok(VideoAttention::KitchenInt8Tiled)
        }
        "attn=ck-sol" if env!("TELA_COMPILED_ARCH") == "gfx1100" => Ok(VideoAttention::KitchenSol),
        "attn=ck-sol-tiled" if env!("TELA_COMPILED_ARCH") == "gfx1100" => {
            Ok(VideoAttention::KitchenSolTiled)
        }
        _ => Err(format!("unsupported dub attention {v}").into()),
    }
}

fn parse_size(v: &str) -> Result<(usize, usize)> {
    let lower = v.to_ascii_lowercase();
    let (w, h) = lower
        .split_once('x')
        .ok_or("use --size WIDTHxHEIGHT for dub conditioning")?;
    let w = w.parse::<usize>()?;
    let h = h.parse::<usize>()?;
    validate_grid_dims(w, h)?;
    Ok((w, h))
}

fn parse(args: &[String]) -> Result<DubJob> {
    if args.get(1).map(String::as_str) != Some("render") {
        return Err("dub requires `tela render`".into());
    }
    let mut seen = HashSet::new();
    let mut source = None;
    let mut out = None;
    let mut size = None;
    let mut attention = None;
    for pair in args[2..].chunks(2) {
        if pair.len() != 2 || pair[1].starts_with("--") {
            return Err(format!("missing value for {}", pair[0]).into());
        }
        let (key, v) = (pair[0].as_str(), pair[1].as_str());
        if key == "--quant" {
            if v.starts_with("attn=") {
                let mode = parse_attention(v)?;
                if attention.replace(mode).is_some() {
                    return Err("duplicate video attention option".into());
                }
            } else if matches!(
                v,
                "dit=w4a8"
                    | "dit=auto"
                    | "dit=int8"
                    | "dit=bf16"
                    | "text=int8"
                    | "text=auto"
                    | "vae-video-enc=int8"
                    | "vae-video-enc=fp16"
                    | "vae-video-dec=int8"
                    | "vae-video-dec=int8:bf16"
                    | "vae-video-dec=fp16"
                    | "vae-video-dec=int4"
            ) {
            } else {
                return Err(format!("unsupported dub quant option {v}").into());
            }
            continue;
        }
        if !seen.insert(key.to_owned()) {
            return Err(format!("duplicate {key}").into());
        }
        match key {
            "--dub" => {
                if v.is_empty() {
                    return Err("missing --dub video path".into());
                }
                source = Some(PathBuf::from(v));
            }
            "-o" | "--output" | "--out" => {
                if out.is_some() {
                    return Err("duplicate output option".into());
                }
                out = Some(PathBuf::from(v));
            }
            "--audio-vae" | "--crf" | "--models" | "--device" | "--prompt" | "--prompt-neg"
            | "--text-encoder" | "--tokenizer" | "--video-vae" | "--checkpoint" | "--seed"
            | "--steps" | "--cfg" | "--vram-budget" | "--ram-budget" | "--shift" | "--ffmpeg"
            | "--ffprobe" | "--preview-dir" | "--video-vae-decode" | "--qkv-chunk"
            | "--preload-codecs" | "--cuda-graph" | "--spill-dir" | "--gpu-limit"
            | "--ref-vlm-drop" => (),
            "--audio" => match v {
                "generate" => (),
                "none" | "forced" | "auto" => {
                    return Err(format!(
                        "dub always generates a new soundtrack; --audio {v} is unsupported"
                    )
                    .into())
                }
                _ => return Err(format!("unsupported dub --audio {v}").into()),
            },
            "--lora" => {
                if v != "none" {
                    return Err("dub does not accept LoRA adapters; use --lora none".into());
                }
            }
            "--sampler" => match v {
                "auto" | "euler" => (),
                "lcm" => {
                    return Err("dub uses Euler sampling only; --sampler lcm is unsupported".into())
                }
                _ => return Err(format!("unsupported dub sampler {v}").into()),
            },
            "--pix-fmt" => {
                if !matches!(v, "yuv420p" | "yuv444p") {
                    return Err(format!("unsupported dub pixel format {v}").into());
                }
            }
            "--preview" => {
                if !matches!(v, "on" | "off" | "auto" | "ascii" | "ansi") {
                    return Err(format!("unsupported dub preview option {v}").into());
                }
            }
            "--spark" if v == "off" => (),
            "--spark" => {
                return Err(format!(
                    "dub does not support Spark sparse attention; --spark {v} is unsupported"
                )
                .into())
            }
            "--video-preset" => {
                if !matches!(v, "default" | "none" | "off") {
                    return Err(format!(
                        "dub disallows video presets; --video-preset {v} is unsupported"
                    )
                    .into());
                }
            }
            "--step-cache" => {
                if v != "off" {
                    return Err("dub requires --step-cache off".into());
                }
            }
            "--step-cache-thresh" | "--step-cache-alpha" => {
                let value = v.parse::<f32>()?;
                if !value.is_finite() {
                    return Err(format!("{key} must be finite").into());
                }
                return Err(format!("dub requires --step-cache off; {key} is unsupported").into());
            }
            "--size" => size = Some(parse_size(v)?),
            "--frames" => return Err("dub keeps all source frames; --frames is unsupported".into()),
            "--extend" => return Err("dub and --extend are mutually exclusive".into()),
            "--upscaler" if matches!(v, "off" | "none") => (),
            "--upscaler" => {
                return Err(
                    "--dub disallows video modifier --upscaler (chained pixel upscaling cannot be combined with --dub)"
                        .into(),
                )
            }
            "--first-frame" | "--last-frame" | "--ref" | "--ref-edge" | "--ref-sizing"
            | "--refmod" | "--canvas" | "--mask" | "--denoise" | "--diff-diffusion"
            | "--facefix" | "--latent-upscaler" | "--controlnet"
            | "--control-media" | "--dwd-adapter" | "--shots" | "--guide" | "--swap-engine"
            | "--pins" | "--keyframe-until" => {
                return Err(format!("dub disallows video modifier {key}").into())
            }
            "--knots" => return Err("dub uses the Euler schedule; --knots is unsupported".into()),
            _ => return Err(format!("unsupported H3 dub option {key} {v}").into()),
        }
    }
    let source = source.ok_or("dub requires --dub VIDEO")?;
    let out = out.ok_or("dub requires -o FILE.mp4")?;
    if !out
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("mp4"))
    {
        return Err("expected .mp4 output".into());
    }
    let get = |k: &str, d: &str| super::str_arg(args, k).unwrap_or_else(|| d.into());
    let text = video::text(&get("--prompt", ""))?;
    let negative = super::str_arg(args, "--prompt-neg")
        .as_deref()
        .map(video::text)
        .transpose()?;
    let cfg = get("--cfg", "1").parse::<f32>()?;
    if !cfg.is_finite() || cfg < 1. || (cfg > 1.) != negative.is_some() {
        return Err("use --cfg 1 or --cfg >1 with --prompt-neg".into());
    }
    let seed = match get("--seed", "-1").as_str() {
        "-1" => getrandom::u64().map_err(|_| "random seed unavailable")?,
        s => s.parse::<u64>()?,
    };
    let steps = get("--steps", "25").parse::<usize>()?;
    let shifts = get("--shift", "6/3");
    let (sv, sa) = shifts.split_once('/').ok_or("use --shift video/audio")?;
    let shift = [sv.parse::<f32>()?, sa.parse::<f32>()?];
    core_video::euler_grid(steps, shift[0], shift[1])?;
    if let Some(v) = super::str_arg(args, "--device") {
        let d = v.parse::<i32>()?;
        if d < 0 {
            return Err("invalid dub device".into());
        }
    }
    if let Some(v) = super::str_arg(args, "--crf") {
        let crf = v.parse::<u8>()?;
        if crf > 51 {
            return Err("--crf expects 0..51".into());
        }
    }
    if let Some(v) = super::str_arg(args, "--vram-budget") {
        if v != "auto" {
            ram::parse_limit(&v, 0)?;
        }
    }
    if let Some(v) = super::str_arg(args, "--ram-budget") {
        if v != "auto" {
            ram::parse_limit(&v, 0)?;
        }
    }
    let ffmpeg = super::str_arg(args, "--ffmpeg")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("TELA_FFMPEG").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("ffmpeg"));
    let ffprobe = super::str_arg(args, "--ffprobe").map(PathBuf::from);
    let vram = super::str_arg(args, "--vram-budget")
        .filter(|s| s != "auto")
        .map(|v| ram::parse_limit(&v, 0))
        .transpose()?;
    Ok(DubJob {
        source,
        out,
        prompt: text,
        negative,
        size,
        steps,
        seed,
        shift,
        cfg,
        vram,
        attention: attention.unwrap_or_else(video::default_attention),
        ffmpeg,
        ffprobe,
    })
}

fn check_source_extension(path: &Path) -> Result<()> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase());
    match ext.as_deref() {
        Some("mp4" | "mov" | "m4v") => Ok(()),
        _ => Err(
            "dub supports local MP4/MOV containers only (.mp4/.mov/.m4v); unsupported source container"
                .into(),
        ),
    }
}

fn check_format_name(name: &str) -> Result<()> {
    if name
        .split(',')
        .any(|part| matches!(part.trim(), "mp4" | "mov"))
    {
        Ok(())
    } else {
        Err(format!("dub supports MP4/MOV containers only; ffprobe format was '{name}'").into())
    }
}

fn check_start_time(start: f64) -> Result<()> {
    if !start.is_finite() {
        return Err("missing or non-finite dub source video start_time".into());
    }
    if start.abs() > 0.0005 {
        return Err(format!(
            "dub requires a zero-based source video start_time; got {start:.6}s (non-zero start offsets are unsupported for lossless audio sync)"
        )
        .into());
    }
    Ok(())
}

fn rotated_display_dims(width: usize, height: usize, rotation: i64) -> Result<(usize, usize)> {
    if rotation.rem_euclid(90) != 0 {
        return Err(format!(
            "unsupported dub source rotation {rotation} degrees; only multiples of 90 are supported"
        )
        .into());
    }
    if rotation.rem_euclid(180) == 90 {
        Ok((height, width))
    } else {
        Ok((width, height))
    }
}

fn validate_grid_dims(width: usize, height: usize) -> Result<()> {
    if !(64..=4096).contains(&width)
        || !(64..=4096).contains(&height)
        || !width.is_multiple_of(32)
        || !height.is_multiple_of(32)
    {
        return Err("dub grid dimensions must be 64..4096 and divisible by 32".into());
    }
    Ok(())
}

fn round_grid_axis(value: usize) -> Result<usize> {
    if value == 0 {
        return Err("invalid zero source display dimension".into());
    }
    let rounded = ((value as f64) / 32.0).round_ties_even() as usize * 32;
    let side = rounded.max(64);
    if side > 4096 {
        return Err(format!(
            "source display axis {value} rounds beyond the H3 4096 grid; pass --size WxH to choose a supported conditioning grid"
        )
        .into());
    }
    Ok(side)
}

fn dub_grid_dims(display_width: usize, display_height: usize) -> Result<(usize, usize)> {
    let w = round_grid_axis(display_width)?;
    let h = round_grid_axis(display_height)?;
    validate_grid_dims(w, h)?;
    Ok((w, h))
}

/// Largest number of actual 24 fps source frames accepted by the H3 joint
/// geometry for this conditioning grid.
fn max_source_frames(width: usize, height: usize) -> Result<usize> {
    validate_grid_dims(width, height)?;
    let fits = |n: usize| -> bool {
        let padded = 5usize.saturating_add(17usize.saturating_mul(n));
        if padded > 65535 {
            return false;
        }
        let g = match Geometry::new(width, height, padded) {
            Ok(g) => g,
            Err(_) => return false,
        };
        if g.frames != padded || g.target_rows() > MAX_TARGET_ROWS {
            return false;
        }
        match Clip::new(width, height, padded) {
            Ok(clip) => clip.rows() == g.video_rows,
            Err(_) => false,
        }
    };
    if !fits(0) {
        return Err(format!(
            "dub grid {width}x{height} exceeds H3 joint row capacity ({MAX_TARGET_ROWS})"
        )
        .into());
    }
    let max_n = (65535usize - 5) / 17;
    let (mut lo, mut hi) = (0usize, max_n);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Ok(5 + 17 * lo)
}

fn dub_grid(width: usize, height: usize, frames: usize) -> Result<Geometry> {
    validate_grid_dims(width, height)?;
    if frames < 2 {
        return Err("dub source must provide at least 2 frames at 24 fps".into());
    }
    let max = max_source_frames(width, height)?;
    if frames > max {
        return Err(format!(
            "dub source has {frames} frames at 24 fps; grid {width}x{height} supports at most {max} frames"
        )
        .into());
    }
    let g = Geometry::new(width, height, frames)?;
    let clip = Clip::new(width, height, g.frames)?;
    if clip.rows() != g.video_rows || clip.latent_frames() != g.latent_frames {
        return Err("dub geometry and encoder clip disagree".into());
    }
    Ok(g)
}

fn filter_arg(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str().and_then(|s| s.parse::<f64>().ok()))
        .filter(|v| v.is_finite())
}

fn parse_rational(s: &str) -> Option<(i64, i64)> {
    let (a, b) = s.split_once('/')?;
    let a = a.parse::<i64>().ok()?;
    let b = b.parse::<i64>().ok()?;
    (a > 0 && b > 0).then_some((a, b))
}

fn rational_eq(a: &str, b: &str) -> bool {
    match (parse_rational(a), parse_rational(b)) {
        (Some((an, ad)), Some((bn, bd))) => {
            (an as i128) * (bd as i128) == (bn as i128) * (ad as i128)
        }
        _ => false,
    }
}

fn stream_duration(s: &Value) -> Option<f64> {
    if let Some(ts) = s
        .get("duration_ts")
        .and_then(Value::as_i64)
        .filter(|&v| v > 0)
    {
        if let Some((num, den)) = s
            .get("time_base")
            .and_then(Value::as_str)
            .and_then(parse_rational)
        {
            let value = ts as f64 * num as f64 / den as f64;
            if value.is_finite() && value > 0. {
                return Some(value);
            }
        }
    }
    s.get("duration").and_then(filter_arg).filter(|v| *v > 0.)
}

fn stream_rotation(s: &Value) -> i64 {
    if let Some(list) = s.get("side_data_list").and_then(Value::as_array) {
        if let Some(rotation) = list
            .iter()
            .find_map(|item| item.get("rotation").and_then(Value::as_i64))
        {
            return rotation;
        }
    }
    s.get("tags")
        .and_then(|tags| tags.get("rotate"))
        .and_then(Value::as_str)
        .and_then(|v| v.trim().parse::<i64>().ok())
        .unwrap_or(0)
}

fn resolve_probe(ffmpeg: &Path, explicit: Option<&Path>) -> PathBuf {
    if let Some(path) = explicit {
        return path.to_path_buf();
    }
    if let Some(path) = std::env::var_os("TELA_FFPROBE").filter(|v| !v.is_empty()) {
        return PathBuf::from(path);
    }
    let sibling = ffmpeg.with_file_name(if cfg!(windows) {
        "ffprobe.exe"
    } else {
        "ffprobe"
    });
    if sibling.is_file() {
        sibling
    } else {
        PathBuf::from(if cfg!(windows) {
            "ffprobe.exe"
        } else {
            "ffprobe"
        })
    }
}

#[derive(Debug, Clone)]
struct SourceInfo {
    video_index: usize,
    codec: String,
    coded_width: usize,
    coded_height: usize,
    display_width: usize,
    display_height: usize,
    time_base: String,
    fps: String,
    duration: f64,
    start_time: f64,
    rotation: i64,
    has_audio: bool,
}

fn probe_source(ffprobe: &Path, path: &Path) -> Result<SourceInfo> {
    if !path.is_file() {
        return Err("missing local source video for --dub".into());
    }
    check_source_extension(path)?;
    let canonical = path.canonicalize()?;
    let result = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-show_format",
            "-show_entries",
            "format=format_name:stream=index,codec_type,codec_name,width,height,time_base,start_time,duration,duration_ts,nb_frames,avg_frame_rate,r_frame_rate,sample_rate,channels:stream_tags=rotate:stream_side_data=rotation:stream_disposition=attached_pic",
            "-of",
            "json",
        ])
        .arg(&canonical)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("ffprobe unavailable: {e}"))?;
    if !result.status.success() {
        return Err(format!(
            "ffprobe failed to read dub source: {}",
            String::from_utf8_lossy(&result.stderr).trim()
        )
        .into());
    }
    let info: Value = serde_json::from_slice(&result.stdout)?;
    let format_name = info["format"]["format_name"]
        .as_str()
        .ok_or("ffprobe source has no container format name")?;
    check_format_name(format_name)?;
    let streams = info["streams"]
        .as_array()
        .ok_or("ffprobe source has no streams")?;
    let videos: Vec<&Value> = streams
        .iter()
        .filter(|s| {
            s["codec_type"].as_str() == Some("video")
                && s["disposition"]["attached_pic"].as_i64().unwrap_or(0) == 0
        })
        .collect();
    if videos.is_empty() {
        return Err("dub source requires a video stream".into());
    }
    if videos.len() > 1 {
        return Err("dub source must contain exactly one video stream".into());
    }
    let v = videos[0];
    let has_audio = streams
        .iter()
        .any(|s| s["codec_type"].as_str() == Some("audio"));
    let codec = v["codec_name"]
        .as_str()
        .ok_or("dub source video has no codec name")?
        .to_ascii_lowercase();
    if !matches!(codec.as_str(), "h264" | "hevc") {
        return Err(format!(
            "unsupported dub source video codec '{codec}'; only H.264 and HEVC MP4/MOV streams can be copied losslessly"
        )
        .into());
    }
    let video_index = v["index"]
        .as_u64()
        .ok_or("dub source video has no stream index")? as usize;
    let coded_width = v["width"].as_u64().ok_or("dub source video has no width")? as usize;
    let coded_height = v["height"]
        .as_u64()
        .ok_or("dub source video has no height")? as usize;
    if coded_width == 0 || coded_height == 0 {
        return Err("dub source video has invalid dimensions".into());
    }
    let time_base = v["time_base"]
        .as_str()
        .ok_or("dub source video has no time_base")?;
    if parse_rational(time_base).is_none() {
        return Err(format!("invalid dub source time_base '{time_base}'").into());
    }
    let fps = v["avg_frame_rate"]
        .as_str()
        .filter(|s| parse_rational(s).is_some())
        .or_else(|| {
            v["r_frame_rate"]
                .as_str()
                .filter(|s| parse_rational(s).is_some())
        })
        .ok_or("invalid or missing dub source frame rate")?
        .to_owned();
    let start = v
        .get("start_time")
        .and_then(filter_arg)
        .ok_or("missing dub source video start_time")?;
    check_start_time(start)?;
    let duration = stream_duration(v).ok_or("invalid or missing dub source video duration")?;
    let rotation = stream_rotation(v);
    let (display_width, display_height) =
        rotated_display_dims(coded_width, coded_height, rotation)?;
    Ok(SourceInfo {
        video_index,
        codec,
        coded_width,
        coded_height,
        display_width,
        display_height,
        time_base: time_base.to_owned(),
        fps,
        duration,
        start_time: start,
        rotation,
        has_audio,
    })
}

fn check_ffmpeg(ffmpeg: &Path) -> Result<()> {
    let output = Command::new(ffmpeg)
        .args(["-hide_banner", "-encoders"])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("FFmpeg unavailable: {e}"))?;
    if !output.status.success() {
        return Err("FFmpeg failed to list encoders".into());
    }
    if !String::from_utf8_lossy(&output.stdout)
        .split_whitespace()
        .any(|s| s == "aac")
    {
        return Err("FFmpeg needs an AAC encoder for dub audio".into());
    }
    Ok(())
}

fn condition_filter(g: &Geometry) -> String {
    format!(
        "fps=24,scale={}:{}:force_original_aspect_ratio=increase:flags=lanczos,crop={}:{}",
        g.width, g.height, g.width, g.height
    )
}

/// Count actual source frames after the 24 fps conversion, capped at `limit`.
/// The count path never clones frames to reach the cap.
fn count_condition_frames(
    ffmpeg: &Path,
    source: &Path,
    video_index: usize,
    limit: usize,
) -> Result<usize> {
    if limit == 0 {
        return Err("invalid dub frame-count limit".into());
    }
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
        .arg(source)
        .args([
            "-map",
            &format!("0:{video_index}"),
            "-an",
            "-sn",
            "-dn",
            "-vf",
            "fps=24,scale=2:2",
            "-frames:v",
            &limit.to_string(),
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("FFmpeg unavailable: {e}"))?;
    if !result.status.success() {
        return Err(format!(
            "FFmpeg failed to count dub source frames: {}",
            String::from_utf8_lossy(&result.stderr).trim()
        )
        .into());
    }
    if result.stdout.len() % 12 != 0 {
        return Err("FFmpeg returned an incomplete 24 fps frame probe".into());
    }
    Ok(result.stdout.len() / 12)
}

fn with_condition_video<T>(
    ffmpeg: &Path,
    source: &Path,
    video_index: usize,
    frames: usize,
    filter: &str,
    read: impl FnOnce(&mut dyn Read) -> Result<T>,
) -> Result<T> {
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
        .arg(source)
        .args([
            "-map",
            &format!("0:{video_index}"),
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
        return Err("dub condition decode failed".into());
    }
    Ok(data)
}

/// Repeat the last decoded RGB frame until the H3 5+17n padded length. This
/// matches native held-last padding without extending the delivered video.
struct PaddedFrames<R> {
    inner: R,
    frame_bytes: usize,
    actual: usize,
    total: usize,
    index: usize,
    offset: usize,
    current: Vec<u8>,
    last: Vec<u8>,
}

impl<R: Read> PaddedFrames<R> {
    fn new(inner: R, actual: usize, frame_bytes: usize, total: usize) -> Result<Self> {
        if actual == 0 || frame_bytes == 0 || actual > total || total == 0 {
            return Err("invalid dub frame padding request".into());
        }
        Ok(Self {
            inner,
            frame_bytes,
            actual,
            total,
            index: 0,
            offset: 0,
            current: vec![0; frame_bytes],
            last: vec![0; frame_bytes],
        })
    }
}

impl<R: Read> Read for PaddedFrames<R> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        let mut written = 0;
        while written < out.len() && self.index < self.total {
            if self.offset == 0 {
                if self.index < self.actual {
                    self.inner.read_exact(&mut self.current)?;
                    self.last.copy_from_slice(&self.current);
                } else {
                    self.current.copy_from_slice(&self.last);
                }
            }
            let n = (out.len() - written).min(self.frame_bytes - self.offset);
            out[written..written + n].copy_from_slice(&self.current[self.offset..self.offset + n]);
            written += n;
            self.offset += n;
            if self.offset == self.frame_bytes {
                self.offset = 0;
                self.index += 1;
            }
        }
        Ok(written)
    }
}

/// Convert encoder patch rows `[t, h/2, w/2, 24, 2, 2]` to the DiT
/// channel-first latent `[24, t, h, w]`.
fn patch_rows_to_channel_first(rows: &[f32], g: &Geometry) -> Result<Vec<f32>> {
    let width = g.width / 16;
    let height = g.height / 16;
    if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err("dub latent dimensions are not patchable".into());
    }
    let plane = g
        .video_rows
        .checked_mul(4)
        .ok_or("dub latent dimensions overflow")?;
    let expected = plane
        .checked_mul(24)
        .ok_or("dub latent dimensions overflow")?;
    if rows.len() != expected || expected != g.video_rows * 96 {
        return Err(format!(
            "incorrect dub condition latent dimensions: got {}, need {}",
            rows.len(),
            g.video_rows * 96
        )
        .into());
    }
    if !rows.iter().all(|v| v.is_finite()) {
        return Err("non-finite dub condition latent".into());
    }
    let half_w = width / 2;
    let mut out = vec![0f32; expected];
    for row in 0..g.video_rows {
        let xp = row % half_w;
        let ty = row / half_w;
        let base = row * 96;
        for c in 0..24 {
            for ysub in 0..2 {
                for xsub in 0..2 {
                    let value = rows[base + c * 4 + ysub * 2 + xsub];
                    let offset = c * plane + (ty * 2 + ysub) * width + xp * 2 + xsub;
                    out[offset] = value;
                }
            }
        }
    }
    Ok(out)
}

fn target_audio_samples(duration: f64, rate: usize) -> Result<usize> {
    if !duration.is_finite() || duration <= 0. || rate == 0 {
        return Err("invalid dub source duration for audio samples".into());
    }
    let raw = duration * rate as f64;
    if !raw.is_finite() || raw < 1. || raw > usize::MAX as f64 {
        return Err("dub source duration is out of audio range".into());
    }
    Ok(raw.round() as usize)
}

fn fit_pcm(mut generated: Vec<f32>, target_samples: usize) -> Result<(Vec<f32>, usize)> {
    if !generated.len().is_multiple_of(2) {
        return Err("audio decoder returned an odd sample count".into());
    }
    if !generated.iter().all(|v| v.is_finite()) {
        return Err("non-finite decoded dub audio".into());
    }
    let available = generated.len() / 2;
    // H3's audio tick grid can be a fraction of a frame shorter than the
    // exact 24 fps span at some clip lengths; allow at most one frame of
    // tail zero padding, and reject inconsistent container durations.
    let max_pad = AUDIO_RATE / 24 + 32;
    if target_samples > available.saturating_add(max_pad) {
        return Err(format!(
            "dub source duration requires {target_samples} samples but generated audio covers only {available}"
        )
        .into());
    }
    generated.resize(target_samples * 2, 0.);
    Ok((generated, available))
}

fn pcm_headroom(samples: &mut [f32]) -> f32 {
    let peak = samples.iter().fold(0f32, |v, x| v.max(x.abs()));
    if peak <= 0.7943282 {
        return 1.;
    }
    let gain = 0.7943282 / peak;
    for x in samples {
        *x *= gain;
    }
    gain
}

struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn pcm_file(out: &Path, samples: &[f32]) -> Result<Temp> {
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

fn mux_dub_temp(
    ffmpeg: &Path,
    source: &Path,
    video_index: usize,
    pcm: &Temp,
    out: &Path,
) -> Result<Temp> {
    let nonce = getrandom::u64().map_err(|_| "temporary file id unavailable")?;
    let temp = Temp(out.with_file_name(format!(".tela-{nonce:016x}.mp4")));
    let output = Command::new(ffmpeg)
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-xerror",
            "-n",
            "-copyts",
            "-i",
        ])
        .arg(source)
        .args(["-f", "f32le", "-ar", "32000", "-ac", "2", "-i"])
        .arg(&pcm.0)
        .args([
            "-map",
            &format!("0:{video_index}"),
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
        ])
        .arg(&temp.0)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("FFmpeg unavailable: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "FFmpeg dub mux failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    if temp.0.metadata()?.len() == 0 {
        return Err("FFmpeg wrote an empty dub output".into());
    }
    Ok(temp)
}

// Publish atomically without replacing a file that appeared after preflight.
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
    if unsafe { windows_sys::Win32::Storage::FileSystem::MoveFileW(from.as_ptr(), to.as_ptr()) }
        == 0
    {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

fn packet_csv(ffprobe: &Path, path: &Path, stream_index: usize) -> Result<String> {
    let output = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-select_streams",
            &stream_index.to_string(),
            "-show_packets",
            "-show_data_hash",
            "sha256",
            "-show_entries",
            "packet=pts,dts,duration,flags,data_hash",
            "-of",
            "csv",
        ])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("ffprobe unavailable: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "ffprobe failed to read dub video packets: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn output_streams(ffprobe: &Path, path: &Path) -> Result<Value> {
    let output = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-count_frames",
            "-show_entries",
            "stream=index,codec_type,codec_name,width,height,time_base,start_time,duration,duration_ts,nb_read_frames,avg_frame_rate,r_frame_rate,sample_rate,channels",
            "-of",
            "json",
        ])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("ffprobe unavailable: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "ffprobe failed to verify dub output: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    Ok(serde_json::from_slice(&output.stdout)?)
}

#[derive(Debug, Clone)]
struct VerifyReport {
    video_packets: usize,
    video_frames: usize,
    video_duration: f64,
    audio_duration: f64,
    video_start: f64,
    audio_start: f64,
    video_packet_sha256: String,
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn verify_dub_output(
    ffprobe: &Path,
    source: &SourceInfo,
    source_path: &Path,
    output_path: &Path,
    target_samples: usize,
) -> Result<VerifyReport> {
    let source_csv = packet_csv(ffprobe, source_path, source.video_index)?;
    let source_packets = source_csv.lines().filter(|line| !line.is_empty()).count();
    if source_packets == 0 {
        return Err("dub source video produced no packets".into());
    }
    let info = output_streams(ffprobe, output_path)?;
    let streams = info["streams"]
        .as_array()
        .ok_or("dub output has no streams")?;
    let videos: Vec<&Value> = streams
        .iter()
        .filter(|s| s["codec_type"].as_str() == Some("video"))
        .collect();
    let audios: Vec<&Value> = streams
        .iter()
        .filter(|s| s["codec_type"].as_str() == Some("audio"))
        .collect();
    if videos.len() != 1 || audios.len() != 1 || streams.len() != 2 {
        return Err(format!(
            "dub output must contain exactly one video and one new audio stream (got {} streams)",
            streams.len()
        )
        .into());
    }
    let video = videos[0];
    let audio = audios[0];
    let video_index = video["index"]
        .as_u64()
        .ok_or("dub output video has no stream index")? as usize;
    let output_csv = packet_csv(ffprobe, output_path, video_index)?;
    if output_csv != source_csv {
        let source_lines: Vec<_> = source_csv.lines().collect();
        let output_lines: Vec<_> = output_csv.lines().collect();
        let first = source_lines
            .iter()
            .zip(&output_lines)
            .position(|(a, b)| a != b)
            .unwrap_or_else(|| source_lines.len().min(output_lines.len()));
        return Err(format!(
            "dub output video packets differ from the source at packet {first} (source {} vs output {} packets)",
            source_lines.len(),
            output_lines.len()
        )
        .into());
    }
    let codec = video["codec_name"].as_str().unwrap_or_default();
    let out_width = video["width"].as_u64().unwrap_or_default() as usize;
    let out_height = video["height"].as_u64().unwrap_or_default() as usize;
    let time_base = video["time_base"].as_str().unwrap_or_default();
    let avg_fps = video["avg_frame_rate"].as_str().unwrap_or_default();
    let video_frames = video["nb_read_frames"]
        .as_str()
        .and_then(|s| s.parse::<usize>().ok())
        .ok_or("dub output video has no decoded frame count")?;
    let video_start = video
        .get("start_time")
        .and_then(filter_arg)
        .ok_or("dub output video has no start_time")?;
    let audio_start = audio
        .get("start_time")
        .and_then(filter_arg)
        .ok_or("dub output audio has no start_time")?;
    let video_duration = stream_duration(video).ok_or("dub output video has no duration")?;
    let audio_duration = stream_duration(audio).ok_or("dub output audio has no duration")?;
    if codec != source.codec
        || out_width != source.coded_width
        || out_height != source.coded_height
        || !rational_eq(time_base, &source.time_base)
        || !rational_eq(avg_fps, &source.fps)
        || video_frames != source_packets
    {
        return Err(format!(
            "dub output video stream drifted (codec={codec}, size={out_width}x{out_height}, time_base={time_base}, fps={avg_fps}, decoded={video_frames}, packets={source_packets})"
        )
        .into());
    }
    if (video_start - source.start_time).abs() > 0.001 || (audio_start - video_start).abs() > 0.001
    {
        return Err(format!(
            "dub output A/V start time mismatch (source video {:.6}s, output video {video_start:.6}s, output audio {audio_start:.6}s)",
            source.start_time
        )
        .into());
    }
    if (video_duration - source.duration).abs() > 0.002 {
        return Err(format!(
            "dub output video duration {video_duration:.6}s differs from source {:.6}s",
            source.duration
        )
        .into());
    }
    let target_duration = target_samples as f64 / AUDIO_RATE as f64;
    if (audio_duration - source.duration).abs() > 0.003
        || (audio_duration - target_duration).abs() > 0.003
    {
        return Err(format!(
            "dub output audio duration {audio_duration:.6}s does not match source {:.6}s / target {target_duration:.6}s",
            source.duration
        )
        .into());
    }
    let audio_codec = audio["codec_name"].as_str().unwrap_or_default();
    let sample_rate = audio["sample_rate"]
        .as_str()
        .and_then(|s| s.parse::<usize>().ok())
        .or_else(|| audio["sample_rate"].as_u64().map(|v| v as usize));
    let channels = audio["channels"].as_u64().map(|v| v as usize);
    if audio_codec != "aac" || sample_rate != Some(AUDIO_RATE) || channels != Some(2) {
        return Err(format!(
            "dub output audio must be AAC 32000 Hz stereo (got {audio_codec}, {sample_rate:?} Hz, {channels:?} ch)"
        )
        .into());
    }
    Ok(VerifyReport {
        video_packets: source_packets,
        video_frames,
        video_duration,
        audio_duration,
        video_start,
        audio_start,
        video_packet_sha256: sha256_hex(source_csv.as_bytes()),
    })
}

fn check_dub_checkpoint(path: &Path) -> Result<()> {
    let check = |p: &Path| -> Result<()> {
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if name.contains("viggle-remake") {
            return Err(
                "dub requires a base H3 video checkpoint, not a Viggle Remake checkpoint".into(),
            );
        }
        Ok(())
    };
    check(path)?;
    if let Ok(resolved) = path.canonicalize() {
        check(&resolved)?;
    }
    Ok(())
}

fn tokenize_prompt(bpe: &BpeTokenizer, text: &str) -> Result<(VisionPrompt, usize)> {
    let ids = bpe.encode(text);
    if !(1..=512).contains(&ids.len()) {
        return Err("expected 1..512 dub prompt tokens".into());
    }
    let mut prompt = VisionPrompt::default();
    prompt.text(&ids);
    Ok((prompt, ids.len()))
}

struct StageClock {
    last: Instant,
    marks: Vec<(&'static str, Duration)>,
}
impl StageClock {
    fn new(start: Instant) -> Self {
        Self {
            last: start,
            marks: Vec::new(),
        }
    }
    fn mark(&mut self, name: &'static str) -> Duration {
        let now = Instant::now();
        let elapsed = now.duration_since(self.last);
        self.marks.push((name, elapsed));
        self.last = now;
        elapsed
    }
    fn write(&self, obj: &mut serde_json::Map<String, Value>) {
        for (name, elapsed) in &self.marks {
            obj.insert(format!("{name}_ms"), json!(elapsed.as_secs_f64() * 1e3));
        }
    }
    #[cfg(test)]
    fn recorded_total(&self) -> Duration {
        self.marks.iter().map(|(_, d)| *d).sum()
    }
}

fn run_inner(args: &[String]) -> Result<()> {
    let start = Instant::now();
    let mut stages = StageClock::new(start);
    let job = parse(args)?;
    if !job.source.is_file() {
        return Err("missing local source video for --dub".into());
    }
    check_source_extension(&job.source)?;
    if job
        .out
        .parent()
        .is_some_and(|p| !p.as_os_str().is_empty() && !p.is_dir())
    {
        return Err("dub output directory does not exist".into());
    }
    if job.out.try_exists()? {
        return Err("video output already exists".into());
    }
    check_ffmpeg(&job.ffmpeg)?;
    let source_path = job.source.canonicalize()?;
    let ffprobe = resolve_probe(&job.ffmpeg, job.ffprobe.as_deref());
    let source = probe_source(&ffprobe, &source_path)?;
    let (gw, gh) = match job.size {
        Some(size) => size,
        None => dub_grid_dims(source.display_width, source.display_height)?,
    };
    validate_grid_dims(gw, gh)?;
    let max_frames = max_source_frames(gw, gh)?;
    let counted = count_condition_frames(
        &job.ffmpeg,
        &source_path,
        source.video_index,
        max_frames.saturating_add(1),
    )?;
    if counted > max_frames {
        return Err(format!(
            "dub source exceeds H3 row capacity at {gw}x{gh}: at most {max_frames} frames at 24 fps are supported"
        )
        .into());
    }
    if counted < 2 {
        return Err("dub source must provide at least 2 frames at 24 fps".into());
    }
    let g = dub_grid(gw, gh, counted)?;
    let target_samples = target_audio_samples(source.duration, AUDIO_RATE)?;
    let tokenizer_dir = studio::tokenizer(args)?;
    let bpe = BpeTokenizer::from_dir(&tokenizer_dir)?;
    let (positive_prompt, positive_tokens) = tokenize_prompt(&bpe, &job.prompt)?;
    let negative_prompt = job
        .negative
        .as_deref()
        .map(|text| tokenize_prompt(&bpe, text))
        .transpose()?;
    let max_tokens = positive_tokens.max(negative_prompt.as_ref().map_or(0, |(_, tokens)| *tokens));
    let joint_rows = g
        .target_rows()
        .checked_add(max_tokens)
        .ok_or("dub joint sequence rows overflow")?;
    if joint_rows > MAX_JOINT_ROWS {
        return Err(
            format!("dub prompt needs {joint_rows} joint rows; limit is {MAX_JOINT_ROWS}").into(),
        );
    }
    let video_vae_path = studio::model_path(
        args,
        "--video-vae",
        "TELA_VIDEO_VAE",
        "vae",
        &["minimax_h3_video_vae_int8_convrot.safetensors"],
    )?;
    let audio_vae_path = studio::model_path(
        args,
        "--audio-vae",
        "TELA_AUDIO_VAE",
        "vae",
        &["minimax_h3_audio_vae_fp32.safetensors"],
    )?;
    let dit_path = studio::model_path(
        args,
        "--checkpoint",
        "TELA_VIDEO_DIT",
        "diffusion_models",
        &[
            "minimax-h3-fl2va-int4.safetensors",
            "minimax-h3-ref2va-int4.safetensors",
        ],
    )?;
    check_dub_checkpoint(&dit_path)?;
    let te_path = studio::model_path(
        args,
        "--text-encoder",
        "TELA_TEXT_ENCODER",
        "text_encoders",
        &["qwen3vl_32b_minimax_h3_int8_convrot.safetensors"],
    )?;
    if !supported(env!("TELA_COMPILED_ARCH")) {
        return Err("dub requires a gfx1100 build".into());
    }
    stages.mark("preflight");
    studio::select_device(args)?;
    stages.mark("device");

    // Video VAE conditioning: decode the source at 24 fps on the display grid,
    // repeat the final frame to 5+17n, encode, then restore channel-first order.
    let video_vae = MappedSafeTensors::open(&video_vae_path)?;
    core_video::inspect_video_vae(&video_vae)?;
    let encoder = Encoder::load(&video_vae)?;
    let clip = Clip::new(g.width, g.height, g.frames)?;
    if clip.rows() != g.video_rows {
        return Err("dub conditioning clip rows disagree with geometry".into());
    }
    let filter = condition_filter(&g);
    let frame_bytes = g.width * g.height * 3;
    let rows = with_condition_video(
        &job.ffmpeg,
        &source_path,
        source.video_index,
        g.frames,
        &filter,
        |reader| {
            let mut padded = PaddedFrames::new(reader, counted, frame_bytes, g.frames)?;
            let rows = encoder.encode(clip, &mut padded, |i, n| {
                eprintln!("Dub condition VAE {i}/{n}")
            })?;
            Ok(rows)
        },
    )?;
    drop(encoder);
    drop(video_vae);
    let clean_video = patch_rows_to_channel_first(&rows, &g)?;
    drop(rows);
    stages.mark("video_condition");

    let audio_vae = MappedSafeTensors::open(&audio_vae_path)?;
    core_video::inspect_audio_vae(&audio_vae)?;
    let dit = MappedSafeTensors::open(&dit_path)?;
    let model = VideoDit::inspect(&dit)?;
    let execution = VideoPreset::Default.execution(StepCache::Off)?;
    execution.validate_model(&model)?;
    stages.mark("model_open");

    let mut host = ram::HostCache::from_args(args, false)?;
    let positive = encode_prompt(&te_path, &dit, 50, &positive_prompt, &mut host, 0)?;
    if positive.len() != positive_tokens * tela_hip::dev_block::HIDDEN
        || !positive.iter().all(|v| v.is_finite())
    {
        return Err("invalid dub text conditioning embedding".into());
    }
    let negative = negative_prompt
        .as_ref()
        .map(|(prompt, tokens)| -> Result<Vec<f32>> {
            let embedding = encode_prompt(&te_path, &dit, 50, prompt, &mut host, 0)?;
            if embedding.len() != tokens * tela_hip::dev_block::HIDDEN
                || !embedding.iter().all(|v| v.is_finite())
            {
                return Err("invalid dub negative text conditioning embedding".into());
            }
            Ok(embedding)
        })
        .transpose()?;
    stages.mark("text_encode");

    let opt = SampleOptions {
        steps: job.steps,
        seed: job.seed,
        shift: job.shift,
        cfg: job.cfg,
        vram: job.vram,
        attention: job.attention,
    };
    eprintln!(
        "H3 dub source={}x{} condition={}x{} frames={} padded={} seed={} steps={} shift={}/{} CFG={}",
        source.display_width,
        source.display_height,
        g.width,
        g.height,
        counted,
        g.frames,
        job.seed,
        job.steps,
        job.shift[0],
        job.shift[1],
        job.cfg
    );
    let sampled = tela_hip::video_forward::sample_dub(
        &dit,
        &model,
        &g,
        &positive,
        negative.as_deref(),
        &clean_video,
        opt,
        execution,
    )?;
    drop(dit);
    drop(model);
    drop(positive);
    drop(negative);
    drop(clean_video);
    stages.mark("sampling");

    let generated = audio_decode::decode(&audio_vae, &sampled.audio, g.audio_ticks)?;
    drop(audio_vae);
    let (mut pcm, generated_samples) = fit_pcm(generated, target_samples)?;
    let headroom = pcm_headroom(&mut pcm);
    stages.mark("audio_decode");

    let pcm_temp = pcm_file(&job.out, &pcm)?;
    drop(pcm);
    let muxed = mux_dub_temp(
        &job.ffmpeg,
        &source_path,
        source.video_index,
        &pcm_temp,
        &job.out,
    )?;
    drop(pcm_temp);
    let mux_time = stages.mark("mux");

    let verified = verify_dub_output(&ffprobe, &source, &source_path, &muxed.0, target_samples)?;
    let verify_time = stages.mark("verify");
    publish(&muxed.0, &job.out)?;
    drop(muxed);
    stages.mark("publish");
    let total = start.elapsed();

    if std::env::var("TELA_VIDEO_PROFILE").as_deref() == Ok("1") {
        let mut profile = serde_json::Map::new();
        profile.insert("workflow".into(), json!("dub"));
        profile.insert("video_codec_copy".into(), json!(true));
        profile.insert("source_video_codec".into(), json!(source.codec));
        profile.insert("source_audio_present".into(), json!(source.has_audio));
        profile.insert(
            "source_size".into(),
            json!([source.display_width, source.display_height]),
        );
        profile.insert(
            "source_coded_size".into(),
            json!([source.coded_width, source.coded_height]),
        );
        profile.insert("condition_size".into(), json!([g.width, g.height]));
        profile.insert("source_frames".into(), json!(counted));
        profile.insert("padded_frames".into(), json!(g.frames));
        profile.insert("padding_frames".into(), json!(g.frames - counted));
        profile.insert("latent_frames".into(), json!(g.latent_frames));
        profile.insert("video_rows".into(), json!(g.video_rows));
        profile.insert("audio_ticks".into(), json!(g.audio_ticks));
        profile.insert("target_rows".into(), json!(g.target_rows()));
        profile.insert("text_rows".into(), json!(positive_tokens));
        profile.insert(
            "negative_text_rows".into(),
            json!(negative_prompt.as_ref().map_or(0, |(_, n)| *n)),
        );
        profile.insert("joint_rows".into(), json!(joint_rows));
        profile.insert("source_duration".into(), json!(source.duration));
        profile.insert("source_fps".into(), json!(source.fps));
        profile.insert("source_rotation".into(), json!(source.rotation));
        profile.insert("seed".into(), json!(job.seed));
        profile.insert("steps".into(), json!(job.steps));
        profile.insert("cfg".into(), json!(job.cfg));
        profile.insert("shift".into(), json!(job.shift));
        profile.insert("scheduler".into(), json!("euler"));
        profile.insert("step_cache".into(), json!("off"));
        profile.insert("audio_codec".into(), json!("aac"));
        profile.insert("audio_bitrate".into(), json!("160k"));
        profile.insert("audio_sample_rate".into(), json!(AUDIO_RATE));
        profile.insert("audio_channels".into(), json!(2));
        profile.insert("target_audio_samples".into(), json!(target_samples));
        profile.insert("generated_audio_samples".into(), json!(generated_samples));
        profile.insert("pcm_headroom_gain".into(), json!(headroom));
        profile.insert("evaluations".into(), json!(sampled.evaluations));
        profile.insert("rows".into(), json!(sampled.rows));
        profile.insert("tile_rows".into(), json!(sampled.tile_rows));
        profile.insert("scratch_bytes".into(), json!(sampled.scratch_bytes));
        profile.insert("resident_limit".into(), json!(sampled.resident_limit));
        profile.insert("slot_policy".into(), json!(sampled.slot_policy));
        profile.insert("free_at_plan".into(), json!(sampled.free_at_plan));
        profile.insert("blocks_loaded".into(), json!(sampled.blocks_loaded));
        profile.insert("blocks_reused".into(), json!(sampled.blocks_reused));
        profile.insert("attention".into(), json!(sampled.attention.name()));
        profile.insert("step_ms".into(), json!(sampled.step_ms));
        profile.insert("video_packets".into(), json!(verified.video_packets));
        profile.insert("video_decoded_frames".into(), json!(verified.video_frames));
        profile.insert(
            "video_packet_sha256".into(),
            json!(verified.video_packet_sha256),
        );
        profile.insert("video_duration".into(), json!(verified.video_duration));
        profile.insert("audio_duration".into(), json!(verified.audio_duration));
        profile.insert("video_start_time".into(), json!(verified.video_start));
        profile.insert("audio_start_time".into(), json!(verified.audio_start));
        stages.write(&mut profile);
        profile.insert("total_ms".into(), json!(total.as_secs_f64() * 1e3));
        println!("TELA_VIDEO_PROFILE_V1 {}", Value::Object(profile));
    }
    eprintln!(
        "Done dub {}x{} {} frames at 24 fps (source video {}x{} @ {} fps, video stream copied, new AAC 32000 Hz stereo audio) mux {:.2?} verify {:.2?} total {:.2?}",
        g.width,
        g.height,
        counted,
        source.display_width,
        source.display_height,
        source.fps,
        mux_time,
        verify_time,
        total
    );
    Ok(())
}

pub(super) fn run(args: &[String]) -> Result<()> {
    run_inner(args)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Map;

    fn argv(line: &str) -> Vec<String> {
        line.split_whitespace().map(str::to_owned).collect()
    }

    fn base(flags: &str) -> String {
        format!("tela render --dub source.mp4 --prompt rain -o output.mp4 {flags}")
    }

    fn parse_flags(flags: &str) -> Result<DubJob> {
        parse(&argv(&base(flags)))
    }

    fn temp_root(tag: &str) -> Result<PathBuf> {
        let path = std::env::temp_dir().join(format!(
            "tela-dub-{tag}-{:016x}",
            getrandom::u64().map_err(|_| "nonce unavailable")?
        ));
        std::fs::create_dir(&path)?;
        Ok(path)
    }

    struct CleanDir(PathBuf);
    impl Drop for CleanDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn test_tools() -> Result<(PathBuf, PathBuf)> {
        let ffmpeg = std::env::var_os("TELA_FFMPEG")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("ffmpeg"));
        let ffprobe = std::env::var_os("TELA_FFPROBE")
            .map(PathBuf::from)
            .unwrap_or_else(|| resolve_probe(&ffmpeg, None));
        for (tool, path, marker) in [
            ("TELA_FFMPEG", &ffmpeg, "ffmpeg version"),
            ("TELA_FFPROBE", &ffprobe, "ffprobe version"),
        ] {
            let output = Command::new(path)
                .arg("-version")
                .output()
                .map_err(|e| format!("{tool} at {} unavailable: {e}", path.display()))?;
            let version = String::from_utf8_lossy(&output.stdout);
            if !output.status.success() || !version.starts_with(marker) {
                return Err(format!(
                    "{tool} at {} did not report {marker}: {version}",
                    path.display()
                )
                .into());
            }
            eprintln!("{}", version.lines().next().unwrap_or_default());
        }
        Ok((ffmpeg, ffprobe))
    }

    fn run_ffmpeg(ffmpeg: &Path, args: &[&str]) -> Result<()> {
        let output = Command::new(ffmpeg)
            .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y"])
            .args(args)
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("FFmpeg unavailable: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "FFmpeg fixture creation failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            )
            .into());
        }
        Ok(())
    }

    fn make_source(
        ffmpeg: &Path,
        path: &Path,
        size: &str,
        fps: &str,
        duration: &str,
        audio: bool,
        codec: &str,
    ) -> Result<()> {
        let video = format!("testsrc2=size={size}:rate={fps}:duration={duration}");
        let mut args: Vec<String> = vec![
            "-f".into(),
            "lavfi".into(),
            "-i".into(),
            video,
            "-c:v".into(),
            codec.into(),
            "-pix_fmt".into(),
            "yuv420p".into(),
        ];
        if audio {
            let tone = format!("sine=frequency=440:sample_rate=48000:duration={duration}");
            args.splice(4..4, vec!["-f".into(), "lavfi".into(), "-i".into(), tone]);
            args.extend([
                "-c:a".into(),
                "aac".into(),
                "-ar".into(),
                "48000".into(),
                "-ac".into(),
                "1".into(),
                "-shortest".into(),
            ]);
        } else {
            args.push("-an".into());
        }
        args.push(path.to_string_lossy().into_owned());
        let refs: Vec<&str> = args.iter().map(String::as_str).collect();
        run_ffmpeg(ffmpeg, &refs)
    }

    #[test]
    fn parse_accepts_studio_flags_and_validates_options() {
        let job = parse(&argv(
            "tela render --models models --checkpoint base.safetensors --text-encoder te.safetensors --video-vae vv.safetensors --video-vae-decode vv.safetensors --audio-vae av.safetensors --prompt rain --audio generate --lora none --sampler euler --steps 12 --shift 6/3 --cfg 1 --seed 7 --crf 16 --pix-fmt yuv420p --preview off --step-cache off --quant dit=w4a8 --quant text=int8 --quant vae-video-dec=int8 --quant attn=bf16 --device 0 --ram-budget auto --vram-budget 12gb --qkv-chunk auto --preload-codecs off --cuda-graph auto --spark off --gpu-limit 80% --ref-vlm-drop off --ffmpeg ffmpeg --ffprobe ffprobe --size 128x96 --dub source.mp4 -o out.mp4",
        ))
        .unwrap();
        assert_eq!(job.source, PathBuf::from("source.mp4"));
        assert_eq!(job.out, PathBuf::from("out.mp4"));
        assert_eq!(job.prompt, "rain");
        assert_eq!(job.steps, 12);
        assert_eq!(job.seed, 7);
        assert_eq!(job.shift, [6., 3.]);
        assert_eq!(job.cfg, 1.);
        assert_eq!(job.size, Some((128, 96)));
        assert_eq!(job.attention, VideoAttention::Bf16);
        assert_eq!(job.vram, Some(12 << 30));
        let auto =
            parse_flags("--sampler auto --video-preset default --quant dit=auto --quant text=auto")
                .unwrap();
        assert_eq!(auto.steps, 25);
        assert_eq!(auto.shift, [6., 3.]);
        assert_eq!(auto.cfg, 1.);
        let neg = parse(&argv(
            "tela render --dub source.mp4 --prompt rain --prompt-neg noise --cfg 2.5 -o out.mp4",
        ))
        .unwrap();
        assert_eq!(neg.negative.as_deref(), Some("noise"));
        assert_eq!(neg.cfg, 2.5);
        let seeded = parse_flags("--seed 18446744073709551615").unwrap();
        assert_eq!(seeded.seed, u64::MAX);

        for bad in [
            "--audio none",
            "--audio forced",
            "--audio auto",
            "--frames 24",
            "--extend clip.mp4",
            "--lora adapter.safetensors",
            "--video-preset lightx-fast",
            "--step-cache tea",
            "--step-cache-thresh 0.2",
            "--step-cache-alpha -0.1",
            "--sampler lcm",
            "--knots 1,0",
            "--canvas canvas.mp4",
            "--mask mask.png",
            "--ref image.png",
            "--first-frame first.png",
            "--last-frame last.png",
            "--controlnet control.safetensors",
            "--upscaler relayvsr",
            "--input clip.mp4",
            "-i clip.mp4",
            "--latent-upscaler auto",
            "--shots 2",
            "--dwd-adapter dwd.safetensors",
            "--refmod ref.safetensors",
            "--window-frames 48",
            "--quant attn=fp8",
            "--quant dit=nvfp4",
            "--spark on",
            "--cfg 2",
            "--cfg 0.5",
            "--shift 0/3",
            "--steps 0",
            "--device -1",
            "--crf 52",
            "--preview bogus",
            "--pix-fmt nv12",
            "--size 32x64",
            "--size 128x97",
            "--size 4128x64",
            "--vram-budget 12tb",
            "--ram-budget 12tb",
            "--unknown value",
        ] {
            let err = parse_flags(bad).unwrap_err().to_string();
            assert!(!err.is_empty(), "{bad}");
        }
        assert!(parse_flags("--cfg 1 --prompt-neg noise").is_err());
        assert!(parse_flags("--dub other.mp4").is_err());
        assert!(parse_flags("-o other.mp4").is_err());
        assert!(parse_flags("--prompt second").is_err());
        assert!(parse(&argv(
            "tela render --dub source.mp4 --prompt rain -o out.avi"
        ))
        .is_err());
        assert!(parse(&argv("tela render --dub source.mp4 --prompt rain")).is_err());
        assert!(parse(&argv("tela render --prompt rain -o out.mp4")).is_err());
        assert!(parse(&argv(
            "tela render --dub source.mp4 --prompt rain -o out.mp4 --audio"
        ))
        .is_err());
        assert!(parse(&argv(
            "tela render --dub source.mp4 --prompt --audio generate -o out.mp4"
        ))
        .is_err());
        assert!(parse(&argv("tela render --dub source.mp4 -o out.mp4")).is_err());
        assert!(parse(&argv("image --dub source.mp4 --prompt rain -o out.mp4")).is_err());

        let root = temp_root("prompt").unwrap();
        let _clean = CleanDir(root.clone());
        let prompt_file = root.join("prompt.txt");
        std::fs::write(&prompt_file, "\u{feff}  soft rain and thunder  \r\n").unwrap();
        let from_file = parse(&argv(&format!(
            "tela render --dub source.mp4 --prompt @{} -o out.mp4",
            prompt_file.display()
        )))
        .unwrap();
        assert_eq!(from_file.prompt, "  soft rain and thunder  ");
        let empty_file = root.join("empty.txt");
        std::fs::write(&empty_file, " \n").unwrap();
        assert!(parse(&argv(&format!(
            "tela render --dub source.mp4 --prompt @{} -o out.mp4",
            empty_file.display()
        )))
        .is_err());
    }

    #[test]
    fn grid_dimensions_frame_limits_and_over_limit_rejection() {
        assert_eq!(dub_grid_dims(1280, 720).unwrap(), (1280, 704));
        assert_eq!(dub_grid_dims(720, 1280).unwrap(), (704, 1280));
        assert_eq!(dub_grid_dims(1920, 1080).unwrap(), (1920, 1088));
        assert_eq!(dub_grid_dims(128, 96).unwrap(), (128, 96));
        assert_eq!(dub_grid_dims(32, 32).unwrap(), (64, 64));
        assert_eq!(dub_grid_dims(1000, 1000).unwrap(), (992, 992));
        assert!(dub_grid_dims(8192, 1080).is_err());
        assert!(dub_grid_dims(0, 100).is_err());
        assert!(validate_grid_dims(32, 64).is_err());
        assert!(validate_grid_dims(96, 48).is_err());
        assert!(validate_grid_dims(4128, 64).is_err());
        assert!(validate_grid_dims(64, 64).is_ok());

        let g5 = dub_grid(128, 96, 2).unwrap();
        assert_eq!(g5.frames, 5);
        assert_eq!(g5.latent_frames, 2);
        assert_eq!(g5.audio_ticks, 8);
        assert_eq!(g5.video_rows, 24);
        let g24 = dub_grid(128, 96, 24).unwrap();
        assert_eq!(g24.frames, 39);
        assert_eq!(g24.latent_frames, 12);
        assert_eq!(g24.audio_ticks, 65);
        assert_eq!(g24.video_rows, 144);
        assert!(dub_grid(128, 96, 1).is_err());
        assert!(dub_grid(128, 96, 0).is_err());

        for (w, h) in [(64, 64), (128, 96), (1280, 704), (4096, 4096)] {
            let max = max_source_frames(w, h).unwrap();
            assert!((5..=65535).contains(&max));
            let g = dub_grid(w, h, max).unwrap();
            assert!(g.target_rows() <= MAX_TARGET_ROWS);
            assert_eq!(Clip::new(w, h, g.frames).unwrap().rows(), g.video_rows);
            let err = dub_grid(w, h, max + 1).unwrap_err().to_string();
            assert!(err.contains("supports at most"), "{err}");
        }
        assert_eq!(max_source_frames(4096, 4096).unwrap(), 5);
        assert!(dub_grid(4096, 4096, 6).is_err());
        let max_128 = max_source_frames(128, 96).unwrap();
        assert!(max_128 > 240);
    }

    #[test]
    fn patch_rows_roundtrip_matches_native_patchify() {
        for g in [
            Geometry::new(96, 64, 5).unwrap(),
            Geometry::new(128, 96, 22).unwrap(),
            Geometry::new(64, 96, 5).unwrap(),
        ] {
            let w = g.width / 16;
            let h = g.height / 16;
            let t = g.latent_frames;
            let latent_len = 24 * t * h * w;
            assert_eq!(latent_len, g.video_rows * 96);
            let latent: Vec<f32> = (0..latent_len)
                .map(|i| ((i * 17 % 1009) as f32) - 500.)
                .collect();
            let mut rows = vec![0f32; latent_len];
            for c in 0..24 {
                for k in 0..t {
                    for y in 0..h {
                        for x in 0..w {
                            let row = (k * (h / 2) + y / 2) * (w / 2) + x / 2;
                            let col = c * 4 + (y % 2) * 2 + x % 2;
                            rows[row * 96 + col] = latent[((c * t + k) * h + y) * w + x];
                        }
                    }
                }
            }
            assert_eq!(patch_rows_to_channel_first(&rows, &g).unwrap(), latent);
            assert!(patch_rows_to_channel_first(&rows[..rows.len() - 1], &g).is_err());
            let mut broken = rows.clone();
            broken[0] = f32::NAN;
            assert!(patch_rows_to_channel_first(&broken, &g).is_err());
        }
    }

    #[test]
    fn padded_frames_repeat_last_and_reject_bad_counts() {
        let frame_bytes = 6usize;
        let mut source = Vec::new();
        for frame in [1u8, 2, 3] {
            source.extend_from_slice(&[frame; 6]);
        }
        let mut reader =
            PaddedFrames::new(std::io::Cursor::new(source), 3, frame_bytes, 5).unwrap();
        let mut out = vec![0u8; 5 * frame_bytes];
        let mut read = 0;
        while read < out.len() {
            let n = reader.read(&mut out[read..]).unwrap();
            assert!(n > 0);
            read += n;
        }
        for i in 0..5 {
            let expected = if i < 3 { (i + 1) as u8 } else { 3 };
            assert!(out[i * frame_bytes..(i + 1) * frame_bytes]
                .iter()
                .all(|&b| b == expected));
        }
        assert_eq!(reader.read(&mut out).unwrap(), 0);
        assert!(PaddedFrames::new(std::io::Cursor::new(Vec::new()), 0, 6, 5).is_err());
        assert!(PaddedFrames::new(std::io::Cursor::new(Vec::new()), 4, 6, 3).is_err());
        let mut short = PaddedFrames::new(std::io::Cursor::new(vec![0u8; 4]), 3, 6, 5).unwrap();
        let mut buf = vec![0u8; 18];
        assert!(short.read_exact(&mut buf).is_err());
    }

    #[test]
    fn audio_duration_fit_and_headroom() {
        assert_eq!(target_audio_samples(2.0, AUDIO_RATE).unwrap(), 64000);
        assert_eq!(target_audio_samples(1.001001, AUDIO_RATE).unwrap(), 32032);
        assert!(target_audio_samples(0.0, AUDIO_RATE).is_err());
        assert!(target_audio_samples(f64::NAN, AUDIO_RATE).is_err());
        let (padded, available) = fit_pcm(vec![0.25; 2 * 3200], 3200 + AUDIO_RATE / 24).unwrap();
        assert_eq!(available, 3200);
        assert_eq!(padded.len(), (3200 + AUDIO_RATE / 24) * 2);
        assert!(padded[(3200 * 2)..].iter().all(|&v| v == 0.));
        let (trimmed, _) = fit_pcm(vec![1.0; 2 * 4000], 3000).unwrap();
        assert_eq!(trimmed.len(), 6000);
        assert!(fit_pcm(vec![0.0; 2 * 100], 100 + AUDIO_RATE / 24 + 33).is_err());
        assert!(fit_pcm(vec![0.0; 3], 1).is_err());
        assert!(fit_pcm(vec![f32::NAN; 2], 1).is_err());

        let mut quiet = vec![0.5f32, -0.5];
        assert_eq!(pcm_headroom(&mut quiet), 1.0);
        assert_eq!(quiet, [0.5, -0.5]);
        let mut loud = vec![4.0f32, -2.0];
        let gain = pcm_headroom(&mut loud);
        assert!(gain < 1.0);
        assert!((gain * 4.0 - 0.7943282).abs() < 1e-6);
        assert!(loud.iter().all(|v| v.abs() <= 0.7943283));
    }

    #[test]
    fn source_validation_helpers_and_stage_clock() {
        assert!(check_source_extension(Path::new("clip.MP4")).is_ok());
        assert!(check_source_extension(Path::new("clip.mov")).is_ok());
        assert!(check_source_extension(Path::new("clip.m4v")).is_ok());
        assert!(check_source_extension(Path::new("clip.mkv")).is_err());
        assert!(check_source_extension(Path::new("clip.avi")).is_err());
        assert!(check_source_extension(Path::new("clip")).is_err());
        assert!(check_format_name("mov,mp4,m4a,3gp,3g2,mj2").is_ok());
        assert!(check_format_name("mp4").is_ok());
        assert!(check_format_name("matroska,webm").is_err());
        assert!(check_format_name("avi").is_err());
        assert!(check_start_time(0.0).is_ok());
        assert!(check_start_time(0.0004).is_ok());
        assert!(check_start_time(0.001).is_err());
        assert!(check_start_time(-0.001).is_err());
        assert!(check_start_time(f64::NAN).is_err());
        assert_eq!(rotated_display_dims(1280, 720, 90).unwrap(), (720, 1280));
        assert_eq!(rotated_display_dims(1280, 720, -90).unwrap(), (720, 1280));
        assert_eq!(rotated_display_dims(1280, 720, 270).unwrap(), (720, 1280));
        assert_eq!(rotated_display_dims(1280, 720, 180).unwrap(), (1280, 720));
        assert!(rotated_display_dims(1280, 720, 45).is_err());
        assert!(check_dub_checkpoint(Path::new("minimax-h3-fl2va-int4.safetensors")).is_ok());
        assert!(check_dub_checkpoint(Path::new("viggle-remake-edit-int4.safetensors")).is_err());
        assert!(supported("gfx1100"));
        assert!(!supported("gfx1030"));

        let start = Instant::now();
        let mut stages = StageClock::new(start);
        stages.mark("preflight");
        stages.mark("mux");
        let total = start.elapsed();
        assert!(stages.recorded_total() <= total);
        let mut map = Map::new();
        stages.write(&mut map);
        assert_eq!(map.len(), 2);
        assert!(map.contains_key("preflight_ms"));
        assert!(map.contains_key("mux_ms"));
        assert!(!map.contains_key("total_ms"));
    }

    #[test]
    fn publishing_cannot_replace_existing_output() {
        let root = temp_root("publish").unwrap();
        let _clean = CleanDir(root.clone());
        let tmp = root.join("new.mp4");
        let out = root.join("existing.mp4");
        std::fs::write(&tmp, b"new").unwrap();
        std::fs::write(&out, b"old").unwrap();
        assert!(publish(&tmp, &out).is_err());
        assert_eq!(std::fs::read(&out).unwrap(), b"old");
        assert_eq!(std::fs::read(&tmp).unwrap(), b"new");
    }

    #[test]
    #[ignore = "requires FFmpeg and ffprobe, no GPU or checkpoints"]
    fn synthetic_dub_mux_preserves_video_packets_and_sync() -> Result<()> {
        let (ffmpeg, ffprobe) = test_tools()?;
        let root = temp_root("mux").unwrap();
        let _clean = CleanDir(root.clone());
        let cases = [
            ("30fps2s", "128x96", "30", "2", false, 48usize),
            ("24fps1s", "128x96", "24", "1", true, 24),
            ("60fps1s", "128x96", "60", "1", false, 24),
            ("25fps2s", "160x96", "25", "2", true, 48),
            ("ntsc1s", "128x96", "24000/1001", "1.001", false, 24),
        ];
        for (idx, (tag, size, fps, duration, audio, expected_24)) in cases.iter().enumerate() {
            let source_path = root.join(format!("source-{tag}.mp4"));
            make_source(
                &ffmpeg,
                &source_path,
                size,
                fps,
                duration,
                *audio,
                "libx264",
            )?;
            let source_bytes = std::fs::read(&source_path)?;
            let source = probe_source(&ffprobe, &source_path)?;
            assert_eq!(source.codec, "h264");
            assert_eq!(source.has_audio, *audio);
            assert_eq!(source.rotation, 0);
            assert!(source.start_time.abs() <= 0.0005);
            let expected_fps = if fps.contains('/') {
                (*fps).to_owned()
            } else {
                format!("{fps}/1")
            };
            assert!(rational_eq(&source.fps, &expected_fps));
            let duration_num: f64 = duration.parse()?;
            assert!((source.duration - duration_num).abs() < 0.05);
            let (w, h) = size.split_once('x').unwrap();
            assert_eq!(
                (source.display_width, source.display_height),
                (w.parse::<usize>()?, h.parse::<usize>()?)
            );
            let (gw, gh) = dub_grid_dims(source.display_width, source.display_height)?;
            assert_eq!((gw, gh), (source.display_width, source.display_height));
            let max = max_source_frames(gw, gh)?;
            let counted = count_condition_frames(
                &ffmpeg,
                &source_path,
                source.video_index,
                max.saturating_add(1),
            )?;
            assert_eq!(counted, *expected_24, "{tag}");
            let g = dub_grid(gw, gh, counted)?;
            assert_eq!(g.width, gw);
            assert_eq!(g.height, gh);
            assert!(g.frames >= counted);
            let clip = Clip::new(gw, gh, g.frames)?;
            assert_eq!(clip.rows(), g.video_rows);

            let frame_bytes = gw * gh * 3;
            let data = with_condition_video(
                &ffmpeg,
                &source_path,
                source.video_index,
                g.frames,
                &condition_filter(&g),
                |reader| {
                    let mut padded = PaddedFrames::new(reader, counted, frame_bytes, g.frames)?;
                    let mut out = vec![0u8; g.frames * frame_bytes];
                    let mut done = 0;
                    while done < out.len() {
                        let n = padded.read(&mut out[done..])?;
                        if n == 0 {
                            break;
                        }
                        done += n;
                    }
                    if done != out.len() {
                        return Err(format!(
                            "condition frame reader returned {done} of {} bytes",
                            out.len()
                        )
                        .into());
                    }
                    Ok(out)
                },
            )?;
            assert_eq!(data.len(), g.frames * frame_bytes);
            if g.frames > counted {
                let last = &data[(counted - 1) * frame_bytes..counted * frame_bytes];
                for k in counted..g.frames {
                    assert_eq!(
                        &data[k * frame_bytes..(k + 1) * frame_bytes],
                        last,
                        "{tag}: padded frame {k} must repeat the last actual frame"
                    );
                }
            }

            let target_samples = target_audio_samples(source.duration, AUDIO_RATE)?;
            assert!(
                (target_samples as f64 / AUDIO_RATE as f64 - duration_num).abs() < 0.05,
                "{tag}: target audio duration"
            );
            let pcm: Vec<f32> = (0..target_samples)
                .flat_map(|i| {
                    let t = i as f32 / AUDIO_RATE as f32;
                    let v = (t * 2.0 * std::f32::consts::PI * 777.0).sin() * 0.4;
                    [v, -v]
                })
                .collect();
            let out = root.join(format!("out-{idx}.mp4"));
            let pcm_temp = pcm_file(&out, &pcm)?;
            let muxed = mux_dub_temp(&ffmpeg, &source_path, source.video_index, &pcm_temp, &out)?;
            let report =
                verify_dub_output(&ffprobe, &source, &source_path, &muxed.0, target_samples)?;
            let source_csv = packet_csv(&ffprobe, &source_path, source.video_index)?;
            let source_packets = source_csv.lines().filter(|l| !l.is_empty()).count();
            assert_eq!(report.video_packets, source_packets);
            assert_eq!(report.video_frames, source_packets);
            assert_eq!(
                report.video_packet_sha256,
                sha256_hex(source_csv.as_bytes())
            );
            assert!((report.video_duration - source.duration).abs() <= 0.002);
            assert!((report.audio_duration - source.duration).abs() <= 0.003);
            assert!(
                (report.audio_duration - target_samples as f64 / AUDIO_RATE as f64).abs() <= 0.003
            );
            let output_info = output_streams(&ffprobe, &muxed.0)?;
            let streams = output_info["streams"].as_array().unwrap();
            assert_eq!(streams.len(), 2);
            let out_video = streams.iter().find(|s| s["codec_type"] == "video").unwrap();
            let out_audio = streams.iter().find(|s| s["codec_type"] == "audio").unwrap();
            assert_eq!(out_video["codec_name"], "h264");
            assert_eq!(out_video["width"], source.coded_width as u64);
            assert_eq!(out_video["height"], source.coded_height as u64);
            assert_eq!(out_audio["codec_name"], "aac");
            assert_eq!(out_audio["sample_rate"], "32000");
            assert_eq!(out_audio["channels"], 2);
            let out_video_index = out_video["index"].as_u64().unwrap() as usize;
            let out_csv = packet_csv(&ffprobe, &muxed.0, out_video_index)?;
            assert_eq!(out_csv, source_csv, "{tag}: video packet hashes/timestamps");
            let decoded = Command::new(&ffmpeg)
                .args(["-nostdin", "-v", "error", "-i"])
                .arg(&muxed.0)
                .args([
                    "-map", "0:a:0", "-f", "f32le", "-ac", "2", "-ar", "32000", "pipe:1",
                ])
                .stdin(Stdio::null())
                .output()?;
            assert!(decoded.status.success());
            let new_audio: Vec<f32> = decoded
                .stdout
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            assert!(new_audio.iter().all(|v| v.is_finite()));
            assert!(new_audio.len() >= target_samples);
            let peak = new_audio.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(peak > 0.2, "{tag}: new audio track looks silent");

            publish(&muxed.0, &out)?;
            drop(muxed);
            drop(pcm_temp);
            assert!(out.is_file());
            assert_eq!(std::fs::read(&source_path)?, source_bytes);
            let leftovers: Vec<_> = std::fs::read_dir(&root)?
                .filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| n.starts_with(".tela-"))
                .collect();
            assert!(leftovers.is_empty(), "{tag}: leaked {leftovers:?}");
        }

        // Missing FFmpeg binary cleans the temporary mux file and PCM file.
        let source_path = root.join("source-30fps2s.mp4");
        let source = probe_source(&ffprobe, &source_path)?;
        let fail_out = root.join("missing-ffmpeg.mp4");
        let pcm = vec![0.1f32; 640];
        let pcm_temp = pcm_file(&fail_out, &pcm)?;
        let failed = mux_dub_temp(
            &PathBuf::from("tela-no-such-ffmpeg-binary"),
            &source_path,
            source.video_index,
            &pcm_temp,
            &fail_out,
        );
        assert!(failed.is_err());
        drop(pcm_temp);
        assert!(!fail_out.exists());

        // A verification failure drops both temporaries without publishing.
        let verify_out = root.join("verify-fail.mp4");
        let pcm_temp2 = pcm_file(&verify_out, &pcm)?;
        let muxed2 = mux_dub_temp(
            &ffmpeg,
            &source_path,
            source.video_index,
            &pcm_temp2,
            &verify_out,
        )?;
        let verify_result: Result<VerifyReport> = Err("synthetic verify failure".into());
        if verify_result.is_ok() {
            publish(&muxed2.0, &verify_out)?;
        }
        drop(muxed2);
        drop(pcm_temp2);
        assert!(!verify_out.exists());
        let leftovers: Vec<_> = std::fs::read_dir(&root)?
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with(".tela-"))
            .collect();
        assert!(leftovers.is_empty(), "leaked {leftovers:?}");
        Ok(())
    }

    #[test]
    #[ignore = "requires FFmpeg and ffprobe, no GPU or checkpoints"]
    fn media_probe_rejects_unsupported_sources() -> Result<()> {
        let (ffmpeg, ffprobe) = test_tools()?;
        let root = temp_root("probe").unwrap();
        let _clean = CleanDir(root.clone());

        let missing = root.join("missing.mp4");
        assert!(probe_source(&ffprobe, &missing)
            .unwrap_err()
            .to_string()
            .contains("missing local"));

        let mkv = root.join("source.mkv");
        make_source(&ffmpeg, &mkv, "128x96", "24", "1", false, "libx264")?;
        assert!(probe_source(&ffprobe, &mkv)
            .unwrap_err()
            .to_string()
            .contains("MP4/MOV"));

        let fake_mp4 = root.join("fake.mp4");
        run_ffmpeg(
            &ffmpeg,
            &[
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=128x96:rate=24:duration=1",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-f",
                "matroska",
                &fake_mp4.to_string_lossy(),
            ],
        )?;
        assert!(probe_source(&ffprobe, &fake_mp4)
            .unwrap_err()
            .to_string()
            .contains("MP4/MOV"));

        let audio_only = root.join("audio.mp4");
        run_ffmpeg(
            &ffmpeg,
            &[
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=1",
                "-c:a",
                "aac",
                "-vn",
                &audio_only.to_string_lossy(),
            ],
        )?;
        assert!(probe_source(&ffprobe, &audio_only)
            .unwrap_err()
            .to_string()
            .contains("video stream"));

        let mpeg4 = root.join("mpeg4.mp4");
        make_source(&ffmpeg, &mpeg4, "128x96", "24", "1", false, "mpeg4")?;
        assert!(probe_source(&ffprobe, &mpeg4)
            .unwrap_err()
            .to_string()
            .contains("codec"));

        let one = root.join("one-frame.mp4");
        run_ffmpeg(
            &ffmpeg,
            &[
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=128x96:rate=24:duration=1",
                "-frames:v",
                "1",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                &one.to_string_lossy(),
            ],
        )?;
        let info = probe_source(&ffprobe, &one)?;
        let counted = count_condition_frames(&ffmpeg, &one, info.video_index, 8)?;
        assert_eq!(counted, 1);
        assert!(dub_grid(128, 96, counted)
            .unwrap_err()
            .to_string()
            .contains("at least 2"));
        Ok(())
    }

    #[test]
    #[ignore = "requires idle gfx1100, real H3 models, FFmpeg and source media"]
    fn dub_end_to_end_device_contract() -> Result<()> {
        if !supported(env!("TELA_COMPILED_ARCH")) {
            return Err("end-to-end dub requires gfx1100 build".into());
        }
        let source = std::env::var("TELA_DUB_SOURCE")?;
        let out = std::env::var("TELA_DUB_OUT")?;
        let args = argv(&format!(
            "tela render --dub {source} --prompt dub test --audio generate --seed 1 --steps 2 -o {out}"
        ));
        run_inner(&args)
    }
}
