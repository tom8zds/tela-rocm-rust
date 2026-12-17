//! Standalone pixel super-resolution: RelayVSR video and still images (x2/x4),
//! SeedVR2 3B video and SeedVR2 3B still images (x2):
//! `tela render -i VIDEO --upscaler ... -o NEW.mp4` and
//! `tela render -i IMAGE --upscaler relayvsr|seedvr2 -o NEW.png|jpg|jpeg|webp`.
//!
//! Standalone: no checkpoint, prompt or chained generator is accepted here.
//! Every validation that does not need model execution runs before the HIP
//! inference entry point. Still-image inputs are decoded/encoded in-process
//! with the `image` crate (ffmpeg/ffprobe are not required on that path).

use super::{ram, session::Result};
use image::{ImageDecoder, ImageEncoder};
use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use tela_core::safetensors::MappedSafeTensors;
use tela_core::video_upscale::relayvsr::{
    check_scale_match, model_search_roots, parse_upscaler_spec, probe_arch, resolve_checkpoint,
    resolve_vae, still_image_output_size, RelayOptions,
};
use tela_core::video_upscale::seedvr2 as seedvr2_core;
use tela_core::video_upscale::seedvr2::{
    validate_still_image_dimensions, SeedVr2Options, StillImageFormat, MAX_STILL_IMAGE_FILE_BYTES,
    MAX_STILL_IMAGE_SIDE,
};
use tela_hip::video_upscale::seedvr2::{
    prepare as prepare_seedvr2, upscale_video as upscale_seedvr2, Prepared as SeedVr2Prepared,
};
use tela_hip::video_upscale::{prepare, upscale_video, Prepared, VideoIo};

const DEFAULT_CRF: u8 = 16;
const DEFAULT_PIX_FMT: &str = "yuv420p";
const IMAGE_EXTENSIONS: &[&str] = &[
    "png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "gif", "ppm", "pgm", "pbm", "avif",
];
// JPEG quality for still-image output (reference uses ffmpeg `-q:v 2`, i.e. near-lossless JPEG).
const JPEG_QUALITY: u8 = 92;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputKind {
    Video,
    Image,
}

#[derive(Debug)]
struct Job {
    input: PathBuf,
    out: PathBuf,
    relay: RelayOptions,
    seedvr2: Option<SeedVr2Options>,
    image: bool,
    models: Vec<PathBuf>,
    vae_override: Option<PathBuf>,
    device: i32,
    vram_budget: Option<u64>,
    ffmpeg: PathBuf,
    ffprobe: PathBuf,
    crf: u8,
    pix_fmt: String,
}

fn extension_lower(path: &Path) -> String {
    path.extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
}

fn is_image_path(path: &Path) -> bool {
    IMAGE_EXTENSIONS.contains(&extension_lower(path).as_str())
}

/// Sniff the real image format from the file magic when the file exists. Returns
/// `None` when the file cannot be opened or does not look like PNG/JPEG/WebP.
fn sniff_image_format(path: &Path) -> Option<StillImageFormat> {
    let mut file = File::open(path).ok()?;
    let mut head = [0u8; 12];
    let n = file.read(&mut head).ok()?;
    StillImageFormat::from_magic(&head[..n])
}

/// Classify the input as a still image or video. Supported image extensions
/// route to the still-image path even before the file exists; otherwise the
/// actual file magic is consulted, so a PNG/JPEG/WebP with an unusual extension
/// is still recognized. Other image extensions are rejected as unsupported.
fn detect_input_kind(path: &Path) -> Result<InputKind> {
    let ext = extension_lower(path);
    if StillImageFormat::from_extension(&ext).is_some() {
        return Ok(InputKind::Image);
    }
    if sniff_image_format(path).is_some() {
        return Ok(InputKind::Image);
    }
    if is_image_path(path) {
        return Err(format!(
            "image format .{ext} is not supported for still-image upscaling; use PNG, JPEG or WebP (.png, .jpg, .jpeg, .webp)"
        )
        .into());
    }
    Ok(InputKind::Video)
}

fn probe_path_for(ffmpeg: &Path, explicit: Option<&str>) -> PathBuf {
    if let Some(p) = explicit {
        return PathBuf::from(p);
    }
    if let Some(path) = std::env::var_os("TELA_FFPROBE").filter(|v| !v.is_empty()) {
        return path.into();
    }
    let sibling = ffmpeg.with_file_name(if cfg!(windows) {
        "ffprobe.exe"
    } else {
        "ffprobe"
    });
    if sibling.is_file() {
        sibling
    } else {
        PathBuf::from("ffprobe")
    }
}

fn spec_is_seedvr2(raw: &str) -> bool {
    let base = raw.split(':').next().unwrap_or(raw).trim();
    if base.is_empty() {
        return false;
    }
    let low = base.to_ascii_lowercase();
    if low.starts_with("seedvr2") {
        return true;
    }
    Path::new(base)
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase().starts_with("seedvr2"))
        .unwrap_or(false)
}

fn parse_seed(value: &str) -> Result<u64> {
    if value == "-1" {
        return Ok(getrandom::u64().map_err(|_| "random seed unavailable")?);
    }
    let seed: u64 = value
        .parse()
        .map_err(|_| format!("--seed expects a non-negative integer or -1, got '{value}'"))?;
    Ok(seed)
}

fn parse(args: &[String]) -> Result<Job> {
    if args.get(1).map(String::as_str) != Some("render") {
        return Err("standalone video upscaling expects the render command".into());
    }
    let mut seen = HashSet::new();
    let mut input = None;
    let mut out = None;
    let mut upscaler = None;
    let mut models = Vec::new();
    let mut vae_override = None;
    let mut device = 0i32;
    let mut seed_cli = None;
    let mut vram_budget = None;
    let mut ffmpeg_arg = None;
    let mut ffprobe_arg = None;
    let mut crf = DEFAULT_CRF;
    let mut pix_fmt = DEFAULT_PIX_FMT.to_string();

    let mut i = 2usize;
    while i < args.len() {
        let key = args[i].as_str();
        let value = args
            .get(i + 1)
            .ok_or_else(|| format!("missing value for {key}"))?;
        if value.starts_with("--") {
            return Err(format!("missing value for {key}").into());
        }
        match key {
            "--models" => {
                let root = PathBuf::from(value);
                if root.as_os_str().is_empty() {
                    return Err("--models expects a directory".into());
                }
                models.push(root);
            }
            "-i" | "--input" | "--ref" => {
                if !seen.insert("input") {
                    return Err("multiple input videos were supplied".into());
                }
                input = Some(PathBuf::from(value));
            }
            "--upscaler" => {
                if !seen.insert("upscaler") {
                    return Err("duplicate --upscaler".into());
                }
                upscaler = Some(value.clone());
            }
            "-o" | "--output" | "--out" => {
                if !seen.insert("output") {
                    return Err("duplicate output option".into());
                }
                out = Some(PathBuf::from(value));
            }
            "--vae" => {
                if !seen.insert("vae") {
                    return Err("duplicate --vae".into());
                }
                vae_override = Some(PathBuf::from(value));
            }
            "--device" => {
                if !seen.insert("device") {
                    return Err("duplicate --device".into());
                }
                device = value
                    .parse()
                    .map_err(|_| format!("--device expects a device ordinal, got '{value}'"))?;
                if device < 0 {
                    return Err("invalid device ordinal".into());
                }
            }
            "--seed" => {
                if !seen.insert("seed") {
                    return Err("duplicate --seed".into());
                }
                seed_cli = Some(parse_seed(value)?);
            }
            "--vram-budget" => {
                if !seen.insert("vram-budget") {
                    return Err("duplicate --vram-budget".into());
                }
                if value != "auto" {
                    let bytes = ram::parse_limit(value, 0)?;
                    vram_budget = Some(bytes as u64);
                }
            }
            "--ram-budget" => {
                if !seen.insert("ram-budget") {
                    return Err("duplicate --ram-budget".into());
                }
                if value != "auto" {
                    let _ = ram::parse_limit(value, 0)?;
                }
            }
            "--ffmpeg" => {
                if !seen.insert("ffmpeg") {
                    return Err("duplicate --ffmpeg".into());
                }
                ffmpeg_arg = Some(value.clone());
            }
            "--ffprobe" => {
                if !seen.insert("ffprobe") {
                    return Err("duplicate --ffprobe".into());
                }
                ffprobe_arg = Some(value.clone());
            }
            "--crf" => {
                if !seen.insert("crf") {
                    return Err("duplicate --crf".into());
                }
                crf = value
                    .parse::<u8>()
                    .map_err(|_| format!("--crf expects an integer in 0..51, got '{value}'"))?;
                if crf > 51 {
                    return Err("--crf expects an integer in 0..51".into());
                }
            }
            "--pix-fmt" => {
                if !seen.insert("pix-fmt") {
                    return Err("duplicate --pix-fmt".into());
                }
                if !matches!(value.as_str(), "yuv420p" | "yuv444p") {
                    return Err("--pix-fmt expects yuv420p or yuv444p".into());
                }
                pix_fmt = value.clone();
            }
            "--prompt" | "--prompt-neg" | "--checkpoint" | "--text-encoder" | "--tokenizer"
            | "--frames" | "--first" | "--last" | "--shots" | "--remake" | "--size" | "--steps"
            | "--cfg" | "--sampler" | "--audio" | "--lora" | "--quant" | "--canvas" | "--mask"
            | "--denoise" | "--diff-diffusion" | "--preview" | "--preview-dir" | "--video-vae"
            | "--audio-vae" | "--image-vae" | "--extend" | "--dub" | "--remake-swap" => {
                return Err(format!(
                    "option {key} is not supported for standalone upscaling (pass the model in --upscaler, omit --checkpoint/--prompt)"
                )
                .into());
            }
            "--latent-upscaler" => {
                return Err(
                    "latent-upscaler cannot be combined with pixel --upscaler in one pass; run latent upscaling during rendering, then RelayVSR as a separate pass"
                        .into(),
                );
            }
            other => {
                return Err(
                    format!("unsupported standalone upscaling option {other} {value}").into(),
                );
            }
        }
        i += 2;
    }

    let input = input.ok_or("standalone upscaling requires -i VIDEO (or --input/--ref)")?;
    let input_kind = detect_input_kind(&input)?;
    let is_image = input_kind == InputKind::Image;
    let out = out.ok_or(if is_image {
        "standalone still-image upscaling requires -o NEW.png|NEW.jpg|NEW.jpeg|NEW.webp"
    } else {
        "standalone upscaling requires -o NEW.mp4"
    })?;
    if out.file_name().is_none() {
        return Err("invalid output path".into());
    }
    let out_ext = extension_lower(&out);
    let upscaler = upscaler
        .ok_or("standalone upscaling requires --upscaler relayvsr[:x2|x4]... or seedvr2[:x2]...")?;
    let seedvr2_spec = spec_is_seedvr2(&upscaler);
    let mut relay = RelayOptions::default();
    let mut seedvr2 = None;
    if is_image {
        if StillImageFormat::from_extension(&out_ext).is_none() {
            return Err(format!(
                "image upscaling output must be .png, .jpg, .jpeg, or .webp (got {})",
                out.display()
            )
            .into());
        }
        if seen.contains("crf") {
            return Err(
                "--crf is not supported for still-image upscaling (image output uses fixed encoder defaults)"
                    .into(),
            );
        }
        if seen.contains("pix-fmt") {
            return Err("--pix-fmt is not supported for still-image upscaling".into());
        }
        if seedvr2_spec {
            let mut opts =
                seedvr2_core::parse_upscaler_spec(&upscaler).map_err(|e| e.to_string())?;
            if opts.seed.is_some() && seed_cli.is_some() {
                return Err("seed was specified both in --upscaler and --seed".into());
            }
            if let Some(seed) = seed_cli {
                opts.seed = Some(seed);
            }
            if opts.vae.is_some() && vae_override.is_some() {
                return Err("EMA VAE was specified both in --upscaler and --vae".into());
            }
            seedvr2 = Some(opts);
        } else {
            relay = parse_upscaler_spec(&upscaler).map_err(|e| e.to_string())?;
            if relay.seed.is_some() && seed_cli.is_some() {
                return Err("seed was specified both in --upscaler and --seed".into());
            }
            if let Some(seed) = seed_cli {
                relay.seed = Some(seed);
            }
            if relay.vae.is_some() && vae_override.is_some() {
                return Err("Flash VAE was specified both in --upscaler and --vae".into());
            }
        }
    } else {
        if out_ext != "mp4" {
            return Err(if StillImageFormat::from_extension(&out_ext).is_some() {
                "standalone video upscaling output must be an .mp4 file; video input cannot be written to an image output (use an image input for RelayVSR/SeedVR2 still-image upscaling)"
                    .into()
            } else {
                "standalone video upscaling output must be an .mp4 file".into()
            });
        }
        if seedvr2_spec {
            let mut opts =
                seedvr2_core::parse_upscaler_spec(&upscaler).map_err(|e| e.to_string())?;
            if opts.seed.is_some() && seed_cli.is_some() {
                return Err("seed was specified both in --upscaler and --seed".into());
            }
            if let Some(seed) = seed_cli {
                opts.seed = Some(seed);
            }
            if opts.vae.is_some() && vae_override.is_some() {
                return Err("EMA VAE was specified both in --upscaler and --vae".into());
            }
            seedvr2 = Some(opts);
        } else {
            relay = parse_upscaler_spec(&upscaler).map_err(|e| e.to_string())?;
            if relay.seed.is_some() && seed_cli.is_some() {
                return Err("seed was specified both in --upscaler and --seed".into());
            }
            if let Some(seed) = seed_cli {
                relay.seed = Some(seed);
            }
            if relay.vae.is_some() && vae_override.is_some() {
                return Err("Flash VAE was specified both in --upscaler and --vae".into());
            }
        }
    }
    // Image inputs are decoded/encoded in-process and do not call ffmpeg/ffprobe,
    // but --ffmpeg/--ffprobe are still accepted and recorded for CLI compatibility.
    let ffmpeg = ffmpeg_arg
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("TELA_FFMPEG")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .unwrap_or_else(|| {
            PathBuf::from(if cfg!(windows) {
                "ffmpeg.exe"
            } else {
                "ffmpeg"
            })
        });
    let ffprobe = probe_path_for(&ffmpeg, ffprobe_arg.as_deref());
    Ok(Job {
        input,
        out,
        relay,
        seedvr2,
        image: is_image,
        models,
        vae_override,
        device,
        vram_budget,
        ffmpeg,
        ffprobe,
        crf,
        pix_fmt,
    })
}

fn validate_paths(job: &Job) -> Result<()> {
    let kind = if job.image { "image" } else { "video" };
    let input_meta = std::fs::metadata(&job.input)
        .map_err(|e| format!("input {kind} not found ({}): {e}", job.input.display()))?;
    if !input_meta.is_file() {
        return Err(format!("input is not a regular file: {}", job.input.display()).into());
    }
    if std::fs::symlink_metadata(&job.out).is_ok() {
        return Err(format!(
            "output already exists; refusing to overwrite: {}",
            job.out.display()
        )
        .into());
    }
    let out_abs = if job.out.is_absolute() {
        job.out.clone()
    } else {
        std::env::current_dir()?.join(&job.out)
    };
    let parent = out_abs
        .parent()
        .ok_or("output path has no parent directory")?;
    if !parent.is_dir() {
        return Err(format!("output directory does not exist: {}", parent.display()).into());
    }
    let out_name = out_abs.file_name().ok_or("output path has no file name")?;
    let parent_canon = std::fs::canonicalize(parent)?;
    let out_norm = parent_canon.join(out_name);
    let in_canon = std::fs::canonicalize(&job.input)?;
    if out_norm == in_canon {
        return Err(format!("output path must differ from the input {kind}").into());
    }
    Ok(())
}

struct Assets {
    checkpoint: PathBuf,
    vae: PathBuf,
    scale: i32,
}

fn resolve_assets(job: &Job) -> Result<Assets> {
    let roots = if job.models.is_empty() {
        model_search_roots(None)
    } else {
        job.models.clone()
    };
    let checkpoint = resolve_checkpoint(&job.relay, &roots).map_err(|e| e.to_string())?;
    let dit = MappedSafeTensors::open(&checkpoint).map_err(|e| {
        format!(
            "failed to open RelayVSR checkpoint {}: {e}",
            checkpoint.display()
        )
    })?;
    let arch = probe_arch(&dit)
        .map_err(|e| format!("RelayVSR checkpoint {}: {e}", checkpoint.display()))?
        .ok_or_else(|| format!("{} is not a RelayVSR checkpoint", checkpoint.display()))?;
    check_scale_match(&job.relay, arch.upscale_factor).map_err(|e| e.to_string())?;
    let mut vae_opts = job.relay.clone();
    if vae_opts.scale.is_none() {
        vae_opts.scale = Some(arch.upscale_factor as u32);
    }
    let vae = resolve_vae(&vae_opts, &checkpoint, &roots, job.vae_override.as_deref())
        .map_err(|e| e.to_string())?;
    Ok(Assets {
        checkpoint,
        vae,
        scale: arch.upscale_factor,
    })
}

#[derive(Debug, Clone)]
struct ProbeInfo {
    width: usize,
    height: usize,
    fps_num: u64,
    fps_den: u64,
    audio_rate: Option<u32>,
}

impl ProbeInfo {
    fn fps_arg(&self) -> String {
        format!("{}/{}", self.fps_num, self.fps_den)
    }
    fn frame_bytes(&self) -> Result<usize> {
        self.width
            .checked_mul(self.height)
            .and_then(|v| v.checked_mul(3))
            .filter(|&v| v > 0)
            .ok_or_else(|| "input frame byte size overflow".into())
    }
}

fn parse_rate(value: Option<&serde_json::Value>) -> Option<(u64, u64)> {
    let s = value?.as_str()?;
    let (a, b) = s.split_once('/')?;
    let num: u64 = a.trim().parse().ok()?;
    let den: u64 = b.trim().parse().ok()?;
    if num == 0 || den == 0 {
        return None;
    }
    let fps = num as f64 / den as f64;
    if !fps.is_finite() || fps <= 0.0 || fps > 1000.0 {
        return None;
    }
    Some((num, den))
}

fn parse_probe_json(bytes: &[u8]) -> Result<ProbeInfo> {
    let value: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| format!("invalid ffprobe JSON: {e}"))?;
    let format_name = value["format"]["format_name"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    let low_format = format_name.to_ascii_lowercase();
    if low_format
        .split(',')
        .any(|tag| tag == "image2" || tag == "image2pipe" || tag.ends_with("_pipe"))
    {
        return Err(
            "image container input is not a video stream; pass a PNG/JPEG/WebP image path with --upscaler relayvsr or seedvr2 for still-image upscaling"
                .into(),
        );
    }
    let empty = Vec::new();
    let streams = value["streams"].as_array().unwrap_or(&empty);
    let video = streams
        .iter()
        .find(|s| s["codec_type"].as_str() == Some("video"))
        .ok_or("input has no video stream (image or audio-only input is not supported)")?;
    let width = video["width"]
        .as_u64()
        .filter(|&v| v > 0)
        .ok_or("input video has invalid width")? as usize;
    let height = video["height"]
        .as_u64()
        .filter(|&v| v > 0)
        .ok_or("input video has invalid height")? as usize;
    if width > 1 << 16 || height > 1 << 16 {
        return Err("input video dimensions are too large".into());
    }
    let rotation = video["side_data_list"]
        .as_array()
        .and_then(|list| list.iter().find_map(|s| s["rotation"].as_i64()))
        .or_else(|| video["tags"]["rotate"].as_str()?.trim().parse().ok())
        .unwrap_or(0);
    if rotation.rem_euclid(360) != 0 {
        return Err(format!(
            "rotated input video ({rotation} degrees) is not supported; rotate/transpose it to 0 degrees first"
        )
        .into());
    }
    let fps = parse_rate(video.get("avg_frame_rate"))
        .or_else(|| parse_rate(video.get("r_frame_rate")))
        .ok_or("input video has no valid frame rate")?;
    let audio = streams
        .iter()
        .find(|s| s["codec_type"].as_str() == Some("audio"));
    let audio_rate = if let Some(audio) = audio {
        let rate = audio["sample_rate"]
            .as_u64()
            .or_else(|| {
                audio["sample_rate"]
                    .as_str()
                    .and_then(|s| s.trim().parse::<u64>().ok())
            })
            .ok_or("input audio stream has no valid sample rate")?;
        if !(1..=384_000).contains(&rate) {
            return Err(format!("input audio sample rate {rate} is not supported").into());
        }
        Some(rate as u32)
    } else {
        None
    };
    Ok(ProbeInfo {
        width,
        height,
        fps_num: fps.0,
        fps_den: fps.1,
        audio_rate,
    })
}

fn probe_media(ffprobe: &Path, input: &Path) -> Result<ProbeInfo> {
    let output = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
        ])
        .arg(input)
        .output()
        .map_err(|e| format!("ffprobe is unavailable ({}): {e}", ffprobe.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let snippet = stderr.trim();
        return Err(format!(
            "ffprobe failed to read {}: {}",
            input.display(),
            if snippet.is_empty() {
                output.status.to_string()
            } else {
                snippet.to_string()
            }
        )
        .into());
    }
    parse_probe_json(&output.stdout)
}

struct TempPath(PathBuf);
impl TempPath {
    fn new(out: &Path, extension: &str, tag: &str) -> Result<Self> {
        let nonce = getrandom::u64().map_err(|_| "temporary file id unavailable")?;
        let parent = out.parent().unwrap_or(Path::new("."));
        let path = parent.join(format!(".tela-upscale-{tag}-{nonce:016x}{extension}"));
        Ok(Self(path))
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for TempPath {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn decode_input(ffmpeg: &Path, input: &Path, info: &ProbeInfo, temp: &Path) -> Result<usize> {
    let output = Command::new(ffmpeg)
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-n", "-i"])
        .arg(input)
        .args([
            "-map", "0:v:0", "-an", "-sn", "-dn", "-f", "rawvideo", "-pix_fmt", "rgb24",
        ])
        .arg(temp)
        .output()
        .map_err(|e| {
            format!(
                "FFmpeg is unavailable for input decoding ({}): {e}",
                ffmpeg.display()
            )
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let snippet = stderr.trim();
        return Err(format!(
            "FFmpeg failed to decode {}: {}",
            input.display(),
            if snippet.is_empty() {
                output.status.to_string()
            } else {
                snippet.to_string()
            }
        )
        .into());
    }
    let meta = std::fs::metadata(temp).map_err(|e| {
        format!(
            "FFmpeg did not produce decoded frames for {}: {e}",
            input.display()
        )
    })?;
    let frame_bytes = info.frame_bytes()?;
    let total = meta.len();
    if total == 0 {
        return Err("input video has no decodable frames".into());
    }
    if total % frame_bytes as u64 != 0 {
        return Err(format!(
            "decoded raw video size {total} is not a whole number of {}x{} RGB24 frames",
            info.width, info.height
        )
        .into());
    }
    let frames = (total / frame_bytes as u64) as usize;
    if frames == 0 {
        return Err("input video has no decodable frames".into());
    }
    if frames > (1 << 24) {
        return Err(format!("input video has too many frames ({frames})").into());
    }
    Ok(frames)
}

struct RawFrames {
    file: File,
    frame_bytes: usize,
    frames: usize,
}

impl RawFrames {
    fn open(path: &Path, frame_bytes: usize, frames: usize) -> Result<Self> {
        let file = OpenOptions::new().read(true).open(path)?;
        Ok(Self {
            file,
            frame_bytes,
            frames,
        })
    }
    fn read_frame(&mut self, index: usize, dst: &mut [u8]) -> std::result::Result<(), String> {
        if index >= self.frames {
            return Err(format!(
                "internal: frame index {index} out of range ({})",
                self.frames
            ));
        }
        if dst.len() != self.frame_bytes {
            return Err("internal: destination frame buffer size mismatch".into());
        }
        let offset = (index as u64)
            .checked_mul(self.frame_bytes as u64)
            .ok_or_else(|| "frame offset overflow".to_string())?;
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("seek decoded frame {index}: {e}"))?;
        self.file
            .read_exact(dst)
            .map_err(|e| format!("read decoded frame {index}: {e}"))?;
        Ok(())
    }
}

struct Encoder {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    temp: TempPath,
    frame_bytes: usize,
    expected: usize,
    emitted: usize,
}

enum EncoderAudio<'a> {
    InputFile {
        input: &'a Path,
        rate: u32,
    },
    PcmFile {
        path: &'a Path,
        rate: u32,
        bitrate: &'a str,
    },
    None,
}

impl Encoder {
    #[allow(clippy::too_many_arguments)]
    fn spawn(
        ffmpeg: &Path,
        input: &Path,
        info: &ProbeInfo,
        frames: usize,
        out_w: usize,
        out_h: usize,
        out: &Path,
        crf: u8,
        pix_fmt: &str,
    ) -> Result<Self> {
        let audio = match info.audio_rate {
            Some(rate) => EncoderAudio::InputFile { input, rate },
            None => EncoderAudio::None,
        };
        Self::spawn_with(
            ffmpeg,
            frames,
            out_w,
            out_h,
            &info.fps_arg(),
            audio,
            out,
            crf,
            pix_fmt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_with(
        ffmpeg: &Path,
        frames: usize,
        out_w: usize,
        out_h: usize,
        fps: &str,
        audio: EncoderAudio<'_>,
        out: &Path,
        crf: u8,
        pix_fmt: &str,
    ) -> Result<Self> {
        if out_w == 0 || out_h == 0 || !out_w.is_multiple_of(2) || !out_h.is_multiple_of(2) {
            return Err("upscaled output must have positive even dimensions for H.264".into());
        }
        let frame_bytes = out_w
            .checked_mul(out_h)
            .and_then(|v| v.checked_mul(3))
            .ok_or("output frame byte size overflow")?;
        let temp = TempPath::new(out, ".mp4", "out")?;
        let mut command = Command::new(ffmpeg);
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
            &format!("{out_w}x{out_h}"),
            "-framerate",
            fps,
            "-i",
            "pipe:0",
        ]);
        match audio {
            EncoderAudio::InputFile { input, rate } => {
                command.arg("-i").arg(input).args([
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-ac",
                    "2",
                    "-ar",
                    &rate.to_string(),
                ]);
            }
            EncoderAudio::PcmFile {
                path,
                rate,
                bitrate,
            } => {
                command
                    .args(["-f", "f32le", "-ar", &rate.to_string(), "-ac", "2", "-i"])
                    .arg(path)
                    .args([
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a:0",
                        "-c:a",
                        "aac",
                        "-b:a",
                        bitrate,
                        "-ac",
                        "2",
                        "-ar",
                        &rate.to_string(),
                    ]);
            }
            EncoderAudio::None => {
                command.args(["-map", "0:v:0", "-an"]);
            }
        }
        command
            .args([
                "-r",
                fps,
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                &crf.to_string(),
                "-pix_fmt",
                pix_fmt,
                "-movflags",
                "+faststart",
            ])
            .arg(temp.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());
        let mut child = command.spawn().map_err(|e| {
            format!(
                "FFmpeg is unavailable for MP4 encoding ({}): {e}",
                ffmpeg.display()
            )
        })?;
        let stdin = child.stdin.take().ok_or("missing FFmpeg input pipe")?;
        Ok(Self {
            child: Some(child),
            stdin: Some(stdin),
            temp,
            frame_bytes,
            expected: frames,
            emitted: 0,
        })
    }

    fn write_frame(&mut self, rgb: &[u8]) -> Result<()> {
        if rgb.len() != self.frame_bytes {
            return Err("internal: encoded frame size mismatch".into());
        }
        self.stdin
            .as_mut()
            .ok_or("FFmpeg input pipe is closed")?
            .write_all(rgb)
            .map_err(|e| format!("FFmpeg input: {e}"))?;
        self.emitted += 1;
        Ok(())
    }

    fn finish(&mut self, out: &Path) -> Result<()> {
        drop(self.stdin.take());
        let result = (|| -> Result<()> {
            let mut child = self.child.take().ok_or("encoder already finished")?;
            let status = child.wait()?;
            if !status.success() {
                return Err(format!("FFmpeg failed to encode output ({status})").into());
            }
            let len = std::fs::metadata(self.temp.path())
                .map_err(|e| format!("FFmpeg produced no output file: {e}"))?
                .len();
            if len == 0 {
                return Err("FFmpeg produced an empty MP4".into());
            }
            if self.emitted != self.expected {
                return Err(format!(
                    "incomplete video stream ({} of {} expected frames)",
                    self.emitted, self.expected
                )
                .into());
            }
            publish(self.temp.path(), out)?;
            Ok(())
        })();
        // Clean the temporary MP4 immediately on both success and failure.
        let _ = std::fs::remove_file(self.temp.path());
        result
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        drop(self.stdin.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        // The TempPath guard removes the partial MP4 after the child exits.
    }
}

// Publish atomically without replacing a file created after the preflight.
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

struct UpscaleIo {
    raw: RawFrames,
    encoder: Encoder,
    out_frame_bytes: usize,
    expected_index: usize,
    out_w: usize,
    out_h: usize,
    label: &'static str,
}

impl VideoIo for UpscaleIo {
    fn fetch_frame(&mut self, index: usize, dst: &mut [u8]) -> std::result::Result<(), String> {
        self.raw.read_frame(index, dst)
    }
    fn emit_frame(&mut self, index: usize, src: &[u8]) -> std::result::Result<(), String> {
        if index != self.expected_index {
            return Err(format!(
                "internal: emitted frame {index} out of order (expected {})",
                self.expected_index
            ));
        }
        if src.len() != self.out_frame_bytes {
            return Err("internal: emitted frame size mismatch".into());
        }
        self.encoder.write_frame(src).map_err(|e| e.to_string())?;
        self.expected_index += 1;
        Ok(())
    }
    fn progress(&mut self, stage: &str, done: usize, total: usize) {
        if stage == "flash" {
            eprintln!(
                "{} {stage}: {done}/{total} frames ({}x{})",
                self.label, self.out_w, self.out_h
            );
        } else {
            eprintln!("{} {stage}: {done}/{total}", self.label);
        }
    }
}

/// Boundary between the host media pipeline and device execution. Production
/// uses [`HipBackend`]; host tests can substitute a deterministic backend while
/// still exercising the full CLI preflight, planning, decode and encode path.
trait UpscaleBackend {
    fn check_device(&mut self, prepared: &Prepared) -> std::result::Result<(), String>;
    fn upscale(
        &mut self,
        prepared: &Prepared,
        io: &mut dyn VideoIo,
    ) -> std::result::Result<(), String>;
}

struct HipBackend {
    device: i32,
}

impl UpscaleBackend for HipBackend {
    fn check_device(&mut self, prepared: &Prepared) -> std::result::Result<(), String> {
        tela_hip::select_device(self.device)?;
        prepared.check_device_free()
    }

    fn upscale(
        &mut self,
        prepared: &Prepared,
        io: &mut dyn VideoIo,
    ) -> std::result::Result<(), String> {
        upscale_video(prepared, io)
    }
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let job = parse(args)?;
    if job.image {
        if job.seedvr2.is_some() {
            let mut backend = HipSeedVr2Backend { device: job.device };
            run_job_seedvr2_image(&job, &mut backend)
        } else {
            let mut backend = HipBackend { device: job.device };
            run_job_relayvsr_image(&job, &mut backend)
        }
    } else if job.seedvr2.is_some() {
        let mut backend = HipSeedVr2Backend { device: job.device };
        run_job_seedvr2(&job, &mut backend)
    } else {
        let mut backend = HipBackend { device: job.device };
        run_job(&job, &mut backend)
    }
}

fn run_job<B: UpscaleBackend>(job: &Job, backend: &mut B) -> Result<()> {
    validate_paths(job)?;
    let assets = resolve_assets(job)?;

    let info = probe_media(&job.ffprobe, &job.input)?;
    let scale = assets.scale as usize;
    let out_w = info
        .width
        .checked_mul(scale)
        .ok_or("output width overflow")?;
    let out_h = info
        .height
        .checked_mul(scale)
        .ok_or("output height overflow")?;

    // Validate the model headers and Flash VAE early (host-only, before decoding).
    let seed_input = job.relay.seed.unwrap_or(0);
    let _early = prepare(
        &assets.checkpoint,
        &assets.vae,
        &job.relay,
        info.height,
        info.width,
        1,
        seed_input,
        job.vram_budget,
    )
    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;

    let raw_temp = TempPath::new(&job.out, ".rgb", "raw")?;
    let frames = decode_input(&job.ffmpeg, &job.input, &info, raw_temp.path())?;
    let prepared = prepare(
        &assets.checkpoint,
        &assets.vae,
        &job.relay,
        info.height,
        info.width,
        frames,
        seed_input,
        job.vram_budget,
    )
    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    if prepared.out_h != out_h || prepared.out_w != out_w {
        return Err(format!(
            "RelayVSR output dimensions disagree with the probed input video (planned {}x{}, expected {out_w}x{out_h})",
            prepared.out_w, prepared.out_h
        )
        .into());
    }
    if prepared.frames != frames || prepared.h_in != info.height || prepared.w_in != info.width {
        return Err(format!(
            "RelayVSR input shape disagrees with the probed/decoded video (planned {}x{}x{}, expected {}x{}x{frames})",
            prepared.w_in, prepared.h_in, prepared.frames, info.width, info.height
        )
        .into());
    }

    eprintln!(
        "RelayVSR plan peak {} MiB (DiT {} MiB, Flash VAE {} MiB, reserve {} MiB) chunk frames={} keyframes={} multi_chunk={} mlp_chunk={} flash_mlp_chunk={} conv_chunk={}",
        prepared.plan.peak_bytes >> 20,
        prepared.plan.dit_total_bytes >> 20,
        prepared.plan.flash_total_bytes >> 20,
        tela_core::video_upscale::relayvsr::WORKSPACE_RESERVE_BYTES >> 20,
        prepared.plan.chunk_frames,
        prepared.plan.keyframes,
        prepared.plan.multi_chunk,
        prepared.plan.mlp_chunk,
        prepared.plan.flash_mlp_chunk,
        prepared.plan.conv_chunk,
    );
    // Device availability/free-VRAM rejection before the encoder or any inference starts.
    backend
        .check_device(&prepared)
        .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;

    let encoder = Encoder::spawn(
        &job.ffmpeg,
        &job.input,
        &info,
        frames,
        prepared.out_w,
        prepared.out_h,
        &job.out,
        job.crf,
        &job.pix_fmt,
    )?;
    let raw = RawFrames::open(raw_temp.path(), info.frame_bytes()?, frames)?;
    let mut io = UpscaleIo {
        raw,
        encoder,
        out_frame_bytes: prepared.out_w * prepared.out_h * 3,
        expected_index: 0,
        out_w: prepared.out_w,
        out_h: prepared.out_h,
        label: "RelayVSR",
    };
    eprintln!(
        "RelayVSR {} x{} {}x{} -> {}x{} frames={} fps={} quant={}{}",
        assets
            .checkpoint
            .file_name()
            .unwrap_or_default()
            .to_string_lossy(),
        prepared.arch.upscale_factor,
        info.width,
        info.height,
        prepared.out_w,
        prepared.out_h,
        frames,
        info.fps_arg(),
        prepared.fmt.name(),
        if prepared.on_the_fly {
            " (on-the-fly ConvRot-256)"
        } else {
            ""
        }
    );
    backend
        .upscale(&prepared, &mut io)
        .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    if io.expected_index != frames {
        return Err(format!("RelayVSR emitted {} of {frames} frames", io.expected_index).into());
    }
    io.encoder.finish(&job.out)?;
    eprintln!(
        "Done RelayVSR {}x{} -> {}x{} {} frames fps={} audio={} -> {}",
        info.width,
        info.height,
        prepared.out_w,
        prepared.out_h,
        frames,
        info.fps_arg(),
        info.audio_rate
            .map(|r| format!("aac {r}Hz"))
            .unwrap_or_else(|| "none".into()),
        job.out.display()
    );
    Ok(())
}

/// Boundary between the host media pipeline and SeedVR2 device execution.
trait SeedVr2Backend {
    fn check_device(&mut self, prepared: &SeedVr2Prepared) -> std::result::Result<(), String>;
    fn upscale(
        &mut self,
        prepared: &SeedVr2Prepared,
        io: &mut dyn VideoIo,
    ) -> std::result::Result<(), String>;
}

struct HipSeedVr2Backend {
    device: i32,
}

impl SeedVr2Backend for HipSeedVr2Backend {
    fn check_device(&mut self, prepared: &SeedVr2Prepared) -> std::result::Result<(), String> {
        tela_hip::select_device(self.device)?;
        prepared.check_device_free()
    }

    fn upscale(
        &mut self,
        prepared: &SeedVr2Prepared,
        io: &mut dyn VideoIo,
    ) -> std::result::Result<(), String> {
        upscale_seedvr2(prepared, io)
    }
}

fn resolve_seedvr2_assets(job: &Job) -> Result<(PathBuf, PathBuf)> {
    let opts = job.seedvr2.as_ref().ok_or("internal: not a SeedVR2 job")?;
    let roots = if job.models.is_empty() {
        seedvr2_core::model_search_roots(None)
    } else {
        job.models.clone()
    };
    let checkpoint = seedvr2_core::resolve_checkpoint(opts, &roots).map_err(|e| e.to_string())?;
    let vae = seedvr2_core::resolve_vae(opts, &checkpoint, &roots, job.vae_override.as_deref())
        .map_err(|e| e.to_string())?;
    Ok((checkpoint, vae))
}

fn run_job_seedvr2<B: SeedVr2Backend>(job: &Job, backend: &mut B) -> Result<()> {
    validate_paths(job)?;
    let opts = job.seedvr2.as_ref().ok_or("internal: not a SeedVR2 job")?;
    let (checkpoint, vae) = resolve_seedvr2_assets(job)?;
    let info = probe_media(&job.ffprobe, &job.input)?;
    let out_w = info.width.checked_mul(2).ok_or("output width overflow")?;
    let out_h = info.height.checked_mul(2).ok_or("output height overflow")?;
    let seed_input = opts.seed.unwrap_or(0);
    let _early = prepare_seedvr2(
        &checkpoint,
        &vae,
        opts,
        info.height,
        info.width,
        1,
        seed_input,
        job.vram_budget,
    )
    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;

    let raw_temp = TempPath::new(&job.out, ".rgb", "raw")?;
    let frames = decode_input(&job.ffmpeg, &job.input, &info, raw_temp.path())?;
    let prepared = prepare_seedvr2(
        &checkpoint,
        &vae,
        opts,
        info.height,
        info.width,
        frames,
        seed_input,
        job.vram_budget,
    )
    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    if prepared.out_h != out_h || prepared.out_w != out_w {
        return Err(format!(
            "SeedVR2 output dimensions disagree with the probed input video (planned {}x{}, expected {out_w}x{out_h})",
            prepared.out_w, prepared.out_h
        )
        .into());
    }
    if prepared.frames != frames || prepared.h_in != info.height || prepared.w_in != info.width {
        return Err(format!(
            "SeedVR2 input shape disagrees with the probed/decoded video (planned {}x{}x{}, expected {}x{}x{frames})",
            prepared.w_in, prepared.h_in, prepared.frames, info.width, info.height
        )
        .into());
    }
    eprintln!("{}", prepared.plan.summary_line());
    backend
        .check_device(&prepared)
        .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    let encoder = Encoder::spawn(
        &job.ffmpeg,
        &job.input,
        &info,
        frames,
        prepared.out_w,
        prepared.out_h,
        &job.out,
        job.crf,
        &job.pix_fmt,
    )?;
    let raw = RawFrames::open(raw_temp.path(), info.frame_bytes()?, frames)?;
    let mut io = UpscaleIo {
        raw,
        encoder,
        out_frame_bytes: prepared.out_w * prepared.out_h * 3,
        expected_index: 0,
        out_w: prepared.out_w,
        out_h: prepared.out_h,
        label: "SeedVR2",
    };
    eprintln!(
        "SeedVR2 {} x2 {}x{} -> {}x{} frames={} fps={} quant={}{} color_fix={}",
        checkpoint.file_name().unwrap_or_default().to_string_lossy(),
        info.width,
        info.height,
        prepared.out_w,
        prepared.out_h,
        frames,
        info.fps_arg(),
        prepared.fmt.name(),
        if prepared.on_the_fly {
            " (on-the-fly ConvRot-256)"
        } else {
            ""
        },
        prepared.opts.color_fix.name(),
    );
    backend
        .upscale(&prepared, &mut io)
        .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    if io.expected_index != frames {
        return Err(format!("SeedVR2 emitted {} of {frames} frames", io.expected_index).into());
    }
    io.encoder.finish(&job.out)?;
    eprintln!(
        "Done SeedVR2 {}x{} -> {}x{} {} frames fps={} audio={} -> {}",
        info.width,
        info.height,
        prepared.out_w,
        prepared.out_h,
        frames,
        info.fps_arg(),
        info.audio_rate
            .map(|r| format!("aac {r}Hz"))
            .unwrap_or_else(|| "none".into()),
        job.out.display()
    );
    Ok(())
}

/// Parsed `--upscaler` spec used by chained `tela render` generation.
///
/// `off`/`none` is represented by `None` at the call site (disabled).
#[derive(Debug, Clone)]
pub(super) enum ChainedUpscaler {
    Relay(RelayOptions),
    SeedVr2(SeedVr2Options),
}

/// A chained explicit model must name a weight file (`.safetensors`) or a
/// path rather than an arbitrary bare word; standalone resolution keeps its
/// own looser grammar.
fn valid_explicit_weight(spec: &str) -> bool {
    spec.to_ascii_lowercase().ends_with(".safetensors")
        || spec.contains('/')
        || spec.contains('\\')
        || Path::new(spec).is_file()
}

/// Parse a chained `--upscaler` spec using the same grammar as the standalone
/// paths. Only RelayVSR (x2/x4) and SeedVR2 3B (x2) are accepted.
pub(super) fn parse_chained_spec(raw: &str) -> Result<Option<ChainedUpscaler>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("upscaler: expected <name|path>[:x2|x4][:<modifier>...]".into());
    }
    if trimmed.eq_ignore_ascii_case("off") || trimmed.eq_ignore_ascii_case("none") {
        return Ok(None);
    }
    if spec_is_seedvr2(trimmed) {
        let base = trimmed.split(':').next().unwrap_or(trimmed).trim();
        let low = base.to_ascii_lowercase();
        if low.contains("7b") {
            return Err(
                "chained upscaling does not support SeedVR2 7B; use SeedVR2 3B x2 (`seedvr2` / `seedvr2-3b`) or RelayVSR x2/x4"
                    .into(),
            );
        }
        let opts = seedvr2_core::parse_upscaler_spec(trimmed).map_err(|e| e.to_string())?;
        seedvr2_core::check_scale_supported(opts.scale).map_err(|e| e.to_string())?;
        if opts.explicit_model {
            let name = Path::new(&opts.checkpoint)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            if name.contains("7b") {
                return Err(
                    "chained upscaling does not support SeedVR2 7B weight files; use SeedVR2 3B x2 weights or RelayVSR x2/x4"
                        .into(),
                );
            }
            if !valid_explicit_weight(&opts.checkpoint) {
                return Err(format!(
                    "upscaler: '{0}' is not a supported upscaler alias or weight file (use relayvsr, relayvsr-x2, relayvsr-x4, seedvr2, seedvr2-3b, or a .safetensors path)",
                    opts.checkpoint
                )
                .into());
            }
        }
        Ok(Some(ChainedUpscaler::SeedVr2(opts)))
    } else {
        let opts = parse_upscaler_spec(trimmed).map_err(|e| e.to_string())?;
        if opts.explicit_model && !valid_explicit_weight(&opts.checkpoint) {
            return Err(format!(
                "upscaler: '{0}' is not a supported upscaler alias or weight file (use relayvsr, relayvsr-x2, relayvsr-x4, seedvr2, seedvr2-3b, or a .safetensors path)",
                opts.checkpoint
            )
            .into());
        }
        Ok(Some(ChainedUpscaler::Relay(opts)))
    }
}

/// Host-validated upscaler plan held across the generator and upscaler stages.
#[derive(Debug, Clone)]
pub(super) enum ChainedPrepared {
    Relay(Prepared),
    SeedVr2(SeedVr2Prepared),
}

impl ChainedPrepared {
    pub(super) fn family_name(&self) -> &'static str {
        match self {
            ChainedPrepared::Relay(_) => "RelayVSR",
            ChainedPrepared::SeedVr2(_) => "SeedVR2",
        }
    }
    pub(super) fn checkpoint(&self) -> &Path {
        match self {
            ChainedPrepared::Relay(p) => &p.checkpoint,
            ChainedPrepared::SeedVr2(p) => &p.checkpoint,
        }
    }
    pub(super) fn w_in(&self) -> usize {
        match self {
            ChainedPrepared::Relay(p) => p.w_in,
            ChainedPrepared::SeedVr2(p) => p.w_in,
        }
    }
    pub(super) fn h_in(&self) -> usize {
        match self {
            ChainedPrepared::Relay(p) => p.h_in,
            ChainedPrepared::SeedVr2(p) => p.h_in,
        }
    }
    pub(super) fn out_w(&self) -> usize {
        match self {
            ChainedPrepared::Relay(p) => p.out_w,
            ChainedPrepared::SeedVr2(p) => p.out_w,
        }
    }
    pub(super) fn out_h(&self) -> usize {
        match self {
            ChainedPrepared::Relay(p) => p.out_h,
            ChainedPrepared::SeedVr2(p) => p.out_h,
        }
    }
    pub(super) fn frames(&self) -> usize {
        match self {
            ChainedPrepared::Relay(p) => p.frames,
            ChainedPrepared::SeedVr2(p) => p.frames,
        }
    }
    pub(super) fn scale(&self) -> usize {
        match self {
            ChainedPrepared::Relay(p) => p.arch.upscale_factor as usize,
            ChainedPrepared::SeedVr2(_) => 2,
        }
    }
    pub(super) fn peak_bytes(&self) -> u64 {
        match self {
            ChainedPrepared::Relay(p) => p.plan.peak_bytes,
            ChainedPrepared::SeedVr2(p) => p.plan.peak_bytes,
        }
    }
    pub(super) fn plan_summary(&self) -> String {
        match self {
            ChainedPrepared::Relay(p) => format!(
                "peak {} MiB (DiT {} MiB, Flash VAE {} MiB, reserve {} MiB) chunk frames={} keyframes={} multi_chunk={} mlp_chunk={} flash_mlp_chunk={} conv_chunk={}",
                p.plan.peak_bytes >> 20,
                p.plan.dit_total_bytes >> 20,
                p.plan.flash_total_bytes >> 20,
                tela_core::video_upscale::relayvsr::WORKSPACE_RESERVE_BYTES >> 20,
                p.plan.chunk_frames,
                p.plan.keyframes,
                p.plan.multi_chunk,
                p.plan.mlp_chunk,
                p.plan.flash_mlp_chunk,
                p.plan.conv_chunk,
            ),
            ChainedPrepared::SeedVr2(p) => p.plan.summary_line().to_string(),
        }
    }
    pub(super) fn detail_line(&self) -> String {
        match self {
            ChainedPrepared::Relay(p) => format!(
                "quant={}{} detail={} interval={}",
                p.fmt.name(),
                if p.on_the_fly {
                    " (on-the-fly ConvRot-256)"
                } else {
                    ""
                },
                p.detail,
                p.interval
            ),
            ChainedPrepared::SeedVr2(p) => format!(
                "quant={}{} color_fix={}",
                p.fmt.name(),
                if p.on_the_fly {
                    " (on-the-fly ConvRot-256)"
                } else {
                    ""
                },
                p.opts.color_fix.name()
            ),
        }
    }
}

fn roots_or_defaults(roots: &[PathBuf]) -> Vec<PathBuf> {
    if roots.is_empty() {
        model_search_roots(None)
    } else {
        roots.to_vec()
    }
}

/// Resolve upscaler weights and run the host-only `prepare` plan for a chained
/// render before any generator model is loaded or allocated.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_chained(
    spec: &ChainedUpscaler,
    roots: &[PathBuf],
    w_in: usize,
    h_in: usize,
    frames: usize,
    input_seed: u64,
    vram_budget: Option<u64>,
) -> Result<ChainedPrepared> {
    if frames <= 1 {
        return Err(
            "chained video upscaling requires frames > 1 (2D image upscaling is standalone only)"
                .into(),
        );
    }
    if w_in == 0 || h_in == 0 {
        return Err("chained upscaling requires positive generator output dimensions".into());
    }
    let roots = roots_or_defaults(roots);
    let prepared = match spec {
        ChainedUpscaler::Relay(opts) => {
            let checkpoint =
                resolve_checkpoint(opts, &roots).map_err(|e| -> Box<dyn std::error::Error> {
                    format!("chained upscaler: {e}").into()
                })?;
            let dit = MappedSafeTensors::open(&checkpoint).map_err(|e| {
                format!(
                    "chained upscaler: failed to open RelayVSR checkpoint {}: {e}",
                    checkpoint.display()
                )
            })?;
            let arch = probe_arch(&dit)
                .map_err(|e| {
                    format!(
                        "chained upscaler: RelayVSR checkpoint {}: {e}",
                        checkpoint.display()
                    )
                })?
                .ok_or_else(|| {
                    format!(
                        "chained upscaler: {} is not a RelayVSR checkpoint",
                        checkpoint.display()
                    )
                })?;
            check_scale_match(opts, arch.upscale_factor).map_err(|e| e.to_string())?;
            let mut resolved = opts.clone();
            if resolved.scale.is_none() {
                resolved.scale = Some(arch.upscale_factor as u32);
            }
            let vae = resolve_vae(&resolved, &checkpoint, &roots, None).map_err(
                |e| -> Box<dyn std::error::Error> { format!("chained upscaler: {e}").into() },
            )?;
            let prepared = prepare(
                &checkpoint,
                &vae,
                &resolved,
                h_in,
                w_in,
                frames,
                input_seed,
                vram_budget,
            )
            .map_err(|e| -> Box<dyn std::error::Error> {
                format!("chained upscaler: {e}").into()
            })?;
            ChainedPrepared::Relay(prepared)
        }
        ChainedUpscaler::SeedVr2(opts) => {
            let checkpoint = seedvr2_core::resolve_checkpoint(opts, &roots).map_err(
                |e| -> Box<dyn std::error::Error> { format!("chained upscaler: {e}").into() },
            )?;
            let vae = seedvr2_core::resolve_vae(opts, &checkpoint, &roots, None).map_err(
                |e| -> Box<dyn std::error::Error> { format!("chained upscaler: {e}").into() },
            )?;
            let prepared = prepare_seedvr2(
                &checkpoint,
                &vae,
                opts,
                h_in,
                w_in,
                frames,
                input_seed,
                vram_budget,
            )
            .map_err(|e| -> Box<dyn std::error::Error> {
                format!("chained upscaler: {e}").into()
            })?;
            if prepared.arch.dim == seedvr2_core::K_DIM_7B {
                return Err(
                    "chained upscaling does not support SeedVR2 7B; use SeedVR2 3B x2 weights or RelayVSR x2/x4"
                        .into(),
                );
            }
            ChainedPrepared::SeedVr2(prepared)
        }
    };
    let out_w = prepared.out_w();
    let out_h = prepared.out_h();
    let expected_w = w_in
        .checked_mul(prepared.scale())
        .ok_or("chained upscaling output width overflow")?;
    let expected_h = h_in
        .checked_mul(prepared.scale())
        .ok_or("chained upscaling output height overflow")?;
    if out_w != expected_w || out_h != expected_h {
        return Err(format!(
            "chained upscaler planned {}x{} output but expected {expected_w}x{expected_h} (x{})",
            out_w,
            out_h,
            prepared.scale()
        )
        .into());
    }
    if !out_w.is_multiple_of(2) || !out_h.is_multiple_of(2) {
        return Err(format!(
            "chained upscaled output {}x{out_h} must have even dimensions for H.264",
            out_w
        )
        .into());
    }
    Ok(prepared)
}

/// Boundary between the chained host media pipeline and device execution.
pub(super) trait ChainedBackend {
    fn check_device(&mut self, prepared: &ChainedPrepared) -> std::result::Result<(), String>;
    fn upscale(
        &mut self,
        prepared: &ChainedPrepared,
        io: &mut dyn VideoIo,
    ) -> std::result::Result<(), String>;
}

pub(super) struct HipChainedBackend {
    pub device: i32,
}

impl ChainedBackend for HipChainedBackend {
    fn check_device(&mut self, prepared: &ChainedPrepared) -> std::result::Result<(), String> {
        tela_hip::select_device(self.device)?;
        match prepared {
            ChainedPrepared::Relay(p) => p.check_device_free(),
            ChainedPrepared::SeedVr2(p) => p.check_device_free(),
        }
    }

    fn upscale(
        &mut self,
        prepared: &ChainedPrepared,
        io: &mut dyn VideoIo,
    ) -> std::result::Result<(), String> {
        match prepared {
            ChainedPrepared::Relay(p) => upscale_video(p, io),
            ChainedPrepared::SeedVr2(p) => upscale_seedvr2(p, io),
        }
    }
}

pub(super) struct ChainedStageInput<'a> {
    /// Lossless RGB24 raw frames produced by the generator (already cropped
    /// to the delivered raster).
    pub raw_frames: &'a Path,
    /// Generated 32 kHz stereo interleaved f32le PCM, if audio was generated.
    pub audio_pcm: Option<&'a Path>,
    pub audio_rate: u32,
    pub out: &'a Path,
    pub ffmpeg: &'a Path,
    pub fps: &'a str,
    pub crf: u8,
    pub pix_fmt: &'a str,
}

struct ChainedIo {
    raw: RawFrames,
    encoder: Encoder,
    out_frame_bytes: usize,
    expected_index: usize,
    out_w: usize,
    out_h: usize,
    label: &'static str,
}

impl VideoIo for ChainedIo {
    fn fetch_frame(&mut self, index: usize, dst: &mut [u8]) -> std::result::Result<(), String> {
        self.raw.read_frame(index, dst)
    }
    fn emit_frame(&mut self, index: usize, src: &[u8]) -> std::result::Result<(), String> {
        if index != self.expected_index {
            return Err(format!(
                "internal: emitted frame {index} out of order (expected {})",
                self.expected_index
            ));
        }
        if src.len() != self.out_frame_bytes {
            return Err("internal: emitted frame size mismatch".into());
        }
        self.encoder.write_frame(src).map_err(|e| e.to_string())?;
        self.expected_index += 1;
        Ok(())
    }
    fn progress(&mut self, stage: &str, done: usize, total: usize) {
        // Throttle per-frame updates to ~5 lines per stage so chained runs do
        // not flood ordinary render logs.
        let step = (total / 4).max(1);
        if done != total && done != 0 && !done.is_multiple_of(step) {
            return;
        }
        if stage == "flash" {
            eprintln!(
                "Chained {} {stage}: {done}/{total} frames ({}x{})",
                self.label, self.out_w, self.out_h
            );
        } else {
            eprintln!("Chained {} {stage}: {done}/{total}", self.label);
        }
    }
}

/// Run the pixel upscaler over the generated raw RGB handoff and encode the
/// final H.264/AAC MP4 once, preserving fps, frame count and generated audio.
pub(super) fn run_chained_stage<B: ChainedBackend>(
    prepared: &ChainedPrepared,
    stage: &ChainedStageInput<'_>,
    backend: &mut B,
) -> Result<()> {
    let (w_in, h_in, out_w, out_h, frames) = (
        prepared.w_in(),
        prepared.h_in(),
        prepared.out_w(),
        prepared.out_h(),
        prepared.frames(),
    );
    if frames <= 1 {
        return Err("chained video upscaling requires frames > 1".into());
    }
    if out_w == 0 || out_h == 0 || !out_w.is_multiple_of(2) || !out_h.is_multiple_of(2) {
        return Err("chained upscaled output must have positive even dimensions for H.264".into());
    }
    if stage.audio_pcm.is_some() && stage.audio_rate == 0 {
        return Err("invalid chained audio sample rate".into());
    }
    let frame_bytes = w_in
        .checked_mul(h_in)
        .and_then(|v| v.checked_mul(3))
        .ok_or("chained frame byte size overflow")?;
    let out_frame_bytes = out_w
        .checked_mul(out_h)
        .and_then(|v| v.checked_mul(3))
        .ok_or("chained output frame byte size overflow")?;
    let expected_bytes = frame_bytes
        .checked_mul(frames)
        .ok_or("chained raw frame byte size overflow")? as u64;
    let meta = std::fs::metadata(stage.raw_frames).map_err(|e| {
        format!(
            "chained handoff raw frames unavailable ({}): {e}",
            stage.raw_frames.display()
        )
    })?;
    if meta.len() != expected_bytes {
        return Err(format!(
            "chained handoff raw frame size {} does not match {w_in}x{h_in}x{frames} RGB24 frames ({expected_bytes} bytes)",
            meta.len()
        )
        .into());
    }
    let audio = match stage.audio_pcm {
        Some(path) => EncoderAudio::PcmFile {
            path,
            rate: stage.audio_rate,
            bitrate: "160k",
        },
        None => EncoderAudio::None,
    };
    backend
        .check_device(prepared)
        .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    let encoder = Encoder::spawn_with(
        stage.ffmpeg,
        frames,
        out_w,
        out_h,
        stage.fps,
        audio,
        stage.out,
        stage.crf,
        stage.pix_fmt,
    )?;
    let raw = RawFrames::open(stage.raw_frames, frame_bytes, frames)?;
    let mut io = ChainedIo {
        raw,
        encoder,
        out_frame_bytes,
        expected_index: 0,
        out_w,
        out_h,
        label: prepared.family_name(),
    };
    eprintln!(
        "Chained upscaler {} {} x{} {}x{} -> {}x{} frames={} fps={} {} -> {}",
        prepared
            .checkpoint()
            .file_name()
            .unwrap_or_default()
            .to_string_lossy(),
        prepared.family_name(),
        prepared.scale(),
        w_in,
        h_in,
        out_w,
        out_h,
        frames,
        stage.fps,
        prepared.detail_line(),
        stage.out.display()
    );
    backend
        .upscale(prepared, &mut io)
        .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    if io.expected_index != frames {
        return Err(format!(
            "{} emitted {} of {frames} frames",
            prepared.family_name(),
            io.expected_index
        )
        .into());
    }
    io.encoder.finish(stage.out)?;
    eprintln!(
        "Done chained {} {}x{} -> {}x{} {} frames fps={} audio={} -> {}",
        prepared.family_name(),
        w_in,
        h_in,
        out_w,
        out_h,
        frames,
        stage.fps,
        match stage.audio_pcm {
            Some(_) => format!("aac {}Hz", stage.audio_rate),
            None => "none".into(),
        },
        stage.out.display()
    );
    Ok(())
}

#[derive(Debug)]
struct DecodedImage {
    width: u32,
    height: u32,
    rgb: Vec<u8>,
}

fn decode_still_image(path: &Path) -> Result<DecodedImage> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("failed to read image {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("input is not a regular file: {}", path.display()).into());
    }
    if meta.len() > MAX_STILL_IMAGE_FILE_BYTES {
        return Err(format!(
            "image file {} exceeds the {} MiB limit",
            path.display(),
            MAX_STILL_IMAGE_FILE_BYTES >> 20
        )
        .into());
    }
    let bytes =
        std::fs::read(path).map_err(|e| format!("failed to read image {}: {e}", path.display()))?;
    let format = StillImageFormat::from_magic(&bytes).ok_or_else(|| {
        format!(
            "unsupported image format for {}: expected PNG, JPEG or WebP",
            path.display()
        )
    })?;
    let image_format = match format {
        StillImageFormat::Png => image::ImageFormat::Png,
        StillImageFormat::Jpeg => image::ImageFormat::Jpeg,
        StillImageFormat::Webp => image::ImageFormat::WebP,
    };
    let mut reader = image::ImageReader::with_format(std::io::Cursor::new(&bytes), image_format);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_STILL_IMAGE_SIDE);
    limits.max_image_height = Some(MAX_STILL_IMAGE_SIDE);
    limits.max_alloc = Some(MAX_STILL_IMAGE_FILE_BYTES);
    reader.limits(limits);
    let decoder = reader
        .into_decoder()
        .map_err(|e| format!("failed to decode image {}: {e}", path.display()))?;
    let (width, height) = decoder.dimensions();
    validate_still_image_dimensions(width, height).map_err(|e| e.to_string())?;
    let dynamic = image::DynamicImage::from_decoder(decoder)
        .map_err(|e| format!("failed to decode image {}: {e}", path.display()))?;
    let rgb = dynamic.into_rgb8();
    if rgb.width() != width || rgb.height() != height {
        return Err("internal: decoded image dimensions changed".into());
    }
    Ok(DecodedImage {
        width,
        height,
        rgb: rgb.into_raw(),
    })
}

fn encode_still_image<W: Write>(
    writer: &mut W,
    format: StillImageFormat,
    rgb: &[u8],
    width: u32,
    height: u32,
) -> Result<()> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or("image size overflow")?;
    if rgb.len() != expected {
        return Err(format!(
            "internal: image buffer length {} does not match {width}x{height} RGB8",
            rgb.len()
        )
        .into());
    }
    let color = image::ExtendedColorType::Rgb8;
    match format {
        StillImageFormat::Png => image::codecs::png::PngEncoder::new(&mut *writer)
            .write_image(rgb, width, height, color)?,
        StillImageFormat::Jpeg => {
            let mut encoder =
                image::codecs::jpeg::JpegEncoder::new_with_quality(&mut *writer, JPEG_QUALITY);
            encoder.encode(rgb, width, height, color)?;
        }
        StillImageFormat::Webp => image::codecs::webp::WebPEncoder::new_lossless(&mut *writer)
            .write_image(rgb, width, height, color)?,
    }
    writer.flush()?;
    Ok(())
}

// Encode into a same-directory temporary file and publish with a no-replace
// hard link, so an existing target is never overwritten and partial files are
// cleaned up on every error path.
fn write_still_image_atomic(
    out: &Path,
    format: StillImageFormat,
    rgb: &[u8],
    width: u32,
    height: u32,
) -> Result<()> {
    let ext = format!(".{}", format.extension());
    let temp = TempPath::new(out, &ext, "out")?;
    {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(temp.path())
            .map_err(|e| {
                format!(
                    "failed to create temporary image output {}: {e}",
                    temp.path().display()
                )
            })?;
        encode_still_image(&mut file, format, rgb, width, height)
            .map_err(|e| format!("failed to encode {} image: {e}", format.name()))?;
    }
    let len = std::fs::metadata(temp.path())
        .map_err(|e| format!("encoded image output is missing: {e}"))?
        .len();
    if len == 0 {
        return Err("encoded image output is empty".into());
    }
    publish(temp.path(), out)
        .map_err(|e| format!("failed to publish output image {}: {e}", out.display()))?;
    Ok(())
}

struct StillImageIo<'a> {
    input: &'a [u8],
    output: Option<Vec<u8>>,
    expected_out_bytes: usize,
    label: &'static str,
}

impl<'a> StillImageIo<'a> {
    fn new(input: &'a [u8], out_w: usize, out_h: usize, label: &'static str) -> Result<Self> {
        let expected_out_bytes = out_w
            .checked_mul(out_h)
            .and_then(|n| n.checked_mul(3))
            .ok_or("output image byte size overflow")?;
        Ok(Self {
            input,
            output: None,
            expected_out_bytes,
            label,
        })
    }
    fn finish(mut self) -> Result<Vec<u8>> {
        self.output
            .take()
            .ok_or_else(|| format!("{} did not emit an output image frame", self.label).into())
    }
}

impl VideoIo for StillImageIo<'_> {
    fn fetch_frame(&mut self, index: usize, dst: &mut [u8]) -> std::result::Result<(), String> {
        if index != 0 {
            return Err(format!(
                "still-image upscaling requested frame {index} (only frame 0 exists)"
            ));
        }
        if dst.len() != self.input.len() {
            return Err(format!(
                "internal: image frame buffer size {} != decoded size {}",
                dst.len(),
                self.input.len()
            ));
        }
        dst.copy_from_slice(self.input);
        Ok(())
    }
    fn emit_frame(&mut self, index: usize, src: &[u8]) -> std::result::Result<(), String> {
        if index != 0 || self.output.is_some() {
            return Err(format!(
                "still-image upscaling received unexpected output frame {index}"
            ));
        }
        if src.len() != self.expected_out_bytes {
            return Err("internal: emitted image frame size mismatch".into());
        }
        self.output = Some(src.to_vec());
        Ok(())
    }
    fn progress(&mut self, stage: &str, done: usize, total: usize) {
        eprintln!("{} image {stage}: {done}/{total}", self.label);
    }
}

fn run_job_seedvr2_image<B: SeedVr2Backend>(job: &Job, backend: &mut B) -> Result<()> {
    validate_paths(job)?;
    let opts = job
        .seedvr2
        .as_ref()
        .ok_or("internal: not a SeedVR2 image job")?;
    let output_format = StillImageFormat::from_extension(&extension_lower(&job.out))
        .ok_or("still-image upscaling output must be .png, .jpg, .jpeg, or .webp")?;
    let (checkpoint, vae) = resolve_seedvr2_assets(job)?;
    let decoded = decode_still_image(&job.input)?;
    let (out_w, out_h) =
        seedvr2_core::still_image_output_size(decoded.width, decoded.height, opts.scale)
            .map_err(|e| e.to_string())?;
    let w_in = decoded.width as usize;
    let h_in = decoded.height as usize;
    let seed_input = opts.seed.unwrap_or(0);
    let prepared = prepare_seedvr2(
        &checkpoint,
        &vae,
        opts,
        h_in,
        w_in,
        1,
        seed_input,
        job.vram_budget,
    )
    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    if prepared.frames != 1 || prepared.h_in != h_in || prepared.w_in != w_in {
        return Err(format!(
            "SeedVR2 image input shape disagrees with the decoded image (planned {}x{}x{}, expected {w_in}x{h_in}x1)",
            prepared.w_in, prepared.h_in, prepared.frames
        )
        .into());
    }
    if prepared.out_w != out_w as usize || prepared.out_h != out_h as usize {
        return Err(format!(
            "SeedVR2 image output dimensions disagree with the x2 plan (planned {}x{}, expected {out_w}x{out_h})",
            prepared.out_w, prepared.out_h
        )
        .into());
    }
    eprintln!("{}", prepared.plan.summary_line());
    backend
        .check_device(&prepared)
        .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    eprintln!(
        "SeedVR2 {} image x2 {}x{} -> {}x{} frames=1 quant={}{} color_fix={} format={}",
        checkpoint.file_name().unwrap_or_default().to_string_lossy(),
        w_in,
        h_in,
        prepared.out_w,
        prepared.out_h,
        prepared.fmt.name(),
        if prepared.on_the_fly {
            " (on-the-fly ConvRot-256)"
        } else {
            ""
        },
        prepared.opts.color_fix.name(),
        output_format.name(),
    );
    let out_rgb = {
        let mut io = StillImageIo::new(&decoded.rgb, prepared.out_w, prepared.out_h, "SeedVR2")?;
        backend
            .upscale(&prepared, &mut io)
            .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
        io.finish()?
    };
    drop(decoded);
    write_still_image_atomic(
        &job.out,
        output_format,
        &out_rgb,
        prepared.out_w as u32,
        prepared.out_h as u32,
    )?;
    eprintln!(
        "Done SeedVR2 image {}x{} -> {}x{} format={} -> {}",
        w_in,
        h_in,
        prepared.out_w,
        prepared.out_h,
        output_format.name(),
        job.out.display()
    );
    Ok(())
}

fn run_job_relayvsr_image<B: UpscaleBackend>(job: &Job, backend: &mut B) -> Result<()> {
    validate_paths(job)?;
    let output_format = StillImageFormat::from_extension(&extension_lower(&job.out))
        .ok_or("still-image upscaling output must be .png, .jpg, .jpeg, or .webp")?;
    let assets = resolve_assets(job)?;
    let decoded = decode_still_image(&job.input)?;
    let (out_w, out_h) = still_image_output_size(decoded.width, decoded.height, assets.scale)
        .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    let w_in = decoded.width as usize;
    let h_in = decoded.height as usize;
    let seed_input = job.relay.seed.unwrap_or(0);
    let prepared = prepare(
        &assets.checkpoint,
        &assets.vae,
        &job.relay,
        h_in,
        w_in,
        1,
        seed_input,
        job.vram_budget,
    )
    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    if prepared.frames != 1 || prepared.h_in != h_in || prepared.w_in != w_in {
        return Err(format!(
            "RelayVSR image input shape disagrees with the decoded image (planned {}x{}x{}, expected {w_in}x{h_in}x1)",
            prepared.w_in, prepared.h_in, prepared.frames
        )
        .into());
    }
    if prepared.out_w != out_w as usize || prepared.out_h != out_h as usize {
        return Err(format!(
            "RelayVSR image output dimensions disagree with the x{} plan (planned {}x{}, expected {out_w}x{out_h})",
            assets.scale, prepared.out_w, prepared.out_h
        )
        .into());
    }
    let keyframes = prepared
        .keyframes()
        .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    if keyframes != vec![0] || prepared.plan.keyframes != 1 || prepared.plan.multi_chunk {
        return Err(format!(
            "RelayVSR image schedule must be a single keyframe/frame (keyframes={keyframes:?}, planned={}, multi_chunk={})",
            prepared.plan.keyframes, prepared.plan.multi_chunk
        )
        .into());
    }
    eprintln!(
        "RelayVSR image plan peak {} MiB (DiT {} MiB, Flash VAE {} MiB, reserve {} MiB) keyframes=1 multi_chunk=false interval={}",
        prepared.plan.peak_bytes >> 20,
        prepared.plan.dit_total_bytes >> 20,
        prepared.plan.flash_total_bytes >> 20,
        tela_core::video_upscale::relayvsr::WORKSPACE_RESERVE_BYTES >> 20,
        prepared.interval,
    );
    backend
        .check_device(&prepared)
        .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    eprintln!(
        "RelayVSR {} image x{} {}x{} -> {}x{} frames=1 quant={}{} detail={} format={}",
        assets
            .checkpoint
            .file_name()
            .unwrap_or_default()
            .to_string_lossy(),
        prepared.arch.upscale_factor,
        w_in,
        h_in,
        prepared.out_w,
        prepared.out_h,
        prepared.fmt.name(),
        if prepared.on_the_fly {
            " (on-the-fly ConvRot-256)"
        } else {
            ""
        },
        prepared.detail,
        output_format.name(),
    );
    let out_rgb = {
        let mut io = StillImageIo::new(&decoded.rgb, prepared.out_w, prepared.out_h, "RelayVSR")?;
        backend
            .upscale(&prepared, &mut io)
            .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
        io.finish()?
    };
    drop(decoded);
    write_still_image_atomic(
        &job.out,
        output_format,
        &out_rgb,
        prepared.out_w as u32,
        prepared.out_h as u32,
    )?;
    eprintln!(
        "Done RelayVSR image {}x{} -> {}x{} format={} -> {}",
        w_in,
        h_in,
        prepared.out_w,
        prepared.out_h,
        output_format.name(),
        job.out.display()
    );
    Ok(())
}

#[cfg(test)]
#[path = "video_upscale_tests.rs"]
mod tests;
