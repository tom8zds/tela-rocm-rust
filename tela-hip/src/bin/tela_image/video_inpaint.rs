//! H3 video region inpainting CLI route (`tela render --canvas VIDEO ...`).
//!
//! CPU host code handles strict option parsing, FFmpeg media decoding, mask
//! alignment and the streaming pixel composite. The canvas latent comes from
//! the gfx1100 video VAE encoder and sampling protection runs through the
//! dedicated inpaint kernels in `tela-hip/src/video_inpaint.rs`.
use super::{ram, session::Result, str_arg, studio, video};
use image::imageops::FilterType;
use serde_json::json;
use std::{
    io::Read,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};
use tela_core::{
    video::{self as core_video, Geometry},
    video_encoder::Clip,
    video_inpaint::{
        aligned_canvas_frames, cover_margins, crop_and_resize_mask, crop_and_resize_rgb,
        has_soft_mask, inpaint_grid, is_image_path, mask_from_rgb, max_video_frames,
        pad_last_rgb_frame, parse_mask_spec, plan_facefix_crop, reduce_mask_to_latent,
        round_up_frames, CropPlan, FacefixComposite, MaskSpec, PixelComposite,
        FACEFIX_SPATIAL_MULTIPLE, MAX_AUDIO_ENCODER_STEPS,
    },
    MappedSafeTensors,
};
use tela_hip::{
    video_forward::{Observation, SampleOptions, StepCache, VideoAttention},
    video_generation::{self, InpaintComposite, InpaintInput, VideoRequest, VideoSource},
};

const MAX_MASK_IMAGE_BYTES: u64 = 256 << 20;
const MAX_MASK_VIDEO_BYTES: usize = 1 << 30;
const MAX_CANVAS_RGB_BYTES: usize = 4 << 30;
const MAX_MASK_PIXEL_BYTES: usize = 4 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AudioMode {
    LockedCanvas,
    Generate,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiffMode {
    Auto,
    Off,
}

#[derive(Clone)]
struct InpaintJob {
    canvas: PathBuf,
    mask: Option<MaskSpec>,
    facefix: bool,
    denoise: f32,
    diff: DiffMode,
    audio: AudioMode,
    frames: Option<usize>,
    size: Option<(usize, usize)>,
    prompt: String,
    neg: Option<String>,
    out: PathBuf,
    ffmpeg: PathBuf,
    ffprobe: Option<PathBuf>,
    crf: u8,
    pix_fmt: String,
    opt: SampleOptions,
}

fn same_media_path(a: &str, b: &str) -> bool {
    if Path::new(a) == Path::new(b) {
        return true;
    }
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

fn parse_attention(v: &str, prior: &mut Option<VideoAttention>) -> Result<()> {
    let mode = match v {
        "attn=bf16" => VideoAttention::Bf16,
        "attn=bf16-wmma" => VideoAttention::Bf16Wmma,
        "attn=int8" => VideoAttention::Int8,
        "attn=ck-int8" if env!("TELA_COMPILED_ARCH") == "gfx1100" => VideoAttention::KitchenInt8,
        "attn=ck-int8-tiled" if env!("TELA_COMPILED_ARCH") == "gfx1100" => {
            VideoAttention::KitchenInt8Tiled
        }
        "attn=ck-sol" if env!("TELA_COMPILED_ARCH") == "gfx1100" => VideoAttention::KitchenSol,
        "attn=ck-sol-tiled" if env!("TELA_COMPILED_ARCH") == "gfx1100" => {
            VideoAttention::KitchenSolTiled
        }
        _ => return Err(format!("unsupported video attention {v}").into()),
    };
    if prior.replace(mode).is_some() {
        return Err("duplicate video attention option".into());
    }
    Ok(())
}

fn parse(args: &[String]) -> Result<InpaintJob> {
    let mut attention = None;
    let mut seen = std::collections::HashSet::new();
    let mut out = None;
    let mut canvas: Option<String> = None;
    let mut mask_raw: Option<String> = None;
    let mut facefix = false;
    let mut denoise_raw: Option<String> = None;
    let mut diff_raw: Option<String> = None;
    let mut audio_raw: Option<String> = None;
    let mut frames_raw: Option<String> = None;
    let mut size_raw: Option<String> = None;
    // Accept the reference optional toggle (`--facefix`, `--facefix on` or
    // `--facefix off`) while keeping every option as a strict flag/value pair.
    let mut expanded: Vec<String> = args.iter().take(2).cloned().collect();
    let rest = args.get(2..).unwrap_or(&[]);
    let mut index = 0;
    while index < rest.len() {
        let key = rest[index].as_str();
        if key == "--facefix" {
            let has_value = rest.get(index + 1).is_some_and(|v| !v.starts_with('-'));
            let value = rest
                .get(index + 1)
                .filter(|v| !v.starts_with('-'))
                .map(|v| v.to_ascii_lowercase())
                .unwrap_or_else(|| "on".into());
            expanded.push("--facefix".into());
            expanded.push(value);
            index += if has_value { 2 } else { 1 };
        } else {
            expanded.push(key.to_owned());
            if let Some(value) = rest.get(index + 1) {
                expanded.push(value.clone());
            }
            index += 2;
        }
    }
    let mut remake: Option<(String, String)> = None;
    let mut pins: Option<(String, String)> = None;
    let mut first_last_pins = false;
    let mut ref_seen = false;
    let mut forbidden_legacy: Option<String> = None;
    for pair in expanded[2..].chunks(2) {
        if pair.len() != 2 || pair[1].starts_with("--") {
            return Err(format!("missing value for {}", pair[0]).into());
        }
        let (key, v) = (pair[0].as_str(), pair[1].as_str());
        if key != "--quant" && !seen.insert(key.to_owned()) {
            return Err(format!("duplicate {key}").into());
        }
        if key == "--refmod" {
            return Err(
                "video inpaint does not support --refmod yet; visual RefMods are available on standard FL2VA/Ref2VA generation only"
                    .into(),
            );
        }
        match key {
            "--canvas" => canvas = Some(v.to_owned()),
            "--mask" => mask_raw = Some(v.to_owned()),
            "--denoise" => denoise_raw = Some(v.to_owned()),
            "--diff-diffusion" => diff_raw = Some(v.to_owned()),
            "--audio" => audio_raw = Some(v.to_owned()),
            "--frames" => frames_raw = Some(v.to_owned()),
            "--size" => size_raw = Some(v.to_owned()),
            "--quant" if v.starts_with("attn=") => parse_attention(v, &mut attention)?,
            "--quant"
                if matches!(
                    v,
                    "dit=w4a8" | "dit=auto" | "text=int8" | "vae-video-dec=int8"
                ) => {}
            "--sampler" if matches!(v, "auto" | "euler") => {}
            "--sampler" => {
                return Err(
                    "video inpaint supports only the Euler sampler (auto/euler); LCM is unavailable"
                        .into(),
                )
            }
            "--lora" if v == "none" => {}
            "--lora" => {
                return Err("video inpaint does not support LoRA adapters; use --lora none".into())
            }
            "--step-cache" if v == "off" => {}
            "--step-cache" => {
                return Err("video inpaint requires --step-cache off".into())
            }
            "--step-cache-thresh" | "--step-cache-alpha" => {
                return Err(format!("{key} is unavailable for video inpaint").into())
            }
            "--video-preset" => {
                return Err(
                    "video inpaint supports only the default Euler preset; --video-preset is unavailable"
                        .into(),
                )
            }
            "--knots" => {
                return Err(
                    "video inpaint uses --steps/--shift/--denoise schedules; --knots is unavailable"
                        .into(),
                )
            }
            "--facefix" => {
                facefix = match v.to_ascii_lowercase().as_str() {
                    "on" | "1" | "true" => true,
                    "off" | "0" | "false" => false,
                    _ => return Err(format!("--facefix expects on or off, got {v}").into()),
                };
            }
            "--remake" => remake = Some((key.to_owned(), v.to_owned())),
            "--pins" => {
                first_last_pins = true;
                pins = Some((key.to_owned(), v.to_owned()));
            }
            "--first-frame" | "--last-frame" => {
                first_last_pins = true;
                forbidden_legacy
                    .get_or_insert_with(|| format!("{key} is unavailable for video inpaint"));
            }
            "--ref" => {
                ref_seen = true;
                forbidden_legacy
                    .get_or_insert_with(|| format!("{key} is unavailable for video inpaint"));
            }
            "--megapixels" => {
                return Err(
                    "video inpaint does not support --megapixels; --facefix uses the fixed 0.26 MP minimum render rule"
                        .into(),
                )
            }
            "--latent-upscaler" => {
                return Err(
                    "latent-upscaler cannot be combined with video inpaint (--canvas VIDEO)".into(),
                )
            }
            "--upscaler" if matches!(v, "off" | "none") => {}
            "--upscaler" => {
                return Err(format!(
                    "--upscaler {v} cannot be combined with video inpaint (--canvas VIDEO)"
                )
                .into())
            }
            "--pix-fmt" if matches!(v, "yuv420p" | "yuv444p") => {}
            "--pix-fmt" => return Err("--pix-fmt expects yuv420p or yuv444p".into()),
            "--preview" if matches!(v, "on" | "off" | "auto" | "ascii" | "ansi") => {}
            "--preview" => {
                return Err("--preview expects on, off, auto, ascii or ansi".into())
            }
            "-o" | "--output" | "--out" => {
                if out.is_some() {
                    return Err("duplicate output path".into());
                }
                out = Some(PathBuf::from(v));
            }
            "--audio-vae"
            | "--crf"
            | "--models"
            | "--device"
            | "--prompt"
            | "--prompt-neg"
            | "--text-encoder"
            | "--tokenizer"
            | "--video-vae"
            | "--checkpoint"
            | "--seed"
            | "--steps"
            | "--cfg"
            | "--vram-budget"
            | "--ram-budget"
            | "--shift"
            | "--ffmpeg"
            | "--ffprobe"
            | "--preview-dir" => {}
            _ => return Err(format!("unsupported H3 video inpaint option {key} {v}").into()),
        }
    }
    if facefix {
        if remake.is_some() {
            return Err("--facefix cannot be combined with --remake".into());
        }
        if first_last_pins {
            return Err(
                "--facefix cannot be combined with --first-frame, --last-frame, or --pins".into(),
            );
        }
        if ref_seen {
            return Err("--facefix cannot be combined with --ref".into());
        }
    } else {
        if let Some((key, value)) = remake.or(pins) {
            return Err(format!("unsupported H3 video inpaint option {key} {value}").into());
        }
        if let Some(message) = forbidden_legacy {
            return Err(message.into());
        }
    }
    let canvas = canvas.ok_or("video inpaint requires --canvas VIDEO")?;
    if is_image_path(&canvas) {
        return Err(
            "video inpaint requires a video --canvas; image canvases use the existing image renderer"
                .into(),
        );
    }
    if Path::new(&canvas)
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("safetensors"))
    {
        return Err("latent .safetensors canvases are not supported by video inpaint".into());
    }
    let out = out.ok_or("video render requires -o FILE.mp4")?;
    if !out
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("mp4"))
    {
        return Err("expected .mp4 output".into());
    }
    let mask = mask_raw
        .as_deref()
        .map(parse_mask_spec)
        .transpose()?
        .flatten();
    if facefix && mask.is_none() {
        return Err("--facefix requires --mask <mask.png|mask.mp4>".into());
    }
    let denoise = match denoise_raw.as_deref() {
        Some(raw) => raw.parse::<f32>()?,
        None => 1.0,
    };
    if !denoise.is_finite() || !(denoise > 0. && denoise <= 1.) {
        return Err("--denoise must be finite and in (0, 1]".into());
    }
    let diff = match diff_raw.as_deref().unwrap_or("auto").to_ascii_lowercase().as_str() {
        "auto" => DiffMode::Auto,
        "off" => DiffMode::Off,
        "on" => {
            return Err(
                "--diff-diffusion on is unsupported: H3 per-row timestep modulation is not implemented for this route; use auto for hard masks or off"
                    .into(),
            )
        }
        _ => return Err("--diff-diffusion expects auto, on or off".into()),
    };
    let audio = match audio_raw
        .as_deref()
        .unwrap_or("auto")
        .to_ascii_lowercase()
        .as_str()
    {
        "auto" | "canvas" | "forced" => AudioMode::LockedCanvas,
        "generate" => AudioMode::Generate,
        "none" => AudioMode::None,
        _ => {
            let raw = audio_raw.as_deref().unwrap_or("");
            if same_media_path(raw, &canvas) {
                AudioMode::LockedCanvas
            } else {
                return Err(
                    "video inpaint --audio accepts auto, canvas, forced, generate or none (or the canvas path itself); external soundtracks are unsupported"
                        .into(),
                );
            }
        }
    };
    let frames = match frames_raw.as_deref() {
        Some(raw) => {
            let n = raw.parse::<usize>()?;
            if n == 0 || n == 1 {
                return Err(
                    "video inpaint requires --frames >= 2 (image-canvas single-frame mode is not supported)"
                        .into(),
                );
            }
            round_up_frames(n)?;
            Some(n)
        }
        None => None,
    };
    let size = match size_raw.as_deref() {
        Some(raw) => {
            let size = raw.to_ascii_lowercase();
            let (w, h) = size.split_once('x').ok_or("use --size WIDTHxHEIGHT")?;
            let (w, h) = (w.parse::<usize>()?, h.parse::<usize>()?);
            if w % 32 != 0 || h % 32 != 0 || w < 64 || h < 64 || w > 4096 || h > 4096 {
                return Err(
                    "--size for video inpaint must be 64..4096 with both sides divisible by 32"
                        .into(),
                );
            }
            Some((w, h))
        }
        None => None,
    };
    let get = |key, default: &str| str_arg(args, key).unwrap_or_else(|| default.into());
    let seed = match get("--seed", "-1").as_str() {
        "-1" => getrandom::u64().map_err(|_| "random seed unavailable")?,
        s => s.parse()?,
    };
    let steps = get("--steps", "25").parse::<usize>()?;
    let shifts = get("--shift", "6/3");
    let (sv, sa) = shifts.split_once('/').ok_or("use --shift video/audio")?;
    let shift = [sv.parse::<f32>()?, sa.parse::<f32>()?];
    let base = core_video::euler_grid(steps, shift[0], shift[1])?;
    let mut knots = base.iter().map(|s| s.video).collect::<Vec<_>>();
    knots.push(base.last().ok_or("empty Euler schedule")?.next);
    inpaint_grid(&knots, denoise, shift)?;
    let cfg = get("--cfg", "1").parse::<f32>()?;
    let neg = str_arg(args, "--prompt-neg")
        .as_deref()
        .map(video::text)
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
    Ok(InpaintJob {
        canvas: PathBuf::from(canvas),
        mask,
        facefix,
        denoise,
        diff,
        audio,
        frames,
        size,
        prompt: video::text(&get("--prompt", ""))?,
        neg,
        out,
        ffmpeg,
        ffprobe: str_arg(args, "--ffprobe").map(PathBuf::from),
        crf,
        pix_fmt: get("--pix-fmt", "yuv420p"),
        opt: SampleOptions {
            steps,
            seed,
            shift,
            cfg,
            vram,
            attention: attention.unwrap_or_else(video::default_attention),
        },
    })
}

pub(super) fn is_inpaint_invocation(args: &[String]) -> bool {
    args.get(2..).unwrap_or(&[]).chunks(2).any(|pair| {
        pair.len() == 2
            && matches!(
                pair[0].as_str(),
                "--canvas" | "--mask" | "--denoise" | "--diff-diffusion" | "--facefix"
            )
    })
}

fn probe_path(ffmpeg: &Path, override_path: Option<&Path>) -> PathBuf {
    if let Some(path) = override_path {
        return path.to_owned();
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
        "ffprobe".into()
    }
}

#[derive(Clone, Debug)]
struct MediaProbe {
    width: usize,
    height: usize,
    fps: f64,
    has_audio: bool,
    audio_channels: Option<usize>,
    video_start: Option<f64>,
    audio_start: Option<f64>,
}

fn parse_rate(value: &str) -> f64 {
    let mut parts = value.split('/');
    let num = parts.next().and_then(|v| v.parse::<f64>().ok());
    let den = parts.next().and_then(|v| v.parse::<f64>().ok());
    match (num, den) {
        (Some(n), Some(d)) if n > 0. && d > 0. => n / d,
        (Some(n), None) if n > 0. => n,
        _ => 0.,
    }
}

fn probe_media(ffprobe: &Path, path: &Path) -> Result<MediaProbe> {
    let path = std::fs::canonicalize(path)?;
    if !path.is_file() {
        return Err("video inpaint needs a local media file".into());
    }
    let output = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-show_entries",
            "stream=codec_type,width,height,avg_frame_rate,r_frame_rate,sample_rate,channels,start_time:stream_tags=rotate:stream_side_data=rotation",
            "-of",
            "json",
        ])
        .arg(&path)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("ffprobe unavailable: {e}"))?;
    if !output.status.success() {
        return Err("ffprobe failed to inspect inpaint media".into());
    }
    let info: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    let streams = info["streams"]
        .as_array()
        .ok_or("probe returned no streams")?;
    let v = streams
        .iter()
        .find(|s| s["codec_type"] == "video")
        .ok_or("media has no video stream")?;
    let axis = |key: &str| {
        v[key]
            .as_u64()
            .filter(|v| (1..=32768).contains(v))
            .map(|v| v as usize)
            .ok_or("invalid video dimensions")
    };
    let (mut width, mut height) = (axis("width")?, axis("height")?);
    let rotation = v["side_data_list"]
        .as_array()
        .and_then(|l| l.iter().find_map(|s| s["rotation"].as_i64()))
        .or_else(|| v["tags"]["rotate"].as_str()?.parse().ok())
        .unwrap_or(0);
    if rotation.rem_euclid(180) == 90 {
        std::mem::swap(&mut width, &mut height);
    }
    let mut fps = v["avg_frame_rate"].as_str().map(parse_rate).unwrap_or(0.);
    if fps <= 0. {
        fps = v["r_frame_rate"].as_str().map(parse_rate).unwrap_or(0.);
    }
    if !fps.is_finite() || fps <= 0. {
        return Err("video has no usable frame rate".into());
    }
    let a = streams.iter().find(|s| s["codec_type"] == "audio");
    let has_audio = a.is_some();
    let audio_channels = a.and_then(|s| s["channels"].as_u64()).map(|v| v as usize);
    let parse_start = |s: &serde_json::Value| {
        s["start_time"]
            .as_str()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite())
    };
    Ok(MediaProbe {
        width,
        height,
        fps,
        has_audio,
        audio_channels,
        video_start: parse_start(v),
        audio_start: a.and_then(parse_start),
    })
}

fn round32(value: usize) -> usize {
    ((value as f64 / 32.).round_ties_even().max(1.) * 32.) as usize
}

/// Reference `pick_frames`: map source frames to 24 fps targets with
/// duplication/hold for low-rate sources. `next` does not need the total
/// source count; streaming callers stop at EOF.
struct Picker {
    base: f64,
    step: f64,
    current: usize,
    clock: f64,
}

impl Picker {
    fn new(src_fps: f64) -> Result<Self> {
        if !src_fps.is_finite() || src_fps <= 0. {
            return Err("invalid source frame rate".into());
        }
        let step = 1. / 24.;
        Ok(Self {
            base: 1. / src_fps,
            step,
            current: 0,
            clock: step,
        })
    }
    fn next(&mut self) -> Result<usize> {
        for _ in 0..1_000_000 {
            if self.clock < self.step {
                self.current = self
                    .current
                    .checked_add(1)
                    .ok_or("frame selection overflow")?;
                self.clock += self.base;
            }
            if self.clock < self.step {
                continue;
            }
            self.clock -= self.step;
            return Ok(self.current);
        }
        Err("source frame rate is too high for frame selection".into())
    }
    #[cfg(test)]
    fn next_with_count(&mut self, source_frames: usize) -> Option<usize> {
        for _ in 0..1_000_000 {
            if self.clock < self.step {
                self.current = self.current.checked_add(1)?;
                if self.current >= source_frames {
                    return None;
                }
                self.clock += self.base;
            }
            if self.clock < self.step {
                continue;
            }
            self.clock -= self.step;
            return Some(self.current);
        }
        None
    }
}

fn read_frame(reader: &mut impl Read, buf: &mut [u8]) -> Result<bool> {
    let mut filled = 0;
    while filled < buf.len() {
        let n = reader.read(&mut buf[filled..])?;
        if n == 0 {
            if filled == 0 {
                return Ok(false);
            }
            return Err("ffmpeg returned an incomplete raw video frame".into());
        }
        filled += n;
    }
    Ok(true)
}

/// Stream 24 fps-selected frames from an FFmpeg-decoded native-rate video.
/// `stop_after` stops early once that many selected frames were delivered.
/// Returns `(selected_count, stopped_early)`.
fn stream_selected_frames(
    ffmpeg: &Path,
    path: &Path,
    width: usize,
    height: usize,
    src_fps: f64,
    stop_after: Option<usize>,
    mut on_selected: impl FnMut(usize, &[u8]) -> Result<()>,
) -> Result<(usize, bool)> {
    let path = std::fs::canonicalize(path)?;
    if !path.is_file() {
        return Err("inpaint media file not found".into());
    }
    let frame_bytes = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or("media frame size overflow")?;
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
        .arg(&path)
        .args([
            "-map", "0:v:0", "-an", "-sn", "-dn", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("FFmpeg unavailable: {e}"))?;
    let mut stdout = child.stdout.take().ok_or("missing FFmpeg stdout")?;
    let mut picker = Picker::new(src_fps)?;
    let mut current = vec![0u8; frame_bytes];
    let mut read_count = 0usize;
    let mut selected = 0usize;
    let mut stopped = false;
    let result: Result<()> = (|| loop {
        let want = picker.next()?;
        while read_count <= want {
            if !read_frame(&mut stdout, &mut current)? {
                return Ok(());
            }
            read_count += 1;
        }
        on_selected(selected, &current)?;
        selected += 1;
        if stop_after.is_some_and(|limit| selected >= limit) {
            stopped = true;
            return Ok(());
        }
    })();
    drop(stdout);
    if result.is_ok() && stopped {
        let _ = child.kill();
    }
    let status = child.wait()?;
    result?;
    if !stopped && !status.success() {
        return Err(format!("FFmpeg video decode failed: {status}").into());
    }
    Ok((selected, stopped))
}

fn fit_cover_frame(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Result<Vec<u8>> {
    let (x, y) = cover_margins(src_w, src_h, dst_w, dst_h);
    let cw = src_w - 2 * x;
    let ch = src_h - 2 * y;
    if cw == 0 || ch == 0 {
        return Err("invalid cover crop".into());
    }
    let mut cropped = Vec::with_capacity(cw * ch * 3);
    if x == 0 && y == 0 && cw == src_w && ch == src_h {
        cropped.extend_from_slice(rgb);
    } else {
        for row in 0..ch {
            let start = ((y + row) * src_w + x) * 3;
            cropped.extend_from_slice(&rgb[start..start + cw * 3]);
        }
    }
    if cw == dst_w && ch == dst_h {
        return Ok(cropped);
    }
    let image = image::RgbImage::from_raw(cw as u32, ch as u32, cropped)
        .ok_or("invalid cropped canvas frame")?;
    let resized = image::imageops::resize(&image, dst_w as u32, dst_h as u32, FilterType::Lanczos3);
    Ok(resized.into_raw())
}

#[derive(Debug)]
struct DecodedCanvas {
    /// Valid selected frames kept for delivery (delivery count `N`).
    rgb: Vec<u8>,
    selected_count: usize,
}

fn checked_canvas_bytes(
    frames: usize,
    frame_bytes: usize,
    limit: usize,
) -> std::result::Result<usize, String> {
    let bytes = frames
        .checked_mul(frame_bytes)
        .ok_or("canvas size overflow")?;
    if bytes > limit {
        return Err(if limit == MAX_CANVAS_RGB_BYTES {
            "canvas RGB buffer exceeds the 4 GiB host limit".into()
        } else {
            format!("canvas RGB buffer ({bytes} bytes) exceeds the {limit}-byte host limit")
        });
    }
    Ok(bytes)
}

fn decode_canvas(
    ffmpeg: &Path,
    path: &Path,
    probe: &MediaProbe,
    out_w: usize,
    out_h: usize,
    explicit_frames: Option<usize>,
    max_capacity: usize,
) -> Result<DecodedCanvas> {
    let out_frame_bytes = out_w
        .checked_mul(out_h)
        .and_then(|n| n.checked_mul(3))
        .ok_or("output frame size overflow")?;
    let mut rgb = Vec::new();
    let selected_count = if let Some(delivered) = explicit_frames {
        if delivered == 0 {
            return Err("video inpaint requires at least two frames".into());
        }
        let grid = round_up_frames(delivered)?;
        if grid > max_capacity {
            return Err(format!(
                "requested {delivered} frames need {grid} aligned frames, exceeding the {max_capacity}-frame capacity at {out_w}x{out_h}"
            )
            .into());
        }
        checked_canvas_bytes(grid, out_frame_bytes, MAX_CANVAS_RGB_BYTES)?;
        let (count, _stopped) = stream_selected_frames(
            ffmpeg,
            path,
            probe.width,
            probe.height,
            probe.fps,
            Some(delivered),
            |_index, frame| {
                if rgb.len().saturating_add(out_frame_bytes) > MAX_CANVAS_RGB_BYTES {
                    return Err(
                        "canvas RGB buffer exceeds the 4 GiB host limit; reduce --size or --frames"
                            .into(),
                    );
                }
                rgb.extend_from_slice(&fit_cover_frame(
                    frame,
                    probe.width,
                    probe.height,
                    out_w,
                    out_h,
                )?);
                Ok(())
            },
        )?;
        if count < delivered {
            return Err(format!("canvas has {count} frames, {delivered} needed").into());
        }
        if rgb.len() != delivered * out_frame_bytes {
            return Err(format!(
                "canvas decoder produced {} RGB bytes, expected {}",
                rgb.len(),
                delivered * out_frame_bytes
            )
            .into());
        }
        delivered
    } else {
        let stop_at = max_capacity
            .checked_add(1)
            .ok_or("canvas frame capacity overflow")?;
        let (count, _stopped) = stream_selected_frames(
            ffmpeg,
            path,
            probe.width,
            probe.height,
            probe.fps,
            Some(stop_at),
            |_index, frame| {
                if rgb.len().saturating_add(out_frame_bytes) > MAX_CANVAS_RGB_BYTES {
                    return Err(
                        "canvas RGB buffer exceeds the 4 GiB host limit; reduce --size".into(),
                    );
                }
                rgb.extend_from_slice(&fit_cover_frame(
                    frame,
                    probe.width,
                    probe.height,
                    out_w,
                    out_h,
                )?);
                Ok(())
            },
        )?;
        if count < 5 {
            return Err("video inpaint canvas needs at least 5 frames at 24 fps".into());
        }
        let grid = aligned_canvas_frames(count)?;
        if count > max_capacity || grid > max_capacity {
            return Err(format!(
                "canvas video exceeds the {max_capacity}-frame capacity at {out_w}x{out_h}; pass --size or shorten the canvas"
            )
            .into());
        }
        checked_canvas_bytes(grid, out_frame_bytes, MAX_CANVAS_RGB_BYTES)?;
        if rgb.len() != count * out_frame_bytes {
            return Err(format!(
                "canvas decoder produced {} RGB bytes, expected {}",
                rgb.len(),
                count * out_frame_bytes
            )
            .into());
        }
        count
    };
    Ok(DecodedCanvas {
        rgb,
        selected_count,
    })
}

fn load_image_mask(path: &Path) -> Result<(Vec<u8>, usize, usize)> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if !matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp") {
        return Err(format!(
            "mask image format .{ext} is unavailable; use PNG, JPEG or WebP (BMP decoding is not enabled in this build)"
        )
        .into());
    }
    let meta = std::fs::metadata(path)?;
    if !meta.is_file() {
        return Err("mask image is not a local file".into());
    }
    if meta.len() > MAX_MASK_IMAGE_BYTES {
        return Err("mask image exceeds the 256 MiB file limit".into());
    }
    let mut reader = image::ImageReader::open(path)?.with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(16384);
    limits.max_image_height = Some(16384);
    limits.max_alloc = Some(MAX_MASK_IMAGE_BYTES);
    reader.limits(limits);
    let image = reader.decode()?.to_rgb8();
    let (w, h) = (image.width() as usize, image.height() as usize);
    if w == 0 || h == 0 || w > 16384 || h > 16384 {
        return Err("invalid mask image dimensions".into());
    }
    Ok((image.into_raw(), w, h))
}

fn load_mask_source_inner(
    ffmpeg: &Path,
    ffprobe: &Path,
    spec: &MaskSpec,
    dst_frames: usize,
    height_width_order: bool,
) -> Result<(Vec<u8>, usize, usize, usize)> {
    spec.validate()?;
    let path = Path::new(&spec.path);
    if !path.is_file() {
        return Err(format!("mask file not found: {}", spec.path).into());
    }
    if is_image_path(&spec.path) {
        let (rgb, w, h) = load_image_mask(path)?;
        // Ordinary inpaint keeps the historical (width, height) tuple order
        // for byte-identical output; FaceFix uses the reference (height,
        // width) order so non-square image masks are not transposed.
        return Ok(if height_width_order {
            (rgb, 1, h, w)
        } else {
            (rgb, 1, w, h)
        });
    }
    let probe = probe_media(ffprobe, path)?;
    let frame_bytes = probe
        .width
        .checked_mul(probe.height)
        .and_then(|n| n.checked_mul(3))
        .ok_or("mask frame size overflow")?;
    let mut rgb = Vec::new();
    let (count, _stopped) = stream_selected_frames(
        ffmpeg,
        path,
        probe.width,
        probe.height,
        probe.fps,
        Some(dst_frames),
        |_index, frame| {
            if rgb.len().saturating_add(frame_bytes) > MAX_MASK_VIDEO_BYTES {
                return Err("mask video native frames exceed the 1 GiB host buffer limit".into());
            }
            rgb.extend_from_slice(frame);
            Ok(())
        },
    )?;
    if count == 0 || rgb.is_empty() {
        return Err("mask video has no decoded frames".into());
    }
    Ok((rgb, count, probe.height, probe.width))
}

fn load_mask_source(
    ffmpeg: &Path,
    ffprobe: &Path,
    spec: &MaskSpec,
    dst_frames: usize,
) -> Result<(Vec<u8>, usize, usize, usize)> {
    load_mask_source_inner(ffmpeg, ffprobe, spec, dst_frames, false)
}

fn load_mask_source_facefix(
    ffmpeg: &Path,
    ffprobe: &Path,
    spec: &MaskSpec,
    dst_frames: usize,
) -> Result<(Vec<u8>, usize, usize, usize)> {
    load_mask_source_inner(ffmpeg, ffprobe, spec, dst_frames, true)
}

fn decode_canvas_audio(ffmpeg: &Path, path: &Path, target_samples: usize) -> Result<Vec<f32>> {
    if target_samples == 0 {
        return Err("invalid target audio length".into());
    }
    let path = std::fs::canonicalize(path)?;
    let output = Command::new(ffmpeg)
        .args([
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
        ])
        .arg(&path)
        .args([
            "-map",
            "0:a:0",
            "-vn",
            "-sn",
            "-dn",
            "-af",
            &format!("aresample=32000,atrim=end_sample={target_samples}"),
            "-ac",
            "2",
            "-ar",
            "32000",
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("FFmpeg unavailable: {e}"))?;
    if !output.status.success() || !output.stderr.is_empty() {
        return Err("canvas audio decode failed".into());
    }
    let bytes = &output.stdout;
    if bytes.len() % 8 != 0 {
        return Err("canvas audio output is not aligned stereo f32le".into());
    }
    let mut pcm = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(*chunk);
        if !v.is_finite() {
            return Err("canvas audio contains non-finite samples".into());
        }
        pcm.push(v);
    }
    let samples = pcm.len() / 2;
    if samples != target_samples {
        return Err(format!(
            "canvas audio has {samples} samples at 32 kHz, {target_samples} needed to match the video; pass --audio generate or --audio none"
        )
        .into());
    }
    Ok(pcm)
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let start = Instant::now();
    let job = parse(args)?;
    let ffprobe = probe_path(&job.ffmpeg, job.ffprobe.as_deref());
    video::check_mux(&job.out, &job.ffmpeg, job.audio != AudioMode::None)?;
    let probe = probe_media(&ffprobe, &job.canvas)?;
    let (out_w, out_h) = match job.size {
        Some(size) => size,
        None => {
            let (w, h) = (round32(probe.width), round32(probe.height));
            if w < 64 || h < 64 || w > 4096 || h > 4096 {
                return Err(format!(
                    "canvas {}x{} rounds to {w}x{h}; pass --size WIDTHxHEIGHT with 64..4096 sides divisible by 32",
                    probe.width, probe.height
                )
                .into());
            }
            (w, h)
        }
    };
    if out_w % 32 != 0
        || out_h % 32 != 0
        || out_w < 64
        || out_h < 64
        || out_w > 4096
        || out_h > 4096
    {
        return Err("video inpaint output must be 64..4096 with both sides divisible by 32".into());
    }
    let facefix = job.facefix;
    let max_capacity = if facefix {
        // FaceFix samples on a render grid of at least 64x64, which is the
        // largest sampling capacity any valid render grid can have. The
        // render-specific capacity is checked once the crop plan is known.
        max_video_frames(64, 64)?
    } else {
        max_video_frames(out_w, out_h)?
    };
    // Decode the canvas before model loading so frame-count and media errors
    // surface without touching VRAM or checkpoints. Explicit N must be covered
    // by the selected source frames; automatic N keeps every selected frame.
    let decoded = decode_canvas(
        &job.ffmpeg,
        &job.canvas,
        &probe,
        out_w,
        out_h,
        job.frames,
        max_capacity,
    )?;
    let delivered_frames = job.frames.unwrap_or(decoded.selected_count);
    let sampling_frames = round_up_frames(delivered_frames)?;
    if delivered_frames < 2 || delivered_frames > sampling_frames || sampling_frames > max_capacity
    {
        return Err(format!(
            "video inpaint needs 2..={max_capacity} delivery frames within the 5 + 17k grid, got {delivered_frames}/{sampling_frames}"
        )
        .into());
    }
    let frame_bytes = out_w * out_h * 3;
    let delivered_bytes =
        checked_canvas_bytes(delivered_frames, frame_bytes, MAX_CANVAS_RGB_BYTES)?;
    checked_canvas_bytes(sampling_frames, frame_bytes, MAX_CANVAS_RGB_BYTES)?;
    if decoded.rgb.len() != delivered_bytes {
        return Err("decoded canvas frame buffer length mismatch".into());
    }
    let mut canvas_rgb = decoded.rgb;
    let mut geometry = if facefix {
        None
    } else {
        let g = Geometry::new(out_w, out_h, sampling_frames)?;
        if g.frames != sampling_frames
            || g.width.min(g.height) < 64
            || g.width.max(g.height) > 4096
            || g.target_rows() > 65023
            || g.audio_ticks > MAX_AUDIO_ENCODER_STEPS
        {
            return Err(
                "video inpaint geometry exceeds the joint sequence or frame grid bounds".into(),
            );
        }
        Some(g)
    };
    let mut facefix_plan: Option<CropPlan> = None;
    if job.audio == AudioMode::LockedCanvas {
        if !probe.has_audio {
            return Err(
                "video inpaint --audio auto/canvas needs the canvas video's soundtrack; pass --audio generate or --audio none"
                    .into(),
            );
        }
        if !matches!(probe.audio_channels, Some(1 | 2)) {
            return Err("canvas audio must be mono or stereo".into());
        }
        let (Some(vs), Some(as_)) = (probe.video_start, probe.audio_start) else {
            return Err(
                "canvas video/audio timestamps are missing; cannot verify soundtrack synchronization"
                    .into(),
            );
        };
        if (vs - as_).abs() > 0.001 {
            return Err(
                "canvas video and audio start times differ by more than 1 ms; refusing to lock unsynchronized audio"
                    .into(),
            );
        }
    }
    let target_samples = (delivered_frames * 32000 + 12) / 24;
    let locked_pcm = if job.audio == AudioMode::LockedCanvas {
        Some(decode_canvas_audio(
            &job.ffmpeg,
            &job.canvas,
            target_samples,
        )?)
    } else {
        None
    };
    let (pixel_mask, latent_mask) = if let Some(spec) = &job.mask {
        let (rgb, src_frames, src_h, src_w) = if facefix {
            load_mask_source_facefix(&job.ffmpeg, &ffprobe, spec, delivered_frames)?
        } else {
            load_mask_source(&job.ffmpeg, &ffprobe, spec, delivered_frames)?
        };
        let plane = out_w.checked_mul(out_h).ok_or("mask plane size overflow")?;
        let pixel_bytes = plane
            .checked_mul(sampling_frames)
            .and_then(|n| n.checked_mul(4))
            .ok_or("mask size overflow")?;
        if pixel_bytes > MAX_MASK_PIXEL_BYTES {
            return Err("pixel mask exceeds the 4 GiB host limit".into());
        }
        // Mask frames past delivery N are padded by holding the last valid
        // frame for the internal 5 + 17k grid, then trimmed for compositing.
        let mut pixel = mask_from_rgb(
            &rgb,
            src_frames,
            src_h,
            src_w,
            sampling_frames,
            out_h,
            out_w,
            spec,
        )?;
        if facefix {
            let plan = plan_facefix_crop(
                &pixel,
                sampling_frames,
                out_h,
                out_w,
                0.0,
                FACEFIX_SPATIAL_MULTIPLE,
            )?;
            if plan.render_w % 32 != 0
                || plan.render_h % 32 != 0
                || plan.render_w < 64
                || plan.render_h < 64
                || plan.render_w > 4096
                || plan.render_h > 4096
            {
                return Err(format!(
                    "--facefix render grid {}x{} must be 64..4096 with both sides divisible by 32",
                    plan.render_w, plan.render_h
                )
                .into());
            }
            let render_capacity = max_video_frames(plan.render_w, plan.render_h)?;
            if sampling_frames > render_capacity {
                return Err(format!(
                    "requested {delivered_frames} frames need {sampling_frames} aligned frames, exceeding the {render_capacity}-frame capacity at {}x{}",
                    plan.render_w, plan.render_h
                )
                .into());
            }
            let g_render = Geometry::new(plan.render_w, plan.render_h, sampling_frames)?;
            if g_render.frames != sampling_frames
                || g_render.width.min(g_render.height) < 64
                || g_render.width.max(g_render.height) > 4096
                || g_render.target_rows() > 65023
                || g_render.audio_ticks > MAX_AUDIO_ENCODER_STEPS
            {
                return Err(
                    "video inpaint facefix render geometry exceeds the joint sequence or frame grid bounds"
                        .into(),
                );
            }
            let render_mask = crop_and_resize_mask(&pixel, sampling_frames, &plan)?;
            let render_mask_bytes = render_mask
                .len()
                .checked_mul(4)
                .ok_or("mask size overflow")?;
            if render_mask_bytes > MAX_MASK_PIXEL_BYTES {
                return Err("facefix render mask exceeds the 4 GiB host limit".into());
            }
            let latent =
                reduce_mask_to_latent(&render_mask, sampling_frames, plan.render_h, plan.render_w)?;
            if job.diff == DiffMode::Auto && has_soft_mask(&latent) {
                return Err(
                    "--diff-diffusion auto with a soft mask needs H3 per-row timestep modulation, which this route does not implement; pass --diff-diffusion off explicitly"
                        .into(),
                );
            }
            let delivery_mask = delivered_frames
                .checked_mul(plane)
                .ok_or("mask size overflow")?;
            pixel.truncate(delivery_mask);
            facefix_plan = Some(plan);
            geometry = Some(g_render);
            (Some(pixel), Some(latent))
        } else {
            let g = geometry.ok_or("missing inpaint geometry")?;
            let latent = reduce_mask_to_latent(&pixel, g.frames, out_h, out_w)?;
            if job.diff == DiffMode::Auto && has_soft_mask(&latent) {
                return Err(
                    "--diff-diffusion auto with a soft mask needs H3 per-row timestep modulation, which this route does not implement; pass --diff-diffusion off explicitly"
                        .into(),
                );
            }
            let delivery_mask = delivered_frames
                .checked_mul(plane)
                .ok_or("mask size overflow")?;
            pixel.truncate(delivery_mask);
            (Some(pixel), Some(latent))
        }
    } else {
        (None, None)
    };
    let g = geometry.ok_or("missing inpaint geometry")?;
    let audio_vae_path = if job.audio != AudioMode::None {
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
    let dit = studio::model_path(
        args,
        "--checkpoint",
        "TELA_VIDEO_DIT",
        "diffusion_models",
        &[
            "minimax-h3-fl2va-int4.safetensors",
            "minimax-h3-ref2va-int4.safetensors",
        ],
    )?;
    let te = studio::model_path(
        args,
        "--text-encoder",
        "TELA_TEXT_ENCODER",
        "text_encoders",
        &["qwen3vl_32b_minimax_h3_int8_convrot.safetensors"],
    )?;
    let tokenizer = studio::tokenizer(args)?;
    let execution = video::Preset::Default.execution(StepCache::Off)?;
    let mut preview = super::Preview::new(args, g.width / 16, g.height / 16)?;
    studio::select_device(args)?;
    if let Some(plan) = &facefix_plan {
        eprintln!(
            "H3 inpaint canvas={} mode=facefix full={}x{} crop={},{} {}x{} render={}x{} frames={} denoise={} sampling_frames={} mask={} diff={:?} audio={:?} seed={} steps={} shift={}/{} CFG={}",
            job.canvas.display(),
            out_w,
            out_h,
            plan.x,
            plan.y,
            plan.w,
            plan.h,
            plan.render_w,
            plan.render_h,
            delivered_frames,
            job.denoise,
            g.frames,
            job.mask.is_some(),
            job.diff,
            job.audio,
            job.opt.seed,
            job.opt.steps,
            job.opt.shift[0],
            job.opt.shift[1],
            job.opt.cfg
        );
    } else {
        eprintln!(
            "H3 inpaint canvas={} {}x{} frames={} sampling_frames={} mask={} denoise={} diff={:?} audio={:?} seed={} steps={} shift={}/{} CFG={}",
            job.canvas.display(),
            out_w,
            out_h,
            delivered_frames,
            g.frames,
            job.mask.is_some(),
            job.denoise,
            job.diff,
            job.audio,
            job.opt.seed,
            job.opt.steps,
            job.opt.shift[0],
            job.opt.shift[1],
            job.opt.cfg
        );
    }
    let clip = if let Some(plan) = &facefix_plan {
        Clip::new(plan.render_w, plan.render_h, g.frames)?
    } else {
        Clip::new(out_w, out_h, g.frames)?
    };
    let clean_video = {
        // Internal sampling grid: repeat the last delivered canvas frame for
        // the tail N..G so encoding matches the padded latent mask. Delivery
        // and pixel compositing still use only the first N frames.
        pad_last_rgb_frame(&mut canvas_rgb, delivered_frames, g.frames, frame_bytes)?;
        let render_rgb = if let Some(plan) = &facefix_plan {
            let render_frame_bytes = plan
                .render_w
                .checked_mul(plan.render_h)
                .and_then(|n| n.checked_mul(3))
                .ok_or("facefix render frame size overflow")?;
            checked_canvas_bytes(g.frames, render_frame_bytes, MAX_CANVAS_RGB_BYTES)?;
            let rgb = crop_and_resize_rgb(&canvas_rgb, g.frames, plan)?;
            if rgb.len() != g.frames * render_frame_bytes {
                return Err("facefix render buffer length mismatch".into());
            }
            Some(rgb)
        } else {
            None
        };
        let encode_input = render_rgb.as_deref().unwrap_or(&canvas_rgb);
        let vae_st = MappedSafeTensors::open(&video_vae)?;
        core_video::inspect_video_vae(&vae_st)?;
        let encode_start = Instant::now();
        let latent =
            tela_hip::video_inpaint::encode_canvas(&vae_st, clip, encode_input, |done, total| {
                eprintln!("Video VAE canvas encode {done}/{total}")
            })?;
        eprintln!(
            "Video inpaint canvas encoded in {:.2?}",
            encode_start.elapsed()
        );
        canvas_rgb.truncate(delivered_bytes);
        latent
    };
    let audio_base = if let Some(pcm) = &locked_pcm {
        let path = audio_vae_path
            .as_ref()
            .ok_or("missing audio VAE path for locked canvas audio")?;
        let st = MappedSafeTensors::open(path)?;
        core_video::inspect_audio_vae(&st)?;
        // Match codecs.cpp encode_sound target crop `{0, audio_t}`: encode
        // exactly `audio_ticks` (grid G) steps over the resampled canvas wave.
        // The delivered N-sample PCM may end before the G-tick tail; the VAE
        // window zero-fills that internal tail only. Delivered PCM stays N.
        Some(tela_hip::audio_encode::encode_ref2va_target(
            &st,
            pcm,
            g.audio_ticks,
            g.audio_ticks,
        )?)
    } else {
        None
    };
    let composite = if let Some(pixel) = pixel_mask {
        let spec = job.mask.as_ref().ok_or("missing mask spec")?;
        Some(match &facefix_plan {
            Some(plan) => InpaintComposite::Facefix(FacefixComposite::new(
                canvas_rgb,
                pixel,
                delivered_frames,
                *plan,
                spec.feather_px,
            )?),
            None => InpaintComposite::Full(PixelComposite::new(
                canvas_rgb,
                pixel,
                delivered_frames,
                out_w,
                out_h,
                spec.feather_px,
            )?),
        })
    } else {
        drop(canvas_rgb);
        None
    };
    let base = core_video::euler_grid(job.opt.steps, job.opt.shift[0], job.opt.shift[1])?;
    let mut knots = base.iter().map(|s| s.video).collect::<Vec<_>>();
    knots.push(base.last().ok_or("empty Euler schedule")?.next);
    let actual_steps = inpaint_grid(&knots, job.denoise, job.opt.shift)?.len();
    let mut host = ram::HostCache::from_args(args, false)?;
    let source = VideoSource {
        dit: &dit,
        video_vae: &video_vae,
        audio_vae: if job.audio == AudioMode::Generate {
            audio_vae_path.as_deref()
        } else {
            None
        },
        tokenizer: &tokenizer,
    };
    let request = VideoRequest {
        grid: g,
        frames: delivered_frames,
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
    let mut step_time = Duration::ZERO;
    let inpaint = InpaintInput {
        clean_video: &clean_video,
        mask_video: latent_mask.as_deref(),
        audio_base: audio_base.as_deref(),
        delivered_pcm: locked_pcm,
        denoise: job.denoise,
        composite,
    };
    let sampled = video_generation::generate_inpaint_with_adapter(
        source,
        request,
        inpaint,
        move |st, prompt| {
            video::encode_condition(
                &te_path,
                dit_path,
                st,
                prompt,
                None,
                &mut host,
                cache_dir.as_deref(),
                status,
            )
        },
        |step, sigma, thumbnail, dt, _wall| {
            step_time += dt;
            preview.step(step, actual_steps, sigma, thumbnail, dt, step_time)
        },
    )?;
    let mut profile = sampled.profile.clone();
    let decode = Instant::now();
    let audio_time = sampled.audio_time;
    let audio_samples = sampled.audio().map(|samples| samples.to_vec());
    let audio = if let Some(samples) = &audio_samples {
        let peak = samples.iter().fold(0f32, |v, x| v.max(x.abs()));
        eprintln!(
            "Audio 32000 Hz stereo samples={} peak={peak:.6} decode {audio_time:.2?}",
            samples.len() / 2
        );
        Some(samples.as_slice())
    } else {
        None
    };
    let mut stats = tela_hip::video_decode::DecodeStats::default();
    let output_grid = if facefix_plan.is_some() {
        Geometry::new(out_w, out_h, sampling_frames)?
    } else {
        g
    };
    video::encode_inpaint_mp4(
        &job.out,
        &job.ffmpeg,
        output_grid,
        delivered_frames,
        job.crf,
        &job.pix_fmt,
        audio,
        |emit| {
            stats = sampled.stream_profiled(emit)?;
            Ok(())
        },
        |_| Ok(()),
    )?;
    if std::env::var("TELA_VIDEO_PROFILE").as_deref() == Ok("1") {
        profile["vae_tiles"] = json!(stats.tiles);
        profile["vae_batches"] = json!(stats.batches);
        profile["vae_batch_capacity"] = json!(stats.capacity);
        profile["vae_tiles_ms"] = json!(stats.tile_ms);
        profile["vae_setup_ms"] = json!(stats.setup_ms);
        profile["prompt_cache"] = json!(cache_status);
        profile["audio_decode_ms"] = json!(audio_time.as_secs_f64() * 1e3);
        profile["video_decode_and_mux_ms"] = json!(decode.elapsed().as_secs_f64() * 1e3);
        profile["total_ms"] = json!(start.elapsed().as_secs_f64() * 1e3);
        profile["crf"] = json!(job.crf);
        profile["pix_fmt"] = json!(job.pix_fmt);
        profile["workflow"] = json!("video-inpaint");
        profile["surface"] = json!("video");
        profile["size"] = json!(job.size.unwrap_or((out_w, out_h)));
        profile["output_size"] = json!([out_w, out_h]);
        profile["frames"] = json!(delivered_frames);
        profile["delivered_frames"] = json!(delivered_frames);
        profile["sampling_frames"] = json!(g.frames);
        profile["padded_frames"] = json!(g.frames);
        profile["requested_frames"] = json!(job.frames);
        profile["audio"] = json!(job.audio != AudioMode::None);
        profile["inpaint_denoise"] = json!(job.denoise);
        profile["inpaint_sampling_steps"] = json!(actual_steps);
        profile["inpaint_mask"] = json!(job.mask.is_some());
        profile["inpaint_mask_grow_px"] = json!(job.mask.as_ref().map_or(0, |m| m.grow_px));
        profile["inpaint_mask_feather_px"] = json!(job.mask.as_ref().map_or(0, |m| m.feather_px));
        profile["inpaint_mask_invert"] = json!(job.mask.as_ref().is_some_and(|m| m.invert));
        profile["inpaint_diff_diffusion"] = json!(match job.diff {
            DiffMode::Auto => "auto",
            DiffMode::Off => "off",
        });
        profile["inpaint_audio_mode"] = json!(match job.audio {
            AudioMode::LockedCanvas => "locked_canvas",
            AudioMode::Generate => "generate",
            AudioMode::None => "none",
        });
        if let Some(plan) = &facefix_plan {
            profile["inpaint_facefix"] = json!(true);
            profile["inpaint_facefix_full"] = json!([out_w, out_h]);
            profile["inpaint_facefix_crop"] = json!([plan.x, plan.y, plan.w, plan.h]);
            profile["inpaint_facefix_render"] = json!([plan.render_w, plan.render_h]);
        }
        profile["inpaint_canvas"] = json!(job.canvas);
        println!("TELA_VIDEO_PROFILE_V1 {profile}");
    }
    eprintln!(
        "Done {}x{} {} frames 24 fps inpaint decode {:.2?} total {:.2?}",
        out_w,
        out_h,
        delivered_frames,
        decode.elapsed() + audio_time,
        start.elapsed()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(line: &str) -> Vec<String> {
        line.split_whitespace().map(str::to_owned).collect()
    }

    fn require_media_tools() -> Result<()> {
        for (tool, marker) in [("ffmpeg", "ffmpeg version"), ("ffprobe", "ffprobe version")] {
            let output = Command::new(tool)
                .arg("-version")
                .output()
                .map_err(|e| format!("{tool} is required on PATH for real-media tests: {e}"))?;
            let version = String::from_utf8_lossy(&output.stdout);
            if !output.status.success() || !version.starts_with(marker) {
                return Err(
                    format!("{tool} -version did not report a usable tool: {version}").into(),
                );
            }
            eprintln!("{}", version.lines().next().unwrap_or_default());
        }
        Ok(())
    }

    #[test]
    fn parse_requires_video_canvas_and_rejects_image_and_unknowns() {
        let ok = parse(&args(
            "tela render --canvas clip.mp4 --mask m.png:invert:grow=2:feather=3 --denoise 0.75 --audio none --prompt cat --size 128x96 --frames 24 --seed 7 -o out.mp4",
        ))
        .unwrap();
        assert_eq!(ok.denoise, 0.75);
        assert_eq!(ok.audio, AudioMode::None);
        assert_eq!(ok.size, Some((128, 96)));
        assert_eq!(ok.frames, Some(24));
        assert_eq!(ok.opt.seed, 7);
        assert!(ok.mask.as_ref().unwrap().invert);
        assert_eq!(ok.mask.as_ref().unwrap().grow_px, 2);
        assert_eq!(ok.mask.as_ref().unwrap().feather_px, 3);
        assert!(parse(&args(
            "tela render --canvas clip.png --prompt cat -o out.mp4"
        ))
        .is_err());
        assert!(parse(&args(
            "tela render --prompt cat --size 64x64 --frames 5 -o out.mp4"
        ))
        .is_err());
        for bad in [
            "--denoise 0",
            "--denoise -0.2",
            "--denoise 1.5",
            "--denoise NaN",
            "--diff-diffusion on",
            "--frames 1",
            "--frames 0",
            "--size 128x120",
            "--size 32x64",
            "--sampler lcm",
            "--step-cache tea",
            "--video-preset czx15",
            "--lora adapter.safetensors",
            "--ref ref.png",
            "--first-frame f.png",
            "--knots 1,0",
            "--audio soundtrack.wav",
            "--extend clip.mp4",
            "--dub clip.mp4",
            "--upscaler relayvsr",
            "--latent-upscaler model.safetensors",
            "-i clip.mp4",
            "--unknown value",
        ] {
            let line = format!("tela render --canvas clip.mp4 --prompt cat -o out.mp4 {bad}");
            assert!(parse(&args(&line)).is_err(), "{bad}");
        }
        // --audio with the canvas path itself locks canvas audio; different
        // external paths are explicitly rejected.
        let same = parse(&args(
            "tela render --canvas clip.mp4 --audio clip.mp4 --prompt cat -o out.mp4",
        ))
        .unwrap();
        assert_eq!(same.audio, AudioMode::LockedCanvas);
        // --denoise/--mask/--diff-diffusion require canvas (always) and
        // --mask off means no mask.
        let off = parse(&args(
            "tela render --canvas clip.mp4 --mask off --diff-diffusion auto --prompt cat -o out.mp4",
        ))
        .unwrap();
        assert!(off.mask.is_none());
        assert_eq!(off.diff, DiffMode::Auto);
    }

    #[test]
    fn parse_facefix_toggle_mask_and_conflicts() {
        let parse_err = |line: &str| -> String {
            parse(&args(line))
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default()
        };
        let base = "tela render --canvas clip.mp4 --mask m.png:feather=4 --prompt cat -o out.mp4";
        // Bare toggle matches the reference `--facefix` usage.
        let job = parse(&args(&format!("{base} --facefix"))).unwrap();
        assert!(job.facefix);
        assert_eq!(job.mask.as_ref().unwrap().feather_px, 4);
        for (value, expected) in [
            ("on", true),
            ("off", false),
            ("1", true),
            ("0", false),
            ("true", true),
            ("false", false),
        ] {
            let job = parse(&args(&format!("{base} --facefix {value}"))).unwrap();
            assert_eq!(job.facefix, expected, "{value}");
        }
        // A bare toggle before another flag still parses as on.
        let job = parse(&args(
            "tela render --canvas clip.mp4 --mask m.png --facefix --denoise 0.65 --prompt cat -o out.mp4",
        ))
        .unwrap();
        assert!(job.facefix);
        assert_eq!(job.denoise, 0.65);
        // Ordinary inpaint (facefix off or absent) is unchanged and may omit
        // the mask.
        let job = parse(&args(
            "tela render --canvas clip.mp4 --facefix off --prompt cat -o out.mp4",
        ))
        .unwrap();
        assert!(!job.facefix);
        assert!(job.mask.is_none());
        let job = parse(&args(
            "tela render --canvas clip.mp4 --denoise 0.5 --prompt cat -o out.mp4",
        ))
        .unwrap();
        assert!(!job.facefix);
        // FaceFix requires an explicit active mask (off/empty is no mask).
        for bad in [
            "tela render --canvas clip.mp4 --facefix --prompt cat -o out.mp4",
            "tela render --canvas clip.mp4 --mask off --facefix --prompt cat -o out.mp4",
            "tela render --canvas clip.mp4 --mask none --facefix on --prompt cat -o out.mp4",
        ] {
            let err = parse_err(bad);
            assert!(err.contains("--facefix requires --mask"), "{bad}: {err}");
        }
        // FaceFix requires a video canvas and rejects invalid toggle values.
        let err = parse_err("tela render --facefix --prompt cat -o out.mp4");
        assert!(err.contains("--canvas"), "{err}");
        let err = parse_err(
            "tela render --canvas frame.png --mask m.png --facefix --prompt cat -o out.mp4",
        );
        assert!(err.contains("video --canvas"), "{err}");
        for bad in ["maybe", "2"] {
            let err = parse_err(&format!("{base} --facefix {bad}"));
            assert!(err.contains("--facefix expects on or off"), "{bad}: {err}");
        }
        assert!(
            parse_err(&format!("{base} --facefix --facefix on")).contains("duplicate --facefix")
        );
        // Reference conflict rules.
        let err = parse_err(&format!("{base} --facefix --remake on"));
        assert!(
            err.contains("--facefix cannot be combined with --remake"),
            "{err}"
        );
        for extra in ["--first-frame f.png", "--last-frame l.png", "--pins 0"] {
            let err = parse_err(&format!("{base} --facefix {extra}"));
            assert!(
                err.contains(
                    "--facefix cannot be combined with --first-frame, --last-frame, or --pins"
                ),
                "{extra}: {err}"
            );
        }
        let err = parse_err(&format!("{base} --facefix --ref r.png"));
        assert!(
            err.contains("--facefix cannot be combined with --ref"),
            "{err}"
        );
        // Explicit megapixels is not implemented: reject with the fixed rule.
        let err = parse_err(&format!("{base} --facefix --megapixels 0.5"));
        assert!(err.contains("--megapixels"), "{err}");
        assert!(err.contains("0.26 MP"), "{err}");
        // Conflicts without facefix keep the original unavailable errors.
        for (extra, needle) in [
            ("--remake on", "unsupported"),
            ("--pins 0", "unsupported"),
            ("--first-frame f.png", "unavailable"),
            ("--ref r.png", "unavailable"),
        ] {
            let line = format!("tela render --canvas clip.mp4 --prompt cat -o out.mp4 {extra}");
            let err = parse_err(&line);
            assert!(err.contains(needle), "{extra}: {err}");
        }
    }

    #[test]
    fn parse_audio_modes_and_duplicate_options() {
        for (value, expected) in [
            ("auto", AudioMode::LockedCanvas),
            ("canvas", AudioMode::LockedCanvas),
            ("forced", AudioMode::LockedCanvas),
            ("generate", AudioMode::Generate),
            ("none", AudioMode::None),
        ] {
            let job = parse(&args(&format!(
                "tela render --canvas clip.mp4 --audio {value} --prompt cat -o out.mp4"
            )))
            .unwrap();
            assert_eq!(job.audio, expected, "{value}");
        }
        assert!(parse(&args(
            "tela render --canvas a.mp4 --canvas b.mp4 --prompt cat -o out.mp4"
        ))
        .is_err());
        assert!(parse(&args(
            "tela render --canvas a.mp4 --prompt cat --prompt dog -o out.mp4"
        ))
        .is_err());
        let job = parse(&args(
            "tela render --canvas a.mp4 --prompt cat --quant attn=bf16 --quant text=int8 --quant attn=bf16 -o out.mp4",
        ));
        assert!(job.is_err());
        assert!(parse(&args(
            "tela render --canvas a.mp4 --prompt cat --quant attn=bf16 --quant text=int8 -o out.mp4"
        ))
        .is_ok());
    }

    #[test]
    fn picker_matches_reference_24fps_selection() {
        let mut p = Picker::new(24.).unwrap();
        let seen: Vec<_> = (0..5).map(|_| p.next_with_count(5).unwrap()).collect();
        assert_eq!(seen, [0, 1, 2, 3, 4]);
        assert_eq!(p.next_with_count(5), None);
        // 12 fps duplicates to 24 fps using the reference clock state machine.
        let mut p = Picker::new(12.).unwrap();
        let mut seen = Vec::new();
        while let Some(i) = p.next_with_count(5) {
            seen.push(i);
            if seen.len() > 20 {
                break;
            }
        }
        assert_eq!(seen, [0, 1, 1, 2, 2, 3, 3, 4, 4]);
        // 30 fps drops to 24 fps.
        let mut p = Picker::new(30.).unwrap();
        let mut seen = Vec::new();
        while let Some(i) = p.next_with_count(30) {
            seen.push(i);
            if seen.len() > 40 {
                break;
            }
        }
        assert_eq!(seen.len(), 24);
        assert!(seen.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(seen[0], 0);
        assert!(seen.last().unwrap() < &30);
        assert!(Picker::new(0.).is_err());
    }

    #[test]
    fn cover_rounding_and_validation_helpers() {
        assert_eq!(round32(720), 704);
        assert_eq!(round32(736), 736);
        assert_eq!(round32(1080), 1088);
        assert_eq!(round32(16), 32);
        // Fit-cover frame uses centered margins from the core helper.
        let src = vec![10u8; 4 * 2 * 3];
        let fitted = fit_cover_frame(&src, 4, 2, 2, 2).unwrap();
        assert_eq!(fitted.len(), 2 * 2 * 3);
        assert!(fitted.iter().all(|v| *v == 10));
        assert_eq!(MAX_MASK_IMAGE_BYTES, 256 << 20);
    }

    #[test]
    fn invocation_predicate_recognizes_only_inpaint_options() {
        assert!(!is_inpaint_invocation(&args(
            "tela render --prompt cat --frames 24 -o a.mp4"
        )));
        for line in [
            "tela render --canvas clip.mp4 --prompt cat -o a.mp4",
            "tela render --mask m.png --prompt cat -o a.png",
            "tela render --denoise 0.5 --prompt cat -o a.png",
            "tela render --diff-diffusion off --prompt cat -o a.png",
            "tela render --facefix --prompt cat -o a.mp4",
            "tela render --canvas clip.mp4 --mask m.png --facefix -o a.mp4",
        ] {
            assert!(is_inpaint_invocation(&args(line)), "{line}");
        }
    }

    #[test]
    fn ffmpeg_synthetic_inpaint_mp4_output_validation() -> Result<()> {
        require_media_tools()?;
        let ffmpeg = Path::new("ffmpeg");
        let ffprobe = Path::new("ffprobe");
        let root =
            std::env::temp_dir().join(format!("tela-inpaint-out-{}", getrandom::u64().unwrap()));
        std::fs::create_dir(&root)?;
        // Deliver six frames from a 22-frame internal grid to check strict
        // trimming at mux time.
        let g = Geometry::new(64, 64, 6)?;
        assert_eq!(g.frames, 22);
        let frames = 6usize;
        let frame = [17u8, 31u8, 63u8].repeat(64 * 64);
        assert_eq!(frame.len(), 64 * 64 * 3);
        let target = (frames * 32000 + 12) / 24;
        let pcm = (0..target * 2)
            .map(|i| ((i as f32) * 0.01).sin() * 0.2)
            .collect::<Vec<f32>>();
        let with_audio = root.join("with_audio.mp4");
        video::encode_inpaint_mp4(
            &with_audio,
            ffmpeg,
            g,
            frames,
            16,
            "yuv420p",
            Some(&pcm),
            |emit| {
                for _ in 0..frames {
                    emit(&frame)?;
                }
                Ok(())
            },
            |_| Ok(()),
        )?;
        let info = Command::new(ffprobe)
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,codec_name,width,height,nb_frames,channels,sample_rate,duration",
                "-of",
                "json",
            ])
            .arg(&with_audio)
            .output()?;
        assert!(info.status.success());
        let info: serde_json::Value = serde_json::from_slice(&info.stdout)?;
        let streams = info["streams"].as_array().unwrap();
        assert_eq!(streams.len(), 2);
        let video = streams.iter().find(|s| s["codec_type"] == "video").unwrap();
        let audio = streams.iter().find(|s| s["codec_type"] == "audio").unwrap();
        assert_eq!(video["codec_name"], "h264");
        assert_eq!(video["width"], 64);
        assert_eq!(video["height"], 64);
        assert_eq!(video["nb_frames"], frames.to_string());
        assert_eq!(audio["codec_name"], "aac");
        assert_eq!(audio["channels"], 2);
        assert_eq!(audio["sample_rate"], "32000");
        let expected = frames as f64 / 24.;
        assert!((video["duration"].as_str().unwrap().parse::<f64>()? - expected).abs() < 0.05);
        assert!((audio["duration"].as_str().unwrap().parse::<f64>()? - expected).abs() < 0.06);
        // Silent route emits a single video stream and refuses overwrite.
        let silent = root.join("silent.mp4");
        video::encode_inpaint_mp4(
            &silent,
            ffmpeg,
            g,
            frames,
            16,
            "yuv420p",
            None,
            |emit| {
                for _ in 0..frames {
                    emit(&frame)?;
                }
                Ok(())
            },
            |_| Ok(()),
        )?;
        let info = Command::new(ffprobe)
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,codec_name",
                "-of",
                "json",
            ])
            .arg(&silent)
            .output()?;
        assert!(info.status.success());
        let info: serde_json::Value = serde_json::from_slice(&info.stdout)?;
        assert_eq!(info["streams"].as_array().unwrap().len(), 1);
        assert!(video::encode_inpaint_mp4(
            &silent,
            ffmpeg,
            g,
            frames,
            16,
            "yuv420p",
            None,
            |emit| {
                for _ in 0..frames {
                    emit(&frame)?;
                }
                Ok(())
            },
            |_| Ok(()),
        )
        .is_err());
        // A decoder that emits past delivered N is rejected, not muxed.
        let overflow = root.join("overflow.mp4");
        assert!(video::encode_inpaint_mp4(
            &overflow,
            ffmpeg,
            g,
            frames,
            16,
            "yuv420p",
            None,
            |emit| {
                for _ in 0..frames + 1 {
                    emit(&frame)?;
                }
                Ok(())
            },
            |_| Ok(()),
        )
        .is_err());
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn ffmpeg_synthetic_media_decode_mask_and_audio() -> Result<()> {
        require_media_tools()?;
        let root = std::env::temp_dir().join(format!("tela-inpaint-{}", getrandom::u64().unwrap()));
        std::fs::create_dir(&root)?;
        let clip = root.join("canvas.mp4");
        let mask_png = root.join("mask.png");
        let mask_mp4 = root.join("mask.mp4");
        let ffmpeg = Path::new("ffmpeg");
        let ffprobe = Path::new("ffprobe");
        // 24 fps, 6 frames, 64x64, with matching 32 kHz stereo audio.
        let status = Command::new(ffmpeg)
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x64:rate=24:duration=0.25",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=32000:duration=0.25",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ac",
                "2",
                "-shortest",
            ])
            .arg(&clip)
            .status()?;
        assert!(status.success(), "synthesize canvas clip");
        let status = Command::new(ffmpeg)
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:size=64x64",
                "-frames:v",
                "1",
            ])
            .arg(&mask_png)
            .status()?;
        assert!(status.success(), "synthesize mask png");
        let status = Command::new(ffmpeg)
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=32x32:rate=24:duration=0.25",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&mask_mp4)
            .status()?;
        assert!(status.success(), "synthesize mask video");
        let probe = probe_media(ffprobe, &clip)?;
        assert_eq!((probe.width, probe.height), (64, 64));
        assert!((probe.fps - 24.).abs() < 1e-3);
        assert!(probe.has_audio);
        assert_eq!(probe.audio_channels, Some(2));
        let decoded = decode_canvas(ffmpeg, &clip, &probe, 64, 64, None, 22)?;
        assert_eq!(decoded.rgb.len(), 6 * 64 * 64 * 3);
        assert_eq!(decoded.selected_count, 6);
        // Automatic N=6 keeps all six selected frames; internal G=22 pads the
        // last canvas frame without changing delivery.
        assert_eq!(aligned_canvas_frames(6)?, 22);
        let mut padded = decoded.rgb.clone();
        pad_last_rgb_frame(&mut padded, 6, 22, 64 * 64 * 3)?;
        assert_eq!(padded.len(), 22 * 64 * 64 * 3);
        let last_start = 21 * 64 * 64 * 3;
        assert_eq!(&padded[last_start..], &decoded.rgb[5 * 64 * 64 * 3..]);
        // Explicit N=5 and N=6 check source availability against N, not G.
        let five = decode_canvas(ffmpeg, &clip, &probe, 64, 64, Some(5), 22)?;
        assert_eq!(five.rgb.len(), 5 * 64 * 64 * 3);
        assert_eq!(five.selected_count, 5);
        let six = decode_canvas(ffmpeg, &clip, &probe, 64, 64, Some(6), 22)?;
        assert_eq!(six.rgb.len(), 6 * 64 * 64 * 3);
        assert_eq!(six.selected_count, 6);
        // Asking for more frames than the source selected fails with the
        // canvas frame count error, not a silent short return.
        let short = decode_canvas(ffmpeg, &clip, &probe, 64, 64, Some(22), 22);
        assert!(short.unwrap_err().to_string().contains("canvas has"));
        let short = decode_canvas(ffmpeg, &clip, &probe, 64, 64, Some(7), 22);
        assert!(short
            .unwrap_err()
            .to_string()
            .contains("canvas has 6 frames, 7 needed"));
        // Automatic and explicit grids beyond capacity are rejected.
        assert!(decode_canvas(ffmpeg, &clip, &probe, 64, 64, None, 5).is_err());
        assert!(decode_canvas(ffmpeg, &clip, &probe, 64, 64, Some(6), 5).is_err());
        // Host RGB limit check rejects before allocation when over budget.
        assert!(checked_canvas_bytes(2, 64, 127).is_err());
        assert_eq!(checked_canvas_bytes(2, 64, 128).unwrap(), 128);
        // Static PNG mask repeats to all output frames, including internal
        // sampling padding.
        let spec = MaskSpec {
            path: mask_png.display().to_string(),
            invert: true,
            ..Default::default()
        };
        let (rgb, frames, mh, mw) = load_mask_source(ffmpeg, ffprobe, &spec, 6)?;
        assert_eq!((frames, mw, mh), (1, 64, 64));
        let pixel = mask_from_rgb(&rgb, frames, mh, mw, 22, 64, 64, &spec)?;
        assert_eq!(pixel.len(), 22 * 64 * 64);
        assert!(pixel.iter().all(|v| *v == 1.));
        let reduced = reduce_mask_to_latent(&pixel, 22, 64, 64)?;
        assert_eq!(reduced.len(), 24 * 7 * 4 * 4);
        assert!(!has_soft_mask(&reduced));
        // Video mask loads at most delivery N; the internal grid holds the
        // last delivered mask frame for padding, then trims back to N.
        let video_spec = MaskSpec {
            path: mask_mp4.display().to_string(),
            ..Default::default()
        };
        let (vrgb, vframes, vh, vw) = load_mask_source(ffmpeg, ffprobe, &video_spec, 6)?;
        assert_eq!(vframes, 6);
        assert_eq!((vw, vh), (32, 32));
        assert_eq!(vrgb.len(), 6 * 32 * 32 * 3);
        let mut held = mask_from_rgb(&vrgb, vframes, vh, vw, 22, 64, 64, &video_spec)?;
        assert_eq!(held.len(), 22 * 64 * 64);
        assert_eq!(&held[21 * 64 * 64..], &held[5 * 64 * 64..6 * 64 * 64]);
        held.truncate(6 * 64 * 64);
        let composite = PixelComposite::new(decoded.rgb.clone(), held, 6, 64, 64, 0)?;
        let mut frame_out = vec![0u8; 64 * 64 * 3];
        for frame in 0..6 {
            composite.apply_frame(frame, &vec![50u8; 64 * 64 * 3], &mut frame_out)?;
        }
        assert!(composite
            .apply_frame(6, &vec![50u8; 64 * 64 * 3], &mut frame_out)
            .is_err());
        // Wrong-length RGB is rejected by the core helper.
        assert!(mask_from_rgb(
            &vrgb[..vrgb.len() - 3],
            vframes,
            vh,
            vw,
            5,
            64,
            64,
            &video_spec
        )
        .is_err());
        // Locked canvas audio resamples to exact target samples for delivery
        // N=6 (target 8000) while the internal G=22 grid has 37 audio ticks.
        let target = (6 * 32000 + 12) / 24;
        assert_eq!(target, 8000);
        let g = Geometry::new(64, 64, 6)?;
        assert_eq!(g.frames, 22);
        assert_eq!(g.audio_ticks, 37);
        assert!(g.audio_ticks * 800 > target);
        let pcm = decode_canvas_audio(ffmpeg, &clip, target)?;
        assert_eq!(pcm.len(), target * 2);
        assert!(pcm.iter().all(|v| v.is_finite()));
        assert!(pcm.iter().any(|v| v.abs() > 1e-6));
        // A short source soundtrack or an overlong target is rejected instead
        // of silently padded.
        let short_audio_clip = root.join("short_audio.mp4");
        let status = Command::new(ffmpeg)
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x64:rate=24:duration=0.25",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=32000:duration=0.10",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ac",
                "2",
            ])
            .arg(&short_audio_clip)
            .status()?;
        assert!(status.success(), "synthesize short audio clip");
        assert!(decode_canvas_audio(ffmpeg, &short_audio_clip, target).is_err());
        assert!(decode_canvas_audio(ffmpeg, &clip, target * 3).is_err());
        // Streaming pixel composite preserves black protected mask pixels.
        let orig = vec![200u8; 64 * 64 * 3];
        let gen = vec![50u8; 64 * 64 * 3];
        let soft_spec = MaskSpec {
            path: mask_png.display().to_string(),
            ..Default::default()
        };
        let (mask_rgb, mf, mh, mw) = load_mask_source(ffmpeg, ffprobe, &soft_spec, 1)?;
        let dark = mask_from_rgb(&mask_rgb, mf, mh, mw, 1, 64, 64, &soft_spec)?;
        let mut out = vec![0u8; orig.len()];
        PixelComposite::new(orig.clone(), dark, 1, 64, 64, 0)?.apply_frame(0, &gen, &mut out)?;
        assert_eq!(out, orig);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn ffmpeg_synthetic_frame_delivery_contract() -> Result<()> {
        require_media_tools()?;
        let root =
            std::env::temp_dir().join(format!("tela-inpaint-frames-{}", getrandom::u64().unwrap()));
        std::fs::create_dir(&root)?;
        let ffmpeg = Path::new("ffmpeg");
        let ffprobe = Path::new("ffprobe");
        let max_capacity = max_video_frames(64, 64)?;
        for (requested, expected_grid) in [(39usize, 39usize), (107, 107), (120, 124), (124, 124)] {
            let clip = root.join(format!("clip-{requested}.mp4"));
            let video_duration = requested as f64 / 24.;
            let audio_duration = (requested as f64 + 4.) / 24.;
            let video = format!("testsrc2=size=64x64:rate=24:duration={video_duration:.6}");
            let audio =
                format!("sine=frequency=440:sample_rate=32000:duration={audio_duration:.6}");
            let status = Command::new(ffmpeg)
                .args([
                    "-y", "-v", "error", "-f", "lavfi", "-i", &video, "-f", "lavfi", "-i", &audio,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ac", "2",
                ])
                .arg(&clip)
                .status()?;
            assert!(status.success(), "synthesize {requested}-frame clip");
            let probe = probe_media(ffprobe, &clip)?;
            assert!((probe.fps - 24.).abs() < 1e-3, "{requested}");
            let frame_bytes = 64 * 64 * 3;
            // Automatic mode keeps all selected frames as N and pads only the
            // internal grid G upward.
            let auto = decode_canvas(ffmpeg, &clip, &probe, 64, 64, None, max_capacity)?;
            assert_eq!(auto.selected_count, requested, "auto {requested}");
            assert_eq!(auto.rgb.len(), requested * frame_bytes, "auto {requested}");
            assert_eq!(
                aligned_canvas_frames(auto.selected_count)?,
                expected_grid,
                "auto grid {requested}"
            );
            // Explicit N verifies source frames against N, not G.
            let explicit =
                decode_canvas(ffmpeg, &clip, &probe, 64, 64, Some(requested), max_capacity)?;
            assert_eq!(explicit.selected_count, requested, "explicit {requested}");
            assert_eq!(
                explicit.rgb.len(),
                requested * frame_bytes,
                "explicit {requested}"
            );
            assert_eq!(
                round_up_frames(requested)?,
                expected_grid,
                "explicit grid {requested}"
            );
            let mut padded = explicit.rgb.clone();
            pad_last_rgb_frame(&mut padded, requested, expected_grid, frame_bytes)?;
            assert_eq!(padded.len(), expected_grid * frame_bytes);
            // Locked audio delivers N samples; internal grid ticks may cover
            // a longer tail only for computation.
            let target = (requested * 32000 + 12) / 24;
            let pcm = decode_canvas_audio(ffmpeg, &clip, target)?;
            assert_eq!(pcm.len(), target * 2, "audio {requested}");
            let g = Geometry::new(64, 64, requested)?;
            assert_eq!(g.frames, expected_grid);
            if expected_grid > requested {
                assert!(
                    g.audio_ticks * 800 > target,
                    "internal audio tail is padded for {requested}"
                );
            }
            // Explicit requests above the source fail with the source count.
            let too_many = decode_canvas(
                ffmpeg,
                &clip,
                &probe,
                64,
                64,
                Some(requested + 1),
                max_capacity,
            );
            assert!(too_many.unwrap_err().to_string().contains("canvas has"));
        }
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn ffmpeg_synthetic_facefix_host_pipeline_and_preflight() -> Result<()> {
        require_media_tools()?;
        let root = std::env::temp_dir().join(format!(
            "tela-inpaint-facefix-{}",
            getrandom::u64().unwrap()
        ));
        std::fs::create_dir(&root)?;
        let ffmpeg = Path::new("ffmpeg");
        let ffprobe = Path::new("ffprobe");
        let clip = root.join("canvas.mp4");
        let status = Command::new(ffmpeg)
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=128x96:rate=24:duration=0.25",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&clip)
            .status()?;
        assert!(status.success(), "synthesize facefix canvas clip");
        let mask_png = root.join("mask.png");
        let mut mask_img = image::RgbImage::new(128, 96);
        for y in 24..56 {
            for x in 40..72 {
                mask_img.put_pixel(x, y, image::Rgb([255, 255, 255]));
            }
        }
        mask_img.save(&mask_png)?;
        let black_png = root.join("black.png");
        image::RgbImage::new(128, 96).save(&black_png)?;

        let probe = probe_media(ffprobe, &clip)?;
        assert_eq!((probe.width, probe.height), (128, 96));
        assert!((probe.fps - 24.).abs() < 1e-3);
        let decoded = decode_canvas(
            ffmpeg,
            &clip,
            &probe,
            128,
            96,
            None,
            max_video_frames(64, 64)?,
        )?;
        let delivered_frames = decoded.selected_count;
        assert_eq!(delivered_frames, 6);
        let sampling_frames = round_up_frames(delivered_frames)?;
        assert_eq!(sampling_frames, 22);
        let spec = MaskSpec {
            path: mask_png.display().to_string(),
            ..Default::default()
        };
        let (mask_rgb, src_frames, mask_h, mask_w) =
            load_mask_source_facefix(ffmpeg, ffprobe, &spec, delivered_frames)?;
        assert_eq!((src_frames, mask_w, mask_h), (1, 128, 96));
        let mut pixel_full = mask_from_rgb(
            &mask_rgb,
            src_frames,
            mask_h,
            mask_w,
            sampling_frames,
            96,
            128,
            &spec,
        )?;
        let plan = plan_facefix_crop(
            &pixel_full,
            sampling_frames,
            96,
            128,
            0.0,
            FACEFIX_SPATIAL_MULTIPLE,
        )?;
        assert_eq!((plan.x, plan.y, plan.w, plan.h), (24, 8, 64, 64));
        assert_eq!((plan.render_w, plan.render_h), (512, 512));
        let render_mask = crop_and_resize_mask(&pixel_full, sampling_frames, &plan)?;
        assert_eq!(render_mask.len(), sampling_frames * 512 * 512);
        let latent = reduce_mask_to_latent(&render_mask, sampling_frames, 512, 512)?;
        assert_eq!(latent.len(), 24 * 7 * 32 * 32);
        // Crop/resize the padded internal canvas frames for VAE encoding.
        let full_frame_bytes = 128 * 96 * 3;
        let mut padded = decoded.rgb.clone();
        pad_last_rgb_frame(
            &mut padded,
            delivered_frames,
            sampling_frames,
            full_frame_bytes,
        )?;
        let render_rgb = crop_and_resize_rgb(&padded, sampling_frames, &plan)?;
        assert_eq!(render_rgb.len(), sampling_frames * 512 * 512 * 3);
        // Paste back delivered frames with the full-canvas mask/feather.
        let plane = 128 * 96;
        pixel_full.truncate(delivered_frames * plane);
        let composite = FacefixComposite::new(
            decoded.rgb.clone(),
            pixel_full.clone(),
            delivered_frames,
            plan,
            0,
        )?;
        let mut gen_frames = Vec::with_capacity(delivered_frames * 512 * 512 * 3);
        for f in 0..delivered_frames {
            let color = [220u8, 40 + f as u8 * 10, 40];
            let frame: Vec<u8> = color.iter().copied().cycle().take(512 * 512 * 3).collect();
            gen_frames.extend_from_slice(&frame);
        }
        let mut composited = Vec::with_capacity(delivered_frames * full_frame_bytes);
        let mut out_frame = vec![0u8; full_frame_bytes];
        for f in 0..delivered_frames {
            composite.apply_frame(
                f,
                &gen_frames[f * 512 * 512 * 3..(f + 1) * 512 * 512 * 3],
                &mut out_frame,
            )?;
            let orig = &decoded.rgb[f * full_frame_bytes..(f + 1) * full_frame_bytes];
            for y in 0..96 {
                for x in 0..128 {
                    let px = &out_frame[(y * 128 + x) * 3..(y * 128 + x) * 3 + 3];
                    let orig_px = &orig[(y * 128 + x) * 3..(y * 128 + x) * 3 + 3];
                    if !(40..72).contains(&x) || !(24..56).contains(&y) {
                        // Protected region outside the mask keeps canvas pixels.
                        assert_eq!(px, orig_px, "frame {f} ({x},{y})");
                    } else if (48..64).contains(&x) && (32..48).contains(&y) {
                        // Deep mask interior receives the generated render grid.
                        let expected = [220u8, 40 + f as u8 * 10, 40];
                        assert_eq!(px, &expected, "frame {f} ({x},{y})");
                    }
                }
            }
            composited.extend_from_slice(&out_frame);
        }
        // Package the composited full-canvas frames with the normal inpaint
        // muxer and verify the delivered dimensions and frame count.
        let out_mp4 = root.join("facefix.mp4");
        let full_grid = Geometry::new(128, 96, delivered_frames)?;
        video::encode_inpaint_mp4(
            &out_mp4,
            ffmpeg,
            full_grid,
            delivered_frames,
            16,
            "yuv420p",
            None,
            |emit| {
                for f in 0..delivered_frames {
                    emit(&composited[f * full_frame_bytes..(f + 1) * full_frame_bytes])?;
                }
                Ok(())
            },
            |_| Ok(()),
        )?;
        let info = Command::new(ffprobe)
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,width,height,nb_frames",
                "-of",
                "json",
            ])
            .arg(&out_mp4)
            .output()?;
        assert!(info.status.success());
        let info: serde_json::Value = serde_json::from_slice(&info.stdout)?;
        let streams = info["streams"].as_array().unwrap();
        assert_eq!(streams.len(), 1);
        assert_eq!(streams[0]["width"], 128);
        assert_eq!(streams[0]["height"], 96);
        assert_eq!(streams[0]["nb_frames"], delivered_frames.to_string());
        // A black mask fails preflight in run() before model/GPU checks.
        let out_reject = root.join("reject.mp4");
        let line = format!(
            "tela render --canvas {} --mask {} --facefix --diff-diffusion off --audio none --ffmpeg {} --ffprobe {} --prompt cat -o {}",
            clip.display(),
            black_png.display(),
            ffmpeg.display(),
            ffprobe.display(),
            out_reject.display()
        );
        let err = run(&args(&line)).unwrap_err().to_string();
        assert!(err.contains("no active pixels (> 0.02)"), "{err}");
        assert!(!out_reject.exists());
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn wrong_weight_headers_fail_vae_and_dit_inspection() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "tela-inpaint-weights-{}",
            getrandom::u64().unwrap()
        ));
        std::fs::create_dir(&root)?;
        let path = root.join("wrong-weight.safetensors");
        let header = b"{}";
        let mut data = (header.len() as u64).to_le_bytes().to_vec();
        data.extend_from_slice(header);
        std::fs::write(&path, data)?;
        let st = MappedSafeTensors::open(&path)?;
        assert!(core_video::inspect_video_vae(&st).is_err());
        assert!(core_video::inspect_audio_vae(&st).is_err());
        assert!(tela_core::video::VideoDit::inspect(&st).is_err());
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
    #[test]
    fn refmod_is_rejected_with_readable_error() {
        let err = parse(&args(
            "tela render --canvas clip.mp4 --refmod hero --prompt p -o out.mp4",
        ))
        .err()
        .unwrap()
        .to_string();
        assert!(
            err.contains("video inpaint does not support --refmod yet"),
            "{err}"
        );
        assert!(err.contains("standard FL2VA/Ref2VA"), "{err}");
    }
}
