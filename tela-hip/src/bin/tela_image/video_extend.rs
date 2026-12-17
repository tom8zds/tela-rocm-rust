//! CPU preflight and media preparation for `tela render --extend`.
//! Decodes the known prefix at 24 fps, keeps its continuous tail context and
//! prepares the optional 32 kHz audio context window before any model runs.
use super::{session::Result, video_guide};
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    io::{ErrorKind, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};
use tela_core::{
    video::Geometry,
    video_extend::{audio_samples_until, ExtendSpec, ExtendTiming},
};
use tela_hip::video_generation::ExtendAudioInput;

pub(super) struct PrepareInput<'a> {
    pub spec: &'a ExtendSpec,
    pub grid: Geometry,
    pub frames: usize,
    pub audio: bool,
    pub ffmpeg: &'a Path,
    pub ffprobe: &'a Path,
}

pub(super) struct PreparedExtend {
    pub timing: ExtendTiming,
    pub context_rgb: Vec<u8>,
    pub audio: Option<ExtendAudioInput>,
    pub report: Value,
}

impl PreparedExtend {
    pub fn into_pictures(self) -> tela_hip::video_generation::ExtendPictures {
        tela_hip::video_generation::ExtendPictures {
            timing: self.timing,
            context_rgb: self.context_rgb,
            audio: self.audio,
        }
    }
}

pub(super) fn ffprobe_path(args: &[String], ffmpeg: &Path) -> PathBuf {
    if let Some(path) = super::str_arg(args, "--ffprobe") {
        return PathBuf::from(path);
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

fn probe_media(probe: &Path, path: &Path) -> Result<Value> {
    let result = Command::new(probe)
        .args(["-v", "error", "-protocol_whitelist", "file,pipe"])
        .args([
            "-show_entries",
            "stream=codec_type,codec_name,width,height,sample_rate,channels,start_time,duration,nb_frames,avg_frame_rate:stream_tags=rotate:stream_side_data=rotation",
            "-of",
            "json",
        ])
        .arg(path.canonicalize()?)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("--extend needs ffprobe: {e}"))?;
    if !result.status.success() || !result.stderr.is_empty() {
        return Err("ffprobe failed to read the extend prefix media".into());
    }
    Ok(serde_json::from_slice(&result.stdout)?)
}

struct AudioInfo {
    channels: usize,
    rate: usize,
}

fn video_stream(info: &Value) -> Result<&Value> {
    info["streams"]
        .as_array()
        .and_then(|streams| streams.iter().find(|s| s["codec_type"] == "video"))
        .ok_or_else(|| "--extend needs a local prefix video stream".into())
}

fn audio_stream(info: &Value) -> Option<&Value> {
    info["streams"]
        .as_array()
        .and_then(|streams| streams.iter().find(|s| s["codec_type"] == "audio"))
}

fn required_audio(info: &Value) -> Result<AudioInfo> {
    let video = video_stream(info)?;
    let audio = audio_stream(info)
        .ok_or("--extend needs an audio stream in the prefix; pass :no-audio or --audio none")?;
    let start = |s: &Value| {
        s["start_time"]
            .as_str()
            .and_then(|t| t.parse::<f64>().ok())
            .filter(|t| t.is_finite())
    };
    let delta = start(video).ok_or("missing extend prefix video timestamp")?
        - start(audio).ok_or("missing extend prefix audio timestamp")?;
    if delta.abs() > 0.001 {
        return Err(
            "extend requires synchronized prefix audio (video/audio start offset <= 1 ms)".into(),
        );
    }
    let channels = audio["channels"]
        .as_u64()
        .filter(|n| matches!(n, 1 | 2))
        .ok_or("extend requires mono or stereo prefix audio")? as usize;
    let rate = audio["sample_rate"]
        .as_str()
        .and_then(|s| s.parse::<usize>().ok())
        .or_else(|| {
            audio["sample_rate"]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
        })
        .filter(|r| *r > 0 && *r <= 1_000_000)
        .ok_or("extend requires a valid prefix audio sample rate")?;
    Ok(AudioInfo { channels, rate })
}

fn decode_video_context(
    ffmpeg: &Path,
    path: &Path,
    grid: Geometry,
    ring_capacity: usize,
) -> Result<(usize, VecDeque<Vec<u8>>)> {
    let (w, h) = (grid.width, grid.height);
    let filter = format!(
        "fps=24,scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}"
    );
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
        .arg(path.canonicalize()?)
        .args([
            "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", &filter, "-pix_fmt", "rgb24", "-f",
            "rawvideo", "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;
    let mut stdout = child.stdout.take().ok_or("missing extend FFmpeg pipe")?;
    let stride = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(3))
        .ok_or("extend frame size overflow")?;
    let mut ring = VecDeque::new();
    let mut frame = vec![0u8; stride];
    let mut fill = 0usize;
    let mut count = 0usize;
    let result: Result<()> = (|| {
        loop {
            match stdout.read(&mut frame[fill..]) {
                Ok(0) => {
                    if fill != 0 {
                        return Err("incomplete extend prefix video frame".into());
                    }
                    break;
                }
                Ok(n) => {
                    fill += n;
                    if fill == stride {
                        count = count
                            .checked_add(1)
                            .ok_or("extend prefix frame count overflow")?;
                        if ring.len() >= ring_capacity {
                            ring.pop_front();
                        }
                        ring.push_back(frame.clone());
                        fill = 0;
                    }
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("extend prefix video decode failed: {e}").into()),
            }
        }
        Ok(())
    })();
    drop(stdout);
    if result.is_err() {
        let _ = child.kill();
    }
    let status = child.wait()?;
    result?;
    if !status.success() {
        return Err(format!("extend prefix video decode failed: {status}").into());
    }
    Ok((count, ring))
}

fn decode_audio_native(
    ffmpeg: &Path,
    path: &Path,
    max_frames: usize,
    info: &AudioInfo,
) -> Result<Vec<f32>> {
    let limit = max_frames
        .checked_mul(info.channels)
        .and_then(|n| n.checked_mul(4))
        .ok_or("extend prefix audio length overflow")?;
    let channels = info.channels.to_string();
    let rate = info.rate.to_string();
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
        .arg(path.canonicalize()?)
        .args([
            "-map",
            "0:a:0",
            "-vn",
            "-sn",
            "-dn",
            "-af",
            &format!("atrim=end_sample={max_frames}"),
            "-ac",
            &channels,
            "-ar",
            &rate,
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("extend prefix audio decode failed: {e}"))?;
    if !result.status.success() || !result.stderr.is_empty() {
        return Err("extend prefix audio decode failed".into());
    }
    let stride = info.channels * 4;
    if result.stdout.len() % stride != 0 || result.stdout.len() > limit {
        return Err("invalid decoded extend prefix audio length".into());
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
        return Err("nonfinite decoded extend prefix PCM".into());
    }
    Ok(pcm)
}

pub(super) fn prepare(input: &PrepareInput<'_>) -> Result<PreparedExtend> {
    input.spec.validate()?;
    let path = Path::new(&input.spec.path);
    if !path.is_file() {
        return Err(format!("--extend prefix file not found: {}", input.spec.path).into());
    }
    if !video_guide::is_video(&input.spec.path) {
        return Err("--extend expects a local MP4/MOV/MKV/WebM/AVI clip".into());
    }
    let info = probe_media(input.ffprobe, path)?;
    let video = video_stream(&info)?;
    let source_size = (
        video["width"]
            .as_u64()
            .filter(|n| (1..=32768).contains(n))
            .ok_or("invalid extend prefix video width")? as usize,
        video["height"]
            .as_u64()
            .filter(|n| (1..=32768).contains(n))
            .ok_or("invalid extend prefix video height")? as usize,
    );
    let audio_info = if input.audio && !input.spec.no_audio {
        Some(required_audio(&info)?)
    } else {
        None
    };
    // Explicit context frames select the ring size; automatic alignment keeps
    // at most one padded target grid of frames (5+17k) in memory.
    let ring_capacity = if input.spec.frames > 0 {
        input.spec.frames
    } else {
        input.grid.frames
    }
    .max(1);
    let (prefix_frames, mut ring) =
        decode_video_context(input.ffmpeg, path, input.grid, ring_capacity)?;
    let timing = ExtendTiming::new(
        input.grid,
        input.frames,
        prefix_frames,
        input.spec.frames,
        input.spec.at.unwrap_or(0),
    )?;
    let context_frames = timing.context_frames();
    if ring.len() < context_frames {
        return Err(format!(
            "extend could not retain {context_frames} context frames from the prefix"
        )
        .into());
    }
    let stride = input.grid.width * input.grid.height * 3;
    let mut context_rgb = Vec::with_capacity(context_frames * stride);
    for frame in ring.iter().skip(ring.len() - context_frames) {
        context_rgb.extend_from_slice(frame);
    }
    ring.clear();
    let mut report_audio = json!({"context": false});
    let audio = if let Some(info) = audio_info {
        let source_frames = timing.source_audio_frames(info.rate)?;
        let pcm = decode_audio_native(input.ffmpeg, path, source_frames, &info)?;
        let decoded_frames = pcm.len() / info.channels;
        let (wave, wave_samples) = tela_hip::audio_encode::resample_polyphase(
            &pcm,
            decoded_frames,
            info.channels,
            info.rate,
            2,
            32000,
        )?;
        let steps = timing.ref_audio_steps()?;
        let first_sample = timing.context_audio_first_sample()?;
        let end_sample = timing.context_audio_end_sample()?;
        let window_end = first_sample
            .checked_add(
                steps
                    .checked_mul(800)
                    .ok_or("extend audio context overflow")?,
            )
            .ok_or("extend audio context overflow")?;
        if wave_samples < end_sample || window_end > wave_samples {
            return Err(format!(
                "extend prefix audio is too short: decoded {} 32 kHz samples, need {end_sample} to cover {} known prefix frames at 24 fps",
                wave_samples, prefix_frames
            )
            .into());
        }
        let source_start = audio_samples_until(timing.context_source_range().0)?;
        if first_sample < source_start {
            return Err("extend audio context window exceeds the selected context".into());
        }
        report_audio = json!({
            "context": true,
            "source_rate": info.rate,
            "source_channels": info.channels,
            "source_frames_decoded": decoded_frames,
            "wave_samples": wave_samples,
            "first_sample": first_sample,
            "end_sample": end_sample,
            "reference_steps": steps,
            "reference_samples": steps * 800,
            "reference_rows": 2 * steps,
        });
        Some(ExtendAudioInput {
            wave,
            wave_samples,
            first_sample,
        })
    } else {
        report_audio["prefix_has_stream"] = json!(audio_stream(&info).is_some());
        report_audio["no_audio_flag"] = json!(input.spec.no_audio);
        report_audio["audio_output"] = json!(input.audio);
        None
    };
    let (context_start, context_end) = timing.context_source_range();
    let (timeline_start, timeline_end) = timing.context_timeline_range();
    let (delivery_start, delivery_end) = timing.delivery_source_range()?;
    let report = json!({
        "spec": input.spec.format(),
        "prefix_path": input.spec.path,
        "prefix_source_size": [source_size.0, source_size.1],
        "prefix_frames": prefix_frames,
        "known_prefix_source_range": [0, prefix_frames],
        "context_frames": context_frames,
        "context_source_range": [context_start, context_end],
        "context_timeline_range": [timeline_start, timeline_end],
        "context_end": timing.context_end(),
        "at": timing.at(),
        "delivery_frames": timing.frames(),
        "delivery_source_range": [delivery_start, delivery_end],
        "sampling_frames": timing.grid().frames,
        "target_size": [input.grid.width, input.grid.height],
        "context_vae_rows": timing.context_clip()?.rows(),
        "context_vae_bytes": context_rgb.len(),
        "delivery_audio_samples": timing.delivery_audio_samples()?,
        "audio": report_audio,
    });
    Ok(PreparedExtend {
        timing,
        context_rgb,
        audio,
        report,
    })
}

/// Verify a delivered continuation MP4 against the timing contract.
#[allow(dead_code)]
pub(super) fn verify_delivery(
    info: &Value,
    timing: ExtendTiming,
    delivered_samples: usize,
) -> Result<()> {
    let streams = info["streams"]
        .as_array()
        .ok_or("missing extend delivery streams")?;
    let find = |kind: &str| streams.iter().find(|s| s["codec_type"] == kind);
    let v = find("video").ok_or("missing extend delivery video")?;
    let g = timing.grid();
    let duration = |s: &Value, wanted: f64| {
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
    let video_duration = timing.frames() as f64 / 24.;
    let audio_duration = delivered_samples as f64 / 32000.;
    if v["codec_name"] != "h264"
        || v["width"] != g.width
        || v["height"] != g.height
        || v["avg_frame_rate"] != "24/1"
        || decoded(v) != Some(timing.frames())
        || !duration(v, video_duration)
    {
        return Err("extend delivery video failed frame count, format or duration checks".into());
    }
    if delivered_samples > 0 {
        let a = find("audio").ok_or("missing extend delivery audio")?;
        let packets = delivered_samples.div_ceil(1024);
        if a["codec_name"] != "aac"
            || a["sample_rate"] != "32000"
            || a["channels"] != 2
            || decoded(a).is_none_or(|n| n.abs_diff(packets) > 1)
            || !duration(a, audio_duration)
        {
            return Err(
                "extend delivery audio failed sample count, format or duration checks".into(),
            );
        }
    } else if find("audio").is_some() {
        return Err("silent extend delivery unexpectedly contains audio".into());
    }
    Ok(())
}

/// Machine-readable capability contract exposed as `doctor.capabilities.video_extend`.
pub(super) fn capability() -> Value {
    json!({
        "supported": true,
        "cli": "render --extend",
        "spec": "<path>[:<frames>][:at=<idx>][:no-audio]",
        "default_enabled": false,
        "soft": false,
        "rejected_modifiers": [":soft"],
        "at_range": "[-frames, frames]",
        "minimum_prefix_frames": tela_core::video_extend::MIN_CONTEXT_FRAMES,
        "continuous_context": true,
        "audio_context_modes": ["generate", "generate+no-audio", "none"],
        "device_validated": false,
    })
}

#[cfg(test)]
pub(super) fn test_ffmpeg() -> Result<(PathBuf, PathBuf)> {
    fn on_path(name: &str) -> Option<PathBuf> {
        let path = std::env::var_os("PATH")?;
        let names = if cfg!(windows) {
            vec![format!("{name}.exe"), name.to_owned()]
        } else {
            vec![name.to_owned()]
        };
        for dir in std::env::split_paths(&path) {
            for name in &names {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
        None
    }
    let env = |key: &str| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .filter(|p| p.is_file())
    };
    let resolve = |key: &str, name: &str, marker: &str| -> Result<PathBuf> {
        let path = env(key)
            .or_else(|| on_path(name))
            .ok_or_else(|| format!("{key} or {name} on PATH is required for real-media tests"))?;
        let output = Command::new(&path)
            .arg("-version")
            .output()
            .map_err(|e| format!("{key} at {} unavailable: {e}", path.display()))?;
        let version = String::from_utf8_lossy(&output.stdout);
        if !output.status.success() || !version.starts_with(marker) {
            return Err(format!(
                "{key} at {} did not report {marker}: {version}",
                path.display()
            )
            .into());
        }
        eprintln!("{}", version.lines().next().unwrap_or_default());
        Ok(path)
    };
    let ffmpeg = resolve("TELA_FFMPEG", "ffmpeg", "ffmpeg version")?;
    let ffprobe = resolve("TELA_FFPROBE", "ffprobe", "ffprobe version")?;
    Ok((ffmpeg, ffprobe))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn capability_contract_names_supported_and_rejected_modifiers() {
        let cap = capability();
        assert_eq!(cap["supported"], true);
        assert_eq!(cap["cli"], "render --extend");
        assert_eq!(cap["default_enabled"], false);
        assert_eq!(cap["soft"], false);
        assert_eq!(cap["rejected_modifiers"], json!([":soft"]));
        assert_eq!(cap["device_validated"], false);
        assert_eq!(cap["minimum_prefix_frames"], 5);
    }

    #[test]
    fn verification_rejects_wrong_frame_count_or_audio_policy() {
        let timing = ExtendTiming::new(Geometry::new(96, 64, 24).unwrap(), 24, 30, 22, 0).unwrap();
        let samples = timing.delivery_audio_samples().unwrap();
        let good = json!({"streams":[
            {"codec_type":"video","codec_name":"h264","width":96,"height":64,"avg_frame_rate":"24/1","nb_read_frames":"24","duration":"1.000"},
            {"codec_type":"audio","codec_name":"aac","sample_rate":"32000","channels":2,"nb_read_frames":(samples.div_ceil(1024)).to_string(),"duration":(samples as f64/32000.).to_string()}
        ]});
        verify_delivery(&good, timing, samples).unwrap();
        let mut silent = good.clone();
        silent["streams"].as_array_mut().unwrap().pop();
        verify_delivery(&silent, timing, 0).unwrap();
        assert!(verify_delivery(&silent, timing, samples).is_err());
        let mut wrong_frames = good.clone();
        wrong_frames["streams"][0]["nb_read_frames"] = json!("23");
        assert!(verify_delivery(&wrong_frames, timing, samples).is_err());
        let mut wrong_audio = good.clone();
        wrong_audio["streams"][1]["sample_rate"] = json!("48000");
        assert!(verify_delivery(&wrong_audio, timing, samples).is_err());
    }

    fn build_prefix(
        ffmpeg: &Path,
        path: &Path,
        size: &str,
        frames: usize,
        with_audio: bool,
    ) -> Result<()> {
        let dur = format!("{:.6}", frames as f64 / 24.);
        let mut args: Vec<String> = vec![
            "-nostdin".into(),
            "-v".into(),
            "error".into(),
            "-y".into(),
            "-f".into(),
            "lavfi".into(),
            "-i".into(),
            format!("testsrc2=size={size}:rate=24:duration={dur}"),
        ];
        if with_audio {
            args.extend([
                "-f".into(),
                "lavfi".into(),
                "-i".into(),
                format!("sine=frequency=440:sample_rate=48000:duration={dur}"),
            ]);
        }
        args.extend([
            "-c:v".into(),
            "libx264".into(),
            "-pix_fmt".into(),
            "yuv420p".into(),
        ]);
        if with_audio {
            args.extend(["-c:a".into(), "aac".into(), "-b:a".into(), "128k".into()]);
        } else {
            args.push("-an".into());
        }
        let status = Command::new(ffmpeg).args(&args).arg(path).status()?;
        if !status.success() {
            return Err("synthetic prefix generation failed".into());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires FFmpeg and ffprobe, no GPU or checkpoints"]
    fn synthetic_ffmpeg_prefix_context_and_audio_policy() -> Result<()> {
        let (ffmpeg, ffprobe) = test_ffmpeg()?;
        let root = std::env::temp_dir().join(format!("tela-ext-in-{}", getrandom::u64().unwrap()));
        std::fs::create_dir(&root)?;
        let path = root.join("前续 clip:take 1.mp4");
        build_prefix(&ffmpeg, &path, "160x120", 30, true)?;
        let grid = Geometry::new(96, 64, 24)?;
        let spec = ExtendSpec::parse(&format!("{}:22:at=-6", path.display()))?;
        let prepared = prepare(&PrepareInput {
            spec: &spec,
            grid,
            frames: 24,
            audio: true,
            ffmpeg: &ffmpeg,
            ffprobe: &ffprobe,
        })?;
        assert_eq!(prepared.timing.prefix_frames(), 30);
        assert_eq!(prepared.timing.context_frames(), 22);
        assert_eq!(prepared.timing.context_source_range(), (8, 30));
        assert_eq!(prepared.timing.context_timeline_range(), (-4, 18));
        assert_eq!(prepared.context_rgb.len(), 22 * 96 * 64 * 3);
        let audio = prepared.audio.as_ref().ok_or("missing audio context")?;
        assert_eq!(audio.wave.len(), audio.wave_samples * 2);
        assert_eq!(prepared.report["audio"]["context"], true);
        assert_eq!(prepared.report["audio"]["source_rate"], 48000);
        let timing = prepared.timing;
        let steps = timing.ref_audio_steps()?;
        assert_eq!(prepared.report["audio"]["reference_steps"], json!(steps));
        let delivered = timing.delivery_audio_samples()?;
        assert_eq!(
            audio_samples_until(30)? - (timing.context_audio_end_sample()? - steps * 800),
            steps * 800
        );
        assert_eq!(
            audio_samples_until(30)? + delivered,
            audio_samples_until(54)?
        );
        // Context frames are the tail of the prefix, not a repeated frame:
        // the two adjacent frames must differ on this non-static source.
        let stride = 96 * 64 * 3;
        assert_ne!(
            &prepared.context_rgb[(21 * stride)..(22 * stride)],
            &prepared.context_rgb[(20 * stride)..(21 * stride)]
        );
        // Audio policy: :no-audio skips the track; --audio none also skips.
        let no_audio_spec = ExtendSpec::parse(&format!("{}:22:at=-6:no-audio", path.display()))?;
        let no_audio = prepare(&PrepareInput {
            spec: &no_audio_spec,
            grid,
            frames: 24,
            audio: true,
            ffmpeg: &ffmpeg,
            ffprobe: &ffprobe,
        })?;
        assert!(no_audio.audio.is_none());
        assert_eq!(no_audio.report["audio"]["context"], false);
        let silent = prepare(&PrepareInput {
            spec: &spec,
            grid,
            frames: 24,
            audio: false,
            ffmpeg: &ffmpeg,
            ffprobe: &ffprobe,
        })?;
        assert!(silent.audio.is_none());
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires FFmpeg and ffprobe, no GPU or checkpoints"]
    fn synthetic_ffmpeg_preflight_rejects_missing_audio_and_short_prefix() -> Result<()> {
        let (ffmpeg, ffprobe) = test_ffmpeg()?;
        let root = std::env::temp_dir().join(format!("tela-ext-bad-{}", getrandom::u64().unwrap()));
        std::fs::create_dir(&root)?;
        let grid = Geometry::new(96, 64, 24)?;
        let silent = root.join("silent.mp4");
        build_prefix(&ffmpeg, &silent, "160x120", 30, false)?;
        let spec = ExtendSpec::parse(&format!("{}:22", silent.display()))?;
        let error = prepare(&PrepareInput {
            spec: &spec,
            grid,
            frames: 24,
            audio: true,
            ffmpeg: &ffmpeg,
            ffprobe: &ffprobe,
        })
        .err()
        .ok_or("silent prefix accepted with audio context")?;
        assert!(error.to_string().contains("audio stream"), "{error}");
        let spec = ExtendSpec::parse(&format!("{}:22:no-audio", silent.display()))?;
        let prepared = prepare(&PrepareInput {
            spec: &spec,
            grid,
            frames: 24,
            audio: true,
            ffmpeg: &ffmpeg,
            ffprobe: &ffprobe,
        })?;
        assert!(prepared.audio.is_none());
        // Fewer than five frames cannot masquerade as continuous continuation.
        let short = root.join("short.mp4");
        build_prefix(&ffmpeg, &short, "160x120", 4, false)?;
        let spec = ExtendSpec::parse(&format!("{}:no-audio", short.display()))?;
        let error = prepare(&PrepareInput {
            spec: &spec,
            grid,
            frames: 24,
            audio: false,
            ffmpeg: &ffmpeg,
            ffprobe: &ffprobe,
        })
        .err()
        .ok_or("four-frame prefix accepted")?;
        assert!(
            error.to_string().contains("five continuous prefix frames"),
            "{error}"
        );
        // Bad media path / extension / out-of-range :at fail in preflight.
        let missing = ExtendSpec::parse("missing.mp4:22:no-audio")?;
        assert!(prepare(&PrepareInput {
            spec: &missing,
            grid,
            frames: 24,
            audio: false,
            ffmpeg: &ffmpeg,
            ffprobe: &ffprobe,
        })
        .is_err());
        let not_video = root.join("note.txt");
        std::fs::write(&not_video, b"text")?;
        let spec = ExtendSpec::parse(&format!("{}:no-audio", not_video.display()))?;
        assert!(prepare(&PrepareInput {
            spec: &spec,
            grid,
            frames: 24,
            audio: false,
            ffmpeg: &ffmpeg,
            ffprobe: &ffprobe,
        })
        .is_err());
        let spec = ExtendSpec::parse(&format!("{}:22:at=-25:no-audio", silent.display()))?;
        assert!(prepare(&PrepareInput {
            spec: &spec,
            grid,
            frames: 24,
            audio: false,
            ffmpeg: &ffmpeg,
            ffprobe: &ffprobe,
        })
        .is_err());
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
}
