use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

static ID: AtomicU64 = AtomicU64::new(0);

struct TestDir(PathBuf);
impl TestDir {
    fn new(tag: &str) -> Self {
        let id = ID.fetch_add(1, Ordering::Relaxed);
        let base =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target/relayvsr-media-test-tmp");
        std::fs::create_dir_all(&base).unwrap();
        let dir = base.join(format!("{}-{}-{id}", std::process::id(), tag));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}
impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn argv(line: &str) -> Vec<String> {
    line.split_whitespace().map(str::to_string).collect()
}

#[test]
fn parse_standalone_options_and_reject_unsupported_workspaces() {
    let job = parse(&argv(
        "tela render -i clip.mp4 --upscaler relayvsr -o new.mp4",
    ))
    .unwrap();
    assert_eq!(job.input, PathBuf::from("clip.mp4"));
    assert_eq!(job.out, PathBuf::from("new.mp4"));
    assert_eq!(job.relay.checkpoint, "relayvsr");
    assert_eq!(job.crf, 16);
    assert_eq!(job.pix_fmt, "yuv420p");
    assert_eq!(job.device, 0);
    assert!(job.vram_budget.is_none());
    assert!(job.vae_override.is_none());

    let job = parse(&argv(
        "tela render --input clip.mp4 --upscaler relayvsr-x4:detail=0.25:interval=7:seed=42:quant=bf16:vae=custom.safetensors --models /m1 --models /m2 --device 1 --vram-budget 3gb --ram-budget 8gb --crf 20 --pix-fmt yuv444p -o out.mp4 --ffmpeg /f --ffprobe /p",
    ))
    .unwrap();
    assert_eq!(job.relay.scale, Some(4));
    assert!((job.relay.detail - 0.25).abs() < 1e-6);
    assert_eq!(job.relay.interval, 7);
    assert_eq!(job.relay.seed, Some(42));
    assert_eq!(job.relay.vae.as_deref(), Some("custom.safetensors"));
    assert_eq!(job.models, vec![PathBuf::from("/m1"), PathBuf::from("/m2")]);
    assert_eq!(job.device, 1);
    assert_eq!(job.vram_budget, Some(3u64 << 30));
    assert_eq!(job.crf, 20);
    assert_eq!(job.pix_fmt, "yuv444p");
    assert_eq!(job.ffmpeg, PathBuf::from("/f"));
    assert_eq!(job.ffprobe, PathBuf::from("/p"));

    // --ref is accepted as the reference alias when paired with --upscaler.
    let job = parse(&argv(
        "tela render --ref clip.mp4 --upscaler relayvsr -o new.mp4",
    ))
    .unwrap();
    assert_eq!(job.input, PathBuf::from("clip.mp4"));
    let job = parse(&argv(
        "tela render -i clip.mp4 --upscaler relayvsr --seed -1 -o new.mp4",
    ))
    .unwrap();
    assert!(job.relay.seed.is_some());

    // SeedVR2 3B standalone spec parsing (aliases, modifiers, explicit path).
    for (spec, want_checkpoint, explicit) in [
        ("seedvr2", "seedvr2", false),
        ("seedvr2-3b", "seedvr2", false),
        ("seedvr2_3b", "seedvr2", false),
        (
            "/models/seedvr2_ema_3b_fp16.safetensors",
            "/models/seedvr2_ema_3b_fp16.safetensors",
            true,
        ),
        (
            "seedvr2_3b_int8_convrot.safetensors",
            "seedvr2_3b_int8_convrot.safetensors",
            true,
        ),
    ] {
        let line = format!("tela render -i clip.mp4 --upscaler {spec} -o new.mp4");
        let job = parse(&argv(&line)).unwrap();
        let sv = job.seedvr2.as_ref().expect("seedvr2 job");
        assert_eq!(sv.checkpoint, want_checkpoint, "{spec}");
        assert_eq!(sv.explicit_model, explicit, "{spec}");
        assert_eq!(sv.scale, 2.0);
    }
    let job = parse(&argv(
        "tela render -i clip.mp4 --upscaler seedvr2:x2:quant=int8:color-fix=wavelet:batch=5:overlap=3:tile=128:tile-overlap=16:noise=0.5:vae=custom.safetensors:seed=42 --models /m --device 0 --vram-budget 12gb --crf 18 --pix-fmt yuv444p --ffmpeg /f --ffprobe /p -o out.mp4",
    ))
    .unwrap();
    let sv = job.seedvr2.as_ref().unwrap();
    assert_eq!(sv.scale, 2.0);
    assert_eq!(
        sv.quant,
        Some(tela_core::video_upscale::seedvr2::WeightFormat::Int8)
    );
    assert_eq!(
        sv.color_fix,
        tela_core::video_upscale::seedvr2::ColorFixKind::Wavelet
    );
    assert_eq!(sv.batch_frames, 5);
    assert_eq!(sv.temporal_overlap, 3);
    assert_eq!(sv.tile_size, 128);
    assert_eq!(sv.tile_overlap, 16);
    assert!((sv.noise_scale - 0.5).abs() < 1e-6);
    assert_eq!(sv.vae.as_deref(), Some("custom.safetensors"));
    assert_eq!(sv.seed, Some(42));
    assert!(job.vae_override.is_none());
    assert_eq!(job.crf, 18);
    assert_eq!(job.pix_fmt, "yuv444p");
    let job = parse(&argv(
        "tela render -i clip.mp4 --upscaler seedvr2:quant=auto:color-fix=adain -o new.mp4",
    ))
    .unwrap();
    let sv = job.seedvr2.as_ref().unwrap();
    assert_eq!(sv.quant, None);
    assert_eq!(
        sv.color_fix,
        tela_core::video_upscale::seedvr2::ColorFixKind::Adain
    );
    let job = parse(&argv(
        "tela render -i clip.mp4 --upscaler seedvr2:color-fix=off --seed 17 -o new.mp4",
    ))
    .unwrap();
    let sv = job.seedvr2.as_ref().unwrap();
    assert_eq!(
        sv.color_fix,
        tela_core::video_upscale::seedvr2::ColorFixKind::Off
    );
    assert_eq!(sv.seed, Some(17));

    for (line, needle) in [
        ("tela render -i clip.mp4 --upscaler relayvsr", "-o"),
        ("tela render --upscaler relayvsr -o new.mp4", "requires -i"),
        ("tela render -i clip.mp4 -o new.mp4", "--upscaler"),
        (
            "tela render -i pic.png --upscaler relayvsr -o new.mp4",
            "image",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr -o new.png",
            ".mp4",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr --prompt cat -o new.mp4",
            "--prompt",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr --checkpoint x.safetensors -o new.mp4",
            "--checkpoint",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr --frames 4 -o new.mp4",
            "--frames",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr --audio generate -o new.mp4",
            "--audio",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr --quant dit=int8 -o new.mp4",
            "--quant",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr --extend clip.mp4 -o new.mp4",
            "--extend",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr --dub clip.mp4 -o new.mp4",
            "--dub",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr --canvas clip.mp4 -o new.mp4",
            "--canvas",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr --mask m.png -o new.mp4",
            "--mask",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr --denoise 0.5 -o new.mp4",
            "--denoise",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr --latent-upscaler model.safetensors -o new.mp4",
            "latent-upscaler cannot be combined with pixel --upscaler",
        ),
        (
            "tela render -i clip.mp4 -i other.mp4 --upscaler relayvsr -o new.mp4",
            "multiple input",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr --upscaler relayvsr -o new.mp4",
            "duplicate",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr:seed=1 --seed 2 -o new.mp4",
            "seed",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr:vae=a --vae b -o new.mp4",
            "both",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr --crf 52 -o new.mp4",
            "--crf",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr --crf abc -o new.mp4",
            "--crf",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr --pix-fmt yuv422p -o new.mp4",
            "pix-fmt",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr --device -1 -o new.mp4",
            "device",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr --vram-budget nonsense -o new.mp4",
            "budget",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr --ram-budget nonsense -o new.mp4",
            "budget",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr --surprise 1 -o new.mp4",
            "unsupported",
        ),
        (
            "tela render -i clip.mp4 --upscaler seedvr2-7b -o new.mp4",
            "7B",
        ),
        (
            "tela render -i clip.mp4 --upscaler seedvr2:x4 -o new.mp4",
            "x2",
        ),
        (
            "tela render -i clip.mp4 --upscaler seedvr2:unknown=1 -o new.mp4",
            "unsupported SeedVR2 modifier",
        ),
        (
            "tela render -i clip.mp4 --upscaler seedvr2:color-fix=bad -o new.mp4",
            "color-fix",
        ),
        (
            "tela render -i clip.mp4 --upscaler seedvr2:batch=3 -o new.mp4",
            "4n+1",
        ),
        (
            "tela render -i clip.mp4 --upscaler seedvr2:seed=1 --seed 2 -o new.mp4",
            "seed",
        ),
        (
            "tela render -i clip.mp4 --upscaler seedvr2:vae=a --vae b -o new.mp4",
            "EMA VAE",
        ),
        (
            "tela render -i clip.mp4 --upscaler seedvr2 --prompt cat -o new.mp4",
            "--prompt",
        ),
        (
            "tela render -i pic.jpg --upscaler seedvr2 -o new.mp4",
            "image",
        ),
        (
            "tela render -i clip.mp4 --upscaler seedvr2 --latent-upscaler m.safetensors -o new.mp4",
            "latent-upscaler",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr -o new.mp4 --seed",
            "missing value",
        ),
        (
            "tela render -i --upscaler relayvsr -o new.mp4",
            "missing value",
        ),
    ] {
        let err = parse(&argv(line)).unwrap_err().to_string();
        assert!(err.contains(needle), "{line}: {err}");
    }
}

fn probe_json(
    format_name: &str,
    video: serde_json::Value,
    audio: Option<serde_json::Value>,
) -> Vec<u8> {
    let mut streams = vec![video];
    if let Some(a) = audio {
        streams.push(a);
    }
    serde_json::to_vec(&serde_json::json!({
        "format": {"format_name": format_name},
        "streams": streams
    }))
    .unwrap()
}

#[test]
fn probe_json_enforces_shape_fps_audio_and_video_only() {
    let video = serde_json::json!({
        "codec_type": "video", "width": 64, "height": 48,
        "avg_frame_rate": "30000/1001", "r_frame_rate": "30/1"
    });
    let audio = serde_json::json!({"codec_type": "audio", "sample_rate": "48000"});
    let info = parse_probe_json(&probe_json(
        "mov,mp4,m4a,3gp,3g2,mj2",
        video.clone(),
        Some(audio),
    ))
    .unwrap();
    assert_eq!((info.width, info.height), (64, 48));
    assert_eq!((info.fps_num, info.fps_den), (30000, 1001));
    assert_eq!(info.fps_arg(), "30000/1001");
    assert_eq!(info.audio_rate, Some(48000));
    assert_eq!(info.frame_bytes().unwrap(), 64 * 48 * 3);

    let fallback = serde_json::json!({
        "codec_type": "video", "width": 8, "height": 6,
        "avg_frame_rate": "0/0", "r_frame_rate": "24/1"
    });
    let info = parse_probe_json(&probe_json("matroska,webm", fallback, None)).unwrap();
    assert_eq!(info.fps_arg(), "24/1");
    assert_eq!(info.audio_rate, None);

    let numeric_rate = serde_json::json!({"codec_type": "audio", "sample_rate": 44100});
    let info = parse_probe_json(&probe_json(
        "mp4",
        serde_json::json!({"codec_type": "video", "width": 8, "height": 6, "r_frame_rate": "25/1"}),
        Some(numeric_rate),
    ))
    .unwrap();
    assert_eq!(info.audio_rate, Some(44100));

    // Image / audio-only / malformed metadata.
    assert!(parse_probe_json(&probe_json("image2", video.clone(), None)).is_err());
    assert!(parse_probe_json(&probe_json("png_pipe", video.clone(), None)).is_err());
    assert!(parse_probe_json(&probe_json(
        "mp4",
        serde_json::json!({"codec_type": "audio", "sample_rate": "48000"}),
        None
    ))
    .is_err());
    assert!(parse_probe_json(b"{not json").is_err());

    // Missing/invalid dimensions and frame rates.
    for bad_video in [
        serde_json::json!({"codec_type": "video", "width": 0, "height": 6, "r_frame_rate": "24/1"}),
        serde_json::json!({"codec_type": "video", "width": 8, "month": 1, "r_frame_rate": "24/1"}),
        serde_json::json!({"codec_type": "video", "width": 8, "height": 6, "avg_frame_rate": "0/0", "r_frame_rate": "0/0"}),
        serde_json::json!({"codec_type": "video", "width": 8, "height": 6, "r_frame_rate": "90000/1"}),
    ] {
        assert!(parse_probe_json(&probe_json("mp4", bad_video, None)).is_err());
    }

    // Rotation must be zero.
    let rotated = serde_json::json!({
        "codec_type": "video", "width": 8, "height": 6, "r_frame_rate": "24/1",
        "side_data_list": [{"rotation": 90}]
    });
    assert!(parse_probe_json(&probe_json("mp4", rotated, None)).is_err());
    let tagged = serde_json::json!({
        "codec_type": "video", "width": 8, "height": 6, "r_frame_rate": "24/1",
        "tags": {"rotate": "270"}
    });
    assert!(parse_probe_json(&probe_json("mp4", tagged, None)).is_err());
    let zero_rot = serde_json::json!({
        "codec_type": "video", "width": 8, "height": 6, "r_frame_rate": "24/1",
        "side_data_list": [{"rotation": 0}]
    });
    assert!(parse_probe_json(&probe_json("mp4", zero_rot, None)).is_ok());

    // Audio sample rate errors.
    for bad_audio in [
        serde_json::json!({"codec_type": "audio"}),
        serde_json::json!({"codec_type": "audio", "sample_rate": "abc"}),
        serde_json::json!({"codec_type": "audio", "sample_rate": "0"}),
        serde_json::json!({"codec_type": "audio", "sample_rate": "768000"}),
    ] {
        assert!(parse_probe_json(&probe_json(
            "mp4",
            serde_json::json!({"codec_type": "video", "width": 8, "height": 6, "r_frame_rate": "24/1"}),
            Some(bad_audio)
        ))
        .is_err());
    }
}

#[cfg(unix)]
fn write_script(path: &Path, body: &str) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::write(path, format!("#!/bin/sh\n{body}")).unwrap();
    let mut perms = std::fs::metadata(path).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(path, perms).unwrap();
}

#[cfg(unix)]
fn fake_ffprobe(dir: &TestDir, log: &Path, json: &str, fail: bool) -> PathBuf {
    let json_path = dir.path("probe.json");
    std::fs::write(&json_path, json).unwrap();
    let script = dir.path("ffprobe.sh");
    let body = if fail {
        format!(
            "printf '%s\\n' \"$@\" >> \"{}\"\necho 'probe boom' >&2\nexit 2\n",
            log.display()
        )
    } else {
        format!(
            "printf '%s\\n' \"$@\" >> \"{}\"\ncat \"{}\"\n",
            log.display(),
            json_path.display()
        )
    };
    write_script(&script, &body);
    script
}

#[cfg(unix)]
fn fake_ffmpeg(
    dir: &TestDir,
    name: &str,
    log: &Path,
    decode_bytes: usize,
    decode_fail: bool,
    encode_fail: bool,
) -> PathBuf {
    let script = dir.path(name);
    let body = format!(
        r#"printf '%s\n' "$@" >> "{log}"
is_enc=0
for a in "$@"; do
  if [ "$a" = "pipe:0" ]; then is_enc=1; fi
done
last=""
for a in "$@"; do last="$a"; done
if [ "$is_enc" = "1" ]; then
  cat > /dev/null
  if [ "{enc_fail}" = "1" ]; then exit 3; fi
  printf 'fake-mp4-data' > "$last"
else
  if [ "{dec_fail}" = "1" ]; then echo 'decode boom' >&2; exit 2; fi
  head -c {dec_bytes} /dev/zero > "$last"
fi
exit 0
"#,
        log = log.display(),
        enc_fail = usize::from(encode_fail),
        dec_fail = usize::from(decode_fail),
        dec_bytes = decode_bytes,
    );
    write_script(&script, &body);
    script
}

#[cfg(unix)]
fn retry_busy<T>(mut f: impl FnMut() -> Result<T>) -> Result<T> {
    for _ in 0..50 {
        match f() {
            Ok(v) => return Ok(v),
            Err(e) if e.to_string().contains("Text file busy") => {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(e) => return Err(e),
        }
    }
    f()
}

#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn spawn_encoder(
    ffmpeg: &Path,
    input: &Path,
    info: &ProbeInfo,
    frames: usize,
    out_w: usize,
    out_h: usize,
    out: &Path,
    crf: u8,
    pix_fmt: &str,
) -> Result<Encoder> {
    // Script fixtures can transiently report ETXTBSY when tests run in parallel.
    for _ in 0..50 {
        match Encoder::spawn(ffmpeg, input, info, frames, out_w, out_h, out, crf, pix_fmt) {
            Ok(enc) => return Ok(enc),
            Err(e) if e.to_string().contains("Text file busy") => {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(e) => return Err(e),
        }
    }
    Encoder::spawn(ffmpeg, input, info, frames, out_w, out_h, out, crf, pix_fmt)
}

#[cfg(unix)]
fn log_tokens(path: &Path) -> Vec<String> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(str::to_string)
        .collect()
}

#[cfg(unix)]
fn has_pair(tokens: &[String], key: &str, value: &str) -> bool {
    tokens.windows(2).any(|w| w[0] == key && w[1] == value)
}

#[cfg(unix)]
fn no_temp_entries(dir: &Path) -> bool {
    std::fs::read_dir(dir).unwrap().flatten().all(|e| {
        !e.file_name()
            .to_string_lossy()
            .starts_with(".tela-upscale-")
    })
}

#[cfg(unix)]
#[test]
fn fake_tools_probe_decode_encode_preserve_rate_audio_and_cleanup() {
    let dir = TestDir::new("fake-media");
    let input = dir.path("clip.mp4");
    std::fs::write(&input, b"input-video-bytes").unwrap();
    let json = r#"{
        "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2"},
        "streams": [
            {"codec_type":"video","width":4,"height":3,"avg_frame_rate":"30000/1001","r_frame_rate":"30/1"},
            {"codec_type":"audio","sample_rate":"48000"}
        ]
    }"#;
    let probe_log = dir.path("probe.log");
    let ffprobe = fake_ffprobe(&dir, &probe_log, json, false);
    let info = retry_busy(|| probe_media(&ffprobe, &input)).unwrap();
    assert_eq!((info.width, info.height), (4, 3));
    assert_eq!(info.fps_arg(), "30000/1001");
    assert_eq!(info.audio_rate, Some(48000));
    let probe_tokens = log_tokens(&probe_log);
    assert!(probe_tokens.iter().any(|t| t == "-show_format"));
    assert!(probe_tokens.iter().any(|t| t == input.to_str().unwrap()));

    let ffmpeg_log = dir.path("ffmpeg.log");
    let ffmpeg = fake_ffmpeg(&dir, "ffmpeg.sh", &ffmpeg_log, 72, false, false);
    let raw_temp = TempPath::new(&dir.path("out.mp4"), ".rgb", "raw").unwrap();
    let frames = retry_busy(|| decode_input(&ffmpeg, &input, &info, raw_temp.path())).unwrap();
    assert_eq!(frames, 2);
    assert_eq!(std::fs::metadata(raw_temp.path()).unwrap().len(), 72);
    let raw_tokens = log_tokens(&ffmpeg_log);
    assert!(raw_tokens.iter().any(|t| t == "rawvideo"));
    assert!(has_pair(&raw_tokens, "-pix_fmt", "rgb24"));
    assert!(raw_tokens.iter().any(|t| t == input.to_str().unwrap()));

    let mut raw = RawFrames::open(raw_temp.path(), info.frame_bytes().unwrap(), frames).unwrap();
    let mut frame = vec![0u8; 36];
    raw.read_frame(0, &mut frame).unwrap();
    raw.read_frame(1, &mut frame).unwrap();
    assert!(raw.read_frame(2, &mut frame).is_err());
    let mut short = vec![0u8; 35];
    assert!(raw.read_frame(0, &mut short).is_err());
    drop(raw);
    drop(raw_temp);
    assert!(no_temp_entries(&dir.0));

    std::fs::write(&ffmpeg_log, "").unwrap();
    let out = dir.path("out.mp4");
    let mut enc = spawn_encoder(&ffmpeg, &input, &info, frames, 8, 6, &out, 16, "yuv420p").unwrap();
    let rgb = vec![7u8; 8 * 6 * 3];
    enc.write_frame(&rgb).unwrap();
    enc.write_frame(&rgb).unwrap();
    enc.finish(&out).unwrap();
    assert_eq!(std::fs::read(&out).unwrap(), b"fake-mp4-data");
    assert!(no_temp_entries(&dir.0));
    let enc_tokens = log_tokens(&ffmpeg_log);
    assert!(has_pair(&enc_tokens, "-framerate", "30000/1001"));
    assert!(has_pair(&enc_tokens, "-r", "30000/1001"));
    assert!(has_pair(&enc_tokens, "-s:v", "8x6"));
    assert!(has_pair(&enc_tokens, "-c:v", "libx264"));
    assert!(has_pair(&enc_tokens, "-crf", "16"));
    assert!(has_pair(&enc_tokens, "-pix_fmt", "yuv420p"));
    assert!(has_pair(&enc_tokens, "-movflags", "+faststart"));
    assert!(has_pair(&enc_tokens, "-map", "0:v:0"));
    assert!(has_pair(&enc_tokens, "-map", "1:a:0"));
    assert!(has_pair(&enc_tokens, "-c:a", "aac"));
    assert!(has_pair(&enc_tokens, "-b:a", "192k"));
    assert!(has_pair(&enc_tokens, "-ar", "48000"));
    assert!(has_pair(&enc_tokens, "-ac", "2"));
    assert!(enc_tokens.iter().any(|t| t == input.to_str().unwrap()));
    assert!(!enc_tokens.iter().any(|t| t == "-an"));

    // No-audio input maps no audio stream and sets -an.
    let log2 = dir.path("ffmpeg-audio0.log");
    let ffmpeg2 = fake_ffmpeg(&dir, "ffmpeg2.sh", &log2, 72, false, false);
    let mut info_no_audio = info.clone();
    info_no_audio.audio_rate = None;
    let out2 = dir.path("out2.mp4");
    let mut enc2 = spawn_encoder(
        &ffmpeg2,
        &input,
        &info_no_audio,
        1,
        8,
        6,
        &out2,
        16,
        "yuv420p",
    )
    .unwrap();
    enc2.write_frame(&rgb).unwrap();
    enc2.finish(&out2).unwrap();
    let tokens2 = log_tokens(&log2);
    assert!(tokens2.iter().any(|t| t == "-an"));
    assert!(!tokens2.iter().any(|t| t == "-c:a"));

    // Wrong frame count is rejected and never published.
    let out_count = dir.path("out_count.mp4");
    let mut enc_count =
        spawn_encoder(&ffmpeg, &input, &info, 2, 8, 6, &out_count, 16, "yuv420p").unwrap();
    enc_count.write_frame(&rgb).unwrap();
    let err = enc_count.finish(&out_count).unwrap_err().to_string();
    assert!(err.contains("incomplete video stream"), "{err}");
    assert!(!out_count.exists());
    assert!(no_temp_entries(&dir.0));
}

#[cfg(unix)]
#[test]
fn fake_tools_failures_cleanup_and_no_overwrite() {
    let dir = TestDir::new("fake-fail");
    let input = dir.path("clip.mp4");
    std::fs::write(&input, b"in").unwrap();
    let info = ProbeInfo {
        width: 4,
        height: 3,
        fps_num: 30,
        fps_den: 1,
        audio_rate: None,
    };
    let rgb = vec![1u8; 8 * 6 * 3];

    // Existing output must not be replaced.
    let log = dir.path("ok.log");
    let ffmpeg = fake_ffmpeg(&dir, "ok.sh", &log, 72, false, false);
    let existing = dir.path("existing.mp4");
    std::fs::write(&existing, b"old").unwrap();
    let mut enc = spawn_encoder(&ffmpeg, &input, &info, 1, 8, 6, &existing, 16, "yuv420p").unwrap();
    enc.write_frame(&rgb).unwrap();
    assert!(enc.finish(&existing).is_err());
    assert_eq!(std::fs::read(&existing).unwrap(), b"old");
    assert!(no_temp_entries(&dir.0));

    // Encoder failure cleans temp and never creates output.
    let fail_log = dir.path("encfail.log");
    let fail_ffmpeg = fake_ffmpeg(&dir, "encfail.sh", &fail_log, 72, false, true);
    let out = dir.path("failed.mp4");
    let mut enc = spawn_encoder(&fail_ffmpeg, &input, &info, 1, 8, 6, &out, 16, "yuv420p").unwrap();
    enc.write_frame(&rgb).unwrap();
    let err = enc.finish(&out).unwrap_err().to_string();
    assert!(err.contains("FFmpeg failed"), "{err}");
    assert!(!out.exists());
    assert!(no_temp_entries(&dir.0));

    // Dropping an unfinished encoder kills the child and removes its temp.
    let drop_log = dir.path("drop.log");
    let drop_ffmpeg = fake_ffmpeg(&dir, "drop.sh", &drop_log, 72, false, false);
    let out_drop = dir.path("dropped.mp4");
    {
        let mut enc = spawn_encoder(
            &drop_ffmpeg,
            &input,
            &info,
            1,
            8,
            6,
            &out_drop,
            16,
            "yuv420p",
        )
        .unwrap();
        enc.write_frame(&rgb).unwrap();
    }
    assert!(!out_drop.exists());
    assert!(no_temp_entries(&dir.0));

    // Decode failures and malformed frame sizes are rejected; guards still clean up.
    for (bytes, want) in [(73usize, "whole number"), (0, "no decodable frames")] {
        let dlog = dir.path(&format!("dec-{bytes}.log"));
        let dec = fake_ffmpeg(&dir, &format!("dec-{bytes}.sh"), &dlog, bytes, false, false);
        let tmp = TempPath::new(&dir.path("out.mp4"), ".rgb", "raw").unwrap();
        let err = decode_input(&dec, &input, &info, tmp.path())
            .unwrap_err()
            .to_string();
        assert!(err.contains(want), "{err}");
    }
    let dlog = dir.path("decfail.log");
    let dec_fail = fake_ffmpeg(&dir, "decfail.sh", &dlog, 72, true, false);
    let tmp = TempPath::new(&dir.path("out.mp4"), ".rgb", "raw").unwrap();
    let err = decode_input(&dec_fail, &input, &info, tmp.path())
        .unwrap_err()
        .to_string();
    assert!(err.contains("FFmpeg failed to decode"), "{err}");
    assert!(err.contains("decode boom"), "{err}");
    drop(tmp);
    assert!(no_temp_entries(&dir.0));
}

#[cfg(unix)]
#[test]
fn run_rejects_bad_paths_and_models_before_ffmpeg_or_inference() {
    let dir = TestDir::new("preflight");
    let input = dir.path("clip.mp4");
    std::fs::write(&input, b"x").unwrap();
    let out = dir.path("out.mp4");
    let json = r#"{"format":{"format_name":"mov,mp4"},"streams":[{"codec_type":"video","width":4,"height":3,"r_frame_rate":"24/1"}]}"#;
    let plog = dir.path("probe.log");
    let flog = dir.path("ffmpeg.log");
    let ffprobe = fake_ffprobe(&dir, &plog, json, false);
    let ffmpeg = fake_ffmpeg(&dir, "ffmpeg.sh", &flog, 36, false, false);

    // Existing output.
    std::fs::write(&out, b"keep").unwrap();
    let err = run(&argv(&format!(
        "tela render -i {} --upscaler relayvsr -o {} --ffmpeg {} --ffprobe {}",
        input.display(),
        out.display(),
        ffmpeg.display(),
        ffprobe.display()
    )))
    .unwrap_err()
    .to_string();
    assert!(err.contains("already exists"), "{err}");
    assert_eq!(std::fs::read(&out).unwrap(), b"keep");
    assert!(!plog.exists() && !flog.exists());
    std::fs::remove_file(&out).unwrap();

    // Missing output directory.
    let missing_parent = dir.path("nope/out.mp4");
    let err = run(&argv(&format!(
        "tela render -i {} --upscaler relayvsr -o {} --ffmpeg {} --ffprobe {}",
        input.display(),
        missing_parent.display(),
        ffmpeg.display(),
        ffprobe.display()
    )))
    .unwrap_err()
    .to_string();
    assert!(err.contains("output directory"), "{err}");

    // Missing input.
    let err = run(&argv(&format!(
        "tela render -i {} --upscaler relayvsr -o {} --ffmpeg {} --ffprobe {}",
        dir.path("missing.mp4").display(),
        out.display(),
        ffmpeg.display(),
        ffprobe.display()
    )))
    .unwrap_err()
    .to_string();
    assert!(err.contains("input video not found"), "{err}");

    // Missing model roots and invalid model are rejected before probing/decoding.
    let empty_models = dir.path("models");
    std::fs::create_dir_all(&empty_models).unwrap();
    let err = run(&argv(&format!(
        "tela render -i {} --upscaler relayvsr -o {} --models {} --ffmpeg {} --ffprobe {}",
        input.display(),
        out.display(),
        empty_models.display(),
        ffmpeg.display(),
        ffprobe.display()
    )))
    .unwrap_err()
    .to_string();
    assert!(err.contains("not found"), "{err}");
    let junk = dir.path("junk.safetensors");
    std::fs::write(&junk, b"not a safetensors file").unwrap();
    let err = run(&argv(&format!(
        "tela render -i {} --upscaler {} -o {} --ffmpeg {} --ffprobe {}",
        input.display(),
        junk.display(),
        out.display(),
        ffmpeg.display(),
        ffprobe.display()
    )))
    .unwrap_err()
    .to_string();
    assert!(err.contains("RelayVSR checkpoint"), "{err}");
    assert!(!plog.exists() && !flog.exists());
    assert!(!out.exists());

    // ffprobe failure is reported before any decoding.
    let bad_probe = fake_ffprobe(&dir, &plog, json, true);
    let err = retry_busy(|| probe_media(&bad_probe, &input))
        .unwrap_err()
        .to_string();
    assert!(err.contains("ffprobe failed"), "{err}");
    assert!(err.contains("probe boom"), "{err}");
}

fn real_tool(env: &str, default: &str, marker: &str) -> PathBuf {
    let path = std::env::var_os(env)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(default));
    let output = Command::new(&path)
        .arg("-version")
        .output()
        .unwrap_or_else(|e| panic!("{env} unavailable at {}: {e}", path.display()));
    let version = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && version.starts_with(marker),
        "{env} at {} did not report {marker}: {version}",
        path.display()
    );
    eprintln!("{}", version.lines().next().unwrap_or_default());
    path
}

#[test]
fn real_ffmpeg_ffprobe_roundtrip_preserves_fps_frames_size_and_audio() {
    let ffprobe = real_tool("TELA_FFPROBE", "ffprobe", "ffprobe version");
    let ffmpeg = real_tool("TELA_FFMPEG", "ffmpeg", "ffmpeg version");
    let dir = TestDir::new("real-media");
    let input = dir.path("in.mp4");
    let status = Command::new(&ffmpeg)
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30000/1001",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-t",
            "0.3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
        ])
        .arg(&input)
        .status()
        .unwrap();
    assert!(
        status.success(),
        "ffmpeg failed to create the synthetic clip"
    );
    let info = probe_media(&ffprobe, &input).unwrap();
    assert_eq!((info.width, info.height), (64, 48));
    let fps = info.fps_num as f64 / info.fps_den as f64;
    assert!((fps - 30000.0 / 1001.0).abs() < 1e-6, "fps={fps}");
    assert_eq!(info.audio_rate, Some(48000));

    let raw_temp = TempPath::new(&dir.path("out.mp4"), ".rgb", "raw").unwrap();
    let frames = decode_input(&ffmpeg, &input, &info, raw_temp.path()).unwrap();
    assert!(frames >= 5, "decoded frames={frames}");
    assert_eq!(
        std::fs::metadata(raw_temp.path()).unwrap().len(),
        (frames * 64 * 48 * 3) as u64
    );

    let out = dir.path("out.mp4");
    let mut enc =
        spawn_encoder(&ffmpeg, &input, &info, frames, 128, 96, &out, 20, "yuv420p").unwrap();
    for i in 0..frames {
        let rgb = vec![(i * 37) as u8; 128 * 96 * 3];
        enc.write_frame(&rgb).unwrap();
    }
    enc.finish(&out).unwrap();
    assert!(std::fs::metadata(&out).unwrap().len() > 0);
    drop(raw_temp);
    assert!(no_temp_entries(&dir.0));

    let out_info = probe_media(&ffprobe, &out).unwrap();
    assert_eq!((out_info.width, out_info.height), (128, 96));
    let out_fps = out_info.fps_num as f64 / out_info.fps_den as f64;
    assert!(
        (out_fps - 30000.0 / 1001.0).abs() < 1e-3,
        "output fps={out_fps} ({}/{})",
        out_info.fps_num,
        out_info.fps_den
    );
    assert_eq!(out_info.audio_rate, Some(48000));
    let raw2 = TempPath::new(&out, ".rgb", "check").unwrap();
    let out_frames = decode_input(&ffmpeg, &out, &out_info, raw2.path()).unwrap();
    assert_eq!(out_frames, frames);

    let report = Command::new(&ffprobe)
        .args(["-v", "error", "-show_streams", "-of", "json"])
        .arg(&out)
        .output()
        .unwrap();
    assert!(report.status.success());
    let parsed: serde_json::Value = serde_json::from_slice(&report.stdout).unwrap();
    let streams = parsed["streams"].as_array().unwrap();
    let audio = streams
        .iter()
        .find(|s| s["codec_type"].as_str() == Some("audio"))
        .expect("output must keep the audio track");
    assert_eq!(audio["codec_name"].as_str(), Some("aac"));
    let video = streams
        .iter()
        .find(|s| s["codec_type"].as_str() == Some("video"))
        .expect("output video stream");
    assert_eq!(video["width"].as_u64(), Some(128));
    assert_eq!(video["height"].as_u64(), Some(96));
    assert_eq!(video["codec_name"].as_str(), Some("h264"));
}

// --- Synthetic RelayVSR checkpoints for host-only preflight/planning tests ---

struct SynthTensors {
    tensors: Vec<(String, String, Vec<usize>, Vec<u8>)>,
    metadata: Option<serde_json::Value>,
}

impl SynthTensors {
    fn new() -> Self {
        Self {
            tensors: Vec::new(),
            metadata: None,
        }
    }
    fn add_raw(&mut self, name: &str, dtype: &str, shape: &[usize], data: Vec<u8>) {
        self.tensors
            .push((name.to_string(), dtype.to_string(), shape.to_vec(), data));
    }
    fn add_f32(&mut self, name: &str, shape: &[usize], fill: f32) {
        let n: usize = shape.iter().product();
        let mut data = Vec::with_capacity(n * 4);
        for _ in 0..n {
            data.extend_from_slice(&fill.to_le_bytes());
        }
        self.add_raw(name, "F32", shape, data);
    }
    fn bytes(&self) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        if let Some(meta) = &self.metadata {
            header.insert("__metadata__".into(), meta.clone());
        }
        let mut payload = Vec::new();
        for (name, dtype, shape, data) in &self.tensors {
            let start = payload.len();
            payload.extend_from_slice(data);
            let end = payload.len();
            header.insert(
                name.clone(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
            );
        }
        let hbytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + hbytes.len() + payload.len());
        out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hbytes);
        out.extend_from_slice(&payload);
        out
    }
    fn write(&self, path: &Path) {
        std::fs::write(path, self.bytes()).unwrap();
    }
}

fn tiny_relay_dit(scale: i32) -> SynthTensors {
    let mut s = SynthTensors::new();
    let d = 256usize;
    let f = 256usize;
    let lq1 = 8usize;
    let lq2 = 16usize;
    let c_in = 3 * (4 * scale as usize) * (4 * scale as usize);
    let text_len = 4usize;
    let text_dim = 8usize;
    let freq = 8usize;
    s.add_f32("positive_conditioning", &[text_len, text_dim], 0.1);
    s.add_f32("lq_proj_in.conv1.weight", &[lq1, c_in, 1, 1], 0.01);
    s.add_f32("lq_proj_in.conv1.bias", &[lq1], 0.0);
    s.add_f32("lq_proj_in.norm1.weight", &[lq1], 1.0);
    s.add_f32("lq_proj_in.conv2.weight", &[lq2, lq1, 3, 3], 0.01);
    s.add_f32("lq_proj_in.conv2.bias", &[lq2], 0.0);
    s.add_f32("lq_proj_in.norm2.weight", &[lq2], 1.0);
    s.add_f32("lq_proj_in.linear.weight", &[d, lq2], 0.01);
    s.add_f32("lq_proj_in.linear.bias", &[d], 0.0);
    s.add_f32("patch_embedding.weight", &[d, 48, 1, 2, 2], 0.01);
    s.add_f32("patch_embedding.bias", &[d], 0.0);
    s.add_f32("text_embedding.0.weight", &[d, text_dim], 0.01);
    s.add_f32("text_embedding.0.bias", &[d], 0.0);
    s.add_f32("text_embedding.2.weight", &[d, d], 0.01);
    s.add_f32("text_embedding.2.bias", &[d], 0.0);
    s.add_f32("time_embedding.0.weight", &[d, freq], 0.01);
    s.add_f32("time_embedding.0.bias", &[d], 0.0);
    s.add_f32("time_embedding.2.weight", &[d, d], 0.01);
    s.add_f32("time_embedding.2.bias", &[d], 0.0);
    s.add_f32("time_projection.1.weight", &[6 * d, d], 0.01);
    s.add_f32("time_projection.1.bias", &[6 * d], 0.0);
    s.add_f32("head.modulation", &[2 * d], 0.0);
    s.add_f32("head.head.weight", &[4 * 48, d], 0.01);
    s.add_f32("head.head.bias", &[4 * 48], 0.0);
    let bp = "blocks.0.";
    s.add_f32(&format!("{bp}modulation"), &[6 * d], 0.0);
    for n in [
        "self_attn.norm_q.weight",
        "self_attn.norm_k.weight",
        "cross_attn.norm_q.weight",
        "cross_attn.norm_k.weight",
        "norm3.weight",
        "norm3.bias",
    ] {
        s.add_f32(
            &format!("{bp}{n}"),
            &[d],
            if n.ends_with("bias") { 0.0 } else { 1.0 },
        );
    }
    for (stem, rows, cols) in [
        ("self_attn.q", d, d),
        ("self_attn.k", d, d),
        ("self_attn.v", d, d),
        ("self_attn.o", d, d),
        ("cross_attn.q", d, d),
        ("cross_attn.k", d, d),
        ("cross_attn.v", d, d),
        ("cross_attn.o", d, d),
        ("ffn.0", f, d),
        ("ffn.2", d, f),
    ] {
        let name = format!("{bp}{stem}");
        s.add_f32(&format!("{name}.bias"), &[rows], 0.0);
        s.add_f32(&format!("{name}.weight"), &[rows, cols], 0.01);
    }
    s
}

fn tiny_relay_flash(scale: i32) -> SynthTensors {
    let mut s = SynthTensors::new();
    let d = 128usize;
    let kv = 128usize;
    let hd = 32usize;
    let sh = 16usize;
    let cfg = serde_json::json!({
        "upscale_factor": scale,
        "spatial_attention": {"video_window_size": [8, 8], "condition_self_window_size": [16, 16]}
    });
    s.metadata = Some(serde_json::json!({"config": cfg.to_string()}));
    s.add_f32("condition_encoder.projection.weight", &[d, 48, 1, 1], 0.01);
    s.add_f32("condition_encoder.projection.bias", &[d], 0.0);
    s.add_f32("lr_encoder.layers.0.weight", &[64, 3, 3, 3], 0.01);
    s.add_f32("lr_encoder.layers.0.bias", &[64], 0.0);
    s.add_f32("lr_encoder.layers.2.weight", &[128, 64, 3, 3], 0.01);
    s.add_f32("lr_encoder.layers.2.bias", &[128], 0.0);
    s.add_f32("lr_encoder.layers.4.weight", &[128, 128, 3, 3], 0.01);
    s.add_f32("lr_encoder.layers.4.bias", &[128], 0.0);
    s.add_f32("lr_encoder.layers.6.weight", &[d, 128], 0.01);
    s.add_f32("lr_encoder.layers.6.bias", &[d], 0.0);
    s.add_f32("lr_encoder.norm.weight", &[d], 1.0);
    s.add_f32("condition_encoder.norm.weight", &[d], 1.0);
    s.add_f32("video_type_embedding", &[d], 0.0);
    s.add_f32("condition_type_embedding", &[d], 0.0);
    s.add_f32("spatial_head.0.weight", &[sh, d], 0.01);
    s.add_f32("spatial_head.0.bias", &[sh], 0.0);
    s.add_f32("residual_projection.weight", &[768, sh], 0.01);
    s.add_f32("residual_projection.bias", &[768], 0.0);
    let bp = "backbone.blocks.0.";
    s.add_f32(&format!("{bp}attention_norm.weight"), &[d], 1.0);
    s.add_f32(&format!("{bp}feed_forward_norm.weight"), &[d], 1.0);
    for (stem, rows, cols, bias) in [
        ("attention.query", d, d, true),
        ("attention.key", kv, d, true),
        ("attention.value", kv, d, true),
        ("attention.condition_key", kv, d, true),
        ("attention.condition_value", kv, d, true),
        ("attention.output", d, d, true),
        ("feed_forward.gate_up_proj", 2 * hd, d, false),
        ("feed_forward.down", d, hd, false),
    ] {
        s.add_f32(&format!("{bp}{stem}.weight"), &[rows, cols], 0.01);
        if bias {
            s.add_f32(&format!("{bp}{stem}.bias"), &[rows], 0.0);
        }
    }
    s.add_f32(&format!("{bp}attention.key_norm.weight"), &[64], 1.0);
    s.add_f32(&format!("{bp}attention.value_norm.weight"), &[64], 1.0);
    s
}

fn write_tiny_relay_models(dir: &TestDir) -> (PathBuf, PathBuf) {
    let dit = dir.path("relayvsr_tiny_x2.safetensors");
    let vae = dir.path("relayvsr_tiny_vae_x2.safetensors");
    tiny_relay_dit(2).write(&dit);
    tiny_relay_flash(2).write(&vae);
    (dit, vae)
}

/// Deterministic non-interpolating frame source used only to exercise the host
/// media pipeline. GPU device checks and RelayVSR inference are the simulation boundary.
struct PatternBackend {
    fail_after: Option<usize>,
    checked_device: usize,
    fetched_frames: usize,
}

impl super::UpscaleBackend for PatternBackend {
    fn check_device(&mut self, _prepared: &Prepared) -> std::result::Result<(), String> {
        self.checked_device += 1;
        Ok(())
    }

    fn upscale(
        &mut self,
        prepared: &Prepared,
        io: &mut dyn VideoIo,
    ) -> std::result::Result<(), String> {
        let mut src = vec![0u8; prepared.h_in * prepared.w_in * 3];
        let mut dst = vec![0u8; prepared.out_w * prepared.out_h * 3];
        for frame in 0..prepared.frames {
            io.fetch_frame(frame, &mut src)?;
            self.fetched_frames += 1;
            if self.fail_after.is_some_and(|limit| frame >= limit) {
                return Err("simulated pattern backend failure".into());
            }
            fill_pattern(&mut dst, prepared.out_w, prepared.out_h, frame);
            io.emit_frame(frame, &dst)?;
        }
        Ok(())
    }
}

fn pattern_pixel(x: usize, y: usize, w: usize, h: usize, frame: usize) -> [u8; 3] {
    let r = if w > 1 { (x * 240 / (w - 1)) as u8 } else { 0 };
    let g = if h > 1 { (y * 240 / (h - 1)) as u8 } else { 0 };
    let b = (40 + frame * 14).min(220) as u8;
    [r, g, b]
}

fn fill_pattern(out: &mut [u8], w: usize, h: usize, frame: usize) {
    assert_eq!(out.len(), w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let px = pattern_pixel(x, y, w, h, frame);
            let idx = (y * w + x) * 3;
            out[idx..idx + 3].copy_from_slice(&px);
        }
    }
}

fn fps_duration(fps: &str, frames: usize) -> f64 {
    let (num, den) = fps.split_once('/').unwrap();
    let num: u64 = num.parse().unwrap();
    let den: u64 = den.parse().unwrap();
    frames as f64 * den as f64 / num as f64
}

fn generate_real_clip(
    ffmpeg: &Path,
    path: &Path,
    width: usize,
    height: usize,
    fps: &str,
    frames: usize,
    with_audio: bool,
) {
    let duration = format!("{:.6}", fps_duration(fps, frames).max(0.001));
    let mut cmd = Command::new(ffmpeg);
    cmd.args([
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        &format!("testsrc2=size={width}x{height}:rate={fps}"),
    ]);
    if with_audio {
        cmd.args(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000"]);
    }
    cmd.args(["-t", &duration, "-c:v", "libx264", "-pix_fmt", "yuv420p"]);
    if with_audio {
        cmd.args(["-c:a", "aac", "-b:a", "96k"]);
    }
    cmd.arg(path);
    let status = cmd.status().unwrap();
    assert!(
        status.success(),
        "ffmpeg failed to synthesize {} ({width}x{height} {fps} {frames} audio={with_audio})",
        path.display()
    );
}

fn copy_with_rotation(ffmpeg: &Path, src: &Path, dst: &Path, angle: i32) {
    let status = Command::new(ffmpeg)
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(src)
        .args(["-c", "copy", "-metadata:s:v:0", &format!("rotate={angle}")])
        .arg(dst)
        .status()
        .unwrap();
    assert!(
        status.success(),
        "ffmpeg failed to rotate {}",
        src.display()
    );
}

fn ffprobe_json(ffprobe: &Path, path: &Path) -> serde_json::Value {
    let output = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "ffprobe failed for {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn json_number(value: &serde_json::Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str().and_then(|s| s.trim().parse().ok()))
}

fn json_u64(value: &serde_json::Value) -> Option<u64> {
    value
        .as_u64()
        .or_else(|| value.as_str().and_then(|s| s.trim().parse().ok()))
}

fn assert_pattern_frame(frame: &[u8], out_w: usize, out_h: usize, index: usize) {
    assert_eq!(frame.len(), out_w * out_h * 3);
    let mut samples = vec![
        (0, 0),
        (out_w - 1, 0),
        (0, out_h - 1),
        (out_w - 1, out_h - 1),
        (out_w / 2, out_h / 2),
        (out_w / 4, out_h / 4),
        (out_w * 3 / 4, out_h * 3 / 4),
        (out_w - 1, out_h / 2),
        (0, out_h / 2),
        (out_w / 2, 0),
        (out_w / 2, out_h - 1),
    ];
    samples.sort_unstable();
    samples.dedup();
    for (x, y) in samples {
        let expected = pattern_pixel(x, y, out_w, out_h, index);
        let got = &frame[(y * out_w + x) * 3..][..3];
        for c in 0..3 {
            let diff = (got[c] as i32 - expected[c] as i32).abs();
            assert!(
                diff <= 40,
                "frame {index} pixel ({x},{y}) channel {c}: got {} expected {} (diff {diff})",
                got[c],
                expected[c]
            );
        }
    }
    // Row order (top -> bottom) and column order (left -> right) survive FFmpeg RGB24 roundtrip.
    let mid = out_h / 2;
    let top_g = frame[(out_w / 2) * 3 + 1] as i32;
    let bottom_g = frame[((out_h - 1) * out_w + out_w / 2) * 3 + 1] as i32;
    assert!(
        top_g + 20 < bottom_g,
        "green gradient top={top_g} bottom={bottom_g}"
    );
    let left_r = frame[(mid * out_w) * 3] as i32;
    let right_r = frame[(mid * out_w + out_w - 1) * 3] as i32;
    assert!(
        left_r + 20 < right_r,
        "red gradient left={left_r} right={right_r}"
    );
}

fn validate_output(
    ffmpeg: &Path,
    ffprobe: &Path,
    out: &Path,
    spec: &ClipSpec,
    expect_frames: usize,
) {
    let out_w = spec.width * 2;
    let out_h = spec.height * 2;
    let info = probe_media(ffprobe, out).unwrap();
    assert_eq!((info.width, info.height), (out_w, out_h));
    let expected_fps = {
        let (num, den) = spec.fps.split_once('/').unwrap();
        num.parse::<f64>().unwrap() / den.parse::<f64>().unwrap()
    };
    let got_fps = info.fps_num as f64 / info.fps_den as f64;
    assert!(
        (got_fps - expected_fps).abs() < 1e-3,
        "fps {got_fps} vs expected {expected_fps} ({}x{})",
        info.fps_num,
        info.fps_den
    );

    let raw = TempPath::new(out, ".rgb", "check").unwrap();
    let out_frames = decode_input(ffmpeg, out, &info, raw.path()).unwrap();
    assert_eq!(out_frames, expect_frames, "decoded output frame count");
    let bytes = std::fs::read(raw.path()).unwrap();
    let frame_bytes = out_w * out_h * 3;
    assert_eq!(bytes.len(), expect_frames * frame_bytes);
    for frame in 0..expect_frames {
        assert_pattern_frame(
            &bytes[frame * frame_bytes..(frame + 1) * frame_bytes],
            out_w,
            out_h,
            frame,
        );
    }

    let report = ffprobe_json(ffprobe, out);
    let streams = report["streams"].as_array().unwrap();
    let video = streams
        .iter()
        .find(|s| s["codec_type"].as_str() == Some("video"))
        .unwrap();
    assert_eq!(video["codec_name"].as_str(), Some("h264"));
    assert_eq!(video["width"].as_u64(), Some(out_w as u64));
    assert_eq!(video["height"].as_u64(), Some(out_h as u64));
    if let Some(nb) = json_u64(&video["nb_frames"]) {
        assert_eq!(nb as usize, expect_frames, "container nb_frames");
    }
    assert_eq!(
        parse_rate(video.get("avg_frame_rate")),
        Some((info.fps_num, info.fps_den))
    );
    let video_duration = fps_duration(spec.fps, expect_frames);
    let audio_streams: Vec<&serde_json::Value> = streams
        .iter()
        .filter(|s| s["codec_type"].as_str() == Some("audio"))
        .collect();
    if spec.with_audio {
        assert_eq!(audio_streams.len(), 1, "output must keep one audio stream");
        let audio = audio_streams[0];
        assert_eq!(audio["codec_name"].as_str(), Some("aac"));
        assert_eq!(audio["sample_rate"].as_str(), Some("48000"));
        assert_eq!(audio["channels"].as_u64(), Some(2));
        assert_eq!(info.audio_rate, Some(48000));
        let audio_duration = json_number(&audio["duration"])
            .or_else(|| json_number(&report["format"]["duration"]))
            .expect("output audio duration");
        assert!(
            (audio_duration - video_duration).abs() < 0.12,
            "audio duration {audio_duration} vs video {video_duration}"
        );
        let pcm = Command::new(ffmpeg)
            .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(out)
            .args([
                "-map", "0:a:0", "-f", "s16le", "-ac", "1", "-ar", "48000", "-",
            ])
            .output()
            .unwrap();
        assert!(pcm.status.success(), "ffmpeg failed to decode output audio");
        let pcm_duration = pcm.stdout.len() as f64 / (2.0 * 48000.0);
        assert!(pcm_duration > 0.0, "output audio decoded empty");
        assert!(
            (pcm_duration - video_duration).abs() < 0.15,
            "decoded audio duration {pcm_duration} vs video {video_duration}"
        );
    } else {
        assert!(audio_streams.is_empty(), "silent input must stay silent");
        assert_eq!(info.audio_rate, None);
    }
    drop(raw);
    assert!(no_temp_entries(out.parent().unwrap()));
}

struct ClipSpec {
    width: usize,
    height: usize,
    fps: &'static str,
    frames: usize,
    with_audio: bool,
}

fn run_pattern_case(
    ffmpeg: &Path,
    ffprobe: &Path,
    out: &Path,
    dit: &Path,
    vae: &Path,
    input: &Path,
    fail_after: Option<usize>,
) -> (Result<()>, PatternBackend) {
    let args = argv(&format!(
        "tela render -i {} --upscaler {} --vae {} -o {} --ffmpeg {} --ffprobe {}",
        input.display(),
        dit.display(),
        vae.display(),
        out.display(),
        ffmpeg.display(),
        ffprobe.display()
    ));
    let job = parse(&args).unwrap();
    let mut backend = PatternBackend {
        fail_after,
        checked_device: 0,
        fetched_frames: 0,
    };
    let result = run_job(&job, &mut backend);
    (result, backend)
}

#[test]
fn real_media_non_square_landscape_portrait_audio_silent_roundtrip() {
    let ffprobe = real_tool("TELA_FFPROBE", "ffprobe", "ffprobe version");
    let ffmpeg = real_tool("TELA_FFMPEG", "ffmpeg", "ffmpeg version");
    let dir = TestDir::new("real-nonsquare");
    let (dit, vae) = write_tiny_relay_models(&dir);
    let specs = [
        (
            "landscape",
            ClipSpec {
                width: 64,
                height: 48,
                fps: "30000/1001",
                frames: 12,
                with_audio: true,
            },
        ),
        (
            "landscape-silent",
            ClipSpec {
                width: 64,
                height: 48,
                fps: "24/1",
                frames: 9,
                with_audio: false,
            },
        ),
        (
            "portrait",
            ClipSpec {
                width: 48,
                height: 64,
                fps: "30000/1001",
                frames: 12,
                with_audio: true,
            },
        ),
        (
            "portrait-silent",
            ClipSpec {
                width: 48,
                height: 64,
                fps: "24/1",
                frames: 9,
                with_audio: false,
            },
        ),
    ];
    for (name, spec) in specs {
        let input = dir.path(&format!("{name}.mp4"));
        generate_real_clip(
            &ffmpeg,
            &input,
            spec.width,
            spec.height,
            spec.fps,
            spec.frames,
            spec.with_audio,
        );
        // The real ffprobe probe must report the coded orientation without transposing.
        let probed = probe_media(&ffprobe, &input).unwrap();
        assert_eq!((probed.width, probed.height), (spec.width, spec.height));
        assert_eq!(probed.fps_arg(), spec.fps);
        assert_eq!(probed.audio_rate, spec.with_audio.then_some(48000u32));

        let out_name = format!("{name}-out.mp4");
        let (result, backend) = run_pattern_case(
            &ffmpeg,
            &ffprobe,
            &dir.path(&out_name),
            &dit,
            &vae,
            &input,
            None,
        );
        assert!(
            result.is_ok(),
            "{name}: production path failed: {:?}",
            result.err().map(|e| e.to_string())
        );
        assert_eq!(backend.checked_device, 1);
        assert_eq!(backend.fetched_frames, spec.frames);
        let out = dir.path(&out_name);
        validate_output(&ffmpeg, &ffprobe, &out, &spec, spec.frames);
    }
}

#[test]
fn real_media_orientation_metadata_rejected_and_failures_clean_up() {
    let ffprobe = real_tool("TELA_FFPROBE", "ffprobe", "ffprobe version");
    let ffmpeg = real_tool("TELA_FFMPEG", "ffmpeg", "ffmpeg version");
    let dir = TestDir::new("real-rotate-fail");
    let (dit, vae) = write_tiny_relay_models(&dir);

    for (tag, w, h, angle) in [("land-rot90", 64, 48, 90), ("port-rot270", 48, 64, 270)] {
        let base = dir.path(&format!("{tag}-base.mp4"));
        generate_real_clip(&ffmpeg, &base, w, h, "24/1", 6, true);
        let rotated = dir.path(&format!("{tag}.mp4"));
        copy_with_rotation(&ffmpeg, &base, &rotated, angle);
        let probe = ffprobe_json(&ffprobe, &rotated);
        let has_rotation = probe["streams"].as_array().unwrap().iter().any(|s| {
            s["side_data_list"]
                .as_array()
                .is_some_and(|l| !l.is_empty())
        });
        assert!(has_rotation, "real rotation metadata must be present");
        let out_name = format!("{tag}-out.mp4");
        let (result, backend) = run_pattern_case(
            &ffmpeg,
            &ffprobe,
            &dir.path(&out_name),
            &dit,
            &vae,
            &rotated,
            None,
        );
        let err = result.unwrap_err().to_string();
        assert!(err.contains("rotated input video"), "{err}");
        assert_eq!(backend.checked_device, 0);
        assert_eq!(backend.fetched_frames, 0);
        assert!(!dir.path(&out_name).exists());
        assert!(no_temp_entries(&dir.0));
    }
    // Real CLI dispatch + real ffprobe probe rejects an orientation-tagged input before any temp file.
    let cli_out = dir.path("cli-rot90-out.mp4");
    let err = super::super::studio::dispatch(argv(&format!(
        "tela render -i {} --upscaler {} --vae {} -o {} --ffmpeg {} --ffprobe {}",
        dir.path("land-rot90.mp4").display(),
        dit.display(),
        vae.display(),
        cli_out.display(),
        ffmpeg.display(),
        ffprobe.display()
    )))
    .unwrap_err()
    .to_string();
    assert!(err.contains("rotated input video"), "{err}");
    assert!(!cli_out.exists());
    assert!(no_temp_entries(&dir.0));

    // Engine-side failure after the encoder has started must clean raw frames, temp MP4 and output.
    let input = dir.path("cleanup-in.mp4");
    generate_real_clip(&ffmpeg, &input, 64, 48, "24/1", 6, true);
    let (result, backend) = run_pattern_case(
        &ffmpeg,
        &ffprobe,
        &dir.path("cleanup-out.mp4"),
        &dit,
        &vae,
        &input,
        Some(1),
    );
    let err = result.unwrap_err().to_string();
    assert!(err.contains("simulated pattern backend failure"), "{err}");
    assert_eq!(backend.fetched_frames, 2);
    assert!(!dir.path("cleanup-out.mp4").exists());
    assert!(no_temp_entries(&dir.0));

    // Missing weights and missing Flash VAE through the real CLI entry reject before any temp file.
    let empty_models = dir.path("empty-models");
    std::fs::create_dir_all(&empty_models).unwrap();
    let missing_out = dir.path("missing-weights.mp4");
    let err = run(&argv(&format!(
        "tela render -i {} --upscaler relayvsr --models {} -o {} --ffmpeg {} --ffprobe {}",
        input.display(),
        empty_models.display(),
        missing_out.display(),
        ffmpeg.display(),
        ffprobe.display()
    )))
    .unwrap_err()
    .to_string();
    assert!(err.contains("not found"), "{err}");
    assert!(!missing_out.exists());
    assert!(no_temp_entries(&dir.0));

    let missing_vae_out = dir.path("missing-vae.mp4");
    let err = run(&argv(&format!(
        "tela render -i {} --upscaler {} --vae {} -o {} --ffmpeg {} --ffprobe {}",
        input.display(),
        dit.display(),
        dir.path("nope-vae.safetensors").display(),
        missing_vae_out.display(),
        ffmpeg.display(),
        ffprobe.display()
    )))
    .unwrap_err()
    .to_string();
    assert!(err.contains("Flash VAE"), "{err}");
    assert!(!missing_vae_out.exists());
    assert!(no_temp_entries(&dir.0));
}

// ---------------------------------------------------------------------------
// SeedVR2 synthetic checkpoint fixtures + end-to-end media pipeline test.
// ---------------------------------------------------------------------------

#[cfg(unix)]
struct SynthSt {
    tensors: Vec<(String, String, Vec<usize>, Vec<u8>)>,
}

#[cfg(unix)]
impl SynthSt {
    fn new() -> Self {
        Self {
            tensors: Vec::new(),
        }
    }
    fn add_dummy(&mut self, name: &str, dtype: &str, shape: &[usize]) {
        let n: usize = shape.iter().product();
        let esz = match dtype {
            "F32" | "I32" => 4,
            "F16" | "BF16" => 2,
            "I8" | "U8" => 1,
            _ => panic!("dtype {dtype}"),
        };
        self.tensors.push((
            name.to_string(),
            dtype.to_string(),
            shape.to_vec(),
            vec![0u8; n * esz],
        ));
    }
    fn add_u8(&mut self, name: &str, data: &[u8]) {
        self.tensors.push((
            name.to_string(),
            "U8".into(),
            vec![data.len()],
            data.to_vec(),
        ));
    }
    fn add_f32_ones(&mut self, name: &str, rows: usize) {
        let mut data = Vec::with_capacity(rows * 4);
        for _ in 0..rows {
            data.extend_from_slice(&1.0f32.to_le_bytes());
        }
        self.tensors
            .push((name.to_string(), "F32".into(), vec![rows, 1], data));
    }
    fn write(&self, path: &Path) {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, data) in &self.tensors {
            let start = payload.len();
            payload.extend_from_slice(data);
            header.insert(
                name.clone(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()]}),
            );
        }
        let hb = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = Vec::new();
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(&hb);
        out.extend_from_slice(&payload);
        std::fs::write(path, out).unwrap();
    }
}

#[cfg(unix)]
fn synth_seedvr2_dit(depth: usize, mm_layers: usize, dim: usize, is_i8: bool) -> SynthSt {
    let mut s = SynthSt::new();
    let d = dim;
    let cq = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#;
    for (name, shape) in [
        ("positive_conditioning", vec![4, 5120]),
        ("negative_conditioning", vec![6, 5120]),
        ("vid_in.proj.weight", vec![d, 132]),
        ("vid_in.proj.bias", vec![d]),
        ("vid_out.proj.weight", vec![64, d]),
        ("vid_out.proj.bias", vec![64]),
        ("txt_in.weight", vec![d, 5120]),
        ("txt_in.bias", vec![d]),
        ("emb_in.proj_in.weight", vec![d, 256]),
        ("emb_in.proj_in.bias", vec![d]),
        ("emb_in.proj_hid.weight", vec![d, d]),
        ("emb_in.proj_hid.bias", vec![d]),
        ("emb_in.proj_out.weight", vec![6 * d, d]),
        ("emb_in.proj_out.bias", vec![6 * d]),
        ("vid_out_norm.weight", vec![d]),
        ("vid_out_ada.out_scale", vec![d]),
        ("vid_out_ada.out_shift", vec![d]),
    ] {
        s.add_dummy(name, "BF16", &shape);
    }
    let h = dim;
    for i in 0..depth {
        let bp = format!("blocks.{i}.");
        s.add_dummy(&format!("{bp}attn.rope.rope.freqs"), "F32", &[4]);
        let shared = i >= mm_layers;
        let branches: Vec<&str> = if shared {
            vec!["all"]
        } else {
            vec!["vid", "txt"]
        };
        for b in branches {
            let ap = format!("{bp}ada.{b}.");
            for n in [
                "attn_shift",
                "attn_scale",
                "attn_gate",
                "mlp_shift",
                "mlp_scale",
                "mlp_gate",
            ] {
                s.add_dummy(&format!("{ap}{n}"), "BF16", &[d]);
            }
            s.add_dummy(&format!("{bp}attn.norm_q.{b}.weight"), "BF16", &[128]);
            s.add_dummy(&format!("{bp}attn.norm_k.{b}.weight"), "BF16", &[128]);
            s.add_dummy(&format!("{bp}attn.proj_out.{b}.bias"), "BF16", &[d]);
            let mats = vec![
                (format!("{bp}attn.proj_qkv.{b}"), 3 * d, d),
                (format!("{bp}attn.proj_out.{b}"), d, d),
                (format!("{bp}mlp.{b}.proj_in"), h, d),
                (format!("{bp}mlp.{b}.proj_out"), d, h),
                (format!("{bp}mlp.{b}.proj_in_gate"), h, d),
            ];
            for (stem, r, c) in mats {
                if is_i8 {
                    s.add_dummy(&format!("{stem}.weight"), "I8", &[r, c]);
                    s.add_f32_ones(&format!("{stem}.weight_scale"), r);
                    s.add_u8(&format!("{stem}.comfy_quant"), cq);
                } else {
                    s.add_dummy(&format!("{stem}.weight"), "BF16", &[r, c]);
                }
            }
        }
    }
    s
}

#[cfg(unix)]
fn synth_seedvr2_vae() -> SynthSt {
    const ENC: [usize; 4] = [128, 256, 512, 512];
    const DEC: [usize; 4] = [512, 512, 256, 128];
    let mut s = SynthSt::new();
    let add_norm = |s: &mut SynthSt, p: &str, c: usize| {
        s.add_dummy(&format!("{p}.weight"), "F16", &[c]);
        s.add_dummy(&format!("{p}.bias"), "F16", &[c]);
    };
    let add_conv =
        |s: &mut SynthSt, p: &str, co: usize, ci: usize, kt: usize, kh: usize, kw: usize| {
            s.add_dummy(&format!("{p}.weight"), "F16", &[co, ci, kt, kh, kw]);
            s.add_dummy(&format!("{p}.bias"), "F16", &[co]);
        };
    // Real EMA VAE mid-block attention projections are 2D Linear `[co, ci]`.
    let add_linear = |s: &mut SynthSt, p: &str, co: usize, ci: usize| {
        s.add_dummy(&format!("{p}.weight"), "F16", &[co, ci]);
        s.add_dummy(&format!("{p}.bias"), "F16", &[co]);
    };
    let add_resnet = |s: &mut SynthSt, p: &str, ci: usize, co: usize| {
        add_norm(s, &format!("{p}.norm1"), ci);
        add_conv(s, &format!("{p}.conv1"), co, ci, 3, 3, 3);
        add_norm(s, &format!("{p}.norm2"), co);
        add_conv(s, &format!("{p}.conv2"), co, co, 3, 3, 3);
        if ci != co {
            add_conv(s, &format!("{p}.conv_shortcut"), co, ci, 1, 1, 1);
        }
    };
    let add_mid = |s: &mut SynthSt, p: &str, c: usize| {
        add_resnet(s, &format!("{p}.resnets.0"), c, c);
        add_norm(s, &format!("{p}.attentions.0.group_norm"), c);
        for t in ["to_q", "to_k", "to_v"] {
            add_linear(s, &format!("{p}.attentions.0.{t}"), c, c);
        }
        add_linear(s, &format!("{p}.attentions.0.to_out.0"), c, c);
        add_resnet(s, &format!("{p}.resnets.1"), c, c);
    };
    add_conv(&mut s, "encoder.conv_in", 128, 3, 3, 3, 3);
    let mut ci = 128usize;
    for i in 0..4usize {
        let co = ENC[i];
        let bp = format!("encoder.down_blocks.{i}");
        add_resnet(&mut s, &format!("{bp}.resnets.0"), ci, co);
        add_resnet(&mut s, &format!("{bp}.resnets.1"), co, co);
        if i < 3 {
            add_conv(
                &mut s,
                &format!("{bp}.downsamplers.0.conv"),
                co,
                co,
                if i >= 1 { 3 } else { 1 },
                3,
                3,
            );
        }
        ci = co;
    }
    add_mid(&mut s, "encoder.mid_block", 512);
    add_norm(&mut s, "encoder.conv_norm_out", 512);
    add_conv(&mut s, "encoder.conv_out", 32, 512, 3, 3, 3);
    add_conv(&mut s, "decoder.conv_in", 512, 16, 3, 3, 3);
    add_mid(&mut s, "decoder.mid_block", 512);
    let mut ci = 512usize;
    for i in 0..4usize {
        let co = DEC[i];
        let bp = format!("decoder.up_blocks.{i}");
        add_resnet(&mut s, &format!("{bp}.resnets.0"), ci, co);
        add_resnet(&mut s, &format!("{bp}.resnets.1"), co, co);
        add_resnet(&mut s, &format!("{bp}.resnets.2"), co, co);
        if i < 3 {
            let tr = if i < 2 { 2 } else { 1 };
            add_conv(
                &mut s,
                &format!("{bp}.upsamplers.0.upscale_conv"),
                co * 4 * tr,
                co,
                1,
                1,
                1,
            );
            add_conv(&mut s, &format!("{bp}.upsamplers.0.conv"), co, co, 3, 3, 3);
        }
        ci = co;
    }
    add_norm(&mut s, "decoder.conv_norm_out", 128);
    add_conv(&mut s, "decoder.conv_out", 3, 128, 3, 3, 3);
    s
}

#[cfg(unix)]
struct RecordingSeedVr2Backend {
    frames: usize,
    out_w: usize,
    out_h: usize,
    progress_calls: usize,
}

#[cfg(unix)]
impl SeedVr2Backend for RecordingSeedVr2Backend {
    fn check_device(&mut self, prepared: &SeedVr2Prepared) -> std::result::Result<(), String> {
        assert!(prepared.plan.within_budget);
        Ok(())
    }
    fn upscale(
        &mut self,
        prepared: &SeedVr2Prepared,
        io: &mut dyn VideoIo,
    ) -> std::result::Result<(), String> {
        self.frames = prepared.frames;
        self.out_w = prepared.out_w;
        self.out_h = prepared.out_h;
        let in_bytes = prepared.w_in * prepared.h_in * 3;
        let out_bytes = prepared.out_w * prepared.out_h * 3;
        let mut frame_in = vec![0u8; in_bytes];
        for i in 0..prepared.frames {
            io.fetch_frame(i, &mut frame_in)?;
            let frame_out =
                vec![u8::try_from((i * 37 + frame_in[0] as usize) % 256).unwrap(); out_bytes];
            io.emit_frame(i, &frame_out)?;
            io.progress("dit", i + 1, prepared.frames);
            self.progress_calls += 1;
        }
        Ok(())
    }
}

#[cfg(unix)]
#[test]
fn seedvr2_synthetic_real_media_pipeline_preserves_geometry_fps_audio() {
    let ffprobe = real_tool("TELA_FFPROBE", "ffprobe", "ffprobe version");
    let ffmpeg = real_tool("TELA_FFMPEG", "ffmpeg", "ffmpeg version");
    let dir = TestDir::new("seedvr2-media");
    let input = dir.path("in.mp4");
    let status = Command::new(&ffmpeg)
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=16x16:rate=30000/1001",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-t",
            "0.1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
        ])
        .arg(&input)
        .status()
        .unwrap();
    assert!(status.success(), "failed to synthesize input video");
    let info = probe_media(&ffprobe, &input).unwrap();
    assert_eq!((info.width, info.height), (16, 16));
    assert_eq!(info.audio_rate, Some(48000));

    let models = dir.path("models");
    std::fs::create_dir_all(models.join("diffusion_models")).unwrap();
    std::fs::create_dir_all(models.join("vae")).unwrap();
    synth_seedvr2_dit(2, 1, 256, true).write(
        &models
            .join("diffusion_models")
            .join("seedvr2_3b_int8_convrot.safetensors"),
    );
    synth_seedvr2_vae().write(&models.join("vae").join("seedvr2_ema_vae_fp16.safetensors"));

    let out = dir.path("out.mp4");
    let args = argv(&format!(
        "tela render -i {} --upscaler seedvr2:quant=int8:color-fix=off -o {} --models {} --ffmpeg {} --ffprobe {}",
        input.display(),
        out.display(),
        models.display(),
        ffmpeg.display(),
        ffprobe.display()
    ));
    let job = parse(&args).unwrap();
    assert!(job.seedvr2.is_some());
    let mut backend = RecordingSeedVr2Backend {
        frames: 0,
        out_w: 0,
        out_h: 0,
        progress_calls: 0,
    };
    run_job_seedvr2(&job, &mut backend).unwrap();
    assert_eq!((backend.out_w, backend.out_h), (32, 32));
    assert!(backend.frames >= 2);
    assert_eq!(backend.progress_calls, backend.frames);
    assert!(out.is_file());
    assert!(no_temp_entries(&dir.0));

    // Probe the encoded output: x2 geometry, source rational FPS, same frame count, AAC audio.
    let out_info = probe_media(&ffprobe, &out).unwrap();
    assert_eq!((out_info.width, out_info.height), (32, 32));
    assert_eq!(out_info.fps_arg(), "30000/1001");
    assert_eq!(out_info.audio_rate, Some(48000));
    // Count decoded frames through rawvideo to verify frame count preservation.
    let raw_out = dir.path("out.rgb");
    let status = Command::new(&ffmpeg)
        .args(["-v", "error", "-y", "-i"])
        .arg(&out)
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24"])
        .arg(&raw_out)
        .status()
        .unwrap();
    assert!(status.success());
    let out_frames = std::fs::metadata(&raw_out).unwrap().len() as usize / (32 * 32 * 3);
    assert_eq!(out_frames, backend.frames);
}

#[cfg(unix)]
#[test]
fn seedvr2_run_preflight_rejects_missing_checkpoint_and_bad_specs() {
    let dir = TestDir::new("seedvr2-preflight");
    let input = dir.path("clip.mp4");
    std::fs::write(&input, b"x").unwrap();
    let out = dir.path("out.mp4");
    let models = dir.path("empty-models");
    std::fs::create_dir_all(&models).unwrap();
    let json = r#"{"format":{"format_name":"mov,mp4"},"streams":[{"codec_type":"video","width":4,"height":3,"r_frame_rate":"24/1"}]}"#;
    let plog = dir.path("probe.log");
    let flog = dir.path("ffmpeg.log");
    let ffprobe = fake_ffprobe(&dir, &plog, json, false);
    let ffmpeg = fake_ffmpeg(&dir, "ffmpeg.sh", &flog, 36, false, false);
    let err = run(&argv(&format!(
        "tela render -i {} --upscaler seedvr2 -o {} --models {} --ffmpeg {} --ffprobe {}",
        input.display(),
        out.display(),
        models.display(),
        ffmpeg.display(),
        ffprobe.display()
    )))
    .unwrap_err()
    .to_string();
    assert!(err.contains("checkpoint not found"), "{err}");
    assert!(!plog.exists() && !flog.exists());
    assert!(!out.exists());

    let err = parse(&argv(&format!(
        "tela render -i {} --upscaler seedvr2-7b -o {}",
        input.display(),
        out.display()
    )))
    .unwrap_err()
    .to_string();
    assert!(err.contains("7B") && err.contains("not supported"), "{err}");

    let junk = dir.path("seedvr2_junk.safetensors");
    std::fs::write(&junk, b"not a safetensors file").unwrap();
    let err = run(&argv(&format!(
        "tela render -i {} --upscaler {}:quant=bf16 -o {} --ffmpeg {} --ffprobe {}",
        input.display(),
        junk.display(),
        out.display(),
        ffmpeg.display(),
        ffprobe.display()
    )))
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("failed to open checkpoint") || err.contains("safetensors"),
        "{err}"
    );
    assert!(!plog.exists() && !flog.exists());
    assert!(!out.exists());
}

// ---------------------------------------------------------------------------
// SeedVR2 3B still-image CLI contracts, codecs and synthetic end-to-end.
// ---------------------------------------------------------------------------

fn still_pattern_rgb(w: u32, h: u32) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = ((x * 11 + y * 5) % 256) as u8;
            let g = ((x * 3 + y * 17 + 40) % 256) as u8;
            let b = ((x * 7 + y * 2 + 90) % 256) as u8;
            rgb.extend_from_slice(&[r, g, b]);
        }
    }
    rgb
}

fn encode_still_bytes(format: StillImageFormat, rgb: &[u8], w: u32, h: u32) -> Vec<u8> {
    let mut bytes = Vec::new();
    encode_still_image(&mut bytes, format, rgb, w, h).unwrap();
    bytes
}

fn decode_still_bytes(format: StillImageFormat, bytes: &[u8]) -> image::RgbImage {
    let fmt = match format {
        StillImageFormat::Png => image::ImageFormat::Png,
        StillImageFormat::Jpeg => image::ImageFormat::Jpeg,
        StillImageFormat::Webp => image::ImageFormat::WebP,
    };
    image::load_from_memory_with_format(bytes, fmt)
        .unwrap()
        .to_rgb8()
}

#[test]
fn still_image_parse_options_conflicts_and_format_matrix() {
    let job = parse(&argv(
        "tela render -i face.png --upscaler seedvr2-3b -o face_2x.png",
    ))
    .unwrap();
    assert!(job.image);
    let sv = job.seedvr2.as_ref().expect("seedvr2 still-image job");
    assert_eq!(sv.checkpoint, "seedvr2");
    assert_eq!(sv.scale, 2.0);
    assert_eq!(
        sv.color_fix,
        tela_core::video_upscale::seedvr2::ColorFixKind::Lab
    );
    assert_eq!(job.out, PathBuf::from("face_2x.png"));

    let job = parse(&argv(
        "tela render -i face.PNG --upscaler seedvr2:x2:quant=int8:color-fix=wavelet:tile=128:tile-overlap=16:noise=0.5:batch=5:overlap=3:vae=custom.safetensors:seed=42 --models /m --device 1 --vram-budget 12gb --ram-budget 8gb --ffmpeg /f --ffprobe /p -o out.JPEG",
    ))
    .unwrap();
    assert!(job.image);
    let sv = job.seedvr2.as_ref().unwrap();
    assert_eq!(sv.scale, 2.0);
    assert_eq!(
        sv.quant,
        Some(tela_core::video_upscale::seedvr2::WeightFormat::Int8)
    );
    assert_eq!(
        sv.color_fix,
        tela_core::video_upscale::seedvr2::ColorFixKind::Wavelet
    );
    assert_eq!(sv.tile_size, 128);
    assert_eq!(sv.tile_overlap, 16);
    assert!((sv.noise_scale - 0.5).abs() < 1e-6);
    assert_eq!(sv.batch_frames, 5);
    assert_eq!(sv.temporal_overlap, 3);
    assert_eq!(sv.vae.as_deref(), Some("custom.safetensors"));
    assert_eq!(sv.seed, Some(42));
    assert_eq!(job.device, 1);
    assert_eq!(job.vram_budget, Some(12u64 << 30));
    // ffmpeg/ffprobe are accepted and ignored for still images.
    assert_eq!(job.ffmpeg, PathBuf::from("/f"));
    assert_eq!(job.ffprobe, PathBuf::from("/p"));
    assert_eq!(job.out, PathBuf::from("out.JPEG"));

    let job = parse(&argv(
        "tela render -i face.jpeg --upscaler seedvr2:color-fix=off --seed 17 -o out.webp",
    ))
    .unwrap();
    let sv = job.seedvr2.as_ref().unwrap();
    assert_eq!(
        sv.color_fix,
        tela_core::video_upscale::seedvr2::ColorFixKind::Off
    );
    assert_eq!(sv.seed, Some(17));

    // Extension matrix: supported inputs may be paired with any supported output.
    for input in ["face.png", "face.jpg", "face.jpeg", "face.webp", "FACE.PNG"] {
        for output in ["out.png", "out.jpg", "out.jpeg", "out.webp", "OUT.WEBP"] {
            let line = format!("tela render -i {input} --upscaler seedvr2 -o {output}");
            let job = parse(&argv(&line)).unwrap_or_else(|e| panic!("{line}: {e}"));
            assert!(job.image, "{line}");
        }
    }

    for (line, needle) in [
        (
            "tela render -i face.bmp --upscaler seedvr2 -o out.png",
            "image format",
        ),
        (
            "tela render -i face.tif --upscaler seedvr2 -o out.png",
            "not supported",
        ),
        (
            "tela render -i face.gif --upscaler seedvr2 -o out.png",
            "not supported",
        ),
        (
            "tela render -i face.png --upscaler seedvr2 -o out.bmp",
            "image upscaling output must be",
        ),
        (
            "tela render -i face.png --upscaler seedvr2 -o out.mp4",
            "image upscaling output must be",
        ),
        (
            "tela render -i face.png --upscaler seedvr2 -o out.txt",
            "image upscaling output must be",
        ),
        (
            "tela render -i face.png --upscaler relayvsr -o out.mp4",
            "image upscaling output must be",
        ),
        (
            "tela render -i clip.mp4 --upscaler seedvr2 -o out.png",
            ".mp4",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr -o out.png",
            ".mp4",
        ),
        (
            "tela render -i face.png --upscaler seedvr2 --crf 18 -o out.png",
            "--crf",
        ),
        (
            "tela render -i face.png --upscaler seedvr2 --pix-fmt yuv444p -o out.png",
            "--pix-fmt",
        ),
        (
            "tela render -i face.png --upscaler seedvr2 --frames 2 -o out.png",
            "--frames",
        ),
        (
            "tela render -i face.png --upscaler seedvr2 --audio none -o out.png",
            "--audio",
        ),
        (
            "tela render -i face.png --upscaler seedvr2 --prompt cat -o out.png",
            "--prompt",
        ),
        (
            "tela render -i face.png --upscaler seedvr2 --checkpoint x.safetensors -o out.png",
            "--checkpoint",
        ),
        (
            "tela render -i face.png --upscaler seedvr2 --latent-upscaler m.safetensors -o out.png",
            "latent-upscaler",
        ),
        (
            "tela render -i face.png --upscaler seedvr2-7b -o out.png",
            "7B",
        ),
        (
            "tela render -i face.png --upscaler seedvr2:x4 -o out.png",
            "x2",
        ),
        (
            "tela render -i face.png --upscaler seedvr2:unknown=1 -o out.png",
            "unsupported SeedVR2 modifier",
        ),
        (
            "tela render -i face.png --upscaler seedvr2:seed=1 --seed 2 -o out.png",
            "seed",
        ),
        (
            "tela render -i face.png --upscaler seedvr2:vae=a --vae b -o out.png",
            "EMA VAE",
        ),
        ("tela render -i face.png --upscaler seedvr2", "-o"),
        ("tela render -i face.png -o out.png", "--upscaler"),
    ] {
        let err = parse(&argv(line)).unwrap_err().to_string();
        assert!(err.contains(needle), "{line}: {err}");
    }

    // Real-format sniffing: magic bytes win over an unusual extension.
    let dir = TestDir::new("still-sniff");
    let rgb = still_pattern_rgb(4, 3);
    let png = encode_still_bytes(StillImageFormat::Png, &rgb, 4, 3);
    let png_named_bin = dir.path("photo.bin");
    std::fs::write(&png_named_bin, &png).unwrap();
    let job = parse(&argv(&format!(
        "tela render -i {} --upscaler seedvr2 -o {}",
        png_named_bin.display(),
        dir.path("out.png").display()
    )))
    .unwrap();
    assert!(job.image);
    let err = parse(&argv(&format!(
        "tela render -i {} --upscaler seedvr2 -o {}",
        png_named_bin.display(),
        dir.path("out.mp4").display()
    )))
    .unwrap_err()
    .to_string();
    assert!(err.contains("image upscaling output must be"), "{err}");

    let jpeg_named_png = dir.path("really_jpeg.png");
    std::fs::write(
        &jpeg_named_png,
        encode_still_bytes(StillImageFormat::Jpeg, &rgb, 4, 3),
    )
    .unwrap();
    let decoded = decode_still_image(&jpeg_named_png).unwrap();
    assert_eq!((decoded.width, decoded.height), (4, 3));
    assert_eq!(decoded.rgb.len(), 4 * 3 * 3);
    // A real video-extension file that is actually PNG is still recognized as an image.
    let png_named_mp4 = dir.path("picture.mp4");
    std::fs::write(&png_named_mp4, &png).unwrap();
    let job = parse(&argv(&format!(
        "tela render -i {} --upscaler seedvr2 -o {}",
        png_named_mp4.display(),
        dir.path("out.png").display()
    )))
    .unwrap();
    assert!(job.image);
}

#[test]
fn relayvsr_still_image_parse_options_conflicts_and_formats() {
    use tela_core::video_upscale::relayvsr::QuantRequest;

    // Default x2 still-image job routed through the shared standalone CLI.
    let job = parse(&argv(
        "tela render -i face.png --upscaler relayvsr -o face_2x.png",
    ))
    .unwrap();
    assert!(job.image);
    assert!(job.seedvr2.is_none());
    assert_eq!(job.relay.checkpoint, "relayvsr");
    assert_eq!(job.relay.scale, None);
    assert_eq!(job.relay.detail, 1.0);
    assert_eq!(job.relay.interval, 15);
    assert_eq!(job.relay.quant, QuantRequest::Auto);
    assert_eq!(job.out, PathBuf::from("face_2x.png"));

    // Aliases, explicit weight filenames and paths.
    for (spec, want_checkpoint, want_scale, explicit) in [
        ("relayvsr-x2", "relayvsr-x2", None, false),
        ("relayvsr_x2", "relayvsr_x2", None, false),
        ("relayvsr-x4", "relayvsr-x4", Some(4), false),
        ("relayvsr_x4", "relayvsr_x4", Some(4), false),
        (
            "relayvsr_x2_lightx2v_int8_convrot.safetensors",
            "relayvsr_x2_lightx2v_int8_convrot.safetensors",
            None,
            true,
        ),
        (
            "relayvsr_x4_lightx2v_bf16.safetensors:x4",
            "relayvsr_x4_lightx2v_bf16.safetensors",
            Some(4),
            true,
        ),
        (
            "/models/relayvsr_x2.safetensors:detail=0.5",
            "/models/relayvsr_x2.safetensors",
            None,
            true,
        ),
    ] {
        let line = format!("tela render -i face.png --upscaler {spec} -o out.png");
        let job = parse(&argv(&line)).unwrap_or_else(|e| panic!("{line}: {e}"));
        assert!(job.image, "{line}");
        assert!(job.seedvr2.is_none(), "{line}");
        assert_eq!(job.relay.checkpoint, want_checkpoint, "{spec}");
        assert_eq!(job.relay.scale, want_scale, "{spec}");
        assert_eq!(job.relay.explicit_model, explicit, "{spec}");
        assert!(
            (job.relay.detail - expect_detail(spec)).abs() < 1e-6,
            "{spec}"
        );
    }

    // All RelayVSR modifiers parsed on the image path, plus CLI overrides.
    let job = parse(&argv(
        "tela render -i face.png --upscaler relayvsr-x4:detail=0.25:interval=7:quant=bf16:vae=custom.safetensors:seed=42 --models /m --device 1 --vram-budget 12gb --ram-budget 8gb --ffmpeg /f --ffprobe /p -o out.JPEG",
    ))
    .unwrap();
    assert!(job.image);
    assert_eq!(job.relay.checkpoint, "relayvsr-x4");
    assert_eq!(job.relay.scale, Some(4));
    assert!((job.relay.detail - 0.25).abs() < 1e-6);
    assert_eq!(job.relay.interval, 7);
    assert_eq!(job.relay.quant, QuantRequest::Bf16);
    assert_eq!(job.relay.vae.as_deref(), Some("custom.safetensors"));
    assert_eq!(job.relay.seed, Some(42));
    assert_eq!(job.models, vec![PathBuf::from("/m")]);
    assert_eq!(job.device, 1);
    assert_eq!(job.vram_budget, Some(12u64 << 30));
    assert!(job.vae_override.is_none());
    // ffmpeg/ffprobe are accepted and ignored for still images.
    assert_eq!(job.ffmpeg, PathBuf::from("/f"));
    assert_eq!(job.ffprobe, PathBuf::from("/p"));
    assert_eq!(job.out, PathBuf::from("out.JPEG"));

    for (spec, want) in [
        ("relayvsr:quant=auto", QuantRequest::Auto),
        ("relayvsr:quant=int8", QuantRequest::Int8),
        ("relayvsr:quant=bf16", QuantRequest::Bf16),
        ("relayvsr:quant=fp16", QuantRequest::Bf16),
        ("relayvsr:x2:interval=1:detail=0", QuantRequest::Auto),
        ("relayvsr:x4:detail=1:interval=99", QuantRequest::Auto),
    ] {
        let line = format!("tela render -i face.png --upscaler {spec} -o out.png");
        let job = parse(&argv(&line)).unwrap_or_else(|e| panic!("{line}: {e}"));
        assert_eq!(job.relay.quant, want, "{spec}");
    }
    let job = parse(&argv(
        "tela render -i face.jpg --upscaler relayvsr --seed 17 -o out.webp",
    ))
    .unwrap();
    assert_eq!(job.relay.seed, Some(17));
    let job = parse(&argv(
        "tela render -i face.jpg --upscaler relayvsr --vae custom.safetensors -o out.webp",
    ))
    .unwrap();
    assert_eq!(job.vae_override, Some(PathBuf::from("custom.safetensors")));
    let job = parse(&argv(
        "tela render --input face.webp --upscaler relayvsr --vae custom.safetensors -o out.png",
    ))
    .unwrap();
    assert!(job.image);
    assert_eq!(job.vae_override, Some(PathBuf::from("custom.safetensors")));

    // Extension matrix: any supported image input with any supported output.
    for input in ["face.png", "face.jpg", "face.jpeg", "face.webp", "FACE.PNG"] {
        for output in ["out.png", "out.jpg", "out.jpeg", "out.webp", "OUT.WEBP"] {
            for spec in ["relayvsr", "relayvsr-x2", "relayvsr-x4"] {
                let line = format!("tela render -i {input} --upscaler {spec} -o {output}");
                let job = parse(&argv(&line)).unwrap_or_else(|e| panic!("{line}: {e}"));
                assert!(job.image, "{line}");
                assert!(job.seedvr2.is_none(), "{line}");
            }
        }
    }

    for (line, needle) in [
        (
            "tela render -i face.bmp --upscaler relayvsr -o out.png",
            "image format",
        ),
        (
            "tela render -i face.tif --upscaler relayvsr -o out.png",
            "not supported",
        ),
        (
            "tela render -i face.png --upscaler relayvsr -o out.bmp",
            "image upscaling output must be",
        ),
        (
            "tela render -i face.png --upscaler relayvsr -o out.mp4",
            "image upscaling output must be",
        ),
        (
            "tela render -i face.png --upscaler relayvsr -o out.txt",
            "image upscaling output must be",
        ),
        (
            "tela render -i clip.mp4 --upscaler relayvsr -o out.png",
            ".mp4",
        ),
        (
            "tela render -i face.png --upscaler relayvsr --crf 18 -o out.png",
            "--crf",
        ),
        (
            "tela render -i face.png --upscaler relayvsr --pix-fmt yuv444p -o out.png",
            "--pix-fmt",
        ),
        (
            "tela render -i face.png --upscaler relayvsr --frames 2 -o out.png",
            "--frames",
        ),
        (
            "tela render -i face.png --upscaler relayvsr --audio none -o out.png",
            "--audio",
        ),
        (
            "tela render -i face.png --upscaler relayvsr --prompt cat -o out.png",
            "--prompt",
        ),
        (
            "tela render -i face.png --upscaler relayvsr --checkpoint x.safetensors -o out.png",
            "--checkpoint",
        ),
        (
            "tela render -i face.png --upscaler relayvsr --latent-upscaler m.safetensors -o out.png",
            "latent-upscaler",
        ),
        (
            "tela render -i face.png --upscaler relayvsr --canvas clip.mp4 -o out.png",
            "--canvas",
        ),
        (
            "tela render -i face.png --upscaler relayvsr --surprise 1 -o out.png",
            "unsupported",
        ),
        (
            "tela render -i face.png --upscaler relayvsr-x1 -o out.png",
            "x1 is not supported",
        ),
        (
            "tela render -i face.png --upscaler relayvsr:x3 -o out.png",
            "x3 is not supported",
        ),
        (
            "tela render -i face.png --upscaler relayvsr:detail=1.5 -o out.png",
            "detail",
        ),
        (
            "tela render -i face.png --upscaler relayvsr:interval=0 -o out.png",
            "interval",
        ),
        (
            "tela render -i face.png --upscaler relayvsr:quant=fp8 -o out.png",
            "quant",
        ),
        (
            "tela render -i face.png --upscaler relayvsr:color-fix=lab -o out.png",
            "unsupported RelayVSR modifier",
        ),
        (
            "tela render -i face.png --upscaler relayvsr:unknown=1 -o out.png",
            "unsupported RelayVSR modifier",
        ),
        (
            "tela render -i face.png --upscaler relayvsr:seed=1 --seed 2 -o out.png",
            "seed",
        ),
        (
            "tela render -i face.png --upscaler relayvsr:vae=a --vae b -o out.png",
            "Flash VAE",
        ),
        (
            "tela render -i face.png --upscaler relayvsr --upscaler relayvsr -o out.png",
            "duplicate",
        ),
        (
            "tela render -i face.png -i other.png --upscaler relayvsr -o out.png",
            "multiple input",
        ),
        ("tela render -i face.png --upscaler relayvsr", "-o"),
        ("tela render -i face.png -o out.png", "--upscaler"),
    ] {
        let err = parse(&argv(line)).unwrap_err().to_string();
        assert!(err.contains(needle), "{line}: {err}");
    }

    // Real-format sniffing applies to the RelayVSR still-image path too.
    let dir = TestDir::new("relay-still-sniff");
    let rgb = still_pattern_rgb(4, 3);
    let png = encode_still_bytes(StillImageFormat::Png, &rgb, 4, 3);
    let png_named_bin = dir.path("photo.bin");
    std::fs::write(&png_named_bin, &png).unwrap();
    let job = parse(&argv(&format!(
        "tela render -i {} --upscaler relayvsr -o {}",
        png_named_bin.display(),
        dir.path("out.png").display()
    )))
    .unwrap();
    assert!(job.image);
    assert!(job.seedvr2.is_none());
    let err = parse(&argv(&format!(
        "tela render -i {} --upscaler relayvsr -o {}",
        png_named_bin.display(),
        dir.path("out.mp4").display()
    )))
    .unwrap_err()
    .to_string();
    assert!(err.contains("image upscaling output must be"), "{err}");
}

fn expect_detail(spec: &str) -> f32 {
    spec.split(':')
        .skip(1)
        .find_map(|m| m.strip_prefix("detail="))
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(1.0)
}

#[test]
fn still_image_codec_png_jpeg_webp_roundtrip_and_atomic_publish() {
    let (w, h) = (9u32, 7u32);
    let rgb = still_pattern_rgb(w, h);
    for (fmt, ext) in [
        (StillImageFormat::Png, "png"),
        (StillImageFormat::Jpeg, "jpeg"),
        (StillImageFormat::Webp, "webp"),
    ] {
        let bytes = encode_still_bytes(fmt, &rgb, w, h);
        assert!(!bytes.is_empty(), "{ext} encoded empty");
        let decoded = decode_still_bytes(fmt, &bytes);
        assert_eq!(decoded.dimensions(), (w, h), "{ext} dims");
        let got = decoded.into_raw();
        if fmt == StillImageFormat::Jpeg {
            let mut max_diff = 0i32;
            let mut sum_diff = 0i64;
            for (a, b) in got.iter().zip(rgb.iter()) {
                let d = (*a as i32 - *b as i32).abs();
                max_diff = max_diff.max(d);
                sum_diff += d as i64;
            }
            let mean = sum_diff as f64 / rgb.len() as f64;
            assert!(max_diff <= 48, "jpeg max channel diff {max_diff}");
            assert!(mean <= 8.0, "jpeg mean channel diff {mean}");
        } else {
            assert_eq!(got, rgb, "{ext} must be pixel-exact (lossless)");
        }
    }
    // Extension mapping for all accepted spellings; unknown formats are rejected.
    for (ext, want) in [
        ("png", StillImageFormat::Png),
        ("PNG", StillImageFormat::Png),
        ("jpg", StillImageFormat::Jpeg),
        ("JPG", StillImageFormat::Jpeg),
        ("jpeg", StillImageFormat::Jpeg),
        ("JpEg", StillImageFormat::Jpeg),
        ("webp", StillImageFormat::Webp),
        ("WEBP", StillImageFormat::Webp),
    ] {
        assert_eq!(StillImageFormat::from_extension(ext), Some(want), "{ext}");
    }
    for bad in ["bmp", "gif", "tif", "tiff", "mp4", ""] {
        assert_eq!(StillImageFormat::from_extension(bad), None, "{bad}");
    }
    // Buffer length validation is readable.
    let err = encode_still_image(
        &mut Vec::new(),
        StillImageFormat::Png,
        &rgb[..rgb.len() - 1],
        w,
        h,
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("image buffer length"), "{err}");

    // Atomic publish: success leaves no temp entries; existing target is
    // never overwritten; failures clean up temporary files.
    let dir = TestDir::new("still-atomic");
    let out = dir.path("face_2x.png");
    write_still_image_atomic(&out, StillImageFormat::Png, &rgb, w, h).unwrap();
    assert!(no_temp_entries(&dir.0));
    let decoded = decode_still_image(&out).unwrap();
    assert_eq!((decoded.width, decoded.height), (w, h));
    assert_eq!(decoded.rgb, rgb);

    let existing = dir.path("exists.webp");
    std::fs::write(&existing, b"keep-me").unwrap();
    let err = write_still_image_atomic(&existing, StillImageFormat::Webp, &rgb, w, h)
        .unwrap_err()
        .to_string();
    assert!(err.contains("publish") || err.contains("exists"), "{err}");
    assert_eq!(std::fs::read(&existing).unwrap(), b"keep-me");
    assert!(no_temp_entries(&dir.0));

    let failed = dir.path("failed.jpg");
    let err =
        write_still_image_atomic(&failed, StillImageFormat::Jpeg, &rgb[..rgb.len() - 1], w, h)
            .unwrap_err()
            .to_string();
    assert!(err.contains("image buffer length"), "{err}");
    assert!(!failed.exists());
    assert!(no_temp_entries(&dir.0));
}

#[cfg(unix)]
struct StillRecordingBackend {
    observed: usize,
    w_in: usize,
    h_in: usize,
    out_w: usize,
    out_h: usize,
    fetched: Vec<u8>,
    emitted: Option<Vec<u8>>,
}

#[cfg(unix)]
impl SeedVr2Backend for StillRecordingBackend {
    fn check_device(&mut self, prepared: &SeedVr2Prepared) -> std::result::Result<(), String> {
        assert!(prepared.plan.within_budget);
        Ok(())
    }
    fn upscale(
        &mut self,
        prepared: &SeedVr2Prepared,
        io: &mut dyn VideoIo,
    ) -> std::result::Result<(), String> {
        self.observed += 1;
        self.w_in = prepared.w_in;
        self.h_in = prepared.h_in;
        self.out_w = prepared.out_w;
        self.out_h = prepared.out_h;
        assert_eq!(prepared.frames, 1);
        let mut frame = vec![0u8; prepared.w_in * prepared.h_in * 3];
        io.fetch_frame(0, &mut frame)?;
        self.fetched = frame.clone();
        let mut out = vec![0u8; prepared.out_w * prepared.out_h * 3];
        for y in 0..prepared.out_h {
            for x in 0..prepared.out_w {
                let sx = x / 2;
                let sy = y / 2;
                let s = (sy * prepared.w_in + sx) * 3;
                let d = (y * prepared.out_w + x) * 3;
                out[d..d + 3].copy_from_slice(&frame[s..s + 3]);
            }
        }
        io.emit_frame(0, &out)?;
        io.progress("sample", 1, 1);
        self.emitted = Some(out);
        Ok(())
    }
}

#[cfg(unix)]
fn nearest_2x(rgb: &[u8], w: usize, h: usize) -> Vec<u8> {
    let ow = w * 2;
    let oh = h * 2;
    let mut out = vec![0u8; ow * oh * 3];
    for y in 0..oh {
        for x in 0..ow {
            let s = ((y / 2) * w + (x / 2)) * 3;
            let d = (y * ow + x) * 3;
            out[d..d + 3].copy_from_slice(&rgb[s..s + 3]);
        }
    }
    out
}

#[cfg(unix)]
#[test]
fn still_image_synthetic_models_end_to_end_png_jpeg_webp() {
    let dir = TestDir::new("seedvr2-image-e2e");
    let models = dir.path("models");
    std::fs::create_dir_all(models.join("diffusion_models")).unwrap();
    std::fs::create_dir_all(models.join("vae")).unwrap();
    synth_seedvr2_dit(2, 1, 256, true).write(
        &models
            .join("diffusion_models")
            .join("seedvr2_3b_int8_convrot.safetensors"),
    );
    synth_seedvr2_vae().write(&models.join("vae").join("seedvr2_ema_vae_fp16.safetensors"));
    let plog = dir.path("ffprobe.log");
    let flog = dir.path("ffmpeg.log");
    let ffprobe = fake_ffprobe(&dir, &plog, "{}", false);
    let ffmpeg = fake_ffmpeg(&dir, "ffmpeg-should-not-run.sh", &flog, 0, false, false);

    // Odd, non-16-multiple input exercises x2 target plus VAE pad/crop geometry.
    let (w, h) = (17u32, 13u32);
    let rgb = still_pattern_rgb(w, h);
    for (in_fmt, in_ext) in [
        (StillImageFormat::Png, "png"),
        (StillImageFormat::Jpeg, "jpg"),
        (StillImageFormat::Jpeg, "jpeg"),
        (StillImageFormat::Webp, "webp"),
    ] {
        let input = dir.path(&format!("face.{in_ext}"));
        std::fs::write(&input, encode_still_bytes(in_fmt, &rgb, w, h)).unwrap();
        let expected_input = decode_still_bytes(in_fmt, &std::fs::read(&input).unwrap()).into_raw();
        let expected_out = nearest_2x(&expected_input, w as usize, h as usize);
        for (out_fmt, out_ext) in [
            (StillImageFormat::Png, "png"),
            (StillImageFormat::Jpeg, "jpg"),
            (StillImageFormat::Jpeg, "jpeg"),
            (StillImageFormat::Webp, "webp"),
        ] {
            let out = dir.path(&format!("out_{in_ext}_to_{out_ext}.{out_ext}"));
            let args = argv(&format!(
                "tela render -i {} --upscaler seedvr2:quant=int8:color-fix=off -o {} --models {} --ffmpeg {} --ffprobe {}",
                input.display(),
                out.display(),
                models.display(),
                ffmpeg.display(),
                ffprobe.display()
            ));
            let job = parse(&args).unwrap();
            assert!(job.image);
            let mut backend = StillRecordingBackend {
                observed: 0,
                w_in: 0,
                h_in: 0,
                out_w: 0,
                out_h: 0,
                fetched: Vec::new(),
                emitted: None,
            };
            run_job_seedvr2_image(&job, &mut backend).unwrap_or_else(|e| {
                panic!("{in_ext}->{out_ext}: {e}");
            });
            assert_eq!(backend.observed, 1);
            assert_eq!((backend.w_in, backend.h_in), (w as usize, h as usize));
            assert_eq!((backend.out_w, backend.out_h), (34, 26));
            assert_eq!(backend.fetched, expected_input, "{in_ext} decode mismatch");
            let expected_emitted = backend.emitted.as_ref().unwrap();
            assert_eq!(expected_emitted, &expected_out);
            assert!(out.is_file(), "{in_ext}->{out_ext} output missing");
            let decoded = decode_still_image(&out).unwrap();
            assert_eq!((decoded.width, decoded.height), (34, 26));
            if out_fmt == StillImageFormat::Jpeg {
                let mut sum = 0i64;
                for (a, b) in decoded.rgb.iter().zip(expected_out.iter()) {
                    sum += (*a as i32 - *b as i32).abs() as i64;
                }
                let mean = sum as f64 / expected_out.len() as f64;
                assert!(mean <= 10.0, "{in_ext}->{out_ext} jpeg mean diff {mean}");
            } else {
                assert_eq!(
                    decoded.rgb, expected_out,
                    "{in_ext}->{out_ext} lossless pixels"
                );
            }
            assert!(no_temp_entries(&dir.0));
        }
    }
    // The still-image path never invokes ffmpeg/ffprobe.
    assert!(!plog.exists(), "ffprobe must not run for still images");
    assert!(!flog.exists(), "ffmpeg must not run for still images");
}

#[cfg(unix)]
#[test]
fn still_image_run_preflight_rejects_bad_paths_images_and_models() {
    let dir = TestDir::new("seedvr2-image-preflight");
    let models = dir.path("models");
    std::fs::create_dir_all(models.join("diffusion_models")).unwrap();
    std::fs::create_dir_all(models.join("vae")).unwrap();
    synth_seedvr2_dit(2, 1, 256, true).write(
        &models
            .join("diffusion_models")
            .join("seedvr2_3b_int8_convrot.safetensors"),
    );
    synth_seedvr2_vae().write(&models.join("vae").join("seedvr2_ema_vae_fp16.safetensors"));
    let plog = dir.path("probe.log");
    let flog = dir.path("ffmpeg.log");
    let ffprobe = fake_ffprobe(&dir, &plog, "{}", false);
    let ffmpeg = fake_ffmpeg(&dir, "ffmpeg.sh", &flog, 0, false, false);
    let w = 8u32;
    let h = 8u32;
    let input = dir.path("face.png");
    std::fs::write(
        &input,
        encode_still_bytes(StillImageFormat::Png, &still_pattern_rgb(w, h), w, h),
    )
    .unwrap();
    let out = dir.path("out.png");

    let run_line = |line: &str| -> Result<()> {
        let job = parse(&argv(line))?;
        let mut backend = StillRecordingBackend {
            observed: 0,
            w_in: 0,
            h_in: 0,
            out_w: 0,
            out_h: 0,
            fetched: Vec::new(),
            emitted: None,
        };
        run_job_seedvr2_image(&job, &mut backend)
    };
    let base = |extra: &str| {
        format!(
            "tela render -i {} --upscaler seedvr2:quant=int8 -o {} --models {} --ffmpeg {} --ffprobe {} {}",
            input.display(),
            out.display(),
            models.display(),
            ffmpeg.display(),
            ffprobe.display(),
            extra
        )
    };

    // Missing checkpoint root fails before decoding or device work.
    let err = run_line(&format!(
        "tela render -i {} --upscaler seedvr2 -o {} --models {} --ffmpeg {} --ffprobe {}",
        input.display(),
        out.display(),
        dir.path("empty-models").display(),
        ffmpeg.display(),
        ffprobe.display()
    ))
    .unwrap_err()
    .to_string();
    assert!(err.contains("checkpoint not found"), "{err}");
    assert!(!out.exists());

    // Existing output is never overwritten.
    std::fs::write(&out, b"keep").unwrap();
    let err = run_line(&base("")).unwrap_err().to_string();
    assert!(err.contains("already exists"), "{err}");
    assert_eq!(std::fs::read(&out).unwrap(), b"keep");
    std::fs::remove_file(&out).unwrap();

    // Output directory must exist.
    let missing_parent = dir.path("nope/out.png");
    let err = run_line(&format!(
        "tela render -i {} --upscaler seedvr2:quant=int8 -o {} --models {} --ffmpeg {} --ffprobe {}",
        input.display(),
        missing_parent.display(),
        models.display(),
        ffmpeg.display(),
        ffprobe.display()
    ))
    .unwrap_err()
    .to_string();
    assert!(err.contains("output directory"), "{err}");

    // Same path as the input is rejected and input content is untouched.
    let before = std::fs::read(&input).unwrap();
    let err = run_line(&format!(
        "tela render -i {} --upscaler seedvr2:quant=int8 -o {} --models {} --ffmpeg {} --ffprobe {}",
        input.display(),
        input.display(),
        models.display(),
        ffmpeg.display(),
        ffprobe.display()
    ))
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("already exists") || err.contains("differ"),
        "{err}"
    );
    assert_eq!(std::fs::read(&input).unwrap(), before);

    // Missing image input.
    let err = run_line(&format!(
        "tela render -i {} --upscaler seedvr2:quant=int8 -o {} --models {} --ffmpeg {} --ffprobe {}",
        dir.path("missing.png").display(),
        out.display(),
        models.display(),
        ffmpeg.display(),
        ffprobe.display()
    ))
    .unwrap_err()
    .to_string();
    assert!(err.contains("input image not found"), "{err}");

    // Corrupt / wrong-format image content errors readably without producing output.
    let bad = dir.path("bad.png");
    std::fs::write(&bad, b"not an image at all").unwrap();
    let err = run_line(&format!(
        "tela render -i {} --upscaler seedvr2:quant=int8 -o {} --models {} --ffmpeg {} --ffprobe {}",
        bad.display(),
        out.display(),
        models.display(),
        ffmpeg.display(),
        ffprobe.display()
    ))
    .unwrap_err()
    .to_string();
    assert!(err.contains("unsupported image format"), "{err}");
    assert!(!out.exists());

    // A .png that is really JPEG is decoded by magic bytes and succeeds.
    let jpeg_bytes = encode_still_bytes(StillImageFormat::Jpeg, &still_pattern_rgb(w, h), w, h);
    let mislabeled = dir.path("mislabeled.png");
    std::fs::write(&mislabeled, &jpeg_bytes).unwrap();
    let out_mislabeled = dir.path("out_mislabeled.png");
    let mut backend = StillRecordingBackend {
        observed: 0,
        w_in: 0,
        h_in: 0,
        out_w: 0,
        out_h: 0,
        fetched: Vec::new(),
        emitted: None,
    };
    let job = parse(&argv(&format!(
        "tela render -i {} --upscaler seedvr2:quant=int8 -o {} --models {} --ffmpeg {} --ffprobe {}",
        mislabeled.display(),
        out_mislabeled.display(),
        models.display(),
        ffmpeg.display(),
        ffprobe.display()
    )))
    .unwrap();
    run_job_seedvr2_image(&job, &mut backend).unwrap();
    assert_eq!((backend.out_w, backend.out_h), (16, 16));
    assert!(out_mislabeled.is_file());

    // Junk checkpoint file is rejected during preflight.
    let junk = dir.path("seedvr2_junk.safetensors");
    std::fs::write(&junk, b"not a safetensors file").unwrap();
    let out_junk = dir.path("out_junk.png");
    let err = run_line(&format!(
        "tela render -i {} --upscaler {}:quant=int8 -o {} --ffmpeg {} --ffprobe {}",
        input.display(),
        junk.display(),
        out_junk.display(),
        ffmpeg.display(),
        ffprobe.display()
    ))
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("failed to open checkpoint") || err.contains("safetensors"),
        "{err}"
    );
    assert!(!out_junk.exists());
    assert!(!plog.exists() && !flog.exists());
    assert!(no_temp_entries(&dir.0));
}

// ---------------------------------------------------------------------------
// RelayVSR single-frame still-image path (synthetic models + real images).
// ---------------------------------------------------------------------------

#[cfg(unix)]
struct RelayStillBackend {
    expected_scale: usize,
    observed: usize,
    checked_device: usize,
    w_in: usize,
    h_in: usize,
    out_w: usize,
    out_h: usize,
    fetched: Vec<u8>,
    emitted: Option<Vec<u8>>,
    fail_check: bool,
}

#[cfg(unix)]
impl RelayStillBackend {
    fn new(scale: usize) -> Self {
        Self {
            expected_scale: scale,
            observed: 0,
            checked_device: 0,
            w_in: 0,
            h_in: 0,
            out_w: 0,
            out_h: 0,
            fetched: Vec::new(),
            emitted: None,
            fail_check: false,
        }
    }
}

#[cfg(unix)]
impl super::UpscaleBackend for RelayStillBackend {
    fn check_device(&mut self, prepared: &Prepared) -> std::result::Result<(), String> {
        self.checked_device += 1;
        if self.fail_check {
            return Err("simulated insufficient free VRAM for RelayVSR image".into());
        }
        assert_eq!(prepared.frames, 1);
        assert_eq!(prepared.plan.keyframes, 1);
        assert_eq!(prepared.plan.chunk_frames, 1);
        assert!(!prepared.plan.multi_chunk);
        assert_eq!(prepared.keyframes().unwrap(), vec![0]);
        assert_eq!(prepared.out_h, prepared.h_in * self.expected_scale);
        assert_eq!(prepared.out_w, prepared.w_in * self.expected_scale);
        Ok(())
    }
    fn upscale(
        &mut self,
        prepared: &Prepared,
        io: &mut dyn VideoIo,
    ) -> std::result::Result<(), String> {
        self.observed += 1;
        self.w_in = prepared.w_in;
        self.h_in = prepared.h_in;
        self.out_w = prepared.out_w;
        self.out_h = prepared.out_h;
        let mut frame = vec![0u8; prepared.w_in * prepared.h_in * 3];
        io.fetch_frame(0, &mut frame)?;
        if io.fetch_frame(1, &mut frame).is_ok() {
            return Err("still-image backend must not accept a second input frame".into());
        }
        self.fetched = frame.clone();
        let out = nearest_scale(
            &frame,
            prepared.w_in,
            prepared.h_in,
            prepared.out_w,
            prepared.out_h,
        );
        io.emit_frame(0, &out)?;
        if io.emit_frame(1, &out).is_ok() {
            return Err("still-image backend must reject a second output frame".into());
        }
        io.progress("flash", 1, 1);
        self.emitted = Some(out);
        Ok(())
    }
}

#[cfg(unix)]
fn nearest_scale(rgb: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    assert_eq!(ow % w, 0);
    assert_eq!(oh % h, 0);
    let mut out = vec![0u8; ow * oh * 3];
    for y in 0..oh {
        for x in 0..ow {
            let s = ((y * h / oh) * w + (x * w / ow)) * 3;
            let d = (y * ow + x) * 3;
            out[d..d + 3].copy_from_slice(&rgb[s..s + 3]);
        }
    }
    out
}

#[cfg(unix)]
#[test]
fn relayvsr_still_image_synthetic_models_end_to_end_x2_x4() {
    let dir = TestDir::new("relayvsr-image-e2e");
    let (dit2, vae2) = write_tiny_relay_models(&dir);
    let dit4 = dir.path("relayvsr_tiny_x4.safetensors");
    let vae4 = dir.path("relayvsr_tiny_vae_x4.safetensors");
    tiny_relay_dit(4).write(&dit4);
    tiny_relay_flash(4).write(&vae4);
    let plog = dir.path("ffprobe.log");
    let flog = dir.path("ffmpeg.log");
    let ffprobe = fake_ffprobe(&dir, &plog, "{}", false);
    let ffmpeg = fake_ffmpeg(&dir, "ffmpeg-should-not-run.sh", &flog, 0, false, false);

    // Odd, non-16-multiple input exercises latent stride rounding plus the exact
    // single-frame x2/x4 output size (no even-dimension mask like video).
    let (w, h) = (17u32, 13u32);
    let rgb = still_pattern_rgb(w, h);
    for (in_fmt, in_ext) in [
        (StillImageFormat::Png, "png"),
        (StillImageFormat::Jpeg, "jpg"),
        (StillImageFormat::Jpeg, "jpeg"),
        (StillImageFormat::Webp, "webp"),
    ] {
        let input = dir.path(&format!("face.{in_ext}"));
        std::fs::write(&input, encode_still_bytes(in_fmt, &rgb, w, h)).unwrap();
        let expected_input = decode_still_bytes(in_fmt, &std::fs::read(&input).unwrap()).into_raw();
        let expected_out = nearest_scale(&expected_input, w as usize, h as usize, 34, 26);
        for (out_fmt, out_ext) in [
            (StillImageFormat::Png, "png"),
            (StillImageFormat::Jpeg, "jpg"),
            (StillImageFormat::Jpeg, "jpeg"),
            (StillImageFormat::Webp, "webp"),
        ] {
            let out = dir.path(&format!("r_{in_ext}_to_{out_ext}.{out_ext}"));
            let args = argv(&format!(
                "tela render -i {} --upscaler {}:quant=int8:detail=1 --vae {} -o {} --ffmpeg {} --ffprobe {}",
                input.display(),
                dit2.display(),
                vae2.display(),
                out.display(),
                ffmpeg.display(),
                ffprobe.display()
            ));
            let job = parse(&args).unwrap();
            assert!(job.image);
            assert!(job.seedvr2.is_none());
            let mut backend = RelayStillBackend::new(2);
            run_job_relayvsr_image(&job, &mut backend)
                .unwrap_or_else(|e| panic!("relayvsr {in_ext}->{out_ext}: {e}"));
            assert_eq!(backend.checked_device, 1);
            assert_eq!(backend.observed, 1);
            assert_eq!((backend.w_in, backend.h_in), (w as usize, h as usize));
            assert_eq!((backend.out_w, backend.out_h), (34, 26));
            assert_eq!(backend.fetched, expected_input, "{in_ext} decode mismatch");
            assert_eq!(backend.emitted.as_ref().unwrap(), &expected_out);
            let decoded = decode_still_image(&out).unwrap();
            assert_eq!((decoded.width, decoded.height), (34, 26));
            if out_fmt == StillImageFormat::Jpeg {
                let mut sum = 0i64;
                for (a, b) in decoded.rgb.iter().zip(expected_out.iter()) {
                    sum += (*a as i32 - *b as i32).abs() as i64;
                }
                let mean = sum as f64 / expected_out.len() as f64;
                assert!(mean <= 10.0, "{in_ext}->{out_ext} jpeg mean diff {mean}");
            } else {
                assert_eq!(
                    decoded.rgb, expected_out,
                    "{in_ext}->{out_ext} lossless pixels"
                );
            }
            assert!(no_temp_entries(&dir.0));
        }
    }

    // x4 checkpoint via :x4 modifier and :vae= path: exact x4 dimensions.
    for (in_fmt, in_ext, out_fmt, out_ext) in [
        (StillImageFormat::Png, "png", StillImageFormat::Webp, "webp"),
        (StillImageFormat::Jpeg, "jpg", StillImageFormat::Png, "png"),
    ] {
        let input = dir.path(&format!("x4_face.{in_ext}"));
        std::fs::write(&input, encode_still_bytes(in_fmt, &rgb, w, h)).unwrap();
        let expected_input = decode_still_bytes(in_fmt, &std::fs::read(&input).unwrap()).into_raw();
        let expected_out = nearest_scale(&expected_input, w as usize, h as usize, 68, 52);
        let out = dir.path(&format!("x4_{in_ext}_to_{out_ext}.{out_ext}"));
        let spec = format!(
            "{}:x4:detail=0.5:quant=int8:vae={}",
            dit4.display(),
            vae4.display()
        );
        let args = argv(&format!(
            "tela render -i {} --upscaler {} -o {} --ffmpeg {} --ffprobe {}",
            input.display(),
            spec,
            out.display(),
            ffmpeg.display(),
            ffprobe.display()
        ));
        let job = parse(&args).unwrap();
        assert_eq!(job.relay.scale, Some(4));
        assert!((job.relay.detail - 0.5).abs() < 1e-6);
        let mut backend = RelayStillBackend::new(4);
        run_job_relayvsr_image(&job, &mut backend).unwrap();
        assert_eq!(backend.observed, 1);
        assert_eq!((backend.out_w, backend.out_h), (68, 52));
        assert_eq!(backend.fetched, expected_input);
        assert_eq!(backend.emitted.as_ref().unwrap(), &expected_out);
        let decoded = decode_still_image(&out).unwrap();
        assert_eq!((decoded.width, decoded.height), (68, 52));
        if out_fmt == StillImageFormat::Jpeg {
            let mut sum = 0i64;
            for (a, b) in decoded.rgb.iter().zip(expected_out.iter()) {
                sum += (*a as i32 - *b as i32).abs() as i64;
            }
            assert!(sum as f64 / expected_out.len() as f64 <= 10.0);
        } else {
            assert_eq!(decoded.rgb, expected_out);
        }
        assert!(no_temp_entries(&dir.0));
    }

    // The RelayVSR still-image path never invokes ffmpeg/ffprobe.
    assert!(!plog.exists(), "ffprobe must not run for still images");
    assert!(!flog.exists(), "ffmpeg must not run for still images");
}

#[cfg(unix)]
#[test]
fn relayvsr_still_image_run_preflight_rejects_bad_paths_images_models_and_budget() {
    let dir = TestDir::new("relayvsr-image-preflight");
    let (dit, vae) = write_tiny_relay_models(&dir);
    let plog = dir.path("probe.log");
    let flog = dir.path("ffmpeg.log");
    let ffprobe = fake_ffprobe(&dir, &plog, "{}", false);
    let ffmpeg = fake_ffmpeg(&dir, "ffmpeg.sh", &flog, 0, false, false);
    let (w, h) = (8u32, 8u32);
    let input = dir.path("face.png");
    std::fs::write(
        &input,
        encode_still_bytes(StillImageFormat::Png, &still_pattern_rgb(w, h), w, h),
    )
    .unwrap();
    let out = dir.path("out.png");

    let run_args = |line: &str| -> Result<()> {
        let job = parse(&argv(line))?;
        let mut backend = RelayStillBackend::new(2);
        run_job_relayvsr_image(&job, &mut backend)
    };
    let base = |extra: &str| {
        format!(
            "tela render -i {} --upscaler {}:quant=int8:vae={} -o {} --ffmpeg {} --ffprobe {} {}",
            input.display(),
            dit.display(),
            vae.display(),
            out.display(),
            ffmpeg.display(),
            ffprobe.display(),
            extra
        )
    };

    // Existing output is never overwritten.
    std::fs::write(&out, b"keep").unwrap();
    let err = run_args(&base("")).unwrap_err().to_string();
    assert!(err.contains("already exists"), "{err}");
    assert_eq!(std::fs::read(&out).unwrap(), b"keep");
    std::fs::remove_file(&out).unwrap();

    // Output directory must exist.
    let missing_parent = dir.path("nope/out.png");
    let err = run_args(&format!(
        "tela render -i {} --upscaler {}:quant=int8:vae={} -o {} --ffmpeg {} --ffprobe {}",
        input.display(),
        dit.display(),
        vae.display(),
        missing_parent.display(),
        ffmpeg.display(),
        ffprobe.display()
    ))
    .unwrap_err()
    .to_string();
    assert!(err.contains("output directory"), "{err}");

    // Same path as the input is rejected and input content is untouched.
    let before = std::fs::read(&input).unwrap();
    let err = run_args(&format!(
        "tela render -i {} --upscaler {}:quant=int8:vae={} -o {} --ffmpeg {} --ffprobe {}",
        input.display(),
        dit.display(),
        vae.display(),
        input.display(),
        ffmpeg.display(),
        ffprobe.display()
    ))
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("already exists") || err.contains("differ"),
        "{err}"
    );
    assert_eq!(std::fs::read(&input).unwrap(), before);

    // Missing image input.
    let err = run_args(&format!(
        "tela render -i {} --upscaler {}:quant=int8:vae={} -o {} --ffmpeg {} --ffprobe {}",
        dir.path("missing.png").display(),
        dit.display(),
        vae.display(),
        out.display(),
        ffmpeg.display(),
        ffprobe.display()
    ))
    .unwrap_err()
    .to_string();
    assert!(err.contains("input image not found"), "{err}");

    // Corrupt image content errors readably without producing output.
    let bad = dir.path("bad.png");
    std::fs::write(&bad, b"not an image at all").unwrap();
    let err = run_args(&format!(
        "tela render -i {} --upscaler {}:quant=int8:vae={} -o {} --ffmpeg {} --ffprobe {}",
        bad.display(),
        dit.display(),
        vae.display(),
        out.display(),
        ffmpeg.display(),
        ffprobe.display()
    ))
    .unwrap_err()
    .to_string();
    assert!(err.contains("unsupported image format"), "{err}");
    assert!(!out.exists());

    // Scale mismatch between spec and checkpoint is rejected before decoding/device.
    let err = run_args(&format!(
        "tela render -i {} --upscaler {}:x4:vae={} -o {} --ffmpeg {} --ffprobe {}",
        input.display(),
        dit.display(),
        vae.display(),
        out.display(),
        ffmpeg.display(),
        ffprobe.display()
    ))
    .unwrap_err()
    .to_string();
    assert!(err.contains("does not match checkpoint"), "{err}");
    assert!(!out.exists());

    // Junk checkpoint file is rejected during preflight.
    let junk = dir.path("relayvsr_junk.safetensors");
    std::fs::write(&junk, b"not a safetensors file").unwrap();
    let err = run_args(&format!(
        "tela render -i {} --upscaler {}:quant=int8:vae={} -o {} --ffmpeg {} --ffprobe {}",
        input.display(),
        junk.display(),
        vae.display(),
        out.display(),
        ffmpeg.display(),
        ffprobe.display()
    ))
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("failed to open RelayVSR checkpoint") || err.contains("safetensors"),
        "{err}"
    );
    assert!(!out.exists());

    // Missing Flash VAE is rejected during preflight.
    let err = run_args(&format!(
        "tela render -i {} --upscaler {}:quant=int8:vae={} -o {} --ffmpeg {} --ffprobe {}",
        input.display(),
        dit.display(),
        dir.path("missing_vae.safetensors").display(),
        out.display(),
        ffmpeg.display(),
        ffprobe.display()
    ))
    .unwrap_err()
    .to_string();
    assert!(err.contains("Flash VAE") || err.contains("VAE"), "{err}");
    assert!(!out.exists());

    // One-frame VRAM plan reuses the RelayVSR planner and --vram-budget.
    let err = run_args(&format!(
        "tela render -i {} --upscaler {}:quant=int8:vae={} --vram-budget 1mb -o {} --ffmpeg {} --ffprobe {}",
        input.display(),
        dit.display(),
        vae.display(),
        out.display(),
        ffmpeg.display(),
        ffprobe.display()
    ))
    .unwrap_err()
    .to_string();
    assert!(err.contains("insufficient VRAM budget"), "{err}");
    assert!(!out.exists());

    // Device check failure happens before input fetch or output publish.
    let job = parse(&argv(&base(""))).unwrap();
    let mut backend = RelayStillBackend::new(2);
    backend.fail_check = true;
    let err = run_job_relayvsr_image(&job, &mut backend)
        .unwrap_err()
        .to_string();
    assert!(err.contains("simulated insufficient free VRAM"), "{err}");
    assert_eq!(backend.observed, 0);
    assert!(!out.exists());
    assert!(!plog.exists() && !flog.exists());
    assert!(no_temp_entries(&dir.0));

    // A valid run cleans up and leaves only the published image.
    let job = parse(&argv(&base(""))).unwrap();
    let mut backend = RelayStillBackend::new(2);
    run_job_relayvsr_image(&job, &mut backend).unwrap();
    assert_eq!(backend.observed, 1);
    assert!(out.is_file());
    assert!(no_temp_entries(&dir.0));
    assert!(!plog.exists() && !flog.exists());
}

// ---------------------------------------------------------------------------
// Chained generation -> pixel upscaling host handoff tests.
// ---------------------------------------------------------------------------

#[cfg(unix)]
fn write_pcm_f32le(path: &Path, frames: usize, rate: usize) -> usize {
    let samples = (frames * rate + 12) / 24;
    let mut bytes = Vec::with_capacity(samples * 2 * 4);
    for i in 0..samples * 2 {
        let v = ((i / 2) as f32 * 0.07).sin() * 0.25;
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, bytes).unwrap();
    samples
}

#[cfg(unix)]
fn write_raw_pattern_frames(path: &Path, w: usize, h: usize, frames: usize) {
    let mut data = vec![0u8; w * h * 3 * frames];
    for frame in 0..frames {
        let start = frame * w * h * 3;
        fill_pattern(&mut data[start..start + w * h * 3], w, h, frame);
    }
    std::fs::write(path, data).unwrap();
}

#[cfg(unix)]
fn upscale_nearest(src: &[u8], w: usize, h: usize, dst: &mut [u8], ow: usize, oh: usize) {
    assert_eq!(src.len(), w * h * 3);
    assert_eq!(dst.len(), ow * oh * 3);
    for y in 0..oh {
        let sy = y * h / oh;
        for x in 0..ow {
            let sx = x * w / ow;
            let si = (sy * w + sx) * 3;
            let di = (y * ow + x) * 3;
            dst[di..di + 3].copy_from_slice(&src[si..si + 3]);
        }
    }
}

#[cfg(unix)]
struct RecordingChainedBackend {
    check_devices: usize,
    fetched: usize,
    emitted: usize,
    progress_calls: usize,
    fail_after: Option<usize>,
}

#[cfg(unix)]
impl super::ChainedBackend for RecordingChainedBackend {
    fn check_device(&mut self, _prepared: &ChainedPrepared) -> std::result::Result<(), String> {
        self.check_devices += 1;
        Ok(())
    }

    fn upscale(
        &mut self,
        prepared: &ChainedPrepared,
        io: &mut dyn VideoIo,
    ) -> std::result::Result<(), String> {
        let (w_in, h_in, out_w, out_h, frames) = (
            prepared.w_in(),
            prepared.h_in(),
            prepared.out_w(),
            prepared.out_h(),
            prepared.frames(),
        );
        let mut src = vec![0u8; w_in * h_in * 3];
        let mut dst = vec![0u8; out_w * out_h * 3];
        for frame in 0..frames {
            io.fetch_frame(frame, &mut src)?;
            self.fetched += 1;
            if self.fail_after.is_some_and(|limit| frame >= limit) {
                return Err("simulated chained backend failure".into());
            }
            upscale_nearest(&src, w_in, h_in, &mut dst, out_w, out_h);
            io.emit_frame(frame, &dst)?;
            self.emitted += 1;
            io.progress("dit", frame + 1, frames);
            io.progress("flash", frame + 1, frames);
            self.progress_calls += 2;
        }
        Ok(())
    }
}

#[cfg(unix)]
fn write_chained_relay_models(root: &Path, scale: u32) -> PathBuf {
    let models = root.join("models");
    std::fs::create_dir_all(models.join("diffusion_models")).unwrap();
    std::fs::create_dir_all(models.join("vae")).unwrap();
    let dit_name = format!("relayvsr_x{scale}_lightx2v_int8_convrot.safetensors");
    let vae_name = format!("relayvsr_flash_vae_x{scale}_fp32.safetensors");
    tiny_relay_dit(scale as i32).write(&models.join("diffusion_models").join(dit_name));
    tiny_relay_flash(scale as i32).write(&models.join("vae").join(vae_name));
    models
}

#[cfg(unix)]
#[test]
fn chained_relay_real_ffmpeg_handoff_preserves_geometry_fps_frames_and_audio() {
    let ffprobe = real_tool("TELA_FFPROBE", "ffprobe", "ffprobe version");
    let ffmpeg = real_tool("TELA_FFMPEG", "ffmpeg", "ffmpeg version");
    let dir = TestDir::new("chained-relay");
    let models = write_chained_relay_models(&dir.0, 2);
    let spec = parse_chained_spec("relayvsr").unwrap().unwrap();
    let (w, h, frames) = (32usize, 24usize, 6usize);
    let prepared = prepare_chained(
        &spec,
        std::slice::from_ref(&models),
        w,
        h,
        frames,
        1234,
        None,
    )
    .unwrap();
    assert_eq!(prepared.family_name(), "RelayVSR");
    assert_eq!(prepared.scale(), 2);
    assert_eq!((prepared.w_in(), prepared.h_in()), (w, h));
    assert_eq!((prepared.out_w(), prepared.out_h()), (w * 2, h * 2));
    assert_eq!(prepared.frames(), frames);
    assert!(prepared.peak_bytes() > 0);
    assert!(prepared.plan_summary().contains("peak"));

    let raw = dir.path("gen.rgb");
    write_raw_pattern_frames(&raw, w, h, frames);
    let pcm = dir.path("gen.f32le");
    let samples = write_pcm_f32le(&pcm, frames, 32000);
    assert!(samples > 0);
    let out = dir.path("final_2x.mp4");
    // No intermediate MP4 exists before the chained stage.
    assert!(!dir.path("gen.mp4").exists());

    let mut backend = RecordingChainedBackend {
        check_devices: 0,
        fetched: 0,
        emitted: 0,
        progress_calls: 0,
        fail_after: None,
    };
    let stage = ChainedStageInput {
        raw_frames: &raw,
        audio_pcm: Some(&pcm),
        audio_rate: 32000,
        out: &out,
        ffmpeg: &ffmpeg,
        fps: "24/1",
        crf: 18,
        pix_fmt: "yuv420p",
    };
    run_chained_stage(&prepared, &stage, &mut backend).unwrap();
    assert_eq!(backend.check_devices, 1);
    assert_eq!(backend.fetched, frames);
    assert_eq!(backend.emitted, frames);
    assert_eq!(backend.progress_calls, frames * 2);
    assert!(out.is_file());
    assert!(no_temp_entries(&dir.0));

    let info = probe_media(&ffprobe, &out).unwrap();
    assert_eq!((info.width, info.height), (w * 2, h * 2));
    assert_eq!(info.fps_arg(), "24/1");
    assert_eq!(info.audio_rate, Some(32000));

    // Decode frame count and verify audio/video durations align.
    let check_raw = dir.path("check.rgb");
    let out_frames = decode_input(&ffmpeg, &out, &info, &check_raw).unwrap();
    assert_eq!(out_frames, frames);
    let report = Command::new(&ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,channels,sample_rate,duration",
            "-of",
            "json",
        ])
        .arg(&out)
        .output()
        .unwrap();
    assert!(report.status.success());
    let parsed: serde_json::Value = serde_json::from_slice(&report.stdout).unwrap();
    let streams = parsed["streams"].as_array().unwrap();
    let video = streams.iter().find(|s| s["codec_type"] == "video").unwrap();
    let audio = streams.iter().find(|s| s["codec_type"] == "audio").unwrap();
    assert_eq!(video["codec_name"], "h264");
    assert_eq!(audio["codec_name"], "aac");
    assert_eq!(audio["channels"], 2);
    assert_eq!(audio["sample_rate"], "32000");
    let video_dur: f64 = video["duration"].as_str().unwrap().parse().unwrap();
    let audio_dur: f64 = audio["duration"].as_str().unwrap().parse().unwrap();
    assert!(
        (video_dur - 0.25).abs() < 0.02,
        "video duration {video_dur}"
    );
    assert!(
        (audio_dur - video_dur).abs() < 0.05,
        "audio {audio_dur} video {video_dur}"
    );
    // Only the final mp4 exists (no intermediate lossy encoding).
    let mp4s: Vec<_> = std::fs::read_dir(&dir.0)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.ends_with(".mp4"))
        .collect();
    assert_eq!(mp4s, vec!["final_2x.mp4".to_string()]);
}

#[cfg(unix)]
#[test]
fn chained_seedvr2_real_ffmpeg_handoff_and_failure_cleanup() {
    let ffprobe = real_tool("TELA_FFPROBE", "ffprobe", "ffprobe version");
    let ffmpeg = real_tool("TELA_FFMPEG", "ffmpeg", "ffmpeg version");
    let dir = TestDir::new("chained-seedvr2");
    let models = dir.path("models");
    std::fs::create_dir_all(models.join("diffusion_models")).unwrap();
    std::fs::create_dir_all(models.join("vae")).unwrap();
    synth_seedvr2_dit(2, 1, 256, true).write(
        &models
            .join("diffusion_models")
            .join("seedvr2_3b_int8_convrot.safetensors"),
    );
    synth_seedvr2_vae().write(&models.join("vae").join("seedvr2_ema_vae_fp16.safetensors"));
    let spec = parse_chained_spec("seedvr2:quant=int8:color-fix=off")
        .unwrap()
        .unwrap();
    let (w, h, frames) = (16usize, 16usize, 4usize);
    let prepared =
        prepare_chained(&spec, std::slice::from_ref(&models), w, h, frames, 7, None).unwrap();
    assert_eq!(prepared.family_name(), "SeedVR2");
    assert_eq!(prepared.scale(), 2);
    assert_eq!((prepared.out_w(), prepared.out_h()), (w * 2, h * 2));

    let raw = dir.path("gen.rgb");
    write_raw_pattern_frames(&raw, w, h, frames);
    let out = dir.path("final_2x.mp4");
    let mut backend = RecordingChainedBackend {
        check_devices: 0,
        fetched: 0,
        emitted: 0,
        progress_calls: 0,
        fail_after: None,
    };
    let stage = ChainedStageInput {
        raw_frames: &raw,
        audio_pcm: None,
        audio_rate: 32000,
        out: &out,
        ffmpeg: &ffmpeg,
        fps: "24/1",
        crf: 18,
        pix_fmt: "yuv420p",
    };
    run_chained_stage(&prepared, &stage, &mut backend).unwrap();
    assert_eq!(backend.emitted, frames);
    let info = probe_media(&ffprobe, &out).unwrap();
    assert_eq!((info.width, info.height), (w * 2, h * 2));
    assert_eq!(info.fps_arg(), "24/1");
    assert_eq!(info.audio_rate, None);
    assert!(out.is_file());
    assert!(no_temp_entries(&dir.0));

    // Backend failure leaves no final output or temporary MP4.
    let bad_out = dir.path("failed_2x.mp4");
    let mut failing = RecordingChainedBackend {
        check_devices: 0,
        fetched: 0,
        emitted: 0,
        progress_calls: 0,
        fail_after: Some(1),
    };
    let bad_stage = ChainedStageInput {
        out: &bad_out,
        ..stage
    };
    let err = run_chained_stage(&prepared, &bad_stage, &mut failing)
        .unwrap_err()
        .to_string();
    assert!(err.contains("simulated chained backend failure"), "{err}");
    assert!(!bad_out.exists());
    assert!(no_temp_entries(&dir.0));
}

#[cfg(unix)]
#[test]
fn chained_fake_ffmpeg_single_final_encode_and_pcm_handoff() {
    let dir = TestDir::new("chained-fake-tools");
    let models = write_chained_relay_models(&dir.0, 2);
    let spec = parse_chained_spec("relayvsr-x2").unwrap().unwrap();
    let (w, h, frames) = (8usize, 8usize, 5usize);
    let prepared =
        prepare_chained(&spec, std::slice::from_ref(&models), w, h, frames, 1, None).unwrap();
    let raw = dir.path("gen.rgb");
    write_raw_pattern_frames(&raw, w, h, frames);
    let pcm = dir.path("gen.f32le");
    write_pcm_f32le(&pcm, frames, 32000);
    let out = dir.path("out_2x.mp4");
    let log = dir.path("ffmpeg.log");
    let ffmpeg = fake_ffmpeg(&dir, "ffmpeg.sh", &log, 0, false, false);
    let mut backend = RecordingChainedBackend {
        check_devices: 0,
        fetched: 0,
        emitted: 0,
        progress_calls: 0,
        fail_after: None,
    };
    let stage = ChainedStageInput {
        raw_frames: &raw,
        audio_pcm: Some(&pcm),
        audio_rate: 32000,
        out: &out,
        ffmpeg: &ffmpeg,
        fps: "24/1",
        crf: 16,
        pix_fmt: "yuv420p",
    };
    retry_busy(|| run_chained_stage(&prepared, &stage, &mut backend)).unwrap();
    assert!(out.is_file());
    assert!(no_temp_entries(&dir.0));
    let tokens = log_tokens(&log);
    // One final encode: raw RGB on pipe:0 plus generated PCM, no MP4 input.
    assert!(has_pair(&tokens, "-f", "rawvideo"));
    assert!(has_pair(&tokens, "-pix_fmt", "rgb24"));
    assert!(has_pair(&tokens, "-s:v", "16x16"));
    assert!(has_pair(&tokens, "-framerate", "24/1"));
    assert!(has_pair(&tokens, "-f", "f32le"));
    assert!(has_pair(&tokens, "-ar", "32000"));
    assert!(has_pair(&tokens, "-ac", "2"));
    assert!(has_pair(&tokens, "-i", &pcm.display().to_string()));
    assert!(has_pair(&tokens, "-c:v", "libx264"));
    assert!(has_pair(&tokens, "-c:a", "aac"));
    assert!(tokens.iter().filter(|t| *t == "-i").count() == 2);
    assert_eq!(
        tokens.iter().filter(|t| t.ends_with(".mp4")).count(),
        1,
        "only the temporary final output may be named .mp4: {tokens:?}"
    );
    // Every input frame was handed to the upscaler exactly once.
    assert_eq!(backend.fetched, frames);
    assert_eq!(backend.emitted, frames);
}

#[cfg(unix)]
#[test]
fn chained_prepare_rejects_bad_shapes_scales_budget_and_models() {
    // frames <= 1 is rejected before any model lookup (2D image upscaling is standalone only).
    let spec = parse_chained_spec("relayvsr").unwrap().unwrap();
    let err = prepare_chained(&spec, &[], 16, 16, 1, 0, None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("frames > 1"), "{err}");
    assert!(parse_chained_spec("off").unwrap().is_none());
    assert!(parse_chained_spec("none").unwrap().is_none());
    let err = parse_chained_spec("seedvr2-7b").unwrap_err().to_string();
    assert!(err.contains("7B"), "{err}");
    let err = parse_chained_spec("relayvsr:x3").unwrap_err().to_string();
    assert!(err.contains("x3"), "{err}");

    let dir = TestDir::new("chained-plan-reject");
    let models = write_chained_relay_models(&dir.0, 2);
    // Insufficient budget fails readably rather than silently lowering plan/shape.
    let err = prepare_chained(
        &spec,
        std::slice::from_ref(&models),
        16,
        16,
        4,
        0,
        Some(1 << 20),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("budget"), "{err}");
    // Requested x4 against x2 weights is rejected by scale match.
    let x4 = parse_chained_spec("relayvsr-x4").unwrap().unwrap();
    let err = prepare_chained(&x4, std::slice::from_ref(&models), 16, 16, 4, 0, None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("scale") || err.contains("x4"), "{err}");
    // Missing models fail before any generator work.
    let err = prepare_chained(&spec, &[], 16, 16, 4, 0, None)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("not found") || err.contains("checkpoint"),
        "{err}"
    );
    // RelayVSR x4 plan resolves the x4 checkpoint and scale.
    let models4 = write_chained_relay_models(&dir.path("x4"), 4);
    let prepared4 =
        prepare_chained(&x4, std::slice::from_ref(&models4), 16, 16, 4, 0, None).unwrap();
    assert_eq!(prepared4.scale(), 4);
    assert_eq!((prepared4.out_w(), prepared4.out_h()), (64, 64));
    // SeedVR2 tiny budget reports the budget failure clearly.
    let models_sv = dir.path("seedvr2-models");
    std::fs::create_dir_all(models_sv.join("diffusion_models")).unwrap();
    std::fs::create_dir_all(models_sv.join("vae")).unwrap();
    synth_seedvr2_dit(2, 1, 256, true).write(
        &models_sv
            .join("diffusion_models")
            .join("seedvr2_3b_int8_convrot.safetensors"),
    );
    synth_seedvr2_vae().write(
        &models_sv
            .join("vae")
            .join("seedvr2_ema_vae_fp16.safetensors"),
    );
    let sv = parse_chained_spec("seedvr2:quant=int8").unwrap().unwrap();
    let err = prepare_chained(
        &sv,
        std::slice::from_ref(&models_sv),
        16,
        16,
        4,
        0,
        Some(1 << 20),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("budget"), "{err}");
}
