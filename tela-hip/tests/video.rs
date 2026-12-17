//! Opt-in end-to-end test. Run alone with TELA_VIDEO_DIT, TELA_TEXT_ENCODER,
//! TELA_TOKENIZER, TELA_VIDEO_VAE, TELA_AUDIO_VAE and FFmpeg on PATH.
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::HashSet, path::Path, process::Command};
use tela_hip as _;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn media(tool: &str, flags: &[&str], path: &Path) -> Result<Vec<u8>> {
    let output = Command::new(tool)
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(flags)
        .output()?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).into_owned().into());
    }
    Ok(output.stdout)
}
fn verify(path: &Path, sound: bool) -> Result<[u8; 32]> {
    let info: Value =
        serde_json::from_slice(&media("ffprobe", &["-show_streams", "-of", "json"], path)?)?;
    let streams = info["streams"].as_array().unwrap();
    assert_eq!(streams.len(), 1 + usize::from(sound));
    let v = &streams[0];
    assert_eq!(v["codec_name"], "h264");
    assert_eq!(v["width"], 256);
    assert_eq!(v["height"], 256);
    assert_eq!(v["nb_frames"], "24");
    assert_eq!(v["r_frame_rate"], "24/1");
    for s in streams {
        assert!((s["duration"].as_str().unwrap().parse::<f64>()? - 1.).abs() < 0.002);
    }
    let video = media(
        "ffmpeg",
        &[
            "-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
        ],
        path,
    )?;
    let frame = 256 * 256 * 3;
    assert_eq!(video.len(), 24 * frame);
    let hashes: HashSet<_> = video.chunks_exact(frame).map(Sha256::digest).collect();
    assert!(hashes.len() > 1, "video contains only one repeated frame");
    if sound {
        let a = &streams[1];
        assert_eq!(a["codec_name"], "aac");
        assert_eq!(a["sample_rate"], "32000");
        assert_eq!(a["channels"], 2);
        let raw = media("ffmpeg", &["-map", "0:a:0", "-f", "f32le", "pipe:1"], path)?;
        assert!(raw.len() >= 32000 * 8);
        let mut peak = [0f32; 2];
        for (i, sample) in raw.chunks_exact(4).enumerate() {
            let v = f32::from_le_bytes(sample.try_into()?);
            assert!(v.is_finite());
            peak[i % 2] = peak[i % 2].max(v.abs());
        }
        assert!(peak.iter().all(|&p| p > 1e-6));
        eprintln!("stereo peak {peak:?}");
    }
    let hash = Sha256::digest(&video);
    eprintln!(
        "frames=24 unique={} decoded_rgb_sha256={hash:x}",
        hashes.len()
    );
    Ok(hash.into())
}
#[test]
#[ignore = "requires an idle ROCm GPU, H3 video weights and FFmpeg"]
fn text_video_with_and_without_audio() -> Result<()> {
    let root = std::env::temp_dir().join(format!(
        "tela-video-{}-{}",
        std::process::id(),
        getrandom::u64().unwrap()
    ));
    std::fs::create_dir(&root)?;
    let prompt = root.join("提示词.txt");
    std::fs::write(&prompt,"A small orange tabby cat walks through a sunlit green garden, it meows softly, natural ambient birdsong, continuous shot")?;
    let mut first = None;
    for sound in [true, false] {
        let path = root.join(if sound { "有声.mp4" } else { "静音.mp4" });
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_tela"));
        cmd.args([
            "render",
            "--prompt",
            &format!("@{}", prompt.display()),
            "--frames",
            "24",
            "--size",
            "256x256",
            "--steps",
            "25",
            "--shift",
            "6/3",
            "--seed",
            "12345",
            "--audio",
            if sound { "generate" } else { "none" },
            "--preview",
            "off",
            "-o",
        ])
        .arg(&path);
        if sound {
            cmd.arg("--preview-dir").arg(root.join("previews"));
        }
        assert!(cmd.status()?.success());
        let digest = verify(&path, sound)?;
        if let Some(hash) = first {
            assert_eq!(hash, digest);
        } else {
            first = Some(digest);
        }
    }
    assert!(root.join("previews/step-25.png").is_file());
    assert!(!std::fs::read_dir(&root)?
        .flatten()
        .any(|e| e.file_name().to_string_lossy().starts_with(".tela-")));
    std::fs::remove_dir_all(root)?;
    Ok(())
}
