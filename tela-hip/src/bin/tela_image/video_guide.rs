//! A Ref2VA guide contributes visual rows only. FFmpeg selects one local
//! video stream; the target soundtrack is generated independently or muted.
use super::{remake::with_video_filter, session::Result};
use std::{
    io::Read,
    path::{Path, PathBuf},
    process::Command,
};
use tela_core::{
    video::Geometry,
    video_condition::{FrameRole, Picture},
    video_encoder::Clip,
};
use tela_hip::video_generation::GuideInput;

pub(super) fn is_video(path: &str) -> bool {
    Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|s| {
            matches!(
                s.to_ascii_lowercase().as_str(),
                "mp4" | "mov" | "mkv" | "webm" | "avi"
            )
        })
}
pub(super) fn probe_path(ffmpeg: &Path, override_path: Option<&Path>) -> PathBuf {
    if let Some(p) = override_path {
        return p.to_owned();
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
pub(super) fn dimensions(path: &Path, probe: &Path) -> Result<(usize, usize)> {
    let info = Command::new(probe)
        .args([
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:stream_tags=rotate:stream_side_data=rotation",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .map_err(|e| format!("Ref2VA guide needs ffprobe: {e}"))?;
    if !info.status.success() {
        return Err("could not inspect the reference video".into());
    }
    let info: serde_json::Value = serde_json::from_slice(&info.stdout)?;
    let stream = &info["streams"][0];
    let axis = |key: &str| {
        stream[key]
            .as_u64()
            .filter(|v| (1..=32768).contains(v))
            .map(|v| v as usize)
            .ok_or("invalid reference video dimensions")
    };
    let (w, h) = (axis("width")?, axis("height")?);
    let angle = stream["side_data_list"]
        .as_array()
        .and_then(|l| l.iter().find_map(|s| s["rotation"].as_i64()))
        .or_else(|| stream["tags"]["rotate"].as_str()?.parse().ok())
        .unwrap_or(0);
    Ok(if angle.rem_euclid(180) == 90 {
        (h, w)
    } else {
        (w, h)
    })
}
pub const DEFAULT_AREA: f64 = 0.23 * 1024. * 1024.;
/// H3 geometry.cpp uses separate grids for the decoded feed and reference canvas.
pub(super) fn grids(
    src_w: usize,
    src_h: usize,
    area: f64,
) -> Result<((usize, usize), (usize, usize))> {
    if src_w == 0 || src_h == 0 || !area.is_finite() || area <= 0. {
        return Err("invalid Ref2VA guide shape".into());
    }
    let round = |x: f64, unit: f64| ((x / unit).round_ties_even().max(1.) * unit) as usize;
    let scale = (area / (src_w as f64 * src_h as f64)).sqrt();
    let feed = (
        round(src_w as f64 * scale, 16.),
        round(src_h as f64 * scale, 16.),
    );
    if feed.0.max(feed.1) > 16384 || feed.0 * feed.1 > 32_000_000 {
        return Err("guide feed too large; reduce :Xmp".into());
    }
    let ratio = feed.0 as f64 / feed.1 as f64;
    let mut w = 768. * ratio.max(1.);
    let mut h = 768. / ratio.min(1.);
    let limit = 768. * 1344.;
    if w * h > limit {
        let scale = (limit / (w * h)).sqrt();
        w *= scale;
        h *= scale;
    }
    let mut canvas = (round(w, 32.), round(h, 32.));
    if feed.0 * feed.1 < canvas.0 * canvas.1 {
        canvas = (round(feed.0 as f64, 32.), round(feed.1 as f64, 32.));
    }
    Clip::new(canvas.0, canvas.1, 1)?;
    Ok((feed, canvas))
}
fn aligned(count: usize) -> Result<usize> {
    if count < 5 {
        return Err("Ref2VA needs at least five decoded guide frames at 24 fps".into());
    }
    Ok(5 + (count - 5) / 17 * 17)
}
pub(super) fn read(
    file: &str,
    area: f64,
    g: Geometry,
    ffmpeg: &Path,
    ffprobe: Option<&Path>,
    other_rows: usize,
) -> Result<(Picture, GuideInput)> {
    let path = std::fs::canonicalize(file)?;
    if !path.is_file() {
        return Err("expected a local reference video".into());
    }
    let (src_w, src_h) = dimensions(&path, &probe_path(ffmpeg, ffprobe))?;
    let ((fw, fh), (w, h)) = grids(src_w, src_h, area)?;
    let room = 65535usize
        .checked_sub(g.target_rows() + other_rows + 1)
        .ok_or("no room for a guide")?;
    let latent_limit = room / ((w / 32) * (h / 32));
    if latent_limit < 2 {
        return Err("no room for five guide frames".into());
    }
    // Read no more than one complete grid past the supported length. A
    // source may be shorter than the target, but never truncate to fit VRAM.
    let limit = 5 + (latent_limit - 2) / 5 * 17;
    let max_frames = g.frames.min(limit + 17);
    let decode = Clip::new(w, h, 1)?;
    let stride = decode.frame_bytes();
    let mut filter = format!("fps=24,scale={fw}:{fh}:flags=area");
    if (fw, fh) != (w, h) {
        filter.push_str(&format!(",scale={w}:{h}:flags=lanczos"));
    }
    let mut raw = with_video_filter(ffmpeg, &path, max_frames, &filter, |r| {
        let mut rgb = Vec::new();
        r.take((stride * max_frames + 1) as u64)
            .read_to_end(&mut rgb)?;
        Ok(rgb)
    })?;
    if raw.len() % stride != 0 {
        return Err("invalid or incomplete reference video".into());
    }
    let received = raw.len() / stride;
    let count = aligned(received)?;
    if count > limit {
        return Err("guide exceeds video sequence capacity; use a smaller :Xmp area".into());
    }
    raw.truncate(count * stride);
    let clip = Clip::new(w, h, count)?;
    eprintln!("Ref2VA guide: {src_w}x{src_h} -> {fw}x{fh} -> {w}x{h}, decoded={received} used={count} frames at 24fps, visual only");
    Ok((
        Picture {
            role: FrameRole::Guide,
            clip,
        },
        GuideInput {
            rgb: raw,
            vision_size: (w, h),
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn guide_feed_and_canvas_match_h3_rounding() -> Result<()> {
        assert_eq!(grids(256, 256, DEFAULT_AREA)?, ((496, 496), (512, 512)));
        assert_eq!(grids(1920, 1080, DEFAULT_AREA)?, ((656, 368), (640, 384)));
        assert_eq!(
            grids(1920, 1080, 1920. * 1080.)?,
            ((1920, 1080 + 8), (1344, 768))
        );
        assert!(grids(1, 0, 100.).is_err());
        assert!(grids(1, 1, f64::INFINITY).is_err());
        Ok(())
    }
    #[test]
    fn source_grid_never_extends_media() {
        assert!(aligned(4).is_err());
        for (n, out) in [(5, 5), (21, 5), (22, 22), (24, 22), (39, 39), (120, 107)] {
            assert_eq!(aligned(n).unwrap(), out);
        }
        assert!(is_video("demo.MP4"));
        assert!(!is_video("demo.mp4.png"));
    }
    #[test]
    #[ignore = "FFmpeg + ffprobe, no GPU"]
    fn ref_video_media_grid() -> Result<()> {
        let root =
            std::env::temp_dir().join(format!("tela-ref-video-{}", getrandom::u64().unwrap()));
        std::fs::create_dir(&root)?;
        let path = root.join("参考 1.mp4");
        let status = Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=128x64:rate=30:duration=1",
                "-c:v",
                "libx264",
            ])
            .arg(&path)
            .status()?;
        assert!(status.success());
        let g = Geometry::new(96, 64, 24)?;
        let (pic, data) = read(
            path.to_str().unwrap(),
            128. * 64.,
            g,
            Path::new("ffmpeg"),
            Some(Path::new("ffprobe")),
            0,
        )?;
        assert_eq!((pic.clip.size(), pic.clip.frames()), ((128, 64), 22));
        assert_eq!(data.rgb.len(), 128 * 64 * 3 * 22);
        assert_ne!(
            &data.rgb[..pic.clip.frame_bytes()],
            &data.rgb[21 * pic.clip.frame_bytes()..]
        );
        let (pic, data) = read(
            path.to_str().unwrap(),
            DEFAULT_AREA,
            g,
            Path::new("ffmpeg"),
            Some(Path::new("ffprobe")),
            0,
        )?;
        assert_eq!(pic.clip.size(), grids(128, 64, DEFAULT_AREA)?.1);
        assert_eq!(data.rgb.len(), pic.clip.frame_bytes() * 22);
        let args = super::super::video_pictures::Inputs {
            refs: vec![path.to_string_lossy().into_owned()],
            ..Default::default()
        };
        let job = args
            .read(
                g,
                24,
                &root,
                Path::new("ffmpeg"),
                Some(Path::new("ffprobe")),
            )?
            .unwrap();
        assert!(job.images.is_empty());
        assert_eq!(job.plan.inputs()[0], pic);
        assert_eq!(job.guide.unwrap().rgb, data.rgb);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
}
