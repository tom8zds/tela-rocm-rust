//! Resolve local video input flags before starting either encoder.
use super::{edit, session::Result, video_guide};
use image::imageops::FilterType;
use std::path::Path;
use std::path::PathBuf;
use tela_core::{
    refmod::{self, ComponentFilter, Spec},
    video::Geometry,
    video_condition::{FrameRole, Picture, Pictures, RefModVisual, MAX_SHEETS},
    video_encoder::Clip,
};
use tela_hip::video_generation::{PictureInput, VideoPictures};

#[derive(Default, Debug)]
pub(super) struct Inputs {
    pub first: Option<String>,
    pub last: Option<String>,
    pub refs: Vec<String>,
    pub refmods: Vec<Spec>,
}
impl Inputs {
    pub fn role(&self) -> Option<&'static str> {
        if !self.refs.is_empty() {
            Some("ref2va")
        } else if self.first.is_some() || self.last.is_some() {
            Some("fl2va")
        } else if !self.refmods.is_empty() {
            Some("ref2va")
        } else {
            None
        }
    }
    pub fn name(&self) -> &'static str {
        match (
            self.first.is_some(),
            self.last.is_some(),
            self.refs.is_empty() && self.refmods.is_empty(),
        ) {
            (true, true, _) => "FL2VA",
            (true, false, _) => "I2VA",
            (false, true, _) => "L2VA",
            (_, _, false) => "Ref2VA",
            _ => "T2V",
        }
    }
    pub fn validate(&self, frames: usize) -> Result<()> {
        if self.first.is_some() || self.last.is_some() {
            if !self.refs.is_empty() {
                return Err("cannot combine FL2VA keyframes with Ref2VA --ref pictures".into());
            }
            if frames < 5 {
                return Err("FL2VA needs at least 5 frames".into());
            }
        }
        let mut videos = 0;
        for spec in &self.refs {
            let (path, _) = reference(spec, 1.)?;
            videos += usize::from(video_guide::is_video(path));
        }
        if videos > 1 || self.refs.len() - videos > MAX_SHEETS {
            return Err("Ref2VA accepts up to nine images and one visual guide video".into());
        }
        for value in self.first.iter().chain(&self.last).chain(&self.refs) {
            if value.trim().is_empty() {
                return Err("empty video picture path".into());
            }
        }
        Ok(())
    }
    pub fn check_model(&self, path: &Path) -> Result<()> {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if name.contains("remake") || name.contains("viggle") {
            return Err("Remake needs a separate workflow".into());
        }
        if let Some(required) = self.role() {
            if (required == "fl2va" && name.contains("ref2va"))
                || (required == "ref2va" && name.contains("fl2va"))
            {
                return Err(format!("{} requires a {required} checkpoint", self.name()).into());
            }
        }
        Ok(())
    }
    /// Resolve and load visual RefMod blocks (strength/retention weakening
    /// plus copies) before building the video condition plan.
    pub fn load_refmods(&self, roots: &[PathBuf]) -> Result<Vec<RefModVisual>> {
        if self.refmods.is_empty() {
            return Ok(Vec::new());
        }
        let mut blocks = Vec::new();
        let mut total_tokens = 0usize;
        for spec in &self.refmods {
            let path_text = spec.path.to_str().ok_or("RefMod path is not valid UTF-8")?;
            let resolved = refmod::resolve_path(path_text, roots, true)?;
            if !resolved.is_file() {
                return Err(format!("RefMod not found: {}", resolved.display()).into());
            }
            let items = refmod::load(&resolved, ComponentFilter::Visual)
                .map_err(|e| format!("{e} ({})", resolved.display()))?;
            if items.is_empty() {
                return Err(format!(
                    "RefMod '{}' contains no visual items (audio RefMods are not supported in standard video generation)",
                    resolved.display()
                )
                .into());
            }
            for item in items {
                let Some(weakened) = refmod::weaken(&item, spec.strength, None)
                    .map_err(|e| format!("{e} ({})", resolved.display()))?
                else {
                    continue;
                };
                for _ in 0..spec.copies {
                    blocks.push(RefModVisual::checked(
                        item.kind,
                        item.t,
                        item.h,
                        item.w,
                        weakened.clone(),
                    )?);
                    total_tokens += item.token_count();
                }
            }
        }
        eprintln!(
            "refmod files={} blocks={} tokens={}",
            self.refmods.len(),
            blocks.len(),
            total_tokens
        );
        Ok(blocks)
    }

    #[allow(dead_code)]
    pub fn read<'a>(
        &self,
        g: Geometry,
        frames: usize,
        te: &'a Path,
        ffmpeg: &Path,
        ffprobe: Option<&Path>,
    ) -> Result<Option<VideoPictures<'a>>> {
        self.read_with_refmods(g, frames, te, ffmpeg, ffprobe, Vec::new())
    }
    pub fn read_with_refmods<'a>(
        &self,
        g: Geometry,
        frames: usize,
        te: &'a Path,
        ffmpeg: &Path,
        ffprobe: Option<&Path>,
        refmod_blocks: Vec<RefModVisual>,
    ) -> Result<Option<VideoPictures<'a>>> {
        self.validate(frames)?;
        if self.role().is_none() {
            return Ok(None);
        }
        let has_raw = self.first.is_some() || self.last.is_some() || !self.refs.is_empty();
        if !has_raw && refmod_blocks.is_empty() {
            // Every RefMod was weakened away (e.g. --refmod name:0); render T2V.
            return Ok(None);
        }
        let mut inputs = Vec::new();
        let mut images = Vec::new();
        let mut guide_spec = None;
        for (role, spec) in self
            .first
            .iter()
            .map(|s| (FrameRole::First, s))
            .chain(self.last.iter().map(|s| (FrameRole::Last, s)))
            .chain(self.refs.iter().map(|s| (FrameRole::Sheet, s)))
        {
            let (path, area) = if role == FrameRole::Sheet {
                reference(spec, (g.width * g.height) as f64)?
            } else {
                (spec.as_str(), 0.)
            };
            if role == FrameRole::Sheet && video_guide::is_video(path) {
                guide_spec = Some((
                    path,
                    if spec == path {
                        video_guide::DEFAULT_AREA
                    } else {
                        area
                    },
                ));
                continue;
            }
            let raw = edit::read_image(path)?;
            let original = edit::decode_image(&raw)?;
            let pic = if role == FrameRole::Sheet {
                Picture::reference(original.width() as usize, original.height() as usize, area)?
            } else {
                Picture {
                    role,
                    clip: Clip::new(g.width, g.height, 1)?,
                }
            };
            let (w, h) = pic.clip.size();
            let (source_rgb, rgb) = if role == FrameRole::Sheet {
                (
                    None,
                    original
                        .resize_exact(w as u32, h as u32, FilterType::Lanczos3)
                        .into_rgb8(),
                )
            } else {
                let fitted = original
                    .resize_to_fill(w as u32, h as u32, FilterType::Lanczos3)
                    .into_rgb8();
                (Some(original.to_rgb8()), fitted)
            };
            inputs.push(pic);
            images.push(PictureInput {
                rgb,
                vision: None,
                source_rgb,
            });
        }
        let mut guide = if let Some((path, area)) = guide_spec {
            let rows = inputs.iter().map(|p| p.clip.rows()).sum();
            let (picture, data) = video_guide::read(path, area, g, ffmpeg, ffprobe, rows)?;
            inputs.insert(0, picture);
            Some(data)
        } else {
            None
        };
        let plan = Pictures::new_with_refmods(g, frames, inputs, refmod_blocks)?;
        let pairs = if guide.is_some() {
            plan.inputs()[0].clip.frames().div_ceil(24)
        } else {
            0
        };
        let blocks = images.len() + pairs;
        let budget = 1024usize
            .checked_div(blocks)
            .and_then(|v| v.checked_sub(12))
            .filter(|v| *v >= 1);
        if blocks > 0 && budget.is_none() {
            return Err("too many video vision blocks".into());
        }
        if let Some(budget) = budget {
            for input in &mut images {
                let (w, h) = input.rgb.dimensions();
                let (qw, qh) = vision_grid(w as usize, h as usize, budget);
                if (qw, qh) != (w as usize, h as usize) {
                    eprintln!("Video vision preview {w}x{h} -> {qw}x{qh}, VAE geometry unchanged");
                    input.vision = Some(image::imageops::resize(
                        &input.rgb,
                        qw as u32,
                        qh as u32,
                        FilterType::Lanczos3,
                    ));
                }
            }
            if let Some(v) = &mut guide {
                let (w, h) = plan.inputs()[0].clip.size();
                v.vision_size = vision_grid(w, h, budget);
            }
        }
        Ok(Some(VideoPictures {
            plan,
            images,
            guide,
            text_encoder: te,
        }))
    }
}
fn reference(spec: &str, default_area: f64) -> Result<(&str, f64)> {
    let Some((file, suffix)) = spec.rsplit_once(':') else {
        return Ok((spec, default_area));
    };
    // A drive prefix alone is not a size modifier.
    if file.len() == 1 && suffix.starts_with(['\\', '/']) {
        return Ok((spec, default_area));
    }
    if file.is_empty() {
        return Err("empty Ref2VA path".into());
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
#[cfg(test)]
fn test_refmod_item(kind: refmod::Kind, t: usize, h: usize, w: usize, name: &str) -> refmod::Item {
    let (h, w) = if kind == refmod::Kind::Audio {
        (0, 0)
    } else {
        (h, w)
    };
    let len = if kind == refmod::Kind::Audio {
        32 * 2 * t
    } else {
        24 * t * h * w
    };
    let mut latent = Vec::with_capacity(len);
    for i in 0..len {
        latent.push(((i * 7 + 3) % 29) as f32 / 29.0);
    }
    refmod::Item {
        kind,
        t,
        h,
        w,
        latent,
        name: name.into(),
        source: if kind == refmod::Kind::Audio {
            "audio".into()
        } else if kind == refmod::Kind::Image {
            "image".into()
        } else {
            "video".into()
        },
        source_shape: if kind == refmod::Kind::Audio {
            format!("{t}")
        } else {
            format!("{t}x{h}x{w}")
        },
        ..Default::default()
    }
}

fn vision_grid(w: usize, h: usize, budget: usize) -> (usize, usize) {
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
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn drive_paths_order_and_limits() -> Result<()> {
        assert_eq!(
            reference(r"C:\clips\foo bar.png:0.5mp", 1.)?,
            (r"C:\clips\foo bar.png", 524288.)
        );
        assert_eq!(reference(r"C:\clips\foo.png", 64.)?, (r"C:\clips\foo.png", 64.));
        assert_eq!(reference("a:128x96", 1.)?, ("a", 12288.));
        for bad in ["a:0mp", "a:NaNmp", "a:w0", ":1mp", "a:0x32"] {
            assert!(reference(bad, 1.).is_err());
        }
        for budget in [100, 500, 1012] {
            for (w, h) in [(32, 4096), (4096, 32), (1280, 736), (4096, 4096), (64, 64)] {
                let (x, y) = vision_grid(w, h, budget);
                assert!(x <= w && y <= h && x * y / 1024 <= budget && x * y > 0);
            }
        }
        Ok(())
    }
    #[test]
    fn mixed_inputs_allow_only_one_visual_guide() {
        let job = |refs: &[&str]| Inputs {
            refs: refs.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        };
        assert!(job(&["guide.mp4", "x.png"]).validate(24).is_ok());
        assert!(job(&["x.png", "guide.mp4:0.23mp"]).validate(24).is_ok());
        assert!(job(&["guide.mp4", "other.MOV:0.28mp"])
            .validate(24)
            .is_err());
        assert!(job(&["guide.mp4:prompt"]).validate(24).is_err());
        assert!(job(&["a.png"; 10]).validate(24).is_err());
    }
    #[test]
    fn keyframe_fit_and_order_are_independent_of_flag_order() -> Result<()> {
        let root =
            std::env::temp_dir().join(format!("tela-pictures-{}", getrandom::u64().unwrap()));
        std::fs::create_dir(&root)?;
        let mut paths = Vec::new();
        for (i, color) in [[230u8, 0, 0], [0, 0, 190]].into_iter().enumerate() {
            let path = root.join(format!("帧 {i}.png"));
            image::RgbImage::from_pixel(128, 64, image::Rgb(color)).save(&path)?;
            paths.push(path.to_string_lossy().into_owned());
        }
        let g = Geometry::new(64, 96, 24)?;
        let frames = Inputs {
            last: Some(paths[1].clone()),
            first: Some(paths[0].clone()),
            ..Default::default()
        };
        let out = frames
            .read(g, 24, &root, Path::new("ffmpeg"), None)?
            .unwrap();
        assert_eq!(out.images[0].rgb.dimensions(), (64, 96));
        assert_eq!(out.images[0].rgb.get_pixel(0, 0)[0], 230);
        assert_eq!(out.images[1].rgb.get_pixel(0, 0)[2], 190);
        let refs = Inputs {
            refs: paths.iter().rev().map(|s| format!("{s}:0.92mp")).collect(),
            ..Default::default()
        };
        let out = refs.read(g, 24, &root, Path::new("ffmpeg"), None)?.unwrap();
        assert_eq!(out.images[0].rgb.dimensions(), (128, 64));
        assert_eq!(out.images[0].rgb.get_pixel(0, 0)[2], 190);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
    fn temp_root(tag: &str) -> Result<PathBuf> {
        let root =
            std::env::temp_dir().join(format!("tela-pictures-{tag}-{}", getrandom::u64().unwrap()));
        std::fs::create_dir_all(root.join("refmods"))?;
        Ok(root)
    }
    #[test]
    fn refmod_inputs_role_and_name_and_load_filters() -> Result<()> {
        let root = temp_root("load")?;
        let img = test_refmod_item(refmod::Kind::Image, 1, 4, 4, "hero");
        let audio = test_refmod_item(refmod::Kind::Audio, 2, 0, 0, "voice");
        refmod::save(
            &root.join("refmods/hero.safetensors"),
            &[img.clone()],
            "hero",
            tela_core::Dtype::F32,
        )
        .map_err(Box::<dyn std::error::Error>::from)?;
        refmod::save(
            &root.join("refmods/voice.safetensors"),
            &[audio.clone()],
            "voice",
            tela_core::Dtype::F32,
        )
        .map_err(Box::<dyn std::error::Error>::from)?;
        refmod::save(
            &root.join("refmods/mixed.safetensors"),
            &[audio, img.clone()],
            "mixed",
            tela_core::Dtype::F16,
        )
        .map_err(Box::<dyn std::error::Error>::from)?;
        refmod::save(
            &root.join("refmods/weak.safetensors"),
            &[refmod::Item {
                retention: 0.4,
                ..img.clone()
            }],
            "weak",
            tela_core::Dtype::F32,
        )
        .map_err(Box::<dyn std::error::Error>::from)?;
        let roots = vec![root.clone()];
        let inputs = Inputs {
            refmods: vec![refmod::parse_spec("hero:0.5:2")?],
            ..Default::default()
        };
        assert_eq!(inputs.role(), Some("ref2va"));
        assert_eq!(inputs.name(), "Ref2VA");
        let blocks = inputs.load_refmods(&roots)?;
        assert_eq!(blocks.len(), 2);
        let expected = refmod::weaken(&img, 0.5, None)?.expect("half-strength image remains");
        for block in &blocks {
            assert_eq!(block.kind, refmod::Kind::Image);
            assert_eq!((block.t, block.h, block.w), (1, 4, 4));
            assert_eq!(block.latent, expected);
            assert_ne!(block.latent, img.latent);
        }
        let weak = Inputs {
            refmods: vec![refmod::parse_spec("weak:1:1")?],
            ..Default::default()
        }
        .load_refmods(&roots)?;
        let expected_weak = refmod::weaken(&img, 1.0 * 0.4, None)?.unwrap();
        assert_eq!(weak[0].latent, expected_weak);
        // Visual filter drops audio members from a mixed v5 bundle.
        let mixed = Inputs {
            refmods: vec![refmod::parse_spec("mixed")?],
            ..Default::default()
        }
        .load_refmods(&roots)?;
        assert_eq!(mixed.len(), 1);
        assert_eq!(mixed[0].kind, refmod::Kind::Image);
        // An audio-only item is rejected with a readable message.
        let audio_only = Inputs {
            refmods: vec![refmod::parse_spec("voice")?],
            ..Default::default()
        };
        let err = audio_only.load_refmods(&roots).unwrap_err().to_string();
        assert!(err.contains("no visual items"), "{err}");
        assert!(err.contains("audio RefMods are not supported"), "{err}");
        // Path with spaces and explicit path resolution.
        let spaced = root.join("a ref with space.safetensors");
        refmod::save(&spaced, &[img.clone()], "space", tela_core::Dtype::F32)
            .map_err(Box::<dyn std::error::Error>::from)?;
        let spec = refmod::parse_spec(&format!("{}:0.75", spaced.display()))?;
        let loaded = Inputs {
            refmods: vec![spec],
            ..Default::default()
        }
        .load_refmods(&roots)?;
        assert_eq!(loaded.len(), 1);
        // Strength zero removes the block and lets refmod-only fall back to T2V.
        let zero = Inputs {
            refmods: vec![refmod::parse_spec("hero:0")?],
            ..Default::default()
        }
        .load_refmods(&roots)?;
        assert!(zero.is_empty());
        let g = Geometry::new(64, 64, 22)?;
        assert!(Inputs {
            refmods: vec![refmod::parse_spec("hero:0")?],
            ..Default::default()
        }
        .read_with_refmods(g, 22, &root, Path::new("ffmpeg"), None, zero)?
        .is_none());
        // Missing and malformed files report readable errors.
        let missing = Inputs {
            refmods: vec![refmod::parse_spec("absent")?],
            ..Default::default()
        };
        let err = missing.load_refmods(&roots).unwrap_err().to_string();
        assert!(err.contains("not found"), "{err}");
        std::fs::write(root.join("refmods/broken.safetensors"), b"not safetensors")?;
        let broken = Inputs {
            refmods: vec![refmod::parse_spec("broken")?],
            ..Default::default()
        };
        let err = broken.load_refmods(&roots).unwrap_err().to_string();
        assert!(err.starts_with("refmod:"), "{err}");
        assert!(err.contains("broken.safetensors"), "{err}");
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
    #[test]
    fn refmod_role_name_precedence() {
        let rmod = refmod::parse_spec("hero").unwrap();
        let only = Inputs {
            refmods: vec![rmod.clone()],
            ..Default::default()
        };
        assert_eq!((only.role(), only.name()), (Some("ref2va"), "Ref2VA"));
        let first = Inputs {
            first: Some("a.png".into()),
            refmods: vec![rmod.clone()],
            ..Default::default()
        };
        assert_eq!((first.role(), first.name()), (Some("fl2va"), "I2VA"));
        let last = Inputs {
            last: Some("a.png".into()),
            refmods: vec![rmod.clone()],
            ..Default::default()
        };
        assert_eq!((last.role(), last.name()), (Some("fl2va"), "L2VA"));
        let both = Inputs {
            first: Some("a.png".into()),
            last: Some("b.png".into()),
            refmods: vec![rmod.clone()],
            ..Default::default()
        };
        assert_eq!((both.role(), both.name()), (Some("fl2va"), "FL2VA"));
        let raw = Inputs {
            refs: vec!["a.png".into()],
            refmods: vec![rmod],
            ..Default::default()
        };
        assert_eq!((raw.role(), raw.name()), (Some("ref2va"), "Ref2VA"));
        let empty = Inputs::default();
        assert_eq!((empty.role(), empty.name()), (None, "T2V"));
    }
    #[test]
    fn read_with_refmods_builds_combined_plan_and_condition_rows() -> Result<()> {
        let root = temp_root("plan")?;
        let image_path = root.join("frame.png");
        image::RgbImage::from_pixel(64, 64, image::Rgb([20, 40, 60])).save(&image_path)?;
        let img = test_refmod_item(refmod::Kind::Image, 1, 4, 4, "hero");
        refmod::save(
            &root.join("refmods/hero.safetensors"),
            &[img, test_refmod_item(refmod::Kind::Video, 2, 4, 4, "clip")],
            "hero",
            tela_core::Dtype::F32,
        )
        .map_err(Box::<dyn std::error::Error>::from)?;
        let roots = vec![root.clone()];
        let raw_spec = image_path.to_string_lossy().into_owned();
        let inputs = Inputs {
            refs: vec![raw_spec],
            refmods: vec![refmod::parse_spec("hero:1:1")?],
            ..Default::default()
        };
        let blocks = inputs.load_refmods(&roots)?;
        assert_eq!(blocks.len(), 2);
        let g = Geometry::new(64, 64, 22)?;
        let out = inputs
            .read_with_refmods(g, 22, &root, Path::new("ffmpeg"), None, blocks)?
            .expect("pictures");
        assert_eq!(out.images.len(), 1);
        assert!(out.guide.is_none());
        assert_eq!(out.plan.inputs().len(), 1);
        assert_eq!(out.plan.refmods().len(), 2);
        let raw_rows = out.plan.inputs()[0].clip.rows();
        let rm_rows: usize = out.plan.refmods().iter().map(|rm| rm.rows()).sum();
        assert_eq!(raw_rows, 4);
        assert_eq!(rm_rows, 4 + 8);
        assert_eq!(out.plan.rows(), raw_rows + rm_rows);
        let encoded = out
            .plan
            .clone()
            .condition(vec![vec![0.25; raw_rows * 96]], 7)?;
        assert_eq!(encoded.patches().len(), out.plan.rows() * 96);
        assert_eq!(encoded.raw_latents().len(), 1);
        // Refmod-only plan needs no raw inputs and encodes all refmod rows.
        let only = Inputs {
            refmods: vec![refmod::parse_spec("hero:1:1")?],
            ..Default::default()
        };
        let blocks = only.load_refmods(&roots)?;
        let out = only
            .read_with_refmods(g, 22, &root, Path::new("ffmpeg"), None, blocks)?
            .expect("refmod-only pictures");
        assert!(out.images.is_empty());
        assert!(out.plan.inputs().is_empty());
        let encoded = out.plan.clone().condition(vec![], 11)?;
        assert_eq!(encoded.patches().len(), out.plan.rows() * 96);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
}
