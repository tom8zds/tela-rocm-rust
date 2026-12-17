//! Still canvas preprocessing and pixel-exact preservation of the protected region.
use super::{edit, session::Result, Session};
use image::{imageops::FilterType, DynamicImage, GrayImage, Luma, RgbImage};
use sha2::{Digest, Sha256};
use std::{collections::VecDeque, sync::Arc};
use tela_core::{inpaint::Anchor, MappedSafeTensors};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Modifiers {
    pub invert: bool,
    pub grow: u32,
    pub feather: u32,
}
impl Modifiers {
    pub fn parse(spec: &str) -> Result<(&str, Self)> {
        let mut path = spec;
        let mut flags = Self::default();
        // Peel known suffixes from the right, leaving a Windows drive prefix intact.
        while let Some((base, option)) = path.rsplit_once(':') {
            if matches!(option, "inv" | "invert") {
                flags.invert = true;
            } else if let Some(s) = option.strip_prefix("grow=") {
                flags.grow = radius(s)?;
            } else if let Some(s) = option.strip_prefix("feather=") {
                flags.feather = radius(s)?;
            } else {
                break;
            }
            path = base;
        }
        if path.is_empty() {
            return Err("empty mask path".into());
        }
        Ok((path, flags))
    }
}
fn radius(s: &str) -> Result<u32> {
    s.parse::<u32>()
        .ok()
        .filter(|v| *v <= 512)
        .ok_or_else(|| "mask radius must be 0..512 pixels".into())
}

pub(super) struct Input {
    pub rgb: Vec<u8>,
    pub mask: Option<Vec<u8>>,
    pub modifiers: Modifiers,
}
impl Input {
    pub fn local(req: &super::request::LocalRequest) -> Result<Option<Self>> {
        let Some(path) = &req.canvas else {
            return Ok(None);
        };
        let (mask, modifiers) = match &req.mask {
            Some((p, m)) => (Some(edit::read_image(p)?), *m),
            None => (None, Modifiers::default()),
        };
        Ok(Some(Self {
            rgb: edit::read_image(path)?,
            mask,
            modifiers,
        }))
    }
}

fn fit(img: DynamicImage, w: u32, h: u32, filter: FilterType) -> RgbImage {
    if img.width() == w && img.height() == h {
        img.into_rgb8()
    } else {
        img.resize_to_fill(w, h, filter).into_rgb8()
    }
}

// Two separable sliding maxima implement square dilation in linear time.
fn dilate(src: &GrayImage, radius: u32) -> GrayImage {
    let (w, h) = src.dimensions();
    let mut mid = GrayImage::new(w, h);
    let mut out = GrayImage::new(w, h);
    let pass = |src: &GrayImage, dst: &mut GrayImage, vertical: bool| {
        let (lines, n) = if vertical { (w, h) } else { (h, w) };
        for line in 0..lines {
            let mut q = VecDeque::<(u32, u8)>::new();
            let xy = |i| if vertical { (line, i) } else { (i, line) };
            let mut end = 0;
            for i in 0..n {
                while end < n.min(i + radius + 1) {
                    let (x, y) = xy(end);
                    let v = src.get_pixel(x, y)[0];
                    while q.back().is_some_and(|&(_, p)| p <= v) {
                        q.pop_back();
                    }
                    q.push_back((end, v));
                    end += 1;
                }
                while q.front().is_some_and(|&(j, _)| j + radius < i) {
                    q.pop_front();
                }
                let (x, y) = xy(i);
                dst.put_pixel(x, y, Luma([q.front().unwrap().1]));
            }
        }
    };
    pass(src, &mut mid, false);
    pass(&mid, &mut out, true);
    out
}

fn matte(input: &RgbImage, flags: Modifiers) -> GrayImage {
    let mut mask = GrayImage::from_fn(input.width(), input.height(), |x, y| {
        let [r, g, b] = input.get_pixel(x, y).0;
        let value = ((299 * r as u32 + 587 * g as u32 + 114 * b as u32 + 500) / 1000) as u8;
        Luma([if flags.invert { 255 - value } else { value }])
    });
    if flags.grow > 0 {
        mask = dilate(&mask, flags.grow);
    }
    if flags.feather > 0 {
        mask = image::imageops::fast_blur(&mask, flags.feather as f32 / 2.);
    }
    mask
}

fn latent_mask(mask: &GrayImage) -> Vec<f32> {
    let (w, h) = mask.dimensions();
    let mut out = vec![0f32; (w * h / 256) as usize];
    for (x, y, v) in mask.enumerate_pixels() {
        let i = (y / 16 * (w / 16) + x / 16) as usize;
        out[i] = out[i].max(v[0] as f32 / 255.);
    }
    out
}

pub(super) struct Canvas {
    pub original: RgbImage,
    matte: GrayImage,
    mask: Vec<f32>,
    differential: bool,
}
pub(super) fn validate_size(width: usize, height: usize) -> Result<()> {
    Ok(tela_hip::dev_block::ImagePlan::validate_canvas(
        width, height,
    )?)
}
impl Canvas {
    pub fn prepare(input: &Input, width: usize, height: usize, diff: &str) -> Result<Self> {
        let (w, h) = (width as u32, height as u32);
        validate_size(width, height)?;
        let original = fit(edit::decode_image(&input.rgb)?, w, h, FilterType::Lanczos3);
        let matte = if let Some(bytes) = &input.mask {
            let mask = fit(edit::decode_image(bytes)?, w, h, FilterType::Nearest);
            matte(&mask, input.modifiers)
        } else {
            GrayImage::from_pixel(w, h, Luma([255]))
        };
        let mask = latent_mask(&matte);
        let differential = match diff {
            "on" => true,
            "off" => false,
            "auto" => mask.iter().any(|v| *v > 0. && *v < 1.),
            _ => return Err("--diff-diffusion expects auto, on or off".into()),
        };
        Ok(Self {
            original,
            matte,
            mask,
            differential,
        })
    }
    pub fn unchanged(&self) -> bool {
        self.mask.iter().all(|v| *v == 0.)
    }
    pub fn latent(&self, state: &mut Session) -> Result<Arc<Vec<f32>>> {
        let (w, h) = self.original.dimensions();
        let key = Sha256::new()
            .chain_update(b"h3-canvas/v1")
            .chain_update(w.to_le_bytes())
            .chain_update(h.to_le_bytes())
            .chain_update(self.original.as_raw())
            .finalize()
            .into();
        if let Some(hit) = state.memory.host.canvas(&key) {
            super::log("canvas_cache=hit");
            return Ok(hit);
        }
        state.memory.enter(super::residency::Phase::Reference);
        let vae = MappedSafeTensors::open(&state.vae_path)?;
        let start = std::time::Instant::now();
        let values = Arc::new(tela_hip::edit_gpu::encode_canvas(
            self.original.as_raw(),
            h as usize,
            w as usize,
            &vae,
        )?);
        if state.memory.resident {
            state
                .memory
                .host
                .remember_canvas(key, values.clone(), state.memory.host_bytes());
        }
        super::log(format!(
            "canvas_cache=miss GPU VAE {w}x{h} in {:.2?}",
            start.elapsed()
        ));
        Ok(values)
    }
    pub fn anchor<'a>(&'a self, z: &'a [f32]) -> Anchor<'a> {
        Anchor {
            clean: z,
            mask: &self.mask,
            differential: self.differential,
        }
    }
    pub fn composite(&self, output: &mut [u8]) {
        assert_eq!(output.len(), self.original.as_raw().len());
        for ((dst, src), m) in output
            .chunks_exact_mut(3)
            .zip(self.original.pixels())
            .zip(self.matte.pixels())
        {
            let alpha = m[0] as u32;
            for c in 0..3 {
                dst[c] =
                    ((src[c] as u32 * (255 - alpha) + dst[c] as u32 * alpha + 127) / 255) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn windows_mask_suffix_and_geometry() {
        let (path, opts) = Modifiers::parse(r"C:\samples\mask.png:invert:grow=2:feather=3").unwrap();
        assert_eq!(path, r"C:\samples\mask.png");
        assert!(opts.invert);
        assert_eq!((opts.grow, opts.feather), (2, 3));
        assert!(Modifiers::parse("a:grow=-1").is_err());
        let src = GrayImage::from_fn(17, 13, |x, y| {
            Luma([if x == 0 && y == 4 { 255 } else { 0 }])
        });
        let dst = dilate(&src, 2);
        assert_eq!(dst.pixels().filter(|p| p[0] == 255).count(), 15);
    }
    #[test]
    fn black_pixels_are_exactly_preserved_including_inside_boundary_cells() {
        let orig = RgbImage::from_pixel(64, 64, image::Rgb([7, 19, 30]));
        let mask = GrayImage::from_fn(64, 64, |x, _| {
            Luma([match x {
                0..=29 => 0,
                30 => 128,
                _ => 255,
            }])
        });
        let scale = latent_mask(&mask);
        assert_eq!(&scale[..4], &[0., 1., 1., 1.]);
        let canvas = Canvas {
            original: orig,
            matte: mask,
            mask: scale,
            differential: false,
        };
        let mut pixels = vec![255; 64 * 64 * 3];
        canvas.composite(&mut pixels);
        assert_eq!(&pixels[87..96], &[7, 19, 30, 131, 137, 143, 255, 255, 255]);
    }
    #[test]
    #[ignore = "host-only full 16 MP mask and PNG roundtrip"]
    fn poster_protected_pixels() {
        use std::io::Cursor;
        let (w, h) = (4096u32, 4096u32);
        let mut seed = 12345u32;
        let orig = RgbImage::from_fn(w, h, |_, _| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let [r, g, b, _] = seed.to_le_bytes();
            image::Rgb([r, g, b])
        });
        let mut source = Cursor::new(Vec::new());
        orig.write_to(&mut source, image::ImageFormat::Png).unwrap();
        let bytes = source.into_inner();
        assert!(bytes.len() > 16 << 20 && edit::validate(&bytes).is_err());
        let mask = GrayImage::from_fn(w, h, |x, y| {
            Luma([if x < 2049 || y == 4095 { 0 } else { 255 }])
        });
        let mut encoded = Cursor::new(Vec::new());
        mask.write_to(&mut encoded, image::ImageFormat::Png)
            .unwrap();
        let input = Input {
            rgb: bytes,
            mask: Some(encoded.into_inner()),
            modifiers: Modifiers::default(),
        };
        let canvas = Canvas::prepare(&input, 4096, 4096, "auto").unwrap();
        assert_eq!(canvas.mask.len(), 256 * 256);
        let mut pixels = vec![133; 3 * 4096 * 4096];
        canvas.composite(&mut pixels);
        for (i, px) in pixels.chunks_exact(3).enumerate() {
            if i % 4096 < 2049 || i / 4096 == 4095 {
                assert_eq!(px, &orig.as_raw()[3 * i..3 * i + 3]);
            } else {
                assert_eq!(px, [133; 3]);
            }
        }
    }
}
