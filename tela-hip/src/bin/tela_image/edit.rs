//! Local image inputs. HTTP uploads are passed as bytes, never as server paths.
use super::ram::Key;
use super::session::Result;
use image::{imageops::FilterType, DynamicImage, ImageDecoder, ImageReader};
use sha2::{Digest, Sha256};
use std::{io::Cursor, sync::Arc};
use tela_core::{
    noise::Noise,
    reference::{RefLatent, VisionPrompt, VISUAL_TIME},
    MappedSafeTensors, SafeTensors,
};
use tela_hip::edit_gpu::PictureFeatures;

pub const MAX_IMAGES: usize = 4;
const MAX_UPLOAD_BYTES: usize = 16 << 20;
// A local 4096² RGB8 PNG can be just over 48 MiB. Keep the HTTP admission limit separate.
const MAX_LOCAL_BYTES: usize = 68 << 20;

pub fn validate(raw: &[u8]) -> Result<()> {
    if raw.len() > MAX_UPLOAD_BYTES {
        return Err("reference exceeds 16 MiB".into());
    }
    validate_local(raw)
}

fn validate_local(raw: &[u8]) -> Result<()> {
    if raw.len() > MAX_LOCAL_BYTES {
        return Err("image exceeds 68 MiB".into());
    }
    if raw.starts_with(b"\x89PNG\r\n\x1a\n")
        || raw.starts_with(&[0xff, 0xd8, 0xff])
        || (raw.starts_with(b"RIFF") && raw.get(8..12) == Some(b"WEBP"))
    {
        Ok(())
    } else {
        Err("expected PNG, JPEG or WebP reference".into())
    }
}

pub fn read_image(path: &str) -> Result<Vec<u8>> {
    if std::fs::metadata(path)?.len() > MAX_LOCAL_BYTES as u64 {
        return Err("image exceeds 68 MiB".into());
    }
    let bytes = std::fs::read(path)?;
    validate_local(&bytes)?;
    Ok(bytes)
}

fn picture_key(raw: &[u8], edge: u32) -> Key {
    Sha256::new()
        .chain_update(b"h3-image/rgb/v1")
        .chain_update(edge.to_le_bytes())
        .chain_update(raw)
        .finalize()
        .into()
}
pub fn condition_key(keys: &[Key], ids: &[u32], layers: usize) -> Key {
    let mut hash = Sha256::new();
    hash.update(b"h3-image/condition/v1");
    hash.update((layers as u64).to_le_bytes());
    hash.update((keys.len() as u32).to_le_bytes());
    for key in keys {
        hash.update(key);
    }
    for id in ids {
        hash.update(id.to_le_bytes());
    }
    hash.finalize().into()
}
pub fn decode_image(raw: &[u8]) -> Result<DynamicImage> {
    validate_local(raw)?;
    let mut decoder = ImageReader::new(Cursor::new(raw))
        .with_guessed_format()?
        .into_decoder()?;
    let (w, h) = decoder.dimensions();
    if w == 0 || h == 0 || w as u64 * h as u64 > 32_000_000 {
        return Err("reference exceeds 32 megapixels".into());
    }
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    Ok(image)
}

#[derive(Clone, Copy, Debug)]
pub(super) enum ReferenceSize {
    Edge(u32),
    Area(f64),
}
impl ReferenceSize {
    fn key(self, raw: &[u8]) -> Key {
        match self {
            Self::Edge(edge) => picture_key(raw, edge),
            Self::Area(mp) => Sha256::new()
                .chain_update(b"h3-image/rgb-area/v1")
                .chain_update(mp.to_bits().to_le_bytes())
                .chain_update(raw)
                .finalize()
                .into(),
        }
    }
    fn dimensions(self, w: u32, h: u32) -> Result<(u32, u32)> {
        if w == 0 || h == 0 {
            return Err("invalid reference dimensions".into());
        }
        let ratio = match self {
            Self::Edge(edge) => edge as f64 / w.max(h) as f64,
            // The patch budget limits area, not the aspect ratio. Cap the
            // longer axis before rounding even for panoramic photographs.
            Self::Area(mp) => (mp * 1024. * 1024. / (w as f64 * h as f64))
                .sqrt()
                .min(4096. / w.max(h) as f64),
        }
        .min(1.);
        let side = |n: u32| ((n as f64 * ratio / 32.).round_ties_even() as u32 * 32).max(64);
        let (mut width, mut height) = (side(w), side(h));
        // Nearest-grid rounding at ~1 MP can cross 1024 tokens. Choose
        // the smaller aspect error when reducing one axis by a patch.
        while (width / 32) * (height / 32) > 1024 {
            let error = |x: u32, y: u32| (x as i64 * h as i64 - y as i64 * w as i64).unsigned_abs();
            if width > 64
                && (height == 64 || error(width - 32, height) <= error(width, height - 32))
            {
                width -= 32;
            } else {
                height -= 32;
            }
        }
        Ok((width, height))
    }
}
fn decode(raw: &[u8], size: ReferenceSize) -> Result<image::RgbImage> {
    let image = decode_image(raw)?;
    let dims = size.dimensions(image.width(), image.height())?;
    Ok(image::imageops::resize(
        &image.into_rgb8(),
        dims.0,
        dims.1,
        FilterType::Lanczos3,
    ))
}

fn load_features(file: &SafeTensors, i: usize) -> Result<PictureFeatures> {
    let name = |k: &str| format!("ref.{i}.{k}");
    let grid = file.i32(&name("grid"))?;
    let shape = &file.meta(&name("latent"))?.shape;
    if grid.len() != 2 || shape.len() != 3 || shape[0] != 24 {
        return Err("bad feature shape".into());
    }
    let tensor = |k: &str| file.f32(&name(k)).map(Arc::new);
    let features = PictureFeatures {
        grid: [grid[0] as usize, grid[1] as usize],
        latent_shape: [shape[1], shape[2]],
        merged: tensor("merged")?,
        deep: [tensor("deep0")?, tensor("deep1")?, tensor("deep2")?],
        latent: file.f32(&name("latent"))?,
    };
    features.validate()?;
    Ok(features)
}

fn augmented(feature: &PictureFeatures, noise: Noise) -> RefLatent {
    let seed = match noise {
        Noise::Gaussian(v) => v,
        Noise::Uniform(v) => v as u64,
    };
    let mut values = feature.latent.clone();
    for (v, n) in values
        .iter_mut()
        .zip(Noise::Gaussian(seed).generate(feature.latent.len()))
    {
        *v = VISUAL_TIME * *v + (1. - VISUAL_TIME) * n;
    }
    RefLatent {
        height: feature.latent_shape[0],
        width: feature.latent_shape[1],
        values,
    }
}

pub fn prepare(
    state: &mut super::Session,
    size: ReferenceSize,
    features_path: Option<&str>,
    images: &[Vec<u8>],
    prompt: &str,
    noise: Noise,
    layers: usize,
) -> Result<(VisionPrompt, Vec<RefLatent>, Option<Key>)> {
    let mut tokens = VisionPrompt::default();
    let mut refs = Vec::new();
    let mut keys = Vec::new();
    let mut pixels = None;
    let mut patches = 0;
    let features = if let Some(path) = features_path {
        if !images.is_empty() {
            return Err("use either --ref or --ref-features".into());
        }
        let data = std::fs::read(path)?;
        let fingerprint: Key = Sha256::digest(&data).into();
        let file = SafeTensors::from_bytes(data)?;
        if file.i32("rocm_encoder_version").ok().as_deref() != Some(&[1]) {
            return Err("unversioned reference features".into());
        }
        Some((file, fingerprint))
    } else {
        None
    };
    let count = features.as_ref().map_or(images.len(), |(file, _)| {
        file.names().filter(|n| n.ends_with(".latent")).count()
    });
    if count > MAX_IMAGES || features.is_some() && count == 0 {
        return Err("expected 1..4 references".into());
    }
    let mut loaded = Vec::<Arc<PictureFeatures>>::new();
    for i in 0..count {
        let key = match &features {
            Some((_, digest)) => Sha256::new()
                .chain_update(b"h3-image/feature-file/v1")
                .chain_update(digest)
                .chain_update([i as u8])
                .finalize()
                .into(),
            None => size.key(&images[i]),
        };
        let feature = if let Some(hit) = state.memory.host.picture(&key) {
            super::log(format!("reference_cache=hit picture={}", i + 1));
            hit
        } else if let Some(earlier) = keys.iter().position(|k| k == &key) {
            loaded[earlier].clone()
        } else {
            super::log(format!("reference_cache=miss picture={}", i + 1));
            let f = if let Some((file, _)) = &features {
                load_features(file, i)?
            } else {
                let img = tela_hip::measure::timed(
                    |c| &mut c.reference_preprocess,
                    || decode(&images[i], size),
                )?;
                let (w, h) = (img.width() as usize, img.height() as usize);
                if patches + h * w / 1024 > 1024 {
                    return Err("too many reference patches, reduce --ref-edge".into());
                }
                if pixels.is_none() {
                    state.memory.enter(super::residency::Phase::Reference);
                    pixels = Some((
                        MappedSafeTensors::open(&state.vae_path)?,
                        MappedSafeTensors::open(&state.te_path)?,
                    ));
                }
                let (vae, te) = pixels.as_ref().unwrap();
                tela_hip::edit_gpu::encode_reference(img.as_raw(), h, w, vae, te)?
            };
            let f = Arc::new(f);
            if state.memory.resident {
                state
                    .memory
                    .host
                    .remember_picture(key, f.clone(), state.memory.host_bytes());
            }
            f
        };
        super::log(format!(
            "reference_geometry picture={} width={} height={} visual_rows={} latent_rows={}",
            i + 1,
            feature.latent_shape[1] * 16,
            feature.latent_shape[0] * 16,
            feature.grid[0] * feature.grid[1],
            feature.latent_shape[0] * feature.latent_shape[1] / 4
        ));
        patches += feature.latent_shape[0] * feature.latent_shape[1] / 4;
        if patches > 1024 {
            return Err("too many reference patches, reduce --ref-edge".into());
        }
        tokens.text(&state.tokenizer.encode(&format!("Picture {}: ", i + 1)));
        tokens.picture_shared(
            feature.grid[0],
            feature.grid[1],
            feature.merged.clone(),
            feature.deep.clone(),
        )?;
        refs.push(augmented(&feature, noise));
        keys.push(key);
        loaded.push(feature);
    }
    let instruction = state.tokenizer.encode(prompt);
    if !refs.is_empty() {
        if instruction.is_empty() {
            return Err("reference edit requires a tokenized instruction".into());
        }
        super::log(format!(
            "edit_instruction rows={} prefix_rows={}",
            instruction.len(),
            tokens.ids.len()
        ));
    }
    tokens.text(&instruction);
    if !refs.is_empty() && tokens.ids.len() > 1536 {
        return Err("too many vision/text tokens, reduce --ref-edge".into());
    }
    let key = (!refs.is_empty()).then(|| condition_key(&keys, &tokens.ids, layers));
    Ok((tokens, refs, key))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conditioned_keys_preserve_order_and_ignore_seed() {
        let a = picture_key(b"first", 192);
        let b = picture_key(b"second", 192);
        assert_ne!(a, picture_key(b"first", 320));
        let key = condition_key(&[a, b], &[1, 2], 50);
        for other in [
            condition_key(&[b, a], &[1, 2], 50),
            condition_key(&[a, b], &[2, 1], 50),
            condition_key(&[a, b], &[1, 2], 49),
        ] {
            assert_ne!(key, other);
        }
        let f = PictureFeatures {
            grid: [1, 1],
            merged: Arc::new(vec![0.; 5120]),
            deep: std::array::from_fn(|_| Arc::new(vec![0.; 5120])),
            latent_shape: [2, 2],
            latent: vec![1.; 96],
        };
        let first = augmented(&f, Noise::Gaussian(12345));
        assert_ne!(first.values, augmented(&f, Noise::Gaussian(12346)).values);
        assert_eq!(first.values, augmented(&f, Noise::Gaussian(12345)).values);
        assert_eq!(f.latent, vec![1.; 96]);
    }
    #[test]
    fn portrait_area_respects_aspect_ratio_and_separates_cache_keys() {
        use ReferenceSize::*;
        assert_eq!(Edge(320).dimensions(852, 1505).unwrap(), (192, 320));
        assert_eq!(Area(0.92).dimensions(852, 1505).unwrap(), (736, 1312));
        assert_eq!(Area(0.92).dimensions(1505, 852).unwrap(), (1312, 736));
        assert_eq!(Area(0.92).dimensions(192, 320).unwrap(), (192, 320));
        assert_eq!(Area(1.).dimensions(2048, 2048).unwrap(), (1024, 1024));
        assert_eq!(Area(0.92).dimensions(8192, 64).unwrap(), (4096, 64));
        for w in [64, 255, 481, 768, 1024, 1920, 4096, 8192, 32768] {
            for h in [64, 256, 481, 825, 1080, 2048, 4096, 8192] {
                let (x, y) = Area(1.).dimensions(w, h).unwrap();
                assert!((64..=4096).contains(&x) && (64..=4096).contains(&y));
                assert!(x % 32 == 0 && y % 32 == 0 && x * y / 1024 <= 1024);
            }
        }
        assert_ne!(Area(0.92).key(b"x"), Edge(320).key(b"x"));
        assert_ne!(Area(0.92).key(b"x"), Area(0.5).key(b"x"));
        assert_ne!(
            condition_key(&[Area(0.92).key(b"x")], &[5, 9], 50),
            condition_key(&[Edge(320).key(b"x")], &[5, 9], 50)
        );
    }
    #[test]
    fn decode_preserves_reference_order_and_shape() {
        let mut raw = Cursor::new(Vec::new());
        let input = image::RgbImage::from_pixel(320, 160, image::Rgb([17, 23, 127]));
        input.write_to(&mut raw, image::ImageFormat::Png).unwrap();
        let out = decode(raw.get_ref(), ReferenceSize::Edge(192)).unwrap();
        assert_eq!(out.dimensions(), (192, 96));
        assert_eq!(out.get_pixel(0, 0).0, [17, 23, 127]);
        assert!(decode(b"not an image", ReferenceSize::Edge(192)).is_err());
    }
}
