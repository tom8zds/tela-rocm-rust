//! Cross-process cache for the final, seed-independent prompt conditioning.
//! Video entries also cover all three position axes and every Qwen visual input.
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;
use tela_core::{block::HIDDEN, reference::VisionPrompt};

// Bump this namespace whenever text tower/refiner math or the payload changes.
const VERSION: &[u8] = b"tela/hip-qwen-i8/refiner-bf16-no-rope/f32le/v3";

pub(super) struct Entry {
    path: PathBuf,
    key: [u8; 32],
    bytes: usize,
}

fn model_id(hash: &mut Sha256, path: &Path) -> io::Result<()> {
    let path = path.canonicalize()?;
    let meta = path.metadata()?;
    let stamp = meta
        .modified()?
        .duration_since(UNIX_EPOCH)
        .map_err(io::Error::other)?;
    let name = path.as_os_str().as_encoded_bytes();
    hash.update((name.len() as u64).to_le_bytes());
    hash.update(name);
    hash.update(meta.len().to_le_bytes());
    hash.update(stamp.as_nanos().to_le_bytes());
    Ok(())
}

impl Entry {
    pub(super) fn new(
        dir: &Path,
        te: &Path,
        dit: &Path,
        layers: usize,
        ids: &[u32],
    ) -> io::Result<Self> {
        let mut hash = Sha256::new();
        hash.update(VERSION);
        model_id(&mut hash, te)?;
        model_id(&mut hash, dit)?;
        hash.update((layers as u64).to_le_bytes());
        for id in ids {
            hash.update(id.to_le_bytes());
        }
        let key = hash.finalize();
        let bytes = ids
            .len()
            .checked_mul(HIDDEN * 4)
            .filter(|&n| n <= usize::MAX - 32)
            .ok_or_else(|| io::Error::other("conditioning too large"))?;
        Ok(Self {
            path: dir.join(format!("{key:x}.bin")),
            key: key.into(),
            bytes,
        })
    }

    /// The same placeholder IDs can refer to completely different media. Hash
    /// the actual feature grids consumed by the tower, including deep stacks.
    /// The VAE reference latents and seed never enter this computation.
    pub(super) fn video(
        dir: &Path,
        te: &Path,
        dit: &Path,
        layers: usize,
        prompt: &VisionPrompt,
    ) -> io::Result<Self> {
        let base = Self::new(dir, te, dit, layers, &prompt.ids)?;
        let mut hash = Sha256::new()
            .chain_update(b"video/qwen-features/v1")
            .chain_update(base.key);
        hash.update((prompt.ids.len() as u64).to_le_bytes());
        for pos in &prompt.positions {
            for &x in pos {
                hash.update((x as u64).to_le_bytes());
            }
        }
        for &tag in &prompt.tags {
            hash.update(tag.to_le_bytes());
        }
        for span in &prompt.spans {
            for x in [span.start, span.height, span.width] {
                hash.update((x as u64).to_le_bytes());
            }
            for values in std::iter::once(&span.merged).chain(&span.deep) {
                hash.update((values.len() as u64).to_le_bytes());
                for part in values.chunks(1024) {
                    let mut bytes = [0u8; 4096];
                    for (dst, value) in bytes.chunks_exact_mut(4).zip(part) {
                        dst.copy_from_slice(&value.to_le_bytes());
                    }
                    hash.update(&bytes[..part.len() * 4]);
                }
            }
        }
        let key = hash.finalize();
        Ok(Self {
            path: dir.join(format!("{key:x}.bin")),
            key: key.into(),
            bytes: base.bytes,
        })
    }

    /// Start from the existing video identity, preserving every visual
    /// feature and position. Never read or publish a base entry on this path.
    pub(super) fn with_refiner(self, fingerprint: [u8; 32]) -> Self {
        let key = Sha256::new()
            .chain_update(b"video/lightx2v-refined/v1")
            .chain_update(self.key)
            .chain_update(fingerprint)
            .finalize();
        Self {
            path: self.path.with_file_name(format!("{key:x}.bin")),
            key: key.into(),
            bytes: self.bytes,
        }
    }

    fn checksum(&self, bytes: &[u8]) -> [u8; 32] {
        Sha256::new()
            .chain_update(self.key)
            .chain_update(bytes)
            .finalize()
            .into()
    }

    fn read(&self) -> io::Result<Option<Vec<f32>>> {
        let mut file = match File::open(&self.path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            result => result?,
        };
        if file.metadata()?.len() != (self.bytes + 32) as u64 {
            return Ok(None);
        }
        let mut checksum = [0; 32];
        file.read_exact(&mut checksum)?;
        let mut bytes = vec![0; self.bytes];
        file.read_exact(&mut bytes)?;
        if self.checksum(&bytes) != checksum {
            return Ok(None);
        }
        let values: Vec<_> = bytes
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        Ok(values.iter().all(|x| x.is_finite()).then_some(values))
    }

    fn write(&self, values: &[f32]) -> io::Result<()> {
        if values.len() != self.bytes / 4 || !values.iter().all(|x| x.is_finite()) {
            return Err(io::Error::other("invalid conditioning"));
        }
        let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        fs::create_dir_all(self.path.parent().unwrap())?;
        let tmp = self
            .path
            .with_extension(format!("{}.tmp", std::process::id()));
        let mut file = OpenOptions::new().create_new(true).write(true).open(&tmp)?;
        let result = (|| {
            file.write_all(&self.checksum(&bytes))?;
            file.write_all(&bytes)?;
            drop(file);
            fs::rename(&tmp, &self.path)
        })();
        if result.is_err() {
            let _ = fs::remove_file(tmp);
        }
        result
    }

    pub(super) fn get_or_encode<E>(
        &self,
        encode: impl FnOnce() -> Result<Vec<f32>, E>,
    ) -> Result<Vec<f32>, E> {
        match self.read() {
            Ok(Some(values)) => {
                println!("prompt_cache=hit");
                return Ok(values);
            }
            Ok(None) => println!("prompt_cache=miss"),
            Err(e) => eprintln!("prompt_cache=read_error {e}"),
        }
        let values = encode()?;
        if let Err(e) = self.write(&values) {
            eprintln!("prompt_cache=write_error {e}");
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::SystemTime;

    #[test]
    #[ignore = "read-only TELA_VIDEO_DIT, TELA_VIDEO_LORA and TELA_TEXT_ENCODER, no GPU"]
    fn lightx2v_cache_identity() -> super::super::session::Result<()> {
        use tela_hip::video_lora::Adapter;
        let path = |k| {
            std::env::var_os(k)
                .map(PathBuf::from)
                .ok_or("missing cache fixture")
        };
        let dit = path("TELA_VIDEO_DIT")?;
        let te = path("TELA_TEXT_ENCODER")?;
        let file = path("TELA_VIDEO_LORA")?;
        let dir = std::env::temp_dir().join(format!(
            "tela-branch-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
        ));
        let mut prompt = VisionPrompt::default();
        prompt.text(&[1, 2, 3]);
        let base = || Entry::video(&dir, &te, &dit, 50, &prompt);
        let cache = |strength: f32| -> super::super::session::Result<Entry> {
            let lora = Adapter::open(&file, strength)?;
            let fingerprint = lora.refiner_fingerprint()?;
            if strength == 1. {
                if let Ok(expected) = std::env::var("TPES_REFINER_SHA256") {
                    assert_eq!(
                        fingerprint
                            .iter()
                            .map(|b| format!("{b:02x}"))
                            .collect::<String>(),
                        expected
                    );
                }
            }
            Ok(base()?.with_refiner(fingerprint))
        };
        let values = vec![0.25f32; prompt.ids.len() * HIDDEN];
        let first = cache(1.)?;
        assert!(first.read()?.is_none());
        first.get_or_encode(|| Ok::<_, io::Error>(values.clone()))?;
        let start = std::time::Instant::now();
        let restored =
            cache(1.)?.get_or_encode(|| Err(io::Error::other("unexpected re-encode")))?;
        let elapsed = start.elapsed();
        assert_eq!(values, restored);
        assert!(cache(f32::from_bits(1f32.to_bits() + 1))?.read()?.is_none());
        assert!(base()?.read()?.is_none());
        fs::remove_dir_all(&dir)?;
        eprintln!("TPES_LIGHTX_CACHE synthetic_values=true hit=true adjacent_strength_miss=true base_miss=true lookup_ms={:.3}",elapsed.as_secs_f64()*1e3);
        Ok(())
    }

    #[test]
    fn prompt_cache_keys_and_recovery() -> io::Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "tela-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir)?;
        let te = dir.join("te");
        let dit = dir.join("dit");
        fs::write(&te, b"te")?;
        fs::write(&dit, b"dit")?;
        let entry = |layers, ids: &[u32]| Entry::new(&dir, &te, &dit, layers, ids);
        let cache = entry(50, &[1, 2])?;
        let values: Vec<_> = (0..HIDDEN * 2).map(|i| (i as f32 - 600.0) / 7.0).collect();
        assert_eq!(
            cache.get_or_encode(|| Ok::<_, io::Error>(values.clone()))?,
            values
        );
        let hit =
            entry(50, &[1, 2])?.get_or_encode(|| Err(io::Error::other("unexpected encode")))?;
        assert!(hit
            .iter()
            .zip(&values)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(entry(49, &[1, 2])?.read()?.is_none());
        assert!(entry(50, &[2, 1])?.read()?.is_none());
        let mut damaged = fs::read(&cache.path)?;
        damaged[64] ^= 1;
        fs::write(&cache.path, damaged)?;
        assert!(cache.read()?.is_none());
        cache.get_or_encode(|| Ok::<_, io::Error>(values.clone()))?;
        assert_eq!(cache.read()?.unwrap(), values);
        fs::write(&cache.path, b"truncated")?;
        assert!(cache.read()?.is_none());
        fs::write(&te, b"other text encoder")?;
        let changed_te = entry(50, &[1, 2])?;
        assert_ne!(changed_te.key, cache.key);
        fs::write(&dit, b"new refiner weights")?;
        assert_ne!(entry(50, &[1, 2])?.key, changed_te.key);
        let mut prompt = VisionPrompt::default();
        prompt.text(&[1, 2]);
        let video = |p: &VisionPrompt| Entry::video(&dir, &te, &dit, 50, p);
        let text_key = video(&prompt)?.key;
        assert_ne!(text_key, entry(50, &prompt.ids)?.key);
        let base = video(&prompt)?;
        base.write(&values)?;
        let turbo = video(&prompt)?.with_refiner([1; 32]);
        assert_ne!(base.key, turbo.key);
        assert!(turbo.read()?.is_none());
        let adapted = vec![0.75; values.len()];
        turbo.get_or_encode(|| Ok::<_, io::Error>(adapted.clone()))?;
        let repeated = video(&prompt)?.with_refiner([1; 32]);
        assert_eq!(
            repeated.get_or_encode(|| Err(io::Error::other("unexpected adapter encode")))?,
            adapted
        );
        assert!(video(&prompt)?.with_refiner([2; 32]).read()?.is_none());
        assert_eq!(base.read()?.unwrap(), values);
        fs::copy(&base.path, &turbo.path)?;
        assert!(turbo.read()?.is_none());
        prompt.positions[1][2] += 1;
        assert_ne!(text_key, video(&prompt)?.key);
        let features = vec![0.5f32; tela_core::text_encoder::TE_HIDDEN];
        prompt
            .picture(
                1,
                1,
                features.clone(),
                std::array::from_fn(|_| features.clone()),
            )
            .map_err(io::Error::other)?;
        let key = video(&prompt)?.key;
        let adapter_key = video(&prompt)?.with_refiner([1; 32]).key;
        for i in 0..4 {
            let span = &mut prompt.spans[0];
            let buf = if i == 0 {
                &mut span.merged
            } else {
                &mut span.deep[i - 1]
            };
            std::sync::Arc::make_mut(buf)[1025] = 1.;
            assert_ne!(video(&prompt)?.key, key);
            assert_ne!(video(&prompt)?.with_refiner([1; 32]).key, adapter_key);
            let span = &mut prompt.spans[0];
            let buf = if i == 0 {
                &mut span.merged
            } else {
                &mut span.deep[i - 1]
            };
            std::sync::Arc::make_mut(buf)[1025] = 0.5;
        }
        assert_eq!(video(&prompt)?.key, key);
        fs::remove_dir_all(dir)
    }
}
