//! Sequential requests sharing a fixed model set, tokenizer and weight caches.
use super::request::{forecast, LocalOptions, LocalRequest};
use super::residency::Memory;
use super::{open_model, studio, BpeTokenizer, MappedSafeTensors};
use serde_json::Value;
use std::path::PathBuf;

pub(super) type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(super) struct Models {
    pub dit_path: PathBuf,
    pub te_path: PathBuf,
    pub vae_path: PathBuf,
    pub tok_dir: PathBuf,
}

impl Models {
    pub fn resolve(args: &[String]) -> Result<Self> {
        let dit_path = studio::model_path(
            args,
            "--checkpoint",
            "TELA_IMAGE_DIT",
            "diffusion_models",
            &[
                "minimax_h3_image_pruned_w4a8.safetensors",
                "minimax_h3_image_pruned_int8_convrot.safetensors",
            ],
        )?;
        let te_path = studio::model_path(
            args,
            "--text-encoder",
            "TELA_TEXT_ENCODER",
            "text_encoders",
            &["qwen3vl_32b_minimax_h3_int8_convrot.safetensors"],
        )?;
        let vae_path = studio::model_path(
            args,
            "--image-vae",
            "TELA_IMAGE_VAE",
            "vae",
            &[
                "minimax_h3_image_vae_fp16.safetensors",
                "ostris_h3_image_vae_fp16.safetensors",
            ],
        )?;
        let tok_dir = studio::tokenizer(args)?;
        Ok(Self {
            dit_path,
            te_path,
            vae_path,
            tok_dir,
        })
    }
}

pub(super) struct Session {
    pub dit_path: PathBuf,
    pub te_path: PathBuf,
    pub vae_path: PathBuf,
    pub tokenizer: BpeTokenizer,
    pub dit: MappedSafeTensors,
    pub memory: Memory,
}

impl Session {
    pub fn open(resident: bool, args: &[String]) -> Result<Self> {
        let ram = super::ram::HostCache::from_args(args, resident)?;
        studio::select_device(args)?;
        let Models {
            dit_path,
            te_path,
            vae_path,
            tok_dir,
        } = Models::resolve(args)?;
        eprintln!("  Tokenizer  {}", tok_dir.display());
        let tokenizer = BpeTokenizer::from_dir(&tok_dir)?;
        let dit = open_model("DiT", &dit_path)?;
        studio::validate_models(&dit, &te_path, &vae_path)?;
        Ok(Self {
            dit_path,
            te_path,
            vae_path,
            tokenizer,
            dit,
            memory: Memory::new(ram, resident),
        })
    }
}

// Only request-local settings may override the startup configuration.
pub(super) fn request(line: &str, defaults: &LocalOptions) -> Result<LocalRequest> {
    let value: Value = serde_json::from_str(line)?;
    let obj = value
        .as_object()
        .ok_or("expected one JSON object per line")?;
    let mut local = defaults.clone();
    let image = &mut local.image;
    if !obj.contains_key("out") {
        return Err("each session request needs an out path".into());
    }
    for (key, v) in obj {
        let text = || -> Result<String> {
            Ok(v.as_str()
                .filter(|s| !s.is_empty() && !s.starts_with("--"))
                .ok_or_else(|| format!("invalid {key}"))?
                .to_owned())
        };
        let unsigned = || {
            v.as_u64()
                .ok_or_else(|| format!("{key} must be an unsigned integer"))
        };
        match key.as_str() {
            "prompt" => image.prompt = text()?,
            "out" => local.out = Some(text()?),
            "dump_latent" => image.dump_latent = Some(text()?),
            "preview_dir" => image.preview.dir = Some(text()?.into()),
            "preview" => image.preview.mode = Some(text()?),
            "noise" => image.noise = text()?,
            "solver" => image.solver = text()?,
            "attention" => {
                image.attention = None;
                super::request::set_attention(&mut image.attention, &text()?)?;
            }
            "canvas" => local.canvas = Some(text()?),
            "mask" => local.mask = Some(text()?),
            "diff_diffusion" => image.differential = Some(text()?),
            "denoise" if v.is_number() => image.denoise = Some(v.to_string().parse()?),
            "forecast" if v.is_number() => image.forecast = forecast(&v.to_string())?,
            "forecast" if matches!(v.as_str(), Some("off" | "audit")) => {
                image.forecast = forecast(&text()?)?
            }
            "ref_edge" => image.ref_edge = unsigned()?.try_into()?,
            "steps" => image.steps = unsigned()?.try_into()?,
            "seed" => image.seed = unsigned()?,
            "refs" => {
                let refs = v
                    .as_array()
                    .ok_or("refs must be a list of local image paths")?;
                if refs.is_empty() || refs.len() > super::edit::MAX_IMAGES {
                    return Err("expected 1..4 refs".into());
                }
                let mut paths = Vec::new();
                for path in refs {
                    paths.push(
                        path.as_str()
                            .filter(|p| !p.starts_with("--") && !p.is_empty())
                            .ok_or("invalid ref path")?
                            .to_owned(),
                    );
                }
                // Historical precedence for repeated references: request first.
                paths.append(&mut local.refs);
                local.refs = paths;
            }
            _ => return Err(format!("unknown session field or invalid value {key}").into()),
        }
    }
    local.validate()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn attention_is_local_to_each_request() {
        let base = LocalOptions::default();
        let run = |mode| request(&format!(r#"{{"out":"x","attention":"{mode}"}}"#), &base);
        assert_eq!(
            run("ck-rdna2").is_ok(),
            cfg!(all(tela_gfx1030, target_os = "linux"))
        );
        assert!(run("ck-int8").is_err());
        assert_eq!(run("bf16").unwrap().image.attention.unwrap().name(), "bf16");
        assert!(request(r#"{"out":"y"}"#, &base)
            .unwrap()
            .image
            .attention
            .is_none());
    }
    #[test]
    fn session_overrides_and_isolation() {
        let base = vec![
            "--prompt".into(),
            "base".into(),
            "--seed".into(),
            "42".into(),
        ];
        let base = LocalOptions::from_cli(&base).unwrap();
        let first = request(
            r#"{"prompt":"a b","out":"a.png","seed":4294979641,"refs":["one","two"],"steps":4}"#,
            &base,
        )
        .unwrap();
        let second = request(r#"{"out":"b.png"}"#, &base).unwrap();
        assert_eq!(
            first.image.noise,
            tela_core::noise::Noise::Gaussian(4294979641)
        );
        assert_eq!(first.image.prompt, "a b");
        assert_eq!(first.refs, ["one", "two"]);
        assert_eq!(first.image.schedule.steps(), 4);
        assert_eq!(second.image.noise, tela_core::noise::Noise::Gaussian(42));
        assert_eq!(second.image.prompt, "base");
        assert_eq!(second.image.schedule.steps(), 6);
        assert!(second.refs.is_empty());
        for invalid in [
            r#"{}"#,
            r#"{"out":"a","seed":-1}"#,
            r#"{"out":"a","blocks":1}"#,
        ] {
            assert!(request(invalid, &base).is_err());
        }
    }
}
