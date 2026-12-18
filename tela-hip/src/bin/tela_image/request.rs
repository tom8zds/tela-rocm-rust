//! Image options are resolved at the protocol boundary. The renderer gets
//! a checked, self-contained request with no argv or JSON lookup semantics.
use super::{canvas, edit, progress::PreviewOptions, ram, session::Result, str_arg};
use tela_core::{
    noise::Noise,
    schedule::{Forecast, Schedule, Solver},
};
use tela_hip::dev_block::Attention;

#[derive(Clone)]
pub(super) struct Options {
    pub prompt: String,
    pub width: usize,
    pub height: usize,
    pub noise: String,
    pub seed: u64,
    pub steps: usize,
    pub solver: String,
    pub forecast: Forecast,
    pub preview: PreviewOptions,
    pub dump_latent: Option<String>,
    pub attention: Option<Attention>,
    pub vram_limit: Option<usize>,
    pub blocks: usize,
    pub te_layers: usize,
    pub vae_layers: usize,
    pub ref_edge: u32,
    pub ref_area_mp: Option<f64>,
    pub denoise: Option<f32>,
    pub differential: Option<String>,
}

#[derive(Debug)]
pub(super) struct ImageRequest {
    pub prompt: String,
    pub width: usize,
    pub height: usize,
    pub noise: Noise,
    pub schedule: Schedule,
    pub forecast: Forecast,
    pub preview: PreviewOptions,
    pub dump_latent: Option<String>,
    pub attention: Option<Attention>,
    pub vram_limit: Option<usize>,
    pub blocks: usize,
    pub te_layers: usize,
    pub vae_layers: usize,
    pub ref_edge: u32,
    pub ref_area_mp: Option<f64>,
    pub differential: String,
}

// File paths belong only to the local CLI, Studio and stdin protocols.
#[derive(Clone, Default)]
pub(super) struct LocalOptions {
    pub image: Options,
    pub out: Option<String>,
    pub refs: Vec<String>,
    pub features: Option<String>,
    pub canvas: Option<String>,
    pub mask: Option<String>,
}
pub(super) struct LocalRequest {
    pub image: ImageRequest,
    pub out: String,
    pub refs: Vec<String>,
    pub features: Option<String>,
    pub canvas: Option<String>,
    pub mask: Option<(String, canvas::Modifiers)>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            prompt: "a cat".into(),
            width: 128,
            height: 128,
            noise: "gaussian".into(),
            seed: 12345,
            steps: 6,
            solver: "euler".into(),
            forecast: Forecast::Off,
            preview: PreviewOptions::default(),
            dump_latent: None,
            attention: None,
            vram_limit: None,
            blocks: 50,
            te_layers: 50,
            vae_layers: 0,
            ref_edge: 320,
            ref_area_mp: None,
            denoise: None,
            differential: None,
        }
    }
}

pub(super) fn image_attention_modes(
    build: &str,
    device: &str,
    linux: bool,
) -> &'static [&'static str] {
    match (build, device) {
        ("gfx1030", "gfx1030") if linux => &["bf16", "ck-rdna2"],
        ("gfx1030", "gfx1030") => &["bf16"],
        ("gfx1100", "gfx1100") => &["bf16", "bf16-wmma", "bf16-compensated", "int8"],
        _ => &[],
    }
}

pub(super) fn check_attention(mode: Attention, editing: bool) -> Result<()> {
    let arch = env!("TELA_COMPILED_ARCH");
    if mode == Attention::KitchenRdna2 && editing {
        return Err("ck-rdna2 is for H3 text-to-image only, without references or canvas".into());
    }
    if !image_attention_modes(arch, arch, cfg!(target_os = "linux")).contains(&mode.name()) {
        return Err(format!(
            "image attention {} unavailable on {arch}. Use BF16 on gfx1030. ck-rdna2 requires Linux gfx1030 and --int8-attention requires gfx1100.",
            mode.name()
        ).into());
    }
    Ok(())
}

pub(super) fn set_attention(current: &mut Option<Attention>, name: &str) -> Result<()> {
    if name == "auto" {
        return Ok(());
    }
    let mode = name.parse()?;
    check_attention(mode, false)?;
    if current.is_some_and(|old| old != mode) {
        return Err("conflicting image attention settings".into());
    }
    *current = Some(mode);
    Ok(())
}

fn native_attention(args: &[String]) -> Result<Option<Attention>> {
    let mut mode = None;
    for (i, flag) in args.iter().enumerate() {
        match flag.as_str() {
            "--int8-attention" => set_attention(&mut mode, "int8")?,
            "--quant" => {
                let name = args
                    .get(i + 1)
                    .and_then(|v| v.strip_prefix("attn="))
                    .ok_or("native --quant expects attn=MODE")?;
                set_attention(&mut mode, name)?;
            }
            "--attention" => return Err("use --quant attn=MODE for rendering".into()),
            _ if flag.starts_with("--quant=") => return Err("use --quant attn=MODE".into()),
            _ => (),
        }
    }
    Ok(mode)
}

impl Options {
    pub fn from_cli(args: &[String], default_size: Option<usize>) -> Result<Self> {
        let value = |key: &str| -> Result<Option<String>> {
            match args.iter().position(|s| s == key) {
                None => Ok(None),
                Some(i) => Ok(Some(
                    args.get(i + 1)
                        .filter(|v| !v.starts_with("--"))
                        .ok_or_else(|| format!("{key} needs a value"))?
                        .clone(),
                )),
            }
        };
        let number = |key: &str, default| -> Result<usize> {
            Ok(value(key)?
                .map(|v| v.parse())
                .transpose()?
                .unwrap_or(default))
        };
        let base = Self::default();
        let side = number("--size", default_size.unwrap_or(base.width))?;
        Ok(Self {
            prompt: value("--prompt")?.unwrap_or(base.prompt),
            width: number("--width", side)?,
            height: number("--height", side)?,
            noise: value("--noise")?.unwrap_or(base.noise),
            seed: value("--seed")?
                .map(|v| v.parse())
                .transpose()?
                .unwrap_or(base.seed),
            steps: number("--steps", base.steps)?,
            solver: value("--solver")?.unwrap_or(base.solver),
            forecast: value("--forecast")?
                .as_deref()
                .map(forecast)
                .transpose()?
                .unwrap_or(base.forecast),
            preview: PreviewOptions::from_args(args)?,
            dump_latent: value("--dump-latent")?,
            attention: native_attention(args)?,
            vram_limit: value("--vram-budget")?
                .filter(|v| v != "auto")
                .map(|v| ram::parse_limit(&v, 0))
                .transpose()?,
            blocks: number("--blocks", base.blocks)?,
            te_layers: number("--te-layers", base.te_layers)?,
            vae_layers: number("--vae-layers", base.vae_layers)?,
            ref_edge: number("--ref-edge", base.ref_edge as usize)?.try_into()?,
            ref_area_mp: None,
            denoise: value("--denoise")?.map(|v| v.parse()).transpose()?,
            differential: value("--diff-diffusion")?,
        })
    }
    pub fn validate(self, canvas: bool) -> Result<ImageRequest> {
        if let Some(mode) = self.attention {
            check_attention(mode, canvas)?;
        }
        let noise = Noise::from_parts(&self.noise, self.seed)?;
        let mut schedule = Schedule::new(self.steps, self.forecast)?;
        schedule.solver = match self.solver.as_str() {
            "euler" => Solver::Euler,
            "res_multistep" => Solver::ResMultistep,
            _ => return Err("--solver expects euler or res_multistep".into()),
        };
        if canvas {
            schedule = schedule.for_canvas(self.denoise.unwrap_or(1.))?;
        } else if self.denoise.is_some() || self.differential.is_some() {
            return Err("--denoise and --diff-diffusion require --canvas".into());
        }
        let differential = self.differential.unwrap_or_else(|| "auto".into());
        if !matches!(differential.as_str(), "auto" | "on" | "off") {
            return Err("--diff-diffusion expects auto, on or off".into());
        }
        if !(64..=1024).contains(&self.ref_edge) || self.ref_edge % 32 != 0 {
            return Err("--ref-edge expects a multiple of 32 in 64..1024".into());
        }
        if self
            .ref_area_mp
            .is_some_and(|mp| !mp.is_finite() || !(1. / 256.0..=1.0).contains(&mp))
        {
            return Err("reference area must be in 0.00390625..=1mp".into());
        }
        let align = |v: usize| {
            v.checked_next_multiple_of(32)
                .filter(|&n| n != 0)
                .ok_or("invalid image dimensions")
        };
        let (width, height) = (align(self.width)?, align(self.height)?);
        if width
            .checked_mul(height)
            .is_none_or(|n| n > i32::MAX as usize)
        {
            return Err("image dimensions overflow".into());
        }
        if canvas {
            canvas::validate_size(width, height)?;
        }
        if (width, height) != (self.width, self.height) {
            eprintln!(
                "size {}x{} is not a multiple of 32, using {width}x{height}",
                self.width, self.height
            );
        }
        self.preview.validate()?;
        Ok(ImageRequest {
            prompt: self.prompt,
            width,
            height,
            noise,
            schedule,
            forecast: self.forecast,
            preview: self.preview,
            dump_latent: self.dump_latent,
            attention: self.attention,
            vram_limit: self.vram_limit,
            blocks: self.blocks,
            te_layers: self.te_layers,
            vae_layers: self.vae_layers,
            ref_edge: self.ref_edge,
            ref_area_mp: self.ref_area_mp,
            differential,
        })
    }
}

pub(super) fn forecast(v: &str) -> Result<Forecast> {
    Ok(match v {
        "off" => Forecast::Off,
        "audit" => Forecast::Audit,
        limit => Forecast::Adaptive(limit.parse()?),
    })
}
impl LocalOptions {
    pub fn from_cli(args: &[String]) -> Result<Self> {
        let file = |key: &str| -> Result<Option<String>> {
            let path = str_arg(args, key);
            if args.iter().any(|v| v == key)
                && path
                    .as_ref()
                    .is_none_or(|v| v.is_empty() || v.starts_with("--"))
            {
                return Err(format!("{key} needs a value").into());
            }
            Ok(path)
        };
        let mut refs = Vec::new();
        for (i, key) in args.iter().enumerate() {
            if key == "--ref" {
                refs.push(
                    args.get(i + 1)
                        .filter(|v| !v.is_empty() && !v.starts_with("--"))
                        .ok_or("--ref needs an image")?
                        .clone(),
                );
            }
        }
        Ok(Self {
            image: Options::from_cli(args, None)?,
            out: file("--out")?,
            refs,
            features: file("--ref-features")?,
            canvas: file("--canvas")?,
            mask: file("--mask")?,
        })
    }
    pub fn validate(self) -> Result<LocalRequest> {
        if self.refs.len() > edit::MAX_IMAGES {
            return Err("at most four --ref images".into());
        }
        if self.features.is_some() && !self.refs.is_empty() {
            return Err("use either --ref or --ref-features".into());
        }
        if self.mask.is_some() && self.canvas.is_none() {
            return Err("--mask requires --canvas".into());
        }
        let mask = self
            .mask
            .as_deref()
            .map(canvas::Modifiers::parse)
            .transpose()?
            .map(|(p, m)| (p.to_owned(), m));
        if let Some(mode) = self.image.attention {
            check_attention(mode, !self.refs.is_empty() || self.features.is_some())?;
        }
        let image = self.image.validate(self.canvas.is_some())?;
        super::image_check::validate_target(
            image.width,
            image.height,
            !self.refs.is_empty() || self.features.is_some(),
        )?;
        Ok(LocalRequest {
            image,
            out: self.out.unwrap_or_else(|| "tela.png".into()),
            refs: self.refs,
            features: self.features,
            canvas: self.canvas,
            mask,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cli(s: &str) -> Result<LocalRequest> {
        LocalOptions::from_cli(&s.split_whitespace().map(str::to_owned).collect::<Vec<_>>())?
            .validate()
    }
    #[test]
    fn native_defaults_and_precedence() {
        let req = cli("").unwrap();
        assert_eq!((req.image.width, req.image.height), (128, 128));
        assert_eq!(req.image.noise, Noise::Gaussian(12345));
        assert_eq!(req.image.schedule.steps(), 6);
        assert_eq!(req.image.schedule.solver, Solver::Euler);
        assert_eq!(req.out, "tela.png");
        let req=cli("--size 512 --width 513 --seed 8 --seed 10 --ref a --ref b --canvas photo --mask mask:invert:grow=4 --denoise 0.75").unwrap();
        assert_eq!((req.image.width, req.image.height), (544, 512));
        assert_eq!(req.image.noise, Noise::Gaussian(8));
        assert_eq!(req.refs, ["a", "b"]);
        assert!(req.mask.unwrap().1.invert);
        assert_eq!(req.image.schedule.steps(), 3);
    }
    #[test]
    fn image_capabilities_and_native_mode_are_consistent() {
        assert_eq!(
            image_attention_modes("gfx1030", "gfx1030", true),
            ["bf16", "ck-rdna2"]
        );
        assert_eq!(image_attention_modes("gfx1030", "gfx1030", false), ["bf16"]);
        assert_eq!(
            image_attention_modes("gfx1100", "gfx1100", false),
            ["bf16", "bf16-wmma", "bf16-compensated", "int8"]
        );
        assert!(image_attention_modes("gfx1100", "gfx1030", true).is_empty());
        assert_eq!(cli("").unwrap().image.attention, None);
        assert_eq!(cli("--quant attn=auto").unwrap().image.attention, None);
        assert_eq!(
            cli("--quant attn=bf16").unwrap().image.attention,
            Some(Attention::Bf16)
        );
        let ck = "--quant attn=ck-rdna2";
        assert_eq!(
            cli(ck).is_ok(),
            cfg!(all(tela_gfx1030, target_os = "linux"))
        );
        for suffix in [
            "--canvas x",
            "--ref x",
            "--ref-features x",
            "--int8-attention",
            "--quant attn=bf16",
        ] {
            assert!(cli(&format!("{ck} {suffix}")).is_err());
        }
        for bad in [
            "--quant",
            "--quant attn=ck-int8",
            "--quant attn=ck-sol",
            "--quant=attn=ck-rdna2",
            "--quant attn=fp8",
        ] {
            assert!(cli(bad).is_err());
        }
    }

    #[test]
    fn native_int8_attention_requires_gfx1100() {
        let request = cli("--int8-attention");
        if cfg!(tela_gfx1030) {
            let error = request.err().unwrap().to_string();
            assert!(error.contains("gfx1030") && error.contains("BF16"));
        } else {
            assert_eq!(request.unwrap().image.attention, Some(Attention::Int8));
        }
    }
    #[test]
    fn invalid_requests_fail_without_files_or_gpu() {
        for args in [
            "--seed -1",
            "--noise uniform --seed 4294967296",
            "--mask x",
            "--denoise 0.5",
            "--canvas x --denoise NaN",
            "--ref-edge 63",
            "--ref-edge 96 --ref a --ref-features f",
            "--canvas x --diff-diffusion other",
            "--size 0",
            "--steps 2",
            "--solver bad",
            "--preview what",
            "--width 18446744073709551615",
        ] {
            assert!(cli(args).is_err(), "{args}");
        }
    }
}
