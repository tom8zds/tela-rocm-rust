//! SeedVR2 3B shape constants, parsed upscaler options and weight-format rules.
//!
//! Mirrors `reference/tela/native/src/models/seedvr2/{config,options}.{h,cpp}`.
//! Only the standalone 3B x2 video/still-image upscaler is supported here; SeedVR2 7B
//! aliases and unknown modifiers are rejected explicitly.

use std::fmt;

pub const K_VAE_SCALE: f32 = 0.9152;
pub const K_LATENT_CHANNELS: i32 = 16;
pub const K_VID_IN_CHANNELS: i32 = 33;
pub const K_VID_IN_PATCH_COLS: i32 = 132;
pub const K_VID_OUT_PATCH_ROWS: i32 = 64;
pub const K_TXT_IN_DIM: i32 = 5120;
pub const K_SINUSOIDAL_DIM: i32 = 256;
pub const K_NORM_EPS: f32 = 1e-5;
pub const K_VAE_NORM_EPS: f32 = 1e-6;
pub const K_VAE_GROUPS: i32 = 32;
pub const K_720P_REF_AREA: i32 = 45 * 80;
pub const K_MAX_TEMPORAL_WINDOW: i32 = 30;
pub const K_WIN_NT: i32 = 4;
pub const K_WIN_NH: i32 = 3;
pub const K_WIN_NW: i32 = 3;
pub const K_DIM_7B: i32 = 3072;

pub const K_ENC_CH: [i32; 4] = [128, 256, 512, 512];
pub const K_DEC_CH: [i32; 4] = [512, 512, 256, 128];

pub const DEFAULT_SCALE: f32 = 2.0;
pub const DEFAULT_COLOR_FIX: ColorFixKind = ColorFixKind::Lab;
pub const DEFAULT_BATCH_FRAMES: i32 = 0;
pub const DEFAULT_TEMPORAL_OVERLAP: i32 = 2;
pub const DEFAULT_TILE_SIZE: i32 = 0;
pub const DEFAULT_TILE_OVERLAP: i32 = 64;
pub const DEFAULT_NOISE_SCALE: f32 = 1.0;
pub const DEFAULT_STEPS: i32 = 1;
pub const DEFAULT_CFG: f32 = 1.0;

pub const DEFAULT_DIT_NAMES: [&str; 3] = [
    "seedvr2_3b_int8_convrot.safetensors",
    "seedvr2_ema_3b_fp16.safetensors",
    "seedvr2_ema_3b_fp8_e4m3fn.safetensors",
];
pub const DEFAULT_VAE_NAMES: [&str; 3] = [
    "seedvr2_ema_vae_fp16.safetensors",
    "ema_vae_fp16.safetensors",
    "seedvr2_ema_vae_bf16.safetensors",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlpKind {
    Swiglu,
    GeluTanh,
}

impl MlpKind {
    pub fn name(self) -> &'static str {
        match self {
            MlpKind::Swiglu => "swiglu",
            MlpKind::GeluTanh => "gelu_tanh",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeKind {
    MmLang3d,
    Pixel3d,
}

impl RopeKind {
    pub fn name(self) -> &'static str {
        match self {
            RopeKind::MmLang3d => "mm_lang_3d",
            RopeKind::Pixel3d => "pixel_3d",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorFixKind {
    Lab,
    Wavelet,
    Adain,
    Off,
}

impl ColorFixKind {
    pub fn name(self) -> &'static str {
        match self {
            ColorFixKind::Lab => "lab",
            ColorFixKind::Wavelet => "wavelet",
            ColorFixKind::Adain => "adain",
            ColorFixKind::Off => "off",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    Int8,
    Bf16,
}

impl WeightFormat {
    pub fn name(self) -> &'static str {
        match self {
            WeightFormat::Int8 => "int8_convrot",
            WeightFormat::Bf16 => "bf16",
        }
    }
}

/// Probe result matching the reference `ArchConfig` fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchConfig {
    pub prefix: String,
    pub depth: i32,
    pub dim: i32,
    pub heads: i32,
    pub head_dim: i32,
    pub mm_layers: i32,
    pub mlp_hidden: i32,
    pub rope_freqs_per_axis: i32,
    pub rot_dim: i32,
    pub pos_txt_len: i32,
    pub neg_txt_len: i32,
    pub mlp_kind: MlpKind,
    pub rope_kind: RopeKind,
    pub weight_format: WeightFormat,
    pub has_vid_out_norm: bool,
    pub is_last_layer_vid_only: bool,
}

impl Default for ArchConfig {
    fn default() -> Self {
        Self {
            prefix: String::new(),
            depth: 0,
            dim: 0,
            heads: 0,
            head_dim: 0,
            mm_layers: 0,
            mlp_hidden: 0,
            rope_freqs_per_axis: 0,
            rot_dim: 0,
            pos_txt_len: 0,
            neg_txt_len: 0,
            mlp_kind: MlpKind::Swiglu,
            rope_kind: RopeKind::MmLang3d,
            weight_format: WeightFormat::Bf16,
            has_vid_out_norm: false,
            is_last_layer_vid_only: false,
        }
    }
}

impl ArchConfig {
    /// Rows of the combined MLP fc1 projection (SwiGLU packs gate + up).
    pub fn fc1_rows(&self) -> i32 {
        match self.mlp_kind {
            MlpKind::Swiglu => 2 * self.mlp_hidden,
            MlpKind::GeluTanh => self.mlp_hidden,
        }
    }
    pub fn rot_pairs(&self) -> i32 {
        3 * self.rope_freqs_per_axis
    }
    /// Branch names for block `i`: shared blocks reuse `all`, final 3B block is vid-only.
    pub fn block_branches(&self, i: i32) -> (bool, bool) {
        let shared = i >= self.mm_layers;
        let last_vid = i == self.depth - 1 && self.is_last_layer_vid_only;
        (shared, last_vid)
    }
}

/// Parsed `--upscaler` spec for SeedVR2 (`seedvr2[:x2][:vae=..][:quant=..][...]`).
#[derive(Debug, Clone, PartialEq)]
pub struct SeedVr2Options {
    pub checkpoint: String,
    pub explicit_model: bool,
    pub scale: f32,
    pub vae: Option<String>,
    pub color_fix: ColorFixKind,
    pub batch_frames: i32,
    pub temporal_overlap: i32,
    pub tile_size: i32,
    pub tile_overlap: i32,
    pub noise_scale: f32,
    pub steps: i32,
    pub cfg: f32,
    pub seed: Option<u64>,
    /// `None` = auto (INT8-ConvRot when 256-aligned, else checkpoint dtype).
    pub quant: Option<WeightFormat>,
}

impl Default for SeedVr2Options {
    fn default() -> Self {
        Self {
            checkpoint: "seedvr2".into(),
            explicit_model: false,
            scale: DEFAULT_SCALE,
            vae: None,
            color_fix: DEFAULT_COLOR_FIX,
            batch_frames: DEFAULT_BATCH_FRAMES,
            temporal_overlap: DEFAULT_TEMPORAL_OVERLAP,
            tile_size: DEFAULT_TILE_SIZE,
            tile_overlap: DEFAULT_TILE_OVERLAP,
            noise_scale: DEFAULT_NOISE_SCALE,
            steps: DEFAULT_STEPS,
            cfg: DEFAULT_CFG,
            seed: None,
            quant: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeedVr2Error(pub String);

impl fmt::Display for SeedVr2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SeedVr2Error {}

impl From<String> for SeedVr2Error {
    fn from(s: String) -> Self {
        SeedVr2Error(s)
    }
}

impl From<&str> for SeedVr2Error {
    fn from(s: &str) -> Self {
        SeedVr2Error(s.to_string())
    }
}

/// Split `--upscaler` spec on ':' while preserving a leading Windows drive prefix.
pub(crate) fn split_spec(raw: &str) -> Result<Vec<&str>, SeedVr2Error> {
    if raw.trim().is_empty() {
        return Err(
            "seedvr2: expected <alias|filename|path>[:x2][:vae=<path>][:<k>=<v>...]".into(),
        );
    }
    let mut tokens = Vec::new();
    let bytes = raw.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        i = 2;
    }
    while i < bytes.len() {
        if bytes[i] == b':' {
            tokens.push(&raw[start..i]);
            start = i + 1;
        }
        i += 1;
    }
    tokens.push(&raw[start..]);
    if tokens[0].is_empty() {
        return Err("seedvr2: missing checkpoint before ':'".into());
    }
    Ok(tokens)
}

fn parse_int(i32_val: &str, what: &str, value: &str) -> Result<i32, SeedVr2Error> {
    i32_val
        .parse::<i32>()
        .map_err(|_| SeedVr2Error(format!("{what}: invalid integer '{value}'")))
}

fn parse_color_fix(value: &str) -> Result<ColorFixKind, SeedVr2Error> {
    match value.to_ascii_lowercase().as_str() {
        "lab" => Ok(ColorFixKind::Lab),
        "wavelet" => Ok(ColorFixKind::Wavelet),
        "adain" => Ok(ColorFixKind::Adain),
        "off" | "none" => Ok(ColorFixKind::Off),
        _ => Err(SeedVr2Error(
            "upscaler:color-fix must be one of lab, wavelet, adain, off".into(),
        )),
    }
}

pub fn parse_upscaler_spec(raw: &str) -> Result<SeedVr2Options, SeedVr2Error> {
    let tokens = split_spec(raw)?;
    let base = tokens[0];
    let low = base.to_ascii_lowercase();
    let mut opts = SeedVr2Options::default();
    match low.as_str() {
        "seedvr2" | "seedvr2-3b" | "seedvr2_3b" => {
            opts.checkpoint = "seedvr2".into();
            opts.explicit_model = false;
        }
        "seedvr2-7b" | "seedvr2_7b" | "seedvr2-7b-sharp" => {
            return Err(SeedVr2Error(format!(
                "seedvr2: 7B model '{base}' is not supported (only SeedVR2 3B x2 is implemented)"
            )));
        }
        _ => {
            opts.checkpoint = base.to_string();
            opts.explicit_model = true;
        }
    }

    let mut seen_scale = false;
    for tok in &tokens[1..] {
        if tok.is_empty() {
            return Err("seedvr2: empty modifier after ':'".into());
        }
        let Some((key, value)) = tok.split_once('=') else {
            if (tok.starts_with('x') || tok.starts_with('X')) && tok.len() > 1 {
                if seen_scale {
                    return Err("seedvr2: duplicate scale modifier".into());
                }
                let s: u32 = tok[1..].parse().map_err(|_| {
                    SeedVr2Error(format!("seedvr2: invalid scale modifier '{tok}'"))
                })?;
                if s != 2 {
                    return Err(SeedVr2Error(format!(
                        "seedvr2: scale x{s} is not supported (only x2 is implemented)"
                    )));
                }
                opts.scale = 2.0;
                seen_scale = true;
                continue;
            }
            return Err(SeedVr2Error(format!(
                "seedvr2: unknown modifier '{tok}' (expected :x2 or :<key>=<value>)"
            )));
        };
        if key.is_empty() || value.is_empty() {
            return Err(
                format!("seedvr2: modifier '{tok}' must have non-empty key and value").into(),
            );
        }
        let norm_key = key.to_ascii_lowercase().replace('_', "-");
        match norm_key.as_str() {
            "color-fix" => {
                opts.color_fix = parse_color_fix(value)?;
            }
            "batch" => {
                let b = parse_int(value, "upscaler:batch", value)?;
                if b != 0 && (b < 1 || (b - 1) % 4 != 0) {
                    return Err(SeedVr2Error(
                        "upscaler:batch must be 0 (auto) or 4n+1 (1, 5, 9, 13, 17, 21, ...)".into(),
                    ));
                }
                opts.batch_frames = b;
            }
            "overlap" => {
                let ov = parse_int(value, "upscaler:overlap", value)?;
                if ov < 0 {
                    return Err(SeedVr2Error(
                        "upscaler:overlap must be a non-negative integer latent overlap".into(),
                    ));
                }
                opts.temporal_overlap = ov;
            }
            "tile" => {
                let ts = parse_int(value, "upscaler:tile", value)?;
                if ts != 0 && (ts < 64 || (ts % 16) != 0) {
                    return Err(SeedVr2Error(
                        "upscaler:tile must be 0 (auto) or a multiple of 16 >= 64".into(),
                    ));
                }
                opts.tile_size = ts;
            }
            "tile-overlap" => {
                let tov = parse_int(value, "upscaler:tile-overlap", value)?;
                if tov < 0 || (tov % 8) != 0 {
                    return Err(SeedVr2Error(
                        "upscaler:tile-overlap must be a non-negative multiple of 8".into(),
                    ));
                }
                opts.tile_overlap = tov;
            }
            "noise" => {
                let ns: f32 = value.parse().map_err(|_| {
                    SeedVr2Error(format!("upscaler:noise invalid number '{value}'"))
                })?;
                if !ns.is_finite() || !(0.0..=2.0).contains(&ns) {
                    return Err("upscaler:noise must be in [0, 2]".into());
                }
                opts.noise_scale = ns;
            }
            "seed" => {
                opts.seed = Some(value.parse::<u64>().map_err(|_| {
                    SeedVr2Error(format!("upscaler:seed invalid integer '{value}'"))
                })?);
            }
            "quant" => {
                opts.quant = match value.to_ascii_lowercase().as_str() {
                    "auto" => None,
                    "int8" => Some(WeightFormat::Int8),
                    "bf16" | "fp16" => Some(WeightFormat::Bf16),
                    other => {
                        return Err(SeedVr2Error(format!(
                        "upscaler:quant invalid value '{other}' (allowed: auto, int8, bf16, fp16)"
                    )))
                    }
                };
            }
            "vae" => {
                if opts.vae.is_some() {
                    return Err("upscaler: duplicate vae modifier".into());
                }
                opts.vae = Some(value.to_string());
            }
            other => {
                return Err(SeedVr2Error(format!(
                    "unsupported SeedVR2 modifier '{other}' (allowed: x<scale>, vae=, quant=, color-fix=, batch=, overlap=, tile=, tile-overlap=, noise=, seed=)"
                )));
            }
        }
    }
    Ok(opts)
}

/// Resolve the effective DiT linear weight format and whether on-the-fly ConvRot-256
/// INT8 quantization is needed. Mirrors reference `resolve_dit_weight_format`.
pub fn resolve_weight_format(
    arch: &ArchConfig,
    opts: &SeedVr2Options,
) -> Result<(WeightFormat, bool), SeedVr2Error> {
    match opts.quant {
        None => {
            if arch.weight_format == WeightFormat::Bf16
                && arch.dim % 256 == 0
                && arch.mlp_hidden % 256 == 0
                && arch.depth > 0
            {
                Ok((WeightFormat::Int8, true))
            } else {
                Ok((arch.weight_format, false))
            }
        }
        Some(WeightFormat::Bf16) => {
            if arch.weight_format == WeightFormat::Int8 {
                return Err(SeedVr2Error(
                    "seedvr2: checkpoint is pre-quantized INT8; :quant=bf16 requires an FP16/BF16 checkpoint"
                        .into(),
                ));
            }
            Ok((WeightFormat::Bf16, false))
        }
        Some(WeightFormat::Int8) => {
            if arch.dim % 256 != 0 || arch.mlp_hidden % 256 != 0 {
                return Err(SeedVr2Error(
                    "seedvr2: on-the-fly INT8 requires dim and mlp_hidden divisible by 256".into(),
                ));
            }
            Ok((WeightFormat::Int8, arch.weight_format != WeightFormat::Int8))
        }
    }
}

pub fn check_scale_supported(scale: f32) -> Result<(), SeedVr2Error> {
    if !scale.is_finite() || (scale - 2.0).abs() > 1e-6 {
        return Err(SeedVr2Error(format!(
            "seedvr2: scale x{scale} is not supported (only x2 is implemented)"
        )));
    }
    Ok(())
}
