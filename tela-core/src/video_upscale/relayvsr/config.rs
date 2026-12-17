//! RelayVSR shape/format configuration and parsing helpers.

use std::fmt;

pub const DEFAULT_KEYFRAME_INTERVAL: i32 = 15;
pub const WAN_CONTEXT_FRAMES: i32 = 4;
pub const WAN_WIN_H: i32 = 22;
pub const WAN_WIN_W: i32 = 40;
pub const WAN_CHUNK_TOKENS: i32 = 32768;
pub const WAN_CACHE_KEYFRAMES: i32 = 7;

pub const FLASH_COND_WIN: i32 = 48;
pub const FLASH_VID_WIN: i32 = 24;

pub const DIT_DIM: i32 = 3072;
pub const DIT_HEADS: i32 = 24;
pub const DIT_HEAD_DIM: i32 = 128;
pub const DIT_FFN_DIM: i32 = 14336;
pub const DIT_DEPTH: i32 = 30;
pub const DIT_LATENT_CHANNELS: i32 = 48;
pub const DIT_FREQ_DIM: i32 = 256;
pub const DIT_TEXT_LEN: i32 = 512;
pub const DIT_TEXT_DIM: i32 = 4096;
pub const DIT_LQ_HIDDEN1: i32 = 768;
pub const DIT_LQ_HIDDEN2: i32 = 3072;
pub const DIT_NORM_EPS: f32 = 1e-6;
pub const FLOW_TIMESTEP: f32 = 1000.0;

pub const FLASH_DIM: i32 = 512;
pub const FLASH_DEPTH: i32 = 10;
pub const FLASH_NUM_HEADS: i32 = 8;
pub const FLASH_KV_GROUPS: i32 = 2;
pub const FLASH_HEAD_DIM: i32 = 64;
pub const FLASH_HIDDEN_DIM: i32 = 1408;
pub const FLASH_SPATIAL_HEAD_DIM: i32 = 1024;
pub const FLASH_RESIDUAL_CHANNELS: i32 = 768;
pub const FLASH_NORM_EPS: f32 = 1e-5;

pub const ROPE_THETA: f64 = 10000.0;
pub const DIT_ROPE_AXES: [i32; 3] = [44, 42, 42];
pub const FLASH_ROPE_AXES: [i32; 3] = [16, 24, 24];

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchConfig {
    pub prefix: String,
    pub upscale_factor: i32,
    pub latent_stride: i32,
    pub dim: i32,
    pub heads: i32,
    pub head_dim: i32,
    pub ffn_dim: i32,
    pub depth: i32,
    pub in_channels: i32,
    pub out_channels: i32,
    pub freq_dim: i32,
    pub text_len: i32,
    pub text_dim: i32,
    pub lq_hidden1: i32,
    pub lq_hidden2: i32,
    pub weight_format: WeightFormat,
}

impl Default for ArchConfig {
    fn default() -> Self {
        Self {
            prefix: String::new(),
            upscale_factor: 2,
            latent_stride: 8,
            dim: DIT_DIM,
            heads: DIT_HEADS,
            head_dim: DIT_HEAD_DIM,
            ffn_dim: DIT_FFN_DIM,
            depth: DIT_DEPTH,
            in_channels: DIT_LATENT_CHANNELS,
            out_channels: DIT_LATENT_CHANNELS,
            freq_dim: DIT_FREQ_DIM,
            text_len: DIT_TEXT_LEN,
            text_dim: DIT_TEXT_DIM,
            lq_hidden1: DIT_LQ_HIDDEN1,
            lq_hidden2: DIT_LQ_HIDDEN2,
            weight_format: WeightFormat::Int8,
        }
    }
}

impl ArchConfig {
    pub fn lq_conv1_in(&self) -> usize {
        let unshuffle = 4 * self.upscale_factor as usize;
        3 * unshuffle * unshuffle
    }
    pub fn rope_pairs(&self) -> usize {
        (DIT_ROPE_AXES.iter().map(|&a| a as usize / 2)).sum()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FlashConfig {
    pub upscale_factor: i32,
    pub latent_stride: i32,
    pub latent_channels: i32,
    pub dim: i32,
    pub depth: i32,
    pub num_heads: i32,
    pub kv_groups: i32,
    pub head_dim: i32,
    pub hidden_dim: i32,
    pub spatial_head_dim: i32,
    pub cond_win_h: i32,
    pub cond_win_w: i32,
    pub vid_win_h: i32,
    pub vid_win_w: i32,
    pub eps: f32,
}

impl Default for FlashConfig {
    fn default() -> Self {
        Self {
            upscale_factor: 2,
            latent_stride: 8,
            latent_channels: DIT_LATENT_CHANNELS,
            dim: FLASH_DIM,
            depth: FLASH_DEPTH,
            num_heads: FLASH_NUM_HEADS,
            kv_groups: FLASH_KV_GROUPS,
            head_dim: FLASH_HEAD_DIM,
            hidden_dim: FLASH_HIDDEN_DIM,
            spatial_head_dim: FLASH_SPATIAL_HEAD_DIM,
            cond_win_h: FLASH_COND_WIN,
            cond_win_w: FLASH_COND_WIN,
            vid_win_h: FLASH_VID_WIN,
            vid_win_w: FLASH_VID_WIN,
            eps: FLASH_NORM_EPS,
        }
    }
}

impl FlashConfig {
    pub fn kv_dim(&self) -> usize {
        (self.kv_groups * self.head_dim) as usize
    }
    pub fn rope_pairs(&self) -> usize {
        (FLASH_ROPE_AXES.iter().map(|&a| a as usize / 2)).sum()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantRequest {
    Auto,
    Int8,
    Bf16,
}

/// Parsed `--upscaler` spec (`relayvsr[:x2][:detail=..][:interval=..][:seed=..][:quant=..][:vae=..]`).
#[derive(Debug, Clone, PartialEq)]
pub struct RelayOptions {
    pub checkpoint: String,
    pub scale: Option<u32>,
    pub vae: Option<String>,
    pub detail: f32,
    pub interval: i32,
    pub seed: Option<u64>,
    pub quant: QuantRequest,
    /// Original model path when the first spec token was a path rather than an alias.
    pub explicit_model: bool,
}

impl Default for RelayOptions {
    fn default() -> Self {
        Self {
            checkpoint: "relayvsr".into(),
            scale: None,
            vae: None,
            detail: 1.0,
            interval: DEFAULT_KEYFRAME_INTERVAL,
            seed: None,
            quant: QuantRequest::Auto,
            explicit_model: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError(pub String);

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ParseError {}

impl From<String> for ParseError {
    fn from(s: String) -> Self {
        ParseError(s)
    }
}

impl From<&str> for ParseError {
    fn from(s: &str) -> Self {
        ParseError(s.to_string())
    }
}

pub fn parse_upscaler_spec(raw: &str) -> Result<RelayOptions, ParseError> {
    if raw.trim().is_empty() {
        return Err("upscaler: expected <name|path>[:x<scale>][:vae=<path>][:<k>=<v>...]".into());
    }
    // Split modifiers on ':' while preserving a Windows drive prefix (C:\...).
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
        return Err("upscaler: missing checkpoint before ':'".into());
    }
    let base = tokens[0];
    let low = base.to_ascii_lowercase();
    let mut opts = RelayOptions {
        checkpoint: base.to_string(),
        ..RelayOptions::default()
    };
    match low.as_str() {
        "relayvsr" | "relayvsr-x2" | "relayvsr_x2" => {}
        "relayvsr-x4" | "relayvsr_x4" => {
            opts.scale = Some(4);
        }
        "relayvsr-x1" | "relayvsr_x1" => {
            return Err("relayvsr: x1 is not supported (supported: x2, x4)".into());
        }
        "seedvr2" | "seedvr2-3b" | "seedvr2-3b:x2" | "seedvr2-7b" | "seedvr2-7b:x2" => {
            return Err(format!(
                "unsupported video upscaler '{base}': only RelayVSR (relayvsr / relayvsr-x2 / relayvsr-x4) is implemented"
            )
            .into());
        }
        _ => opts.explicit_model = true,
    }
    let mut seen_scale = opts.scale;
    for tok in &tokens[1..] {
        if tok.is_empty() {
            return Err("upscaler: empty modifier after ':'".into());
        }
        let Some((key, value)) = tok.split_once('=') else {
            if (tok.starts_with('x') || tok.starts_with('X')) && tok.len() > 1 {
                if seen_scale.is_some() {
                    return Err("upscaler: duplicate scale modifier".into());
                }
                let s: u32 = tok[1..]
                    .parse()
                    .map_err(|_| format!("upscaler: invalid scale modifier '{tok}'"))?;
                if s != 2 && s != 4 {
                    return Err(format!(
                        "relayvsr: scale x{s} is not supported (supported: x2, x4)"
                    )
                    .into());
                }
                opts.scale = Some(s);
                seen_scale = Some(s);
                continue;
            }
            return Err(format!(
                "upscaler: unknown modifier '{tok}' (expected :x<scale> or :<key>=<value>)"
            )
            .into());
        };
        if key.is_empty() || value.is_empty() {
            return Err(
                format!("upscaler: modifier '{tok}' must have non-empty key and value").into(),
            );
        }
        let norm_key = key.to_ascii_lowercase().replace('_', "-");
        match norm_key.as_str() {
            "detail" => {
                let d: f32 = value
                    .parse()
                    .map_err(|_| format!("upscaler:detail invalid number '{value}'"))?;
                if !d.is_finite() || !(0.0..=1.0).contains(&d) {
                    return Err("upscaler:detail must be in [0, 1]".into());
                }
                opts.detail = d;
            }
            "interval" => {
                let iv: i32 = value
                    .parse()
                    .map_err(|_| format!("upscaler:interval invalid integer '{value}'"))?;
                if iv < 1 {
                    return Err("upscaler:interval must be an integer >= 1".into());
                }
                opts.interval = iv;
            }
            "seed" => {
                let s: u64 = value
                    .parse()
                    .map_err(|_| format!("upscaler:seed invalid integer '{value}'"))?;
                opts.seed = Some(s);
            }
            "quant" => {
                opts.quant = match value.to_ascii_lowercase().as_str() {
                    "auto" => QuantRequest::Auto,
                    "int8" => QuantRequest::Int8,
                    "bf16" | "fp16" => QuantRequest::Bf16,
                    other => {
                        return Err(format!(
                            "upscaler:quant invalid value '{other}' (allowed: auto, int8, bf16, fp16)"
                        )
                        .into())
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
                return Err(format!(
                    "unsupported RelayVSR modifier '{other}' (allowed: x2, x4, detail=, interval=, vae=, quant=, seed=)"
                )
                .into())
            }
        }
    }
    Ok(opts)
}

pub fn resolve_weight_format(
    arch: &ArchConfig,
    opts: &RelayOptions,
) -> Result<(WeightFormat, bool), ParseError> {
    let (requested, explicit) = match opts.quant {
        QuantRequest::Auto => (None, false),
        QuantRequest::Int8 => (Some(WeightFormat::Int8), true),
        QuantRequest::Bf16 => (Some(WeightFormat::Bf16), true),
    };
    let ckpt = arch.weight_format;
    if !explicit {
        if ckpt == WeightFormat::Bf16
            && arch.dim % 256 == 0
            && arch.ffn_dim % 256 == 0
            && arch.depth > 0
        {
            return Ok((WeightFormat::Int8, true));
        }
        return Ok((ckpt, false));
    }
    let req = requested.unwrap();
    if ckpt == WeightFormat::Int8 && req == WeightFormat::Bf16 {
        return Err(
            "relayvsr: checkpoint is pre-quantized INT8; :quant=bf16 requires an FP16/BF16 checkpoint"
                .into(),
        );
    }
    if req == WeightFormat::Int8 && (arch.dim % 256 != 0 || arch.ffn_dim % 256 != 0) {
        return Err("relayvsr: on-the-fly INT8 requires dim and ffn_dim divisible by 256".into());
    }
    Ok((req, req == WeightFormat::Int8 && ckpt != WeightFormat::Int8))
}

pub fn check_scale_match(opts: &RelayOptions, upscale_factor: i32) -> Result<(), ParseError> {
    if let Some(scale) = opts.scale {
        if scale as i32 != upscale_factor {
            return Err(format!(
                "relayvsr: requested scale x{scale} does not match checkpoint upscale_factor x{upscale_factor} (use --upscaler relayvsr-x2 or relayvsr-x4 to pick the matching weights)"
            )
            .into());
        }
    }
    Ok(())
}
