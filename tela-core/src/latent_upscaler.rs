//! H3 3D-Conv latent upscaler: spec parsing, checkpoint probing, schedule and
//! VRAM planning, plus a CPU reference implementation of the forward pass.
//!
//! The implementation follows `reference/tela/native/src/models/h3/latent_upscaler.cpp`
//! and its kernels. The CPU forward here is the host reference used by tests; the
//! HIP backend mirrors the same tensor layouts and numerical contract.

use std::path::Path;

use crate::norm::to_bf16;
use crate::safetensors::{Dtype, MappedSafeTensors, SafeTensors};
use crate::video::{audio_sigma, VideoStep};

/// Latent channels of the H3 video VAE (`model::latent_channels`).
pub const LATENT_CHANNELS: usize = 24;
/// GroupNorm groups hardcoded by the reference model.
pub const DEFAULT_GROUPS: usize = 32;
/// GroupNorm epsilon hardcoded by the reference model.
pub const GN_EPS: f32 = 1e-5;
/// Default temporal slab used by the reference memory planner.
pub const DEFAULT_SLAB: usize = 16;
/// BLAS workspace requested by the reference dense GEMM path (4 MiB).
pub const BLAS_WS_BYTES: usize = 4 << 20;

/// Default per-channel latent normalisation constants from `video_vae_config.h`.
pub const LATENTS_MEAN: [f32; LATENT_CHANNELS] = [
    0.858090341091156,
    -0.9606591463088989,
    1.0661640167236328,
    -0.5090325474739075,
    -0.2727581858634949,
    -1.3675414323806763,
    -0.2553254961967468,
    -0.26907554268836975,
    -0.5376840829849243,
    -0.0464097298681736,
    0.6657370328903198,
    0.19690127670764923,
    -0.5460608005523682,
    -0.4035342037677765,
    -0.23683024942874908,
    0.25928452610969543,
    -0.30133944749832153,
    0.211341992020607,
    -1.1206848621368408,
    0.3581933379173279,
    -0.04225143790245056,
    0.2604829967021942,
    0.22864092886447906,
    0.7056031823158264,
];

/// Default per-channel latent standard deviations from `video_vae_config.h`.
pub const LATENTS_STD: [f32; LATENT_CHANNELS] = [
    1.2223774194717407,
    1.2767263650894165,
    1.68317747116088865,
    1.7549455165863037,
    1.5636216402053833,
    2.194143533706665,
    0.96531379222869875,
    1.05698859691619875,
    0.841948926448822,
    0.7729952931404114,
    1.8955937623977661,
    0.946841835975647,
    0.7996809482574463,
    0.44988900423049925,
    0.7197399735450745,
    0.69362932443618775,
    2.961095094680786,
    2.7694199085235595,
    3.0496184825897215,
    2.1088054180145265,
    3.276226282119751,
    3.1627357006073,
    2.28168129920959475,
    2.6127843856811525,
];

// ---------------------------------------------------------------------------
// Spec parsing
// ---------------------------------------------------------------------------

/// Execution mode selected by `--latent-upscaler`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LatentUpscaleMode {
    /// Upscale the latent only (no second sampling stage).
    UpscaleOnly,
    /// Split mode `:S1+S2`: sample S1 steps, lift the latent, sample S2 more.
    Split,
    /// Refine mode `:denoise=<d>`: lift the latent, then run a denoise ladder.
    Refine,
}

impl LatentUpscaleMode {
    pub fn as_str(self) -> &'static str {
        match self {
            LatentUpscaleMode::UpscaleOnly => "upscale_only",
            LatentUpscaleMode::Split => "split",
            LatentUpscaleMode::Refine => "refine",
        }
    }
}

/// Parsed `--latent-upscaler` specification (`options.h::LatentUpscalerSpec`).
#[derive(Debug, Clone, PartialEq)]
pub struct LatentUpscalerSpec {
    /// Checkpoint path as written by the user (bare names are resolved later).
    pub checkpoint: String,
    pub mode: LatentUpscaleMode,
    pub stage1_steps: usize,
    pub stage2_steps: usize,
    pub split_sigma: f32,
    pub denoise: f32,
    pub scale: f32,
    pub width: usize,
    pub height: usize,
}

impl Default for LatentUpscalerSpec {
    fn default() -> Self {
        Self {
            checkpoint: String::new(),
            mode: LatentUpscaleMode::UpscaleOnly,
            stage1_steps: 0,
            stage2_steps: 0,
            split_sigma: 0.,
            denoise: 0.,
            scale: 2.0,
            width: 0,
            height: 0,
        }
    }
}

impl LatentUpscalerSpec {
    pub fn active(&self) -> bool {
        !self.checkpoint.is_empty()
    }

    /// True when the spec selects an absolute `:size=WxH` target.
    pub fn has_explicit_size(&self) -> bool {
        self.width > 0 && self.height > 0
    }
}

fn spec_fail(value: &str, why: &str) -> String {
    format!("latent-upscaler={value}: {why}")
}

/// Port of `parse::split_colon_modifiers`: `:` inside a Windows drive prefix
/// (`C:\...`) or right after `=` (`size=C:...`) is not a modifier separator.
fn split_colon_modifiers(value: &str) -> Vec<&str> {
    let bytes = value.as_bytes();
    let mut tokens = Vec::new();
    let mut start = 0usize;
    for (i, &ch) in bytes.iter().enumerate() {
        if ch != b':' {
            continue;
        }
        let drive_at_start = i == 1 && bytes[0].is_ascii_alphabetic();
        let drive_after_eq = i >= 2 && bytes[i - 2] == b'=' && bytes[i - 1].is_ascii_alphabetic();
        if drive_at_start || drive_after_eq {
            continue;
        }
        tokens.push(&value[start..i]);
        start = i + 1;
    }
    tokens.push(&value[start..]);
    tokens
}

fn parse_number_f64(value: &str, text: &str) -> Result<f64, String> {
    // Rust's f64 parser is stricter than from_chars in one useful way: it
    // rejects empty strings and trailing garbage, matching the reference's
    // "stop != end" requirement.
    let parsed: f64 = text
        .parse()
        .map_err(|_| spec_fail(value, &format!("'{text}' is not a number")))?;
    if !parsed.is_finite() {
        return Err(spec_fail(value, &format!("'{text}' is not finite")));
    }
    Ok(parsed)
}

fn parse_whole(value: &str, text: &str) -> Result<i64, String> {
    // `from_chars` for integers rejects '+' prefixes; parse_maybe handles both
    // but the reference tests only rely on decimal digits with optional '-'.
    if text.is_empty() {
        return Err(spec_fail(value, &format!("'{text}' is not a whole number")));
    }
    let parsed: i64 = text
        .parse()
        .map_err(|_| spec_fail(value, &format!("'{text}' is not a whole number")))?;
    Ok(parsed)
}

/// Parse the value of `--latent-upscaler` (excluding `off`/`none`, which the
/// CLI layer turns into `None` before calling this). Mirrors
/// `options.cpp::parse_latent_upscaler_spec`.
pub fn parse_latent_upscaler_spec(value: &str) -> Result<LatentUpscalerSpec, String> {
    if value.is_empty() {
        return Err(spec_fail(
            value,
            "wanted <name|path|off>[:<S1>+<S2>][:split=<sigma>][:size=<WxH>|x<scale>][:denoise=<d>]",
        ));
    }
    let tokens = split_colon_modifiers(value);
    if tokens.is_empty() || tokens[0].is_empty() {
        return Err(spec_fail(
            value,
            "missing latent upscaler checkpoint before ':'",
        ));
    }
    let mut spec = LatentUpscalerSpec {
        checkpoint: tokens[0].to_string(),
        ..Default::default()
    };
    let (mut has_split_steps, mut has_split_sigma, mut has_denoise) = (false, false, false);
    let (mut has_scale, mut has_size) = (false, false);

    for &tok in &tokens[1..] {
        if tok.is_empty() {
            return Err(spec_fail(value, "empty modifier after ':'"));
        }
        if let Some(eq) = tok.find('=') {
            if eq == 0 || eq + 1 == tok.len() {
                return Err(spec_fail(
                    value,
                    &format!("modifier '{tok}' must have non-empty key and value"),
                ));
            }
            let mk = tok[..eq].to_ascii_lowercase().replace('_', "-");
            let mv = &tok[eq + 1..];
            match mk.as_str() {
                "split" => {
                    if has_split_sigma {
                        return Err(spec_fail(value, "duplicate split modifier"));
                    }
                    let s = parse_number_f64(value, mv)? as f32;
                    if !(s > 0. && s < 1.) {
                        return Err(spec_fail(value, "split sigma must be in (0, 1)"));
                    }
                    spec.split_sigma = s;
                    has_split_sigma = true;
                }
                "denoise" => {
                    if has_denoise {
                        return Err(spec_fail(value, "duplicate denoise modifier"));
                    }
                    let d = parse_number_f64(value, mv)? as f32;
                    if !(d > 0. && d <= 1.) {
                        return Err(spec_fail(value, "denoise must be in (0, 1]"));
                    }
                    spec.denoise = d;
                    has_denoise = true;
                }
                "size" => {
                    if has_size || has_scale {
                        return Err(spec_fail(
                            value,
                            "cannot specify multiple scale/size modifiers",
                        ));
                    }
                    let bytes = mv.as_bytes();
                    let x = mv.find(['x', 'X']).filter(|&x| {
                        x > 0 && x + 1 < bytes.len() && !mv[x + 1..].contains(['x', 'X'])
                    });
                    let Some(x) = x else {
                        return Err(spec_fail(value, "size must be WxH (e.g. :size=2560x1440)"));
                    };
                    let w = parse_whole(value, &mv[..x])?;
                    let h = parse_whole(value, &mv[x + 1..])?;
                    if w <= 0 || h <= 0 || (w % 32) != 0 || (h % 32) != 0 {
                        return Err(spec_fail(
                            value,
                            "size WxH must be positive multiples of 32",
                        ));
                    }
                    spec.width = w as usize;
                    spec.height = h as usize;
                    has_size = true;
                }
                _ => {
                    return Err(spec_fail(
                        value,
                        &format!("unknown modifier '{mk}' (expected split, denoise, or size)"),
                    ));
                }
            }
            continue;
        }
        if let Some(plus) = tok.find('+') {
            if has_split_steps {
                return Err(spec_fail(value, "duplicate <S1>+<S2> modifier"));
            }
            if plus == 0 || plus + 1 == tok.len() || tok[plus + 1..].contains('+') {
                return Err(spec_fail(
                    value,
                    "wanted <S1>+<S2> with positive integers (e.g. :2+1 or :3+1)",
                ));
            }
            let s1 = parse_whole(value, &tok[..plus])?;
            let s2 = parse_whole(value, &tok[plus + 1..])?;
            if s1 < 1 || s2 < 1 {
                return Err(spec_fail(value, "stage steps <S1>+<S2> must both be >= 1"));
            }
            spec.stage1_steps = s1 as usize;
            spec.stage2_steps = s2 as usize;
            has_split_steps = true;
            continue;
        }
        if (tok.starts_with('x') || tok.starts_with('X')) && tok.len() > 1 {
            if has_scale || has_size {
                return Err(spec_fail(
                    value,
                    "cannot specify multiple scale/size modifiers",
                ));
            }
            let scale = parse_number_f64(value, &tok[1..])?;
            if scale <= 0.0 {
                return Err(spec_fail(value, "must be positive"));
            }
            spec.scale = scale as f32;
            has_scale = true;
            continue;
        }
        return Err(spec_fail(
            value,
            &format!(
                "unknown modifier '{tok}' (expected :<S1>+<S2>, :x<scale>, :size=WxH, :split=<sigma>, or :denoise=<d>)"
            ),
        ));
    }
    if has_split_steps && has_denoise {
        return Err(spec_fail(
            value,
            "cannot combine :<S1>+<S2> with :denoise=<d>",
        ));
    }
    if has_split_sigma && !has_split_steps {
        return Err(spec_fail(value, ":split=<sigma> requires :<S1>+<S2>"));
    }
    spec.mode = if has_split_steps {
        LatentUpscaleMode::Split
    } else if has_denoise {
        LatentUpscaleMode::Refine
    } else {
        LatentUpscaleMode::UpscaleOnly
    };
    Ok(spec)
}

/// CLI-level wrapper: `off` / `none` (case-insensitive) disable the feature.
pub fn parse_latent_upscaler_cli(value: &str) -> Result<Option<LatentUpscalerSpec>, String> {
    let low = value.to_ascii_lowercase();
    if low == "off" || low == "none" {
        return Ok(None);
    }
    parse_latent_upscaler_spec(value).map(Some)
}

// ---------------------------------------------------------------------------
// Checkpoint probe and config
// ---------------------------------------------------------------------------

/// Block kinds found while scanning a stage's contiguous block list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpscalerBlockKind {
    ResBlock,
    TemporalConv,
}

impl UpscalerBlockKind {
    pub fn as_str(self) -> &'static str {
        match self {
            UpscalerBlockKind::ResBlock => "res_block",
            UpscalerBlockKind::TemporalConv => "temporal_conv",
        }
    }
}

/// Probed model geometry and weight footprint (`LatentUpscalerConfig`).
#[derive(Debug, Clone, PartialEq)]
pub struct LatentUpscalerConfig {
    pub in_channels: usize,
    pub channels: usize,
    pub emb_channels: usize,
    pub temporal_kernel: usize,
    pub groups: usize,
    pub gn_eps: f32,
    pub in_blocks: Vec<UpscalerBlockKind>,
    pub out_blocks: Vec<UpscalerBlockKind>,
    pub resident_weight_bytes: usize,
    pub max_raw_conv_bytes: usize,
    pub stream_weight_bytes: usize,
    pub checkpoint_bytes: usize,
}

impl LatentUpscalerConfig {
    pub fn total_res_blocks(&self) -> usize {
        self.in_blocks
            .iter()
            .chain(self.out_blocks.iter())
            .filter(|k| **k == UpscalerBlockKind::ResBlock)
            .count()
    }

    pub fn total_temporal_blocks(&self) -> usize {
        self.in_blocks
            .iter()
            .chain(self.out_blocks.iter())
            .filter(|k| **k == UpscalerBlockKind::TemporalConv)
            .count()
    }

    /// Padded input channel count used by the transposed conv weights.
    pub fn c_in_padded(&self) -> usize {
        round_up_usize(self.in_channels, 32)
    }
}

#[derive(Debug, Clone)]
struct TensorInfo {
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: usize,
}

fn is_float_dtype(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16)
}

fn format_shape(shape: &[usize]) -> String {
    let mut s = String::from("[");
    for (i, d) in shape.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&d.to_string());
    }
    s.push(']');
    s
}

fn dtype_name(dtype: Dtype) -> &'static str {
    match dtype {
        Dtype::F32 => "F32",
        Dtype::F16 => "F16",
        Dtype::BF16 => "BF16",
        Dtype::I8 => "I8",
        Dtype::U8 => "U8",
        Dtype::I32 => "I32",
        Dtype::I64 => "I64",
        Dtype::F8E4M3 => "F8_E4M3",
    }
}

trait MetaSource {
    fn lookup(&self, name: &str) -> Option<TensorInfo>;
    fn checkpoint_size(&self) -> usize;
}

impl MetaSource for SafeTensors {
    fn lookup(&self, name: &str) -> Option<TensorInfo> {
        let m = self.meta(name).ok()?;
        Some(TensorInfo {
            dtype: m.dtype,
            shape: m.shape.clone(),
            bytes: m.end.saturating_sub(m.start),
        })
    }

    fn checkpoint_size(&self) -> usize {
        // The owned reader does not expose the header length; the payload end
        // is the closest available estimate and is only used for host-tier
        // planning on the GPU path.
        self.names()
            .filter_map(|n| self.meta(n).ok())
            .map(|m| m.end)
            .max()
            .unwrap_or(0)
    }
}

impl MetaSource for MappedSafeTensors {
    fn lookup(&self, name: &str) -> Option<TensorInfo> {
        let m = self.meta(name).ok()?;
        Some(TensorInfo {
            dtype: m.dtype,
            shape: m.shape.clone(),
            bytes: m.end.saturating_sub(m.start),
        })
    }

    fn checkpoint_size(&self) -> usize {
        self.payload_bytes() as usize
    }
}

fn expect_float<S: MetaSource>(
    st: &S,
    name: &str,
    expected: &[usize],
) -> Result<TensorInfo, String> {
    let Some(info) = st.lookup(name) else {
        return Err(format!("latent_upscaler: missing required tensor '{name}'"));
    };
    if !is_float_dtype(info.dtype) {
        return Err(format!(
            "latent_upscaler: tensor '{name}' has non-float dtype {}",
            dtype_name(info.dtype)
        ));
    }
    if info.shape != expected {
        return Err(format!(
            "latent_upscaler: tensor '{name}' shape {} does not match expected {}",
            format_shape(&info.shape),
            format_shape(expected)
        ));
    }
    Ok(info)
}

fn block_prefix(stage: &str, idx: usize) -> String {
    format!("{stage}.{idx}.")
}

fn validate_stage_blocks<S: MetaSource>(
    st: &S,
    stage: &str,
    channels: usize,
    emb_channels: usize,
    temporal_kernel: &mut usize,
    kinds: &mut Vec<UpscalerBlockKind>,
    max_raw_conv_bytes: &mut usize,
) -> Result<(), String> {
    let mut idx = 0usize;
    loop {
        let pfx = block_prefix(stage, idx);
        let is_res = st.lookup(&format!("{pfx}in_layers.0.weight")).is_some();
        let is_tc = st.lookup(&format!("{pfx}dwconv.weight")).is_some();
        if !is_res && !is_tc {
            break;
        }
        if is_res && is_tc {
            return Err(format!("latent_upscaler: ambiguous block {pfx}"));
        }
        if is_res {
            expect_float(st, &format!("{pfx}in_layers.0.weight"), &[channels])?;
            expect_float(st, &format!("{pfx}in_layers.0.bias"), &[channels])?;
            let w1 = expect_float(
                st,
                &format!("{pfx}in_layers.2.weight"),
                &[channels, channels, 3, 3, 3],
            )?;
            expect_float(st, &format!("{pfx}in_layers.2.bias"), &[channels])?;
            expect_float(
                st,
                &format!("{pfx}emb_layers.1.weight"),
                &[channels * 2, emb_channels],
            )?;
            expect_float(st, &format!("{pfx}emb_layers.1.bias"), &[channels * 2])?;
            expect_float(st, &format!("{pfx}out_norm.weight"), &[channels])?;
            expect_float(st, &format!("{pfx}out_norm.bias"), &[channels])?;
            let w2 = expect_float(
                st,
                &format!("{pfx}out_layers.2.weight"),
                &[channels, channels, 3, 3, 3],
            )?;
            expect_float(st, &format!("{pfx}out_layers.2.bias"), &[channels])?;
            *max_raw_conv_bytes = (*max_raw_conv_bytes).max(w1.bytes).max(w2.bytes);
            kinds.push(UpscalerBlockKind::ResBlock);
        } else {
            expect_float(st, &format!("{pfx}norm.weight"), &[channels])?;
            expect_float(st, &format!("{pfx}norm.bias"), &[channels])?;
            let Some(dw) = st.lookup(&format!("{pfx}dwconv.weight")) else {
                return Err(format!(
                    "latent_upscaler: missing required tensor '{pfx}dwconv.weight'"
                ));
            };
            let valid = is_float_dtype(dw.dtype)
                && dw.shape.len() == 5
                && dw.shape[0] == channels
                && dw.shape[1] == 1
                && dw.shape[3] == 1
                && dw.shape[4] == 1
                && dw.shape[2] >= 1
                && (dw.shape[2] & 1) == 1;
            if !valid {
                return Err(format!(
                    "latent_upscaler: invalid dwconv.weight shape {}",
                    format_shape(&dw.shape)
                ));
            }
            let k = dw.shape[2];
            if *temporal_kernel == 0 {
                *temporal_kernel = k;
            } else if *temporal_kernel != k {
                return Err("latent_upscaler: inconsistent temporal_kernel across blocks".into());
            }
            expect_float(st, &format!("{pfx}dwconv.bias"), &[channels])?;
            expect_float(
                st,
                &format!("{pfx}pwconv.weight"),
                &[channels, channels, 1, 1, 1],
            )?;
            expect_float(st, &format!("{pfx}pwconv.bias"), &[channels])?;
            kinds.push(UpscalerBlockKind::TemporalConv);
        }
        idx += 1;
    }
    if kinds.is_empty() {
        return Err(format!("latent_upscaler: no blocks found under {stage}"));
    }
    Ok(())
}

fn probe_source<S: MetaSource>(st: &S) -> Result<LatentUpscalerConfig, String> {
    const REQUIRED: [&str; 12] = [
        "conv_in.weight",
        "conv_in.bias",
        "in_blocks.0.emb_layers.1.weight",
        "in_blocks.1.dwconv.weight",
        "conv_out.weight",
        "conv_out.bias",
        "embed.0.weight",
        "embed.0.bias",
        "embed.2.weight",
        "embed.2.bias",
        "norm_out.weight",
        "norm_out.bias",
    ];
    for key in REQUIRED {
        if st.lookup(key).is_none() {
            return Err(format!("latent_upscaler: missing required tensor '{key}'"));
        }
    }
    let Some(ci_w) = st.lookup("conv_in.weight") else {
        return Err("latent_upscaler: missing required tensor 'conv_in.weight'".into());
    };
    if !is_float_dtype(ci_w.dtype)
        || ci_w.shape.len() != 5
        || ci_w.shape[2] != 3
        || ci_w.shape[3] != 3
        || ci_w.shape[4] != 3
    {
        return Err(format!(
            "latent_upscaler: invalid conv_in.weight shape {}",
            format_shape(&ci_w.shape)
        ));
    }
    let channels = ci_w.shape[0];
    let in_channels = ci_w.shape[1];
    if in_channels != LATENT_CHANNELS {
        return Err(format!(
            "latent_upscaler: expected {LATENT_CHANNELS} input channels, got {in_channels}"
        ));
    }
    if channels == 0 || (channels % 32) != 0 {
        return Err("latent_upscaler: channels must be a positive multiple of 32".into());
    }
    expect_float(st, "conv_in.bias", &[channels])?;
    let co_w = expect_float(st, "conv_out.weight", &[in_channels, channels, 3, 3, 3])?;
    expect_float(st, "conv_out.bias", &[in_channels])?;
    expect_float(st, "norm_out.weight", &[channels])?;
    expect_float(st, "norm_out.bias", &[channels])?;

    let Some(e2_w) = st.lookup("embed.2.weight") else {
        return Err("latent_upscaler: missing required tensor 'embed.2.weight'".into());
    };
    if !is_float_dtype(e2_w.dtype)
        || e2_w.shape.len() != 2
        || e2_w.shape[0] == 0
        || e2_w.shape[0] != e2_w.shape[1]
    {
        return Err(format!(
            "latent_upscaler: invalid embed.2.weight shape {}",
            format_shape(&e2_w.shape)
        ));
    }
    let emb_channels = e2_w.shape[0];
    expect_float(st, "embed.0.weight", &[emb_channels, 1])?;
    expect_float(st, "embed.0.bias", &[emb_channels])?;
    expect_float(st, "embed.2.bias", &[emb_channels])?;

    let mut cfg = LatentUpscalerConfig {
        in_channels,
        channels,
        emb_channels,
        temporal_kernel: 0,
        groups: DEFAULT_GROUPS,
        gn_eps: GN_EPS,
        in_blocks: Vec::new(),
        out_blocks: Vec::new(),
        resident_weight_bytes: 0,
        max_raw_conv_bytes: ci_w.bytes.max(co_w.bytes),
        stream_weight_bytes: 0,
        checkpoint_bytes: st.checkpoint_size(),
    };
    validate_stage_blocks(
        st,
        "in_blocks",
        channels,
        emb_channels,
        &mut cfg.temporal_kernel,
        &mut cfg.in_blocks,
        &mut cfg.max_raw_conv_bytes,
    )?;
    validate_stage_blocks(
        st,
        "out_blocks",
        channels,
        emb_channels,
        &mut cfg.temporal_kernel,
        &mut cfg.out_blocks,
        &mut cfg.max_raw_conv_bytes,
    )?;
    if cfg.temporal_kernel == 0 {
        return Err("latent_upscaler: missing TemporalConv block".into());
    }
    cfg.resident_weight_bytes = carve_weights_bytes(&cfg, true);
    cfg.stream_weight_bytes = carve_weights_bytes(&cfg, false);
    Ok(cfg)
}

/// Probe an owned `SafeTensors` checkpoint.
pub fn probe_safetensors(st: &SafeTensors) -> Result<LatentUpscalerConfig, String> {
    probe_source(st)
}

/// Probe a checkpoint on disk via the memory-mapped reader (metadata only).
pub fn probe_path<P: AsRef<Path>>(path: P) -> Result<LatentUpscalerConfig, String> {
    let st = MappedSafeTensors::open(path.as_ref()).map_err(|e| {
        format!(
            "latent_upscaler: cannot open {}: {e}",
            path.as_ref().display()
        )
    })?;
    probe_source(&st)
}

// ---------------------------------------------------------------------------
// Target size, slab bounds, and memory planning
// ---------------------------------------------------------------------------

fn round_to_32(v: f64) -> usize {
    let scaled = (v / 32.0).round_ties_even();
    if !(scaled >= 1.0) {
        32
    } else {
        (scaled as usize).saturating_mul(32)
    }
}

/// Resolve the pixel-space target size (`upscale.cpp::resolve_upscale_target_size`).
/// Explicit `:size=WxH` wins; otherwise round `src * scale` to the nearest
/// multiple of 32 (ties to even), minimum 32.
pub fn resolve_upscale_target_size(
    spec: &LatentUpscalerSpec,
    src_w: usize,
    src_h: usize,
) -> (usize, usize) {
    if spec.width > 0 && spec.height > 0 {
        return (spec.width, spec.height);
    }
    (
        round_to_32(src_w as f64 * spec.scale as f64),
        round_to_32(src_h as f64 * spec.scale as f64),
    )
}

/// Temporal slab window (`SlabBounds`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlabBounds {
    pub t0: usize,
    pub t1: usize,
    pub a: usize,
    pub b: usize,
    pub pad_t: usize,
    pub pad_t_back: usize,
    pub t_offset: usize,
}

/// Port of `upscaler_slab_bounds`.
pub fn upscaler_slab_bounds(t0: usize, slab: usize, total_t: usize, radius: usize) -> SlabBounds {
    let t1 = total_t.min(t0 + slab.max(1));
    let a = t0.saturating_sub(radius);
    let b = total_t.min(t1 + radius);
    SlabBounds {
        t0,
        t1,
        a,
        b,
        pad_t: if t0 == 0 { radius } else { 0 },
        pad_t_back: if t1 == total_t { radius } else { 0 },
        t_offset: t0 - a,
    }
}

fn round_up_usize(value: usize, multiple: usize) -> usize {
    value.div_ceil(multiple) * multiple
}

/// Minimal bump allocator matching `core/bump.h` alignment semantics.
struct BumpMeasure {
    offset: usize,
    peak: usize,
}

impl BumpMeasure {
    fn new() -> Self {
        Self { offset: 0, peak: 0 }
    }

    fn alloc(&mut self, bytes: usize, align: usize) {
        if bytes == 0 {
            return;
        }
        let at = round_up_usize(self.offset, align);
        self.offset = at + bytes;
        self.peak = self.peak.max(self.offset);
    }

    fn total_bytes(&self) -> usize {
        round_up_usize(self.offset.max(self.peak), 256)
    }
}

fn group_norm_stats_workspace_bytes(frames: usize, hw: usize, groups: usize) -> usize {
    if frames == 0 || hw == 0 || groups == 0 {
        return 0;
    }
    let tiles = ((hw + 255) / 256).clamp(1, 256);
    round_up_usize(frames * groups * tiles * 24, 256)
}

fn carve_activations_base_bytes(
    cfg: &LatentUpscalerConfig,
    t: usize,
    h1: usize,
    w1: usize,
    h2: usize,
    w2: usize,
    slab: usize,
) -> usize {
    let hw1 = h1 * w1;
    let hw2 = h2 * w2;
    let max_hw = hw1.max(hw2);
    let radius = (cfg.temporal_kernel / 2).max(1);
    let eff_slab = t.min(slab.max(1));
    let halo_frames = t.min(eff_slab + 2 * radius);
    let mut ctx = BumpMeasure::new();
    let full_elems = t * max_hw * cfg.channels;
    // x, h
    ctx.alloc(full_elems * 2, 256);
    ctx.alloc(full_elems * 2, 256);
    // norm_buf
    ctx.alloc(halo_frames * max_hw * cfg.channels * 2, 256);
    // dw_buf
    ctx.alloc(eff_slab * max_hw * cfg.channels * 2, 256);
    // stats (float2)
    ctx.alloc(cfg.groups * 8, 256);
    // gn workspace
    ctx.alloc(
        group_norm_stats_workspace_bytes(1, t * max_hw, cfg.groups),
        256,
    );
    // blas workspace
    ctx.alloc(BLAS_WS_BYTES, 256);
    ctx.total_bytes()
}

/// Host activation footprint (`upscaler_activation_bytes`) including the
/// temporary input/output stages and raw conv staging area.
pub fn upscaler_activation_bytes(
    cfg: &LatentUpscalerConfig,
    t: usize,
    h1: usize,
    w1: usize,
    h2: usize,
    w2: usize,
    slab: usize,
) -> usize {
    let c_in = cfg.in_channels;
    let c_in_pad = round_up_usize(c_in, 32);
    let base = carve_activations_base_bytes(cfg, t, h1, w1, h2, w2, slab);
    let mut peak = base;
    // Input scope: in_f32, then in_bf16.
    let mut scoped = base;
    scoped = round_up_usize(scoped, 256) + c_in * t * h1 * w1 * 4;
    peak = peak.max(scoped);
    scoped = round_up_usize(scoped, 256) + t * h1 * w1 * c_in_pad * 2;
    peak = peak.max(scoped);
    // Output scope: out_bf16, then out_f32.
    let mut scoped = base;
    scoped = round_up_usize(scoped, 256) + t * h2 * w2 * c_in * 2;
    peak = peak.max(scoped);
    scoped = round_up_usize(scoped, 256) + c_in * t * h2 * w2 * 4;
    peak = peak.max(scoped);
    // Raw conv staging scope.
    let mut scoped = base;
    scoped = round_up_usize(scoped, 256) + cfg.max_raw_conv_bytes.max(1);
    peak = peak.max(scoped);
    round_up_usize(peak, 256)
}

/// Weight footprint (`carve_weights` in `latent_upscaler.cpp`).
pub fn carve_weights_bytes(cfg: &LatentUpscalerConfig, resident: bool) -> usize {
    let c = cfg.channels;
    let c_in = cfg.in_channels;
    let c_in_pad = round_up_usize(c_in, 32);
    let mut b = BumpMeasure::new();
    b.alloc(c_in * 4, 256); // latents_mean
    b.alloc(c_in * 4, 256); // latents_std
    b.alloc(3 * c * 9 * c_in_pad * 2, 256); // conv_in_w
    b.alloc(c * 4, 256); // conv_in_b
    b.alloc(c * 4, 256); // norm_out_w
    b.alloc(c * 4, 256); // norm_out_b
    b.alloc(3 * c_in * 9 * c * 2, 256); // conv_out_w
    b.alloc(c_in * 4, 256); // conv_out_b
    let n_res = cfg.total_res_blocks();
    for _ in 0..n_res {
        b.alloc(c * 4, 256); // in_norm_w
        b.alloc(c * 4, 256); // in_norm_b
        b.alloc(c * 4, 256); // in_conv_b
        b.alloc(c * 4, 256); // out_norm_w
        b.alloc(c * 4, 256); // out_norm_b
        b.alloc(c * 4, 256); // out_conv_b
    }
    let n_tc = cfg.total_temporal_blocks();
    for _ in 0..n_tc {
        b.alloc(c * 4, 256); // norm_w
        b.alloc(c * 4, 256); // norm_b
        b.alloc(c * cfg.temporal_kernel * 4, 256); // dw_w
        b.alloc(c * 4, 256); // dw_b
        b.alloc(c * c * 2, 256); // pw_w
        b.alloc(c * 2, 256); // pw_b
    }
    if resident {
        let conv_elems = 3 * c * 9 * c;
        for _ in 0..(n_res * 2) {
            b.alloc(conv_elems * 2, 256);
        }
    } else {
        let slot_bytes = round_up_usize(cfg.max_raw_conv_bytes, 256);
        // k_ring_slots = 2
        b.alloc(2 * slot_bytes, 256);
        b.alloc(3 * c * 9 * c * 2, 256);
    }
    b.total_bytes()
}

/// Memory tier chosen by `plan_upscaler_memory`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpscalerMemTier {
    ResidentNoEvict,
    StreamNoEvict,
    StreamAfterPark,
    TightSlab1Fallback,
}

impl UpscalerMemTier {
    pub fn as_str(self) -> &'static str {
        match self {
            UpscalerMemTier::ResidentNoEvict => "resident_no_evict",
            UpscalerMemTier::StreamNoEvict => "stream_no_evict",
            UpscalerMemTier::StreamAfterPark => "stream_after_park",
            UpscalerMemTier::TightSlab1Fallback => "tight_slab1_fallback",
        }
    }
}

/// VRAM plan (`UpscalerMemPlan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UpscalerMemPlan {
    pub tier: UpscalerMemTier,
    pub resident: bool,
    pub needs_park: bool,
    pub slab: usize,
    pub activation_bytes: usize,
    pub weight_bytes: usize,
    pub total_vram_bytes: usize,
}

fn sat_add(a: usize, b: usize) -> usize {
    a.saturating_add(b)
}

/// Port of `plan_upscaler_memory`.
pub fn plan_upscaler_memory(
    cfg: &LatentUpscalerConfig,
    t: usize,
    h1: usize,
    w1: usize,
    h2: usize,
    w2: usize,
    avail_no_evict_bytes: usize,
    avail_after_park_bytes: usize,
) -> UpscalerMemPlan {
    let act16 = upscaler_activation_bytes(cfg, t, h1, w1, h2, w2, DEFAULT_SLAB);
    if sat_add(cfg.resident_weight_bytes, act16) <= avail_no_evict_bytes {
        return UpscalerMemPlan {
            tier: UpscalerMemTier::ResidentNoEvict,
            resident: true,
            needs_park: false,
            slab: DEFAULT_SLAB,
            activation_bytes: act16,
            weight_bytes: cfg.resident_weight_bytes,
            total_vram_bytes: cfg.resident_weight_bytes + act16,
        };
    }
    if sat_add(cfg.stream_weight_bytes, act16) <= avail_no_evict_bytes {
        return UpscalerMemPlan {
            tier: UpscalerMemTier::StreamNoEvict,
            resident: false,
            needs_park: false,
            slab: DEFAULT_SLAB,
            activation_bytes: act16,
            weight_bytes: cfg.stream_weight_bytes,
            total_vram_bytes: cfg.stream_weight_bytes + act16,
        };
    }
    for slab in [16usize, 8, 4, 2, 1] {
        let act = upscaler_activation_bytes(cfg, t, h1, w1, h2, w2, slab);
        if sat_add(cfg.stream_weight_bytes, act) <= avail_after_park_bytes {
            return UpscalerMemPlan {
                tier: UpscalerMemTier::StreamAfterPark,
                resident: false,
                needs_park: true,
                slab,
                activation_bytes: act,
                weight_bytes: cfg.stream_weight_bytes,
                total_vram_bytes: cfg.stream_weight_bytes + act,
            };
        }
    }
    let act1 = upscaler_activation_bytes(cfg, t, h1, w1, h2, w2, 1);
    UpscalerMemPlan {
        tier: UpscalerMemTier::TightSlab1Fallback,
        resident: false,
        needs_park: true,
        slab: 1,
        activation_bytes: act1,
        weight_bytes: cfg.stream_weight_bytes,
        total_vram_bytes: cfg.stream_weight_bytes + act1,
    }
}

// ---------------------------------------------------------------------------
// Two-stage schedule planning
// ---------------------------------------------------------------------------

/// Port of `models/common/sampler.cu::shifted_schedule` with the reference
/// double-precision intermediate arithmetic.
pub fn shifted_schedule(
    steps: usize,
    shift: f32,
    max_raw_t: f32,
    final_step_size_scale: f32,
    min_raw_t: f32,
) -> Result<Vec<f32>, String> {
    if steps < 1 {
        return Err("shifted_schedule: steps must be at least 1".into());
    }
    if !(shift.is_finite() && shift > 0.) {
        return Err("shifted_schedule: shift must be finite and positive".into());
    }
    if !(final_step_size_scale.is_finite() && final_step_size_scale > 0.) {
        return Err("shifted_schedule: final_step_size_scale must be finite and positive".into());
    }
    if !(min_raw_t.is_finite()
        && max_raw_t.is_finite()
        && min_raw_t >= 0.
        && max_raw_t <= 1.
        && min_raw_t < max_raw_t)
    {
        return Err("shifted_schedule: require 0 <= min_raw_t < max_raw_t <= 1".into());
    }
    let min_t = min_raw_t as f64;
    let max_t = max_raw_t as f64;
    let scale = final_step_size_scale as f64;
    let sh = shift as f64;
    let end_t = (max_t - min_t) * scale / (steps as f64 - 1.0 + scale) + min_t;
    let mut sigmas = Vec::with_capacity(steps + 1);
    for i in 0..steps {
        let raw_t = if steps == 1 {
            max_t
        } else {
            max_t + (end_t - max_t) * (i as f64 / (steps - 1) as f64)
        };
        sigmas.push(((sh * raw_t) / (1.0 + (sh - 1.0) * raw_t)) as f32);
    }
    sigmas.push(0.);
    for pair in sigmas.windows(2) {
        if !(pair[1] < pair[0]) {
            return Err(
                "shifted_schedule: parameters produced a non-strictly-decreasing sigma schedule"
                    .into(),
            );
        }
    }
    Ok(sigmas)
}

/// Reference `shift_sigma`: map `to` through raw space with `from`.
fn ref_shift_sigma(to: f32, from: f32, to_shift: f32) -> f32 {
    let x = to / from;
    to_shift * x / (1. + (to_shift - 1.) * x)
}

/// Request parameters feeding split schedule construction. Mirrors the subset
/// of reference `Options`/`StepHead` the planner reads.
#[derive(Debug, Clone, Copy)]
pub struct SplitScheduleRequest<'a> {
    /// Explicit `--knots` list, if the user supplied one.
    pub explicit_knots: Option<&'a [f32]>,
    /// Explicit `--steps`, or 0 when unspecified.
    pub steps: usize,
    /// Video shift (with audio shift handled by the grid builder).
    pub shift_video: f32,
    /// True when the sampler is `piflow` (disables the 6-step Pika ladder).
    pub sampler_is_piflow: bool,
    /// True when the head is `plain` (the only head in this engine).
    pub head_is_plain: bool,
}

fn has_explicit_knot_list(req: &SplitScheduleRequest<'_>) -> bool {
    req.explicit_knots.map_or(false, |k| k.len() >= 2)
}

fn build_split_full_schedule(
    spec: &LatentUpscalerSpec,
    req: &SplitScheduleRequest<'_>,
    total: usize,
) -> Result<Vec<f32>, String> {
    if has_explicit_knot_list(req) {
        let knots = req.explicit_knots.unwrap();
        if knots.len() - 1 != total {
            return Err(format!(
                "latent-upscaler: explicit --knots has {} steps, expected {}+{}={}",
                knots.len() - 1,
                spec.stage1_steps,
                spec.stage2_steps,
                total
            ));
        }
        return Ok(knots.to_vec());
    }
    if req.steps > 0 && req.steps != total {
        return Err(format!(
            "latent-upscaler: --steps {} does not match {}+{}={}",
            req.steps, spec.stage1_steps, spec.stage2_steps, total
        ));
    }
    if total == 6 && req.head_is_plain && req.steps == 0 && !req.sampler_is_piflow {
        return Ok(vec![1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0]);
    }
    // Only the plain head exists in this engine; horizon heads use their own
    // default_final_step_scale, plain uses 0.5.
    shifted_schedule(total, req.shift_video, 1.0, 0.5, 0.0)
}

/// Two-stage schedule plan (`TwoStagePlan` in `pipeline/internal.h`).
#[derive(Debug, Clone, PartialEq)]
pub struct TwoStagePlan {
    pub active: bool,
    pub stage1_knots: Vec<f32>,
    pub stage2_knots: Vec<f32>,
    pub stage1_stop_after_step: usize,
    pub split_sigma: f32,
    pub target_width: usize,
    pub target_height: usize,
    /// Stage-2 grid generated by [`TwoStagePlan::stage_grids`]; empty for
    /// upscale-only.
    pub stage1_steps: usize,
    pub stage2_steps: usize,
}

impl TwoStagePlan {
    pub fn stage1_grid(&self, shift: [f32; 2]) -> Result<Vec<VideoStep>, String> {
        knots_to_grid(&self.stage1_knots, shift)
    }

    pub fn stage2_grid(&self, shift: [f32; 2]) -> Result<Vec<VideoStep>, String> {
        knots_to_grid(&self.stage2_knots, shift)
    }
}

/// Port of `plan_two_stage_schedule`.
///
/// `base_knots` is the schedule resolved for the initial request (used for
/// upscale-only and refine modes, and ignored for split mode just like the
/// reference reads `opts.pack.knots` only for explicit-knot split checks).
pub fn plan_two_stage_schedule(
    spec: &LatentUpscalerSpec,
    req: &SplitScheduleRequest<'_>,
    base_knots: &[f32],
) -> Result<TwoStagePlan, String> {
    let mut plan = TwoStagePlan {
        active: spec.active(),
        stage1_knots: Vec::new(),
        stage2_knots: Vec::new(),
        stage1_stop_after_step: 0,
        split_sigma: 0.,
        target_width: 0,
        target_height: 0,
        stage1_steps: 0,
        stage2_steps: 0,
    };
    if !spec.active() {
        return Ok(plan);
    }
    match spec.mode {
        LatentUpscaleMode::UpscaleOnly => {
            plan.stage1_knots = base_knots.to_vec();
            plan.stage1_steps = base_knots.len().saturating_sub(1);
            return Ok(plan);
        }
        LatentUpscaleMode::Refine => {
            plan.stage1_knots = base_knots.to_vec();
            plan.stage2_knots =
                crate::video_inpaint::denoise_sigmas(base_knots, spec.denoise, req.shift_video)?;
            plan.split_sigma = *plan.stage2_knots.first().unwrap_or(&0.);
            plan.stage1_steps = base_knots.len().saturating_sub(1);
            plan.stage2_steps = plan.stage2_knots.len().saturating_sub(1);
            return Ok(plan);
        }
        LatentUpscaleMode::Split => {}
    }

    let s1 = spec.stage1_steps;
    let s2 = spec.stage2_steps;
    let total = s1 + s2;
    let full = build_split_full_schedule(spec, req, total)?;
    let default_split = full[s1];
    let sigma_split = if spec.split_sigma > 0. {
        spec.split_sigma
    } else {
        default_split
    };
    if spec.split_sigma > 0. && !(sigma_split > 0. && sigma_split < full[s1 - 1]) {
        return Err(format!(
            "latent-upscaler: split={} must be in (0, {:.4})",
            spec.split_sigma,
            full[s1 - 1]
        ));
    }
    plan.stage1_stop_after_step = s1;
    plan.split_sigma = sigma_split;
    if spec.split_sigma > 0. {
        plan.stage1_knots = full[..s1].to_vec();
        plan.stage1_knots.push(sigma_split);
        plan.stage1_knots.push(0.);
        if s2 == 1 {
            plan.stage2_knots = vec![sigma_split, 0.];
        } else {
            let mut stage2 = shifted_schedule(
                s2,
                req.shift_video,
                ref_shift_sigma(sigma_split, req.shift_video, 1.0),
                0.5,
                0.0,
            )?;
            stage2[0] = sigma_split;
            plan.stage2_knots = stage2;
        }
    } else {
        plan.stage1_knots = full.clone();
        plan.stage2_knots = full[s1..].to_vec();
    }
    plan.stage1_steps = plan.stage1_knots.len().saturating_sub(1);
    plan.stage2_steps = plan.stage2_knots.len().saturating_sub(1);
    Ok(plan)
}

/// Build the video/audio sampling steps for one stage from a sigma ladder.
pub fn knots_to_grid(knots: &[f32], shift: [f32; 2]) -> Result<Vec<VideoStep>, String> {
    let [sv, sa] = shift;
    if !(sv.is_finite() && sa.is_finite() && sv > 0. && sa > 0.) || !(sv / sa).is_finite() {
        return Err("latent-upscaler: shift must be positive finite".into());
    }
    if knots.len() < 2 {
        return Err("latent-upscaler: schedule needs at least 2 sigmas".into());
    }
    let mut out = Vec::with_capacity(knots.len() - 1);
    for pair in knots.windows(2) {
        let (video, next) = (pair[0], pair[1]);
        let audio = audio_sigma(video, sv, sa);
        if !(video > next && next >= 0. && video <= 1. && audio > 0. && audio <= 1.) {
            return Err("latent-upscaler: invalid sigma schedule".into());
        }
        out.push(VideoStep {
            video,
            audio,
            next,
            audio_scale: sv / sa,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Host numeric helpers
// ---------------------------------------------------------------------------

/// Convert f32 to raw bf16 bits with round-to-nearest-even (matching
/// `__float2bfloat16_rn`).
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    (to_bf16(x).to_bits() >> 16) as u16
}

/// Widen raw bf16 bits to f32.
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    crate::safetensors::bf16_to_f32(bits)
}

/// `silu(x) = x / (1 + exp(-x))` in f32 (host form of the reference).
#[inline]
pub fn silu_f32(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// Compute the scale embedding `e_tilde` from the checkpoint's `embed.*`
/// weights (`compute_scale_embedding`).
pub fn compute_scale_embedding(
    st: &SafeTensors,
    cfg: &LatentUpscalerConfig,
    scale: f32,
) -> Result<Vec<f32>, String> {
    let e_dim = cfg.emb_channels;
    let w0 = read_f32(st, "embed.0.weight")?;
    let b0 = read_f32(st, "embed.0.bias")?;
    let w2 = read_f32(st, "embed.2.weight")?;
    let b2 = read_f32(st, "embed.2.bias")?;
    let x0 = scale - 1.0;
    let mut h0 = vec![0f32; e_dim];
    for i in 0..e_dim {
        h0[i] = silu_f32(w0[i] * x0 + b0[i]);
    }
    let mut e_tilde = vec![0f32; e_dim];
    for i in 0..e_dim {
        let mut acc = b2[i];
        for j in 0..e_dim {
            acc += w2[i * e_dim + j] * h0[j];
        }
        e_tilde[i] = silu_f32(acc);
    }
    Ok(e_tilde)
}

/// Fold the AdaGN embedding into the output norm affine (`fold_adagn_host`).
pub fn fold_adagn(
    st: &SafeTensors,
    prefix: &str,
    e_tilde: &[f32],
    channels: usize,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let e_dim = e_tilde.len();
    let emb_w = read_f32(st, &format!("{prefix}emb_layers.1.weight"))?;
    let emb_b = read_f32(st, &format!("{prefix}emb_layers.1.bias"))?;
    let nw = read_f32(st, &format!("{prefix}out_norm.weight"))?;
    let nb = read_f32(st, &format!("{prefix}out_norm.bias"))?;
    let mut w_out = vec![0f32; channels];
    let mut b_out = vec![0f32; channels];
    for i in 0..channels {
        let mut gamma = emb_b[i];
        let mut beta = emb_b[channels + i];
        let r_g = i * e_dim;
        let r_b = (channels + i) * e_dim;
        for j in 0..e_dim {
            gamma += emb_w[r_g + j] * e_tilde[j];
            beta += emb_w[r_b + j] * e_tilde[j];
        }
        let one_plus_g = 1.0 + gamma;
        w_out[i] = nw[i] * one_plus_g;
        b_out[i] = nb[i] * one_plus_g + beta;
    }
    Ok((w_out, b_out))
}

/// Transpose a conv3d weight `[c_out, c_in, kt, 9]` into the kernel layout
/// `[kt, c_out, 9, c_in_pad]` as bf16 bits (`transpose_conv3d_weight_to_bf16`).
pub fn transpose_conv3d_weight_to_bf16(
    src: &[f32],
    c_out: usize,
    c_in: usize,
    c_in_pad: usize,
    kt: usize,
) -> Vec<u16> {
    let total = kt * c_out * 9 * c_in_pad;
    let mut dst = vec![0u16; total];
    for dt in 0..kt {
        for co in 0..c_out {
            for sp in 0..9 {
                let base = ((dt * c_out + co) * 9 + sp) * c_in_pad;
                for ci in 0..c_in {
                    let src_idx = ((co * c_in + ci) * kt + dt) * 9 + sp;
                    dst[base + ci] = f32_to_bf16_bits(src[src_idx]);
                }
            }
        }
    }
    dst
}

/// Convenience wrapper returning bf16-rounded f32 values in kernel layout.
pub fn transpose_conv3d_weight_values(
    src: &[f32],
    c_out: usize,
    c_in: usize,
    c_in_pad: usize,
    kt: usize,
) -> Vec<f32> {
    transpose_conv3d_weight_to_bf16(src, c_out, c_in, c_in_pad, kt)
        .into_iter()
        .map(bf16_bits_to_f32)
        .collect()
}

fn read_f32(st: &SafeTensors, name: &str) -> Result<Vec<f32>, String> {
    st.f32_any(name)
        .map_err(|e| format!("latent_upscaler: cannot read {name}: {e}"))
}

/// GroupNorm statistics for one frame across all spatial positions, computed
/// in double precision like the reference kernel, then rounded to f32.
pub fn group_norm_stats(x: &[f32], channels: usize, groups: usize, eps: f32) -> Vec<(f32, f32)> {
    let c_per_g = channels / groups;
    let hw = x.len() / channels;
    let mut stats = vec![(0f32, 0f32); groups];
    for g in 0..groups {
        let c0 = g * c_per_g;
        let mut sum = 0f64;
        let mut count = 0u64;
        for c in c0..c0 + c_per_g {
            for p in 0..hw {
                sum += x[p * channels + c] as f64;
                count += 1;
            }
        }
        let mean = if count > 0 { sum / count as f64 } else { 0. };
        let mut m2 = 0f64;
        for c in c0..c0 + c_per_g {
            for p in 0..hw {
                let d = x[p * channels + c] as f64 - mean;
                m2 += d * d;
            }
        }
        let var = if count > 0 {
            (m2 / count as f64).max(0.)
        } else {
            0.
        };
        let rstd = 1.0 / (var + eps as f64).sqrt();
        stats[g] = (mean as f32, rstd as f32);
    }
    stats
}

fn group_norm_apply_slab(
    x: &[f32],
    stats: &[(f32, f32)],
    weight: &[f32],
    bias: &[f32],
    out: &mut [f32],
    channels: usize,
    groups: usize,
    silu: bool,
) {
    let c_per_g = channels / groups;
    for (pix, row) in x.chunks_exact(channels).enumerate() {
        for c in 0..channels {
            let (mean, rstd) = stats[c / c_per_g];
            let mut v = (row[c] - mean) * rstd;
            v *= weight[c];
            v += bias[c];
            if silu {
                v = silu_f32(v);
            }
            out[pix * channels + c] = to_bf16(v);
        }
    }
}

/// Slabbed GroupNorm-apply + 3D conv, matching `run_conv3d_slabbed_gn`.
#[allow(clippy::too_many_arguments)]
fn run_conv3d_slabbed_gn(
    x_in: &[f32],
    stats: &[(f32, f32)],
    gn_w: &[f32],
    gn_b: &[f32],
    conv_w: &[f32],
    conv_b: &[f32],
    residual: Option<&[f32]>,
    y_out: &mut [f32],
    t: usize,
    h: usize,
    w: usize,
    c_in: usize,
    c_out: usize,
    groups: usize,
    slab: usize,
) {
    let hw = h * w;
    let frame_in = hw * c_in;
    let frame_out = hw * c_out;
    let mut t0 = 0usize;
    while t0 < t {
        let sb = upscaler_slab_bounds(t0, slab, t, 1);
        let n_in = sb.b - sb.a;
        let n_out = sb.t1 - sb.t0;
        let mut norm_buf = vec![0f32; n_in * frame_in];
        group_norm_apply_slab(
            &x_in[sb.a * frame_in..sb.b * frame_in],
            stats,
            gn_w,
            gn_b,
            &mut norm_buf,
            c_in,
            groups,
            true,
        );
        let mut y_slab = vec![0f32; n_out * frame_out];
        conv3d_slab(
            &norm_buf,
            conv_w,
            conv_b,
            residual.map(|r| &r[sb.t0 * frame_out..]),
            &mut y_slab,
            n_out,
            n_in,
            h,
            w,
            c_in,
            c_out,
            sb.pad_t,
        );
        y_out[sb.t0 * frame_out..sb.t1 * frame_out].copy_from_slice(&y_slab);
        t0 += slab.max(1);
    }
}

/// 3D conv over an ND[HWC] slab. `weight` is already transposed into
/// `[kt=3][c_out][9][c_in]` bf16-rounded layout. Input frames outside the slab
/// map to global frames via `t0 - radius + to + dt`, matching the reference's
/// `pad_t`/`t_offset` bookkeeping.
#[allow(clippy::too_many_arguments)]
fn conv3d_slab(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    residual: Option<&[f32]>,
    out: &mut [f32],
    frames: usize,
    frames_in: usize,
    h: usize,
    w: usize,
    c_in: usize,
    c_out: usize,
    _pad_t: usize,
) {
    let hw = h * w;
    // The caller slices x and residual to the slab start, so the local input
    // frame corresponding to output local frame `to` and kernel tap `dt` is
    // `to + dt - pad_local`. `pad_local` depends on the slab's position and is
    // encoded in the reference's `pad_t` field, which is 1 only for the first
    // slab; for later slabs the input slice starts `radius` frames earlier.
    let pad_local = _pad_t as isize;
    let w_dt_stride = c_out * 9 * c_in;
    for to in 0..frames {
        let out_frame = &mut out[to * hw * c_out..(to + 1) * hw * c_out];
        for dt in 0..3usize {
            let src_local = to as isize + dt as isize - pad_local;
            if src_local < 0 || src_local >= frames_in as isize {
                continue;
            }
            let src_frame =
                &x[src_local as usize * hw * c_in..(src_local as usize + 1) * hw * c_in];
            let w_dt = &weight[dt * w_dt_stride..(dt + 1) * w_dt_stride];
            for oy in 0..h {
                for ox in 0..w {
                    let out_pix = (oy * w + ox) * c_out;
                    for kh in 0..3usize {
                        let iy = oy as isize + kh as isize - 1;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        for kw in 0..3usize {
                            let ix = ox as isize + kw as isize - 1;
                            if ix < 0 || ix >= w as isize {
                                continue;
                            }
                            let src_pix = ((iy as usize) * w + ix as usize) * c_in;
                            let sp = kh * 3 + kw;
                            for co in 0..c_out {
                                let w_row = &w_dt[(co * 9 + sp) * c_in..(co * 9 + sp + 1) * c_in];
                                let mut acc = 0f32;
                                for ci in 0..c_in {
                                    acc = src_frame[src_pix + ci].mul_add(w_row[ci], acc);
                                }
                                out_frame[out_pix + co] += acc;
                            }
                        }
                    }
                }
            }
        }
        // Add bias and residual, round to bf16.
        for pix in 0..hw {
            let base = pix * c_out;
            let res = residual.map(|r| &r[to * hw * c_out + base..to * hw * c_out + base + c_out]);
            for co in 0..c_out {
                let mut v = out_frame[base + co] + bias[co];
                if let Some(r) = res {
                    v += r[co];
                }
                out_frame[base + co] = to_bf16(v);
            }
        }
    }
}

/// Temporal depthwise conv (`temporal_dwconv_ndhwc_bf16`).
#[allow(clippy::too_many_arguments)]
fn temporal_dwconv_slab(
    src: &[f32],
    weight: &[f32],
    bias: &[f32],
    dst: &mut [f32],
    frames_in: usize,
    frames_out: usize,
    t_offset: usize,
    hw: usize,
    channels: usize,
    kt: usize,
) {
    let radius = kt / 2;
    for to in 0..frames_out {
        for pix in 0..hw {
            let tc = to + t_offset;
            for c in 0..channels {
                let mut acc = bias[c];
                for dt in 0..kt {
                    let ti = tc as isize + dt as isize - radius as isize;
                    if ti < 0 || ti >= frames_in as isize {
                        continue;
                    }
                    let v = src[(ti as usize * hw + pix) * channels + c];
                    acc = v.mul_add(weight[c * kt + dt], acc);
                }
                dst[(to * hw + pix) * channels + c] = to_bf16(acc);
            }
        }
    }
}

/// Dense GEMM `y[m, n] = bias[n] + sum_k x[m, k] * w[n, k]` with bf16 inputs
/// and bf16 output (`dense_gemm` with `trans_w=true`).
fn dense_gemm_bf16(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    y: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    for row in 0..m {
        let xr = &x[row * k..(row + 1) * k];
        for col in 0..n {
            let wr = &w[col * k..(col + 1) * k];
            let mut acc = bias[col];
            for i in 0..k {
                acc = xr[i].mul_add(wr[i], acc);
            }
            y[row * n + col] = to_bf16(acc);
        }
    }
}

/// Bilinear resize of an ND[HWC] bf16-valued tensor (`resize_bilinear_ndhwc_bf16`).
#[allow(clippy::too_many_arguments)]
fn resize_bilinear_ndhwc(
    src: &[f32],
    dst: &mut [f32],
    frames: usize,
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    channels: usize,
) {
    let scale_y = h_in as f32 / h_out as f32;
    let scale_x = w_in as f32 / w_out as f32;
    let in_frame = h_in * w_in * channels;
    let out_frame = h_out * w_out * channels;
    for f in 0..frames {
        let sframe = &src[f * in_frame..(f + 1) * in_frame];
        let dframe = &mut dst[f * out_frame..(f + 1) * out_frame];
        for oy in 0..h_out {
            let sy = ((oy as f32 + 0.5) * scale_y - 0.5).clamp(0., (h_in - 1) as f32);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(h_in - 1);
            let fy = sy - y0 as f32;
            for ox in 0..w_out {
                let sx = ((ox as f32 + 0.5) * scale_x - 0.5).clamp(0., (w_in - 1) as f32);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(w_in - 1);
                let fx = sx - x0 as f32;
                let w00 = (1.0 - fy) * (1.0 - fx);
                let w01 = (1.0 - fy) * fx;
                let w10 = fy * (1.0 - fx);
                let w11 = fy * fx;
                let p00 = (y0 * w_in + x0) * channels;
                let p01 = (y0 * w_in + x1) * channels;
                let p10 = (y1 * w_in + x0) * channels;
                let p11 = (y1 * w_in + x1) * channels;
                let dbase = (oy * w_out + ox) * channels;
                for c in 0..channels {
                    let v00 = sframe[p00 + c];
                    let v01 = sframe[p01 + c];
                    let v10 = sframe[p10 + c];
                    let v11 = sframe[p11 + c];
                    let inner = v11 * w11;
                    let v = v00.mul_add(w00, v01.mul_add(w01, v10.mul_add(w10, inner)));
                    dframe[dbase + c] = to_bf16(v);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// CPU forward reference
// ---------------------------------------------------------------------------

/// Renormalise CT[hw] f32 video latents into ND[HWC] bf16-valued layout with
/// padded channels zeroed (`renorm_video_to_ndhwc_bf16`).
pub fn renorm_video_to_ndhwc_bf16(
    src_cthw: &[f32],
    mean: &[f32],
    std_dev: &[f32],
    dst: &mut [f32],
    t: usize,
    h: usize,
    w: usize,
    c_in: usize,
    c_padded: usize,
) {
    let thw = t * h * w;
    for pix in 0..thw {
        for c in 0..c_padded {
            dst[pix * c_padded + c] = if c < c_in {
                to_bf16((src_cthw[c * thw + pix] - mean[c]) / std_dev[c])
            } else {
                0.0
            };
        }
    }
}

/// Inverse normalisation ND[HWC] bf16 -> CT[hw] f32
/// (`unrenorm_ndhwc_bf16_to_video`).
pub fn unrenorm_ndhwc_bf16_to_video(
    src_ndhwc: &[f32],
    mean: &[f32],
    std_dev: &[f32],
    dst_cthw: &mut [f32],
    t: usize,
    h: usize,
    w: usize,
    c_out: usize,
) {
    let thw = t * h * w;
    for c in 0..c_out {
        for pix in 0..thw {
            let y = src_ndhwc[pix * c_out + c];
            dst_cthw[c * thw + pix] = y.mul_add(std_dev[c], mean[c]);
        }
    }
}

struct ResBlockHost {
    in_norm_w: Vec<f32>,
    in_norm_b: Vec<f32>,
    in_conv_w: Vec<f32>,
    in_conv_b: Vec<f32>,
    out_norm_w: Vec<f32>,
    out_norm_b: Vec<f32>,
    out_conv_w: Vec<f32>,
    out_conv_b: Vec<f32>,
}

struct TemporalBlockHost {
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    pw_w: Vec<f32>,
    pw_b: Vec<f32>,
}

struct HostWeights {
    conv_in_w: Vec<f32>,
    conv_in_b: Vec<f32>,
    norm_out_w: Vec<f32>,
    norm_out_b: Vec<f32>,
    conv_out_w: Vec<f32>,
    conv_out_b: Vec<f32>,
    res_blocks: Vec<ResBlockHost>,
    temp_blocks: Vec<TemporalBlockHost>,
}

fn load_host_weights(
    st: &SafeTensors,
    cfg: &LatentUpscalerConfig,
    scale: f32,
) -> Result<HostWeights, String> {
    let c = cfg.channels;
    let c_in = cfg.in_channels;
    let c_in_pad = cfg.c_in_padded();
    let e_tilde = compute_scale_embedding(st, cfg, scale)?;

    let conv_in_raw = read_f32(st, "conv_in.weight")?;
    let conv_in_w = transpose_conv3d_weight_values(&conv_in_raw, c, c_in, c_in_pad, 3);
    let conv_out_raw = read_f32(st, "conv_out.weight")?;
    let conv_out_w = transpose_conv3d_weight_values(&conv_out_raw, c_in, c, c, 3);

    let mut res_blocks = Vec::new();
    let mut temp_blocks = Vec::new();
    for (stage, kinds) in [
        ("in_blocks", &cfg.in_blocks),
        ("out_blocks", &cfg.out_blocks),
    ] {
        for (idx, kind) in kinds.iter().enumerate() {
            let pfx = block_prefix(stage, idx);
            match kind {
                UpscalerBlockKind::ResBlock => {
                    let w1 = read_f32(st, &format!("{pfx}in_layers.2.weight"))?;
                    let w2 = read_f32(st, &format!("{pfx}out_layers.2.weight"))?;
                    let (out_norm_w, out_norm_b) = fold_adagn(st, &pfx, &e_tilde, c)?;
                    res_blocks.push(ResBlockHost {
                        in_norm_w: read_f32(st, &format!("{pfx}in_layers.0.weight"))?,
                        in_norm_b: read_f32(st, &format!("{pfx}in_layers.0.bias"))?,
                        in_conv_w: transpose_conv3d_weight_values(&w1, c, c, c, 3),
                        in_conv_b: read_f32(st, &format!("{pfx}in_layers.2.bias"))?,
                        out_norm_w,
                        out_norm_b,
                        out_conv_w: transpose_conv3d_weight_values(&w2, c, c, c, 3),
                        out_conv_b: read_f32(st, &format!("{pfx}out_layers.2.bias"))?,
                    });
                }
                UpscalerBlockKind::TemporalConv => {
                    let pw_w = read_f32(st, &format!("{pfx}pwconv.weight"))?
                        .into_iter()
                        .map(to_bf16)
                        .collect();
                    let pw_b = read_f32(st, &format!("{pfx}pwconv.bias"))?
                        .into_iter()
                        .map(to_bf16)
                        .collect();
                    temp_blocks.push(TemporalBlockHost {
                        norm_w: read_f32(st, &format!("{pfx}norm.weight"))?,
                        norm_b: read_f32(st, &format!("{pfx}norm.bias"))?,
                        dw_w: read_f32(st, &format!("{pfx}dwconv.weight"))?,
                        dw_b: read_f32(st, &format!("{pfx}dwconv.bias"))?,
                        pw_w,
                        pw_b,
                    });
                }
            }
        }
    }
    Ok(HostWeights {
        conv_in_w,
        conv_in_b: read_f32(st, "conv_in.bias")?,
        norm_out_w: read_f32(st, "norm_out.weight")?,
        norm_out_b: read_f32(st, "norm_out.bias")?,
        conv_out_w,
        conv_out_b: read_f32(st, "conv_out.bias")?,
        res_blocks,
        temp_blocks,
    })
}

fn run_stage_blocks_cpu(
    cfg: &LatentUpscalerConfig,
    kinds: &[UpscalerBlockKind],
    wt: &HostWeights,
    x: &mut [f32],
    h_buf: &mut [f32],
    t: usize,
    h: usize,
    w: usize,
    slab: usize,
    res_idx: &mut usize,
    tc_idx: &mut usize,
) {
    let c = cfg.channels;
    let hw = h * w;
    let thw = t * hw;
    let frame_elems = hw * c;
    let radius = cfg.temporal_kernel / 2;
    let n_elems = thw * c;
    for kind in kinds {
        match kind {
            UpscalerBlockKind::ResBlock => {
                let rb = &wt.res_blocks[*res_idx];
                let stats = group_norm_stats(&x[..n_elems], c, cfg.groups, cfg.gn_eps);
                run_conv3d_slabbed_gn(
                    x,
                    &stats,
                    &rb.in_norm_w,
                    &rb.in_norm_b,
                    &rb.in_conv_w,
                    &rb.in_conv_b,
                    None,
                    h_buf,
                    t,
                    h,
                    w,
                    c,
                    c,
                    cfg.groups,
                    slab,
                );
                let stats = group_norm_stats(&h_buf[..n_elems], c, cfg.groups, cfg.gn_eps);
                // Second conv writes in-place into x with x as residual.
                let mut next_x = vec![0f32; thw * c];
                run_conv3d_slabbed_gn(
                    h_buf,
                    &stats,
                    &rb.out_norm_w,
                    &rb.out_norm_b,
                    &rb.out_conv_w,
                    &rb.out_conv_b,
                    Some(x),
                    &mut next_x,
                    t,
                    h,
                    w,
                    c,
                    c,
                    cfg.groups,
                    slab,
                );
                x.copy_from_slice(&next_x);
                *res_idx += 1;
            }
            UpscalerBlockKind::TemporalConv => {
                let tc = &wt.temp_blocks[*tc_idx];
                let stats = group_norm_stats(&x[..n_elems], c, cfg.groups, cfg.gn_eps);
                let mut t0 = 0usize;
                while t0 < t {
                    let sb = upscaler_slab_bounds(t0, slab, t, radius);
                    let n_in = sb.b - sb.a;
                    let n_out = sb.t1 - sb.t0;
                    let mut norm_buf = vec![0f32; n_in * hw * c];
                    group_norm_apply_slab(
                        &x[sb.a * frame_elems..sb.b * frame_elems],
                        &stats,
                        &tc.norm_w,
                        &tc.norm_b,
                        &mut norm_buf,
                        c,
                        cfg.groups,
                        true,
                    );
                    let mut dw_buf = vec![0f32; n_out * hw * c];
                    temporal_dwconv_slab(
                        &norm_buf,
                        &tc.dw_w,
                        &tc.dw_b,
                        &mut dw_buf,
                        n_in,
                        n_out,
                        sb.t_offset,
                        hw,
                        c,
                        cfg.temporal_kernel,
                    );
                    dense_gemm_bf16(
                        &dw_buf,
                        &tc.pw_w,
                        &tc.pw_b,
                        &mut h_buf[sb.t0 * frame_elems..sb.t1 * frame_elems],
                        n_out * hw,
                        c,
                        c,
                    );
                    t0 += slab.max(1);
                }
                for i in 0..thw * c {
                    x[i] = to_bf16(x[i] + h_buf[i]);
                }
                *tc_idx += 1;
            }
        }
    }
}

/// Run the full latent upscaler on CPU for testing and oracle comparison.
///
/// `video_latent` uses the engine's CT[hw] f32 layout with
/// `LATENT_CHANNELS * t * h1 * w1` elements. The returned buffer has the same
/// layout at `h2 x w2`.
pub fn upscale_cpu(
    st: &SafeTensors,
    config: &LatentUpscalerConfig,
    video_latent: &[f32],
    t: usize,
    h1: usize,
    w1: usize,
    h2: usize,
    w2: usize,
    slab: usize,
) -> Result<Vec<f32>, String> {
    if t == 0 || h1 == 0 || w1 == 0 || h2 == 0 || w2 == 0 {
        return Err("latent_upscaler::upscale: invalid latent shape".into());
    }
    let in_floats = LATENT_CHANNELS * t * h1 * w1;
    if video_latent.len() != in_floats {
        return Err("latent_upscaler::upscale: video_latent size mismatch".into());
    }
    if h2 == h1 && w2 == w1 {
        return Ok(video_latent.to_vec());
    }
    let cfg = config;
    let c = cfg.channels;
    let c_in = cfg.in_channels;
    let c_in_pad = cfg.c_in_padded();
    let scale = 0.5 * (w2 as f32 / w1 as f32 + h2 as f32 / h1 as f32);
    let wt = load_host_weights(st, cfg, scale)?;
    let slab = slab.max(1).min(t.max(1)).max(1);

    // Input renorm + conv_in.
    let mut in_ndhwc = vec![0f32; t * h1 * w1 * c_in_pad];
    renorm_video_to_ndhwc_bf16(
        video_latent,
        &LATENTS_MEAN,
        &LATENTS_STD,
        &mut in_ndhwc,
        t,
        h1,
        w1,
        c_in,
        c_in_pad,
    );
    let mut x = vec![0f32; t * h1 * w1 * c];
    {
        let frame_in = h1 * w1 * c_in_pad;
        let frame_out = h1 * w1 * c;
        let mut t0 = 0usize;
        while t0 < t {
            let sb = upscaler_slab_bounds(t0, slab, t, 1);
            let n_in = sb.b - sb.a;
            let n_out = sb.t1 - sb.t0;
            conv3d_slab(
                &in_ndhwc[sb.a * frame_in..sb.b * frame_in],
                &wt.conv_in_w,
                &wt.conv_in_b,
                None,
                &mut x[sb.t0 * frame_out..sb.t1 * frame_out],
                n_out,
                n_in,
                h1,
                w1,
                c_in_pad,
                c,
                sb.pad_t,
            );
            t0 += slab;
        }
    }
    let mut h_buf = vec![0f32; t * h1.max(h2) * w1.max(w2) * c];
    let mut res_idx = 0usize;
    let mut tc_idx = 0usize;
    run_stage_blocks_cpu(
        cfg,
        &cfg.in_blocks,
        &wt,
        &mut x,
        &mut h_buf,
        t,
        h1,
        w1,
        slab,
        &mut res_idx,
        &mut tc_idx,
    );

    // Bilinear resize to h2 x w2 and swap.
    let mut x_resized = vec![0f32; t * h2 * w2 * c];
    resize_bilinear_ndhwc(&x, &mut x_resized, t, h1, w1, h2, w2, c);
    x = x_resized;
    h_buf = vec![0f32; t * h2 * w2 * c];
    run_stage_blocks_cpu(
        cfg,
        &cfg.out_blocks,
        &wt,
        &mut x,
        &mut h_buf,
        t,
        h2,
        w2,
        slab,
        &mut res_idx,
        &mut tc_idx,
    );

    // Final norm_out + conv_out.
    let stats = group_norm_stats(&x, c, cfg.groups, cfg.gn_eps);
    let mut out_bf16 = vec![0f32; t * h2 * w2 * c_in];
    run_conv3d_slabbed_gn(
        &x,
        &stats,
        &wt.norm_out_w,
        &wt.norm_out_b,
        &wt.conv_out_w,
        &wt.conv_out_b,
        None,
        &mut out_bf16,
        t,
        h2,
        w2,
        c,
        c_in,
        cfg.groups,
        slab,
    );
    let out_floats = c_in * t * h2 * w2;
    let mut out = vec![0f32; out_floats];
    unrenorm_ndhwc_bf16_to_video(
        &out_bf16,
        &LATENTS_MEAN,
        &LATENTS_STD,
        &mut out,
        t,
        h2,
        w2,
        c_in,
    );
    Ok(out)
}

/// Open a checkpoint and run [`upscale_cpu`].
pub fn upscale_cpu_checkpoint<P: AsRef<Path>>(
    checkpoint: P,
    video_latent: &[f32],
    t: usize,
    h1: usize,
    w1: usize,
    h2: usize,
    w2: usize,
    slab: usize,
) -> Result<Vec<f32>, String> {
    let path = checkpoint.as_ref();
    if t == 0 || h1 == 0 || w1 == 0 || h2 == 0 || w2 == 0 {
        return Err("latent_upscaler::upscale: invalid latent shape".into());
    }
    let in_floats = LATENT_CHANNELS * t * h1 * w1;
    if video_latent.len() != in_floats {
        return Err("latent_upscaler::upscale: video_latent size mismatch".into());
    }
    if h2 == h1 && w2 == w1 {
        return Ok(video_latent.to_vec());
    }
    let st = SafeTensors::open(path)
        .map_err(|e| format!("latent_upscaler: cannot open {}: {e}", path.display()))?;
    let cfg = probe_safetensors(&st)?;
    upscale_cpu(&st, &cfg, video_latent, t, h1, w1, h2, w2, slab)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::SafeTensors;
    use serde_json::{json, Map, Value};

    fn f32_to_f16_bits(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let frac = bits & 0x7fffff;
        if exp == 0xff {
            return if frac != 0 {
                sign | 0x7e00
            } else {
                sign | 0x7c00
            };
        }
        let e = exp - 127 + 15;
        if e >= 31 {
            return sign | 0x7c00;
        }
        if e >= 1 {
            let mut mant = (frac >> 13) as u32;
            let rem = frac & 0x1fff;
            let half = 0x1000;
            if rem > half || (rem == half && (mant & 1) == 1) {
                mant += 1;
            }
            let mut e = e;
            if mant == 0x400 {
                mant = 0;
                e += 1;
                if e >= 31 {
                    return sign | 0x7c00;
                }
            }
            return sign | ((e as u16) << 10) | mant as u16;
        }
        if e < -10 {
            return sign;
        }
        let s = (14 - e) as u32;
        let full = 0x800000u64 | frac as u64;
        let mut m = full >> s;
        let rem = full & ((1u64 << s) - 1);
        let half = 1u64 << (s - 1);
        if rem > half || (rem == half && (m & 1) == 1) {
            m += 1;
        }
        sign | m as u16
    }

    fn encode_tensor(dtype: Dtype, vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        match dtype {
            Dtype::F32 => {
                for v in vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Dtype::F16 => {
                for v in vals {
                    out.extend_from_slice(&f32_to_f16_bits(*v).to_le_bytes());
                }
            }
            Dtype::BF16 => {
                for v in vals {
                    let bits = (to_bf16(*v).to_bits() >> 16) as u16;
                    out.extend_from_slice(&bits.to_le_bytes());
                }
            }
            _ => panic!("unsupported dtype in test helper"),
        }
        out
    }

    fn dtype_str(dtype: Dtype) -> &'static str {
        match dtype {
            Dtype::F32 => "F32",
            Dtype::F16 => "F16",
            Dtype::BF16 => "BF16",
            _ => panic!("unsupported dtype"),
        }
    }

    #[derive(Clone)]
    struct TensorSpec {
        name: String,
        shape: Vec<usize>,
        dtype: Dtype,
        vals: Vec<f32>,
    }

    fn encode_safetensors(tensors: &[TensorSpec]) -> Vec<u8> {
        let mut header = Map::new();
        let mut payload = Vec::new();
        for t in tensors {
            let start = payload.len();
            payload.extend_from_slice(&encode_tensor(t.dtype, &t.vals));
            let end = payload.len();
            header.insert(
                t.name.clone(),
                json!({
                    "dtype": dtype_str(t.dtype),
                    "shape": t.shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut out = Vec::new();
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        out
    }

    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(1))
        }
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn uniform(&mut self) -> f32 {
            (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
        }
        fn values(&mut self, n: usize, scale: f32, offset: f32) -> Vec<f32> {
            (0..n).map(|_| offset + self.uniform() * scale).collect()
        }
    }

    #[derive(Clone, Copy)]
    enum DtypeMode {
        All(Dtype),
        Mixed,
    }

    fn numel(shape: &[usize]) -> usize {
        shape.iter().product()
    }

    fn synthetic_tensors(
        channels: usize,
        emb: usize,
        kt: usize,
        in_blocks: &[UpscalerBlockKind],
        out_blocks: &[UpscalerBlockKind],
        dtype_mode: DtypeMode,
        seed: u64,
    ) -> Vec<TensorSpec> {
        let mut rng = Rng::new(seed);
        let mut tensors: Vec<TensorSpec> = Vec::new();
        let mut dtype_idx = 0usize;
        let mut add = |tensors: &mut Vec<TensorSpec>,
                       rng: &mut Rng,
                       name: &str,
                       shape: &[usize],
                       scale: f32,
                       offset: f32| {
            let dtype = match dtype_mode {
                DtypeMode::All(d) => d,
                DtypeMode::Mixed => {
                    let d = match dtype_idx % 3 {
                        0 => Dtype::F16,
                        1 => Dtype::BF16,
                        _ => Dtype::F32,
                    };
                    dtype_idx += 1;
                    d
                }
            };
            let vals = rng.values(numel(shape), scale, offset);
            tensors.push(TensorSpec {
                name: name.to_string(),
                shape: shape.to_vec(),
                dtype,
                vals,
            });
        };

        add(
            &mut tensors,
            &mut rng,
            "conv_in.weight",
            &[channels, LATENT_CHANNELS, 3, 3, 3],
            0.04,
            0.,
        );
        add(
            &mut tensors,
            &mut rng,
            "conv_in.bias",
            &[channels],
            0.03,
            0.,
        );
        add(
            &mut tensors,
            &mut rng,
            "conv_out.weight",
            &[LATENT_CHANNELS, channels, 3, 3, 3],
            0.04,
            0.,
        );
        add(
            &mut tensors,
            &mut rng,
            "conv_out.bias",
            &[LATENT_CHANNELS],
            0.03,
            0.,
        );
        add(
            &mut tensors,
            &mut rng,
            "norm_out.weight",
            &[channels],
            0.1,
            1.0,
        );
        add(
            &mut tensors,
            &mut rng,
            "norm_out.bias",
            &[channels],
            0.05,
            0.,
        );
        add(&mut tensors, &mut rng, "embed.0.weight", &[emb, 1], 0.2, 0.);
        add(&mut tensors, &mut rng, "embed.0.bias", &[emb], 0.1, 0.);
        add(
            &mut tensors,
            &mut rng,
            "embed.2.weight",
            &[emb, emb],
            0.15,
            0.,
        );
        add(&mut tensors, &mut rng, "embed.2.bias", &[emb], 0.1, 0.);

        for (stage, kinds) in [("in_blocks", in_blocks), ("out_blocks", out_blocks)] {
            for (idx, kind) in kinds.iter().enumerate() {
                let p = format!("{stage}.{idx}.");
                match kind {
                    UpscalerBlockKind::ResBlock => {
                        add(
                            &mut tensors,
                            &mut rng,
                            &format!("{p}in_layers.0.weight"),
                            &[channels],
                            0.1,
                            1.0,
                        );
                        add(
                            &mut tensors,
                            &mut rng,
                            &format!("{p}in_layers.0.bias"),
                            &[channels],
                            0.05,
                            0.,
                        );
                        add(
                            &mut tensors,
                            &mut rng,
                            &format!("{p}in_layers.2.weight"),
                            &[channels, channels, 3, 3, 3],
                            0.04,
                            0.,
                        );
                        add(
                            &mut tensors,
                            &mut rng,
                            &format!("{p}in_layers.2.bias"),
                            &[channels],
                            0.03,
                            0.,
                        );
                        add(
                            &mut tensors,
                            &mut rng,
                            &format!("{p}emb_layers.1.weight"),
                            &[channels * 2, emb],
                            0.1,
                            0.,
                        );
                        add(
                            &mut tensors,
                            &mut rng,
                            &format!("{p}emb_layers.1.bias"),
                            &[channels * 2],
                            0.05,
                            0.,
                        );
                        add(
                            &mut tensors,
                            &mut rng,
                            &format!("{p}out_norm.weight"),
                            &[channels],
                            0.1,
                            1.0,
                        );
                        add(
                            &mut tensors,
                            &mut rng,
                            &format!("{p}out_norm.bias"),
                            &[channels],
                            0.05,
                            0.,
                        );
                        add(
                            &mut tensors,
                            &mut rng,
                            &format!("{p}out_layers.2.weight"),
                            &[channels, channels, 3, 3, 3],
                            0.04,
                            0.,
                        );
                        add(
                            &mut tensors,
                            &mut rng,
                            &format!("{p}out_layers.2.bias"),
                            &[channels],
                            0.03,
                            0.,
                        );
                        // Extra tensors present in real checkpoints must be ignored.
                        add(
                            &mut tensors,
                            &mut rng,
                            &format!("{p}out_layers.0.weight"),
                            &[channels],
                            0.1,
                            0.,
                        );
                        add(
                            &mut tensors,
                            &mut rng,
                            &format!("{p}out_layers.0.bias"),
                            &[channels],
                            0.05,
                            0.,
                        );
                    }
                    UpscalerBlockKind::TemporalConv => {
                        add(
                            &mut tensors,
                            &mut rng,
                            &format!("{p}norm.weight"),
                            &[channels],
                            0.1,
                            1.0,
                        );
                        add(
                            &mut tensors,
                            &mut rng,
                            &format!("{p}norm.bias"),
                            &[channels],
                            0.05,
                            0.,
                        );
                        add(
                            &mut tensors,
                            &mut rng,
                            &format!("{p}dwconv.weight"),
                            &[channels, 1, kt, 1, 1],
                            0.2,
                            0.,
                        );
                        add(
                            &mut tensors,
                            &mut rng,
                            &format!("{p}dwconv.bias"),
                            &[channels],
                            0.05,
                            0.,
                        );
                        add(
                            &mut tensors,
                            &mut rng,
                            &format!("{p}pwconv.weight"),
                            &[channels, channels, 1, 1, 1],
                            0.06,
                            0.,
                        );
                        add(
                            &mut tensors,
                            &mut rng,
                            &format!("{p}pwconv.bias"),
                            &[channels],
                            0.03,
                            0.,
                        );
                    }
                }
            }
        }
        tensors
    }

    fn build_synthetic(
        channels: usize,
        emb: usize,
        kt: usize,
        in_blocks: &[UpscalerBlockKind],
        out_blocks: &[UpscalerBlockKind],
        dtype_mode: DtypeMode,
        seed: u64,
    ) -> (Vec<TensorSpec>, SafeTensors) {
        let tensors = synthetic_tensors(channels, emb, kt, in_blocks, out_blocks, dtype_mode, seed);
        let bytes = encode_safetensors(&tensors);
        let st = SafeTensors::from_bytes(bytes).unwrap();
        (tensors, st)
    }

    fn default_blocks() -> (Vec<UpscalerBlockKind>, Vec<UpscalerBlockKind>) {
        (
            vec![UpscalerBlockKind::ResBlock, UpscalerBlockKind::TemporalConv],
            vec![UpscalerBlockKind::ResBlock, UpscalerBlockKind::TemporalConv],
        )
    }

    #[test]
    fn spec_parse_modes_and_modifiers() {
        let s = parse_latent_upscaler_spec("model.safetensors").unwrap();
        assert_eq!(s.checkpoint, "model.safetensors");
        assert_eq!(s.mode, LatentUpscaleMode::UpscaleOnly);
        assert!(!s.has_explicit_size());
        assert_eq!(s.scale, 2.0);
        assert!(s.active());

        let s = parse_latent_upscaler_spec("model.safetensors:6+2:size=2560x1440").unwrap();
        assert_eq!(s.mode, LatentUpscaleMode::Split);
        assert_eq!((s.stage1_steps, s.stage2_steps), (6, 2));
        assert_eq!((s.width, s.height), (2560, 1440));
        assert!(s.has_explicit_size());
        assert_eq!(s.scale, 2.0);

        let s = parse_latent_upscaler_spec("dir/up:3+1:split=0.42:Denoise=0.5").is_err();
        assert!(s);
        let s = parse_latent_upscaler_spec("dir/up:3+1:split=0.42:x1.5").unwrap();
        assert_eq!(s.mode, LatentUpscaleMode::Split);
        assert_eq!(s.split_sigma, 0.42);
        assert_eq!(s.scale, 1.5);

        let s = parse_latent_upscaler_spec("up.safetensors:denoise=0.45:size=1024x768").unwrap();
        assert_eq!(s.mode, LatentUpscaleMode::Refine);
        assert_eq!(s.denoise, 0.45);
        assert_eq!((s.width, s.height), (1024, 768));

        let s = parse_latent_upscaler_spec("up.safetensors:x0.5").unwrap();
        assert_eq!(s.mode, LatentUpscaleMode::UpscaleOnly);
        assert_eq!(s.scale, 0.5);

        // Windows drive colon is kept inside the checkpoint token.
        let s = parse_latent_upscaler_spec(r"C:\models\up.safetensors:2+1:size=1024x768").unwrap();
        assert_eq!(s.checkpoint, r"C:\models\up.safetensors");
        assert_eq!(s.mode, LatentUpscaleMode::Split);

        assert!(parse_latent_upscaler_cli("off").unwrap().is_none());
        assert!(parse_latent_upscaler_cli("None").unwrap().is_none());
        assert!(parse_latent_upscaler_cli("up.safetensors")
            .unwrap()
            .is_some());
    }

    #[test]
    fn spec_rejects_bad_modifiers() {
        let bad = [
            "",
            ":2+1",
            "up:",
            "up::2+1",
            "up:2+1+1",
            "up:0+1",
            "up:1+0",
            "up:-1+1",
            "up:2+1:split=0",
            "up:2+1:split=1",
            "up:2+1:split=nan",
            "up:split=0.5",
            "up:2+1:split=0.5:split=0.4",
            "up:2+1:denoise=0.5",
            "up:denoise=0",
            "up:denoise=1.5",
            "up:denoise=0.5:denoise=0.4",
            "up:size=1024x1024:size=512x512",
            "up:size=1024x1024:x2",
            "up:size=1000x1024",
            "up:size=1024",
            "up:size=1024x",
            "up:size=x1024",
            "up:x0",
            "up:x-2",
            "up:xinf",
            "up:x",
            "up:bogus=1",
            "up:unknown",
            "up:2+1:size=1024x1024::x2",
        ];
        for v in bad {
            assert!(
                parse_latent_upscaler_spec(v).is_err(),
                "expected rejection for {v:?}"
            );
        }
    }

    #[test]
    fn probe_accepts_layouts_and_computes_weights() {
        let (in_blocks, out_blocks) = (
            vec![UpscalerBlockKind::ResBlock, UpscalerBlockKind::TemporalConv],
            vec![
                UpscalerBlockKind::TemporalConv,
                UpscalerBlockKind::ResBlock,
                UpscalerBlockKind::TemporalConv,
            ],
        );
        let (tensors, st) = build_synthetic(
            32,
            8,
            5,
            &in_blocks,
            &out_blocks,
            DtypeMode::All(Dtype::F16),
            7,
        );
        let cfg = probe_safetensors(&st).unwrap();
        assert_eq!(cfg.in_channels, 24);
        assert_eq!(cfg.channels, 32);
        assert_eq!(cfg.emb_channels, 8);
        assert_eq!(cfg.temporal_kernel, 5);
        assert_eq!(cfg.groups, 32);
        assert_eq!(cfg.gn_eps, 1e-5);
        assert_eq!(cfg.in_blocks, in_blocks);
        assert_eq!(cfg.out_blocks, out_blocks);
        assert_eq!(cfg.total_res_blocks(), 2);
        assert_eq!(cfg.total_temporal_blocks(), 3);
        // F16 conv tensors: [32,32,3,3,3] * 2 bytes = 55_296.
        let expected_raw = 32 * 32 * 27 * 2;
        assert_eq!(cfg.max_raw_conv_bytes, expected_raw);
        assert_eq!(cfg.resident_weight_bytes, carve_weights_bytes(&cfg, true));
        assert_eq!(cfg.stream_weight_bytes, carve_weights_bytes(&cfg, false));
        assert!(cfg.resident_weight_bytes > cfg.stream_weight_bytes);
        assert!(cfg.stream_weight_bytes >= 2 * (expected_raw.div_ceil(256) * 256));
        assert_eq!(
            cfg.checkpoint_bytes,
            tensors
                .iter()
                .map(|t| numel(&t.shape) * t.dtype.size())
                .sum::<usize>()
        );

        // F32 checkpoint has larger raw conv bytes.
        let (_, st32) = build_synthetic(
            32,
            8,
            3,
            &default_blocks().0,
            &default_blocks().1,
            DtypeMode::All(Dtype::F32),
            9,
        );
        let cfg32 = probe_safetensors(&st32).unwrap();
        assert_eq!(cfg32.max_raw_conv_bytes, 32 * 32 * 27 * 4);
        assert_eq!(cfg32.temporal_kernel, 3);

        // Mixed F16/BF16/F32 checkpoint is accepted too.
        let (_, stm) = build_synthetic(
            32,
            4,
            3,
            &default_blocks().0,
            &default_blocks().1,
            DtypeMode::Mixed,
            11,
        );
        let cfgm = probe_safetensors(&stm).unwrap();
        assert_eq!(cfgm.channels, 32);
        assert_eq!(cfgm.emb_channels, 4);
    }

    fn build_from(tensors: Vec<TensorSpec>) -> Result<LatentUpscalerConfig, String> {
        let bytes = encode_safetensors(&tensors);
        let st = SafeTensors::from_bytes(bytes).unwrap();
        probe_safetensors(&st)
    }

    fn drop_tensor(tensors: &mut Vec<TensorSpec>, name: &str) {
        tensors.retain(|t| t.name != name);
    }

    fn set_shape(tensors: &mut Vec<TensorSpec>, name: &str, shape: Vec<usize>, rng: &mut Rng) {
        let t = tensors.iter_mut().find(|t| t.name == name).unwrap();
        let n = numel(&shape);
        t.vals = rng.values(n, 0.05, 0.);
        t.shape = shape;
    }

    #[test]
    fn probe_rejects_invalid_checkpoints() {
        let base = || {
            let (a, b) = default_blocks();
            synthetic_tensors(32, 8, 3, &a, &b, DtypeMode::All(Dtype::F32), 3)
        };
        let mut rng = Rng::new(5);
        assert!(build_from(base()).is_ok());

        // Missing required tensor.
        let mut t = base();
        drop_tensor(&mut t, "embed.2.bias");
        let e = build_from(t).unwrap_err();
        assert!(e.contains("missing required tensor 'embed.2.bias'"), "{e}");

        // Wrong input channels.
        let mut t = base();
        set_shape(&mut t, "conv_in.weight", vec![32, 16, 3, 3, 3], &mut rng);
        let e = build_from(t).unwrap_err();
        assert!(e.contains("expected 24 input channels"), "{e}");

        // Channels not multiple of 32.
        let mut t = base();
        set_shape(&mut t, "conv_in.weight", vec![48, 24, 3, 3, 3], &mut rng);
        set_shape(&mut t, "conv_in.bias", vec![48], &mut rng);
        let e = build_from(t).unwrap_err();
        assert!(e.contains("positive multiple of 32"), "{e}");

        // Wrong conv_out shape.
        let mut t = base();
        set_shape(&mut t, "conv_out.weight", vec![24, 32, 3, 3], &mut rng);
        let e = build_from(t).unwrap_err();
        assert!(e.contains("conv_out.weight"), "{e}");

        // Bad embed.2 shape (non-square).
        let mut t = base();
        set_shape(&mut t, "embed.2.weight", vec![8, 4], &mut rng);
        let e = build_from(t).unwrap_err();
        assert!(e.contains("embed.2.weight"), "{e}");

        // Ambiguous block: both res and temporal markers under out_blocks.0.
        let mut t = base();
        // Add dwconv.weight to out_blocks.0 (which is a res block).
        for name in [
            "dwconv.weight",
            "dwconv.bias",
            "norm.weight",
            "norm.bias",
            "pwconv.weight",
            "pwconv.bias",
        ] {
            t.push(TensorSpec {
                name: format!("out_blocks.0.{name}"),
                shape: if name == "dwconv.weight" {
                    vec![32, 1, 3, 1, 1]
                } else if name == "pwconv.weight" {
                    vec![32, 32, 1, 1, 1]
                } else {
                    vec![32]
                },
                dtype: Dtype::F32,
                vals: rng.values(
                    if name == "dwconv.weight" {
                        32 * 3
                    } else if name == "pwconv.weight" {
                        32 * 32
                    } else {
                        32
                    },
                    0.05,
                    0.,
                ),
            });
        }
        let e = build_from(t).unwrap_err();
        assert!(e.contains("ambiguous block out_blocks.0."), "{e}");

        // Inconsistent temporal kernel between blocks.
        let mut t = base();
        set_shape(
            &mut t,
            "out_blocks.1.dwconv.weight",
            vec![32, 1, 5, 1, 1],
            &mut rng,
        );
        let e = build_from(t).unwrap_err();
        assert!(e.contains("inconsistent temporal_kernel"), "{e}");

        // Even temporal kernel.
        let mut t = base();
        set_shape(
            &mut t,
            "in_blocks.1.dwconv.weight",
            vec![32, 1, 2, 1, 1],
            &mut rng,
        );
        let e = build_from(t).unwrap_err();
        assert!(e.contains("invalid dwconv.weight shape"), "{e}");

        // No blocks under a stage.
        let mut t = base();
        drop_tensor(&mut t, "out_blocks.0.in_layers.0.weight");
        let e = build_from(t).unwrap_err();
        assert!(e.contains("no blocks found under out_blocks"), "{e}");

        // Non-float conv_in weight: build a valid checkpoint and patch the
        // header dtype to I8 (the probe only inspects the declared dtype).
        let bytes = encode_safetensors(&base());
        let hlen = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        let mut header: Value = serde_json::from_slice(&bytes[8..8 + hlen]).unwrap();
        header["conv_in.weight"]["dtype"] = json!("I8");
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut patched = Vec::new();
        patched.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        patched.extend_from_slice(&header_bytes);
        patched.extend_from_slice(&bytes[8 + hlen..]);
        let st = SafeTensors::from_bytes(patched).unwrap();
        let e = probe_safetensors(&st).unwrap_err();
        assert!(e.contains("conv_in.weight"), "{e}");
    }

    #[test]
    fn target_size_and_slab_bounds() {
        let mut spec = LatentUpscalerSpec::default();
        assert_eq!(resolve_upscale_target_size(&spec, 960, 544), (1920, 1088));
        spec.scale = 1.5;
        assert_eq!(resolve_upscale_target_size(&spec, 640, 320), (960, 480));
        // 352 * 1.5 = 528 -> /32 = 16.5 -> ties-to-even 16 -> 512.
        assert_eq!(resolve_upscale_target_size(&spec, 640, 352), (960, 512));
        spec.scale = 1.0;
        // Ties-to-even and minimum 32.
        assert_eq!(resolve_upscale_target_size(&spec, 48, 80), (64, 64));
        assert_eq!(resolve_upscale_target_size(&spec, 50, 30), (64, 32));
        assert_eq!(resolve_upscale_target_size(&spec, 1, 1), (32, 32));
        spec.width = 2560;
        spec.height = 1440;
        assert_eq!(resolve_upscale_target_size(&spec, 960, 544), (2560, 1440));

        let b = upscaler_slab_bounds(0, 4, 10, 1);
        assert_eq!(
            (b.t0, b.t1, b.a, b.b, b.pad_t, b.pad_t_back, b.t_offset),
            (0, 4, 0, 5, 1, 0, 0)
        );
        let b = upscaler_slab_bounds(4, 4, 10, 1);
        assert_eq!(
            (b.t0, b.t1, b.a, b.b, b.pad_t, b.pad_t_back, b.t_offset),
            (4, 8, 3, 9, 0, 0, 1)
        );
        let b = upscaler_slab_bounds(8, 4, 10, 1);
        assert_eq!(
            (b.t0, b.t1, b.a, b.b, b.pad_t, b.pad_t_back, b.t_offset),
            (8, 10, 7, 10, 0, 1, 1)
        );
        // Radius larger than slab and near the start.
        let b = upscaler_slab_bounds(1, 1, 5, 2);
        assert_eq!(
            (b.t0, b.t1, b.a, b.b, b.pad_t, b.pad_t_back, b.t_offset),
            (1, 2, 0, 4, 0, 0, 1)
        );
        // Single-slab tiny clip pads both ends.
        let b = upscaler_slab_bounds(0, 16, 2, 1);
        assert_eq!(
            (b.t0, b.t1, b.a, b.b, b.pad_t, b.pad_t_back, b.t_offset),
            (0, 2, 0, 2, 1, 1, 0)
        );
    }

    #[test]
    fn activation_bytes_and_memory_plan_tiers() {
        let (in_blocks, out_blocks) = default_blocks();
        let (_, st) = build_synthetic(
            32,
            8,
            3,
            &in_blocks,
            &out_blocks,
            DtypeMode::All(Dtype::F32),
            3,
        );
        let cfg = probe_safetensors(&st).unwrap();
        // t=2, h1=w1=2, h2=w2=4, C=32, F32 weights.
        // base = 4*2048 + 256 + 768 + 4 MiB = 4_203_520
        // input scope adds 24*2*2*2*4=768 and 2*2*2*32*2=512 -> 4_204_800
        // output scope adds 2*4*4*24*2=1536 and 24*2*4*4*4=3072 -> 4_208_128
        // raw scope adds max_raw_conv_bytes=32*32*27*4=110_592 -> 4_314_112
        let expect = 4_314_112usize;
        assert_eq!(cfg.max_raw_conv_bytes, 110_592);
        assert_eq!(upscaler_activation_bytes(&cfg, 2, 2, 2, 4, 4, 16), expect);
        let act8 = upscaler_activation_bytes(&cfg, 2, 2, 2, 4, 4, 8);
        let act1 = upscaler_activation_bytes(&cfg, 2, 2, 2, 4, 4, 1);
        assert_eq!(act8, expect); // t=2 fits in any slab >= 2.
                                  // slab=1 shrinks dw_buf from 2 to 1 frame: 4_203_520 - 1024 + 110_592.
        assert_eq!(act1, 4_313_088);
        // Larger temporal clip makes slab reduction visible.
        let act16_big = upscaler_activation_bytes(&cfg, 12, 2, 2, 4, 4, 16);
        let act8_big = upscaler_activation_bytes(&cfg, 12, 2, 2, 4, 4, 8);
        let act4_big = upscaler_activation_bytes(&cfg, 12, 2, 2, 4, 4, 4);
        let act2_big = upscaler_activation_bytes(&cfg, 12, 2, 2, 4, 4, 2);
        let act1_big = upscaler_activation_bytes(&cfg, 12, 2, 2, 4, 4, 1);
        assert!(act8_big < act16_big);
        assert!(act4_big < act8_big);
        assert!(act2_big <= act4_big);
        assert!(act1_big <= act2_big);

        // More residual blocks make the resident footprint exceed the
        // streaming ring footprint, like the production checkpoints.
        let mut cfg_mem = cfg.clone();
        cfg_mem.out_blocks.push(UpscalerBlockKind::ResBlock);
        cfg_mem.resident_weight_bytes = carve_weights_bytes(&cfg_mem, true);
        cfg_mem.stream_weight_bytes = carve_weights_bytes(&cfg_mem, false);
        let cfg = cfg_mem;
        let res = cfg.resident_weight_bytes;
        let stream = cfg.stream_weight_bytes;
        assert!(res > stream);
        let act16_big = upscaler_activation_bytes(&cfg, 12, 2, 2, 4, 4, 16);
        let act8_big = upscaler_activation_bytes(&cfg, 12, 2, 2, 4, 4, 8);
        let act1_big = upscaler_activation_bytes(&cfg, 12, 2, 2, 4, 4, 1);
        let huge = usize::MAX / 2;
        let p = plan_upscaler_memory(&cfg, 12, 2, 2, 4, 4, huge, huge);
        assert_eq!(p.tier, UpscalerMemTier::ResidentNoEvict);
        assert!(p.resident && !p.needs_park && p.slab == 16);
        assert_eq!(p.total_vram_bytes, res + act16_big);

        // Resident doesn't fit, streaming does.
        let avail = stream + act16_big;
        let p = plan_upscaler_memory(&cfg, 12, 2, 2, 4, 4, avail, avail);
        assert_eq!(p.tier, UpscalerMemTier::StreamNoEvict);
        assert!(!p.resident && !p.needs_park && p.slab == 16);
        assert_eq!(p.total_vram_bytes, stream + act16_big);
        let p = plan_upscaler_memory(&cfg, 12, 2, 2, 4, 4, res + act16_big - 1, huge);
        assert_eq!(p.tier, UpscalerMemTier::StreamNoEvict);

        // Only after-park budget allows slab=8.
        let park = stream + act8_big;
        let p = plan_upscaler_memory(&cfg, 12, 2, 2, 4, 4, stream + act16_big - 1, park);
        assert_eq!(p.tier, UpscalerMemTier::StreamAfterPark);
        assert!(p.needs_park && !p.resident);
        assert_eq!(p.slab, 8);
        assert_eq!(p.activation_bytes, act8_big);
        // Exact activation requirement is inclusive (<=).
        let p = plan_upscaler_memory(&cfg, 12, 2, 2, 4, 4, 0, park);
        assert_eq!(p.tier, UpscalerMemTier::StreamAfterPark);
        assert_eq!(p.slab, 8);
        // Nothing fits -> tight slab=1 fallback.
        let p = plan_upscaler_memory(&cfg, 12, 2, 2, 4, 4, 0, 0);
        assert_eq!(p.tier, UpscalerMemTier::TightSlab1Fallback);
        assert!(p.needs_park && !p.resident && p.slab == 1);
        assert_eq!(p.activation_bytes, act1_big);
    }

    #[test]
    fn schedule_planning_covers_modes() {
        let base = vec![1.0f32, 0.75, 0.5, 0.25, 0.0];
        let req = SplitScheduleRequest {
            explicit_knots: None,
            steps: 4,
            shift_video: 6.0,
            sampler_is_piflow: false,
            head_is_plain: true,
        };

        // Upscale-only keeps the base ladder.
        let spec = parse_latent_upscaler_spec("up:x2").unwrap();
        let plan = plan_two_stage_schedule(&spec, &req, &base).unwrap();
        assert!(plan.active);
        assert_eq!(plan.stage1_knots, base);
        assert!(plan.stage2_knots.is_empty());
        assert_eq!(plan.stage1_stop_after_step, 0);
        let grid = plan.stage1_grid([6., 3.]).unwrap();
        assert_eq!(grid.len(), 4);

        // Refine uses denoise_sigmas on the base ladder.
        let spec = parse_latent_upscaler_spec("up:denoise=0.45").unwrap();
        let plan = plan_two_stage_schedule(&spec, &req, &base).unwrap();
        assert_eq!(plan.stage1_knots, base);
        let want = crate::video_inpaint::denoise_sigmas(&base, 0.45, 6.0).unwrap();
        assert_eq!(plan.stage2_knots, want);
        assert_eq!(plan.split_sigma, want[0]);
        assert_eq!(plan.stage1_stop_after_step, 0);
        assert_eq!(plan.stage2_steps, want.len() - 1);
        let g2 = plan.stage2_grid([6., 3.]).unwrap();
        assert_eq!(g2.len(), want.len() - 1);
        assert_eq!(g2[0].video, 0.45);

        // Split mode (no explicit split sigma) slices the full schedule.
        let spec = parse_latent_upscaler_spec("up:2+2").unwrap();
        let req4 = SplitScheduleRequest { steps: 4, ..req };
        let plan = plan_two_stage_schedule(&spec, &req4, &base).unwrap();
        let full = shifted_schedule(4, 6.0, 1.0, 0.5, 0.0).unwrap();
        assert_eq!(plan.stage1_knots, full);
        assert_eq!(plan.stage2_knots, full[2..]);
        assert_eq!(plan.stage1_stop_after_step, 2);
        assert_eq!(plan.split_sigma, full[2]);
        assert_eq!(plan.stage2_knots[0], plan.split_sigma);
        assert_eq!(*plan.stage2_knots.last().unwrap(), 0.0);

        // Explicit split sigma rebuilds both ladders.
        let sigma = 0.4f32;
        let spec = parse_latent_upscaler_spec("up:2+2:split=0.4").unwrap();
        let plan = plan_two_stage_schedule(&spec, &req4, &base).unwrap();
        assert_eq!(plan.split_sigma, sigma);
        let mut want_stage1 = full[..2].to_vec();
        want_stage1.push(sigma);
        want_stage1.push(0.0);
        assert_eq!(plan.stage1_knots, want_stage1);
        let from = ref_shift_sigma(sigma, 6.0, 1.0);
        let mut want_stage2 = shifted_schedule(2, 6.0, from, 0.5, 0.0).unwrap();
        want_stage2[0] = sigma;
        assert_eq!(plan.stage2_knots, want_stage2);
        assert!(plan.stage2_knots.windows(2).all(|p| p[0] > p[1]));

        // Explicit split sigma with S2 == 1 yields [sigma, 0].
        let req3 = SplitScheduleRequest { steps: 3, ..req };
        let spec = parse_latent_upscaler_spec("up:2+1:split=0.4").unwrap();
        let plan = plan_two_stage_schedule(&spec, &req3, &base).unwrap();
        assert_eq!(plan.stage2_knots, vec![sigma, 0.0]);

        // Split sigma must be below stage-1 final sigma.
        let spec = parse_latent_upscaler_spec("up:2+2:split=0.99").unwrap();
        let e = plan_two_stage_schedule(&spec, &req4, &base).unwrap_err();
        assert!(e.contains("must be in (0,"), "{e}");

        // --steps mismatch is rejected.
        let spec = parse_latent_upscaler_spec("up:2+2").unwrap();
        let req5 = SplitScheduleRequest { steps: 5, ..req };
        let e = plan_two_stage_schedule(&spec, &req5, &base).unwrap_err();
        assert!(e.contains("does not match 2+2=4"), "{e}");

        // Explicit knots must match the total step count.
        let knots8 = [1.0f32, 0.9, 0.75, 0.5, 0.3, 0.15, 0.05, 0.0];
        let reqk = SplitScheduleRequest {
            explicit_knots: Some(&knots8),
            steps: 0,
            ..req
        };
        let spec = parse_latent_upscaler_spec("up:4+3").unwrap();
        let plan = plan_two_stage_schedule(&spec, &reqk, &base).unwrap();
        assert_eq!(plan.stage1_knots, knots8.to_vec());
        assert_eq!(plan.stage2_knots, knots8[4..].to_vec());
        assert_eq!(plan.split_sigma, knots8[4]);
        let spec = parse_latent_upscaler_spec("up:4+2").unwrap();
        let e = plan_two_stage_schedule(&spec, &reqk, &base).unwrap_err();
        assert!(e.contains("explicit --knots has 7 steps"), "{e}");

        // Six-step default uses the Pika ladder unless piflow or explicit steps.
        let req6 = SplitScheduleRequest { steps: 0, ..req };
        let spec = parse_latent_upscaler_spec("up:3+3").unwrap();
        let plan = plan_two_stage_schedule(&spec, &req6, &base).unwrap();
        assert_eq!(
            plan.stage1_knots,
            vec![1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0]
        );
        assert_eq!(plan.split_sigma, 0.8);
        let req_piflow = SplitScheduleRequest {
            steps: 0,
            sampler_is_piflow: true,
            ..req
        };
        let plan = plan_two_stage_schedule(&spec, &req_piflow, &base).unwrap();
        assert_eq!(
            plan.stage1_knots,
            shifted_schedule(6, 6.0, 1.0, 0.5, 0.0).unwrap()
        );
        let req_steps6 = SplitScheduleRequest { steps: 6, ..req };
        let plan = plan_two_stage_schedule(&spec, &req_steps6, &base).unwrap();
        assert_eq!(
            plan.stage1_knots,
            shifted_schedule(6, 6.0, 1.0, 0.5, 0.0).unwrap()
        );

        // Grid validation: non-decreasing knots and invalid shift.
        assert!(knots_to_grid(&[1.0, 0.5], [6., 3.]).is_ok());
        assert!(knots_to_grid(&[0.5, 0.5], [6., 3.]).is_err());
        assert!(knots_to_grid(&[1.0], [6., 3.]).is_err());
        assert!(knots_to_grid(&[1.0, 0.5], [0., 3.]).is_err());
        assert!(shifted_schedule(0, 6.0, 1.0, 0.5, 0.0).is_err());
        assert!(shifted_schedule(4, 0.0, 1.0, 0.5, 0.0).is_err());
        assert!(shifted_schedule(4, f32::NAN, 1.0, 0.5, 0.0).is_err());
    }

    #[test]
    fn numeric_helpers_match_hand_computed() {
        // bf16 round trip / rounded values.
        assert_eq!(bf16_bits_to_f32(f32_to_bf16_bits(1.0)), 1.0);
        assert_eq!(bf16_bits_to_f32(f32_to_bf16_bits(1.0078125)), 1.0078125);
        assert_eq!(f32_to_bf16_bits(1.0 + 2f32.powi(-10)), 0x3f80);
        assert_eq!(bf16_bits_to_f32(0x3f80), 1.0);
        assert!(silu_f32(0.0) == 0.0);
        assert!((silu_f32(1.0) - 1.0 / (1.0 + (-1.0f32).exp())).abs() < 1e-7);

        // Scale embedding + AdaGN fold on hand-checked small tensors.
        let tensors = vec![
            TensorSpec {
                name: "embed.0.weight".into(),
                shape: vec![2, 1],
                dtype: Dtype::F32,
                vals: vec![0.5, -0.25],
            },
            TensorSpec {
                name: "embed.0.bias".into(),
                shape: vec![2],
                dtype: Dtype::F32,
                vals: vec![0.1, -0.2],
            },
            TensorSpec {
                name: "embed.2.weight".into(),
                shape: vec![2, 2],
                dtype: Dtype::F32,
                vals: vec![0.2, -0.1, 0.3, 0.4],
            },
            TensorSpec {
                name: "embed.2.bias".into(),
                shape: vec![2],
                dtype: Dtype::F32,
                vals: vec![0.05, -0.05],
            },
            TensorSpec {
                name: "b.emb_layers.1.weight".into(),
                shape: vec![4, 2],
                dtype: Dtype::F32,
                vals: vec![0.1, 0.2, -0.3, 0.4, 0.5, -0.6, 0.7, 0.8],
            },
            TensorSpec {
                name: "b.emb_layers.1.bias".into(),
                shape: vec![4],
                dtype: Dtype::F32,
                vals: vec![0.01, -0.02, 0.03, -0.04],
            },
            TensorSpec {
                name: "b.out_norm.weight".into(),
                shape: vec![2],
                dtype: Dtype::F32,
                vals: vec![1.5, 0.5],
            },
            TensorSpec {
                name: "b.out_norm.bias".into(),
                shape: vec![2],
                dtype: Dtype::F32,
                vals: vec![0.25, -0.5],
            },
        ];
        let st = SafeTensors::from_bytes(encode_safetensors(&tensors)).unwrap();
        let cfg = LatentUpscalerConfig {
            in_channels: 24,
            channels: 2,
            emb_channels: 2,
            temporal_kernel: 3,
            groups: 2,
            gn_eps: GN_EPS,
            in_blocks: vec![UpscalerBlockKind::TemporalConv],
            out_blocks: vec![UpscalerBlockKind::TemporalConv],
            resident_weight_bytes: 0,
            max_raw_conv_bytes: 0,
            stream_weight_bytes: 0,
            checkpoint_bytes: 0,
        };
        let scale = 2.0f32;
        let e_tilde = compute_scale_embedding(&st, &cfg, scale).unwrap();
        let x0 = 1.0f32;
        let h0 = [silu_f32(0.5 * x0 + 0.1), silu_f32(-0.25 * x0 - 0.2)];
        let e0 = silu_f32(0.05 + 0.2 * h0[0] + (-0.1) * h0[1]);
        let e1 = silu_f32(-0.05 + 0.3 * h0[0] + 0.4 * h0[1]);
        assert!((e_tilde[0] - e0).abs() < 1e-6);
        assert!((e_tilde[1] - e1).abs() < 1e-6);

        let (w_out, b_out) = fold_adagn(&st, "b.", &e_tilde, 2).unwrap();
        let gamma0 = 0.01 + 0.1 * e_tilde[0] + 0.2 * e_tilde[1];
        let beta0 = 0.03 + 0.5 * e_tilde[0] - 0.6 * e_tilde[1];
        let gamma1 = -0.02 - 0.3 * e_tilde[0] + 0.4 * e_tilde[1];
        let beta1 = -0.04 + 0.7 * e_tilde[0] + 0.8 * e_tilde[1];
        assert!((w_out[0] - 1.5 * (1.0 + gamma0)).abs() < 1e-6);
        assert!((b_out[0] - (0.25 * (1.0 + gamma0) + beta0)).abs() < 1e-6);
        assert!((w_out[1] - 0.5 * (1.0 + gamma1)).abs() < 1e-6);
        assert!((b_out[1] - (-0.5 * (1.0 + gamma1) + beta1)).abs() < 1e-6);

        // Conv weight transpose layout and zero padding.
        // c_out=1, c_in=2, c_in_pad=4, kt=3, spatial 3x3.
        let vals: Vec<f32> = (0..(1 * 2 * 3 * 9)).map(|i| (i as f32) * 0.01).collect();
        let bits = transpose_conv3d_weight_to_bf16(&vals, 1, 2, 4, 3);
        assert_eq!(bits.len(), 3 * 1 * 9 * 4);
        for dt in 0..3 {
            for sp in 0..9 {
                for ci in 0..2 {
                    let src_idx = (ci * 3 + dt) * 9 + sp;
                    let dst_idx = (dt * 9 + sp) * 4 + ci;
                    assert_eq!(bf16_bits_to_f32(bits[dst_idx]), to_bf16(vals[src_idx]));
                }
                for ci in 2..4 {
                    let dst_idx = (dt * 9 + sp) * 4 + ci;
                    assert_eq!(bits[dst_idx], 0);
                }
            }
        }

        // Renorm / unrenorm round trip.
        let src: Vec<f32> = (0..(24 * 2 * 2 * 2))
            .map(|i| i as f32 * 0.13 - 0.5)
            .collect();
        let mut nd = vec![0f32; 2 * 2 * 2 * 32];
        renorm_video_to_ndhwc_bf16(&src, &LATENTS_MEAN, &LATENTS_STD, &mut nd, 2, 2, 2, 24, 32);
        for pix in 0..8 {
            for c in 24..32 {
                assert_eq!(nd[pix * 32 + c], 0.0);
            }
        }
        let mut back = vec![0f32; src.len()];
        let mut nd24 = vec![0f32; 2 * 2 * 2 * 24];
        for pix in 0..8 {
            nd24[pix * 24..pix * 24 + 24].copy_from_slice(&nd[pix * 32..pix * 32 + 24]);
        }
        unrenorm_ndhwc_bf16_to_video(&nd24, &LATENTS_MEAN, &LATENTS_STD, &mut back, 2, 2, 2, 24);
        for (a, b) in src.iter().zip(back.iter()) {
            let tol = 1e-2 * (1.0 + a.abs());
            assert!((a - b).abs() <= tol, "{a} vs {b}");
        }
    }

    // --- Independent naive oracle used to verify the CPU forward reference ---

    struct OracleModel {
        conv_in_w: Vec<f32>, // [C,24,3,3,3] bf16-rounded
        conv_in_b: Vec<f32>,
        conv_out_w: Vec<f32>, // [24,C,3,3,3] bf16-rounded
        conv_out_b: Vec<f32>,
        norm_out_w: Vec<f32>,
        norm_out_b: Vec<f32>,
        res: Vec<OracleRes>,
        tc: Vec<OracleTc>,
        cfg: LatentUpscalerConfig,
    }

    struct OracleRes {
        in_w: Vec<f32>,
        in_b: Vec<f32>,
        in_conv_w: Vec<f32>,
        in_conv_b: Vec<f32>,
        fold_w: Vec<f32>,
        fold_b: Vec<f32>,
        out_conv_w: Vec<f32>,
        out_conv_b: Vec<f32>,
    }

    struct OracleTc {
        norm_w: Vec<f32>,
        norm_b: Vec<f32>,
        dw_w: Vec<f32>,
        dw_b: Vec<f32>,
        pw_w: Vec<f32>,
        pw_b: Vec<f32>,
    }

    fn oracle_round(v: Vec<f32>) -> Vec<f32> {
        v.into_iter().map(to_bf16).collect()
    }

    fn oracle_read(st: &SafeTensors, name: &str) -> Vec<f32> {
        st.f32_any(name).unwrap()
    }

    fn oracle_load(st: &SafeTensors, cfg: &LatentUpscalerConfig, scale: f32) -> OracleModel {
        let e_dim = cfg.emb_channels;
        let w0 = oracle_read(st, "embed.0.weight");
        let b0 = oracle_read(st, "embed.0.bias");
        let w2 = oracle_read(st, "embed.2.weight");
        let b2 = oracle_read(st, "embed.2.bias");
        let x0 = scale - 1.0;
        let mut h0 = vec![0f32; e_dim];
        for i in 0..e_dim {
            h0[i] = oracle_silu(w0[i] * x0 + b0[i]);
        }
        let mut e_tilde = vec![0f32; e_dim];
        for i in 0..e_dim {
            let mut acc = b2[i];
            for j in 0..e_dim {
                acc += w2[i * e_dim + j] * h0[j];
            }
            e_tilde[i] = oracle_silu(acc);
        }
        let mut res = Vec::new();
        let mut tc = Vec::new();
        for (stage, kinds) in [
            ("in_blocks", &cfg.in_blocks),
            ("out_blocks", &cfg.out_blocks),
        ] {
            for (idx, kind) in kinds.iter().enumerate() {
                let pfx = format!("{stage}.{idx}.");
                match kind {
                    UpscalerBlockKind::ResBlock => {
                        let emb_w = oracle_read(st, &format!("{pfx}emb_layers.1.weight"));
                        let emb_b = oracle_read(st, &format!("{pfx}emb_layers.1.bias"));
                        let nw = oracle_read(st, &format!("{pfx}out_norm.weight"));
                        let nb = oracle_read(st, &format!("{pfx}out_norm.bias"));
                        let c = cfg.channels;
                        let mut fold_w = vec![0f32; c];
                        let mut fold_b = vec![0f32; c];
                        for ch in 0..c {
                            let mut gamma = emb_b[ch];
                            let mut beta = emb_b[c + ch];
                            for j in 0..e_dim {
                                gamma += emb_w[ch * e_dim + j] * e_tilde[j];
                                beta += emb_w[(c + ch) * e_dim + j] * e_tilde[j];
                            }
                            fold_w[ch] = nw[ch] * (1.0 + gamma);
                            fold_b[ch] = nb[ch] * (1.0 + gamma) + beta;
                        }
                        res.push(OracleRes {
                            in_w: oracle_read(st, &format!("{pfx}in_layers.0.weight")),
                            in_b: oracle_read(st, &format!("{pfx}in_layers.0.bias")),
                            in_conv_w: oracle_round(oracle_read(
                                st,
                                &format!("{pfx}in_layers.2.weight"),
                            )),
                            in_conv_b: oracle_read(st, &format!("{pfx}in_layers.2.bias")),
                            fold_w,
                            fold_b,
                            out_conv_w: oracle_round(oracle_read(
                                st,
                                &format!("{pfx}out_layers.2.weight"),
                            )),
                            out_conv_b: oracle_read(st, &format!("{pfx}out_layers.2.bias")),
                        });
                    }
                    UpscalerBlockKind::TemporalConv => tc.push(OracleTc {
                        norm_w: oracle_read(st, &format!("{pfx}norm.weight")),
                        norm_b: oracle_read(st, &format!("{pfx}norm.bias")),
                        dw_w: oracle_read(st, &format!("{pfx}dwconv.weight")),
                        dw_b: oracle_read(st, &format!("{pfx}dwconv.bias")),
                        pw_w: oracle_round(oracle_read(st, &format!("{pfx}pwconv.weight"))),
                        pw_b: oracle_round(oracle_read(st, &format!("{pfx}pwconv.bias"))),
                    }),
                }
            }
        }
        OracleModel {
            conv_in_w: oracle_round(oracle_read(st, "conv_in.weight")),
            conv_in_b: oracle_read(st, "conv_in.bias"),
            conv_out_w: oracle_round(oracle_read(st, "conv_out.weight")),
            conv_out_b: oracle_read(st, "conv_out.bias"),
            norm_out_w: oracle_read(st, "norm_out.weight"),
            norm_out_b: oracle_read(st, "norm_out.bias"),
            res,
            tc,
            cfg: cfg.clone(),
        }
    }

    fn oracle_silu(v: f32) -> f32 {
        v / (1.0 + (-v).exp())
    }

    fn oracle_gn_stats(x: &[f32], channels: usize, groups: usize, eps: f32) -> Vec<(f32, f32)> {
        let hw = x.len() / channels;
        let c_per_g = channels / groups;
        let mut out = Vec::with_capacity(groups);
        for g in 0..groups {
            let mut vals = Vec::with_capacity(hw * c_per_g);
            for pix in 0..hw {
                for c in g * c_per_g..(g + 1) * c_per_g {
                    vals.push(x[pix * channels + c] as f64);
                }
            }
            let n = vals.len() as f64;
            let mean = vals.iter().sum::<f64>() / n;
            let var = vals
                .iter()
                .map(|v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f64>()
                / n;
            out.push((mean as f32, (1.0 / (var + eps as f64).sqrt()) as f32));
        }
        out
    }

    fn oracle_gn_apply(
        x: &[f32],
        stats: &[(f32, f32)],
        w: &[f32],
        b: &[f32],
        channels: usize,
        groups: usize,
        silu: bool,
    ) -> Vec<f32> {
        let c_per_g = channels / groups;
        let mut out = vec![0f32; x.len()];
        for (pix, row) in x.chunks_exact(channels).enumerate() {
            for c in 0..channels {
                let (mean, rstd) = stats[c / c_per_g];
                let mut v = (row[c] - mean) * rstd * w[c] + b[c];
                if silu {
                    v = oracle_silu(v);
                }
                out[pix * channels + c] = to_bf16(v);
            }
        }
        out
    }

    /// Naive conv3d over a local input slab; weight is in PyTorch layout
    /// `[c_out, c_in_real, kt, 3, 3]` and bf16-rounded.
    #[allow(clippy::too_many_arguments)]
    fn oracle_conv3d(
        x: &[f32],
        w: &[f32],
        c_in_real: usize,
        bias: &[f32],
        residual: Option<&[f32]>,
        frames: usize,
        frames_in: usize,
        h: usize,
        wdim: usize,
        c_in_pad: usize,
        c_out: usize,
        pad_t: usize,
    ) -> Vec<f32> {
        let hw = h * wdim;
        let mut out = vec![0f32; frames * hw * c_out];
        for to in 0..frames {
            for oy in 0..h {
                for ox in 0..wdim {
                    for co in 0..c_out {
                        let mut acc = 0f32;
                        for dt in 0..3usize {
                            let src_local = to as isize + dt as isize - pad_t as isize;
                            if src_local < 0 || src_local >= frames_in as isize {
                                continue;
                            }
                            let sf = src_local as usize;
                            for kh in 0..3usize {
                                let iy = oy as isize + kh as isize - 1;
                                if iy < 0 || iy >= h as isize {
                                    continue;
                                }
                                for kw in 0..3usize {
                                    let ix = ox as isize + kw as isize - 1;
                                    if ix < 0 || ix >= wdim as isize {
                                        continue;
                                    }
                                    let pix = ((iy as usize) * wdim + ix as usize) * c_in_pad;
                                    for ci in 0..c_in_pad {
                                        if ci >= c_in_real {
                                            continue;
                                        }
                                        let xv = x[(sf * hw * c_in_pad) + pix + ci];
                                        let wi =
                                            (((co * c_in_real + ci) * 3 + dt) * 3 + kh) * 3 + kw;
                                        acc += xv * w[wi];
                                    }
                                }
                            }
                        }
                        let idx = ((to * hw + oy * wdim + ox) * c_out) + co;
                        let mut v = acc + bias[co];
                        if let Some(r) = residual {
                            let ridx = (to * hw + oy * wdim + ox) * c_out + co;
                            v += r[ridx];
                        }
                        out[idx] = to_bf16(v);
                    }
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn oracle_slabbed_gn_conv(
        x_in: &[f32],
        stats: &[(f32, f32)],
        gn_w: &[f32],
        gn_b: &[f32],
        conv_w: &[f32],
        conv_c_in_real: usize,
        conv_b: &[f32],
        residual: Option<&[f32]>,
        frames_total: usize,
        h: usize,
        wdim: usize,
        c_in_pad: usize,
        c_out: usize,
        groups: usize,
        slab: usize,
    ) -> Vec<f32> {
        let hw = h * wdim;
        let frame_in = hw * c_in_pad;
        let frame_out = hw * c_out;
        let mut out = vec![0f32; frames_total * frame_out];
        let mut t0 = 0usize;
        while t0 < frames_total {
            let t1 = frames_total.min(t0 + slab.max(1));
            let a = t0.saturating_sub(1);
            let b = frames_total.min(t1 + 1);
            let n_in = b - a;
            let n_out = t1 - t0;
            let pad_t = if t0 == 0 { 1 } else { 0 };
            let normed = oracle_gn_apply(
                &x_in[a * frame_in..b * frame_in],
                stats,
                gn_w,
                gn_b,
                c_in_pad,
                groups,
                true,
            );
            let res_slice = residual.map(|r| &r[t0 * frame_out..t1 * frame_out]);
            let y = oracle_conv3d(
                &normed,
                conv_w,
                conv_c_in_real,
                conv_b,
                res_slice,
                n_out,
                n_in,
                h,
                wdim,
                c_in_pad,
                c_out,
                pad_t,
            );
            out[t0 * frame_out..t1 * frame_out].copy_from_slice(&y);
            t0 += slab.max(1);
        }
        out
    }

    fn oracle_stage_blocks(
        m: &OracleModel,
        kinds: &[UpscalerBlockKind],
        mut x: Vec<f32>,
        t: usize,
        h: usize,
        wdim: usize,
        slab: usize,
        res_idx: &mut usize,
        tc_idx: &mut usize,
    ) -> Vec<f32> {
        let cfg = &m.cfg;
        let c = cfg.channels;
        let hw = h * wdim;
        let thw = t * hw;
        let frame = hw * c;
        let radius = cfg.temporal_kernel / 2;
        for kind in kinds {
            match kind {
                UpscalerBlockKind::ResBlock => {
                    let rb = &m.res[*res_idx];
                    let stats = oracle_gn_stats(&x, c, cfg.groups, cfg.gn_eps);
                    let hbuf = oracle_slabbed_gn_conv(
                        &x,
                        &stats,
                        &rb.in_w,
                        &rb.in_b,
                        &rb.in_conv_w,
                        c,
                        &rb.in_conv_b,
                        None,
                        t,
                        h,
                        wdim,
                        c,
                        c,
                        cfg.groups,
                        slab,
                    );
                    let stats2 = oracle_gn_stats(&hbuf, c, cfg.groups, cfg.gn_eps);
                    x = oracle_slabbed_gn_conv(
                        &hbuf,
                        &stats2,
                        &rb.fold_w,
                        &rb.fold_b,
                        &rb.out_conv_w,
                        c,
                        &rb.out_conv_b,
                        Some(&x),
                        t,
                        h,
                        wdim,
                        c,
                        c,
                        cfg.groups,
                        slab,
                    );
                    *res_idx += 1;
                }
                UpscalerBlockKind::TemporalConv => {
                    let tc = &m.tc[*tc_idx];
                    let stats = oracle_gn_stats(&x, c, cfg.groups, cfg.gn_eps);
                    let mut out = vec![0f32; thw * c];
                    let mut t0 = 0usize;
                    while t0 < t {
                        let t1 = t.min(t0 + slab.max(1));
                        let a = t0.saturating_sub(radius);
                        let b = t.min(t1 + radius);
                        let n_in = b - a;
                        let n_out = t1 - t0;
                        let t_offset = t0 - a;
                        let normed = oracle_gn_apply(
                            &x[a * frame..b * frame],
                            &stats,
                            &tc.norm_w,
                            &tc.norm_b,
                            c,
                            cfg.groups,
                            true,
                        );
                        let mut dw = vec![0f32; n_out * frame];
                        for to in 0..n_out {
                            for pix in 0..hw {
                                for ch in 0..c {
                                    let mut acc = tc.dw_b[ch];
                                    for dt in 0..cfg.temporal_kernel {
                                        let ti = to as isize + t_offset as isize + dt as isize
                                            - radius as isize;
                                        if ti < 0 || ti >= n_in as isize {
                                            continue;
                                        }
                                        let xv = normed[((ti as usize * hw + pix) * c) + ch];
                                        acc += xv * tc.dw_w[ch * cfg.temporal_kernel + dt];
                                    }
                                    dw[(to * hw + pix) * c + ch] = to_bf16(acc);
                                }
                            }
                        }
                        for row in 0..n_out * hw {
                            let to = row / hw;
                            let pix = row % hw;
                            for co in 0..c {
                                let mut acc = tc.pw_b[co];
                                for ci in 0..c {
                                    acc += dw[row * c + ci] * tc.pw_w[co * c + ci];
                                }
                                out[(((t0 + to) * hw + pix) * c) + co] = to_bf16(acc);
                            }
                        }
                        t0 = t1;
                    }
                    for i in 0..thw * c {
                        x[i] = to_bf16(x[i] + out[i]);
                    }
                    *tc_idx += 1;
                }
            }
        }
        x
    }

    #[allow(clippy::too_many_arguments)]
    fn oracle_resize(
        src: &[f32],
        t: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
        c: usize,
    ) -> Vec<f32> {
        let sy_s = h_in as f32 / h_out as f32;
        let sx_s = w_in as f32 / w_out as f32;
        let mut dst = vec![0f32; t * h_out * w_out * c];
        for f in 0..t {
            for oy in 0..h_out {
                let sy = (((oy as f32) + 0.5) * sy_s - 0.5).clamp(0.0, (h_in - 1) as f32);
                let y0 = sy.floor() as usize;
                let y1 = (y0 + 1).min(h_in - 1);
                let fy = sy - y0 as f32;
                for ox in 0..w_out {
                    let sx = (((ox as f32) + 0.5) * sx_s - 0.5).clamp(0.0, (w_in - 1) as f32);
                    let x0 = sx.floor() as usize;
                    let x1 = (x0 + 1).min(w_in - 1);
                    let fx = sx - x0 as f32;
                    let w00 = (1.0 - fy) * (1.0 - fx);
                    let w01 = (1.0 - fy) * fx;
                    let w10 = fy * (1.0 - fx);
                    let w11 = fy * fx;
                    for ci in 0..c {
                        let p = |yy: usize, xx: usize| src[((f * h_in + yy) * w_in + xx) * c + ci];
                        let v =
                            p(y0, x0) * w00 + p(y0, x1) * w01 + p(y1, x0) * w10 + p(y1, x1) * w11;
                        dst[((f * h_out + oy) * w_out + ox) * c + ci] = to_bf16(v);
                    }
                }
            }
        }
        dst
    }

    fn oracle_upscale(
        st: &SafeTensors,
        cfg: &LatentUpscalerConfig,
        video_latent: &[f32],
        t: usize,
        h1: usize,
        w1: usize,
        h2: usize,
        w2: usize,
        slab: usize,
    ) -> Vec<f32> {
        let c = cfg.channels;
        let c_in = cfg.in_channels;
        let c_in_pad = cfg.c_in_padded();
        let scale = 0.5 * (w2 as f32 / w1 as f32 + h2 as f32 / h1 as f32);
        let m = oracle_load(st, cfg, scale);
        // Renorm input.
        let thw1 = t * h1 * w1;
        let mut xin = vec![0f32; thw1 * c_in_pad];
        for pix in 0..thw1 {
            for ci in 0..c_in_pad {
                if ci < c_in {
                    xin[pix * c_in_pad + ci] = to_bf16(
                        (video_latent[ci * thw1 + pix] - LATENTS_MEAN[ci]) / LATENTS_STD[ci],
                    );
                }
            }
        }
        // conv_in slabbed (radius 1).
        let mut x = vec![0f32; thw1 * c];
        let hw1 = h1 * w1;
        let fi = hw1 * c_in_pad;
        let fo = hw1 * c;
        let mut t0 = 0usize;
        while t0 < t {
            let t1 = t.min(t0 + slab.max(1));
            let a = t0.saturating_sub(1);
            let b = t.min(t1 + 1);
            let n_in = b - a;
            let n_out = t1 - t0;
            let pad_t = if t0 == 0 { 1 } else { 0 };
            let y = oracle_conv3d(
                &xin[a * fi..b * fi],
                &m.conv_in_w,
                c_in,
                &m.conv_in_b,
                None,
                n_out,
                n_in,
                h1,
                w1,
                c_in_pad,
                c,
                pad_t,
            );
            x[t0 * fo..t1 * fo].copy_from_slice(&y);
            t0 += slab.max(1);
        }
        let mut res_idx = 0usize;
        let mut tc_idx = 0usize;
        x = oracle_stage_blocks(
            &m,
            &cfg.in_blocks,
            x,
            t,
            h1,
            w1,
            slab,
            &mut res_idx,
            &mut tc_idx,
        );
        x = oracle_resize(&x, t, h1, w1, h2, w2, c);
        x = oracle_stage_blocks(
            &m,
            &cfg.out_blocks,
            x,
            t,
            h2,
            w2,
            slab,
            &mut res_idx,
            &mut tc_idx,
        );
        // Final group norm + conv_out.
        let stats = oracle_gn_stats(&x, c, cfg.groups, cfg.gn_eps);
        let out_nd = oracle_slabbed_gn_conv(
            &x,
            &stats,
            &m.norm_out_w,
            &m.norm_out_b,
            &m.conv_out_w,
            c,
            &m.conv_out_b,
            None,
            t,
            h2,
            w2,
            c,
            c_in,
            cfg.groups,
            slab,
        );
        // Unrenorm.
        let thw2 = t * h2 * w2;
        let mut out = vec![0f32; c_in * thw2];
        for ci in 0..c_in {
            for pix in 0..thw2 {
                out[ci * thw2 + pix] = out_nd[pix * c_in + ci] * LATENTS_STD[ci] + LATENTS_MEAN[ci];
            }
        }
        out
    }

    #[test]
    fn probe_path_reads_file_metadata() {
        let (a, b) = default_blocks();
        let tensors = synthetic_tensors(32, 8, 3, &a, &b, DtypeMode::Mixed, 17);
        let bytes = encode_safetensors(&tensors);
        let path = std::env::temp_dir().join(format!(
            "tela_latent_upscaler_probe_{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let cfg = probe_path(&path).unwrap();
        let st = SafeTensors::from_bytes(bytes).unwrap();
        let cfg_bytes = probe_safetensors(&st).unwrap();
        assert_eq!(cfg.channels, 32);
        assert_eq!(cfg.temporal_kernel, 3);
        assert_eq!(cfg.resident_weight_bytes, cfg_bytes.resident_weight_bytes);
        assert_eq!(cfg.stream_weight_bytes, cfg_bytes.stream_weight_bytes);
        assert_eq!(cfg.max_raw_conv_bytes, cfg_bytes.max_raw_conv_bytes);
        let _ = std::fs::remove_file(&path);
        assert!(
            probe_path(std::env::temp_dir().join("tela_missing_checkpoint_xyz.safetensors"))
                .is_err()
        );
    }

    #[test]
    fn cpu_forward_matches_naive_oracle() {
        let (in_blocks, out_blocks) = default_blocks();
        let (_, st) = build_synthetic(32, 8, 3, &in_blocks, &out_blocks, DtypeMode::Mixed, 23);
        let cfg = probe_safetensors(&st).unwrap();
        let (t, h1, w1, h2, w2) = (2usize, 2usize, 2usize, 4usize, 4usize);
        let mut input = vec![0f32; LATENT_CHANNELS * t * h1 * w1];
        let mut rng = Rng::new(99);
        for v in input.iter_mut() {
            *v = rng.uniform() * 1.5;
        }
        let slab = 2usize;
        let got = upscale_cpu(&st, &cfg, &input, t, h1, w1, h2, w2, slab).unwrap();
        assert_eq!(got.len(), LATENT_CHANNELS * t * h2 * w2);
        let want = oracle_upscale(&st, &cfg, &input, t, h1, w1, h2, w2, slab);
        assert_eq!(got.len(), want.len());
        let mut max_abs = 0f32;
        let mut sum_abs = 0f32;
        let mut exact = 0usize;
        for (a, b) in got.iter().zip(want.iter()) {
            let d = (a - b).abs();
            max_abs = max_abs.max(d);
            sum_abs += d;
            if *a == *b {
                exact += 1;
            }
        }
        let mean_abs = sum_abs / got.len() as f32;
        assert!(
            max_abs < 1e-4,
            "max_abs={max_abs} mean_abs={mean_abs} exact={exact}/{}",
            got.len()
        );
        assert!(
            mean_abs < 1e-5,
            "max_abs={max_abs} mean_abs={mean_abs} exact={exact}/{}",
            got.len()
        );
        assert!(
            exact * 100 >= got.len() * 50,
            "exact={exact}/{} max_abs={max_abs}",
            got.len()
        );
        // The output must not simply be a scaled copy of the input.
        let any_diff = got
            .iter()
            .zip(input.iter().cycle())
            .any(|(a, b)| (a - b).abs() > 1e-3);
        assert!(any_diff);

        // Slab size must not change the result: every output element is
        // computed independently once GN stats are known.
        let got_slab1 = upscale_cpu(&st, &cfg, &input, t, h1, w1, t * 2, w1 * 2, 1).unwrap();
        assert_eq!(got_slab1, got);

        // Same spatial size returns the input unchanged (no weights needed).
        let same = upscale_cpu(&st, &cfg, &input, t, h1, w1, h1, w1, slab).unwrap();
        assert_eq!(same, input);

        // Shape validation.
        assert!(upscale_cpu(
            &st,
            &cfg,
            &input[..input.len() - 1],
            t,
            h1,
            w1,
            h2,
            w2,
            slab
        )
        .is_err());
        assert!(upscale_cpu(&st, &cfg, &input, 0, h1, w1, h2, w2, slab).is_err());
    }

    #[test]
    fn cpu_forward_handles_temporal_kernel_five_and_single_frame() {
        let (in_blocks, out_blocks) = default_blocks();
        let (_, st) = build_synthetic(
            32,
            4,
            5,
            &in_blocks,
            &out_blocks,
            DtypeMode::All(Dtype::BF16),
            41,
        );
        let cfg = probe_safetensors(&st).unwrap();
        let (t, h1, w1, h2, w2) = (1usize, 2usize, 2usize, 4usize, 4usize);
        let input: Vec<f32> = (0..LATENT_CHANNELS * t * h1 * w1)
            .map(|i| (i as f32 * 0.071).sin() * 0.8)
            .collect();
        let got = upscale_cpu(&st, &cfg, &input, t, h1, w1, h2, w2, 1).unwrap();
        let want = oracle_upscale(&st, &cfg, &input, t, h1, w1, h2, w2, 1);
        let max_abs = got
            .iter()
            .zip(want.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(max_abs < 2e-2, "max_abs={max_abs}");
    }
}
