//! `tela refmod`: encode image/video references into reusable RefMod safetensors.
//!
//! The first version supports visual sources (PNG/JPEG/WebP images and video
//! clips). Audio RefMods and non-standard render routes are rejected with
//! readable errors.
use super::{edit, session::Result, studio, video_guide};
use image::imageops::FilterType;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;
use tela_core::model::unpatchify_video;
use tela_core::refmod::{self, Item, Kind, MAX_BUNDLE_MEMBERS};
use tela_core::video_encoder::Clip;
use tela_core::Dtype;
use tela_hip::video_encode::Encoder;

const IMAGE_DEFAULT_MP: f64 = 0.92;
const MAX_IMAGE_SHORT_EDGE: usize = 2048;
const DEFAULT_VIDEO_VAE: &str = "minimax_h3_video_vae_int8_convrot.safetensors";
const MAX_BUDGET_BYTES: f64 = 1024.0 * (1u64 << 30) as f64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SourceKind {
    Image,
    Video,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum SizeSpec {
    /// No suffix or `:match`: use the build default area (`--size` or kind default).
    DefaultArea,
    /// Explicit area in pixels (`:WxH` or `:Xmp`).
    Area(f64),
    /// Image-only `:max`: cap the short edge at 2048 pixels.
    Max,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct RefInput {
    pub kind: SourceKind,
    pub path: String,
    pub size: SizeSpec,
}

#[derive(Clone, Debug)]
pub(super) struct BuildRequest {
    pub refs: Vec<RefInput>,
    pub output: String,
    pub name: String,
    pub concept_type: String,
    pub description: String,
    pub mask: Option<String>,
    pub retention: f32,
    pub frames: Option<usize>,
    pub dtype: Dtype,
    pub size_area: Option<f64>,
    pub models: Option<PathBuf>,
    #[allow(dead_code)]
    pub device: Option<i32>,
    pub text_encoder: Option<String>,
    pub quant: Vec<(String, String)>,
    pub video_vae: Option<String>,
    pub audio_vae: Option<String>,
    pub vram_budget_bytes: Option<u64>,
    pub ram_budget_bytes: Option<u64>,
    pub spill_dir: Option<PathBuf>,
    pub qkv_chunk: Option<i64>,
    pub preload_codecs: Option<bool>,
}

#[allow(dead_code)]
#[derive(Debug)]
pub(super) struct RefModSummary {
    pub path: PathBuf,
    pub format_version: usize,
    pub item_count: usize,
    pub token_count: usize,
    pub dtype: Dtype,
    pub elapsed_ms: f64,
}

pub(super) trait SourceEncoder {
    fn encode(&mut self, clip: Clip, rgb: &[u8]) -> std::result::Result<Vec<f32>, String>;
}

struct VaeEncoder(Encoder);
impl SourceEncoder for VaeEncoder {
    fn encode(&mut self, clip: Clip, rgb: &[u8]) -> std::result::Result<Vec<f32>, String> {
        self.0.encode(clip, rgb, |_, _| {})
    }
}

fn is_audio_ext(path: &str) -> bool {
    Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|s| {
            matches!(
                s.to_ascii_lowercase().as_str(),
                "wav"
                    | "mp3"
                    | "flac"
                    | "ogg"
                    | "oga"
                    | "m4a"
                    | "aac"
                    | "opus"
                    | "wma"
                    | "aiff"
                    | "aif"
            )
        })
}

fn split_ref_suffix(value: &str) -> (String, Option<String>) {
    // Only colons after the final path separator are modifiers. This keeps
    // drive prefixes and directories containing ':' intact.
    let base_start = value.rfind(['/', '\\']).map(|i| i + 1).unwrap_or(0);
    let Some(rel) = value[base_start..].rfind(':') else {
        return (value.to_string(), None);
    };
    let colon = base_start + rel;
    (
        value[..colon].to_string(),
        Some(value[colon + 1..].to_string()),
    )
}

fn parse_mp(text: &str) -> Option<f64> {
    let num = text
        .strip_suffix("mp")
        .or_else(|| text.strip_suffix("MP"))?;
    let value = num.parse::<f64>().ok()?;
    (value.is_finite() && value > 0.0).then_some(value)
}

fn parse_size_area(value: &str) -> std::result::Result<f64, String> {
    let low = value.trim().to_ascii_lowercase();
    if low.is_empty() {
        return Err("empty --size value".into());
    }
    if let Some(mp) = low.strip_suffix("mp") {
        let v = mp
            .parse::<f64>()
            .map_err(|_| format!("invalid --size '{value}': expected WIDTHxHEIGHT or Xmp"))?;
        if !v.is_finite() || v <= 0.0 {
            return Err(format!("invalid --size '{value}': area must be positive"));
        }
        return Ok(v * 1024.0 * 1024.0);
    }
    if let Some((w, h)) = low.split_once('x') {
        let w = w
            .parse::<u32>()
            .map_err(|_| format!("invalid --size '{value}': expected WIDTHxHEIGHT or Xmp"))?;
        let h = h
            .parse::<u32>()
            .map_err(|_| format!("invalid --size '{value}': expected WIDTHxHEIGHT or Xmp"))?;
        if w == 0 || h == 0 {
            return Err(format!(
                "invalid --size '{value}': dimensions must be positive"
            ));
        }
        return Ok(w as f64 * h as f64);
    }
    Err(format!(
        "invalid --size '{value}': expected WIDTHxHEIGHT or Xmp"
    ))
}

fn parse_image_suffix(path: &str, suffix: &str) -> std::result::Result<SizeSpec, String> {
    let low = suffix.to_ascii_lowercase();
    if low == "match" {
        return Ok(SizeSpec::DefaultArea);
    }
    if low == "max" {
        return Ok(SizeSpec::Max);
    }
    if low == "prompt" || (low.starts_with('w') && low.len() > 1) {
        return Err(format!(
            "ref --ref {path}:{suffix}: window (:w) and :prompt modifiers are not supported by tela refmod"
        ));
    }
    if let Some(mp) = parse_mp(suffix) {
        return Ok(SizeSpec::Area(mp * 1024.0 * 1024.0));
    }
    if let Some((w, h)) = suffix.split_once(['x', 'X']) {
        let w = w
            .parse::<u32>()
            .map_err(|_| format!("invalid --ref size ':{suffix}' for image '{path}'"))?;
        let h = h
            .parse::<u32>()
            .map_err(|_| format!("invalid --ref size ':{suffix}' for image '{path}'"))?;
        if w == 0 || h == 0 {
            return Err(format!(
                "invalid --ref size ':{suffix}' for image '{path}': dimensions must be positive"
            ));
        }
        return Ok(SizeSpec::Area(w as f64 * h as f64));
    }
    Err(format!(
        "invalid --ref size ':{suffix}' for image '{path}': expected :WxH, :Xmp, :match or :max"
    ))
}

fn parse_ref_input(value: &str) -> std::result::Result<RefInput, String> {
    let (path, suffix) = split_ref_suffix(value);
    if path.is_empty() {
        return Err(format!("empty --ref path in '{value}'"));
    }
    if is_audio_ext(&path) {
        return Err(format!(
            "audio RefMod sources are not supported yet: '{path}' (visual image/video sources only)"
        ));
    }
    let kind = if video_guide::is_video(&path) {
        SourceKind::Video
    } else {
        SourceKind::Image
    };
    let size = match suffix.as_deref() {
        None => SizeSpec::DefaultArea,
        Some("") => {
            return Err(format!("empty --ref size suffix in '{value}'"));
        }
        Some(s) => match kind {
            SourceKind::Image => parse_image_suffix(&path, s)?,
            SourceKind::Video => {
                let low = s.to_ascii_lowercase();
                if low == "prompt" || (low.starts_with('w') && low.len() > 1) {
                    return Err(format!(
                        "ref --ref {value}: window (:w) and :prompt modifiers are not supported by tela refmod"
                    ));
                }
                if let Some(mp) = parse_mp(s) {
                    SizeSpec::Area(mp * 1024.0 * 1024.0)
                } else if matches!(low.as_str(), "match" | "max") {
                    return Err(format!(
                        "video RefMod --ref accepts only :Xmp (got '{value}'); :match and :max are image-only"
                    ));
                } else {
                    return Err(format!(
                        "video RefMod --ref accepts only :Xmp (got '{value}')"
                    ));
                }
            }
        },
    };
    Ok(RefInput { kind, path, size })
}

fn parse_dtype(value: &str) -> std::result::Result<Dtype, String> {
    match value.to_ascii_lowercase().as_str() {
        "f32" | "fp32" => Ok(Dtype::F32),
        "f16" | "fp16" => Ok(Dtype::F16),
        "bf16" => Ok(Dtype::BF16),
        _ => Err(format!(
            "invalid --dtype '{value}': expected f32, f16 or bf16"
        )),
    }
}

fn parse_retention(value: &str) -> std::result::Result<f32, String> {
    if let Some(preset) = refmod::parse_retention_preset(value) {
        return Ok(preset);
    }
    let v = value
        .parse::<f32>()
        .map_err(|_| format!("invalid --retention '{value}': expected 0..1 or a preset"))?;
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        return Err(format!("invalid --retention '{value}': must be in [0, 1]"));
    }
    Ok(v)
}

fn parse_budget_bytes(flag: &str, value: &str) -> std::result::Result<u64, String> {
    let low = value.to_ascii_lowercase();
    if matches!(low.as_str(), "auto" | "0" | "off" | "none") {
        return Ok(0);
    }
    let (num, unit) = if let Some(n) = low.strip_suffix("gib") {
        (n, 1u64 << 30)
    } else if let Some(n) = low.strip_suffix("gb") {
        (n, 1u64 << 30)
    } else if let Some(n) = low.strip_suffix("mib") {
        (n, 1u64 << 20)
    } else if let Some(n) = low.strip_suffix("mb") {
        (n, 1u64 << 20)
    } else {
        return Err(format!(
            "invalid {flag} '{value}': expected auto, <MiB>mb, or <GiB>gb"
        ));
    };
    if num.is_empty() {
        return Err(format!(
            "invalid {flag} '{value}': missing numeric amount before unit"
        ));
    }
    let amount = num
        .parse::<f64>()
        .map_err(|_| format!("invalid {flag} '{value}': expected a number"))?;
    if !amount.is_finite() || amount <= 0.0 {
        return Err(format!("invalid {flag} '{value}': must be positive"));
    }
    let bytes = amount * unit as f64;
    if !(bytes > 0.0 && bytes <= MAX_BUDGET_BYTES) {
        return Err(format!(
            "invalid {flag} '{value}': budget out of range (must be <= 1024 GiB)"
        ));
    }
    Ok(bytes.round() as u64)
}

fn parse_quant_value(value: &str) -> std::result::Result<(String, String), String> {
    let Some((part, kind)) = value.split_once('=') else {
        return Err(format!("invalid --quant '{value}': wanted <part>=<type>"));
    };
    if part.is_empty() || kind.is_empty() || kind.contains('=') {
        return Err(format!("invalid --quant '{value}': wanted <part>=<type>"));
    }
    let part = part.to_ascii_lowercase();
    let kind = kind.to_ascii_lowercase();
    let allowed: &[&str] = match part.as_str() {
        "dit" => &[
            "auto", "bf16", "int8", "int4", "w4a4", "w4a8", "nvfp4", "nvfp4a8",
        ],
        "attn" => &[
            "auto",
            "bf16",
            "bf16-wmma",
            "bf16-compensated",
            "int8",
            "fp8",
            "fp4",
            "ck-int8",
            "ck-int8-tiled",
            "ck-sol",
            "ck-sol-tiled",
        ],
        "attn-dense" => &["auto", "bf16", "f16", "fp4", "fp8", "int8"],
        "attn-sparse" => &["auto", "bf16", "fp4", "fp8", "int8"],
        "vae-video-enc" => &["auto", "int8", "fp16"],
        "vae-video-dec" => &["auto", "int8", "int8:bf16", "int4", "fp16"],
        "text" => &[
            "auto", "int8", "int4", "w4a8", "w4a16", "nvfp4", "nvfp4a8", "bf16",
        ],
        _ => {
            return Err(format!(
                "invalid --quant '{value}': unknown part '{part}' (expected dit, attn, attn-dense, attn-sparse, vae-video-enc, vae-video-dec or text)"
            ));
        }
    };
    if !allowed.contains(&kind.as_str()) {
        return Err(format!(
            "invalid --quant '{value}': unsupported value '{kind}' for {part}"
        ));
    }
    Ok((part, kind))
}

fn parse_qkv_chunk(value: &str) -> std::result::Result<i64, String> {
    let low = value.to_ascii_lowercase();
    if low == "auto" {
        return Ok(-1);
    }
    if matches!(low.as_str(), "off" | "0" | "false") {
        return Ok(0);
    }
    let n = low.parse::<i64>().map_err(|_| {
        format!("invalid --qkv-chunk '{value}': must be auto, off, or a positive multiple of 64")
    })?;
    if n < 64 || n % 64 != 0 {
        return Err(format!(
            "invalid --qkv-chunk '{value}': must be auto, off, or a positive multiple of 64"
        ));
    }
    Ok(n)
}

fn parse_preload_codecs(value: &str) -> std::result::Result<bool, String> {
    match value.to_ascii_lowercase().as_str() {
        "" | "on" | "1" | "true" => Ok(true),
        "auto" | "off" | "0" | "false" => Ok(false),
        _ => Err(format!(
            "invalid --preload-codecs '{value}': expected on, off or auto"
        )),
    }
}

fn has_drive_prefix(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
}

fn is_bare_model_filename(spec: &str) -> bool {
    if spec.is_empty() || spec == "." || spec == ".." {
        return false;
    }
    let p = Path::new(spec);
    if p.is_absolute() || p.parent().is_some_and(|q| !q.as_os_str().is_empty()) {
        return false;
    }
    !spec.contains('\\') && !has_drive_prefix(spec)
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn expand_env_path(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    let s = if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        trimmed[1..trimmed.len() - 1].trim()
    } else {
        trimmed
    };
    if s == "~" {
        return home_dir().unwrap_or_else(|| PathBuf::from(s));
    }
    if let Some(rest) = s.strip_prefix("~/").or_else(|| s.strip_prefix("~\\")) {
        if let Some(home) = home_dir() {
            return home.join(rest);
        }
    }
    PathBuf::from(s)
}

fn normalize_comfy_models(p: PathBuf) -> PathBuf {
    for sub in ["diffusion_models", "text_encoders", "vae", "loras"] {
        if p.join(sub).is_dir() {
            return p;
        }
    }
    if p.join("models").is_dir() {
        return p.join("models");
    }
    if p.join("ComfyUI").join("models").is_dir() {
        return p.join("ComfyUI").join("models");
    }
    p
}

fn push_model_root(roots: &mut Vec<PathBuf>, cand: PathBuf) {
    if !cand.as_os_str().is_empty() && cand.is_dir() && !roots.contains(&cand) {
        roots.push(cand);
    }
}

/// Model search roots with the same ordering as reference `model_search_roots`:
/// explicit `--models` disables fallback; otherwise `$TELA_MODELS` (or
/// `~/.tela/models`) followed by `$COMFYUI_MODELS` / `~/ComfyUI/models`.
fn refmod_model_roots(args: &[String]) -> Vec<PathBuf> {
    if let Some(root) = super::str_arg(args, "--models").filter(|s| !s.is_empty()) {
        return vec![PathBuf::from(root)];
    }
    let mut roots = Vec::new();
    let writable = match std::env::var_os("TELA_MODELS").filter(|v| !v.is_empty()) {
        Some(v) => expand_env_path(&v.to_string_lossy()),
        None => home_dir()
            .map(|h| h.join(".tela").join("models"))
            .unwrap_or_default(),
    };
    push_model_root(&mut roots, writable);
    let comfy_raw = std::env::var_os("COMFYUI_MODELS")
        .map(|v| v.to_string_lossy().into_owned())
        .unwrap_or_default();
    let comfy_trim = comfy_raw.trim();
    let comfy_low = comfy_trim.to_ascii_lowercase();
    if comfy_low != "off" && comfy_low != "none" {
        if !comfy_trim.is_empty() {
            push_model_root(
                &mut roots,
                normalize_comfy_models(expand_env_path(comfy_trim)),
            );
        } else if let Some(home) = home_dir() {
            push_model_root(&mut roots, home.join("ComfyUI").join("models"));
            #[cfg(windows)]
            push_model_root(
                &mut roots,
                home.join("Documents").join("ComfyUI").join("models"),
            );
        }
    }
    roots
}

/// Resolve the Video VAE used to encode RefMod sources.
///
/// An explicit `--video-vae` follows reference `resolve_vae_paths` /
/// `resolve_model` semantics: bare filenames search `<root>/vae/<name>` in
/// root order, while explicit paths bypass root search and are used verbatim.
/// Without `--video-vae`, the first-version default/env resolution is unchanged.
fn select_video_vae_path(
    args: &[String],
    explicit: Option<&str>,
) -> std::result::Result<PathBuf, String> {
    if let Some(spec) = explicit.filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto")) {
        if is_bare_model_filename(spec) {
            let roots = refmod_model_roots(args);
            let mut tried = Vec::new();
            for root in &roots {
                let cand = root.join("vae").join(spec);
                if cand.is_file() {
                    return Ok(cand);
                }
                tried.push(cand.display().to_string());
            }
            return Err(format!(
                "--video-vae '{spec}' not found{}",
                if tried.is_empty() {
                    " (set TELA_MODELS or pass --models)".to_string()
                } else {
                    format!(" (searched: {})", tried.join(", "))
                }
            ));
        }
        return Ok(PathBuf::from(spec));
    }
    studio::model_path(
        args,
        "--video-vae",
        "TELA_VIDEO_VAE",
        "vae",
        &[DEFAULT_VIDEO_VAE],
    )
    .map_err(|e| e.to_string())
}

fn validate_video_vae_file(path: &Path) -> std::result::Result<(), String> {
    if !path.is_file() {
        return Err(format!("video VAE file not found: {}", path.display()));
    }
    std::fs::File::open(path)
        .map_err(|e| format!("video VAE is not readable: {}: {e}", path.display()))?;
    Ok(())
}

fn prepare_video_vae(
    args: &[String],
    explicit: Option<&str>,
) -> std::result::Result<PathBuf, String> {
    let path = select_video_vae_path(args, explicit)?;
    validate_video_vae_file(&path)?;
    Ok(path)
}

fn check_text_encoder(args: &[String], spec: &str) -> std::result::Result<(), String> {
    if matches!(spec.to_ascii_lowercase().as_str(), "auto" | "none" | "off") {
        return Ok(());
    }
    let path = if is_bare_model_filename(spec) {
        let roots = refmod_model_roots(args);
        let mut tried = Vec::new();
        let mut hit = None;
        for root in &roots {
            let cand = root.join("text_encoders").join(spec);
            if cand.is_file() {
                hit = Some(cand);
                break;
            }
            tried.push(cand.display().to_string());
        }
        match hit {
            Some(path) => path,
            None if Path::new(spec).is_file() => PathBuf::from(spec),
            None => {
                return Err(format!(
                    "--text-encoder '{spec}' not found{}",
                    if tried.is_empty() {
                        " (set TELA_MODELS or pass --models)".to_string()
                    } else {
                        format!(" (searched: {})", tried.join(", "))
                    }
                ));
            }
        }
    } else {
        PathBuf::from(spec)
    };
    if !path.is_file() {
        return Err(format!("--text-encoder file not found: {}", path.display()));
    }
    std::fs::File::open(&path)
        .map_err(|e| format!("--text-encoder is not readable: {}: {e}", path.display()))?;
    Ok(())
}

/// Validate accepted Studio/compat options without loading models they would
/// only select on generation routes. Audio RefMod is unsupported in the first
/// version, so `--audio-vae` is accepted and ignored.
fn validate_runtime_options(
    args: &[String],
    req: &BuildRequest,
) -> std::result::Result<(), String> {
    if let Some(spec) = req.text_encoder.as_deref() {
        check_text_encoder(args, spec)?;
    }
    if let Some(dir) = &req.spill_dir {
        if dir.exists() && !dir.is_dir() {
            return Err(format!("--spill-dir is not a directory: {}", dir.display()));
        }
    }
    // `--quant`, `--qkv-chunk` and `--preload-codecs` affect DiT/codec
    // streaming on render routes; `--vram-budget`/`--ram-budget` were range
    // validated in parse. Keep the parsed values visible here so they are
    // intentionally accepted and ignored for visual RefMod builds.
    let _ = (
        &req.audio_vae,
        &req.quant,
        req.vram_budget_bytes,
        req.ram_budget_bytes,
        req.qkv_chunk,
        req.preload_codecs,
    );
    Ok(())
}

pub(super) fn parse(args: &[String]) -> Result<BuildRequest> {
    let mut refs = Vec::new();
    let mut output: Option<String> = None;
    let mut name = String::new();
    let mut concept_type = String::new();
    let mut description = String::new();
    let mut mask: Option<String> = None;
    let mut retention = 1.0f32;
    let mut frames: Option<usize> = None;
    let mut dtype = Dtype::F32;
    let mut size_area: Option<f64> = None;
    let mut models: Option<PathBuf> = None;
    let mut device: Option<i32> = None;
    let mut text_encoder: Option<String> = None;
    let mut quant: Vec<(String, String)> = Vec::new();
    let mut video_vae: Option<String> = None;
    let mut audio_vae: Option<String> = None;
    let mut vram_budget_bytes: Option<u64> = None;
    let mut ram_budget_bytes: Option<u64> = None;
    let mut spill_dir: Option<PathBuf> = None;
    let mut qkv_chunk: Option<i64> = None;
    let mut preload_codecs: Option<bool> = None;
    let mut seen = std::collections::HashSet::new();
    for pair in args[2..].chunks(2) {
        if pair.len() != 2 || pair[1].starts_with("--") {
            return Err(format!("missing value for {}", pair[0]).into());
        }
        let (key, v) = (pair[0].as_str(), pair[1].as_str());
        let canonical = match key {
            "-o" | "--output" | "--out" => "--output",
            "--concept-type" => "--concept",
            k => k,
        };
        // `--ref` and `--quant` are repeatable; every other option is scalar.
        if !matches!(canonical, "--ref" | "--quant") && !seen.insert(canonical) {
            return Err(format!("duplicate {key}").into());
        }
        match key {
            "--ref" => refs.push(parse_ref_input(v)?),
            "-o" | "--output" | "--out" => output = Some(v.to_string()),
            "--name" => name = v.to_string(),
            "--concept" | "--concept-type" => concept_type = v.to_string(),
            "--description" => description = v.to_string(),
            "--mask" => {
                if v.is_empty() {
                    return Err("empty --mask path".into());
                }
                if split_ref_suffix(v).1.is_some() {
                    return Err(format!(
                        "mask modifiers are not supported by tela refmod: '{v}' (plain RGB image only)"
                    )
                    .into());
                }
                mask = Some(v.to_string());
            }
            "--retention" => retention = parse_retention(v)?,
            "--frames" => {
                let n = v.parse::<usize>().map_err(|_| {
                    format!("invalid --frames '{v}': expected a non-negative integer")
                })?;
                if n == 0 {
                    frames = None;
                } else if n < 5 {
                    return Err(
                        format!("invalid --frames '{v}': video cap must be at least 5").into(),
                    );
                } else {
                    frames = Some(n);
                }
            }
            "--dtype" => dtype = parse_dtype(v)?,
            "--size" => size_area = Some(parse_size_area(v)?),
            "--models" => {
                if v.is_empty() {
                    return Err("empty --models path".into());
                }
                models = Some(PathBuf::from(v));
            }
            "--device" => {
                let d = v
                    .parse::<i32>()
                    .map_err(|_| format!("invalid --device '{v}'"))?;
                if d < 0 {
                    return Err("invalid device ordinal".into());
                }
                device = Some(d);
            }
            // Common model/codec options fixed by Studio `_worker_build_refmod`
            // and reference generation CLIs. Visual RefMod builds only encode
            // through the Video VAE; the remaining parsed values are validated
            // and accepted as no-ops so Studio's argv is compatible.
            "--text-encoder" => {
                if v.is_empty() {
                    return Err("empty --text-encoder path".into());
                }
                text_encoder = Some(v.to_string());
            }
            "--quant" => quant.push(parse_quant_value(v)?),
            "--video-vae" => {
                if v.is_empty() {
                    return Err("empty --video-vae path".into());
                }
                video_vae = Some(v.to_string());
            }
            "--audio-vae" => {
                if v.is_empty() {
                    return Err("empty --audio-vae path".into());
                }
                audio_vae = Some(v.to_string());
            }
            "--vram-budget" => {
                vram_budget_bytes = Some(parse_budget_bytes("--vram-budget", v)?);
            }
            "--ram-budget" => {
                ram_budget_bytes = Some(parse_budget_bytes("--ram-budget", v)?);
            }
            "--spill-dir" => {
                if v.is_empty() {
                    return Err("empty --spill-dir path".into());
                }
                spill_dir = Some(PathBuf::from(v));
            }
            "--qkv-chunk" => qkv_chunk = Some(parse_qkv_chunk(v)?),
            "--preload-codecs" => preload_codecs = Some(parse_preload_codecs(v)?),
            _ => return Err(format!("unsupported refmod option {key}").into()),
        }
    }
    if refs.is_empty() {
        return Err("refmod: at least one --ref input is required".into());
    }
    if refs.len() > MAX_BUNDLE_MEMBERS {
        return Err("refmod: at most 256 --ref inputs are supported per bundle".into());
    }
    let output = output.ok_or("refmod: -o <name|path> is missing")?;
    if output.is_empty() {
        return Err("refmod: output path or name is empty".into());
    }
    Ok(BuildRequest {
        refs,
        output,
        name,
        concept_type,
        description,
        mask,
        retention,
        frames,
        dtype,
        size_area,
        models,
        device,
        text_encoder,
        quant,
        video_vae,
        audio_vae,
        vram_budget_bytes,
        ram_budget_bytes,
        spill_dir,
        qkv_chunk,
        preload_codecs,
    })
}

fn dtype_label(dtype: Dtype) -> &'static str {
    match dtype {
        Dtype::F32 => "F32",
        Dtype::F16 => "F16",
        Dtype::BF16 => "BF16",
        _ => "?",
    }
}

fn base_item(req: &BuildRequest, input: &RefInput) -> Item {
    let stem = Path::new(&input.path)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("ref")
        .to_string();
    Item {
        name: stem,
        mode: "encode".into(),
        description: req.description.clone(),
        retention: req.retention.clamp(0.0, 1.0),
        concept_type: if req.concept_type.is_empty() {
            "generic".into()
        } else {
            req.concept_type.clone()
        },
        ..Item::default()
    }
}

fn clip_frames(count: usize) -> std::result::Result<usize, String> {
    if count < 5 {
        return Err(format!(
            "video RefMod needs at least 5 frames at 24 fps (decoded {count})"
        ));
    }
    Ok(5 + (count - 5) / 17 * 17)
}

struct MaskImage {
    rgb: Vec<u8>,
    width: usize,
    height: usize,
}

fn read_mask(path: &str) -> std::result::Result<MaskImage, String> {
    if !Path::new(path).is_file() {
        return Err(format!("mask not found: {path}"));
    }
    let raw = edit::read_image(path).map_err(|e| format!("mask '{path}': {e}"))?;
    let image = edit::decode_image(&raw).map_err(|e| format!("mask '{path}': {e}"))?;
    let rgb = image.into_rgb8();
    let (width, height) = (rgb.width() as usize, rgb.height() as usize);
    Ok(MaskImage {
        rgb: rgb.into_raw(),
        width,
        height,
    })
}

fn decode_video_rgb(
    ffmpeg: &Path,
    path: &Path,
    filter: &str,
    max_frames: Option<usize>,
) -> std::result::Result<Vec<u8>, String> {
    let path = std::fs::canonicalize(path)
        .map_err(|e| format!("cannot resolve video RefMod source {}: {e}", path.display()))?;
    if !path.is_file() {
        return Err(format!("ref not found: {}", path.display()));
    }
    let mut cmd = Command::new(ffmpeg);
    cmd.args([
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
    ])
    .arg(&path)
    .args(["-map", "0:v:0", "-an", "-sn", "-dn", "-vf", filter]);
    if let Some(limit) = max_frames {
        cmd.args(["-frames:v", &limit.to_string()]);
    }
    let out = cmd
        .args(["-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("video RefMod decode needs ffmpeg: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "video RefMod decode failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(out.stdout)
}

fn encode_image(
    req: &BuildRequest,
    input: &RefInput,
    encoder: &mut dyn SourceEncoder,
) -> std::result::Result<Item, String> {
    let raw = edit::read_image(&input.path).map_err(|e| format!("ref '{0}': {e}", input.path))?;
    let image = edit::decode_image(&raw).map_err(|e| format!("ref '{0}': {e}", input.path))?;
    let (width, height) = (image.width() as usize, image.height() as usize);
    let default_area = req.size_area.unwrap_or(IMAGE_DEFAULT_MP * 1024.0 * 1024.0);
    let area = match input.size {
        SizeSpec::DefaultArea => default_area,
        SizeSpec::Area(area) => area,
        SizeSpec::Max => {
            refmod::ref_short_edge_megapixels(width, height, MAX_IMAGE_SHORT_EDGE) * 1024.0 * 1024.0
        }
    };
    if !area.is_finite() || area <= 0.0 {
        return Err(format!("invalid RefMod size for '{}'", input.path));
    }
    // Mirrors reference geometry.cpp sheet sizing: keep aspect, never upscale,
    // round each side to the nearest 32-pixel multiple (ties to even).
    let scale = (area / (width as f64 * height as f64)).sqrt().min(1.0);
    let side =
        |n: usize| ((n as f64 * scale / 32.0).round_ties_even().max(1.0) as usize * 32).max(32);
    let (target_w, target_h) = (side(width), side(height));
    if target_w > 4096 || target_h > 4096 {
        return Err(format!(
            "image RefMod target {target_w}x{target_h} for '{}' exceeds 4096 pixels",
            input.path
        ));
    }
    let rgb = image
        .resize_exact(target_w as u32, target_h as u32, FilterType::Lanczos3)
        .into_rgb8();
    let clip = Clip::new(target_w, target_h, 1)
        .map_err(|e| format!("image RefMod target {target_w}x{target_h}: {e}"))?;
    let rows = encoder.encode(clip, rgb.as_raw())?;
    let (h_lat, w_lat) = (target_h / 16, target_w / 16);
    if rows.len() != clip.rows() * 96 {
        return Err(format!(
            "video VAE returned {} floats for an image RefMod (expected {})",
            rows.len(),
            clip.rows() * 96
        ));
    }
    let latent = unpatchify_video(&rows, 1, h_lat, w_lat);
    let mut item = base_item(req, input);
    item.kind = Kind::Image;
    item.t = 1;
    item.h = h_lat;
    item.w = w_lat;
    item.latent = latent;
    item.source = "image".into();
    item.source_shape = format!("1x{h_lat}x{w_lat}");
    Ok(item)
}

fn encode_video(
    req: &BuildRequest,
    input: &RefInput,
    encoder: &mut dyn SourceEncoder,
    ffmpeg: &Path,
    ffprobe: Option<&Path>,
) -> std::result::Result<Item, String> {
    let path = Path::new(&input.path);
    if !path.is_file() {
        return Err(format!("ref not found: {}", input.path));
    }
    let probe = video_guide::probe_path(ffmpeg, ffprobe);
    let (src_w, src_h) = video_guide::dimensions(path, &probe).map_err(|e| {
        format!(
            "could not inspect video RefMod source '{}': {e}",
            input.path
        )
    })?;
    let area = match input.size {
        SizeSpec::Area(area) => area,
        SizeSpec::DefaultArea => req.size_area.unwrap_or(video_guide::DEFAULT_AREA),
        SizeSpec::Max => {
            return Err("video RefMod does not support :max; use :Xmp".into());
        }
    };
    let ((feed_w, feed_h), (canvas_w, canvas_h)) =
        video_guide::grids(src_w, src_h, area).map_err(|e| format!("'{}': {e}", input.path))?;
    let mut filter = format!("fps=24,scale={feed_w}:{feed_h}:flags=area");
    if (feed_w, feed_h) != (canvas_w, canvas_h) {
        filter.push_str(&format!(",scale={canvas_w}:{canvas_h}:flags=lanczos"));
    }
    let requested_cap = req.frames.map(refmod::round_up_frames);
    let raw = decode_video_rgb(ffmpeg, path, &filter, requested_cap)?;
    let stride = canvas_w
        .checked_mul(canvas_h)
        .and_then(|n| n.checked_mul(3))
        .ok_or("video RefMod frame size overflow")?;
    if raw.is_empty() || raw.len() % stride != 0 {
        return Err(format!(
            "invalid or incomplete RefMod video decode for '{}'",
            input.path
        ));
    }
    let decoded = raw.len() / stride;
    let effective = clip_frames(decoded)?;
    let mut rgb = raw;
    rgb.truncate(effective * stride);
    let clip = Clip::new(canvas_w, canvas_h, effective).map_err(|e| {
        format!("video RefMod target {canvas_w}x{canvas_h} frames={effective}: {e}")
    })?;
    let rows = encoder.encode(clip, &rgb)?;
    let (t, h_lat, w_lat) = (clip.latent_frames(), canvas_h / 16, canvas_w / 16);
    if rows.len() != clip.rows() * 96 {
        return Err(format!(
            "video VAE returned {} floats for a video RefMod (expected {})",
            rows.len(),
            clip.rows() * 96
        ));
    }
    let latent = unpatchify_video(&rows, t, h_lat, w_lat);
    let mut item = base_item(req, input);
    item.kind = Kind::Video;
    item.t = t;
    item.h = h_lat;
    item.w = w_lat;
    item.latent = latent;
    item.source = "video".into();
    item.source_shape = format!("{t}x{h_lat}x{w_lat}");
    Ok(item)
}

pub(super) fn build_bundle_with(
    req: &BuildRequest,
    out_path: &Path,
    encoder: &mut dyn SourceEncoder,
    ffmpeg: &Path,
    ffprobe: Option<&Path>,
) -> Result<RefModSummary> {
    let started = Instant::now();
    if req.refs.is_empty() {
        return Err("refmod: at least one --ref input is required".into());
    }
    if req.refs.len() > MAX_BUNDLE_MEMBERS {
        return Err("refmod: at most 256 --ref inputs are supported per bundle".into());
    }
    if req.output.is_empty() {
        return Err("refmod: output path or name is empty".into());
    }
    for input in &req.refs {
        if !Path::new(&input.path).is_file() {
            return Err(format!("ref not found: {}", input.path).into());
        }
    }
    let mask = match &req.mask {
        Some(path) => Some(read_mask(path)?),
        None => None,
    };
    let mut items = Vec::with_capacity(req.refs.len());
    let mut total_tokens = 0usize;
    for input in &req.refs {
        let mut item = match input.kind {
            SourceKind::Image => encode_image(req, input, encoder)?,
            SourceKind::Video => encode_video(req, input, encoder, ffmpeg, ffprobe)?,
        };
        if let Some(mask) = &mask {
            refmod::apply_mask(&mut item, &mask.rgb, mask.width, mask.height, 0.0)?;
        }
        if req.refs.len() == 1 && !req.name.is_empty() {
            item.name = req.name.clone();
        }
        total_tokens += item.token_count();
        items.push(item);
    }
    let bundle_name = if req.name.is_empty() {
        out_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string()
    } else {
        req.name.clone()
    };
    refmod::save(out_path, &items, &bundle_name, req.dtype)?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1e3;
    let format_version = if items.len() == 1 { 4 } else { 5 };
    eprintln!(
        "refmod saved {} format=v{} items={} tokens={} dtype={} ms={:.1}",
        out_path.display(),
        format_version,
        items.len(),
        total_tokens,
        dtype_label(req.dtype),
        elapsed_ms
    );
    Ok(RefModSummary {
        path: out_path.to_path_buf(),
        format_version,
        item_count: items.len(),
        token_count: total_tokens,
        dtype: req.dtype,
        elapsed_ms,
    })
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let req = parse(args)?;
    let out_path = refmod::resolve_save_path(&req.output, req.models.as_deref())?;
    for input in &req.refs {
        if !Path::new(&input.path).is_file() {
            return Err(format!("ref not found: {}", input.path).into());
        }
    }
    if let Some(mask) = &req.mask {
        if !Path::new(mask).is_file() {
            return Err(format!("mask not found: {mask}").into());
        }
    }
    validate_runtime_options(args, &req)?;
    let vae_path = prepare_video_vae(args, req.video_vae.as_deref())?;
    let _ = studio::select_device(args)?;
    let st = tela_core::MappedSafeTensors::open(&vae_path)
        .map_err(|e| format!("cannot open video VAE {}: {e}", vae_path.display()))?;
    let encoder = Encoder::load(&st).map_err(|e| format!("video VAE encoder unavailable: {e}"))?;
    let mut backend = VaeEncoder(encoder);
    let ffmpeg = std::env::var_os("TELA_FFMPEG")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("ffmpeg"));
    let ffprobe = std::env::var_os("TELA_FFPROBE")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    build_bundle_with(&req, &out_path, &mut backend, &ffmpeg, ffprobe.as_deref())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;
    use tela_core::model::patchify_video;
    use tela_core::refmod::{ComponentFilter, Kind};
    use tela_core::SafeTensors;

    fn cli(parts: &[&str]) -> Vec<String> {
        let mut out = vec!["tela".to_string(), "refmod".to_string()];
        out.extend(parts.iter().map(|s| (*s).to_owned()));
        out
    }

    fn temp_root(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "tela-refmod-build-{tag}-{}",
            getrandom::u64().unwrap()
        ));
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    fn synth_latent(t: usize, h: usize, w: usize, seed: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(24 * t * h * w);
        for c in 0..24 {
            for k in 0..t {
                for y in 0..h {
                    for x in 0..w {
                        out.push(
                            ((c * 17 + k * 31 + y * 13 + x * 7 + seed * 101) % 97) as f32 / 96.0,
                        );
                    }
                }
            }
        }
        out
    }

    struct FakeEncoder {
        next_seed: usize,
        seen: Rc<RefCell<Vec<(usize, usize, usize, usize)>>>,
    }
    impl FakeEncoder {
        fn new() -> Self {
            Self {
                next_seed: 0,
                seen: Rc::new(RefCell::new(Vec::new())),
            }
        }
    }
    impl SourceEncoder for FakeEncoder {
        fn encode(&mut self, clip: Clip, rgb: &[u8]) -> std::result::Result<Vec<f32>, String> {
            let (w, h) = clip.size();
            let frames = clip.frames();
            self.seen.borrow_mut().push((w, h, frames, rgb.len()));
            let t = clip.latent_frames();
            let (hl, wl) = (h / 16, w / 16);
            let latent = synth_latent(t, hl, wl, self.next_seed);
            self.next_seed += 1;
            Ok(patchify_video(&latent, t, hl, wl))
        }
    }

    fn media_tools() -> (PathBuf, Option<PathBuf>) {
        let ffmpeg = std::env::var_os("TELA_FFMPEG")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("ffmpeg"));
        let ffprobe = std::env::var_os("TELA_FFPROBE")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        (ffmpeg, ffprobe)
    }

    fn make_video(ffmpeg: &Path, path: &Path) {
        let out = Command::new(ffmpeg)
            .args([
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x64:rate=24:duration=3",
                "-frames:v",
                "48",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(path)
            .output()
            .expect("ffmpeg must be available on PATH (or TELA_FFMPEG)");
        assert!(
            out.status.success(),
            "ffmpeg failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn parse_build_accepts_sources_suffixes_aliases_and_presets() -> Result<()> {
        let args = cli(&[
            "--ref",
            "a.png",
            "--ref",
            "b image.png:match",
            "--ref",
            "clip.mp4:0.1mp",
            "--ref",
            "c.png:128x96",
            "--ref",
            "d.png:max",
            "--concept",
            "character",
            "--description",
            "hero shot with spaces",
            "--mask",
            "mask.png",
            "--retention",
            "partially_preserved",
            "--frames",
            "30",
            "--dtype",
            "bf16",
            "--size",
            "0.92mp",
            "--models",
            "/models root",
            "--device",
            "1",
            "-o",
            "hero",
            "--name",
            "custom hero",
        ]);
        let req = parse(&args)?;
        assert_eq!(req.refs.len(), 5);
        assert_eq!(req.refs[0].kind, SourceKind::Image);
        assert_eq!(req.refs[0].size, SizeSpec::DefaultArea);
        assert_eq!(req.refs[1].path, "b image.png");
        assert_eq!(req.refs[1].size, SizeSpec::DefaultArea);
        assert_eq!(req.refs[2].kind, SourceKind::Video);
        assert_eq!(req.refs[2].size, SizeSpec::Area(0.1 * 1024.0 * 1024.0));
        assert_eq!(req.refs[3].size, SizeSpec::Area(128.0 * 96.0));
        assert_eq!(req.refs[4].size, SizeSpec::Max);
        assert_eq!(req.concept_type, "character");
        assert_eq!(req.description, "hero shot with spaces");
        assert_eq!(req.mask.as_deref(), Some("mask.png"));
        assert!((req.retention - 0.7).abs() < 1e-6);
        assert_eq!(req.frames, Some(30));
        assert_eq!(req.dtype, Dtype::BF16);
        assert!((req.size_area.unwrap() - 0.92 * 1024.0 * 1024.0).abs() < 1.0);
        assert_eq!(req.models.as_deref(), Some(Path::new("/models root")));
        assert_eq!(req.device, Some(1));
        assert_eq!(req.output, "hero");
        assert_eq!(req.name, "custom hero");
        // Presets, numeric retention, aliases and frame-zero meaning all.
        assert_eq!(parse_retention("fully_preserved")?, 1.0);
        assert_eq!(parse_retention("partially_preserved")?, 0.7);
        assert_eq!(parse_retention("attribute_transfer")?, 0.4);
        assert_eq!(parse_retention("weak_reference")?, 0.15);
        assert_eq!(parse_retention("0.25")?, 0.25);
        let out = cli(&[
            "--ref",
            "a.png",
            "--ref",
            "clip.mp4:0.1mp",
            "--concept-type",
            "style",
            "--retention",
            "0.25",
            "--frames",
            "0",
            "--dtype",
            "f16",
            "--size",
            "320x240",
            "--output",
            "/out/hero",
        ]);
        let req = parse(&out)?;
        assert_eq!(req.concept_type, "style");
        assert_eq!(req.retention, 0.25);
        assert_eq!(req.frames, None);
        assert_eq!(req.dtype, Dtype::F16);
        assert_eq!(req.size_area, Some(320.0 * 240.0));
        assert_eq!(req.output, "/out/hero");
        assert_eq!(req.name, "");
        let out2 = cli(&["--ref", "a.png", "--out", "name.with.dot", "--dtype", "f32"]);
        let req2 = parse(&out2)?;
        assert_eq!(req2.output, "name.with.dot");
        // Drive prefixes and colons in directories stay part of the path.
        for (value, path, suffix) in [
            (
                r"C:\dir name\ref.png:max",
                r"C:\dir name\ref.png",
                SizeSpec::Max,
            ),
            (
                r"C:\dir name\ref.png",
                r"C:\dir name\ref.png",
                SizeSpec::DefaultArea,
            ),
            (
                "/home/a:b/dir/ref.png:128x96",
                "/home/a:b/dir/ref.png",
                SizeSpec::Area(128.0 * 96.0),
            ),
            (
                r"C:\x\clip.mp4:0.25mp",
                r"C:\x\clip.mp4",
                SizeSpec::Area(0.25 * 1024.0 * 1024.0),
            ),
        ] {
            let req = parse(&cli(&["--ref", value, "-o", "x"]))?;
            assert_eq!(req.refs[0].path, path, "{value}");
            match (suffix, req.refs[0].size) {
                (SizeSpec::Area(a), SizeSpec::Area(b)) => assert!((a - b).abs() < 1e-6),
                (a, b) => assert_eq!(a, b),
            }
        }
        Ok(())
    }

    #[test]
    fn parse_build_rejects_audio_unknown_and_bad_values() {
        for bad in [
            "voice.wav",
            "voice.WAV:0.5mp",
            "voice.mp3",
            "voice.flac",
            "voice.ogg",
            "voice.m4a",
            "voice.opus",
        ] {
            let err = parse(&cli(&["--ref", bad, "-o", "x"]))
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("audio RefMod sources are not supported yet"),
                "{bad}: {err}"
            );
        }
        for bad in [
            vec!["--ref", "a.png", "-o", "x", "--max-seconds", "5"],
            vec!["--ref", "a.png", "-o", "x", "--concept_type", "x"],
            vec!["--ref", "a.png", "-o", "x", "--bogus", "1"],
        ] {
            let err = parse(&cli(&bad)).unwrap_err().to_string();
            assert!(err.contains("unsupported refmod option"), "{bad:?}: {err}");
        }
        for bad in [
            vec!["--ref", "a.png", "-o", "x", "--name", "a", "--name", "b"],
            vec![
                "--ref",
                "a.png",
                "-o",
                "x",
                "--concept",
                "a",
                "--concept-type",
                "b",
            ],
            vec!["--ref", "a.png", "-o", "x", "-o", "y"],
            vec![
                "--ref", "a.png", "-o", "x", "--dtype", "f32", "--dtype", "f16",
            ],
            vec![
                "--ref",
                "a.png",
                "-o",
                "x",
                "--retention",
                "0.5",
                "--retention",
                "0.6",
            ],
        ] {
            let err = parse(&cli(&bad)).unwrap_err().to_string();
            assert!(err.contains("duplicate"), "{bad:?}: {err}");
        }
        for bad in [
            vec!["--ref"],
            vec!["--ref", "--name", "x", "-o", "y"],
            vec!["--ref", "a.png", "--mask"],
            vec!["--ref", "a.png", "-o"],
        ] {
            let err = parse(&cli(&bad)).unwrap_err().to_string();
            assert!(err.contains("missing value"), "{bad:?}: {err}");
        }
        for bad_mask in ["m.png:invert", "m.png:grow=2", "m.png:feather=4"] {
            let err = parse(&cli(&["--ref", "a.png", "-o", "x", "--mask", bad_mask]))
                .unwrap_err()
                .to_string();
            assert!(err.contains("mask modifiers are not supported"), "{err}");
        }
        let err = parse(&cli(&["-o", "x"])).unwrap_err().to_string();
        assert!(err.contains("at least one --ref"), "{err}");
        let err = parse(&cli(&["--ref", "a.png"])).unwrap_err().to_string();
        assert!(err.contains("-o <name|path> is missing"), "{err}");
        let err = parse(&cli(&["--ref", "a.png", "-o", ""]))
            .unwrap_err()
            .to_string();
        assert!(err.contains("empty"), "{err}");
        for (flag, value) in [
            ("--retention", "1.5"),
            ("--retention", "-0.1"),
            ("--retention", "NaN"),
            ("--retention", "bogus"),
            ("--dtype", "f64"),
            ("--dtype", "int8"),
            ("--frames", "4"),
            ("--frames", "-1"),
            ("--frames", "abc"),
            ("--size", "0.5"),
            ("--size", "0x64"),
            ("--size", "0mp"),
            ("--size", "64x"),
            ("--device", "-1"),
            ("--device", "abc"),
        ] {
            let err = parse(&cli(&["--ref", "a.png", "-o", "x", flag, value]))
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("invalid")
                    || err.contains("must be")
                    || err.contains("positive")
                    || err.contains("expected"),
                "{flag} {value}: {err}"
            );
        }
        for bad in [
            "a.png:",
            "a.png:0mp",
            "a.png:0x64",
            "a.png:64x0",
            "a.png:matchx",
            "a.png:foo",
            "a.png:w0-2",
            "a.png:prompt",
            "clip.mp4:match",
            "clip.mp4:max",
            "clip.mp4:128x96",
            "clip.mp4:w0",
            "clip.mp4:prompt",
            "clip.mp4:abc",
        ] {
            let err = parse(&cli(&["--ref", bad, "-o", "x"]))
                .unwrap_err()
                .to_string();
            assert!(!err.is_empty(), "{bad}");
        }
        // At most 256 sources per bundle.
        let mut many = Vec::new();
        for _ in 0..257 {
            many.extend(["--ref".to_string(), "a.png".to_string()]);
        }
        many.extend(["-o".to_string(), "x".to_string()]);
        let args = cli(&many.iter().map(String::as_str).collect::<Vec<_>>());
        let err = parse(&args).unwrap_err().to_string();
        assert!(err.contains("at most 256"), "{err}");
        let mut ok = Vec::new();
        for _ in 0..256 {
            ok.extend(["--ref".to_string(), "a.png".to_string()]);
        }
        ok.extend(["-o".to_string(), "x".to_string()]);
        let args = cli(&ok.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(parse(&args).unwrap().refs.len(), 256);
    }

    #[test]
    fn resolve_output_and_build_v4_image_roundtrip_and_overwrite() -> Result<()> {
        let root = temp_root("v4");
        std::fs::create_dir_all(root.join("refmods"))?;
        let image_path = root.join("source pic.png");
        image::RgbImage::from_pixel(128, 64, image::Rgb([10, 120, 230])).save(&image_path)?;
        let bare = parse(&cli(&[
            "--ref",
            &image_path.to_string_lossy(),
            "--concept",
            "character",
            "--description",
            "hero desc",
            "--retention",
            "0.7",
            "--dtype",
            "f32",
            "--name",
            "hero-name",
            "--models",
            &root.to_string_lossy(),
            "-o",
            "hero",
        ]))?;
        let out = refmod::resolve_save_path(&bare.output, bare.models.as_deref())?;
        assert_eq!(out, root.join("refmods/hero.safetensors"));
        let mut encoder = FakeEncoder::new();
        let tools = media_tools();
        let summary = build_bundle_with(&bare, &out, &mut encoder, &tools.0, tools.1.as_deref())?;
        assert_eq!(summary.path, out);
        assert_eq!(summary.format_version, 4);
        assert_eq!(summary.item_count, 1);
        assert_eq!(summary.token_count, 1 * 2 * 4);
        assert_eq!(summary.dtype, Dtype::F32);
        assert_eq!(
            encoder.seen.borrow().as_slice(),
            &[(128, 64, 1, 128 * 64 * 3)]
        );
        assert!(out.is_file());
        let items =
            refmod::load(&out, ComponentFilter::All).map_err(Box::<dyn std::error::Error>::from)?;
        assert_eq!(items.len(), 1);
        let item = &items[0];
        assert_eq!(item.kind, Kind::Image);
        assert_eq!((item.t, item.h, item.w), (1, 4, 8));
        assert_eq!(item.latent, synth_latent(1, 4, 8, 0));
        assert_eq!(item.name, "hero-name");
        assert_eq!(item.mode, "encode");
        assert_eq!(item.source, "image");
        assert_eq!(item.source_shape, "1x4x8");
        assert_eq!(item.description, "hero desc");
        assert_eq!(item.concept_type, "character");
        assert!((item.retention - 0.7).abs() < 1e-6);
        let st = SafeTensors::open(&out)?;
        let header = st.metadata()?.expect("metadata");
        let meta: serde_json::Value =
            serde_json::from_str(header["refmod_meta"].as_str().expect("refmod_meta"))?;
        assert_eq!(meta["_format_version"], 4);
        assert_eq!(meta["name"], "hero-name");
        assert_eq!(meta["kind"], "image");
        assert_eq!(meta["latent_t"], 1);
        assert_eq!(meta["latent_h"], 4);
        assert_eq!(meta["latent_w"], 8);
        assert_eq!(meta["mode"], "encode");
        assert_eq!(meta["source"], "image");
        assert_eq!(meta["source_shape"], "1x4x8");
        assert_eq!(meta["concept_type"], "character");
        assert_eq!(meta["description"], "hero desc");
        assert_eq!(meta["sample_rate"], 32000);
        let cfg: serde_json::Value =
            serde_json::from_str(meta["refmod_config"].as_str().expect("config string"))?;
        assert!((cfg["retention"].as_f64().unwrap() - 0.7).abs() < 1e-6);
        let latent = st.meta("latent")?;
        assert_eq!(latent.dtype, Dtype::F32);
        assert_eq!(latent.shape, vec![1, 24, 1, 4, 8]);
        // Explicit paths keep their name; a missing extension gets .safetensors.
        let explicit = root.join("out/custom");
        let resolved = refmod::resolve_save_path(&explicit.to_string_lossy(), None)?;
        assert_eq!(resolved, root.join("out/custom.safetensors"));
        let direct = root.join("out/custom.bin");
        assert_eq!(
            refmod::resolve_save_path(&direct.to_string_lossy(), None)?,
            direct
        );
        // Rebuilding the same path atomically replaces the previous file.
        let second_img = root.join("second.png");
        image::RgbImage::from_pixel(64, 64, image::Rgb([200, 20, 20])).save(&second_img)?;
        let bare2 = parse(&cli(&[
            "--ref",
            &second_img.to_string_lossy(),
            "--dtype",
            "bf16",
            "-o",
            &explicit.to_string_lossy(),
        ]))?;
        let out2 = refmod::resolve_save_path(&bare2.output, None)?;
        let mut encoder2 = FakeEncoder::new();
        let s2 = build_bundle_with(&bare2, &out2, &mut encoder2, &tools.0, tools.1.as_deref())?;
        assert_eq!(s2.format_version, 4);
        assert_eq!(s2.dtype, Dtype::BF16);
        let items2 = refmod::load(&out2, ComponentFilter::All)
            .map_err(Box::<dyn std::error::Error>::from)?;
        assert_eq!(items2.len(), 1);
        assert_eq!((items2[0].t, items2[0].h, items2[0].w), (1, 4, 4));
        assert_eq!(items2[0].name, "second");
        let st2 = SafeTensors::open(&out2)?;
        assert_eq!(st2.meta("latent")?.dtype, Dtype::BF16);
        let meta2: serde_json::Value = serde_json::from_str(
            st2.metadata()?.unwrap()["refmod_meta"]
                .as_str()
                .expect("refmod_meta"),
        )?;
        assert!(meta2.get("refmod_config").is_none(), "{meta2}");
        // Overwrite the same path again with a two-item v5 bundle.
        let bare3 = parse(&cli(&[
            "--ref",
            &image_path.to_string_lossy(),
            "--ref",
            &second_img.to_string_lossy(),
            "-o",
            &explicit.to_string_lossy(),
        ]))?;
        let mut encoder3 = FakeEncoder::new();
        let s3 = build_bundle_with(&bare3, &out2, &mut encoder3, &tools.0, tools.1.as_deref())?;
        assert_eq!(s3.format_version, 5);
        assert_eq!(s3.item_count, 2);
        let items3 = refmod::load(&out2, ComponentFilter::All)
            .map_err(Box::<dyn std::error::Error>::from)?;
        assert_eq!(items3.len(), 2);
        let st3 = SafeTensors::open(&out2)?;
        let header = st3.metadata()?.unwrap();
        let bundle: serde_json::Value =
            serde_json::from_str(header["refmod_meta"].as_str().expect("refmod_meta"))?;
        assert_eq!(bundle["_format_version"], 5);
        assert_eq!(bundle["kind"], "bundle");
        assert_eq!(bundle["name"], "custom");
        assert_eq!(bundle["members"].as_array().unwrap().len(), 2);
        assert_eq!(bundle["members"][0]["name"], "source pic");
        assert_eq!(bundle["members"][1]["name"], "second");
        assert_eq!(st3.meta("ref_0")?.shape, vec![1, 24, 1, 4, 8]);
        assert_eq!(st3.meta("ref_1")?.shape, vec![1, 24, 1, 4, 4]);
        let leftovers: Vec<_> = std::fs::read_dir(root.join("out"))?
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftovers.is_empty());
        // Bundle name override with --name on a two-item bundle.
        let named = parse(&cli(&[
            "--ref",
            &image_path.to_string_lossy(),
            "--ref",
            &second_img.to_string_lossy(),
            "--name",
            "my bundle",
            "-o",
            &root.join("out/named").to_string_lossy(),
        ]))?;
        let out_named = refmod::resolve_save_path(&named.output, None)?;
        let mut encoder4 = FakeEncoder::new();
        let s4 = build_bundle_with(
            &named,
            &out_named,
            &mut encoder4,
            &tools.0,
            tools.1.as_deref(),
        )?;
        assert_eq!(s4.format_version, 5);
        let st4 = SafeTensors::open(&out_named)?;
        let bundle4: serde_json::Value =
            serde_json::from_str(st4.metadata()?.unwrap()["refmod_meta"].as_str().unwrap())?;
        assert_eq!(bundle4["name"], "my bundle");
        assert_eq!(bundle4["members"][0]["name"], "source pic");
        // v5 f16 tensors keep the declared dtype and roundtrip approximate values.
        let f16req = parse(&cli(&[
            "--ref",
            &image_path.to_string_lossy(),
            "--ref",
            &second_img.to_string_lossy(),
            "--dtype",
            "f16",
            "--name",
            "quarter",
            "-o",
            &root.join("out/f16").to_string_lossy(),
        ]))?;
        let out_f16 = refmod::resolve_save_path(&f16req.output, None)?;
        let mut encoder5 = FakeEncoder::new();
        let s5 = build_bundle_with(
            &f16req,
            &out_f16,
            &mut encoder5,
            &tools.0,
            tools.1.as_deref(),
        )?;
        assert_eq!(s5.format_version, 5);
        assert_eq!(s5.token_count, 8 + 4);
        assert_eq!(s5.dtype, Dtype::F16);
        let st5 = SafeTensors::open(&out_f16)?;
        assert_eq!(st5.meta("ref_0")?.dtype, Dtype::F16);
        assert_eq!(st5.meta("ref_1")?.dtype, Dtype::F16);
        let loaded5 = refmod::load(&out_f16, ComponentFilter::All)
            .map_err(Box::<dyn std::error::Error>::from)?;
        assert_eq!(loaded5.len(), 2);
        for (i, item) in loaded5.iter().enumerate() {
            let expected = synth_latent(item.t, item.h, item.w, i);
            assert_eq!(item.latent.len(), expected.len());
            for (a, b) in item.latent.iter().zip(&expected) {
                assert!((a - b).abs() < 0.002, "{a} vs {b}");
            }
        }
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn build_applies_rgb_luma_mask_and_rejects_bad_sources() -> Result<()> {
        let root = temp_root("mask");
        let image_path = root.join("ref.png");
        image::RgbImage::from_pixel(64, 64, image::Rgb([255, 255, 255])).save(&image_path)?;
        let black_mask = root.join("black.png");
        image::RgbImage::from_pixel(64, 64, image::Rgb([0, 0, 0])).save(&black_mask)?;
        let white_mask = root.join("white.png");
        image::RgbImage::from_pixel(64, 64, image::Rgb([255, 255, 255])).save(&white_mask)?;
        let tools = media_tools();
        let original = synth_latent(1, 4, 4, 0);
        let blurred = refmod::blur_visual(&original, 1, 4, 4, 8)
            .map_err(Box::<dyn std::error::Error>::from)?;
        assert_ne!(original, blurred);
        for (mask, expected) in [(&black_mask, &blurred), (&white_mask, &original)] {
            let req = parse(&cli(&[
                "--ref",
                &image_path.to_string_lossy(),
                "--mask",
                &mask.to_string_lossy(),
                "-o",
                &root
                    .join(format!(
                        "{}.safetensors",
                        mask.file_stem().unwrap().to_string_lossy()
                    ))
                    .to_string_lossy(),
            ]))?;
            let out = refmod::resolve_save_path(&req.output, None)?;
            let mut encoder = FakeEncoder::new();
            build_bundle_with(&req, &out, &mut encoder, &tools.0, tools.1.as_deref())?;
            let loaded = refmod::load(&out, ComponentFilter::All)
                .map_err(Box::<dyn std::error::Error>::from)?;
            assert_eq!(&loaded[0].latent, expected);
        }
        // Missing files, missing masks and missing output directory are readable.
        let missing = parse(&cli(&[
            "--ref",
            &root.join("nope.png").to_string_lossy(),
            "-o",
            &root.join("x").to_string_lossy(),
        ]))?;
        let mut encoder = FakeEncoder::new();
        let err = build_bundle_with(
            &missing,
            &root.join("x.safetensors"),
            &mut encoder,
            &tools.0,
            tools.1.as_deref(),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("ref not found"), "{err}");
        let bad_mask = parse(&cli(&[
            "--ref",
            &image_path.to_string_lossy(),
            "--mask",
            &root.join("missing mask.png").to_string_lossy(),
            "-o",
            &root.join("y").to_string_lossy(),
        ]))?;
        let err = build_bundle_with(
            &bad_mask,
            &root.join("y.safetensors"),
            &mut encoder,
            &tools.0,
            tools.1.as_deref(),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("mask not found"), "{err}");
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn build_real_ffmpeg_video_source_honors_cap_geometry_and_v5_metadata() -> Result<()> {
        let root = temp_root("video");
        let tools = media_tools();
        let clip = root.join("clip with space.mp4");
        make_video(&tools.0, &clip);
        // With --frames 6 the cap rounds up to 22 decoded frames (5+17k).
        let req = parse(&cli(&[
            "--ref",
            &format!("{}:0.01mp", clip.to_string_lossy()),
            "--frames",
            "6",
            "--name",
            "video hero",
            "-o",
            &root.join("video_cap").to_string_lossy(),
        ]))?;
        let out = refmod::resolve_save_path(&req.output, None)?;
        let mut encoder = FakeEncoder::new();
        let summary = build_bundle_with(&req, &out, &mut encoder, &tools.0, tools.1.as_deref())?;
        assert_eq!(summary.format_version, 4);
        assert_eq!(summary.item_count, 1);
        let expected_t = 7; // 22 frames -> 2 groups -> 2*5-3 latent frames
        let expected_tokens = expected_t * 3 * 3;
        assert_eq!(summary.token_count, expected_tokens);
        assert_eq!(
            encoder.seen.borrow().as_slice(),
            &[(96, 96, 22, 96 * 96 * 3 * 22)]
        );
        let items =
            refmod::load(&out, ComponentFilter::All).map_err(Box::<dyn std::error::Error>::from)?;
        assert_eq!(items.len(), 1);
        let item = &items[0];
        assert_eq!(item.kind, Kind::Video);
        assert_eq!((item.t, item.h, item.w), (7, 6, 6));
        assert_eq!(item.source, "video");
        assert_eq!(item.source_shape, "7x6x6");
        assert_eq!(item.name, "video hero");
        assert_eq!(item.latent, synth_latent(7, 6, 6, 0));
        let bytes = std::fs::metadata(&out)?.len();
        let expected_floats = 24 * 7 * 6 * 6;
        assert!(bytes >= expected_floats as u64 * 4);
        // Without --frames, 48 decoded frames align down to 39 (5+17*2).
        let req2 = parse(&cli(&[
            "--ref",
            &format!("{}:0.01mp", clip.to_string_lossy()),
            "-o",
            &root.join("video_all").to_string_lossy(),
        ]))?;
        let out2 = refmod::resolve_save_path(&req2.output, None)?;
        let mut encoder2 = FakeEncoder::new();
        let summary2 =
            build_bundle_with(&req2, &out2, &mut encoder2, &tools.0, tools.1.as_deref())?;
        assert_eq!(summary2.format_version, 4);
        let expected_t2 = 12; // 39 frames -> 3 groups -> 12 latent frames
        assert_eq!(summary2.token_count, expected_t2 * 3 * 3);
        assert_eq!(
            encoder2.seen.borrow().as_slice(),
            &[(96, 96, 39, 96 * 96 * 3 * 39)]
        );
        let items2 = refmod::load(&out2, ComponentFilter::All)
            .map_err(Box::<dyn std::error::Error>::from)?;
        assert_eq!((items2[0].t, items2[0].h, items2[0].w), (12, 6, 6));
        assert_eq!(items2[0].source_shape, "12x6x6");
        assert_eq!(items2[0].latent, synth_latent(12, 6, 6, 0));
        // A video and image together produce a v5 bundle with correct item order.
        let image_path = root.join("still.png");
        image::RgbImage::from_pixel(64, 64, image::Rgb([50, 100, 150])).save(&image_path)?;
        let req3 = parse(&cli(&[
            "--ref",
            &image_path.to_string_lossy(),
            "--ref",
            &format!("{}:0.01mp", clip.to_string_lossy()),
            "--frames",
            "5",
            "-o",
            &root.join("mixed").to_string_lossy(),
        ]))?;
        let out3 = refmod::resolve_save_path(&req3.output, None)?;
        let mut encoder3 = FakeEncoder::new();
        let summary3 =
            build_bundle_with(&req3, &out3, &mut encoder3, &tools.0, tools.1.as_deref())?;
        assert_eq!(summary3.format_version, 5);
        assert_eq!(summary3.item_count, 2);
        assert_eq!(summary3.token_count, 4 + 2 * 3 * 3);
        let items3 = refmod::load(&out3, ComponentFilter::All)
            .map_err(Box::<dyn std::error::Error>::from)?;
        assert_eq!(items3[0].kind, Kind::Image);
        assert_eq!(items3[0].source_shape, "1x4x4");
        assert_eq!(items3[1].kind, Kind::Video);
        assert_eq!((items3[1].t, items3[1].h, items3[1].w), (2, 6, 6));
        assert_eq!(items3[1].source_shape, "2x6x6");
        // Bad video source gets a readable inspect/decode error.
        let broken = root.join("broken.mp4");
        std::fs::write(&broken, b"not a video")?;
        let bad = parse(&cli(&[
            "--ref",
            &broken.to_string_lossy(),
            "-o",
            &root.join("bad").to_string_lossy(),
        ]))?;
        let mut encoder4 = FakeEncoder::new();
        let err = build_bundle_with(
            &bad,
            &root.join("bad.safetensors"),
            &mut encoder4,
            &tools.0,
            tools.1.as_deref(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("could not inspect video RefMod source"),
            "{err}"
        );
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn parse_accepts_studio_build_refmod_argv_and_compat_options() -> Result<()> {
        // Mirrors the argv Studio `_worker_build_refmod` constructs at
        // baseline 7577978 (device/models/text encoder/quant/VAEs/budgets/
        // qkv-chunk/preload-codecs/spill-dir plus the RefMod build flags).
        let argv = cli(&[
            "--device",
            "0",
            "--models",
            "/models root",
            "--text-encoder",
            "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            "--quant",
            "text=int8",
            "--video-vae",
            "minimax_h3_video_vae_int8_convrot.safetensors",
            "--audio-vae",
            "minimax_h3_audio_vae_fp32.safetensors",
            "--vram-budget",
            "6gb",
            "--qkv-chunk",
            "auto",
            "--preload-codecs",
            "off",
            "--ram-budget",
            "8gb",
            "--spill-dir",
            "/spill dir",
            "--ref",
            "/media/hero.png:1mp",
            "--mask",
            "/media/mask.png",
            "--concept",
            "character",
            "--description",
            "hero shot",
            "--retention",
            "partially_preserved",
            "--dtype",
            "bf16",
            "--name",
            "hero",
            "-o",
            "hero",
        ]);
        let req = parse(&argv)?;
        assert_eq!(req.device, Some(0));
        assert_eq!(req.models.as_deref(), Some(Path::new("/models root")));
        assert_eq!(
            req.text_encoder.as_deref(),
            Some("qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
        );
        assert_eq!(req.quant, vec![("text".to_string(), "int8".to_string())]);
        assert_eq!(
            req.video_vae.as_deref(),
            Some("minimax_h3_video_vae_int8_convrot.safetensors")
        );
        assert_eq!(
            req.audio_vae.as_deref(),
            Some("minimax_h3_audio_vae_fp32.safetensors")
        );
        assert_eq!(req.vram_budget_bytes, Some(6u64 << 30));
        assert_eq!(req.ram_budget_bytes, Some(8u64 << 30));
        assert_eq!(req.spill_dir.as_deref(), Some(Path::new("/spill dir")));
        assert_eq!(req.qkv_chunk, Some(-1));
        assert_eq!(req.preload_codecs, Some(false));
        assert_eq!(req.name, "hero");
        assert_eq!(req.output, "hero");

        // Low-VRAM 4600mb cap, MB RAM budget, repeated --quant values and
        // explicit/path-shaped Studio specs all parse.
        let req = parse(&cli(&[
            "--models",
            "/models",
            "--text-encoder",
            "/models/text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors",
            "--quant",
            "text=int4",
            "--quant",
            "attn=bf16",
            "--quant",
            "dit=int8",
            "--quant",
            "vae-video-dec=int8",
            "--quant",
            "vae-video-enc=fp16",
            "--quant",
            "attn-dense=f16",
            "--quant",
            "attn-sparse=fp8",
            "--video-vae",
            "/models/vae/minimax_h3_video_vae_int8_convrot.safetensors",
            "--audio-vae",
            "/models/vae/audio.safetensors",
            "--vram-budget",
            "4600mb",
            "--ram-budget",
            "8500mb",
            "--qkv-chunk",
            "128",
            "--preload-codecs",
            "auto",
            "--ref",
            "a.png",
            "-o",
            "x",
        ]))?;
        assert_eq!(req.quant.len(), 7);
        assert_eq!(req.quant[0], ("text".to_string(), "int4".to_string()));
        assert_eq!(req.vram_budget_bytes, Some(4600u64 << 20));
        assert_eq!(req.ram_budget_bytes, Some(8500u64 << 20));
        assert_eq!(req.qkv_chunk, Some(128));
        assert_eq!(req.preload_codecs, Some(false));

        for (flag, value, expected) in [
            ("--vram-budget", "auto", Some(0u64)),
            ("--vram-budget", "OFF", Some(0u64)),
            ("--vram-budget", "7GB", Some(7u64 << 30)),
            ("--vram-budget", "7230mb", Some(7230u64 << 20)),
            ("--ram-budget", "auto", Some(0u64)),
            ("--ram-budget", "12gb", Some(12u64 << 30)),
            ("--ram-budget", "4600mb", Some(4600u64 << 20)),
        ] {
            let req = parse(&cli(&["--ref", "a.png", "-o", "x", flag, value]))?;
            let got = if flag == "--vram-budget" {
                req.vram_budget_bytes
            } else {
                req.ram_budget_bytes
            };
            assert_eq!(got, expected, "{flag} {value}");
        }
        for q in [
            "text=auto",
            "text=w4a8",
            "text=w4a16",
            "text=nvfp4",
            "text=nvfp4a8",
            "text=bf16",
            "dit=bf16",
            "vae-video-dec=int4",
            "attn=fp4",
            "attn=fp8",
            "attn=int8",
        ] {
            assert!(
                parse(&cli(&["--ref", "a.png", "-o", "x", "--quant", q])).is_ok(),
                "{q}"
            );
        }
        for (flag, bad) in [
            ("--vram-budget", "12tb"),
            ("--vram-budget", "abc"),
            ("--vram-budget", "0gb"),
            ("--vram-budget", "-1gb"),
            ("--vram-budget", "gb"),
            ("--vram-budget", "NaNmb"),
            ("--ram-budget", "12tb"),
            ("--ram-budget", "abc"),
            ("--qkv-chunk", "48"),
            ("--qkv-chunk", "abc"),
            ("--qkv-chunk", "-64"),
            ("--preload-codecs", "maybe"),
            ("--quant", "text=int8=extra"),
            ("--quant", "text="),
            ("--quant", "=int8"),
            ("--quant", "text"),
            ("--quant", "bogus=int8"),
            ("--quant", "text=banana"),
            ("--quant", "attn=banana"),
            ("--quant", "dit=banana"),
            ("--quant", "vae-video-dec=banana"),
        ] {
            let err = parse(&cli(&["--ref", "a.png", "-o", "x", flag, bad]))
                .unwrap_err()
                .to_string();
            assert!(err.contains("invalid"), "{flag} {bad}: {err}");
        }
        for bad in [
            vec!["--ref", "a.png", "-o", "x", "--video-vae-decode", "x"],
            vec!["--ref", "a.png", "-o", "x", "--max-seconds", "5"],
            vec!["--ref", "a.png", "-o", "x", "--bogus", "1"],
        ] {
            let err = parse(&cli(&bad)).unwrap_err().to_string();
            assert!(err.contains("unsupported refmod option"), "{bad:?}: {err}");
        }
        for bad in [
            vec!["--ref", "a.png", "-o", "x", "--text-encoder", ""],
            vec!["--ref", "a.png", "-o", "x", "--video-vae", ""],
            vec!["--ref", "a.png", "-o", "x", "--audio-vae", ""],
            vec!["--ref", "a.png", "-o", "x", "--spill-dir", ""],
        ] {
            let err = parse(&cli(&bad)).unwrap_err().to_string();
            assert!(err.contains("empty"), "{bad:?}: {err}");
        }
        // Scalar compat flags reject duplicates; repeated --quant is allowed.
        let err = parse(&cli(&[
            "--ref",
            "a.png",
            "-o",
            "x",
            "--video-vae",
            "a.safetensors",
            "--video-vae",
            "b.safetensors",
        ]))
        .unwrap_err()
        .to_string();
        assert!(err.contains("duplicate"), "{err}");
        // Legacy invocation without the Studio compatibility keys still works.
        let legacy = parse(&cli(&[
            "--ref",
            "a.png:match",
            "--concept",
            "generic",
            "--description",
            "old call",
            "--mask",
            "m.png",
            "--retention",
            "0.5",
            "--frames",
            "24",
            "--dtype",
            "f16",
            "--size",
            "0.5mp",
            "--models",
            "/models",
            "--device",
            "1",
            "--name",
            "legacy",
            "-o",
            "legacy",
        ]))?;
        assert_eq!(legacy.name, "legacy");
        assert_eq!(legacy.output, "legacy");
        assert!(legacy.video_vae.is_none());
        assert!(legacy.quant.is_empty());
        assert!(legacy.vram_budget_bytes.is_none());
        Ok(())
    }

    #[test]
    fn video_vae_override_resolves_models_roots_direct_paths_and_errors() -> Result<()> {
        let root = temp_root("vae-override");
        std::fs::create_dir_all(root.join("vae"))?;
        let default_vae = root.join("vae").join(DEFAULT_VIDEO_VAE);
        let custom = root.join("vae").join("custom_vae.safetensors");
        let root_only = root.join("root_only_vae.safetensors");
        for path in [&default_vae, &custom, &root_only] {
            std::fs::write(path, b"dummy")?;
        }
        let outside = temp_root("vae-outside");
        let abs = outside.join("abs vae.safetensors");
        std::fs::write(&abs, b"dummy")?;
        let args = cli(&[
            "--models",
            root.to_str().unwrap(),
            "--ref",
            "a.png",
            "-o",
            "x",
        ]);
        // Without --video-vae the first-version default resolution is unchanged.
        assert_eq!(select_video_vae_path(&args, None)?, default_vae);
        assert_eq!(prepare_video_vae(&args, None)?, default_vae);
        // An explicit bare filename overrides the default under <models>/vae.
        assert_eq!(
            select_video_vae_path(&args, Some("custom_vae.safetensors"))?,
            custom
        );
        assert_eq!(
            prepare_video_vae(&args, Some("custom_vae.safetensors"))?,
            custom
        );
        // Explicit absolute paths bypass model root search and are used verbatim.
        assert_eq!(prepare_video_vae(&args, Some(&abs.to_string_lossy()))?, abs);
        // Relative paths with a parent component also bypass root search.
        assert_eq!(
            select_video_vae_path(&args, Some("some/sub/custom.safetensors"))?,
            PathBuf::from("some/sub/custom.safetensors")
        );
        // Bare names only search <root>/vae (reference resolve_model folder="vae").
        let err = select_video_vae_path(&args, Some("root_only_vae.safetensors")).unwrap_err();
        assert!(
            err.contains("--video-vae")
                && err.contains("not found")
                && err.contains(
                    &root
                        .join("vae")
                        .join("root_only_vae.safetensors")
                        .display()
                        .to_string()
                ),
            "{err}"
        );
        // A wrong/missing explicit file yields a readable error before GPU work.
        let missing = outside.join("missing.safetensors");
        let err = prepare_video_vae(&args, Some(&missing.to_string_lossy())).unwrap_err();
        assert!(
            err.contains("not found") && err.contains("missing.safetensors"),
            "{err}"
        );
        let err = prepare_video_vae(&args, Some(&outside.to_string_lossy())).unwrap_err();
        assert!(err.contains("not found"), "{err}");
        validate_video_vae_file(&custom)?;
        std::fs::remove_dir_all(root)?;
        std::fs::remove_dir_all(outside)?;
        Ok(())
    }

    #[test]
    fn compat_text_encoder_audio_vae_spill_dir_validation() -> Result<()> {
        let root = temp_root("compat-validate");
        std::fs::create_dir_all(root.join("text_encoders"))?;
        let te = root.join("text_encoders").join("qwen.safetensors");
        let abs_te = root.join("abs te.safetensors");
        std::fs::write(&te, b"dummy")?;
        std::fs::write(&abs_te, b"dummy")?;
        let base = cli(&[
            "--models",
            root.to_str().unwrap(),
            "--ref",
            "a.png",
            "-o",
            "x",
        ]);
        // Bare --text-encoder resolves under <models>/text_encoders and is
        // validated as a readable file without being loaded.
        let mut argv = base.clone();
        argv.extend(["--text-encoder".into(), "qwen.safetensors".into()]);
        let req = parse(&argv)?;
        validate_runtime_options(&base, &req)?;
        assert_eq!(req.text_encoder.as_deref(), Some("qwen.safetensors"));
        // Explicit absolute --text-encoder path.
        let mut argv = base.clone();
        argv.extend([
            "--text-encoder".into(),
            abs_te.to_string_lossy().into_owned(),
        ]);
        let req = parse(&argv)?;
        validate_runtime_options(&base, &req)?;
        // Missing --text-encoder is a readable error.
        let mut argv = base.clone();
        argv.extend(["--text-encoder".into(), "missing.safetensors".into()]);
        let req = parse(&argv)?;
        let err = validate_runtime_options(&base, &req).unwrap_err();
        assert!(
            err.contains("--text-encoder") && err.contains("not found"),
            "{err}"
        );
        // --audio-vae is accepted and ignored even when the path does not exist
        // (audio RefMods are not supported in the first version).
        let mut argv = base.clone();
        argv.extend([
            "--audio-vae".into(),
            "/missing/audio_vae.safetensors".into(),
        ]);
        let req = parse(&argv)?;
        validate_runtime_options(&base, &req)?;
        // --spill-dir accepts directories and missing directories, rejects a file.
        let spill_file = root.join("spill file");
        std::fs::write(&spill_file, b"x")?;
        let mut argv = base.clone();
        argv.extend([
            "--spill-dir".into(),
            spill_file.to_string_lossy().into_owned(),
        ]);
        let req = parse(&argv)?;
        let err = validate_runtime_options(&base, &req).unwrap_err();
        assert!(err.contains("--spill-dir"), "{err}");
        let mut argv = base.clone();
        argv.extend([
            "--spill-dir".into(),
            root.join("spill dir").to_string_lossy().into_owned(),
        ]);
        let req = parse(&argv)?;
        validate_runtime_options(&base, &req)?;
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
}
