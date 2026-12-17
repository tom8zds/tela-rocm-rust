//! Pure model/VAE discovery for RelayVSR standalone upscaling.

use super::config::{RelayOptions, DEFAULT_KEYFRAME_INTERVAL};
use std::path::{Path, PathBuf};

pub const DEFAULT_DIT_INT8: &str = "relayvsr_x2_lightx2v_int8_convrot.safetensors";
pub const DEFAULT_DIT_BF16: &str = "relayvsr_x2_lightx2v_bf16.safetensors";
pub const DEFAULT_DIT_FP16: &str = "relayvsr_x2_lightx2v_fp16.safetensors";
pub const DEFAULT_VAE_X2: &str = "relayvsr_flash_vae_x2_fp32.safetensors";

/// Roots from explicit `--models` or `TELA_MODELS` / `COMFYUI_MODELS`.
pub fn model_search_roots(explicit: Option<&Path>) -> Vec<PathBuf> {
    if let Some(dir) = explicit.filter(|p| !p.as_os_str().is_empty()) {
        return vec![dir.to_path_buf()];
    }
    let mut dirs = Vec::new();
    for var in ["TELA_MODELS", "COMFYUI_MODELS"] {
        if let Some(value) = std::env::var_os(var).filter(|v| !v.is_empty() && v != "off") {
            for path in std::env::split_paths(&value) {
                if !path.as_os_str().is_empty() && !dirs.contains(&path) {
                    dirs.push(path);
                }
            }
        }
    }
    dirs
}

pub fn is_bare_filename(spec: &str) -> bool {
    let p = Path::new(spec);
    !spec.is_empty()
        && !p.is_absolute()
        && p.parent()
            .is_none_or(|parent| parent.as_os_str().is_empty())
        && spec != "."
        && spec != ".."
        && !spec.contains('/')
        && !spec.contains('\\')
        && !(spec.len() >= 2 && spec.as_bytes()[1] == b':')
}

fn find_matching(
    roots: &[PathBuf],
    folders: &[&str],
    preferred: &[String],
    substr_a: &str,
    substr_b: &str,
    exclude_a: &str,
    exclude_b: &str,
) -> Option<PathBuf> {
    for name in preferred {
        for root in roots {
            for folder in folders {
                let cand = if *folder == "." {
                    root.join(name)
                } else {
                    root.join(folder).join(name)
                };
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    let mut hits = Vec::new();
    for root in roots {
        for folder in folders {
            let dir = if *folder == "." {
                root.clone()
            } else {
                root.join(folder)
            };
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                let low = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                if !low.ends_with(".safetensors") {
                    continue;
                }
                if !substr_a.is_empty() && !low.contains(substr_a) {
                    continue;
                }
                if !substr_b.is_empty() && !low.contains(substr_b) {
                    continue;
                }
                if !exclude_a.is_empty() && low.contains(exclude_a) {
                    continue;
                }
                if !exclude_b.is_empty() && low.contains(exclude_b) {
                    continue;
                }
                hits.push(path);
            }
        }
    }
    hits.sort();
    hits.into_iter().next()
}

/// Resolve the DiT checkpoint for a parsed upscaler spec.
pub fn resolve_checkpoint(opts: &RelayOptions, roots: &[PathBuf]) -> Result<PathBuf, String> {
    let spec = opts.checkpoint.trim();
    if spec.is_empty() {
        return Err("upscaler: checkpoint is empty".into());
    }
    if !is_bare_filename(spec) {
        let p = PathBuf::from(spec);
        if p.is_file() {
            return Ok(p);
        }
        return Err(format!("upscaler checkpoint not found: {}", p.display()));
    }
    for root in roots {
        for folder in ["diffusion_models", "upscale_models"] {
            let cand = root.join(folder).join(spec);
            if cand.is_file() {
                return Ok(cand);
            }
            if !spec.to_ascii_lowercase().ends_with(".safetensors") {
                let with_ext = root.join(folder).join(format!("{spec}.safetensors"));
                if with_ext.is_file() {
                    return Ok(with_ext);
                }
            }
        }
    }
    let low = spec.to_ascii_lowercase();
    match low.as_str() {
        "relayvsr" | "relayvsr-x2" | "relayvsr_x2" => {
            let preferred: Vec<String> = [DEFAULT_DIT_INT8, DEFAULT_DIT_BF16, DEFAULT_DIT_FP16]
                .iter()
                .map(|s| s.to_string())
                .collect();
            let folders = ["diffusion_models", "upscale_models"];
            if let Some(path) = find_matching(
                roots, &folders, &preferred, "relayvsr", "x2", "vae", "flash",
            ) {
                return Ok(path);
            }
            if let Some(path) =
                find_matching(roots, &folders, &preferred, "relayvsr", "", "vae", "flash")
            {
                return Ok(path);
            }
        }
        "relayvsr-x4" | "relayvsr_x4" => {
            let preferred: Vec<String> = [
                "relayvsr_x4_lightx2v_int8_convrot.safetensors",
                "relayvsr_x4_lightx2v_bf16.safetensors",
                "relayvsr_x4_lightx2v_fp16.safetensors",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect();
            let folders = ["diffusion_models", "upscale_models"];
            if let Some(path) = find_matching(
                roots, &folders, &preferred, "relayvsr", "x4", "vae", "flash",
            ) {
                return Ok(path);
            }
        }
        _ => {
            // Bare explicit filename not found under roots.
            return Err(format!(
                "upscaler checkpoint '{spec}' not found under {} (set --models or TELA_MODELS)",
                if roots.is_empty() {
                    "no model roots".to_string()
                } else {
                    roots
                        .iter()
                        .map(|p| p.display().to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                }
            ));
        }
    }
    Err(format!(
        "relayvsr checkpoint for '{spec}' not found under {} (expected {DEFAULT_DIT_INT8} / {DEFAULT_DIT_BF16})",
        if roots.is_empty() {
            "no model roots".to_string()
        } else {
            roots
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        }
    ))
}

/// Resolve Flash VAE path, matching reference search order.
pub fn resolve_vae(
    opts: &RelayOptions,
    checkpoint: &Path,
    roots: &[PathBuf],
    explicit_override: Option<&Path>,
) -> Result<PathBuf, String> {
    if let Some(path) = explicit_override {
        let bare = path.to_str().filter(|s| is_bare_filename(s));
        return require_vae_path(path, roots, bare);
    }
    if let Some(spec) = opts.vae.as_deref() {
        if !is_bare_filename(spec) {
            let p = PathBuf::from(spec);
            return if p.is_file() {
                Ok(p)
            } else {
                Err(format!(
                    "relayvsr: Flash VAE file not found: {}",
                    p.display()
                ))
            };
        }
        return require_vae_path(Path::new(spec), roots, Some(spec));
    }
    let upscale_factor = if matches!(opts.scale, Some(4)) { 4 } else { 2 };
    resolve_vae_auto(upscale_factor, checkpoint, roots)
}

fn require_vae_path(path: &Path, roots: &[PathBuf], bare: Option<&str>) -> Result<PathBuf, String> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if let Some(name) = bare.filter(|s| is_bare_filename(s)) {
        for root in roots {
            for folder in ["vae", "."] {
                let cand = if folder == "." {
                    root.join(name)
                } else {
                    root.join(folder).join(name)
                };
                if cand.is_file() {
                    return Ok(cand);
                }
            }
        }
    }
    Err(format!(
        "relayvsr: Flash VAE file not found: {}",
        path.display()
    ))
}

fn resolve_vae_auto(
    upscale_factor: i32,
    checkpoint: &Path,
    roots: &[PathBuf],
) -> Result<PathBuf, String> {
    let mut search: Vec<PathBuf> = roots.to_vec();
    if let Some(dir) = checkpoint.parent() {
        if !dir.as_os_str().is_empty() && dir.is_dir() {
            search.push(dir.to_path_buf());
        }
        if let Some(sibling) = dir.parent() {
            if !sibling.as_os_str().is_empty() && sibling.join("vae").is_dir() {
                search.insert(0, sibling.to_path_buf());
            }
        }
    }
    let tag = format!("x{upscale_factor}");
    let preferred: Vec<String> = ["fp32", "bf16", "fp16"]
        .iter()
        .map(|dt| format!("relayvsr_flash_vae_{tag}_{dt}.safetensors"))
        .collect();
    let folders = ["vae", "."];
    if let Some(path) = find_matching(
        &search, &folders, &preferred, "relayvsr", &tag, "lightx2v", "",
    ) {
        return Ok(path);
    }
    if let Some(path) = find_matching(&search, &folders, &preferred, "relayvsr", "flash", "", "") {
        return Ok(path);
    }
    Err(format!(
        "relayvsr: Flash VAE not found (place relayvsr_flash_vae_{tag}_fp32.safetensors in vae/ or pass :vae=<path>)"
    ))
}

/// Artifact names used in diagnostics and documentation.
pub fn default_names() -> (&'static str, &'static str) {
    (DEFAULT_DIT_INT8, DEFAULT_VAE_X2)
}

impl RelayOptions {
    pub fn default_interval() -> i32 {
        DEFAULT_KEYFRAME_INTERVAL
    }
}
