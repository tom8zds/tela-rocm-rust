//! Pure checkpoint / EMA VAE discovery for SeedVR2 standalone upscaling.

use super::config::{SeedVr2Error, SeedVr2Options, DEFAULT_DIT_NAMES, DEFAULT_VAE_NAMES};
use std::path::{Path, PathBuf};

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
    preferred: &[&str],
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

fn roots_desc(roots: &[PathBuf]) -> String {
    if roots.is_empty() {
        "no model roots".to_string()
    } else {
        roots
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Resolve the DiT checkpoint for a parsed spec. Aliases map to the preferred 3B
/// checkpoint names; any other token is an explicit bare filename or path.
pub fn resolve_checkpoint(
    opts: &SeedVr2Options,
    roots: &[PathBuf],
) -> Result<PathBuf, SeedVr2Error> {
    let spec = opts.checkpoint.trim();
    if spec.is_empty() {
        return Err("seedvr2: checkpoint is empty".into());
    }
    let alias = matches!(
        spec.to_ascii_lowercase().as_str(),
        "seedvr2" | "seedvr2-3b" | "seedvr2_3b"
    );
    if alias && !opts.explicit_model {
        let folders = ["diffusion_models", "upscale_models"];
        if let Some(path) = find_matching(
            roots,
            &folders,
            &DEFAULT_DIT_NAMES,
            "seedvr2",
            "3b",
            "vae",
            "7b",
        ) {
            return Ok(path);
        }
        return Err(format!(
            "seedvr2: 3B checkpoint not found under {} (expected {} / {}; set --models or TELA_MODELS)",
            roots_desc(roots),
            DEFAULT_DIT_NAMES[0],
            DEFAULT_DIT_NAMES[1]
        )
        .into());
    }
    if !is_bare_filename(spec) {
        let p = PathBuf::from(spec);
        if p.is_file() {
            return Ok(p);
        }
        return Err(format!("seedvr2: checkpoint file not found: {}", p.display()).into());
    }
    for root in roots {
        for folder in ["diffusion_models", "upscale_models", "."] {
            let cand = if folder == "." {
                root.join(spec)
            } else {
                root.join(folder).join(spec)
            };
            if cand.is_file() {
                return Ok(cand);
            }
            if !spec.to_ascii_lowercase().ends_with(".safetensors") {
                let with_ext = if folder == "." {
                    root.join(format!("{spec}.safetensors"))
                } else {
                    root.join(folder).join(format!("{spec}.safetensors"))
                };
                if with_ext.is_file() {
                    return Ok(with_ext);
                }
            }
        }
    }
    Err(format!(
        "seedvr2: checkpoint '{spec}' not found under {} (set --models or TELA_MODELS)",
        roots_desc(roots)
    )
    .into())
}

fn vae_search_roots(roots: &[PathBuf], checkpoint: &Path) -> Vec<PathBuf> {
    let mut search = Vec::new();
    if let Some(ckpt_dir) = checkpoint.parent().filter(|p| !p.as_os_str().is_empty()) {
        if let Some(sibling) = ckpt_dir.parent().filter(|p| !p.as_os_str().is_empty()) {
            if sibling.join("vae").is_dir() {
                search.push(sibling.to_path_buf());
            }
        }
    }
    for root in roots {
        if !search.contains(root) {
            search.push(root.clone());
        }
    }
    if let Some(ckpt_dir) = checkpoint.parent().filter(|p| !p.as_os_str().is_empty()) {
        if ckpt_dir.is_dir() && !search.iter().any(|p| p == ckpt_dir) {
            search.push(ckpt_dir.to_path_buf());
        }
    }
    search
}

/// Resolve the EMA VAE path, matching reference search order (explicit `:vae=` /
/// `--vae`, then `vae/` + root discovery around the checkpoint and model roots).
pub fn resolve_vae(
    opts: &SeedVr2Options,
    checkpoint: &Path,
    roots: &[PathBuf],
    explicit_override: Option<&Path>,
) -> Result<PathBuf, SeedVr2Error> {
    let folders = ["vae", "."];
    let explicit = explicit_override
        .map(|p| p.to_path_buf())
        .or_else(|| opts.vae.as_deref().map(PathBuf::from));
    if let Some(path) = explicit {
        if let Some(s) = path.to_str().filter(|s| is_bare_filename(s)) {
            let search = vae_search_roots(roots, checkpoint);
            for root in &search {
                for folder in folders {
                    let cand = if folder == "." {
                        root.join(s)
                    } else {
                        root.join(folder).join(s)
                    };
                    if cand.is_file() {
                        return Ok(cand);
                    }
                }
            }
            if !s.to_ascii_lowercase().ends_with(".safetensors") {
                for root in &search {
                    for folder in folders {
                        let cand = if folder == "." {
                            root.join(format!("{s}.safetensors"))
                        } else {
                            root.join(folder).join(format!("{s}.safetensors"))
                        };
                        if cand.is_file() {
                            return Ok(cand);
                        }
                    }
                }
            }
            return Err(format!(
                "seedvr2: VAE file not found: {s} (searched {})",
                roots_desc(&search)
            )
            .into());
        }
        if path.is_file() {
            return Ok(path);
        }
        return Err(format!("seedvr2: VAE file not found: {}", path.display()).into());
    }
    let search = vae_search_roots(roots, checkpoint);
    if let Some(found) = find_matching(
        &search,
        &folders,
        &DEFAULT_VAE_NAMES,
        "seedvr2",
        "vae",
        "",
        "",
    ) {
        return Ok(found);
    }
    if let Some(found) = find_matching(&search, &folders, &DEFAULT_VAE_NAMES, "ema_vae", "", "", "")
    {
        return Ok(found);
    }
    Err(format!(
        "seedvr2: EMA VAE not found under {} (place {} in vae/ or pass :vae=<path>)",
        roots_desc(&search),
        DEFAULT_VAE_NAMES[0]
    )
    .into())
}
