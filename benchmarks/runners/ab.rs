//! A fresh CLI process per trial. Keep inputs private and stop on the first
//! incomplete sample. No changes to engine defaults or persistent settings.
use crate::{json, metrics, quality, Result, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Command, Stdio},
    time::Instant,
};
fn arguments(v: &Value) -> Result<Vec<String>> {
    let args = v["args"]
        .as_array()
        .ok_or("expected args array")?
        .iter()
        .map(|v| v.as_str().map(String::from).ok_or("non-string flag/value"))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if args.len() % 2 != 0 {
        return Err("incomplete argument pair".into());
    }
    for pair in args.as_chunks::<2>().0.iter() {
        if !pair[0].starts_with("--")
            || pair[1].starts_with("--")
            || matches!(
                pair[0].as_str(),
                "--out"
                    | "--output"
                    | "--preview-dir"
                    | "--dump-latent"
                    | "--canvas"
                    | "--mask"
                    | "--forecast"
            )
            || (pair[0] == "--quant" && pair[1].starts_with("attn="))
        {
            return Err("omit managed flags and use fixed unmasked image arguments".into());
        }
    }
    for k in [
        "--seed",
        "--size",
        "--ref",
        "--prompt",
        "--steps",
        "--sampler",
        "--preview",
        "--vram-budget",
    ] {
        let mut values = args
            .as_chunks::<2>()
            .0
            .iter()
            .filter(|p| p[0] == k)
            .map(|p| p[1].as_str());
        let value = values.next().ok_or_else(|| format!("missing {k}"))?;
        if values.next().is_some()
            || value.is_empty()
            || match k {
                "--seed" => value.parse::<u64>().is_err(),
                "--size" => value != "1536x2720",
                "--steps" => value != "6",
                "--sampler" => value != "euler",
                "--preview" => value != "on",
                "--vram-budget" => value != "12gb",
                _ => false,
            }
        {
            return Err(format!("invalid or duplicate {k}").into());
        }
    }
    Ok(args)
}
fn parse(log: impl BufRead, mode: &str) -> Result<Value> {
    let mut found = None;
    for line in log.split(b'\n') {
        let bytes = line?;
        let line = String::from_utf8_lossy(&bytes);
        if let Some((_, s)) = line.split_once("TELA_IMAGE_PROFILE_V1 ") {
            if found.is_some() {
                return Err("multiple profiles in one process".into());
            }
            found = Some(serde_json::from_str::<Value>(s.trim())?);
        }
    }
    let p = found.ok_or("missing TELA_IMAGE_PROFILE_V1; inspect isolated stdout")?;
    if p["kernels"]["attention"] != mode
        || p["layout"]["joint_rows"] != 4226
        || p["layout"]["reference_sizes"] != json!([[192, 320]])
        || p["size"] != json!([1536, 2720])
        || p["sweep"]["block_calls"] != 300
        || p["sweep"]["evaluations"] != 6
        || p["resident"] != false
        || p["cache"]["host_budget_bytes"] != 0
        || p["quality"]["nan_count"] != 0
        || p["quality"]["inf_count"] != 0
        || !p["transfers"]["h2d_bytes"].is_u64()
        || !p["detail_us"]["text_encoder"].is_u64()
        || p["steps_detail"]
            .as_array()
            .is_none_or(|a| a.len() != 6 || a.iter().any(|step| step["predicted"] != false))
    {
        return Err("actual CLI kernel, fixture, steps, budget or metrics mismatch".into());
    }
    Ok(p)
}
fn sha(path: &Path) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(fs::read(path)?)))
}
fn check_preload(p: &Value, mode: &str) -> Result<()> {
    let w = &p["weights"];
    let count = w["preloaded"].as_u64().ok_or("missing preload size")?;
    if count == 0
        || count > 50
        || w["preload_source_loads"] != count
        || w["preload_host_hits"] != 0
        || w["preload_reader"] != mode
        || w["preload_ahead"] != false
        || w["preload_reads_auxiliary"] != (mode != "original")
        || w["preload_projection_bytes"] != count * 192675840
        || p["kernels"]["packed"] != true
        || p["cache"]["text_reader"] != "parallel"
        || !p["preload_transfers"]["h2d_bytes"].is_u64()
        || !p["quality"]["latent_sha256"]
            .as_str()
            .is_some_and(|s| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit()))
    {
        return Err("unexpected preload strategy, cache state or missing evidence".into());
    }
    Ok(())
}

pub fn run(config: &str, out: &str) -> Result<()> {
    let text = fs::read_to_string(config)?;
    let v: Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))?;
    let args = arguments(&v)?;
    let exe = Path::new(v["exe"].as_str().ok_or("missing exe")?).canonicalize()?;
    let git = v["git_commit"]
        .as_str()
        .filter(|s| s.len() == 40 && s.bytes().all(|c| c.is_ascii_hexdigit()))
        .ok_or("provide full git_commit")?;
    let fixture = v["fixture_id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("missing anonymized fixture_id")?;
    let expected = v["baseline_png_sha256"]
        .as_str()
        .filter(|s| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit()))
        .ok_or("missing verified baseline_png_sha256")?
        .to_ascii_lowercase();
    let token = std::env::var_os("TELA_TOKENIZER").filter(|s| !s.is_empty());
    if token.is_none()
        && !args
            .as_chunks::<2>()
            .0
            .iter()
            .any(|p| p[0] == "--tokenizer")
    {
        return Err("set TELA_TOKENIZER or pass --tokenizer".into());
    }
    let root = Path::new(out);
    fs::create_dir(root)?;
    let mut log = File::create(root.join("requests.jsonl"))?;
    let preload = match v["compare"].as_str() {
        None if v["compare"].is_null() => false,
        Some("attention") => false,
        Some("preload") if v["compensated"] != true => true,
        _ => {
            return Err(
                "compare expects attention or preload, compensated only applies to attention"
                    .into(),
            )
        }
    };
    let mut baseline = None;
    let mut modes = if preload {
        vec!["original", "ordered", "parallel"]
    } else {
        vec!["bf16", "bf16-wmma", "int8"]
    };
    if v["compensated"] == true {
        modes.push("bf16-compensated");
    }
    let mut hashes = std::collections::HashMap::new();
    let hash = sha(&exe)?;
    let mut rows = Vec::new();
    for round in 0..3 {
        for j in 0..modes.len() {
            let mode = modes[(round + j) % modes.len()];
            let attention = if preload { "bf16-wmma" } else { mode };
            let id = format!("r{}-{mode}", round + 1);
            let png = root.join(format!("{id}.png"));
            if sha(&exe)? != hash {
                return Err("engine binary changed mid-run".into());
            }
            let mut command = Command::new(&exe);
            if preload {
                command
                    .env("TELA_DIT_READ", mode)
                    .env("TELA_QWEN_READ", "parallel")
                    .env("TELA_IMAGE_PRELOAD_AHEAD", "0");
            }
            command
                .arg("render")
                .args(&args)
                .args(["--quant", &format!("attn={attention}"), "-o"])
                .arg(&png)
                .env("TELA_IMAGE_PROFILE", "1")
                .env_remove("TELA_BLOCK_TRACE")
                .env_remove("TELA_SYNC_BLOCK")
                .env_remove("TELA_PROMPT_CACHE_DIR")
                .stdin(Stdio::null())
                .stdout(File::create(root.join(format!("{id}.stdout")))?)
                .stderr(File::create(root.join(format!("{id}.stderr")))?);
            let start = Instant::now();
            let status = command.status()?;
            let app = start.elapsed().as_secs_f64() * 1e3;
            if !status.success() {
                return Err(format!("{id} failed {status}").into());
            }
            let p = parse(
                BufReader::new(File::open(root.join(format!("{id}.stdout")))?),
                attention,
            )?;
            let digest = sha(&png)?;
            if preload {
                check_preload(&p, mode)?;
                let actual = json!([
                    p["weights"]["preloaded"],
                    p["quality"]["latent_sha256"],
                    p["preload_transfers"]["h2d_bytes"],
                    p["layout"],
                    p["kernels"],
                    p["vae_mode"]
                ]);
                if digest != expected || baseline.get_or_insert_with(|| actual.clone()) != &actual {
                    return Err(
                        "preload A/B changed PNG, latent, layout, kernels, residency or transfers"
                            .into(),
                    );
                }
            } else if mode == "bf16" && digest != expected {
                return Err("wrong real fixture or BF16 output".into());
            }
            if hashes
                .insert(mode, digest.clone())
                .is_some_and(|old| old != digest)
            {
                return Err("same-seed PNG changed within mode".into());
            }
            let series = if preload {
                "real4mp-preload"
            } else {
                "real4mp-cli"
            };
            let row = json!({"run_id":id,"series":series,"fixture_id":fixture,"git_commit":git,"exe_sha256":hash,"entrypoint":"cli","cache_mode":"CX","app_ms":app,"png_sha256":digest,"image_profile":p});
            let r = metrics::request(&row)?;
            writeln!(log, "{row}")?;
            log.flush()?;
            println!(
                "{id} engine_ms={} sampling_ms={} dept_tops={}",
                r["engine_ms"], r["sampling_ms"], r["dept_tops"]
            );
            rows.push(r);
        }
    }
    let mut report = metrics::report(rows)?;
    if !preload {
        for mode in &modes[1..] {
            report["quality_vs_bf16"][*mode] = quality::files(
                root.join("r1-bf16.png")
                    .to_str()
                    .ok_or("invalid output path")?,
                root.join(format!("r1-{mode}.png"))
                    .to_str()
                    .ok_or("invalid output path")?,
            )?;
        }
    }
    fs::write(
        root.join("report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preload_rejects_reader_fallback_or_a_warm_cache() {
        let mut p = json!({"weights":{"preloaded":49,"preload_source_loads":49,"preload_host_hits":0,"preload_reader":"parallel","preload_ahead":false,"preload_reads_auxiliary":true,"preload_projection_bytes":49u64*192675840},"kernels":{"packed":true},"cache":{"text_reader":"parallel"},"preload_transfers":{"h2d_bytes":10634279488u64},"quality":{"latent_sha256":"b".repeat(64)}});
        assert!(check_preload(&p, "parallel").is_ok());
        assert!(check_preload(&p, "ordered").is_err());
        p["weights"]["preload_host_hits"] = json!(1);
        assert!(check_preload(&p, "parallel").is_err());
    }
    #[test]
    fn rejects_conflicting_flags_and_missing_profiles() {
        let mut v = json!({"args":["--size","1536x2720","--ref","test","--prompt","p","--seed","1","--steps","6","--sampler","euler","--preview","on","--vram-budget","12gb"]});
        assert!(arguments(&v).is_ok());
        v["args"]
            .as_array_mut()
            .unwrap()
            .extend([json!("--quant"), json!("attn=int8")]);
        assert!(arguments(&v).is_err());
        assert!(parse(&b"done"[..], "bf16").is_err());
        assert!(parse(&b"progress\rTELA_IMAGE_PROFILE_V1 {}\n"[..], "bf16").is_err());
    }
}
