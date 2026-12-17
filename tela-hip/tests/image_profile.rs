//! Reproducible 2 MP single-reference image comparison. Run serially on the
//! target card. No network access, fixtures, user media or persistent settings.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    io::Write,
    path::Path,
    process::{Command, Stdio},
};
use tela_hip as _;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn reports_with_count(out: &str, count: usize) -> Result<Vec<Value>> {
    let mut results = Vec::new();
    for line in out.lines() {
        if let Some(s) = line.strip_prefix("TELA_STUDIO_V1 ") {
            let v: Value = serde_json::from_str(s)?;
            if v["ok"] != true {
                return Err(format!("image request failed: {}", v["error"]).into());
            }
            let p = &v["stats"]["image_profile"];
            if v["id"] != results.len().to_string()
                || v["stats"]["reused"] != !results.is_empty()
                || p["schema"] != 1
                || p["block_trace"] != false
                || p["sync_block"] != false
            {
                return Err("missing, traced or out-of-order image profile".into());
            }
            let times = p["stages_us"].as_object().ok_or("missing stage times")?;
            let total = p["engine_us"].as_u64().ok_or("missing engine time")?;
            let mut sum = 0u64;
            for v in times.values() {
                sum += v.as_u64().ok_or("invalid stage time")?;
            }
            // Individual stages use truncated microseconds.
            if sum > total || total - sum > times.len() as u64 {
                return Err("inconsistent stage timing".into());
            }
            results.push(p.clone());
        }
    }
    if results.len() != count {
        return Err(format!("expected {count} successful requests in one process").into());
    }
    Ok(results)
}

#[test]
fn parser_rejects_incomplete_and_mixed_runs() {
    let reports = |s: &str| reports_with_count(s, 2);
    let row = |id: &str, total: u64| {
        format!(
            "TELA_STUDIO_V1 {}\n",
            json!({"id":id,"ok":true,"stats":{"reused":id=="1","image_profile":{
        "schema":1,"block_trace":false,"sync_block":false,"engine_us":total,"stages_us":{"startup":3,"write":6}}}})
        )
    };
    let first = row("0", 10);
    assert_eq!(
        reports(&format!("progress\n{first}{}", row("1", 9)))
            .unwrap()
            .len(),
        2
    );
    assert!(reports(&first).is_err());
    assert!(reports(&format!("{first}{first}")).is_err());
    assert!(reports(&format!("{first}{}", row("1", 16))).is_err());
    assert!(reports("TELA_STUDIO_V1 {\"ok\":false}\n").is_err());
}

fn pair(root: &Path, compact: bool, defaults: bool) -> Result<Vec<Value>> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tela"));
    cmd.arg("--studio-session")
        .env("TELA_IMAGE_PROFILE", "1")
        .env_remove("TELA_IMAGE_PRELOAD_AHEAD")
        .env("TELA_DIT_READ", "original")
        .env("TELA_IMAGE_FUSED_GEMM", "0")
        .env_remove("TELA_QWEN_READ")
        .env("TELA_IMAGE_COMPACT", if compact { "1" } else { "0" })
        .env_remove("TELA_BLOCK_TRACE")
        .env_remove("TELA_SYNC_BLOCK")
        .env_remove("TELA_PROMPT_CACHE_DIR")
        .env("TELA_VRAM_RESERVE_MB", "6144")
        .env("TELA_INT8_ATTN", "1") // explicit BF16 must take precedence
        .env("TELA_W4A8_PACKED", "1")
        .env("TELA_FAST_ROT", "1")
        .env("TELA_PIPELINE_GEMM", "1");
    if defaults {
        for key in [
            "TELA_IMAGE_FUSED_GEMM",
            "TELA_IMAGE_COMPACT",
            "TELA_INT8_ATTN",
            "TELA_IMAGE_WMMA_ATTN",
            "TELA_FAST_ROT",
            "TELA_REG_GEMM",
            "TELA_PIPELINE_GEMM",
        ] {
            cmd.env_remove(key);
        }
    }
    let mut input = Vec::new();
    let count = if defaults { 3 } else { 2 };
    for i in 0..count {
        let out = root.join(format!("{defaults}-{compact}-{i}.png"));
        let mut args = json!([
            "--checkpoint",
            std::env::var("TELA_IMAGE_DIT")?,
            "--ram-budget",
            "2gb",
            "--size",
            "1088x1920",
            "--frames",
            "1",
            "--ref",
            root.join("test.png"),
            "--ref-edge",
            "320",
            "--prompt",
            "A green velvet sofa in a sunny room",
            "--steps",
            "6",
            "--sampler",
            "euler",
            "--seed",
            "12345",
            "--preview",
            "off",
            "-o",
            out
        ]);
        // In one warm process, verify auto -> legacy -> explicit WMMA.
        if !defaults || i > 0 {
            let mode = if i == 2 {
                "attn=bf16-wmma"
            } else {
                "attn=bf16"
            };
            args.as_array_mut()
                .unwrap()
                .extend([json!("--quant"), json!(mode)]);
        }
        writeln!(&mut input, "{}", json!({"id":i.to_string(),"args":args}))?;
    }
    writeln!(&mut input, "exit")?;
    let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
    let write = child.stdin.take().unwrap().write_all(&input);
    let result = child.wait_with_output()?;
    write?;
    if !result.status.success() {
        return Err(format!("Studio worker failed: {}", result.status).into());
    }
    let mut profiles = reports_with_count(std::str::from_utf8(&result.stdout)?, count)?;
    for (i, p) in profiles.iter_mut().enumerate() {
        assert_eq!(
            p["kernels"]["attention"],
            if defaults && i != 1 {
                "bf16-wmma"
            } else {
                "bf16"
            }
        );
        assert_eq!(p["kernels"]["packed"], true);
        assert_eq!(p["kernels"]["fused_projection"], defaults);
        assert_eq!(p["weights"]["preload_ahead"], false);
        assert_eq!(p["weights"]["preload_queued"], 0);
        if i == 0 {
            assert_eq!(
                p["cache"]["text_reader"],
                if cfg!(windows) && env!("TELA_COMPILED_ARCH") == "gfx1100" {
                    "parallel"
                } else {
                    "original"
                }
            );
        } else {
            assert!(p["cache"]["text_reader"].is_null());
        }
        assert_eq!(p["kernels"]["fast_rot"], true);
        assert_eq!(p["kernels"]["gemm"], "Pipeline");
        assert_eq!(p["sweep"]["evaluations"], 6);
        assert_eq!(p["layout"]["compact"], compact);
        assert_eq!(p["layout"]["reference_sizes"], json!([[320, 320]]));
        assert_eq!(p["layout"]["visual_tokens"], 100);
        assert_eq!(p["layout"]["reference_rows"], 100);
        assert_eq!(p["layout"]["target_rows"], 2040);
        assert_eq!(p["sweep"]["block_calls"], 300);
        assert_eq!(p["cache"]["edit_condition_hits"], usize::from(i > 0));
        assert_eq!(p["cache"]["reference_hits"], usize::from(i > 0));
        assert_eq!(p["cache"]["text_ram_hit_bytes"], 0);
        assert_eq!(
            p["cache"]["text_file_read_bytes"],
            if i == 0 { 24_379_392_000u64 } else { 0 }
        );
        if i > 0 {
            assert_eq!(p["cache"]["text_prefetch_wait_us"], 0);
        }
        let png = std::fs::read(root.join(format!("{defaults}-{compact}-{i}.png")))?;
        let img = image::load_from_memory(&png)?;
        assert_eq!((img.width(), img.height()), (1088, 1920));
        p["png_sha256"] = json!(format!("{:x}", Sha256::digest(&png)));
        eprintln!("image comparison compact={compact} request={i} {p}");
    }
    if defaults {
        assert_eq!(profiles[0]["png_sha256"], profiles[2]["png_sha256"]);
        assert_eq!(
            profiles[0]["quality"]["latent_sha256"],
            profiles[2]["quality"]["latent_sha256"]
        );
    }
    Ok(profiles)
}

#[test]
#[ignore = "requires an idle gfx1100, image W4A8, image VAE, INT8 Qwen and tokenizer"]
fn single_reference_2mp() -> Result<()> {
    let root = std::env::temp_dir().join(format!("tela-2mp-{}", getrandom::u64().unwrap()));
    std::fs::create_dir(&root)?;
    let input = image::RgbImage::from_fn(512, 512, |x, y| {
        image::Rgb([(x / 2) as u8, (y / 2) as u8, ((x ^ y) / 2) as u8])
    });
    input.save(root.join("test.png"))?;
    let base = pair(&root, false, false)?;
    let compact = pair(&root, true, false)?;
    let defaults = if cfg!(windows) && env!("TELA_COMPILED_ARCH") == "gfx1100" {
        pair(&root, true, true)?
    } else {
        Vec::new()
    };
    for p in base.iter().chain(&compact).chain(&defaults) {
        if p["kernels"]["attention"] == "bf16" {
            assert_eq!(p["png_sha256"], base[0]["png_sha256"]);
        }
        assert_eq!(p["quality"]["nan_count"], 0);
        assert_eq!(p["quality"]["inf_count"], 0);
        assert_eq!(p["layout"]["joint_rows"], base[0]["layout"]["joint_rows"]);
    }
    assert!(
        compact[0]["layout"]["scratch_bytes"].as_u64().unwrap()
            < base[0]["layout"]["scratch_bytes"].as_u64().unwrap()
    );
    std::fs::remove_dir_all(root)?;
    Ok(())
}
