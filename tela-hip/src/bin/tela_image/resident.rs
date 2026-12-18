//! Private, sequential Studio child process. Requests use the same argv as
//! `tela render`. A terminal record follows the completed file write or error.
use super::{
    render,
    request::LocalRequest,
    session::{Models, Result},
    str_arg, studio, Session,
};
use serde_json::{json, Value};
use std::{
    io::{self, BufRead, Write},
    path::PathBuf,
    time::{Instant, SystemTime},
};

#[derive(Debug, PartialEq)]
struct ModelKey {
    device: i32,
    ram_budget: Option<String>,
    files: Vec<(PathBuf, u64, SystemTime)>,
}

impl ModelKey {
    fn resolve(args: &[String]) -> Result<Self> {
        let models = Models::resolve(args)?;
        let mut files = Vec::new();
        for path in [
            models.dit_path,
            models.te_path,
            models.vae_path,
            models.tok_dir.join("vocab.json"),
            models.tok_dir.join("merges.txt"),
        ] {
            let meta = path.metadata()?;
            files.push((path, meta.len(), meta.modified()?));
        }
        Ok(Self {
            device: str_arg(args, "--device")
                .as_deref()
                .unwrap_or("0")
                .parse()?,
            ram_budget: str_arg(args, "--ram-budget"),
            files,
        })
    }
}

fn arguments(request: &Value) -> Result<(Vec<String>, LocalRequest)> {
    let mut argv = Vec::new();
    for v in request["args"]
        .as_array()
        .ok_or("expected render arguments")?
    {
        argv.push(
            v.as_str()
                .ok_or("each render argument must be text")?
                .to_owned(),
        );
    }
    let job = studio::translate(&argv)?;
    if job.request.out.is_none() {
        return Err("each Studio request requires an output PNG".into());
    }
    Ok((job.startup, job.request.validate()?))
}

#[derive(Default)]
struct Worker(Option<(ModelKey, Session)>);
impl Worker {
    fn reset(&mut self) {
        if let Some((_, mut state)) = self.0.take() {
            state.memory.release();
        }
    }
    fn execute(&mut self, request: &Value) -> Result<Value> {
        let start = Instant::now();
        let (args, req) = arguments(request)?;
        let key = ModelKey::resolve(&args)?;
        let reused = self
            .0
            .as_ref()
            .is_some_and(|(previous, _)| previous == &key);
        let mut model_open = std::time::Duration::ZERO;
        if !reused {
            // Release on the original HIP device before switching ordinals.
            self.reset();
            let open = Instant::now();
            self.0 = Some((key, Session::open(true, &args)?));
            model_open = open.elapsed();
        }
        let (key, state) = self.0.as_mut().unwrap();
        let before = state.memory.counters();
        let profile = render(state, &req, start)?;
        let mut report = state.memory.report(&before);
        let (free, total) = tela_hip::vram_info();
        if let Some(mut profile) = profile {
            profile["detail_us"]["model_open"] = json!(model_open.as_micros());
            profile["model_bytes"] =
                json!({"dit":key.files[0].1,"text":key.files[1].1,"vae":key.files[2].1});
            report["image_profile"] = profile;
        }
        report["reused"] = json!(reused);
        report["device"] = json!(key.device);
        report["elapsed_ms"] = json!(start.elapsed().as_millis() as u64);
        report["vram_free_mb"] = json!(free >> 20);
        report["vram_total_mb"] = json!(total >> 20);
        Ok(report)
    }
}

pub(super) fn run() -> Result<()> {
    let mut worker = Worker::default();
    for line in io::stdin().lock().lines() {
        let line = line?;
        if line == "exit" {
            break;
        }
        let request = serde_json::from_str::<Value>(&line);
        let id = request
            .as_ref()
            .ok()
            .and_then(|r| r["id"].as_str())
            .unwrap_or("");
        let result = match &request {
            Ok(req) if !id.is_empty() => worker.execute(req),
            _ => Err("expected JSON with id and args".into()),
        };
        let reply = match result {
            Ok(stats) => json!({"id":id,"ok":true,"stats":stats}),
            Err(e) => {
                worker.reset();
                json!({"id":id,"ok":false,"error":e.to_string()})
            }
        };
        // Keep the final marker on its own line, even after a partial progress bar.
        let mut output = io::stdout().lock();
        writeln!(output, "\nTELA_STUDIO_V1 {reply}")?;
        output.flush()?;
    }
    worker.reset();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn image_attention_does_not_stick_to_the_resident_model() -> Result<()> {
        let parse = |mode| arguments(&json!({"args":["--prompt","x","--quant",mode,"-o","x.png"]}));
        let ck = parse("attn=ck-rdna2");
        if cfg!(all(tela_gfx1030, target_os = "linux")) {
            let (startup, req) = ck?;
            assert!(startup.is_empty());
            assert_eq!(req.image.attention.unwrap().name(), "ck-rdna2");
        } else {
            assert!(ck.is_err());
        }
        assert!(parse("attn=auto")?.1.image.attention.is_none());
        assert_eq!(
            parse("attn=bf16")?.1.image.attention.unwrap().name(),
            "bf16"
        );
        Ok(())
    }

    #[test]
    fn studio_requests_are_independent() {
        let a = arguments(&json!({"args":["--prompt","第一张图","--size","512x768","--ref","x:0.92mp","--ref","y:0.92mp","--canvas","a.png","--mask","m.png:invert","-o","a.png"]})).unwrap();
        let b = arguments(&json!({"args":["--prompt","a cat","--size","768x512","-o","b.png"]}))
            .unwrap();
        assert_eq!(a.1.image.width, 512);
        assert_eq!(b.1.image.width, 768);
        assert_eq!(a.1.refs, ["x", "y"]);
        assert!(b.1.refs.is_empty() && b.1.canvas.is_none() && b.1.mask.is_none());
        for args in [
            json!(["--prompt", "x"]),
            json!(["--prompt", "x", "--frames", "9", "-o", "b.png"]),
            json!(["--prompt", 1]),
        ] {
            assert!(arguments(&json!({"args":args})).is_err());
        }
    }
    #[test]
    fn poster_sizing_is_not_part_of_worker_startup_or_sticky() -> Result<()> {
        let optimized = cfg!(windows) && env!("TELA_COMPILED_ARCH") == "gfx1100";
        let mut startup = None;
        for (size, mode, area) in [
            ("1536x2720", None, false),
            ("3072x5440", None, optimized),
            ("3072x5440", Some("area"), true),
            ("3072x5440", Some("legacy"), false),
            ("2144x3808", None, false),
            ("4096x4096", Some("auto"), optimized),
        ] {
            let mut args = vec![
                "--device",
                "0",
                "--prompt",
                "edit",
                "--size",
                size,
                "--ref",
                "source.png:0.92mp",
                "-o",
                "result.png",
            ];
            if let Some(v) = mode {
                args.extend(["--ref-sizing", v]);
            }
            let (base, job) = arguments(&json!({"args":args}))?;
            assert_eq!(startup.get_or_insert_with(|| base.clone()), &base);
            assert_eq!(
                job.image.ref_area_mp,
                area.then_some(0.92),
                "{size} {mode:?}"
            );
            assert_eq!(job.refs, ["source.png"]);
        }
        Ok(())
    }
    #[test]
    fn key_tracks_weight_and_tokenizer_changes_but_not_seed_or_size() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("tela-key-{}", getrandom::u64().unwrap()));
        std::fs::create_dir(&dir)?;
        for file in ["dit", "te", "vae", "vocab.json", "merges.txt"] {
            std::fs::write(dir.join(file), b"a")?;
        }
        let mut args = vec![
            "--models".into(),
            dir.display().to_string(),
            "--tokenizer".into(),
            dir.display().to_string(),
        ];
        for (flag, file) in [
            ("--checkpoint", "dit"),
            ("--image-vae", "vae"),
            ("--text-encoder", "te"),
        ] {
            args.extend([flag.to_owned(), file.to_owned()]);
        }
        let original = ModelKey::resolve(&args)?;
        args.extend(["--seed", "2", "--width", "768", "--vram-budget", "12gb"].map(String::from));
        assert_eq!(ModelKey::resolve(&args)?, original);
        for (flag, value) in [("--device", "1"), ("--ram-budget", "2gb")] {
            let mut changed = args.clone();
            changed.extend([flag.to_owned(), value.to_owned()]);
            assert_ne!(ModelKey::resolve(&changed)?, original);
        }
        for name in ["dit", "te", "vae", "vocab.json", "merges.txt"] {
            let prev = ModelKey::resolve(&args)?;
            std::fs::write(dir.join(name), b"changed")?;
            assert_ne!(ModelKey::resolve(&args)?, prev);
        }
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }
}
