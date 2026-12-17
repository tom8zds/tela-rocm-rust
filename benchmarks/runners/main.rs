use serde_json::{json, Value};
use std::{
    fs::File,
    io::{BufRead, BufReader},
};
mod ab;
mod edits;
mod metrics;
mod quality;
mod video;
mod video_pair;
mod video_compute;
mod video_kitchen;
mod video_lightx;
mod video_norm;
mod video_rope;
mod video_projections;
#[cfg(windows)]
#[path = "../telemetry/windows.rs"]
mod windows;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, original, amd, rtx, amd_s, rtx_s] if cmd == "video-pair" => {
            let data = video_pair::files(original, amd, rtx, amd_s, rtx_s)?;
            println!("{}", serde_json::to_string_pretty(&data)?);
            Ok(())
        }
        [cmd, file] if cmd == "video-lightx" => {
            let data = video_lightx::report(BufReader::new(File::open(file)?))?;
            println!("{}",serde_json::to_string_pretty(&data)?);
            Ok(())
        }
        [cmd, file] if cmd == "video-rope" => {
            let data = video_rope::report(BufReader::new(File::open(file)?))?;
            println!("{}",serde_json::to_string_pretty(&data)?);
            Ok(())
        }
        [cmd, file] if cmd == "video-norm" => {
            let data = video_norm::report(BufReader::new(File::open(file)?))?;
            println!("{}",serde_json::to_string_pretty(&data)?);
            Ok(())
        }
        [cmd, file] if cmd == "video-projections" => {
            let data = video_projections::report(BufReader::new(File::open(file)?))?;
            println!("{}",serde_json::to_string_pretty(&data)?);
            Ok(())
        }
        [cmd, file] if cmd == "video-kitchen" => {
            let data = video_kitchen::report(BufReader::new(File::open(file)?))?;
            println!("{}",serde_json::to_string_pretty(&data)?);
            Ok(())
        }
        [cmd, params @ ..] if cmd == "video-compute" => {
            println!("{}",serde_json::to_string_pretty(&video_compute::estimate(params)?)?);
            Ok(())
        }
        [cmd, file] if cmd == "video" => {
            let data = video::report(BufReader::new(File::open(file)?))?;
            println!("{}",serde_json::to_string_pretty(&data)?);
            Ok(())
        }
        [cmd,config,out] if cmd=="ab-real" => ab::run(config,out),
        #[cfg(windows)]
        [cmd, pid, seconds] if cmd == "watch" => windows::watch(pid.parse()?, seconds.parse()?),
        [cmd,left,right] if cmd=="quality" => {println!("{}",quality::files(left,right)?);Ok(())}
        [cmd, file] if cmd == "report" || cmd == "edits" => {
            let mut rows = Vec::new();
            for (i, line) in BufReader::new(File::open(file)?).lines().enumerate() {
                let line = line?;
                let s = line.trim_start_matches('\u{feff}').trim();
                if s.is_empty() {
                    continue;
                }
                let v: Value =
                    serde_json::from_str(s.strip_prefix("TELA_STUDIO_V1 ").unwrap_or(s))?;
                rows.push(if cmd=="edits" {v} else {metrics::request(&v).map_err(|e| format!("line {}: {e}", i + 1))?});
            }
            let report=if cmd=="edits" {edits::report(&rows)?} else {metrics::report(rows)?};
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        [cmd, file] if cmd == "attention" => {
            let mut data = Vec::new();
            for line in BufReader::new(File::open(file)?).lines() {
                let line = line?;
                if let Some((_, s)) = line.split_once("TPES_ATTN_V02 ") {
                    data.push(serde_json::from_str::<Value>(s)?);
                }
            }
            println!(
                "{}",
                json!({"schema_version":"0.2","attention_scaling":metrics::attention(&data)?})
            );
            Ok(())
        }
        _ => Err(
            "usage: tpes ab-real CONFIG NEW_DIR | video-lightx LIGHTX.log | video-rope ROPE.log | video-norm NORM.log | video-projections RANK.log | video-kitchen PROBE.log | video-compute [CLOCK_MHZ [EXACT_FRACTION [OTHER_SECONDS]]] | video RENDER.log | video-pair ORIGINAL_META AMD_META RTX_META AMD_SECONDS RTX_SECONDS | report REQUESTS.jsonl | edits REVIEWS.jsonl | quality BASE.png TEST.png | attention PROBE.log | watch PID SECONDS (Windows)"
                .into(),
        ),
    }
}
