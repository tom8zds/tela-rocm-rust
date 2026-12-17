//! Offline comparison of two Studio sidecars against the original five-second
//! glass task. Paths, private prompts and file contents never leave the host.
use crate::{json, Result, Value};
use std::fs;

const SIZE: &str = "1312x736";
const SEED: u64 = 435040828;
const LIGHTX: &str = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors";
const PIKA: &str = "pika_h3_flex_ref2va_v1_bf16.safetensors";
fn leaf(s: &str) -> &str {
    s.rsplit(['/', '\\']).next().unwrap_or_default()
}
fn field<'a>(v: &'a Value, key: &str) -> &'a Value {
    v.get(key).unwrap_or(&v["params"][key])
}
fn required<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    field(v, key)
        .as_str()
        .ok_or_else(|| format!("missing {key}").into())
}
fn disabled(v: &Value) -> bool {
    v.is_null()
        || matches!(v.as_str(), Some("" | "off" | "none"))
        || v.as_array().is_some_and(Vec::is_empty)
}
fn check_task(v: &Value, prompt: &str) -> Result<()> {
    if v["kind"] != "video"
        || v["prompt"] != prompt
        || v["size"] != SIZE
        || v["base_size"] != SIZE
        || v["seed"].as_u64() != Some(SEED)
        || v["seconds"].as_f64() != Some(5.)
        || !matches!(v["frames"].as_u64(), Some(120 | 124))
        || v.get("fps").is_some_and(|x| x != 24)
        || v.get("padded_frames").is_some_and(|x| x != 124)
        || field(v, "audio_mode") != "generate"
        || v["params"]
            .get("prompt")
            .is_some_and(|x| x.as_str().map(str::trim) != Some(prompt))
        || v["params"]
            .get("seconds")
            .is_some_and(|x| x.as_f64() != Some(5.))
        || v["params"]
            .get("window_mode")
            .is_some_and(|x| x != "auto" && x != "off")
        || !disabled(&v["params"]["color_match"])
        || field(v, "cfg").as_f64() != Some(1.)
        || field(v, "crf") != 16
        || field(v, "pix_fmt") != "yuv420p"
        || [
            "upscaler",
            "latent_upscaler",
            "controlnet",
            "dials",
            "lora2",
            "extra_loras",
            "dwd_adapter",
            "extra_args",
            "prompt_neg",
            "audio_file",
            "canvas_path",
            "refmods",
            "shots",
            "ref_image",
            "first_frame",
            "last_frame",
        ]
        .iter()
        .any(|&key| !disabled(field(v, key)) || !disabled(&v["params"][key]))
    {
        return Err(
            "different prompt, seed, resolution, delivery, audio or extra conditioning".into(),
        );
    }
    Ok(())
}
fn knots(v: &Value, expected: &[f32]) -> bool {
    let Some(s) = field(v, "knots").as_str() else {
        return false;
    };
    let Ok(values) = s
        .split(',')
        .map(|v| v.trim().parse::<f32>())
        .collect::<std::result::Result<Vec<_>, _>>()
    else {
        return false;
    };
    values == expected
}
fn recipe(v: &Value) -> Result<&'static str> {
    let model = leaf(required(v, "checkpoint")?);
    let adapter = leaf(required(v, "lora")?);
    let steps = field(v, "steps").as_u64().ok_or("missing steps")?;
    let sampler = required(v, "sampler")?;
    let shift = required(v, "shift")?;
    let cache = required(v, "step_cache")?;
    let mode = required(v, "video_submode")?;
    let ordinary = disabled(field(v, "knots"));
    let branch = field(v, "lora_strength").as_f64() == Some(1.)
        && matches!(field(v, "lora_mode").as_str(), Some("branch" | "auto"));
    if mode == "multiref"
        && field(v, "keep_raw_prompt") == true
        && model == "minimax-h3-ref2va-int4.safetensors"
        && adapter == PIKA
        && branch
        && cache == "off"
        && matches!(steps, 0 | 6)
        && sampler == "lcm"
        && shift == "12/3"
        && knots(v, &[1., 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.])
    {
        return Ok("pika-flex-ref2va-6");
    }
    if mode != "standard"
        || !disabled(field(v, "ref_items"))
        || model != "minimax-h3-fl2va-int4.safetensors"
        || !matches!(sampler, "auto" | "euler")
    {
        return Err("expected a matched FL2VA text or Pika reference run".into());
    }
    // Studio 0.4.11 resolves auto to Euler and 6/3 for LightX2V specifically.
    match (adapter, steps, cache, shift) {
        (LIGHTX, 8, "off", "" | "6/3") if branch && ordinary => Ok("lightx2v-fl2va-8"),
        ("none", 0 | 15, "off", "" | "12/3") if knots(v, &super::video::CZX) => Ok("czx-fl2va-15"),
        ("none", 25, "off", "6/3") if ordinary => Ok("base-25"),
        ("none", 25, "tea" | "taylor", "6/3")
            if ordinary
                && field(v, "step_cache_thresh")
                    .as_f64()
                    .is_some_and(|x| x > 0.) =>
        {
            Ok(if cache == "tea" {
                "tea-25"
            } else {
                "taylor-25"
            })
        }
        _ => Err(
            "unsupported or unconfirmed effective schedule; steps alone do not identify a route"
                .into(),
        ),
    }
}
// The sampler recipe can match across cards even though the backend
// implementation differs. Do not let a contradictory preset pass as a match.
fn implementation(v: &Value, route: &str) -> Result<Option<&'static str>> {
    let raw = field(v, "rocm_video_preset");
    if raw.is_null() || raw == "" {
        return Ok(None);
    }
    match (route, raw.as_str()) {
        ("czx-fl2va-15", Some("czx15")) => Ok(Some("czx15")),
        ("czx-fl2va-15", Some("czx15-fast")) => Ok(Some("czx15-fast")),
        ("pika-flex-ref2va-6", Some("pika-fast")) => Ok(Some("pika-fast")),
        ("lightx2v-fl2va-8", Some("lightx-fast")) => Ok(Some("lightx-fast")),
        _ => Err("video preset conflicts with the effective schedule".into()),
    }
}
fn compare(original: &Value, a: &Value, b: &Value, amd: f64, rtx: f64) -> Result<Value> {
    let prompt = original["prompt"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or("missing original prompt")?;
    check_task(original, prompt)?;
    if recipe(original)? != "lightx2v-fl2va-8" {
        return Err("expected original water glass LightX2V sidecar".into());
    }
    check_task(a, prompt)?;
    check_task(b, prompt)?;
    let route = recipe(a)?;
    if route != recipe(b)? {
        return Err("different routes: report separately".into());
    }
    let amd_preset = implementation(a, route)?;
    if route == "pika-flex-ref2va-6" {
        let refs = a["reference_sha256"]
            .as_array()
            .ok_or("need ordered reference hashes")?;
        if refs.is_empty()
            || refs.iter().any(|x| {
                !x.as_str()
                    .is_some_and(|s| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit()))
            })
            || a["reference_sha256"] != b["reference_sha256"]
            || [a, b]
                .iter()
                .any(|v| field(v, "ref_items").as_array().map(Vec::len) != Some(refs.len()))
        {
            return Err("unmatched references".into());
        }
    }
    if matches!(route, "tea-25" | "taylor-25")
        && field(a, "step_cache_thresh").as_f64() != field(b, "step_cache_thresh").as_f64()
    {
        return Err("different cache thresholds".into());
    }
    if route == "taylor-25" {
        let alpha = |v: &Value| {
            field(v, "step_cache_alpha")
                .as_f64()
                .filter(|x| (-1.0..=2.0).contains(x))
        };
        if alpha(a).is_none() || alpha(a) != alpha(b) {
            return Err("missing or different Taylor alpha".into());
        }
    }
    if ![amd, rtx].into_iter().all(|s| s.is_finite() && s > 0.) || !(amd / rtx).is_finite() {
        return Err("expected two positive execution durations in seconds".into());
    }
    Ok(
        json!({"route":route,"amd_preset":amd_preset,"prompt_matches_original":true,"size":SIZE,"seed":SEED,"requested_seconds":5,
        "amd_frames":a["frames"],"rtx4060_frames":b["frames"],"amd_seconds":amd,"rtx4060_seconds":rtx,
        "amd_minus_4060_s":amd-rtx,"amd_over_4060_time":amd/rtx,"timing_source":"provided_wall_seconds","backend_kernels_matched":false}),
    )
}
pub fn files(original: &str, a: &str, b: &str, amd: &str, rtx: &str) -> Result<Value> {
    let read = |file: &str| -> Result<Value> {
        let text = fs::read_to_string(file)?;
        Ok(serde_json::from_str(text.trim_start_matches('\u{feff}'))?)
    };
    compare(
        &read(original)?,
        &read(a)?,
        &read(b)?,
        amd.parse()?,
        rtx.parse()?,
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Value {
        json!({"kind":"video","size":SIZE,"base_size":SIZE,"frames":120,"seconds":5,"seed":SEED,"checkpoint":"minimax-h3-fl2va-int4.safetensors","lora":LIGHTX,"prompt":"private test string","params":{"video_submode":"standard","crf":16,"pix_fmt":"yuv420p","audio_mode":"generate","lora_mode":"auto","lora_strength":1,"cfg":1,"sampler":"auto","steps":8,"shift":"","step_cache":"off","knots":""}})
    }
    #[test]
    fn pair_only_identical_inputs_and_same_recipe() -> Result<()> {
        let a = fixture();
        let mut b = a.clone();
        b["frames"] = json!(124);
        let r = compare(&a, &a, &b, 511.8, 334.6)?;
        assert_eq!(r["rtx4060_frames"], 124);
        assert!(!r.to_string().contains("private"));
        for (key, value) in [
            ("prompt", json!("another")),
            ("size", json!("1280x720")),
            ("seed", json!(1)),
            ("seed", json!(484233856)),
            ("steps", json!(6)),
            ("upscaler", json!("on")),
            ("first_frame", json!("file")),
            ("shift", json!("12/3")),
            ("audio_mode", json!("none")),
            ("lora_strength", json!(0.5)),
        ] {
            let mut other = b.clone();
            other[key] = value;
            assert!(compare(&a, &a, &other, 1., 1.).is_err(), "{key}");
        }
        assert!(compare(&a, &a, &a, 1., f64::NAN).is_err());
        Ok(())
    }
    #[test]
    fn reference_inputs_require_raw_text_and_ordered_hashes() -> Result<()> {
        let original = fixture();
        let mut a = original.clone();
        let changes = json!({"checkpoint":"minimax-h3-ref2va-int4.safetensors","video_submode":"multiref","lora":PIKA,"sampler":"lcm","shift":"12/3","steps":6,"knots":"1,0.972973,0.923077,0.8,0.571429,0.333333,0","keep_raw_prompt":true,"ref_items":["a","b"],"reference_sha256":["1".repeat(64),"2".repeat(64)]});
        a.as_object_mut()
            .unwrap()
            .extend(changes.as_object().unwrap().clone());
        assert_eq!(
            compare(&original, &a, &a, 1., 1.)?["route"],
            "pika-flex-ref2va-6"
        );
        let mut b = a.clone();
        a["params"]["rocm_video_preset"] = json!("pika-fast");
        assert_eq!(
            compare(&original, &a, &b, 1., 1.)?["amd_preset"],
            "pika-fast"
        );
        b["reference_sha256"].as_array_mut().unwrap().reverse();
        assert!(compare(&original, &a, &b, 1., 1.).is_err());
        a["keep_raw_prompt"] = json!(false);
        assert!(compare(&original, &a, &a, 1., 1.).is_err());
        Ok(())
    }
    #[test]
    fn czx_workload_overrides_studio_defaults_and_keeps_the_exact_ladder() -> Result<()> {
        let template: Value = serde_json::from_str(include_str!("../workloads/glass-czx15.json"))?;
        let original = fixture();
        let make = |backend: &str, frames: u64| {
            let mut params = template["common"].clone();
            params
                .as_object_mut()
                .unwrap()
                .extend(template[backend].as_object().unwrap().clone());
            assert!(params.get("prompt").is_none());
            assert_eq!(params["batch_count"], 1);
            assert_eq!(params["aspect"], "16:9");
            assert_eq!(params["mp"], "0.98");
            assert_eq!(params["steps"], 0);
            assert_eq!(params["shift"], "12/3");
            assert_eq!(params["sampler"], "euler");
            json!({"kind":"video","prompt":original["prompt"],"seed":params["seed"],"seconds":params["seconds"],"size":SIZE,"base_size":SIZE,"frames":frames,"params":params})
        };
        let amd = make("rocm", 120);
        let cuda = make("cuda", 124);
        assert_eq!(cuda["params"]["spark_tau"], 1.3);
        assert_eq!(cuda["params"]["spark_warmup"], 0.2);
        assert_eq!(cuda["params"]["spark_min_rows"], 12288);
        assert_eq!(cuda["params"]["spark_mode"], "on");
        assert_eq!(amd["params"]["spark_mode"], "off");
        let report = compare(&original, &amd, &cuda, 1., 1.)?;
        assert_eq!(report["route"], "czx-fl2va-15");
        assert_eq!(report["amd_preset"], "czx15-fast");
        Ok(())
    }
    #[test]
    fn cache_or_curve_cannot_borrow_turbo_time() -> Result<()> {
        let original = fixture();
        let mut a = original.clone();
        a["lora"] = json!("none");
        a["steps"] = json!(15);
        assert!(compare(&original, &a, &a, 1., 1.).is_err());
        a["knots"] = json!(
            "1,0.99,0.975,0.95,0.915,0.87,0.81,0.735,0.645,0.545,0.435,0.325,0.22,0.13,0.055,0"
        );
        assert_eq!(compare(&original, &a, &a, 1., 1.)?["route"], "czx-fl2va-15");
        let mut candidate = a.clone();
        candidate["rocm_video_preset"] = json!("czx15-fast");
        assert_eq!(
            compare(&original, &candidate, &a, 1., 1.)?["amd_preset"],
            "czx15-fast"
        );
        candidate["rocm_video_preset"] = json!("lightx-fast");
        assert!(compare(&original, &candidate, &a, 1., 1.).is_err());
        assert!(compare(&original, &a, &original, 1., 1.).is_err());
        a["steps"] = json!(25);
        a["knots"] = json!("");
        a["shift"] = json!("6/3");
        a["step_cache"] = json!("taylor");
        a["step_cache_thresh"] = json!(0.15);
        assert!(compare(&original, &a, &a, 1., 1.).is_err());
        a["step_cache_alpha"] = json!(-0.15);
        assert_eq!(compare(&original, &a, &a, 1., 1.)?["route"], "taylor-25");
        Ok(())
    }
}
