use crate::{json, Result, Value};
use std::collections::{BTreeMap, HashSet};
pub(crate) const PROJECTIONS: u64 = 5376 * 21504 + 7168 * 5376 + 5376 * 28672 + 14336 * 5376;
fn count(v: &Value, name: &str) -> Result<u64> {
    v[name]
        .as_u64()
        .ok_or_else(|| format!("missing unsigned {name}").into())
}
fn median(v: &[f64]) -> f64 {
    let mut x = v.to_vec();
    x.sort_by(f64::total_cmp);
    (x[x.len() / 2] + x[(x.len() - 1) / 2]) * 0.5
}
pub(crate) fn stats(v: &[f64]) -> Value {
    if v.is_empty() {
        return Value::Null;
    }
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let cv = (v.len() >= 2 && mean > 0.).then(|| {
        100. * (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
            / mean
    });
    json!({"n":v.len(),"median":median(v),"min":v.iter().copied().reduce(f64::min),"max":v.iter().copied().reduce(f64::max),"cv_pct":cv})
}
/// Preserve 3dbda33 profiles. Never infer rows from image size or step count.
pub fn request(raw: &Value) -> Result<Value> {
    if raw.get("ok").is_some_and(|v| v != true)
        || raw.get("status").is_some_and(|v| v != "ok" && v != "valid")
    {
        return Err("exclude failed, invalid or incomplete requests before aggregation".into());
    }
    let p = raw
        .pointer("/stats/image_profile")
        .or_else(|| raw.get("image_profile"))
        .unwrap_or(raw);
    if p["schema"] != 1 || p["block_trace"] != false || p["sync_block"] != false {
        return Err("requires an untraced V1 image profile".into());
    }
    let (layout, sweep, stages) = (&p["layout"], &p["sweep"], &p["stages_us"]);
    let rows = count(layout, "joint_rows")?;
    let blocks = count(p, "blocks")?;
    let calls = count(sweep, "block_calls")?;
    let evals = count(sweep, "evaluations")?;
    if !(1..=65535).contains(&rows)
        || !(1..=50).contains(&blocks)
        || !(1..=1000).contains(&evals)
        || rows
            != count(layout, "condition_tokens")?
                .checked_add(count(layout, "target_rows")?)
                .and_then(|n| n.checked_add(layout["reference_rows"].as_u64()?))
                .ok_or("invalid layout")?
        || calls != blocks * evals
    {
        return Err("row or evaluation identity failed".into());
    }
    let v = count(sweep, "vram_hits")?;
    let h = count(sweep, "host_hits")?;
    let d = count(sweep, "source_loads")?;
    let b = count(sweep, "bypasses")?;
    if v.checked_add(h).and_then(|x| x.checked_add(d)) != Some(calls) || b > calls - v {
        return Err("sweep counts inconsistent; do not include preload".into());
    }
    let t = count(stages, "sampling")?;
    let wall = count(p, "engine_us")?;
    let components = stages.as_object().ok_or("missing stages")?;
    let sum = components
        .values()
        .try_fold(0u64, |sum, x| sum.checked_add(x.as_u64()?))
        .ok_or("invalid stage")?;
    if t == 0 || sum > wall || wall - sum > components.len() as u64 {
        return Err("stage sum differs from engine clock".into());
    }
    let text = p["detail_us"]["text_encoder"].as_u64();
    let preload = count(stages, "dit_preload")?;
    let other = text.map(|value| {
        wall.checked_sub(t)?
            .checked_sub(value)?
            .checked_sub(preload)
    });
    if matches!(other, Some(None)) {
        return Err("negative residual".into());
    }
    let other = other.flatten();
    if p["quality"]["nan_count"].as_u64().unwrap_or(0) > 0
        || p["quality"]["inf_count"].as_u64().unwrap_or(0) > 0
    {
        return Err("non-finite latent".into());
    }
    let ops = 2 * rows * PROJECTIONS * calls;
    let events = sweep["bypass_step_block"].as_array();
    let mut block = None;
    let mut steps = HashSet::new();
    if let Some(pairs) = events {
        if pairs.len() as u64 != b {
            return Err("bypass event count differs".into());
        }
        for pair in pairs {
            let (step, id) = (
                pair[0].as_u64().ok_or("invalid step")?,
                pair[1].as_u64().ok_or("invalid block")?,
            );
            if id >= blocks || step == 0 {
                return Err("invalid bypass index".into());
            }
            steps.insert(step);
            if block.is_none() {
                block = Some(id);
            } else if block != Some(id) {
                block = Some(blocks);
            }
        }
    }
    let stable = events.and_then(|_| {
        Some(
            sweep["demotions"].as_u64()? == 0
                && b == evals
                && steps.len() as u64 == evals
                && block.is_some_and(|i| i < blocks)
                && p["weights"]["resident_at_start"].as_u64()? == blocks - 1
                && count(sweep, "resident_at_end").ok()? == blocks - 1,
        )
    });
    let ms = |n: u64| n as f64 / 1000.;
    let id = raw["run_id"]
        .as_str()
        .or_else(|| raw["id"].as_str())
        .filter(|s| !s.is_empty())
        .ok_or("missing unique run_id or id")?;
    let cache = raw["cache_mode"].as_str().unwrap_or("unknown");
    let group = raw["series"].as_str();
    let attn = p["kernels"]["attention"]
        .as_str()
        .ok_or("missing actual attention")?;
    let key = json!({
        "series":group,"git_commit":raw["git_commit"],"cache_mode":cache,"attention":attn,
        "kernels":p["kernels"],"compact":layout["compact"],"reference_sizes":layout["reference_sizes"],
        "condition_tokens":layout["condition_tokens"],"solver":p["solver"],"evaluations":evals,"blocks":blocks,
        "entrypoint":raw["entrypoint"],"fixture_id":raw["fixture_id"],"resident":p["resident"],
        "host_budget_bytes":p["cache"]["host_budget_bytes"],"reference_rows":layout["reference_rows"],
        "te_layers":p["te_layers"],"steps":p["steps"],"text_reader":p["cache"]["text_reader"],
        "dit_reader":p["weights"]["preload_reader"],"preload_ahead":p["weights"]["preload_ahead"],
        "device_sweep":p["device_sweep"],"image_workspace":layout["image_workspace"],"direct_tiles":layout["direct_tiles"],"vae_mode":p["vae_mode"]
    });
    Ok(
        json!({"run_id":id,"series":group,"group":key,"cache_mode":cache,"size":p["size"],"joint_rows":rows,"padded_rows":layout["padded_rows"],"block_calls":calls,
        "app_ms":raw["app_ms"],"sampling_ms":ms(t),"engine_ms":ms(wall),"text_ms":text.map(ms),"preload_ms":ms(preload),"other_than_three_ms":other.map(ms),"non_sampling_ms":ms(wall-t),"unaccounted_wall_ms":ms(wall-sum),
        "stages_us":stages,"detail_us":p["detail_us"],"layout":layout,"transfers":p["transfers"],
        "projection_ops":ops,"dept_tops":ops as f64/t as f64/1e6,"qk_pv_ops":4*rows*rows*56*128*calls,
        "vram_hit_rate":v as f64/calls as f64,"resident_start":p["weights"]["resident_at_start"],"resident_end":sweep["resident_at_end"],
        "sampling_transfers":p["sampling_transfers"],"preload_transfers":p["preload_transfers"],"weights":p["weights"],
        "preload_wait_ms":p["weights"]["preload_source_wait_us"].as_u64().map(ms),
        "preload_build_upload_ms":p["weights"]["preload_upload_us"].as_u64().map(ms),
        "preload_projection_mib_s":p["weights"]["preload_projection_bytes"].as_u64().filter(|&n|n>0 && preload>0).map(|b|b as f64 * 1e6 / (1048576.*preload as f64)),
        "preload_loads":p["weights"]["preload_source_loads"],"sweep_loads":d,"sweep_host_hits":h,"bypasses":b,
        "one_fixed_bypass_per_step":stable,"bypass_block":block.filter(|&i|i<blocks),"quality":p["quality"]}),
    )
}
// Solve least squares on scaled rows to keep the normal matrix well conditioned.
// This is a descriptive fit, not a decomposition into measured kernel times.
fn fit(points: &[(f64, f64)]) -> Option<Value> {
    if points.len() < 4 {
        return None;
    }
    let scale = points.last()?.0;
    let mut a = [[0f64; 4]; 3];
    for &(n, y) in points {
        let x = n / scale;
        let v = [x * x, x, 1., y];
        for i in 0..3 {
            for j in 0..4 {
                a[i][j] += v[i] * v[j];
            }
        }
    }
    for i in 0..3 {
        let best = (i..3).max_by(|&j, &k| a[j][i].abs().total_cmp(&a[k][i].abs()))?;
        a.swap(i, best);
        let pivot = a[i][i];
        if pivot.abs() < 1e-12 {
            return None;
        }
        for v in &mut a[i] {
            *v /= pivot;
        }
        for r in 0..3 {
            if i != r {
                let m = a[r][i];
                for j in i..4 {
                    a[r][j] -= a[i][j] * m;
                }
            }
        }
    }
    let (x, y, z) = (a[0][3] / scale.powi(2), a[1][3] / scale, a[2][3]);
    let residuals = points
        .iter()
        .map(|&(n, t)| t - (x * n * n + y * n + z))
        .collect::<Vec<_>>();
    Some(json!({"a_ms_per_row2":x,"b_ms_per_row":y,"c_ms":z,"residual_ms":residuals}))
}
pub fn report(rows: Vec<Value>) -> Result<Value> {
    if rows.is_empty() {
        return Err("empty input".into());
    }
    let mut ids = HashSet::new();
    let mut sets = BTreeMap::<String, BTreeMap<(u64, String), Vec<&Value>>>::new();
    for p in &rows {
        if !ids.insert(p["run_id"].as_str().unwrap()) {
            return Err("duplicate run id".into());
        }
        let key = if p["cache_mode"] == "unknown"
            || ["series", "git_commit", "entrypoint", "fixture_id"]
                .iter()
                .any(|&i| p["group"][i].as_str().is_none_or(|x| x.is_empty()))
        {
            p["run_id"].to_string()
        } else {
            p["group"].to_string()
        };
        sets.entry(key)
            .or_default()
            .entry((count(p, "joint_rows")?, p["size"].to_string()))
            .or_default()
            .push(p);
    }
    let mut curves = Vec::new();
    for groups in sets.values() {
        let mut points = Vec::new();
        let mut observed = Vec::new();
        let mut residency = HashSet::new();
        let mut complete = true;
        for ((n, _), group) in groups {
            let first = group[0];
            let mut point = json!({"rows":n,"size":first["size"],"n":group.len()});
            for metric in [
                "app_ms",
                "engine_ms",
                "sampling_ms",
                "text_ms",
                "preload_ms",
                "preload_wait_ms",
                "preload_build_upload_ms",
                "preload_projection_mib_s",
                "other_than_three_ms",
                "non_sampling_ms",
                "dept_tops",
            ] {
                let v: Vec<_> = group.iter().filter_map(|r| r[metric].as_f64()).collect();
                point[metric] = stats(&v);
            }
            let size = first["size"].clone();
            complete &= group.len() >= 3
                && [(512, 512), (1024, 1024), (1088, 1920), (1536, 2720)]
                    .iter()
                    .any(|&(w, h)| size == json!([w, h]));
            for r in group {
                let a = r["resident_start"].as_u64();
                let b = r["resident_end"].as_u64();
                complete &= a.is_some()
                    && b.is_some()
                    && r["quality"]["nan_count"] == 0
                    && r["quality"]["inf_count"] == 0;
                residency.insert((a, b, r["bypasses"].as_u64(), r["sweep_loads"].as_u64()));
            }
            points.push((*n as f64, point["sampling_ms"]["median"].as_f64().unwrap()));
            observed.push(point);
        }
        let stable = residency.len() == 1;
        let sizes: HashSet<_> = groups.keys().map(|(_, s)| s).collect();
        let model = if complete && sizes.len() == 4 && points.len() == 4 {
            fit(&points)
        } else {
            None
        };
        let mut diagnostics = Value::Null;
        if !stable {
            diagnostics = model.clone().unwrap_or(Value::Null);
        }
        let model = model.filter(|_| stable);
        let first = groups.first_key_value().unwrap().1[0];
        curves.push(json!({"group":first["group"],"points":observed,"stable_residency":stable,"quadratic_fit":model,"mixed_residency_descriptive_only":diagnostics}));
    }
    Ok(json!({"schema_version":"0.2","requests":rows,"curves":curves}))
}
pub fn attention(data: &[Value]) -> Result<Value> {
    if data.is_empty() {
        return Err("missing TPES_ATTN_V02 records".into());
    }
    let mut sets = BTreeMap::<String, BTreeMap<u64, f64>>::new();
    for v in data {
        let n = count(v, "rows")?;
        let mode = v["mode"].as_str().ok_or("invalid mode")?;
        let t = v["attention_ms"]["median"]
            .as_f64()
            .ok_or("missing kernel duration")?;
        if n == 0
            || t <= 0.
            || v["passed"] != true
            || v["runs"].as_u64().unwrap_or(0) < 20
            || v["warmup"].as_u64().unwrap_or(0) < 5
            || v["timing"] != "hip_events"
            || v["heads"] != 56
            || v["head_dim"] != 128
        {
            return Err("invalid or failed operator sample".into());
        }
        if sets.entry(mode.into()).or_default().insert(n, t).is_some() {
            return Err("duplicate operator shape".into());
        }
    }
    let mut result = Vec::new();
    for (mode, s) in sets {
        let mut prev = None;
        for (n, t) in s {
            let exponent = prev.map(|(m, u): (u64, f64)| (t / u).ln() / (n as f64 / m as f64).ln());
            result
                .push(json!({"mode":mode,"rows":n,"kernel_ms":t,"exponent_vs_previous":exponent}));
            prev = Some((n, t));
        }
    }
    Ok(json!(result))
}
#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Value {
        json!({"id":"a","stats":{"image_profile":{"schema":1,"block_trace":false,"sync_block":false,"blocks":50,"size":[1536,2720],
        "kernels":{"attention":"bf16"},"layout":{"joint_rows":4300,"condition_tokens":160,"target_rows":4080,"reference_rows":60},
        "engine_us":164035000,"stages_us":{"dit_preload":20000000,"conditioning":22000000,"sampling":105000000,"others":17035000},
        "detail_us":{"text_encoder":21896000},"weights":{"resident_at_start":49,"preload_source_loads":49},
        "sweep":{"vram_hits":294,"host_hits":5,"source_loads":1,"bypasses":6,"block_calls":300,"evaluations":6,"demotions":0,"resident_at_end":49,
        "bypass_step_block":[[1,49],[2,49],[3,49],[4,49],[5,49],[6,49]]}}}})
    }
    #[test]
    fn identities() {
        let mut v = fixture();
        let p = request(&v).unwrap();
        assert_eq!(p["vram_hit_rate"], 0.98);
        assert_eq!(p["one_fixed_bypass_per_step"], true);
        assert_eq!(p["other_than_three_ms"], 17139.);
        assert_eq!(p["projection_ops"], 2u64 * 4300 * 385351680 * 300);
        assert!(report(vec![p.clone(), p]).is_err());
        v["stats"]["image_profile"]["sweep"]["bypass_step_block"][1][1] = json!(48);
        assert_eq!(request(&v).unwrap()["one_fixed_bypass_per_step"], false);
        v["stats"]["image_profile"]["sweep"]["source_loads"] = json!(50);
        assert!(request(&v).is_err());
    }
    #[test]
    fn trace_and_missing_rows() {
        let mut v = fixture();
        let p = &mut v["stats"]["image_profile"];
        p["sync_block"] = json!(true);
        assert!(request(&v).is_err());
        let mut v = fixture();
        v["stats"]["image_profile"]["layout"]["joint_rows"] = Value::Null;
        assert!(request(&v).is_err());
    }
    #[test]
    fn preload_modes_do_not_share_a_group() {
        let mut v = fixture();
        let old = request(&v).unwrap();
        assert!(old["preload_projection_mib_s"].is_null());
        let w = &mut v["stats"]["image_profile"]["weights"];
        w["preload_reader"] = json!("parallel");
        w["preload_projection_bytes"] = json!(49u64 * 192675840);
        w["preload_source_wait_us"] = json!(123456);
        let x = request(&v).unwrap();
        assert_eq!(x["preload_wait_ms"], 123.456);
        assert_eq!(x["preload_projection_mib_s"], 450.1875);
        assert_ne!(x["group"], old["group"]);
        v["stats"]["image_profile"]["weights"]["preload_projection_bytes"] = json!(0);
        assert!(request(&v).unwrap()["preload_projection_mib_s"].is_null());
    }
    #[test]
    fn statistics() {
        let v = stats(&[151580., 153530., 174540., 179300.]);
        assert_eq!(v["median"], 164035.);
        assert!((v["cv_pct"].as_f64().unwrap() - 8.634).abs() < 0.001);
        assert!(stats(&[1.])["cv_pct"].is_null());
    }
    #[test]
    fn missing_fields_are_unknown_and_mixed_cache_is_not_a_controlled_fit() {
        let mut old = fixture();
        old["stats"]["image_profile"]["detail_us"] = Value::Null;
        let sample = request(&old).unwrap();
        assert!(sample["other_than_three_ms"].is_null());
        assert!(sample["dept_tops"].as_f64().is_some());
        let mut rows = vec![];
        for (w, h) in [(512, 512), (1024, 1024), (1088, 1920), (1536, 2720)] {
            for repeat in 0..3 {
                let mut r = fixture();
                r["id"] = json!(format!("{w}-{repeat}"));
                r["git_commit"] = json!("fixture");
                r["series"] = json!("scale");
                r["fixture_id"] = json!("fixed");
                r["entrypoint"] = json!("cli");
                r["cache_mode"] = json!("CX");
                let p = &mut r["stats"]["image_profile"];
                p["size"] = json!([w, h]);
                p["layout"]["target_rows"] = json!(w * h / 1024);
                p["layout"]["joint_rows"] = json!(w * h / 1024 + 220);
                p["quality"] = json!({"nan_count":0,"inf_count":0});
                rows.push(request(&r).unwrap());
            }
        }
        assert!(report(rows.clone()).unwrap()["curves"][0]["quadratic_fit"].is_object());
        rows[0]["resident_end"] = json!(50);
        let r = report(rows).unwrap();
        let c = &r["curves"][0];
        assert!(c["quadratic_fit"].is_null());
        assert!(c["mixed_residency_descriptive_only"].is_object());
    }
    #[test]
    fn scale() {
        let points = [400., 1200., 2200., 4300.].map(|n| (n, 0.3 * n * n + 5. * n + 80.));
        let f = fit(&points).unwrap();
        assert!((f["c_ms"].as_f64().unwrap() - 80.).abs() < 1e-7);
        assert!(fit(&points[..3]).is_none());
        let s=[100,200].map(|n|json!({"mode":"bf16","rows":n,"passed":true,"warmup":5,"runs":20,"timing":"hip_events","heads":56,"head_dim":128,"attention_ms":{"median":n*n}}));
        assert_eq!(attention(&s).unwrap()[1]["exponent_vs_previous"], 2.);
    }
}
