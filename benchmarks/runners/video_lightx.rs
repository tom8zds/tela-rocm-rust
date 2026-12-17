//! Only the three ordered-FMA branches share the same numerical reference.
//! Off also changes attention routing. Keep its paired delta separate.
use crate::{json, metrics, video_norm::timings, Result, Value};
use std::io::BufRead;

const MODES: [&str; 4] = ["Ordered", "Vector64", "Vector128", "Off"];
const PAIRS: u64 = 56 * 553 * 553;
fn visits(v: &Value, name: &str) -> Result<u64> {
    v[name]
        .as_u64()
        .filter(|&x| (PAIRS - 56 * 546 * 546..=PAIRS).contains(&x))
        .ok_or_else(|| format!("invalid SOL count {name}").into())
}
fn check_workload(v: &Value) -> Result<()> {
    if v["shape"] != json!([1312, 736, 120])
        || v["padded"] != 124
        || v["rows"] != 35337
        || v["tile"] != 4096
        || v["gemm"] != "PanelsQS"
        || v["attention"] != "ck-sol-tiled"
        || v["ck_packing"] != "kv-live"
        || v["reuse_v"] != true
        || v["scratch_bytes"] != 1966006960
        || !matches!(
            v["adapter"].as_str(),
            Some(
                "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
                    | "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
            )
        )
        || v["strength"].as_f64() != Some(1.)
        || v["exact"] != true
    {
        return Err("unverified LightX2V workload".into());
    }
    Ok(())
}
fn summarize(v: &Value) -> Result<Value> {
    let on = visits(v, "visits")?;
    let off = visits(v, "off_visits")?;
    check_workload(v)?;
    if v["input"] != "lightx2v-fl2va-cat-seed12345-step1-block0"
        || v["elements"] != 35337 * 5376
        || v["adapter_block_bytes"] != 37_617_664
        || v["refiner_always_on"] != true
        || !v["branch_changed"]
            .as_u64()
            .is_some_and(|n| (1..=35337 * 5376).contains(&n))
        || v["route_counts"] != 56 * 553
        || v["counts_exact"] != true
        || v["verified_passes"] != 3
    {
        return Err("invalid LightX2V first-block identity or numerical checks".into());
    }
    let mut branches = timings(v, MODES)?;
    let control = crate::video_kitchen::event_stats(&v["Off"], 20)?;
    branches.as_object_mut().unwrap().remove("Off");
    let samples = |name: &str| {
        v[name]["samples"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
    };
    for name in &MODES[..3] {
        let deltas = samples(name)
            .zip(samples("Off"))
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>();
        branches[name]["paired_median_vs_off_ms"] = metrics::stats(&deltas)["median"].clone();
    }
    Ok(
        json!({"kind":"lightx2v_resident_block0_not_a_render","adapter":v["adapter"],"gemm":v["gemm"],"attention":v["attention"],
        "rows":v["rows"],"elements":v["elements"],"changed_vs_off":v["branch_changed"],"exact_vs_ordered":true,
        "refiner_always_on":true,"counts_exact_vs_ordered":true,"baseline":"Ordered","branch_hip_ms":branches,
        "dit_branch_off_hip_ms":control,"sol_fraction":on as f64/PAIRS as f64,"off_sol_fraction":off as f64/PAIRS as f64,
        "delta_includes_routing":true}),
    )
}

// One sample per layer, not 50 repetitions of a single block. Report
// both execution orders. Never project the sum to a rendered duration.
fn paired_layers(v: &Value) -> Result<Value> {
    check_workload(v)?;
    if v["input"] != "lightx2v-fl2va-cat-seed12345-step1"
        || v["elements_per_layer"] != 35337 * 5376
        || v["layers"] != 50
        || v["order"] != "even-ordered-first"
        || v["warmup_pairs"] != 1
        || v["shared_weights"] != true
    {
        return Err("invalid 50-layer comparison".into());
    }
    let series = |name: &str| -> Result<Vec<f64>> {
        v[name]
            .as_array()
            .filter(|a| a.len() == 50)
            .ok_or("expected 50 layers")?
            .iter()
            .map(|x| {
                x.as_f64()
                    .filter(|n| n.is_finite() && *n > 0. && *n <= f32::MAX as f64)
                    .ok_or_else(|| "invalid layer time".into())
            })
            .collect()
    };
    let base = series("ordered_split_ms")?;
    let fast = series("vector128_wave_ms")?;
    let differences = base
        .iter()
        .zip(&fast)
        .map(|(a, b)| a - b)
        .collect::<Vec<_>>();
    let pair_summary = |start: usize, stride: usize| {
        let deltas = differences
            .iter()
            .skip(start)
            .step_by(stride)
            .copied()
            .collect::<Vec<_>>();
        let a = base.iter().skip(start).step_by(stride).sum::<f64>();
        let b = fast.iter().skip(start).step_by(stride).sum::<f64>();
        json!({"layers":deltas.len(),"ordered_split_sum_ms":a,"vector128_wave_sum_ms":b,"saving_ms":a-b,"reduction_pct":100.*(a-b)/a,"faster_layers":deltas.iter().filter(|&&x|x>0.).count(),"paired_median_saving_ms":metrics::stats(&deltas)["median"]})
    };
    Ok(
        json!({"kind":"lightx2v_paired_layers_first_sigma_only","adapter":v["adapter"],"rows":v["rows"],"gemm":v["gemm"],"attention":v["attention"],"exact":true,"checked_elements":50u64*35337*5376,"uploads_timed":false,
        "all":pair_summary(0,1),"ordered_first":pair_summary(0,2),"vector_first":pair_summary(1,2),"ordered_split_ms":metrics::stats(&base),"vector128_wave_ms":metrics::stats(&fast)}),
    )
}

// Two fixed FL2VA INT4 group-256, rank-32 blocks. Per layer: 4 norm
// vectors, 2 AdaLN tensors, 4 x 5 quantized tensors, 8 or 1 LoRA uploads.
fn transfer(v: &Value) -> Result<Value> {
    if v["layers"] != 2
        || v["rows"] != 80
        || v["elements"] != 2 * 80 * 5376
        || v["adapter_bytes"] != 2 * 37_617_664
        || v["order"] != "AB/BA"
        || v["runs"] != 10
        || v["warmup"] != 2
        || v["exact"] != true
    {
        return Err("unverified two-block adapter transfer".into());
    }
    let mut out = json!({"kind":"lightx2v_two_block_upload_wall_only","adapter_bytes":v["adapter_bytes"],"exact":true});
    for name in ["on_demand", "preload"] {
        let pair = &v[name];
        if pair["h2d_calls"] != json!([68, 54]) || pair["h2d_bytes"] != 485_676_032 {
            return Err(format!("inconsistent {name} H2D accounting").into());
        }
        let series = |field: &str| -> Result<Vec<f64>> {
            pair[field]
                .as_array()
                .filter(|a| a.len() == 10)
                .ok_or("expected ten paired uploads")?
                .iter()
                .map(|x| {
                    x.as_f64()
                        .filter(|v| v.is_finite() && *v > 0. && *v <= f32::MAX as f64)
                        .ok_or_else(|| "invalid upload duration".into())
                })
                .collect()
        };
        let base = series("separate_ms")?;
        let packed = series("block_ms")?;
        let deltas = base
            .iter()
            .zip(&packed)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>();
        let by_order = |start| {
            metrics::stats(
                &deltas
                    .iter()
                    .skip(start)
                    .step_by(2)
                    .copied()
                    .collect::<Vec<_>>(),
            )["median"]
                .clone()
        };
        out[name] = json!({"h2d_calls":pair["h2d_calls"],"h2d_bytes":pair["h2d_bytes"],
            "separate_ms":metrics::stats(&base),"block_ms":metrics::stats(&packed),
            "paired_median_saving_ms":metrics::stats(&deltas)["median"],
            "separate_first_saving_ms":by_order(0),"block_first_saving_ms":by_order(1),
            "faster_rounds":deltas.iter().filter(|&&d|d>0.).count()});
    }
    Ok(out)
}

pub(super) fn report(reader: impl BufRead) -> Result<Value> {
    let mut result = None;
    for line in reader.lines() {
        let line = line?;
        let Some((_, record)) = line.split_once("TPES_LIGHTX_") else {
            continue;
        };
        let Some((kind, raw)) = record.split_once(' ') else {
            continue;
        };
        let parse = match kind {
            "LAYERS" => paired_layers,
            "BLOCK" => summarize,
            "TRANSFER" => transfer,
            _ => continue,
        };
        if result.is_some() {
            return Err("multiple LightX2V comparisons".into());
        }
        result = Some(parse(&serde_json::from_str(raw.trim())?)?);
    }
    result.ok_or_else(|| "missing LightX2V comparison".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Value {
        let mut v = json!({"input":"lightx2v-fl2va-cat-seed12345-step1-block0","shape":[1312,736,120],"padded":124,"rows":35337,"tile":4096,"elements":35337*5376,"attention":"ck-sol-tiled","gemm":"PanelsQS","ck_packing":"kv-live","reuse_v":true,"scratch_bytes":1966006960,"adapter":"minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors","strength":1.,"adapter_block_bytes":37617664,"refiner_always_on":true,"branch_changed":100,"route_counts":56*553,"visits":4111111,"off_visits":4333333,"counts_exact":true,"exact":true,"verified_passes":3,"timed_checked":true,"warmup":5,"runs":20,"order":"balanced4"});
        for (name, t) in MODES.into_iter().zip([1000., 910., 890., 770.]) {
            v[name] = json!({"median":1.,"samples":vec![t;20]});
        }
        v
    }
    #[test]
    fn compares_same_round_and_separates_control() -> Result<()> {
        let mut v = fixture();
        v["Vector128"]["samples"][2] = json!(1050.);
        let log = format!("ignored\nTPES_LIGHTX_BLOCK {v}\n");
        let r = report(log.as_bytes())?;
        let b = &r["branch_hip_ms"];
        assert_eq!(b["Ordered"]["median"], 1000.);
        assert_eq!(b["Vector128"]["faster_rounds"], 19);
        assert_eq!(b["Vector128"]["paired_median_saving_ms"], 110.);
        assert_eq!(b["Vector128"]["paired_median_vs_off_ms"], 120.);
        assert!(b.get("Off").is_none());
        assert_ne!(r["sol_fraction"], r["off_sol_fraction"]);
        assert!(report(log.repeat(2).as_bytes()).is_err());
        Ok(())
    }
    #[test]
    fn pairs_only_equal_layers_and_separates_running_order() -> Result<()> {
        let mut v = fixture();
        let extra = json!({"input":"lightx2v-fl2va-cat-seed12345-step1","elements_per_layer":35337*5376,"layers":50,"order":"even-ordered-first","warmup_pairs":1,"shared_weights":true,"ordered_split_ms":vec![1000.;50],"vector128_wave_ms":([900.,1010.].repeat(25))});
        v.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let raw = format!("TPES_LIGHTX_LAYERS {v}\n");
        let r = report(raw.as_bytes())?;
        assert_eq!(r["all"]["faster_layers"], 25);
        assert_eq!(r["all"]["saving_ms"], 2250.);
        assert_eq!(r["ordered_first"]["paired_median_saving_ms"], 100.);
        assert_eq!(r["vector_first"]["paired_median_saving_ms"], -10.);
        assert_eq!(r["checked_elements"], 9_498_585_600u64);
        assert!(report(format!("{raw}TPES_LIGHTX_BLOCK {}", fixture()).as_bytes()).is_err());
        for (k, bad) in [
            ("ordered_split_ms", json!(vec![1.; 49])),
            ("vector128_wave_ms", json!(vec![0.; 50])),
            ("shared_weights", json!(false)),
            ("order", json!("sequential")),
            ("exact", json!(false)),
            ("warmup_pairs", json!(0)),
        ] {
            let mut q = v.clone();
            q[k] = bad;
            assert!(paired_layers(&q).is_err(), "{k}");
        }
        Ok(())
    }
    #[test]
    fn upload_accounting_keeps_preload_and_demand_separate() -> Result<()> {
        let pair = json!({"h2d_calls":[68,54],"h2d_bytes":485676032,"separate_ms":vec![100.;10],"block_ms":([90.,92.].repeat(5))});
        let mut v = json!({"layers":2,"rows":80,"elements":860160,"adapter_bytes":75235328,"warmup":2,"runs":10,"order":"AB/BA","exact":true,"preload":pair,"on_demand":pair});
        v["preload"]["block_ms"] = json!(vec![105.; 10]);
        let raw = format!("TPES_LIGHTX_TRANSFER {v}\n");
        let r = report(raw.as_bytes())?;
        assert_eq!(r["preload"]["paired_median_saving_ms"], -5.);
        assert_eq!(r["on_demand"]["faster_rounds"], 10);
        assert_eq!(r["on_demand"]["separate_first_saving_ms"], 10.);
        assert_eq!(r["on_demand"]["block_first_saving_ms"], 8.);
        for (key, bad) in [
            ("h2d_bytes", json!(485676031)),
            ("h2d_calls", json!([68, 55])),
            ("block_ms", json!(vec![1.; 9])),
            ("separate_ms", json!(vec![0.; 10])),
        ] {
            let mut x = v.clone();
            x["on_demand"][key] = bad;
            assert!(transfer(&x).is_err());
        }
        v["exact"] = json!(false);
        assert!(transfer(&v).is_err());
        Ok(())
    }
    #[test]
    fn rejects_incomplete_or_unverified_block() {
        for (k, bad) in [
            ("adapter", json!("v2")),
            ("strength", json!(0.)),
            ("refiner_always_on", json!(false)),
            ("branch_changed", json!(0)),
            ("counts_exact", json!(false)),
            ("route_counts", json!(23)),
            ("off_visits", json!(PAIRS + 1)),
            ("exact", json!(false)),
            ("order", json!("sequential")),
            ("Vector64", json!({"samples":vec![1.;19]})),
            ("Off", json!({"samples":vec![0.;20]})),
        ] {
            let mut v = fixture();
            v[k] = bad;
            assert!(summarize(&v).is_err(), "{k}");
        }
    }
}
