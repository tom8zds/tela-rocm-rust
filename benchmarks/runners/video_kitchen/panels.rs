//! Compare the same attention and residency one round at a time. Never use
//! device event time as the cost of streaming a block from the host.
use super::{event_stats, json, metrics, Result, Value};

// Call only after event_stats has validated the entire paired series.
fn differences(a: &Value, b: &Value) -> Vec<f64> {
    a["samples"]
        .as_array()
        .unwrap()
        .iter()
        .zip(b["samples"].as_array().unwrap())
        .map(|(x, y)| x.as_f64().unwrap() - y.as_f64().unwrap())
        .collect()
}

fn compare(a: &Value, b: &Value) -> Result<Value> {
    let rank = event_stats(a, 20)?;
    let qs = event_stats(b, 20)?;
    let saved = differences(a, b);
    let base = rank["median"].as_f64().unwrap();
    let candidate = qs["median"].as_f64().unwrap();
    Ok(json!({"rank4x4":rank,"panels_qs":qs,
        "speedup":base/candidate,"reduction_pct":100.*(base-candidate)/base,
        "paired_median_saving_ms":metrics::stats(&saved)["median"],
        "faster_rounds":saved.iter().filter(|&&ms|ms>0.).count()}))
}

pub(super) fn parse(mut v: Value) -> Result<(String, Value)> {
    let mode = v["attention"]
        .as_str()
        .ok_or("missing panel attention")?
        .to_owned();
    // Independently check the exact allocations for 4096-row tiles, not a
    // GPU memory peak. The shared part includes the dead QKV packing area.
    let shared: u64 = match mode.as_str() {
        "bf16-wmma" => 776_982_528,
        "ck-int8-tiled" => 515_057_760,
        "ck-sol-tiled" => 623_178_416,
        _ => return Err("unexpected panel attention mode".into()),
    };
    let private: u64 = 35392 * 7168 * 6 + 4096 * (5376 * 2 + 14336 + 4 * (14336 / 64 + 64 + 1));
    if v["series"].as_str().is_none_or(str::is_empty)
        || v["input"] != "fl2va-cat-seed12345-step1-same-attention"
        || v["shape"] != json!([1312, 736, 120])
        || v["padded"] != 124
        || v["rows"] != 35337
        || v["tile"] != 4096
        || v["elements"] != 35337 * 5376
        || v["baseline"] != "Rank4x4"
        || v["candidate"] != "PanelsQS"
        || v["group"] != 256
        || v["preloaded_per_kernel"] != 2
        || v["timed_layer"] != 0
        || v["verified_passes_by_layer"] != json!([3, 1])
        || v["timed_output_checked"] != true
        || v["exact"] != true
        || v["reuse_v"] != true
        || v["compact"] != (mode != "bf16-wmma")
        || v["scratch_bytes"] != private + shared
        || v["shared_bytes"] != shared
        || v["runs"] != 20
        || v["warmup"] != 5
        || v["order"] != "balanced4"
        || v["streamed_wall_includes_upload_and_drop"] != true
    {
        return Err("invalid panel transfer setup, workspace or output".into());
    }
    let fractions = v["fractions"]
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or("missing panel route fractions")?;
    if !fractions.iter().all(|f| {
        f.as_f64()
            .is_some_and(|x| x > 0. && x <= 1. && (mode == "ck-sol-tiled" || x == 1.))
    }) {
        return Err("invalid panel route fractions".into());
    }
    for kind in ["resident", "streamed"] {
        let rank = &v[format!("{kind}_rank")];
        let qs = &v[format!("{kind}_qs")];
        v[kind] = json!({
            "forward_hip_ms":compare(&rank["forward_hip_ms"], &qs["forward_hip_ms"])?,
            "wall_ms":compare(&rank["wall_ms"], &qs["wall_ms"])?
        });
    }
    // Streamed minus resident, within the same round, kernel and clock.
    // Includes any change in forward time; not a pure H2D measurement.
    let penalty = |name: &str| {
        let delta = differences(
            &v[format!("streamed_{name}")]["wall_ms"],
            &v[format!("resident_{name}")]["wall_ms"],
        );
        metrics::stats(&delta)["median"].clone()
    };
    v["paired_median_streaming_penalty_ms"] =
        json!({"rank4x4":penalty("rank"), "panels_qs":penalty("qs")});
    for key in [
        "resident_rank",
        "resident_qs",
        "streamed_rank",
        "streamed_qs",
    ] {
        v.as_object_mut().unwrap().remove(key);
    }
    Ok((mode, v))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video_kitchen::report;

    fn fixture() -> Vec<Value> {
        let times = |ms: f64| json!({"samples":vec![ms;20],"median":-1});
        let cases = [
            ("bf16-wmma", 776_982_528u64, 2_406_617_088u64),
            ("ck-int8-tiled", 515_057_760, 2_144_692_320),
            ("ck-sol-tiled", 623_178_416, 2_252_812_976),
        ];
        cases.into_iter().map(|(mode, shared, scratch)| {
            let fractions = if mode == "ck-sol-tiled" { [0.25102,0.33] } else { [1.,1.] };
            json!({
                "series":"test-a","input":"fl2va-cat-seed12345-step1-same-attention","shape":[1312,736,120],"rows":35337,"padded":124,
                "elements":189971712,"tile":4096,"group":256,"attention":mode,"reuse_v":true,"compact":mode!="bf16-wmma",
                "shared_bytes":shared,"scratch_bytes":scratch,"baseline":"Rank4x4","candidate":"PanelsQS",
                "preloaded_per_kernel":2,"timed_layer":0,"verified_passes_by_layer":[3,1],"exact":true,"timed_output_checked":true,
                "fractions":fractions,"runs":20,"warmup":5,"order":"balanced4","streamed_wall_includes_upload_and_drop":true,
                "resident_rank":{"forward_hip_ms":times(1000.),"wall_ms":times(1001.)},
                "resident_qs":{"forward_hip_ms":times(960.),"wall_ms":times(961.)},
                "streamed_rank":{"forward_hip_ms":times(1010.),"wall_ms":times(1100.)},
                "streamed_qs":{"forward_hip_ms":times(970.),"wall_ms":times(1101.)}
            })
        }).collect()
    }
    fn parse_log(data: &[Value]) -> Result<Value> {
        let log: String = data
            .iter()
            .map(|v| format!("TPES_CK_PANEL_TRANSFER {v}\n"))
            .collect();
        report(log.as_bytes())
    }
    #[test]
    fn clocks_and_residency_stay_separate() -> Result<()> {
        let mut v = fixture();
        v[0]["streamed_qs"]["wall_ms"]["samples"][0] = json!(1000.);
        let out = parse_log(&v)?;
        let bf = &out["panel_transfer"]["bf16-wmma"];
        assert_eq!(bf["resident"]["forward_hip_ms"]["reduction_pct"], 4.);
        assert_eq!(
            bf["paired_median_streaming_penalty_ms"],
            json!({"rank4x4":99.,"panels_qs":140.})
        );
        let streamed = &bf["streamed"];
        assert_eq!(streamed["wall_ms"]["faster_rounds"], 1);
        assert_eq!(streamed["wall_ms"]["paired_median_saving_ms"], -1.);
        assert_eq!(streamed["forward_hip_ms"]["faster_rounds"], 20);
        assert_eq!(streamed["forward_hip_ms"]["paired_median_saving_ms"], 40.);
        assert_eq!(streamed["wall_ms"]["panels_qs"]["median"], 1101.);
        Ok(())
    }
    #[test]
    fn paired_medians_are_not_differences_of_medians() -> Result<()> {
        let mut v = fixture();
        // Nine +10, two +50, nine +5: median +10. The two individual
        // medians are 1050 and 1000, so subtracting them gives +50.
        for i in 0..20 {
            let (a, b) = if i < 9 {
                (1000., 990.)
            } else if i < 11 {
                (1050., 1000.)
            } else {
                (1100., 1095.)
            };
            v[1]["streamed_rank"]["wall_ms"]["samples"][i] = json!(a);
            v[1]["streamed_qs"]["wall_ms"]["samples"][i] = json!(b);
        }
        let out = parse_log(&v)?;
        let wall = &out["panel_transfer"]["ck-int8-tiled"]["streamed"]["wall_ms"];
        assert_eq!(wall["paired_median_saving_ms"], 10.);
        assert_eq!(wall["rank4x4"]["median"], 1050.);
        assert_eq!(wall["panels_qs"]["median"], 1000.);
        Ok(())
    }
    #[test]
    fn reject_mixed_or_unverified_panel_runs() {
        let mut v = fixture();
        assert!(parse_log(&v[1..]).is_err());
        v.push(v[1].clone());
        assert!(parse_log(&v).is_err());
        v.pop();
        for (key, bad) in [
            ("series", json!("test-b")),
            ("series", json!(null)),
            ("candidate", json!("Panels")),
            ("compact", json!(false)),
            ("exact", json!(false)),
            ("fractions", json!([0.25, 1.])),
            ("streamed_wall_includes_upload_and_drop", json!(false)),
            ("preloaded_per_kernel", json!(1)),
            ("verified_passes_by_layer", json!([2, 1])),
            ("timed_output_checked", json!(false)),
            ("scratch_bytes", json!(2144692321u64)),
            ("shared_bytes", json!(0)),
            ("timed_layer", json!(1)),
            ("order", json!("fixed")),
        ] {
            let mut data = v.clone();
            data[1][key] = bad;
            assert!(parse_log(&data).is_err(), "{key}");
        }
        v[2]["streamed_qs"]["forward_hip_ms"]["samples"][10] = json!(0.);
        assert!(parse_log(&v).is_err());
        v[2]["streamed_qs"]["forward_hip_ms"]["samples"] = json!(vec![970.; 19]);
        assert!(parse_log(&v).is_err());
    }
}
