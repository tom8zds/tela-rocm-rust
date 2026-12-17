//! Ref2VA compares one noise level, not the cost or quality of a render.
use super::{json, Result, Value};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Probe {
    Panels,
    Dual,
    SolLive,
}

pub(super) fn record(line: &str) -> Option<(Probe, &str)> {
    [
        ("TPES_CK_REF_PANELS ", Probe::Panels),
        ("TPES_CK_REF_DUAL ", Probe::Dual),
        ("TPES_CK_REF_SOL_LIVE ", Probe::SolLive),
    ]
    .into_iter()
    .find_map(|(marker, probe)| line.split_once(marker).map(|(_, payload)| (probe, payload)))
}

// Match the compact D128 plan for 56 heads. Every component is 16-byte
// aligned at this head count. No token routing or separate packed V.
fn workspace(rows: u64) -> (u64, u64) {
    let blocks = rows.div_ceil(64);
    let padded = blocks * 64;
    let pools = blocks.next_multiple_of(64);
    let qk = rows * (128 + 4) + padded * (128 + 8);
    let pooled = pools * (128 + 4 + 256 + 512 + 512);
    let routing = blocks * (4 + 4 + 128 + 4 + 256 + 4 + 4) + 2 * blocks * blocks;
    let shared = 56 * (qk + pooled + routing + 4 * 128 * 4);
    let private = padded * 7168 * 6 + 4096 * (5376 * 2 + 14336 + 4 * (14336 / 64 + 64 + 1));
    (shared, private + shared)
}

pub(super) fn parse(mut v: Value, probe: Probe) -> Result<Value> {
    let prefix = v["prefix_rows"]
        .as_u64()
        .filter(|p| (517..=1536).contains(p))
        .ok_or("invalid Ref2VA prefix")?;
    let rows = prefix + 414 + 34891 + 480;
    let (v_shared, v_scratch) = workspace(rows);
    let blocks = rows.div_ceil(64);
    let k = blocks * 64 * 7168;
    let (key, baseline, packing, previous, saved) = match probe {
        Probe::Panels => ("ref_panels", "v", "v", 0, 0),
        Probe::Dual => ("ref_dual_workspace", "v", "kv", 0, k),
        Probe::SolLive => {
            let pools = blocks.next_multiple_of(64);
            let inactive = 56 * 128 * 4 * (pools + 1);
            let scratch = 56 * 128 * 4 * (pools + 2);
            let routes = 56 * blocks * (2 * blocks + 4);
            (
                "ref_sol_live_workspace",
                "kv",
                "kv-live",
                k,
                inactive + scratch.min(routes),
            )
        }
    };
    let base_shared = v_shared - previous;
    let base_scratch = v_scratch - previous;
    let shared = base_shared - saved;
    let scratch = base_scratch - saved;
    let io_tile = |bytes: u64| (bytes / (5376 * 4 * 16) * 16).min(34891);
    // Old V-only projection logs predate the packing fields. If present,
    // check all of them. Never infer a dual comparison from the byte count.
    if probe != Probe::Panels
        || [
            "ck_packing",
            "baseline_packing",
            "baseline_scratch_bytes",
            "baseline_shared_bytes",
            "saved_bytes",
            "baseline_io_tile",
            "io_tile",
        ]
        .iter()
        .any(|&key| v.get(key).is_some())
    {
        if v["baseline_packing"] != baseline
            || v["ck_packing"] != packing
            || v["baseline_shared_bytes"] != base_shared
            || v["baseline_scratch_bytes"] != base_scratch
            || v["saved_bytes"] != saved
            || v["baseline_io_tile"] != io_tile(base_shared)
            || v["io_tile"] != io_tile(shared)
        {
            return Err("inconsistent Ref2VA packing, allocation or projection tile".into());
        }
    }
    if v["input"] != "ref2va-two-test-patterns-cat-seed12345-step1"
        || v["shape"] != json!([1312, 736, 120])
        || v["padded"] != 124
        || v["rows"] != rows
        || v["reference_rows"] != 480
        || v["vision_tokens"] != 480
        || v["layers"] != 50
        || v["tile"] != 4096
        || v["attention"] != "ck-sol-tiled"
        || v["euler_updates"] != 0
        || v["baseline"]
            != if probe == Probe::Panels {
                "Rank4x4"
            } else {
                "PanelsQS"
            }
        || v["candidate"] != "PanelsQS"
        || v["preloaded"] != 2
        || v["streamed"] != 48
        || v["hidden_values"] != rows * 5376
        || v["video_values"] != 34891 * 96
        || v["audio_values"] != 414 * 32
        || v["route_counts"] != 50 * 56 * blocks
        || v["shared_bytes"] != shared
        || v["scratch_bytes"] != scratch
        || [
            "compact",
            "reuse_v",
            "hidden_exact",
            "video_exact",
            "audio_exact",
            "counts_exact",
            "route_counts_checked",
        ]
        .iter()
        .any(|&key| v[key] != true)
    {
        return Err("invalid Ref2VA panel layout, memory or verification".into());
    }
    // Only fully interior video queries paired with interior video keys
    // may be skipped. Include partial audio/video and video/sheet blocks.
    let interior = (rows - 480) / 64 - (prefix + 414).div_ceil(64);
    let total = 56 * blocks * blocks;
    let min_visits = total - 56 * interior * interior;
    let visits = v["layer_visits"]
        .as_array()
        .filter(|l| l.len() == 50)
        .ok_or("missing Ref2VA layer route totals")?;
    let mut sum = 0u64;
    for n in visits {
        sum += n
            .as_u64()
            .filter(|x| (min_visits..=total).contains(x))
            .ok_or("impossible Ref2VA route coverage")?;
    }
    v["protected_blocks_per_head"] = json!(blocks - interior);
    v["mean_exact_block_fraction"] = json!(sum as f64 / (total * 50) as f64);
    Ok(
        json!({"schema_version":"0.2","kind":"ref2va_first_prediction_not_a_render","rows":rows,(key):v}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video_kitchen::report;
    fn fixture() -> Value {
        json!({"shape":[1312,736,120],"padded":124,"input":"ref2va-two-test-patterns-cat-seed12345-step1",
            "rows":36313,"prefix_rows":528,"reference_rows":480,"vision_tokens":480,"layers":50,"tile":4096,
            "attention":"ck-sol-tiled","baseline":"Rank4x4","candidate":"PanelsQS","preloaded":2,"streamed":48,
            "compact":true,"reuse_v":true,"shared_bytes":639927008,"scratch_bytes":2310849248u64,
            "hidden_values":195218688,"video_values":34891*96,"audio_values":414*32,"route_counts":1590400,
            "layer_visits":vec![9033472;50],"route_counts_checked":true,"counts_exact":true,"hidden_exact":true,
            "video_exact":true,"audio_exact":true,"euler_updates":0})
    }
    #[test]
    fn multimodal_rows_routes_and_workspace() -> Result<()> {
        assert_eq!(workspace(35337), (623178416, 2252812976));
        assert_eq!(workspace(37321), (662663904, 2377626336));
        let log = format!("TPES_CK_REF_PANELS {}\n", fixture());
        let r = report(log.as_bytes())?;
        assert_eq!(r["rows"], 36313);
        assert_eq!(r["ref_panels"]["mean_exact_block_fraction"], 0.5);
        assert_eq!(r["ref_panels"]["protected_blocks_per_head"], 24);
        assert!(report(log.repeat(2).as_bytes()).is_err());
        let layout = json!({"shape":[1312,736,120],"padded":124,"rows":35337,"heads":56,"elements":35337*7168,
            "input":"fl2va-cat-seed12345-step1-block0-post-rope","exact":true,"warmup":5,"runs":20,"gemm":"Rank4x4",
            "exact_block_fraction":0.25,"baseline_ms":{"samples":vec![201.;20]},"tiled_ms":{"samples":vec![200.;20]}});
        let fl = format!("TPES_CK_LAYOUT {layout}\n");
        assert!(report(fl.as_bytes()).is_ok());
        assert!(report((log + &fl).as_bytes()).is_err());
        Ok(())
    }
    #[test]
    fn dual_requires_same_gemm_and_compact_baseline() -> Result<()> {
        let mut v = fixture();
        v["baseline"] = json!("PanelsQS");
        v["baseline_packing"] = json!("v");
        v["ck_packing"] = json!("kv");
        v["baseline_shared_bytes"] = v["shared_bytes"].clone();
        v["baseline_scratch_bytes"] = v["scratch_bytes"].clone();
        v["shared_bytes"] = json!(379355872);
        v["scratch_bytes"] = json!(2050278112);
        v["saved_bytes"] = json!(260571136);
        v["baseline_io_tile"] = json!(639927008 / (5376 * 4 * 16) * 16);
        v["io_tile"] = json!(379355872 / (5376 * 4 * 16) * 16);
        let log = format!("TPES_CK_REF_DUAL {v}\n");
        let r = report(log.as_bytes())?;
        assert_eq!(r["ref_dual_workspace"]["saved_bytes"], 260571136);
        assert!(r.get("ref_panels").is_none());
        assert!(report(format!("{log}TPES_CK_REF_PANELS {}\n", fixture()).as_bytes()).is_err());
        assert!(parse(v.clone(), Probe::Panels).is_err());
        assert!(parse(fixture(), Probe::Dual).is_err());
        for (key, bad) in [
            ("baseline", json!("Rank4x4")),
            ("baseline_packing", json!("separate")),
            ("ck_packing", json!("v")),
            ("saved_bytes", json!(260291584)),
            ("io_tile", json!(17168)),
            ("scratch_bytes", json!(2050278111)),
            ("baseline_shared_bytes", json!(639927007)),
        ] {
            let mut changed = v.clone();
            changed[key] = bad;
            assert!(parse(changed, Probe::Dual).is_err(), "{key}");
        }
        Ok(())
    }
    #[test]
    fn live_only_reuses_routing_storage_on_top_of_dual() -> Result<()> {
        let mut v = fixture();
        v["baseline"] = json!("PanelsQS");
        v["baseline_packing"] = json!("kv");
        v["ck_packing"] = json!("kv-live");
        v["baseline_shared_bytes"] = json!(379355872);
        v["baseline_scratch_bytes"] = json!(2050278112);
        v["shared_bytes"] = json!(346239712);
        v["scratch_bytes"] = json!(2017161952);
        v["saved_bytes"] = json!(33116160);
        v["baseline_io_tile"] = json!(17632);
        v["io_tile"] = json!(16096);
        let log = format!("TPES_CK_REF_SOL_LIVE {v}\n");
        let r = report(log.as_bytes())?;
        assert_eq!(r["ref_sol_live_workspace"]["saved_bytes"], 33116160);
        assert!(r.get("ref_dual_workspace").is_none());
        assert!(report(log.repeat(2).as_bytes()).is_err());
        assert!(parse(v.clone(), Probe::Dual).is_err());
        for (key, bad) in [
            ("ck_packing", json!("kv")),
            ("baseline_packing", json!("v")),
            ("baseline", json!("Rank4x4")),
            ("saved_bytes", json!(260571136)),
            ("io_tile", json!(15632)),
            ("baseline_io_tile", json!(29744)),
            ("scratch_bytes", json!(2017161951)),
            ("counts_exact", json!(false)),
        ] {
            let mut changed = v.clone();
            changed[key] = bad;
            assert!(parse(changed, Probe::SolLive).is_err(), "{key}");
        }
        Ok(())
    }

    #[test]
    fn live_recomputes_pool_padding_when_prefix_crosses_576_blocks() -> Result<()> {
        // One extra prefix row moves the plan from 576 to 640 pooled slots.
        for (prefix, base, shared, saved) in [
            (1079u64, 384_864_256u64, 351_748_096u64, 33_116_160u64),
            (1080, 390_112_688, 353_326_512, 36_786_176),
        ] {
            let mut v = fixture();
            let rows = 35_785 + prefix;
            let n = rows.div_ceil(64);
            let private = n * 64 * 7168 * 6 + 4096 * (5376 * 2 + 14336 + 4 * (14336 / 64 + 64 + 1));
            v["prefix_rows"] = json!(prefix);
            v["rows"] = json!(rows);
            v["route_counts"] = json!(50 * 56 * n);
            v["hidden_values"] = json!(rows * 5376);
            v["baseline"] = json!("PanelsQS");
            v["baseline_packing"] = json!("kv");
            v["ck_packing"] = json!("kv-live");
            v["baseline_shared_bytes"] = json!(base);
            v["baseline_scratch_bytes"] = json!(base + private);
            v["shared_bytes"] = json!(shared);
            v["scratch_bytes"] = json!(shared + private);
            v["saved_bytes"] = json!(saved);
            v["baseline_io_tile"] = json!(base / (5376 * 4 * 16) * 16);
            v["io_tile"] = json!(shared / (5376 * 4 * 16) * 16);
            assert_eq!(
                parse(v, Probe::SolLive)?["ref_sol_live_workspace"]["saved_bytes"],
                saved
            );
        }
        Ok(())
    }

    #[test]
    fn reject_partial_reference_checks() {
        for (key, value) in [
            ("euler_updates", json!(1)),
            ("prefix_rows", json!(5280)),
            ("streamed", json!(47)),
            ("counts_exact", json!(false)),
            ("hidden_exact", json!(false)),
            ("audio_exact", json!(false)),
            ("route_counts", json!(1590399)),
            ("shared_bytes", json!(639927009)),
            ("layer_visits", json!(vec![9033472; 49])),
            ("layer_visits", json!(vec![18066945; 50])),
            ("layer_visits", json!(vec![1; 50])),
        ] {
            let mut v = fixture();
            v[key] = value;
            assert!(parse(v, Probe::Panels).is_err(), "{key}");
        }
    }
}
