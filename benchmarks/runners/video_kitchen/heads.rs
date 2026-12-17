//! Matched SOL head-pilot probes only. Timings include sampling; errors on
//! held-out rows use the same exclusion mask for all uniform controls.
use super::{event_stats, json, quality, BTreeMap, Result, Value};

const CASES: [&str; 4] = ["tau_1", "tau_1_top4", "tau_1_top8", "tau_0.5"];
const TIERS: [&str; 6] = [
    "tau_1",
    "tau_0.5",
    "tau_0",
    "zero12_half0",
    "zero0_half32",
    "zero12_half20",
];
const EPS: f64 = 1e-10;

fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|x| x.is_finite() && *x >= 0.)
        .ok_or_else(|| "missing or invalid head probe value".into())
}

pub(super) fn insert(
    probes: &mut BTreeMap<&'static str, Value>,
    v: Value,
    tiered: bool,
) -> Result<()> {
    let tau = v["tau"].as_f64();
    let budget = v["budget"].as_u64().ok_or("missing SOL pilot budget")?;
    let key = if tiered {
        number(&v["held_out_routing_sse"])?;
        match (tau, budget, v["zero_heads"].as_u64()) {
            (Some(1.), 0, None) if v["zero_heads"].is_null() => TIERS[0],
            (Some(0.5), 0, None) if v["zero_heads"].is_null() => TIERS[1],
            (Some(0.), 0, None) if v["zero_heads"].is_null() => TIERS[2],
            (Some(1.), 12, Some(12)) => TIERS[3],
            (Some(1.), 32, Some(0)) => TIERS[4],
            (Some(1.), 32, Some(12)) => TIERS[5],
            _ => return Err("unknown SOL tier case".into()),
        }
    } else {
        if !v["zero_heads"].is_null() {
            return Err("threshold tier in full-key comparison".into());
        }
        match (tau, budget) {
            (Some(1.), 0) => CASES[0],
            (Some(1.), 4) => CASES[1],
            (Some(1.), 8) => CASES[2],
            (Some(0.5), 0) => CASES[3],
            _ => return Err("unknown head pilot case".into()),
        }
    };
    let samples = if budget == 0 { 0 } else { 8 };
    if v["input"] != "fl2va-cat-seed12345-step1-block0-post-rope"
        || v.get("layer").is_some_and(|layer| layer != 0)
        || v.get("active_blocks").is_some_and(|b| {
            b != &if samples == 0 {
                json!([])
            } else {
                v["sample_blocks"].clone()
            }
        })
    {
        return Err("unexpected first-layer SOL pilot input".into());
    }
    insert_checked(probes, key, v, budget as usize, samples)
}

fn insert_checked(
    probes: &mut BTreeMap<&'static str, Value>,
    key: &'static str,
    mut v: Value,
    budget: usize,
    samples: usize,
) -> Result<()> {
    let adaptive = budget != 0;
    if v["shape"] != json!([1312, 736, 120])
        || v["rows"] != 35337
        || v["heads"] != 56
        || v["padded"] != 124
        || v["attention"] != "ck-sol-tiled"
        || v["gemm"].as_str().is_none_or(str::is_empty)
        || v["warmup"] != 5
        || v["runs"] != 20
        || v["sample_blocks"] != json!([41, 109, 177, 245, 313, 381, 449, 517])
        || v["held_out_rows"] != 34891 - 512
        || v["protected_rows"] != 448
        || v["protected_exact"] != true
        || v["routes_checked"] != true
        || v["mix_checked"] != adaptive
        || v["metadata_bytes"] != if adaptive { 448 } else { 0 }
    {
        return Err("invalid SOL pilot geometry or controls".into());
    }
    let picked = v["selected"]
        .as_array()
        .filter(|a| a.len() == budget)
        .ok_or("wrong number of promoted heads")?;
    let mut seen = [false; 56];
    for h in picked {
        let h = h.as_u64().filter(|&i| i < 56).ok_or("head out of range")? as usize;
        if std::mem::replace(&mut seen[h], true) {
            return Err("duplicate promoted head".into());
        }
    }
    quality(&v["video_vs_bf16_wmma"])?;
    number(&v["held_out_l2_vs_bf16"])?;
    let share = number(&v["held_out_routing_sse_share"])?;
    let best = number(&v["best_possible_sse_share"])?;
    let fraction = number(&v["exact_block_fraction"])?;
    let extra = number(&v["pilot_extra_fraction"])?;
    let total = number(&v["total_block_fraction"])?;
    // Each selected query block replays both its sparse and all-key list.
    // The sum can exceed one; it is work, not final routing coverage.
    let min_extra = samples as f64 / 553.;
    if fraction <= 0.
        || fraction > 1.
        || (fraction + extra - total).abs() > EPS
        || share > best + EPS
        || best > 1. + EPS
        || (adaptive && !(min_extra..=2. * min_extra).contains(&extra))
        || (!adaptive && (extra != 0. || share != 0. || best != 0.))
    {
        return Err("inconsistent SOL pilot error share or block accounting".into());
    }
    v["hip_ms"] = event_stats(&v["hip_ms"], 20)?;
    if probes.insert(key, v).is_some() {
        return Err("duplicate head pilot case".into());
    }
    Ok(())
}

pub(super) fn compare(probes: &mut BTreeMap<&'static str, Value>) -> Result<()> {
    if probes.is_empty() {
        return Ok(());
    }
    if probes.len() != CASES.len() {
        return Err("incomplete SOL pilot sweep".into());
    }
    let [base, four, eight, half] = CASES.map(|key| &probes[key]);
    let selected = |v: &Value| v["selected"].as_array().cloned().unwrap_or_default();
    if !selected(eight).starts_with(&selected(four))
        || four["pilot_extra_fraction"] != eight["pilot_extra_fraction"]
        || number(&half["exact_block_fraction"])? < number(&base["exact_block_fraction"])?
    {
        return Err("unmatched SOL head pilot controls".into());
    }
    for field in [
        "exact_block_fraction",
        "held_out_routing_sse_share",
        "best_possible_sse_share",
    ] {
        if number(&four[field])? + EPS < number(&base[field])?
            || number(&eight[field])? + EPS < number(&four[field])?
        {
            return Err("inconsistent nested SOL head sets".into());
        }
    }
    relative_metrics(probes)
}

pub(super) fn compare_tiers(probes: &mut BTreeMap<&'static str, Value>) -> Result<()> {
    if probes.is_empty() {
        return Ok(());
    }
    if probes.len() != TIERS.len() {
        return Err("incomplete SOL tier sweep".into());
    }
    let [base, half, zero, low, mid, mix] = TIERS.map(|key| &probes[key]);
    if !mid["selected"]
        .as_array()
        .unwrap()
        .starts_with(low["selected"].as_array().unwrap())
        || mid["selected"] != mix["selected"]
        || low["pilot_extra_fraction"] != mid["pilot_extra_fraction"]
        || mid["pilot_extra_fraction"] != mix["pilot_extra_fraction"]
    {
        return Err("unmatched tier pilot selections".into());
    }
    for field in ["held_out_routing_sse_share", "best_possible_sse_share"] {
        if mid[field] != mix[field] || number(&low[field])? > number(&mid[field])? + EPS {
            return Err("inconsistent SOL tier error shares".into());
        }
    }
    for path in [
        [base, half, zero],
        [base, low, mix],
        [base, mid, mix],
        [mid, half, zero],
        [low, mix, zero],
    ] {
        for pair in path.windows(2) {
            if number(&pair[0]["exact_block_fraction"])?
                > number(&pair[1]["exact_block_fraction"])? + EPS
            {
                return Err("nonmonotone SOL tier coverage".into());
            }
        }
    }
    tier_metrics(probes)
}

fn tier_metrics(probes: &mut BTreeMap<&'static str, Value>) -> Result<()> {
    let original = number(&probes["tau_1"]["held_out_routing_sse"])?;
    if original <= 0. {
        return Err("no baseline routing error for tier comparison".into());
    }
    for v in probes.values_mut() {
        let reduction = 1. - number(&v["held_out_routing_sse"])? / original;
        // Unselected heads use exactly the tau=1 control, so no mixed
        // strategy can eliminate more than the selected heads' original SSE.
        if !reduction.is_finite()
            || (v["budget"] != 0 && reduction > number(&v["held_out_routing_sse_share"])? + EPS)
        {
            return Err("inconsistent tier SSE reduction".into());
        }
        v["routing_sse_reduction_vs_tau_1"] = json!(reduction);
    }
    relative_metrics(probes)
}

fn relative_metrics(probes: &mut BTreeMap<&'static str, Value>) -> Result<()> {
    let base = &probes["tau_1"];
    let half = &probes["tau_0.5"];
    let gemm = base["gemm"].clone();
    let slow = number(&half["hip_ms"]["median"])?;
    let fast = number(&base["hip_ms"]["median"])?;
    let err = number(&half["held_out_l2_vs_bf16"])?;
    for v in probes.values_mut() {
        if v["gemm"] != gemm {
            return Err("mixed head pilot GEMM modes".into());
        }
        let ms = number(&v["hip_ms"]["median"])?;
        v["speedup_vs_tau_1"] = json!(fast / ms);
        v["speedup_vs_tau_0.5"] = json!(slow / ms);
        v["held_out_l2_delta_vs_tau_0.5"] = json!(number(&v["held_out_l2_vs_bf16"])? - err);
    }
    Ok(())
}

pub(super) type Depths = BTreeMap<u64, BTreeMap<&'static str, Value>>;
const DEPTH_CASES: [&str; 6] = ["tau_1", "tau_0.5", "tau_0", "pilot_2", "pilot_4", "pilot_8"];

pub(super) fn insert_depth(depths: &mut Depths, v: Value) -> Result<()> {
    let layer = v["layer"]
        .as_u64()
        .filter(|n| matches!(n, 0 | 24 | 49))
        .ok_or("unexpected SOL pilot depth")?;
    if v["input"] != "fl2va-cat-seed12345-step1-bf16-wmma-trajectory" {
        return Err("unexpected SOL pilot trajectory".into());
    }
    let active = &v["active_blocks"];
    let budget = v["budget"]
        .as_u64()
        .ok_or("missing SOL pilot depth budget")?;
    let tau = v["tau"].as_f64();
    let case = match (tau, budget) {
        (Some(1.), 0) => 0,
        (Some(0.5), 0) => 1,
        (Some(0.), 0) => 2,
        (Some(1.), 32) if active == &json!([109, 449]) => 3,
        (Some(1.), 32) if active == &json!([109, 245, 313, 449]) => 4,
        (Some(1.), 32) if active == &json!([41, 109, 177, 245, 313, 381, 449, 517]) => 5,
        _ => return Err("unexpected depth pilot selection".into()),
    };
    if (budget == 0 && (active != &json!([]) || !v["zero_heads"].is_null()))
        || (budget != 0 && v["zero_heads"] != 12)
    {
        return Err("invalid SOL depth tier allocation".into());
    }
    let samples = active.as_array().ok_or("missing active sample list")?.len();
    let pairs = v["pilot_pairs"]
        .as_u64()
        .ok_or("missing pilot pair count")?;
    let expected = pairs as f64 / (56. * 553. * 553.);
    if (expected - number(&v["pilot_extra_fraction"])?).abs() > EPS {
        return Err("incorrect SOL pilot overhead".into());
    }
    number(&v["held_out_routing_sse"])?;
    insert_checked(
        depths.entry(layer).or_default(),
        DEPTH_CASES[case],
        v,
        budget as usize,
        samples,
    )
}

pub(super) fn compare_depths(depths: &mut Depths) -> Result<()> {
    if depths.is_empty() {
        return Ok(());
    }
    if depths.len() != 3
        || depths
            .values()
            .any(|group| group.len() != DEPTH_CASES.len())
    {
        return Err("incomplete SOL pilot depth sweep".into());
    }
    let gemm = depths[&0]["tau_1"]["gemm"].clone();
    for group in depths.values_mut() {
        tier_metrics(group)?;
        let coverage = |key: &str| number(&group[key]["exact_block_fraction"]);
        let (lo, half, hi) = (coverage("tau_1")?, coverage("tau_0.5")?, coverage("tau_0")?);
        if group["tau_1"]["gemm"] != gemm || half < lo || hi < half {
            return Err("mixed GEMM or incompatible SOL depth controls".into());
        }
        let eight = &group["pilot_8"];
        let baseline = number(&eight["hip_ms"]["median"])?;
        let l2 = number(&eight["held_out_l2_vs_bf16"])?;
        let best = number(&eight["best_possible_sse_share"])?;
        let selection = eight["selected"].as_array().unwrap().clone();
        let mut previous = 0.;
        for key in &DEPTH_CASES[3..] {
            let v = group.get_mut(key).unwrap();
            let extra = number(&v["pilot_extra_fraction"])?;
            if !(lo..=hi).contains(&number(&v["exact_block_fraction"])?)
                || extra <= previous
                || number(&v["best_possible_sse_share"])? != best
            {
                return Err("inconsistent short pilot or control coverage".into());
            }
            previous = extra;
            let picked = v["selected"].as_array().unwrap();
            let strong = selection[..12]
                .iter()
                .filter(|h| picked[..12].contains(h))
                .count();
            let overlap = selection.iter().filter(|h| picked.contains(h)).count();
            v["top12_overlap_vs_8"] = json!(strong);
            v["top32_overlap_vs_8"] = json!(overlap);
            v["speedup_vs_8"] = json!(baseline / number(&v["hip_ms"]["median"])?);
            v["held_out_l2_delta_vs_8"] = json!(number(&v["held_out_l2_vs_bf16"])? - l2);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video_kitchen::report;

    fn fixture() -> String {
        let mut s = String::new();
        for (tau, k, time, fraction) in [
            (1., 0, 10., 0.25),
            (1., 4, 12., 0.3),
            (1., 8, 14., 0.35),
            (0.5, 0, 15., 0.4),
        ] {
            let extra = if k == 0 { 0. } else { 0.02 };
            let v = json!({"shape":[1312,736,120],"padded":124,"heads":56,"rows":35337,"input":"fl2va-cat-seed12345-step1-block0-post-rope",
                "attention":"ck-sol-tiled","gemm":"Rank4x4","tau":tau,"budget":k,"selected":(0..k).collect::<Vec<_>>(),
                "sample_blocks":[41,109,177,245,313,381,449,517],"held_out_rows":34379,"protected_rows":448,"protected_exact":true,
                "routes_checked":true,"mix_checked":k!=0,"metadata_bytes":if k==0{0}else{448},"warmup":5,"runs":20,"hip_ms":{"samples":vec![time;20]},
                "exact_block_fraction":fraction,"pilot_extra_fraction":extra,"total_block_fraction":fraction+extra,
                "held_out_l2_vs_bf16":0.09,"held_out_routing_sse_share":k as f64/16.,"best_possible_sse_share":k as f64/12.,
                "video_vs_bf16_wmma":{"relative_l2":0.08,"nan_count":0,"inf_count":0}});
            s += &format!("TPES_CK_HEADS {v}\n");
        }
        s
    }
    #[test]
    fn pilot_depths_require_same_holdout_and_per_layer_controls() -> Result<()> {
        let template = fixture();
        let seed: Value = serde_json::from_str(
            template
                .lines()
                .next()
                .unwrap()
                .strip_prefix("TPES_CK_HEADS ")
                .unwrap(),
        )?;
        let mut log = String::new();
        for layer in [0, 24, 49] {
            for (tau, active, coverage, sse, ms) in [
                (1., json!([]), 0.25, 100., 100.),
                (0.5, json!([]), 0.38, 50., 120.),
                (0., json!([]), 0.52, 20., 155.),
                (1., json!([109, 449]), 0.34, 42., 110.),
                (1., json!([109, 245, 313, 449]), 0.36, 41., 115.),
                (
                    1.,
                    json!([41, 109, 177, 245, 313, 381, 449, 517]),
                    0.35,
                    40.,
                    125.,
                ),
            ] {
                let mut v = seed.clone();
                let count = active.as_array().unwrap().len();
                let pairs = count * 56 * 700;
                let extra = pairs as f64 / (56. * 553. * 553.);
                v["layer"] = json!(layer);
                v["input"] = json!("fl2va-cat-seed12345-step1-bf16-wmma-trajectory");
                v["active_blocks"] = active;
                v["pilot_pairs"] = json!(pairs);
                v["tau"] = json!(tau);
                v["exact_block_fraction"] = json!(coverage);
                v["pilot_extra_fraction"] = json!(extra);
                v["total_block_fraction"] = json!(coverage + extra);
                v["held_out_routing_sse"] = json!(sse);
                v["hip_ms"] = json!({"samples":vec![ms+layer as f64;20]});
                if count > 0 {
                    let shift = usize::from(count == 2);
                    v["selected"] = json!((shift..32 + shift).collect::<Vec<_>>());
                    v["budget"] = json!(32);
                    v["zero_heads"] = json!(12);
                    v["mix_checked"] = json!(true);
                    v["metadata_bytes"] = json!(448);
                    v["held_out_routing_sse_share"] = json!(0.8);
                    v["best_possible_sse_share"] = json!(0.9);
                }
                log += &format!("TPES_CK_PILOT_DEPTH {v}\n");
            }
        }
        let data = report(log.as_bytes())?;
        let mid = &data["sol_pilot_depths"]["24"]["pilot_2"];
        assert_eq!(mid["speedup_vs_8"], 149. / 134.);
        assert_eq!(mid["speedup_vs_tau_0.5"], 144. / 134.);
        assert_eq!(mid["top12_overlap_vs_8"], 11);
        assert_eq!(mid["top32_overlap_vs_8"], 31);
        assert_eq!(
            data["sol_pilot_depths"]["49"]["pilot_8"]["hip_ms"]["median"],
            174.
        );
        assert!(report(log.split_once('\n').unwrap().1.as_bytes()).is_err());
        assert!(report(log.repeat(2).as_bytes()).is_err());
        for (from, to) in [
            ("[109,449]", "[41,449]"),
            ("34379", "34763"),
            ("pilot_pairs\":78400", "pilot_pairs\":78401"),
            ("layer\":24", "layer\":25"),
            ("Rank4x4", "Vector"),
            ("zero_heads\":12", "zero_heads\":32"),
            ("step1-bf16-wmma-trajectory", "step1-block0-post-rope"),
        ] {
            assert!(log.contains(from));
            assert!(
                report(log.replacen(from, to, 1).as_bytes()).is_err(),
                "{from}"
            );
        }
        Ok(())
    }

    #[test]
    fn tiers_require_matching_masks_and_measured_error() -> Result<()> {
        let template = fixture();
        let mut v: Value = serde_json::from_str(
            template
                .lines()
                .next()
                .unwrap()
                .strip_prefix("TPES_CK_HEADS ")
                .unwrap(),
        )?;
        let mut log = String::new();
        for (tau, k, z, fraction, sse) in [
            (1., 0, None, 0.25, 100.),
            (0.5, 0, None, 0.38, 44.),
            (0., 0, None, 0.52, 20.),
            (1., 12, Some(12), 0.31, 75.),
            (1., 32, Some(0), 0.32, 54.),
            (1., 32, Some(12), 0.35, 39.),
        ] {
            let extra = if k == 0 { 0. } else { 0.02 };
            v["tau"] = json!(tau);
            v["budget"] = json!(k);
            v["zero_heads"] = json!(z);
            v["selected"] = json!((0..k).collect::<Vec<_>>());
            v["mix_checked"] = json!(k > 0);
            v["metadata_bytes"] = json!(if k == 0 { 0 } else { 448 });
            v["exact_block_fraction"] = json!(fraction);
            v["pilot_extra_fraction"] = json!(extra);
            v["total_block_fraction"] = json!(fraction + extra);
            v["held_out_routing_sse_share"] = json!(k as f64 / 40.);
            v["best_possible_sse_share"] = json!(k as f64 / 36.);
            v["held_out_routing_sse"] = json!(sse);
            log += &format!("TPES_CK_TIERS {v}\n");
        }
        let r = report((log.clone() + &template).as_bytes())?;
        assert_eq!(
            r["sol_tiers"]["zero12_half20"]["routing_sse_reduction_vs_tau_1"],
            0.61
        );
        assert_eq!(
            r["sol_tiers"]["zero12_half0"]["routing_sse_reduction_vs_tau_1"],
            0.25
        );
        assert_eq!(r["sol_heads"].as_object().unwrap().len(), 4);
        assert!(report(log.split_once('\n').unwrap().1.as_bytes()).is_err());
        for (from, to) in [
            ("zero_heads\":12", "zero_heads\":0"),
            ("[0,1,2,3,4,5", "[1,0,2,3,4,5"),
            ("held_out_routing_sse\":75.0", "held_out_routing_sse\":65.0"),
            ("100.0", "0.0"),
            ("39.0", "null"),
            ("0.52", "0.10"),
        ] {
            assert!(
                report(log.replacen(from, to, 1).as_bytes()).is_err(),
                "{from}"
            );
        }
        Ok(())
    }
    #[test]
    fn paired_controls_and_pilot_accounting() -> Result<()> {
        let log = fixture();
        let r = report(log.as_bytes())?;
        let four = &r["sol_heads"]["tau_1_top4"];
        assert_eq!(four["speedup_vs_tau_0.5"], 1.25);
        assert_eq!(four["held_out_l2_delta_vs_tau_0.5"], 0.);
        assert!(report(log.repeat(2).as_bytes()).is_err());
        assert!(report(log.split_once('\n').unwrap().1.as_bytes()).is_err());
        for (from, to) in [
            ("34379", "34891"),
            ("0.02", "0.0"),
            ("[0,1,2,3]", "[0,0,2,3]"),
            ("[0,1,2,3]", "[0,1,2,9]"),
            ("Rank4x4", "Panels"),
            ("mix_checked\":true", "mix_checked\":false"),
            ("routes_checked\":true", "routes_checked\":false"),
            ("pilot_extra_fraction\":0.0", "pilot_extra_fraction\":0.01"),
            (
                "held_out_routing_sse_share\":0.25",
                "held_out_routing_sse_share\":0.99",
            ),
        ] {
            assert!(
                report(log.replacen(from, to, 1).as_bytes()).is_err(),
                "{from}"
            );
        }
        Ok(())
    }
}
