//! Matched 35,337-row W4A8 projection probes. The cost model assumes the
//! four weight sets stay resident for 25 steps, with a single initial pack.
//! Activation-only sweeps share one packed weight set and exclude its setup.
use crate::{json, video_kitchen::event_stats, Result, Value};
use std::{collections::BTreeMap, io::BufRead};
const KERNELS: [&str; 3] = ["Vector", "Rank4x4", "Panels"];
const ACTIVATIONS: [&str; 3] = ["Panels", "PanelsQ", "PanelsQS"];
const SHAPES: [(&str, usize, usize); 4] = [
    ("attn.qkv_proj", 21504, 5376),
    ("attn.out_proj", 5376, 7168),
    ("mlp.fc1", 28672, 5376),
    ("mlp.fc2", 5376, 14336),
];
const TILES: [(usize, usize); 2] = [(4096, 8), (2569, 1)];
fn projection(v: &Value) -> Result<(&str, usize, usize)> {
    let name = v["projection"].as_str().ok_or("missing projection")?;
    let key = name
        .strip_prefix("model.diffusion_model.")
        .unwrap_or(name)
        .strip_prefix("blocks.0.")
        .ok_or("expected block 0")?;
    SHAPES
        .iter()
        .find(|&&(field, _, _)| field == key)
        .map(|&(_, n, k)| (name, n, k))
        .ok_or_else(|| "wrong H3 projection".into())
}
fn median(v: &Value) -> Result<f64> {
    event_stats(v, 20)?["median"]
        .as_f64()
        .ok_or_else(|| "unresolved timing".into())
}

fn rejected(v: &Value) -> Result<Option<u64>> {
    v.get("rejected_rounds")
        .map(|r| {
            r.as_u64()
                .filter(|n| *n <= 5)
                .ok_or_else(|| "invalid projection retry count".into())
        })
        .transpose()
}

pub fn report(reader: impl BufRead) -> Result<Value> {
    let mut activation_run = None;
    let mut packed = BTreeMap::new();
    let mut retries = BTreeMap::new();
    let mut seen = BTreeMap::new();
    let mut dims = BTreeMap::new();
    let mut sums = [[0f64; 4]; 3];
    for line in reader.lines() {
        let line = line?;
        if let Some((_, raw)) = line.split_once("TPES_VIDEO_PACK ") {
            let v: Value = serde_json::from_str(raw.trim())?;
            let (name, n, k) = projection(&v)?;
            retries.insert(format!("{name}/pack"), rejected(&v)?);
            if v["bytes"] != n * k / 2
                || packed
                    .insert(name.to_owned(), median(&v["hip_ms"])?)
                    .is_some()
            {
                return Err("duplicate or invalid weight pack".into());
            }
            continue;
        }
        let (activation, raw) = if let Some((_, raw)) = line.split_once("TPES_VIDEO_ACTIVATION ") {
            (true, raw)
        } else if let Some((_, raw)) = line.split_once("TPES_VIDEO_RANK ") {
            (false, raw)
        } else {
            continue;
        };
        if activation_run
            .replace(activation)
            .is_some_and(|prior| prior != activation)
        {
            return Err("mixed projection and activation sweeps".into());
        }
        let kernels = if activation { ACTIVATIONS } else { KERNELS };
        let v: Value = serde_json::from_str(raw.trim())?;
        let (name, n, k) = projection(&v)?;
        let index = kernels
            .iter()
            .position(|&s| v["kernel"] == s)
            .ok_or("unknown video kernel")?;
        let (tile, count) = TILES
            .iter()
            .copied()
            .find(|&(tile, count)| v["tile"] == tile && v["tiles"] == count)
            .ok_or("incorrect tile multiplicity")?;
        if v["rows"] != 35337
            || v["warmup"] != 5
            || v["runs"] != 20
            || v["exact"] != true
            || v["synthetic_input"] != true
            || v["n"] != n
            || v["k"] != k
        {
            return Err("invalid five-second projection run".into());
        }
        let group = v["group"]
            .as_u64()
            .filter(|g| matches!(g, 64 | 128 | 256))
            .ok_or("invalid group")?;
        let rank = v["rank"]
            .as_u64()
            .filter(|r| (8..=64).contains(r) && r % 8 == 0)
            .ok_or("invalid rank")?;
        if dims
            .insert(name.to_owned(), (group, rank))
            .is_some_and(|old| old != (group, rank))
        {
            return Err("inconsistent quantization parameters".into());
        }
        let misses = rejected(&v)?;
        if activation
            && (group != 256
                || v["activation_bytes"] != tile * k
                || v["scale_bytes"] != tile * (k / 256) * 4
                || v["layout_checked"] != true
                || v["verified_passes"] != 2
                || misses.is_none())
        {
            return Err("unverified activation layout or storage size".into());
        }
        if retries
            .insert(format!("{name}/{tile}"), misses)
            .is_some_and(|old| old != misses)
        {
            return Err("inconsistent projection retry counts".into());
        }
        let mut phases = json!({});
        for (i, key) in ["prepare_ms", "down_ms", "gemm_up_ms", "total_ms"]
            .iter()
            .enumerate()
        {
            phases[*key] = event_stats(&v[*key], 20)?;
            sums[index][i] += phases[*key]["median"].as_f64().unwrap() * count as f64;
        }
        if seen
            .insert(format!("{name}/{tile}/{}", kernels[index]), phases)
            .is_some()
        {
            return Err("duplicate tile measurement".into());
        }
    }
    let activation = activation_run.ok_or("no video projection measurements")?;
    if (activation && !packed.is_empty())
        || (!activation && (packed.len() != 4 || packed.keys().ne(dims.keys())))
        || dims.len() != 4
        || seen.len() != 24
        || !SHAPES
            .iter()
            .all(|(field, _, _)| dims.keys().any(|name| name.ends_with(field)))
    {
        return Err("incomplete or mixed projection/pack data".into());
    }
    if activation {
        let mut estimated = json!({});
        for (i, kernel) in ACTIVATIONS.iter().enumerate() {
            let [prepare, down, gemm, total] = sums[i];
            estimated[*kernel] = json!({"prepare_ms":prepare,"down_ms":down,"gemm_up_ms":gemm,
                "projection_ms":total,"saving_ms_vs_panels":sums[0][3]-total,"speedup_vs_panels":sums[0][3]/total,
                "prepare_delta_ms":prepare-sums[0][0],"gemm_up_delta_ms":gemm-sums[0][2]});
        }
        return Ok(
            json!({"kind":"weighted_activation_tile_medians_not_a_render","rows":35337,
            "pack_included":false,"baseline":"Panels","projections":estimated,"tile_stats":seen,
            "rejected_rounds_by_group":retries}),
        );
    }
    let packing: f64 = packed.values().sum();
    let mut estimated = json!({});
    for (i, kernel) in KERNELS.iter().enumerate() {
        let [prepare, down, gemm, total] = sums[i];
        let pack = if i == 2 { packing } else { 0. };
        estimated[*kernel] = json!({"prepare_ms":prepare,"down_ms":down,"gemm_up_ms":gemm,"projection_ms":total,"pack_once_ms":pack,
            "resident_ms_per_call_25_steps":total+pack/25.,"saving_ms_per_call_vs_vector_25_steps":sums[0][3]-total-pack/25.});
    }
    // Compare the pack against Rank4x4 so the down-projection speedup
    // never counts towards the return on reordering the INT4 codes.
    let gain = sums[1][3] - sums[2][3];
    let break_even = (gain > 0.).then(|| (packing / gain).ceil());
    Ok(
        json!({"kind":"weighted_tile_medians_not_a_render","rows":35337,"rejected_rounds_by_group":retries,"pack_by_projection_ms":packed,"projections":estimated,
        "panel_break_even_calls_vs_rank4x4":break_even,"tile_stats":seen}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    fn fixture(panel: f64) -> String {
        let mut log = String::new();
        for (field, n, k) in SHAPES {
            let projection = format!("blocks.0.{field}");
            let times = |x: f64| json!({"samples":vec![x;20]});
            let pack = json!({"projection":projection,"bytes":n*k/2,"hip_ms":times(10.)});
            log += &format!("TPES_VIDEO_PACK {pack}\n");
            for (tile, tiles) in TILES {
                for (kernel, ms) in KERNELS.into_iter().zip([12., 10., panel]) {
                    let v = json!({"projection":projection,"kernel":kernel,"n":n,"k":k,"rank":32,"group":256,"tile":tile,"tiles":tiles,"warmup":5,"runs":20,"exact":true,"synthetic_input":true,"rows":35337,"prepare_ms":times(1.),"down_ms":times(2.),"gemm_up_ms":times(ms-3.),"total_ms":times(ms)});
                    log += &format!("TPES_VIDEO_RANK {v}\n");
                }
            }
        }
        log
    }
    #[test]
    fn activation_sweep_includes_quantization_and_rejects_mixed_layouts() -> Result<()> {
        let mut log = String::new();
        let times = |ms: f64| json!({"samples":vec![ms;20]});
        for (name, n, k) in SHAPES {
            for (tile, tiles) in TILES {
                for (kernel, prepare, gemm) in [
                    ("Panels", 1., 7.),
                    ("PanelsQ", 2., 6.),
                    ("PanelsQS", 2., 5.),
                ] {
                    let v = json!({"projection":format!("blocks.0.{name}"),"kernel":kernel,"n":n,"k":k,"group":256,"rank":32,
                        "tile":tile,"tiles":tiles,"activation_bytes":tile*k,"scale_bytes":tile*k/64,"layout_checked":true,"verified_passes":2,
                        "rows":35337,"synthetic_input":true,"exact":true,"warmup":5,"runs":20,"rejected_rounds":0,
                        "prepare_ms":times(prepare),"down_ms":times(2.),"gemm_up_ms":times(gemm),"total_ms":times(prepare+gemm+2.)});
                    log += &format!("TPES_VIDEO_ACTIVATION {v}\n");
                }
            }
        }
        let result = report(log.as_bytes())?;
        assert_eq!(result["pack_included"], false);
        let p = &result["projections"];
        assert_eq!(p["PanelsQ"]["speedup_vs_panels"], 1.);
        assert_eq!(p["PanelsQS"]["projection_ms"], 324.);
        assert_eq!(p["PanelsQS"]["prepare_delta_ms"], 36.);
        assert_eq!(p["PanelsQS"]["gemm_up_delta_ms"], -72.);
        assert_eq!(p["PanelsQS"]["saving_ms_vs_panels"], 36.);
        assert!(report((log.clone() + &fixture(8.)).as_bytes()).is_err());
        assert!(report(log.split_once('\n').unwrap().1.as_bytes()).is_err());
        assert!(report(log.repeat(2).as_bytes()).is_err());
        for (a, b) in [
            ("layout_checked\":true", "layout_checked\":false"),
            ("verified_passes\":2", "verified_passes\":1"),
            ("activation_bytes\":22020096", "activation_bytes\":22020100"),
            ("scale_bytes\":344064", "scale_bytes\":344065"),
            ("PanelsQS", "Rank4x4"),
            ("group\":256", "group\":128"),
        ] {
            assert!(log.contains(a));
            assert!(report(log.replacen(a, b, 1).as_bytes()).is_err(), "{a}");
        }
        Ok(())
    }
    #[test]
    fn accounts_for_tail_and_one_time_pack() -> Result<()> {
        let log = fixture(9.);
        let r = report(log.as_bytes())?;
        assert_eq!(r["projections"]["Panels"]["projection_ms"], 324.);
        let counts = log.replace("\"runs\":20", "\"runs\":20,\"rejected_rounds\":2");
        assert_eq!(
            report(counts.as_bytes())?["rejected_rounds_by_group"]["blocks.0.attn.qkv_proj/2569"],
            2
        );
        for n in [1, 6] {
            assert!(report(
                counts
                    .replacen("rejected_rounds\":2", &format!("rejected_rounds\":{n}"), 1)
                    .as_bytes()
            )
            .is_err());
        }
        assert_eq!(
            r["projections"]["Panels"]["resident_ms_per_call_25_steps"],
            325.6
        );
        assert_eq!(r["panel_break_even_calls_vs_rank4x4"], 2.);
        assert!(report(fixture(11.).as_bytes())?["panel_break_even_calls_vs_rank4x4"].is_null());
        assert!(report(log.replace("2569", "2560").as_bytes()).is_err());
        assert!(report(log.replace("true", "false").as_bytes()).is_err());
        assert!(report(log.repeat(2).as_bytes()).is_err());
        assert!(report(log.split_once('\n').unwrap().1.as_bytes()).is_err());
        Ok(())
    }
}
