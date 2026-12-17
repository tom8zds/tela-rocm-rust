//! Compare two normalizations plus one gated residual. Tile medians estimate
//! only these operations. A separate run times an entire resident CK block.
use crate::{json, metrics, video_kitchen::event_stats, Result, Value};
use std::io::BufRead;

const MODES: [&str; 4] = ["Copy", "Direct", "Cached", "Fused"];

pub(super) fn timings(v: &Value, modes: [&str; 4]) -> Result<Value> {
    let baseline = modes[0];
    if v["order"] != "balanced4"
        || v["warmup"] != 5
        || v["runs"] != 20
        || v["timed_checked"] != true
    {
        return Err("expected four balanced, checked video series".into());
    }
    let mut out = json!({});
    for name in modes {
        out[name] = event_stats(&v[name], 20)?;
        if name == baseline {
            continue;
        }
        let savings: Vec<_> = v[baseline]["samples"]
            .as_array()
            .unwrap()
            .iter()
            .zip(v[name]["samples"].as_array().unwrap())
            .map(|(a, b)| a.as_f64().unwrap() - b.as_f64().unwrap())
            .collect();
        let base = out[baseline]["median"].as_f64().unwrap();
        let ms = out[name]["median"].as_f64().unwrap();
        out[name]["reduction_pct"] = json!(100. * (base - ms) / base);
        out[name]["paired_median_saving_ms"] = metrics::stats(&savings)["median"].clone();
        out[name]["faster_rounds"] = json!(savings.iter().filter(|&&x| x > 0.).count());
    }
    Ok(out)
}

pub(super) fn resident_block(v: &Value, modes: [&str; 4]) -> Result<Value> {
    let visits = v["visits"]
        .as_u64()
        .filter(|&n| (56 * (553 * 553 - 546 * 546)..=56 * 553 * 553).contains(&n))
        .ok_or("invalid SOL visit total")?;
    if v["width"] != 5376
        || v["input"] != "fl2va-cat-seed12345-step1-block0"
        || v["shape"] != json!([1312, 736, 120])
        || v["padded"] != 124
        || v["rows"] != 35337
        || v["tile"] != 4096
        || v["elements"] != 35337 * 5376
        || v["attention"] != "ck-sol-tiled"
        || v["gemm"] != "PanelsQS"
        || v["ck_packing"] != "kv-live"
        || v["reuse_v"] != true
        || v["scratch_bytes"] != 1966006960
        || v["route_counts"] != 56 * 553
        || v["counts_exact"] != true
        || v["exact"] != true
        || v["verified_passes"] != 3
    {
        return Err("unverified CK video block".into());
    }
    Ok(
        json!({"kind":"resident_first_block_not_a_render","rows":35337,"attention":v["attention"],
                "gemm":v["gemm"],"ck_packing":v["ck_packing"],"exact":true,"counts_exact":true,"scratch_bytes":v["scratch_bytes"],
                "exact_block_fraction":visits as f64/(56.*553.*553.),"hip_ms":timings(v,modes)?}),
    )
}

pub(super) fn report(reader: impl BufRead) -> Result<Value> {
    let mut tiles = json!({});
    let mut series = None;
    let mut block = None;
    for line in reader.lines() {
        let line = line?;
        if line.contains("TPES_VIDEO_ROPE ") || line.contains("TPES_CK_ROPE_BLOCK ") {
            return Err("keep split/RoPE and normalization logs separate".into());
        }
        if let Some((_, raw)) = line.split_once("TPES_VIDEO_NORM_TILE ") {
            let v: Value = serde_json::from_str(raw.trim())?;
            let rows = v["rows"]
                .as_u64()
                .filter(|r| matches!(r, 4096 | 2569))
                .ok_or("invalid normalization tile")?
                .to_string();
            let id = v["series"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or("missing norm tile series")?;
            if v["width"] != 5376
                || v["input"] != "synthetic-modulated-video-tile"
                || v["start"] != 3
                || v["slots"] != 4
                || ["norm1_exact", "norm2_exact", "residual_exact", "guards"]
                    .iter()
                    .any(|&k| v[k] != true)
                || tiles.get(&rows).is_some()
                || series.replace(id.to_owned()).is_some_and(|old| old != id)
            {
                return Err("unverified, duplicate or mixed norm tiles".into());
            }
            tiles[rows] = timings(&v, MODES)?;
        } else if let Some((_, raw)) = line.split_once("TPES_CK_NORM_BLOCK ") {
            let v: Value = serde_json::from_str(raw.trim())?;
            if block.is_some() {
                return Err("duplicate normalization block".into());
            }
            block = Some(resident_block(&v, MODES)?);
        }
    }
    if let Some(result) = block {
        if series.is_some() {
            return Err("keep synthetic tiles and real block logs separate".into());
        }
        return Ok(result);
    }
    if tiles.get("4096").is_none() || tiles.get("2569").is_none() {
        return Err("need both norm tile sizes".into());
    }
    let mut estimated = json!({});
    for name in MODES {
        let ms = 8. * tiles["4096"][name]["median"].as_f64().unwrap()
            + tiles["2569"][name]["median"].as_f64().unwrap();
        estimated[name] = json!(ms);
    }
    Ok(
        json!({"kind":"weighted_norm_tile_medians_not_a_block","rows":35337,"tile_hip_ms":tiles,"estimated_norm_ms":estimated}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn line(rows: u64) -> String {
        let mut v = if rows == 35337 {
            json!({"input":"fl2va-cat-seed12345-step1-block0","shape":[1312,736,120],"padded":124,"tile":4096,
            "elements":35337*5376,"attention":"ck-sol-tiled","gemm":"PanelsQS","ck_packing":"kv-live","reuse_v":true,
            "scratch_bytes":1966006960,"route_counts":30968,"visits":4281326,"counts_exact":true,"exact":true,"verified_passes":3})
        } else {
            json!({"input":"synthetic-modulated-video-tile","series":"test-a","start":3,"slots":4,
            "norm1_exact":true,"norm2_exact":true,"residual_exact":true,"guards":true})
        };
        v["rows"] = json!(rows);
        v["width"] = json!(5376);
        v["order"] = json!("balanced4");
        v["timed_checked"] = json!(true);
        v["warmup"] = json!(5);
        v["runs"] = json!(20);
        for (i, name) in MODES.iter().enumerate() {
            let base = if rows == 2569 { 5. } else { 10. };
            let mut values = vec![base - i as f64; 20];
            if i == 3 {
                values[0] = base + 1.;
            }
            v[*name] = json!({"samples":values,"median":-10.});
        }
        let tag = if rows == 35337 {
            "TPES_CK_NORM_BLOCK"
        } else {
            "TPES_VIDEO_NORM_TILE"
        };
        format!("test ... {tag} {v}\n")
    }
    #[test]
    fn distinguishes_synthetic_weights_and_real_block() -> Result<()> {
        let tiles = line(4096) + &line(2569);
        let estimate = report(tiles.as_bytes())?;
        assert_eq!(estimate["estimated_norm_ms"]["Copy"], 85.);
        assert_eq!(estimate["estimated_norm_ms"]["Fused"], 58.);
        let real = line(35337);
        let b = report(real.as_bytes())?;
        assert_eq!(b["exact_block_fraction"], 0.25);
        assert_eq!(b["hip_ms"]["Fused"]["paired_median_saving_ms"], 3.);
        assert_eq!(b["hip_ms"]["Fused"]["faster_rounds"], 19);
        assert_eq!(b["hip_ms"]["Direct"]["reduction_pct"], 10.);
        assert!(report((tiles + &real).as_bytes()).is_err());
        Ok(())
    }
    #[test]
    fn rejects_bad_verification_and_measurements() {
        let tiles = line(2569) + &line(4096);
        let real = line(35337);
        assert!(report(line(4096).as_bytes()).is_err());
        for log in [&tiles, &real] {
            assert!(report(log.repeat(2).as_bytes()).is_err());
            for (a, b) in [
                ("balanced4", "fixed"),
                ("timed_checked\":true", "timed_checked\":false"),
                ("samples\":[", "samples\":[0,"),
                ("Cached", "Unknown"),
            ] {
                assert!(log.contains(a));
                assert!(report(log.replacen(a, b, 1).as_bytes()).is_err(), "{a}");
            }
        }
        for (a, b) in [
            ("test-a", "test-b"),
            ("guards\":true", "guards\":false"),
            ("residual_exact\":true", "residual_exact\":false"),
        ] {
            assert!(report(tiles.replacen(a, b, 1).as_bytes()).is_err(), "{a}");
        }
        for (a, b) in [
            ("30968", "30967"),
            ("kv-live", "kv"),
            ("4281326", "3"),
            ("counts_exact\":true", "counts_exact\":false"),
            ("PanelsQS", "Rank4x4"),
        ] {
            assert!(report(real.replacen(a, b, 1).as_bytes()).is_err(), "{a}");
        }
    }
}
