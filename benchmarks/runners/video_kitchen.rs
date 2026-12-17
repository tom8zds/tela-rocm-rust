//! Keep single-layer attention results separate from complete block probes.
use crate::{json, metrics, Result, Value};
use std::{collections::BTreeMap, io::BufRead};

mod heads;
mod panels;
mod reference_panels;

const MODES: [&str; 3] = ["bf16-wmma", "ck-int8", "ck-sol"];
fn quality(v: &Value) -> Result<()> {
    if v["nan_count"] != 0
        || v["inf_count"] != 0
        || !v["relative_l2"]
            .as_f64()
            .is_some_and(|x| x >= 0. && x.is_finite())
    {
        return Err("missing or nonfinite attention quality data".into());
    }
    Ok(())
}

pub(crate) fn event_stats(series: &Value, runs: usize) -> Result<Value> {
    let samples = series["samples"]
        .as_array()
        .filter(|v| v.len() == runs)
        .ok_or("incomplete HIP events")?
        .iter()
        .map(|s| {
            s.as_f64()
                .filter(|x| x.is_finite() && *x > 0.)
                .ok_or("bad HIP time")
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(metrics::stats(&samples))
}

fn layout_probe(v: &Value, dense: bool) -> Result<Value> {
    let (name, tiled_name, speed) = if dense {
        ("ck-int8", "ck-int8-tiled", "speedup_vs_ck_int8")
    } else {
        ("ck-sol", "ck-sol-tiled", "speedup_vs_ck_sol")
    };
    // Original SOL probes predate explicit layout names. Dense probes must
    // always identify both modes and compute every query/key pair.
    if (dense || v.get("baseline").is_some() || v.get("tiled").is_some())
        && (v["baseline"] != name || v["tiled"] != tiled_name)
    {
        return Err("mismatched attention layout pair".into());
    }
    if v["shape"] != json!([1312, 736, 120])
        || v["padded"] != 124
        || v["rows"] != 35337
        || v["heads"] != 56
        || v["elements"] != 35337 * 56 * 128
        || v["input"] != "fl2va-cat-seed12345-step1-block0-post-rope"
        || v["exact"] != true
        || v["warmup"] != 5
        || v["runs"] != 20
        || v["gemm"].as_str().is_none()
        || !v["exact_block_fraction"]
            .as_f64()
            .is_some_and(|f| f > 0. && f <= 1. && (!dense || f == 1.))
    {
        return Err("invalid CK layout probe".into());
    }
    let base = event_stats(&v["baseline_ms"], 20)?;
    let tiled = event_stats(&v["tiled_ms"], 20)?;
    Ok(
        json!({"gemm":v["gemm"],"exact":true,"elements":v["elements"],"exact_block_fraction":v["exact_block_fraction"],
        (format!("{name}_ms")):base,(format!("{tiled_name}_ms")):tiled,(speed):base["median"].as_f64().unwrap()/tiled["median"].as_f64().unwrap()}),
    )
}

// Load or dispatch schedule: require the same tiled layout, both pre/post checks,
// and identical live routes. Always compare within one tau, never across it.
fn schedule_probe(mut v: Value, dispatch: bool) -> Result<(&'static str, Value)> {
    let key = match v["tau"].as_f64() {
        Some(1.) => "tau_1",
        Some(0.5) => "tau_0.5",
        _ => return Err("unexpected SOL staging threshold".into()),
    };
    if v["shape"] != json!([1312, 736, 120])
        || v["padded"] != 124
        || v["rows"] != 35337
        || v["heads"] != 56
        || v["elements"] != 35337 * 56 * 128
        || v["input"] != "fl2va-cat-seed12345-step1-block0-post-rope"
        || v["attention"] != "ck-sol-tiled"
        || v["gemm"].as_str().is_none_or(str::is_empty)
        || v["workspace_bytes"] != 876868272
        || v["warmup"] != 5
        || v["runs"] != 20
        || v["exact"] != true
        || v["routes_exact"] != true
        || v["verified_passes"] != 2
        || !v["exact_block_fraction"]
            .as_f64()
            .is_some_and(|f| f > 0. && f <= 1.)
    {
        return Err("invalid SOL staging setup, routes or output".into());
    }
    let base = event_stats(&v["baseline_ms"], 20)?;
    let median = base["median"]
        .as_f64()
        .ok_or("invalid SOL baseline median")?;
    let names = if dispatch {
        let jobs = 56 * 553u64;
        if v["jobs"] != jobs
            || v["table_bytes"] != jobs * 4
            || v["order_exact"] != true
            || ["head_moved", "group8_moved"]
                .iter()
                .any(|&key| !v[key].as_u64().is_some_and(|n| n <= jobs))
        {
            return Err("invalid SOL dispatch table or order".into());
        }
        // With 56 heads every launch (including the last nine blocks)
        // divides evenly into quarters. Count visits, not elapsed time.
        let visits = v["baseline_visits"]
            .as_u64()
            .filter(|&n| n >= jobs && n <= jobs * 553)
            .ok_or("invalid SOL dispatch visits")?;
        let coverage = visits as f64 / (jobs * 553) as f64;
        if (v["exact_block_fraction"].as_f64().unwrap() - coverage).abs() > 1e-10
            || v["baseline_moved"] != 0
        {
            return Err("SOL dispatch coverage does not match visits".into());
        }
        let quarter = jobs / 4;
        for name in ["baseline", "head", "group8"] {
            let tail = v[format!("{name}_tail_visits")]
                .as_u64()
                .ok_or("missing SOL dispatch tail visits")?;
            if v[format!("{name}_visits")] != visits
                || !(quarter..=quarter * 553).contains(&tail)
                || tail > visits
                || !(3 * quarter..=3 * quarter * 553).contains(&(visits - tail))
            {
                return Err("invalid SOL dispatch visit distribution".into());
            }
            v[format!("{name}_tail_fraction")] = json!(tail as f64 / visits as f64);
        }
        ["head", "group8"]
    } else {
        ["batch", "prefetch"]
    };
    for name in names {
        let field = format!("{name}_ms");
        let stats = event_stats(&v[&field], 20)?;
        let ms = stats["median"]
            .as_f64()
            .ok_or("invalid SOL candidate median")?;
        let wins = v["baseline_ms"]["samples"]
            .as_array()
            .unwrap()
            .iter()
            .zip(v[&field]["samples"].as_array().unwrap())
            .filter(|(a, b)| b.as_f64() < a.as_f64())
            .count();
        v[format!("{name}_speedup")] = json!(median / ms);
        v[format!("{name}_faster_rounds")] = json!(wins);
        v[field] = stats;
    }
    v["baseline_ms"] = base;
    Ok((key, v))
}

fn staged_pair(v: &Value) -> Result<(u64, &str)> {
    let layer = v["layer"]
        .as_u64()
        .filter(|&n| n < 2)
        .ok_or("invalid staged layer")?;
    let mode = v["attention"].as_str().ok_or("missing attention mode")?;
    let tiled = match mode {
        "ck-int8" => "ck-int8-tiled",
        "ck-sol" => "ck-sol-tiled",
        "bf16-wmma" => "bf16-wmma",
        _ => return Err("invalid staged attention".into()),
    };
    if v["input"] != "fl2va-cat-seed12345-step1-bf16-wmma-trajectory"
        || v["shape"] != json!([1312, 736, 120])
        || v["rows"] != 35337
        || v["padded"] != 124
        || v["elements"] != 35337 * 5376
        || v["tile"] != 4096
        || v["preloaded"] != 2
        || v["candidate_attention"] != tiled
        || v["baseline"] != "Vector"
        || [
            "reuse_v",
            "rank4x4",
            "panels_pinned",
            "panels_streamed",
            "exact",
        ]
        .iter()
        .any(|&k| v[k] != true)
    {
        return Err("staged comparison lacks a matching full block".into());
    }
    Ok((layer, mode))
}

// Four matched first-block checks. These bytes sum requested HIP buffer sizes,
// not the device peak. Keep the same tile, weight format and V reuse policy.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WorkspaceProbe {
    V,
    Kv,
    SolLive,
}
fn compact_probe(v: &Value, probe: WorkspaceProbe) -> Result<&str> {
    let dual = probe != WorkspaceProbe::V;
    let mode = v["attention"]
        .as_str()
        .ok_or("missing compact attention mode")?;
    let dense = match mode {
        "ck-int8" | "ck-int8-tiled" => true,
        "ck-sol" | "ck-sol-tiled" => false,
        _ => return Err("unknown compact attention mode".into()),
    };
    if v["shape"] != json!([1312, 736, 120])
        || v["rows"] != 35337
        || v["padded"] != 124
        || v["input"] != "fl2va-cat-seed12345-step1-block0-with-heads"
        || v["kernel"] != if dual { "PanelsQS" } else { "Panels" }
        || v["tile"] != 4096
        || v["elements"] != 35337 * 5376
        || v["video_values"] != 34891 * 96
        || v["audio_values"] != 414 * 32
        || [
            "embedding_exact",
            "block_exact",
            "heads_exact",
            "reuse_v",
            "allocations_checked",
        ]
        .iter()
        .any(|&k| v[k] != true)
        || !v["exact_block_fraction"]
            .as_f64()
            .is_some_and(|r| r > 0. && r <= 1. && (!dense || r == 1.))
    {
        return Err("invalid compact video block or output heads".into());
    }
    let bytes = |field: &str| {
        v[field]
            .as_u64()
            .ok_or_else(|| format!("missing compact probe size {field}"))
    };
    let a = bytes("baseline_shared_bytes")?;
    let b = bytes("compact_shared_bytes")?;
    let saved = bytes("saved_bytes")?;
    // V-only compact is the baseline of the dual probe. Dense K has no
    // padding, SOL uses 64-row padding and moves the route offsets too.
    if dual {
        let (base_shared, moved) = if probe == WorkspaceProbe::SolLive {
            if dense || v["baseline_packing"] != "kv" || v["ck_packing"] != "kv-live" {
                return Err("expected dual-to-live SOL comparison".into());
            }
            // FP32 query means and producer V stats are unused. At 553
            // blocks the list alone fits all the preprocessing scratch.
            let inactive = 56 * 128 * 4 * (576 + 1);
            let scratch = 56 * 128 * 4 * (576 + 2);
            (369_488_560, inactive + scratch)
        } else if dense {
            (515_057_760, 35337 * 7168)
        } else {
            (623_178_416, 35392 * 7168)
        };
        if v["baseline_reuses_q"] != true
            || v["packed_k_in_q"] != true
            || v["route_counts_checked"] != if dense { 0 } else { 56 * 553 }
            || a != base_shared
            || saved != moved
            || bytes("baseline_io_tile")? != a / (5376 * 4 * 16) * 16
            || bytes("baseline_bytes")? != 1_629_634_560 + a
        {
            return Err("invalid dual Q layout or route verification".into());
        }
    } else if saved < 35392 * 7168 || a < 34891 * 5376 * 4 || v["packed_k_in_q"] == true {
        return Err("invalid original compact baseline".into());
    }
    if a.checked_sub(b) != Some(saved)
        || bytes("baseline_bytes")?.checked_sub(bytes("compact_bytes")?) != Some(saved)
        || bytes("compact_bytes")? <= b
        || b < 4096 * 28672 * 2
        || b >= 34891 * 5376 * 4
        || bytes("io_tile")? != b / (5376 * 4 * 16) * 16
    {
        return Err("inconsistent compact projection or scratch size".into());
    }
    Ok(mode)
}

const ROUTES: [&str; 4] = ["all_keys", "tau_0", "tau_0.5", "tau_1"];

fn route(mut v: Value) -> Result<(&'static str, Value)> {
    let key = match (v["all_keys"].as_bool(), v.get("tau")) {
        (Some(true), Some(Value::Null)) => ROUTES[0],
        (Some(false), Some(t)) => match t.as_f64() {
            Some(0.) => ROUTES[1],
            Some(0.5) => ROUTES[2],
            Some(1.) => ROUTES[3],
            _ => return Err("unknown SOL threshold".into()),
        },
        _ => return Err("inconsistent all-key mode".into()),
    };
    if v["shape"] != json!([1312, 736, 120])
        || v["rows"] != 35337
        || v["padded"] != 124
        || v["heads"] != 56
        || v["input"] != "fl2va-cat-seed12345-step1-block0-post-rope"
        || v["warmup"] != 5
        || v["runs"] != 20
        || v["protected_exact"] != true
        || v["protected_rows"] != 448
    {
        return Err("invalid SOL threshold setup or protected output".into());
    }
    for field in ["quality_vs_bf16_wmma", "quality_vs_sol_all_keys"] {
        quality(&v[field])?;
    }
    if key == ROUTES[0]
        && (v["exact_block_fraction"].as_f64() != Some(1.)
            || v["quality_vs_sol_all_keys"]["relative_l2"].as_f64() != Some(0.))
    {
        return Err("invalid all-key control".into());
    }
    v["hip_ms"] = event_stats(&v["hip_ms"], 20)?;
    Ok((key, v))
}

// Spatial diagnostics use video rows only and the tiled SOL implementation.
// Never mix their errors with the earlier whole-sequence threshold sweep.
fn spatial_probe(mut v: Value) -> Result<(String, Value)> {
    let band = v["band"]
        .as_u64()
        .filter(|b| matches!(b, 0 | 4 | 8))
        .ok_or("invalid query band")?;
    let tau = match v["tau"].as_f64() {
        Some(0.5) => "0.5",
        Some(1.) => "1",
        _ => return Err("unexpected spatial threshold".into()),
    };
    let bytes = if band == 0 { 0 } else { (35337 + 2 * 553) * 4 };
    if v["shape"] != json!([1312, 736, 120])
        || v["rows"] != 35337
        || v["padded"] != 124
        || v["heads"] != 56
        || v["elements"] != 35337 * 56 * 128
        || v["map_bytes"] != bytes
        || v["input"] != "fl2va-cat-seed12345-step1-block0-post-rope"
        || v["attention"] != "ck-sol-tiled"
        || v["gemm"].as_str().is_none_or(str::is_empty)
        || v["protected_rows"] != 448
        || v["warmup"] != 5
        || v["runs"] != 20
        || ["all_keys_exact", "routes_checked", "protected_exact"]
            .iter()
            .any(|&k| v[k] != true)
        || !v["exact_block_fraction"]
            .as_f64()
            .is_some_and(|r| r > 0. && r <= 1.)
    {
        return Err("invalid spatial SOL setup, routing or all-key control".into());
    }
    for key in ["video_vs_bf16_wmma", "video_vs_sol_all_keys"] {
        quality(&v[key])?;
    }
    v["hip_ms"] = event_stats(&v["hip_ms"], 20)?;
    Ok((format!("tau_{tau}/band_{band}"), v))
}

fn compare_spatial(probes: &mut BTreeMap<String, Value>) -> Result<()> {
    if probes.is_empty() {
        return Ok(());
    }
    if probes.len() != 6 {
        return Err("incomplete spatial SOL sweep".into());
    }
    // The six possible keys are unique and validated by spatial_probe.
    let gemm = probes["tau_1/band_0"]["gemm"].clone();
    for band in [0, 4, 8] {
        let mut previous = 1.;
        for tau in ["0.5", "1"] {
            let base = &probes[&format!("tau_{tau}/band_0")];
            let ms = base["hip_ms"]["median"]
                .as_f64()
                .ok_or("missing raster timing")?;
            let fraction = base["exact_block_fraction"].as_f64().unwrap();
            let l2 = base["video_vs_bf16_wmma"]["relative_l2"].as_f64().unwrap();
            let v = probes.get_mut(&format!("tau_{tau}/band_{band}")).unwrap();
            let routed = v["exact_block_fraction"].as_f64().unwrap();
            if v["gemm"] != gemm || routed > previous {
                return Err("mixed GEMM or nonmonotone spatial routing".into());
            }
            previous = routed;
            v["speedup_vs_raster"] = json!(
                ms / v["hip_ms"]["median"]
                    .as_f64()
                    .ok_or("missing spatial timing")?
            );
            v["exact_fraction_delta"] = json!(routed - fraction);
            v["video_l2_delta_vs_raster"] =
                json!(v["video_vs_bf16_wmma"]["relative_l2"].as_f64().unwrap() - l2);
        }
    }
    Ok(())
}

pub fn report(reader: impl BufRead) -> Result<Value> {
    let mut groups: BTreeMap<String, BTreeMap<String, Value>> = BTreeMap::new();
    let mut layout = None;
    let mut dense_layout = None;
    let mut staging = BTreeMap::new();
    let mut dispatch = BTreeMap::new();
    let mut staged = BTreeMap::new();
    let mut transfer = BTreeMap::new();
    let mut reference = None;
    let mut compact = BTreeMap::new();
    let mut dual = BTreeMap::new();
    let mut live = BTreeMap::new();
    let mut routes = BTreeMap::new();
    let mut spatial = BTreeMap::new();
    let mut pilots = BTreeMap::new();
    let mut tiers = BTreeMap::new();
    let mut pilot_depths = heads::Depths::new();
    for line in reader.lines() {
        let line = line?;
        let schedule = line
            .split_once("TPES_CK_DISPATCH ")
            .map(|(_, p)| (true, p))
            .or_else(|| line.split_once("TPES_CK_STAGING ").map(|(_, p)| (false, p)));
        if let Some((is_dispatch, payload)) = schedule {
            let (key, v) = schedule_probe(serde_json::from_str(payload.trim())?, is_dispatch)?;
            let target = if is_dispatch {
                &mut dispatch
            } else {
                &mut staging
            };
            if target.insert(key, v).is_some() {
                return Err("duplicate SOL schedule result".into());
            }
            continue;
        }
        if let Some((_, payload)) = line.split_once("TPES_CK_PILOT_DEPTH ") {
            heads::insert_depth(&mut pilot_depths, serde_json::from_str(payload.trim())?)?;
            continue;
        }
        if let Some((_, payload)) = line.split_once("TPES_CK_HEADS ") {
            heads::insert(&mut pilots, serde_json::from_str(payload.trim())?, false)?;
            continue;
        }
        if let Some((_, payload)) = line.split_once("TPES_CK_TIERS ") {
            heads::insert(&mut tiers, serde_json::from_str(payload.trim())?, true)?;
            continue;
        }
        if let Some((_, payload)) = line.split_once("TPES_CK_SPATIAL ") {
            let (key, v) = spatial_probe(serde_json::from_str(payload.trim())?)?;
            if spatial.insert(key, v).is_some() {
                return Err("duplicate spatial SOL comparison".into());
            }
            continue;
        }
        if let Some((_, payload)) = line.split_once("TPES_CK_TAU ") {
            let (key, v) = route(serde_json::from_str(payload.trim())?)?;
            if routes.insert(key, v).is_some() {
                return Err("duplicate SOL threshold".into());
            }
            continue;
        }
        let memory = line
            .split_once("TPES_CK_COMPACT ")
            .map(|(_, p)| (WorkspaceProbe::V, p))
            .or_else(|| {
                line.split_once("TPES_CK_DUAL ")
                    .map(|(_, p)| (WorkspaceProbe::Kv, p))
            })
            .or_else(|| {
                line.split_once("TPES_CK_SOL_LIVE ")
                    .map(|(_, p)| (WorkspaceProbe::SolLive, p))
            });
        if let Some((probe, payload)) = memory {
            let v: Value = serde_json::from_str(payload.trim())?;
            let mode = compact_probe(&v, probe)?.to_owned();
            let target = match probe {
                WorkspaceProbe::V => &mut compact,
                WorkspaceProbe::Kv => &mut dual,
                WorkspaceProbe::SolLive => &mut live,
            };
            if target.insert(mode, v).is_some() {
                return Err("duplicate compact comparison".into());
            }
            continue;
        }
        if let Some((probe, payload)) = reference_panels::record(&line) {
            if reference.is_some() {
                return Err("duplicate Ref2VA panel comparison".into());
            }
            reference = Some(reference_panels::parse(
                serde_json::from_str(payload.trim())?,
                probe,
            )?);
            continue;
        }
        if let Some((_, payload)) = line.split_once("TPES_CK_PANEL_TRANSFER ") {
            let (mode, v) = panels::parse(serde_json::from_str(payload.trim())?)?;
            if transfer.insert(mode, v).is_some() {
                return Err("duplicate panel transfer comparison".into());
            }
            continue;
        }
        if let Some((_, payload)) = line.split_once("TPES_CK_STAGED ") {
            let v: Value = serde_json::from_str(payload.trim())?;
            let (layer, mode) = staged_pair(&v)?;
            if staged.insert(format!("{layer}/{mode}"), v).is_some() {
                return Err("duplicate staged comparison".into());
            }
            continue;
        }
        let pair = line
            .split_once("TPES_CK_DENSE_LAYOUT ")
            .map(|(_, p)| (true, p))
            .or_else(|| line.split_once("TPES_CK_LAYOUT ").map(|(_, p)| (false, p)));
        if let Some((dense, payload)) = pair {
            let target = if dense {
                &mut dense_layout
            } else {
                &mut layout
            };
            if target.is_some() {
                return Err("duplicate CK layout probe".into());
            }
            *target = Some(layout_probe(&serde_json::from_str(payload.trim())?, dense)?);
            continue;
        }
        let (block, payload) = if let Some((_, s)) = line.split_once("TPES_CK_ATTN ") {
            (false, s)
        } else if let Some((_, s)) = line.split_once("TPES_CK_BLOCK ") {
            (true, s)
        } else {
            continue;
        };
        let v: Value = serde_json::from_str(payload.trim())?;
        if v["shape"] != json!([1312, 736, 120]) || v["rows"] != 35337 || v["padded"] != 124 {
            return Err("unexpected video workload".into());
        }
        let (key, mode, kernel, runs, warmup) = if block {
            if v["input"] != "fl2va-cat-seed12345-step1-bf16-wmma-trajectory"
                || v["tile"] != 4096
                || v["reuse_v"] != true
            {
                return Err("unexpected block setup".into());
            }
            let depth = v["layer"]
                .as_u64()
                .filter(|d| matches!(d, 0 | 24 | 49))
                .ok_or("unexpected block depth")?;
            for segment in ["text", "audio", "video"] {
                quality(&v["relative_to_bf16_wmma"][segment])?;
            }
            (
                format!("block_{depth}"),
                &v["attention"],
                &v["kernel"],
                5,
                3,
            )
        } else {
            if v["input"] != "fl2va-cat-seed12345-step1-block0-post-rope" || v["heads"] != 56 {
                return Err("unexpected attention setup".into());
            }
            quality(&v["quality_vs_bf16_wmma"])?;
            quality(&v["prefix_quality"])?;
            ("attention".to_owned(), &v["mode"], &v["gemm"], 20, 5)
        };
        let mode = mode
            .as_str()
            .filter(|m| MODES.contains(m))
            .ok_or("unknown attention mode")?;
        // Older complete-block probes did not capture the routing table.
        if !block || v.get("exact_block_fraction").is_some() {
            let fraction = v["exact_block_fraction"]
                .as_f64()
                .ok_or("missing routed fraction")?;
            if !(fraction > 0. && fraction <= 1.) || (mode != "ck-sol" && fraction != 1.) {
                return Err("invalid exact block fraction".into());
            }
        }
        let kernel = kernel.as_str().ok_or("missing GEMM mode")?;
        if v["runs"] != runs || v["warmup"] != warmup {
            return Err("incomplete event series".into());
        }
        let timings = event_stats(&v["hip_ms"], runs)?;
        let group = groups.entry(key).or_default();
        if group.contains_key(mode) || group.values().any(|p| p["gemm"] != kernel) {
            return Err("duplicate mode or mixed GEMM implementations".into());
        }
        group.insert(mode.into(),json!({"gemm":kernel,"hip_ms":timings,"quality_vs_bf16_wmma":if block{&v["relative_to_bf16_wmma"]}else{&v["quality_vs_bf16_wmma"]},"prefix_quality":v["prefix_quality"],"exact_block_fraction":v["exact_block_fraction"],"workspace_bytes":v["workspace_bytes"]}));
    }
    heads::compare(&mut pilots)?;
    heads::compare_tiers(&mut tiers)?;
    heads::compare_depths(&mut pilot_depths)?;
    compare_spatial(&mut spatial)?;
    if !routes.is_empty() {
        let mut last = 1.;
        let mut baseline = 0.;
        for name in ROUTES {
            let mode = routes.get_mut(name).ok_or("missing SOL threshold")?;
            last = mode["exact_block_fraction"]
                .as_f64()
                .filter(|&f| f > 0. && f <= last)
                .ok_or("invalid or increasing routed fraction")?;
            let ms = mode["hip_ms"]["median"]
                .as_f64()
                .ok_or("missing SOL median")?;
            if name == ROUTES[0] {
                baseline = ms;
            }
            mode["speedup_vs_sol_all_keys"] = json!(baseline / ms);
        }
    }
    for (compact, modes) in [
        (&compact, &["ck-int8", "ck-sol"][..]),
        (&dual, &["ck-int8", "ck-sol"][..]),
        (&live, &["ck-sol"][..]),
    ] {
        if compact.is_empty() {
            continue;
        }
        if compact.len() != 2 * modes.len() {
            return Err("incomplete compact comparisons".into());
        }
        for &mode in modes {
            let tiled = &compact[&format!("{mode}-tiled")];
            for key in [
                "baseline_bytes",
                "compact_bytes",
                "saved_bytes",
                "compact_shared_bytes",
                "exact_block_fraction",
            ] {
                if compact[mode][key] != tiled[key] {
                    return Err("different layout budgets or route fractions".into());
                }
            }
        }
    }
    if let Some(first) = transfer.values().next() {
        if transfer.len() != 3 || transfer.values().any(|v| v["series"] != first["series"]) {
            return Err("incomplete or mixed panel transfer comparisons".into());
        }
    }
    if !staged.is_empty() && staged.len() != 6 {
        return Err("incomplete staged comparisons".into());
    }
    for cases in [&staging, &dispatch] {
        if cases.is_empty() {
            continue;
        }
        let one = cases.get("tau_1").ok_or("missing SOL schedule tau 1")?;
        let half = cases.get("tau_0.5").ok_or("missing SOL schedule tau 0.5")?;
        if one["gemm"] != half["gemm"]
            || one["exact_block_fraction"].as_f64() > half["exact_block_fraction"].as_f64()
        {
            return Err("mixed SOL schedule kernels or nonmonotone coverage".into());
        }
    }
    if groups.is_empty()
        && staging.is_empty()
        && dispatch.is_empty()
        && layout.is_none()
        && dense_layout.is_none()
        && staged.is_empty()
        && transfer.is_empty()
        && compact.is_empty()
        && dual.is_empty()
        && live.is_empty()
        && routes.is_empty()
        && spatial.is_empty()
        && pilots.is_empty()
        && tiers.is_empty()
        && pilot_depths.is_empty()
    {
        // Ref2VA includes visual prefix and fixed reference rows. Its shape
        // cannot be represented by the fixed 35,337-row FL2VA schema.
        return reference.ok_or_else(|| "no Comfy Kitchen video probe output".into());
    }
    if reference.is_some() {
        return Err("do not mix Ref2VA and FL2VA panel probes".into());
    }
    for group in groups.values_mut() {
        if group.len() != 3 {
            return Err("incomplete set of attention modes".into());
        }
        let baseline = group["bf16-wmma"]["hip_ms"]["median"].as_f64().unwrap();
        for entry in group.values_mut() {
            entry["speedup_vs_bf16_wmma"] =
                json!(baseline / entry["hip_ms"]["median"].as_f64().unwrap());
        }
    }
    Ok(
        json!({"schema_version":"0.2","kind":"first_step_probe_not_a_render","rows":35337,"probes":groups,"sol_layout":layout,"dense_layout":dense_layout,"staged_panels":staged,"panel_transfer":transfer,"compact_workspace":compact,"dual_workspace":dual,"sol_live_workspace":live,"sol_thresholds":routes,"sol_spatial":spatial,"sol_heads":pilots,"sol_tiers":tiers,"sol_pilot_depths":pilot_depths,"sol_staging":staging,"sol_dispatch":dispatch}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture(block: bool) -> String {
        let mut log = String::new();
        for (i, mode) in MODES.into_iter().enumerate() {
            let q = json!({"relative_l2":i as f64*0.01,"nan_count":0,"inf_count":0});
            let mut v = json!({"rows":35337,"shape":[1312,736,120],"padded":124,"heads":56,"kernel":"Vector","gemm":"Vector","mode":mode,"attention":mode,"exact_block_fraction":if i==2{0.2}else{1.},"prefix_quality":q,"quality_vs_bf16_wmma":q,"relative_to_bf16_wmma":{"audio":q,"text":q,"video":q},"reuse_v":true,"tile":4096,"layer":24});
            let (prefix, src, runs, warm) = if block {
                (
                    "TPES_CK_BLOCK",
                    "fl2va-cat-seed12345-step1-bf16-wmma-trajectory",
                    5,
                    3,
                )
            } else {
                (
                    "TPES_CK_ATTN",
                    "fl2va-cat-seed12345-step1-block0-post-rope",
                    20,
                    5,
                )
            };
            v["input"] = json!(src);
            v["runs"] = json!(runs);
            v["warmup"] = json!(warm);
            v["hip_ms"] = json!({"samples":vec![4.-i as f64;runs]});
            log += &format!("{prefix} {v}\n");
        }
        log
    }
    #[test]
    fn staging_requires_both_thresholds_and_identical_routes() -> Result<()> {
        let mut log = String::new();
        for (tau, fraction, baseline) in [(1., 0.25, 10.), (0.5, 0.38, 15.)] {
            let mut prefetch = vec![8.; 20];
            prefetch[3] = 10.;
            prefetch[6] = 16.;
            let v = json!({"shape":[1312,736,120],"padded":124,"rows":35337,"heads":56,"elements":253295616,
                "input":"fl2va-cat-seed12345-step1-block0-post-rope","gemm":"Rank4x4","attention":"ck-sol-tiled",
                "tau":tau,"exact_block_fraction":fraction,"workspace_bytes":876868272,"verified_passes":2,"exact":true,
                "routes_exact":true,"warmup":5,"runs":20,"baseline_ms":{"samples":vec![baseline;20]},
                "batch_ms":{"samples":vec![12.;20]},"prefetch_ms":{"samples":prefetch,"median":99.}});
            log += &format!("TPES_CK_STAGING {v}\n");
        }
        let r = report(log.as_bytes())?;
        let one = &r["sol_staging"]["tau_1"];
        let half = &r["sol_staging"]["tau_0.5"];
        assert_eq!(one["prefetch_speedup"], 1.25);
        assert_eq!(half["batch_speedup"], 1.25);
        assert_eq!(one["prefetch_faster_rounds"], 18);
        assert_eq!(half["prefetch_faster_rounds"], 19);
        assert_eq!(one["batch_faster_rounds"], 0);
        assert!(report(log.split_once('\n').unwrap().1.as_bytes()).is_err());
        assert!(report(log.repeat(2).as_bytes()).is_err());
        for (old, new) in [
            ("Rank4x4", "Panels"),
            ("routes_exact\":true", "routes_exact\":false"),
            ("verified_passes\":2", "verified_passes\":1"),
            ("0.25", "0.5"),
            ("876868272", "623178416"),
            ("253295616", "1"),
            ("8.0,8.0", "8.0"),
            ("12.0,12.0", "0.0,12.0"),
        ] {
            assert!(log.contains(old));
            assert!(
                report(log.replacen(old, new, 1).as_bytes()).is_err(),
                "{old}"
            );
        }
        Ok(())
    }
    #[test]
    fn dispatch_requires_valid_order_and_paired_thresholds() -> Result<()> {
        let mut log = String::new();
        for (tau, visits, baseline) in [(1., 4_000_000, 10.), (0.5, 6_000_000, 15.)] {
            let frac = visits as f64 / (56. * 553. * 553.);
            let v = json!({"shape":[1312,736,120],"padded":124,"rows":35337,"heads":56,"elements":253295616,
                "input":"fl2va-cat-seed12345-step1-block0-post-rope","gemm":"Rank4x4","attention":"ck-sol-tiled",
                "tau":tau,"exact_block_fraction":frac,"workspace_bytes":876868272,"verified_passes":2,"exact":true,
                "routes_exact":true,"warmup":5,"runs":20,"baseline_ms":{"samples":vec![baseline;20]},
                "order_exact":true,"jobs":30968,"table_bytes":123872,"head_moved":29900,"group8_moved":30000,"baseline_moved":0,
                "baseline_visits":visits,"head_visits":visits,"group8_visits":visits,
                "baseline_tail_visits":visits/4,"head_tail_visits":visits/5,"group8_tail_visits":visits/8,
                "head_ms":{"samples":vec![8.;20]},"group8_ms":{"samples":vec![12.;20]}});
            log += &format!("TPES_CK_DISPATCH {v}\n");
        }
        let r = report(log.as_bytes())?;
        assert_eq!(r["sol_dispatch"]["tau_1"]["head_speedup"], 1.25);
        assert_eq!(r["sol_dispatch"]["tau_1"]["group8_tail_fraction"], 0.125);
        assert_eq!(r["sol_dispatch"]["tau_1"]["group8_faster_rounds"], 0);
        assert_eq!(r["sol_dispatch"]["tau_0.5"]["group8_speedup"], 1.25);
        assert_eq!(r["sol_dispatch"]["tau_0.5"]["group8_faster_rounds"], 20);
        assert!(r["sol_staging"].as_object().unwrap().is_empty());
        assert!(report(log.lines().next().unwrap().as_bytes()).is_err());
        assert!(report(log.repeat(2).as_bytes()).is_err());
        for (old, new) in [
            ("order_exact\":true", "order_exact\":false"),
            ("routes_exact\":true", "routes_exact\":false"),
            ("123872", "123871"),
            ("30968", "30969"),
            ("29900", "30969"),
            ("head_visits\":4000000", "head_visits\":4000001"),
            ("head_tail_visits\":800000", "head_tail_visits\":10"),
            ("baseline_visits\":4000000", "baseline_visits\":3999999"),
            ("group8_ms", "prefetch_ms"),
            ("TPES_CK_DISPATCH", "TPES_CK_STAGING"),
            ("Rank4x4", "Panels"),
        ] {
            assert!(log.contains(old));
            assert!(
                report(log.replacen(old, new, 1).as_bytes()).is_err(),
                "{old}"
            );
        }
        Ok(())
    }
    #[test]
    fn layout_requires_whole_result_and_paired_events() -> Result<()> {
        let v = json!({"shape":[1312,736,120],"rows":35337,"padded":124,"heads":56,"elements":253295616,"input":"fl2va-cat-seed12345-step1-block0-post-rope","exact":true,"gemm":"Vector","exact_block_fraction":0.23,"runs":20,"warmup":5,"baseline_ms":{"samples":vec![12.;20]},"tiled_ms":{"samples":vec![8.;20]}});
        let log = format!("TPES_CK_LAYOUT {v}\n");
        assert_eq!(
            report(log.as_bytes())?["sol_layout"]["speedup_vs_ck_sol"],
            1.5
        );
        assert!(report(log.replace("true", "false").as_bytes()).is_err());
        assert!(report(log.repeat(2).as_bytes()).is_err());
        assert!(report(log.replace("253295616", "123").as_bytes()).is_err());
        let mut dense = v;
        dense["baseline"] = json!("ck-int8");
        dense["tiled"] = json!("ck-int8-tiled");
        assert!(report(format!("TPES_CK_DENSE_LAYOUT {dense}\n").as_bytes()).is_err());
        dense["exact_block_fraction"] = json!(1.);
        let both = format!("{log}TPES_CK_DENSE_LAYOUT {dense}\n");
        let r = report(both.as_bytes())?;
        assert_eq!(r["dense_layout"]["speedup_vs_ck_int8"], 1.5);
        assert_eq!(r["dense_layout"]["ck-int8-tiled_ms"]["n"], 20);
        assert!(report(both.replace("ck-int8-tiled", "ck-sol-tiled").as_bytes()).is_err());
        Ok(())
    }
    #[test]
    fn live_sol_uses_dual_baseline_and_route_counts() -> Result<()> {
        let mut log = String::new();
        for mode in ["ck-sol", "ck-sol-tiled"] {
            let v = json!({"input":"fl2va-cat-seed12345-step1-block0-with-heads","shape":[1312,736,120],"padded":124,
                "rows":35337,"tile":4096,"io_tile":15632,"baseline_io_tile":17168,
                "reuse_v":true,"attention":mode,"kernel":"PanelsQS","baseline_reuses_q":true,"packed_k_in_q":true,
                "baseline_packing":"kv","ck_packing":"kv-live","elements":35337*5376,"video_values":34891*96,
                "audio_values":414*32,"embedding_exact":true,"block_exact":true,"route_counts_checked":30968,"heads_exact":true,
                "allocations_checked":true,"exact_block_fraction":0.25102,"baseline_shared_bytes":369488560,"compact_shared_bytes":336372400,
                "baseline_bytes":1999123120,"compact_bytes":1966006960,"saved_bytes":33116160});
            log += &format!("TPES_CK_SOL_LIVE {v}\n");
        }
        let result = report(log.as_bytes())?;
        assert_eq!(
            result["sol_live_workspace"]["ck-sol-tiled"]["saved_bytes"],
            33_116_160
        );
        assert!(result["dual_workspace"].as_object().unwrap().is_empty());
        assert!(report(log.repeat(2).as_bytes()).is_err());
        assert!(report(log.split_once('\n').unwrap().1.as_bytes()).is_err());
        for (key, bad) in [
            ("kv-live", "kv"),
            ("ck-sol", "ck-int8"),
            ("33116160", "33116161"),
            ("30968", "0"),
            ("15632", "17168"),
            ("369488560", "623178416"),
            ("0.25102", "0.25101"),
            ("TPES_CK_SOL_LIVE", "TPES_CK_DUAL"),
        ] {
            assert!(log.contains(key));
            assert!(
                report(log.replacen(key, bad, 1).as_bytes()).is_err(),
                "{key}"
            );
        }
        Ok(())
    }

    #[test]
    fn dual_requires_v_only_baseline_and_padded_sol_k() -> Result<()> {
        let mut log = String::new();
        for mode in ["ck-int8", "ck-int8-tiled", "ck-sol", "ck-sol-tiled"] {
            let (a, b, r, counts) = if mode.starts_with("ck-sol") {
                (623_178_416u64, 369_488_560u64, 0.25, 30968)
            } else {
                (515_057_760, 261_762_144, 1., 0)
            };
            let v = json!({"input":"fl2va-cat-seed12345-step1-block0-with-heads","shape":[1312,736,120],"padded":124,
                "rows":35337,"tile":4096,"io_tile":b/(5376*4*16)*16,"baseline_io_tile":a/(5376*4*16)*16,
                "reuse_v":true,"attention":mode,"kernel":"PanelsQS","baseline_reuses_q":true,"packed_k_in_q":true,
                "elements":35337*5376,"video_values":34891*96,"audio_values":414*32,"embedding_exact":true,"block_exact":true,
                "route_counts_checked":counts,"heads_exact":true,"allocations_checked":true,"exact_block_fraction":r,"baseline_shared_bytes":a,"compact_shared_bytes":b,
                "baseline_bytes":a+1629634560,"compact_bytes":b+1629634560,"saved_bytes":a-b});
            log += &format!("TPES_CK_DUAL {v}\n");
        }
        let result = report(log.as_bytes())?;
        assert_eq!(
            result["dual_workspace"]["ck-int8-tiled"]["compact_bytes"],
            1891396704
        );
        assert_eq!(
            result["dual_workspace"]["ck-sol"]["compact_bytes"],
            1999123120
        );
        assert!(result["compact_workspace"].as_object().unwrap().is_empty());
        assert!(report(log.split_once('\n').unwrap().1.as_bytes()).is_err());
        assert!(report(log.repeat(2).as_bytes()).is_err());
        for (a, b) in [
            ("TPES_CK_DUAL", "TPES_CK_COMPACT"),
            ("253689856", "253295616"),
            ("12160", "12176"),
            ("30968", "0"),
            ("PanelsQS", "Panels"),
            ("packed_k_in_q\":true", "packed_k_in_q\":false"),
            ("baseline_reuses_q\":true", "baseline_reuses_q\":false"),
            ("2144692320", "2144692321"),
        ] {
            assert!(log.contains(a));
            assert!(report(log.replace(a, b).as_bytes()).is_err(), "{a}");
        }
        Ok(())
    }

    #[test]
    fn compact_requires_all_modes_and_matched_savings() -> Result<()> {
        let mut log = String::new();
        for mode in ["ck-int8", "ck-int8-tiled", "ck-sol", "ck-sol-tiled"] {
            let (a, b, r) = if mode.starts_with("ck-sol") {
                (876868272u64, 623178416u64, 0.25)
            } else {
                (776982528, 515057760, 1.)
            };
            let v = json!({"input":"fl2va-cat-seed12345-step1-block0-with-heads","shape":[1312,736,120],"padded":124,
                "rows":35337,"tile":4096,"io_tile":b/(5376*4*16)*16,"reuse_v":true,"attention":mode,"kernel":"Panels",
                "elements":35337*5376,"video_values":34891*96,"audio_values":414*32,"embedding_exact":true,"block_exact":true,
                "heads_exact":true,"allocations_checked":true,"exact_block_fraction":r,"baseline_shared_bytes":a,"compact_shared_bytes":b,
                "baseline_bytes":a+1600000000,"compact_bytes":b+1600000000,"saved_bytes":a-b});
            log += &format!("TPES_CK_COMPACT {v}\n");
        }
        assert_eq!(
            report(log.as_bytes())?["compact_workspace"]["ck-sol"]["saved_bytes"],
            253689856
        );
        assert!(report(log.repeat(2).as_bytes()).is_err());
        assert!(report(log.split_once('\n').unwrap().1.as_bytes()).is_err());
        for (from, to) in [
            ("23936", "4096"),
            ("heads_exact\":true", "heads_exact\":false"),
            ("253689856", "253689855"),
            ("0.25", "0.22"),
            ("776982528", "800000000"),
        ] {
            assert!(
                report(log.replacen(from, to, 1).as_bytes()).is_err(),
                "{from}"
            );
        }
        Ok(())
    }
    #[test]
    fn staged_requires_every_layer_and_storage_pair() -> Result<()> {
        let mut log = String::new();
        for layer in [0, 1] {
            for (base, candidate) in [
                ("bf16-wmma", "bf16-wmma"),
                ("ck-int8", "ck-int8-tiled"),
                ("ck-sol", "ck-sol-tiled"),
            ] {
                let v = json!({"input":"fl2va-cat-seed12345-step1-bf16-wmma-trajectory","shape":[1312,736,120],"padded":124,
                    "rows":35337,"layer":layer,"tile":4096,"reuse_v":true,"preloaded":2,"attention":base,"candidate_attention":candidate,
                    "elements":35337*5376,"exact":true,"baseline":"Vector","rank4x4":true,"panels_pinned":true,"panels_streamed":true});
                log += &format!("TPES_CK_STAGED {v}\n");
            }
        }
        assert_eq!(
            report(log.as_bytes())?["staged_panels"]
                .as_object()
                .unwrap()
                .len(),
            6
        );
        assert!(report(log.split_once('\n').unwrap().1.as_bytes()).is_err());
        assert!(report(log.repeat(2).as_bytes()).is_err());
        for (from, to) in [
            ("ck-int8-tiled", "ck-sol-tiled"),
            ("4096", "1024"),
            ("panels_pinned\":true", "panels_pinned\":false"),
            ("preloaded\":2", "preloaded\":0"),
        ] {
            assert!(report(log.replace(from, to).as_bytes()).is_err(), "{from}");
        }
        Ok(())
    }
    #[test]
    fn spatial_pairs_use_their_own_raster_control() -> Result<()> {
        let mut log = String::new();
        for (tau, base, fraction) in [(0.5, 12., 0.5), (1., 8., 0.25)] {
            for band in [0, 4, 8] {
                let q = json!({"nan_count":0,"inf_count":0,"relative_l2":if band==0 {0.125}else{0.0625}});
                let v = json!({"shape":[1312,736,120],"padded":124,"rows":35337,"heads":56,"elements":253295616,
                    "input":"fl2va-cat-seed12345-step1-block0-post-rope","attention":"ck-sol-tiled","gemm":"Rank4x4",
                    "tau":tau,"band":band,"map_bytes":if band==0 {0}else{145772},"runs":20,"warmup":5,
                    "all_keys_exact":true,"routes_checked":true,"protected_exact":true,"protected_rows":448,
                    "hip_ms":{"samples":vec![if band==0 {base}else{4.};20]},"exact_block_fraction":fraction,
                    "video_vs_bf16_wmma":q,"video_vs_sol_all_keys":q});
                log += &format!("TPES_CK_SPATIAL {v}\n");
            }
        }
        let data = report(log.as_bytes())?;
        let r = &data["sol_spatial"];
        assert_eq!(r["tau_0.5/band_4"]["speedup_vs_raster"], 3.);
        assert_eq!(r["tau_1/band_8"]["speedup_vs_raster"], 2.);
        assert_eq!(r["tau_1/band_4"]["video_l2_delta_vs_raster"], -0.0625);
        assert!(report(log.repeat(2).as_bytes()).is_err());
        assert!(report(log.split_once('\n').unwrap().1.as_bytes()).is_err());
        for (from, to) in [
            ("Rank4x4", "Vector"),
            ("145772", "145771"),
            ("routes_checked\":true", "routes_checked\":false"),
            ("all_keys_exact\":true", "all_keys_exact\":false"),
            ("0.25", "0.75"),
            ("nan_count\":0", "nan_count\":1"),
            ("ck-sol-tiled", "ck-sol"),
        ] {
            assert!(
                report(log.replacen(from, to, 1).as_bytes()).is_err(),
                "{from}"
            );
        }
        Ok(())
    }
    #[test]
    fn thresholds_require_full_control_and_monotone_coverage() -> Result<()> {
        let mut log = String::new();
        for (i, tau) in [None, Some(0.), Some(0.5), Some(1.)].iter().enumerate() {
            let quality = json!({"nan_count":0,"inf_count":0,"relative_l2":0.});
            let v = json!({"rows":35337,"padded":124,"shape":[1312,736,120],"heads":56,"input":"fl2va-cat-seed12345-step1-block0-post-rope",
                "tau":tau,"all_keys":tau.is_none(),"warmup":5,"runs":20,"hip_ms":{"samples":vec![4.-i as f64;20]},"protected_exact":true,"protected_rows":448,
                "exact_block_fraction":1.-0.25*i as f64,"quality_vs_bf16_wmma":quality,"quality_vs_sol_all_keys":quality});
            log += &format!("TPES_CK_TAU {v}\n");
        }
        let r = report(log.as_bytes())?;
        assert_eq!(r["sol_thresholds"]["tau_1"]["speedup_vs_sol_all_keys"], 4.);
        assert!(report(log.split_once('\n').unwrap().1.as_bytes()).is_err());
        assert!(report(log.repeat(2).as_bytes()).is_err());
        for (from, to) in [
            ("0.75", "0.1"),
            ("448", "447"),
            ("\"tau\":null", "\"tau\":0"),
            ("protected_exact\":true", "protected_exact\":false"),
            ("nan_count\":0", "nan_count\":1"),
            ("exact_block_fraction\":1.0", "exact_block_fraction\":0.99"),
        ] {
            assert!(report(log.replace(from, to).as_bytes()).is_err(), "{from}");
        }
        Ok(())
    }
    #[test]
    fn multiple_probes_are_independent() -> Result<()> {
        let log = fixture(false) + &fixture(true);
        let r = report(log.as_bytes())?;
        assert_eq!(
            r["probes"]["attention"]["ck-sol"]["speedup_vs_bf16_wmma"],
            2.
        );
        assert_eq!(r["probes"]["block_24"]["ck-int8"]["hip_ms"]["n"], 5);
        assert!(report(log.lines().next().unwrap().as_bytes()).is_err());
        assert!(report(log.repeat(2).as_bytes()).is_err());
        assert!(report(log.replace("35337", "930").as_bytes()).is_err());
        assert!(report(fixture(true).replace("0.2,", "1.2,").as_bytes()).is_err());
        assert_eq!(
            r["probes"]["block_24"]["ck-sol"]["exact_block_fraction"],
            0.2
        );
        Ok(())
    }
}
