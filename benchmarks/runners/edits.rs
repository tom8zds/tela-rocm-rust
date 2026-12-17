//! Offline pairs, never an automatic verdict on semantics. No prompts, seeds,
//! input paths or media are needed; callers supply anonymous fixture labels.
use crate::{json, metrics, Result, Value};
use std::collections::HashSet;

fn required<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    v[key]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("missing {key}").into())
}
fn digest<'a>(v: &'a Value, k: &str) -> Result<&'a str> {
    let h = required(v, k)?;
    if h.len() != 64 || !h.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("invalid {k}").into());
    }
    Ok(h)
}
fn verdict(row: &Value) -> Result<&'static str> {
    let review = &row["review"];
    let flag = |k: &str| {
        review[k]
            .as_bool()
            .ok_or_else(|| format!("missing review.{k}"))
    };
    Ok(
        match (
            flag("requested_change")?,
            flag("structure_preserved")?,
            flag("text_leak")?,
        ) {
            (false, _, _) => "missed_edit",
            (true, false, _) => "scene_replaced",
            (true, true, true) => "text_leak",
            (true, true, false) => "pass",
        },
    )
}
fn profile(v: &Value) -> &Value {
    v.pointer("/stats/image_profile")
        .unwrap_or(&v["image_profile"])
}
fn context(row: &Value) -> Result<Value> {
    let p = profile(row);
    let l = &p["layout"];
    let k = &p["kernels"];
    let sizes = l["reference_sizes"]
        .as_array()
        .ok_or("missing reference sizes")?;
    let size = p["size"].as_array().ok_or("missing size")?;
    if size.len() != 2
        || sizes.len() != 1
        || p["canvas"] != false
        || p["steps"] != 6
        || p["blocks"] != 50
        || p["sweep"]["evaluations"] != 6
        || p["solver"] != "Euler"
        || p["te_layers"] != 50
        || p["quality"]["nan_count"] != 0
        || p["quality"]["inf_count"] != 0
        || !k["packed"].is_boolean()
        || p["steps_detail"].as_array().is_none_or(|s| {
            s.len() != 6
                || s.iter().enumerate().any(|(i, v)| {
                    v["number"] != i + 1 || v["predicted"] != false || !v["sigma"].is_number()
                })
        })
    {
        return Err(
            "requires a complete native single-reference 6-step Euler image profile".into(),
        );
    }
    let patches = |d: &Value| -> Result<u64> {
        let axis = |a: &Value| {
            a.as_u64()
                .filter(|n| (64..=6144).contains(n) && n % 32 == 0)
                .ok_or("invalid 32px axis")
        };
        Ok(axis(&d[0])? / 32 * (axis(&d[1])? / 32))
    };
    if l["target_rows"] != patches(&p["size"])?
        || l["reference_rows"] != patches(&sizes[0])?
        || l["reference_rows"] != l["visual_tokens"]
    {
        return Err("inconsistent target/reference geometry".into());
    }
    let text = l["condition_tokens"]
        .as_u64()
        .and_then(|n| n.checked_sub(l["visual_tokens"].as_u64()?))
        .filter(|n| *n > 2)
        .ok_or("missing instruction")?;
    for key in [
        "fixture_id",
        "seed_id",
        "entrypoint",
        "git_commit",
        "cache_mode",
    ] {
        required(row, key)?;
    }
    digest(row, "png_sha256")?;
    digest(&p["quality"], "latent_sha256")?;
    for field in ["condition_sha256", "augmented_references_sha256"] {
        digest(&p["edit_inputs"], field)?;
    }
    Ok(json!([
        row["fixture_id"],
        row["git_commit"],
        row["entrypoint"],
        k,
        p["vae_mode"],
        l["image_workspace"],
        l["direct_tiles"],
        l["compact"],
        text,
        p["noise_family"],
        p["device_sweep"],
        p["weights"]["preload_reader_requested"],
        p["steps_detail"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| &x["sigma"])
            .collect::<Vec<_>>()
    ]))
}

pub fn report(input: &[Value]) -> Result<Value> {
    let mut ids = HashSet::new();
    let mut rows = Vec::new();
    let mut keys = Vec::new();
    for v in input {
        let m = metrics::request(v)?;
        let id = m["run_id"].clone();
        if !ids.insert(id.clone()) {
            return Err("duplicate run id".into());
        }
        keys.push(context(v)?);
        rows.push(json!({"id":id,"size":m["size"],"joint_rows":m["joint_rows"],"reference_sizes":m["layout"]["reference_sizes"],"cache_mode":v["cache_mode"],"seed_id":v["seed_id"],"verdict":verdict(v)?,"text_leak":v["review"]["text_leak"]}));
    }
    let mut pairs = Vec::new();
    for (i, a) in input.iter().enumerate() {
        for (j, b) in input[..i].iter().enumerate() {
            if keys[i] != keys[j] {
                continue;
            }
            let (x, y) = (profile(a), profile(b));
            let changed = [
                ("seed", a["seed_id"] != b["seed_id"]),
                ("size", x["size"] != y["size"]),
                ("cache", a["cache_mode"] != b["cache_mode"]),
                (
                    "reference_geometry",
                    x["layout"]["reference_sizes"] != y["layout"]["reference_sizes"],
                ),
            ];
            let diff: Vec<_> = changed
                .iter()
                .filter_map(|(k, changed)| changed.then_some(*k))
                .collect();
            if diff.len() != 1 {
                continue;
            }
            let condition =
                x["edit_inputs"]["condition_sha256"] == y["edit_inputs"]["condition_sha256"];
            let refs = x["edit_inputs"]["augmented_references_sha256"]
                == y["edit_inputs"]["augmented_references_sha256"];
            let valid = match diff[0] {
                "reference_geometry" => !condition && !refs,
                "seed" => condition,
                _ => condition && refs,
            };
            pairs.push(json!({"left":rows[j]["id"],"right":rows[i]["id"],"varied":diff[0],"controlled_inputs":valid,
                "condition_equal":condition,"augmented_references_equal":refs,
                "latent_equal":x["quality"]["latent_sha256"]==y["quality"]["latent_sha256"],"png_equal":a["png_sha256"]==b["png_sha256"]}));
        }
    }
    if pairs.is_empty() {
        return Err(
            "no single-variable edit pair; check fixture, build, cache and seed labels".into(),
        );
    }
    Ok(json!({"schema_version":"0.2","edits":rows,"pairs":pairs}))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(id: &str, seed: &str, target: usize) -> Value {
        let n = target / 32 * target / 32;
        json!({"run_id":id,"fixture_id":"one","seed_id":seed,"entrypoint":"cli","git_commit":"test","cache_mode":"CX","png_sha256":"e".repeat(64),
        "review":{"requested_change":true,"structure_preserved":true,"text_leak":false},
        "image_profile":{"schema":1,"block_trace":false,"sync_block":false,"blocks":50,"te_layers":50,"steps":6,"canvas":false,"solver":"Euler","size":[target,target],
        "steps_detail":(1..=6).map(|i|json!({"number":i,"predicted":false,"sigma":1./i as f64})).collect::<Vec<_>>(),
        "kernels":{"attention":"bf16-wmma","packed":true},"layout":{"target_rows":n,"reference_sizes":[[192,320]],"condition_tokens":86,"visual_tokens":60,"reference_rows":60,"joint_rows":n+146},
        "sweep":{"evaluations":6,"block_calls":300,"vram_hits":300,"host_hits":0,"source_loads":0,"bypasses":0},
        "engine_us":100,"stages_us":{"sampling":90,"dit_preload":10},"quality":{"latent_sha256":"d".repeat(64),"nan_count":0,"inf_count":0},
        "edit_inputs":{"condition_sha256":"a".repeat(64),"augmented_references_sha256":"b".repeat(64)}}})
    }
    #[test]
    fn cross_uses_four_edges_not_diagonals() {
        let mut a = [
            sample("1", "a", 2816),
            sample("2", "a", 4096),
            sample("3", "b", 2816),
            sample("4", "b", 4096),
        ];
        a[1]["review"]["structure_preserved"] = json!(false);
        a[2]["review"]["requested_change"] = json!(false);
        a[3]["review"]["text_leak"] = json!(true);
        let r = report(&a).unwrap();
        assert_eq!(r["pairs"].as_array().unwrap().len(), 4);
        for (i, v) in ["pass", "scene_replaced", "missed_edit", "text_leak"]
            .iter()
            .enumerate()
        {
            assert_eq!(r["edits"][i]["verdict"], *v);
        }
        a[0]["review"] = Value::Null;
        assert!(report(&a).is_err());
    }
    #[test]
    fn area_pair_requires_distinct_condition_and_reference() {
        let mut a = [sample("1", "a", 4096), sample("2", "a", 4096)];
        let l = &mut a[1]["image_profile"]["layout"];
        l["reference_sizes"] = json!([[736, 1312]]);
        l["reference_rows"] = json!(943);
        l["visual_tokens"] = json!(943);
        l["condition_tokens"] = json!(969);
        l["joint_rows"] = json!(16384 + 943 + 969);
        assert_eq!(report(&a).unwrap()["pairs"][0]["controlled_inputs"], false);
        a[1]["image_profile"]["edit_inputs"] =
            json!({"condition_sha256":"1".repeat(64),"augmented_references_sha256":"2".repeat(64)});
        let r = report(&a).unwrap();
        assert_eq!(r["pairs"][0]["varied"], "reference_geometry");
        assert_eq!(r["pairs"][0]["controlled_inputs"], true);
        a[1]["image_profile"]["canvas"] = json!(true);
        assert!(report(&a).is_err());
    }
    #[test]
    fn cache_checks_condition_and_augmented_reference() {
        let mut a = [sample("1", "a", 4096), sample("2", "a", 4096)];
        a[1]["cache_mode"] = json!("W2");
        assert_eq!(report(&a).unwrap()["pairs"][0]["controlled_inputs"], true);
        a[1]["image_profile"]["edit_inputs"]["condition_sha256"] = json!("c".repeat(64));
        assert_eq!(report(&a).unwrap()["pairs"][0]["controlled_inputs"], false);
        a[1]["seed_id"] = json!("b");
        assert!(report(&a).is_err());
    }
}
