//! Validate and summarize each complete base, TeaCache or Turbo run on its own. Logs can
//! contain multiple workflows, cache states, builds and attention policies.
use crate::{json, metrics, Result, Value};
use std::io::BufRead;

fn number(p: &Value, name: &str) -> Result<f64> {
    p[name]
        .as_f64()
        .filter(|x| x.is_finite() && *x >= 0.)
        .ok_or_else(|| format!("invalid timing or parameter {name}").into())
}
fn count(p: &Value, name: &str) -> Result<u64> {
    p[name]
        .as_u64()
        .ok_or_else(|| format!("missing count {name}").into())
}
// The historical V1 log has no step-cache fields. New profiles carry the
// complete evaluation identity, including one-based reused Euler steps.
fn evaluations(p: &Value, branches: u64) -> Result<(u64, Vec<usize>)> {
    let steps = count(p, "steps")?;
    let fields = [
        "step_cache",
        "step_cache_thresh",
        "full_steps",
        "cached_steps",
        "cached_step_indices",
        "actual_nfe",
        "step_cache_bytes",
    ];
    if !fields.iter().any(|&k| p.get(k).is_some()) {
        return Ok((steps * branches, Vec::new()));
    }
    if fields.iter().any(|&k| p.get(k).is_none()) {
        return Err("incomplete step-cache accounting".into());
    }
    if p.get("step_cache_alpha").is_some() && p["step_cache"] != "taylor" {
        return Err("alpha requires Taylor".into());
    }
    let caching = match p["step_cache"].as_str() {
        Some("taylor")
            if p["step_cache_alpha"]
                .as_f64()
                .is_some_and(|a| (-1.0..=2.0).contains(&a))
                && number(p, "step_cache_thresh")? > 0.
                && count(p, "step_cache_bytes")? > 0 =>
        {
            true
        }
        Some("off") if p["step_cache_thresh"].is_null() && count(p, "step_cache_bytes")? == 0 => {
            false
        }
        Some("tea")
            if number(p, "step_cache_thresh")? > 0. && count(p, "step_cache_bytes")? > 0 =>
        {
            true
        }
        _ => return Err("invalid video step-cache settings".into()),
    };
    let list = p["cached_step_indices"]
        .as_array()
        .ok_or("missing reused video steps")?;
    let mut hits = Vec::new();
    let mut prev = 0;
    let mut consecutive = 0;
    for item in list {
        let s = item.as_u64().ok_or("invalid reused video step")?;
        consecutive = if s == prev + 1 { consecutive + 1 } else { 1 };
        if !caching || s <= prev || !(7..=20).contains(&s) || consecutive > 2 {
            return Err("invalid 25-step cache sequence".into());
        }
        hits.push(s as usize - 1);
        prev = s;
    }
    let full = steps - hits.len() as u64;
    if count(p, "cached_steps")? != hits.len() as u64
        || count(p, "full_steps")? != full
        || count(p, "actual_nfe")? != full * branches
    {
        return Err("inconsistent video evaluation counts".into());
    }
    Ok((full * branches, hits))
}

fn valid_branch(p: &Value) -> Result<bool> {
    Ok(p["step_cache"] == "off"
        && p["prompt_cache"].as_array().is_some_and(|a| {
            a.len() == 1
                && matches!(
                    a[0].as_str(),
                    Some("adapter-bypass" | "adapter-hit" | "adapter-miss" | "adapter-unavailable")
                )
        })
        && p.get("adapter_transfer")
            .is_none_or(|x| matches!(x.as_str(), Some("separate" | "block")))
        && p.get("adapter_gemm")
            .is_none_or(|x| matches!(x.as_str(), Some("ordered" | "vector128" | "wmma-bf16")))
        && number(p, "cfg")? == 1.
        && number(p, "adapter_strength")? > 0.
        && count(p, "adapter_block_bytes")? == 37_617_664)
}

pub(super) const CZX: [f32; 16] = [
    1., 0.99, 0.975, 0.95, 0.915, 0.87, 0.81, 0.735, 0.645, 0.545, 0.435, 0.325, 0.22, 0.13, 0.055,
    0.,
];

// A passing envelope is not proof of accurate attribution. Dense events
// disturb the stream. Keep these data separate from ordinary stage times.
fn layer_summary(p: &Value, times: &[f64], cached: &[usize]) -> Result<Option<Value>> {
    let Some(samples) = p.get("sampled_gpu_layers") else {
        return Ok(None);
    };
    let samples = samples
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or("expected sampled GPU layers")?;
    let mut previous = 0;
    let mut totals = [0.; 3];
    let mut verified = true;
    for sample in samples {
        let step = count(sample, "step")? as usize;
        if step <= previous
            || step > times.len()
            || cached.contains(&(step - 1))
            || sample["layers"] != json!([0, 24, 49])
        {
            return Err("unexpected GPU sample step or depth".into());
        }
        previous = step;
        let mut time = 0.;
        let mut nested = [0.; 3];
        for (index, key) in ["base_ms", "lora_ms", "attention_ms"]
            .into_iter()
            .enumerate()
        {
            let values = sample[key]
                .as_array()
                .filter(|a| a.len() == 3)
                .ok_or("incomplete GPU intervals")?;
            for (depth, v) in values.iter().enumerate() {
                let ms = v
                    .as_f64()
                    .filter(|v| v.is_finite() && *v >= 0.)
                    .ok_or("invalid GPU interval")?;
                if key == "lora_ms" && p.get("video_adapter").is_none() && ms != 0. {
                    return Err("unexpected adapter time".into());
                }
                totals[index] += ms;
                nested[depth] += ms;
                time += ms;
            }
        }
        if let Some(layers) = sample.get("layer_ms") {
            let layers = layers
                .as_array()
                .filter(|v| v.len() == 3)
                .ok_or("invalid layer intervals")?;
            let mut layer_total = 0.;
            for (&part, layer) in nested.iter().zip(layers) {
                let ms = layer
                    .as_f64()
                    .filter(|v| v.is_finite() && *v > 0.)
                    .ok_or("invalid whole-layer interval")?;
                if part > ms * 1.01 + 0.1 {
                    return Err("GPU parts exceed layer time".into());
                }
                layer_total += ms;
            }
            if layer_total > times[step - 1] * 1.01 + 0.5 {
                return Err("GPU layer intervals exceed step time".into());
            }
        } else {
            verified = false;
        }
        if time > times[step - 1] * 1.01 + 0.5 {
            return Err("GPU intervals exceed step duration".into());
        }
    }
    if !verified {
        return Ok(None);
    }
    let n = (3 * samples.len()) as f64;
    Ok(Some(
        json!({"positive_layers":[0,24,49],"sampled_steps":samples.len(),"mean_base_ms":totals[0]/n,"mean_adapter_ms":totals[1]/n,"mean_attention_ms":totals[2]/n}),
    ))
}

fn summarize(p: &Value) -> Result<Value> {
    if let Some(enabled) = p.get("gpu_event_capture") {
        if !enabled.is_boolean() || (enabled == false && p.get("sampled_gpu_layers").is_some()) {
            return Err("inconsistent video GPU event capture flag".into());
        }
    }
    if p["block_trace"] == true {
        return Err("requires block trace off".into());
    }
    let steps = count(p, "steps")?;
    // Step count alone never identifies distillation. Require the complete
    // recipe, including a known adapter, before accepting a distilled log.
    if p.get("schedule").is_some() && (steps != 15 || p["schedule"] != "czx15") {
        return Err("inconsistent schedule".into());
    }
    let fast = p["accelerated"] == true;
    if p.get("accelerated").is_some_and(|v| !v.is_boolean())
        || (!fast && (p.get("fast_preset").is_some() || p.get("dense_warmup_steps").is_some()))
    {
        return Err("unexpected fast preset metadata".into());
    }
    let mut dense = 0;
    if fast {
        let (preset, warmup) = match (steps, p.get("video_adapter").and_then(Value::as_str)) {
            (8, Some("lightx2v-fl2va-v1-8step")) => ("lightx-fast", 0),
            (6, Some("pika-flex-ref2va-v1-6step")) => ("pika-fast", 2),
            (15, None) if p["schedule"] == "czx15" => ("czx15-fast", 3),
            _ => return Err("unknown fast recipe".into()),
        };
        // Older LightX profiles predate fast_preset and always use SOL.
        let legacy =
            steps == 8 && p.get("fast_preset").is_none() && p.get("dense_warmup_steps").is_none();
        if !legacy {
            dense = count(p, "dense_warmup_steps")?;
            let required = if warmup != 0 && count(p, "rows")? < 12288 {
                steps
            } else {
                warmup
            };
            if p["fast_preset"] != preset
                || dense != required
                || p["packed_weight_scales"] != true
                || p["compact_panels"] != true
                || p["vae_direct_half"] != true
                || p["ck_packing"] != "kv-live"
                || (steps != 15 && p["wmma_local_fence"] != true)
            {
                return Err("inconsistent fast preset or dense warmup".into());
            }
        }
        if p["attention"] != "ck-sol-tiled"
            || (steps != 15
                && (p["adapter_gemm"] != "wmma-bf16" || p["adapter_transfer"] != "block"))
            || (steps == 15 && p.get("wmma_local_fence").is_some())
            || p["gemm"] != "PanelsQS"
            || p["video_rope"] != "wave"
            || p["vae_ck_int8"] != true
            || p["vae_row"] != true
            || p["vae_fused"] != true
        {
            return Err("incomplete fast video profile".into());
        }
    }
    let mode = match (steps, p.get("video_adapter")) {
        (15,None) if p["schedule"]=="czx15" && p["sampler"]=="euler" && p["step_cache"]=="off" && number(p,"cfg")?==1.
            && matches!(p["workflow"].as_str(),Some("T2V"|"FL2VA"|"I2VA"|"L2VA"))
            && p["shift"].as_array().is_some_and(|v|v.len()==2 && v[0].as_f64()==Some(12.) && v[1].as_f64()==Some(3.))
            && ["adapter_strength","adapter_file","adapter_block_bytes","adapter_gemm","adapter_transfer","step_noise_pairs"].iter().all(|&k|p.get(k).is_none())
            && p["knots"].as_array().is_some_and(|a|a.len()==16 && a.iter().zip(CZX).all(|(x,k)|x.as_f64().map(|v|v as f32)==Some(k)))=>if fast {"czx-fl2va-15-fast"}else{"czx-fl2va-15"},
        (25, None)
            if p.get("sampler").is_none_or(|v| v == "euler")
                && p.get("knots").is_none()
                && p.get("step_noise_pairs").is_none()
                && p.get("adapter_strength").is_none()
                && p.get("adapter_block_bytes").is_none()
                && p.get("adapter_file").is_none()
                && p.get("adapter_gemm").is_none()
                && p.get("adapter_transfer").is_none()
                && !p["prompt_cache"].as_array().is_some_and(|v| {
                    v.iter()
                        .any(|x| x.as_str().is_some_and(|s| s.starts_with("adapter-")))
                }) =>
        {
            if p["step_cache"] == "taylor" {
                "taylor-25"
            } else if p["step_cache"] == "tea" {
                "tea-25"
            } else {
                "base-25"
            }
        }
        (8, Some(v))
            if v == "lightx2v-fl2va-v1-8step"
                && matches!(
                    p["workflow"].as_str(),
                    Some("T2V" | "I2VA" | "L2VA" | "FL2VA")
                )
                && valid_branch(p)?
                && p.get("sampler").is_none_or(|v| v == "euler")
                && p.get("knots").is_none()
                && p.get("step_noise_pairs").is_none()
                && matches!(
                    p["adapter_file"].as_str(),
                    Some(
                        "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
                            | "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
                    )
                )
                && p["shift"].as_array().is_some_and(|v| {
                    v.len() == 2 && v[0].as_f64() == Some(6.) && v[1].as_f64() == Some(3.)
                }) =>
        {
            if p["accelerated"]==true {"lightx2v-fl2va-8-fast"} else {"lightx2v-fl2va-8"}
        }
        (6, Some(v))
            if v == "pika-flex-ref2va-v1-6step"
                && valid_branch(p)?
                && p["workflow"] == "Ref2VA"
                && count(p, "reference_rows")? > 0
                && p["adapter_file"] == "pika_h3_flex_ref2va_v1_bf16.safetensors"
                && p["sampler"] == "lcm"
                && p["step_noise_pairs"] == 5
                && p["shift"].as_array().is_some_and(|a| {
                    a.len() == 2 && a[0].as_f64() == Some(12.) && a[1].as_f64() == Some(3.)
                })
                && p["knots"].as_array().is_some_and(|a| {
                    a.len() == 7
                        && a.iter()
                            .zip([1f32, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.])
                            .all(|(x, k)| x.as_f64().map(|v| v as f32) == Some(k))
                }) =>
        {
            if fast {"pika-flex-ref2va-6-fast"}else{"pika-flex-ref2va-6"}
        }
        _ => return Err(
            "expected 25-step base, TeaCache or Taylor, 15-step CZX, 8-step LightX2V FL2VA or 6-step Pika Flex Ref2VA"
                .into(),
        ),
    };
    if let Some(mode) = p.get("video_rope") {
        if !matches!(mode.as_str(), Some("split" | "wave")) {
            return Err("unknown video RoPE implementation".into());
        }
    }
    // Older V1 profiles have only the compact boolean, or neither field.
    // Do not guess a layout for those logs.
    if let Some(layout) = p.get("ck_packing") {
        let compact = match layout.as_str() {
            Some("separate") => false,
            Some("v" | "kv") => true,
            Some("kv-live")
                if matches!(p["attention"].as_str(), Some("ck-sol" | "ck-sol-tiled")) =>
            {
                true
            }
            _ => return Err("unknown video CK packing".into()),
        };
        let ck = matches!(
            p["attention"].as_str(),
            Some("ck-int8" | "ck-int8-tiled" | "ck-sol" | "ck-sol-tiled")
        );
        if p["ck_compact"] != compact || (compact && !ck) {
            return Err("inconsistent video attention packing".into());
        }
    }
    let times = p["step_ms"]
        .as_array()
        .filter(|v| v.len() == steps as usize)
        .ok_or("incomplete step timing")?
        .iter()
        .map(|v| {
            v.as_f64()
                .filter(|v| v.is_finite() && *v > 0.)
                .ok_or("invalid step time")
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let cfg = number(p, "cfg")?;
    let positive = count(p, "positive_rows")?;
    let negative = if p["negative_rows"].is_null() {
        0
    } else {
        count(p, "negative_rows")?
    };
    let branches = if cfg > 1. { 2 } else { 1 };
    let (nfe, hits) = evaluations(p, branches)?;
    let calls = 50 * nfe;
    if cfg < 1.
        || (negative != 0) != (branches == 2)
        || positive == 0
        || positive.max(negative) > 1536
        || count(p, "preloaded")? > 50
        || count(p, "block_hits")?.checked_add(count(p, "block_loads")?) != Some(calls)
    {
        return Err("inconsistent CFG branch or cache counts".into());
    }
    // The slot starts with the first streamed layer. Later predictions
    // overwrite it from the last layer, leaving only the prefix as hits.
    if let Some(flag) = p.get("stream_slot") {
        if !flag.is_boolean() {
            return Err("invalid stream slot flag".into());
        }
        if flag == true {
            let resident = count(p, "resident_limit")?;
            let loaded = count(p, "preloaded")?;
            if p["accelerated"] != true
                || !(1..=48).contains(&resident)
                || ![1, resident + 1].contains(&loaded)
                || count(p, "block_hits")? != resident * (nfe - 1) + loaded
            {
                return Err("inconsistent streamed prefix accounting".into());
            }
        }
    }
    if let Some(policy) = p.get("slot_policy") {
        if !matches!(
            policy.as_str(),
            Some(
                "standard"
                    | "explicit_budget"
                    | "non_windows"
                    | "not_preloadable"
                    | "mixed_layout"
                    | "fully_resident"
                    | "device_capacity"
                    | "early_reuse"
                    | "no_capacity"
                    | "no_packed_adapter"
                    | "free_below_15g"
            )
        ) || p["stream_slot"].as_bool() != Some(policy == "early_reuse")
        {
            return Err("inconsistent slot policy".into());
        }
    }
    if let Some(by_step) = p.get("step_attention") {
        let seq = by_step
            .as_array()
            .filter(|v| v.len() == times.len())
            .ok_or("missing per-step attention")?;
        for (index, entry) in seq.iter().enumerate() {
            let expected = if hits.contains(&index) {
                "cached"
            } else if index < dense as usize {
                "ck-int8-tiled"
            } else {
                p["attention"].as_str().ok_or("missing attention policy")?
            };
            if entry != expected {
                return Err("unexpected step attention".into());
            }
        }
    }
    if p.get("step_hits").is_some() || p.get("step_loads").is_some() {
        let counts = |name: &str| -> Result<Vec<u64>> {
            p[name]
                .as_array()
                .filter(|v| v.len() == times.len())
                .ok_or("missing step cache counts")?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .filter(|&n| n <= 100)
                        .ok_or_else(|| "invalid step cache count".into())
                })
                .collect()
        };
        let per_hits = counts("step_hits")?;
        let per_loads = counts("step_loads")?;
        if per_hits.iter().sum::<u64>() != count(p, "block_hits")?
            || per_loads.iter().sum::<u64>() != count(p, "block_loads")?
        {
            return Err("invalid cumulative step counts".into());
        }
        for (i, (h, l)) in per_hits.iter().zip(&per_loads).enumerate() {
            if h + l != if hits.contains(&i) { 0 } else { 50 * branches }
                || (p["stream_slot"] == true
                    && *h
                        != count(
                            p,
                            if i == 0 {
                                "preloaded"
                            } else {
                                "resident_limit"
                            },
                        )?)
            {
                return Err("inconsistent per-step residency".into());
            }
        }
    }
    let frames = count(p, "frames")?;
    let padded = count(p, "padded_frames")?;
    let rows = count(p, "rows")?;
    if !(2..=65535).contains(&frames)
        || padded != 5 + frames.saturating_sub(5).div_ceil(17) * 17
        || !(1..=65535).contains(&rows)
    {
        return Err("invalid video time or token grid".into());
    }
    let size = p["size"]
        .as_array()
        .filter(|v| v.len() == 2)
        .ok_or("missing video size")?;
    let side = |v: &Value| {
        v.as_u64()
            .filter(|n| (64..=4096).contains(n))
            .ok_or("invalid video size")
    };
    let (w, h) = (side(&size[0])?, side(&size[1])?);
    if (w % 32 != 0 || h % 32 != 0) && !matches!((w, h), (1280, 720) | (720, 1280)) {
        return Err("unrecognized output crop".into());
    }
    let target = w.div_ceil(32) * h.div_ceil(32) * (2 + 5 * ((padded - 5) / 17))
        + 2 * ((padded * 5 + 1) / 3);
    if (target + positive.max(negative)).checked_add(count(p, "reference_rows")?) != Some(rows) {
        return Err("joint rows do not match media and prefix".into());
    }
    let total = number(p, "total_ms")?;
    let sampling = number(p, "sampling_including_preload_ms")?;
    let preload = number(p, "preload_ms")?;
    let sweep = number(p, "sampling_excluding_preload_ms")?;
    let decode = number(p, "audio_decode_ms")? + number(p, "video_decode_and_mux_ms")?;
    let condition = number(p, "conditioning_ms")? + number(p, "input_vision_ms")?;
    let rest = total - sampling - decode - condition;
    // Allow for text logs rounded to hundredths of a millisecond.
    if (sampling - preload - sweep).abs() > 0.1
        || times.iter().sum::<f64>() > sweep + 0.5
        || rest < -0.1
    {
        return Err("overlapping or inconsistent stage times".into());
    }
    let mut report = p.clone();
    let obj = report.as_object_mut().ok_or("missing video object")?;
    obj.remove("gpu_sample_means");
    obj.remove("gpu_event_diagnostics");
    obj.remove("gpu_sampling_status");
    if let Some(summary) = layer_summary(p, &times, &hits)? {
        obj.insert("gpu_event_diagnostics".into(), summary);
        obj.insert(
            "gpu_sampling_status".into(),
            json!("nested_diagnostic_only"),
        );
    } else if p.get("sampled_gpu_layers").is_some() {
        obj.insert(
            "gpu_sampling_status".into(),
            json!("unverified_legacy_intervals"),
        );
    }
    if p["gpu_event_capture"] == true && p.get("sampled_gpu_layers").is_none() {
        obj.insert("gpu_sampling_status".into(), json!("no_valid_intervals"));
    }
    if p.get("vae_batches").is_some() {
        let tiles = count(p, "vae_tiles")?;
        let batches = count(p, "vae_batches")?;
        let batch = count(p, "vae_batch_capacity")?;
        if !(1..=4).contains(&batch)
            || tiles == 0
            || batches > tiles
            || batches < tiles.div_ceil(batch)
            || number(p, "vae_tiles_ms")? + number(p, "vae_setup_ms")?
                > number(p, "video_decode_and_mux_ms")? + 0.1
        {
            return Err("inconsistent VAE batch totals".into());
        }
    }
    if fast {
        let (warm, routed) = times.split_at(dense as usize);
        obj.insert("dense_step_ms".into(), metrics::stats(warm));
        obj.insert("sol_step_ms".into(), metrics::stats(routed));
    }
    obj.remove("step_ms");
    obj.insert("sampling_mode".into(), json!(mode));
    obj.insert("first_step_ms".into(), json!(times[0]));
    obj.insert("later_steps_ms".into(), metrics::stats(&times[1..]));
    obj.insert("unassigned_ms".into(), json!(rest.max(0.)));
    obj.insert("actual_nfe".into(), json!(nfe));
    obj.insert("block_calls".into(), json!(calls));
    obj.insert(
        "avoided_block_calls".into(),
        json!(50 * branches * hits.len() as u64),
    );
    obj.insert(
        "full_step_ms".into(),
        metrics::stats(
            &times
                .iter()
                .enumerate()
                .filter(|(i, _)| !hits.contains(i))
                .map(|(_, x)| *x)
                .collect::<Vec<_>>(),
        ),
    );
    obj.insert(
        "reused_step_ms".into(),
        metrics::stats(&hits.iter().map(|&i| times[i]).collect::<Vec<_>>()),
    );
    obj.insert("target_rows".into(), json!(target));
    Ok(report)
}

pub fn report(input: impl BufRead) -> Result<Value> {
    let mut runs = Vec::new();
    for (i, line) in input.lines().enumerate() {
        let line = line?;
        let Some((_, payload)) = line.split_once("TELA_VIDEO_PROFILE_V1 ") else {
            continue;
        };
        let raw: Value =
            serde_json::from_str(payload.trim()).map_err(|e| format!("line {}: {e}", i + 1))?;
        runs.push(summarize(&raw).map_err(|e| format!("line {}: {e}", i + 1))?);
    }
    if runs.is_empty() {
        return Err("no completed TELA_VIDEO_PROFILE_V1 records".into());
    }
    Ok(json!({"schema_version":"0.2","video_runs":runs}))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Value {
        json!({"steps":25,"step_ms":vec![1000.;25],"cfg":1.,"frames":24,"padded_frames":39,"size":[256,256],"positive_rows":32,"negative_rows":null,"rows":930,"reference_rows":0,"preloaded":50,"block_hits":1250,"block_loads":0,"total_ms":56000.,"sampling_including_preload_ms":32500.,"preload_ms":6000.,"sampling_excluding_preload_ms":26500.,"input_vision_ms":10.,"conditioning_ms":16700.,"audio_decode_ms":600.,"video_decode_and_mux_ms":5800.})
    }
    #[test]
    fn separates_workflows_and_keeps_preload_out_of_steps() -> Result<()> {
        let p = fixture();
        let mut q = p.clone();
        q["cfg"] = json!(2.);
        q["negative_rows"] = json!(174);
        q["block_hits"] = json!(2450);
        q["block_loads"] = json!(50);
        q["preloaded"] = json!(0);
        q["preload_ms"] = json!(0.);
        q["sampling_including_preload_ms"] = json!(26500.);
        q["reference_rows"] = json!(512);
        q["rows"] = json!(1584);
        let log = format!("progress\nTELA_VIDEO_PROFILE_V1 {p}\nTELA_VIDEO_PROFILE_V1 {q}\n");
        let r = report(log.as_bytes())?;
        assert_eq!(r["video_runs"][0]["later_steps_ms"]["n"], 24);
        assert_eq!(r["video_runs"][0]["unassigned_ms"], 390.);
        assert_eq!(r["video_runs"][1]["block_calls"], 2500);
        let mut long = p.clone();
        long["size"] = json!([1312, 736]);
        long["frames"] = json!(120);
        long["padded_frames"] = json!(124);
        long["rows"] = json!(35337);
        assert_eq!(summarize(&long)?["target_rows"], 35305);
        Ok(())
    }
    #[test]
    fn preserves_old_video_logs_and_effective_ck_packing() -> Result<()> {
        let mut p = fixture();
        assert!(summarize(&p)?.get("video_rope").is_none());
        for rope in ["split", "wave"] {
            p["video_rope"] = json!(rope);
            assert_eq!(summarize(&p)?["video_rope"], rope);
        }
        p["ck_compact"] = json!(true);
        assert!(summarize(&p)?.get("ck_packing").is_none());
        for layout in ["v", "kv"] {
            p["ck_packing"] = json!(layout);
            p["attention"] = json!("bf16-wmma");
            assert!(summarize(&p).is_err());
            for attention in ["ck-int8", "ck-int8-tiled", "ck-sol", "ck-sol-tiled"] {
                p["attention"] = json!(attention);
                assert_eq!(summarize(&p)?["ck_packing"], layout);
            }
        }
        p["ck_packing"] = json!("kv-live");
        for attention in ["ck-int8", "ck-int8-tiled", "bf16-wmma"] {
            p["attention"] = json!(attention);
            assert!(summarize(&p).is_err());
        }
        for attention in ["ck-sol", "ck-sol-tiled"] {
            p["attention"] = json!(attention);
            assert_eq!(summarize(&p)?["ck_packing"], "kv-live");
        }
        p["ck_compact"] = json!(false);
        assert!(summarize(&p).is_err());
        p["ck_packing"] = json!("separate");
        assert_eq!(summarize(&p)?["ck_compact"], false);
        p["ck_packing"] = json!("other");
        assert!(summarize(&p).is_err());
        Ok(())
    }

    #[test]
    fn tea_counts_actual_forwards_and_keeps_legacy_baselines() -> Result<()> {
        let mut p = fixture();
        assert_eq!(summarize(&p)?["actual_nfe"], 25);
        p["step_cache"] = json!("tea");
        p["step_cache_thresh"] = json!(0.15);
        p["step_cache_bytes"] = json!(13455264);
        p["full_steps"] = json!(22);
        p["cached_steps"] = json!(3);
        p["cached_step_indices"] = json!([7, 8, 20]);
        p["actual_nfe"] = json!(22);
        p["block_hits"] = json!(1100);
        let report = summarize(&p)?;
        assert_eq!(report["full_step_ms"]["n"], 22);
        assert_eq!(report["reused_step_ms"]["n"], 3);
        assert_eq!(report["sampling_mode"], "tea-25");
        let mut t = p.clone();
        t["step_cache"] = json!("taylor");
        assert!(summarize(&t).is_err());
        t["step_cache_alpha"] = json!(-0.15);
        assert_eq!(summarize(&t)?["sampling_mode"], "taylor-25");
        t["step_cache_alpha"] = json!(-1.01);
        assert!(summarize(&t).is_err());
        assert_eq!(report["avoided_block_calls"], 150);
        for (k, bad) in [
            ("step_cache", json!("off")),
            ("actual_nfe", json!(25)),
            ("cached_step_indices", json!([7, 8, 9])),
            ("cached_step_indices", json!([7, 8, 21])),
            ("cached_step_indices", json!([6, 8, 20])),
            ("cached_step_indices", json!([7, 7, 20])),
            ("block_hits", json!(1250)),
            ("step_cache_thresh", json!(0)),
            ("full_steps", json!(23)),
        ] {
            let mut q = p.clone();
            q[k] = bad;
            assert!(summarize(&q).is_err(), "{k}");
        }
        p["cfg"] = json!(2.);
        p["negative_rows"] = json!(16);
        p["actual_nfe"] = json!(44);
        p["block_hits"] = json!(2200);
        assert_eq!(summarize(&p)?["avoided_block_calls"], 300);
        Ok(())
    }

    fn fast_fixture(p: &Value, preset: &str, warm: usize) -> Value {
        let mut f = p.clone();
        let flags = json!({"accelerated":true,"fast_preset":preset,"dense_warmup_steps":warm,"attention":"ck-sol-tiled","ck_packing":"kv-live","ck_compact":true,"packed_weight_scales":true,"compact_panels":true,"vae_direct_half":true,"gemm":"PanelsQS","video_rope":"wave","vae_ck_int8":true,"vae_row":true,"vae_fused":true});
        f.as_object_mut()
            .unwrap()
            .extend(flags.as_object().unwrap().clone());
        if p.get("video_adapter").is_some() {
            f["adapter_gemm"] = json!("wmma-bf16");
            f["adapter_transfer"] = json!("block");
            f["wmma_local_fence"] = json!(true);
        }
        f
    }
    #[test]
    fn per_step_residency_matches_full_and_reused_steps() -> Result<()> {
        let mut p = fixture();
        p["step_hits"] = json!(vec![50; 25]);
        p["step_loads"] = json!(vec![0; 25]);
        assert_eq!(summarize(&p)?["block_calls"], 1250);
        p["step_loads"][0] = json!(1);
        assert!(summarize(&p).is_err());
        p["step_hits"][0] = json!(49);
        p["block_hits"] = json!(1249);
        p["block_loads"] = json!(1);
        assert!(summarize(&p).is_ok());
        p["step_hits"][1] = json!(49);
        p["step_hits"][0] = json!(50);
        assert!(summarize(&p).is_err());
        Ok(())
    }
    #[test]
    fn czx_and_nested_samples_are_not_mistaken_for_native_euler() -> Result<()> {
        let mut p = fixture();
        let extra = json!({"steps":15,"schedule":"czx15","knots":CZX,"shift":[12.,3.],"workflow":"T2V","sampler":"euler","step_ms":vec![1000.;15],"block_hits":750,
            "step_cache":"off","step_cache_bytes":0,"step_cache_thresh":null,"actual_nfe":15,"full_steps":15,"cached_steps":0,"cached_step_indices":[],
            "vae_tiles":168,"vae_batches":56,"vae_batch_capacity":3,"vae_tiles_ms":4000.,"vae_setup_ms":1000.,
            "sampled_gpu_layers":[{"step":1,"layers":[0,24,49],"layer_ms":[15.,26.,45.],"base_ms":[10.,20.,30.],"lora_ms":[0,0,0],"attention_ms":[3,4,5]}]});
        p.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let r = summarize(&p)?;
        assert_eq!(r["sampling_mode"], "czx-fl2va-15");
        let mut f = fast_fixture(&p, "czx15-fast", 15);
        assert_eq!(summarize(&f)?["sampling_mode"], "czx-fl2va-15-fast");
        assert!(summarize(&f)?["sol_step_ms"].is_null());
        f["size"] = json!([1312, 736]);
        f["frames"] = json!(120);
        f["padded_frames"] = json!(124);
        f["rows"] = json!(35437);
        f["positive_rows"] = json!(132);
        assert!(summarize(&f).is_err());
        f["dense_warmup_steps"] = json!(3);
        f["step_attention"] = json!([vec!["ck-int8-tiled"; 3], vec!["ck-sol-tiled"; 12]].concat());
        let split = summarize(&f)?;
        f["step_attention"][2] = json!("ck-sol-tiled");
        assert!(summarize(&f).is_err());
        f["step_attention"][2] = json!("ck-int8-tiled");
        assert_eq!(split["dense_step_ms"]["n"], 3);
        assert_eq!(split["sol_step_ms"]["n"], 12);
        f["fast_preset"] = json!("pika-fast");
        assert!(summarize(&f).is_err());
        assert_eq!(r["block_calls"], 750);
        assert_eq!(r["gpu_event_diagnostics"]["mean_base_ms"], 20.);
        assert_eq!(r["gpu_sampling_status"], "nested_diagnostic_only");
        assert!(r.get("gpu_sample_means").is_none());
        let mut flags = p.clone();
        flags["gpu_event_capture"] = json!(false);
        assert!(summarize(&flags).is_err());
        flags.as_object_mut().unwrap().remove("sampled_gpu_layers");
        assert!(summarize(&flags)?.get("gpu_sampling_status").is_none());
        flags["gpu_event_capture"] = json!(true);
        assert_eq!(
            summarize(&flags)?["gpu_sampling_status"],
            "no_valid_intervals"
        );
        let mut legacy = p.clone();
        legacy["sampled_gpu_layers"][0]
            .as_object_mut()
            .unwrap()
            .remove("layer_ms");
        let old = summarize(&legacy)?;
        assert!(old.get("gpu_sample_means").is_none());
        assert_eq!(old["gpu_sampling_status"], "unverified_legacy_intervals");
        let mut invalid = p.clone();
        invalid["sampled_gpu_layers"][0]["layer_ms"][1] = json!(21.);
        assert!(summarize(&invalid).is_err());
        for (k, v) in [
            ("vae_batches", json!(55)),
            ("vae_tiles_ms", json!(6000)),
            ("knots", json!([1, 0])),
            ("schedule", json!("euler")),
            ("workflow", json!("Ref2VA")),
            ("accelerated", json!(true)),
        ] {
            let mut q = p.clone();
            q[k] = v;
            assert!(summarize(&q).is_err());
        }
        p["sampled_gpu_layers"][0]["base_ms"][1] = json!(2100);
        assert!(summarize(&p).is_err());
        Ok(())
    }
    #[test]
    fn turbo_requires_named_branch_and_complete_uncached_evaluations() -> Result<()> {
        let mut p = fixture();
        assert_eq!(summarize(&p)?["sampling_mode"], "base-25");
        p["steps"] = json!(8);
        p["step_ms"] = json!(vec![1000.; 8]);
        p["block_hits"] = json!(400);
        assert!(summarize(&p).is_err());
        let extra = json!({"workflow":"I2VA","prompt_cache":["adapter-bypass"],"video_adapter":"lightx2v-fl2va-v1-8step","adapter_strength":1.,"adapter_block_bytes":37617664,
            "adapter_file":"minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors","shift":[6.,3.],
            "step_cache":"off","step_cache_bytes":0,"step_cache_thresh":null,"actual_nfe":8,"full_steps":8,"cached_steps":0,"cached_step_indices":[]});
        p.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let r = summarize(&p)?;
        assert_eq!(r["sampling_mode"], "lightx2v-fl2va-8");
        assert_eq!(r["block_calls"], 400);
        let mut fast = p.clone();
        fast["accelerated"] = json!(true);
        assert!(summarize(&fast).is_err());
        let flags = json!({"attention":"ck-sol-tiled","gemm":"PanelsQS","video_rope":"wave","adapter_transfer":"block","adapter_gemm":"wmma-bf16","vae_ck_int8":true,"vae_row":true,"vae_fused":true});
        fast.as_object_mut()
            .unwrap()
            .extend(flags.as_object().unwrap().clone());
        assert_eq!(summarize(&fast)?["sampling_mode"], "lightx2v-fl2va-8-fast");
        let mut slots = fast.clone();
        for loaded in [42, 1] {
            let hits = 41 * 7 + loaded;
            let details = json!({"resident_limit":41,"preloaded":loaded,"stream_slot":true,"block_hits":hits,"block_loads":400-hits});
            slots
                .as_object_mut()
                .unwrap()
                .extend(details.as_object().unwrap().clone());
            assert!(summarize(&slots).is_ok());
        }
        for (key, bad) in [
            ("stream_slot", json!(1)),
            ("resident_limit", json!(49)),
            ("preloaded", json!(41)),
            ("accelerated", json!(false)),
        ] {
            let mut q = slots.clone();
            q[key] = bad;
            assert!(summarize(&q).is_err());
        }
        slots["block_hits"] = json!(287);
        slots["block_loads"] = json!(113);
        assert!(summarize(&slots).is_err());
        assert_eq!(r["later_steps_ms"]["n"], 7);
        for status in ["adapter-hit", "adapter-miss", "adapter-unavailable"] {
            let mut q = p.clone();
            q["prompt_cache"] = json!([status]);
            q["adapter_gemm"] = json!("wmma-bf16");
            assert_eq!(summarize(&q)?["adapter_gemm"], "wmma-bf16");
            q["adapter_gemm"] = json!("vector128");
            q["adapter_transfer"] = json!("block");
            assert_eq!(summarize(&q)?["prompt_cache"], json!([status]));
        }
        for (key, bad) in [
            ("steps", json!(25)),
            ("adapter_strength", json!(0.)),
            ("adapter_file", json!("wrong")),
            ("workflow", json!("Ref2VA")),
            ("prompt_cache", json!(["hit"])),
            ("prompt_cache", json!(["adapter-hit", "hit"])),
            ("adapter_gemm", json!("wmma")),
            ("adapter_transfer", json!("unexpected")),
            ("step_cache", json!("tea")),
            ("cfg", json!(2.)),
            ("shift", json!([3, 6])),
            ("actual_nfe", json!(7)),
            ("block_hits", json!(1250)),
            ("adapter_block_bytes", json!(0)),
        ] {
            let mut q = p.clone();
            q[key] = bad;
            assert!(summarize(&q).is_err(), "{key}");
        }
        Ok(())
    }
    #[test]
    fn pika_requires_ref2va_lcm_and_the_exact_noise_ladder() -> Result<()> {
        let mut p = fixture();
        let extra = json!({"steps":6,"step_ms":vec![910.;6],"workflow":"Ref2VA","sampler":"lcm","knots":[1.,0.972973,0.923077,0.8,0.571429,0.333333,0.],"step_noise_pairs":5,
            "prompt_cache":["adapter-hit"],"video_adapter":"pika-flex-ref2va-v1-6step","adapter_strength":1.,"adapter_block_bytes":37617664,
            "adapter_file":"pika_h3_flex_ref2va_v1_bf16.safetensors","adapter_gemm":"ordered","shift":[12.,3.],"reference_rows":64,"rows":994,
            "step_cache":"off","step_cache_bytes":0,"step_cache_thresh":null,"actual_nfe":6,"full_steps":6,"cached_steps":0,"cached_step_indices":[],"block_hits":300});
        p.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let r = summarize(&p)?;
        assert_eq!(r["sampling_mode"], "pika-flex-ref2va-6");
        let mut f = fast_fixture(&p, "pika-fast", 6);
        assert_eq!(summarize(&f)?["sampling_mode"], "pika-flex-ref2va-6-fast");
        f["size"] = json!([1312, 736]);
        f["frames"] = json!(120);
        f["padded_frames"] = json!(124);
        f["rows"] = json!(35501);
        f["positive_rows"] = json!(132);
        f["dense_warmup_steps"] = json!(2);
        assert_eq!(summarize(&f)?["sol_step_ms"]["n"], 4);
        f["step_noise_pairs"] = json!(4);
        assert!(summarize(&f).is_err());
        assert_eq!(r["block_calls"], 300);
        for (key, bad) in [
            ("workflow", json!("FL2VA")),
            ("sampler", json!("euler")),
            ("knots", json!([1., 0.])),
            ("step_noise_pairs", json!(6)),
            ("shift", json!([6, 3])),
            ("actual_nfe", json!(5)),
            ("block_hits", json!(400)),
            ("step_cache", json!("tea")),
            (
                "adapter_file",
                json!("pika_h3_flex_turbo_8step_hd_ref2va.safetensors"),
            ),
        ] {
            let mut q = p.clone();
            q[key] = bad;
            assert!(summarize(&q).is_err(), "{key}");
        }
        Ok(())
    }

    #[test]
    fn rejects_incomplete_or_traced_video() {
        for (k, v) in [
            ("block_trace", json!(true)),
            ("video_rope", json!("wave4")),
            ("adapter_gemm", json!("vector128")),
            ("adapter_transfer", json!("block")),
            ("prompt_cache", json!(["adapter-miss"])),
            ("steps", json!(6)),
            ("block_hits", json!(1300)),
            ("step_ms", json!([1.])),
            ("preload_ms", json!(0)),
            ("padded_frames", json!(22)),
            ("rows", json!(931)),
            ("cfg", json!(2.)),
        ] {
            let mut p = fixture();
            p[k] = v;
            assert!(summarize(&p).is_err(), "{k}");
        }
        assert!(report(&b"no profile"[..]).is_err());
    }
}
