//! Instruction throughput scenario for the 1312x736 walking-cat shape. This
//! model omits memory, non-matrix math and padding. No inferred render times.
use crate::{json, metrics::PROJECTIONS, Result, Value};

// RDNA3 v_wmma_f32_16x16x16_bf16 and v_wmma_i32_16x16x16_iu8:
// AMD matrix instruction calculator reports 32 cycles and four SIMD/WGP.
const OPS_PER_WGP_CYCLE: f64 = 4.0 * 2.0 * 16.0 * 16.0 * 16.0 / 32.0;
const WGPS: f64 = 40.;
const CALLS: u64 = 25 * 50;
const VIDEO_ROWS: u64 = (1312 / 32) * (736 / 32) * 37;
const AUDIO_ROWS: u64 = 2 * ((124 * 5 + 1) / 3);
const PREFIX: u64 = 32;
const ROWS: u64 = VIDEO_ROWS + AUDIO_ROWS + PREFIX;
const INNER: u64 = 56 * 128;

pub fn estimate(args: &[String]) -> Result<Value> {
    if args.len() > 3 {
        return Err("video-compute [CLOCK_MHZ [EXACT_FRACTION [OTHER_SECONDS]]]".into());
    }
    let arg = |i: usize, default: f64| -> Result<f64> {
        Ok(match args.get(i) {
            Some(v) => v.parse()?,
            None => default,
        })
    };
    let clock = arg(0, 2245.)?;
    let fraction = arg(1, 1.)?;
    let other = arg(2, 0.)?;
    if !(1.0..=10000.0).contains(&clock)
        || !(0.0..=1.0).contains(&fraction)
        || !other.is_finite()
        || other < 0.
    {
        return Err(
            "expected MHz in 1..10000, attention fraction in 0..1 and nonnegative overhead".into(),
        );
    }
    let peak = clock * WGPS * OPS_PER_WGP_CYCLE / 1e6;
    let projections = (2 * ROWS * PROJECTIONS * CALLS) as f64 / 1e12;
    let dense = (4 * ROWS * ROWS * INNER * CALLS) as f64 / 1e12;
    let active = dense * fraction;
    let targets = [600., 300.].map(|seconds| {
        let available: f64 = seconds - other;
        let required = (available > 0.).then(|| (projections + active) / available);
        let remaining = (peak * available - projections) / dense;
        json!({"target_s":seconds,"matrix_budget_s":available.max(0.),
            "required_matrix_tops":required,"required_peak_fraction":required.map(|v|v/peak),
            "projection_alone_fits_at_peak":remaining>=0.,
            "max_exact_fraction_at_peak":(remaining>=0.).then_some(remaining.min(1.)),
            "ideal_budget_fits":required.is_some_and(|r|r<=peak)})
    });
    Ok(
        json!({"schema_version":"0.2","kind":"arithmetic_scenario_not_a_render",
        "shape":[1312,736,120],"padded_frames":124,"text_rows":PREFIX,"video_rows":VIDEO_ROWS,
        "audio_rows":AUDIO_ROWS,"rows":ROWS,"block_calls":CALLS,"wmma_ops_per_wgp_cycle":OPS_PER_WGP_CYCLE,
        "assumed_mhz":clock,"wgps":WGPS,"peak_tops_per_type_not_additive":peak,
        "projection_teraops":projections,"dense_qk_pv_teraops":dense,"attention_exact_fraction":fraction,
        "projection_ideal_s":projections/peak,"attention_ideal_s":active/peak,
        "matrix_ideal_s":(projections+active)/peak,"assumed_other_s":other,
        "scenario_s":(projections+active)/peak+other,"targets":targets,
        "omitted":["padding","routing and pooled tail","dequantization and low-rank compensation","softmax","memory stalls","all costs outside the two matrix terms unless supplied"]}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dense_gfx1100_budget() -> Result<()> {
        let e = estimate(&[])?;
        assert_eq!(e["rows"], 35337);
        assert_eq!(e["block_calls"], 1250);
        assert_eq!(e["peak_tops_per_type_not_additive"], 91.9552);
        assert!((e["matrix_ideal_s"].as_f64().unwrap() - 856.900607).abs() < 1e-5);
        assert_eq!(e["targets"][0]["ideal_budget_fits"], false);
        assert!(e["targets"][1]["max_exact_fraction_at_peak"].is_null());
        Ok(())
    }
    #[test]
    fn routed_scenario_and_exhausted_budgets() -> Result<()> {
        let e = estimate(&["2245".into(), "0.2".into(), "122.19144".into()])?;
        assert!((e["scenario_s"].as_f64().unwrap() - 589.741268).abs() < 1e-5);
        let e = estimate(&["2245".into(), "0".into(), "600".into()])?;
        assert!(e["targets"][0]["required_matrix_tops"].is_null());
        for bad in [
            vec!["NaN".into()],
            vec!["0".into()],
            vec!["2245".into(), "1.1".into()],
            vec!["2245".into(), "1".into(), "-1".into()],
        ] {
            assert!(estimate(&bad).is_err());
        }
        Ok(())
    }
}
