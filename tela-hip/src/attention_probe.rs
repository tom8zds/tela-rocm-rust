//! Standalone TPES L2. Reuse production launchers, with one interior event
//! after packing. Never time allocations, downloads or CPU comparisons.
use crate::{
    attn_bf16, attn_int8,
    dev_block::{Attention, HEADS, HEAD_DIM},
    device_attn,
    events::Events,
    DeviceBuffer,
};
use serde_json::{json, Value};

use crate::events::stats;
pub(crate) fn errors(reference: &[u16], actual: &[u16]) -> Value {
    let (mut nan, mut inf, mut norm, mut err, mut max) = (0usize, 0usize, 0f64, 0f64, 0f64);
    for (&a, &b) in reference.iter().zip(actual) {
        let (x, y) = (
            f32::from_bits((a as u32) << 16) as f64,
            f32::from_bits((b as u32) << 16) as f64,
        );
        if y.is_nan() {
            nan += 1;
            continue;
        }
        if y.is_infinite() {
            inf += 1;
            continue;
        }
        let delta = (x - y).abs();
        norm += x * x;
        err += delta * delta;
        max = max.max(delta);
    }
    let clean = nan + inf == 0 && norm.is_finite();
    json!({"nan_count":nan,"inf_count":inf,"max_abs":clean.then_some(max),
        "relative_l2":(clean && norm>0.).then(||(err/norm).sqrt())})
}
fn probe(rows: usize) -> Result<(), String> {
    if !(1..=18944).contains(&rows) {
        return Err("TPES requires actual image rows in 1..18944".into());
    }
    let n = rows * HEADS * HEAD_DIM;
    let mut seed = 12345u32;
    let mut input = |key: bool| {
        let bits: Vec<u16> = (0..n)
            .map(|i| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let x = (seed as f32 / u32::MAX as f32 - 0.5) * 12f32.sqrt();
                (tela_core::to_bf16(x + if key && i % HEAD_DIM < 4 { 6. } else { 0. }).to_bits()
                    >> 16) as u16
            })
            .collect();
        DeviceBuffer::upload(&bits)
    };
    let (q, k, v) = (input(false)?, input(true)?, input(false)?);
    use Attention::*;
    let modes = [Bf16, Bf16Wmma, Int8, Bf16Compensated];
    let scratch_bytes = [
        0,
        rows.next_multiple_of(32) * HEADS * HEAD_DIM * 2,
        attn_int8::workspace_bytes(rows, HEADS)?,
        rows.next_multiple_of(32) * HEADS * HEAD_DIM * 2,
    ];
    let scratch = DeviceBuffer::new(*scratch_bytes.iter().max().unwrap())?;
    let mut outputs: Vec<_> = modes
        .iter()
        .map(|_| DeviceBuffer::new(2 * n))
        .collect::<Result<_, _>>()?;
    let scale = 1. / (HEAD_DIM as f32).sqrt();
    let mut samples: Vec<[Vec<f64>; 3]> = vec![Default::default(); modes.len()];
    let timer = Events::<3>::new()?;
    for round in 0..25 {
        for offset in 0..modes.len() {
            let index = (round + offset) % modes.len();
            let out = &mut outputs[index];
            let mode = modes[index];
            timer.mark(0)?;
            if mode == Bf16 {
                device_attn(&q, &k, &v, out, rows, HEADS, HEAD_DIM, scale)?;
            } else {
                let launch = if mode == Int8 {
                    attn_int8::hip_attn_int8
                } else {
                    attn_bf16::hip_attn_bf16
                };
                // All tensors are owned here and sized for exactly the shape passed.
                let rc = unsafe {
                    launch(
                        q.ptr,
                        k.ptr,
                        v.ptr,
                        out.ptr,
                        rows as i32,
                        HEADS as i32,
                        scale,
                        scratch.ptr,
                        scratch_bytes[index],
                        i32::from(mode == Bf16Compensated),
                        *timer.ptr().add(1),
                    )
                };
                if rc != 0 {
                    return Err(crate::hip_error(rc));
                }
            }
            timer.mark(2)?;
            timer.finish()?;
            if round >= 5 {
                let [total, prep, attention] = &mut samples[index];
                total.push(timer.ms(0, 2)?);
                if mode != Bf16 {
                    prep.push(timer.ms(0, 1)?);
                }
                attention.push(timer.ms(usize::from(mode != Bf16), 2)?);
            }
        }
    }
    let mut reference = vec![0u16; n];
    outputs[0].download(&mut reference)?;
    let mut got = vec![0u16; n];
    let mut ok = true;
    for (i, mode) in modes.iter().enumerate() {
        outputs[i].download(&mut got)?;
        let quality = errors(&reference, &got);
        let tolerance = [0., 0.004, 0.03, 0.001][i];
        let passed = quality["relative_l2"]
            .as_f64()
            .is_some_and(|x| x <= tolerance);
        ok &= passed;
        let [total, prep, attention] = &samples[i];
        println!(
            "TPES_ATTN_V02 {}",
            json!({"schema_version":"0.2","run_kind":"micro","rows":rows,
            "heads":HEADS,"head_dim":HEAD_DIM,"mode":mode.name(),"timing":"hip_events","warmup":5,"runs":20,
            "input":"synthetic-bf16-xorshift-12345","workspace_bytes":scratch_bytes[i],
            "preparation":match mode{Bf16=>"none",Int8=>"statistics+quantize+pack",_=>"transpose_v"},
            "preparation_ms":(!prep.is_empty()).then(||stats(prep)),"attention_ms":stats(attention),
            "total_ms":stats(total),"quality":quality,"passed":passed,"l2_limit":tolerance})
        );
    }
    if !ok {
        return Err("TPES attention numerical check failed".into());
    }
    Ok(())
}
#[test]
#[ignore = "requires idle gfx1100 and TPES_ROWS from actual layout.joint_rows"]
fn actual_image_rows() -> Result<(), String> {
    let rows =
        std::env::var("TPES_ROWS").map_err(|_| "set TPES_ROWS, comma-separated joint lengths")?;
    crate::select_device(0)?;
    for value in rows.split(',') {
        probe(value.trim().parse().map_err(|_| "invalid TPES_ROWS")?)?;
    }
    Ok(())
}
#[test]
fn probe_quality_and_even_median() {
    assert_eq!(stats(&[5., 1., 2., 4.])["median"], 3.);
    assert_eq!(errors(&[0x3f80], &[0x4000])["relative_l2"], 1.);
    let v = errors(&[0; 3], &[0x7fc1, 0xff80, 0x7f80]);
    assert_eq!(v["nan_count"], 1);
    assert_eq!(v["inf_count"], 2);
    assert!(v["relative_l2"].is_null());
}
