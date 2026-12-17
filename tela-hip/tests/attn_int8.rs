//! Compare the opt-in gfx1100 kernel against the original DiT flash path.
use std::time::Instant;
use tela_hip::dev_block::Attention::{self, Bf16Compensated, Bf16Wmma, Int8};
use tela_hip::{attn_int8, device_attn, try_device_wait, DeviceBuffer};

const D: usize = 128;

fn bf16(x: f32) -> u16 {
    (tela_core::norm::to_bf16(x).to_bits() >> 16) as u16
}

fn fp32(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

fn compare(
    rows: usize,
    heads: usize,
    uniform: bool,
    bench: bool,
    mode: Attention,
) -> Result<(), String> {
    let stride = heads * D;
    let n = rows * stride;
    let scale = 1.0 / (D as f32).sqrt();
    let mut seed = 12345u32;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed as f32 / u32::MAX as f32 - 0.5) * 12f32.sqrt()
    };
    let mut q = vec![0u16; n];
    let mut k = vec![0u16; n];
    let mut v = vec![0u16; n];
    for i in 0..n {
        if uniform {
            // Only the last key contributes. Including padded keys in softmax,
            // losing the tail, or mixing heads all give a different mean.
            if i >= n - stride {
                v[i] = bf16((i % stride) as f32 - 127.0);
            }
        } else {
            q[i] = bf16(rnd());
            k[i] = bf16(rnd() + if i % D < 4 { 6.0 } else { 0.0 });
            v[i] = bf16(rnd());
        }
    }
    let dq = DeviceBuffer::upload(&q)?;
    let dk = DeviceBuffer::upload(&k)?;
    let dv = DeviceBuffer::upload(&v)?;
    let mut scratch = DeviceBuffer::new(attn_int8::workspace_bytes(rows, heads)?)?;
    let mut reference = DeviceBuffer::new(n * 2)?;
    let mut actual = DeviceBuffer::new(n * 2)?;
    let mut times = [Vec::new(), Vec::new()];
    for round in 0..if bench { 6 } else { 1 } {
        for idx in [round % 2, 1 - round % 2] {
            let start = Instant::now();
            if idx == 0 {
                device_attn(&dq, &dk, &dv, &mut reference, rows, heads, D, scale)?;
            } else if matches!(mode, Bf16Wmma | Bf16Compensated) {
                let run = if mode == Bf16Compensated {
                    tela_hip::attn_bf16::run_compensated
                } else {
                    tela_hip::attn_bf16::run
                };
                run(&dq, &dk, &dv, &mut actual, &mut scratch, rows, heads, scale)?;
            } else {
                attn_int8::run(&dq, &dk, &dv, &mut actual, &mut scratch, rows, heads, scale)?;
            }
            try_device_wait()?;
            if round > 0 {
                times[idx].push(start.elapsed().as_secs_f64() * 1000.0);
            }
        }
    }
    let mut got = vec![0u16; n];
    let mut expected = vec![0u16; n];
    actual.download(&mut got)?;
    reference.download(&mut expected)?;
    let (mut err, mut norm, mut max_abs) = (0f64, 0f64, 0f64);
    for i in 0..n {
        let y = fp32(got[i]) as f64;
        let target = if uniform {
            fp32(v[n - stride + i % stride]) as f64 / rows as f64
        } else {
            fp32(expected[i]) as f64
        };
        assert!(y.is_finite() && target.is_finite(), "nonfinite at {i}");
        let diff = (y - target).abs();
        max_abs = max_abs.max(diff);
        err += diff * diff;
        norm += target * target;
    }
    let rel = (err / norm).sqrt();
    eprint!("rows={rows} heads={heads} uniform={uniform} rel_l2={rel:.4e} max_abs={max_abs:.4e}");
    if bench {
        let [flash, candidate] = times.map(|mut t| {
            t.sort_by(f64::total_cmp);
            t[t.len() / 2]
        });
        let label = mode.name();
        eprint!(
            " flash={flash:.3} ms {label}={candidate:.3} ms speedup={:.2}x",
            flash / candidate
        );
    }
    eprintln!();
    let tolerance = if uniform {
        0.004
    } else if mode == Bf16Compensated {
        0.001
    } else if mode == Bf16Wmma {
        0.004
    } else {
        0.03
    };
    assert!(rel < tolerance, "rows={rows} rel_l2={rel} >= {tolerance}");
    Ok(())
}

#[test]
fn tails_and_heads() -> Result<(), String> {
    if std::env::var("TELA_GPU").as_deref() == Ok("1") {
        for rows in [1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 258] {
            compare(rows, 3, true, false, Int8)?;
            compare(rows, 3, false, false, Int8)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "full DiT head count on RX 7900 GRE"]
fn dit_shapes() -> Result<(), String> {
    for rows in [256, 2048, 2060] {
        compare(rows, 56, false, true, Int8)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an idle gfx1100 GPU"]
fn image_2mp_attention() -> Result<(), String> {
    // Exact 1088x1920 single-reference Studio shape, including the last key.
    compare(2255, 56, true, false, Bf16Wmma)?;
    compare(2255, 56, false, true, Bf16Wmma)?;
    compare(2255, 56, false, true, Int8)
}

#[test]
#[ignore = "requires an idle gfx1100 GPU"]
fn image_compensated_attention() -> Result<(), String> {
    for rows in [1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 4097] {
        compare(rows, 3, true, false, Bf16Compensated)?;
        compare(rows, 3, false, false, Bf16Compensated)?;
    }
    compare(2255, 56, true, false, Bf16Compensated)?;
    compare(2255, 56, false, true, Bf16Compensated)
}

#[test]
#[ignore = "requires an idle gfx1100 GPU"]
fn bf16_wmma_tails() -> Result<(), String> {
    for rows in [1, 15, 16, 17, 31, 32, 33, 63, 127, 128, 129, 258, 4097] {
        compare(rows, 3, true, false, Bf16Wmma)?;
        compare(rows, 3, false, false, Bf16Wmma)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an idle gfx1100 GPU"]
fn int8_query_boundary() -> Result<(), String> {
    // Only the last key contributes. Every query, including the one in the
    // second launch, must produce the same nonzero expected mean.
    compare(16385, 1, true, false, Int8)?;
    compare(16385, 1, false, false, Int8)
}

// Compare the two dense INT8 implementations byte for byte. Keep the full
// sequence lengths even in the one-head tail cases and verify all output rows.
fn compare_staged(rows: usize, heads: usize, repeats: usize) -> Result<(), String> {
    let n = rows * heads * D;
    let mut seed = 12345u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        bf16(((seed >> 16) as f32 - 32768.) / 16384.)
    };
    let mut input = || DeviceBuffer::upload(&(0..n).map(|_| random()).collect::<Vec<_>>());
    let q = input()?;
    let k = input()?;
    let v = input()?;
    let mut scratch = DeviceBuffer::new(attn_int8::workspace_bytes(rows, heads)?)?;
    let mut outputs = [DeviceBuffer::new(n * 2)?, DeviceBuffer::new(n * 2)?];
    let mut times = [Vec::new(), Vec::new()];
    for i in 0..=repeats {
        for j in [i % 2, 1 - i % 2] {
            let run = if j == 0 {
                attn_int8::run
            } else {
                attn_int8::run_staged
            };
            let start = Instant::now();
            run(
                &q,
                &k,
                &v,
                &mut outputs[j],
                &mut scratch,
                rows,
                heads,
                1. / (D as f32).sqrt(),
            )?;
            try_device_wait()?;
            if i > 0 {
                times[j].push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
    }
    let mut a = vec![0u16; n];
    let mut b = vec![0u16; n];
    outputs[0].download(&mut a)?;
    outputs[1].download(&mut b)?;
    if let Some(i) = a
        .iter()
        .zip(&b)
        .position(|(&x, &y)| x != y || !fp32(x).is_finite())
    {
        return Err(format!(
            "staged scales mismatch or nonfinite rows={rows} heads={heads} at {i}: {} vs {}",
            a[i], b[i]
        ));
    }
    if repeats > 0 {
        let [before, after] = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            v[repeats / 2]
        });
        eprintln!("rows={rows} heads={heads} original_ms={before:.3} staged_ms={after:.3} speedup={:.3} exact=true",before/after);
    }
    Ok(())
}
#[test]
#[ignore = "requires an idle gfx1100 GPU"]
fn staged_scale_tails() -> Result<(), String> {
    for rows in [1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 4097, 16385] {
        compare_staged(rows, 3, 0)?;
    }
    Ok(())
}
#[test]
#[ignore = "requires an idle gfx1100 GPU with 6 GiB free"]
fn staged_scale_profile() -> Result<(), String> {
    for rows in [11178, 35313, 45000] {
        compare_staged(rows, 56, 3)?;
    }
    Ok(())
}
