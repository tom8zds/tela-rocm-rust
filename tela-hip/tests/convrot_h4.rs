//! Run on the target GPU with `cargo test --release --test convrot_h4 -- --include-ignored --nocapture --test-threads=1`.
use std::time::Instant;
use tela_core::convrot::{hadamard256_cached, quantize_rows, rotate_activations};
use tela_hip::{prepare_bf16, prepare_bf16_h4, DeviceBuffer};

fn compare(m: usize, k: usize, bench: bool) -> Result<(), String> {
    let mut seed = 20261213_u32;
    let input: Vec<u16> = (0..m * k)
        .map(|i| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            // Include a zero row, signed values and several orders of magnitude.
            if i < k {
                0
            } else {
                ((seed >> 16) as u16 & 0x807f) | ((120 + (seed % 12) as u16) << 7)
            }
        })
        .collect();
    let x = DeviceBuffer::upload(&input)?;
    let h = DeviceBuffer::upload(hadamard256_cached())?;
    let mut xr = DeviceBuffer::new(m * k * 8)?;
    let mut run = |fast: bool| -> Result<_, String> {
        let mut q = DeviceBuffer::new(m * k)?;
        let mut sx = DeviceBuffer::new(m * 4)?;
        // Both paths synchronize after quantization. Exclude allocation, warm-up and copies.
        let mut times = Vec::new();
        for _ in 0..if bench { 6 } else { 1 } {
            let start = Instant::now();
            if fast {
                prepare_bf16_h4(&x, &mut xr, &mut q, &mut sx, m, k)?;
            } else {
                prepare_bf16(&x, &mut xr, &mut q, &mut sx, &h, m, k)?;
            }
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        times[1..].sort_by(f64::total_cmp);
        let mut codes = vec![0i8; m * k];
        let mut scales = vec![0f32; m];
        q.download(&mut codes)?;
        sx.download(&mut scales)?;
        Ok((codes, scales, times[times.len() / 2]))
    };
    let (dense, sx, dense_ms) = run(false)?;
    let (fast, fast_sx, fast_ms) = run(true)?;
    let mismatches = dense.iter().zip(&fast).filter(|(a, b)| a != b).count();
    let scales = sx
        .iter()
        .zip(&fast_sx)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    eprintln!("m={m} k={k} dense={dense_ms:.3} ms h4={fast_ms:.3} ms codes_diff={mismatches} scales_diff={scales}");
    assert_eq!((mismatches, scales), (0, 0));
    if !bench {
        let host: Vec<_> = input
            .iter()
            .map(|&v| f32::from_bits((v as u32) << 16))
            .collect();
        let rot = rotate_activations(&host, m, k, hadamard256_cached()).unwrap();
        assert_eq!((fast, fast_sx), quantize_rows(&rot, m, k));
    }
    Ok(())
}

#[test]
fn h4_matches_cpu_and_dense() -> Result<(), String> {
    if std::env::var("TELA_GPU").as_deref() == Ok("1") {
        compare(3, 256, false)?;
        compare(7, 768, false)?;
    }
    Ok(())
}

#[test]
#[ignore = "DiT shapes on the target GPU"]
fn h4_dit_shapes() -> Result<(), String> {
    for rows in [258, 2060] {
        for k in [5376, 7168, 14336] {
            compare(rows, k, true)?;
        }
    }
    Ok(())
}
