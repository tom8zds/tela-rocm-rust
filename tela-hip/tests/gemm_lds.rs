//! Staged validation of the 64x32x64 LDS kernel. Each test is an independent
//! process when invoked by name. Do not launch the original failing kernel.
use tela_hip::{bench_convrot_gemm_i8, convrot_gemm_i8_with, GemmKernel};

fn data(len: usize, mut x: u32) -> Vec<i8> {
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as i8
        })
        .collect()
}

fn small(kernel: GemmKernel, m: usize, n: usize, k: usize) -> Result<(), String> {
    let q = data(m * k, 91231);
    let b = data(n * k, 317);
    eprintln!("{kernel:?} start {m}x{n}x{k}");
    let output = convrot_gemm_i8_with(&q, &b, m, n, k, kernel)?;
    for (i, row) in q.chunks_exact(k).enumerate() {
        for (j, col) in b.chunks_exact(k).enumerate() {
            let dot: i32 = row
                .iter()
                .zip(col)
                .map(|(&x, &y)| x as i32 * y as i32)
                .sum();
            assert_eq!(output[i * n + j], dot, "({i},{j}) in {m}x{n}x{k}");
        }
    }
    eprintln!("{kernel:?} OK {m}x{n}x{k} exact CPU");
    Ok(())
}

#[test]
#[ignore = "target GPU, stage 1"]
fn lds_edges() -> Result<(), String> {
    for (m, n, k) in [
        (64, 32, 64),
        (1, 1, 16),
        (15, 31, 48),
        (16, 32, 64),
        (17, 33, 80),
        (63, 63, 128),
        (65, 64, 256),
        (76, 32, 5376),
        (2060, 32, 64),
    ] {
        small(GemmKernel::Lds, m, n, k)?;
    }
    Ok(())
}

// Always give the old WMMA reference complete, initialized rows. Give the
// new kernel exactly m rows, including the unpadded 12-row tail at m=2060.
fn parity(kernel: GemmKernel, m: usize, n: usize, k: usize) -> Result<(), String> {
    let mp = m.div_ceil(64) * 64;
    let mut q = data(m * k, 0xad12);
    q.resize(mp * k, 0);
    let b = data(n * k, 0x17ab);
    eprintln!("{m}x{n}x{k} reference m={mp}");
    let reference = convrot_gemm_i8_with(&q, &b, mp, n, k, GemmKernel::Wmma)?;
    eprintln!(
        "{m}x{n}x{k} launching {kernel:?} with {} input bytes, {} output bytes",
        m * k,
        m * n * 4
    );
    let output = convrot_gemm_i8_with(&q[..m * k], &b, m, n, k, kernel)?;
    if let Some(at) = output.iter().zip(&reference).position(|(a, b)| a != b) {
        return Err(format!(
            "first difference at ({},{}): {} vs {}",
            at / n,
            at % n,
            output[at],
            reference[at]
        ));
    }
    eprintln!(
        "{kernel:?} OK {m}x{n}x{k} exact int32, {} values",
        output.len()
    );
    Ok(())
}

#[test]
#[ignore = "target GPU, stage 2"]
fn lds_axes() -> Result<(), String> {
    for (m, n) in [(64, 21504), (76, 21504), (2060, 1024), (2112, 1024)] {
        parity(GemmKernel::Lds, m, n, 5376)?;
    }
    Ok(())
}

#[test]
#[ignore = "target GPU, stage 3"]
fn lds_widths() -> Result<(), String> {
    for n in [4096, 8192, 16384] {
        parity(GemmKernel::Lds, 2060, n, 5376)?;
    }
    Ok(())
}

#[test]
#[ignore = "target GPU, stage 4, QKV with physical padding"]
fn lds_padded_qkv() -> Result<(), String> {
    parity(GemmKernel::Lds, 2112, 21504, 5376)
}

#[test]
#[ignore = "target GPU, stage 5, QKV with exactly 2060 rows"]
fn lds_raw_qkv() -> Result<(), String> {
    parity(GemmKernel::Lds, 2060, 21504, 5376)
}

#[test]
#[ignore = "target GPU, only after all five correctness stages pass"]
fn lds_timing() -> Result<(), String> {
    let (m, n, k) = (2112, 21504, 5376);
    let q = data(m * k, 0xad12);
    let b = data(n * k, 0x17ab);
    for kernel in [GemmKernel::Wmma, GemmKernel::Register, GemmKernel::Lds] {
        let (gops, ms) = bench_convrot_gemm_i8(&q, &b, m, n, k, kernel, 5)?;
        eprintln!(
            "{kernel:?} {m}x{n}x{k} {ms:.3} ms {:.2} TOPS",
            gops / 1000.0
        );
    }
    Ok(())
}

#[test]
#[ignore = "target GPU, after pipeline_canary"]
fn pipeline_edges() -> Result<(), String> {
    for (m, n, k) in [
        (1, 1, 16),
        (15, 17, 48),
        (64, 64, 32),
        (65, 63, 80),
        (76, 65, 128),
        (128, 192, 512),
        (2060, 64, 64),
    ] {
        small(GemmKernel::Pipeline, m, n, k)?;
    }
    Ok(())
}

#[test]
#[ignore = "target GPU, after pipeline_edges"]
fn pipeline_shapes() -> Result<(), String> {
    for (m, n) in [
        (64, 21504),
        (2060, 1024),
        (2060, 4096),
        (2060, 16384),
        (2060, 21504),
    ] {
        parity(GemmKernel::Pipeline, m, n, 5376)?;
    }
    for m in [320, 2112] {
        for (n, k) in [(5376, 7168), (5376, 14336), (21504, 5376), (28672, 5376)] {
            parity(GemmKernel::Pipeline, m, n, k)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "target GPU, after pipeline_shapes"]
fn pipeline_timing() -> Result<(), String> {
    for m in [320, 2112] {
        for (n, k) in [(5376, 7168), (5376, 14336), (21504, 5376), (28672, 5376)] {
            let q = data(m * k, 0xad12);
            let b = data(n * k, 0x17ab);
            let time = |kernel| bench_convrot_gemm_i8(&q, &b, m, n, k, kernel, 5).map(|t| t.1);
            let mut a = [0.; 3];
            let mut b_ms = [0.; 3];
            for i in 0..3 {
                if i % 2 == 0 {
                    a[i] = time(GemmKernel::Wmma)?;
                    b_ms[i] = time(GemmKernel::Pipeline)?;
                } else {
                    b_ms[i] = time(GemmKernel::Pipeline)?;
                    a[i] = time(GemmKernel::Wmma)?;
                }
            }
            a.sort_by(f64::total_cmp);
            b_ms.sort_by(f64::total_cmp);
            eprintln!(
                "{m}x{n}x{k} WMMA={:.3}ms pipeline={:.3}ms speedup={:.2}x",
                a[1],
                b_ms[1],
                a[1] / b_ms[1]
            );
        }
    }
    Ok(())
}
