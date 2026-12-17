//! Exact int32 parity of the register-tiled GEMM, independent of model files.
use tela_hip::{bench_convrot_gemm_i8, convrot_gemm_i8_with, GemmKernel};

fn inputs(len: usize, mut seed: u32) -> Vec<i8> {
    (0..len)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as i8
        })
        .collect()
}

fn compare(m: usize, n: usize, k: usize, bench: bool) -> Result<(), String> {
    let q = inputs(m * k, 76351);
    let codes = inputs(n * k, 117);
    let run = |kernel| convrot_gemm_i8_with(&q, &codes, m, n, k, kernel);
    let reference = run(GemmKernel::Wmma)?;
    let reg = run(GemmKernel::Register)?;
    if let Some(i) = reference.iter().zip(&reg).position(|(a, b)| a != b) {
        return Err(format!(
            "{m}x{n}x{k} mismatch at ({},{}): {} vs {}",
            i / n,
            i % n,
            reference[i],
            reg[i]
        ));
    }
    if !bench {
        assert_eq!(reg, run(GemmKernel::Naive)?);
    } else {
        drop((reference, reg));
        let time = |kernel| bench_convrot_gemm_i8(&q, &codes, m, n, k, kernel, 5);
        let (_, base) = time(GemmKernel::Wmma)?;
        let (gops, opt) = time(GemmKernel::Register)?;
        eprintln!(
            "{m}x{n}x{k} diff=0 wmma={base:.3} ms reg={opt:.3} ms speedup={:.2}x {:.2} TOPS",
            base / opt,
            gops / 1000.0
        );
    }
    Ok(())
}

#[test]
fn register_tiles() -> Result<(), String> {
    if std::env::var("TELA_GPU").as_deref() == Ok("1") {
        compare(64, 128, 16, false)?;
        compare(192, 384, 512, false)?;
        for (m, n) in [(63, 128), (64, 129)] {
            let result = convrot_gemm_i8_with(
                &vec![1; m * 16],
                &vec![1; n * 16],
                m,
                n,
                16,
                GemmKernel::Register,
            );
            assert!(result.is_err());
        }
    }
    Ok(())
}

#[test]
#[ignore = "full-size DiT matrices on the target GPU"]
fn register_dit() -> Result<(), String> {
    // Same padding used by the DiT runner for 258 and 2060 rows.
    for m in [320, 2112] {
        for (n, k) in [(5376, 7168), (5376, 14336), (21504, 5376), (28672, 5376)] {
            compare(m, n, k, true)?;
        }
    }
    Ok(())
}
