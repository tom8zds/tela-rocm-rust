//! End-to-end check of the M0 chain on the GPU:
//!
//!   fixture (numpy)  ->  int8 codes + quantized activations  ->  native HIP int8 GEMM
//!                    ->  compare the int32 accumulator and the rescaled f32 output
//!
//! The accumulator comparison must be exact (integers), so any mismatch is a real bug
//! rather than a rounding disagreement.
//!
//! Shape note: the fixture is m=64, n=128, k=512 -- tiny on purpose. Large GEMMs through
//! hipBLASLt have wedged this machine's display driver (see docs/ROCm开发环境.md §3);
//! this kernel shares none of that code path, but keep the shapes small anyway.

use std::path::PathBuf;

use tela_core::SafeTensors;
use tela_hip::{convrot_gemm_i8_with, GemmKernel};

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("target/fixtures/convrot_small.safetensors")
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(fixture_path);
    let st = SafeTensors::open(&path).map_err(|e| {
        format!(
            "cannot open {}: {e}\nrun: python tools/make_convrot_fixture.py",
            path.display()
        )
    })?;

    let codes_shape = st.meta("codes")?.shape.clone();
    let n = codes_shape[0];
    let k = codes_shape[1];
    let x_shape = st.meta("x")?.shape.clone();
    let m = x_shape[0];

    let q = st.i8("q")?;
    let codes = st.i8("codes")?;
    let scale = st.f32("scale")?;
    let bias = st.f32("bias")?;
    let sx = st.f32("sx")?;
    let acc_np = st.i32("acc")?;
    let y_ref = st.f32("y")?;

    println!("fixture: m={m} n={n} k={k}");
    #[cfg(tela_gfx1030)]
    let kernel = GemmKernel::Dot4;
    #[cfg(not(tela_gfx1030))]
    let kernel = GemmKernel::Naive;
    println!(
        "running {kernel:?} HIP int8 GEMM on {} ...",
        env!("TELA_COMPILED_ARCH")
    );

    tela_hip::select_device(0)?;
    let t0 = std::time::Instant::now();
    let acc_gpu = convrot_gemm_i8_with(&q, &codes, m, n, k, kernel)?;
    println!("kernel ok in {:?}", t0.elapsed());

    let mismatches = acc_gpu
        .iter()
        .zip(acc_np.iter())
        .filter(|(a, b)| a != b)
        .count();
    println!(
        "int32 accumulator mismatches: {mismatches} / {}",
        acc_gpu.len()
    );

    // Rescale on the CPU in the reference order and compare the final output.
    let mut y = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut v = (acc_gpu[i * n + j] as f32) * sx[i];
            v *= scale[j];
            v += bias[j];
            y[i * n + j] = v;
        }
    }
    let max_abs = y
        .iter()
        .zip(y_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let bit_exact = y
        .iter()
        .zip(y_ref.iter())
        .filter(|(a, b)| a.to_bits() == b.to_bits())
        .count();
    println!(
        "final output: max_abs_diff={max_abs:e}, bit_exact={bit_exact}/{}",
        y.len()
    );

    if mismatches != 0 || acc_np.len() != m * n || y_ref.len() != m * n || bit_exact != m * n {
        return Err(format!(
            "M0 GPU parity FAILED: {mismatches} accumulator mismatches, max_abs_diff {max_abs:e}"
        )
        .into());
    }
    println!("M0 GPU parity PASSED");
    Ok(())
}
