//! M0 milestone 2: the same ConvRot int8 GEMM on the gfx1100 tensor cores.
//!
//! Two things are checked:
//!   1. **correctness** — the rocWMMA kernel must produce the exact same int32
//!      accumulator as the numpy fixture (integers, so equality is exact);
//!   2. **speed** — naive vs WMMA on a small square shape, to show the tensor-core path
//!      is actually being used rather than silently falling back.
//!
//! Shapes stay deliberately small (fixture 64x128x512, benchmark 512^3). Large GEMMs via
//! hipBLASLt have wedged this machine's driver; see docs/ROCm开发环境.md §3.

use std::path::PathBuf;

use tela_core::SafeTensors;
use tela_hip::{bench_convrot_gemm_i8, convrot_gemm_i8_with, GemmKernel};

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("target/fixtures/convrot_small.safetensors")
}

/// Deterministic int8 data for the benchmark, without pulling in a RNG crate.
fn pseudo_random_i8(len: usize, seed: u32) -> Vec<i8> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            ((state % 255) as i32 - 127) as i8
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    GemmKernel::Wmma.check_supported()?;
    let path = fixture_path();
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
    let acc_np = st.i32("acc")?;

    // ---- 1. correctness against the numpy fixture -------------------------
    println!("== correctness (fixture m={m} n={n} k={k}) ==");
    for kernel in [GemmKernel::Naive, GemmKernel::Wmma] {
        let acc = convrot_gemm_i8_with(&q, &codes, m, n, k, kernel)?;
        let mismatches = acc.iter().zip(acc_np.iter()).filter(|(a, b)| a != b).count();
        println!("{kernel:?}: {mismatches} / {} mismatches", acc.len());
        if mismatches != 0 {
            return Err(format!("{kernel:?} does not match the numpy accumulator").into());
        }
    }

    // ---- 2. naive vs tensor cores on a small square shape ------------------
    // Optional: pass m n k on the command line to probe another (still small) shape.
    let args: Vec<usize> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let (bm, bn, bk) = if args.len() >= 3 {
        (args[0], args[1], args[2])
    } else {
        (512usize, 512usize, 512usize)
    };
    assert!(
        bm * bn * bk <= 4096 * 4096 * 4096,
        "refusing shapes above 4096^3: large hipBLASLt shapes have wedged this GPU's driver"
    );
    let bq = pseudo_random_i8(bm * bk, 0x1234_5678);
    let bcodes = pseudo_random_i8(bn * bk, 0x9ABC_DEF0);
    let iters = 20;

    println!("\n== benchmark {bm}x{bn}x{bk}, {iters} iterations ==");
    let mut results = Vec::new();
    for kernel in [GemmKernel::Naive, GemmKernel::Wmma] {
        let (gflops, ms) = bench_convrot_gemm_i8(&bq, &bcodes, bm, bn, bk, kernel, iters)?;
        println!("{kernel:?}: {ms:.3} ms/iter, {gflops:.1} GFLOP/s");
        results.push((kernel, gflops));
    }

    if results.len() == 2 {
        let naive = results[0].1;
        let wmma = results[1].1;
        println!("\nWMMA speedup over naive: {:.2}x", wmma / naive);
        if wmma <= naive {
            return Err("the tensor-core path is not faster; check that it really emits v_wmma".into());
        }
    }

    println!("\nM0 milestone 2 PASSED (bit-exact + tensor cores active)");
    Ok(())
}
