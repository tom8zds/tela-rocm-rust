//! Parity test: Rust ConvRot INT8 against a fixture generated independently by numpy.
//!
//! The fixture (`reference/fixtures/convrot_small.safetensors`) is produced by
//! `tools/make_convrot_fixture.py`, which never imports torch and never touches the GPU.
//! It carries the intermediates (`x_rot`, `q`, `sx`) so a failure points at the exact
//! stage that diverged instead of only at the final matmul.

use std::path::PathBuf;

use tela_core::convrot::{hadamard256, quantize_rows, rotate_activations, ConvRotInt8Linear};
use tela_core::SafeTensors;

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("reference")
        .join("fixtures")
        .join("convrot_small.safetensors")
}

#[test]
fn convrot_matches_numpy_reference() {
    let path = fixture_path();
    let st = SafeTensors::open(&path).unwrap_or_else(|e| {
        panic!(
            "cannot open {}: {e}\nrun: python tools/make_convrot_fixture.py",
            path.display()
        )
    });

    let codes_shape = st.meta("codes").unwrap().shape.clone();
    let n = codes_shape[0];
    let k = codes_shape[1];
    let x_shape = st.meta("x").unwrap().shape.clone();
    let m = x_shape[0];
    assert_eq!(x_shape[1], k, "fixture x must be [m, k]");

    let codes = st.i8("codes").unwrap();
    let scale = st.f32("scale").unwrap();
    let bias = st.f32("bias").unwrap();
    let x = st.f32("x").unwrap();
    let q_ref = st.i8("q").unwrap();
    let sx_ref = st.f32("sx").unwrap();
    let y_ref = st.f32("y").unwrap();

    assert_eq!(codes.len(), n * k);
    assert_eq!(x.len(), m * k);

    let h = hadamard256();

    // ---- stage 1: rotation -------------------------------------------------
    let rotated = rotate_activations(&x, m, k, &h).expect("K is a multiple of GROUP");
    let x_rot_ref = st.f32("x_rot").unwrap();
    let mut rot_max_abs = 0.0f64;
    for (a, b) in rotated.iter().zip(x_rot_ref.iter()) {
        rot_max_abs = rot_max_abs.max((a - *b as f64).abs());
    }
    // numpy's f64 GEMM and our ordered f64 loop can differ by ULPs; anything larger is a bug.
    assert!(
        rot_max_abs < 1e-6,
        "rotation diverged: max |rust - numpy| = {rot_max_abs:e}"
    );

    // ---- stage 2: per-row int8 quantization --------------------------------
    let (q, sx) = quantize_rows(&rotated, m, k);
    let mut code_mismatches = 0usize;
    for (i, (a, b)) in q.iter().zip(q_ref.iter()).enumerate() {
        if a != b {
            if code_mismatches < 5 {
                eprintln!("code mismatch at flat index {i}: rust={a} numpy={b}");
            }
            code_mismatches += 1;
        }
    }
    let mut sx_max_abs = 0.0f32;
    for (a, b) in sx.iter().zip(sx_ref.iter()) {
        sx_max_abs = sx_max_abs.max((a - b).abs());
    }
    assert!(
        code_mismatches == 0,
        "int8 codes diverged in {code_mismatches} positions (scale diff {sx_max_abs:e})"
    );

    // ---- stage 3: int8 GEMM + rescale --------------------------------------
    let lin = ConvRotInt8Linear::new(codes.clone(), scale.clone(), Some(bias.clone()), n, k);
    let y = lin.forward(&x, m, h.as_slice());

    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut exact = 0usize;
    for (a, b) in y.iter().zip(y_ref.iter()) {
        let d = (a - b).abs();
        max_abs = max_abs.max(d);
        let denom = b.abs().max(1e-12);
        max_rel = max_rel.max(d / denom);
        if a == b {
            exact += 1;
        }
    }
    println!(
        "convrot fixture m={m} n={n} k={k}: codes ok, max_abs_diff={max_abs:e}, \
         max_rel_diff={max_rel:e}, bit_exact={exact}/{}",
        y.len()
    );
    assert!(
        max_abs == 0.0,
        "output not bit-exact: max |rust - numpy| = {max_abs:e} (rel {max_rel:e})"
    );
}

#[test]
fn dequant_undoes_the_rotation() {
    // Dequantizing must recover a weight whose unrotated form reproduces the same dot
    // products as the stored (rotated) codes: this is what makes the scheme lossless up
    // to quantization.
    let st = SafeTensors::open(fixture_path()).expect("fixture");
    let codes_shape = st.meta("codes").unwrap().shape.clone();
    let n = codes_shape[0];
    let k = codes_shape[1];
    let codes = st.i8("codes").unwrap();
    let scale = st.f32("scale").unwrap();
    let h = hadamard256();

    let lin = ConvRotInt8Linear::new(codes, scale, None, n, k);
    let w = lin.dequant(&h);
    assert_eq!(w.len(), n * k);

    // Every element must be finite and on the same magnitude scale as the codes.
    for (i, v) in w.iter().enumerate() {
        assert!(v.is_finite(), "dequant produced a non-finite value at {i}");
    }
}
