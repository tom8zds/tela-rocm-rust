//! AdaNorm (RMSNorm + AdaLN affine) and SwiGLU parity against a golden built from real
//! block-0 weights.
//!
//! Regenerate with:
//!   python tools/make_norm_fixture.py <checkpoint>

use std::path::PathBuf;

use tela_core::{ada_rms_norm, swiglu, to_bf16, SafeTensors};

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("reference")
        .join("fixtures")
        .join("norm_glu.safetensors")
}

#[test]
fn ada_rms_norm_matches_the_reference() {
    let st = SafeTensors::open(fixture_path()).expect("fixture; run tools/make_norm_fixture.py");
    let w = st.f32("norm_w").unwrap();
    let h = st.f32("h").unwrap();
    let shift = st.f32("shift").unwrap();
    let scale = st.f32("scale").unwrap();
    let y_ref = st.f32("y").unwrap();

    let cols = w.len();
    let rows = h.len() / cols;
    assert_eq!(shift.len(), rows * cols);
    assert_eq!(y_ref.len(), rows * cols);

    let eps = 1e-5f32;
    let mut mismatches = 0usize;
    let mut max_abs = 0.0f32;
    for r in 0..rows {
        let h_row = &h[r * cols..(r + 1) * cols];
        let s_row = &shift[r * cols..(r + 1) * cols];
        let c_row = &scale[r * cols..(r + 1) * cols];
        let got = ada_rms_norm(h_row, &w, s_row, c_row, eps);
        let want = &y_ref[r * cols..(r + 1) * cols];
        for (a, b) in got.iter().zip(want.iter()) {
            max_abs = max_abs.max((a - b).abs());
            if a != b {
                mismatches += 1;
            }
        }
    }
    println!(
        "ada_rms_norm: {rows} rows x {cols}, mismatches={mismatches}, max_abs_diff={max_abs:e}"
    );
    assert_eq!(mismatches, 0, "AdaNorm diverged from the reference");
}

#[test]
fn swiglu_matches_the_reference() {
    let st = SafeTensors::open(fixture_path()).expect("fixture");
    let gate = st.f32("gate").unwrap();
    let up = st.f32("up").unwrap();
    let glu_ref = st.f32("glu").unwrap();

    let mut out = vec![0.0f32; gate.len()];
    swiglu(&gate, &up, &mut out);

    let mut mismatches = 0usize;
    let mut max_abs = 0.0f32;
    for (a, b) in out.iter().zip(glu_ref.iter()) {
        // The reference rounds the product to bf16, as tela does when it writes the buffer.
        let a_bf = to_bf16(*a);
        max_abs = max_abs.max((a_bf - b).abs());
        if a_bf != *b {
            mismatches += 1;
        }
    }
    println!(
        "swiglu: {} values, mismatches={mismatches}, max_abs_diff={max_abs:e}",
        out.len()
    );
    assert_eq!(mismatches, 0, "SwiGLU diverged from the reference");
}
