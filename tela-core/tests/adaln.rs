//! AdaLN curve + projection parity against a golden built from the real checkpoint.
//!
//! `reference/fixtures/adaln_curve.safetensors` holds the checkpoint's `adaln_t_table`,
//! `blocks.0.adaln_proj.linear.{weight,bias}` (F16/BF16 widened to F32), a set of timesteps,
//! and the numpy results for `sample_curve` and `project_adaln`.
//!
//! Regenerate with:
//!   python tools/make_adaln_fixture.py <checkpoint>

use std::path::PathBuf;

use tela_core::{project_adaln, sample_curve, SafeTensors, CURVE_WIDTH};

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("reference")
        .join("fixtures")
        .join("adaln_curve.safetensors")
}

#[test]
fn curve_matches_the_reference_interpolation() {
    let st = SafeTensors::open(fixture_path()).expect("fixture; run tools/make_adaln_fixture.py");
    let table = st.f32("table").unwrap();
    let t = st.f32("t").unwrap();
    let curve_ref = st.f32("curve").unwrap();
    let n = t.len();

    let mut max_abs = 0.0f32;
    for i in 0..n {
        let got = sample_curve(&table, t[i]);
        for j in 0..CURVE_WIDTH {
            let want = curve_ref[i * CURVE_WIDTH + j];
            max_abs = max_abs.max((got[j] - want).abs());
        }
    }
    println!("sample_curve over {n} timesteps: max_abs_diff={max_abs:e}");
    assert_eq!(max_abs, 0.0, "curve sampling diverged from the reference");
}

#[test]
fn adaln_projection_matches_the_reference() {
    let st = SafeTensors::open(fixture_path()).expect("fixture");
    let table = st.f32("table").unwrap();
    let t = st.f32("t").unwrap();
    let w = st.f32("w").unwrap();
    let b = st.f32("b").unwrap();
    let mod_ref = st.f32("mod").unwrap();

    let out_size = b.len();
    assert_eq!(w.len(), out_size * CURVE_WIDTH);
    assert_eq!(mod_ref.len(), t.len() * out_size);

    let mut max_abs = 0.0f32;
    let mut exact = 0usize;
    for (i, &ti) in t.iter().enumerate() {
        let curve = sample_curve(&table, ti);
        let got = project_adaln(&curve, &w, &b, out_size);
        let want = &mod_ref[i * out_size..(i + 1) * out_size];
        for (a, r) in got.iter().zip(want.iter()) {
            let d = (a - r).abs();
            max_abs = max_abs.max(d);
            if a == r {
                exact += 1;
            }
        }
    }
    println!(
        "project_adaln: {} x {out_size}, max_abs_diff={max_abs:e}, bit_exact={exact}/{}",
        t.len(),
        t.len() * out_size
    );
    assert_eq!(max_abs, 0.0, "adaln projection diverged from the reference");
}
