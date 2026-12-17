//! Parity against a slice cut out of the **real** image checkpoint.
//!
//! `reference/fixtures/real_w4a8_slice.safetensors` holds 32 output rows of
//! `blocks.0.attn.qkv_proj.weight` from
//! `minimax_h3_image_pruned_int8_convrot.safetensors`, plus the float weight numpy
//! produces by following tela-rocm's `Int8ConvRotLinear.dequant`.
//!
//! Regenerate with:
//!   python tools/make_real_slice_fixture.py <checkpoint> --rows 32

use std::path::PathBuf;

use tela_core::convrot::{hadamard256, ConvRotInt8Linear};
use tela_core::SafeTensors;

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("reference")
        .join("fixtures")
        .join("real_w4a8_slice.safetensors")
}

#[test]
fn real_checkpoint_dequant_matches_numpy() {
    let path = fixture_path();
    let st = SafeTensors::open(&path).unwrap_or_else(|e| {
        panic!(
            "cannot open {}: {e}\nrun: python tools/make_real_slice_fixture.py <checkpoint>",
            path.display()
        )
    });

    let codes_shape = st.meta("codes").unwrap().shape.clone();
    let n = codes_shape[0];
    let k = codes_shape[1];
    let codes = st.i8("codes").unwrap();
    let scale = st.f32("scale").unwrap();
    let w_ref = st.f32("w").unwrap();

    assert_eq!(codes.len(), n * k);
    assert_eq!(w_ref.len(), n * k);

    let h = hadamard256();
    let lin = ConvRotInt8Linear::new(codes, scale, None, n, k);
    let w = lin.dequant(&h);

    let mut max_abs = 0.0f32;
    let mut exact = 0usize;
    for (a, b) in w.iter().zip(w_ref.iter()) {
        let d = (a - b).abs();
        max_abs = max_abs.max(d);
        if a == b {
            exact += 1;
        }
    }
    println!(
        "real checkpoint slice: rows={n} k={k}, max_abs_diff={max_abs:e}, \
         bit_exact={exact}/{}",
        w.len()
    );
    assert_eq!(
        max_abs, 0.0,
        "dequant diverged from numpy on real weights: max |rust - numpy| = {max_abs:e}"
    );
}
