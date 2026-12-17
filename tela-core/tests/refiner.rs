//! Token refiner parity against a torch golden built from the real checkpoint.
//!
//!   python tools/make_refiner_fixture.py <checkpoint> --rows 2

use std::path::PathBuf;

use tela_core::linear_bf16::LinearBf16;
use tela_core::refiner::{refiner_forward, RefinerBlockWeights, RefinerWeights};
use tela_core::{MappedSafeTensors, SafeTensors};

fn checkpoint() -> Option<PathBuf> {
    let p = std::env::var("TELA_IMAGE_DIT").map(PathBuf::from).ok()?;
    p.exists().then_some(p)
}

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("reference")
        .join("fixtures")
        .join("refiner.safetensors")
}

fn linear(
    st: &MappedSafeTensors,
    name: &str,
    n: usize,
    k: usize,
    bias: Option<&str>,
) -> LinearBf16 {
    let w = st.f32_any(name).unwrap();
    let b = bias.map(|b| st.f32_any(b).unwrap());
    LinearBf16::new(w, b, n, k)
}

#[test]
fn refiner_matches_the_torch_golden() {
    let Some(ckpt) = checkpoint() else {
        println!("skipped: set TELA_IMAGE_DIT");
        return;
    };
    let fx = SafeTensors::open(fixture()).expect("fixture; run tools/make_refiner_fixture.py");
    let st = MappedSafeTensors::open(&ckpt).expect("checkpoint");

    let mut blocks = Vec::new();
    for i in 0..2 {
        let p = format!("token_refiner.blocks.{i}.");
        blocks.push(RefinerBlockWeights {
            qkv: linear(&st, &format!("{p}attn.qkv_proj.weight"), 21504, 5376, None),
            out_proj: linear(&st, &format!("{p}attn.out_proj.weight"), 5376, 7168, None),
            fc1: linear(&st, &format!("{p}mlp.fc1.weight"), 28672, 5376, None),
            fc2: linear(&st, &format!("{p}mlp.fc2.weight"), 5376, 14336, None),
            norm1: st.f32_any(&format!("{p}norm1.weight")).unwrap(),
            norm2: st.f32_any(&format!("{p}norm2.weight")).unwrap(),
            q_norm: st.f32_any(&format!("{p}attn.q_norm.weight")).unwrap(),
            k_norm: st.f32_any(&format!("{p}attn.k_norm.weight")).unwrap(),
        });
    }
    let weights = RefinerWeights {
        condition_proj: linear(
            &st,
            "condition_proj.weight",
            5376,
            5120,
            Some("condition_proj.bias"),
        ),
        blocks,
        final_norm: st.f32_any("token_refiner.final_norm.weight").unwrap(),
    };

    let states = fx.f32("states").unwrap();
    let text_ref = fx.f32("text").unwrap();
    let inv_freq = fx.f32("inv_freq").unwrap();
    let rows = states.len() / 5120;

    let text = refiner_forward(&states, rows, &weights, &inv_freq, 1e-5);

    let mut sq_err = 0.0f64;
    let mut sq_ref = 0.0f64;
    let mut max_abs = 0.0f32;
    for (a, b) in text.iter().zip(text_ref.iter()) {
        max_abs = max_abs.max((a - b).abs());
        sq_err += (*a as f64 - *b as f64).powi(2);
        sq_ref += (*b as f64).powi(2);
    }
    let rel_l2 = (sq_err / sq_ref).sqrt();
    println!("refiner: rows={rows}, max_abs_diff={max_abs:e}, rel_l2={rel_l2:e}");
    assert!(rel_l2 < 5e-2, "refiner diverged: rel_l2 {rel_l2:e}");
}

/// Without a second positional signal, identical input rows in the same
/// bidirectional sequence must produce identical outputs, even 64 tokens apart.
#[test]
fn repeated_refiner_rows_are_position_independent() {
    use tela_core::block::{HEADS, HEAD_DIM};
    let kv = HEADS * HEAD_DIM;
    let mut qkv = vec![0.; 3 * kv * 2];
    // Make attention sensitive to the first rotary pair. V depends on the
    // second input channel, so the surrounding rows contribute visibly.
    qkv[0] = 1.;
    qkv[kv * 2] = 1.;
    qkv[4 * kv + 1] = 1.;
    let mut out = vec![0.; 2 * kv];
    out[0] = 1.;
    let weights = RefinerWeights {
        condition_proj: LinearBf16::new(vec![1., 0., 0., 1.], None, 2, 2),
        final_norm: vec![1.; 2],
        blocks: vec![RefinerBlockWeights {
            qkv: LinearBf16::new(qkv, None, 3 * kv, 2),
            out_proj: LinearBf16::new(out, None, 2, kv),
            fc1: LinearBf16::new(vec![0.; 4], None, 2, 2),
            fc2: LinearBf16::new(vec![0.; 2], None, 2, 1),
            norm1: vec![1.; 2],
            norm2: vec![1.; 2],
            q_norm: vec![0.5; HEAD_DIM],
            k_norm: vec![0.5; HEAD_DIM],
        }],
    };
    let mut states = vec![1.; 65 * 2];
    for i in 1..32 {
        states[2 * i + 1] = -1.;
    }
    let text = refiner_forward(&states, 65, &weights, &[1.; 16], 1e-5);
    assert_eq!(&text[..2], &text[128..]);
    assert_ne!(&text[..2], &text[2..4]);
    assert_eq!(
        text,
        refiner_forward(&states, 65, &weights, &[0.; 16], 1e-5)
    );
}
