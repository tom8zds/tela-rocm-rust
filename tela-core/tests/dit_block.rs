//! One full DiT block against a torch golden built from the real block-0 weights.
//!
//! This is the integration test for the block wiring: AdaNorm, int8 linears, q/k RMSNorm,
//! split-half RoPE, unmasked attention, SwiGLU and the AdaLN gates, in the order tela uses.
//!
//! The comparison is not bit-exact on purpose: torch's `rms_norm` and `sdpa` reduce in a
//! different order than the scalar reference here, so the bf16 rounding occasionally lands
//! one ulp away. The test reports both the exact-match rate and the worst relative error.
//!
//! Requires the checkpoint (TELA_IMAGE_DIT) and the fixture:
//!   python tools/make_block_fixture.py <checkpoint>

use std::path::PathBuf;

use tela_core::block::{dit_block_forward, rope_angles, BlockWeights, Modulation, SegmentKind};
use tela_core::convrot::ConvRotInt8Linear;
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
        .join("dit_block.safetensors")
}

fn linear(st: &MappedSafeTensors, name: &str, n: usize, k: usize) -> ConvRotInt8Linear {
    let codes = st.i8(name).unwrap().to_vec();
    let scale = st.f32(&name.replace(".weight", ".weight_scale")).unwrap();
    ConvRotInt8Linear::new(codes, scale, None, n, k)
}

#[test]
fn dit_block_matches_the_torch_golden() {
    let Some(ckpt) = checkpoint() else {
        println!("skipped: set TELA_IMAGE_DIT");
        return;
    };
    let fx = SafeTensors::open(fixture()).expect("fixture; run tools/make_block_fixture.py");
    let st = MappedSafeTensors::open(&ckpt).expect("checkpoint");

    let p = "blocks.0.";
    let weights = BlockWeights {
        qkv: linear(&st, &format!("{p}attn.qkv_proj.weight"), 21504, 5376),
        out_proj: linear(&st, &format!("{p}attn.out_proj.weight"), 5376, 7168),
        fc1: linear(&st, &format!("{p}mlp.fc1.weight"), 28672, 5376),
        fc2: linear(&st, &format!("{p}mlp.fc2.weight"), 5376, 14336),
        norm1: st.f32_any(&format!("{p}norm1.weight")).unwrap(),
        norm2: st.f32_any(&format!("{p}norm2.weight")).unwrap(),
        q_norm: st.f32_any(&format!("{p}attn.q_norm.weight")).unwrap(),
        k_norm: st.f32_any(&format!("{p}attn.k_norm.weight")).unwrap(),
    };

    let h_in = fx.f32("h_in").unwrap();
    let mod_rows = fx.f32("mod").unwrap();
    let cos = fx.f32("cos").unwrap();
    let sin = fx.f32("sin").unwrap();
    let h_out = fx.f32("h_out").unwrap();
    let seg_kind = fx.i32("seg_kind").unwrap();

    let hidden = 5376usize;
    let rows = h_in.len() / hidden;
    let segments: Vec<(usize, SegmentKind)> = seg_kind
        .iter()
        .map(|&k| {
            (
                0usize,
                match k {
                    1 => SegmentKind::Text,
                    2 => SegmentKind::Audio,
                    _ => SegmentKind::Video,
                },
            )
        })
        .collect();
    assert_eq!(segments.len(), rows);

    let mut h = h_in.clone();
    let modulation = Modulation { rows: &mod_rows, hidden };
    let stages = dit_block_forward(&mut h, rows, &weights, &modulation, &cos, &sin, &segments, 1e-5);

    // Stage-by-stage: the first stage that diverges localises the bug.
    let stage_refs: [(&str, &Vec<f32>, &str); 8] = [
        ("msa", &stages.msa, "s_msa"),
        ("qkv", &stages.qkv, "s_qkv"),
        ("attn", &stages.attn, "s_attn"),
        ("proj", &stages.proj, "s_proj"),
        ("h2", &stages.h2, "s_h2"),
        ("fc1", &stages.fc1, "s_fc1"),
        ("act", &stages.act, "s_act"),
        ("mlp", &stages.mlp, "s_mlp"),
    ];
    for (label, got, key) in stage_refs {
        let want = fx.f32(key).unwrap();
        let mut max_abs = 0.0f32;
        let mut worst = (0usize, 0.0f32, 0.0f32);
        for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            let d = (a - b).abs();
            if d > max_abs {
                max_abs = d;
                worst = (i, *a, *b);
            }
        }
        println!(
            "  stage {label:5}: max_abs_diff={max_abs:e}  (worst idx {} rust={} torch={})",
            worst.0, worst.1, worst.2
        );
    }

    let mut exact = 0usize;
    let mut max_abs = 0.0f32;
    let mut sq_err = 0.0f64;
    let mut sq_ref = 0.0f64;
    for (a, b) in h.iter().zip(h_out.iter()) {
        let d = (a - b).abs();
        max_abs = max_abs.max(d);
        sq_err += (*a as f64 - *b as f64).powi(2);
        sq_ref += (*b as f64).powi(2);
        if a == b {
            exact += 1;
        }
    }
    let rel_l2 = (sq_err / sq_ref).sqrt();
    println!(
        "dit block: rows={rows} hidden={hidden}, bit_exact={exact}/{}, max_abs_diff={max_abs:e}, \
         rel_l2={rel_l2:e}",
        h.len()
    );
    // Bit-exactness with torch is not attainable: torch's rms_norm/sdpa reduce in a different
    // order than this scalar reference, and a 1-ulp difference in the norm input flips int8
    // quantization codes. The wiring is what this test guards, so the bar is relative L2.
    assert!(
        rel_l2 < 5e-2,
        "block diverged from torch: rel_l2 {rel_l2:e}, max abs {max_abs:e}"
    );
}

#[test]
fn rope_angles_match_the_golden() {
    let fx = SafeTensors::open(fixture()).expect("fixture");
    let positions_f = fx.f32("positions").unwrap();
    let inv_freq = fx.f32("inv_freq").unwrap();
    let cos_ref = fx.f32("cos").unwrap();
    let sin_ref = fx.f32("sin").unwrap();

    let rows = positions_f.len() / 3;
    let pos: Vec<[f32; 3]> = (0..rows)
        .map(|r| [positions_f[r * 3], positions_f[r * 3 + 1], positions_f[r * 3 + 2]])
        .collect();
    let mut angles = rope_angles(&pos, &inv_freq);
    // The fixture stores cos/sin already rounded to bf16, as tela does when it writes them.
    let cos: Vec<f32> = angles.iter().map(|&a| tela_core::to_bf16(a.cos())).collect();
    let sin: Vec<f32> = angles.iter().map(|&a| tela_core::to_bf16(a.sin())).collect();
    angles.clear();

    let mut mismatches = 0usize;
    for i in 0..cos.len() {
        if cos[i] != cos_ref[i] || sin[i] != sin_ref[i] {
            mismatches += 1;
        }
    }
    println!("rope cos/sin: {} values, mismatches={mismatches}", cos.len() * 2);
    assert_eq!(mismatches, 0, "RoPE angles diverged");
}

