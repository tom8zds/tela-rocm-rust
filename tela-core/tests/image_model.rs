//! Whole-image-model forward (2 blocks, one sigma) against a torch golden.
//!
//!   python tools/make_image_model_fixture.py <dit checkpoint> --blocks 2 --h 4 --w 4

use std::path::PathBuf;

use tela_core::block::BlockWeights;
use tela_core::convrot::ConvRotInt8Linear;
use tela_core::image_model::{image_forward, ImageModelWeights};
use tela_core::linear_bf16::LinearBf16;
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
        .join("image_model.safetensors")
}

fn convrot(st: &MappedSafeTensors, base: &str, n: usize, k: usize) -> ConvRotInt8Linear {
    ConvRotInt8Linear::new(
        st.i8(&format!("{base}.weight")).unwrap().to_vec(),
        st.f32(&format!("{base}.weight_scale")).unwrap(),
        None,
        n,
        k,
    )
}

fn bf16_lin(st: &MappedSafeTensors, w: &str, b: &str, n: usize, k: usize) -> LinearBf16 {
    LinearBf16::new(
        st.f32_any(w).unwrap(),
        Some(st.f32_any(b).unwrap()),
        n,
        k,
    )
}

#[test]
fn image_forward_matches_the_torch_golden() {
    let Some(ckpt) = checkpoint() else {
        println!("skipped: set TELA_IMAGE_DIT");
        return;
    };
    let fx = SafeTensors::open(fixture()).expect("fixture; run tools/make_image_model_fixture.py");
    let st = MappedSafeTensors::open(&ckpt).expect("checkpoint");

    let mut blocks = Vec::new();
    let mut block_adaln = Vec::new();
    for i in 0..2 {
        let p = format!("blocks.{i}.");
        blocks.push(BlockWeights {
            qkv: convrot(&st, &format!("{p}attn.qkv_proj"), 21504, 5376),
            out_proj: convrot(&st, &format!("{p}attn.out_proj"), 5376, 7168),
            fc1: convrot(&st, &format!("{p}mlp.fc1"), 28672, 5376),
            fc2: convrot(&st, &format!("{p}mlp.fc2"), 5376, 14336),
            norm1: st.f32_any(&format!("{p}norm1.weight")).unwrap(),
            norm2: st.f32_any(&format!("{p}norm2.weight")).unwrap(),
            q_norm: st.f32_any(&format!("{p}attn.q_norm.weight")).unwrap(),
            k_norm: st.f32_any(&format!("{p}attn.k_norm.weight")).unwrap(),
        });
        block_adaln.push((
            st.f32_any(&format!("{p}adaln_proj.linear.weight")).unwrap(),
            st.f32_any(&format!("{p}adaln_proj.linear.bias")).unwrap(),
        ));
    }

    let weights = ImageModelWeights {
        video_patch_proj: bf16_lin(&st, "video_patch_proj.weight", "video_patch_proj.bias", 5376, 96),
        blocks,
        block_adaln,
        final_norm: st.f32_any("final_layer.norm.weight").unwrap(),
        final_adaln_w: st.f32_any("final_layer.adaln_proj.linear.weight").unwrap(),
        final_adaln_b: st.f32_any("final_layer.adaln_proj.linear.bias").unwrap(),
        video_out_w: st.f32_any("final_layer.video_out.weight").unwrap(),
        video_out_b: st.f32_any("final_layer.video_out.bias").unwrap(),
        curve_table: st.f32_any("adaln_t_table").unwrap(),
        inv_freq: st.f32_any("rope.inv_freq").unwrap(),
    };

    let latent = fx.f32("latent").unwrap();
    let text = fx.f32("text").unwrap();
    let vel_ref = fx.f32("velocity").unwrap();
    let (h_lat, w_lat) = (4usize, 4usize);
    let text_len = text.len() / 5120;
    let sigma = 0.8875485062599182f32;

    let vel = image_forward(&latent, h_lat, w_lat, &text, text_len, sigma, 2, &weights, 2, 1e-5);
    assert_eq!(vel.len(), 24 * h_lat * w_lat);

    let mut sq_err = 0.0f64;
    let mut sq_ref = 0.0f64;
    let mut max_abs = 0.0f32;
    for (a, b) in vel.iter().zip(vel_ref.iter()) {
        max_abs = max_abs.max((a - b).abs());
        sq_err += (*a as f64 - *b as f64).powi(2);
        sq_ref += (*b as f64).powi(2);
    }
    let rel = (sq_err / sq_ref).sqrt();
    println!("image forward (2 blocks): max_abs_diff={max_abs:e}, rel_l2={rel:e}");
    assert!(rel < 5e-2, "image forward diverged: rel_l2 {rel:e}");
}
