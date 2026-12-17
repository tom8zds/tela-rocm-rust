//! Image VAE decoder parity against a torch golden built from the real fp16 checkpoint.
//!
//!   python tools/make_vae_fixture.py <vae checkpoint> --layers 2 --h 4 --w 4

use std::path::PathBuf;

use tela_core::linear_bf16::LinearBf16;
use tela_core::vae::{
    denormalize_latent, vae_decode, vae_embed, vae_layer_forward, vae_rope2d, VaeDecoderWeights,
    VaeLayerWeights, VAE_DIM, VAE_HEAD_DIM, VAE_HEADS, VAE_LATENT_CHANNELS, VAE_PROJ, VAE_REG,
    VAE_ROPE_PAIRS, VAE_SUFFIX,
};
use tela_core::{MappedSafeTensors, SafeTensors};

fn checkpoint() -> Option<PathBuf> {
    let p = std::env::var("TELA_IMAGE_VAE").map(PathBuf::from).ok()?;
    p.exists().then_some(p)
}

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("reference")
        .join("fixtures")
        .join("vae.safetensors")
}

fn lin(st: &MappedSafeTensors, name: &str, n: usize, k: usize, bias: &str) -> LinearBf16 {
    LinearBf16::new(
        st.f32_any(name).unwrap(),
        Some(st.f32_any(bias).unwrap()),
        n,
        k,
    )
}

fn load(st: &MappedSafeTensors, n_layers: usize) -> VaeDecoderWeights {
    let d = "decoder.";
    let mut layers = Vec::new();
    for i in 0..n_layers {
        let p = format!("{d}transformer_blocks.{i}.");
        layers.push(VaeLayerWeights {
            qkv: lin(st, &format!("{p}attn.to_qkv.weight"), 3 * VAE_DIM, VAE_DIM, &format!("{p}attn.to_qkv.bias")),
            out_proj: lin(st, &format!("{p}attn.to_out.weight"), VAE_DIM, VAE_DIM, &format!("{p}attn.to_out.bias")),
            w1: lin(st, &format!("{p}ff.w1.weight"), 8192, VAE_DIM, &format!("{p}ff.w1.bias")),
            w2: lin(st, &format!("{p}ff.w2.weight"), VAE_DIM, 4096, &format!("{p}ff.w2.bias")),
            norm1: st.f32_any(&format!("{p}norm1.weight")).unwrap(),
            norm2: st.f32_any(&format!("{p}norm2.weight")).unwrap(),
            scale1: None,
            scale2: None,
        });
    }
    VaeDecoderWeights {
        post_quant: LinearBf16::new(
            st.f32_any("post_quant_conv.weight").unwrap(),
            Some(st.f32_any("post_quant_conv.bias").unwrap()),
            24,
            24,
        ),
        x_embed: lin(st, &format!("{d}x_embedder.weight"), VAE_DIM, 24, &format!("{d}x_embedder.bias")),
        reg_tokens: st.f32_any(&format!("{d}register_tokens")).unwrap(),
        mask_token: st.f32_any(&format!("{d}mask_token")).unwrap(),
        layers,
        norm_out_w: st.f32_any(&format!("{d}norm_out.weight")).unwrap(),
        norm_out_b: st.f32_any(&format!("{d}norm_out.bias")).unwrap(),
        proj_out: lin(st, &format!("{d}proj_out.weight"), VAE_PROJ, VAE_DIM, &format!("{d}proj_out.bias")),
        latents_mean: tela_core::vae::DEFAULT_LATENTS_MEAN.to_vec(),
        latents_std: tela_core::vae::DEFAULT_LATENTS_STD.to_vec(),
    }
}

fn report(label: &str, got: &[f32], want: &[f32]) -> f32 {
    let mut sq_err = 0.0f64;
    let mut sq_ref = 0.0f64;
    let mut max_abs = 0.0f32;
    for (a, b) in got.iter().zip(want.iter()) {
        max_abs = max_abs.max((a - b).abs());
        sq_err += (*a as f64 - *b as f64).powi(2);
        sq_ref += (*b as f64).powi(2);
    }
    let rel = (sq_err / sq_ref.max(1e-12)).sqrt();
    println!("  {label:9}: max_abs={max_abs:e}  rel_l2={rel:e}");
    rel as f32
}

#[test]
fn vae_decoder_matches_the_torch_golden() {
    let Some(ckpt) = checkpoint() else {
        println!("skipped: set TELA_IMAGE_VAE");
        return;
    };
    let fx = SafeTensors::open(fixture()).expect("fixture; run tools/make_vae_fixture.py");
    let latent = fx.f32("latent").unwrap();
    let (h_lat, w_lat) = (4usize, 4usize);
    let n = h_lat * w_lat;
    assert_eq!(latent.len(), VAE_LATENT_CHANNELS * n);

    let st = MappedSafeTensors::open(&ckpt).expect("checkpoint");
    let weights = load(&st, 2);

    // stage 1: de-normalised latent and embedding
    let z = denormalize_latent(&latent, h_lat, w_lat, &weights.latents_mean, &weights.latents_std);
    report("z", &z, &fx.f32("z").unwrap());
    let x0 = vae_embed(&weights, &z, n);
    let seq = n + VAE_SUFFIX;
    let x_embed_ref = fx.f32("x_embed").unwrap();
    report("x_embed", &x0[..n * VAE_DIM], &x_embed_ref);
    let x_seq_ref = fx.f32("x_seq").unwrap();
    report("x_seq", &x0, &x_seq_ref);

    // stage 2: layers
    let rope = vae_rope2d(h_lat, w_lat);
    assert_eq!(rope.len(), seq * VAE_ROPE_PAIRS);
    let mut x = x0;
    for (i, layer) in weights.layers.iter().enumerate() {
        vae_layer_forward(&mut x, seq, layer, &rope, 1e-5);
        let want = fx.f32(&format!("layer{i}")).unwrap();
        report(&format!("layer{i}"), &x, &want);
    }

    // stage 3: full decode (head + unpatchify) with the same two layers
    let img = vae_decode(&latent, h_lat, w_lat, &weights, 2, 1e-5);
    let img_ref = fx.f32("img").unwrap();
    let rel = report("img", &img, &img_ref);
    assert!(rel < 5e-2, "VAE decode diverged: rel_l2 {rel:e}");
    assert_eq!(img.len(), 3 * 16 * h_lat * 16 * w_lat);
    let _ = (VAE_HEADS, VAE_HEAD_DIM, VAE_REG);
}
