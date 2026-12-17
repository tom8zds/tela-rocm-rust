//! Qwen3-VL text tower parity (first 2 layers) against a torch golden.
//!
//!   python tools/make_te_fixture.py <te checkpoint> --layers 2 --tokens 4

use std::path::PathBuf;

use tela_core::convrot::ConvRotInt8Linear;
use tela_core::text_encoder::{te_forward, TeLayerWeights, TeWeights, TE_HIDDEN};
use tela_core::{MappedSafeTensors, SafeTensors};

fn checkpoint() -> Option<PathBuf> {
    let p = std::env::var("TELA_TEXT_ENCODER").map(PathBuf::from).ok()?;
    p.exists().then_some(p)
}

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("reference")
        .join("fixtures")
        .join("text_encoder.safetensors")
}

fn lin(st: &MappedSafeTensors, base: &str, n: usize, k: usize) -> ConvRotInt8Linear {
    ConvRotInt8Linear::new(
        st.i8(&format!("{base}.weight")).unwrap().to_vec(),
        st.f32(&format!("{base}.weight_scale")).unwrap(),
        None,
        n,
        k,
    )
}

#[test]
fn text_encoder_matches_the_torch_golden() {
    let Some(ckpt) = checkpoint() else {
        println!("skipped: set TELA_TEXT_ENCODER");
        return;
    };
    let fx = SafeTensors::open(fixture()).expect("fixture; run tools/make_te_fixture.py");
    let st = MappedSafeTensors::open(&ckpt).expect("checkpoint");

    let embed_meta = st.meta("model.embed_tokens.weight").unwrap();
    let vocab = embed_meta.shape[0];
    let embed = st.f32_any("model.embed_tokens.weight").unwrap();

    let mut layers = Vec::new();
    let n_layers: usize = std::env::var("TELA_TE_LAYERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(50);
    for i in 0..n_layers {
        let p = format!("model.layers.{i}.");
        layers.push(TeLayerWeights {
            q: lin(&st, &format!("{p}self_attn.q_proj"), 8192, TE_HIDDEN),
            k: lin(&st, &format!("{p}self_attn.k_proj"), 1024, TE_HIDDEN),
            v: lin(&st, &format!("{p}self_attn.v_proj"), 1024, TE_HIDDEN),
            o: lin(&st, &format!("{p}self_attn.o_proj"), TE_HIDDEN, 8192),
            gate: lin(&st, &format!("{p}mlp.gate_proj"), 25600, TE_HIDDEN),
            up: lin(&st, &format!("{p}mlp.up_proj"), 25600, TE_HIDDEN),
            down: lin(&st, &format!("{p}mlp.down_proj"), TE_HIDDEN, 25600),
            input_norm: st.f32_any(&format!("{p}input_layernorm.weight")).unwrap(),
            post_norm: st.f32_any(&format!("{p}post_attention_layernorm.weight")).unwrap(),
            q_norm: st.f32_any(&format!("{p}self_attn.q_norm.weight")).unwrap(),
            k_norm: st.f32_any(&format!("{p}self_attn.k_norm.weight")).unwrap(),
        });
    }
    let weights = TeWeights { embed, vocab, layers };

    let ids: Vec<usize> = fx.i32("ids").unwrap().iter().map(|&v| v as usize).collect();
    let want = fx.f32("hidden").unwrap();
    let got = te_forward(&ids, &weights, n_layers, 1e-6);

    let mut max_abs = 0.0f32;
    let mut sq_err = 0.0f64;
    let mut sq_ref = 0.0f64;
    for (a, b) in got.iter().zip(want.iter()) {
        max_abs = max_abs.max((a - b).abs());
        sq_err += (*a as f64 - *b as f64).powi(2);
        sq_ref += (*b as f64).powi(2);
    }
    let rel = (sq_err / sq_ref).sqrt();
    println!(
        "text encoder (2 layers, {} tokens): max_abs_diff={max_abs:e}, rel_l2={rel:e}",
        ids.len()
    );
    assert!(rel < 5e-2, "text encoder diverged: rel_l2 {rel:e}");
}

