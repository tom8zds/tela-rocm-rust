//! Token refiner: the f16 device path must match the f32 host reference on real weights.

use std::sync::Arc;

use tela_core::linear_bf16::LinearBf16;
use tela_core::refiner::{refiner_forward, RefinerBlockWeights, RefinerWeights};
use tela_core::safetensors::MappedSafeTensors;
use tela_hip::bf16_gpu::Bf16LinearGpu;

fn gpu_lin(st: &MappedSafeTensors, w: &str, b: Option<&str>, n: usize, k: usize) -> LinearBf16 {
    let bias = b.map(|name| st.f32_any(name).unwrap());
    let backend =
        Bf16LinearGpu::from_bf16_bytes(st.bytes(w).unwrap(), n, k, bias.as_deref()).unwrap();
    LinearBf16::with_backend(Arc::new(backend), bias, n, k)
}

fn cpu_lin(st: &MappedSafeTensors, w: &str, b: Option<&str>, n: usize, k: usize) -> LinearBf16 {
    let bias = b.map(|name| st.f32_any(name).unwrap());
    LinearBf16::new(st.f32_any(w).unwrap(), bias, n, k)
}

#[test]
fn refiner_gpu_matches_the_host_reference() {
    let Ok(path) = std::env::var("TELA_IMAGE_DIT") else {
        eprintln!("TELA_IMAGE_DIT not set; skipping");
        return;
    };
    let st = MappedSafeTensors::open(&path).unwrap();
    let rows = 3usize;
    let hidden_in = 5120usize;
    let hidden = 5376usize;

    let states: Vec<f32> = (0..rows * hidden_in)
        .map(|i| ((i * 37 % 257) as f32 - 128.0) / 97.0)
        .collect();

    let layers: [(usize, usize); 4] = [(21504, 5376), (5376, 7168), (28672, 5376), (5376, 14336)];
    let mut block_cpu = Vec::new();
    let mut block_gpu = Vec::new();
    for i in 0..2 {
        let p = format!("token_refiner.blocks.{i}.");
        let names = [
            format!("{p}attn.qkv_proj.weight"),
            format!("{p}attn.out_proj.weight"),
            format!("{p}mlp.fc1.weight"),
            format!("{p}mlp.fc2.weight"),
        ];
        let cpu: Vec<LinearBf16> = names
            .iter()
            .zip(layers)
            .map(|(w, (n, k))| cpu_lin(&st, w, None, n, k))
            .collect();
        let gpu: Vec<LinearBf16> = names
            .iter()
            .zip(layers)
            .map(|(w, (n, k))| gpu_lin(&st, w, None, n, k))
            .collect();
        let mk = |l: Vec<LinearBf16>, st: &MappedSafeTensors, p: &str| {
            let mut it = l.into_iter();
            RefinerBlockWeights {
                qkv: it.next().unwrap(),
                out_proj: it.next().unwrap(),
                fc1: it.next().unwrap(),
                fc2: it.next().unwrap(),
                norm1: st.f32_any(&format!("{p}norm1.weight")).unwrap(),
                norm2: st.f32_any(&format!("{p}norm2.weight")).unwrap(),
                q_norm: st.f32_any(&format!("{p}attn.q_norm.weight")).unwrap(),
                k_norm: st.f32_any(&format!("{p}attn.k_norm.weight")).unwrap(),
            }
        };
        block_cpu.push(mk(cpu, &st, &p));
        block_gpu.push(mk(gpu, &st, &p));
    }
    let final_norm = st.f32_any("token_refiner.final_norm.weight").unwrap();
    let inv_freq = st.f32_any("rope.inv_freq").unwrap();

    let run = |blocks: Vec<RefinerBlockWeights>, gpu: bool| {
        let cond = if gpu {
            gpu_lin(&st, "condition_proj.weight", Some("condition_proj.bias"), hidden, hidden_in)
        } else {
            cpu_lin(&st, "condition_proj.weight", Some("condition_proj.bias"), hidden, hidden_in)
        };
        refiner_forward(
            &states,
            rows,
            &RefinerWeights { condition_proj: cond, blocks, final_norm: final_norm.clone() },
            &inv_freq,
            1e-5,
        )
    };

    let want = run(block_cpu, false);
    let got = run(block_gpu, true);
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut max = 0.0f32;
    for (a, b) in got.iter().zip(&want) {
        num += ((a - b) as f64) * ((a - b) as f64);
        den += (*b as f64) * (*b as f64);
        max = max.max((a - b).abs());
    }
    let rel = (num / den).sqrt();
    println!("refiner f16 vs f32: rel_l2 {rel:.3e} max {max:.4}");
    assert!(rel < 5e-3, "rel_l2 {rel:.3e}");
}
