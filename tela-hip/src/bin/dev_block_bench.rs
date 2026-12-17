//! Run one DiT block entirely on the device and time it.
//!
//!   set TELA_IMAGE_DIT=... ; cargo run --release --bin dev-block-bench -- [rows]
//!
//! This is the speed check for the device-only block: 50 blocks x 6 steps x this number is
//! what a render costs.

use std::path::PathBuf;
use std::time::Instant;

use tela_core::MappedSafeTensors;
use tela_hip::dev_block::{BlockBody, BlockModulation, BlockNorms, Int8Weights, WeightStaging, dev_block_forward, DevBlockScratch, DevBlockWeights, HEAD_DIM, HIDDEN, ROT_DIM};
use tela_hip::{DeviceBuffer, GpuConvRotWeights};

fn upload(st: &MappedSafeTensors, base: &str, n: usize, k: usize) -> GpuConvRotWeights {
    let codes = st.i8(&format!("{base}.weight")).unwrap();
    let scale = st.f32(&format!("{base}.weight_scale")).unwrap();
    GpuConvRotWeights::upload(codes, scale, n, k).unwrap()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::var("TELA_IMAGE_DIT")?;
    let rows: usize = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(265);
    let st = MappedSafeTensors::open(PathBuf::from(path))?;

    println!("loading block 0 weights...");
    let t0 = Instant::now();
    let w = DevBlockWeights {
        norms: BlockNorms {
        norm1: DeviceBuffer::upload(&st.f32_any("blocks.0.norm1.weight")?.iter().map(|&v| tela_core::norm::to_bf16(v).to_bits().wrapping_shr(16) as u16).collect::<Vec<u16>>())?,
        norm2: DeviceBuffer::upload(&st.f32_any("blocks.0.norm2.weight")?.iter().map(|&v| tela_core::norm::to_bf16(v).to_bits().wrapping_shr(16) as u16).collect::<Vec<u16>>())?,
        q_norm: DeviceBuffer::upload(&st.f32_any("blocks.0.attn.q_norm.weight")?.iter().map(|&v| tela_core::norm::to_bf16(v).to_bits().wrapping_shr(16) as u16).collect::<Vec<u16>>())?,
        k_norm: DeviceBuffer::upload(&st.f32_any("blocks.0.attn.k_norm.weight")?.iter().map(|&v| tela_core::norm::to_bf16(v).to_bits().wrapping_shr(16) as u16).collect::<Vec<u16>>())?,
        },
        body: BlockBody::Int8(Int8Weights {
            qkv: upload(&st, "blocks.0.attn.qkv_proj", 21504, HIDDEN),
            out_proj: upload(&st, "blocks.0.attn.out_proj", HIDDEN, 7168),
            fc1: upload(&st, "blocks.0.mlp.fc1", 28672, HIDDEN),
            fc2: upload(&st, "blocks.0.mlp.fc2", HIDDEN, 14336),
        }),
    };
    let mut staging = WeightStaging::new(tela_hip::DeviceScratch::new())?;
    println!("weights on device in {:?}", t0.elapsed());

    // deterministic activations / modulation
    let mut s = 12345u32;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        ((s as f32 / u32::MAX as f32) - 0.5) * 2.0
    };
    let h_f: Vec<f32> = (0..rows * HIDDEN).map(|_| rnd() * 0.1).collect();
    let h_bits: Vec<u16> = h_f
        .iter()
        .map(|&v| tela_core::norm::to_bf16(v).to_bits().wrapping_shr(16) as u16)
        .collect();
    let mut h = DeviceBuffer::upload(&h_bits)?;

    let modalities = 3usize;
    let modulation: Vec<f32> = (0..modalities * 6 * HIDDEN).map(|_| rnd() * 0.1).collect();
    let mod_index: Vec<i32> = (0..rows).map(|i| if i < rows / 3 { 1 } else { 0 }).collect();
    let d_mod_index = DeviceBuffer::upload(&mod_index)?;
    let d_mods = BlockModulation::new(&modulation)?;

    let half = ROT_DIM / 2;
    let angles: Vec<f32> = (0..rows * half).map(|_| rnd() * 6.0).collect();
    let cos: Vec<f32> = angles.iter().map(|a| tela_core::norm::to_bf16(a.cos())).collect();
    let sin: Vec<f32> = angles.iter().map(|a| tela_core::norm::to_bf16(a.sin())).collect();
    let d_cos = DeviceBuffer::upload(&cos)?;
    let d_sin = DeviceBuffer::upload(&sin)?;
    let had = DeviceBuffer::upload(tela_core::convrot::hadamard256_cached())?;

    // ---- CPU reference on the same weights/inputs
    let host_lin = |base: &str, n: usize, k: usize| {
        tela_core::convrot::ConvRotInt8Linear::new(
            st.i8(&format!("{base}.weight")).unwrap().to_vec(),
            st.f32(&format!("{base}.weight_scale")).unwrap(),
            None,
            n,
            k,
        )
    };
    use tela_core::block::{dit_block_forward, BlockWeights as CpuBlock, Modulation, SegmentKind};
    let cpu_block = CpuBlock {
        qkv: host_lin("blocks.0.attn.qkv_proj", 21504, HIDDEN),
        out_proj: host_lin("blocks.0.attn.out_proj", HIDDEN, 7168),
        fc1: host_lin("blocks.0.mlp.fc1", 28672, HIDDEN),
        fc2: host_lin("blocks.0.mlp.fc2", HIDDEN, 14336),
        norm1: st.f32_any("blocks.0.norm1.weight")?,
        norm2: st.f32_any("blocks.0.norm2.weight")?,
        q_norm: st.f32_any("blocks.0.attn.q_norm.weight")?,
        k_norm: st.f32_any("blocks.0.attn.k_norm.weight")?,
    };
    let text_rows = rows / 3;
    let segments: Vec<(usize, SegmentKind)> = (0..rows)
        .map(|i| (0usize, if i < text_rows { SegmentKind::Text } else { SegmentKind::Video }))
        .collect();
    let mods = Modulation { rows: &modulation, hidden: HIDDEN };
    let mut h_cpu = h_f.clone();
    let tc = Instant::now();
    dit_block_forward(&mut h_cpu, rows, &cpu_block, &mods, &cos, &sin, &segments, 1e-5);
    println!("cpu block in {:?}", tc.elapsed());

    println!("rows={rows} head_dim={HEAD_DIM}");
    let mut scratch = DevBlockScratch::new(rows)?;
    let t1 = Instant::now();
    dev_block_forward(&mut h, &w, Some(&mut staging), &mut scratch, &d_mods, &d_mod_index, &d_cos, &d_sin, Some(&had), None, 1e-5)?;
    let one = t1.elapsed();
    println!("one block (device) in {one:?}");

    let t2 = Instant::now();
    for _ in 0..5 {
        dev_block_forward(&mut h, &w, Some(&mut staging), &mut scratch, &d_mods, &d_mod_index, &d_cos, &d_sin, Some(&had), None, 1e-5)?;
    }
    let avg = t2.elapsed() / 5;
    println!("steady-state per block: {avg:?}");
    {
        // Fresh copy of the same input, one device pass, so we compare like with like.
        let mut h1 = DeviceBuffer::upload(&h_bits)?;
        dev_block_forward(&mut h1, &w, Some(&mut staging), &mut scratch, &d_mods, &d_mod_index, &d_cos, &d_sin, Some(&had), None, 1e-5)?;
        let mut hb = vec![0u16; rows * HIDDEN];
        h1.download(&mut hb)?;
        let gpu: Vec<f32> = hb.iter().map(|&v| f32::from_bits((v as u32) << 16)).collect();
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (a, b) in gpu.iter().zip(h_cpu.iter()) {
            num += (*a as f64 - *b as f64).powi(2);
            den += (*b as f64).powi(2);
        }
        println!("device vs cpu block: rel_l2={:e}", (num / den.max(1e-30)).sqrt());
    }
    println!(
        "projected 50 blocks x 6 steps: {:.1} s",
        avg.as_secs_f64() * 300.0
    );
    Ok(())
}


