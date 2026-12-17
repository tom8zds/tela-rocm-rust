//! Stage-by-stage comparison of the device block against the CPU block on real data.
//!
//! Uses the block-0 weights from the DiT checkpoint and the torch fixture
//! (`reference/fixtures/dit_block.safetensors`), which carries a real h, the projected
//! modulation table, RoPE angles and the golden stages. Prints, per stage, the CPU and device
//! standard deviations and the relative L2 error, so the first stage whose magnitude jumps
//! localises a wiring bug.
//!
//!   set TELA_IMAGE_DIT=... ; cargo run --release --bin block-diag
//!
//! Add a fixture path as the first argument to check another fixture.

use std::path::PathBuf;

use tela_core::block::{dit_block_forward, BlockWeights as CpuBlock, Modulation, SegmentKind, HIDDEN};
use tela_core::convrot::ConvRotInt8Linear;
use tela_core::{MappedSafeTensors, SafeTensors};
use tela_hip::dev_block::{BlockBody, BlockModulation, BlockNorms, Int8Weights, WeightStaging, dev_block_forward, DevBlockScratch, DevBlockTrace, DevBlockWeights};
use tela_hip::{DeviceBuffer, GpuConvRotWeights};

fn upload(st: &MappedSafeTensors, base: &str, n: usize, k: usize) -> GpuConvRotWeights {
    let codes = st.i8(&format!("{base}.weight")).unwrap();
    let scale = st.f32(&format!("{base}.weight_scale")).unwrap();
    GpuConvRotWeights::upload(codes, scale, n, k).unwrap()
}

fn bf16_bits(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| tela_core::norm::to_bf16(x).to_bits().wrapping_shr(16) as u16).collect()
}

fn download(buf: &DeviceBuffer, n: usize) -> Vec<f32> {
    let mut bits = vec![0u16; n];
    buf.download(&mut bits).unwrap();
    bits.iter().map(|&v| f32::from_bits((v as u32) << 16)).collect()
}

fn stats(v: &[f32]) -> (f64, f64) {
    let mean = v.iter().map(|&x| x as f64).sum::<f64>() / v.len().max(1) as f64;
    let var = v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / v.len().max(1) as f64;
    (mean, var.sqrt())
}

fn compare(label: &str, cpu: &[f32], dev: &[f32]) {
    let (_, cs) = stats(cpu);
    let (_, ds) = stats(dev);
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut worst = 0.0f32;
    for (&d, &c) in dev.iter().zip(cpu) {
        num += (d as f64 - c as f64).powi(2);
        den += (c as f64).powi(2);
        let scale = c.abs().max(1e-6);
        worst = worst.max((d - c).abs() / scale);
    }
    println!(
        "{label:<8} cpu_std={cs:9.5} dev_std={ds:9.5} ratio={:7.3} rel_l2={:9.2e} worst_rel={:9.2e}",
        ds / cs.max(1e-30),
        (num / den.max(1e-30)).sqrt(),
        worst
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::var("TELA_IMAGE_DIT")?;
    let fx_path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("reference")
                .join("fixtures")
                .join("dit_block.safetensors")
        });
    let st = MappedSafeTensors::open(PathBuf::from(path))?;
    let fx = SafeTensors::open(&fx_path)?;

    let h_in = fx.f32("h_in")?;
    let modulation = fx.f32("mod")?;
    let cos = fx.f32("cos")?;
    let sin = fx.f32("sin")?;
    let seg_kind = fx.i32("seg_kind")?;
    let h_golden = fx.f32("h_out")?;
    let rows = h_in.len() / HIDDEN;
    let segments: Vec<(usize, SegmentKind)> = seg_kind
        .iter()
        .map(|&k| (0usize, if k as usize == SegmentKind::Text.tag() { SegmentKind::Text } else { SegmentKind::Video }))
        .collect();
    let mod_index: Vec<i32> = seg_kind.to_vec();

    let (_, hi_std) = stats(&h_in);
    let (_, hg_std) = stats(&h_golden);
    println!("fixture {fx_path:?}: rows={rows} h_in_std={hi_std:.5} golden_h_out_std={hg_std:.5}");

    // ---- CPU reference -----------------------------------------------------
    let host_lin = |base: &str, n: usize, k: usize| {
        ConvRotInt8Linear::new(
            st.i8(&format!("{base}.weight")).unwrap().to_vec(),
            st.f32(&format!("{base}.weight_scale")).unwrap(),
            None,
            n,
            k,
        )
    };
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
    let mods = Modulation { rows: &modulation, hidden: HIDDEN };
    let mut h_cpu = h_in.clone();
    let stages = dit_block_forward(&mut h_cpu, rows, &cpu_block, &mods, &cos, &sin, &segments, 1e-5);
    compare("h_cpu", &h_golden, &h_cpu);

    // ---- device ------------------------------------------------------------
    let w = DevBlockWeights {
        norms: BlockNorms {
        norm1: DeviceBuffer::upload(&bf16_bits(&st.f32_any("blocks.0.norm1.weight")?))?,
        norm2: DeviceBuffer::upload(&bf16_bits(&st.f32_any("blocks.0.norm2.weight")?))?,
        q_norm: DeviceBuffer::upload(&bf16_bits(&st.f32_any("blocks.0.attn.q_norm.weight")?))?,
        k_norm: DeviceBuffer::upload(&bf16_bits(&st.f32_any("blocks.0.attn.k_norm.weight")?))?,
        },
        body: BlockBody::Int8(Int8Weights {
            qkv: upload(&st, "blocks.0.attn.qkv_proj", 21504, HIDDEN),
            out_proj: upload(&st, "blocks.0.attn.out_proj", HIDDEN, 7168),
            fc1: upload(&st, "blocks.0.mlp.fc1", 28672, HIDDEN),
            fc2: upload(&st, "blocks.0.mlp.fc2", HIDDEN, 14336),
        }),
    };
    let mut staging = WeightStaging::new(tela_hip::DeviceScratch::new())?;
    let mut scratch = DevBlockScratch::new(rows)?;
    let mut trace = DevBlockTrace::new(rows)?;
    let d_mod_index = DeviceBuffer::upload(&mod_index)?;
    let mods = BlockModulation::new(&modulation)?;
    let d_cos = DeviceBuffer::upload(&cos)?;
    let d_sin = DeviceBuffer::upload(&sin)?;
    let had = DeviceBuffer::upload(tela_core::convrot::hadamard256_cached())?;
    let mut d_h = DeviceBuffer::upload(&bf16_bits(&h_in))?;

    dev_block_forward(
        &mut d_h, &w, Some(&mut staging), &mut scratch, &mods, &d_mod_index, &d_cos, &d_sin, Some(&had),
        Some(&mut trace), 1e-5,
    )?;

    println!("stage    (rows={rows})");
    compare("msa", &stages.msa, &download(&trace.msa, rows * HIDDEN));
    compare("qkv", &stages.qkv, &download(&trace.qkv, rows * 21504));
    compare("attn", &stages.attn, &download(&trace.attn, rows * 7168));
    compare("proj", &stages.proj, &download(&trace.proj, rows * HIDDEN));
    compare("h_attn", &stages.h_after_attn, &download(&trace.h_attn, rows * HIDDEN));
    compare("h2", &stages.h2, &download(&trace.h2, rows * HIDDEN));
    compare("fc1", &stages.fc1, &download(&trace.fc1, rows * 2 * 14336));
    compare("act", &stages.act, &download(&trace.act, rows * 14336));
    compare("mlp", &stages.mlp, &download(&trace.mlp, rows * HIDDEN));
    compare("h_out", &h_cpu, &download(&trace.h_out, rows * HIDDEN));
    Ok(())
}
