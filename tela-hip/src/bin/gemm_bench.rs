//! Bench + verify the GPU int8 GEMM at the shapes the DiT block actually uses.
//!
//! Compares against the CPU reference in `tela-core` (bit-exact integers) and reports
//! throughput, so we know whether streaming weights per block is fast enough.
//!
//!   set TELA_IMAGE_DIT=...\minimax_h3_image_pruned_int8_convrot.safetensors
//!   cargo run --release --bin gemm-bench -- [rows]

use std::path::PathBuf;
use std::time::Instant;

use tela_core::convrot::{hadamard256_cached, quantize_rows, rotate_activations};
use tela_core::MappedSafeTensors;
use tela_hip::{gemm_i8, GpuConvRotWeights};

fn checkpoint() -> Option<PathBuf> {
    let p = std::env::var("TELA_IMAGE_DIT").map(PathBuf::from).ok()?;
    p.exists().then_some(p)
}

fn host_quantize(x: &[f32], m: usize, k: usize) -> Vec<i8> {
    let rot = rotate_activations(x, m, k, hadamard256_cached()).expect("k % 256 == 0");
    let (q, _sx) = quantize_rows(&rot, m, k);
    q
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let Some(ckpt) = checkpoint() else {
        eprintln!("set TELA_IMAGE_DIT to the image DiT checkpoint");
        return Ok(());
    };
    let rows: usize = std::env::args()
        .nth(1)
        .and_then(|v| v.parse().ok())
        .unwrap_or(24);
    let st = MappedSafeTensors::open(&ckpt)?;

    let shapes = [
        ("qkv", "blocks.0.attn.qkv_proj", 21504usize, 5376usize),
        ("out_proj", "blocks.0.attn.out_proj", 5376, 7168),
        ("fc1", "blocks.0.mlp.fc1", 28672, 5376),
        ("fc2", "blocks.0.mlp.fc2", 5376, 14336),
    ];

    let mut total_gpu = 0.0f64;
    let mut total_macs = 0u64;
    for (label, base, n, k) in shapes {
        let t0 = Instant::now();
        let codes = st.i8(&format!("{base}.weight"))?.to_vec();
        let scale = st.f32(&format!("{base}.weight_scale"))?;
        let w = GpuConvRotWeights::upload(&codes, scale, n, k)?;
        let upload_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Deterministic host activations, quantized exactly like the CPU path.
        let x: Vec<f32> = (0..rows * k)
            .map(|i| (((i * 37 % 101) as f32) - 50.0) / 17.0)
            .collect();
        let q = host_quantize(&x, rows, k);

        // CPU reference (int32 accumulate).
        let t1 = Instant::now();
        let mut cpu = vec![0i32; rows * n];
        for r in 0..rows {
            for o in 0..n {
                let mut acc = 0i32;
                for c in 0..k {
                    acc += q[r * k + c] as i32 * codes[o * k + c] as i32;
                }
                cpu[r * n + o] = acc;
            }
        }
        let cpu_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        let gpu = gemm_i8(&w, &q, rows)?;
        let gpu_ms = t2.elapsed().as_secs_f64() * 1000.0;

        let mismatches = gpu.iter().zip(cpu.iter()).filter(|(a, b)| a != b).count();
        let macs = (rows * n * k) as u64;
        total_macs += macs;
        total_gpu += gpu_ms;
        println!(
            "{label:9} [{rows}x{n}x{k}] upload={upload_ms:7.1}ms cpu={cpu_ms:9.1}ms gpu={gpu_ms:7.2}ms \
             speedup={:6.1}x  mismatches={mismatches}",
            cpu_ms / gpu_ms.max(0.001)
        );
        if mismatches != 0 {
            return Err(format!("{label}: GPU GEMM disagrees with the CPU reference").into());
        }

        // Also check the whole linear (rotate + quantize + gemm + rescale) through both
        // backends, which is what the model actually calls.
        let host_lin = tela_core::convrot::ConvRotInt8Linear::new(codes.clone(), w.scale.clone(), None, n, k);
        let dev_lin = tela_hip::device_linear(&codes, w.scale.clone(), n, k)?;
        let th = Instant::now();
        let y_host = host_lin.forward(&x, rows, tela_core::convrot::hadamard256_cached());
        let host_lin_ms = th.elapsed().as_secs_f64() * 1000.0;
        let td = Instant::now();
        let y_dev = dev_lin.forward(&x, rows, tela_core::convrot::hadamard256_cached());
        let dev_lin_ms = td.elapsed().as_secs_f64() * 1000.0;
        println!("          linear forward: host={host_lin_ms:.1}ms device={dev_lin_ms:.1}ms");
        let lin_mismatch = y_host.iter().zip(y_dev.iter()).filter(|(a, b)| a != b).count();
        println!("          linear(host) vs linear(device): {lin_mismatch} / {} differ", y_host.len());
        if lin_mismatch != 0 {
            return Err(format!("{label}: device linear disagrees with the host linear").into());
        }
    }
    println!(
        "\ntotal: {:.0} MFLOP-equivalent, gpu {:.2} ms, {:.1} GFLOP/s",
        total_macs as f64 * 2.0 / 1e6,
        total_gpu,
        total_macs as f64 * 2.0 / (total_gpu / 1000.0) / 1e9
    );
    Ok(())
}


