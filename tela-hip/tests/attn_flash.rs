//! Parity of the tiled attention kernel against the per-row reference.

fn bf16(v: f32) -> u16 {
    tela_core::norm::to_bf16(v).to_bits().wrapping_shr(16) as u16
}

fn run(rows: usize, heads: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let inner = heads * head_dim;
    let mut s = 12345u32;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        ((s as f32 / u32::MAX as f32) - 0.5) * 2.0
    };
    let q: Vec<u16> = (0..rows * inner).map(|_| bf16(rnd() * 0.5)).collect();
    let k: Vec<u16> = (0..rows * inner).map(|_| bf16(rnd() * 0.5)).collect();
    let v: Vec<u16> = (0..rows * inner).map(|_| bf16(rnd() * 0.5)).collect();
    let dq = tela_hip::DeviceBuffer::upload(&q).unwrap();
    let dk = tela_hip::DeviceBuffer::upload(&k).unwrap();
    let dv = tela_hip::DeviceBuffer::upload(&v).unwrap();
    let scale = 1.0 / (head_dim as f32).sqrt();

    let mut out_new = tela_hip::DeviceBuffer::new(rows * inner * 2).unwrap();
    tela_hip::device_attn(&dq, &dk, &dv, &mut out_new, rows, heads, head_dim, scale).unwrap();
    let mut new = vec![0u16; rows * inner];
    out_new.download(&mut new).unwrap();

    let mut out_ref = tela_hip::DeviceBuffer::new(rows * inner * 2).unwrap();
    tela_hip::device_attn_legacy(&dq, &dk, &dv, &mut out_ref, rows, heads, head_dim, scale).unwrap();
    let mut old = vec![0u16; rows * inner];
    out_ref.download(&mut old).unwrap();

    let to_f = |a: &[u16]| -> Vec<f32> {
        a.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect()
    };
    (to_f(&new), to_f(&old))
}

#[test]
fn tiled_attention_matches_the_row_reference() {
    for (rows, heads) in [(64usize, 4usize), (130, 3), (258, 2)] {
        let (a, b) = run(rows, heads, 128);
        let num: f64 = a.iter().zip(&b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
        let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
        let rel = (num / den).sqrt();
        eprintln!("rows={rows} rel_l2={rel:.3e}");
        assert!(rel < 3e-2, "rows={rows}: tiled attention diverges (rel_l2 {rel:.3e})");
    }
}
