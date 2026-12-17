//! Verify the new block kernels against the CPU reference.
//!
//!   cargo run --release --bin block-ops-check

use tela_core::norm::{ada_rms_norm, silu, to_bf16};
use tela_hip::{device_ada_norm, device_gated_residual, device_swiglu, DeviceBuffer};

fn rand_vec(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            ((s as f32 / u32::MAX as f32) - 0.5) * 2.0
        })
        .collect()
}

/// Pack f32 into bf16 bits so both sides start from exactly the same values.
fn to_bf16_bits(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| (to_bf16(x).to_bits() >> 16) as u16).collect()
}

fn from_bf16_bits(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect()
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        num += (*x as f64 - *y as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

fn main() -> Result<(), String> {
    let (rows, cols) = (7usize, 5376usize);
    let h = to_bf16_bits(&rand_vec(rows * cols, 11));
    let res = to_bf16_bits(&rand_vec(rows * cols, 22));
    let gate = rand_vec(rows * cols, 33);
    let weight = to_bf16_bits(&rand_vec(cols, 44));
    let shift = rand_vec(cols, 55);
    let scale = rand_vec(cols, 66);
    let eps = 1e-5f32;

    // ---- CPU reference
    let h_f = from_bf16_bits(&h);
    let r_f = from_bf16_bits(&res);
    let w_f = from_bf16_bits(&weight);
    let mut cpu = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let mut acc = vec![0.0f32; cols];
        for c in 0..cols {
            let i = r * cols + c;
            acc[c] = to_bf16(fma_bf16(r_f[i], gate[c], h_f[i]));
        }
        let out = ada_rms_norm(&acc, &w_f, &shift, &scale, eps);
        cpu[r * cols..(r + 1) * cols].copy_from_slice(&out);
    }

    // ---- GPU
    let mut d_h = DeviceBuffer::upload(&h)?;
    let d_res = DeviceBuffer::upload(&res)?;
    let d_gate = DeviceBuffer::upload(&gate)?;
    let d_w = DeviceBuffer::upload(&weight)?;
    let d_shift = DeviceBuffer::upload(&shift)?;
    let d_scale = DeviceBuffer::upload(&scale)?;
    device_ada_norm(
        &mut d_h,
        Some(&d_res),
        Some(&d_gate),
        eps,
        &d_w,
        &d_shift,
        &d_scale,
        rows,
        cols,
        None,
    )?;
    let mut out_bits = vec![0u16; rows * cols];
    d_h.download(&mut out_bits)?;
    let gpu = from_bf16_bits(&out_bits);
    let e = rel_l2(&gpu, &cpu);
    println!("ada_norm: rel_l2={e:e}");
    if e > 1e-3 {
        return Err("ada_norm disagrees with the CPU reference".into());
    }

    // ---- swiglu
    let g = to_bf16_bits(&rand_vec(rows * cols, 77));
    let u = to_bf16_bits(&rand_vec(rows * cols, 88));
    let gf = from_bf16_bits(&g);
    let uf = from_bf16_bits(&u);
    let cpu_s: Vec<f32> = (0..rows * cols).map(|i| to_bf16(silu(gf[i]) * uf[i])).collect();
    let dg = DeviceBuffer::upload(&g)?;
    let du = DeviceBuffer::upload(&u)?;
    let mut dout = DeviceBuffer::new(rows * cols * 2)?;
    device_swiglu(&dg, &du, &mut dout, rows * cols)?;
    let mut sbits = vec![0u16; rows * cols];
    dout.download(&mut sbits)?;
    let e2 = rel_l2(&from_bf16_bits(&sbits), &cpu_s);
    println!("swiglu  : rel_l2={e2:e}");
    if e2 > 1e-6 {
        return Err("swiglu disagrees with the CPU reference".into());
    }

    // ---- gated residual
    let mut d_acc = DeviceBuffer::upload(&h)?;
    let d_br = DeviceBuffer::upload(&res)?;
    device_gated_residual(&mut d_acc, &d_br, &d_gate, rows, cols, None)?;
    let mut abits = vec![0u16; rows * cols];
    d_acc.download(&mut abits)?;
    let cpu_r: Vec<f32> = (0..rows * cols)
        .map(|i| to_bf16(fma_bf16(r_f[i], gate[i % cols], h_f[i])))
        .collect();
    let e3 = rel_l2(&from_bf16_bits(&abits), &cpu_r);
    println!("gresid  : rel_l2={e3:e}");
    if e3 > 1e-6 {
        return Err("gated residual disagrees with the CPU reference".into());
    }
    // ---- attention (rows=5, heads=3, head_dim=4 is too small for the kernel's 128-dim
    // layout, so use the real geometry with a short sequence)
    let (arows, aheads, adim) = (9usize, 56usize, 128usize);
    let inner = aheads * adim;
    let qv = to_bf16_bits(&rand_vec(arows * inner, 101));
    let kv = to_bf16_bits(&rand_vec(arows * inner, 102));
    let vv = to_bf16_bits(&rand_vec(arows * inner, 103));
    let qf = from_bf16_bits(&qv);
    let kf = from_bf16_bits(&kv);
    let vf = from_bf16_bits(&vv);
    let sc = 1.0f32 / (adim as f32).sqrt();
    let mut cpu_a = vec![0.0f32; arows * inner];
    for h in 0..aheads {
        for i in 0..arows {
            let mut scores = vec![0.0f32; arows];
            let mut mx = f32::NEG_INFINITY;
            for j in 0..arows {
                let mut d = 0.0f32;
                for c in 0..adim {
                    d += qf[i * inner + h * adim + c] * kf[j * inner + h * adim + c];
                }
                scores[j] = d * sc;
                mx = mx.max(scores[j]);
            }
            let mut sum = 0.0f32;
            for j in 0..arows {
                scores[j] = (scores[j] - mx).exp();
                sum += scores[j];
            }
            for c in 0..adim {
                let mut acc = 0.0f32;
                for j in 0..arows {
                    acc += scores[j] / sum * vf[j * inner + h * adim + c];
                }
                cpu_a[i * inner + h * adim + c] = acc;
            }
        }
    }
    let dq = DeviceBuffer::upload(&qv)?;
    let dk = DeviceBuffer::upload(&kv)?;
    let dv = DeviceBuffer::upload(&vv)?;
    let mut dao = DeviceBuffer::new(arows * inner * 2)?;
    tela_hip::device_attn(&dq, &dk, &dv, &mut dao, arows, aheads, adim, sc)?;
    let mut abits2 = vec![0u16; arows * inner];
    dao.download(&mut abits2)?;
    let e4 = rel_l2(&from_bf16_bits(&abits2), &cpu_a);
    println!("attn    : rel_l2={e4:e}");
    if e4 > 1e-2 {
        return Err("attention disagrees with the CPU reference".into());
    }
    // ---- qk norm + rope
    let (rrows, rheads, rdim, rot) = (9usize, 56usize, 128usize, 96usize);
    let rinner = rheads * rdim;
    let half = rot / 2;
    let xq = to_bf16_bits(&rand_vec(rrows * rinner, 201));
    let wq = to_bf16_bits(&rand_vec(rdim, 202));
    let ang = rand_vec(rrows * half, 203);
    let cosv: Vec<f32> = ang.iter().map(|&a| to_bf16(a.cos())).collect();
    let sinv: Vec<f32> = ang.iter().map(|&a| to_bf16(a.sin())).collect();
    let mut cpu_q = from_bf16_bits(&xq);
    let wqf = from_bf16_bits(&wq);
    let reps = 1e-6f32;
    for r in 0..rrows {
        for h in 0..rheads {
            let off = r * rinner + h * rdim;
            let mut ss = 0.0f32;
            for c in 0..rdim {
                ss += cpu_q[off + c] * cpu_q[off + c];
            }
            let inv = 1.0f32 / (ss / rdim as f32 + reps).sqrt();
            let mut stage = vec![0.0f32; rdim];
            for c in 0..rdim {
                stage[c] = cpu_q[off + c] * inv * wqf[c];
            }
            for i in 0..half {
                let a = stage[i];
                let b = stage[i + half];
                let co = cosv[r * half + i];
                let si = sinv[r * half + i];
                cpu_q[off + i] = to_bf16(a * co - b * si);
                cpu_q[off + i + half] = to_bf16(a * si + b * co);
            }
            for c in rot..rdim {
                cpu_q[off + c] = to_bf16(stage[c]);
            }
        }
    }
    let mut dq2 = DeviceBuffer::upload(&xq)?;
    let dwq = DeviceBuffer::upload(&wq)?;
    let dc = DeviceBuffer::upload(&cosv)?;
    let ds = DeviceBuffer::upload(&sinv)?;
    tela_hip::device_qk_norm_rope(&mut dq2, &dwq, &dc, &ds, reps, rrows, rheads, rot)?;
    let mut qbits = vec![0u16; rrows * rinner];
    dq2.download(&mut qbits)?;
    let e5 = rel_l2(&from_bf16_bits(&qbits), &cpu_q);
    println!("qk_rope : rel_l2={e5:e}");
    if e5 > 1e-3 {
        return Err("qk norm+rope disagrees with the CPU reference".into());
    }
    // ---- epilogue: acc*sx*sw + bias -> bf16
    let (em, en) = (13usize, 777usize);
    let acc_i: Vec<i32> = (0..em * en).map(|i| ((i as i64 * 37) % 4001) as i32 - 2000).collect();
    let sxv: Vec<f32> = (0..em).map(|i| 0.001 * (i as f32 + 1.0)).collect();
    let swv: Vec<f32> = (0..en).map(|i| 0.002 * ((i % 17) as f32 + 1.0)).collect();
    let bv: Vec<f32> = (0..en).map(|i| 0.01 * (i as f32)).collect();
    let mut cpu_e = vec![0.0f32; em * en];
    for r in 0..em {
        for c in 0..en {
            cpu_e[r * en + c] = to_bf16((acc_i[r * en + c] as f32) * sxv[r] * swv[c] + bv[c]);
        }
    }
    let dacc = DeviceBuffer::upload(&acc_i)?;
    let dsx = DeviceBuffer::upload(&sxv)?;
    let dsw = DeviceBuffer::upload(&swv)?;
    let db = DeviceBuffer::upload(&bv)?;
    let mut deo = DeviceBuffer::new(em * en * 2)?;
    tela_hip::device_epilogue(&dacc, &dsx, &dsw, Some(&db), &mut deo, em, en)?;
    let mut ebits = vec![0u16; em * en];
    deo.download(&mut ebits)?;
    let e6 = rel_l2(&from_bf16_bits(&ebits), &cpu_e);
    println!("epilogue: rel_l2={e6:e}");
    if e6 > 1e-6 {
        return Err("epilogue disagrees with the CPU reference".into());
    }
    println!("all block kernels match the CPU reference");
    Ok(())
}

/// `a * g + h` rounded to bf16, the same order the kernel uses.
fn fma_bf16(a: f32, g: f32, h: f32) -> f32 {
    to_bf16(a * g + h)
}





