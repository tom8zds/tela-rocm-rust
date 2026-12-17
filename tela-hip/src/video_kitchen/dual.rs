//! Use the dead padded BF16 Q allocation for INT8 V, then INT8 K in
//! address order. The launch order is Q quantization, K, V, attention.
use super::*;

const MODES: [Kernel; 4] = [
    Kernel::Dense,
    Kernel::DenseTiled,
    Kernel::Sol,
    Kernel::SolTiled,
];

#[test]
fn dual_workspace_extents() -> Result<()> {
    if env!("TELA_COMPILED_ARCH") != "gfx1100" {
        return Ok(());
    }
    for mode in MODES {
        let mut prev = 0;
        for rows in 1..=65535usize {
            let (compact, off) = mode.plan(rows, HEADS, Packing::V)?;
            let (dual, new_off) = mode.plan(rows, HEADS, Packing::Kv)?;
            let half = rows.next_multiple_of(64) * HEADS * HEAD_DIM;
            let k = if mode.routed() {
                half
            } else {
                rows * HEADS * HEAD_DIM
            };
            assert_eq!(compact - dual, k);
            assert_eq!(off - new_off, if mode.routed() { k } else { 0 });
            assert!(dual >= prev && dual >= rows * HEADS * HEAD_DIM);
            let plan =
                crate::dev_block::VideoPlan::new(rows, 4096)?.with_workspace(dual, Packing::Kv);
            assert!(plan.q >= Packing::Kv.q_bytes(rows, HEADS));
            assert!(plan.shared >= dual && plan.shared >= plan.tile * 28672 * 2);
            if rows == 35337 {
                assert_eq!(
                    dual,
                    if mode.routed() {
                        369_488_560
                    } else {
                        261_762_144
                    }
                );
            }
            prev = dual;
        }
    }
    assert!(Kernel::SolHeadOrder
        .plan(35337, HEADS, Packing::Kv)
        .is_err());
    Ok(())
}

// The spare route region and scratch have disjoint lifetimes. For short
// sequences scratch can be larger than the entire list and count region.
fn live_saving(rows: usize, heads: usize) -> usize {
    let n = rows.div_ceil(64);
    let pools = n.next_multiple_of(64);
    let inactive = heads * HEAD_DIM * 4 * (pools + 1);
    let scratch = heads * HEAD_DIM * 4 * (pools + 2);
    let lists = (heads * n * n * 2).next_multiple_of(16) + (heads * n * 4).next_multiple_of(16);
    inactive + lists.min(scratch)
}

#[test]
fn live_workspace_extents() -> Result<()> {
    if env!("TELA_COMPILED_ARCH") != "gfx1100" {
        return Ok(());
    }
    for mode in [Kernel::Dense, Kernel::DenseTiled, Kernel::SolHeadOrder] {
        assert!(mode.plan(35337, HEADS, Packing::KvLive).is_err());
    }
    for heads in [1, 3, HEADS] {
        let mut last = 0;
        for rows in 1..=65535 {
            let (base, off) = Kernel::Sol.plan(rows, heads, Packing::Kv)?;
            let (live, count) = Kernel::Sol.plan(rows, heads, Packing::KvLive)?;
            assert_eq!(
                (live, count),
                Kernel::SolTiled.plan(rows, heads, Packing::KvLive)?
            );
            assert_eq!(count, off);
            assert_eq!(base - live, live_saving(rows, heads));
            assert!(live >= last);
            assert_eq!(
                Packing::Kv.q_bytes(rows, heads),
                Packing::KvLive.q_bytes(rows, heads)
            );
            last = live;
        }
    }
    for (rows, bytes) in [(35337, 336_372_400), (36313, 346_239_712)] {
        assert_eq!(Kernel::Sol.plan(rows, HEADS, Packing::KvLive)?.0, bytes);
    }
    Ok(())
}

fn bytes(buf: &DeviceBuffer, start: usize, len: usize) -> Result<Vec<u8>> {
    let mut out = vec![0u8; len];
    buf.download_at(start, &mut out)?;
    Ok(out)
}

#[test]
#[ignore = "requires idle gfx1100, no models"]
fn dual_guarded_tails() -> Result<()> {
    guarded_tails(false)
}

#[test]
#[ignore = "requires idle gfx1100, no models"]
fn live_guarded_tails() -> Result<()> {
    guarded_tails(true)
}

fn guarded_tails(live: bool) -> Result<()> {
    let (baseline, candidate) = if live {
        (Packing::Kv, Packing::KvLive)
    } else {
        (Packing::V, Packing::Kv)
    };
    fn candidate_q(q: &mut DeviceBuffer, live: bool) -> Query<'_> {
        if live {
            Query::ConsumeLive(q)
        } else {
            Query::ConsumeBoth(q)
        }
    }
    crate::select_device(0)?;
    let heads = 3;
    let mut seed = 0x86b4de2bu32;
    let cases: &[usize] = if live {
        &[
            1, 63, 64, 65, 129, 257, 2047, 2048, 2049, 4095, 4096, 4097, 16383, 16384, 16385,
            35337, 36313,
        ]
    } else {
        &[
            1, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128, 129, 257, 2047, 2048, 2049, 4097, 35337,
        ]
    };
    for &rows in cases {
        let n = rows * heads * HEAD_DIM;
        let half = rows.next_multiple_of(64) * heads * HEAD_DIM;
        let mut random = || {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (tela_core::to_bf16(((seed >> 16) as f32 - 32768.) / 16384.).to_bits() >> 16)
                        as u16
                })
                .collect::<Vec<_>>()
        };
        let (input, keys, values) = (random(), random(), random());
        let k = DeviceBuffer::upload(&keys)?;
        let mut q = DeviceBuffer::new(2 * half + 256)?;
        let mut v = DeviceBuffer::new(2 * n + 256)?;
        let mut out = DeviceBuffer::new(2 * n + 256)?;
        let region = if rows > 256 {
            Region {
                start: 65,
                end: rows - 17,
            }
        } else {
            Region {
                start: 0,
                end: rows,
            }
        };
        for mode in MODES {
            if live && !mode.routed() {
                continue;
            }
            let old = mode.plan(rows, heads, baseline)?.0;
            let new = mode.plan(rows, heads, candidate)?.0;
            let mut compact = DeviceBuffer::new(old)?;
            let mut dual = DeviceBuffer::new(new + 256)?;
            if rows == 65 {
                let mut short = DeviceBuffer::new(2 * half - 1)?;
                assert!(run(
                    mode,
                    candidate_q(&mut short, live),
                    &k,
                    &mut v,
                    None,
                    &mut dual,
                    rows,
                    heads,
                    region
                )
                .is_err());
                let mut small = DeviceBuffer::new(new - 1)?;
                assert!(run(
                    mode,
                    candidate_q(&mut q, live),
                    &k,
                    &mut v,
                    None,
                    &mut small,
                    rows,
                    heads,
                    region
                )
                .is_err());
            }
            let snapshot = |w: &DeviceBuffer, layout| -> Result<_> {
                mode.routed()
                    .then(|| spatial::route_snapshot(w, rows, heads, region, None, layout))
                    .transpose()
            };
            q.write_slice(0, &input)?;
            v.write_slice(0, &values)?;
            run(
                mode,
                if live {
                    Query::ConsumeBoth(&mut q)
                } else {
                    Query::Consume(&mut q)
                },
                &k,
                &mut v,
                Some(&mut out),
                &mut compact,
                rows,
                heads,
                region,
            )?;
            let mut expected = vec![0u16; n];
            out.download(&mut expected)?;
            assert!(expected.iter().all(|x| x & 0x7f80 != 0x7f80));
            let vt = bytes(&q, 0, half)?;
            // Both old plans start with the unpadded INT8 Q. Only SOL
            // interposes FP32 query scales before the padded K codes.
            let k_start = n + if mode.routed() {
                (rows * heads * 4).next_multiple_of(16)
            } else {
                0
            };
            let ki = if live {
                bytes(&q, half, half)?
            } else {
                bytes(&compact, k_start, old - new)?
            };
            let routes = snapshot(&compact, baseline)?;
            for inplace in [false, true] {
                q.write_slice(0, &input)?;
                v.write_slice(0, &values)?;
                q.write_at(half + ki.len(), &[0x31; 256])?;
                v.write_at(2 * n, &[0x42; 256])?;
                out.write_at(2 * n, &[0x53; 256])?;
                dual.write_at(new, &[0x64; 256])?;
                if !inplace {
                    out.write_slice(0, &vec![0x7fc1u16; n])?;
                }
                run(
                    mode,
                    candidate_q(&mut q, live),
                    &k,
                    &mut v,
                    if inplace { None } else { Some(&mut out) },
                    &mut dual,
                    rows,
                    heads,
                    region,
                )?;
                let mut got = vec![0u16; n];
                (if inplace { &v } else { &out }).download(&mut got)?;
                if got != expected
                    || bytes(&q, 0, half)? != vt
                    || bytes(&q, half, ki.len())? != ki
                    || snapshot(&dual, candidate)? != routes
                {
                    return Err(format!("{candidate:?} {mode:?} output, packed operands or routes differ rows={rows} inplace={inplace}"));
                }
                for (buf, at, guard) in [
                    (&q, half + ki.len(), 0x31),
                    (&v, 2 * n, 0x42),
                    (&out, 2 * n, 0x53),
                    (&dual, new, 0x64),
                ] {
                    if bytes(buf, at, 256)? != [guard; 256] {
                        return Err(format!(
                            "{candidate:?} {mode:?} guard rows={rows} tag={guard}"
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}
