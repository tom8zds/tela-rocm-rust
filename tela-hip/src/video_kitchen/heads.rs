//! Offline checks only. Actual head selection and inference stay on the GPU.
use super::*;

// Match the eight stratum midpoints in sol_exact_kernel. A mixed block
// or a partial last block never participates in calibration.
pub(crate) fn blocks(rows: usize, region: Region) -> Result<[usize; 8]> {
    let (start, end) = region.bounds(rows)?;
    let span = end.min(rows / 64).saturating_sub(start);
    if !(1024..=65535).contains(&rows) || span < 8 {
        return Err("insufficient complete video blocks for SOL pilot".into());
    }
    Ok(std::array::from_fn(|i| start + (2 * i + 1) * span / 16))
}

// Nested pilot subsets. Evaluation always excludes all eight strata even
// when a smaller sample selected the thresholds. The CPU only checks HIP.
pub(crate) fn slots(samples: usize) -> Result<&'static [usize]> {
    match samples {
        2 => Ok(&[1, 6]),
        4 => Ok(&[1, 3, 4, 6]),
        8 => Ok(&[0, 1, 2, 3, 4, 5, 6, 7]),
        _ => Err("expected 2, 4 or 8 SOL pilots".into()),
    }
}

pub(crate) fn pilot_scores(
    all: &[u16],
    sparse: &[u16],
    heads: usize,
    region: Region,
    samples: usize,
) -> Result<Vec<f64>> {
    let stride = heads * HEAD_DIM;
    if stride == 0 || all.len() != sparse.len() || all.len() % stride != 0 {
        return Err("bad pilot score inputs".into());
    }
    let grid = blocks(all.len() / stride, region)?;
    let mut scores = vec![0.; heads];
    for &slot in slots(samples)? {
        let start = grid[slot] * 64 * stride;
        for i in start..start + 64 * stride {
            let x = f32::from_bits((all[i] as u32) << 16) as f64;
            let y = f32::from_bits((sparse[i] as u32) << 16) as f64;
            scores[i / HEAD_DIM % heads] += (x - y) * (x - y);
        }
    }
    Ok(scores)
}

#[test]
fn nested_pilots_keep_the_same_held_out_set() -> Result<()> {
    let cat = Region {
        start: 446,
        end: 35337,
    };
    let grid = blocks(35337, cat)?;
    let sample = |n| -> Result<Vec<usize>> { Ok(slots(n)?.iter().map(|&i| grid[i]).collect()) };
    assert_eq!(sample(2)?, [109, 449]);
    assert_eq!(sample(4)?, [109, 245, 313, 449]);
    assert_eq!(sample(8)?, grid);
    for bad in [0, 1, 3, 5, 6, 7, 9] {
        assert!(slots(bad).is_err());
    }
    let region = Region {
        start: 65,
        end: 1100,
    };
    let a = vec![0x3f80u16; 1200 * 2 * HEAD_DIM];
    let mut b = a.clone();
    for (slot, block) in blocks(1200, region)?.iter().enumerate() {
        b[block * 64 * 2 * HEAD_DIM + HEAD_DIM..block * 64 * 2 * HEAD_DIM + HEAD_DIM + slot + 1]
            .fill(0x4000);
    }
    b[65 * 2 * HEAD_DIM] = 0x4040;
    let (train, held, _) = energies(&a, &b, 2, region)?;
    assert_eq!(held, [4., 0.]);
    assert_eq!(pilot_scores(&a, &b, 2, region, 2)?, [0., 9.]);
    assert_eq!(pilot_scores(&a, &b, 2, region, 4)?, [0., 18.]);
    assert_eq!(pilot_scores(&a, &b, 2, region, 8)?, train);
    Ok(())
}

fn ranking(scores: &[f64]) -> Vec<usize> {
    let mut order: Vec<_> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    order
}

pub(crate) fn selected(
    stats: &DeviceBuffer,
    expected: &[f64],
    budget: usize,
    zero: usize,
) -> Result<Vec<usize>> {
    let heads = expected.len();
    let mut scores = vec![0f32; heads];
    let mut flags = vec![0i32; heads];
    stats.download(&mut scores)?;
    stats.download_at(heads * 4, &mut flags)?;
    let mut tail = [0u8; 256];
    stats.download_at(heads * 8, &mut tail)?;
    if tail != [0x67; 256] {
        return Err("SOL pilot metadata guard changed".into());
    }
    let scores: Vec<_> = scores.into_iter().map(f64::from).collect();
    for (h, (&x, &y)) in scores.iter().zip(expected).enumerate() {
        if !x.is_finite() || x < 0. || !y.is_finite() || (x - y).abs() > 1e-5 * y.max(1.) {
            return Err(format!(
                "pilot SSE mismatch head={h} device={x} reference={y}"
            ));
        }
    }
    let mut order = ranking(&scores);
    order.truncate(budget);
    if order.len() != budget
        || flags
            .iter()
            .copied()
            .ne(tiers(heads, &order, zero)?.into_iter().map(|v| v as i32))
    {
        return Err("invalid SOL pilot selection".into());
    }
    Ok(order)
}

pub(crate) fn counts(work: &DeviceBuffer, rows: usize, heads: usize) -> Result<Vec<i32>> {
    let (_, offset) = Kernel::SolTiled.plan(rows, heads, false)?;
    let mut counts = vec![0i32; heads * rows.div_ceil(64)];
    work.download_at(offset, &mut counts)?;
    Ok(counts)
}

// Tier IDs are also the indices of the independent uniform controls.
// Full promotion uses the old two-control comparison instead.
fn tiers(heads: usize, selected: &[usize], zero: usize) -> Result<Vec<usize>> {
    if zero > selected.len() || selected.len() > heads {
        return Err("invalid threshold budget".into());
    }
    let mut ids = vec![0; heads];
    for (rank, &h) in selected.iter().enumerate() {
        if h >= heads || ids[h] != 0 {
            return Err("duplicate or invalid tier head".into());
        }
        ids[h] = if rank < zero { 2 } else { 1 };
    }
    Ok(ids)
}

#[derive(Default)]
pub(crate) struct Uniform {
    pub(crate) data: Vec<u16>,
    pub(crate) counts: Vec<i32>,
}

pub(crate) fn verify_tiers(
    controls: &[Uniform; 3],
    got: &[u16],
    counts: &[i32],
    heads: usize,
    selected: &[usize],
    zero: usize,
) -> Result<()> {
    let ids = tiers(heads, selected, zero)?;
    if heads == 0
        || got.is_empty()
        || got.len() % (heads * HEAD_DIM) != 0
        || controls
            .iter()
            .any(|x| x.data.len() != got.len() || x.counts.len() != counts.len())
    {
        return Err("bad threshold control extent".into());
    }
    let groups = (got.len() / (heads * HEAD_DIM)).div_ceil(64);
    if counts.len() != groups * heads {
        return Err("bad threshold count extent".into());
    }
    for (h, &id) in ids.iter().enumerate() {
        let range = h * groups..(h + 1) * groups;
        if counts[range.clone()] != controls[id].counts[range] {
            return Err(format!("SOL route mismatch tier={id} head={h}"));
        }
    }
    for (i, row) in got.chunks_exact(HEAD_DIM).enumerate() {
        let id = ids[i % heads];
        if row != &controls[id].data[i * HEAD_DIM..(i + 1) * HEAD_DIM] {
            return Err(format!(
                "SOL tier mismatch tier={id} row={} head={}",
                i / heads,
                i % heads
            ));
        }
    }
    Ok(())
}

#[test]
fn tier_controls_reject_wrong_head_or_route() -> Result<()> {
    let controls = std::array::from_fn(|i| Uniform {
        data: vec![i as u16; 65 * 3 * HEAD_DIM],
        counts: vec![i as i32 + 1; 6],
    });
    let picked = [2, 0];
    assert_eq!(tiers(3, &picked, 1)?, [1, 0, 2]);
    assert!(tiers(3, &picked, 3).is_err());
    assert!(tiers(3, &[0, 0], 1).is_err());
    assert!(tiers(3, &[3], 0).is_err());
    let mut got = [1u16, 0, 2]
        .into_iter()
        .flat_map(|id| [id; HEAD_DIM])
        .collect::<Vec<_>>()
        .repeat(65);
    let counts = [2, 2, 1, 1, 3, 3];
    verify_tiers(&controls, &got, &counts, 3, &picked, 1)?;
    assert!(verify_tiers(&controls, &got, &counts, 3, &[0, 2], 1).is_err());
    assert!(verify_tiers(&controls, &got, &[2, 2, 1, 1, 3, 2], 3, &picked, 1).is_err());
    *got.last_mut().unwrap() = 0;
    assert!(verify_tiers(&controls, &got, &counts, 3, &picked, 1).is_err());
    Ok(())
}

pub(crate) fn verify_mix(
    sparse: &[u16],
    all: &[u16],
    got: &[u16],
    base_counts: &[i32],
    counts: &[i32],
    heads: usize,
    selected: &[usize],
) -> Result<()> {
    let groups = counts.len() / heads;
    if got.len() != sparse.len()
        || got.len() != all.len()
        || got.len() % (heads * HEAD_DIM) != 0
        || counts.len() != base_counts.len()
        || groups * heads != counts.len()
        || groups != (got.len() / (heads * HEAD_DIM)).div_ceil(64)
    {
        return Err("invalid SOL mix extent".into());
    }
    let mut promoted = vec![false; heads];
    for &h in selected {
        if h >= heads || std::mem::replace(&mut promoted[h], true) {
            return Err("duplicate or invalid promoted head".into());
        }
    }
    for (i, (&a, &b)) in counts.iter().zip(base_counts).enumerate() {
        if a != if promoted[i / groups] {
            groups as i32
        } else {
            b
        } {
            return Err(format!("SOL mixed route count changed at {i}"));
        }
    }
    for (i, v) in got.chunks_exact(HEAD_DIM).enumerate() {
        let expected = if promoted[i % heads] { all } else { sparse };
        if v != &expected[i * HEAD_DIM..(i + 1) * HEAD_DIM] {
            return Err(format!(
                "SOL mixed output mismatch row={} head={}",
                i / heads,
                i % heads
            ));
        }
    }
    Ok(())
}

// Sum squared error by head, not mean per-head relative L2. Every channel
// contributes equally to the overall video error. Non-video rows are excluded.
pub(crate) fn energies(
    reference: &[u16],
    candidate: &[u16],
    heads: usize,
    region: Region,
) -> Result<(Vec<f64>, Vec<f64>, f64)> {
    let stride = heads * HEAD_DIM;
    if reference.len() != candidate.len() || reference.len() % stride != 0 {
        return Err("bad SOL energy inputs".into());
    }
    let sampled = blocks(reference.len() / stride, region)?;
    let mut train = vec![0.; heads];
    let mut held = vec![0.; heads];
    let mut norm = 0.;
    let bf = |v: u16| f32::from_bits((v as u32) << 16) as f64;
    for row in region.start..region.end {
        let pilot = sampled.contains(&(row / 64));
        let dst = if pilot { &mut train } else { &mut held };
        for (h, sum) in dst.iter_mut().enumerate() {
            let first = row * stride + h * HEAD_DIM;
            for i in first..first + HEAD_DIM {
                let a = bf(reference[i]);
                let d = bf(candidate[i]) - a;
                *sum += d * d;
                if !pilot {
                    norm += a * a;
                }
            }
        }
    }
    if !norm.is_finite() || train.iter().chain(&held).any(|x| !x.is_finite()) {
        return Err("nonfinite SOL energies".into());
    }
    Ok((train, held, norm))
}

pub(crate) fn share(energy: &[f64], order: &[usize]) -> f64 {
    let sum = energy.iter().sum::<f64>();
    if sum == 0. {
        0.
    } else {
        order.iter().map(|&h| energy[h]).sum::<f64>() / sum
    }
}
pub(crate) fn best_share(energy: &[f64], budget: usize) -> f64 {
    share(energy, &ranking(energy)[..budget])
}

#[test]
fn pilot_grid_and_ties() -> Result<()> {
    let cat = Region {
        start: 446,
        end: 35337,
    };
    assert_eq!(blocks(35337, cat)?, [41, 109, 177, 245, 313, 381, 449, 517]);
    for rows in [1024, 1025, 2047, 2048, 35337, 65535] {
        let region = Region {
            start: 65,
            end: rows - 17,
        };
        let b = blocks(rows, region)?;
        assert!(b.windows(2).all(|p| p[0] < p[1]));
        assert!(b
            .iter()
            .all(|&q| q * 64 >= region.start && (q + 1) * 64 <= region.end));
    }
    assert!(blocks(
        1023,
        Region {
            start: 0,
            end: 1023
        }
    )
    .is_err());
    assert!(blocks(
        1024,
        Region {
            start: 513,
            end: 1024
        }
    )
    .is_err());
    assert_eq!(ranking(&[1., 4., 4., 0.]), [1, 2, 0, 3]);
    assert_eq!(best_share(&[1., 0., 3.], 1), 0.75);
    Ok(())
}

#[test]
fn held_out_rows_exclude_pilots_and_protected_modalities() -> Result<()> {
    let region = Region {
        start: 65,
        end: 1100,
    };
    let n = 1200 * 2 * HEAD_DIM;
    let a = vec![0x3f80u16; n];
    let mut b = a.clone();
    b[0] = 0x4000;
    b[n - 1] = 0x4000;
    b[blocks(1200, region)?[0] * 64 * 2 * HEAD_DIM] = 0x4040;
    b[(65 * 2 + 1) * HEAD_DIM] = 0x4000;
    let (train, held, norm) = energies(&a, &b, 2, region)?;
    assert_eq!(train, [4., 0.]);
    assert_eq!(held, [0., 1.]);
    assert_eq!(norm, ((1100 - 65 - 512) * 2 * HEAD_DIM) as f64);
    let counts = vec![12; 2 * 19];
    let mut mixed = counts.clone();
    mixed[..19].fill(19);
    let mut got = a.clone();
    for (i, v) in got.chunks_exact_mut(HEAD_DIM).enumerate() {
        if i % 2 == 0 {
            v.copy_from_slice(&b[i * HEAD_DIM..(i + 1) * HEAD_DIM]);
        }
    }
    verify_mix(&a, &b, &got, &counts, &mixed, 2, &[0])?;
    assert!(verify_mix(&a, &b, &got, &counts, &mixed, 2, &[1]).is_err());
    got[HEAD_DIM] = 1;
    assert!(verify_mix(&a, &b, &got, &counts, &mixed, 2, &[0]).is_err());
    Ok(())
}

#[test]
#[ignore = "idle gfx1100, no weights"]
fn pilot_guarded_tails() -> Result<()> {
    guarded(false, 8)
}

#[test]
#[ignore = "idle gfx1100, no weights"]
fn tier_guarded_tails() -> Result<()> {
    guarded(true, 8)
}

#[test]
#[ignore = "idle gfx1100, no weights"]
fn smaller_pilot_guarded_tails() -> Result<()> {
    for samples in [2, 4] {
        guarded(true, samples)?;
    }
    Ok(())
}

fn guarded(tiered: bool, samples: usize) -> Result<()> {
    crate::select_device(0)?;
    let mode = Kernel::SolTiled;
    for (rows, heads, region, tie) in [
        (
            1024,
            3,
            Region {
                start: 64,
                end: 1024,
            },
            true,
        ),
        (
            1025,
            5,
            Region {
                start: 65,
                end: 993,
            },
            false,
        ),
        (
            2057,
            7,
            Region {
                start: 446,
                end: 2057,
            },
            false,
        ),
        (
            4097,
            9,
            Region {
                start: 147,
                end: 3881,
            },
            false,
        ),
    ] {
        let n = rows * heads * HEAD_DIM;
        let mut seed = 12345u32;
        let mut data = || {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (tela_core::to_bf16(((seed >> 16) as f32 - 32768.) / 16384.).to_bits() >> 16)
                        as u16
                })
                .collect::<Vec<_>>()
        };
        let q = DeviceBuffer::upload(&data())?;
        let k = DeviceBuffer::upload(&data())?;
        let mut input = if tie { vec![0u16; n] } else { data() };
        let guard = 0x7fc1u16;
        input.resize(n + 128, guard);
        let mut v = DeviceBuffer::upload(&input)?;
        let poison = vec![guard; n + 128];
        let mut out = DeviceBuffer::upload(&poison)?;
        let bytes = mode.plan(rows, heads, false)?.0;
        let mut work = DeviceBuffer::new(bytes + 256)?;
        work.write_at(bytes, &[0x5a; 256])?;
        let mut meta = DeviceBuffer::new(heads * 8 + 256)?;
        meta.write_at(heads * 8, &[0x67; 256])?;
        let mut run = |budget: usize,
                       zero: Option<usize>,
                       tau: Option<f32>,
                       inplace: bool,
                       work: &mut DeviceBuffer,
                       meta: &mut DeviceBuffer|
         -> Result<Vec<u16>> {
            out.write_slice(0, &poison)?;
            v.write_slice(0, &input)?;
            let query = if budget == 0 {
                Query::Preserve(&q)
            } else {
                Query::Pilot {
                    q: &q,
                    budget,
                    zero,
                    samples,
                    stats: meta,
                }
            };
            run_routed(
                mode,
                query,
                &k,
                &mut v,
                if inplace { None } else { Some(&mut out) },
                work,
                rows,
                heads,
                region,
                tau,
            )?;
            let mut got = poison.clone();
            if inplace {
                v.download(&mut got)?;
            } else {
                out.download(&mut got)?;
            }
            let mut tail = [0u8; 256];
            work.download_at(bytes, &mut tail)?;
            if tail != [0x5a; 256]
                || got[n..] != poison[n..]
                || got[..n].iter().any(|x| x & 0x7f80 == 0x7f80)
            {
                return Err(format!("pilot guard or output failed rows={rows}"));
            }
            spatial::verify_routes(work, rows, heads, region, None)?;
            got.truncate(n);
            Ok(got)
        };
        assert!(run(heads + 1, None, Some(1.), false, &mut work, &mut meta).is_err());
        let all = run(0, None, None, false, &mut work, &mut meta)?;
        let sparse = run(0, None, Some(1.), false, &mut work, &mut meta)?;
        let base = counts(&work, rows, heads)?;
        let pilot = pilot_scores(&all, &sparse, heads, region, samples)?;
        let (prefix, suffix) = region.bounds(rows)?;
        let stride = heads * HEAD_DIM;
        assert!(sparse[..prefix * 64 * stride] == all[..prefix * 64 * stride]);
        assert!(sparse[(suffix * 64 * stride).min(n)..] == all[(suffix * 64 * stride).min(n)..]);
        if !tie && pilot.iter().sum::<f64>() == 0. {
            return Err("pilot fixture has no routing differences".into());
        }
        if tiered {
            assert!(run(1, Some(2), Some(1.), false, &mut work, &mut meta).is_err());
            assert!(run(1, Some(0), Some(0.5), false, &mut work, &mut meta).is_err());
            let mut controls: [Uniform; 3] = Default::default();
            controls[0] = Uniform {
                data: sparse,
                counts: base,
            };
            for (id, tau) in [(1, 0.5), (2, 0.)] {
                let data = run(0, None, Some(tau), false, &mut work, &mut meta)?;
                controls[id] = Uniform {
                    data,
                    counts: counts(&work, rows, heads)?,
                };
            }
            for (budget, zero) in [(1, 1), (heads, 0), (heads, heads), (heads - 1, 1)] {
                for inplace in [false, true] {
                    let got = run(budget, Some(zero), Some(1.), inplace, &mut work, &mut meta)?;
                    let picked = selected(&meta, &pilot, budget, zero)?;
                    if tie {
                        assert_eq!(picked, (0..budget).collect::<Vec<_>>());
                    }
                    verify_tiers(
                        &controls,
                        &got,
                        &counts(&work, rows, heads)?,
                        heads,
                        &picked,
                        zero,
                    )?;
                }
            }
            continue;
        }
        for budget in [1, heads / 2 + 1, heads] {
            let mut first = None;
            for inplace in [false, true] {
                let got = run(budget, None, Some(1.), inplace, &mut work, &mut meta)?;
                let picked = selected(&meta, &pilot, budget, 0)?;
                if tie {
                    assert_eq!(picked, (0..budget).collect::<Vec<_>>());
                }
                verify_mix(
                    &sparse,
                    &all,
                    &got,
                    &base,
                    &counts(&work, rows, heads)?,
                    heads,
                    &picked,
                )?;
                if let Some(prev) = first.replace(picked.clone()) {
                    assert_eq!(prev, picked);
                }
            }
        }
    }
    Ok(())
}
