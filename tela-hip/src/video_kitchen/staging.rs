//! Test-only schedules for the exact pass. No change to quantization, routing
//! or the order of keys. Only live route entries are compared.
use super::*;

pub(crate) const MODES: [Kernel; 3] = [Kernel::SolTiled, Kernel::SolBatch, Kernel::SolPrefetch];

pub(crate) const DISPATCH: [Kernel; 3] = [
    Kernel::SolTiled,
    Kernel::SolHeadOrder,
    Kernel::SolGroupOrder,
];

// Independent, stable host sort used only to check the GPU's parallel ranks.
// Each entry is a (head, absolute query block) pair, never a key index.
fn order(counts: &[i32], blocks: usize, heads: usize, group: usize) -> Result<Vec<i32>> {
    if !(1..=1024).contains(&blocks)
        || !(1..=HEADS).contains(&heads)
        || !matches!(group, 8 | 32)
        || counts.len() != blocks * heads
        || counts.iter().any(|&n| n <= 0 || n as usize > blocks)
    {
        return Err("invalid SOL dispatch counts or shape".into());
    }
    let mut expected = Vec::with_capacity(counts.len());
    for first in (0..blocks).step_by(32) {
        let end = (first + 32).min(blocks);
        let mut items = Vec::new();
        for (h, head) in counts.chunks_exact(blocks).enumerate() {
            for start in (first..end).step_by(group) {
                let stop = (start + group).min(end);
                let visits = head[start..stop].iter().sum::<i32>();
                items.push((std::cmp::Reverse(visits), h, start, stop));
            }
        }
        items.sort_unstable(); // (descending cost, ascending head and start)
        for (_, h, start, end) in items {
            expected.extend((start..end).map(|b| ((h << 16) | b) as i32));
        }
    }
    Ok(expected)
}

// Logical grid order only: AMD hardware may issue CTAs in another order.
// Count routed visits in the final quarter of each launch (including the
// short launch), not a quarter of the entire sequence or GPU time.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct DispatchStats {
    pub(crate) moved: usize,
    pub(crate) visits: usize,
    pub(crate) tail: usize,
}

fn dispatch_stats(
    counts: &[i32],
    blocks: usize,
    heads: usize,
    table: Option<&[i32]>,
) -> DispatchStats {
    let mut stats = DispatchStats::default();
    for first in (0..blocks).step_by(32) {
        let width = 32.min(blocks - first);
        let len = width * heads;
        for i in 0..len {
            let original = ((i / width) << 16) | (first + i % width);
            let job = table.map_or(original, |v| v[first * heads + i] as usize);
            let visits = counts[(job >> 16) * blocks + (job & 65535)] as usize;
            stats.moved += usize::from(job != original);
            stats.visits += visits;
            if i >= len - len.div_ceil(4) {
                stats.tail += visits;
            }
        }
    }
    stats
}

// The table is carved from the *logical* plan, not the backing buffer's
// capacity (which can include guard bytes or another mode's workspace).
pub(crate) fn verify_dispatch(
    mode: Kernel,
    work: &DeviceBuffer,
    rows: usize,
    heads: usize,
    compact: bool,
    routes: &spatial::Routes,
) -> Result<DispatchStats> {
    let blocks = rows.div_ceil(64);
    let group = match mode {
        Kernel::SolHeadOrder => 32,
        Kernel::SolGroupOrder => 8,
        _ => return Ok(dispatch_stats(&routes.counts, blocks, heads, None)),
    };
    let (size, _) = mode.plan(rows, heads, compact)?;
    let expected = order(&routes.counts, blocks, heads, group)?;
    let mut actual = vec![0i32; expected.len()];
    let offset = size
        .checked_sub(actual.len() * 4)
        .ok_or("short SOL dispatch workspace")?;
    work.download_at(offset, &mut actual)?;
    if let Some(at) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
        return Err(format!(
            "SOL dispatch {mode:?} slot {at}: got {} expected {}",
            actual[at], expected[at]
        ));
    }
    Ok(dispatch_stats(&routes.counts, blocks, heads, Some(&actual)))
}

#[test]
fn dispatch_tail_counts_per_launch() -> Result<()> {
    // 32 + 1 blocks per head. The final quarter is 16 + 1 jobs, not
    // just the last 17 jobs of the concatenated table.
    let counts = [vec![1; 33], vec![3; 33]].concat();
    let original = dispatch_stats(&counts, 33, 2, None);
    assert_eq!(
        original,
        DispatchStats {
            moved: 0,
            visits: 132,
            tail: 51
        }
    );
    for group in [8, 32] {
        let jobs = order(&counts, 33, 2, group)?;
        assert_eq!(
            dispatch_stats(&counts, 33, 2, Some(&jobs)),
            DispatchStats {
                moved: 66,
                visits: 132,
                tail: 17
            }
        );
    }
    Ok(())
}

#[test]
fn dispatch_permutation_and_short_groups() -> Result<()> {
    for blocks in (1..=65).chain([127, 128, 129, 553, 1023, 1024]) {
        for heads in [1, 3, 56] {
            let counts: Vec<_> = (0..blocks * heads)
                .map(|i| 1 + ((i * 71 + 13) % blocks) as i32)
                .collect();
            for group in [8, 32] {
                let jobs = order(&counts, blocks, heads, group)?;
                let mut seen = vec![false; blocks * heads];
                for (i, &entry) in jobs.iter().enumerate() {
                    let (h, b) = (entry as usize >> 16, entry as usize & 65535);
                    assert!(b < blocks && h < heads);
                    assert_eq!(b / 32, i / (32 * heads));
                    assert!(!std::mem::replace(&mut seen[h * blocks + b], true));
                }
                assert!(seen.into_iter().all(|v| v));
            }
        }
    }
    // Nine blocks per head: both eight-block spans precede the two tails.
    let tied = order(&[9; 18], 9, 2, 8)?;
    assert_eq!(&tied[16..], &[8, 65544]);
    assert_eq!(order(&[1, 1, 2, 2], 2, 2, 32)?, [65536, 65537, 0, 1]);
    assert!(order(&[0], 1, 1, 8).is_err());
    assert!(order(&[2], 1, 1, 8).is_err());
    assert!(order(&[1], 1, 1, 16).is_err());
    Ok(())
}

#[test]
fn sol_staging_layout() -> Result<()> {
    // Each of 128 lanes transfers 4 uint4s per tensor. Reconstruct the
    // padded LDS views, catching transposed or overlapping addresses.
    for (rows, cols) in [(64, 128), (128, 64)] {
        let stride = cols + 16;
        let mut dest = vec![None; rows * stride];
        for tid in 0..128 {
            for j in 0..4 {
                let row = tid / (cols / 16) + j * (rows / 4);
                let col = tid % (cols / 16) * 16;
                for byte in 0..16 {
                    assert_eq!(
                        dest[row * stride + col + byte].replace((j * 128 + tid) * 16 + byte),
                        None
                    );
                }
            }
        }
        for (i, &addr) in dest.iter().enumerate() {
            assert_eq!(
                addr,
                (i % stride < cols).then_some(i / stride * cols + i % stride)
            );
        }
    }
    if env!("TELA_COMPILED_ARCH") == "gfx1100" {
        for rows in [1, 63, 64, 65, 2047, 2048, 2049, 35337, 65535] {
            for compact in [true, false] {
                let base = Kernel::SolTiled.plan(rows, HEADS, compact)?;
                for mode in MODES.into_iter().chain(DISPATCH) {
                    assert_eq!(mode.plan(rows, HEADS, compact)?, base);
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "idle gfx1100, no weights"]
fn sol_staging_guarded_tails() -> Result<()> {
    guarded(MODES)
}

#[test]
#[ignore = "idle gfx1100, no weights"]
fn sol_dispatch_guarded_tails() -> Result<()> {
    guarded(DISPATCH)
}

fn guarded(modes: [Kernel; 3]) -> Result<()> {
    crate::select_device(0)?;
    let heads = 3;
    let mut seed = 12345u32;
    for rows in [
        1usize, 63, 64, 65, 127, 128, 129, 2047, 2048, 2049, 4097, 35337,
    ] {
        let region = if rows > 512 {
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
        let n = rows * heads * HEAD_DIM;
        let mut input = || {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (tela_core::to_bf16(((seed >> 16) as f32 - 32768.) / 16384.).to_bits() >> 16)
                        as u16
                })
                .collect::<Vec<_>>()
        };
        let q = input();
        let k = DeviceBuffer::upload(&input())?;
        let guard = 0x7fc1u16;
        let mut values = input();
        values.resize(n + 128, guard);
        let poison = vec![guard; n + 128];
        let mut got = poison.clone();
        let mut v = DeviceBuffer::upload(&values)?;
        let mut out = DeviceBuffer::upload(&poison)?;
        let qbytes = (n * 2).max(rows.next_multiple_of(64) * heads * HEAD_DIM);
        let mut qbuf = DeviceBuffer::new(qbytes + 256)?;
        for tau in [Some(1.), None] {
            let mut expected = None;
            for compact in [false, true] {
                let size = Kernel::SolTiled.plan(rows, heads, compact)?.0;
                let mut work = DeviceBuffer::new(size + 256)?;
                for mode in modes {
                    assert_eq!(mode.plan(rows, heads, compact)?.0, size);
                    for inplace in [false, true] {
                        qbuf.write_slice(0, &q)?;
                        qbuf.write_at(qbytes, &[0x5a; 256])?;
                        work.write_at(size, &[0x6d; 256])?;
                        v.write_slice(0, &values)?;
                        out.write_slice(0, &poison)?;
                        let query = if compact {
                            Query::Consume(&mut qbuf)
                        } else {
                            Query::Preserve(&qbuf)
                        };
                        run_routed(
                            mode,
                            query,
                            &k,
                            &mut v,
                            if inplace { None } else { Some(&mut out) },
                            &mut work,
                            rows,
                            heads,
                            region,
                            tau,
                        )?;
                        if inplace {
                            v.download(&mut got)?;
                        } else {
                            out.download(&mut got)?;
                        }
                        let mut tail = [0u8; 256];
                        work.download_at(size, &mut tail)?;
                        assert_eq!(tail, [0x6d; 256]);
                        qbuf.download_at(qbytes, &mut tail)?;
                        assert_eq!(tail, [0x5a; 256]);
                        if got[n..] != poison[n..] || got[..n].iter().any(|x| x & 0x7f80 == 0x7f80)
                        {
                            return Err(format!("SOL staging invalid output at {rows} {mode:?} compact={compact} inplace={inplace}"));
                        }
                        let routes =
                            spatial::route_snapshot(&work, rows, heads, region, None, compact)?;
                        verify_dispatch(mode, &work, rows, heads, compact, &routes)?;
                        if tau.is_none() && routes.fraction != 1. {
                            return Err("incomplete all-key control".into());
                        }
                        match &expected {
                            None => expected = Some((got.clone(), routes)),
                            Some((baseline, list)) if list != &routes || baseline != &got => {
                                return Err(format!("SOL staging mismatch at {rows} {mode:?} tau={tau:?} compact={compact} inplace={inplace}"));
                            }
                            _ => (),
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
