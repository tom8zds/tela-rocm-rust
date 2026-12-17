//! Test-only SOL query regrouping. A mapping is shared by all heads. K/V and
//! their means stay in raster order, including the final partial key block.
use super::*;

pub(crate) struct Spatial {
    order: DeviceBuffer,
    rows: usize,
    region: Region,
}

// The first `rows` entries are original indices. The following two entries
// per group protect the inclusive raster-block interval occupied by its
// queries, expanded by one block on each side just like ordinary SOL.
fn table(
    rows: usize,
    region: Region,
    width: usize,
    height: usize,
    band: usize,
) -> Result<Vec<i32>> {
    region.bounds(rows)?;
    let frame = width.checked_mul(height).ok_or("query grid overflow")?;
    if rows > 65535
        || frame == 0
        || (region.end - region.start) % frame != 0
        || !matches!(band, 4 | 8)
    {
        return Err("bad spatial query geometry".into());
    }
    let groups = rows.div_ceil(64);
    let mut order: Vec<i32> = (0..rows as i32).collect();
    for start in (region.start..region.end).step_by(frame) {
        // Leave every mixed block (text, audio, frame or reference boundary)
        // untouched. Do not insert padding or move rows between latent times.
        let lo = start.next_multiple_of(64);
        let hi = (start + frame) / 64 * 64;
        if lo >= hi {
            continue;
        }
        // Traverse columns in alternating directions in successive strips.
        // This also keeps the turn between adjacent strips spatially local.
        order[lo..hi].sort_unstable_by_key(|&row| {
            let p = row as usize - start;
            let (x, y) = (p % width, p / width);
            let strip = y / band;
            (strip, if strip % 2 == 0 { x } else { width - 1 - x }, y)
        });
    }
    let mut seen = vec![false; rows];
    for &index in &order {
        if index < 0 || index as usize >= rows || std::mem::replace(&mut seen[index as usize], true)
        {
            return Err("invalid spatial query permutation".into());
        }
    }
    order.reserve(groups * 2);
    for block in 0..groups {
        let src = &order[block * 64..rows.min((block + 1) * 64)];
        let lo = (*src.iter().min().unwrap() / 64 - 1).max(0);
        let hi = (*src.iter().max().unwrap() / 64 + 1).min(groups as i32 - 1);
        order.extend_from_slice(&[lo, hi]);
    }
    Ok(order)
}
impl Spatial {
    pub(crate) fn new(
        rows: usize,
        region: Region,
        width: usize,
        height: usize,
        band: usize,
    ) -> Result<Self> {
        let indices = table(rows, region, width, height, band)?;
        Ok(Self {
            order: DeviceBuffer::upload(&indices)?,
            rows,
            region,
        })
    }
    pub(crate) fn bytes(&self) -> usize {
        self.order.bytes
    }
    pub(super) fn ptr(&self, rows: usize, region: Region, mode: Kernel) -> Result<*const i32> {
        if self.rows != rows
            || self.region != region
            || mode != Kernel::SolTiled
            || self.bytes() != (rows + 2 * rows.div_ceil(64)) * 4
        {
            return Err("mismatched spatial query table".into());
        }
        Ok(self.order.ptr.cast())
    }
}

// Diagnostic only. The CK plan aligns each field to 16 bytes; idx is the
// uint16 array immediately preceding cnt. Never count padding as a key.
pub(crate) fn verify_routes(
    work: &DeviceBuffer,
    rows: usize,
    heads: usize,
    region: Region,
    order: Option<&Spatial>,
) -> Result<f64> {
    Ok(route_snapshot(work, rows, heads, region, order, false)?.fraction)
}

#[derive(PartialEq)]
pub(crate) struct Routes {
    pub(crate) fraction: f64,
    pub(super) counts: Vec<i32>,
    indices: Vec<u16>,
}

pub(crate) fn route_snapshot(
    work: &DeviceBuffer,
    rows: usize,
    heads: usize,
    region: Region,
    order: Option<&Spatial>,
    compact: impl Into<Packing>,
) -> Result<Routes> {
    let (size, count_off) = Kernel::SolTiled.plan(rows, heads, compact)?;
    let groups = rows.div_ceil(64);
    let mut counts = vec![0i32; heads * groups];
    let mut indices = vec![0u16; counts.len() * groups];
    let idx_bytes = std::mem::size_of_val(indices.as_slice()).next_multiple_of(16);
    let idx_off = count_off
        .checked_sub(idx_bytes)
        .ok_or("invalid SOL list offset")?;
    if size > work.bytes {
        return Err("short SOL list buffer".into());
    }
    work.download_at(count_off, &mut counts)?;
    work.download_at(idx_off, &mut indices)?;
    let mut source: Vec<i32> = (0..rows as i32).collect();
    if let Some(map) = order {
        map.ptr(rows, region, Kernel::SolTiled)?;
        map.order.download(&mut source)?;
    }
    let (prefix, suffix) = region.bounds(rows)?;
    let mut total = 0usize;
    for (i, &n) in counts.iter().enumerate() {
        let qb = i % groups;
        if !(1..=groups as i32).contains(&n) {
            return Err(format!("invalid count at {i}"));
        }
        let picked = &indices[i * groups..i * groups + n as usize];
        let query = &source[qb * 64..rows.min((qb + 1) * 64)];
        let lo = (*query.iter().min().unwrap() as usize / 64).saturating_sub(1);
        let hi = (*query.iter().max().unwrap() as usize / 64 + 1).min(groups - 1);
        check_list(picked, groups, prefix, suffix, qb, lo, hi)
            .map_err(|e| format!("SOL list {i}: {e}"))?;
        total += picked.len();
        // The route kernel only defines the live prefix. Do not compare
        // stale IDs in the unused capacity left by a previous call.
        indices[i * groups + n as usize..(i + 1) * groups].fill(0);
    }
    Ok(Routes {
        fraction: total as f64 / indices.len() as f64,
        counts,
        indices,
    })
}

fn check_list(
    picked: &[u16],
    groups: usize,
    prefix: usize,
    suffix: usize,
    qb: usize,
    lo: usize,
    hi: usize,
) -> Result<()> {
    let mut list = picked.iter().copied().peekable();
    for b in 0..groups {
        if list.peek() == Some(&(b as u16)) {
            list.next();
        } else if qb < prefix || qb >= suffix || b < prefix || b >= suffix || (lo..=hi).contains(&b)
        {
            return Err(format!("missing protected key {b}"));
        }
    }
    if list.next().is_some() {
        return Err("duplicate, unordered or invalid key".into());
    }
    Ok(())
}

#[test]
fn spatial_list_requires_exact_raster_neighborhood_and_sinks() {
    let check = |list: &[u16], qb| check_list(list, 10, 1, 9, qb, 3, 6);
    let good = [0, 3, 4, 5, 6, 9];
    assert!(check(&good, 2).is_ok());
    for qb in [0, 9] {
        assert!(check(&good, qb).is_err());
    }
    for i in 0..good.len() {
        let mut bad = good.to_vec();
        bad.remove(i);
        assert!(check(&bad, 2).is_err());
    }
    for bad in [0, 9, 10] {
        let mut dup = good.to_vec();
        dup.push(bad);
        assert!(check(&dup, 2).is_err());
    }
}

#[test]
fn query_bands_preserve_frames_and_original_neighbors() -> Result<()> {
    for (width, height, frames, prefix, suffix) in [
        (41, 23, 37, 446, 0),
        (23, 41, 37, 447, 943),
        (41, 23, 37, 448, 2049),
        (9, 8, 7, 0, 17),
        (1, 1, 37, 1, 1),
        (16, 16, 3, 64, 64),
        (1, 65535, 1, 0, 0),
    ] {
        let frame = width * height;
        let region = Region {
            start: prefix,
            end: prefix + frame * frames,
        };
        let rows = region.end + suffix;
        for band in [4, 8] {
            let data = table(rows, region, width, height, band)?;
            let (order, local) = data.split_at(rows);
            assert_eq!(local.len(), 2 * rows.div_ceil(64));
            let mut copy = order.to_vec();
            copy.sort_unstable();
            assert!(copy.iter().copied().eq(0..rows as i32));
            let mut changed = 0;
            for (dst, &src) in order.iter().enumerate() {
                let src = src as usize;
                let block = dst / 64;
                let (lo, hi) = (local[2 * block] as usize, local[2 * block + 1] as usize);
                assert!(lo <= (src / 64).saturating_sub(1));
                assert!(hi >= (src / 64 + 1).min((rows - 1) / 64) && hi < rows.div_ceil(64));
                if src != dst {
                    changed += 1;
                    assert!(dst >= region.start && dst < region.end);
                    let frame_start = prefix + (dst - prefix) / frame * frame;
                    assert!(block * 64 >= frame_start && (block + 1) * 64 <= frame_start + frame);
                    assert!((frame_start..frame_start + frame).contains(&src));
                }
            }
            if rows == 35337 {
                assert!(changed > 30000);
                assert_eq!(data.len() * 4, 145772);
            }
        }
    }
    let region = Region { start: 0, end: 65 };
    for (w, h, b) in [(0, 65, 4), (1, 66, 4), (1, 65, 0), (usize::MAX, 2, 8)] {
        assert!(table(65, region, w, h, b).is_err());
    }
    Ok(())
}

// Geometry sanity check, not a prediction of attention error or time.
// For 64 points the sum of squared pair distances is 64 times the sum
// of squared distances to their centroid. Keep integer arithmetic here.
#[test]
fn cat_query_geometry() -> Result<()> {
    let region = Region {
        start: 446,
        end: 35337,
    };
    for (band, scatter, span) in [
        (0, 284684368, 1530),
        (4, 54181844, 2898),
        (8, 25163070, 3866),
    ] {
        let ids = if band == 0 {
            (0..35337).collect::<Vec<i32>>()
        } else {
            table(35337, region, 41, 23, band)?
        };
        let mut sum = 0i64;
        let mut blocks = 0;
        let mut local = 0;
        for t in 0..37 {
            let start = region.start + t * 943;
            for at in (start.next_multiple_of(64)..(start + 943) / 64 * 64).step_by(64) {
                let rows = &ids[at..at + 64];
                blocks += 1;
                local += rows.iter().max().unwrap() / 64 - rows.iter().min().unwrap() / 64 + 3;
                let (mut sx, mut sy, mut ss) = (0, 0, 0);
                for &row in rows {
                    let pos = i64::from(row) - start as i64;
                    let (x, y) = (pos % 41, pos / 41);
                    sx += x;
                    sy += y;
                    ss += x * x + y * y;
                }
                sum += 64 * ss - sx * sx - sy * sy;
            }
        }
        assert_eq!((blocks, sum, local), (510, scatter, span));
    }
    Ok(())
}

// When every key is forced, permutations must cancel exactly, not merely
// produce a small L2 error. Also check the sparse result with and without
// aliasing V, including prefix/suffix blocks that straddle the video region.
#[test]
#[ignore = "requires idle gfx1100, no weights"]
fn spatial_guarded_tails() -> Result<()> {
    crate::select_device(0)?;
    let heads = 3;
    for (width, height, frames, prefix, suffix) in [
        (41, 23, 3, 446, 0),
        (23, 41, 3, 65, 73),
        (16, 16, 2, 64, 64),
        (1, 1, 7, 1, 1),
    ] {
        let region = Region {
            start: prefix,
            end: prefix + width * height * frames,
        };
        let rows = region.end + suffix;
        let n = rows * heads * HEAD_DIM;
        let guard = 0x7fc1u16;
        let mut seed = 12345u32;
        let mut values = || {
            let mut v: Vec<_> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (tela_core::to_bf16(((seed >> 16) as f32 - 32768.) / 16384.).to_bits() >> 16)
                        as u16
                })
                .collect();
            v.resize(n + 128, guard);
            v
        };
        let q = DeviceBuffer::upload(&values())?;
        let k = DeviceBuffer::upload(&values())?;
        let initial = values();
        let mut v = DeviceBuffer::upload(&initial)?;
        let mode = Kernel::SolTiled;
        let bytes = mode.plan(rows, heads, false)?.0;
        let mut work = DeviceBuffer::new(bytes + 256)?;
        work.write_at(bytes, &[0x5a; 256])?;
        let poison = vec![guard; n + 128];
        let mut out = DeviceBuffer::upload(&poison)?;
        let mut compare =
            |map: Option<&Spatial>, tau: Option<f32>, overwrite: bool| -> Result<Vec<u16>> {
                out.write_slice(0, &poison)?;
                v.write_slice(0, &initial)?;
                let query = match map {
                    None => Query::Preserve(&q),
                    Some(m) => Query::Spatial(&q, m),
                };
                run_routed(
                    mode,
                    query,
                    &k,
                    &mut v,
                    if overwrite { None } else { Some(&mut out) },
                    &mut work,
                    rows,
                    heads,
                    region,
                    tau,
                )?;
                let mut got = poison.clone();
                if overwrite {
                    v.download(&mut got)?;
                } else {
                    out.download(&mut got)?;
                }
                let mut tail = [0u8; 256];
                work.download_at(bytes, &mut tail)?;
                let fraction = verify_routes(&work, rows, heads, region, map)?;
                if tail != [0x5a; 256]
                    || got[n..] != poison[n..]
                    || got[..n].iter().any(|x| x & 0x7f80 == 0x7f80)
                    || (tau.is_none() && fraction != 1.)
                {
                    return Err(format!(
                        "spatial output/guard failure rows={rows} overwrite={overwrite}"
                    ));
                }
                Ok(got)
            };
        let all = compare(None, None, false)?;
        for band in [4, 8] {
            let map = Spatial::new(rows, region, width, height, band)?;
            let forced = compare(Some(&map), None, false)?;
            let sparse = compare(Some(&map), Some(1.), false)?;
            let inplace = compare(Some(&map), Some(1.), true)?;
            let start = region.start.next_multiple_of(64).min(rows) * heads * HEAD_DIM;
            let end = if suffix == 0 {
                n
            } else {
                region.end / 64 * 64 * heads * HEAD_DIM
            };
            if all != forced
                || sparse != inplace
                || all[..start] != sparse[..start]
                || all[end..] != sparse[end..]
            {
                return Err(format!(
                    "spatial mismatch band={band} rows={rows} all_key={} inplace={}",
                    all == forced,
                    sparse == inplace
                ));
            }
        }
    }
    Ok(())
}
