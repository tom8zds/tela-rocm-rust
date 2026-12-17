//! Source misses during image preload only. Each lane owns one file position
//! and at most one live staging block. No model handle or HIP object moves.
use super::{preload, session::Result, weight_bytes, MappedSafeTensors, SPECS};
use std::{
    collections::HashMap,
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    ops::Range,
    path::Path,
    sync::mpsc,
    time::{Duration, Instant},
};
use tela_hip::tier_cache::TierCache;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Original,
    Ordered,
    Parallel,
    Pinned,
    Auto,
}
impl Mode {
    pub fn resolve(packed: bool) -> Result<Self> {
        let setting = std::env::var_os("TELA_DIT_READ");
        let value = setting
            .as_deref()
            .map(|s| s.to_str().ok_or("invalid TELA_DIT_READ"))
            .transpose()?;
        Self::select(
            value,
            packed,
            cfg!(windows) && env!("TELA_COMPILED_ARCH") == "gfx1100",
        )
    }
    fn select(value: Option<&str>, packed: bool, target: bool) -> Result<Self> {
        match value {
            None | Some("auto") if target && packed => Ok(Self::Auto),
            None | Some("auto" | "original") => Ok(Self::Original),
            Some("ordered") => Ok(Self::Ordered),
            Some("parallel") => Ok(Self::Parallel),
            Some("pinned") if packed => Ok(Self::Pinned),
            Some("pinned") => Err("pinned DiT reading requires packed W4A8".into()),
            _ => Err("TELA_DIT_READ expects auto, original, ordered, parallel or pinned".into()),
        }
    }
    pub fn lanes(self, free: Option<usize>, bytes: usize, misses: usize) -> usize {
        if misses == 0 || self == Self::Original {
            return 0;
        }
        let available = free.unwrap_or_default().saturating_sub(4usize << 30);
        let limit = if matches!(self, Self::Parallel | Self::Pinned | Self::Auto) {
            2
        } else {
            1
        };
        limit.min(misses).min(available / bytes.max(1))
    }
}

#[derive(Default, Debug)]
pub(super) struct Layout {
    slots: HashMap<String, Range<usize>>,
    // Physical file offset and destination range. Gaps are never read.
    spans: Vec<(u64, Range<usize>)>,
    size: usize,
    pub direct: bool,
}
impl Layout {
    fn build(mut ranges: Vec<(String, usize, usize)>) -> Result<Self> {
        ranges.sort_unstable_by_key(|r| r.1);
        let mut layout = Self::default();
        let mut pos = None;
        for (name, start, len) in ranges {
            if len == 0 || pos.is_some_and(|end| start < end) {
                return Err(format!("invalid DiT range {name}").into());
            }
            let end = layout.size.checked_add(len).ok_or("DiT size overflow")?;
            let dst = layout.size..end;
            if Some(start) == pos {
                layout.spans.last_mut().unwrap().1.end = end;
            } else {
                layout.spans.push((start as u64, dst.clone()));
            }
            if layout.slots.insert(name, dst).is_some() {
                return Err("duplicate DiT range".into());
            }
            layout.size = end;
            pos = Some(start.checked_add(len).ok_or("DiT offset overflow")?);
        }
        Ok(layout)
    }
    pub fn block(dit: &MappedSafeTensors, i: usize, w4: bool, packed: bool) -> Result<Self> {
        let mut ranges = Vec::new();
        let mut add = |suffix: String, size: Option<usize>| -> Result<()> {
            let name = format!("blocks.{i}.{suffix}");
            let (offset, len) = dit.raw_range(&name)?;
            if size.is_some_and(|n| n != len) {
                return Err(format!("unexpected DiT size for {name}").into());
            }
            ranges.push((name, offset, len));
            Ok(())
        };
        for suffix in [
            "norm1.weight",
            "norm2.weight",
            "attn.q_norm.weight",
            "attn.k_norm.weight",
        ] {
            add(suffix.into(), None)?;
        }
        for (slot, (key, n, k)) in SPECS.into_iter().enumerate() {
            add(format!("{key}.weight"), Some(weight_bytes(n, k, w4)))?;
            if w4 {
                add(format!("{key}.weight_s_channel"), None)?;
                add(format!("{key}.weight_s_rel"), Some(n * k / 16))?;
                if slot == 0 || !packed {
                    add(format!("{key}.weight_codebook"), None)?;
                }
            } else {
                add(format!("{key}.weight_scale"), Some(n * 4))?;
            }
        }
        Self::build(ranges)
    }
    fn read(
        &self,
        file: &mut (impl Read + Seek),
        buf: &mut [u8],
        stats: &mut ReaderStats,
    ) -> io::Result<()> {
        if buf.len() < self.size {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let t = Instant::now();
        for (offset, r) in &self.spans {
            file.seek(SeekFrom::Start(*offset))?;
            file.read_exact(&mut buf[r.clone()])?;
        }
        stats.read += t.elapsed();
        stats.bytes += self.size;
        stats.seeks += self.spans.len();
        Ok(())
    }
    pub fn get<'a>(&self, buf: &'a [u8], key: &str) -> &'a [u8] {
        &buf[self.slots[key].clone()]
    }
}

#[derive(Default, Debug)]
pub(super) struct ReaderStats {
    pub bytes: usize,
    pub seeks: usize,
    pub allocations: usize,
    pub reused: usize,
    pub lanes: usize,
    pub pinned: bool,
    pub resize: Duration,
    pub read: Duration,
}

pub(super) fn run<V>(
    cache: &mut TierCache<usize, V>,
    count: usize,
    charge: usize,
    path: &Path,
    mode: Mode,
    layout: impl Fn(usize) -> Result<Layout>,
    upload: impl FnMut(usize, Option<&[u8]>, Option<&Layout>) -> V,
    progress: impl FnMut(usize, usize),
) -> Result<Option<preload::Stats>> {
    if mode == Mode::Original {
        return Ok(None);
    }
    let plan = preload::candidates(cache, count, charge)?;
    let mut layouts = HashMap::new();
    for &(i, file) in &plan {
        if file {
            let mut block = layout(i)?;
            block.direct = matches!(mode, Mode::Pinned | Mode::Auto);
            layouts.insert(i, block);
        }
    }
    let max = layouts.values().map(|l| l.size).max().unwrap_or_default();
    let lanes = mode.lanes(super::ram::available(), max, layouts.len());
    if lanes == 0 {
        return Ok(None);
    }
    let files = (0..lanes)
        .map(|_| File::open(path))
        .collect::<io::Result<Vec<_>>>()?;
    if matches!(mode, Mode::Pinned | Mode::Auto) {
        let t = Instant::now();
        let mut pinned = match (0..lanes)
            .map(|_| tela_hip::PinnedBuffer::new(max))
            .collect::<std::result::Result<Vec<_>, _>>()
        {
            Ok(buffers) => buffers,
            Err(error) if mode == Mode::Auto => {
                // No reader has started and no cache admission has happened.
                // Drop all successful slots before retrying with pageable memory.
                eprintln!("DiT pinned slots unavailable ({error}), using ordinary host slots");
                for l in layouts.values_mut() {
                    l.direct = false;
                }
                return stream(cache, charge, &plan, &layouts, files, upload, progress).map(Some);
            }
            Err(error) => return Err(error.into()),
        };
        let buffers = pinned.iter_mut().map(|p| p.as_mut_slice()).collect();
        let elapsed = t.elapsed();
        stream_slots(
            cache, charge, &plan, &layouts, files, buffers, elapsed, true, upload, progress,
        )
        .map(Some)
    } else {
        stream(cache, charge, &plan, &layouts, files, upload, progress).map(Some)
    }
}

fn stream<V, R: Read + Seek + Send>(
    cache: &mut TierCache<usize, V>,
    charge: usize,
    plan: &[(usize, bool)],
    layouts: &HashMap<usize, Layout>,
    files: Vec<R>,
    upload: impl FnMut(usize, Option<&[u8]>, Option<&Layout>) -> V,
    progress: impl FnMut(usize, usize),
) -> Result<preload::Stats> {
    let t = Instant::now();
    let max = layouts.values().map(|l| l.size).max().unwrap_or(0);
    let mut pages: Vec<_> = (0..files.len()).map(|_| vec![0u8; max]).collect();
    let buffers = pages.iter_mut().map(Vec::as_mut_slice).collect();
    stream_slots(
        cache,
        charge,
        plan,
        layouts,
        files,
        buffers,
        t.elapsed(),
        false,
        upload,
        progress,
    )
}

// Only exclusive byte slices enter the scoped reader threads. The owning
// page-locked allocations never move off the render thread. A slot is
// recycled only after all the synchronous uploads for that block finish.
#[allow(clippy::too_many_arguments)]
fn stream_slots<V, R: Read + Seek + Send>(
    cache: &mut TierCache<usize, V>,
    charge: usize,
    plan: &[(usize, bool)],
    layouts: &HashMap<usize, Layout>,
    files: Vec<R>,
    buffers: Vec<&mut [u8]>,
    resize: Duration,
    pinned: bool,
    mut upload: impl FnMut(usize, Option<&[u8]>, Option<&Layout>) -> V,
    mut progress: impl FnMut(usize, usize),
) -> Result<preload::Stats> {
    let lanes = files.len();
    if lanes == 0 || lanes != buffers.len() {
        return Err("invalid reader slots".into());
    }
    let mut stats = preload::Stats::default();
    progress(0, plan.len());
    std::thread::scope(|scope| -> Result<()> {
        let mut streams = Vec::new();
        for (lane, (mut file, mut buf)) in files.into_iter().zip(buffers).enumerate() {
            let (send, take) = mpsc::sync_channel(1);
            let (give, receive) = mpsc::sync_channel(1);
            let jobs = plan
                .iter()
                .filter(|(_, file)| *file)
                .skip(lane)
                .step_by(lanes);
            scope.spawn(move || {
                for (round, &(i, _)) in jobs.enumerate() {
                    let mut timing = ReaderStats::default();
                    if round > 0 {
                        timing.reused = layouts[&i].size;
                    }
                    let result = layouts[&i].read(&mut file, buf, &mut timing);
                    if send.send((i, result, buf, timing)).is_err() {
                        break;
                    }
                    let Ok(recycled) = receive.recv() else { break };
                    buf = recycled;
                }
            });
            streams.push((take, give));
        }
        // On an error both ends owned here drop before scope joins the lanes.
        let mut reader = ReaderStats {
            lanes,
            pinned,
            resize,
            allocations: lanes,
            ..Default::default()
        };
        let mut next = 0;
        for &(key, file) in plan {
            let lane = next % lanes;
            let data = if file {
                let t = Instant::now();
                let (i, result, data, timing) =
                    streams[lane].0.recv().map_err(|_| "DiT reader stopped")?;
                stats.wait += t.elapsed();
                result?;
                if i != key {
                    return Err("DiT preload out of order".into());
                }
                reader.bytes += timing.bytes;
                reader.seeks += timing.seeks;
                reader.allocations += timing.allocations;
                reader.reused += timing.reused;
                reader.resize += timing.resize;
                reader.read += timing.read;
                next += 1;
                Some(data)
            } else {
                None
            };
            if let Some(buf) = data {
                let layout = &layouts[&key];
                cache.preload_borrowed(key, charge, &buf[..layout.size], |bytes| {
                    let start = Instant::now();
                    let block = upload(key, Some(bytes), Some(layout));
                    stats.upload += start.elapsed();
                    block
                })?;
                let _ = streams[lane].1.send(buf);
            } else {
                cache.ensure(
                    key,
                    charge,
                    || unreachable!("host entry changed during preload"),
                    |bytes| {
                        let start = Instant::now();
                        let block = upload(key, bytes, None);
                        stats.upload += start.elapsed();
                        block
                    },
                )?;
            }
            stats.loaded += 1;
            progress(stats.loaded, plan.len());
        }
        stats.reader = Some(reader);
        Ok(())
    })?;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn automatic_pinned_reader_is_limited_to_packed_target_weights() {
        for packed in [false, true] {
            for target in [false, true] {
                for flag in [None, Some("auto")] {
                    let mode = Mode::select(flag, packed, target).unwrap();
                    assert_eq!(
                        mode,
                        if packed && target {
                            Mode::Auto
                        } else {
                            Mode::Original
                        }
                    );
                }
                for (v, m) in [
                    ("original", Mode::Original),
                    ("ordered", Mode::Ordered),
                    ("parallel", Mode::Parallel),
                ] {
                    assert_eq!(Mode::select(Some(v), packed, target).unwrap(), m);
                }
                assert_eq!(Mode::select(Some("pinned"), packed, target).is_ok(), packed);
                assert!(Mode::select(Some("other"), packed, target).is_err());
            }
        }
    }
    #[test]
    fn staging_is_bounded_and_obeys_memory_headroom() {
        let block = 217_004_032 + 2 * (2 * 5376 + 2 * 128) + 64;
        let room = 4usize << 30;
        for (bytes, limit) in [
            (None, 0),
            (Some(room), 0),
            (Some(room + block), 1),
            (Some(room + block * 2), 2),
        ] {
            assert_eq!(Mode::Parallel.lanes(bytes, block, 50), limit);
            assert_eq!(Mode::Pinned.lanes(bytes, block, 50), limit);
            assert_eq!(Mode::Auto.lanes(bytes, block, 50), limit);
            assert_eq!(Mode::Ordered.lanes(bytes, block, 50), limit.min(1));
            assert_eq!(Mode::Parallel.lanes(bytes, block, 1), limit.min(1));
            assert_eq!(Mode::Original.lanes(bytes, block, 50), 0);
            assert_eq!(Mode::Parallel.lanes(bytes, block, 0), 0);
        }
    }
    fn layout(i: usize) -> Layout {
        Layout::build(vec![
            ("codes".into(), i * 12 + 7, 5),
            ("norm".into(), i * 12, 2),
            ("rel".into(), i * 12 + 2, 3),
        ])
        .unwrap()
    }
    #[test]
    fn ordered_and_parallel_recycle_only_file_misses() -> Result<()> {
        for lanes in [1, 2] {
            let mut cache = TierCache::new(8 * 10, 10);
            cache.ensure(2, 10, || vec![2], |_| 2)?;
            cache.prefetch(3, || vec![3]);
            let plan = preload::candidates(&cache, 10, 10)?;
            let layouts = plan
                .iter()
                .filter(|(_, f)| *f)
                .map(|&(i, _)| (i, layout(i)))
                .collect();
            let source: Vec<_> = (0..120u8).collect();
            let mut order = Vec::new();
            let files = vec![Cursor::new(&source); lanes];
            let stats = stream(
                &mut cache,
                10,
                &plan,
                &layouts,
                files,
                |i, data, layout| {
                    order.push(i);
                    let data = data.unwrap();
                    if let Some(l) = layout {
                        let start = i * 12;
                        assert_eq!(l.get(data, "norm"), &source[start..start + 2]);
                        assert_eq!(l.get(data, "rel"), &source[start + 2..start + 5]);
                        assert_eq!(l.get(data, "codes"), &source[start + 7..start + 12]);
                    } else {
                        assert_eq!(i, 3);
                        assert_eq!(data, &[3]);
                    }
                    i
                },
                |_, t| assert_eq!(t, 7),
            )?;
            assert_eq!(order, [0, 1, 3, 4, 5, 6, 7]);
            let r = stats.reader.unwrap();
            assert_eq!(
                (r.bytes, r.seeks, r.allocations, r.reused),
                (60, 12, lanes, (6 - lanes) * 10)
            );
            assert_eq!(
                (
                    cache.host_used(),
                    cache.vram_used(),
                    cache.stats().host_hits,
                    cache.stats().demotions
                ),
                (0, 80, 1, 0)
            );
            assert!(preload::candidates(&cache, 10, 10)?.is_empty());
        }
        Ok(())
    }
    #[test]
    fn truncated_read_joins_both_lanes_without_uploading_partial_data() -> Result<()> {
        for short in [0, 1] {
            let mut cache = TierCache::new(100, 0);
            let plan = preload::candidates(&cache, 10, 10)?;
            let layouts = (0..10).map(|i| (i, layout(i))).collect();
            let mut files = vec![Cursor::new(vec![0; 120]); 2];
            files[short] = Cursor::new(vec![0; 4]);
            assert!(stream(
                &mut cache,
                10,
                &plan,
                &layouts,
                files,
                |i, _, _| i,
                |_, _| {}
            )
            .is_err());
            assert_eq!(cache.vram_used(), short * 10);
        }
        assert!(Layout::build(vec![("x".into(), 1, 2), ("y".into(), 2, 3)]).is_err());
        assert!(Layout::build(vec![("x".into(), 0, 1), ("x".into(), 1, 1)]).is_err());
        Ok(())
    }
    #[test]
    #[ignore = "requires TELA_IMAGE_DIT, only file reads and byte comparisons"]
    fn real_dit_file_parity() -> Result<()> {
        let path = std::env::var_os("TELA_IMAGE_DIT").ok_or("set TELA_IMAGE_DIT")?;
        let dit = MappedSafeTensors::open(&path)?;
        let w4 = dit.has("blocks.0.attn.qkv_proj.weight_codebook");
        let mut file = File::open(&path)?;
        let mut buf = Vec::new();
        let mut stats = ReaderStats::default();
        for i in [0, 1, 2, 9, 10, 49] {
            let l = Layout::block(&dit, i, w4, w4)?;
            buf.resize(l.size, 0);
            l.read(&mut file, &mut buf, &mut stats)?;
            for key in l.slots.keys() {
                let data = l.get(&buf, key);
                assert!(dit.bytes(key)? == data, "different bytes for {key}");
                if let Ok(expected) = dit.f32_any(key) {
                    let actual = dit.f32_from_bytes(key, data)?;
                    assert!(expected
                        .iter()
                        .zip(&actual)
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                    assert!(dit.f32_from_bytes(key, &data[1..]).is_err());
                }
            }
            eprintln!(
                "DiT preload block={i} bytes={} spans={} tensors={} parity=true",
                l.size,
                l.spans.len(),
                l.slots.len()
            );
        }
        Ok(())
    }
}
