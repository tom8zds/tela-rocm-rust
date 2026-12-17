//! One-block lookahead on the existing file reader during the cold DiT preload.
//! Only bytes cross threads. Device allocation and upload stay on the render thread.
use std::time::{Duration, Instant};
use tela_hip::tier_cache::TierCache;

use super::{dit_stream, session, weight_bytes, MappedSafeTensors, SPECS};
use std::{
    cell::Cell,
    io::{Read, Seek, SeekFrom},
    path::Path,
    sync::mpsc,
};

/// The sampling loop uses the same four-weight host layout regardless of
/// the selected preload reader. Only the render thread can submit a miss.
pub(super) struct Source {
    pending: Cell<Option<usize>>,
    requests: mpsc::Sender<usize>,
    results: mpsc::Receiver<(usize, std::io::Result<Vec<u8>>)>,
    worker: std::thread::JoinHandle<()>,
}
impl Source {
    pub fn open(
        path: &Path,
        dit: &MappedSafeTensors,
        count: usize,
        w4: bool,
        bytes: usize,
    ) -> session::Result<Self> {
        let mut spans = Vec::with_capacity(count * SPECS.len());
        for i in 0..count {
            let mut total = 0;
            for (name, n, k) in SPECS {
                let name = format!("blocks.{i}.{name}.weight");
                let (offset, len) = dit.raw_range(&name)?;
                if len != weight_bytes(n, k, w4) {
                    return Err(format!("incorrect block length for {name}").into());
                }
                spans.push((offset as u64, len));
                total += len;
            }
            if total != bytes {
                return Err("inconsistent DiT block size".into());
            }
        }
        let mut file = std::fs::File::open(path)?;
        let (requests, take) = mpsc::channel::<usize>();
        let (send, results) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            for i in take {
                let read = (|| -> std::io::Result<Vec<u8>> {
                    let mut data = vec![0u8; bytes];
                    let mut at = 0;
                    for &(offset, len) in &spans[i * SPECS.len()..(i + 1) * SPECS.len()] {
                        file.seek(SeekFrom::Start(offset))?;
                        file.read_exact(&mut data[at..at + len])?;
                        at += len;
                    }
                    Ok(data)
                })();
                if send.send((i, read)).is_err() {
                    break;
                }
            }
        });
        Ok(Self {
            pending: Cell::new(None),
            requests,
            results,
            worker,
        })
    }
    pub fn queue(&self, key: usize) -> bool {
        if self.pending.get().is_some() || self.requests.send(key).is_err() {
            return false;
        }
        self.pending.set(Some(key));
        true
    }
    pub fn read(&self, key: usize) -> Vec<u8> {
        if self.pending.take() != Some(key) {
            self.requests.send(key).expect("DiT reader exited");
        }
        loop {
            let (i, data) = self.results.recv().expect("DiT read-ahead stopped");
            if i == key {
                return data.expect("read DiT weight block");
            }
        }
    }
    pub fn finish(self) -> session::Result<()> {
        drop(self.requests);
        self.worker
            .join()
            .map_err(|_| "DiT read-ahead thread panicked".into())
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load<V>(
    cache: &mut TierCache<usize, V>,
    count: usize,
    charge: usize,
    path: &Path,
    mode: dit_stream::Mode,
    source: &Source,
    overlap: bool,
    layout: impl Fn(usize) -> session::Result<dit_stream::Layout>,
    mut upload: impl FnMut(usize, Option<&[u8]>, Option<&dit_stream::Layout>) -> V,
    mut progress: impl FnMut(usize, usize),
) -> session::Result<Stats> {
    let streamed = dit_stream::run(
        cache,
        count,
        charge,
        path,
        mode,
        layout,
        &mut upload,
        &mut progress,
    )?;
    let stats = match streamed {
        Some(s) => s,
        None => run(
            cache,
            count,
            charge,
            |i| source.read(i),
            |i, bytes| upload(i, bytes, None),
            |i| overlap && source.queue(i),
            progress,
        )?,
    };
    debug_assert!(source.pending.get().is_none());
    Ok(stats)
}

#[derive(Default)]
pub(super) struct Stats {
    pub loaded: usize,
    pub queued: usize,
    pub wait: Duration,
    pub upload: Duration,
    pub reader: Option<super::dit_stream::ReaderStats>,
}

pub(super) fn candidates<V>(
    cache: &TierCache<usize, V>,
    count: usize,
    bytes: usize,
) -> Result<Vec<(usize, bool)>, String> {
    if bytes == 0 {
        return Err("empty preload block".into());
    }
    let slots = cache.vram_budget().saturating_sub(cache.vram_used()) / bytes;
    Ok((0..count)
        .filter(|i| !cache.is_resident(i))
        .take(slots)
        .map(|i| (i, !cache.has_host_copy(&i)))
        .collect())
}

// Before sampling, all blocks have the same admission charge and the preload
// stops at the first block that would require eviction. Hence the next source
// miss is known in advance, even when RAM and VRAM hits are interleaved.
pub(super) fn run<V>(
    cache: &mut TierCache<usize, V>,
    count: usize,
    bytes: usize,
    mut read: impl FnMut(usize) -> Vec<u8>,
    mut upload: impl FnMut(usize, Option<&[u8]>) -> V,
    mut queue: impl FnMut(usize) -> bool,
    mut progress: impl FnMut(usize, usize),
) -> Result<Stats, String> {
    let plan = candidates(cache, count, bytes)?;
    let mut stats = Stats::default();
    let mut misses = plan
        .iter()
        .filter(|(_, file)| *file)
        .map(|&(i, _)| i)
        .peekable();
    let mut pending = None;
    progress(0, plan.len());
    for &(i, file) in &plan {
        if file {
            debug_assert_eq!(misses.peek(), Some(&i));
            misses.next();
            pending = None;
        }
        cache.ensure(
            i,
            bytes,
            || {
                let start = Instant::now();
                let data = read(i);
                stats.wait += start.elapsed();
                data
            },
            |host| {
                // The current bytes are now available and the reader is idle.
                // Queue just one future file miss before launching the upload.
                if pending.is_none() {
                    if let Some(&next) = misses.peek() {
                        if queue(next) {
                            pending = Some(next);
                            stats.queued += 1;
                        }
                    }
                }
                let start = Instant::now();
                let dev = upload(i, host);
                stats.upload += start.elapsed();
                dev
            },
        )?;
        stats.loaded += 1;
        progress(stats.loaded, plan.len());
    }
    debug_assert!(pending.is_none());
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    #[test]
    fn lookahead_obeys_both_tiers_and_stops_at_capacity() {
        for overlap in [false, true] {
            let mut c = TierCache::new(5 * 8, 16);
            c.ensure(1, 8, || vec![1], |_| 1).unwrap();
            for key in [0, 3] {
                c.prefetch(key, || vec![key as u8]);
            }
            let pending = Cell::new(None);
            let events = RefCell::new(Vec::new());
            let stats = run(
                &mut c,
                7,
                8,
                |i| {
                    assert_eq!(pending.take(), overlap.then_some(i));
                    events.borrow_mut().push(('r', i));
                    vec![i as u8]
                },
                |i, data| {
                    assert_eq!(data.unwrap(), &[i as u8]);
                    events.borrow_mut().push(('u', i));
                    i
                },
                |i| {
                    if overlap {
                        assert!(pending.replace(Some(i)).is_none());
                        events.borrow_mut().push(('q', i));
                    }
                    overlap
                },
                |_, target| assert_eq!(target, 4),
            )
            .unwrap();
            assert_eq!(
                (stats.loaded, stats.queued),
                (4, if overlap { 2 } else { 0 })
            );
            assert_eq!(pending.get(), None);
            assert_eq!(c.stats().source_loads, 3);
            assert_eq!(c.stats().host_hits, 2);
            assert_eq!(c.stats().demotions, 0);
            assert_eq!(c.vram_used(), 40);
            let mut expected = vec![
                ('q', 2),
                ('u', 0),
                ('r', 2),
                ('q', 4),
                ('u', 2),
                ('u', 3),
                ('r', 4),
                ('u', 4),
            ];
            expected.retain(|&(k, _)| overlap || k != 'q');
            assert_eq!(events.into_inner(), expected);
            let warm = run(
                &mut c,
                7,
                8,
                |_| unreachable!(),
                |_, _| unreachable!(),
                |_| unreachable!(),
                |n, t| assert_eq!((n, t), (0, 0)),
            )
            .unwrap();
            assert_eq!(warm.loaded, 0);
        }
    }

    #[test]
    fn cold_reads_once_and_never_prefetches_beyond_last_block() {
        let mut c = TierCache::new(100, 0);
        let pending = Cell::new(None);
        let stats = run(
            &mut c,
            50,
            2,
            |i| {
                assert_eq!(pending.take(), (i != 0).then_some(i));
                vec![i as u8]
            },
            |i, _| i,
            |i| {
                assert!(pending.replace(Some(i)).is_none());
                true
            },
            |_, t| assert_eq!(t, 50),
        )
        .unwrap();
        assert_eq!(
            (stats.loaded, stats.queued, c.stats().source_loads),
            (50, 49, 50)
        );
        assert_eq!(pending.get(), None);
    }
}

#[cfg(test)]
mod probe {
    use super::*;
    use dit_stream::Mode;
    use serde_json::json;
    use tela_hip::{measure, DeviceScratch};

    #[test]
    #[ignore = "requires an idle GPU, TELA_IMAGE_DIT W4A8 and sufficient free VRAM"]
    fn tpes_real_preload() -> session::Result<()> {
        let path = std::path::PathBuf::from(
            std::env::var_os("TELA_IMAGE_DIT").ok_or("set TELA_IMAGE_DIT")?,
        );
        let dit = MappedSafeTensors::open(&path)?;
        if !dit.has("blocks.0.attn.qkv_proj.weight_codebook") {
            return Err("expected image W4A8 checkpoint".into());
        }
        let count = std::env::var("TPES_PRELOAD_BLOCKS")
            .unwrap_or_else(|_| "48".into())
            .parse::<usize>()?;
        if !(1..=50).contains(&count) {
            return Err("TPES_PRELOAD_BLOCKS expects 1..50".into());
        }
        let mode = Mode::resolve(true)?;
        let charge = super::super::block_payload(true);
        let source_bytes = SPECS
            .iter()
            .map(|&(_, n, k)| weight_bytes(n, k, true))
            .sum::<usize>();
        tela_hip::select_device(0)?;
        let free = tela_hip::vram_info().0 as usize;
        if free < count * charge + (3usize << 30) {
            return Err("not enough free VRAM for preload probe".into());
        }
        let scratch = DeviceScratch::new();
        let mut cache = TierCache::new(count * charge, 0);
        let reader = Source::open(&path, &dit, count, true, source_bytes)?;
        let scope = measure::Scope::start();
        let start = Instant::now();
        let stats = load(
            &mut cache,
            count,
            charge,
            &path,
            mode,
            &reader,
            false,
            |i| dit_stream::Layout::block(&dit, i, true, true),
            |i, bytes, layout| {
                super::super::upload_from(&dit, i, bytes, layout, true, true, &scratch)
            },
            |_, _| {},
        )?;
        tela_hip::try_device_wait()?;
        let elapsed = start.elapsed();
        let t = scope.snapshot();
        reader.finish()?;
        let r = stats.reader.as_ref();
        let expected = match mode {
            Mode::Original => 0,
            Mode::Ordered => 1,
            Mode::Parallel | Mode::Pinned | Mode::Auto => 2,
        };
        if r.map_or(0, |x| x.lanes) != expected
            || cache.stats().source_loads != count as u64
            || cache.stats().host_hits != 0
            || stats.loaded != count
            || !(0..count).all(|i| cache.is_resident(&i))
        {
            return Err("reader fallback or mismatched preload".into());
        }
        if matches!(mode, Mode::Pinned | Mode::Auto) {
            assert!(r.is_some_and(|v| v.pinned));
            assert_eq!(t.pinned_stage, Duration::ZERO);
        }
        let actual_block = charge + 2 * (2 * 5376 + 2 * 128) + 16 * 4;
        assert_eq!(t.h2d, (actual_block * count) as u64);
        assert_eq!(t.d2h, 0);
        let ms = |d: Duration| d.as_secs_f64() * 1000.;
        eprintln!(
            "TPES_PRELOAD_STAGE {}",
            json!({"mode":format!("{mode:?}").to_ascii_lowercase(),"cache_mode":"CX","blocks":count,
            "wall_ms":ms(elapsed),"source_wait_ms":ms(stats.wait),"build_upload_ms":ms(stats.upload),
            "slot_alloc_ms":r.map(|x|ms(x.resize)),"hip_malloc_ms":ms(t.device_alloc),"pinned_alloc_ms":ms(t.pinned_alloc),"pinned_stage_ms":ms(t.pinned_stage),"hip_memcpy_ms":ms(t.copy_h2d),
            "projection_bytes":count*source_bytes,"h2d_bytes":t.h2d,"file_read_bytes":r.map_or(count*source_bytes,|x|x.bytes),
            "seeks":r.map_or(count*4,|x|x.seeks),"allocations":r.map_or(count,|x|x.allocations),"producer_ms":r.map(|x|ms(x.read)),
            "projection_mib_s":(count*source_bytes) as f64/1048576./elapsed.as_secs_f64()})
        );
        Ok(())
    }
}
