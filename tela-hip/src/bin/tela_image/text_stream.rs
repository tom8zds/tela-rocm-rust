//! Stream the seven INT8 projections of each Qwen layer. Device work stays on
//! the render thread. File order is independent of model and cache slot order.
use super::{
    ram::{HostCache, Projection},
    session::Result,
    Meter,
};
use std::{
    collections::HashMap,
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::Path,
    sync::{mpsc, Arc},
    time::{Duration, Instant},
};
use tela_core::{reference::VisionPrompt, MappedSafeTensors};

use tela_hip::edit_gpu::qwen_weights::{ranges, Ranges};
type Cached = HashMap<(usize, usize), Projection>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Original,
    Reuse,
    Ordered,
    Parallel,
}
impl Mode {
    pub fn resolve() -> Result<Self> {
        let raw = std::env::var_os("TELA_QWEN_READ");
        let value = raw
            .as_deref()
            .map(|v| v.to_str().ok_or("invalid TELA_QWEN_READ"))
            .transpose()?;
        Self::parse(
            value,
            cfg!(windows) && env!("TELA_COMPILED_ARCH") == "gfx1100",
        )
    }
    fn parse(value: Option<&str>, target: bool) -> Result<Self> {
        match value {
            None | Some("auto") => Ok(if target {
                Self::Parallel
            } else {
                Self::Original
            }),
            Some("original") => Ok(Self::Original),
            Some("reuse") => Ok(Self::Reuse),
            Some("ordered") => Ok(Self::Ordered),
            Some("parallel") => Ok(Self::Parallel),
            _ => Err("TELA_QWEN_READ expects auto, original, reuse, ordered or parallel".into()),
        }
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub(super) struct Stats {
    pub last_mode: Option<Mode>,
    pub read: Duration,
    pub reused: u64,
    pub seeks: u64,
    pub allocations: u64,
}

struct Layer {
    data: Vec<Projection>,
    file_bytes: u64,
}

fn produce(
    mut file: impl Read + Seek,
    mode: Mode,
    mut cached: Cached,
    layers: Vec<(usize, Ranges)>,
    ready: mpsc::SyncSender<Layer>,
    recycle: mpsc::Receiver<Vec<Projection>>,
) -> io::Result<Stats> {
    let mut stats = Stats::default();
    let mut position = None;
    for (i, ranges) in layers {
        // The GPU consumer returns its previous references before waiting for
        // the next layer. At most two working sets exist outside HostCache.
        let mut data = if i >= 2 && mode != Mode::Original {
            let Ok(old) = recycle.recv() else { break };
            old
        } else {
            (0..7).map(|_| Arc::default()).collect()
        };
        let mut order = [0, 1, 2, 3, 4, 5, 6];
        if matches!(mode, Mode::Ordered | Mode::Parallel) {
            order.sort_unstable_by_key(|&t| ranges[t].0);
        }
        let mut file_bytes = 0;
        let start = Instant::now();
        for slot in order {
            if let Some(hit) = cached.remove(&(i, slot)) {
                data[slot] = hit;
                continue;
            }
            let (offset, len) = ranges[slot];
            // The cache may own any subset of the layer, including just one
            // large MLP matrix. Never copy or overwrite a retained projection.
            let buf = &mut data[slot];
            if buf.len() != len || Arc::get_mut(buf).is_none() {
                *buf = Arc::new(vec![0; len]);
                stats.allocations += 1;
            } else {
                stats.reused += len as u64;
            }
            if matches!(mode, Mode::Original | Mode::Reuse) || position != Some(offset) {
                file.seek(SeekFrom::Start(offset as u64))?;
                stats.seeks += 1;
            }
            file.read_exact(bytemuck::cast_slice_mut(
                Arc::get_mut(buf).unwrap().as_mut_slice(),
            ))?;
            position = offset.checked_add(len);
            file_bytes += len as u64;
        }
        stats.read += start.elapsed();
        if ready.send(Layer { data, file_bytes }).is_err() {
            break;
        }
    }
    Ok(stats)
}

fn stream<T, F: Read + Seek + Send + 'static>(
    mut open: impl FnMut() -> io::Result<F>,
    mode: Mode,
    ranges: Vec<Ranges>,
    ram: &mut HostCache,
    dit_used: usize,
    consume: impl FnOnce(
        &mut dyn FnMut(usize) -> std::result::Result<Vec<Projection>, String>,
    ) -> std::result::Result<T, String>,
) -> Result<T> {
    let count = ranges.len();
    // Separate file handles are necessary for independent file positions.
    // With two readers each owns a single alternating slot (even or odd).
    // A returned buffer is the only permit to read its next layer.
    let lanes = if mode == Mode::Parallel && count > 1 {
        2
    } else {
        1
    };
    let files = (0..lanes).map(|_| open()).collect::<io::Result<Vec<_>>>()?;
    let mut hits = vec![Cached::new(); lanes];
    for (key, data) in ram.snapshot() {
        hits[key.0 % lanes].insert(key, data);
    }
    let mut streams = Vec::new();
    let mut workers = Vec::new();
    for (lane, (file, cached)) in files.into_iter().zip(hits).enumerate() {
        let (tx, rx) = mpsc::sync_channel(1);
        let (give, take) = mpsc::channel();
        let layers = ranges
            .iter()
            .copied()
            .enumerate()
            .skip(lane)
            .step_by(lanes)
            .collect();
        streams.push((rx, give));
        workers.push(std::thread::spawn(move || {
            produce(file, mode, cached, layers, tx, take)
        }));
    }
    let mut meter = Meter::new("Text layers");
    let mut bytes = 0;
    meter.update(0, count, 0);
    let mut previous = None;
    let mut expected = 0;
    let result = consume(&mut |i| {
        if i != expected || i >= count {
            return Err("unexpected Qwen layer index".into());
        }
        expected += 1;
        if i > 0 {
            meter.update(i, count, bytes);
        }
        if let Some(data) = previous.take() {
            let _ = streams[(i - 1) % lanes].1.send(data);
        }
        let wait = Instant::now();
        let Layer { data, file_bytes } = streams[i % lanes]
            .0
            .recv()
            .map_err(|_| format!("text prefetch stopped at layer {i}"))?;
        ram.projection_wait += wait.elapsed();
        bytes += data.iter().map(|p| p.len()).sum::<usize>();
        if i % 4 == 0 {
            ram.refresh(dit_used);
        }
        ram.admit_prefetched(i, &data, dit_used, file_bytes);
        if mode != Mode::Original && i + 2 < count {
            previous = Some(data.clone());
        }
        Ok(data)
    });
    // A failed GPU call may leave either a send or a receive pending.
    drop((streams, previous));
    // Join all workers even if a different lane failed first.
    let completed: Vec<_> = workers.into_iter().map(|w| w.join()).collect();
    let mut stats = Stats::default();
    for task in completed {
        let part = task.map_err(|_| "text prefetch thread panicked")??;
        stats.read += part.read;
        stats.reused += part.reused;
        stats.allocations += part.allocations;
        stats.seeks += part.seeks;
    }
    let result = result?;
    if expected != count {
        return Err("incomplete Qwen layer stream".into());
    }
    ram.text_io.last_mode = Some(mode);
    ram.text_io.read += stats.read;
    ram.text_io.reused += stats.reused;
    ram.text_io.seeks += stats.seeks;
    ram.text_io.allocations += stats.allocations;
    meter.update(count, count, bytes);
    super::log(format!(
        "Qwen reader mode={mode:?} producer_us={} seeks={} allocations={} recycled_bytes={}",
        stats.read.as_micros(),
        stats.seeks,
        stats.allocations,
        stats.reused
    ));
    Ok(result)
}

pub(super) fn encode(
    path: &Path,
    dit: &MappedSafeTensors,
    layers: usize,
    prompt: &VisionPrompt,
    ram: &mut HostCache,
    dit_used: usize,
    mode: Mode,
) -> Result<Vec<f32>> {
    encode_with_lora(path, dit, layers, prompt, ram, dit_used, mode, None)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_with_lora(
    path: &Path,
    dit: &MappedSafeTensors,
    layers: usize,
    prompt: &VisionPrompt,
    ram: &mut HostCache,
    dit_used: usize,
    mode: Mode,
    adapter: Option<&tela_hip::video_lora::Adapter>,
) -> Result<Vec<f32>> {
    let te = tela_hip::measure::timed(|c| &mut c.text, || super::open_model("Text encoder", path))?;
    let embeds = tela_hip::measure::timed(
        |c| &mut c.text,
        || super::gather_embeddings(&te, "model.embed_tokens.weight", &prompt.ids, 5120),
    )?;
    tela_hip::vram_mark("before text tower");
    super::log("HIP conditioning: INT8 Qwen + BF16 refiner");
    let start = Instant::now();
    let (read, hits) = (ram.read_bytes, ram.hits);
    let text = stream(
        || File::open(path),
        mode,
        ranges(&te, layers)?,
        ram,
        dit_used,
        |read_layer| {
            tela_hip::edit_gpu::encode_with_video_lora(
                &embeds, prompt, &te, dit, layers, read_layer, adapter,
            )
        },
    )?;
    super::log(format!("GPU conditioning ({layers} layers + refiner) in {:?}  projection_ram_hit_bytes={} file_read_bytes={}",start.elapsed(),ram.hits-hits,ram.read_bytes-read));
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn fixture(count: usize) -> (Vec<u8>, Vec<Ranges>) {
        let mut source = Vec::new();
        let mut spans = vec![[(0, 0); 7]; count];
        for (i, layer) in spans.iter_mut().enumerate() {
            for t in [6, 4, 5, 1, 3, 0, 2] {
                let len = (t + 1) * 5;
                layer[t] = (source.len(), len);
                source.extend(std::iter::repeat_n((7 * i + t) as u8, len));
            }
        }
        (source, spans)
    }
    fn ram() -> HostCache {
        HostCache::from_args(&["--ram-budget".into(), "0".into()], false).unwrap()
    }
    fn check(i: usize, data: &[Projection]) {
        for (t, p) in data.iter().enumerate() {
            assert_eq!(p.as_slice(), vec![(i * 7 + t) as i8; (t + 1) * 5]);
        }
    }
    #[test]
    fn target_reader_defaults_and_overrides() {
        for raw in [None, Some("auto")] {
            assert_eq!(Mode::parse(raw, true).unwrap(), Mode::Parallel);
            assert_eq!(Mode::parse(raw, false).unwrap(), Mode::Original);
        }
        for target in [true, false] {
            for (name, mode) in [
                ("original", Mode::Original),
                ("ordered", Mode::Ordered),
                ("parallel", Mode::Parallel),
                ("reuse", Mode::Reuse),
            ] {
                assert_eq!(Mode::parse(Some(name), target).unwrap(), mode);
            }
            assert!(Mode::parse(Some("invalid"), target).is_err());
        }
    }
    #[test]
    fn file_order_and_recycle_counts() -> Result<()> {
        for count in [0, 1, 2, 3, 50] {
            for mode in [Mode::Original, Mode::Reuse, Mode::Ordered, Mode::Parallel] {
                let mut host = ram();
                let (bytes, ranges) = fixture(count);
                let n = bytes.len() as u64;
                stream(
                    || Ok(Cursor::new(bytes.clone())),
                    mode,
                    ranges,
                    &mut host,
                    0,
                    |get| {
                        for i in 0..count {
                            check(i, &get(i)?);
                        }
                        Ok(())
                    },
                )?;
                assert_eq!((host.read_bytes, host.hits), (n, 0));
                let alloc = if mode == Mode::Original {
                    count
                } else {
                    count.min(2)
                };
                assert_eq!(host.text_io.allocations, 7 * alloc as u64);
                assert_eq!(host.text_io.reused, n - 140 * alloc as u64);
                assert_eq!(
                    host.text_io.seeks,
                    if mode == Mode::Parallel {
                        count as u64
                    } else if mode == Mode::Ordered {
                        u64::from(count > 0)
                    } else {
                        7 * count as u64
                    }
                );
            }
        }
        Ok(())
    }
    #[test]
    fn lexical_layer_order_and_discontinuous_offsets() -> Result<()> {
        let (bytes, spans) = fixture(50);
        let mut physical = (0..50usize).collect::<Vec<_>>();
        physical.sort_by_key(usize::to_string);
        let mut payload = vec![0xff; 17];
        let mut ranges = spans.clone();
        for i in physical {
            let base = payload.len();
            payload.extend_from_slice(&bytes[i * 140..(i + 1) * 140]);
            for range in &mut ranges[i] {
                range.0 = base + (range.0 - i * 140);
            }
        }
        assert_eq!(ranges[10][6].0, 17 + 2 * 140);
        let mut host = ram();
        stream(
            || Ok(Cursor::new(payload.clone())),
            Mode::Ordered,
            ranges,
            &mut host,
            0,
            |get| {
                for i in 0..50 {
                    check(i, &get(i)?);
                }
                Ok(())
            },
        )?;
        assert_eq!(host.text_io.seeks, 9);
        assert_eq!(host.read_bytes, 7000);
        Ok(())
    }

    #[test]
    fn parallel_reads_both_partial_cache_tiers() -> Result<()> {
        let (data, ranges) = fixture(7);
        let mut host = HostCache::from_args(&["--ram-budget".into(), "1mb".into()], false)?;
        for i in [0, 1, 4, 5] {
            let part = Arc::new(vec![(i * 7) as i8; 5]);
            host.admit_prefetched(i, &[part], 0, 5);
        }
        let prior = host.read_bytes;
        stream(
            || Ok(Cursor::new(data.clone())),
            Mode::Parallel,
            ranges,
            &mut host,
            0,
            |get| {
                for i in 0..7 {
                    check(i, &get(i)?);
                }
                Ok(())
            },
        )?;
        assert_eq!(host.hits, 20);
        assert_eq!(host.read_bytes - prior, 960);
        Ok(())
    }
    #[test]
    fn recycled_buffers_never_overwrite_partial_hits() -> Result<()> {
        let (bytes, ranges) = fixture(4);
        let partial = Arc::new(vec![77; 10]);
        let stale = Arc::new(vec![88; 25]);
        let cached = HashMap::from([((0, 1), partial.clone()), ((1, 4), stale.clone())]);
        let (ready, rx) = mpsc::sync_channel(1);
        let (tx, take) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            produce(
                Cursor::new(bytes),
                Mode::Ordered,
                cached,
                ranges.into_iter().enumerate().collect(),
                ready,
                take,
            )
        });
        let mut retained = None;
        for i in 0..4 {
            let layer = rx.recv()?;
            match i {
                0 => {
                    assert!(Arc::ptr_eq(&partial, &layer.data[1]));
                    assert_eq!(layer.file_bytes, 130);
                    retained = Some(layer.data[0].clone());
                }
                1 => {
                    assert!(Arc::ptr_eq(&stale, &layer.data[4]));
                    assert_eq!(layer.file_bytes, 115);
                }
                _ => {
                    check(i, &layer.data);
                    assert_eq!(layer.file_bytes, 140);
                }
            }
            if i < 2 {
                tx.send(layer.data)?;
            }
        }
        let stats = worker.join().unwrap()?;
        assert_eq!(stats.reused, 280 - 10 - 25 - 5);
        assert_eq!((partial[0], stale[0], retained.unwrap()[0]), (77, 88, 0));
        Ok(())
    }
    #[test]
    fn short_read_and_consumer_exit_unblock_both_queues() {
        for mode in [Mode::Original, Mode::Reuse, Mode::Ordered, Mode::Parallel] {
            for failed_after in [0, 1, 2, 4] {
                let (bytes, ranges) = fixture(6);
                let err = stream(
                    || Ok(Cursor::new(bytes.clone())),
                    mode,
                    ranges,
                    &mut ram(),
                    0,
                    |get| {
                        for i in 0..failed_after {
                            check(i, &get(i)?);
                        }
                        Err::<(), _>("stopped".into())
                    },
                )
                .unwrap_err();
                assert_eq!(err.to_string(), "stopped");
            }
            let (mut bytes, ranges) = fixture(4);
            bytes.pop();
            let err = stream(
                || Ok(Cursor::new(bytes.clone())),
                mode,
                ranges,
                &mut ram(),
                0,
                |get| {
                    for i in 0..4 {
                        check(i, &get(i)?);
                    }
                    Ok(())
                },
            )
            .unwrap_err();
            assert_eq!(
                err.downcast_ref::<io::Error>().unwrap().kind(),
                io::ErrorKind::UnexpectedEof
            );
        }
    }

    #[test]
    #[ignore = "requires an idle gfx1100 and official H3 image, Qwen INT8 and tokenizer files"]
    fn qwen_read_comparison() -> Result<()> {
        compare_modes([Mode::Original, Mode::Reuse, Mode::Ordered, Mode::Original])
    }

    #[test]
    #[ignore = "requires an idle gfx1100 and official Qwen INT8 with image weights"]
    fn qwen_parallel_comparison() -> Result<()> {
        compare_modes([Mode::Ordered, Mode::Parallel, Mode::Parallel, Mode::Ordered])
    }

    fn compare_modes(modes: [Mode; 4]) -> Result<()> {
        use sha2::{Digest, Sha256};
        let args = ["--ram-budget".to_string(), "2gb".to_string()];
        let mut session = super::super::Session::open(true, &args)?;
        let mut prompt = VisionPrompt::default();
        if let Some(file) = std::env::var_os("TELA_QWEN_TEST_REF") {
            let image = std::fs::read(file)?;
            prompt = super::super::edit::prepare(
                &mut session,
                super::super::edit::ReferenceSize::Edge(320),
                None,
                &[image],
                "A green velvet sofa in a sunny room",
                tela_core::noise::Noise::Gaussian(12345),
                50,
            )?
            .0;
        } else {
            let token = session.tokenizer.encode("hello");
            prompt.text(&[token[0]; 115]);
        }
        // Same real GPU inference, fresh host payload cache each time. Retain
        // only the digest of the earlier condition, not its embedding values.
        let mut baseline = None;
        for mode in modes {
            let mut host = HostCache::from_args(&args, true)?;
            let start = Instant::now();
            let text = encode(
                &session.te_path,
                &session.dit,
                50,
                &prompt,
                &mut host,
                0,
                mode,
            )?;
            let ms = start.elapsed().as_millis();
            assert!(text.iter().all(|v| v.is_finite()));
            assert_eq!(text.len(), prompt.ids.len() * 5376);
            assert_eq!(host.read_bytes, 24_379_392_000);
            let hash = Sha256::digest(bytemuck::cast_slice(&text));
            eprintln!("qwen_read mode={mode:?} rows={} total_ms={ms} wait_ms={} file_bytes={} io={:?} sha256={hash:x}", prompt.ids.len(),host.projection_wait.as_millis(),host.read_bytes,host.text_io);
            assert_eq!(
                *baseline.get_or_insert(hash),
                hash,
                "text condition changed for {mode:?}"
            );
        }
        Ok(())
    }
}
