//! Bounded, ordered host reads of grouped video INT4 blocks. File workers
//! borrow byte slices only. HIP allocation and uploads stay on the render thread.
use crate::{
    video_block::VideoBlock, video_execution::VideoExecution, video_lora::Adapter, PinnedBuffer,
};
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    ops::Range,
    path::Path,
    sync::mpsc,
    time::{Duration, Instant},
};
use tela_core::{
    video::{VideoDit, BLOCKS},
    MappedSafeTensors,
};
type Result<T> = std::result::Result<T, String>;

struct Layout {
    offsets: HashMap<String, Range<usize>>,
    spans: Vec<(u64, Range<usize>)>,
    len: usize,
}
pub(crate) struct Staged<'a> {
    layout: &'a Layout,
    bytes: &'a [u8],
    branch: &'a [u8],
}
impl Staged<'_> {
    pub fn get(&self, name: &str) -> Result<&[u8]> {
        let range = self
            .layout
            .offsets
            .get(name)
            .ok_or_else(|| format!("missing staged tensor {name}"))?;
        self.bytes
            .get(range.clone())
            .ok_or_else(|| "short video preload slot".into())
    }
}
impl Layout {
    fn build(mut fields: Vec<(String, usize, usize)>) -> Result<Self> {
        fields.sort_by_key(|f| f.1);
        let mut l = Self {
            offsets: HashMap::new(),
            spans: Vec::new(),
            len: 0,
        };
        let mut end = None;
        for (key, off, len) in fields {
            if len == 0 || end.is_some_and(|n| off < n) {
                return Err("invalid video weight ranges".into());
            }
            let stop = l
                .len
                .checked_add(len)
                .ok_or("video preload size overflow")?;
            let range = l.len..stop;
            if Some(off) == end {
                l.spans.last_mut().unwrap().1.end = stop;
            } else {
                l.spans.push((off as u64, range.clone()));
            }
            if l.offsets.insert(key, range).is_some() {
                return Err("duplicate video tensor".into());
            }
            l.len = stop;
            end = Some(
                off.checked_add(len)
                    .ok_or("video preload offset overflow")?,
            );
        }
        if l.len == 0 {
            return Err("empty video block".into());
        }
        Ok(l)
    }
    fn block(st: &MappedSafeTensors, model: &VideoDit, index: usize) -> Result<Self> {
        let mut fields = Vec::new();
        let mut add = |key: String| -> Result<()> {
            let (off, len) = st.raw_range(&key).map_err(|e| e.to_string())?;
            fields.push((key, off, len));
            Ok(())
        };
        for p in model
            .layers
            .get(4 * index..4 * index + 4)
            .ok_or("missing video block")?
        {
            for field in [
                "q_weight",
                "smooth_scale",
                "w_scale",
                "lora_down",
                "lora_up",
            ] {
                add(format!("{}.{field}", p.prefix))?;
            }
        }
        for field in [
            "norm1.weight",
            "norm2.weight",
            "attn.q_norm.weight",
            "attn.k_norm.weight",
            "adaln_proj.linear.weight",
            "adaln_proj.linear.bias",
        ] {
            add(model.tensor_name(st, &format!("blocks.{index}.{field}"))?)?;
        }
        Self::build(fields)
    }
    fn read(&self, file: &mut (impl Read + Seek), buf: &mut [u8]) -> Result<()> {
        if buf.len() < self.len {
            return Err("short video read slot".into());
        }
        for (off, dst) in &self.spans {
            file.seek(SeekFrom::Start(*off))
                .and_then(|_| file.read_exact(&mut buf[dst.clone()]))
                .map_err(|e| format!("reading video block: {e}"))?;
        }
        Ok(())
    }
}
#[derive(Default)]
struct Timing {
    wait: Duration,
    upload: Duration,
}
fn read_ordered<R: Read + Seek + Send>(
    layouts: &[Layout],
    files: Vec<R>,
    slots: Vec<&mut [u8]>,
    branches: &[&[u8]],
    mut consume: impl FnMut(usize, &Staged<'_>) -> Result<()>,
) -> Result<Timing> {
    if !branches.is_empty() && branches.len() != layouts.len() {
        return Err("adapter preload count mismatch".into());
    }
    let lanes = files.len();
    if lanes == 0 || slots.len() != lanes || lanes > 2 {
        return Err("invalid video preload lanes".into());
    }
    std::thread::scope(|scope| {
        let mut streams = Vec::new();
        for (lane, (mut file, mut buf)) in files.into_iter().zip(slots).enumerate() {
            let (send, take) = mpsc::sync_channel(1);
            let (give, recycle) = mpsc::sync_channel(1);
            scope.spawn(move || {
                for i in (lane..layouts.len()).step_by(lanes) {
                    let read = layouts[i].read(&mut file, buf).and_then(|()| {
                        // Keep the checkpoint and its external branch in one
                        // recycled slot. No HIP calls on the file workers.
                        if let Some(bytes) = branches.get(i) {
                            buf[layouts[i].len..]
                                .get_mut(..bytes.len())
                                .ok_or("short adapter preload slot")?
                                .copy_from_slice(bytes);
                        }
                        Ok(())
                    });
                    if send.send((i, read, buf)).is_err() {
                        break;
                    }
                    let Ok(next) = recycle.recv() else { break };
                    buf = next;
                }
            });
            streams.push((take, give));
        }
        let mut time = Timing::default();
        for (i, layout) in layouts.iter().enumerate() {
            let (take, give) = &streams[i % lanes];
            let t = Instant::now();
            let (key, result, buf) = take.recv().map_err(|_| "video reader stopped")?;
            time.wait += t.elapsed();
            result?;
            if key != i {
                return Err("out-of-order video read".into());
            }
            let t = Instant::now();
            consume(
                i,
                &Staged {
                    layout,
                    bytes: &buf[..layout.len],
                    branch: &buf[layout.len..][..branches.get(i).map_or(0, |x| x.len())],
                },
            )?;
            time.upload += t.elapsed();
            let _ = give.send(buf);
        }
        Ok(time)
    })
}

pub(crate) fn load(
    path: &Path,
    st: &MappedSafeTensors,
    model: &VideoDit,
    execution: VideoExecution,
    count: usize,
    scratch: &mut crate::DeviceBuffer,
    packed: Option<&Adapter>,
) -> Result<Vec<VideoBlock>> {
    if count > BLOCKS {
        return Err("invalid retained block count".into());
    }
    if count == 0 || !execution.pinned {
        return Ok(Vec::new());
    }
    let t = Instant::now();
    let layouts = (0..count)
        .map(|i| Layout::block(st, model, i))
        .collect::<Result<Vec<_>>>()?;
    let branches = match packed {
        Some(adapter) => (0..count)
            .map(|i| adapter.packed_block(i))
            .collect::<Result<Vec<_>>>()?,
        None => Vec::new(),
    };
    let bytes = branches.iter().map(|b| b.data).collect::<Vec<_>>();
    let extra = packed.map_or(0, Adapter::block_bytes);
    if bytes.iter().any(|b| b.len() != extra) {
        return Err("unexpected adapter block bytes".into());
    }
    let max = layouts
        .iter()
        .map(|p| p.len)
        .max()
        .unwrap()
        .checked_add(extra)
        .ok_or("video preload slot overflow")?;
    let mut buffers = Vec::new();
    for _ in 0..count.min(2) {
        match PinnedBuffer::new(max) {
            Ok(b) => buffers.push(b),
            Err(e) => {
                eprintln!("Video preload slot unavailable: {e}");
                break;
            }
        }
    }
    let lanes = buffers.len();
    if lanes == 0 {
        return Ok(Vec::new());
    }
    let files = (0..lanes)
        .map(|_| File::open(path).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>>>()?;
    let slots = buffers.iter_mut().map(|b| b.as_mut_slice()).collect();
    let mut blocks = Vec::with_capacity(count);
    let timing = read_ordered(&layouts, files, slots, &bytes, |index, src| {
        let mut block =
            VideoBlock::upload_staged(st, model, index, execution, Some(src), Some(scratch))?;
        if let Some(branch) = branches.get(index) {
            block.attach_packed(branch, execution.lora_kernel, Some(src.branch))?;
        }
        blocks.push(block);
        if (index + 1) % 10 == 0 || index + 1 == count {
            eprintln!("Video preload {}/{count}", index + 1);
        }
        Ok(())
    })?;
    drop(buffers);
    eprintln!("Video preload lanes={lanes} blocks={count} adapter_bytes={} bytes={} elapsed={:.3?} wait={:.3?} upload={:.3?}",extra*count,layouts.iter().map(|l|l.len+extra).sum::<usize>(),t.elapsed(),timing.wait,timing.upload);
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    #[test]
    fn recycle_adapter_slots_and_reject_short_reads() -> Result<()> {
        let plans = (0..7)
            .map(|i| Layout::build(vec![("header".into(), i, 1)]))
            .collect::<Result<Vec<_>>>()?;
        let data = (0..7u8).collect::<Vec<_>>();
        let payload = data.iter().map(|&i| [i + 10; 17]).collect::<Vec<_>>();
        let parts = payload.iter().map(|p| p.as_slice()).collect::<Vec<_>>();
        for lanes in [1, 2] {
            for case in 0..4 {
                let mut buffers = vec![vec![0u8; if case == 1 { 17 } else { 18 }]; lanes];
                let slots = buffers.iter_mut().map(Vec::as_mut_slice).collect();
                let files = vec![Cursor::new(&data); lanes];
                let mut next = 0;
                let result = read_ordered(
                    &plans,
                    files,
                    slots,
                    if case == 2 { &parts[..6] } else { &parts },
                    |i, slot| {
                        if case == 3 && i == 3 {
                            return Err("cancel".into());
                        }
                        assert_eq!(i, next);
                        assert_eq!(slot.get("header")?, &[i as u8]);
                        assert_eq!(slot.branch, &payload[i]);
                        next += 1;
                        Ok(())
                    },
                );
                assert_eq!(result.is_ok(), case == 0);
                assert_eq!(next, [7, 0, 0, 3][case]);
            }
        }
        Ok(())
    }

    // Use the real two-lane reader with a one-byte mock checkpoint, bounding
    // host staging to two slots. No device allocation or model inference.
    #[test]
    #[ignore = "read-only TELA_VIDEO_LORA, no GPU"]
    fn adapter_slot_inventory() -> Result<()> {
        let path = std::env::var_os("TELA_VIDEO_LORA").ok_or("missing adapter")?;
        let adapter = Adapter::open(Path::new(&path), 1.)?;
        let plans = (0..BLOCKS)
            .map(|i| Layout::build(vec![("layer".into(), i, 1)]))
            .collect::<Result<Vec<_>>>()?;
        let ids = (0..BLOCKS as u8).collect::<Vec<_>>();
        let parts = (0..BLOCKS)
            .map(|i| adapter.packed_block(i).map(|p| p.data))
            .collect::<Result<Vec<_>>>()?;
        let mut buffers = vec![vec![0u8; adapter.block_bytes() + 1]; 2];
        let mut next = 0;
        read_ordered(
            &plans,
            vec![Cursor::new(&ids); 2],
            buffers.iter_mut().map(Vec::as_mut_slice).collect(),
            &parts,
            |i, src| {
                assert_eq!(i, next);
                assert_eq!(src.get("layer")?, &[i as u8]);
                adapter.verify_staged_block(i, src.branch)?;
                next += 1;
                Ok(())
            },
        )?;
        assert_eq!(next, BLOCKS);
        eprintln!(
            "TPES_ADAPTER_HOST kind={} layers={next} matrices={} bytes={} lanes=2 exact=true",
            adapter.recipe().name(),
            next * 8,
            next * adapter.block_bytes()
        );
        Ok(())
    }

    #[test]
    fn order_gaps_and_interruption() -> Result<()> {
        let plans = (0..7)
            .map(|i| {
                Layout::build(vec![
                    ("b".into(), i * 8 + 5, 2),
                    ("a".into(), i * 8, 3),
                    ("c".into(), i * 8 + 3, 1),
                ])
            })
            .collect::<Result<Vec<_>>>()?;
        let data = (0..56u8).collect::<Vec<_>>();
        for n in [1, 2] {
            for fail in [0, 1, 2] {
                let mut slots = vec![vec![0u8; 6]; n];
                let mut files = vec![Cursor::new(data.clone()); n];
                if fail == 1 {
                    files[0] = Cursor::new(vec![0; 1]);
                }
                let mut next = 0;
                let result = read_ordered(
                    &plans,
                    files,
                    slots.iter_mut().map(Vec::as_mut_slice).collect(),
                    &[],
                    |i, src| {
                        if fail == 2 && i == 2 {
                            return Err("cancel".into());
                        }
                        assert_eq!(i, next);
                        next += 1;
                        assert_eq!(src.layout.spans.len(), 2);
                        assert_eq!(src.get("b")?, &data[i * 8 + 5..i * 8 + 7]);
                        assert_eq!(src.get("c")?, &data[i * 8 + 3..i * 8 + 4]);
                        assert!(src.get("absent").is_err());
                        Ok(())
                    },
                );
                assert_eq!(result.is_ok(), fail == 0);
                assert_eq!(next, [7, 0, 2][fail]);
            }
        }
        assert!(Layout::build(vec![("a".into(), 0, 3), ("b".into(), 2, 1)]).is_err());
        Ok(())
    }
}
