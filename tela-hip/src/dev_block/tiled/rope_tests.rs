use super::rope::fused_tile;
use super::*;
use crate::events::{balanced_four, stats, Events};

#[test]
fn wave_pairs_and_tile_coverage() {
    assert_eq!(
        (HEADS, HEAD_DIM, INNER, QKV_DIM, ROT_DIM),
        (56, 128, 7168, 21504, 96)
    );
    let mut writes = [0u8; 128];
    for lane in 0..32 {
        let other = lane ^ 16;
        let b0 = if other < 16 { 64 + other } else { 32 + other };
        assert_eq!(b0, lane + 48);
        writes[lane] += 1;
        writes[b0] += 1;
        if lane < 16 {
            let b1 = 64 + other;
            assert_eq!(b1, lane + 32 + 48);
            writes[lane + 32] += 1;
            writes[b1] += 1;
        }
        writes[lane + 96] += 1;
    }
    assert_eq!(writes, [1; 128]);
    for rows in [1usize, 65, 2569, 4095, 4096, 4097, 35337, 36313, 65535] {
        for waves in [1, 4] {
            let mut heads = 0;
            for first in (0..rows).step_by(4096) {
                let count = (rows - first).min(4096);
                for group in 0..count * HEADS / waves {
                    for wave in 0..waves {
                        let job = group * waves + wave;
                        let row = job / HEADS;
                        let src = job * HEAD_DIM + 2 * row * INNER;
                        assert_eq!(src, row * QKV_DIM + (job % HEADS) * HEAD_DIM);
                        assert!(src + 2 * INNER + HEAD_DIM <= count * QKV_DIM);
                        assert_eq!(first * HEADS + job, heads);
                        assert_eq!((first + row) * 48, (heads / HEADS) * 48);
                        heads += 1;
                    }
                }
            }
            assert_eq!(heads, rows * HEADS);
        }
    }
}

const GUARD: u16 = 0x7fc1;
const TILE: usize = 4096;
const EPS: f32 = 1e-5;
struct Case {
    src: DeviceBuffer,
    qw: DeviceBuffer,
    kw: DeviceBuffer,
    co: DeviceBuffer,
    si: DeviceBuffer,
    rows: usize,
    first: usize,
}
impl Case {
    fn new(first: usize, rows: usize) -> Result<Self> {
        let mut seed = 12345u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (tela_core::to_bf16(((seed >> 16) as f32 - 32768.) / 16384.).to_bits() >> 16) as u16
        };
        let src = DeviceBuffer::new(rows * QKV_DIM * BF16)?;
        for start in (0..rows).step_by(TILE) {
            let mut data = (0..(rows - start).min(TILE) * QKV_DIM)
                .map(|_| next())
                .collect::<Vec<_>>();
            data[..HEAD_DIM].fill(0);
            data[INNER + HEAD_DIM..INNER + 2 * HEAD_DIM].fill(0);
            src.write_slice(start * QKV_DIM * BF16, &data)?;
        }
        let qw = DeviceBuffer::upload(&(0..HEAD_DIM).map(|_| next()).collect::<Vec<_>>())?;
        let kw = DeviceBuffer::upload(&(0..HEAD_DIM).map(|_| next()).collect::<Vec<_>>())?;
        let angle = |i: usize| ((i * 71 % 16381) as f32 - 8192.) / 128.;
        let len = (first + rows) * ROT_DIM / 2;
        let co = DeviceBuffer::upload(
            &(0..len)
                .map(|i| tela_core::to_bf16(angle(i).cos()))
                .collect::<Vec<_>>(),
        )?;
        let si = DeviceBuffer::upload(
            &(0..len)
                .map(|i| tela_core::to_bf16(angle(i).sin()))
                .collect::<Vec<_>>(),
        )?;
        Ok(Self {
            src,
            qw,
            kw,
            co,
            si,
            rows,
            first,
        })
    }
    fn run(&self, mode: VideoRope, buf: &mut [DeviceBuffer; 3]) -> Result<()> {
        let [q, k, v] = buf;
        for local in (0..self.rows).step_by(TILE) {
            let count = (self.rows - local).min(TILE);
            let row = self.first + local;
            if mode == VideoRope::Split {
                check(unsafe {
                    crate::hip_split3(
                        offset(&self.src, local, count, QKV_DIM * BF16)?,
                        offset(q, row, count, INNER * BF16)?,
                        offset(k, row, count, INNER * BF16)?,
                        offset(v, row, count, INNER * BF16)?,
                        count as i32,
                        INNER as i32,
                    )
                })?;
            } else {
                fused_tile(
                    mode, &self.src, local, q, k, v, &self.qw, &self.kw, &self.co, &self.si, row,
                    count, EPS,
                )?;
            }
        }
        if mode == VideoRope::Split {
            for (x, w) in [(q, &self.qw), (k, &self.kw)] {
                check(unsafe {
                    crate::hip_qk_norm_rope(
                        offset(x, self.first, self.rows, INNER * BF16)?,
                        w.ptr,
                        offset(&self.co, self.first, self.rows, ROT_DIM / 2 * F32)?.cast(),
                        offset(&self.si, self.first, self.rows, ROT_DIM / 2 * F32)?.cast(),
                        EPS,
                        self.rows as i32,
                        HEADS as i32,
                        ROT_DIM as i32,
                    )
                })?;
            }
        }
        Ok(())
    }
    // No guards on these allocations: an undersized operand must fail in
    // the Rust wrapper before any dispatch, even with a nonzero row start.
    fn check_short_buffers(&self) -> Result<()> {
        let rows = self.rows;
        let first = self.first;
        let qkv = rows * QKV_DIM * BF16;
        let operand = (first + rows) * INNER * BF16;
        let angle = (first + rows) * (ROT_DIM / 2) * F32;
        let dims = [
            qkv,
            operand,
            operand,
            operand,
            HEAD_DIM * BF16,
            HEAD_DIM * BF16,
            angle,
            angle,
        ];
        for (i, bytes) in dims.into_iter().enumerate() {
            let mut bufs = dims
                .into_iter()
                .map(|len| DeviceBuffer::new(len))
                .collect::<Result<Vec<_>>>()?;
            bufs[i] = DeviceBuffer::new(bytes - 1)?;
            let [src, q, k, v, qw, kw, co, si] = bufs.as_mut_slice() else {
                unreachable!()
            };
            if fused_tile(
                VideoRope::Block,
                src,
                0,
                q,
                k,
                v,
                qw,
                kw,
                co,
                si,
                first,
                rows,
                EPS,
            )
            .is_ok()
            {
                return Err(format!("accepted short QKV operand {i}"));
            }
        }
        let [mut q, mut k, mut v] = self.buffers()?;
        for (local, start, len) in [
            (usize::MAX, first, rows),
            (0, usize::MAX, rows),
            (0, first, 0),
            (0, 65535, rows),
        ] {
            if fused_tile(
                VideoRope::Wave4,
                &self.src,
                local,
                &mut q,
                &mut k,
                &mut v,
                &self.qw,
                &self.kw,
                &self.co,
                &self.si,
                start,
                len,
                EPS,
            )
            .is_ok()
            {
                return Err("accepted invalid split/RoPE row interval".into());
            }
        }
        Ok(())
    }
    fn buffers(&self) -> Result<[DeviceBuffer; 3]> {
        let buf = || DeviceBuffer::new(((self.first + self.rows) * INNER + 128) * BF16);
        Ok([buf()?, buf()?, buf()?])
    }
    fn poison(&self, buf: &[DeviceBuffer; 3]) -> Result<()> {
        let data = vec![GUARD; TILE * INNER];
        for b in buf {
            for start in (0..b.bytes / BF16).step_by(data.len()) {
                b.write_slice(
                    start * BF16,
                    &data[..data.len().min(b.bytes / BF16 - start)],
                )?;
            }
        }
        Ok(())
    }
    fn verify(
        &self,
        mode: VideoRope,
        expected: &[DeviceBuffer; 3],
        actual: &[DeviceBuffer; 3],
    ) -> Result<()> {
        let mut a = vec![0u16; 256 * INNER];
        let mut b = vec![0u16; 256 * INNER];
        let valid = self.first * INNER..(self.first + self.rows) * INNER;
        for (name, (x, y)) in ["q", "k", "v"].into_iter().zip(expected.iter().zip(actual)) {
            for start in (0..x.bytes / BF16).step_by(a.len()) {
                let len = a.len().min(x.bytes / BF16 - start);
                x.download_at(start * BF16, &mut a[..len])?;
                y.download_at(start * BF16, &mut b[..len])?;
                for i in 0..len {
                    let bad = if valid.contains(&(start + i)) {
                        a[i] & 0x7f80 == 0x7f80
                    } else {
                        a[i] != GUARD
                    };
                    if bad || a[i] != b[i] {
                        return Err(format!(
                            "{mode:?} {name} rows={} first={} differs at {}",
                            self.rows,
                            self.first,
                            start + i
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

#[test]
#[ignore = "idle gfx1100, no models"]
fn video_rope_edges() -> Result<()> {
    crate::select_device(0)?;
    let timer = Events::<2>::new()?;
    for rows in [
        1usize, 3, 63, 64, 65, 127, 128, 129, 2569, 4095, 4096, 4097, 35337,
    ] {
        let first = if rows == 35337 { 0 } else { 3 };
        if 9 * (first + rows) * INNER * BF16 + (2usize << 30) > crate::vram_info().0 as usize {
            return Err("insufficient idle VRAM for QKV verification".into());
        }
        let case = Case::new(first, rows)?;
        if rows == 65 {
            case.check_short_buffers()?;
        }
        let mut reference = case.buffers()?;
        let mut got = case.buffers()?;
        case.poison(&reference)?;
        case.run(VideoRope::Split, &mut reference)?;
        for mode in VideoRope::ALL {
            case.poison(&got)?;
            case.run(mode, &mut got)?;
            case.verify(mode, &reference, &got)?;
        }
        if rows != 35337 {
            continue;
        }
        let mut times: [Vec<f64>; 4] = Default::default();
        for rep in 0..25 {
            for i in balanced_four(rep) {
                let mode = VideoRope::ALL[i];
                if rep == 24 {
                    case.poison(&got)?;
                }
                timer.mark(0)?;
                case.run(mode, &mut got)?;
                timer.mark(1)?;
                timer.finish()?;
                if rep >= 5 {
                    let ms = timer.ms(0, 1)?;
                    if ms <= 0. {
                        return Err(format!("invalid split/RoPE time for {mode:?}"));
                    }
                    times[i].push(ms);
                }
                if rep == 24 {
                    case.verify(mode, &reference, &got)?;
                }
            }
        }
        let mut record = serde_json::json!({"input":"synthetic-projected-qkv","rows":rows,"tile":TILE,"heads":HEADS,"dim":HEAD_DIM,
            "rot_dim":ROT_DIM,"elements_per_operand":rows*INNER,"edge_cases":13,"short_buffers_checked":true,"guards":true,"qkv_exact":true,
            "verified_passes":2,"timed_checked":true,"warmup":5,"runs":20,"order":"balanced4"});
        for (mode, samples) in VideoRope::ALL.iter().zip(&times) {
            record[format!("{mode:?}")] = stats(samples);
        }
        eprintln!("TPES_VIDEO_ROPE {record}");
    }
    Ok(())
}
