//! Compare the actual tiled production sequence, including the BF16 state
//! that survives the first residual. No attention or GEMM in these events.
use super::*;
use crate::events::{balanced_four, stats, Events};
use serde_json::json;

const START: usize = 3;
const GUARD: u16 = 0x7fc1;
const WIDTH: usize = 5376;

#[test]
fn video_norm_channel_and_tile_coverage() {
    assert_eq!(HIDDEN, WIDTH);
    let mut seen = vec![false; WIDTH];
    for tid in 0..256 {
        for i in 0..21 {
            assert!(!std::mem::replace(&mut seen[tid + i * 256], true));
        }
    }
    assert!(seen.iter().all(|&x| x));
    let rows = 35337usize;
    assert_eq!((rows / 4096, rows % 4096), (8, 2569));
    assert_eq!(rows * WIDTH * BF16 * 2 * 2, 1_519_773_696);
}

fn read(buf: &DeviceBuffer, n: usize) -> Result<Vec<u16>> {
    let mut v = vec![0; n];
    buf.download(&mut v)?;
    Ok(v)
}

#[test]
#[ignore = "idle gfx1100, no model files"]
fn video_norm_edges() -> Result<()> {
    if std::env::var_os("TELA_BLOCK_TRACE").is_some()
        || std::env::var_os("TELA_SYNC_BLOCK").is_some()
    {
        return Err("disable block tracing and synchronization".into());
    }
    crate::select_device(0)?;
    let series_id = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos()
        .to_string();
    let timer = Events::<2>::new()?;
    let mut seed = 12345u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 16) as f32 - 32768.) / 16384.
    };
    let bf = |v: f32| (tela_core::to_bf16(v).to_bits() >> 16) as u16;
    let mut vector = |n| DeviceBuffer::upload(&(0..n).map(|_| rand()).collect::<Vec<f32>>());
    let shift = vector(4 * WIDTH)?;
    let scale = vector(4 * WIDTH)?;
    let gate = vector(4 * WIDTH)?;
    let weight = DeviceBuffer::upload(&(0..WIDTH).map(|_| bf(rand())).collect::<Vec<_>>())?;
    let mut s = DevBlockScratch::video(4096)?;
    for rows in [1usize, 3, 4, 31, 32, 33, 127, 128, 129, 2569, 4096] {
        let n = rows * WIDTH;
        let begin = START * WIDTH;
        let mut data = vec![GUARD; begin + n + 128];
        for (i, x) in data[begin..begin + n].iter_mut().enumerate() {
            *x = bf(if rows > 1 && i < WIDTH { 0. } else { rand() });
        }
        let source = DeviceBuffer::upload(&data)?;
        let mut hidden = DeviceBuffer::new(source.bytes)?;
        let slots = DeviceBuffer::upload(
            &(0..START + rows)
                .map(|i| (i % 4) as i32)
                .collect::<Vec<_>>(),
        )?;
        let slot = offset(&slots, START, rows, 4)?.cast::<i32>();
        let branch = (0..n).map(|_| bf(rand())).collect::<Vec<_>>();
        s.k.write_slice(0, &branch)?;
        // Allow a guard even when the final row fills the production tile.
        s.normed = DeviceBuffer::new((n + 128) * BF16)?;
        let h = offset(&hidden, START, rows, WIDTH * BF16)?;
        let apply = |s: &mut DevBlockScratch, second: bool| {
            normalize(
                s,
                h,
                slot,
                rows,
                1e-5,
                &weight,
                &shift,
                &scale,
                if second { 5 } else { 1 },
                second.then_some(&gate),
            )
        };
        let mut reference = None;
        for mode in VideoNorm::ALL {
            s.video_norm = mode;
            // The closure uses the same hidden tile in every mode.
            hidden.write_slice(0, &data)?;
            let mut outputs = Vec::new();
            for second in [false, true] {
                s.normed.write_slice(0, &vec![GUARD; n + 128])?;
                apply(&mut s, second)?;
                let y = read(&s.normed, n + 128)?;
                let current = read(&hidden, data.len())?;
                if y[n..].iter().any(|&v| v != GUARD)
                    || current[..begin] != data[..begin]
                    || current[begin + n..] != data[begin + n..]
                    || (!second && current != data)
                    || y[..n]
                        .iter()
                        .chain(&current[begin..begin + n])
                        .any(|&v| v & 0x7f80 == 0x7f80)
                {
                    return Err(format!(
                        "{mode:?} rows={rows} second={second}: guard, state or nonfinite output"
                    ));
                }
                outputs.push(y);
                if second {
                    outputs.push(current);
                }
            }
            if let Some(expected) = &reference {
                if &outputs != expected {
                    return Err(format!("{mode:?} changed norm or residual at {rows} rows"));
                }
            } else {
                reference = Some(outputs);
            }
        }
        if let Some(at) = read(&s.k, n)?.iter().zip(&branch).position(|(a, b)| a != b) {
            return Err(format!("video norm modified branch rows={rows} at {at}"));
        }
        if rows < 2569 {
            continue;
        }
        let mut samples: [Vec<f64>; 4] = Default::default();
        for rep in 0..25 {
            for index in balanced_four(rep) {
                s.video_norm = VideoNorm::ALL[index];
                crate::device_copy(&source, &mut hidden, data.len())?;
                timer.mark(0)?;
                apply(&mut s, false)?;
                apply(&mut s, true)?;
                timer.mark(1)?;
                timer.finish()?;
                if rep >= 5 {
                    let ms = timer.ms(0, 1)?;
                    if ms <= 0. {
                        return Err("invalid video norm interval".into());
                    }
                    samples[index].push(ms);
                }
                if rep == 24 {
                    let oracle = reference.as_ref().unwrap();
                    if read(&s.normed, n + 128)? != oracle[1]
                        || read(&hidden, data.len())? != oracle[2]
                    {
                        return Err(format!(
                            "timed video norm mismatch rows={rows} mode={index}"
                        ));
                    }
                }
            }
        }
        let mut record = json!({"series":series_id,"input":"synthetic-modulated-video-tile","rows":rows,"width":WIDTH,"start":START,"slots":4,
            "order":"balanced4","warmup":5,"runs":20,"norm1_exact":true,"norm2_exact":true,"residual_exact":true,"guards":true,"timed_checked":true});
        for (mode, series) in VideoNorm::ALL.iter().zip(&samples) {
            record[format!("{mode:?}")] = stats(series);
        }
        eprintln!("TPES_VIDEO_NORM_TILE {record}");
    }
    Ok(())
}
