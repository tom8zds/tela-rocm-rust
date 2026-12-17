//! Pika Flex Ref2VA v1. Only the current step's independent Philox noise
//! is staged. The K workspace is dead after the two denoised predictions.
use super::{checked, DeviceBuffer, In, Out, Result};
use tela_core::video::{noise, pika_noise_streams, PIKA_KNOTS};

extern "C" {
    fn tela_video_pika_lcm(
        x: Out,
        clean: In,
        noise: In,
        count: i32,
        sigma: f32,
        gain: f32,
        invalid: Out,
    ) -> i32;
}

pub(super) fn update(
    latent: &mut DeviceBuffer,
    clean: &DeviceBuffer,
    temp: &mut DeviceBuffer,
    step: usize,
    seed: u64,
    audio: bool,
    invalid: &mut DeviceBuffer,
) -> Result<()> {
    if step >= PIKA_KNOTS.len() - 1
        || latent.bytes == 0
        || latent.bytes % 4 != 0
        || latent.bytes != clean.bytes
        || latent.bytes / 4 > 65535 * 96
        || invalid.bytes < 4
    {
        return Err("invalid Pika LCM step or buffers".into());
    }
    let n = latent.bytes / 4;
    let sigma = PIKA_KNOTS[step + 1];
    let eps = if let Some(streams) = pika_noise_streams(step) {
        if temp.bytes < latent.bytes {
            return Err("short Pika step noise buffer".into());
        }
        temp.write_slice(0, &noise(n, streams[usize::from(audio)], seed))?;
        temp.ptr.cast_const()
    } else {
        std::ptr::null()
    };
    let gain = if audio && sigma == 0. { 0.25 } else { 1. };
    checked(unsafe {
        tela_video_pika_lcm(
            latent.ptr,
            clean.ptr,
            eps,
            n as i32,
            sigma,
            gain,
            invalid.ptr,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "idle gfx1100, Pika LCM synthetic updates, no model or media"]
    fn pika_lcm_replay() -> Result<()> {
        crate::select_device(0)?;
        let seed = 12345;
        let mut invalid = DeviceBuffer::upload(&[0u32])?;
        let mut count = 0;
        for (audio, n) in [
            (false, 257usize),
            (true, 33),
            (false, 3349536),
            (true, 13248),
        ] {
            let mut latent = DeviceBuffer::upload(&vec![f32::NAN; n])?;
            let values = noise(n, if audio { 1 } else { 0 }, seed);
            let clean = DeviceBuffer::upload(&values)?;
            let mut temp = DeviceBuffer::new(n * 4 + 128)?;
            temp.write_at(n * 4, &[0x5a; 128])?;
            let mut short = DeviceBuffer::new(n * 4 - 1)?;
            assert!(update(
                &mut latent,
                &clean,
                &mut short,
                0,
                seed,
                audio,
                &mut invalid
            )
            .is_err());
            assert!(update(&mut latent, &clean, &mut temp, 6, seed, audio, &mut invalid).is_err());
            let mut out = vec![0f32; n];
            for step in 0..6 {
                update(
                    &mut latent,
                    &clean,
                    &mut temp,
                    step,
                    seed,
                    audio,
                    &mut invalid,
                )?;
                latent.download(&mut out)?;
                let sigma = PIKA_KNOTS[step + 1];
                let eps = if step == 5 {
                    Vec::new()
                } else {
                    noise(n, 4 + step as u32 * 2 + u32::from(audio), seed)
                };
                for (j, &got) in out.iter().enumerate() {
                    let want = if step == 5 {
                        values[j] * if audio { 0.25 } else { 1. }
                    } else {
                        (1. - sigma) * values[j] + sigma * eps[j]
                    };
                    if got.to_bits() != want.to_bits() {
                        return Err(format!(
                            "LCM audio={audio} step={step} i={j} {got} != {want}"
                        ));
                    }
                }
                count += n;
            }
            let mut guard = [0u8; 128];
            temp.download_at(n * 4, &mut guard)?;
            assert_eq!(guard, [0x5a; 128]);
        }
        let mut status = [0u32];
        invalid.download(&mut status)?;
        assert_eq!(status, [0]);
        let nan = DeviceBuffer::upload(&[f32::NAN])?;
        update(
            &mut DeviceBuffer::new(4)?,
            &nan,
            &mut DeviceBuffer::new(1)?,
            5,
            seed,
            false,
            &mut invalid,
        )?;
        invalid.download(&mut status)?;
        assert_eq!(status, [1]);
        eprintln!("TPES_PIKA_LCM steps=6 noise_pairs=5 values={count} guards=true exact=true nonfinite_rejected=true");
        Ok(())
    }
}
