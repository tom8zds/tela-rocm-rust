//! Compare complete text projection outputs before and after the GPU transform.
use tela_core::convrot::hadamard256_cached;
use tela_hip::{device_linear_shared, DeviceScratch};

#[test]
fn text_pipeline_matches_before_and_after_the_eight_token_boundary() -> Result<(), String> {
    if std::env::var("TELA_GPU").as_deref() != Ok("1") {
        return Ok(());
    }
    let mut rng = 231u32;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        rng
    };
    let (n, k) = (128, 512);
    let codes: Vec<_> = (0..n * k).map(|_| next() as i8).collect();
    let make = |enabled| {
        device_linear_shared(
            &codes,
            vec![0.01; n],
            n,
            k,
            DeviceScratch::for_text(enabled),
        )
    };
    let reference = make(false)?;
    let gpu = make(true)?;
    for rows in [1, 8, 9, 15, 16, 17, 63, 64, 65, 128, 257] {
        let input: Vec<_> = (0..rows * k)
            .map(|i| {
                if i < k && rows > 1 {
                    0.
                } else {
                    (next() as i32) as f32 / 2147483648.
                }
            })
            .collect();
        let expected = reference.forward(&input, rows, hadamard256_cached());
        let got = gpu.forward(&input, rows, hadamard256_cached());
        let diff = expected
            .iter()
            .zip(&got)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        eprintln!("rows={rows} projection_diff={diff}");
        assert_eq!(diff, 0);
    }
    Ok(())
}
