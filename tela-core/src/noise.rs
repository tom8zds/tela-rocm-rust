//! Seeded initial image latents shared by `tela-image` and both preview tools.
use rand_chacha::{rand_core::SeedableRng, ChaCha12Rng};
use rand_distr::{Distribution, StandardNormal};
use std::fmt;

/// Each request has a separate stream. Prompt encoding and cache hits cannot advance it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Noise {
    Gaussian(u64),
    Uniform(u32),
}

impl Noise {
    /// Keep the historical seed for repeatable comparisons. Only the default distribution changes.
    pub fn from_args(args: &[String]) -> Result<Self, String> {
        let value = |name: &str, default: &'static str| match args.iter().position(|s| s == name) {
            Some(i) => args
                .get(i + 1)
                .map(String::as_str)
                .ok_or_else(|| format!("{name} needs a value")),
            None => Ok(default),
        };
        let seed = value("--seed", "12345")?
            .parse::<u64>()
            .map_err(|_| "--seed must be an unsigned 64-bit integer")?;
        Self::from_parts(value("--noise", "gaussian")?,seed)
    }

    pub fn from_parts(distribution: &str, seed: u64) -> Result<Self, String> {
        match distribution {
            "gaussian" => Ok(Self::Gaussian(seed)),
            "uniform" => Ok(Self::Uniform(seed.try_into().map_err(|_| {
                "legacy uniform noise requires a seed in 0..=4294967295"
            })?)),
            other => Err(format!(
                "unsupported --noise {other:?}, expected gaussian or uniform"
            )),
        }
    }

    /// Standard normal N(0, 1) by default. The sequence is native Rust, independent of PyTorch's RNG.
    pub fn generate(self, n: usize) -> Vec<f32> {
        match self {
            Self::Gaussian(seed) => {
                let mut rng = ChaCha12Rng::seed_from_u64(seed);
                (0..n).map(|_| StandardNormal.sample(&mut rng)).collect()
            }
            Self::Uniform(seed) => {
                // Exactly reproduce tela-image de03cfc, including zero handling.
                let mut s = if seed == 0 { 0x9e37_79b9 } else { seed };
                (0..n)
                    .map(|_| {
                        s ^= s << 13;
                        s ^= s >> 17;
                        s ^= s << 5;
                        ((s as f32 / u32::MAX as f32) - 0.5) * 2.0
                    })
                    .collect()
            }
        }
    }
}

impl fmt::Display for Noise {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gaussian(seed) => write!(f, "noise=gaussian seed={seed}"),
            Self::Uniform(seed) => write!(f, "noise=uniform seed={seed}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parse(s: &str) -> Result<Noise, String> {
        Noise::from_args(&s.split_whitespace().map(str::to_owned).collect::<Vec<_>>())
    }

    #[test]
    fn gaussian_is_default_and_accepts_all_seed_bits() {
        assert_eq!(parse("").unwrap(), Noise::Gaussian(12345));
        assert_eq!(
            parse("--seed 18446744073709551615 --noise gaussian").unwrap(),
            Noise::Gaussian(u64::MAX)
        );
        let first = Noise::Gaussian(12345).generate(129);
        assert_eq!(first, parse("--seed 12345").unwrap().generate(129));
        assert_ne!(first, Noise::Gaussian(12346).generate(129));
        assert_ne!(first, Noise::Gaussian(12345 + (1 << 32)).generate(129));
        assert!(Noise::Gaussian(0).generate(0).is_empty());
        for args in [
            "--noise",
            "--noise invalid",
            "--seed",
            "--seed -1",
            "--seed 18446744073709551616",
            "--noise uniform --seed 4294967296",
        ] {
            assert!(parse(args).is_err(), "{args}");
        }
    }

    #[test]
    fn gaussian_moments_and_tails() {
        let x = Noise::Gaussian(12345).generate(262144);
        assert!(x.iter().all(|v| v.is_finite()));
        let n = x.len() as f64;
        let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
        let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
        let tails = x.iter().filter(|v| v.abs() > 2.).count() as f64 / n;
        eprintln!("mean={mean:.6} variance={var:.6} P(abs(x)>2)={tails:.6}");
        assert!(mean.abs() < 0.015 && (var - 1.).abs() < 0.025);
        assert!((0.042..0.049).contains(&tails));
    }

    #[test]
    fn uniform_preserves_the_legacy_seed_sequence() {
        let noise = parse("--noise uniform --seed 12345").unwrap();
        let expected = [3336926330u32, 1697253807, 2816511904, 1955480042]
            .map(|v| ((v as f32 / u32::MAX as f32) - 0.5) * 2.0);
        assert_eq!(noise.generate(4), expected);
        assert_ne!(noise.generate(32), Noise::Gaussian(12345).generate(32));
    }
}
