//! Shorter PDD schedules and a conservative one-step clean-latent forecast.
use crate::image_model::{pdd_sigma, PDD_STEPS};
use crate::inpaint::Anchor;
use crate::model::res_multistep_step;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Forecast {
    Off,
    /// Evaluate every interval and report the error that a forecast would have made.
    Audit,
    /// Allow one forecast if the previous held-out prediction met the error limit.
    Adaptive(f32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Solver {
    ResMultistep,
    Euler,
}

#[derive(Debug, Clone, Copy)]
pub struct Schedule {
    grid: &'static [usize],
    initial_sigma: f32,
    forecast: Forecast,
    pub solver: Solver,
}

#[derive(Debug, Clone, Copy)]
pub struct Step {
    pub number: usize,
    pub sigma: f32,
    /// Index of the last original PDD head covered by this interval.
    pub last_head: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Report {
    pub step: Step,
    pub predicted: bool,
    pub measured_error: Option<f32>,
    pub previous_error: Option<f32>,
}

impl Schedule {
    pub fn new(steps: usize, forecast: Forecast) -> Result<Self, String> {
        // Keep both endpoint intervals intact. A shorter schedule spans multiple
        // original heads; it never treats a compressed ordinal as a head index.
        let grid: &'static [usize] = match steps {
            6 => &[0, 1, 2, 3, 4, 5, 6],
            5 => &[0, 1, 2, 4, 5, 6],
            4 => &[0, 1, 3, 5, 6],
            _ => return Err("--steps expects 4, 5 or 6".into()),
        };
        if forecast != Forecast::Off && steps != PDD_STEPS {
            return Err("forecasting requires the original six-step schedule".into());
        }
        if let Forecast::Adaptive(t) = forecast {
            if !t.is_finite() || !(0.0..=1.0).contains(&t) {
                return Err("forecast threshold must be finite in [0,1]".into());
            }
        }
        // MiniMax H3 Image uses Euler on its checkpoint-defined PDD grid.
        // The alternative solver remains available for controlled comparisons.
        let solver = Solver::Euler;
        Ok(Self {
            grid,
            initial_sigma: 1.,
            forecast,
            solver,
        })
    }

    pub fn steps(self) -> usize {
        self.grid.len() - 1
    }

    /// Keep the original PDD breakpoints below the requested starting noise
    /// level. The first interval may be shorter, and head indices stay absolute.
    pub fn for_canvas(mut self, strength: f32) -> Result<Self, String> {
        if !(strength > 0. && strength <= 1.) {
            return Err("--denoise must be in (0,1]".into());
        }
        if self.forecast != Forecast::Off {
            return Err("canvas sampling cannot use forecasts".into());
        }
        let index = self
            .grid
            .windows(2)
            .position(|p| pdd_sigma(p[1]) < strength)
            .unwrap();
        self.grid = &self.grid[index..];
        self.initial_sigma = strength;
        Ok(self)
    }
    pub fn threshold(self, index: usize) -> f32 {
        pdd_sigma(self.grid[index + 1]) / self.initial_sigma
    }
    pub fn sample(
        self,
        x: Vec<f32>,
        eval: impl FnMut(&[f32], Step) -> Vec<f32>,
        observe: impl FnMut(Report, &[f32]),
    ) -> Vec<f32> {
        self.sample_with_anchor(x, None, eval, observe)
    }
    pub fn sample_with_anchor(
        self,
        noise: Vec<f32>,
        anchor: Option<Anchor<'_>>,
        mut eval: impl FnMut(&[f32], Step) -> Vec<f32>,
        mut observe: impl FnMut(Report, &[f32]),
    ) -> Vec<f32> {
        let mut x = if let Some(a) = anchor {
            a.validate(noise.len()).expect("invalid canvas");
            noise
                .iter()
                .zip(a.clean)
                .map(|(&n, &c)| self.initial_sigma * n + (1. - self.initial_sigma) * c)
                .collect()
        } else {
            noise.clone()
        };
        let mut previous: Option<(Vec<f32>, f32)> = None;
        let mut older: Option<(Vec<f32>, f32)> = None;
        let mut last_error = None;
        let mut used = false;
        for (i, pair) in self.grid.windows(2).enumerate() {
            let sigma = if i == 0 {
                self.initial_sigma
            } else {
                pdd_sigma(pair[0])
            };
            let next = pdd_sigma(pair[1]);
            let step = Step {
                number: i + 1,
                sigma,
                last_head: pair[1] - 1,
            };
            // Predict x0 at the current sigma from the last two real observations.
            // Cap the ratio so the nonuniform sigma spacing cannot amplify the slope.
            let candidate = match (&older, &previous) {
                (Some((a, sa)), Some((b, sb))) if !used && next > 0.0 => {
                    let alpha = ((sb - sigma) / (sa - sb)).clamp(0.0, 1.0);
                    Some(
                        b.iter()
                            .zip(a)
                            .map(|(&v, &u)| v + alpha * (v - u))
                            .collect::<Vec<_>>(),
                    )
                }
                _ => None,
            };
            // This gate uses only past errors. It is a heuristic, not an exact
            // verifier of the current step. Missing/nonfinite evidence fails closed.
            let predicted = match (self.forecast, last_error, candidate.as_ref()) {
                (Forecast::Adaptive(limit), Some(error), Some(draft)) => {
                    error <= limit && draft.iter().all(|v| v.is_finite())
                }
                _ => false,
            };
            let mut measured_error = None;
            let denoised = if predicted {
                used = true;
                candidate.unwrap()
            } else {
                let input = anchor.map(|a| a.input(&x, &noise, self.threshold(i)));
                let model_input = input.as_deref().unwrap_or(&x);
                let velocity = eval(model_input, step);
                assert_eq!(x.len(), velocity.len(), "incorrect DiT velocity length");
                let mut real: Vec<_> = model_input
                    .iter()
                    .zip(velocity)
                    .map(|(&v, d)| v - sigma * d)
                    .collect();
                if let Some(a) = anchor {
                    a.constrain(&mut real, self.threshold(i));
                }
                if let Some(draft) = candidate {
                    let (mut diff, mut norm) = (0f64, 0f64);
                    for (&a, b) in real.iter().zip(draft) {
                        diff += (a as f64 - b as f64).abs();
                        norm += (a as f64).abs();
                    }
                    let error = (diff / norm.max(1e-12)) as f32;
                    if error.is_finite() {
                        measured_error = Some(error);
                    }
                }
                real
            };
            observe(
                Report {
                    step,
                    predicted,
                    measured_error,
                    previous_error: last_error,
                },
                &denoised,
            );
            let history = if self.solver == Solver::Euler || next == 0.0 {
                None
            } else {
                previous.as_ref().map(|(d, s)| (d.as_slice(), sigma, *s))
            };
            if anchor.is_some() && next == 0. {
                return denoised;
            }
            x = res_multistep_step(&x, &denoised, sigma, next, history);
            if self.forecast != Forecast::Off && !used {
                older = previous.take();
            }
            previous = Some((denoised, sigma));
            last_error = measured_error;
        }
        x
    }
}
