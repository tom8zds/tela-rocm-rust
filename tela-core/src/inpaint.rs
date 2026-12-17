//! H3 Image canvas conditioning. The mask is a single latent plane, shared
//! across channels. A separate full-resolution matte controls final RGB blending.
use crate::reference::VISUAL_TIME;

#[derive(Clone, Copy)]
pub struct Anchor<'a> {
    pub clean: &'a [f32],
    pub mask: &'a [f32],
    pub differential: bool,
}

impl Anchor<'_> {
    pub fn validate(self, len: usize) -> Result<(), String> {
        if len == 0
            || self.clean.len() != len
            || self.mask.len().checked_mul(24) != Some(len)
            || self.mask.iter().any(|m| !(0.0..=1.0).contains(m))
            || self.clean.iter().any(|v| !v.is_finite())
        {
            return Err("invalid normalized 24-channel canvas or mask".into());
        }
        Ok(())
    }
    fn weight(self, i: usize, threshold: Option<f32>) -> f32 {
        let m = self.mask[i % self.mask.len()];
        match threshold {
            Some(t) if self.differential => {
                if m > t {
                    1.
                } else {
                    0.
                }
            }
            _ => m,
        }
    }
    pub(crate) fn input(self, state: &[f32], noise: &[f32], threshold: f32) -> Vec<f32> {
        state
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let m = self.weight(i, Some(threshold));
                let pinned = VISUAL_TIME * self.clean[i] + (1. - VISUAL_TIME) * noise[i];
                m * v + (1. - m) * pinned
            })
            .collect()
    }
    pub(crate) fn constrain(self, denoised: &mut [f32], threshold: f32) {
        // The final update uses the continuous mask, including for differential diffusion.
        for (i, v) in denoised.iter_mut().enumerate() {
            let m = self.weight(i, (threshold > 0.).then_some(threshold));
            if m == 0. {
                *v = self.clean[i];
            } else if m < 1. {
                *v = m * *v + (1. - m) * self.clean[i];
            }
        }
    }
    /// Slot three contains the near-clean image timestep. A patch is locked
    /// only when all four of its latent cells are locked.
    pub fn target_slots(self, width: usize, threshold: f32) -> Vec<i32> {
        assert!(width > 0 && width % 2 == 0 && self.mask.len() % (width * 2) == 0);
        let mut slots = Vec::with_capacity(self.mask.len() / 4);
        for y in (0..self.mask.len() / width).step_by(2) {
            for x in (0..width).step_by(2) {
                let i = y * width + x;
                let edit = [i, i + 1, i + width, i + width + 1]
                    .iter()
                    .any(|&j| self.weight(j, Some(threshold)) > 0.);
                slots.push(if edit { 0 } else { 3 });
            }
        }
        slots
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schedule::{Forecast, Schedule};
    #[test]
    fn partial_start_pins_the_input_and_clean_output() {
        let clean = vec![0.25; 96];
        let a = Anchor {
            clean: &clean,
            mask: &[0., 1., 0.25, 0.5],
            differential: true,
        };
        let s = Schedule::new(6, Forecast::Off)
            .unwrap()
            .for_canvas(0.75)
            .unwrap();
        let mut heads = Vec::new();
        let result = s.sample_with_anchor(
            vec![1.; 96],
            Some(a),
            |x, step| {
                heads.push(step.last_head);
                assert!((x[0] - (0.25 * VISUAL_TIME + 1. - VISUAL_TIME)).abs() < 1e-6);
                if step.number == 1 {
                    assert_eq!(x[1], 0.8125);
                    assert_eq!(x[2], x[0]);
                }
                vec![0.; x.len()]
            },
            |_, x0| assert_eq!(x0[0], 0.25),
        );
        assert_eq!(heads, [3, 4, 5]);
        for row in result.chunks(4) {
            assert_eq!(row[0], 0.25);
            assert_eq!(row[1], 0.8125);
        }
    }
    #[test]
    fn differential_slots_and_input_validation() {
        let mask = [0., 0., 0.35, 0., 0., 0., 0., 0.];
        let a = Anchor {
            clean: &[0.; 192],
            mask: &mask,
            differential: true,
        };
        assert_eq!(a.target_slots(4, 0.5), [3, 3]);
        assert_eq!(a.target_slots(4, 0.), [3, 0]);
        assert!(a.validate(192).is_ok());
        assert!(a.validate(96).is_err());
        for strength in [-1., 0., 1.01, f32::NAN] {
            assert!(Schedule::new(6, Forecast::Off)
                .unwrap()
                .for_canvas(strength)
                .is_err());
        }
        assert!(Schedule::new(6, Forecast::Audit)
            .unwrap()
            .for_canvas(1.)
            .is_err());
    }
    #[test]
    fn all_white_full_strength_follows_the_entire_grid() {
        let a = Anchor {
            clean: &[0.2; 96],
            mask: &[1.; 4],
            differential: false,
        };
        let s = Schedule::new(6, Forecast::Off)
            .unwrap()
            .for_canvas(1.)
            .unwrap();
        let mut calls = 0;
        let x = s.sample_with_anchor(
            vec![0.9; 96],
            Some(a),
            |x, _| {
                calls += 1;
                vec![0.; x.len()]
            },
            |_, _| {},
        );
        assert_eq!(calls, 6);
        assert_eq!(x, vec![0.9; 96]);
    }
}
