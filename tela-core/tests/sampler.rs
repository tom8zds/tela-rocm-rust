//! The PDD sampling loop against a golden built from tela-rocm's `res_multistep`.
//!
//!   python tools/make_sampler_fixture.py

use std::path::PathBuf;

use tela_core::image_model::sample_image;
use tela_core::SafeTensors;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("reference")
        .join("fixtures")
        .join("sampler.safetensors")
}

#[test]
fn sampler_matches_the_reference_loop() {
    let fx = SafeTensors::open(fixture()).expect("fixture; run tools/make_sampler_fixture.py");
    let x0 = fx.f32("x0").unwrap();
    let want = fx.f32("out").unwrap();

    // Same stand-in as the generator: velocity = 0.5 * x.
    use tela_core::schedule::{Forecast, Schedule, Solver};
    let mut legacy = Schedule::new(6, Forecast::Off).unwrap();
    legacy.solver = Solver::ResMultistep;
    let got = legacy.sample(
        x0.clone(),
        |x, _| x.iter().map(|v| 0.5f32 * v).collect(),
        |_, _| {},
    );

    let mut max_abs = 0.0f32;
    let mut sq_err = 0.0f64;
    let mut sq_ref = 0.0f64;
    let mut nan_mismatch = 0usize;
    for (a, b) in got.iter().zip(want.iter()) {
        if a.is_nan() != b.is_nan() {
            nan_mismatch += 1;
        }
        max_abs = max_abs.max((a - b).abs());
        sq_err += (*a as f64 - *b as f64).powi(2);
        sq_ref += (*b as f64).powi(2);
    }
    let rel = (sq_err / sq_ref).sqrt();
    println!("sampler: max_abs_diff={max_abs:e}, rel_l2={rel:e}, nan_mismatch={nan_mismatch}");
    assert_eq!(nan_mismatch, 0, "NaN disagreement with the reference");
    assert!(rel < 1e-5, "sampler diverged: rel_l2 {rel:e}");
}

#[test]
fn step_observer_sees_all_clean_predictions_without_changing_the_solver() {
    use tela_core::image_model::{pdd_sigma, sample_image_with_progress, PDD_STEPS};
    let input = vec![1.0, 0.25, -0.125];
    let eval = |x: &[f32], _: f32, _: usize| x.iter().map(|v| 0.5 * v).collect::<Vec<_>>();
    let baseline = sample_image(input.clone(), eval);
    let mut seen = Vec::new();
    let observed = sample_image_with_progress(input, eval, |step, sigma, x0| {
        assert_eq!(step, seen.len() + 1);
        assert_eq!(sigma, pdd_sigma(step - 1));
        seen.push(x0.to_vec());
    });
    assert_eq!(seen.len(), PDD_STEPS);
    assert_eq!(seen[0], [0.5, 0.125, -0.0625]);
    assert_eq!(baseline, observed);
}

#[test]
fn shortened_schedules_use_the_original_head_intervals() {
    use tela_core::image_model::pdd_sigma;
    use tela_core::schedule::{Forecast, Schedule};
    for (steps, points) in [
        (6, vec![0, 1, 2, 3, 4, 5, 6]),
        (5, vec![0, 1, 2, 4, 5, 6]),
        (4, vec![0, 1, 3, 5, 6]),
    ] {
        let mut spans = Vec::new();
        let mut calls = 0;
        let out = Schedule::new(steps, Forecast::Off).unwrap().sample(
            vec![1.0],
            |_, step| {
                spans.push((step.sigma, step.last_head + 1));
                vec![0.0]
            },
            |report, _| {
                calls += 1;
                assert_eq!(report.step.number, calls);
            },
        );
        assert_eq!(
            spans,
            points
                .windows(2)
                .map(|pair| (pdd_sigma(pair[0]), pair[1]))
                .collect::<Vec<_>>()
        );
        assert_eq!(calls, steps);
        assert!((out[0] - 1.).abs() < 1e-4);
    }
    assert!(Schedule::new(3, Forecast::Off).is_err());
    assert!(Schedule::new(4, Forecast::Audit).is_err());
    assert!(Schedule::new(6, Forecast::Adaptive(f32::NAN)).is_err());
}

#[test]
fn forecast_audits_without_mutation_and_falls_back_on_error() {
    use tela_core::schedule::{Forecast, Schedule};
    let run = |forecast, stable| {
        let mut evaluations = Vec::new();
        let mut reports = Vec::new();
        let output = Schedule::new(6, forecast).unwrap().sample(
            vec![1.0],
            |x, step| {
                evaluations.push(step.number);
                let target = if stable {
                    1.0
                } else {
                    (step.number * step.number) as f32
                };
                vec![(x[0] - target) / step.sigma]
            },
            |report, _| reports.push(report),
        );
        (evaluations, reports, output)
    };
    let (calls, audit, result) = run(Forecast::Audit, false);
    assert_eq!(calls, [1, 2, 3, 4, 5, 6]);
    assert!(audit[2].measured_error.unwrap() > 0.);
    assert_eq!(result, run(Forecast::Off, false).2);
    let rejected = run(Forecast::Adaptive(0.0), false);
    assert_eq!(rejected.0, calls);
    assert_eq!(rejected.2, result);
    let accepted = run(Forecast::Adaptive(0.001), true);
    assert_eq!(accepted.0, [1, 2, 3, 5, 6]);
    assert!(accepted.1[3].predicted);
    assert_eq!(accepted.1.iter().filter(|r| r.predicted).count(), 1);
}

#[test]
fn all_image_schedules_default_to_euler_without_history() {
    use tela_core::image_model::pdd_sigma;
    use tela_core::schedule::{Forecast, Schedule, Solver};
    for count in [4, 5, 6] {
        let schedule = Schedule::new(count, Forecast::Off).unwrap();
        assert_eq!(schedule.solver, Solver::Euler);
        let mut exact = 1.0f32;
        let result = schedule.sample(
            vec![1.],
            |x, step| {
                assert!((x[0] - exact).abs() < 1e-5);
                let v = step.number as f32;
                exact += v * (pdd_sigma(step.last_head + 1) - step.sigma);
                vec![v]
            },
            |_, _| {},
        );
        assert!((result[0] - exact).abs() < 1e-5);
    }
}
