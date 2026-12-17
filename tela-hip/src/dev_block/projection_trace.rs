//! Nested intervals: these GPU times are already included in the four linear
//! wall times. Invalid timestamps must never abort a successful projection.
use crate::{events::Events, DeviceBuffer};
use serde_json::{json, Value};
use std::cell::RefCell;

#[derive(Default)]
struct Timing {
    rotation: f64,
    quant: f64,
    calls: u64,
    invalid: u64,
    first_error: Option<String>,
}
impl Timing {
    fn record(&mut self, sample: Result<(f64, f64), String>) {
        self.calls += 1;
        match sample {
            Ok((r, q)) if r.is_finite() && r > 0. && q.is_finite() && q > 0. => {
                self.rotation += r;
                self.quant += q;
            }
            other => {
                self.invalid += 1;
                if self.first_error.is_none() {
                    self.first_error = Some(match other {
                        Err(e) => e,
                        Ok((r, q)) => format!("invalid pair rotation={r} quantize={q}"),
                    });
                }
            }
        }
    }
    fn values(&self, runs: u64) -> Value {
        let valid = self.calls - self.invalid;
        let complete = self.invalid == 0 && valid > 0 && runs > 0;
        json!({"calls":self.calls,"valid_pairs":valid,"invalid_pairs":self.invalid,"first_error":self.first_error,
            "rotation":complete.then(||self.rotation/runs as f64),"quantize":complete.then(||self.quant/runs as f64),
            "valid_pair_mean_rotation_ms":(valid>0).then(||self.rotation/valid as f64),
            "valid_pair_mean_quantize_ms":(valid>0).then(||self.quant/valid as f64)})
    }
}
struct Capture {
    timer: Events<3>,
    timing: Timing,
}
thread_local! {static ACTIVE:RefCell<Option<Capture>>= const { RefCell::new(None) };}
pub(super) fn enabled() -> bool {
    ACTIVE.with(|c| c.borrow().is_some())
}
pub(super) fn reset() {
    ACTIVE.with(|c| *c.borrow_mut() = None);
}
pub(super) fn start() -> Result<(), String> {
    if std::env::var("TELA_TRACE_PROJECTION_EVENTS").as_deref() == Ok("0") {
        return Ok(());
    }
    let timer = Events::new()?;
    ACTIVE.with(|c| {
        *c.borrow_mut() = Some(Capture {
            timer,
            timing: Timing::default(),
        })
    });
    Ok(())
}
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare(
    x: &DeviceBuffer,
    xr: &mut DeviceBuffer,
    q: &mut DeviceBuffer,
    sx: &mut DeviceBuffer,
    basis: Option<&DeviceBuffer>,
    m: usize,
    k: usize,
    first: usize,
) -> Result<(), String> {
    ACTIVE.with(|c| {
        let mut c = c.borrow_mut();
        let state = c.as_mut().ok_or("missing trace state")?;
        // Launch, synchronization and execution failures still propagate.
        crate::prepare_image_rows(x, first, xr, q, sx, basis, m, k, Some(&state.timer), false)?;
        state.timer.finish()?;
        let pair = state
            .timer
            .ms(0, 1)
            .and_then(|r| state.timer.ms(1, 2).map(|q| (r, q)));
        state.timing.record(pair);
        Ok(())
    })
}
pub(super) fn report(runs: u64, p: &Value) {
    let nested = ACTIVE
        .with(|c| c.borrow_mut().take())
        .map(|s| s.timing.values(runs));
    let linear: f64 = ["qkv", "oproj", "fc1", "fc2"]
        .iter()
        .map(|k| p[*k].as_f64().unwrap())
        .sum();
    let sum: f64 = p
        .as_object()
        .unwrap()
        .iter()
        .filter(|(k, _)| *k != "fn-total")
        .map(|(_, v)| v.as_f64().unwrap())
        .sum();
    println!(
        "TPES_BLOCK_V02 {}",
        json!({"schema_version":"0.2","run_kind":"trace","block_calls":runs,
        "host_ms_per_block":p,"projection_ms_per_block":linear,"nested_device_ms_per_block":nested,
        "unaccounted_block_ms":p["fn-total"].as_f64().unwrap()-sum})
    );
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn an_invalid_pair_is_not_a_zero_or_a_complete_measurement() {
        let mut t = Timing::default();
        t.record(Ok((1., 2.)));
        t.record(Ok((3., 4.)));
        assert_eq!(t.values(2)["rotation"], 2.);
        for pair in [
            Err("bad timestamp".into()),
            Ok((-1., 0.1)),
            Ok((0.1, f64::NAN)),
            Ok((0., 1.)),
        ] {
            t.record(pair);
        }
        let result = t.values(2);
        assert_eq!(result["invalid_pairs"], 4);
        assert_eq!(result["valid_pairs"], 2);
        assert_eq!(result["first_error"], "bad timestamp");
        assert!(result["rotation"].is_null());
        assert!(result["quantize"].is_null());
        assert_eq!(result["valid_pair_mean_quantize_ms"], 3.);
    }
}
