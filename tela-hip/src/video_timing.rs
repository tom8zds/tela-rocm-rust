//! Sample the positive pass at three depths in a real render. The existing
//! Euler status download completes all events. No per-projection GPU waits.
//! Event recording itself can perturb execution. Never enable dense event
//! sampling as a side effect of requesting ordinary host stage counters.
use crate::events::Events;
use serde_json::{json, Value};
use std::cell::RefCell;
const LAYERS: [usize; 3] = [0, 24, 49];
#[derive(Clone, Copy)]
pub(crate) enum Phase {
    Base,
    Adapter,
    Attention,
}
struct Span {
    events: Events<2>,
    phase: Phase,
    slot: usize,
}
struct State {
    pool: Vec<Span>,
    whole: [Events<2>; 3],
    adapter: bool,
    used: usize,
    slot: Option<usize>,
    failed: bool,
}
thread_local! {static STATE:RefCell<Option<State>>=const {RefCell::new(None)};}
/// Scoped to one synchronous sampler invocation on its render thread.
pub(crate) struct Capture(bool);
fn enabled(get: impl Fn(&str) -> Option<String>) -> bool {
    get("TELA_VIDEO_PROFILE").as_deref() == Some("1")
        && get("TELA_VIDEO_GPU_EVENTS").as_deref() == Some("1")
        && get("TELA_BLOCK_TRACE").is_none()
        && get("TELA_SYNC_BLOCK").is_none()
}
impl Capture {
    pub(crate) fn start(rows: usize, tile: usize, adapter: bool) -> Self {
        if tile == 0 || !enabled(|k| std::env::var_os(k).map(|v| v.to_string_lossy().into_owned()))
        {
            return Self(false);
        }
        Self::create(rows, tile, adapter)
    }
    // Explicit test entry point, so profiling never races on process-wide flags.
    pub(super) fn create(rows: usize, tile: usize, adapter: bool) -> Self {
        let count = LAYERS.len() * (1 + rows.div_ceil(tile) * if adapter { 8 } else { 4 });
        // Bound event overhead on manually selected tiny chunks.
        if count > 512 || STATE.with(|s| s.borrow().is_some()) {
            return Self(false);
        }
        let mut pool = Vec::with_capacity(count);
        for _ in 0..count {
            let Ok(events) = Events::new() else {
                return Self(false);
            };
            pool.push(Span {
                events,
                slot: 0,
                phase: Phase::Base,
            });
        }
        let [Ok(first), Ok(middle), Ok(last)] = std::array::from_fn(|_| Events::<2>::new()) else {
            return Self(false);
        };
        STATE.with(|s| {
            *s.borrow_mut() = Some(State {
                whole: [first, middle, last],
                adapter,
                pool,
                used: 0,
                slot: None,
                failed: false,
            })
        });
        Self(true)
    }
    #[cfg(test)]
    pub(crate) fn audit_first_layer(&self) -> Result<(), String> {
        STATE.with(|s| {
            let state = s.borrow();
            let st = state.as_ref().ok_or("missing capture")?;
            if !self.0 || st.failed || st.used != 73 || st.slot.is_some() {
                return Err("incomplete glass layer capture".into());
            }
            let mut counts = [0usize; 3];
            for span in &st.pool[..st.used] {
                assert_eq!(span.slot, 0);
                counts[span.phase as usize] += 1;
            }
            assert_eq!(counts, [36, 36, 1]);
            Ok(())
        })
    }
    pub(crate) fn active(&self) -> bool {
        self.0
    }
    pub(crate) fn collect(&self, step: usize, wall_ms: f64) -> Option<Value> {
        if !self.0 {
            return None;
        }
        STATE.with(|s| {
            let mut slot = s.borrow_mut();
            let state = slot.as_mut()?;
            if state.failed || state.used == 0 {
                return None;
            }
            let mut samples = [[0.; 3]; 3];
            for span in &state.pool[..state.used] {
                match span.events.ms(0, 1) {
                    Ok(ms) => samples[span.slot][span.phase as usize] += ms,
                    Err(_) => {
                        state.failed = true;
                        return None;
                    }
                }
            }
            state.used = 0;
            let [Ok(a), Ok(b), Ok(c)] = state.whole.each_ref().map(|timer| timer.ms(0, 1)) else {
                return None;
            };
            let layers = [a, b, c];
            if !consistent(&samples, &layers, wall_ms, state.adapter) {
                eprintln!("Video step {step}: invalid nested HIP intervals, omitting GPU sample");
                return None;
            }
            Some(json!({
                "layer_ms":layers,
                "step":step,"layers":LAYERS,"base_ms":samples.map(|s|s[0]),
                "lora_ms":samples.map(|s|s[1]),"attention_ms":samples.map(|s|s[2])
            }))
        })
    }
}
impl Drop for Capture {
    fn drop(&mut self) {
        if self.0 {
            STATE.with(|s| *s.borrow_mut() = None);
        }
    }
}
pub(crate) struct Layer(bool);
impl Layer {
    pub(crate) fn enter(index: usize, negative: bool) -> Self {
        if negative {
            return Self(false);
        }
        let Some(slot) = LAYERS.iter().position(|&v| v == index) else {
            return Self(false);
        };
        STATE.with(|s| {
            if let Some(st) = s.borrow_mut().as_mut() {
                if st.whole[slot].mark(0).is_err() {
                    st.failed = true;
                    return Self(false);
                }
                st.slot = Some(slot);
                Self(true)
            } else {
                Self(false)
            }
        })
    }
}
impl Drop for Layer {
    fn drop(&mut self) {
        if self.0 {
            STATE.with(|s| {
                if let Some(st) = s.borrow_mut().as_mut() {
                    if let Some(slot) = st.slot.take() {
                        if st.whole[slot].mark(1).is_err() {
                            st.failed = true;
                        }
                    }
                }
            });
        }
    }
}
pub(crate) struct Interval(Option<usize>);
impl Interval {
    pub(crate) fn begin(phase: Phase) -> Self {
        Self(STATE.with(|s| {
            let mut s = s.borrow_mut();
            let st = s.as_mut()?;
            let slot = st.slot?;
            if st.failed || st.used == st.pool.len() {
                st.failed = true;
                return None;
            }
            let index = st.used;
            st.used += 1;
            let span = &mut st.pool[index];
            span.slot = slot;
            span.phase = phase;
            if span.events.mark(0).is_err() {
                st.failed = true;
                return None;
            }
            Some(index)
        }))
    }
}
impl Drop for Interval {
    fn drop(&mut self) {
        if let Some(i) = self.0 {
            STATE.with(|s| {
                if let Some(st) = s.borrow_mut().as_mut() {
                    if st.pool[i].events.mark(1).is_err() {
                        st.failed = true;
                    }
                }
            });
        }
    }
}

// Reject unresolved events and overlapping spans. The three layers must
// fit inside this step and the disjoint projections inside each layer.
fn consistent(parts: &[[f64; 3]; 3], layers: &[f64; 3], wall_ms: f64, adapter: bool) -> bool {
    layers.iter().sum::<f64>() <= wall_ms * 1.01 + 0.5
        && parts.iter().zip(layers).all(|(v, &total)| {
            total.is_finite()
                && total > 0.
                && v[0] > 0.
                && v[2] > 0.
                && (if adapter { v[1] > 0. } else { v[1] == 0. })
                && v.iter().sum::<f64>() <= total * 1.01 + 0.1
        })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn host_profile_does_not_insert_events() {
        let active = |vars: &[(&str, &str)]| {
            enabled(|key| vars.iter().find(|v| v.0 == key).map(|v| v.1.to_owned()))
        };
        let host = ("TELA_VIDEO_PROFILE", "1");
        let gpu = ("TELA_VIDEO_GPU_EVENTS", "1");
        assert!(!active(&[host]));
        assert!(!active(&[gpu]));
        assert!(active(&[host, gpu]));
        assert!(!active(&[host, (gpu.0, "0")]));
        for key in ["TELA_BLOCK_TRACE", "TELA_SYNC_BLOCK"] {
            assert!(!active(&[host, gpu, (key, "1")]));
        }
    }
    #[test]
    fn budgets_are_nested_and_unresolved_samples_stay_missing() {
        let mut parts = [[470., 80., 210.]; 3];
        let layers = [850., 830., 900.];
        assert!(consistent(&parts, &layers, 53022., true));
        assert!(!consistent(&parts, &layers, 2000., true));
        parts[0][1] = 14581.9014;
        parts[1][1] = 22936.7597;
        assert!(!consistent(&parts, &layers, 53022., true));
        let mut no_adapter = [[470., 0., 210.]; 3];
        assert!(consistent(&no_adapter, &layers, 53022., false));
        assert!(!consistent(&no_adapter, &layers, 53022., true));
        no_adapter[0][0] = f64::NAN;
        assert!(!consistent(&no_adapter, &layers, 53022., false));
    }
}
