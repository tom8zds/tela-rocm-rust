//! HIP default-stream boundaries for opt-in diagnostics only.
use std::{ffi::c_void, ptr};
type Event = *mut c_void;
extern "C" {
    fn hipEventCreate(event: *mut Event) -> i32;
    fn hipEventRecord(event: Event, stream: Event) -> i32;
    fn hipEventSynchronize(event: Event) -> i32;
    fn hipEventElapsedTime(ms: *mut f32, start: Event, end: Event) -> i32;
    fn hipEventDestroy(event: Event) -> i32;
}
fn check(rc: i32) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(crate::hip_error(rc))
    }
}
pub(crate) struct Events<const N: usize>([Event; N]);
impl<const N: usize> Events<N> {
    pub fn new() -> Result<Self, String> {
        let mut result = Self([ptr::null_mut(); N]);
        for e in &mut result.0 {
            check(unsafe { hipEventCreate(e) })?;
        }
        Ok(result)
    }
    pub fn ptr(&self) -> *const Event {
        self.0.as_ptr()
    }
    pub fn mark(&self, i: usize) -> Result<(), String> {
        check(unsafe { hipEventRecord(self.0[i], ptr::null_mut()) })
    }
    pub fn finish(&self) -> Result<(), String> {
        check(unsafe { hipEventSynchronize(self.0[N - 1]) })
    }
    pub fn ms(&self, a: usize, b: usize) -> Result<f64, String> {
        let ms = self.raw_ms(a, b)?;
        if !ms.is_finite() || ms < 0. {
            return Err(format!("invalid HIP event interval {a}..{b}: {ms} ms"));
        }
        Ok(ms)
    }
    // Only a measurement of a tiny one-shot kernel can retry a nonpositive
    // timestamp. A HIP API error still propagates without retry.
    pub(crate) fn raw_ms(&self, a: usize, b: usize) -> Result<f64, String> {
        let mut ms = 0.;
        check(unsafe { hipEventElapsedTime(&mut ms, self.0[a], self.0[b]) })?;
        Ok(ms as f64)
    }
}
impl<const N: usize> Drop for Events<N> {
    fn drop(&mut self) {
        for &e in &self.0 {
            if !e.is_null() {
                unsafe {
                    hipEventDestroy(e);
                }
            }
        }
    }
}

use serde_json::{json, Value};
pub(crate) fn stats(data: &[f64]) -> Value {
    let mut sorted = data.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = data.len();
    let mean = data.iter().sum::<f64>() / n as f64;
    let sd = (data.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt();
    json!({"median":(sorted[(n-1)/2]+sorted[n/2])*0.5,"min":sorted[0],"max":sorted[n-1],
        "cv_pct":(mean>0.).then(||100.*sd/mean),"samples":data})
}

#[cfg(test)]
// Each slot and each directed adjacent pair occur equally often over four
// rounds.
pub(crate) fn balanced_four(round: usize) -> [usize; 4] {
    [0, 1, 3, 2].map(|i| (round + i) % 4)
}

#[test]
fn balanced_order() {
    let mut slots = [[0; 4]; 4];
    let mut pairs = [[0; 4]; 4];
    for rep in 5..25 {
        let sequence = balanced_four(rep);
        for (slot, i) in sequence.into_iter().enumerate() {
            slots[slot][i] += 1;
        }
        for pair in sequence.windows(2) {
            pairs[pair[0]][pair[1]] += 1;
        }
    }
    assert_eq!(slots, [[5; 4]; 4]);
    for i in 0..4 {
        for j in 0..4 {
            assert_eq!(pairs[i][j], if i == j { 0 } else { 5 });
        }
    }
}
