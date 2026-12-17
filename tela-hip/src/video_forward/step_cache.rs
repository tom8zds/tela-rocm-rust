//! Whole-prediction TeaCache and Taylor. Behavior reference: Tela 5ace00d,
//! plan/make.cpp::should_skip_step and models/h3/dit_sampler.cpp::StepCacheRunner.
//! Tea reuses the live CFG branches. Taylor predicts from the last two
//! full CFG-combined snapshots. No forecast overwrites either snapshot.
use super::{checked, DeviceBuffer, In, Out, Result, Stream};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum StepCache {
    #[default]
    Off,
    Tea(f32),
    Taylor {
        threshold: f32,
        alpha: f32,
    },
}
impl StepCache {
    pub const DEFAULT_THRESHOLD: f32 = 0.22;
    pub const DEFAULT_ALPHA: f32 = -0.15;
    pub fn parse(mode: &str, threshold: Option<f32>) -> Result<Self> {
        Self::parse_options(mode, threshold, None)
    }
    pub fn parse_options(mode: &str, threshold: Option<f32>, alpha: Option<f32>) -> Result<Self> {
        if alpha.is_some_and(|a| mode != "taylor" || !(-1.0..=2.0).contains(&a)) {
            return Err("--step-cache-alpha requires taylor and a finite value in [-1, 2]".into());
        }
        if threshold.is_some_and(|t| !t.is_finite() || t <= 0.) {
            return Err("--step-cache-thresh must be positive and finite".into());
        }
        match mode {
            "off" if threshold.is_none() => Ok(Self::Off),
            "off" => Err("--step-cache-thresh requires --step-cache tea or taylor".into()),
            "tea" => Ok(Self::Tea(threshold.unwrap_or(Self::DEFAULT_THRESHOLD))),
            "taylor" => Ok(Self::Taylor {
                threshold: threshold.unwrap_or(Self::DEFAULT_THRESHOLD),
                alpha: alpha.unwrap_or(Self::DEFAULT_ALPHA),
            }),
            _ => Err("video --step-cache expects off, tea or taylor".into()),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Tea(_) => "tea",
            Self::Taylor { .. } => "taylor",
        }
    }
    pub fn threshold(self) -> Option<f32> {
        match self {
            Self::Off => None,
            Self::Tea(t) | Self::Taylor { threshold: t, .. } => Some(t),
        }
    }
    pub fn alpha(self) -> Option<f32> {
        match self {
            Self::Taylor { alpha, .. } => Some(alpha),
            _ => None,
        }
    }
    pub fn validate(self) -> Result<()> {
        Self::parse_options(self.name(), self.threshold(), self.alpha()).map(|_| ())
    }
    pub(super) fn bytes(self, video: usize, audio: usize, steps: usize) -> usize {
        if self == Self::Off || steps < 5 {
            0
        } else {
            (video + audio) * if self.alpha().is_some() { 8 } else { 4 } + STATS_BYTES
        }
    }
}

// This is the original single-stage, non-windowed policy. Use integer
// rounding for the 24% warmup and 20% cooldown (no ties at integer steps).
#[derive(Default)]
struct Gate {
    last: Option<[f32; 2]>,
    consecutive: usize,
}
impl Gate {
    fn reuse(&mut self, step: usize, steps: usize, threshold: f32) -> bool {
        let eligible = if steps >= 12 {
            let warm = (steps * 24 + 50) / 100;
            let cool = (steps * 20 + 50) / 100;
            step >= warm && step < steps - cool && self.consecutive < 2
        } else {
            steps >= 5 && step >= 3 && step + 1 < steps && self.consecutive == 0
        };
        let skip = eligible
            && self.last.is_some_and(|[video, audio]| {
                video <= threshold && (steps < 12 || audio <= threshold)
            });
        self.consecutive = if skip { self.consecutive + 1 } else { 0 };
        skip
    }
    fn taylor(&mut self, step: usize, steps: usize, threshold: f32, have_two: bool) -> bool {
        if !have_two {
            return false;
        }
        if steps >= 12 {
            return self.reuse(step, steps, threshold);
        }
        let hit = steps >= 5 && step == steps - 2 && self.consecutive == 0;
        self.consecutive = usize::from(hit);
        hit
    }
    fn observe(&mut self, sums: [f64; 4]) -> Result<()> {
        if sums.iter().any(|x| !x.is_finite() || *x < 0.) {
            return Err("nonfinite TeaCache prediction metric".into());
        }
        let ratios = [
            (sums[0] / (sums[1] + 1e-8)) as f32,
            (sums[2] / (sums[3] + 1e-8)) as f32,
        ];
        // A finite prediction can yield an overflowing ratio. Force a miss.
        self.last = ratios.iter().all(|x| x.is_finite()).then_some(ratios);
        Ok(())
    }
}

// Two output pairs and a common 256-CTA partial-sum staging area.
const STATS_BYTES: usize = (4 + 256 * 2) * 8;
extern "C" {
    fn tela_video_forecast(prev: In, older: In, out: Out, count: i32, alpha: f32) -> i32;
    fn tela_video_tea_snapshot(
        pos: In,
        neg: In,
        prev: Out,
        older: Out,
        stats: Out,
        count: i32,
        cfg: f32,
        stream_index: i32,
        compare: i32,
    ) -> i32;
}
struct History {
    prev: [DeviceBuffer; 2],
    older: Option<[DeviceBuffer; 2]>,
    alpha: Option<f32>,
    have_two: bool,
    stats: DeviceBuffer,
    have_previous: bool,
    gate: Gate,
    threshold: f32,
}
impl History {
    fn snapshot(
        &mut self,
        pos: [&DeviceBuffer; 2],
        neg: [Option<&DeviceBuffer>; 2],
        cfg: f32,
    ) -> Result<()> {
        for i in 0..2 {
            let bytes = self.prev[i].bytes;
            if pos[i].bytes != bytes
                || neg[i].is_some_and(|n| n.bytes != bytes)
                || neg[i].is_some() != (cfg > 1.)
            {
                return Err("inconsistent TeaCache prediction buffers".into());
            }
            checked(unsafe {
                tela_video_tea_snapshot(
                    pos[i].ptr,
                    neg[i].map_or(std::ptr::null(), |n| n.ptr.cast_const()),
                    self.prev[i].ptr,
                    self.older
                        .as_ref()
                        .map_or(std::ptr::null_mut(), |b| b[i].ptr),
                    self.stats.ptr,
                    (bytes / 4) as i32,
                    cfg,
                    i as i32,
                    self.have_previous.into(),
                )
            })?;
        }
        if self.have_previous {
            let mut sums = [0.; 4];
            self.stats.download(&mut sums)?;
            self.gate.observe(sums)?;
        }
        self.have_two = self.have_previous;
        self.have_previous = true;
        Ok(())
    }
}

pub(super) struct Cache(Option<History>);
impl Cache {
    pub(super) fn new(policy: StepCache, video: usize, audio: usize, steps: usize) -> Result<Self> {
        policy.validate()?;
        let Some(threshold) = policy.threshold() else {
            return Ok(Self(None));
        };
        if steps < 5 {
            return Ok(Self(None));
        }
        if [video, audio]
            .into_iter()
            .any(|n| n == 0 || n > i32::MAX as usize)
        {
            return Err("invalid TeaCache dimensions".into());
        }
        Ok(Self(Some(History {
            prev: [DeviceBuffer::new(video * 4)?, DeviceBuffer::new(audio * 4)?],
            older: if policy.alpha().is_some() {
                Some([DeviceBuffer::new(video * 4)?, DeviceBuffer::new(audio * 4)?])
            } else {
                None
            },
            have_two: false,
            alpha: policy.alpha(),
            stats: DeviceBuffer::new(STATS_BYTES)?,
            have_previous: false,
            gate: Gate::default(),
            threshold,
        })))
    }
    pub(super) fn decide(&mut self, step: usize, steps: usize) -> (bool, Option<[f32; 2]>) {
        let Some(h) = &mut self.0 else {
            return (false, None);
        };
        let hit = if h.alpha.is_some() {
            h.gate.taylor(step, steps, h.threshold, h.have_two)
        } else {
            h.gate.reuse(step, steps, h.threshold)
        };
        (hit, h.gate.last)
    }
    pub(super) fn forecast(&self, outputs: [&mut DeviceBuffer; 2]) -> Result<()> {
        let h = self
            .0
            .as_ref()
            .filter(|h| h.have_two)
            .ok_or("missing two Taylor predictions")?;
        let older = h.older.as_ref().ok_or("missing Taylor history")?;
        let alpha = h.alpha.ok_or("missing Taylor alpha")?;
        for (i, out) in outputs.into_iter().enumerate() {
            if out.bytes != h.prev[i].bytes {
                return Err("invalid Taylor output".into());
            }
            checked(unsafe {
                tela_video_forecast(
                    h.prev[i].ptr,
                    older[i].ptr,
                    out.ptr,
                    (out.bytes / 4) as i32,
                    alpha,
                )
            })?;
        }
        Ok(())
    }
    pub(super) fn snapshot(&mut self, video: &Stream, audio: &Stream, cfg: f32) -> Result<()> {
        if let Some(h) = &mut self.0 {
            h.snapshot(
                [&video.positive, &audio.positive],
                [video.negative.as_ref(), audio.negative.as_ref()],
                cfg,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn taylor_needs_two_full_predictions_and_uses_distinct_short_policy() -> Result<()> {
        let policy = StepCache::parse("taylor", None)?;
        assert_eq!(policy.alpha(), Some(-0.15));
        assert_eq!(policy.threshold(), Some(0.22));
        assert_eq!(policy.bytes(3_349_536, 13_248, 25), 26_906_400);
        for steps in 1..12 {
            let mut g = Gate {
                last: Some([1., 1.]),
                ..Default::default()
            };
            let hits: Vec<_> = (0..steps)
                .filter(|&i| g.taylor(i, steps, 0.15, i >= 2))
                .collect();
            assert_eq!(hits, if steps < 5 { vec![] } else { vec![steps - 2] });
        }
        let mut g = Gate {
            last: Some([0.1, 0.1]),
            ..Default::default()
        };
        assert!(!g.taylor(6, 25, 0.15, false));
        let hits: Vec<_> = (0..25).filter(|&i| g.taylor(i, 25, 0.15, true)).collect();
        assert_eq!(hits, [6, 7, 9, 10, 12, 13, 15, 16, 18, 19]);
        g.last = Some([0., 0.3]);
        assert!(!g.taylor(8, 25, 0.15, true));
        Ok(())
    }
    #[test]
    #[ignore = "idle gfx1100, synthetic two-history Taylor and CFG test"]
    fn taylor_replay() -> Result<()> {
        crate::select_device(0)?;
        let mut h = Cache::new(
            StepCache::parse_options("taylor", Some(2.), Some(-0.25))?,
            257,
            33,
            25,
        )?;
        let values = |n, v: f32| DeviceBuffer::upload(&vec![v; n]);
        let mut v = values(257, 1.)?;
        let mut a = values(33, 2.)?;
        let neg = [values(257, -1.)?, values(33, 1.)?];
        assert!(h.forecast([&mut v, &mut a]).is_err());
        for j in 0..2 {
            v.write_slice(0, &vec![1. + j as f32; 257])?;
            a.write_slice(0, &vec![2. - j as f32; 33])?;
            h.0.as_mut()
                .unwrap()
                .snapshot([&v, &a], [Some(&neg[0]), Some(&neg[1])], 2.)?;
        }
        for step in [6, 7] {
            assert!(h.decide(step, 25).0);
            h.forecast([&mut v, &mut a])?;
            assert_eq!(super::super::download_finite(&v)?, vec![4.5; 257]);
            assert_eq!(super::super::download_finite(&a)?, vec![1.5; 33]);
        }
        assert!(!h.decide(8, 25).0);
        Ok(())
    }
    #[test]
    fn upstream_tea_schedule_and_av_gate() -> Result<()> {
        let mut g = Gate::default();
        assert!(!g.reuse(6, 25, 0.30));
        g.observe([10., 100., 15., 100.])?;
        let hits: Vec<_> = (0..25).filter(|&s| g.reuse(s, 25, 0.30)).collect();
        assert_eq!(hits, [6, 7, 9, 10, 12, 13, 15, 16, 18, 19]);
        g.observe([5., 100., 35., 100.])?;
        assert!(!g.reuse(10, 25, 0.30));
        g.observe([35., 100., 5., 100.])?;
        assert!(!g.reuse(10, 25, 0.30));
        g.observe([0., 0., 0., 0.])?;
        assert_eq!(g.last, Some([0., 0.]));
        assert!(g.observe([f64::NAN, 1., 0., 1.]).is_err());
        assert!(g.observe([1., -1., 0., 1.]).is_err());
        assert_eq!(StepCache::Off.bytes(3_349_536, 13_248, 25), 0);
        assert_eq!(
            StepCache::Tea(0.22).bytes(3_349_536, 13_248, 25),
            13_455_264
        );
        Ok(())
    }
    #[test]
    fn short_step_rules_and_request_isolation() {
        for (steps, expected) in [
            (4, vec![]),
            (5, vec![3]),
            (6, vec![3]),
            (8, vec![3, 5]),
            (11, vec![3, 5, 7, 9]),
            (12, vec![]),
        ] {
            let mut g = Gate {
                last: Some([0.15, 0.4]),
                ..Default::default()
            };
            assert_eq!(
                (0..steps)
                    .filter(|&s| g.reuse(s, steps, 0.15))
                    .collect::<Vec<_>>(),
                expected
            );
        }
        for t in [0., -1., f32::INFINITY, f32::NAN] {
            assert!(StepCache::Tea(t).validate().is_err());
        }
        assert!(!Gate::default().reuse(9, 25, 1.));
        assert!(Cache::new(StepCache::Off, 0, 0, 25).unwrap().0.is_none());
    }
    #[test]
    #[ignore = "idle gfx1100, deterministic synthetic predictions only"]
    fn tea_gpu_replay() -> Result<()> {
        use super::super::{download_finite, tela_video_euler};
        crate::select_device(0)?;
        let grid = tela_core::video::euler_grid(25, 6., 3.)?;
        for (nv, na, cfg) in [(257usize, 33usize, 2.0f32), (3_349_536, 13_248, 1.)] {
            let policy = StepCache::Tea(0.15);
            let mut history = Cache::new(policy, nv, na, 25)?;
            let values = |n, v: f32| DeviceBuffer::upload(&vec![v; n]);
            let pos = [values(nv, 1.)?, values(na, 1.)?];
            let neg = if cfg > 1. {
                Some([values(nv, 0.)?, values(na, 0.)?])
            } else {
                None
            };
            let latents = [values(nv, -1.)?, values(na, -1.)?];
            let bad = DeviceBuffer::upload(&[0u32])?;
            let mut hits = Vec::new();
            let mut expected = [-1f32; 2];
            for (step, t) in grid.iter().enumerate() {
                let (skip, metric) = history.decide(step, 25);
                if step == 6 {
                    assert_eq!(metric, Some([0., 1.]));
                    assert!(!skip);
                }
                if step == 7 {
                    assert_eq!(metric, Some([0., 0.]));
                    assert!(skip);
                }
                if step == 10 {
                    assert_eq!(metric, Some([1., 0.]));
                    assert!(!skip);
                }
                if skip {
                    hits.push(step + 1);
                } else {
                    // Make audio alone veto the first eligible reuse, then
                    // make video veto another after the consecutive cap.
                    if step == 5 {
                        pos[1].write_slice(0, &vec![2f32; na])?;
                    }
                    if step == 9 {
                        pos[0].write_slice(0, &vec![2f32; nv])?;
                    }
                    if step < 24 {
                        history.0.as_mut().unwrap().snapshot(
                            [&pos[0], &pos[1]],
                            [neg.as_ref().map(|n| &n[0]), neg.as_ref().map(|n| &n[1])],
                            cfg,
                        )?;
                    }
                }
                let ratio = t.next as f64 / t.video as f64;
                for j in 0..2 {
                    let gain = if j == 1 && step == 24 {
                        1. / t.audio_scale
                    } else {
                        1.
                    };
                    let a = ratio as f32;
                    let b = (1. - ratio) as f32;
                    checked(unsafe {
                        tela_video_euler(
                            latents[j].ptr,
                            pos[j].ptr,
                            neg.as_ref()
                                .map_or(std::ptr::null(), |v| v[j].ptr.cast_const()),
                            (latents[j].bytes / 4) as i32,
                            a,
                            b,
                            cfg,
                            gain,
                            bad.ptr,
                        )
                    })?;
                    let clean = if step >= if j == 0 { 9 } else { 5 } {
                        2. * cfg
                    } else {
                        cfg
                    };
                    expected[j] = (expected[j] * a + clean * b) * gain;
                    let mut end = [0f32; 1];
                    latents[j].download_at(latents[j].bytes - 4, &mut end)?;
                    assert!((end[0] - expected[j]).abs() < 2e-6);
                }
            }
            assert_eq!(hits, [8, 9, 12, 13, 15, 16, 18, 19]);
            for (x, want) in latents.iter().zip(expected) {
                assert!(download_finite(x)?.iter().all(|&v| v == want));
            }
            let mut status = [0u32];
            bad.download(&mut status)?;
            assert_eq!(status, [0]);
            let h = history.0.as_mut().unwrap();
            assert!(download_finite(&h.prev[1])?.iter().all(|&v| v == cfg * 2.));
            pos[0].write_at(pos[0].bytes - 4, &f32::NAN.to_ne_bytes())?;
            assert!(h
                .snapshot(
                    [&pos[0], &pos[1]],
                    [neg.as_ref().map(|n| &n[0]), neg.as_ref().map(|n| &n[1])],
                    cfg
                )
                .is_err());
            eprintln!(
                "TPES_TEA_REPLAY {}",
                serde_json::json!({"synthetic":true,"video_values":nv,"audio_values":na,"cfg":cfg,
                "steps":25,"cached_steps":hits,"audio_veto":true,"video_veto":true,"final_exact":true,"nonfinite_rejected":true})
            );
        }
        Ok(())
    }
}
