//! Opt-in per-request wall clock. No device fences and no prompt or path data.
use super::{
    residency::{Counters, Memory},
    ImageRequest,
};
use serde_json::{json, Value};
use std::time::Instant;
use tela_core::reference::{RefLatent, VisionPrompt};
use tela_hip::dev_block::{DitKernels, ImagePlan};

pub(super) struct Profile {
    pub wall: Instant,
    start: Counters,
    at: Instant,
    scope: Option<tela_hip::measure::Scope>,
    data: Option<Value>,
}
impl Profile {
    pub fn new(wall: Instant, memory: &Memory, req: &ImageRequest) -> Self {
        let enabled = std::env::var("TELA_IMAGE_PROFILE").is_ok_and(|v| v == "1");
        Self::start(wall, memory, req, enabled)
    }
    fn start(wall: Instant, memory: &Memory, req: &ImageRequest, enabled: bool) -> Self {
        Self {
            wall,
            at: wall,
            start: memory.counters(),
            scope: enabled.then(tela_hip::measure::Scope::start),
            data: enabled.then(|| {
                json!({
                    "schema":1,"size":[req.width,req.height],"resident":memory.resident,
                    "noise_family":match req.noise {tela_core::noise::Noise::Gaussian(_)=>"gaussian",tela_core::noise::Noise::Uniform(_)=>"uniform"},
                    "ref_edge_cap":req.ref_area_mp.is_none().then_some(req.ref_edge),"ref_area_mp":req.ref_area_mp,"blocks":req.blocks,"te_layers":req.te_layers,
                    "steps":req.schedule.steps(),"solver":format!("{:?}",req.schedule.solver),
                    "block_trace":std::env::var("TELA_BLOCK_TRACE").is_ok(),
                    "sync_block":std::env::var("TELA_SYNC_BLOCK").is_ok(),"stages_us":{}
                })
            }),
        }
    }
    pub fn transfers(&self) -> Option<tela_hip::measure::Counters> {
        self.scope.as_ref().map(|scope| scope.snapshot())
    }
    pub fn enabled(&self) -> bool {
        self.data.is_some()
    }
    pub fn mark(&mut self, name: &str) {
        if let Some(d) = &mut self.data {
            let now = Instant::now();
            d["stages_us"][name] = json!(now.duration_since(self.at).as_micros());
            self.at = now;
        }
    }
    pub fn record(&mut self, key: &str, value: impl FnOnce() -> Value) {
        if let Some(d) = &mut self.data {
            d[key] = value();
        }
    }
    pub fn layout(
        &mut self,
        vision: &VisionPrompt,
        refs: &[RefLatent],
        target: usize,
        plan: ImagePlan,
    ) {
        self.record("layout", || {
            let visual: usize = vision.spans.iter().map(|p| p.height * p.width).sum();
            let reference: usize = refs.iter().map(|r| r.height * r.width / 4).sum();
            let sizes: Vec<_> = refs.iter().map(|r| [r.width * 16, r.height * 16]).collect();
            let delimiters = 2 * vision.spans.len();
            json!({"condition_tokens":vision.ids.len(),"visual_tokens":visual,"vision_delimiters":delimiters,
                  "text_including_labels":vision.ids.len()-visual-delimiters,"reference_sizes":sizes,
                  "reference_rows":reference,"target_rows":target,"joint_rows":plan.rows(),"padded_rows":plan.padded_rows(),
                  "image_workspace":plan.workspace(),"direct_tiles":plan.direct_tiles(),"tile_rows":plan.tile_rows(),"compact":plan.compact(),"scratch_bytes":plan.bytes()})
        });
    }
    /// Content equality across fresh and cached edits, without storing text,
    /// token IDs, source paths, seeds or the embedding/latent values.
    pub fn conditioning(&mut self, states: &[f32], refs: &[RefLatent]) {
        if refs.is_empty() {
            return;
        }
        self.record("edit_inputs",|| {
            use sha2::{Digest,Sha256};
            let mut latents=Sha256::new();
            for r in refs {
                latents.update((r.width as u64).to_le_bytes());
                latents.update((r.height as u64).to_le_bytes());
                latents.update(bytemuck::cast_slice::<f32,u8>(&r.values));
            }
            json!({"condition_sha256":format!("{:x}",Sha256::digest(bytemuck::cast_slice::<f32,u8>(states))),
                "augmented_references_sha256":format!("{:x}",latents.finalize())})
        });
    }
    pub fn kernels(&mut self, k: DitKernels, w4a8: bool, packed: bool) {
        self.record("kernels", || {
            json!({"fast_rot":k.fast_rotation,"fused_projection":k.fused_projection,"gemm":format!("{:?}",k.gemm),
            "attention":k.attention.name(),"w4a8":w4a8,"packed":packed})
        });
    }
    pub fn finish(self, memory: &Memory) -> Option<Value> {
        let mut d = self.data?;
        d["engine_us"] = json!(self.at.duration_since(self.wall).as_micros());
        let c = self.scope.as_ref()?.snapshot();
        d["transfers"] = json!({"h2d_bytes":c.h2d,"d2h_bytes":c.d2h});
        // Subsets of stages_us, never added to their parents.
        d["detail_us"] = json!({"reference_preprocess":c.reference_preprocess.as_micros(),
            "vision_encoder":c.vision.as_micros(),"reference_vae":c.reference_vae.as_micros(),
            "text_encoder":c.text.as_micros(),"text_refiner":c.refiner.as_micros()});
        d["cache"] = memory.report(&self.start);
        if let Some(metrics) = projection_metrics(&d) {
            d["tpes_v02"] = metrics;
        }
        super::log(format!("TELA_IMAGE_PROFILE_V1 {d}"));
        Some(d)
    }
}

/// Useful projection operations per *sampling* second, not a kernel rate.
/// Invalid or missing counters, bypassed renders and traces cannot be baselines.
fn projection_metrics(d: &Value) -> Option<Value> {
    if d["block_trace"] != false || d["sync_block"] != false {
        return None;
    }
    let rows = d["layout"]["joint_rows"].as_u64()?;
    let sw = &d["sweep"];
    let calls = sw["block_calls"].as_u64()?;
    let us = d["stages_us"]["sampling"].as_u64()?;
    if rows == 0
        || us == 0
        || calls == 0
        || calls
            != d["blocks"]
                .as_u64()?
                .checked_mul(sw["evaluations"].as_u64()?)?
    {
        return None;
    }
    let weights = super::SPECS
        .iter()
        .map(|&(_, n, k)| (n * k) as u64)
        .sum::<u64>();
    let ops = (2 * weights).checked_mul(rows)?.checked_mul(calls)?;
    let hits = sw["vram_hits"].as_u64()?;
    let valid = hits
        .checked_add(sw["host_hits"].as_u64()?)?
        .checked_add(sw["source_loads"].as_u64()?)?
        == calls;
    Some(
        json!({"projection_ops":ops,"dept_tops":ops as f64 / us as f64 / 1e6,
        "attention_qk_pv_ops":4 * rows * rows * tela_hip::dev_block::INNER as u64 * calls,
        "sweep_identity":valid,"vram_hit_rate":valid.then(||hits as f64 / calls as f64)}),
    )
}

#[cfg(test)]
mod tests {
    use super::super::{ram::HostCache, request::Options};
    use super::*;
    #[test]
    fn throughput_uses_actual_rows_actual_evaluations_and_excludes_trace() {
        let mut d = json!({"block_trace":false,"sync_block":false,"blocks":50,
            "layout":{"joint_rows":4300,"padded_rows":4352},"stages_us":{"sampling":104970000},
            "sweep":{"block_calls":300,"evaluations":6,"vram_hits":294,"host_hits":5,"source_loads":1,"bypasses":6}});
        let p = projection_metrics(&d).unwrap();
        assert_eq!(p["projection_ops"], 2u64 * 4300 * 385351680 * 300);
        assert_eq!(p["vram_hit_rate"], 0.98);
        d["sweep"]["source_loads"] = json!(50);
        assert!(projection_metrics(&d).unwrap()["vram_hit_rate"].is_null());
        d["block_trace"] = json!(true);
        assert!(projection_metrics(&d).is_none());
        d["block_trace"] = json!(false);
        d["sweep"]["evaluations"] = json!(5);
        assert!(projection_metrics(&d).is_none());
    }
    #[test]
    fn edit_digests_split_text_and_ordered_augmented_references() {
        let mem = Memory::new(
            HostCache::from_args(&["--ram-budget".into(), "0".into()], true).unwrap(),
            true,
        );
        let req = Options::default().validate(false).unwrap();
        let capture = |states: &[f32], refs: &[RefLatent]| {
            let mut profile = Profile::start(Instant::now(), &mem, &req, true);
            profile.conditioning(states, refs);
            profile.data.unwrap()["edit_inputs"].clone()
        };
        let make = |v| RefLatent {
            width: 2,
            height: 2,
            values: vec![v; 96],
        };
        let mut refs = [make(0.5), make(0.75)];
        let a = capture(&[1., 2.], &refs);
        assert_eq!(a, capture(&[1., 2.], &refs));
        let b = capture(&[1., 3.], &refs);
        assert_ne!(a["condition_sha256"], b["condition_sha256"]);
        assert_eq!(
            a["augmented_references_sha256"],
            b["augmented_references_sha256"]
        );
        refs.reverse();
        let c = capture(&[1., 2.], &refs);
        assert_ne!(
            a["augmented_references_sha256"],
            c["augmented_references_sha256"]
        );
        assert!(capture(&[1., 2.], &[]).is_null());
    }
    #[test]
    fn image_report_is_private_and_request_local() {
        let mut mem = Memory::new(
            HostCache::from_args(&["--ram-budget".into(), "0".into()], true).unwrap(),
            true,
        );
        let req = Options {
            prompt: "not-for-profiles".into(),
            width: 1088,
            height: 1920,
            ..Default::default()
        }
        .validate(false)
        .unwrap();
        mem.host.read_bytes = 500;
        mem.host.projection_wait = std::time::Duration::from_micros(400);
        let mut profile = Profile::start(Instant::now(), &mem, &req, true);
        profile.mark("inputs");
        let mut vision = VisionPrompt::default();
        vision.text(&[77; 68]);
        vision
            .picture(
                10,
                10,
                vec![0.; 512000],
                std::array::from_fn(|_| vec![0.; 512000]),
            )
            .unwrap();
        profile.layout(
            &vision,
            &[RefLatent {
                width: 20,
                height: 20,
                values: vec![],
            }],
            2040,
            ImagePlan::new(2310, true).unwrap(),
        );
        profile.mark("sample");
        mem.host.read_bytes += 100;
        mem.host.projection_wait += std::time::Duration::from_micros(91);
        let v = profile.finish(&mem).unwrap();
        assert_eq!(v["cache"]["text_file_read_bytes"], 100);
        assert_eq!(v["cache"]["text_prefetch_wait_us"], 91);
        let layout = &v["layout"];
        assert_eq!(layout["reference_sizes"], json!([[320, 320]]));
        assert_eq!(layout["visual_tokens"], 100);
        assert_eq!(layout["text_including_labels"], 68);
        assert_eq!(layout["padded_rows"], 2368);
        assert_eq!(layout["joint_rows"], 2310);
        assert!(!v.to_string().contains("not-for-profiles"));
        assert!(Profile::start(Instant::now(), &mem, &req, false)
            .finish(&mem)
            .is_none());
    }
}
