//! GPU path for the variable-length image/text prefix. F32 intermediates
//! carry BF16-rounded layer outputs. Keep them on device across all 50 layers.
pub mod qwen_weights;
mod reference;
mod sweep;
pub use sweep::{ImageSweep, SweepShape};
use crate::{hip_convrot_gemm_i8_pipeline, hip_convrot_prepare, hip_error, DeviceBuffer as Buffer};
pub use reference::{encode_canvas, encode_reference, encode_visual, encode_visual_pair, PictureFeatures, VisionFeatures};
use std::{ffi::c_void, ptr::null, sync::Arc};
use tela_core::{
    linear_bf16::{Bf16Matmul, LinearBf16},
    reference::VisionPrompt,
    MappedSafeTensors,
};
type Result<T> = std::result::Result<T, String>;
extern "C" {
    fn hip_edit_attention(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        o: *mut c_void,
        m: i32,
        h: i32,
        kv: i32,
        causal: i32,
    ) -> i32;
    fn hip_edit_norm(
        x: *const c_void,
        w: *const c_void,
        o: *mut c_void,
        m: i32,
        k: i32,
        eps: f32,
        pos: *const c_void,
        h: i32,
    ) -> i32;
    fn hip_edit_point(
        a: *const c_void,
        b: *const c_void,
        c: *const c_void,
        o: *mut c_void,
        n: i32,
        k: i32,
        mode: i32,
    ) -> i32;
    fn hip_edit_linear(
        x: *const c_void,
        w: *const c_void,
        b: *const c_void,
        o: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    fn hip_refiner_linear(
        x: *const c_void,
        w: *const c_void,
        b: *const c_void,
        o: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    fn hip_edit_split(
        x: *const c_void,
        y: *mut c_void,
        m: i32,
        n: i32,
        parts: i32,
        index: i32,
    ) -> i32;
}
fn check(rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(hip_error(rc))
    }
}
fn float_weights(st: &MappedSafeTensors, name: &str, n: usize) -> Result<Buffer> {
    let v = st.f32_any(name).map_err(|e| e.to_string())?;
    if v.len() != n {
        return Err(format!("bad tensor shape {name}"));
    }
    Buffer::upload(&v)
}
struct Matrix {
    data: Buffer,
    m: usize,
    k: usize,
}
impl Matrix {
    fn new(m: usize, k: usize) -> Result<Self> {
        if m == 0 || k == 0 || m.checked_mul(k).is_none_or(|n| n > i32::MAX as usize - 256) {
            return Err("invalid edit matrix dimensions".into());
        }
        Ok(Self {
            data: Buffer::new(m * k * 4)?,
            m,
            k,
        })
    }
    fn from(v: &[f32], k: usize) -> Result<Self> {
        if v.is_empty() || v.len() % k != 0 || v.len() > i32::MAX as usize - 256 {
            return Err("invalid edit input".into());
        }
        Ok(Self {
            data: Buffer::upload(v)?,
            m: v.len() / k,
            k,
        })
    }
    fn download(&self) -> Result<Vec<f32>> {
        let mut out = vec![0f32; self.m * self.k];
        self.data.download(&mut out)?;
        Ok(out)
    }
    fn part(&self, parts: usize, index: usize) -> Result<Self> {
        let y = Self::new(self.m, self.k / parts)?;
        check(unsafe {
            hip_edit_split(
                self.data.ptr,
                y.data.ptr,
                self.m as i32,
                y.k as i32,
                parts as i32,
                index as i32,
            )
        })?;
        Ok(y)
    }
    fn norm(
        &self,
        st: &MappedSafeTensors,
        name: &str,
        eps: f32,
        heads: usize,
        pos: Option<&Buffer>,
    ) -> Result<Self> {
        let cols = self.k / heads;
        if self.k % heads != 0 || pos.is_some() && cols != 128 {
            return Err("invalid norm shape".into());
        }
        let w = float_weights(st, name, cols)?;
        let out = Self::new(self.m, self.k)?;
        check(unsafe {
            hip_edit_norm(
                self.data.ptr,
                w.ptr,
                out.data.ptr,
                (self.m * heads) as i32,
                cols as i32,
                eps,
                pos.map_or(null(), |p| p.ptr),
                heads as i32,
            )
        })?;
        Ok(out)
    }
    fn accumulate(&mut self, b: &Self, mode: i32) -> Result<()> {
        if self.m != b.m || self.k != b.k {
            return Err("mismatched residual".into());
        }
        check(unsafe {
            hip_edit_point(
                self.data.ptr,
                b.data.ptr,
                null(),
                self.data.ptr,
                (self.m * self.k) as i32,
                self.k as i32,
                mode,
            )
        })
    }
    fn attention(&self, k: &Self, v: &Self, causal: bool) -> Result<Self> {
        if self.k % 128 != 0
            || k.k % 128 != 0
            || self.k % k.k != 0
            || self.m != k.m
            || k.m != v.m
            || k.k != v.k
        {
            return Err("bad attention dimensions".into());
        }
        let out = Self::new(self.m, self.k)?;
        check(unsafe {
            hip_edit_attention(
                self.data.ptr,
                k.data.ptr,
                v.data.ptr,
                out.data.ptr,
                self.m as i32,
                (self.k / 128) as i32,
                (k.k / 128) as i32,
                causal as i32,
            )
        })?;
        Ok(out)
    }
    fn dense(&self, st: &MappedSafeTensors, prefix: &str, n: usize) -> Result<Self> {
        let name = format!("{prefix}.weight");
        let w = st.bytes(&name).map_err(|e| e.to_string())?;
        if w.len() != n * self.k * 2 || st.meta(&name).unwrap().dtype != tela_core::Dtype::BF16 {
            return Err(format!("expected bf16 {name}"));
        }
        let w = Buffer::upload(w)?;
        let name = format!("{prefix}.bias");
        let b = if st.has(&name) {
            Some(float_weights(st, &name, n)?)
        } else {
            None
        };
        let out = Self::new(self.m, n)?;
        check(unsafe {
            hip_refiner_linear(
                self.data.ptr,
                w.ptr,
                b.as_ref().map_or(null(), |v| v.ptr),
                out.data.ptr,
                self.m as i32,
                n as i32,
                self.k as i32,
            )
        })?;
        Ok(out)
    }
    fn int8(&self, st: &MappedSafeTensors, name: &str, weights: &[i8], n: usize) -> Result<Self> {
        if self.k % 256 != 0 || weights.len() != n * self.k {
            return Err(format!("invalid projection {name}"));
        }
        let sx = Buffer::new(self.m * 4)?;
        let q = Buffer::new(self.m * self.k)?;
        let xr = Buffer::new(self.m * self.k * 8)?;
        check(unsafe {
            hip_convrot_prepare(
                self.data.ptr.cast(),
                null(),
                xr.ptr.cast(),
                self.m as i32,
                self.k as i32,
                q.ptr,
                sx.ptr.cast(),
            )
        })?;
        drop(xr);
        let w = Buffer::upload(weights)?;
        let sw = float_weights(st, &format!("{name}.weight_scale"), n)?;
        let acc = Self::new(self.m, n)?;
        check(unsafe {
            hip_convrot_gemm_i8_pipeline(
                q.ptr,
                w.ptr,
                acc.data.ptr,
                self.m as i32,
                n as i32,
                self.k as i32,
            )
        })?;
        let out = Self::new(self.m, n)?;
        check(unsafe {
            hip_edit_point(
                acc.data.ptr,
                sx.ptr,
                sw.ptr,
                out.data.ptr,
                (self.m * n) as i32,
                n as i32,
                3,
            )
        })?;
        Ok(out)
    }
}

pub fn encode(
    embeds: &[f32],
    prompt: &VisionPrompt,
    te: &MappedSafeTensors,
    dit: &MappedSafeTensors,
    layers: usize,
    provider: impl FnMut(usize) -> Result<Vec<Arc<Vec<i8>>>>,
) -> Result<Vec<f32>> {
    encode_with_video_lora(embeds,prompt,te,dit,layers,provider,None)
}

pub fn encode_with_video_lora(
    embeds: &[f32], prompt: &VisionPrompt, te:&MappedSafeTensors, dit:&MappedSafeTensors,
    layers:usize,provider:impl FnMut(usize)->Result<Vec<Arc<Vec<i8>>>>,
    lora:Option<&crate::video_lora::Adapter>,
)->Result<Vec<f32>> {
    let hidden=crate::measure::timed(|c|&mut c.text,||qwen(embeds,prompt,te,layers,provider))?;
    crate::measure::timed(|c|&mut c.refiner,||refine(hidden,dit,lora)?.download())
}

fn qwen(
    embeds: &[f32],
    prompt: &VisionPrompt,
    te: &MappedSafeTensors,
    layers: usize,
    mut provider: impl FnMut(usize) -> Result<Vec<Arc<Vec<i8>>>>,
) -> Result<Matrix> {
    if embeds.len() != prompt.positions.len() * 5120 || prompt.positions.len() > 1536 {
        return Err("invalid vision positions".into());
    }
    let positions: Vec<i32> = prompt
        .positions
        .iter()
        .flatten()
        .map(|&x| x as i32)
        .collect();
    let positions = Buffer::upload(&positions)?;
    let mut inputs = embeds.to_vec();
    prompt.embed(&mut inputs);
    let mut x = Matrix::from(&inputs, 5120)?;
    check(unsafe {
        hip_edit_point(
            x.data.ptr,
            null(),
            null(),
            x.data.ptr,
            inputs.len() as i32,
            5120,
            0,
        )
    })?;
    for i in 0..layers {
        let w = provider(i)?;
        if w.len() != 7 {
            return Err("incomplete Qwen layer".into());
        }
        let p = format!("model.layers.{i}");
        let linear = |a: &Matrix, index: usize, name: &str, n: usize| {
            a.int8(te, &format!("{p}.{name}"), &w[index], n)
        };
        {
            let h = x.norm(te, &format!("{p}.input_layernorm.weight"), 1e-6, 1, None)?;
            let q = linear(&h, 0, "self_attn.q_proj", 8192)?.norm(
                te,
                &format!("{p}.self_attn.q_norm.weight"),
                1e-6,
                64,
                Some(&positions),
            )?;
            let k = linear(&h, 1, "self_attn.k_proj", 1024)?.norm(
                te,
                &format!("{p}.self_attn.k_norm.weight"),
                1e-6,
                8,
                Some(&positions),
            )?;
            let v = linear(&h, 2, "self_attn.v_proj", 1024)?;
            x.accumulate(
                &linear(&q.attention(&k, &v, true)?, 3, "self_attn.o_proj", 5120)?,
                1,
            )?;
        }
        let h = x.norm(
            te,
            &format!("{p}.post_attention_layernorm.weight"),
            1e-6,
            1,
            None,
        )?;
        let mut mid = linear(&h, 4, "mlp.gate_proj", 25600)?;
        mid.accumulate(&linear(&h, 5, "mlp.up_proj", 25600)?, 2)?;
        x.accumulate(&linear(&mid, 6, "mlp.down_proj", 5120)?, 1)?;
        if i < 3 {
            for span in &prompt.spans {
                let base = span.start * 5120;
                let deep = &span.deep[i];
                if base + deep.len() > inputs.len() {
                    return Err("invalid visual span".into());
                }
                let feature = Buffer::upload(deep)?;
                let dst = unsafe { x.data.ptr.cast::<f32>().add(base).cast() };
                check(unsafe {
                    hip_edit_point(dst, feature.ptr, null(), dst, deep.len() as i32, 5120, 1)
                })?;
            }
        }
    }
    Ok(x)
}

fn refine(x: Matrix, dit: &MappedSafeTensors, lora:Option<&crate::video_lora::Adapter>) -> Result<Matrix> {
    let root = ["", "model.diffusion_model.", "diffusion_model."]
        .into_iter().find(|p| dit.has(&format!("{p}condition_proj.weight")))
        .ok_or("missing condition_proj.weight")?;
    let mut x = x.dense(dit, &format!("{root}condition_proj"), 5376)?;
    for i in 0..2 {
        let p = format!("{root}token_refiner.blocks.{i}");
        let project = |input:&Matrix, index:usize| -> Result<Matrix> {
            let (field,n,k)=tela_core::video::LINEARS[index];
            if input.k!=k {return Err("refiner input width mismatch".into());}
            let mut out=input.dense(dit,&format!("{p}.{field}"),n)?;
            if let Some(adapter)=lora {
                adapter.upload(true,i,index)?.refiner(&input.data,&mut out.data,input.m)?;
            }
            Ok(out)
        };
        let qkv=project(&x.norm(dit, &format!("{p}.norm1.weight"), 1e-5, 1, None)?,0)?;
        let q = qkv
            .part(3, 0)?
            .norm(dit, &format!("{p}.attn.q_norm.weight"), 1e-5, 56, None)?;
        let k = qkv
            .part(3, 1)?
            .norm(dit, &format!("{p}.attn.k_norm.weight"), 1e-5, 56, None)?;
        let a = q.attention(&k, &qkv.part(3, 2)?, false)?;
        x.accumulate(&project(&a,1)?, 1)?;
        let gu=project(&x.norm(dit, &format!("{p}.norm2.weight"), 1e-5, 1, None)?,2)?;
        let mut gate = gu.part(2, 0)?;
        gate.accumulate(&gu.part(2, 1)?, 2)?;
        x.accumulate(&project(&gate,3)?, 1)?;
    }
    x.norm(dit, &format!("{root}token_refiner.final_norm.weight"), 1e-5, 1, None)
}

struct Patch {
    w: Buffer,
    b: Buffer,
}
impl Bf16Matmul for Patch {
    fn forward(&self, x: &[f32], m: usize) -> Result<Vec<f32>> {
        // The edit sequence limit belongs to the caller. A text-only image
        // can use more patches, subject to the kernel's grid and index sizes.
        if m == 0 || m > (i32::MAX as usize - 256) / 5376 || x.len() != 96 * m {
            return Err("invalid image patch rows".into());
        }
        let input = Buffer::upload(x)?;
        let y = Matrix::new(m, 5376)?;
        check(unsafe {
            hip_edit_linear(
                input.ptr, self.w.ptr, self.b.ptr, y.data.ptr, m as i32, 5376, 96,
            )
        })?;
        y.download()
    }
}
pub fn patch_projection(st: &MappedSafeTensors) -> Result<LinearBf16> {
    let w = float_weights(st, "video_patch_proj.weight", 96 * 5376)?;
    let b = float_weights(st, "video_patch_proj.bias", 5376)?;
    Ok(LinearBf16::with_backend(
        Arc::new(Patch { w, b }),
        None,
        5376,
        96,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "ROCm GPU: exact constant-key expectations for both attention layouts"]
    fn edit_attention_boundaries() -> Result<()> {
        for m in [1, 9, 65] {
            for (heads, kv, causal) in [(64, 8, true), (56, 56, false)] {
                let q = Matrix::from(&vec![0.; m * heads * 128], heads * 128)?;
                let k = Matrix::from(&vec![0.; m * kv * 128], kv * 128)?;
                let v: Vec<_> = (0..m * kv * 128)
                    .map(|i| (i / (kv * 128) + i / 128 % kv) as f32)
                    .collect();
                let v = Matrix::from(&v, kv * 128)?;
                let result = q.attention(&k, &v, causal)?.download()?;
                for (i, values) in result.chunks_exact(128).enumerate() {
                    let row = i / heads;
                    let h = (i % heads) / (heads / kv);
                    let mean = h as f32 + (if causal { row } else { m - 1 }) as f32 * 0.5;
                    assert!(
                        values.iter().all(|&v| v == mean),
                        "rows {m} at {i} expected {mean} got {}",
                        values[0]
                    );
                }
            }
        }
        Ok(())
    }
}

extern "C" {
    fn hip_edit_curve(
        curve: *const c_void,
        w: *const c_void,
        b: *const c_void,
        out: *mut c_void,
        n: i32,
    ) -> i32;
    fn hip_edit_final_norm(
        x: *const c_void,
        norm: *const c_void,
        affine: *const c_void,
        y: *mut c_void,
        rows: i32,
        cols: i32,
        eps: f32,
    ) -> i32;
    fn hip_edit_head(
        data: *const c_void,
        factors: *const c_void,
        out: *mut c_void,
        width: i32,
    ) -> i32;
}

/// Both target modulation and the reference's independent time slot run on HIP.
pub struct OutputOps;
impl tela_core::image_model::OutputDevice for OutputOps {
    fn project(&self, curve: &[f32], w: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        if curve.len() != 8 || w.len() != 8 * b.len() || b.is_empty() || b.len() > 96768 {
            return Err("invalid AdaLN weights".into());
        }
        let (curve, w, bias) = (
            Buffer::upload(curve)?,
            Buffer::upload(w)?,
            Buffer::upload(b)?,
        );
        let output = Matrix::new(1, b.len())?;
        check(unsafe {
            hip_edit_curve(curve.ptr, w.ptr, bias.ptr, output.data.ptr, b.len() as i32)
        })?;
        output.download()
    }
    fn output(
        &self,
        x: &[f32],
        norm: &[f32],
        affine: &[f32],
        w: &[f32],
        b: &[f32],
        factors: &[f32],
        eps: f32,
    ) -> Result<Vec<f32>> {
        if norm.len() != 5376
            || affine.len() != 2 * 5376
            || w.len() != 6 * 96 * 5376
            || b.len() != 6 * 96
            || factors.len() != 6
        {
            return Err("invalid PDD parameters".into());
        }
        let h = Matrix::from(x, 5376)?;
        let a = Buffer::upload(affine)?;
        let n = Buffer::upload(norm)?;
        let input = Matrix::new(h.m, 5376)?;
        check(unsafe {
            hip_edit_final_norm(
                h.data.ptr,
                n.ptr,
                a.ptr,
                input.data.ptr,
                h.m as i32,
                5376,
                eps,
            )
        })?;
        let factors = Buffer::upload(factors)?;
        let blend = |data: &[f32]| -> Result<Buffer> {
            let all = Buffer::upload(data)?;
            let fused = Buffer::new(data.len() / 6 * 4)?;
            check(unsafe {
                hip_edit_head(all.ptr, factors.ptr, fused.ptr, (data.len() / 6) as i32)
            })?;
            Ok(fused)
        };
        let w = blend(w)?;
        let b = blend(b)?;
        let vel = Matrix::new(h.m, 96)?;
        check(unsafe {
            hip_edit_linear(
                input.data.ptr,
                w.ptr,
                b.ptr,
                vel.data.ptr,
                h.m as i32,
                96,
                5376,
            )
        })?;
        vel.download()
    }
}

#[cfg(test)]
mod parity {
    use super::*;
    use std::{env, path::Path};
    use tela_core::{image_model::OutputDevice, SafeTensors};

    type TestResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;
    fn fixture(name: &str) -> TestResult<SafeTensors> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../reference/fixtures");
        Ok(SafeTensors::open(root.join(format!("{name}.safetensors")))?)
    }
    fn error(label: &str, got: &[f32], reference: &[f32]) -> f64 {
        assert_eq!(got.len(), reference.len());
        let (mut diff, mut norm, mut max, mut exact) = (0., 0., 0f64, 0);
        for (&v, &r) in got.iter().zip(reference) {
            assert!(v.is_finite() && r.is_finite(), "non-finite {label}");
            let d = v as f64 - r as f64;
            diff += d * d;
            norm += (r as f64).powi(2);
            max = max.max(d.abs());
            exact += usize::from(v.to_bits() == r.to_bits());
        }
        assert!(norm > 0.);
        let rel = (diff / norm).sqrt();
        eprintln!(
            "{label} rel_l2={rel:.8e} max_abs={max:.8e} exact={exact}/{}",
            got.len()
        );
        rel
    }

    // Each stage starts at the stored input, so earlier roundoff cannot mask
    // a fault in a later stage. No model computation runs on the host.
    #[test]
    #[ignore = "requires an idle ROCm GPU, TELA_TEXT_ENCODER and TELA_IMAGE_DIT"]
    fn image_conditioning_fixtures() -> TestResult<()> {
        crate::select_device(0)?;
        let dit = MappedSafeTensors::open(env::var("TELA_IMAGE_DIT")?)?;
        let f = fixture("adaln_curve")?;
        let (w, b) = (f.f32("w")?, f.f32("b")?);
        let mut modulation = Vec::new();
        for curve in f.f32("curve")?.chunks_exact(8) {
            modulation.extend(OutputOps.project(curve, &w, &b)?);
        }
        let ada = error("AdaLN", &modulation, &f.f32("mod")?);

        // The image fixture stores the hidden rows *after* the two DiT blocks
        // and the velocity for the base head alone, at sigma = pdd_sigmas[2].
        let f = fixture("image_model")?;
        let curve = tela_core::adaln::sample_curve(
            &dit.f32_any("adaln_t_table")?,
            1. - tela_core::image_model::pdd_sigma(2),
        );
        let affine = OutputOps.project(
            &curve,
            &dit.f32_any("final_layer.adaln_proj.linear.weight")?,
            &dit.f32_any("final_layer.adaln_proj.linear.bias")?,
        )?;
        let h = f.f32("h_packed")?;
        let text_rows = f.f32("text")?.len() / 5120;
        let vel = OutputOps.output(
            &h[text_rows * 5376..],
            &dit.f32_any("final_layer.norm.weight")?,
            &affine,
            &dit.f32_any("final_layer.video_out.weight")?,
            &dit.f32_any("final_layer.video_out.bias")?,
            &[0.; 6],
            1e-5,
        )?;
        let out: Vec<_> = tela_core::model::unpatchify(&vel, 4, 4)
            .into_iter()
            .map(|x| -x)
            .collect();
        let head = error("PDD base", &out, &f.f32("velocity")?);

        let f = fixture("refiner")?;
        let text = refine(Matrix::from(&f.f32("states")?, 5120)?, &dit,None)?.download()?;
        let refiner = error("BF16 refiner", &text, &f.f32("text")?);

        let f = fixture("text_encoder")?;
        let te = MappedSafeTensors::open(env::var("TELA_TEXT_ENCODER")?)?;
        let mut prompt = VisionPrompt::default();
        let ids: Vec<u32> = f.i32("ids")?.into_iter().map(|id| id as u32).collect();
        prompt.text(&ids);
        let table = te.bytes("model.embed_tokens.weight")?;
        let mut embeds = Vec::new();
        for id in ids {
            let start = id as usize * 5120 * 2;
            for pair in table[start..start + 5120 * 2].chunks_exact(2) {
                embeds.push(tela_core::safetensors::bf16_to_f32(u16::from_le_bytes([
                    pair[0], pair[1],
                ])));
            }
        }
        let hidden = qwen(&embeds, &prompt, &te, 50, |i| {
            [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ]
            .iter()
            .map(|name| {
                let w = te
                    .i8(&format!("model.layers.{i}.{name}.weight"))
                    .map_err(|e| e.to_string())?;
                Ok(Arc::new(w.to_vec()))
            })
            .collect()
        })?
        .download()?;
        let tower = error("INT8 Qwen 50", &hidden, &f.f32("hidden")?);
        assert!(ada < 1e-6 && head < 0.01 && refiner < 0.05 && tower < 0.05);
        Ok(())
    }
}
