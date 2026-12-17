//! LightX2V FL2VA and Pika Flex Ref2VA Comfy exports. Scope is intentionally
//! explicit: one BF16 branch, 50 DiT and two token-refiner blocks. The
//! checkpoint's internal rank-32 quantization residual is independent.
//! Reference: Tela 5ace00d models/h3/dit.cpp, lora/stack.cpp, lora/branch.cu.
use crate::{hip_error, DeviceBuffer};
use std::{ffi::c_void, path::Path, rc::Rc};
use tela_core::{
    video::{VideoDit, BLOCKS, LINEARS},
    Dtype, MappedSafeTensors,
};

type Result<T> = std::result::Result<T, String>;
const REFINERS: usize = 2;
const RANK: [usize; 4] = [384, 128, 128, 128];
pub const LIGHTX_NAMES: [&str; 2] = [
    "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
    "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
];

pub const PIKA_NAME: &str = "pika_h3_flex_ref2va_v1_bf16.safetensors";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Recipe {
    LightX2V,
    Pika,
}
impl Recipe {
    pub fn identify(path: &str) -> Result<(Self, &'static str)> {
        let name = path.rsplit(['/', '\\']).next().unwrap_or("");
        if name.eq_ignore_ascii_case(PIKA_NAME) {
            return Ok((Self::Pika, PIKA_NAME));
        }
        LIGHTX_NAMES
            .into_iter()
            .find(|known| name.eq_ignore_ascii_case(known))
            .map(|name| (Self::LightX2V, name))
            .ok_or_else(|| {
                "expected LightX2V FL2VA 8-step v1.0 or Pika Flex Ref2VA 6-step v1 BF16 adapter"
                    .into()
            })
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::LightX2V => "lightx2v-fl2va-v1-8step",
            Self::Pika => "pika-flex-ref2va-v1-6step",
        }
    }
    pub fn steps(self) -> usize {
        match self {
            Self::LightX2V => 8,
            Self::Pika => 6,
        }
    }
    pub fn shift(self) -> [f32; 2] {
        match self {
            Self::LightX2V => [6., 3.],
            Self::Pika => tela_core::video::PIKA_SHIFT,
        }
    }
    pub fn sampler(self) -> &'static str {
        match self {
            Self::LightX2V => "euler",
            Self::Pika => "lcm",
        }
    }
    pub fn check(
        self,
        steps: usize,
        shift: [f32; 2],
        cfg: f32,
        cache: crate::video_forward::StepCache,
        role: Option<&str>,
    ) -> Result<()> {
        if env!("TELA_COMPILED_ARCH") != "gfx1100" {
            return Err("video BF16 branch requires gfx1100".into());
        }
        let compatible = match self {
            Self::LightX2V => matches!(role, None | Some("fl2va")),
            Self::Pika => role == Some("ref2va"),
        };
        if steps != self.steps()
            || shift != self.shift()
            || cfg != 1.
            || cache != crate::video_forward::StepCache::Off
            || !compatible
        {
            let hint=match self {
                Self::LightX2V=>"LightX2V requires FL2VA, Euler 8 steps, shift 6/3, CFG 1 and step-cache off",
                Self::Pika=>"Pika Flex requires Ref2VA references, LCM 6 steps, shift 12/3, CFG 1 and step-cache off",
            };
            return Err(hint.into());
        }
        Ok(())
    }
    pub fn factor(self, strength: f32) -> Result<f32> {
        // stack.cpp parse_lora_entry uses rank when neither tensor alpha nor
        // lora_alpha is present. Pika v1's export has the scale baked in.
        let scale = match self {
            Self::LightX2V => strength / 16.,
            Self::Pika => strength,
        };
        if !scale.is_finite() || scale <= 0. {
            return Err("expected finite positive LoRA scale".into());
        }
        Ok(scale)
    }
}

pub struct Adapter {
    map: MappedSafeTensors,
    strength: f32,
    recipe: Recipe,
    pub variant: &'static str,
}
impl Adapter {
    pub fn open(path: &Path, strength: f32) -> Result<Self> {
        let (recipe, variant) =
            Recipe::identify(path.file_name().and_then(|s| s.to_str()).unwrap_or(""))?;
        recipe.factor(strength)?;
        let map = MappedSafeTensors::open(path).map_err(|e| e.to_string())?;
        let adapter = Self {
            map,
            strength,
            recipe,
            variant,
        };
        adapter.validate()?;
        Ok(adapter)
    }
    pub fn recipe(&self) -> Recipe {
        self.recipe
    }
    pub fn tensor_count(&self) -> usize {
        self.map.tensor_count()
    }
    pub fn strength(&self) -> f32 {
        self.strength
    }
    /// The CLI stores the final refined prompt. Only these eight projections
    /// from the external file participate. Compute this on demand so renders
    /// without a cache directory do not pay for a second read of the factors.
    pub fn refiner_fingerprint(&self) -> Result<[u8; 32]> {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new()
            .chain_update(match self.recipe {
                Recipe::LightX2V => "lightx2v-fl2va/refiner-ordered-bf16/v1",
                Recipe::Pika => "pika-flex-ref2va/refiner-ordered-bf16/v1",
            })
            .chain_update(self.variant.as_bytes())
            .chain_update(self.strength.to_bits().to_le_bytes());
        for layer in 0..REFINERS {
            for proj in 0..LINEARS.len() {
                let stem = Self::stem(true, layer, proj);
                for suffix in ["lora_A.weight", "lora_B.weight", "alpha"] {
                    if suffix == "alpha" && self.recipe == Recipe::Pika {
                        continue;
                    }
                    let name = format!("{stem}.{suffix}");
                    let bytes = self.map.bytes(&name).map_err(|e| e.to_string())?;
                    hash.update(name.as_bytes());
                    hash.update((bytes.len() as u64).to_le_bytes());
                    hash.update(bytes);
                }
            }
        }
        Ok(hash.finalize().into())
    }
    pub fn block_bytes(&self) -> usize {
        LINEARS
            .iter()
            .zip(RANK)
            .map(|((_, n, k), r)| 2 * r * (n + k))
            .sum()
    }
    pub fn payload_bytes(&self) -> u64 {
        self.map.payload_bytes()
    }
    pub fn check_base(
        &self,
        path: &Path,
        base: &MappedSafeTensors,
        model: &VideoDit,
    ) -> Result<()> {
        if !path.file_name().and_then(|s| s.to_str()).is_some_and(|s| {
            let name = s.to_ascii_lowercase();
            match self.recipe {
                Recipe::LightX2V => name.contains("fl2va") && !name.contains("ref2va"),
                Recipe::Pika => name.contains("ref2va") && !name.contains("fl2va"),
            }
        }) || model.layers.len() != 4 * BLOCKS
        {
            return Err(format!(
                "{} requires a matching checkpoint",
                self.recipe.name()
            ));
        }
        for (index, p) in model.layers.iter().enumerate() {
            let (_, n, k) = LINEARS[index % 4];
            if (p.n, p.k) != (n, k) {
                return Err("video adapter base projection mismatch".into());
            }
        }
        for block in 0..REFINERS {
            for (field, n, k) in LINEARS {
                let key = model.tensor_name(
                    base,
                    &format!("token_refiner.blocks.{block}.{field}.weight"),
                )?;
                let t = base.meta(&key).map_err(|e| e.to_string())?;
                if t.shape != [n, k] || t.dtype != Dtype::BF16 || t.end - t.start != 2 * n * k {
                    return Err("video adapter refiner projection mismatch".into());
                }
            }
        }
        Ok(())
    }
    fn stem(refiner: bool, layer: usize, proj: usize) -> String {
        let prefix = if refiner { "token_refiner." } else { "" };
        format!("diffusion_model.{prefix}blocks.{layer}.{}", LINEARS[proj].0)
    }
    fn validate(&self) -> Result<()> {
        let tensors_per_projection = match self.recipe {
            Recipe::LightX2V => 3,
            Recipe::Pika => {
                let meta = self
                    .map
                    .metadata()
                    .map_err(|e| e.to_string())?
                    .ok_or("missing Pika Flex metadata")?;
                if meta.get("lora_alpha").is_some()
                    || meta["baked_scale"] != "1.0"
                    || meta["converted_layout"] != "comfyui_minimax_h3"
                {
                    return Err("expected Pika Flex v1 baked scale and ComfyUI layout".into());
                }
                2
            }
        };
        let expected = (BLOCKS + REFINERS) * 4 * tensors_per_projection;
        if self.map.tensor_count() != expected {
            return Err(format!(
                "expected all {expected} {} tensors",
                self.recipe.name()
            ));
        }
        let mut ranges = Vec::new();
        for (refiner, count) in [(false, BLOCKS), (true, REFINERS)] {
            for layer in 0..count {
                for (i, &(_, n, k)) in LINEARS.iter().enumerate() {
                    let stem = Self::stem(refiner, layer, i);
                    let r = RANK[i];
                    for (suffix, dtype, shape, len) in [
                        ("lora_A.weight", Dtype::BF16, vec![r, k], 2 * r * k),
                        ("lora_B.weight", Dtype::BF16, vec![n, r], 2 * n * r),
                        ("alpha", Dtype::F32, vec![], 4),
                    ] {
                        if suffix == "alpha" && self.recipe == Recipe::Pika {
                            continue;
                        }
                        let name = format!("{stem}.{suffix}");
                        let t = self.map.meta(&name).map_err(|e| e.to_string())?;
                        if t.dtype != dtype || t.shape != shape || t.end - t.start != len {
                            return Err(format!("invalid video adapter tensor {name}"));
                        }
                        ranges.push((t.start, t.end));
                    }
                    if self.recipe == Recipe::LightX2V && self.alpha(&stem)? != (r / 16) as f32 {
                        return Err(format!("unexpected LightX2V v1 alpha for {stem}"));
                    }
                }
            }
        }
        ranges.sort_unstable();
        if ranges[0].0 != 0 || ranges.windows(2).any(|w| w[0].1 != w[1].0) {
            return Err("overlap or gap in video adapter".into());
        }
        Ok(())
    }
    fn alpha(&self, stem: &str) -> Result<f32> {
        let raw = self
            .map
            .bytes(&format!("{stem}.alpha"))
            .map_err(|e| e.to_string())?;
        Ok(f32::from_le_bytes(
            raw.try_into().map_err(|_| "bad LightX2V alpha")?,
        ))
    }
    /// One transfer per DiT block, as in the block ring of Tela
    /// models/h3/dit_sampler.cpp. Preserve the file's physical order and
    /// derive the A/B views from the validated tensor metadata.
    pub(crate) fn packed_block(&self, layer: usize) -> Result<PackedBlock<'_>> {
        if layer >= BLOCKS {
            return Err("invalid adapter block".into());
        }
        let mut ranges = [[(0usize, 0usize); 2]; 4];
        for (proj, pair) in ranges.iter_mut().enumerate() {
            let stem = Self::stem(false, layer, proj);
            for (range, side) in pair.iter_mut().zip(["A", "B"]) {
                let t = self
                    .map
                    .meta(&format!("{stem}.lora_{side}.weight"))
                    .map_err(|e| e.to_string())?;
                *range = (t.start, t.end);
            }
        }
        let (span, offsets) = block_layout(ranges)?;
        Ok(PackedBlock {
            data: self.map.payload_range(span).map_err(|e| e.to_string())?,
            offsets,
            scale: self.recipe.factor(self.strength)?,
        })
    }
    #[cfg(test)]
    pub(crate) fn verify_staged_block(&self, index: usize, staged: &[u8]) -> Result<()> {
        let block = self.packed_block(index)?;
        if staged.len() != self.block_bytes() {
            return Err("wrong staged length".into());
        }
        for (proj, pair) in block.offsets.iter().enumerate() {
            let stem = Self::stem(false, index, proj);
            for (side, &offset) in ["A", "B"].into_iter().zip(pair) {
                let raw = self
                    .map
                    .bytes(&format!("{stem}.lora_{side}.weight"))
                    .map_err(|e| e.to_string())?;
                if staged.get(offset..offset + raw.len()) != Some(raw) {
                    return Err(format!("wrong staged tensor {stem} {side}"));
                }
            }
        }
        Ok(())
    }
    pub(crate) fn check_packed(&self) -> Result<()> {
        for layer in 0..BLOCKS {
            self.packed_block(layer)?;
        }
        Ok(())
    }
    pub(crate) fn upload(&self, refiner: bool, layer: usize, proj: usize) -> Result<Branch> {
        if layer >= if refiner { REFINERS } else { BLOCKS } || proj >= LINEARS.len() {
            return Err("invalid video adapter layer index".into());
        }
        let stem = Self::stem(refiner, layer, proj);
        let factor = |side| {
            DeviceBuffer::upload(
                self.map
                    .bytes(&format!("{stem}.lora_{side}.weight"))
                    .map_err(|e| e.to_string())?,
            )
        };
        let (_, n, k) = LINEARS[proj];
        let rank = RANK[proj];
        Ok(Branch {
            kernel: BranchKernel::Ordered,
            weights: Weights::Separate(factor("A")?, factor("B")?),
            scale: self.recipe.factor(self.strength)?,
            rank,
            n,
            k,
        })
    }
}

extern "C" {
    fn tela_video_lora(
        x: *const c_void,
        a: *const c_void,
        b: *const c_void,
        y: *mut c_void,
        mid: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        rank: i32,
        scale: f32,
        widened: i32,
        tile: i32,
    ) -> i32;
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum BranchKernel {
    #[cfg(test)]
    Off = -1,
    #[default]
    Ordered = 0,
    #[cfg(test)]
    Vector64 = 64,
    Vector128 = 128,
    WmmaBf16 = 16,
    WmmaLocal = 17,
    #[cfg(test)]
    WmmaPipeline = 18,
}

type Offsets = [[usize; 2]; 4];
fn block_layout(ranges: [[(usize, usize); 2]; 4]) -> Result<(std::ops::Range<usize>, Offsets)> {
    let mut spans = ranges.into_iter().flatten().collect::<Vec<_>>();
    spans.sort_unstable();
    if spans.windows(2).any(|v| v[0].1 != v[1].0) {
        return Err("adapter block is not contiguous, use separate transfers".into());
    }
    let start = spans[0].0;
    let mut offsets = [[0; 2]; 4];
    for (i, (_, n, k)) in LINEARS.iter().copied().enumerate() {
        for (j, width) in [k, n].into_iter().enumerate() {
            let (a, b) = ranges[i][j];
            if b.checked_sub(a) != Some(2 * RANK[i] * width) || (a - start) % 16 != 0 {
                return Err("bad adapter block span".into());
            }
            offsets[i][j] = a - start;
        }
    }
    Ok((start..spans[7].1, offsets))
}

pub(crate) struct PackedBlock<'a> {
    pub(crate) data: &'a [u8],
    offsets: Offsets,
    scale: f32,
}
impl PackedBlock<'_> {
    pub(crate) fn upload(
        &self,
        kernel: BranchKernel,
        staged: Option<&[u8]>,
    ) -> Result<[Branch; 4]> {
        let device = Rc::new(match staged {
            Some(bytes) if bytes.len() == self.data.len() => DeviceBuffer::upload_direct(bytes)?,
            Some(_) => return Err("invalid pinned adapter block length".into()),
            None => DeviceBuffer::upload(self.data)?,
        });
        Ok(self.views(device, kernel))
    }
    // Reuse the block allocation, never the preceding layer's A/B offsets.
    // All four views of that allocation are owned by one VideoBlock.
    pub(crate) fn refill(&self, first: &Branch) -> Result<[Branch; 4]> {
        let Weights::Packed(device, _) = &first.weights else {
            return Err("expected packed adapter slot".into());
        };
        if device.bytes != self.data.len() {
            return Err("adapter slot size mismatch".into());
        }
        device.write_at(0, self.data)?;
        Ok(self.views(device.clone(), first.kernel))
    }
    fn views(&self, device: Rc<DeviceBuffer>, kernel: BranchKernel) -> [Branch; 4] {
        std::array::from_fn(|i| {
            let (_, n, k) = LINEARS[i];
            Branch {
                kernel,
                weights: Weights::Packed(device.clone(), self.offsets[i]),
                rank: RANK[i],
                n,
                k,
                scale: self.scale,
            }
        })
    }
}

// The HIP allocation is owned by the four branches on the render thread.
// Only checked offsets are retained. A subrange never owns or frees a pointer.
enum Weights {
    Separate(DeviceBuffer, DeviceBuffer),
    Packed(Rc<DeviceBuffer>, [usize; 2]),
}
impl Weights {
    fn views(&self) -> [(&DeviceBuffer, usize); 2] {
        match self {
            Self::Separate(a, b) => [(a, 0), (b, 0)],
            Self::Packed(buf, [a, b]) => [(buf, *a), (buf, *b)],
        }
    }
}

pub(crate) struct Branch {
    pub(crate) kernel: BranchKernel,
    weights: Weights,
    rank: usize,
    n: usize,
    k: usize,
    scale: f32,
}
impl Branch {
    pub(crate) fn bytes(&self) -> usize {
        2 * self.rank * (self.k + self.n)
    }
    pub(crate) fn apply(
        &self,
        x: &DeviceBuffer,
        first: usize,
        y: &mut DeviceBuffer,
        m: usize,
        mid: &DeviceBuffer,
        widened: bool,
    ) -> Result<()> {
        let width = if widened { 4 } else { 2 };
        let [(a, ao), (b, bo)] = self.weights.views();
        if !(1..=65535).contains(&m)
            || first > 65535
            || x.bytes < (first + m) * self.k * width
            || y.bytes < m * self.n * width
            || mid.bytes < m * self.rank * 2
            || ao
                .checked_add(self.rank * self.k * 2)
                .is_none_or(|end| end > a.bytes)
            || bo
                .checked_add(self.rank * self.n * 2)
                .is_none_or(|end| end > b.bytes)
        {
            return Err("invalid video adapter branch buffers".into());
        }
        #[cfg(test)]
        if self.kernel == BranchKernel::Off {
            return Ok(());
        }

        let rc = unsafe {
            tela_video_lora(
                x.ptr.byte_add(first * self.k * width),
                a.ptr.byte_add(ao),
                b.ptr.byte_add(bo),
                y.ptr,
                mid.ptr,
                m as i32,
                self.n as i32,
                self.k as i32,
                self.rank as i32,
                self.scale,
                widened.into(),
                self.kernel as i32,
            )
        };
        if rc != 0 {
            return Err(hip_error(rc));
        }
        Ok(())
    }
    pub(crate) fn refiner(&self, x: &DeviceBuffer, y: &mut DeviceBuffer, m: usize) -> Result<()> {
        self.apply(x, 0, y, m, &DeviceBuffer::new(m * self.rank * 2)?, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video_forward::StepCache;
    fn bf(v: f32) -> u16 {
        (tela_core::to_bf16(v).to_bits() >> 16) as u16
    }

    #[test]
    fn block_span_uses_physical_offsets_not_projection_order() -> Result<()> {
        // Tensor offsets are payload-relative. Only device-relative offsets
        // need to be aligned, not the first byte in the mapped file.
        let mut ranges = [[(0, 0); 2]; 4];
        let mut end = 13;
        for i in [3, 0, 2, 1] {
            let (_, n, k) = LINEARS[i];
            for (side, width) in [(1, n), (0, k)] {
                let start = end;
                end += 2 * RANK[i] * width;
                ranges[i][side] = (start, end);
            }
        }
        let (span, offsets) = block_layout(ranges)?;
        assert_eq!(span, 13..13 + 37_617_664);
        for (i, pair) in offsets.into_iter().enumerate() {
            for (side, off) in pair.into_iter().enumerate() {
                assert_eq!(off + 13, ranges[i][side].0);
            }
        }
        for (i, j, d) in [(0, 0, 1), (1, 0, 16), (2, 1, 32)] {
            let mut gap = ranges;
            gap[i][j].0 += d;
            assert!(block_layout(gap).is_err());
            let mut overlap = ranges;
            overlap[i][j].1 += d;
            assert!(block_layout(overlap).is_err());
        }
        let mut wrong = ranges;
        wrong[3].swap(0, 1);
        assert!(block_layout(wrong).is_err());
        Ok(())
    }

    #[test]
    fn exported_scales_and_sampler_roles_are_disjoint() {
        for strength in [0.25, 1., 1.75] {
            assert_eq!(Recipe::LightX2V.factor(strength).unwrap(), strength / 16.);
            assert_eq!(Recipe::Pika.factor(strength).unwrap(), strength);
        }
        assert!(Recipe::Pika
            .check(6, [12., 3.], 1., StepCache::Off, None)
            .is_err());
        assert!(Recipe::Pika
            .check(6, [12., 3.], 1., StepCache::Off, Some("fl2va"))
            .is_err());
        assert!(Recipe::identify("pika_h3_flex_turbo_8step_hd_ref2va.safetensors").is_err());
        assert_eq!(Recipe::identify(PIKA_NAME).unwrap().0, Recipe::Pika);
        assert!(Recipe::Pika.factor(f32::INFINITY).is_err());
    }

    #[test]
    fn lightx2v_schedule_matches_tela_ladder() {
        let grid = tela_core::video::euler_grid(8, 6., 3.).unwrap();
        let knots = [
            1., 0.976744, 0.947368, 0.909091, 0.857143, 0.782609, 0.666667, 0.461538, 0.,
        ];
        for (i, s) in grid.iter().enumerate() {
            assert!((s.video - knots[i]).abs() < 6e-7 && (s.next - knots[i + 1]).abs() < 6e-7);
            let raw = 1. - i as f32 / 8.;
            assert!((s.audio - 3. * raw / (1. + 2. * raw)).abs() < 1e-6);
            assert_eq!(s.audio_scale, 2.);
        }
        assert_eq!(
            Recipe::LightX2V
                .check(8, [6., 3.], 1., StepCache::Off, None)
                .is_ok(),
            env!("TELA_COMPILED_ARCH") == "gfx1100"
        );
        for (steps, shift, cfg, cache, refs) in [
            (25, [6., 3.], 1., StepCache::Off, false),
            (8, [12., 3.], 1., StepCache::Off, false),
            (8, [6., 3.], 2., StepCache::Off, false),
            (8, [6., 3.], 1., StepCache::Tea(0.15), false),
            (8, [6., 3.], 1., StepCache::Off, true),
        ] {
            assert!(Recipe::LightX2V
                .check(steps, shift, cfg, cache, refs.then_some("ref2va"))
                .is_err());
        }
    }

    #[test]
    #[ignore = "read-only local FL2VA/LightX2V/checkpoint and tokenizer validation, no GPU"]
    fn lightx2v_inventory() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let path = |k| {
            std::env::var_os(k)
                .map(std::path::PathBuf::from)
                .ok_or("missing fixture")
        };
        let checkpoint = path("TELA_VIDEO_DIT")?;
        let dit = MappedSafeTensors::open(&checkpoint)?;
        let model = VideoDit::inspect(&dit)?;
        let lora = Adapter::open(&path("TELA_VIDEO_LORA")?, 1.)?;
        lora.check_base(&checkpoint, &dit, &model)?;
        assert_eq!(lora.block_bytes(), 37_617_664);
        assert_eq!(lora.payload_bytes(), 1_956_119_360);
        let tokenizer = tela_core::tokenizer::BpeTokenizer::from_dir(path("TELA_TOKENIZER")?)?;
        let te = MappedSafeTensors::open(path("TELA_TEXT_ENCODER")?)?;
        assert_eq!(crate::edit_gpu::qwen_weights::ranges(&te, 50)?.len(), 50);
        assert_eq!(
            tokenizer
                .encode(crate::video_forward::kitchen_tests::CAT)
                .len(),
            32
        );
        check_factors(&lora)?;
        eprintln!("LightX2V inventory ok: 416 finite BF16 matrices, 208 F32 alphas, 200 DiT + 8 refiner projections, Qwen INT8 50 layers, 32 prompt tokens");
        Ok(())
    }

    #[test]
    #[ignore = "read-only TELA_VIDEO_DIT Ref2VA and TELA_VIDEO_LORA Pika v1, no GPU"]
    fn pika_inventory() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let path = |k| {
            std::env::var_os(k)
                .map(std::path::PathBuf::from)
                .ok_or("missing fixture")
        };
        let base = path("TELA_VIDEO_DIT")?;
        let map = MappedSafeTensors::open(&base)?;
        let lora = Adapter::open(&path("TELA_VIDEO_LORA")?, 1.)?;
        lora.check_base(&base, &map, &VideoDit::inspect(&map)?)?;
        assert_eq!(lora.recipe(), Recipe::Pika);
        assert_eq!(lora.payload_bytes(), 1_956_118_528);
        assert_eq!(lora.block_bytes(), 37_617_664);
        check_factors(&lora)?;
        let hash = lora.refiner_fingerprint()?;
        assert_eq!(hash, lora.refiner_fingerprint()?);
        eprintln!("TPES_PIKA_INVENTORY matrices=416 refiner=8 dit=200 finite=true baked_scale=1");
        Ok(())
    }

    fn check_factors(lora: &Adapter) -> std::result::Result<(), Box<dyn std::error::Error>> {
        // Walk the complete payload in bounded slices. Shape alone cannot
        // distinguish a truncated/corrupt or nonfinite adapter.
        let mut matrices = 0;
        for name in lora.map.names().filter(|n| n.ends_with(".weight")) {
            let raw = lora.map.bytes(name)?;
            let mut nonzero = false;
            for pair in raw.chunks_exact(2) {
                let bits = u16::from_le_bytes([pair[0], pair[1]]);
                if bits & 0x7f80 == 0x7f80 {
                    return Err(format!("nonfinite BF16 in {name}").into());
                }
                nonzero |= bits & 0x7fff != 0;
            }
            if !nonzero {
                return Err(format!("empty LoRA factor {name}").into());
            }
            matrices += 1;
        }
        assert_eq!(matrices, 416);
        Ok(())
    }

    #[test]
    fn branch_rounds_delta_and_even_ties_before_widening() {
        use tela_core::to_bf16 as round;
        // Windows gfx1100 regression, first=3, row=0, output=20, rank index 225.
        let tmp = round(12. * 1.1171875);
        assert_eq!(tmp, 13.375);
        let delta = round(tmp * 2.046875 * (0.7 / 16.));
        assert_eq!(delta, 1.1953125);
        assert_eq!(round(1. + delta), 2.1875);
        assert_eq!(round(-1. - delta), -2.1875);
        assert_eq!(round(2.2109375), 2.21875);
    }

    // Report a raw synthetic product before rounding for each input format.
    // Contraction or hardware accumulation differences must not be mistaken
    // for a row mapping or BF16 conversion bug.
    fn trace_fractional(x: &DeviceBuffer, a: &DeviceBuffer, wide: bool) -> Result<()> {
        extern "C" {
            fn tela_video_lora_trace(
                x: *const c_void,
                a: *const c_void,
                out: *mut c_void,
                wide: i32,
            ) -> i32;
        }
        let stride = 96 * if wide { 4 } else { 2 };
        assert_eq!(x.bytes, 20 * stride);
        assert_eq!(a.bytes, 384 * 96 * 2);
        let mut trace = vec![[0u32; 2]; 17 * 384];
        let dst = DeviceBuffer::new(trace.len() * 8)?;
        let rc = unsafe {
            tela_video_lora_trace(x.ptr.byte_add(3 * stride), a.ptr, dst.ptr, wide.into())
        };
        if rc != 0 {
            return Err(hip_error(rc));
        }
        dst.download(&mut trace)?;
        let mut raw_diff = 0;
        let mut rounding_diff = 0;
        let mut worst = 0;
        for (idx, &[raw, rounded]) in trace.iter().enumerate() {
            let i = idx % 384;
            let c = (i * 17 + 3) % 96;
            let v = (((idx / 384 + 3) * 29 + c * 17) % 31) as f32 - 15.;
            let exact = v * if i % 2 == 0 { 1.1171875 } else { -1.1171875 };
            if f32::from_bits(raw) != exact {
                raw_diff += 1;
                worst = worst.max(raw.abs_diff(exact.to_bits()));
            }
            rounding_diff += usize::from(bf(f32::from_bits(raw)) as u32 != rounded);
        }
        eprintln!("TPES_LIGHTX_TRACE wide={wide} raw_diff={raw_diff} worst_ulp={worst} rounding_diff={rounding_diff} i8={:08x}/{:04x} i27={:08x}/{:04x} i225={:08x}/{:04x}",trace[8][0],trace[8][1],trace[27][0],trace[27][1],trace[225][0],trace[225][1]);
        assert_eq!((raw_diff, rounding_diff), (0, 0));
        Ok(())
    }

    #[test]
    #[ignore = "idle gfx1100, compare ordered and vector BF16 branches without model weights"]
    fn lightx2v_vector_edges() -> Result<()> {
        crate::select_device(0)?;
        let mut total = 0usize;
        let mut mids = 0usize;
        let mut seed = 12345u32;
        let mut dense = |count| {
            (0..count)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    bf(((seed >> 16) as i16) as f32 / 32768.)
                })
                .collect::<Vec<_>>()
        };
        let cases = [
            (1, 64, 32, 64),
            (17, 128, 96, 384),
            (63, 192, 128, 128),
            (64, 128, 160, 384),
            (65, 192, 96, 128),
            (127, 128, 256, 384),
            (128, 192, 64, 128),
            (129, 320, 96, 384),
            (2569, 128, 256, 128),
            (4096, 128, 256, 384),
        ];
        for (rows, n, k, rank) in cases {
            let first = 3;
            let mut factor = Branch {
                kernel: BranchKernel::Ordered,
                weights: Weights::Separate(
                    DeviceBuffer::upload(&dense(k * rank))?,
                    DeviceBuffer::upload(&dense(n * rank))?,
                ),
                n,
                k,
                rank,
                scale: 0.7 / 16.,
            };
            let x = DeviceBuffer::upload(&dense((rows + first) * k))?;
            let mut base = dense(n * rows);
            base.extend([0x7fc1; 128]);
            let mut expected = vec![0u16; base.len()];
            let mut reference_mid = vec![0u16; rows * rank + 128];
            for probe in [
                BranchKernel::Ordered,
                BranchKernel::Vector64,
                BranchKernel::Vector128,
            ] {
                factor.kernel = probe;
                let mut y = DeviceBuffer::upload(&base)?;
                let mid = DeviceBuffer::upload(&vec![0x7fc1u16; rows * rank + 128])?;
                factor.apply(&x, first, &mut y, rows, &mid, false)?;
                let read = |buf: &DeviceBuffer, expected: &mut [u16]| -> Result<()> {
                    let mut actual = vec![0u16; expected.len()];
                    buf.download(&mut actual)?;
                    let (data, guard) = actual.split_at(actual.len() - 128);
                    if data.iter().any(|v| v & 0x7f80 == 0x7f80)
                        || guard.iter().any(|&v| v != 0x7fc1)
                    {
                        return Err(format!("bad values/guard {probe:?} m={rows}"));
                    }
                    if probe == BranchKernel::Ordered {
                        expected.copy_from_slice(&actual);
                    } else if let Some(i) =
                        actual.iter().zip(expected.iter()).position(|(x, y)| x != y)
                    {
                        return Err(format!(
                            "{probe:?} m={rows} index={i} {:04x}!={:04x}",
                            actual[i], expected[i]
                        ));
                    }
                    Ok(())
                };
                read(&mid, &mut reference_mid)?;
                read(&y, &mut expected)?;
            }
            total += n * rows;
            mids += rank * rows;
        }
        eprintln!("TPES_LIGHTX_VECTOR cases={} elements={total} intermediate={mids} exact=true guards=true",cases.len());
        Ok(())
    }

    #[test]
    fn wmma_pipeline_lanes_match_full_and_tail_rows() {
        for rows in [1usize, 17, 63, 64, 65, 129, 2669, 4096] {
            for base in (0..rows).step_by(64) {
                let mut shared = [[usize::MAX; 2]; 64];
                for t in 0..128 {
                    let row = t / 2;
                    let f = t % 2;
                    let slot = f ^ ((t / 4) & 1);
                    assert_eq!(
                        std::mem::replace(
                            &mut shared[row][slot],
                            (base + row).min(rows - 1) * 2 + f
                        ),
                        usize::MAX
                    );
                }
                for wave in 0..4 {
                    for lane in 0..16 {
                        for half in [0, 16] {
                            for j in 0..2 {
                                let slot = j ^ ((lane / 2) & 1);
                                for first in [wave / 2 * 32, wave % 2 * 32] {
                                    let r = first + lane + half;
                                    assert_eq!(shared[r][slot], (base + r).min(rows - 1) * 2 + j);
                                }
                            }
                        }
                    }
                }
            }
        }
        for k in [32, 64, 96, 128, 256, 384, 5376, 7168, 14336] {
            let mut bank = [Some(0), None];
            for p in (0..k / 16).step_by(2) {
                let read = (p / 2) & 1;
                assert_eq!(bank[read].take(), Some(p));
                if p + 2 < k / 16 {
                    assert!(p + 3 < k / 16);
                    assert!(bank[read ^ 1].replace(p + 2).is_none());
                }
            }
            assert_eq!(bank, [None, None]);
        }
    }

    /// Compare both BF16 passes and their three rounding points. Reuse
    /// weights and buffers, reset output outside timing and alternate order.
    #[test]
    #[ignore = "idle gfx1100, real TELA_VIDEO_LORA LightX2V branch factors only"]
    fn wmma_staging_pair() -> Result<()> {
        use crate::events::{stats, Events};
        use BranchKernel::{WmmaBf16, WmmaLocal, WmmaPipeline};
        let path = std::env::var_os("TELA_VIDEO_LORA").ok_or("missing LightX2V file")?;
        let adapter = Adapter::open(Path::new(&path), 1.)?;
        assert_eq!(adapter.recipe(), Recipe::LightX2V);
        crate::select_device(0)?;
        let mut state = 435040828u32;
        let mut data = |len| {
            (0..len)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    bf((state as i32) as f32 / 2147483648.)
                })
                .collect::<Vec<_>>()
        };
        let timer = Events::<2>::new()?;
        let mut layers = adapter.packed_block(0)?.upload(WmmaBf16, None)?;
        let mut estimates = [0.; 3];
        let mut wall_estimates = [0.; 3];
        for (projection, layer) in layers.iter_mut().enumerate() {
            for m in [4096, 2669] {
                let x = DeviceBuffer::upload(&data((m + 3) * layer.k))?;
                let base = DeviceBuffer::upload(&data(m * layer.n))?;
                let mut y = DeviceBuffer::new(base.bytes)?;
                let mid = DeviceBuffer::new(2 * m * layer.rank)?;
                let mut times: [Vec<f64>; 3] = Default::default();
                let mut wall: [Vec<f64>; 3] = Default::default();
                let mut reference: Option<[Vec<u16>; 2]> = None;
                for round in 0..24 {
                    for j in 0..3 {
                        let index = (round % 3 + if round % 2 == 0 { j } else { 2 - j }) % 3;
                        layer.kernel = [WmmaBf16, WmmaLocal, WmmaPipeline][index];
                        crate::device_copy(&base, &mut y, base.bytes / 2)?;
                        crate::try_device_wait()?;
                        let t = std::time::Instant::now();
                        timer.mark(0)?;
                        layer.apply(&x, 3, &mut y, m, &mid, false)?;
                        timer.mark(1)?;
                        timer.finish()?;
                        let elapsed = t.elapsed().as_secs_f64() * 1e3;
                        let ms = timer.ms(0, 1)?;
                        if round >= 6 {
                            if ms <= 0. || ms > elapsed * 1.02 + 0.1 {
                                return Err(format!(
                                    "inconsistent branch event {ms} wall {elapsed}"
                                ));
                            }
                            times[index].push(ms);
                            wall[index].push(elapsed);
                        }
                        if round == 0 || round == 23 {
                            let mut observed = [vec![0u16; mid.bytes / 2], vec![0u16; y.bytes / 2]];
                            mid.download(&mut observed[0])?;
                            y.download(&mut observed[1])?;
                            assert!(observed.iter().flatten().all(|v| v & 0x7f80 != 0x7f80));
                            if let Some(original) = &reference {
                                assert!(
                                    original == &observed,
                                    "staging changed projection {projection} mode {index} rows {m}"
                                );
                            } else {
                                reference = Some(observed);
                            }
                        }
                    }
                }
                let medians = times
                    .each_ref()
                    .map(|x| stats(x)["median"].as_f64().unwrap());
                let host = wall
                    .each_ref()
                    .map(|x| stats(x)["median"].as_f64().unwrap());
                let weight = if m == 4096 { 8. } else { 1. };
                for i in 0..3 {
                    estimates[i] += weight * medians[i];
                    wall_estimates[i] += weight * host[i];
                }
                eprintln!(
                    "TPES_WMMA_PAIR {}",
                    serde_json::json!({"projection":projection,"m":m,"n":layer.n,"k":layer.k,"rank":layer.rank,"event_ms":medians,"wall_ms":host,"runs":18,"warmup":6,"exact":true})
                );
            }
        }
        eprintln!(
            "TPES_WMMA_ESTIMATE {}",
            serde_json::json!({"order":["wmma","local","pipeline"],"rows":35437,"event_ms":estimates,"wall_ms":wall_estimates,"exact":true})
        );
        Ok(())
    }
    #[test]
    #[ignore = "idle gfx1100, synthetic WMMA branch, does not relax strict vector tests"]
    fn wmma_branch_tails_and_guards() -> Result<()> {
        crate::select_device(0)?;
        let mut seed = 12345u32;
        let mut data = |len| {
            (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    bf((seed as i32) as f32 / 2147483648.)
                })
                .collect::<Vec<_>>()
        };
        for (m, n, k, rank) in [
            (1, 64, 32, 64),
            (17, 128, 96, 384),
            (65, 192, 256, 128),
            (129, 320, 128, 256),
            (257, 128, 5376, 384),
        ] {
            let mut branch = Branch {
                kernel: BranchKernel::Vector128,
                weights: Weights::Separate(
                    DeviceBuffer::upload(&data(k * rank))?,
                    DeviceBuffer::upload(&data(n * rank))?,
                ),
                n,
                k,
                rank,
                scale: 1. / 16.,
            };
            let x = DeviceBuffer::upload(&data((m + 3) * k))?;
            let mut base = data(m * n);
            base.extend([0x7fc1; 128]);
            let mut run = |kernel| -> Result<Vec<Vec<u16>>> {
                branch.kernel = kernel;
                let mut y = DeviceBuffer::upload(&base)?;
                let mid = DeviceBuffer::upload(&vec![0x7fc1u16; m * rank + 128])?;
                branch.apply(&x, 3, &mut y, m, &mid, false)?;
                let mut result = Vec::new();
                for buf in [&mid, &y] {
                    let mut vals = vec![0u16; buf.bytes / 2];
                    buf.download(&mut vals)?;
                    assert_eq!(vals.split_off(vals.len() - 128), [0x7fc1; 128]);
                    assert!(vals.iter().all(|v| v & 0x7f80 != 0x7f80));
                    result.push(vals);
                }
                Ok(result)
            };
            let exact = run(BranchKernel::Vector128)?;
            let fast = run(BranchKernel::WmmaBf16)?;
            assert_eq!(fast, run(BranchKernel::WmmaBf16)?);
            for variant in [BranchKernel::WmmaLocal, BranchKernel::WmmaPipeline] {
                for _ in 0..2 {
                    assert!(
                        fast == run(variant)?,
                        "WMMA staging differs: {variant:?} m={m} n={n} k={k}"
                    );
                }
            }
            for (a, b) in exact.iter().zip(fast) {
                let mut norm = 0.;
                let mut diff = 0.;
                for (&v, w) in a.iter().zip(b) {
                    let f = |bits: u16| f32::from_bits((bits as u32) << 16) as f64;
                    norm += f(v) * f(v);
                    diff += (f(v) - f(w)).powi(2);
                }
                eprintln!(
                    "WMMA m={m} k={k} rank={rank} rel_l2={}",
                    (diff / norm).sqrt()
                );
                assert!((diff / norm).sqrt() < 0.01);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "idle gfx1100, synthetic BF16 factors only"]
    fn lightx2v_branch_edges() -> Result<()> {
        crate::select_device(0)?;
        let mut verified = 0;
        for (rows, n, k, rank) in [
            (1usize, 64usize, 32usize, 128usize),
            (17, 128, 96, 384),
            (63, 192, 128, 128),
            (64, 128, 160, 384),
            (65, 192, 96, 128),
            (257, 128, 256, 384),
            (2569, 128, 256, 128),
            (4096, 128, 256, 384),
        ] {
            let first = 3;
            let mut a = vec![0u16; k * rank];
            let mut b = vec![0u16; rank * n];
            // Signed one-hot rows expose lane/offset errors. One case uses
            // fractional factors so rounding the intermediate and the scaled
            // delta separately is observable in the final sum.
            let (down, up, scale) = if rows == 17 {
                (1.1171875, 2.046875, 0.7 / 16.)
            } else {
                (2., 4., 1. / 16.)
            };
            for i in 0..rank {
                a[i * k + (i * 17 + 3) % k] = bf(if i % 2 == 0 { down } else { -down });
            }
            for j in 0..n {
                b[j * rank + (j * 11 + 5) % rank] = bf(if j % 3 == 0 { up } else { -up });
            }
            let factor = Branch {
                kernel: BranchKernel::Ordered,
                weights: Weights::Separate(DeviceBuffer::upload(&a)?, DeviceBuffer::upload(&b)?),
                n,
                k,
                rank,
                scale,
            };
            let input = |r: usize, c: usize| ((r * 29 + c * 17) % 31) as f32 - 15.;
            let x = (0..(first + rows) * k)
                .map(|i| input(i / k, i % k))
                .collect::<Vec<_>>();
            let mut y = (0..n * rows)
                .map(|i| ((i * 3) % 7) as f32 - 3.)
                .collect::<Vec<_>>();
            let mid = DeviceBuffer::new(rows * rank * 2 + 256)?;
            let xf = DeviceBuffer::upload(&x)?;
            let xb = DeviceBuffer::upload(&x.iter().copied().map(bf).collect::<Vec<_>>())?;
            if rows == 17 {
                let (down, offset) = factor.weights.views()[0];
                assert_eq!(offset, 0);
                trace_fractional(&xb, down, false)?;
                trace_fractional(&xf, down, true)?;
            }
            let mut yf = DeviceBuffer::new(rows * n * 4 + 256)?;
            let mut yb = DeviceBuffer::new(rows * n * 2 + 256)?;
            yf.write_slice(0, &y)?;
            yb.write_slice(0, &y.iter().copied().map(bf).collect::<Vec<_>>())?;
            for buf in [&yf, &yb, &mid] {
                buf.write_at(buf.bytes - 256, &[0x5a; 256])?;
            }
            let short = DeviceBuffer::new(rows * rank * 2 - 1)?;
            assert!(factor
                .apply(&xb, first, &mut yb, rows, &short, false)
                .is_err());
            assert!(factor
                .apply(&xf, first + 1, &mut yf, rows, &mid, true)
                .is_err());
            factor.apply(&xb, first, &mut yb, rows, &mid, false)?;
            factor.apply(&xf, first, &mut yf, rows, &mid, true)?;
            let mut intermediate = vec![0u16; rows * rank];
            mid.download(&mut intermediate)?;
            for (idx, &v) in intermediate.iter().enumerate() {
                let i = idx % rank;
                let expected = bf(input(idx / rank + first, (i * 17 + 3) % k)
                    * if i % 2 == 0 { down } else { -down });
                if v != expected && (v | expected) & 0x7fff != 0 {
                    return Err(format!(
                        "LoRA A rows={rows} index={idx} got={v:04x} expected={expected:04x}"
                    ));
                }
            }
            let mut bits = vec![0u16; n * rows];
            yb.download(&mut bits)?;
            let mut wide = vec![0f32; n * rows];
            yf.download(&mut wide)?;
            for (idx, val) in y.iter_mut().enumerate() {
                let j = idx % n;
                let i = (j * 11 + 5) % rank;
                let sign = if (i % 2 == 0) == (j % 3 == 0) {
                    1.
                } else {
                    -1.
                };
                let tmp = tela_core::to_bf16(input(idx / n + first, (i * 17 + 3) % k) * down);
                let delta = tela_core::to_bf16(sign * tmp * up * scale);
                *val = tela_core::to_bf16(*val + delta);
                if bits[idx] != bf(*val) || wide[idx] != *val {
                    return Err(format!("LoRA B rows={rows} rank={rank} index={idx} tmp={tmp} delta={delta} bf={:04x} wide={} expected={val}",bits[idx],wide[idx]));
                }
            }
            for buf in [&yf, &yb, &mid] {
                let mut guard = [0u8; 256];
                buf.download_at(buf.bytes - 256, &mut guard)?;
                assert!(guard.iter().all(|&b| b == 0x5a));
            }
            verified += rows * n;
        }
        eprintln!("TPES_LIGHTX_BRANCH rows_cases=8 elements_per_format={verified} bf16_exact=true widened_exact=true guards=true");
        Ok(())
    }
}
