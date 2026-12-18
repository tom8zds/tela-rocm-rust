//! Image workspace with a target-specific default and an explicit legacy layout.
//! A projection's rotation is consumed by quantization before GEMM writes its
//! accumulator. Unlike video, no compensation is read during accumulation.
use super::*;

#[derive(Clone, Copy, Debug)]
pub struct ImagePlan {
    rows: usize,
    padded: usize,
    compact: bool,
    reuse_v: bool,
    pub(super) rdna2: bool,
    direct: bool,
    tile: usize,
}
impl ImagePlan {
    pub const MAX_EDIT_PATCHES: usize = 16_384;
    pub const MAX_CANVAS_SIDE: usize = 6144;

    pub fn validate_canvas(width: usize, height: usize) -> Result<(), String> {
        if [width, height]
            .iter()
            .any(|d| !(64..=Self::MAX_CANVAS_SIDE).contains(d) || d % 32 != 0)
            || width / 32 * (height / 32) > Self::MAX_EDIT_PATCHES
        {
            return Err(format!(
                "canvas needs sides in 64..={} aligned to 32 and at most {} target patches",
                Self::MAX_CANVAS_SIDE,
                Self::MAX_EDIT_PATCHES
            ));
        }
        Ok(())
    }
    /// Only production images inherit the platform default. Video and standalone
    /// diagnostics pass their own explicit plan to the allocator.
    pub fn for_render(rows: usize) -> Result<Self, String> {
        let compact = std::env::var("TELA_IMAGE_COMPACT").ok().map(|s| s == "1");
        let plan = Self::resolve(rows, optimized_image_target(), compact)?;
        let chunk = std::env::var("TELA_IMAGE_CHUNK").unwrap_or_else(|_| "auto".into());
        let direct = match std::env::var("TELA_IMAGE_DIRECT_TILES").as_deref() {
            Ok("1") => true,
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err("TELA_IMAGE_DIRECT_TILES expects 0 or 1".into()),
        };
        Ok(plan.chunk(&chunk)?.with_direct_tiles(direct))
    }
    fn resolve(rows: usize, target: bool, compact: Option<bool>) -> Result<Self, String> {
        Self::new(rows, compact.unwrap_or(target))
    }

    pub fn new(rows: usize, compact: bool) -> Result<Self, String> {
        if rows == 0 || rows > 65535 {
            return Err("image workspace needs 1..65535 rows".into());
        }
        Ok(Self {
            rows,
            padded: rows.next_multiple_of(64),
            compact,
            reuse_v: false,
            rdna2: false,
            direct: false,
            tile: rows.next_multiple_of(64),
        })
    }
    pub fn rows(self) -> usize {
        self.rows
    }
    pub fn padded_rows(self) -> usize {
        self.padded
    }
    pub fn compact(self) -> bool {
        self.compact
    }
    pub fn with_direct_tiles(mut self, enabled: bool) -> Self {
        self.direct = enabled;
        self
    }
    pub fn direct_tiles(self) -> bool {
        self.direct && self.tile < self.rows
    }
    pub fn tile_rows(self) -> usize {
        self.tile
    }
    /// Only WMMA consumes every V row before writing the first output. Its
    /// transposed V lives in the idle ConvRot area between projections.
    pub fn with_attention(mut self, attention: Attention, reuse: bool) -> Self {
        self.rdna2 = attention == Attention::KitchenRdna2;
        self.reuse_v = reuse
            && self.compact
            && matches!(attention, Attention::Bf16Wmma | Attention::Bf16Compensated);
        self
    }
    fn select_reuse(self, attention: Attention, target: bool, setting: Option<&str>) -> Self {
        let enabled = match setting {
            Some("1") => true,
            None | Some("auto") => {
                target && self.tile < self.rows && attention == Attention::Bf16Wmma
            }
            _ => false,
        };
        self.with_attention(attention, enabled)
    }
    pub fn for_attention(self, attention: Attention) -> Self {
        self.select_reuse(
            attention,
            optimized_image_target(),
            std::env::var("TELA_IMAGE_REUSE_V").ok().as_deref(),
        )
    }
    pub fn reuse_v(self) -> bool {
        self.reuse_v
    }
    pub fn workspace(self) -> &'static str {
        if self.reuse_v {
            "wmma-reuse-v"
        } else if self.compact {
            "compact"
        } else {
            "full"
        }
    }
    pub fn chunk(mut self, raw: &str) -> Result<Self, String> {
        let requested = match raw {
            // Keep all previously accepted edit sequences on their original path.
            "auto" if self.compact && self.rows > 4608 => 2048,
            "auto" | "off" | "0" => self.padded,
            _ => raw
                .parse::<usize>()
                .map_err(|_| "TELA_IMAGE_CHUNK expects auto, off or a multiple of 64")?,
        };
        if requested == 0
            || requested > 65536
            || requested % 64 != 0
            || (!self.compact && requested < self.padded)
        {
            return Err(
                "image tiles require compact scratch and a multiple of 64 in 64..65536".into(),
            );
        }
        self.tile = requested.min(self.padded);
        Ok(self)
    }
    pub(super) fn qkv_bytes(self) -> usize {
        if !self.compact {
            return self.padded * QKV_DIM * BF16;
        }
        if self.reuse_v {
            return self.tile * BF16 * QKV_DIM.max(2 * FFN);
        }
        if self.rdna2 {
            // Projection tiles shrink independently of global attention.
            return (self.tile * BF16 * QKV_DIM.max(2 * FFN))
                .max(rdna2::workspace_bytes(self.rows).expect("validated image geometry"));
        }
        // Packed INT8 attention and the BF16 V transpose use this after QKV.
        let work =
            crate::attn_int8::workspace_bytes(self.rows, HEADS).expect("validated image geometry");
        (self.tile * BF16 * QKV_DIM.max(2 * FFN)).max(work)
    }
    pub(super) fn q_bytes(self) -> usize {
        let query = self.padded * INNER * BF16;
        if self.compact {
            query.max(self.tile * FFN * BF16)
        } else {
            query
        }
    }
    pub(super) fn rotation_bytes(self) -> usize {
        let rotation = self.tile * MAX_K * 8;
        if !self.compact {
            return rotation;
        }
        let size = rotation.max(self.tile * ACC_DIM * F32);
        if self.reuse_v {
            size.max(self.rows.next_multiple_of(32) * INNER * BF16)
        } else {
            size
        }
    }
    pub fn bytes(self) -> usize {
        let extra = if self.compact {
            0
        } else {
            (HIDDEN + 5 * FFN) * BF16 + ACC_DIM * F32
        };
        self.tile * (HIDDEN * BF16 + MAX_K + F32 + extra)
            + self.padded * (if self.reuse_v { 2 } else { 3 }) * INNER * BF16
            + self.qkv_bytes()
            + self.q_bytes()
            + self.rotation_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rdna2_plan_covers_all_rows_and_resets_on_mode_change() {
        for rows in [1, 15, 32, 1023, 1024, 1025, 65535] {
            for compact in [true, false] {
                let base = ImagePlan::new(rows, compact).unwrap();
                let base = if compact {
                    base.chunk("64").unwrap()
                } else {
                    base
                };
                let plan = base.with_attention(Attention::KitchenRdna2, true);
                assert!(plan.rdna2 && !plan.reuse_v());
                assert!(plan.qkv_bytes() >= rdna2::workspace_bytes(rows).unwrap());
                let reset = plan.with_attention(Attention::Bf16, false);
                assert!(!reset.rdna2 && !reset.reuse_v());
                assert_eq!(reset.bytes(), base.bytes());
            }
        }
        for rows in [0, 65536, usize::MAX] {
            assert!(rdna2::workspace_bytes(rows).is_err());
        }
    }
    #[test]
    fn image_target_defaults_and_overrides() {
        use crate::GemmKernel;
        for target in [false, true] {
            let k = DitKernels::resolve(target, |_| None);
            assert_eq!(k.fused_projection, target);
            let default = if target {
                Attention::Bf16Wmma
            } else {
                Attention::Bf16
            };
            assert_eq!(k.attention, default);
            let no_int8 =
                DitKernels::resolve(target, |key| (key == "TELA_INT8_ATTN").then_some(false));
            assert_eq!(no_int8.attention, default);
            let legacy = DitKernels::resolve(target, |key| {
                (key == "TELA_IMAGE_WMMA_ATTN").then_some(false)
            });
            assert_eq!(legacy.attention, Attention::Bf16);
            let opt_in =
                DitKernels::resolve(target, |key| (key == "TELA_INT8_ATTN").then_some(true));
            assert_eq!(opt_in.attention, Attention::Int8);
            let force = DitKernels::resolve(target, |key| {
                (key == "TELA_IMAGE_WMMA_ATTN").then_some(true)
            });
            assert_eq!(force.attention, default);
            assert_eq!(
                ImagePlan::resolve(2255, target, None).unwrap().compact(),
                target
            );
            for enabled in [false, true] {
                let k = DitKernels::resolve(target, |name| {
                    (name == "TELA_IMAGE_FUSED_GEMM").then_some(enabled)
                });
                assert_eq!(k.fused_projection, target && enabled);
                assert_eq!(
                    ImagePlan::resolve(2255, target, Some(enabled))
                        .unwrap()
                        .compact(),
                    enabled
                );
            }
        }
        let k = DitKernels::resolve(true, |name| (name == "TELA_REG_GEMM").then_some(true));
        assert_eq!(k.gemm, GemmKernel::Register);
        assert!(!k.fused_projection);
        let k = DitKernels::resolve(true, |name| (name == "TELA_PIPELINE_GEMM").then_some(false));
        assert_eq!(k.gemm, GemmKernel::Wmma);
        assert!(!k.fused_projection);
    }
    #[test]
    fn image_tiles_preserve_global_attention_capacity() {
        for (w, h) in [
            (1088, 1920),
            (1536, 2720),
            (2048, 2048),
            (2144, 3808),
            (2816, 2816),
            (3072, 5440),
            (4096, 4096),
        ] {
            for extra in [1, 127, 215, 2560] {
                let rows = w * h / 1024 + extra;
                let full = ImagePlan::new(rows, true).unwrap();
                for size in ["auto", "64", "2048", "4096", "off"] {
                    let p = full.chunk(size).unwrap();
                    let tile = p.tile_rows();
                    assert!(p.bytes() <= full.bytes());
                    assert!(
                        p.qkv_bytes() >= crate::attn_int8::workspace_bytes(rows, HEADS).unwrap()
                    );
                    assert!(p.qkv_bytes() >= p.padded_rows() * INNER * BF16);
                    assert!(p.qkv_bytes() >= tile * 2 * FFN * BF16);
                    assert!(p.q_bytes() >= tile * FFN * BF16 && p.q_bytes() >= rows * INNER * BF16);
                    if size == "auto" && rows > 4608 {
                        assert_eq!(tile, 2048);
                    }
                    if size == "auto" && rows <= 4608 {
                        assert_eq!(p.bytes(), full.bytes());
                    }
                }
            }
        }
        for bad in ["-1", "8", "63", "129", "65537"] {
            assert!(ImagePlan::new(5000, true).unwrap().chunk(bad).is_err());
        }
        assert!(ImagePlan::new(5000, false).unwrap().chunk("2048").is_err());
    }
    #[test]
    fn wmma_v_and_rotation_reuse_is_shape_and_mode_safe() {
        for rows in [
            1, 31, 32, 33, 64, 65, 193, 4226, 8119, 16384, 16466, 16530, 18232, 18944, 65535,
        ] {
            for chunk in ["auto", "64", "2048", "off"] {
                let old = ImagePlan::new(rows, true).unwrap().chunk(chunk).unwrap();
                for mode in [Attention::Bf16Wmma, Attention::Bf16Compensated] {
                    let plan = old.with_attention(mode, true);
                    assert!(plan.reuse_v());
                    let tile = plan.tile_rows();
                    assert!(plan.bytes() < old.bytes());
                    assert_eq!(plan.with_attention(mode, false).bytes(), old.bytes());
                    assert!(plan.rotation_bytes() >= rows.next_multiple_of(32) * INNER * 2);
                    assert!(plan.rotation_bytes() >= tile * MAX_K * 8);
                    assert!(plan.rotation_bytes() >= tile * ACC_DIM * 4);
                    assert!(plan.qkv_bytes() >= tile * 2 * FFN * BF16);
                    assert!(plan.qkv_bytes() >= tile * QKV_DIM * BF16);
                    assert_eq!(
                        plan.bytes(),
                        old.with_attention(mode, true).chunk(chunk).unwrap().bytes()
                    );
                    for other in [Attention::Bf16, Attention::Int8] {
                        let reverted = plan.with_attention(other, true);
                        assert!(!reverted.reuse_v());
                        assert_eq!(reverted.bytes(), old.bytes());
                    }
                    assert!(!ImagePlan::new(rows, false)
                        .unwrap()
                        .with_attention(mode, true)
                        .reuse_v());
                }
            }
        }
    }
    #[test]
    fn automatic_v_reuse_is_scoped_to_tiled_target_wmma() {
        use Attention::*;
        for rows in [4226, 4608, 4609, 8119, 16466, 18232] {
            let plan = ImagePlan::new(rows, true).unwrap().chunk("auto").unwrap();
            for target in [false, true] {
                for attention in [Bf16, Bf16Wmma, Bf16Compensated, Int8] {
                    for setting in [None, Some("auto"), Some("0"), Some("1")] {
                        let chosen = plan.select_reuse(attention, target, setting);
                        let expected = match setting {
                            Some("1") => matches!(attention, Bf16Wmma | Bf16Compensated),
                            Some("0") => false,
                            _ => target && rows > 4608 && attention == Bf16Wmma,
                        };
                        assert_eq!(chosen.reuse_v(), expected);
                        assert!(!chosen.direct_tiles());
                    }
                }
            }
            assert!(!plan
                .chunk("off")
                .unwrap()
                .select_reuse(Bf16Wmma, true, None)
                .reuse_v());
        }
    }
    #[test]
    fn direct_tiles_require_row_partitioning() {
        for rows in [4226, 4608, 4609, 8119, 16466, 16530] {
            let p = ImagePlan::new(rows, true).unwrap().chunk("auto").unwrap();
            assert!(!p.direct_tiles());
            let on = p.with_direct_tiles(true);
            assert_eq!(on.direct_tiles(), rows > 4608);
            assert_eq!(on.bytes(), p.bytes());
            assert!(!on.chunk("off").unwrap().direct_tiles());
        }
    }
    #[test]
    fn compact_capacity_and_residency() {
        assert!(ImagePlan::new(0, true).is_err());
        assert!(ImagePlan::new(65536, true).is_err());
        for rows in [1, 63, 64, 65, 2060, 2304, 2310, 4608, 65535] {
            let old = ImagePlan::new(rows, false).unwrap();
            let new = ImagePlan::new(rows, true).unwrap();
            let rp = rows.next_multiple_of(64);
            assert_eq!(old.bytes(), DevBlockScratch::bytes_for_rows(rows));
            assert!(new.qkv_bytes() >= rp * 2 * FFN * BF16);
            assert!(new.q_bytes() >= rp * FFN * BF16);
            assert!(new.qkv_bytes() >= crate::attn_int8::workspace_bytes(rows, HEADS).unwrap());
            for (n, k) in [
                (QKV_DIM, HIDDEN),
                (HIDDEN, INNER),
                (2 * FFN, HIDDEN),
                (HIDDEN, FFN),
            ] {
                assert!(new.rotation_bytes() >= rp * n * F32);
                assert!(new.rotation_bytes() >= rp * k * 8);
            }
            eprintln!(
                "rows={rows} padded={rp} old={} compact={} freed={}",
                old.bytes(),
                new.bytes(),
                old.bytes() - new.bytes()
            );
            assert!(new.bytes() * 10 < old.bytes() * 6);
        }
        // Historical 1088x1920 text-only budget. No assumption about live free VRAM.
        let old = ImagePlan::new(2060, false).unwrap().bytes();
        let new = ImagePlan::new(2060, true).unwrap().bytes();
        assert!(10768867328usize + old - new >= 10850201600);
    }
    #[test]
    #[ignore = "requires an idle ROCm GPU"]
    fn image_buffer_sizes_and_swiglu_parity() -> Result<(), String> {
        crate::select_device(0)?;
        for rows in [1, 63, 64, 65, 257] {
            let data: Vec<_> = (0..rows * 2 * FFN)
                .map(|i| {
                    let f = ((i * 17 % 127) as f32 - 63.) / 7.;
                    (tela_core::to_bf16(f).to_bits() >> 16) as u16
                })
                .collect();
            let mut outputs = Vec::new();
            for compact in [false, true] {
                let p = ImagePlan::new(rows, compact)?;
                let mut scratch = DevBlockScratch::for_image(p)?;
                let s = &mut scratch;
                let base = s.normed.bytes
                    + s.qkv.bytes
                    + s.q.bytes
                    + s.k.bytes
                    + s.v.bytes
                    + s.attn.as_ref().unwrap().bytes
                    + s.q_i8.bytes
                    + s.xr.bytes
                    + s.sx.bytes;
                let extra = s.image.as_ref().map_or(0, |i| {
                    i.gu.bytes + i.act.bytes + i.act_out.bytes + i.up.bytes + i.branch.bytes
                });
                assert_eq!(
                    base + extra + s.acc.as_ref().map_or(0, |a| a.bytes),
                    p.bytes()
                );
                let out = if let Some(i) = &mut s.image {
                    i.gu.write_slice(0, &data)?;
                    split2(&i.gu, &mut i.act, &mut i.up, rows, FFN)?;
                    device_swiglu(&i.act, &i.up, &mut i.act_out, rows * FFN)?;
                    &i.act_out
                } else {
                    s.qkv.write_slice(0, &data)?;
                    packed_swiglu(&s.qkv, &mut s.q, rows)?;
                    &s.q
                };
                let mut y = vec![0u16; rows * FFN];
                out.download(&mut y)?;
                outputs.push(y);
            }
            assert!(outputs[0] == outputs[1], "SwiGLU mismatch at {rows} rows");
        }
        Ok(())
    }
}
