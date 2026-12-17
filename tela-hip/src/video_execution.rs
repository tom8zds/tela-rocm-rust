//! Resolve video policy once, before model uploads. Tests inject settings
//! directly instead of racing on global environment variables.
use crate::{
    dev_block::VideoRope,
    video_forward::StepCache,
    video_int4::Kernel,
    video_kitchen::Packing,
    video_lora::{BranchKernel, Recipe},
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Chunk {
    #[default]
    Auto,
    Fixed(usize), // zero means a full projection
}

/// A named recipe owns both the sampler contract and the implementation.
/// `Default` also covers the original, unaccelerated adapter workflows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum VideoPreset {
    #[default]
    Default,
    Czx,
    LightXFast,
    CzxFast,
    PikaFast,
}
impl VideoPreset {
    pub fn parse(name: Option<&str>, recipe: Option<Recipe>) -> Result<Self, String> {
        let preset = match name {
            None => Self::Default,
            Some("czx15") => Self::Czx,
            Some("czx15-fast") => Self::CzxFast,
            Some("lightx-fast") => Self::LightXFast,
            Some("pika-fast") => Self::PikaFast,
            _ => return Err("unknown video preset".into()),
        };
        preset.check_recipe(recipe)?;
        if preset.is_fast() && env!("TELA_COMPILED_ARCH") != "gfx1100" {
            return Err("fast H3 presets require gfx1100".into());
        }
        Ok(preset)
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Czx => "czx15",
            Self::CzxFast => "czx15-fast",
            Self::LightXFast => "lightx-fast",
            Self::PikaFast => "pika-fast",
        }
    }
    pub fn is_fast(self) -> bool {
        matches!(self, Self::LightXFast | Self::PikaFast | Self::CzxFast)
    }
    pub fn is_czx(self) -> bool {
        matches!(self, Self::Czx | Self::CzxFast)
    }
    pub fn check_base(self, path: &std::path::Path) -> Result<(), String> {
        if self == Self::Default {
            return Ok(());
        }
        let name = path
            .file_name()
            .and_then(|v| v.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let (want, other) = if self == Self::PikaFast {
            ("ref2va", "fl2va")
        } else {
            ("fl2va", "ref2va")
        };
        if !name.contains(want) || name.contains(other) {
            return Err(format!("{} requires {want}", self.name()));
        }
        Ok(())
    }
    pub fn execution(self, cache: StepCache) -> Result<VideoExecution, String> {
        VideoExecution::from_env()?
            .with_step_cache(cache)?
            .with_preset(self)
    }
    fn check_recipe(self, recipe: Option<Recipe>) -> Result<(), String> {
        match (self, recipe) {
            (Self::Default, _)
            | (Self::Czx | Self::CzxFast, None)
            | (Self::LightXFast, Some(Recipe::LightX2V))
            | (Self::PikaFast, Some(Recipe::Pika)) => Ok(()),
            _ => Err(format!("incompatible adapter for {}", self.name())),
        }
    }
    pub(crate) fn check_fast(
        self,
        recipe: Option<Recipe>,
        attention: crate::dev_block::Attention,
    ) -> Result<(), String> {
        self.check_recipe(recipe)?;
        if self.is_fast() && attention != crate::dev_block::Attention::KitchenSolTiled {
            return Err("fast video presets select their own attention".into());
        }
        Ok(())
    }
    // Match the upstream 20% warmup and minimum row gate for the new
    // recipes, with CK dense and CK SOL kernels. LightX stays all-SOL.
    pub fn dense_steps(self, rows: usize) -> usize {
        let steps: usize = match self {
            Self::CzxFast => 15,
            Self::PikaFast => 6,
            _ => return 0,
        };
        if rows < 12288 {
            steps
        } else {
            steps.div_ceil(5)
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VideoExecution {
    pub(crate) step_cache: StepCache,
    pub(crate) preset: VideoPreset,
    pub(crate) lora_block_bytes: usize,
    pub(crate) lora_kernel: BranchKernel,
    pub(crate) lora_packed: bool,
    pub(crate) kernel: Kernel,
    pub(crate) rope: VideoRope,
    pub(crate) chunk: Chunk,
    pub(crate) staged_scales: bool,
    pub(crate) pinned: bool,
    pub(crate) attn_prefetch: bool,
    pub(crate) reuse_v: bool,
    pub(crate) ck_packing: Packing,
    pub(crate) vae_sync: bool,
    pub(crate) vae_attn4: bool,
    pub(crate) vae_dpp: bool,
    pub(crate) vae_ck: bool,
    pub(crate) vae_batch: usize,
    pub(crate) vae_row: bool,
    pub(crate) vae_fused: bool,
}
impl VideoExecution {
    pub fn accelerated(self) -> Result<Self, String> {
        self.with_preset(VideoPreset::LightXFast)
    }
    pub fn with_preset(self, preset: VideoPreset) -> Result<Self, String> {
        if self.preset != VideoPreset::Default && self.preset != preset {
            return Err("cannot combine named video recipes".into());
        }
        if preset == VideoPreset::Default {
            return Ok(self);
        }
        if self.step_cache != StepCache::Off {
            return Err("named video recipes require step-cache off".into());
        }
        if !preset.is_fast() {
            return Ok(Self { preset, ..self });
        }
        if env!("TELA_COMPILED_ARCH") != "gfx1100" {
            return Err("fast H3 presets require gfx1100".into());
        }
        Ok(Self {
            preset,
            kernel: Kernel::PanelsQS,
            chunk: Chunk::Fixed(4096),
            rope: VideoRope::Wave,
            ck_packing: Packing::KvLive,
            reuse_v: true,
            pinned: true,
            lora_kernel: if preset.is_czx() {
                BranchKernel::Ordered
            } else {
                BranchKernel::WmmaLocal
            },
            lora_packed: !preset.is_czx(),
            vae_ck: true,
            vae_batch: 4,
            vae_sync: false,
            vae_dpp: false,
            vae_fused: true,
            vae_row: true,
            vae_attn4: false,
            ..self
        })
    }
    pub fn with_czx(self, czx: bool) -> Result<Self, String> {
        if czx {
            self.with_preset(VideoPreset::Czx)
        } else if self.preset == VideoPreset::Czx {
            Ok(Self {
                preset: VideoPreset::Default,
                ..self
            })
        } else {
            Ok(self)
        }
    }
    pub fn is_accelerated(self) -> bool {
        self.preset.is_fast()
    }
    /// Explicit per-request policy. Environment defaults never enable skipping.
    pub fn with_step_cache(mut self, cache: StepCache) -> Result<Self, String> {
        cache.validate()?;
        if self.preset != VideoPreset::Default && cache != StepCache::Off {
            return Err("the selected video recipe requires step-cache off".into());
        }
        self.step_cache = cache;
        Ok(self)
    }
    /// Include the extra BF16 factors in every resident or streaming slot.
    pub fn with_adapter_budget(mut self, adapter: &crate::video_lora::Adapter) -> Self {
        self.lora_block_bytes = adapter.block_bytes();
        self
    }
    /// Validate every layer before conditioning, including non-resident layers.
    pub fn validate_adapter(self, adapter: &crate::video_lora::Adapter) -> Result<(), String> {
        if self.lora_packed {
            adapter.check_packed()?;
        }
        Ok(())
    }
    pub fn lora_transfer_name(self) -> Option<&'static str> {
        (self.lora_block_bytes != 0).then_some(if self.lora_packed {
            "block"
        } else {
            "separate"
        })
    }
    pub fn from_env() -> Result<Self, String> {
        Self::resolve(
            |key| std::env::var_os(key).map(|v| v.to_string_lossy().into_owned()),
            env!("TELA_COMPILED_ARCH"),
            cfg!(windows),
        )
    }
    fn resolve(
        get: impl Fn(&str) -> Option<String>,
        arch: &str,
        windows: bool,
    ) -> Result<Self, String> {
        let optimized = windows && arch == "gfx1100";
        let kernel = if get("TELA_VIDEO_SCALAR").is_some() {
            Kernel::Scalar
        } else {
            match get("TELA_VIDEO_GEMM").as_deref().unwrap_or("auto") {
                // Preserve Vector storage without a repack on streamed loads.
                "auto" if optimized => Kernel::Rank4x4,
                "wmma" | "auto" => Kernel::Wmma,
                "wide" if arch == "gfx1100" => Kernel::Wide,
                "vector" if arch == "gfx1100" => Kernel::Vector,
                "rank4x4" if arch == "gfx1100" => Kernel::Rank4x4,
                "panels" if arch == "gfx1100" => Kernel::Panels,
                "panels-qs" if arch == "gfx1100" => Kernel::PanelsQS,
                "panels-qs" => return Err("video panels-qs requires a gfx1100 build".into()),
                "pipeline" if arch == "gfx1100" => Kernel::Pipeline,
                "pipeline" => return Err("video pipeline requires a gfx1100 build".into()),
                _ => return Err(
                    "TELA_VIDEO_GEMM expects auto, wmma, pipeline, wide, vector, rank4x4, panels or panels-qs"
                        .into(),
                ),
            }
        };
        let lora_packed = match get("TELA_VIDEO_LORA_TRANSFER").as_deref() {
            None | Some("separate") => false,
            Some("block") if arch == "gfx1100" => true,
            _ => return Err("TELA_VIDEO_LORA_TRANSFER expects separate or block (gfx1100)".into()),
        };
        // Only the DiT uses packed BF16 input. The widened refiner always
        // uses the ordered kernel, including when a vector tile is selected.
        let lora_kernel = match get("TELA_VIDEO_LORA_GEMM").as_deref() {
            None | Some("ordered") => BranchKernel::Ordered,
            Some("wmma-bf16") if arch == "gfx1100" => BranchKernel::WmmaBf16,
            Some("vector128") if arch == "gfx1100" => BranchKernel::Vector128,
            Some("vector128") => return Err("video LoRA vector128 requires gfx1100".into()),
            _ => return Err("TELA_VIDEO_LORA_GEMM expects ordered, vector128 or wmma-bf16".into()),
        };
        let rope = match get("TELA_VIDEO_ROPE").as_deref() {
            None | Some("split") => VideoRope::Split,
            Some("wave") if arch == "gfx1100" => VideoRope::Wave,
            Some("wave") => return Err("video wave RoPE requires gfx1100".into()),
            _ => return Err("TELA_VIDEO_ROPE expects split or wave".into()),
        };
        let chunk = match get("TELA_VIDEO_CHUNK").as_deref().unwrap_or("auto") {
            "auto" => Chunk::Auto,
            "off" => Chunk::Fixed(0),
            v => Chunk::Fixed(
                v.parse::<usize>()
                    .ok()
                    .filter(|n| *n <= 65536 && n % 64 == 0)
                    .ok_or("TELA_VIDEO_CHUNK expects auto, off or multiples of 64 up to 65536")?,
            ),
        };
        let flag = |key: &str| get(key).as_deref() == Some("1");
        let target_flag = |key: &str| arch == "gfx1100" && get(key).map_or(optimized, |v| v == "1");
        let vae_ck = match get("TELA_VIDEO_VAE_ATTN").as_deref() {
            None | Some("auto" | "original") => false,
            Some("ck-int8") if arch == "gfx1100" => true,
            Some("ck-int8") => return Err("CK video VAE attention requires gfx1100".into()),
            _ => return Err("TELA_VIDEO_VAE_ATTN expects auto, original or ck-int8".into()),
        };
        let vae_attn4 = !vae_ck && get("TELA_VIDEO_VAE_ATTN4").map_or(optimized, |v| v == "1");
        let vae_sync = flag("TELA_VIDEO_VAE_SYNC");
        let vae_batch = match get("TELA_VIDEO_VAE_BATCH").as_deref() {
            None | Some("1") => 0,
            Some("auto") if arch == "gfx1100" => 4,
            Some(v @ ("2" | "3" | "4")) if arch == "gfx1100" => v.parse().unwrap(),
            _ => return Err("TELA_VIDEO_VAE_BATCH expects 1 or gfx1100 auto/2/3/4".into()),
        };
        Ok(Self {
            step_cache: StepCache::Off,
            preset: VideoPreset::Default,
            lora_block_bytes: 0,
            lora_kernel,
            lora_packed,
            kernel,
            rope,
            chunk,
            staged_scales: flag("TELA_VIDEO_ATTN_LDS"),
            reuse_v: target_flag("TELA_VIDEO_REUSE_V"),
            ck_packing: match (arch, get("TELA_VIDEO_CK_COMPACT").as_deref()) {
                ("gfx1100", Some("1")) => Packing::V,
                ("gfx1100", Some("2")) => Packing::Kv,
                ("gfx1100", Some("3")) => Packing::KvLive,
                _ => Packing::Separate,
            },
            pinned: get("TELA_VIDEO_PINNED").map_or(optimized, |v| v == "1"),
            attn_prefetch: get("TELA_VIDEO_ATTN_PREFETCH").map_or(optimized, |v| v == "1"),
            vae_sync,
            vae_batch,
            vae_fused: !vae_sync && target_flag("TELA_VIDEO_VAE_FUSED"),
            vae_attn4,
            vae_ck,
            vae_row: !vae_sync && arch == "gfx1100" && flag("TELA_VIDEO_VAE_ROW"),
            vae_dpp: vae_attn4 && target_flag("TELA_VIDEO_VAE_DPP"),
        })
    }
    /// Check the entire DiT before conditioning or reserving GPU buffers.
    /// A mixed checkpoint must not fail only when the first incompatible
    /// streamed layer is reached. Keep the upload check for direct callers.
    pub fn validate_model(self, model: &tela_core::video::VideoDit) -> Result<(), String> {
        if self.kernel.activation_panels() {
            use tela_core::video::{BLOCKS, LINEARS};
            if model.layers.len() != BLOCKS * LINEARS.len() {
                return Err("incomplete video projection set for activation panels".into());
            }
            if let Some((index, p)) = model
                .layers
                .iter()
                .enumerate()
                .find(|(_, p)| p.group != 256)
            {
                return Err(format!(
                    "video activation panels require group 256; block {} {} has group {}. Use TELA_VIDEO_GEMM=rank4x4",
                    index / LINEARS.len(), LINEARS[index % LINEARS.len()].0, p.group
                ));
            }
        }
        Ok(())
    }
    /// Match the kernel label emitted by the video profile.
    pub fn gemm_name(self) -> String {
        format!("{:?}", self.kernel)
    }
    pub fn lora_gemm_name(self) -> Option<&'static str> {
        (self.lora_block_bytes != 0).then_some(match self.lora_kernel {
            BranchKernel::Ordered => "ordered",
            BranchKernel::Vector128 => "vector128",
            BranchKernel::WmmaBf16 | BranchKernel::WmmaLocal => "wmma-bf16",
            #[cfg(test)]
            BranchKernel::WmmaPipeline => "wmma-pipeline",
            #[cfg(test)]
            BranchKernel::Off => "off",
            #[cfg(test)]
            BranchKernel::Vector64 => "vector64",
        })
    }
    pub fn vae_batch_limit(self) -> usize {
        if self.vae_sync {
            1
        } else {
            self.vae_batch.max(1)
        }
    }
    pub fn vae_attention_name(self) -> &'static str {
        if self.vae_ck {
            "ck-int8"
        } else if self.vae_dpp {
            "dpp"
        } else if self.vae_attn4 {
            "attn4"
        } else {
            "original"
        }
    }
    pub fn rope_name(self) -> &'static str {
        match self.rope {
            VideoRope::Split => "split",
            VideoRope::Wave => "wave",
            #[cfg(test)]
            VideoRope::Block => "block",
            #[cfg(test)]
            VideoRope::Wave4 => "wave4",
        }
    }
    pub(crate) fn panel_bytes(self) -> usize {
        if self.kernel.packed_weights() {
            tela_core::video::LINEARS
                .iter()
                .map(|&(_, n, k)| n * k / 2)
                .max()
                .unwrap_or(0)
        } else {
            0
        }
    }
    /// Whether a tiled video WMMA plan may overwrite V after transposition.
    pub fn wmma_reuses_v(self) -> bool {
        self.reuse_v
    }
    pub(crate) fn diagnostic_chunk(self) -> usize {
        match self.chunk {
            Chunk::Auto => 0,
            Chunk::Fixed(n) => n,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn resolve(settings: &[(&str, &str)], arch: &str) -> Result<VideoExecution, String> {
        VideoExecution::resolve(
            |key| {
                settings
                    .iter()
                    .find(|(k, _)| *k == key)
                    .map(|(_, v)| v.to_string())
            },
            arch,
            false,
        )
    }
    #[test]
    fn block_transfer_requires_explicit_gfx1100_opt_in() {
        let flag = |v| [("TELA_VIDEO_LORA_TRANSFER", v)];
        let base = resolve(&[], "gfx1100").unwrap();
        assert_eq!(base, resolve(&flag("separate"), "gfx1100").unwrap());
        let packed = resolve(&flag("block"), "gfx1100").unwrap();
        assert_eq!(
            packed,
            VideoExecution {
                lora_packed: true,
                ..base
            }
        );
        assert_eq!(packed.lora_transfer_name(), None);
        assert_eq!(
            VideoExecution {
                lora_block_bytes: 37_617_664,
                ..packed
            }
            .lora_transfer_name(),
            Some("block")
        );
        assert!(resolve(&flag("block"), "gfx1030").is_err());
        assert!(resolve(&flag("auto"), "gfx1100").is_err());
    }
    #[test]
    fn only_active_adapters_report_a_branch_kernel() {
        let setting = |name| [("TELA_VIDEO_LORA_GEMM", name)];
        let base = resolve(&[], "gfx1100").unwrap();
        assert_eq!(base, resolve(&setting("ordered"), "gfx1100").unwrap());
        let mut fast = resolve(&setting("vector128"), "gfx1100").unwrap();
        assert_eq!(
            fast,
            VideoExecution {
                lora_kernel: BranchKernel::Vector128,
                ..base
            }
        );
        assert_eq!(fast.lora_gemm_name(), None);
        fast.lora_block_bytes = 37_617_664;
        assert_eq!(fast.lora_gemm_name(), Some("vector128"));
        assert_eq!(
            VideoExecution {
                lora_block_bytes: 37_617_664,
                ..base
            }
            .lora_gemm_name(),
            Some("ordered")
        );
        let mut approx = resolve(&setting("wmma-bf16"), "gfx1100").unwrap();
        assert_eq!(approx.lora_gemm_name(), None);
        approx.lora_block_bytes = 37_617_664;
        assert_eq!(approx.lora_gemm_name(), Some("wmma-bf16"));
        assert!(resolve(&setting("wmma-bf16"), "gfx1030").is_err());
        for invalid in ["wmma", "off", "vector64", ""] {
            assert!(resolve(&setting(invalid), "gfx1100").is_err());
        }
        assert!(resolve(&setting("vector128"), "gfx1030").is_err());
    }
    #[test]
    fn wave_rope_is_video_only_and_explicit() {
        let setting = |name| [("TELA_VIDEO_ROPE", name)];
        for arch in ["gfx1030", "gfx1100"] {
            let base = resolve(&[], arch).unwrap();
            assert_eq!(base.rope_name(), "split");
            assert_eq!(resolve(&setting("split"), arch).unwrap(), base);
            assert!(resolve(&setting("wave4"), arch).is_err());
        }
        assert!(resolve(&setting("wave"), "gfx1030").is_err());
        let wave = resolve(&setting("wave"), "gfx1100").unwrap();
        assert_eq!(wave.rope_name(), "wave");
        assert_eq!(
            wave,
            VideoExecution {
                rope: VideoRope::Wave,
                ..resolve(&[], "gfx1100").unwrap()
            }
        );
    }
    #[test]
    fn windows_gfx1100_defaults_and_rollback() {
        let policy = VideoExecution::resolve(|_| None, "gfx1100", true).unwrap();
        assert_eq!(policy.kernel, Kernel::Rank4x4);
        assert_eq!(policy.panel_bytes(), 0);
        assert_eq!(policy.ck_packing, Packing::Separate);
        for (value, ck_packing) in [
            ("0", Packing::Separate),
            ("1", Packing::V),
            ("2", Packing::Kv),
            ("3", Packing::KvLive),
        ] {
            let selected = VideoExecution::resolve(
                |key| (key == "TELA_VIDEO_CK_COMPACT").then(|| value.to_string()),
                "gfx1100",
                true,
            )
            .unwrap();
            assert_eq!(
                selected,
                VideoExecution {
                    ck_packing,
                    ..policy
                }
            );
            let setting = [("TELA_VIDEO_CK_COMPACT", value)];
            assert_eq!(resolve(&setting, "gfx1100").unwrap().ck_packing, ck_packing);
            assert_eq!(
                resolve(&setting, "gfx1030").unwrap().ck_packing,
                Packing::Separate
            );
        }
        for (name, kernel) in [
            ("auto", Kernel::Rank4x4),
            ("vector", Kernel::Vector),
            ("panels", Kernel::Panels),
            ("panels-qs", Kernel::PanelsQS),
        ] {
            let explicit = VideoExecution::resolve(
                |k| (k == "TELA_VIDEO_GEMM").then(|| name.to_owned()),
                "gfx1100",
                true,
            )
            .unwrap();
            assert_eq!(explicit, VideoExecution { kernel, ..policy });
        }
        assert!(policy.reuse_v && policy.vae_dpp && policy.vae_fused);
        assert!(policy.vae_attn4 && policy.pinned && policy.attn_prefetch);
        assert_eq!(
            VideoExecution::resolve(|_| None, "gfx1030", true).unwrap(),
            VideoExecution::default()
        );
        let legacy = VideoExecution::resolve(
            |k| match k {
                "TELA_VIDEO_GEMM" => Some("wmma".into()),
                "TELA_VIDEO_VAE_ATTN4"
                | "TELA_VIDEO_PINNED"
                | "TELA_VIDEO_ATTN_PREFETCH"
                | "TELA_VIDEO_REUSE_V"
                | "TELA_VIDEO_VAE_FUSED" => Some("0".into()),
                _ => None,
            },
            "gfx1100",
            true,
        )
        .unwrap();
        assert_eq!(legacy, VideoExecution::default());
        let rollback = VideoExecution::resolve(
            |k| match k {
                "TELA_VIDEO_GEMM" => Some("wide".into()),
                "TELA_VIDEO_VAE_FUSED" | "TELA_VIDEO_VAE_DPP" | "TELA_VIDEO_REUSE_V" => {
                    Some("0".into())
                }
                _ => None,
            },
            "gfx1100",
            true,
        )
        .unwrap();
        assert_eq!(rollback.kernel, Kernel::Wide);
        assert!(!rollback.vae_fused && !rollback.vae_dpp && !rollback.reuse_v);
        assert!(rollback.vae_attn4 && rollback.attn_prefetch);
    }
    #[test]
    fn fast_presets_have_distinct_warmups_and_adapter_contracts() {
        use crate::dev_block::Attention;
        use VideoPreset::*;
        if env!("TELA_COMPILED_ARCH") != "gfx1100" {
            return;
        }
        for (preset, recipe, warmup, steps) in [
            (CzxFast, None, 3, 15),
            (PikaFast, Some(Recipe::Pika), 2, 6),
            (LightXFast, Some(Recipe::LightX2V), 0, 8),
        ] {
            assert_eq!(
                preset.dense_steps(12287),
                if warmup == 0 { 0 } else { steps }
            );
            assert_eq!(preset.dense_steps(12288), warmup);
            assert_eq!(preset.dense_steps(35437), warmup);
            for candidate in [None, Some(Recipe::Pika), Some(Recipe::LightX2V)] {
                assert_eq!(
                    preset
                        .check_fast(candidate, Attention::KitchenSolTiled)
                        .is_ok(),
                    candidate == recipe
                );
                assert!(preset.check_fast(candidate, Attention::Bf16Wmma).is_err());
            }
            let cfg = VideoExecution::default().with_preset(preset).unwrap();
            assert_eq!(cfg.lora_packed, recipe.is_some());
            assert_eq!(cfg.lora_kernel == BranchKernel::WmmaLocal, recipe.is_some());
            assert!(cfg.with_step_cache(StepCache::Tea(0.15)).is_err());
            assert!(VideoExecution::default()
                .with_step_cache(StepCache::Tea(0.15))
                .unwrap()
                .with_preset(preset)
                .is_err());
            assert!(cfg.with_czx(true).is_err());
        }
        assert!(!Czx.is_fast());
        assert_eq!(Czx.dense_steps(35437), 0);
    }
    #[test]
    fn faster_recipe_keeps_quality_defaults_and_isolates_caches() {
        let base = resolve(&[], "gfx1100").unwrap();
        assert_eq!(base.vae_batch_limit(), 1);
        assert!(resolve(&[("TELA_VIDEO_VAE_BATCH", "5")], "gfx1100").is_err());
        assert!(resolve(&[("TELA_VIDEO_VAE_BATCH", "2")], "gfx1030").is_err());
        assert_eq!(
            resolve(
                &[
                    ("TELA_VIDEO_VAE_BATCH", "auto"),
                    ("TELA_VIDEO_VAE_SYNC", "1")
                ],
                "gfx1100"
            )
            .unwrap()
            .vae_batch_limit(),
            1
        );
        if env!("TELA_COMPILED_ARCH") == "gfx1100" {
            let fast = base.accelerated().unwrap();
            assert!(
                fast.is_accelerated()
                    && fast.vae_ck
                    && fast.vae_row
                    && fast.lora_packed
                    && fast.vae_fused
            );
            assert_eq!(fast.vae_batch_limit(), 4);
            assert_eq!(fast.lora_kernel, BranchKernel::WmmaLocal);
            assert_eq!(
                VideoExecution {
                    lora_block_bytes: 37_617_664,
                    ..fast
                }
                .lora_gemm_name(),
                Some("wmma-bf16")
            );
            assert!(fast.with_step_cache(StepCache::Tea(0.15)).is_err());
            assert!(fast.with_czx(true).is_err());
        }
        assert!(!base.vae_ck && !base.is_accelerated());
    }
    #[test]
    fn kitchen_decoder_is_opt_in_and_separate_from_dit() {
        let setting = ("TELA_VIDEO_VAE_ATTN", "ck-int8");
        let default = VideoExecution::resolve(|_| None, "gfx1100", true).unwrap();
        assert!(!default.vae_ck);
        let ck = VideoExecution::resolve(
            |k| (k == setting.0).then(|| setting.1.into()),
            "gfx1100",
            true,
        )
        .unwrap();
        assert_eq!(
            ck,
            VideoExecution {
                vae_ck: true,
                vae_attn4: false,
                vae_dpp: false,
                ..default
            }
        );
        assert!(resolve(&[setting], "gfx1030").is_err());
        assert!(resolve(&[(setting.0, "ck-sol")], "gfx1100").is_err());
        assert_eq!(
            resolve(&[(setting.0, "original")], "gfx1100").unwrap(),
            VideoExecution::default()
        );
    }
    #[test]
    fn row_quantization_requires_explicit_gfx1100_and_async() {
        let row = ("TELA_VIDEO_VAE_ROW", "1");
        assert!(resolve(&[row], "gfx1100").unwrap().vae_row);
        assert!(!resolve(&[row], "gfx1030").unwrap().vae_row);
        assert!(
            !resolve(&[row, ("TELA_VIDEO_VAE_SYNC", "1")], "gfx1100")
                .unwrap()
                .vae_row
        );
        assert!(
            !VideoExecution::resolve(|_| None, "gfx1100", true)
                .unwrap()
                .vae_row
        );
    }
    #[test]
    fn decoder_fusion_is_target_specific_and_sync_overrides_it() {
        let fused = ("TELA_VIDEO_VAE_FUSED", "1");
        assert!(resolve(&[fused], "gfx1100").unwrap().vae_fused);
        assert!(!resolve(&[fused], "gfx1030").unwrap().vae_fused);
        assert!(
            !resolve(&[fused, ("TELA_VIDEO_VAE_SYNC", "1")], "gfx1100")
                .unwrap()
                .vae_fused
        );
    }
    #[test]
    fn activation_panels_are_opt_in_and_keep_rollback() {
        let key = "TELA_VIDEO_GEMM";
        let policy = resolve(&[(key, "panels-qs")], "gfx1100").unwrap();
        assert_eq!(policy.gemm_name(), "PanelsQS");
        assert_eq!(policy.kernel as i32, 9);
        assert!(policy.kernel.activation_panels() && policy.kernel.packed_weights());
        assert_eq!(policy.panel_bytes(), 77_070_336);
        assert_eq!(policy.chunk, Chunk::Auto);
        assert_eq!(policy.ck_packing, Packing::Separate);
        assert!(resolve(&[(key, "panels-qs")], "gfx1030").is_err());
        assert!(resolve(&[(key, "panels-q")], "gfx1100").is_err());
        let legacy = resolve(&[(key, "panels")], "gfx1100").unwrap();
        assert!(!legacy.kernel.activation_panels());
        assert_eq!(legacy.panel_bytes(), policy.panel_bytes());
        let rank = resolve(&[(key, "rank4x4")], "gfx1100").unwrap();
        assert_eq!(rank.panel_bytes(), 0);
        assert_eq!(
            resolve(&[(key, "panels-qs"), ("TELA_VIDEO_SCALAR", "1")], "gfx1100")
                .unwrap()
                .kernel,
            Kernel::Scalar
        );
    }

    #[test]
    fn independent_policies_and_legacy_switches() {
        let policy = resolve(
            &[
                ("TELA_VIDEO_GEMM", "pipeline"),
                ("TELA_VIDEO_CHUNK", "4096"),
                ("TELA_VIDEO_ATTN_LDS", "1"),
                ("TELA_VIDEO_VAE_SYNC", "1"),
            ],
            "gfx1100",
        )
        .unwrap();
        assert_eq!(policy.kernel, Kernel::Pipeline);
        assert_eq!(policy.chunk, Chunk::Fixed(4096));
        assert!(policy.staged_scales && policy.vae_sync && !policy.vae_attn4);
        assert_eq!(resolve(&[], "gfx1100").unwrap(), VideoExecution::default());
        assert_eq!(
            resolve(
                &[("TELA_VIDEO_SCALAR", "0"), ("TELA_VIDEO_GEMM", "pipeline")],
                "gfx1100"
            )
            .unwrap()
            .kernel,
            Kernel::Scalar
        );
        assert_eq!(
            resolve(&[("TELA_VIDEO_CHUNK", "off")], "gfx1100")
                .unwrap()
                .chunk,
            Chunk::Fixed(0)
        );
        for v in ["1", "-64", "65", "65537", "unknown"] {
            assert!(resolve(&[("TELA_VIDEO_CHUNK", v)], "gfx1100").is_err());
        }
        assert_eq!(
            resolve(&[("TELA_VIDEO_GEMM", "wide")], "gfx1100")
                .unwrap()
                .kernel,
            Kernel::Wide
        );
        assert_eq!(
            resolve(&[("TELA_VIDEO_GEMM", "vector")], "gfx1100")
                .unwrap()
                .kernel,
            Kernel::Vector
        );
        assert_eq!(
            resolve(&[("TELA_VIDEO_GEMM", "rank4x4")], "gfx1100")
                .unwrap()
                .kernel,
            Kernel::Rank4x4
        );
        assert_eq!(
            resolve(&[("TELA_VIDEO_GEMM", "panels")], "gfx1100")
                .unwrap()
                .kernel,
            Kernel::Panels
        );
        assert!(resolve(&[("TELA_VIDEO_GEMM", "panels")], "gfx1030").is_err());
        assert!(resolve(&[("TELA_VIDEO_GEMM", "rank4x4")], "gfx1030").is_err());
        assert!(resolve(&[("TELA_VIDEO_GEMM", "vector")], "gfx1030").is_err());
        assert!(resolve(&[("TELA_VIDEO_GEMM", "wide")], "gfx1030").is_err());
        assert!(resolve(&[("TELA_VIDEO_GEMM", "pipeline")], "gfx1030").is_err());
    }
}
