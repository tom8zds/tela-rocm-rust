//! Geometry checks shared by image render and the model-free planning command.
use super::{session::Result, str_arg};
use serde_json::{json, Value};
use tela_hip::dev_block::ImagePlan;

pub(super) const MAX_PATCHES: usize = ImagePlan::MAX_EDIT_PATCHES;
pub(super) const MAX_SIDE: usize = ImagePlan::MAX_CANVAS_SIDE;

pub(super) fn validate_target(width: usize, height: usize, editing: bool) -> Result<usize> {
    if width == 0 || height == 0 || width % 32 != 0 || height % 32 != 0 {
        return Err("image plan requires 32-aligned nonzero dimensions".into());
    }
    let target = (width / 32)
        .checked_mul(height / 32)
        .ok_or("image patch count overflow")?;
    if editing && target > MAX_PATCHES {
        return Err(
            format!("reference edit target has {target} patches, maximum {MAX_PATCHES}").into(),
        );
    }
    if target >= 65535 {
        return Err("image must leave room for conditioning in 65535 rows".into());
    }
    Ok(target)
}

pub(super) fn plan(
    width: usize,
    height: usize,
    condition: usize,
    references: usize,
    canvas: bool,
) -> Result<ImagePlan> {
    let target = validate_target(width, height, references > 0)?;
    if canvas {
        super::canvas::validate_size(width, height)?;
    }
    if !(1..=1536).contains(&condition) || references > 1024 {
        return Err("expected 1..1536 condition tokens and at most 1024 reference patches".into());
    }
    let rows = target
        .checked_add(condition + references)
        .ok_or("image row overflow")?;
    Ok(ImagePlan::for_render(rows)?)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum SweepMode {
    Auto,
    Off,
    Full,
    Compact,
}
impl SweepMode {
    pub fn resolve() -> Result<Self> {
        match std::env::var("TELA_IMAGE_DEVICE_SWEEP").as_deref() {
            Ok("1" | "full") => Ok(Self::Full),
            Ok("compact") => Ok(Self::Compact),
            Ok("0" | "off") => Ok(Self::Off),
            Ok("auto") | Err(std::env::VarError::NotPresent) => Ok(Self::Auto),
            _ => Err("TELA_IMAGE_DEVICE_SWEEP expects auto, 0, 1 or compact".into()),
        }
    }
    pub fn candidate(
        self,
        prefix: usize,
        h_lat: usize,
        w_lat: usize,
        blocks: usize,
        eligible: bool,
    ) -> Result<Option<tela_hip::edit_gpu::SweepShape>> {
        if self == Self::Off || (self == Self::Auto && !eligible) {
            return Ok(None);
        }
        let s = tela_hip::edit_gpu::SweepShape::new(prefix, h_lat, w_lat, blocks)?;
        Ok(Some(if self == Self::Full { s } else { s.compact() }))
    }
}
pub(super) fn auto_candidate(
    plan: ImagePlan,
    references: usize,
    canvas: bool,
    blocks: usize,
    steps: usize,
    packed: bool,
) -> bool {
    plan.reuse_v()
        && references == 1
        && !canvas
        && blocks == 50
        && steps == 6
        && packed
        && !plan.direct_tiles()
}

fn report(args: &[String]) -> Result<Value> {
    let mut seen = std::collections::HashSet::new();
    for pair in args[2..].chunks(2) {
        if pair.len() != 2
            || !matches!(
                pair[0].as_str(),
                "--size"
                    | "--attention"
                    | "--condition-tokens"
                    | "--reference-rows"
                    | "--canvas"
                    | "--free-mib"
                    | "--vram-budget"
            )
            || !seen.insert(&pair[0])
        {
            return Err(format!(
                "unknown, repeated or incomplete image-check argument {}",
                pair[0]
            )
            .into());
        }
    }
    let size = str_arg(args, "--size").ok_or("image-check requires --size WIDTHxHEIGHT")?;
    let (w, h) = size.split_once(['x', 'X']).ok_or("expected WIDTHxHEIGHT")?;
    let aligned = |v: &str| -> Result<usize> {
        let n = v.parse::<usize>()?;
        if !(1..=16384).contains(&n) {
            return Err("invalid image dimensions".into());
        }
        Ok(n.next_multiple_of(32))
    };
    let (w, h) = (aligned(w)?, aligned(h)?);
    let number = |key: &str, default: usize| -> Result<usize> {
        Ok(str_arg(args, key)
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(default))
    };
    let condition = number("--condition-tokens", 8)?;
    let references = number("--reference-rows", 0)?;
    let canvas = match str_arg(args, "--canvas").as_deref() {
        None | Some("off") => false,
        Some("on") => true,
        _ => return Err("--canvas expects on or off".into()),
    };
    let attention = str_arg(args, "--attention")
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or_else(|| tela_hip::dev_block::DitKernels::for_image().attention);
    super::request::check_attention(attention, references > 0 || canvas)?;
    let base = plan(w, h, condition, references, canvas)?.with_attention(attention, false);
    let reused = base.with_attention(attention, true);
    let p = base.for_attention(attention);
    let full = ImagePlan::new(p.rows(), p.compact())?.with_attention(attention, false);
    let mode = SweepMode::resolve()?;
    let candidate = mode.candidate(
        condition + references,
        h / 16,
        w / 16,
        50,
        super::studio::automatic_area_target()
            && attention == tela_hip::dev_block::Attention::Bf16Wmma
            && w * h / 1024 >= super::studio::AREA_MIN_PATCHES
            && auto_candidate(p, usize::from(references > 0), canvas, 50, 6, true),
    )?;
    let requested = candidate.map_or(0, |s| s.extra_bytes());
    let mut extra = if mode == SweepMode::Auto {
        0
    } else {
        requested
    };
    let mut r = json!({"ok":true,"image_render":false,"size":[w,h],"device_sweep_extra_bytes":extra,"candidate_extra_bytes":requested,"target_rows":w*h/1024,"reference_rows":references,
        "condition_tokens":condition,"canvas":canvas,"joint_rows":p.rows(),"padded_rows":p.padded_rows(),"compact":p.compact(),
        "attention":attention.name(),"image_workspace":p.workspace(),"direct_tiles":p.direct_tiles(),"reuse_v_scratch_bytes":reused.bytes(),"separate_scratch_bytes":base.bytes(),
        "tile_rows":p.tile_rows(),"scratch_bytes":p.bytes(),"untiled_scratch_bytes":full.bytes(),"global_attention":true,"vae_tiles":tela_hip::vae_gpu::decode_tile_count(w,h)});
    let limit = str_arg(args, "--vram-budget")
        .filter(|v| v != "auto")
        .map(|v| super::ram::parse_limit(&v, 0))
        .transpose()?;
    if limit.is_some() && str_arg(args, "--free-mib").is_none() {
        return Err("--vram-budget estimate requires --free-mib".into());
    }
    if let Some(free) = str_arg(args, "--free-mib") {
        let free = free
            .parse::<usize>()?
            .checked_mul(1 << 20)
            .ok_or("memory overflow")?;
        let block = super::block_payload(true);
        let reserve = super::image_reserve_bytes();
        let other = 1usize << 30;
        // Account for scratch before calling the same budget function as render.
        let mut sweep = super::residency::Sweep {
            plan: p,
            extra,
            steps: 6,
            blocks: 50,
            device_bytes: block,
            disk_bytes: 0,
            limit,
        };
        if mode == SweepMode::Auto
            && requested > 0
            && sweep.preserves_slots(
                free.saturating_sub(p.bytes() + other),
                0,
                reserve,
                requested,
            )
        {
            extra = requested;
            sweep.extra = extra;
            r["device_sweep_extra_bytes"] = json!(extra);
        }
        let room = sweep.budget(free.saturating_sub(p.bytes() + other + extra), 0, reserve)?;
        r["estimate"] = json!({"assumed_free_bytes":free,"w4a8_slot_bytes":block,"vram_limit_bytes":limit,
            "reserve_bytes":reserve,"other_bytes":other,"w4a8_resident_blocks":(room/block).min(50)});
    }
    Ok(r)
}
pub(super) fn run(args: &[String]) -> Result<()> {
    println!("{}", report(args)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rdna2_planning_validates_architecture_and_layout() {
        let report_for = |suffix: &str| {
            let args = format!("tela image-check --size 576x1024 --attention ck-rdna2 {suffix}");
            report(
                &args
                    .split_whitespace()
                    .map(str::to_owned)
                    .collect::<Vec<_>>(),
            )
        };
        assert!(report_for("--canvas on").is_err());
        assert!(report_for("--reference-rows 1").is_err());
        if cfg!(all(tela_gfx1030, target_os = "linux")) {
            let v = report_for("").unwrap();
            assert_eq!(v["attention"], "ck-rdna2");
            assert_eq!(v["scratch_bytes"], v["separate_scratch_bytes"]);
        } else {
            assert!(report_for("").is_err());
        }
    }
    #[test]
    fn studio_high_res_reference_and_canvas_limits() {
        for (w, h) in [
            (2048, 2048),
            (1536, 2720),
            (2144, 3808),
            (2816, 2816),
            (4096, 4096),
            (3072, 5440),
            (6112, 2624),
        ] {
            for canvas in [true, false] {
                let p = plan(w, h, 1536, 1024, canvas).unwrap();
                assert_eq!(p.rows(), w * h / 1024 + 2560);
            }
        }
        assert!(plan(4096, 4128, 20, 1, false).is_err());
        assert!(plan(4096, 4128, 20, 0, true).is_err());
        assert!(plan(4096, 4128, 20, 0, false).is_ok());
        assert!(plan(512, 512, 1537, 0, false).is_err());
        assert!(plan(512, 512, 20, 1025, false).is_err());
    }
    #[test]
    fn only_normal_single_reference_sweeps_are_automatic() {
        let p = ImagePlan::new(18232, true)
            .unwrap()
            .chunk("auto")
            .unwrap()
            .with_attention(tela_hip::dev_block::Attention::Bf16Wmma, true);
        assert!(auto_candidate(p, 1, false, 50, 6, true));
        for (n, canvas, b, s, packed) in [
            (0, false, 50, 6, true),
            (1, true, 50, 6, true),
            (2, false, 50, 6, true),
            (1, false, 49, 6, true),
            (1, false, 50, 4, true),
            (1, false, 50, 6, false),
        ] {
            assert!(!auto_candidate(p, n, canvas, b, s, packed));
        }
        assert!(!auto_candidate(
            p.with_direct_tiles(true),
            1,
            false,
            50,
            6,
            true
        ));
        for (mode, eligible, expected) in [
            (SweepMode::Auto, false, None),
            (SweepMode::Auto, true, Some("compact")),
            (SweepMode::Full, false, Some("full")),
            (SweepMode::Compact, false, Some("compact")),
            (SweepMode::Off, true, None),
        ] {
            assert_eq!(
                mode.candidate(1912, 340, 192, 50, eligible)
                    .unwrap()
                    .map(|s| s.mode()),
                expected
            );
        }
    }
    #[test]
    fn diagnostics_do_not_require_a_model() {
        let run = |args: &str| {
            report(
                &format!("tela image-check {args}")
                    .split_whitespace()
                    .map(String::from)
                    .collect::<Vec<_>>(),
            )
        };
        let p =
            run("--size 4095x4096 --reference-rows 100 --condition-tokens 115 --free-mib 15000")
                .unwrap();
        assert_eq!(p["joint_rows"], 16599);
        assert_eq!(p["image_render"], false);
        assert_eq!(p["vae_tiles"], 441);
        assert!(run("--size 4096x4096 --free-mib 15000 --vram-budget 512mb").is_err());
        assert_eq!(p["estimate"]["w4a8_slot_bytes"], 217004032);
        for bad in [
            "--size 0x64",
            "--size 1x2 --canvas foo",
            "--size 4x4 --size 4x4",
            "--size 256x256 --bogus 1",
        ] {
            assert!(run(bad).is_err());
        }
    }
    #[test]
    #[ignore = "requires idle gfx1100 and TELA_IMAGE_VAE; no user inputs, files or DiT"]
    fn image_vae_decode_comparison() -> Result<()> {
        use sha2::{Digest, Sha256};
        use std::time::Instant;
        use tela_hip::vae_gpu::ImageVaeMode::{Fused, Queued, Sync};
        tela_hip::select_device(0)?;
        let path = std::env::var_os("TELA_IMAGE_VAE").ok_or("set TELA_IMAGE_VAE")?;
        let mut vae = super::super::load_vae(std::path::Path::new(&path), 0)?;
        let layers = vae.num_layers();
        assert_eq!(layers, 24);
        if cfg!(windows)
            && env!("TELA_COMPILED_ARCH") == "gfx1100"
            && std::env::var_os("TELA_IMAGE_VAE_LINEAR").is_none()
        {
            assert_eq!(vae.mode(), Fused);
        }
        let (w, h) = (32, 48);
        let input = tela_core::noise::Noise::Gaussian(781).generate(24 * h * w);
        let modes = [Sync, Queued, Fused];
        let mut times = [Vec::new(), Vec::new(), Vec::new()];
        let mut expected: Option<Vec<f32>> = None;
        // One warm decode per implementation and three rotated whole-stage
        // trials. Every download and seam is included, comparisons are outside.
        for rep in 0..4 {
            for j in 0..3 {
                let i = (rep + j) % 3;
                vae.set_mode(modes[i]);
                let start = Instant::now();
                let pixels = vae.decode(&input, h, w, layers, 1e-5)?;
                let elapsed = start.elapsed().as_secs_f64() * 1000.;
                if rep != 0 {
                    times[i].push(elapsed);
                }
                assert_eq!(pixels.len(), w * 16 * h * 16 * 3);
                assert!(pixels.iter().all(|v| v.is_finite()));
                if let Some(base) = &expected {
                    if let Some(at) = pixels
                        .iter()
                        .zip(base)
                        .position(|(x, y)| x.to_bits() != y.to_bits())
                    {
                        return Err(
                            format!("{:?} changed channel {at} on trial {rep}", modes[i]).into(),
                        );
                    }
                } else {
                    expected = Some(pixels);
                }
            }
        }
        let digest = format!(
            "{:x}",
            Sha256::digest(bytemuck::cast_slice::<f32, u8>(&expected.unwrap()))
        );
        for (i, t) in times.iter_mut().enumerate() {
            let raw = t.clone();
            t.sort_by(f64::total_cmp);
            eprintln!(
                "TPES_IMAGE_VAE_STAGE {}",
                json!({"size":[w*16,h*16],"input":"synthetic-latent","layers":layers,
                "tiles":tela_hip::vae_gpu::decode_tile_count(w*16,h*16),"mode":modes[i].name(),"warmup":1,"samples_ms":raw,
                "median_ms":t[1],"min_ms":t[0],"max_ms":t[2],"fp32_exact":true,"fp32_sha256":digest})
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires idle gfx1100 and TELA_IMAGE_VAE"]
    fn real_vae_tile_reuse() -> Result<()> {
        tela_hip::select_device(0)?;
        let path = std::env::var_os("TELA_IMAGE_VAE").ok_or("set TELA_IMAGE_VAE")?;
        let mut vae = super::super::load_vae(std::path::Path::new(&path), 0)?;
        use tela_hip::vae_gpu::ImageVaeMode;
        vae.set_mode(ImageVaeMode::Sync);
        let layers = vae.num_layers();
        assert!(layers > 0);
        // 448x448 is exactly four 256x256 tiles with a 64 px overlap.
        let input: Vec<_> = (0..24 * 28 * 28)
            .map(|i| ((i * 733 % 1999) as f32 - 999.) / 1024.)
            .collect();
        let mut progress = Vec::new();
        let image =
            vae.decode_with_progress(&input, 28, 28, layers, 1e-5, |a, b| progress.push((a, b)))?;
        assert_eq!(progress, [(1, 4), (2, 4), (3, 4), (4, 4)]);
        assert!(image.iter().all(|v| v.is_finite()));
        for mode in [ImageVaeMode::Queued, ImageVaeMode::Fused] {
            vae.set_mode(mode);
            let mut steps = Vec::new();
            let actual =
                vae.decode_with_progress(&input, 28, 28, layers, 1e-5, |i, n| steps.push((i, n)))?;
            assert_eq!(progress, steps);
            assert_eq!(image.len(), actual.len());
            if let Some(i) = image
                .iter()
                .zip(&actual)
                .position(|(a, b)| a.to_bits() != b.to_bits())
            {
                return Err(format!("image VAE {mode:?} pixel mismatch at {i}").into());
            }
            eprintln!(
                "image VAE {mode:?} exact={} tiles=4 layers={layers}",
                actual.len()
            );
        }
        vae.set_mode(ImageVaeMode::Sync);
        for y in [0, 12] {
            for x in [0, 12] {
                let mut tile = Vec::new();
                for c in 0..24 {
                    for r in 0..16 {
                        let base = (c * 28 + y + r) * 28 + x;
                        tile.extend_from_slice(&input[base..base + 16]);
                    }
                }
                let single = vae.decode(&tile, 16, 16, layers, 1e-5)?;
                let y0 = if y == 0 { 0 } else { 64 };
                let x0 = if x == 0 { 0 } else { 64 };
                for c in 0..3 {
                    for r in y0..y0 + 192 {
                        let src = (c * 256 + r) * 256 + x0;
                        let dst = (c * 448 + y * 16 + r) * 448 + x * 16 + x0;
                        assert_eq!(
                            single[src..src + 192],
                            image[dst..dst + 192],
                            "tile {x}/{y} c={c} r={r}"
                        );
                    }
                }
            }
        }
        Ok(())
    }
    #[test]
    fn rounded_geometry_and_session_preflight() {
        let req = |size: &str| {
            let args = [
                "--prompt",
                "photo",
                "--size",
                size,
                "--ref",
                "one.png:0.92mp",
                "--canvas",
                "canvas.png",
                "--mask",
                "mask.png",
                "-o",
                "poster.png",
            ]
            .map(str::to_string);
            super::super::studio::translate(&args)?.request.validate()
        };
        assert!(req("4095x4096").is_ok());
        assert!(req("4097x4096").is_err());
        assert!(req("6145x2048").is_err());
        for (w, h) in [
            (2144, 3808),
            (2432, 3264),
            (3264, 2432),
            (3840, 2176),
            (4320, 1856),
            (2816, 2816),
            (3072, 5440),
            (3456, 4608),
            (4608, 3456),
            (5120, 2880),
            (6112, 2624),
            (4096, 4096),
        ] {
            let image = req(&format!("{w}x{h}")).unwrap().image;
            assert_eq!((image.width, image.height), (w, h));
            assert_eq!(image.schedule.steps(), 6);
        }
    }
    #[test]
    #[ignore = "requires idle gfx1100 and TELA_IMAGE_DIT; no model execution on the CPU"]
    fn real_image_block_tiles() -> Result<()> {
        for (rows, chunk, mode, fused) in [
            (65, 64, "bf16", false),
            (193, 64, "bf16", true),
            (257, 128, "int8", true),
            (257, 128, "bf16-wmma", true),
            (255, 64, "bf16-compensated", true),
            (4226, 2048, "bf16", true),
            (4226, 2048, "bf16-wmma", true),
            (8119, 2048, "bf16-wmma", true),
            (16530, 2048, "bf16-wmma", true),
        ] {
            compare_block(rows, chunk, mode, fused, None)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires idle gfx1100 and TELA_IMAGE_DIT, no private inputs"]
    fn poster_text_response() -> Result<()> {
        // Same 3072x5440 target. Compare old edge sizing to the production
        // area grid; only the synthetic instruction changes within a pair.
        for reference in [60, 943] {
            compare_block(
                16320 + 26 + reference * 2,
                2048,
                "bf16-wmma",
                true,
                Some(reference),
            )?;
        }
        Ok(())
    }
    fn compare_block(
        rows: usize,
        chunk: usize,
        mode: &str,
        fused: bool,
        reference: Option<usize>,
    ) -> Result<()> {
        use tela_hip::{
            dev_block::{
                dev_block_forward, BlockModulation, DevBlockScratch, DitKernels, WeightStaging,
                HIDDEN, ROT_DIM,
            },
            DeviceBuffer, DeviceScratch,
        };
        tela_hip::select_device(0)?;
        let st = tela_core::MappedSafeTensors::open(std::env::var("TELA_IMAGE_DIT")?)?;
        let packed = st.has("blocks.0.attn.qkv_proj.weight_codebook");
        let tmp = DeviceScratch::new();
        let block = super::super::upload_image_block(&st, 0, None, packed, packed, &tmp);
        let mut staging = if packed {
            Some(WeightStaging::new(tmp)?)
        } else {
            None
        };
        let had = DeviceBuffer::upload(tela_core::convrot::hadamard256_cached())?;
        let modulation = BlockModulation::new(
            &(0..4 * 6 * HIDDEN)
                .map(|i| ((i * 73 % 1997) as f32 - 998.) / 4096.)
                .collect::<Vec<_>>(),
        )?;
        // Synthetic layout: four label tokens, two vision delimiters,
        // one vision token and one VAE row per patch, twenty instruction rows.
        let visual = reference.unwrap_or(0);
        let instruction = 6 + visual..26 + visual;
        let target = instruction.end + visual;
        let slots: Vec<i32> = (0..rows)
            .map(|r| {
                if reference.is_some() {
                    if r < 4 || instruction.contains(&r) {
                        return 1;
                    }
                    if (instruction.end..target).contains(&r) {
                        return 3;
                    }
                    return 0;
                }
                if r < 24 {
                    1
                } else if r < 146 || r % 157 == 0 {
                    3
                } else {
                    0
                }
            })
            .collect();
        let indices = DeviceBuffer::upload(&slots)?;
        let angles = (0..rows * ROT_DIM / 2).map(|i| (i * 79 % 1997) as f32 / 1024.);
        let cos = DeviceBuffer::upload(
            &angles
                .clone()
                .map(|v| tela_core::to_bf16(v.cos()))
                .collect::<Vec<_>>(),
        )?;
        let sin = DeviceBuffer::upload(
            &angles
                .map(|v| tela_core::to_bf16(v.sin()))
                .collect::<Vec<_>>(),
        )?;
        let n = rows * HIDDEN;
        let mut data: Vec<u16> = (0..n)
            .map(|i| {
                (tela_core::to_bf16(((i * 71 % 1997) as f32 - 998.) / 1024.).to_bits() >> 16) as u16
            })
            .collect();
        data.extend([0x7fc1; 256]);
        let mut run = |plan, data: &[u16]| -> Result<Vec<u16>> {
            let mut scratch = DevBlockScratch::for_image(plan)?;
            scratch.kernels = DitKernels::for_image();
            scratch.kernels.attention = mode.parse()?;
            scratch.kernels.fused_projection = fused;
            let mut h = DeviceBuffer::upload(data)?;
            dev_block_forward(
                &mut h,
                &block,
                staging.as_mut(),
                &mut scratch,
                &modulation,
                &indices,
                &cos,
                &sin,
                Some(&had),
                None,
                1e-5,
            )?;
            let mut out = vec![0u16; data.len()];
            h.download(&mut out)?;
            assert_eq!(out[n..], data[n..], "output guard");
            assert!(out[..n].iter().all(|x| x & 0x7f80 != 0x7f80));
            assert_ne!(&out[..128], &data[..128]);
            Ok(out)
        };
        let full = ImagePlan::new(rows, true)?;
        let baseline = run(full, &data)?;
        let tile_plan = full.chunk(&chunk.to_string())?;
        let tiled = run(tile_plan, &data)?;
        if let Some(at) = baseline.iter().zip(&tiled).position(|(a, b)| a != b) {
            return Err(format!("{rows} rows {mode} mismatch at {at}").into());
        }
        drop(tiled);
        let direct = run(tile_plan.with_direct_tiles(true), &data)?;
        assert!(baseline == direct, "direct tile mismatch at {rows} {mode}");
        drop(direct);
        let compact = full
            .chunk(&chunk.to_string())?
            .with_attention(mode.parse()?, true);
        if compact.reuse_v() {
            let out = run(compact, &data)?;
            assert!(out == baseline, "V reuse mismatch at {rows} rows {mode}");
            drop(out);
            assert!(
                baseline == run(compact.with_direct_tiles(true), &data)?,
                "direct tile and V reuse mismatch"
            );
            if rows <= 4226 {
                assert!(run(full.with_attention(mode.parse()?, true), &data)? == baseline);
            }
        }
        if reference.is_some() {
            assert_eq!(rows - target, 16320);
            // Invert only the synthetic instruction. All other inputs,
            // weights, positions and modulation indices stay bit-identical.
            for v in &mut data[instruction.start * HIDDEN..instruction.end * HIDDEN] {
                *v ^= 0x8000;
            }
            let changed = run(tile_plan, &data)?;
            let mut counts = Vec::new();
            for start in (0..rows).step_by(chunk) {
                let range = start.max(target) * HIDDEN..(start + chunk).min(rows) * HIDDEN;
                let count = baseline[range.clone()]
                    .iter()
                    .zip(&changed[range])
                    .filter(|(a, b)| a != b)
                    .count();
                assert!(count > 0, "no target response to text at tile {start}");
                counts.push(count);
            }
            assert_eq!(counts.len(), 9);
            eprintln!("poster text sensitivity rows={rows} reference={visual} target_start={target} changed elements per target tile {counts:?}");
        }
        eprintln!("image_block_tiles rows={rows} chunk={chunk} attention={mode} fused={fused} exact={n} guard_ok");
        Ok(())
    }
}
