//! Offline CPU/host tests for the SeedVR2 core contracts.

use super::color_fix::rank_match;
use super::*;
use crate::safetensors::SafeTensors;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp_dir(tag: &str) -> TempDir {
    let id = TEST_ID.fetch_add(1, Ordering::Relaxed);
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("target")
        .join("seedvr2-test-tmp")
        .join(format!("{tag}-{}-{id}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    TempDir(dir)
}

struct Synth {
    tensors: Vec<(String, String, Vec<usize>, Vec<u8>)>,
}

impl Synth {
    fn new() -> Self {
        Self {
            tensors: Vec::new(),
        }
    }
    fn add_raw(&mut self, name: &str, dtype: &str, shape: &[usize], data: Vec<u8>) {
        self.tensors
            .push((name.to_string(), dtype.to_string(), shape.to_vec(), data));
    }
    fn add_dummy(&mut self, name: &str, dtype: &str, shape: &[usize]) {
        let n: usize = shape.iter().product();
        let esz = match dtype {
            "F32" | "I32" => 4,
            "F16" | "BF16" => 2,
            "I8" | "U8" | "F8_E4M3" => 1,
            "I64" => 8,
            _ => panic!("dtype {dtype}"),
        };
        self.add_raw(name, dtype, shape, vec![0u8; n * esz]);
    }
    fn add_u8(&mut self, name: &str, data: &[u8]) {
        self.add_raw(name, "U8", &[data.len()], data.to_vec());
    }
    fn add_f32_vals(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
        let mut data = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        self.add_raw(name, "F32", shape, data);
    }
    fn remove(&mut self, name: &str) {
        self.tensors.retain(|t| t.0 != name);
    }
    fn bytes(&self) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, data) in &self.tensors {
            let start = payload.len();
            payload.extend_from_slice(data);
            let end = payload.len();
            header.insert(
                name.clone(),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
            );
        }
        let hbytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + hbytes.len() + payload.len());
        out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hbytes);
        out.extend_from_slice(&payload);
        out
    }
    fn open(&self) -> SafeTensors {
        SafeTensors::from_bytes(self.bytes()).unwrap()
    }
}

fn synthetic_seedvr2(
    pfx: &str,
    depth: usize,
    mm_layers: usize,
    dim: usize,
    mlp_hidden: usize,
    swiglu: bool,
    is_i8: bool,
    has_out_norm: bool,
    freqs_n: usize,
    cq_json: &str,
) -> Synth {
    let mut s = Synth::new();
    let d = dim;
    s.add_dummy(&format!("{pfx}positive_conditioning"), "BF16", &[4, 5120]);
    s.add_dummy(&format!("{pfx}negative_conditioning"), "BF16", &[6, 5120]);
    s.add_dummy(&format!("{pfx}vid_in.proj.weight"), "F16", &[d, 132]);
    s.add_dummy(&format!("{pfx}vid_out.proj.weight"), "F16", &[64, d]);
    s.add_dummy(&format!("{pfx}txt_in.weight"), "F16", &[d, 5120]);
    s.add_dummy(&format!("{pfx}emb_in.proj_out.weight"), "F16", &[6 * d, d]);
    if has_out_norm {
        s.add_dummy(&format!("{pfx}vid_out_norm.weight"), "F16", &[d]);
        s.add_dummy(&format!("{pfx}vid_out_ada.out_scale"), "F16", &[d]);
        s.add_dummy(&format!("{pfx}vid_out_ada.out_shift"), "F16", &[d]);
    }
    for i in 0..depth {
        let bp = format!("{pfx}blocks.{i}.");
        s.add_dummy(&format!("{bp}attn.rope.rope.freqs"), "F16", &[freqs_n]);
        let shared = i >= mm_layers;
        let branches: Vec<&str> = if shared {
            vec!["all"]
        } else {
            vec!["vid", "txt"]
        };
        for b in branches {
            s.add_dummy(&format!("{bp}attn.norm_q.{b}.weight"), "F16", &[128]);
            for (stem, r, c) in [
                (format!("{bp}attn.proj_qkv.{b}"), 3 * d, d),
                (format!("{bp}attn.proj_out.{b}"), d, d),
            ] {
                if is_i8 {
                    s.add_dummy(&format!("{stem}.weight"), "I8", &[r, c]);
                    let scales = vec![1.0f32; r];
                    s.add_f32_vals(&format!("{stem}.weight_scale"), &[r, 1], &scales);
                    s.add_u8(&format!("{stem}.comfy_quant"), cq_json.as_bytes());
                } else {
                    s.add_dummy(&format!("{stem}.weight"), "F16", &[r, c]);
                }
            }
            for (stem, r, c) in [
                (format!("{bp}mlp.{b}.proj_in"), mlp_hidden, d),
                (format!("{bp}mlp.{b}.proj_out"), d, mlp_hidden),
            ] {
                if is_i8 {
                    s.add_dummy(&format!("{stem}.weight"), "I8", &[r, c]);
                    let scales = vec![1.0f32; r];
                    s.add_f32_vals(&format!("{stem}.weight_scale"), &[r, 1], &scales);
                    s.add_u8(&format!("{stem}.comfy_quant"), cq_json.as_bytes());
                } else {
                    s.add_dummy(&format!("{stem}.weight"), "F16", &[r, c]);
                }
            }
            if swiglu {
                let stem = format!("{bp}mlp.{b}.proj_in_gate");
                if is_i8 {
                    s.add_dummy(&format!("{stem}.weight"), "I8", &[mlp_hidden, d]);
                    s.add_f32_vals(
                        &format!("{stem}.weight_scale"),
                        &[mlp_hidden, 1],
                        &vec![1.0f32; mlp_hidden],
                    );
                    s.add_u8(&format!("{stem}.comfy_quant"), cq_json.as_bytes());
                } else {
                    s.add_dummy(&format!("{stem}.weight"), "F16", &[mlp_hidden, d]);
                }
            }
        }
    }
    s
}

fn full_dit_fixture() -> Synth {
    // Add the remaining fixed/ada/bias tensors so validate_dit_tensors succeeds.
    let mut s = synthetic_seedvr2(
        "",
        2,
        1,
        256,
        512,
        true,
        true,
        true,
        21,
        r#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#,
    );
    // add fixed bias / emb tensors
    for (name, shape) in [
        ("vid_in.proj.bias", vec![256]),
        ("txt_in.bias", vec![256]),
        ("emb_in.proj_in.weight", vec![256, 256]),
        ("emb_in.proj_in.bias", vec![256]),
        ("emb_in.proj_hid.weight", vec![256, 256]),
        ("emb_in.proj_hid.bias", vec![256]),
        ("emb_in.proj_out.bias", vec![6 * 256]),
        ("vid_out.proj.bias", vec![64]),
        ("vid_out_norm.weight", vec![256]),
        ("vid_out_ada.out_scale", vec![256]),
        ("vid_out_ada.out_shift", vec![256]),
    ] {
        s.add_dummy(name, "F16", &shape);
    }
    for i in 0..2usize {
        let bp = format!("blocks.{i}.");
        let shared = i >= 1;
        let branches: Vec<&str> = if shared {
            vec!["all"]
        } else {
            vec!["vid", "txt"]
        };
        for b in branches {
            let ap = format!("{bp}ada.{b}.");
            for n in [
                "attn_shift",
                "attn_scale",
                "attn_gate",
                "mlp_shift",
                "mlp_scale",
                "mlp_gate",
            ] {
                s.add_dummy(&format!("{ap}{n}"), "F16", &[256]);
            }
            s.add_dummy(&format!("{bp}attn.norm_k.{b}.weight"), "F16", &[128]);
            s.add_dummy(&format!("{bp}attn.proj_out.{b}.bias"), "F16", &[256]);
        }
    }
    s
}

fn full_vae_fixture() -> Synth {
    let mut s = Synth::new();
    let add_norm = |s: &mut Synth, p: &str, c: usize| {
        s.add_dummy(&format!("{p}.weight"), "F16", &[c]);
        s.add_dummy(&format!("{p}.bias"), "F16", &[c]);
    };
    let add_conv =
        |s: &mut Synth, p: &str, co: usize, ci: usize, kt: usize, kh: usize, kw: usize| {
            s.add_dummy(&format!("{p}.weight"), "F16", &[co, ci, kt, kh, kw]);
            s.add_dummy(&format!("{p}.bias"), "F16", &[co]);
        };
    // Real EMA VAE mid-block attention projections are 2D Linear `[co, ci]`.
    let add_linear = |s: &mut Synth, p: &str, co: usize, ci: usize| {
        s.add_dummy(&format!("{p}.weight"), "F16", &[co, ci]);
        s.add_dummy(&format!("{p}.bias"), "F16", &[co]);
    };
    let add_resnet = |s: &mut Synth, p: &str, ci: usize, co: usize| {
        add_norm(s, &format!("{p}.norm1"), ci);
        add_conv(s, &format!("{p}.conv1"), co, ci, 3, 3, 3);
        add_norm(s, &format!("{p}.norm2"), co);
        add_conv(s, &format!("{p}.conv2"), co, co, 3, 3, 3);
        if ci != co {
            add_conv(s, &format!("{p}.conv_shortcut"), co, ci, 1, 1, 1);
        }
    };
    let add_mid = |s: &mut Synth, p: &str, c: usize| {
        add_resnet(s, &format!("{p}.resnets.0"), c, c);
        add_norm(s, &format!("{p}.attentions.0.group_norm"), c);
        add_linear(s, &format!("{p}.attentions.0.to_q"), c, c);
        add_linear(s, &format!("{p}.attentions.0.to_k"), c, c);
        add_linear(s, &format!("{p}.attentions.0.to_v"), c, c);
        add_linear(s, &format!("{p}.attentions.0.to_out.0"), c, c);
        add_resnet(s, &format!("{p}.resnets.1"), c, c);
    };
    add_conv(&mut s, "encoder.conv_in", 128, 3, 3, 3, 3);
    let mut ci = 128usize;
    for i in 0..4usize {
        let co = K_ENC_CH[i] as usize;
        let bp = format!("encoder.down_blocks.{i}");
        add_resnet(&mut s, &format!("{bp}.resnets.0"), ci, co);
        add_resnet(&mut s, &format!("{bp}.resnets.1"), co, co);
        if i < 3 {
            let kt = if i >= 1 { 3 } else { 1 };
            add_conv(
                &mut s,
                &format!("{bp}.downsamplers.0.conv"),
                co,
                co,
                kt,
                3,
                3,
            );
        }
        ci = co;
    }
    add_mid(&mut s, "encoder.mid_block", 512);
    add_norm(&mut s, "encoder.conv_norm_out", 512);
    add_conv(&mut s, "encoder.conv_out", 32, 512, 3, 3, 3);
    add_conv(&mut s, "decoder.conv_in", 512, 16, 3, 3, 3);
    add_mid(&mut s, "decoder.mid_block", 512);
    let mut ci = 512usize;
    for i in 0..4usize {
        let co = K_DEC_CH[i] as usize;
        let bp = format!("decoder.up_blocks.{i}");
        add_resnet(&mut s, &format!("{bp}.resnets.0"), ci, co);
        add_resnet(&mut s, &format!("{bp}.resnets.1"), co, co);
        add_resnet(&mut s, &format!("{bp}.resnets.2"), co, co);
        if i < 3 {
            let tr = if i < 2 { 2 } else { 1 };
            add_conv(
                &mut s,
                &format!("{bp}.upsamplers.0.upscale_conv"),
                co * 4 * tr,
                co,
                1,
                1,
                1,
            );
            add_conv(&mut s, &format!("{bp}.upsamplers.0.conv"), co, co, 3, 3, 3);
        }
        ci = co;
    }
    add_norm(&mut s, "decoder.conv_norm_out", 128);
    add_conv(&mut s, "decoder.conv_out", 3, 128, 3, 3, 3);
    s
}

#[test]
fn options_parse_aliases_and_modifiers() {
    for alias in [
        "seedvr2",
        "seedvr2-3b",
        "seedvr2_3b",
        "seedvr2:x2",
        "seedvr2-3b:x2:color-fix=wavelet",
    ] {
        let o = parse_upscaler_spec(alias).unwrap();
        assert_eq!(o.checkpoint, "seedvr2");
        assert!(!o.explicit_model);
        assert_eq!(o.scale, 2.0);
    }
    let o = parse_upscaler_spec(
        "seedvr2:x2:color-fix=lab:batch=21:overlap=2:tile=512:tile-overlap=64:noise=0.5:seed=42:quant=auto:vae=my.safetensors",
    )
    .unwrap();
    assert_eq!(o.scale, 2.0);
    assert_eq!(o.color_fix, ColorFixKind::Lab);
    assert_eq!(o.batch_frames, 21);
    assert_eq!(o.temporal_overlap, 2);
    assert_eq!(o.tile_size, 512);
    assert_eq!(o.tile_overlap, 64);
    assert_eq!(o.noise_scale, 0.5);
    assert_eq!(o.seed, Some(42));
    assert_eq!(o.quant, None);
    assert_eq!(o.vae.as_deref(), Some("my.safetensors"));

    let o = parse_upscaler_spec("seedvr2:x2:color-fix=none:quant=int8").unwrap();
    assert_eq!(o.color_fix, ColorFixKind::Off);
    assert_eq!(o.quant, Some(WeightFormat::Int8));
    let o = parse_upscaler_spec("seedvr2:quant=fp16").unwrap();
    assert_eq!(o.quant, Some(WeightFormat::Bf16));
    let o = parse_upscaler_spec("seedvr2_ema_3b_fp16.safetensors:batch=0:tile=0:tile-overlap=0:overlap=0:noise=2:seed=18446744073709551615").unwrap();
    assert!(o.explicit_model);
    assert_eq!(o.checkpoint, "seedvr2_ema_3b_fp16.safetensors");
    assert_eq!(o.batch_frames, 0);
    assert_eq!(o.tile_size, 0);
    assert_eq!(o.seed, Some(u64::MAX));
    let o = parse_upscaler_spec("/models/seedvr2/custom.safetensors:x2").unwrap();
    assert!(o.explicit_model);
    assert_eq!(o.checkpoint, "/models/seedvr2/custom.safetensors");
}

#[test]
fn options_reject_invalid_and_7b() {
    for bad in ["seedvr2-7b", "seedvr2_7b", "seedvr2-7b-sharp"] {
        let e = parse_upscaler_spec(bad).unwrap_err().0;
        assert!(e.contains("7B") && e.contains("not supported"), "{e}");
    }
    for (spec, needle) in [
        ("seedvr2:x4", "x2"),
        ("seedvr2:x1", "x2"),
        ("seedvr2:x2:x2", "duplicate scale"),
        ("seedvr2:batch=6", "4n+1"),
        ("seedvr2:batch=2", "4n+1"),
        ("seedvr2:overlap=-1", "overlap"),
        ("seedvr2:tile=100", "multiple of 16"),
        ("seedvr2:tile=48", "multiple of 16"),
        ("seedvr2:tile-overlap=4", "multiple of 8"),
        ("seedvr2:noise=2.5", "[0, 2]"),
        ("seedvr2:noise=nan", "noise"),
        ("seedvr2:color-fix=sepia", "color-fix"),
        ("seedvr2:quant=int4", "quant"),
        ("seedvr2:creativity=4", "unsupported SeedVR2 modifier"),
        ("seedvr2:foo", "unknown modifier"),
        ("seedvr2::x2", "empty modifier"),
        ("seedvr2:seed=x", "seed"),
        ("seedvr2:vae=a.safetensors:vae=b.safetensors", "vae"),
        ("", "expected"),
    ] {
        let e = parse_upscaler_spec(spec).unwrap_err().0;
        assert!(
            e.contains(needle),
            "spec={spec} err={e} expected needle={needle}"
        );
    }
    for ok in [
        "seedvr2:batch=1",
        "seedvr2:batch=5",
        "seedvr2:batch=13",
        "seedvr2:tile=64",
        "seedvr2:tile=80",
        "seedvr2:tile-overlap=8",
        "seedvr2:noise=0",
        "seedvr2:noise=2",
    ] {
        assert!(parse_upscaler_spec(ok).is_ok(), "{ok}");
    }
}

#[test]
fn weight_format_resolution_rules() {
    let arch = ArchConfig {
        depth: 2,
        dim: 3072,
        mlp_hidden: 12288,
        weight_format: WeightFormat::Bf16,
        ..ArchConfig::default()
    };
    let auto = SeedVr2Options::default();
    assert_eq!(
        resolve_weight_format(&arch, &auto).unwrap(),
        (WeightFormat::Int8, true)
    );
    let bf16 = parse_upscaler_spec("seedvr2:quant=bf16").unwrap();
    assert_eq!(
        resolve_weight_format(&arch, &bf16).unwrap(),
        (WeightFormat::Bf16, false)
    );
    let i8 = parse_upscaler_spec("seedvr2:quant=int8").unwrap();
    assert_eq!(
        resolve_weight_format(&arch, &i8).unwrap(),
        (WeightFormat::Int8, true)
    );

    let small = ArchConfig {
        dim: 64,
        mlp_hidden: 128,
        ..arch.clone()
    };
    assert_eq!(
        resolve_weight_format(&small, &auto).unwrap(),
        (WeightFormat::Bf16, false)
    );
    let e = resolve_weight_format(&small, &i8).unwrap_err().0;
    assert!(e.contains("divisible by 256"), "{e}");

    let pre = ArchConfig {
        dim: 2560,
        mlp_hidden: 6912,
        weight_format: WeightFormat::Int8,
        ..arch.clone()
    };
    assert_eq!(
        resolve_weight_format(&pre, &auto).unwrap(),
        (WeightFormat::Int8, false)
    );
    let e = resolve_weight_format(&pre, &bf16).unwrap_err().0;
    assert!(e.contains("pre-quantized INT8"), "{e}");
    assert_eq!(
        resolve_weight_format(&pre, &i8).unwrap(),
        (WeightFormat::Int8, false)
    );
}

#[test]
fn probe_arch_variants_mirror_reference() {
    let cq = r#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#;
    // 3B-shaped mini INT8 with out norm, prefixed.
    for pfx in ["", "model.diffusion_model.", "diffusion_model."] {
        let s = synthetic_seedvr2(pfx, 2, 1, 256, 512, true, true, true, 21, cq);
        let arch = probe_arch(&s.open()).unwrap().unwrap();
        assert_eq!(arch.prefix, pfx);
        assert_eq!(
            (
                arch.depth,
                arch.mm_layers,
                arch.dim,
                arch.heads,
                arch.head_dim
            ),
            (2, 1, 256, 2, 128)
        );
        assert_eq!(arch.mlp_kind, MlpKind::Swiglu);
        assert_eq!(arch.rope_kind, RopeKind::MmLang3d);
        assert_eq!(arch.rot_dim, 126);
        assert_eq!(arch.weight_format, WeightFormat::Int8);
        assert!(arch.has_vid_out_norm && arch.is_last_layer_vid_only);
        assert_eq!(arch.pos_txt_len, 4);
        assert_eq!(arch.neg_txt_len, 6);
        assert_eq!(arch.mlp_hidden, 512);
    }
    // 7B-style fp16 prefixed, gelu, pixel_3d, no out norm.
    let s = synthetic_seedvr2(
        "model.diffusion_model.",
        2,
        2,
        3072,
        256,
        false,
        false,
        false,
        10,
        cq,
    );
    let arch = probe_arch(&s.open()).unwrap().unwrap();
    assert_eq!(arch.prefix, "model.diffusion_model.");
    assert_eq!((arch.dim, arch.heads, arch.mm_layers), (3072, 24, 2));
    assert_eq!(arch.mlp_kind, MlpKind::GeluTanh);
    assert_eq!(arch.rope_kind, RopeKind::Pixel3d);
    assert_eq!(arch.rot_dim, 60);
    assert_eq!(arch.weight_format, WeightFormat::Bf16);
    assert!(!arch.has_vid_out_norm && !arch.is_last_layer_vid_only);

    // Alien checkpoint returns None.
    let mut alien = Synth::new();
    alien.add_dummy("double_blocks.0.img_attn.qkv.weight", "F16", &[64, 64]);
    assert!(probe_arch(&alien.open()).unwrap().is_none());

    // Corrupt W4A8 format rejected with readable message.
    let bad_cq = r#"{"format":"asym_w4a8_int8","convrot":true,"convrot_groupsize":256}"#;
    let s = synthetic_seedvr2("", 1, 1, 256, 512, true, true, true, 21, bad_cq);
    let e = probe_arch(&s.open()).unwrap_err().0;
    assert!(e.contains("asym_w4a8_int8"), "{e}");

    // Bad shapes / missing freqs / bad convrot group size / non-positive scale.
    let mut s = synthetic_seedvr2("", 1, 1, 256, 512, true, true, true, 21, cq);
    s.add_dummy("vid_out.proj.weight", "F16", &[64, 128]);
    // duplicate name replaces first? add_raw appends; find first shape still 64x256. Instead remove and add.
    s.remove("vid_out.proj.weight");
    s.add_dummy("vid_out.proj.weight", "F16", &[64, 128]);
    assert!(probe_arch(&s.open())
        .unwrap_err()
        .0
        .contains("vid_out.proj.weight"));

    let s = synthetic_seedvr2(
        "",
        1,
        1,
        256,
        512,
        true,
        true,
        true,
        21,
        r#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128}"#,
    );
    assert!(probe_arch(&s.open())
        .unwrap_err()
        .0
        .contains("convrot_groupsize=256"));

    let mut s = synthetic_seedvr2("", 1, 1, 256, 512, true, true, true, 21, cq);
    s.remove("blocks.0.attn.proj_qkv.vid.weight");
    assert!(probe_arch(&s.open()).is_err() || probe_arch(&s.open()).unwrap().is_none());

    let mut s = synthetic_seedvr2("", 1, 1, 256, 512, true, true, true, 21, cq);
    s.add_f32_vals(
        "blocks.0.attn.proj_qkv.vid.weight_scale",
        &[768, 1],
        &vec![0.0f32; 768],
    );
    assert!(probe_arch(&s.open())
        .unwrap_err()
        .0
        .contains("finite and positive"));
}

#[test]
fn probe_modelspec_and_full_manifest_vae() {
    let s = full_dit_fixture();
    let st = s.open();
    let arch = probe_arch(&st).unwrap().unwrap();
    validate_dit_tensors(&st, &arch).unwrap();
    let mut s2 = full_dit_fixture();
    s2.remove("emb_in.proj_hid.weight");
    let st2 = s2.open();
    assert!(validate_dit_tensors(&st2, &arch)
        .unwrap_err()
        .0
        .contains("emb_in.proj_hid.weight"));
    let mut s3 = s;
    s3.remove("vid_in.proj.bias");
    let st3 = s3.open();
    assert!(probe_arch(&st3).unwrap().is_some());
    assert!(validate_dit_tensors(&st3, &arch).is_err());

    let v = full_vae_fixture();
    let vst = v.open();
    probe_vae(&vst).unwrap();
    validate_vae_tensors(&vst).unwrap();
    let mut bad = full_vae_fixture();
    bad.remove("decoder.conv_out.weight");
    assert!(probe_vae(&bad.open()).unwrap_err().0.contains("EMA VAE"));
    let mut bad2 = full_vae_fixture();
    bad2.remove("encoder.mid_block.attentions.0.to_k.weight");
    assert!(validate_vae_tensors(&bad2.open())
        .unwrap_err()
        .0
        .contains("to_k.weight"));
}

#[test]
fn vae_probe_accepts_real_2d_attention_linear_and_rejects_bad_shapes() {
    // Real EMA VAE header: 250 tensors (encoder 106 + decoder 144); mid-block
    // attention to_q/to_k/to_v/to_out.0 weights are 2D Linear `[512, 512]`.
    let v = full_vae_fixture();
    assert_eq!(v.tensors.len(), 250);
    assert_eq!(
        v.tensors
            .iter()
            .filter(|t| t.0.starts_with("encoder."))
            .count(),
        106
    );
    assert_eq!(
        v.tensors
            .iter()
            .filter(|t| t.0.starts_with("decoder."))
            .count(),
        144
    );
    for p in [
        "encoder.mid_block.attentions.0",
        "decoder.mid_block.attentions.0",
    ] {
        for stem in ["to_q", "to_k", "to_v", "to_out.0"] {
            let name = format!("{p}.{stem}.weight");
            let t = v.tensors.iter().find(|t| t.0 == name).unwrap();
            assert_eq!(t.2, vec![512, 512], "{name}");
        }
    }
    let st = v.open();
    probe_vae(&st).unwrap();
    validate_vae_tensors(&st).unwrap();

    // 5D `[512, 512, 1, 1, 1]` remains equivalent for 1x1x1 convs.
    let mut v5 = full_vae_fixture();
    for p in [
        "encoder.mid_block.attentions.0",
        "decoder.mid_block.attentions.0",
    ] {
        for stem in ["to_q", "to_k", "to_v", "to_out.0"] {
            let name = format!("{p}.{stem}.weight");
            v5.remove(&name);
            v5.add_dummy(&name, "F16", &[512, 512, 1, 1, 1]);
        }
    }
    validate_vae_tensors(&v5.open()).unwrap();

    // Wrong 2D Linear shape is rejected.
    let mut bad = full_vae_fixture();
    bad.remove("encoder.mid_block.attentions.0.to_q.weight");
    bad.add_dummy(
        "encoder.mid_block.attentions.0.to_q.weight",
        "F16",
        &[512, 256],
    );
    let e = validate_vae_tensors(&bad.open()).unwrap_err().0;
    assert!(
        e.contains("encoder.mid_block.attentions.0.to_q.weight"),
        "{e}"
    );
    assert!(
        e.contains("expected shape") && e.contains("[512, 512]"),
        "{e}"
    );

    // Wrong 5D kernel shape is rejected.
    let mut bad = full_vae_fixture();
    bad.remove("decoder.mid_block.attentions.0.to_out.0.weight");
    bad.add_dummy(
        "decoder.mid_block.attentions.0.to_out.0.weight",
        "F16",
        &[512, 512, 3, 1, 1],
    );
    let e = validate_vae_tensors(&bad.open()).unwrap_err().0;
    assert!(e.contains("to_out.0.weight"), "{e}");

    // Swapped axes are rejected even when element count matches.
    let mut bad = full_vae_fixture();
    bad.remove("encoder.mid_block.attentions.0.to_v.weight");
    bad.add_dummy(
        "encoder.mid_block.attentions.0.to_v.weight",
        "F16",
        &[1, 512, 1, 1, 512],
    );
    assert!(validate_vae_tensors(&bad.open()).is_err());

    // Non-1x1x1 conv does not accept a 2D shape.
    let mut bad = full_vae_fixture();
    bad.remove("decoder.conv_in.weight");
    bad.add_dummy("decoder.conv_in.weight", "F16", &[512, 16]);
    let e = validate_vae_tensors(&bad.open()).unwrap_err().0;
    assert!(e.contains("decoder.conv_in.weight"), "{e}");

    // Truncated payload (byte length mismatch) is rejected.
    let mut bad = full_vae_fixture();
    bad.remove("encoder.mid_block.attentions.0.to_k.weight");
    bad.add_raw(
        "encoder.mid_block.attentions.0.to_k.weight",
        "F16",
        &[512, 512],
        vec![0u8; 512 * 511 * 2],
    );
    let e = validate_vae_tensors(&bad.open()).unwrap_err().0;
    assert!(
        e.contains("to_k.weight") && e.contains("byte length"),
        "{e}"
    );
}

#[test]
fn asset_resolution_aliases_and_vae() {
    let td = temp_dir("assets");
    let root = td.0.clone();
    std::fs::create_dir_all(root.join("diffusion_models")).unwrap();
    std::fs::create_dir_all(root.join("upscale_models")).unwrap();
    std::fs::create_dir_all(root.join("vae")).unwrap();
    let ckpt = root.join("diffusion_models/seedvr2_3b_int8_convrot.safetensors");
    let ckpt_alt = root.join("upscale_models/seedvr2_ema_3b_fp16.safetensors");
    let vae = root.join("vae/seedvr2_ema_vae_fp16.safetensors");
    std::fs::write(&ckpt, b"x").unwrap();
    std::fs::write(&ckpt_alt, b"x").unwrap();
    std::fs::write(&vae, b"x").unwrap();
    let roots = vec![root.clone()];
    let opts = parse_upscaler_spec("seedvr2").unwrap();
    assert_eq!(resolve_checkpoint(&opts, &roots).unwrap(), ckpt);
    assert_eq!(resolve_vae(&opts, &ckpt, &roots, None).unwrap(), vae);

    // Bare filename resolves under model roots.
    let opts2 = parse_upscaler_spec("seedvr2_3b_int8_convrot.safetensors").unwrap();
    assert_eq!(resolve_checkpoint(&opts2, &roots).unwrap(), ckpt);
    assert_eq!(
        resolve_checkpoint(
            &parse_upscaler_spec("seedvr2_3b_int8_convrot").unwrap(),
            &roots
        )
        .unwrap(),
        ckpt
    );
    // Explicit path.
    let opts3 = parse_upscaler_spec(&ckpt_alt.to_string_lossy()).unwrap();
    assert_eq!(resolve_checkpoint(&opts3, &roots).unwrap(), ckpt_alt);
    assert!(resolve_checkpoint(&parse_upscaler_spec("nope.safetensors").unwrap(), &roots).is_err());

    // Alias fallback order: int8 preferred over fp16.
    assert_eq!(resolve_checkpoint(&opts, &roots).unwrap(), ckpt);
    std::fs::remove_file(&ckpt).unwrap();
    assert_eq!(resolve_checkpoint(&opts, &roots).unwrap(), ckpt_alt);

    // VAE explicit override and missing handling.
    let vae2 = root.join("vae/custom_vae.safetensors");
    std::fs::write(&vae2, b"x").unwrap();
    let o = parse_upscaler_spec("seedvr2:vae=custom_vae.safetensors").unwrap();
    assert_eq!(resolve_vae(&o, &ckpt_alt, &roots, None).unwrap(), vae2);
    let o = parse_upscaler_spec(&format!("seedvr2:vae={}", vae2.display())).unwrap();
    assert_eq!(resolve_vae(&o, &ckpt_alt, &roots, None).unwrap(), vae2);
    let o = parse_upscaler_spec("seedvr2:vae=missing.safetensors").unwrap();
    assert!(resolve_vae(&o, &ckpt_alt, &roots, None).is_err());

    // Sibling vae dir next to diffusion_models is searched first.
    let td2 = temp_dir("sibling_vae");
    let r2 = td2.0.clone();
    std::fs::create_dir_all(r2.join("diffusion_models")).unwrap();
    std::fs::create_dir_all(r2.join("vae")).unwrap();
    let c2 = r2.join("diffusion_models/seedvr2_ema_3b_fp16.safetensors");
    let v2 = r2.join("vae/ema_vae_fp16.safetensors");
    std::fs::write(&c2, b"x").unwrap();
    std::fs::write(&v2, b"x").unwrap();
    let o = parse_upscaler_spec("seedvr2").unwrap();
    assert_eq!(resolve_vae(&o, &c2, &[], None).unwrap(), v2);
}

#[test]
fn window_partition_chunk_and_tile_schedules_match_reference() {
    assert_eq!(round_half_to_even(0.5), 0);
    assert_eq!(round_half_to_even(1.5), 2);
    assert_eq!(round_half_to_even(2.5), 2);
    assert_eq!(round_half_to_even(3.5), 4);
    assert_eq!(round_half_to_even(4.5), 4);
    assert_eq!(pad_spatial_dims(720, 1280, 16), (720, 1280));
    assert_eq!(pad_spatial_dims(721, 1281, 16), (736, 1296));
    assert_eq!(pad_temporal_frames(1), 1);
    assert_eq!(pad_temporal_frames(2), 5);
    assert_eq!(pad_temporal_frames(4), 5);
    assert_eq!(pad_temporal_frames(5), 5);
    assert_eq!(pad_temporal_frames(6), 9);
    assert_eq!(pad_temporal_frames(73), 73);

    let mut eff = -1;
    let single = make_temporal_chunks(6, 21, 2, &mut eff);
    assert_eq!(single, vec![TemporalChunk { start: 0, len: 6 }]);
    assert_eq!(eff, 0);
    let multi = make_temporal_chunks(19, 21, 2, &mut eff);
    assert_eq!(eff, 2);
    assert_eq!(
        multi,
        vec![
            TemporalChunk { start: 0, len: 6 },
            TemporalChunk { start: 4, len: 6 },
            TemporalChunk { start: 8, len: 6 },
            TemporalChunk { start: 12, len: 6 },
            TemporalChunk { start: 16, len: 3 },
        ]
    );

    let w1 = hann_crossfade_weights(1);
    assert_eq!(w1.len(), 1);
    assert!((w1[0] - 1.0).abs() < 1e-6);
    let w4 = hann_crossfade_weights(4);
    assert!((w4[0] - 1.0).abs() < 1e-6 && (w4[1] - 1.0).abs() < 1e-6);
    assert!(w4[2].abs() < 1e-6 && w4[3].abs() < 1e-6);
    let w7 = hann_crossfade_weights(7);
    assert!((w7[0] - 1.0).abs() < 1e-6 && (w7[3] - 0.5).abs() < 1e-5 && w7[6].abs() < 1e-6);

    // Exact 720p latent grid (19, 45, 80): 36 even windows.
    let even = make_windows(19, 45, 80, false);
    assert_eq!(even.len(), 36);
    let plan = build_window_plan(19, 45, 80, 58, false);
    assert_eq!(plan.num_windows, 36);
    assert_eq!(plan.total_rows, 19 * 45 * 80 + 36 * 58);
    assert_eq!(plan.cu_seqlens[0], 0);
    assert_eq!(*plan.cu_seqlens.last().unwrap(), plan.total_rows);
    assert!(plan
        .vid_scatter_src
        .iter()
        .all(|&v| v >= 0 && v < plan.total_rows));
    let odd = make_windows(19, 45, 80, true);
    let plan_odd = build_window_plan(19, 45, 80, 58, true);
    assert_eq!(odd.iter().map(|w| w.tokens()).sum::<i32>(), 19 * 45 * 80);
    assert!(plan_odd
        .vid_scatter_src
        .iter()
        .all(|&v| v >= 0 && v < plan_odd.total_rows));

    for (t, h, w) in [(1, 1, 1), (1, 1, 200), (1, 200, 1), (5, 2, 180)] {
        for shifted in [false, true] {
            let wins = make_windows(t, h, w, shifted);
            assert!(!wins.is_empty());
            let covered: i32 = wins
                .iter()
                .map(|ws| {
                    assert!(ws.ft() > 0 && ws.fh() > 0 && ws.fw() > 0);
                    ws.tokens()
                })
                .sum();
            assert_eq!(covered, t * h * w);
        }
    }

    // Tile ranges skip residual edges; auto grid picks smallest area fitting budget.
    let tiles = build_tile_ranges(100, 100, 64, 64, 16, 16);
    assert!(!tiles.is_empty());
    for tr in &tiles {
        assert!(tr.y1 > tr.y0 && tr.x1 > tr.x0);
    }
    let auto = pick_auto_tile_grid(64, 64, 8, 8, 1 << 20, &|h, w| h as usize * w as usize * 4);
    assert_eq!(
        auto,
        vec![TileRange {
            y0: 0,
            y1: 64,
            x0: 0,
            x1: 64
        }]
    );
    let auto_tiled = pick_auto_tile_grid(64, 64, 8, 8, 2000, &|h, w| h as usize * w as usize);
    assert!(auto_tiled.len() > 1);
    for tr in &auto_tiled {
        assert!((tr.y1 - tr.y0) * (tr.x1 - tr.x0) <= 2000);
    }
    let mut wh = Vec::new();
    let mut ww = Vec::new();
    let mut acc = vec![0f32; 8 * 8];
    accumulate_tile_weights(
        8, 8, 0, 0, false, true, false, true, 8, 4, &mut wh, &mut ww, &mut acc,
    );
    assert_eq!(wh[0], 1.0);
    assert!(wh[7].abs() < 1e-6);
    assert!(ww[7].abs() < 1e-6);
    assert!((acc[0] - 1.0).abs() < 1e-6);
}

// Independent CPU oracle in f64 for color fix tests (mirrors reference test).
fn cpu_blur_2d(img: &[f64], h: usize, w: usize, r: usize) -> Vec<f64> {
    let k = [
        [0.0625, 0.125, 0.0625],
        [0.125, 0.25, 0.125],
        [0.0625, 0.125, 0.0625],
    ];
    let mut out = vec![0.0; img.len()];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let mut s = 0.0;
                for dy in -1i32..=1 {
                    let yy = (y as i32 + dy * r as i32).clamp(0, h as i32 - 1) as usize;
                    for dx in -1i32..=1 {
                        let xx = (x as i32 + dx * r as i32).clamp(0, w as i32 - 1) as usize;
                        s += k[(dy + 1) as usize][(dx + 1) as usize] * img[(yy * w + xx) * 3 + c];
                    }
                }
                out[(y * w + x) * 3 + c] = s;
            }
        }
    }
    out
}
fn cpu_wavelet(content: &[f32], style: &[f32], h: usize, w: usize) -> Vec<f64> {
    let c: Vec<f64> = content.iter().map(|&v| v as f64).collect();
    let mut c_cur = c.clone();
    let mut s_cur: Vec<f64> = style.iter().map(|&v| v as f64).collect();
    let mut c_high = vec![0.0; c.len()];
    let max_r = ((h.min(w)) / 8).max(1);
    for i in 0..5 {
        let r = (1usize << i).min(max_r);
        let cl = cpu_blur_2d(&c_cur, h, w, r);
        for j in 0..c.len() {
            c_high[j] += c_cur[j] - cl[j];
        }
        c_cur = cl;
        s_cur = cpu_blur_2d(&s_cur, h, w, r);
    }
    (0..c.len())
        .map(|j| (c_high[j] + s_cur[j]).clamp(-1.0, 1.0))
        .collect()
}
fn cpu_adain(content: &[f32], style: &[f32], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; content.len()];
    for c in 0..3 {
        let mc = (0..n).map(|i| content[i * 3 + c] as f64).sum::<f64>() / n as f64;
        let ms = (0..n).map(|i| style[i * 3 + c] as f64).sum::<f64>() / n as f64;
        let vc = (0..n)
            .map(|i| (content[i * 3 + c] as f64 - mc).powi(2))
            .sum::<f64>()
            / n as f64;
        let vs = (0..n)
            .map(|i| (style[i * 3 + c] as f64 - ms).powi(2))
            .sum::<f64>()
            / n as f64;
        let sc = (vc + 1e-5).sqrt();
        let ss = (vs + 1e-5).sqrt();
        for i in 0..n {
            out[i * 3 + c] = ((content[i * 3 + c] as f64 - mc) / sc * ss + ms).clamp(-1.0, 1.0);
        }
    }
    out
}
fn cpu_lab(content: &[f32], style: &[f32], h: usize, w: usize) -> Vec<f64> {
    let wav = cpu_wavelet(content, style, h, w);
    let n = h * w;
    let delta = 6.0 / 29.0;
    let delta3 = delta * delta * delta;
    let kappa = (29.0 / 3.0_f64).powi(3);
    let to_lab = |img: &[f64]| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut l = vec![0.0; n];
        let mut a = vec![0.0; n];
        let mut b = vec![0.0; n];
        for i in 0..n {
            let lin = |v: f64| {
                let v = ((v + 1.0) * 0.5).clamp(0.0, 1.0);
                if v > 0.04045 {
                    ((v + 0.055) / 1.055).powf(2.4)
                } else {
                    v / 12.92
                }
            };
            let r = lin(img[i * 3]);
            let g = lin(img[i * 3 + 1]);
            let bl = lin(img[i * 3 + 2]);
            let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * bl) / 0.95047;
            let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * bl;
            let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * bl) / 1.08883;
            let f = |t: f64| {
                if t > delta3 {
                    t.cbrt()
                } else {
                    (t * kappa + 16.0) / 116.0
                }
            };
            let fx = f(x);
            let fy = f(y);
            let fz = f(z);
            l[i] = fy * 116.0 - 16.0;
            a[i] = (fx - fy) * 500.0;
            b[i] = (fy - fz) * 200.0;
        }
        (l, a, b)
    };
    let (cl, ca, cb) = to_lab(&wav);
    let s_vec: Vec<f64> = style.iter().map(|&v| v as f64).collect();
    let (sl, sa, sb) = to_lab(&s_vec);
    let match_ch = |src: &[f64], rf: &[f64]| -> Vec<f64> {
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| src[a].partial_cmp(&src[b]).unwrap());
        let mut rs = rf.to_vec();
        rs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut out = vec![0.0; n];
        for (r, &i) in idx.iter().enumerate() {
            out[i] = rs[r];
        }
        out
    };
    let ma = match_ch(&ca, &sa);
    let mb = match_ch(&cb, &sb);
    let ml = match_ch(&cl, &sl);
    let mut out = vec![0.0; n * 3];
    for i in 0..n {
        let l = 0.8 * cl[i] + 0.2 * ml[i];
        let fy = (l + 16.0) / 116.0;
        let fx = ma[i] / 500.0 + fy;
        let fz = fy - mb[i] / 200.0;
        let fi = |t: f64| {
            if t > delta {
                t * t * t
            } else {
                (t * 116.0 - 16.0) / kappa
            }
        };
        let x = fi(fx) * 0.95047;
        let y = fi(fy);
        let z = fi(fz) * 1.08883;
        let srgb = |v: f64| {
            let u = if v > 0.0031308 {
                v.max(0.0).powf(1.0 / 2.4) * 1.055 - 0.055
            } else {
                v * 12.92
            };
            u.clamp(0.0, 1.0) * 2.0 - 1.0
        };
        out[i * 3] = srgb(3.2404542 * x - 1.5371385 * y - 0.4985314 * z);
        out[i * 3 + 1] = srgb(-0.9692660 * x + 1.8760108 * y + 0.0415560 * z);
        out[i * 3 + 2] = srgb(0.0556434 * x - 0.2040259 * y + 1.0572252 * z);
    }
    out
}

#[test]
fn color_fix_matches_reference_cpu_oracle() {
    const H: usize = 48;
    const W: usize = 64;
    let n = H * W;
    let mut state = 777u64;
    let mut next = || -> f32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    };
    let content: Vec<f32> = (0..n * 3).map(|_| next() * 0.9).collect();
    let style: Vec<f32> = (0..n * 3).map(|_| next() * 0.72 + 0.1).collect();

    for (kind, reference, tol) in [
        (
            ColorFixKind::Wavelet,
            cpu_wavelet(&content, &style, H, W),
            1e-4f64,
        ),
        (ColorFixKind::Adain, cpu_adain(&content, &style, n), 1e-4),
        (ColorFixKind::Lab, cpu_lab(&content, &style, H, W), 2e-3),
    ] {
        let got = apply_color_fix(&content, &style, H as i32, W as i32, kind);
        let max_abs = got
            .iter()
            .zip(reference.iter())
            .map(|(&g, &r)| (g as f64 - r).abs())
            .fold(0.0f64, f64::max);
        assert!(max_abs < tol, "{} max_abs={max_abs}", kind.name());
    }
    let off = apply_color_fix(&content, &style, H as i32, W as i32, ColorFixKind::Off);
    assert_eq!(off, content);
    // Rank match sanity: reverses ranks.
    let src = [3.0f32, 1.0, 2.0];
    let rf = [10.0f32, 30.0, 20.0];
    assert_eq!(rank_match(&src, &rf, 0.0), vec![30.0, 10.0, 20.0]);
    let blend = rank_match(&src, &rf, 0.8);
    assert!((blend[0] - (3.0 * 0.8 + 30.0 * 0.2)).abs() < 1e-6);
}

fn lcg_f32(state: &mut u64, lo: f32, hi: f32) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let unit = ((*state >> 33) as f32) / ((1u64 << 31) as f32);
    lo + unit * (hi - lo)
}

#[test]
fn dit_ops_oracle_ada_patchify_and_window_attention() {
    // sinusoidal BF16 sin/cos layout.
    let s = sinusoidal_256(1000.0);
    assert_eq!(s.len(), 256);
    for i in 0..128 {
        let freq = (-10000.0f64.ln() * i as f64 / 128.0).exp();
        assert!((s[i] - bf16((1000.0f64 * freq).sin() as f32)).abs() < 1e-6);
        assert!((s[128 + i] - bf16((1000.0f64 * freq).cos() as f32)).abs() < 1e-6);
    }

    // stage_ada exact formulas.
    let dim = 8usize;
    let mut st = 42u64;
    let emb: Vec<f32> = (0..6 * dim)
        .map(|_| bf16(lcg_f32(&mut st, -1.0, 1.0)))
        .collect();
    let params: Vec<Vec<f32>> = (0..6)
        .map(|_| {
            (0..dim)
                .map(|_| bf16(lcg_f32(&mut st, -1.0, 1.0)))
                .collect()
        })
        .collect();
    let refs: [&[f32]; 6] = [
        &params[0], &params[1], &params[2], &params[3], &params[4], &params[5],
    ];
    let mods = stage_ada(&emb, refs, dim);
    for d in 0..dim {
        for k in 0..6 {
            let mut want = emb[d * 6 + k] + params[k][d];
            if k == 1 || k == 4 {
                want -= 1.0;
            }
            assert!((mods[k * dim + d] - want).abs() < 1e-5);
        }
    }
    let (vshift, vscale) = stage_vid_out_ada(&emb, &params[0], &params[1], dim);
    for d in 0..dim {
        assert!((vshift[d] - mods[d]).abs() < 1e-6);
        assert!((vscale[d] - mods[dim + d]).abs() < 1e-6);
    }

    // patchify/unpatchify roundtrip.
    let (t, h, w) = (2i32, 4i32, 6i32);
    let lat_n = 16 * t as usize * h as usize * w as usize;
    let x: Vec<f32> = (0..lat_n).map(|_| lcg_f32(&mut st, -1.0, 1.0)).collect();
    let cond: Vec<f32> = (0..lat_n).map(|_| lcg_f32(&mut st, -1.0, 1.0)).collect();
    let toks = patchify_33ch(&x, &cond, t, h, w);
    assert_eq!(toks.len(), (t * (h / 2) * (w / 2) * 132) as usize);
    for tok in 0..(t * (h / 2) * (w / 2)) as usize {
        for sub in 0..4 {
            assert_eq!(toks[tok * 132 + sub * 33 + 32], 1.0);
        }
    }
    // unpatchify the 16-channel output columns should reproduce bf16(x).
    let mut tokens64 = vec![0.0f32; (t * (h / 2) * (w / 2) * 64) as usize];
    for tok in 0..(t * (h / 2) * (w / 2)) as usize {
        for sub in 0..4usize {
            for ch in 0..16usize {
                tokens64[tok * 64 + sub * 16 + ch] = toks[tok * 132 + sub * 33 + ch];
            }
        }
    }
    let out = unpatchify_16ch(&tokens64, t, h, w);
    assert_eq!(out.len(), lat_n);
    for i in 0..lat_n {
        assert!((out[i] - bf16(x[i])).abs() < 1e-6);
    }

    // Window attention oracle against naive double reference (reference L0 test).
    for (kind, t, h, w, txt_len, fpa, seed) in [
        (RopeKind::MmLang3d, 3, 6, 8, 5, 21, 7u64),
        (RopeKind::Pixel3d, 1, 6, 8, 5, 10, 13u64),
    ] {
        let heads = 2usize;
        let hd = 128usize;
        let dim = heads * hd;
        let plan = build_window_plan(t, h, w, txt_len, true);
        let vid_rows = (t * h * w) as usize;
        let mut st = seed;
        let mut vid_qkv: Vec<f32> = (0..vid_rows * 3 * dim)
            .map(|_| bf16(lcg_f32(&mut st, -0.4, 0.4)))
            .collect();
        let mut txt_qkv: Vec<f32> = (0..txt_len as usize * 3 * dim)
            .map(|_| bf16(lcg_f32(&mut st, -0.4, 0.4)))
            .collect();
        let nqv: Vec<f32> = (0..hd)
            .map(|_| bf16(0.8 + 0.3 * lcg_f32(&mut st, -1.0, 1.0)))
            .collect();
        let nkv: Vec<f32> = (0..hd)
            .map(|_| bf16(0.8 + 0.3 * lcg_f32(&mut st, -1.0, 1.0)))
            .collect();
        let nqt: Vec<f32> = (0..hd)
            .map(|_| bf16(0.8 + 0.3 * lcg_f32(&mut st, -1.0, 1.0)))
            .collect();
        let nkt: Vec<f32> = (0..hd)
            .map(|_| bf16(0.8 + 0.3 * lcg_f32(&mut st, -1.0, 1.0)))
            .collect();
        let freqs: Vec<f32> = if kind == RopeKind::MmLang3d {
            (0..fpa)
                .map(|k| (1.0f64 / 10000.0f64.powf(2.0 * k as f64 / 42.0)) as f32)
                .collect()
        } else {
            (0..fpa)
                .map(|k| ((1.0 + k as f64 * (127.0 / 9.0)) * std::f64::consts::PI) as f32)
                .collect()
        };
        let (got_v, got_t) = window_attention(
            &vid_qkv,
            &txt_qkv,
            &nqv,
            &nkv,
            &nqt,
            &nkt,
            &freqs,
            &plan,
            heads,
            hd,
            fpa,
            txt_len as usize,
            K_NORM_EPS,
            kind,
        );
        // Naive reference in f64 (no bf16 intermediate rounding aside from source).
        let rot_pairs = 3 * fpa;
        let inv_sqrt_d = 1.0 / (hd as f64).sqrt();
        let mut ref_v = vec![0.0f64; vid_rows * dim];
        let mut ref_t = vec![0.0f64; txt_len as usize * dim];
        for wi in 0..plan.num_windows as usize {
            let r0 = plan.cu_seqlens[wi] as usize;
            let r1 = plan.cu_seqlens[wi + 1] as usize;
            let l = r1 - r0;
            for hh in 0..heads {
                let mut q = vec![0.0f64; l * hd];
                let mut k = vec![0.0f64; l * hd];
                let mut v = vec![0.0f64; l * hd];
                for li in 0..l {
                    let m = plan.row_meta[r0 + li];
                    let is_txt = m.is_txt != 0;
                    let (src, nq, nk) = if is_txt {
                        (&txt_qkv, &nqt, &nkt)
                    } else {
                        (&vid_qkv, &nqv, &nkv)
                    };
                    let base = m.src_idx as usize * 3 * dim;
                    let mut sq = 0.0;
                    let mut sk = 0.0;
                    for d in 0..hd {
                        let qv = src[base + hh * hd + d] as f64;
                        let kv = src[base + dim + hh * hd + d] as f64;
                        let vv = src[base + 2 * dim + hh * hd + d] as f64;
                        q[li * hd + d] = qv;
                        k[li * hd + d] = kv;
                        v[li * hd + d] = vv;
                        sq += qv * qv;
                        sk += kv * kv;
                    }
                    // Note: source vectors are interleaved q,k,v per head slice, not contiguous per token.
                    let iq = 1.0 / (sq / hd as f64 + K_NORM_EPS as f64).sqrt();
                    let ik = 1.0 / (sk / hd as f64 + K_NORM_EPS as f64).sqrt();
                    for d in 0..hd {
                        q[li * hd + d] *= iq * nq[d] as f64;
                        k[li * hd + d] *= ik * nk[d] as f64;
                    }
                    if kind == RopeKind::MmLang3d || !is_txt {
                        for p in 0..rot_pairs {
                            let axis = p / fpa;
                            let fi = p - axis * fpa;
                            let pos = if kind == RopeKind::MmLang3d {
                                if is_txt {
                                    m.ft as f64
                                } else if axis == 0 {
                                    txt_len as f64 + m.ft as f64
                                } else if axis == 1 {
                                    m.fh as f64
                                } else {
                                    m.fw as f64
                                }
                            } else {
                                let idx_a = if axis == 0 {
                                    m.ft
                                } else if axis == 1 {
                                    m.fh
                                } else {
                                    m.fw
                                };
                                let n_a = if axis == 0 {
                                    m.win_t
                                } else if axis == 1 {
                                    m.win_h
                                } else {
                                    m.win_w
                                };
                                if n_a <= 1 {
                                    -1.0
                                } else {
                                    -1.0 + 2.0 * idx_a as f64 / (n_a - 1) as f64
                                }
                            };
                            let ang = pos * freqs[fi] as f64;
                            let (s, c) = ang.sin_cos();
                            let q0 = q[li * hd + 2 * p];
                            let q1 = q[li * hd + 2 * p + 1];
                            let k0 = k[li * hd + 2 * p];
                            let k1 = k[li * hd + 2 * p + 1];
                            q[li * hd + 2 * p] = q0 * c - q1 * s;
                            q[li * hd + 2 * p + 1] = q0 * s + q1 * c;
                            k[li * hd + 2 * p] = k0 * c - k1 * s;
                            k[li * hd + 2 * p + 1] = k0 * s + k1 * c;
                        }
                    }
                }
                for qi in 0..l {
                    let mut sc = vec![0.0; l];
                    let mut max_s = f64::NEG_INFINITY;
                    for ki in 0..l {
                        let mut dot = 0.0;
                        for d in 0..hd {
                            dot += q[qi * hd + d] * k[ki * hd + d];
                        }
                        sc[ki] = dot * inv_sqrt_d;
                        max_s = max_s.max(sc[ki]);
                    }
                    let mut sum = 0.0;
                    for s in sc.iter_mut() {
                        *s = (*s - max_s).exp();
                        sum += *s;
                    }
                    let m = plan.row_meta[r0 + qi];
                    for d in 0..hd {
                        let mut o = 0.0;
                        for ki in 0..l {
                            o += (sc[ki] / sum) * v[ki * hd + d];
                        }
                        if m.is_txt != 0 {
                            ref_t[m.src_idx as usize * dim + hh * hd + d] +=
                                o / plan.num_windows as f64;
                        } else {
                            ref_v[m.src_idx as usize * dim + hh * hd + d] = o;
                        }
                    }
                }
            }
        }
        let max_v = got_v
            .iter()
            .zip(ref_v.iter())
            .map(|(&g, &r)| (g as f64 - r).abs())
            .fold(0.0f64, f64::max);
        let max_t = got_t
            .iter()
            .zip(ref_t.iter())
            .map(|(&g, &r)| (g as f64 - r).abs())
            .fold(0.0f64, f64::max);
        assert!(max_v < 0.02, "{kind:?} vid max_abs={max_v}");
        assert!(max_t < 0.02, "{kind:?} txt max_abs={max_t}");
        let _ = (&mut vid_qkv, &mut txt_qkv);
    }
}

#[test]
fn vae_slice_schedules_and_conversions_match_reference() {
    assert_eq!(
        encode_slice_plan(1, 0),
        vec![EncodeSlice {
            f_start: 0,
            f_count: 1,
            state: MemState::Disabled,
            lat_start: 0,
            lat_count: 1
        }]
    );
    assert_eq!(
        encode_slice_plan(5, 0),
        vec![EncodeSlice {
            f_start: 0,
            f_count: 5,
            state: MemState::Disabled,
            lat_start: 0,
            lat_count: 2
        }]
    );
    let s = encode_slice_plan(9, 1);
    assert_eq!(s.len(), 2);
    assert_eq!(
        s[0],
        EncodeSlice {
            f_start: 0,
            f_count: 5,
            state: MemState::Initializing,
            lat_start: 0,
            lat_count: 2
        }
    );
    assert_eq!(
        s[1],
        EncodeSlice {
            f_start: 5,
            f_count: 4,
            state: MemState::Active,
            lat_start: 2,
            lat_count: 1
        }
    );
    let s = encode_slice_plan(17, 1);
    assert_eq!(s.len(), 4);
    assert_eq!(s[1].f_start, 5);
    assert_eq!(s[2].f_start, 9);
    assert_eq!(s[3].f_start, 13);
    assert_eq!(s.iter().map(|x| x.lat_count).sum::<i32>(), 5);

    assert_eq!(
        decode_slice_plan(1, 1),
        vec![DecodeSlice {
            l_start: 0,
            l_count: 1,
            state: MemState::Disabled,
            f_start: 0,
            f_count: 1
        }]
    );
    let d = decode_slice_plan(3, 1);
    assert_eq!(d.len(), 2);
    assert_eq!(
        d[0],
        DecodeSlice {
            l_start: 0,
            l_count: 2,
            state: MemState::Initializing,
            f_start: 0,
            f_count: 5
        }
    );
    assert_eq!(
        d[1],
        DecodeSlice {
            l_start: 2,
            l_count: 1,
            state: MemState::Active,
            f_start: 5,
            f_count: 4
        }
    );
    let d = decode_slice_plan(5, 2);
    assert_eq!(d.len(), 2);
    assert_eq!(d[0].f_count, 9);
    assert_eq!(
        d[1],
        DecodeSlice {
            l_start: 3,
            l_count: 2,
            state: MemState::Active,
            f_start: 9,
            f_count: 8
        }
    );
    let d = decode_slice_plan(1, 2);
    assert_eq!(d[0].state, MemState::Disabled);

    // Temporal padding and pixel conversions.
    let rgb: Vec<u8> = (0..(2 * 2 * 2 * 3) as u8)
        .map(|i| i.wrapping_mul(13) & 0xff)
        .collect();
    let bf = rgb_u8_to_bf16_pad_ref(&rgb, 2, 2, 2, 3, 4, 4);
    assert_eq!(bf.len(), 3 * 4 * 4 * 3);
    // spatial pad is -1
    for f in 0..3usize {
        for y in 0..4usize {
            for x in 0..4usize {
                let v = bf[((f * 4 + y) * 4 + x) * 3];
                if y >= 2 || x >= 2 {
                    assert_eq!(v, -1.0);
                }
            }
        }
    }
    // frame 2 replicates frame 1
    for p in 0..4usize {
        assert_eq!(bf[(2 * 16 + p) * 3], bf[(1 * 16 + p) * 3]);
    }
    let norm = rgb_u8_to_bf16_pad_ref(&rgb, 2, 2, 2, 2, 2, 2);
    let mut expected = Vec::new();
    for &u in &rgb {
        let v = (u as f32) * (2.0 / 255.0) - 1.0;
        expected.push(bf16(v));
    }
    for i in 0..expected.len() {
        assert!((norm[i] - expected[i]).abs() < 1e-6);
    }

    // f32 -> u8 round-trip; crop.
    let vals = [-1.0f32, -0.5, 0.0, 0.5, 1.0, 0.25];
    let u = f32_to_rgb_u8_ref(&vals, 1, 1, 2, 1, 2);
    assert_eq!(u, vec![0, 64, 128, 191, 255, 159]);
    let img = [0.0f32; 2 * 2 * 3];
    let mut one = vec![0.0f32; 2 * 2 * 3];
    one[5] = 1.0;
    let cropped = f32_to_rgb_u8_ref(&one, 1, 2, 2, 1, 2);
    assert_eq!(cropped.len(), 6);
    assert_eq!(cropped[0], 128);
    assert_eq!(cropped[5], 255);
    let _ = img;

    // latent scale / unscale layout and inverse.
    let mut lat = vec![0.0f32; 16 * 2 * 2 * 2];
    for c in 0..16 {
        for f in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    lat[((c * 2 + f) * 2 + y) * 2 + x] =
                        (c as f32) * 0.1 + f as f32 + y as f32 * 0.01 + x as f32 * 0.001;
                }
            }
        }
    }
    let nd = unscale_latent_ndhwc_ref(&lat, 2, 2, 2, inv_vae_scale());
    for f in 0..2 {
        for y in 0..2 {
            for x in 0..2 {
                for c in 0..16 {
                    let want = bf16(lat[((c * 2 + f) * 2 + y) * 2 + x] * (1.0 / K_VAE_SCALE));
                    assert!((nd[((f * 2 + y) * 2 + x) * 16 + c] - want).abs() < 1e-6);
                }
            }
        }
    }
    // split_latent_mean_scale from 32-ch NDHWC.
    let enc_out: Vec<f32> = (0..(1 * 2 * 2 * 32)).map(|i| i as f32 * 0.01).collect();
    let split = split_latent_mean_scale_ref(&enc_out, 1, 2, 2, K_VAE_SCALE);
    assert_eq!(split.len(), 16 * 1 * 2 * 2);
    assert!((split[0] - enc_out[0] * K_VAE_SCALE).abs() < 1e-6);
    assert!((split[(1 * 1 * 2 * 2) + 0] - enc_out[1] * K_VAE_SCALE).abs() < 1e-6);
}

#[test]
fn vae_groupnorm_pixel_shuffle_and_mid_attention_refs() {
    // GroupNorm: 2 frames, 2x2 spatial, 64 channels, 32 groups => group size 2.
    let (f, h, w, c, g) = (2i32, 2i32, 2i32, 64usize, 32i32);
    let hw = (h * w) as usize;
    let mut st = 123u64;
    let x: Vec<f32> = (0..(f as usize * hw * c))
        .map(|_| lcg_f32(&mut st, -1.0, 1.0))
        .collect();
    let weight: Vec<f32> = (0..c).map(|i| 0.5 + i as f32 * 0.01).collect();
    let bias: Vec<f32> = (0..c).map(|i| -0.2 + i as f32 * 0.005).collect();
    let out = group_norm_ref(
        &x,
        &weight,
        &bias,
        f,
        h,
        w,
        c as i32,
        g,
        K_VAE_NORM_EPS,
        false,
    );
    let out_silu = group_norm_ref(
        &x,
        &weight,
        &bias,
        f,
        h,
        w,
        c as i32,
        g,
        K_VAE_NORM_EPS,
        true,
    );
    let cg = c / g as usize;
    for fi in 0..f as usize {
        for gi in 0..g as usize {
            let c0 = gi * cg;
            let mut mean = 0.0f64;
            for p in 0..hw {
                for ci in 0..cg {
                    mean += x[(fi * hw + p) * c + c0 + ci] as f64;
                }
            }
            mean /= (cg * hw) as f64;
            let mut var = 0.0f64;
            for p in 0..hw {
                for ci in 0..cg {
                    let d = x[(fi * hw + p) * c + c0 + ci] as f64 - mean;
                    var += d * d;
                }
            }
            var /= (cg * hw) as f64;
            let inv = 1.0 / (var + K_VAE_NORM_EPS as f64).sqrt();
            for p in 0..hw {
                for ci in 0..cg {
                    let ch = c0 + ci;
                    let v = (x[(fi * hw + p) * c + ch] as f64 - mean) * inv * weight[ch] as f64
                        + bias[ch] as f64;
                    let idx = (fi * hw + p) * c + ch;
                    assert!((out[idx] as f64 - v).abs() < 0.02, "gn idx {idx}");
                    let sv = v / (1.0 + (-v).exp());
                    assert!((out_silu[idx] as f64 - sv).abs() < 0.03);
                }
            }
        }
    }

    // 3D pixel shuffle mapping for tr=2 with and without drop_head, plus tr=1.
    let (frames, h, w, ch) = (2i32, 2i32, 2i32, 4usize);
    let tr = 2i32;
    let stride = (4 * tr) as usize * ch;
    let total = frames as usize * h as usize * w as usize * stride;
    let src: Vec<f32> = (0..total).map(|i| i as f32).collect();
    for drop in [false, true] {
        let (dst, fo) = pixel_shuffle_3d_ref(&src, frames, h, w, ch as i32, tr, drop);
        let expect_fo = frames * tr - if drop { 1 } else { 0 };
        assert_eq!(fo, expect_fo);
        let ho = (h * 2) as usize;
        let wo = (w * 2) as usize;
        assert_eq!(dst.len(), fo as usize * ho * wo * ch);
        for of in 0..fo {
            for oy in 0..ho {
                for ox in 0..wo {
                    let si = oy & 1;
                    let sj = ox & 1;
                    let (in_f, tp) = if drop {
                        if of == 0 {
                            (0usize, 0i32)
                        } else {
                            let shifted = of + 1;
                            ((shifted / 2) as usize, shifted & 1)
                        }
                    } else {
                        ((of / 2) as usize, of & 1)
                    };
                    let sub = ((si * 2 + sj) as i32 * tr + tp) as usize;
                    let in_pix = (in_f * h as usize + (oy >> 1)) * w as usize + (ox >> 1);
                    for ci in 0..ch {
                        let s = src[in_pix * stride + sub * ch + ci];
                        let d = dst[((of as usize * ho + oy) * wo + ox) * ch + ci];
                        assert_eq!(s, d, "drop={drop} of={of} oy={oy} ox={ox} c={ci}");
                    }
                }
            }
        }
    }
    let src1: Vec<f32> = (0..(frames as usize * h as usize * w as usize * 4 * ch))
        .map(|i| i as f32)
        .collect();
    let (dst1, fo1) = pixel_shuffle_3d_ref(&src1, frames, h, w, ch as i32, 1, false);
    assert_eq!(fo1, frames);
    assert_eq!(
        dst1.len(),
        frames as usize * (h * 2) as usize * (w * 2) as usize * ch
    );

    // Mid attention core reference: hw=2, ch=4.
    let hw = 2usize;
    let ch = 4usize;
    let q = vec![0.5f32, -0.25, 0.75, 0.1, -0.3, 0.4, 0.2, -0.6];
    let k = vec![0.2f32, 0.3, -0.1, 0.4, -0.5, 0.1, 0.6, -0.2];
    let v = vec![0.1f32, 0.9, -0.4, 0.2, 0.7, -0.3, 0.5, 0.8];
    let got = mid_attention_core_ref(&q, &k, &v, hw, ch);
    let scale = 1.0f32 / (ch as f32).sqrt();
    for qi in 0..hw {
        let mut sc = [0.0f32; 2];
        let mut mx = f32::NEG_INFINITY;
        for ki in 0..hw {
            let mut dot = 0.0f32;
            for d in 0..ch {
                dot += q[qi * ch + d] * k[ki * ch + d];
            }
            sc[ki] = dot * scale;
            mx = mx.max(sc[ki]);
        }
        let mut sum = 0.0f32;
        for s in sc.iter_mut() {
            *s = (*s - mx).exp();
            sum += *s;
        }
        let probs = [bf16(sc[0] / sum), bf16(sc[1] / sum)];
        for d in 0..ch {
            let want = bf16(probs[0] * v[d] + probs[1] * v[ch + d]);
            assert!((got[qi * ch + d] - want).abs() < 1e-6);
        }
    }
    // Full mid attention with identity-ish weights: groupnorm(no silu) -> 1x1 -> attention -> residual.
    let (mf, mh, mw) = (1i32, 1i32, 2i32);
    let mc = 4usize;
    let mx: Vec<f32> = (0..(mf * mh * mw) as usize * mc)
        .map(|_| lcg_f32(&mut st, -0.5, 0.5))
        .collect();
    let gnw = vec![1.0f32; mc];
    let gnb = vec![0.0f32; mc];
    let eye: Vec<f32> = (0..mc * mc)
        .map(|i| if i / mc == i % mc { 1.0 } else { 0.0 })
        .collect();
    let zero = vec![0.0f32; mc];
    let a = mid_attention_ref(
        &mx, &gnw, &gnb, &eye, &zero, &eye, &zero, &eye, &zero, &eye, &zero, mf, mh, mw, mc as i32,
    );
    assert_eq!(a.len(), mx.len());
    assert!(a.iter().all(|v| v.is_finite()));
}

#[test]
fn vae_causal_conv_slices_cache_and_t1_collapse() {
    // Mirrors tests/l0/seedvr2_ops.cpp conv3d stride_t=2 INITIALIZING+ACTIVE.
    let (t, h, w, c_in, c_out) = (9usize, 8usize, 8usize, 16usize, 16usize);
    let mut st = 123u64;
    let mut x: Vec<f32> = (0..t * h * w * c_in)
        .map(|_| bf16(lcg_f32(&mut st, -0.5, 0.5)))
        .collect();
    let w_elems = 3 * c_out * 9 * c_in;
    let wgt: Vec<f32> = (0..w_elems)
        .map(|_| bf16(lcg_f32(&mut st, -0.1, 0.1)))
        .collect();
    let bias: Vec<f32> = (0..c_out).map(|_| lcg_f32(&mut st, -0.1, 0.1)).collect();
    let _ = &mut x;
    let frame_elems = h * w * c_in;
    let out_frame_elems = (h / 2) * (w / 2) * c_out;
    let ho = 4usize;
    let wo = 4usize;

    // Initializing slice: 5 input frames -> 3 output frames.
    let init_in = &x[0..5 * frame_elems];
    let out0 = conv3d_bf16_ref(
        init_in,
        None,
        &wgt,
        &bias,
        5,
        h as i32,
        w as i32,
        c_in as i32,
        c_out as i32,
        3,
        2,
        2,
        0,
        MemState::Initializing,
        false,
    );
    assert_eq!(out0.len(), 3 * out_frame_elems);
    let mut cache = vec![0.0f32; frame_elems];
    update_causal_cache(&mut cache, init_in, 5, 1, frame_elems, false);
    for i in 0..frame_elems {
        assert!((cache[i] - x[4 * frame_elems + i]).abs() < 1e-6);
    }
    // Active slice: local frames 5..9 (4 input frames) -> 2 output frames.
    let act_in = &x[5 * frame_elems..9 * frame_elems];
    let out1 = conv3d_bf16_ref(
        act_in,
        Some(&cache),
        &wgt,
        &bias,
        4,
        h as i32,
        w as i32,
        c_in as i32,
        c_out as i32,
        3,
        2,
        2,
        0,
        MemState::Active,
        false,
    );
    assert_eq!(out1.len(), 2 * out_frame_elems);
    let got = [out0.as_slice(), out1.as_slice()].concat();

    // Independent reference over all 5 output frames with global timing.
    let x_at = |src_t: i32, y: i32, xx: i32, c: usize| -> f64 {
        if y < 0 || y >= h as i32 || xx < 0 || xx >= w as i32 {
            return 0.0;
        }
        let tf = src_t.max(0) as usize;
        x[((tf * h + y as usize) * w + xx as usize) * c_in + c] as f64
    };
    let mut max_abs = 0.0f64;
    for to in 0..5i32 {
        for oh in 0..ho {
            for ow in 0..wo {
                for co in 0..c_out {
                    let mut acc = bias[co] as f64;
                    for dt in 0..3i32 {
                        let src_t = to * 2 - 2 + dt;
                        for kh in 0..3i32 {
                            for kw in 0..3i32 {
                                for ci in 0..c_in {
                                    let wi = ((((dt as usize * c_out + co) * 3 + kh as usize) * 3
                                        + kw as usize)
                                        * c_in)
                                        + ci;
                                    acc += x_at(src_t, oh as i32 * 2 + kh, ow as i32 * 2 + kw, ci)
                                        * wgt[wi] as f64;
                                }
                            }
                        }
                    }
                    let idx = ((to as usize * ho + oh) * wo + ow) * c_out + co;
                    max_abs = max_abs.max((got[idx] as f64 - acc).abs());
                }
            }
        }
    }
    assert!(max_abs < 0.06, "conv3d slice max_abs={max_abs}");

    // T=1 temporal collapse equals explicit summed kt=1 weights (with replicate disabled).
    let small = conv3d_bf16_ref(
        &x[0..frame_elems],
        None,
        &wgt,
        &bias,
        1,
        h as i32,
        w as i32,
        c_in as i32,
        c_out as i32,
        3,
        1,
        1,
        1,
        MemState::Disabled,
        false,
    );
    let per_dt = c_out * 9 * c_in;
    let collapsed: Vec<f32> = (0..per_dt)
        .map(|i| bf16(wgt[i] + wgt[per_dt + i] + wgt[2 * per_dt + i]))
        .collect();
    let small2 = conv3d_bf16_ref(
        &x[0..frame_elems],
        None,
        &collapsed,
        &bias,
        1,
        h as i32,
        w as i32,
        c_in as i32,
        c_out as i32,
        1,
        1,
        1,
        1,
        MemState::Disabled,
        false,
    );
    assert_eq!(small, small2);
    assert_eq!(small.len(), h * w * c_out);

    // Encoder conv_in im2col layout [c_out, kt, 3, 3, c_in].
    let (ci, co, kt) = (3usize, 4usize, 3usize);
    let inp: Vec<f32> = (0..1 * 4 * 4 * ci)
        .map(|_| bf16(lcg_f32(&mut st, -1.0, 1.0)))
        .collect();
    let w_im2: Vec<f32> = (0..co * kt * 9 * ci)
        .map(|_| bf16(lcg_f32(&mut st, -0.2, 0.2)))
        .collect();
    let b_im2: Vec<f32> = (0..co).map(|_| lcg_f32(&mut st, -0.1, 0.1)).collect();
    let got_im2 = conv3d_bf16_ref(
        &inp,
        None,
        &w_im2,
        &b_im2,
        1,
        4,
        4,
        ci as i32,
        co as i32,
        3,
        1,
        1,
        1,
        MemState::Disabled,
        true,
    );
    let mut max_im2 = 0.0f32;
    for y in 0..4usize {
        for xx in 0..4usize {
            for oc in 0..co {
                let mut acc = b_im2[oc];
                for dt in 0..3usize {
                    let src_t = 0usize;
                    for kh in 0..3usize {
                        for kw in 0..3usize {
                            let ih = y as i32 + kh as i32 - 1;
                            let iw = xx as i32 + kw as i32 - 1;
                            if ih < 0 || ih >= 4 || iw < 0 || iw >= 4 {
                                continue;
                            }
                            for ic in 0..ci {
                                let wi = ((((oc * 3 + dt) * 3 + kh) * 3 + kw) * ci) + ic;
                                acc += inp[((src_t * 4 + ih as usize) * 4 + iw as usize) * ci + ic]
                                    * w_im2[wi];
                            }
                        }
                    }
                }
                let idx = (y * 4 + xx) * co + oc;
                max_im2 = max_im2.max((got_im2[idx] - bf16(acc)).abs());
            }
        }
    }
    assert!(max_im2 < 0.02, "im2col conv max={max_im2}");
}

#[test]
fn plan_preflight_matches_reference_formulas() {
    // Auto batch frames formula.
    let b = pick_auto_batch_frames(10, 8, 8, 256, 0);
    // bytes_per_lat_frame = 16 * 256 * 16 + 32 MiB; budget 256 MiB => max_lat = 7
    assert_eq!(b, 25);
    let b = pick_auto_batch_frames(4, 8, 8, 256, 1 << 30);
    assert_eq!(b, 0);

    // Ring plan fit and streaming selection.
    let all = pick_ring_plan(1000, &[100, 100, 100], 100);
    assert_eq!(
        all,
        RingPlan {
            resident_layers: 3,
            ring_slots: 0
        }
    );
    let tight = pick_ring_plan(250, &[100, 100, 100], 100);
    assert!(tight.resident_layers < 3 && tight.ring_slots >= 1);
    assert!(tight.ring_slots <= 2);

    // Tiny synthetic 3B mini arch (dim=256, depth=2) full plan.
    let cq = r#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#;
    let s = synthetic_seedvr2("", 2, 1, 256, 512, true, true, true, 21, cq);
    let arch = probe_arch(&s.open()).unwrap().unwrap();
    let opts = SeedVr2Options::default();
    let plan = plan_memory(
        &arch,
        &opts,
        64,
        64,
        5,
        WeightFormat::Int8,
        false,
        16u64 << 30,
    )
    .unwrap();
    assert_eq!(
        (plan.out_w, plan.out_h, plan.target_w, plan.target_h),
        (128, 128, 128, 128)
    );
    assert_eq!(
        (plan.t_pad, plan.t_lat, plan.h_pad, plan.h_lat, plan.w_pad, plan.w_lat),
        (5, 2, 128, 16, 128, 16)
    );
    assert_eq!(plan.temporal_chunks.len(), 1);
    assert!(plan.within_budget);
    assert!(plan.block_bytes.len() == 2);
    assert!(plan.resident_blocks > 0);
    assert!(
        plan.dit_weights_bytes > 0
            && plan.vae_encoder_weight_bytes > 0
            && plan.vae_decoder_weight_bytes > 0
    );
    let line = plan.summary_line();
    assert!(
        line.contains("SeedVR2 plan:") && line.contains("64x64 -> 128x128"),
        "{line}"
    );
    let tight = plan_memory(
        &arch,
        &opts,
        64,
        64,
        5,
        WeightFormat::Int8,
        false,
        64u64 << 20,
    )
    .unwrap();
    assert!(!tight.within_budget);

    // Realistic 3B header shape planning under 16 GiB (7900 GRE preflight sanity).
    let arch3b = ArchConfig {
        prefix: String::new(),
        depth: 32,
        dim: 2560,
        heads: 20,
        head_dim: 128,
        mm_layers: 10,
        mlp_hidden: 6912,
        rope_freqs_per_axis: 21,
        rot_dim: 126,
        pos_txt_len: 512,
        neg_txt_len: 512,
        mlp_kind: MlpKind::Swiglu,
        rope_kind: RopeKind::MmLang3d,
        weight_format: WeightFormat::Bf16,
        has_vid_out_norm: true,
        is_last_layer_vid_only: true,
    };
    let (fmt, otf) = resolve_weight_format(&arch3b, &opts).unwrap();
    assert_eq!((fmt, otf), (WeightFormat::Int8, true));
    let p3 = plan_memory(&arch3b, &opts, 1280, 720, 9, fmt, otf, 16u64 << 30).unwrap();
    assert!(p3.within_budget, "{}", p3.summary_line());
    assert_eq!((p3.out_w, p3.out_h), (2560, 1440));
    assert!(p3.blocks_resident_sanity());
    let p3b = plan_memory(
        &arch3b,
        &opts,
        1280,
        720,
        9,
        WeightFormat::Bf16,
        false,
        16u64 << 30,
    )
    .unwrap();
    assert!(p3b.dit_weights_bytes > p3.dit_weights_bytes);
    assert!(p3b.dit_peak_bytes > p3.dit_peak_bytes);
}

impl SeedVr2Plan {
    fn blocks_resident_sanity(&self) -> bool {
        self.resident_blocks > 0
            && self.resident_blocks <= self.block_bytes.len() as i32
            && self.streamed_blocks + self.resident_blocks == self.block_bytes.len() as i32
            && (self.streamed_blocks == 0) == (self.ring_slots == 0)
    }
}

#[test]
fn fit_frames_lanczos_matches_identity_and_constant_property() {
    use crate::video_upscale::seedvr2::vae_ref::fit_frames_lanczos;
    // Identity copy.
    let rgb: Vec<u8> = (0..(4 * 3 * 3 * 3)).map(|i| (i % 251) as u8).collect();
    let same = fit_frames_lanczos(&rgb, 4, 3, 3, 3, 3).unwrap();
    assert_eq!(same, rgb);
    // Constant image stays constant under Lanczos upscaling (weights normalized).
    let mut src = vec![0u8; 8 * 6 * 3];
    for px in src.chunks_exact_mut(3) {
        px[0] = 100;
        px[1] = 150;
        px[2] = 200;
    }
    let up = fit_frames_lanczos(&src, 1, 8, 6, 16, 12).unwrap();
    assert_eq!(up.len(), 16 * 12 * 3);
    for px in up.chunks_exact(3) {
        assert!((px[0] as i32 - 100).abs() <= 1, "r={}", px[0]);
        assert!((px[1] as i32 - 150).abs() <= 1, "g={}", px[1]);
        assert!((px[2] as i32 - 200).abs() <= 1, "b={}", px[2]);
    }
    // An impulse spreads and preserves energy sign across the centre.
    let mut imp = vec![0u8; 5 * 5 * 3];
    imp[(2 * 5 + 2) * 3] = 255;
    let upi = fit_frames_lanczos(&imp, 1, 5, 5, 10, 10).unwrap();
    assert!(upi[(4 * 10 + 4) * 3] > 180);
    assert!(fit_frames_lanczos(&rgb, 0, 3, 3, 3, 3).is_err());
}

#[test]
fn philox_normal_reference_matches_known_stream() {
    use super::ops::{fill_normal_f32, fill_normal_philox_ref, philox_grid_x};
    let mut small = vec![0f32; 8];
    fill_normal_f32(&mut small, 7, 1.0);
    let want_small = [
        -0.30484704f32,
        1.0453334,
        -0.27856416,
        0.71782035,
        -0.79424125,
        -1.1229436,
        -0.8032764,
        -1.0096872,
    ];
    for (i, (got, want)) in small.iter().zip(want_small).enumerate() {
        assert!((got - want).abs() < 2e-5, "idx {i}: {got} vs {want}");
    }
    // 1024 values with the uncapped grid (stride == count) writes Box-Muller .x.
    let mut v1024 = vec![0f32; 1024];
    fill_normal_f32(&mut v1024, 7, 1.0);
    for (i, want) in [
        (0usize, -0.30484704f32),
        (1, 1.0453334),
        (5, -1.1229436),
        (1000, -1.1998407),
    ] {
        assert!(
            (v1024[i] - want).abs() < 2e-5,
            "idx {i}: {} vs {want}",
            v1024[i]
        );
    }
    // Capped device grid (1 block) uses all four Box-Muller outputs strided.
    let mut capped = vec![0f32; 1024];
    fill_normal_philox_ref(&mut capped, 7, 1, 1.0);
    for (i, want) in [
        (0usize, -0.30484704f32),
        (1, 1.0453334),
        (256, 0.00029158924),
        (512, 1.0678725),
        (768, 1.7887573),
        (1023, 0.5688304),
    ] {
        assert!(
            (capped[i] - want).abs() < 2e-5,
            "idx {i}: {} vs {want}",
            capped[i]
        );
    }
    // Scaling multiplies every value; seeds change the stream.
    let mut scaled = vec![0f32; 8];
    fill_normal_f32(&mut scaled, 7, 0.5);
    assert!((scaled[0] + 0.15242352).abs() < 2e-5);
    let mut other = vec![0f32; 8];
    fill_normal_f32(&mut other, 8, 1.0);
    assert_ne!(small, other);
    // Grid formula: 80 SMs * 8 blocks/SM caps large grids at 640 blocks.
    assert_eq!(philox_grid_x(8, 80, 2048), 1);
    assert_eq!(philox_grid_x(500_000, 80, 2048), 640);
}

#[test]
fn still_image_format_extension_matrix_and_magic_detection() {
    use super::image::*;
    for ext in [
        "png", "PNG", ".Png", "jpg", "JPG", ".jpeg", "JPEG", "webp", "WebP",
    ] {
        assert!(
            StillImageFormat::from_extension(ext).is_some(),
            "extension {ext} should be accepted"
        );
    }
    assert_eq!(
        StillImageFormat::from_extension("png"),
        Some(StillImageFormat::Png)
    );
    assert_eq!(
        StillImageFormat::from_extension(".JPG"),
        Some(StillImageFormat::Jpeg)
    );
    assert_eq!(
        StillImageFormat::from_extension("jpeg"),
        Some(StillImageFormat::Jpeg)
    );
    assert_eq!(
        StillImageFormat::from_extension("WEBP"),
        Some(StillImageFormat::Webp)
    );
    for bad in [
        "bmp", "tif", "tiff", "gif", "ppm", "pgm", "pbm", "avif", "", ".", "mp4", "pngx",
    ] {
        assert_eq!(
            StillImageFormat::from_extension(bad),
            None,
            "extension {bad} should be rejected"
        );
    }
    assert!(is_still_image_extension("JPG"));
    assert!(!is_still_image_extension("bmp"));
    assert_eq!(StillImageFormat::Png.extension(), "png");
    assert_eq!(StillImageFormat::Jpeg.extension(), "jpg");
    assert_eq!(StillImageFormat::Webp.extension(), "webp");
    assert_eq!(STILL_IMAGE_EXTENSIONS, ["png", "jpg", "jpeg", "webp"]);

    assert_eq!(
        StillImageFormat::from_magic(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0]),
        Some(StillImageFormat::Png)
    );
    assert_eq!(
        StillImageFormat::from_magic(&[0xFF, 0xD8, 0xFF, 0xE0]),
        Some(StillImageFormat::Jpeg)
    );
    assert_eq!(
        StillImageFormat::from_magic(b"RIFF\x24\x00\x00\x00WEBPVP8L"),
        Some(StillImageFormat::Webp)
    );
    assert_eq!(StillImageFormat::from_magic(b"RIFFxxxxWAVE"), None);
    assert_eq!(
        StillImageFormat::from_magic(b"\x00\x00\x00\x18ftypmp42"),
        None
    );
    assert_eq!(StillImageFormat::from_magic(b""), None);
}

#[test]
fn still_image_dimensions_and_output_size_match_reference_t1_path() {
    use super::image::*;
    assert!(validate_still_image_dimensions(1, 1).is_ok());
    assert!(validate_still_image_dimensions(128, 128).is_ok());
    assert!(validate_still_image_dimensions(16384, 1).is_ok());
    for (w, h, needle) in [
        (0, 10, "positive"),
        (10, 0, "positive"),
        (16385, 1, "maximum side"),
        (1, 16385, "maximum side"),
        (16384, 16384, "pixels"),
    ] {
        let err = validate_still_image_dimensions(w, h)
            .unwrap_err()
            .to_string();
        assert!(err.contains(needle), "{w}x{h}: {err}");
    }
    assert_eq!(still_image_output_size(128, 128, 2.0).unwrap(), (256, 256));
    assert_eq!(still_image_output_size(127, 65, 2.0).unwrap(), (254, 130));
    assert_eq!(still_image_output_size(1, 1, 2.0).unwrap(), (2, 2));
    assert!(still_image_output_size(0, 10, 2.0).is_err());
    let err = still_image_output_size(16, 16, 4.0)
        .unwrap_err()
        .to_string();
    assert!(err.contains("x2"), "{err}");

    let arch = ArchConfig {
        depth: 1,
        dim: 256,
        heads: 2,
        head_dim: 128,
        mm_layers: 1,
        mlp_hidden: 256,
        mlp_kind: MlpKind::Swiglu,
        weight_format: WeightFormat::Int8,
        is_last_layer_vid_only: true,
        rope_freqs_per_axis: 4,
        ..ArchConfig::default()
    };
    // batch/overlap are accepted modifiers but produce a single chunk for T=1.
    let opts = parse_upscaler_spec("seedvr2:quant=int8:batch=5:overlap=3").unwrap();
    let plan = plan_memory(
        &arch,
        &opts,
        65,
        127,
        1,
        WeightFormat::Int8,
        false,
        2u64 << 30,
    )
    .unwrap();
    assert_eq!((plan.target_w, plan.target_h), (130, 254));
    // Still image keeps the exact scaled target (no even mask truncation).
    assert_eq!((plan.out_w, plan.out_h), (130, 254));
    // VAE pads the 254x130 target to a 16-aligned 256x144 canvas and crops back.
    assert_eq!((plan.h_pad, plan.w_pad), (256, 144));
    assert_eq!((plan.t_pad, plan.t_lat), (1, 1));
    assert_eq!((plan.h_lat, plan.w_lat), (32, 18));
    assert_eq!(plan.frames, 1);
    assert_eq!(
        plan.temporal_chunks,
        vec![TemporalChunk { start: 0, len: 1 }]
    );
    assert_eq!(plan.effective_overlap, 0);
    assert!(plan.within_budget);
    assert!(plan.summary_line().contains("frames=1"));

    let video = plan_memory(
        &arch,
        &opts,
        65,
        127,
        2,
        WeightFormat::Int8,
        false,
        2u64 << 30,
    )
    .unwrap();
    assert_eq!((video.t_pad, video.t_lat), (5, 2));
    assert_eq!((video.h_pad, video.w_pad), (256, 144));
    assert_eq!(video.temporal_chunks.len(), 1);
}

#[test]
fn single_frame_window_dit_and_vae_reference_paths() {
    // Single-frame DiT window plan: one temporal window for both even and odd blocks.
    let even = build_window_plan(1, 8, 8, 70, false);
    let odd = build_window_plan(1, 8, 8, 70, true);
    assert_eq!(even.num_windows, 1);
    assert_eq!(
        even.windows[0],
        WindowSlice {
            t0: 0,
            t1: 1,
            h0: 0,
            h1: 8,
            w0: 0,
            w1: 8
        }
    );
    assert_eq!(odd.windows, even.windows);
    assert_eq!(even.total_rows, 64 + 70);
    assert_eq!(even.cu_seqlens, vec![0, 134]);
    for (i, meta) in even.row_meta.iter().enumerate() {
        if i < 64 {
            assert_eq!((meta.is_txt, meta.ft, meta.win_t), (0, 0, 1));
        } else {
            assert_eq!(meta.is_txt, 1);
        }
    }

    // DiT patchify/unpatchify for T=1 latent frames.
    let (h, w) = (4i32, 4i32);
    let n = 16 * (h * w) as usize;
    let x: Vec<f32> = (0..n).map(|i| i as f32 / 100.0).collect();
    let cond: Vec<f32> = x.iter().map(|v| -v).collect();
    let toks = patchify_33ch(&x, &cond, 1, h, w);
    assert_eq!(toks.len(), ((h / 2) * (w / 2) * 132) as usize);
    assert_eq!(toks[0], bf16(x[0]));
    assert_eq!(toks[16], bf16(cond[0]));
    assert_eq!(toks[32], bf16(1.0));
    let tokens: Vec<f32> = (0..(((h / 2) * (w / 2)) * K_VID_OUT_PATCH_ROWS) as usize)
        .map(|i| i as f32)
        .collect();
    let out = unpatchify_16ch(&tokens, 1, h, w);
    assert_eq!(out.len(), 16 * (h * w) as usize);
    assert_eq!(out[0], bf16(0.0));
    // Coordinate (ch=1, y=0, x=1) maps to token 0 column 16+1 (dh=0, dw=1).
    let idx = h as usize * w as usize + 1;
    assert_eq!(out[idx], bf16(17.0));

    // Single-frame VAE contracts: no temporal padding, Disabled slices, t1 collapse ready.
    assert_eq!(pad_temporal_frames(1), 1);
    assert_eq!(
        encode_slice_plan(1, 0),
        vec![EncodeSlice {
            f_start: 0,
            f_count: 1,
            state: MemState::Disabled,
            lat_start: 0,
            lat_count: 1,
        }]
    );
    assert_eq!(
        decode_slice_plan(1, 1),
        vec![DecodeSlice {
            l_start: 0,
            l_count: 1,
            state: MemState::Disabled,
            f_start: 0,
            f_count: 1,
        }]
    );
    assert_eq!(causal_conv_out_frames(1, 3, 1, MemState::Disabled), 1);
    // Single-frame RGB pad: spatial border is -1, temporal dimension stays 1.
    let rgb = vec![
        255u8, 0, 0, 10, 20, 30, 40, 50, 60, // row 0 (w_in=3)
        70, 80, 90, 100, 110, 120, 130, 140, 150, // row 1
    ];
    let padded = rgb_u8_to_bf16_pad_ref(&rgb, 1, 2, 3, 1, 4, 4);
    assert_eq!(padded.len(), 4 * 4 * 3);
    assert_eq!(padded[0], bf16(rgb[0] as f32 * (2.0 / 255.0) - 1.0));
    // x=3 / y>=2 are padded to -1 in frame 0.
    assert_eq!(padded[(3) * 3], bf16(-1.0));
    assert_eq!(padded[(3 * 4) * 3], bf16(-1.0));
    // Single-frame pixel shuffle with tr=2 drop_head keeps one frame.
    let src = vec![1.0f32; 2 * 3 * (4 * 2) * 4];
    let (shuffled, frames_out) = pixel_shuffle_3d_ref(&src, 1, 2, 3, 4, 2, true);
    assert_eq!(frames_out, 1);
    assert_eq!(shuffled.len(), 4 * 6 * 4);
    // Single-frame Lanczos x2 fit (128x128 -> 256x256).
    let img = vec![77u8; 128 * 128 * 3];
    let up = fit_frames_lanczos(&img, 1, 128, 128, 256, 256).unwrap();
    assert_eq!(up.len(), 256 * 256 * 3);
    assert!(up.iter().all(|&v| (v as i32 - 77).abs() <= 1));
    // Single-frame color fix + output crop/quantization.
    let style = vec![0.25f32, -0.5, 0.75, 0.0, 0.5, -0.25];
    let fixed = apply_color_fix(&style, &style, 1, 2, ColorFixKind::Off);
    assert_eq!(fixed, style);
    let u8out = f32_to_rgb_u8_ref(&fixed, 1, 2, 2, 1, 2);
    assert_eq!(u8out.len(), 6);
    let quantized = f32_to_rgb_u8_ref(&[0.0, 1.0, -1.0], 1, 1, 1, 1, 1);
    assert_eq!(quantized, vec![128, 255, 0]);
}
