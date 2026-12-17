//! Offline host tests for the tela-hip SeedVR2 engine contracts.
//!
//! Device execution (weight upload, kernels) is compile-only here; real weights
//! and gfx1100 validation are tracked separately in 本地验收项.

use super::engine::{
    conv_out_dims, decoder_forward_dims, encoder_forward_dims, mid_attn_dims_flow,
    mid_forward_dims, resnet_forward_dims, upsample_dims_flow, FeatDims,
};
use super::weights::{
    read_bf16_u16, read_conv_weight_bf16, read_f32, vae_groups, vae_scale, VaeDecoderDims,
    VaeEncoderDims,
};
use super::*;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use tela_core::safetensors::{bf16_to_f32, MappedSafeTensors};
use tela_core::video_upscale::seedvr2::{
    bf16_u16, block_weight_bytes, decode_slice_plan, encode_slice_plan, layout_block,
    pad_spatial_dims, pad_temporal_frames, plan_memory, resolve_weight_format, ArchConfig,
    MemState, MlpKind, SeedVr2Options, WeightFormat, K_DEC_CH, K_ENC_CH, K_LATENT_CHANNELS,
    K_VAE_GROUPS, K_VAE_SCALE,
};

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
        .join("seedvr2-hip-test-tmp")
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
    fn write(&self, path: &Path) {
        std::fs::write(path, self.bytes()).unwrap();
    }
}

fn synthetic_seedvr2(
    depth: usize,
    mm_layers: usize,
    dim: usize,
    mlp_hidden: usize,
    swiglu: bool,
    is_i8: bool,
) -> Synth {
    let mut s = Synth::new();
    let d = dim;
    let cq_json = r#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#;
    for (name, shape) in [
        ("positive_conditioning", vec![4, 5120]),
        ("negative_conditioning", vec![6, 5120]),
        ("vid_in.proj.weight", vec![d, 132]),
        ("vid_in.proj.bias", vec![d]),
        ("vid_out.proj.weight", vec![64, d]),
        ("vid_out.proj.bias", vec![64]),
        ("txt_in.weight", vec![d, 5120]),
        ("txt_in.bias", vec![d]),
        ("emb_in.proj_in.weight", vec![d, 256]),
        ("emb_in.proj_in.bias", vec![d]),
        ("emb_in.proj_hid.weight", vec![d, d]),
        ("emb_in.proj_hid.bias", vec![d]),
        ("emb_in.proj_out.weight", vec![6 * d, d]),
        ("emb_in.proj_out.bias", vec![6 * d]),
        ("vid_out_norm.weight", vec![d]),
        ("vid_out_ada.out_scale", vec![d]),
        ("vid_out_ada.out_shift", vec![d]),
    ] {
        s.add_dummy(name, "BF16", &shape);
    }
    for i in 0..depth {
        let bp = format!("blocks.{i}.");
        s.add_dummy(&format!("{bp}attn.rope.rope.freqs"), "F32", &[4]);
        let shared = i >= mm_layers;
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
                s.add_dummy(&format!("{ap}{n}"), "BF16", &[d]);
            }
            s.add_dummy(&format!("{bp}attn.norm_q.{b}.weight"), "BF16", &[128]);
            s.add_dummy(&format!("{bp}attn.norm_k.{b}.weight"), "BF16", &[128]);
            s.add_dummy(&format!("{bp}attn.proj_out.{b}.bias"), "BF16", &[d]);
            let mut mats = vec![
                (format!("{bp}attn.proj_qkv.{b}"), 3 * d, d, false),
                (format!("{bp}attn.proj_out.{b}"), d, d, false),
                (format!("{bp}mlp.{b}.proj_in"), mlp_hidden, d, !swiglu),
                (format!("{bp}mlp.{b}.proj_out"), d, mlp_hidden, !swiglu),
            ];
            if swiglu {
                mats.push((format!("{bp}mlp.{b}.proj_in_gate"), mlp_hidden, d, false));
            }
            for (stem, r, c, bias) in mats {
                if is_i8 {
                    s.add_dummy(&format!("{stem}.weight"), "I8", &[r, c]);
                    let scales = vec![1.0f32; r];
                    s.add_f32_vals(&format!("{stem}.weight_scale"), &[r, 1], &scales);
                    s.add_u8(&format!("{stem}.comfy_quant"), cq_json.as_bytes());
                } else {
                    s.add_dummy(&format!("{stem}.weight"), "BF16", &[r, c]);
                }
                let is_mlp = stem.contains(".mlp.");
                if bias && is_mlp {
                    s.add_dummy(&format!("{stem}.bias"), "BF16", &[r]);
                }
            }
        }
    }
    s
}

fn vae_fixture() -> Synth {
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

fn write_models(dir: &TempDir, dit: &Synth, vae: &Synth) -> (PathBuf, PathBuf) {
    let dp = dir.0.join("seedvr2_ema_3b_test.safetensors");
    let vp = dir.0.join("seedvr2_ema_vae_test.safetensors");
    dit.write(&dp);
    vae.write(&vp);
    (dp, vp)
}

#[test]
fn block_layouts_match_planner_and_are_aligned() {
    for fmt in [WeightFormat::Bf16, WeightFormat::Int8] {
        for mlp_kind in [MlpKind::Swiglu, MlpKind::GeluTanh] {
            for (mm_layers, vid_only) in [(2, false), (1, true), (0, true)] {
                let arch = ArchConfig {
                    depth: 3,
                    dim: 256,
                    heads: 2,
                    head_dim: 128,
                    mm_layers,
                    mlp_hidden: 512,
                    weight_format: fmt,
                    mlp_kind,
                    is_last_layer_vid_only: vid_only,
                    ..ArchConfig::default()
                };
                for i in 0..arch.depth {
                    let l = layout_block(&arch, fmt, i);
                    assert_eq!(l.bytes, block_weight_bytes(&arch, fmt, i));
                    assert_eq!(l.bytes % 256, 0);
                    let (shared, last_vid) = arch.block_branches(i);
                    assert_eq!(l.shared, shared);
                    assert_eq!(l.last_vid_only, last_vid);
                    let mut offs = vec![
                        l.vid.attn_shift,
                        l.vid.attn_scale,
                        l.vid.attn_gate,
                        l.vid.mlp_shift,
                        l.vid.mlp_scale,
                        l.vid.mlp_gate,
                        l.vid.norm_q,
                        l.vid.norm_k,
                        l.vid.qkv_w,
                        l.vid.out_w,
                        l.vid.out_bias,
                    ];
                    if fmt == WeightFormat::Int8 {
                        offs.push(l.vid.qkv_scale);
                        offs.push(l.vid.out_scale);
                    }
                    if !shared {
                        offs.push(l.txt.attn_shift);
                        if last_vid {
                            assert_eq!(l.txt.fc1_w, 0);
                            assert_eq!(l.txt.fc2_w, 0);
                        } else {
                            offs.push(l.txt.fc1_w);
                            offs.push(l.txt.fc2_w);
                        }
                    }
                    for o in offs {
                        assert_eq!(o % 256, 0);
                        assert!(o < l.bytes);
                    }
                }
            }
        }
    }
}

#[test]
fn prepare_probes_synthetic_models_and_plans_int8_and_bf16() {
    let dir = temp_dir("prepare");
    let dit = synthetic_seedvr2(2, 1, 256, 256, true, true);
    let vae = vae_fixture();
    let (dp, vp) = write_models(&dir, &dit, &vae);
    let opts =
        tela_core::video_upscale::seedvr2::parse_upscaler_spec("seedvr2:quant=int8").unwrap();
    let p = prepare(&dp, &vp, &opts, 16, 32, 3, 7, Some(2u64 << 30)).unwrap();
    assert_eq!(p.arch.depth, 2);
    assert_eq!(p.arch.dim, 256);
    assert_eq!(p.arch.head_dim, 128);
    assert!(p.arch.is_last_layer_vid_only);
    assert_eq!(p.fmt, WeightFormat::Int8);
    assert!(
        !p.on_the_fly,
        "prequantized INT8 checkpoint should not be re-quantized"
    );
    assert_eq!(p.seed, 7);
    assert_eq!((p.out_w, p.out_h), (64, 32));
    assert_eq!(p.frames, 3);
    assert!(p.plan.within_budget);
    assert_eq!(p.plan.t_pad, 5);
    assert_eq!(p.plan.t_lat, 2);
    assert_eq!(p.plan.h_lat, 4);
    assert_eq!(p.plan.w_lat, 8);
    // SeedVR2 options carry through modifiers.
    let opts2 = tela_core::video_upscale::seedvr2::parse_upscaler_spec(
        "seedvr2:quant=int8:color-fix=wavelet:tile=64:tile-overlap=8",
    )
    .unwrap();
    let p2 = prepare(&dp, &vp, &opts2, 16, 32, 3, 0, Some(2u64 << 30)).unwrap();
    assert!(p2.plan.vae_tiles >= 1);

    // BF16 checkpoint with :quant=bf16 must not trigger on-the-fly quantization.
    let dit_bf = synthetic_seedvr2(2, 1, 256, 256, true, false);
    let dp2 = dir.0.join("seedvr2_ema_3b_bf16.safetensors");
    dit_bf.write(&dp2);
    let ob = tela_core::video_upscale::seedvr2::parse_upscaler_spec("seedvr2:quant=bf16").unwrap();
    let pb = prepare(&dp2, &vp, &ob, 16, 32, 3, 0, Some(2u64 << 30)).unwrap();
    assert_eq!(pb.fmt, WeightFormat::Bf16);
    assert!(!pb.on_the_fly);
    // Auto on a BF16 checkpoint with dim/mlp_hidden divisible by 256 selects INT8 OTF.
    let oa = SeedVr2Options::default();
    let (fmt, otf) = resolve_weight_format(&pb.arch, &oa).unwrap();
    assert_eq!((fmt, otf), (WeightFormat::Int8, true));
    let pa = prepare(&dp2, &vp, &oa, 16, 32, 3, 0, Some(2u64 << 30)).unwrap();
    assert_eq!(pa.fmt, WeightFormat::Int8);
    assert!(pa.on_the_fly);

    // Prequantized INT8 rejects explicit bf16; bad VAE is rejected.
    let o_bf =
        tela_core::video_upscale::seedvr2::parse_upscaler_spec("seedvr2:quant=bf16").unwrap();
    assert!(prepare(&dp, &vp, &o_bf, 16, 32, 3, 0, Some(2u64 << 30)).is_err());
    let bad_vae = dir.0.join("bad_vae.safetensors");
    synthetic_seedvr2(1, 1, 256, 256, true, false).write(&bad_vae);
    let err = prepare(&dp, &vp, &o_bf, 16, 32, 3, 0, Some(2u64 << 30))
        .err()
        .unwrap();
    assert!(err.contains("INT8") || err.contains("bf16"), "{err}");
    let err = prepare(&dp, &bad_vae, &opts, 16, 32, 3, 0, Some(2u64 << 30))
        .err()
        .unwrap();
    assert!(
        err.contains("EMA VAE") || err.contains("encoder.conv_in"),
        "{err}"
    );
    // Tiny budget fails preflight with a readable error instead of claiming success.
    let err = prepare(&dp, &vp, &opts, 16, 32, 3, 0, Some(64u64 << 20))
        .err()
        .unwrap();
    assert!(err.contains("exceeds") || err.contains("budget"), "{err}");
}

#[test]
fn plan_memory_matches_public_planner_for_synthetic_arch() {
    let arch = ArchConfig {
        depth: 2,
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
    let opts =
        tela_core::video_upscale::seedvr2::parse_upscaler_spec("seedvr2:quant=int8").unwrap();
    let p = plan_memory(
        &arch,
        &opts,
        64,
        32,
        5,
        WeightFormat::Int8,
        false,
        2u64 << 30,
    )
    .unwrap();
    assert_eq!(p.block_bytes.len(), 2);
    assert_eq!(
        p.block_bytes[0],
        layout_block(&arch, WeightFormat::Int8, 0).bytes
    );
    assert_eq!(
        p.block_bytes[1],
        layout_block(&arch, WeightFormat::Int8, 1).bytes
    );
    assert!(p.within_budget);
    assert_eq!(p.target_w, 128);
    assert_eq!(p.target_h, 64);
    let line = p.summary_line();
    assert!(line.contains("SeedVR2 plan"));
    assert!(line.contains("frames=5"));
}

#[test]
fn prepare_rejects_head_dim_and_video_shape_errors() {
    let dir = temp_dir("reject");
    let mut dit = synthetic_seedvr2(2, 1, 256, 256, true, false);
    // Corrupt norm_q/head_dim marker to a shape that cannot be 128.
    dit.tensors
        .retain(|t| !t.0.ends_with("attn.norm_q.vid.weight"));
    for i in 0..16usize {
        let _ = i;
    }
    // Build a checkpoint with norm_q shape [64] instead of [128] to verify the head_dim guard.
    let mut s = Synth::new();
    for (name, dtype, shape, data) in &dit.tensors {
        s.add_raw(name, dtype, shape, data.clone());
    }
    let bp = "blocks.0.";
    let branches = ["vid", "txt"];
    for b in branches {
        s.add_dummy(&format!("{bp}attn.norm_q.{b}.weight"), "BF16", &[64]);
        s.add_dummy(&format!("{bp}attn.norm_k.{b}.weight"), "BF16", &[64]);
    }
    let bp1 = "blocks.1.";
    s.add_dummy(&format!("{bp1}attn.norm_q.all.weight"), "BF16", &[64]);
    s.add_dummy(&format!("{bp1}attn.norm_k.all.weight"), "BF16", &[64]);
    // head_dim 64 does not divide dim=256? it does (heads=4), so probe succeeds and
    // prepare rejects the unsupported head_dim=64 before device work.
    let vae = vae_fixture();
    let dp = dir.0.join("bad_head.safetensors");
    let vp = dir.0.join("vae.safetensors");
    s.write(&dp);
    vae.write(&vp);
    let opts =
        tela_core::video_upscale::seedvr2::parse_upscaler_spec("seedvr2:quant=bf16").unwrap();
    let err = prepare(&dp, &vp, &opts, 16, 32, 3, 0, Some(2u64 << 30))
        .err()
        .unwrap();
    assert!(err.contains("head_dim"), "{err}");
    let err = prepare(&dp, &vp, &opts, 0, 32, 3, 0, None).err().unwrap();
    assert!(err.contains("positive"), "{err}");
}

#[test]
fn vae_2d_attention_weights_decode_into_1x1_gemm_layout() {
    let dir = temp_dir("vae2d");
    let mut s = Synth::new();
    // 4x4 2D Linear weight (row-major [co, ci]) with bf16-exact values.
    let vals: Vec<f32> = (0..16).map(|i| i as f32 * 0.5 - 3.0).collect();
    s.add_f32_vals("enc.mid.attentions.0.to_q.weight", &[4, 4], &vals);
    // The same data stored as a 5D 1x1x1 conv must pack identically.
    s.add_f32_vals(
        "enc5d.mid.attentions.0.to_q.weight",
        &[4, 4, 1, 1, 1],
        &vals,
    );
    s.add_f32_vals("bad.rank2.weight", &[4, 3], &vec![0.0; 12]);
    s.add_f32_vals("bad.5d.weight", &[4, 4, 1, 1, 2], &vec![0.0; 32]);
    s.add_f32_vals("bad.conv3x3.weight", &[4, 4], &vec![0.0; 16]);
    let path = dir.0.join("vae2d.safetensors");
    s.write(&path);
    let st = MappedSafeTensors::open(&path).unwrap();

    let got = read_conv_weight_bf16(&st, "enc.mid.attentions.0.to_q", 4, 4, 1, 1, 1).unwrap();
    let want: Vec<u16> = vals.iter().map(|&v| bf16_u16(v)).collect();
    assert_eq!(got, want);
    let got5d = read_conv_weight_bf16(&st, "enc5d.mid.attentions.0.to_q", 4, 4, 1, 1, 1).unwrap();
    assert_eq!(got5d, want);

    // Numeric 1x1 GEMM layout: y[co] = sum_ci x[ci] * w[co * c_in + ci].
    let x = [1.0f32, -2.0, 0.5, 4.0];
    for co in 0..4usize {
        let mut y = 0.0f64;
        let mut y_ref = 0.0f64;
        for ci in 0..4usize {
            y += x[ci] as f64 * bf16_to_f32(got[co * 4 + ci]) as f64;
            y_ref += x[ci] as f64 * vals[co * 4 + ci] as f64;
        }
        assert!((y - y_ref).abs() < 1e-6, "co={co}: {y} vs {y_ref}");
    }

    let e = read_conv_weight_bf16(&st, "bad.rank2", 4, 4, 1, 1, 1).unwrap_err();
    assert!(
        e.contains("expected shape") && e.contains("or [4, 4]"),
        "{e}"
    );
    let e = read_conv_weight_bf16(&st, "bad.5d", 4, 4, 1, 1, 1).unwrap_err();
    assert!(e.contains("bad.5d.weight: expected shape"), "{e}");
    let e = read_conv_weight_bf16(&st, "bad.conv3x3", 4, 4, 3, 3, 3).unwrap_err();
    assert!(e.contains("bad.conv3x3.weight: expected shape"), "{e}");
}

#[test]
fn prepare_accepts_real_2d_vae_attention_and_rejects_bad_shape() {
    let dir = temp_dir("vae2d-prepare");
    let dit = synthetic_seedvr2(2, 1, 256, 256, true, false);
    let vae = vae_fixture();
    let (dp, vp) = write_models(&dir, &dit, &vae);
    let opts =
        tela_core::video_upscale::seedvr2::parse_upscaler_spec("seedvr2:quant=bf16").unwrap();
    // The fixture's mid-block attention weights use the real 2D [512, 512] layout.
    let p = prepare(&dp, &vp, &opts, 16, 32, 3, 0, Some(2u64 << 30)).unwrap();
    assert_eq!(p.arch.dim, 256);

    // Corrupt one real 2D attention weight shape: preflight must reject it.
    let mut bad = vae_fixture();
    bad.tensors
        .retain(|t| t.0 != "decoder.mid_block.attentions.0.to_out.0.weight");
    bad.add_dummy(
        "decoder.mid_block.attentions.0.to_out.0.weight",
        "F16",
        &[512, 256],
    );
    let bp = dir.0.join("bad_vae_2d.safetensors");
    bad.write(&bp);
    let err = prepare(&dp, &bp, &opts, 16, 32, 3, 0, Some(2u64 << 30)).unwrap_err();
    assert!(
        err.contains("decoder.mid_block.attentions.0.to_out.0.weight"),
        "{err}"
    );
}

#[test]
fn weights_host_helpers_decode_float_dtypes() {
    let dir = temp_dir("helpers");
    let mut s = Synth::new();
    s.add_dummy("bf16_t", "BF16", &[4]);
    s.add_f32_vals("f32_t", &[4], &[1.0, -2.0, 0.5, 0.0]);
    s.add_dummy("f16_t", "F16", &[2]);
    s.add_u8("meta", b"abc");
    let path = dir.0.join("h.safetensors");
    s.write(&path);
    let st = MappedSafeTensors::open(&path).unwrap();
    let bf = read_bf16_u16(&st, "bf16_t").unwrap();
    assert_eq!(bf, vec![0u16; 4]);
    let f32v = read_bf16_u16(&st, "f32_t").unwrap();
    assert_eq!(f32v.len(), 4);
    assert_eq!(f32v[0], bf16_u16(1.0));
    assert_eq!(f32v[1], bf16_u16(-2.0));
    let f32r = read_f32(&st, "f32_t").unwrap();
    assert_eq!(f32r, vec![1.0, -2.0, 0.5, 0.0]);
    assert!(read_bf16_u16(&st, "meta").is_err());
    assert_eq!(vae_scale(), K_VAE_SCALE);
    assert_eq!(vae_groups(), K_VAE_GROUPS);
    let _ = K_LATENT_CHANNELS;
}

#[test]
fn vae_conv_pack_layout_matches_im2col_k_order() {
    // 2 output channels, 2 input channels, 3x3x3 kernel: verify every element maps
    // from safetensors [co][ci][dt][dh][dw] to im2col GEMM [co][dt][dh][dw][ci].
    let (co, ci, kt, kh, kw) = (2usize, 2usize, 3usize, 3usize, 3usize);
    let elems = co * ci * kt * kh * kw;
    let src: Vec<f32> = (0..elems).map(|i| i as f32 * 0.25).collect();
    let packed = weights::pack_conv_weight_bf16(&src, co, ci, kt, kh, kw).unwrap();
    assert_eq!(packed.len(), elems);
    for c in 0..co {
        for t in 0..kt {
            for y in 0..kh {
                for x in 0..kw {
                    for ic in 0..ci {
                        let s = (((c * ci + ic) * kt + t) * kh + y) * kw + x;
                        let d = (((c * kt + t) * kh + y) * kw + x) * ci + ic;
                        assert_eq!(
                            packed[d],
                            bf16_u16(src[s]),
                            "co={c} ci={ic} dt={t} dh={y} dw={x}"
                        );
                    }
                }
            }
        }
    }
    // 1x1 conv stays identity [co, ci].
    let src1: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let p1 = weights::pack_conv_weight_bf16(&src1, 2, 3, 1, 1, 1).unwrap();
    let want: Vec<u16> = src1.iter().map(|&v| bf16_u16(v)).collect();
    assert_eq!(p1, want);
}

fn open_vae_dims(dir: &TempDir, tag: &str) -> (VaeEncoderDims, VaeDecoderDims) {
    let vae = vae_fixture();
    let path = dir.0.join(format!("{tag}.safetensors"));
    vae.write(&path);
    let st = MappedSafeTensors::open(&path).unwrap();
    let enc = VaeEncoderDims::from_st(&st).unwrap();
    let dec = VaeDecoderDims::from_st(&st).unwrap();
    (enc, dec)
}

fn feat(f: i32, h: i32, w: i32, c: i32) -> FeatDims {
    FeatDims { f, h, w, c }
}

#[test]
fn vae_dims_metadata_matches_real_channel_table() {
    let dir = temp_dir("vae-dims-table");
    let (enc, dec) = open_vae_dims(&dir, "vae_dims");

    // Encoder: conv_in 3 -> 128, down0 128/128, down1 128 -> 256,
    // down2 256 -> 512, down3 512, mid 512, conv_out 512 -> 32.
    assert_eq!((enc.conv_in.c_in, enc.conv_in.c_out), (3, 128));
    assert_eq!((enc.conv_in.kt, enc.conv_in.kh, enc.conv_in.kw), (3, 3, 3));
    assert_eq!(enc.down.len(), 4);

    let d0r0 = &enc.down[0].resnets[0];
    assert_eq!(
        (
            d0r0.norm1_c,
            d0r0.conv1.c_in,
            d0r0.conv1.c_out,
            d0r0.norm2_c,
            d0r0.conv2.c_in,
            d0r0.conv2.c_out
        ),
        (128, 128, 128, 128, 128, 128)
    );
    assert!(d0r0.shortcut.is_none());
    let d0ds = enc.down[0].downsample.as_ref().unwrap();
    assert_eq!((d0ds.c_in, d0ds.c_out, d0ds.kt), (128, 128, 1));
    assert!(!enc.down[0].temporal_down);

    let d1r0 = &enc.down[1].resnets[0];
    assert_eq!(
        (
            d1r0.norm1_c,
            d1r0.conv1.c_in,
            d1r0.conv1.c_out,
            d1r0.norm2_c,
            d1r0.conv2.c_in,
            d1r0.conv2.c_out
        ),
        (128, 128, 256, 256, 256, 256)
    );
    let sc = d1r0.shortcut.as_ref().unwrap();
    assert_eq!(
        (sc.c_in, sc.c_out, sc.kt, sc.kh, sc.kw),
        (128, 256, 1, 1, 1)
    );
    let d1r1 = &enc.down[1].resnets[1];
    assert_eq!(
        (
            d1r1.conv1.c_in,
            d1r1.conv1.c_out,
            d1r1.conv2.c_in,
            d1r1.conv2.c_out
        ),
        (256, 256, 256, 256)
    );
    assert!(d1r1.shortcut.is_none());
    let d1ds = enc.down[1].downsample.as_ref().unwrap();
    assert_eq!((d1ds.c_in, d1ds.c_out, d1ds.kt), (256, 256, 3));
    assert!(enc.down[1].temporal_down);

    let d2r0 = &enc.down[2].resnets[0];
    assert_eq!(
        (
            d2r0.norm1_c,
            d2r0.conv1.c_in,
            d2r0.conv1.c_out,
            d2r0.norm2_c,
            d2r0.conv2.c_in,
            d2r0.conv2.c_out
        ),
        (256, 256, 512, 512, 512, 512)
    );
    let sc = d2r0.shortcut.as_ref().unwrap();
    assert_eq!((sc.c_in, sc.c_out, sc.kt), (256, 512, 1));
    let d2ds = enc.down[2].downsample.as_ref().unwrap();
    assert_eq!((d2ds.c_in, d2ds.c_out, d2ds.kt), (512, 512, 3));
    assert!(enc.down[2].temporal_down);

    let d3r0 = &enc.down[3].resnets[0];
    assert_eq!(
        (
            d3r0.conv1.c_in,
            d3r0.conv1.c_out,
            d3r0.conv2.c_in,
            d3r0.conv2.c_out
        ),
        (512, 512, 512, 512)
    );
    assert!(d3r0.shortcut.is_none());
    assert!(enc.down[3].downsample.is_none());

    assert_eq!(enc.mid.resnet0.conv1.c_in, 512);
    assert_eq!(enc.mid.attn.norm_c, 512);
    for conv in [
        &enc.mid.attn.to_q,
        &enc.mid.attn.to_k,
        &enc.mid.attn.to_v,
        &enc.mid.attn.to_out,
    ] {
        assert_eq!((conv.c_in, conv.c_out), (512, 512));
        assert!(conv.is_1x1());
    }
    assert_eq!(enc.mid.resnet1.conv2.c_out, 512);
    assert_eq!(enc.norm_out_c, 512);
    assert_eq!((enc.conv_out.c_in, enc.conv_out.c_out), (512, 32));

    // Decoder: conv_in 16 -> 512, mid 512, up_blocks 512/512/256/128
    // (up0/up1 512 -> 512, up2 512 -> 256, up3 256 -> 128), conv_out 128 -> 3.
    assert_eq!((dec.conv_in.c_in, dec.conv_in.c_out), (16, 512));
    assert_eq!(dec.up.len(), 4);
    let dec_ch: Vec<i32> = dec.up.iter().map(|b| b.resnets[2].norm2_c).collect();
    assert_eq!(dec_ch, [512, 512, 256, 128]);
    let u2r0 = &dec.up[2].resnets[0];
    assert_eq!(
        (
            u2r0.norm1_c,
            u2r0.conv1.c_in,
            u2r0.conv1.c_out,
            u2r0.norm2_c,
            u2r0.conv2.c_in,
            u2r0.conv2.c_out
        ),
        (512, 512, 256, 256, 256, 256)
    );
    let sc = u2r0.shortcut.as_ref().unwrap();
    assert_eq!((sc.c_in, sc.c_out, sc.kt), (512, 256, 1));
    let u3r0 = &dec.up[3].resnets[0];
    assert_eq!(
        (
            u3r0.conv1.c_in,
            u3r0.conv1.c_out,
            u3r0.conv2.c_in,
            u3r0.conv2.c_out
        ),
        (256, 128, 128, 128)
    );
    let sc = u3r0.shortcut.as_ref().unwrap();
    assert_eq!((sc.c_in, sc.c_out, sc.kt), (256, 128, 1));
    for (i, tr, up_c, conv_c) in [(0, 2, 4096, 512), (1, 2, 4096, 512), (2, 1, 1024, 256)] {
        let blk = &dec.up[i];
        assert!(blk.has_upsample);
        assert_eq!(blk.temporal_up, tr == 2);
        let up = blk.upscale_conv.as_ref().unwrap();
        assert_eq!(
            (up.c_in, up.c_out, up.kt, up.kh, up.kw),
            (conv_c, up_c, 1, 1, 1)
        );
        let conv = blk.conv.as_ref().unwrap();
        assert_eq!((conv.c_in, conv.c_out), (conv_c, conv_c));
    }
    assert!(!dec.up[3].has_upsample);
    assert!(dec.up[3].upscale_conv.is_none());
    assert_eq!(dec.mid.attn.norm_c, 512);
    assert_eq!(dec.norm_out_c, 128);
    assert_eq!((dec.conv_out.c_in, dec.conv_out.c_out), (128, 3));
}

#[test]
fn vae_resnet_channel_transition_regression() {
    let dir = temp_dir("vae-resnet-regression");
    let (enc, dec) = open_vae_dims(&dir, "vae_reg");

    // The original failure: down1.r0 is a 128 -> 256 resnet. conv1 emits 256
    // channels, so conv2's feature channels must be updated from 128 to 256.
    let d1r0 = &enc.down[1].resnets[0];
    assert_eq!((d1r0.conv1.c_in, d1r0.conv1.c_out), (128, 256));
    assert_eq!((d1r0.conv2.c_in, d1r0.conv2.c_out), (256, 256));
    let out =
        resnet_forward_dims(d1r0, feat(1, 4, 4, 128), MemState::Disabled, "enc.down1.r0").unwrap();
    assert_eq!(out, feat(1, 4, 4, 256));
    // conv2 accepts the propagated 256-channel feature map ...
    let conv2_out = conv_out_dims(
        &d1r0.conv2,
        feat(1, 4, 4, 256),
        1,
        1,
        MemState::Disabled,
        "enc.down1.r0.conv2",
    )
    .unwrap();
    assert_eq!(conv2_out, feat(1, 4, 4, 256));
    // ... and rejects the stale 128-channel feature map with the exact report.
    let err = conv_out_dims(
        &d1r0.conv2,
        feat(1, 4, 4, 128),
        1,
        1,
        MemState::Disabled,
        "enc.down1.r0.conv2",
    )
    .unwrap_err();
    assert_eq!(
        err,
        "seedvr2 enc.down1.r0.conv2: conv c_in 256 != feature channels 128"
    );

    // The same propagation holds for the other channel-changing resnets.
    let d2r0 = &enc.down[2].resnets[0];
    assert_eq!(
        resnet_forward_dims(d2r0, feat(1, 4, 4, 256), MemState::Disabled, "enc.down2.r0").unwrap(),
        feat(1, 4, 4, 512)
    );
    let u2r0 = &dec.up[2].resnets[0];
    assert_eq!(
        resnet_forward_dims(u2r0, feat(1, 4, 4, 512), MemState::Disabled, "dec.up2.r0").unwrap(),
        feat(1, 4, 4, 256)
    );
    let u3r0 = &dec.up[3].resnets[0];
    assert_eq!(
        resnet_forward_dims(u3r0, feat(1, 4, 4, 256), MemState::Disabled, "dec.up3.r0").unwrap(),
        feat(1, 4, 4, 128)
    );

    // A corrupted header where conv2 expects 128 channels is reported against
    // the true 256-channel feature map (never the stale 256-vs-128 message).
    let mut bad = vae_fixture();
    for t in &mut bad.tensors {
        if t.0 == "encoder.down_blocks.1.resnets.0.conv2.weight" {
            t.2 = vec![256, 128, 3, 3, 3];
            t.3 = vec![0u8; 256 * 128 * 27 * 2];
        }
    }
    let bp = dir.0.join("bad_conv2_dims.safetensors");
    bad.write(&bp);
    let bst = MappedSafeTensors::open(&bp).unwrap();
    let bad_enc = VaeEncoderDims::from_st(&bst).unwrap();
    let err = encoder_forward_dims(&bad_enc, feat(1, 16, 16, 3), MemState::Disabled).unwrap_err();
    assert!(
        err.contains("seedvr2 enc.down1.r0.conv2: conv c_in 128 != feature channels 256"),
        "{err}"
    );
    assert!(
        !err.contains("conv c_in 256 != feature channels 128"),
        "{err}"
    );
}

#[test]
fn vae_forward_shape_simulator_covers_encoder_decoder_channels_and_mid_attn() {
    let dir = temp_dir("vae-shape-forward");
    let (enc, dec) = open_vae_dims(&dir, "vae_shape");

    // Encoder end-to-end shape flow: 16x16 -> latent 2x2, 32 channels.
    assert_eq!(
        encoder_forward_dims(&enc, feat(1, 16, 16, 3), MemState::Disabled).unwrap(),
        feat(1, 2, 2, 32)
    );
    // Decoder end-to-end shape flow: latent 2x2 -> 16x16 RGB.
    assert_eq!(
        decoder_forward_dims(&dec, feat(1, 2, 2, 16), MemState::Disabled).unwrap(),
        feat(1, 16, 16, 3)
    );

    // Mid attention enforces all 512-channel projections and the residual shape.
    let mid_in = feat(1, 2, 2, 512);
    assert_eq!(
        mid_forward_dims(&enc.mid, mid_in, MemState::Disabled, "enc.mid").unwrap(),
        mid_in
    );
    assert_eq!(
        mid_attn_dims_flow(&enc.mid.attn, mid_in, "enc.mid.attn").unwrap(),
        mid_in
    );
    let err = mid_attn_dims_flow(&enc.mid.attn, feat(1, 2, 2, 256), "enc.mid.attn").unwrap_err();
    assert!(
        err.contains("group norm channels 512 != feature channels 256"),
        "{err}"
    );

    // Upsampler flow: temporal + spatial (tr=2, drop_head) and spatial-only (tr=1).
    let up0 = &dec.up[0];
    let flow = upsample_dims_flow(
        up0.upscale_conv.as_ref().unwrap(),
        up0.conv.as_ref().unwrap(),
        feat(2, 2, 2, 512),
        2,
        true,
        MemState::Initializing,
        "dec.up0",
    )
    .unwrap();
    assert_eq!(flow.shuffled, feat(3, 4, 4, 512));
    assert_eq!(flow.out, feat(3, 4, 4, 512));
    let up2 = &dec.up[2];
    let flow = upsample_dims_flow(
        up2.upscale_conv.as_ref().unwrap(),
        up2.conv.as_ref().unwrap(),
        feat(5, 4, 4, 256),
        1,
        false,
        MemState::Initializing,
        "dec.up2",
    )
    .unwrap();
    assert_eq!(flow.shuffled, feat(5, 8, 8, 256));
    assert_eq!(flow.out, feat(5, 8, 8, 256));
}

#[test]
fn synthetic_vae_encode_decode_shape_path_matches_9_frame_128px_schedule() {
    let dir = temp_dir("vae-9f-128");
    let (enc, dec) = open_vae_dims(&dir, "vae_9f");

    // Mirrors 本地验收项 item 17: 128x128, 9 frames -> t_pad=9, t_lat=3,
    // spatial latent 16x16.
    let (h_pad, w_pad) = pad_spatial_dims(128, 128, 16);
    assert_eq!((h_pad, w_pad), (128, 128));
    let t_pad = pad_temporal_frames(9);
    assert_eq!(t_pad, 9);
    let t_lat = (t_pad - 1) / 4 + 1;
    let h_lat = h_pad / 8;
    let w_lat = w_pad / 8;
    assert_eq!((t_lat, h_lat, w_lat), (3, 16, 16));

    let enc_slices = encode_slice_plan(t_pad, 1);
    assert_eq!(enc_slices.len(), 2);
    assert_eq!(
        (
            enc_slices[0].state,
            enc_slices[0].f_count,
            enc_slices[0].lat_count
        ),
        (MemState::Initializing, 5, 2)
    );
    assert_eq!(
        (
            enc_slices[1].state,
            enc_slices[1].f_count,
            enc_slices[1].lat_count
        ),
        (MemState::Active, 4, 1)
    );
    let mut enc_frames = 0;
    for sl in &enc_slices {
        let out = encoder_forward_dims(&enc, feat(sl.f_count, h_pad, w_pad, 3), sl.state)
            .unwrap_or_else(|e| panic!("encode slice {:?} channel error: {e}", sl.state));
        assert_eq!(out, feat(sl.lat_count, h_lat, w_lat, 32));
        enc_frames += sl.lat_count;
    }
    assert_eq!(enc_frames, t_lat);

    let dec_slices = decode_slice_plan(t_lat, 1);
    assert_eq!(dec_slices.len(), 2);
    assert_eq!(
        (
            dec_slices[0].state,
            dec_slices[0].l_count,
            dec_slices[0].f_count
        ),
        (MemState::Initializing, 2, 5)
    );
    assert_eq!(
        (
            dec_slices[1].state,
            dec_slices[1].l_count,
            dec_slices[1].f_count
        ),
        (MemState::Active, 1, 4)
    );
    let mut dec_frames = 0;
    for sl in &dec_slices {
        let out = decoder_forward_dims(&dec, feat(sl.l_count, h_lat, w_lat, 16), sl.state)
            .unwrap_or_else(|e| panic!("decode slice {:?} channel error: {e}", sl.state));
        assert_eq!(out, feat(sl.f_count, h_pad, w_pad, 3));
        dec_frames += sl.f_count;
    }
    assert_eq!(dec_frames, 9);
}

#[test]
fn prepare_plans_single_frame_still_image_shapes() {
    let dir = temp_dir("prepare-image");
    let dit = synthetic_seedvr2(2, 1, 256, 256, true, true);
    let vae = vae_fixture();
    let (dp, vp) = write_models(&dir, &dit, &vae);
    // batch/overlap are accepted on the still-image CLI path but have no effect on T=1.
    let opts = tela_core::video_upscale::seedvr2::parse_upscaler_spec(
        "seedvr2:quant=int8:batch=5:overlap=3",
    )
    .unwrap();
    let p = prepare(&dp, &vp, &opts, 128, 128, 1, 7, Some(2u64 << 30)).unwrap();
    assert_eq!(p.frames, 1);
    assert_eq!(p.seed, 7);
    assert_eq!((p.w_in, p.h_in), (128, 128));
    assert_eq!((p.target_w, p.target_h), (256, 256));
    assert_eq!((p.out_w, p.out_h), (256, 256));
    assert_eq!((p.plan.t_pad, p.plan.t_lat), (1, 1));
    assert_eq!((p.plan.h_pad, p.plan.w_pad), (256, 256));
    assert_eq!((p.plan.h_lat, p.plan.w_lat), (32, 32));
    assert_eq!(p.plan.temporal_chunks.len(), 1);
    assert_eq!(p.plan.temporal_chunks[0].len, 1);
    assert_eq!(p.plan.batch_frames_effective, 5);
    assert_eq!(p.plan.effective_overlap, 0);

    // Non-16-multiple target dimensions: 33x65 -> 66x130 target, 80x144 VAE canvas.
    let p2 = prepare(&dp, &vp, &opts, 33, 65, 1, 0, Some(2u64 << 30)).unwrap();
    assert_eq!((p2.target_w, p2.target_h), (130, 66));
    assert_eq!((p2.out_w, p2.out_h), (130, 66));
    assert_eq!((p2.plan.h_pad, p2.plan.w_pad), (80, 144));
    assert_eq!((p2.plan.h_lat, p2.plan.w_lat), (10, 18));

    // Memory preflight still rejects a tiny budget for a still image.
    let err = prepare(&dp, &vp, &opts, 128, 128, 1, 0, Some(64u64 << 20))
        .err()
        .unwrap();
    assert!(err.contains("exceeds") || err.contains("budget"), "{err}");
}

#[test]
fn vae_single_frame_shape_path_matches_t1_schedule() {
    let dir = temp_dir("vae-t1");
    let (enc, dec) = open_vae_dims(&dir, "vae_t1");
    for (h_pad, w_pad) in [(128i32, 128i32), (256, 144)] {
        assert!(h_pad % 16 == 0 && w_pad % 16 == 0);
        let enc_slices = encode_slice_plan(1, 0);
        assert_eq!(enc_slices.len(), 1);
        assert_eq!(
            (
                enc_slices[0].state,
                enc_slices[0].f_count,
                enc_slices[0].lat_count
            ),
            (MemState::Disabled, 1, 1)
        );
        let out = encoder_forward_dims(&enc, feat(1, h_pad, w_pad, 3), MemState::Disabled)
            .unwrap_or_else(|e| panic!("single-frame encoder dims {h_pad}x{w_pad}: {e}"));
        let h_lat = h_pad / 8;
        let w_lat = w_pad / 8;
        assert_eq!(out, feat(1, h_lat, w_lat, 32));

        let dec_slices = decode_slice_plan(1, 1);
        assert_eq!(dec_slices.len(), 1);
        assert_eq!(
            (
                dec_slices[0].state,
                dec_slices[0].l_count,
                dec_slices[0].f_count
            ),
            (MemState::Disabled, 1, 1)
        );
        let dec_out = decoder_forward_dims(&dec, feat(1, h_lat, w_lat, 16), MemState::Disabled)
            .unwrap_or_else(|e| panic!("single-frame decoder dims {h_pad}x{w_pad}: {e}"));
        assert_eq!(dec_out, feat(1, h_pad, w_pad, 3));
    }
}
