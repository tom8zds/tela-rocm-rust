//! Host-side unit tests for the RelayVSR engine module.
//!
//! These tests never initialise HIP or touch a device: they validate tensor
//! decoding, checkpoint probing / preflight rejection and host planning.

use super::engine::prepare;
use super::weights::{concat_bf16_rows, read_bf16_u16, read_f32, read_i8_bytes, read_scale_rows};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use tela_core::safetensors::MappedSafeTensors;
use tela_core::video_upscale::relayvsr::*;

static TEST_ID: AtomicU64 = AtomicU64::new(0);

struct TempPath(PathBuf);
impl Drop for TempPath {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
        if let Some(dir) = self.0.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

fn temp_path(name: &str) -> TempPath {
    let id = TEST_ID.fetch_add(1, Ordering::Relaxed);
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("target")
        .join("relayvsr-hip-test-tmp");
    std::fs::create_dir_all(&dir).unwrap();
    let unique = dir.join(format!("{}-{}", std::process::id(), id));
    std::fs::create_dir_all(&unique).unwrap();
    TempPath(unique.join(name))
}

struct Synth {
    tensors: Vec<(String, String, Vec<usize>, Vec<u8>)>,
    metadata: Option<Value>,
}

impl Synth {
    fn new() -> Self {
        Self {
            tensors: Vec::new(),
            metadata: None,
        }
    }
    fn add_raw(&mut self, name: &str, dtype: &str, shape: &[usize], data: Vec<u8>) {
        self.tensors
            .push((name.to_string(), dtype.to_string(), shape.to_vec(), data));
    }
    fn add_f32(&mut self, name: &str, shape: &[usize], fill: f32) {
        let n: usize = shape.iter().product();
        let mut data = Vec::with_capacity(n * 4);
        for _ in 0..n {
            data.extend_from_slice(&fill.to_le_bytes());
        }
        self.add_raw(name, "F32", shape, data);
    }
    fn add_i8_filled(&mut self, name: &str, shape: &[usize], v: i8) {
        let n: usize = shape.iter().product();
        self.add_raw(name, "I8", shape, vec![v as u8; n]);
    }
    fn add_u8(&mut self, name: &str, shape: &[usize], data: &[u8]) {
        self.add_raw(name, "U8", shape, data.to_vec());
    }
    fn bytes(&self) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        if let Some(meta) = &self.metadata {
            header.insert("__metadata__".into(), meta.clone());
        }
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

fn tiny_arch(scale: i32, format: WeightFormat) -> Synth {
    let mut s = Synth::new();
    let d = 256usize;
    let f = 256usize;
    let lq1 = 8usize;
    let lq2 = 16usize;
    let c_in = 3 * (4 * scale as usize) * (4 * scale as usize);
    let text_len = 4usize;
    let text_dim = 8usize;
    let freq = 8usize;
    s.add_f32("positive_conditioning", &[text_len, text_dim], 0.1);
    s.add_f32("lq_proj_in.conv1.weight", &[lq1, c_in, 1, 1], 0.01);
    s.add_f32("lq_proj_in.conv1.bias", &[lq1], 0.0);
    s.add_f32("lq_proj_in.norm1.weight", &[lq1], 1.0);
    s.add_f32("lq_proj_in.conv2.weight", &[lq2, lq1, 3, 3], 0.01);
    s.add_f32("lq_proj_in.conv2.bias", &[lq2], 0.0);
    s.add_f32("lq_proj_in.norm2.weight", &[lq2], 1.0);
    s.add_f32("lq_proj_in.linear.weight", &[d, lq2], 0.01);
    s.add_f32("lq_proj_in.linear.bias", &[d], 0.0);
    s.add_f32("patch_embedding.weight", &[d, 48, 1, 2, 2], 0.01);
    s.add_f32("patch_embedding.bias", &[d], 0.0);
    s.add_f32("text_embedding.0.weight", &[d, text_dim], 0.01);
    s.add_f32("text_embedding.0.bias", &[d], 0.0);
    s.add_f32("text_embedding.2.weight", &[d, d], 0.01);
    s.add_f32("text_embedding.2.bias", &[d], 0.0);
    s.add_f32("time_embedding.0.weight", &[d, freq], 0.01);
    s.add_f32("time_embedding.0.bias", &[d], 0.0);
    s.add_f32("time_embedding.2.weight", &[d, d], 0.01);
    s.add_f32("time_embedding.2.bias", &[d], 0.0);
    s.add_f32("time_projection.1.weight", &[6 * d, d], 0.01);
    s.add_f32("time_projection.1.bias", &[6 * d], 0.0);
    s.add_f32("head.modulation", &[2 * d], 0.0);
    s.add_f32("head.head.weight", &[4 * 48, d], 0.01);
    s.add_f32("head.head.bias", &[4 * 48], 0.0);
    let bp = "blocks.0.";
    s.add_f32(&format!("{bp}modulation"), &[6 * d], 0.0);
    for n in [
        "self_attn.norm_q.weight",
        "self_attn.norm_k.weight",
        "cross_attn.norm_q.weight",
        "cross_attn.norm_k.weight",
        "norm3.weight",
        "norm3.bias",
    ] {
        s.add_f32(
            &format!("{bp}{n}"),
            &[d],
            if n.ends_with("bias") { 0.0 } else { 1.0 },
        );
    }
    let linears: [(&str, usize, usize); 10] = [
        ("self_attn.q", d, d),
        ("self_attn.k", d, d),
        ("self_attn.v", d, d),
        ("self_attn.o", d, d),
        ("cross_attn.q", d, d),
        ("cross_attn.k", d, d),
        ("cross_attn.v", d, d),
        ("cross_attn.o", d, d),
        ("ffn.0", f, d),
        ("ffn.2", d, f),
    ];
    for (stem, rows, cols) in linears {
        let name = format!("{bp}{stem}");
        s.add_f32(&format!("{name}.bias"), &[rows], 0.0);
        match format {
            WeightFormat::Int8 => {
                s.add_i8_filled(&format!("{name}.weight"), &[rows, cols], 1);
                s.add_f32(&format!("{name}.weight_scale"), &[1], 0.5);
                let cq = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#;
                s.add_u8(&format!("{name}.comfy_quant"), &[cq.len()], cq);
            }
            WeightFormat::Bf16 => {
                s.add_f32(&format!("{name}.weight"), &[rows, cols], 0.01);
            }
        }
    }
    s
}

fn tiny_flash(scale: i32) -> Synth {
    let mut s = Synth::new();
    let d = 128usize;
    let kv = 128usize;
    let hd = 32usize;
    let sh = 16usize;
    let cfg = json!({
        "upscale_factor": scale,
        "spatial_attention": {"video_window_size": [8, 8], "condition_self_window_size": [16, 16]}
    });
    s.metadata = Some(json!({"config": cfg.to_string()}));
    s.add_f32("condition_encoder.projection.weight", &[d, 48, 1, 1], 0.01);
    s.add_f32("condition_encoder.projection.bias", &[d], 0.0);
    s.add_f32("lr_encoder.layers.0.weight", &[64, 3, 3, 3], 0.01);
    s.add_f32("lr_encoder.layers.0.bias", &[64], 0.0);
    s.add_f32("lr_encoder.layers.2.weight", &[128, 64, 3, 3], 0.01);
    s.add_f32("lr_encoder.layers.2.bias", &[128], 0.0);
    s.add_f32("lr_encoder.layers.4.weight", &[128, 128, 3, 3], 0.01);
    s.add_f32("lr_encoder.layers.4.bias", &[128], 0.0);
    s.add_f32("lr_encoder.layers.6.weight", &[d, 128], 0.01);
    s.add_f32("lr_encoder.layers.6.bias", &[d], 0.0);
    s.add_f32("lr_encoder.norm.weight", &[d], 1.0);
    s.add_f32("condition_encoder.norm.weight", &[d], 1.0);
    s.add_f32("video_type_embedding", &[d], 0.0);
    s.add_f32("condition_type_embedding", &[d], 0.0);
    s.add_f32("spatial_head.0.weight", &[sh, d], 0.01);
    s.add_f32("spatial_head.0.bias", &[sh], 0.0);
    s.add_f32("residual_projection.weight", &[768, sh], 0.01);
    s.add_f32("residual_projection.bias", &[768], 0.0);
    let bp = "backbone.blocks.0.";
    s.add_f32(&format!("{bp}attention_norm.weight"), &[d], 1.0);
    s.add_f32(&format!("{bp}feed_forward_norm.weight"), &[d], 1.0);
    for (stem, rows, cols, bias) in [
        ("attention.query", d, d, true),
        ("attention.key", kv, d, true),
        ("attention.value", kv, d, true),
        ("attention.condition_key", kv, d, true),
        ("attention.condition_value", kv, d, true),
        ("attention.output", d, d, true),
        ("feed_forward.gate_up_proj", 2 * hd, d, false),
        ("feed_forward.down", d, hd, false),
    ] {
        s.add_f32(&format!("{bp}{stem}.weight"), &[rows, cols], 0.01);
        if bias {
            s.add_f32(&format!("{bp}{stem}.bias"), &[rows], 0.0);
        }
    }
    s.add_f32(&format!("{bp}attention.key_norm.weight"), &[64], 1.0);
    s.add_f32(&format!("{bp}attention.value_norm.weight"), &[64], 1.0);
    s
}

#[test]
fn tensor_helpers_decode_float_int8_and_scales() {
    let mut s = Synth::new();
    s.add_raw("bf16", "BF16", &[2], vec![0x80, 0x3f, 0xc1, 0x7f]);
    s.add_raw(
        "f32",
        "F32",
        &[3],
        [1.0f32, -2.0, 1.00390625]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    // F16 1.5 = 0x3e00
    s.add_raw("f16", "F16", &[1], vec![0x00, 0x3e]);
    s.add_raw("i8", "I8", &[3], vec![0xff, 0x00, 0x7f]);
    s.add_raw("i32", "I32", &[1], vec![0, 0, 0, 0]);
    s.add_f32("scale_scalar", &[1], 0.25);
    s.add_f32("scale_rows", &[3], 0.0);
    // overwrite scale_rows with distinct values
    let raw: Vec<u8> = [0.5f32, 1.0, 2.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    s.tensors.retain(|t| t.0 != "scale_rows");
    s.add_raw("scale_rows", "F32", &[3], raw);
    s.add_f32("scale_bad", &[2], 1.0);
    let p = temp_path("helpers.safetensors");
    s.write(&p.0);
    let st = MappedSafeTensors::open(&p.0).unwrap();

    assert_eq!(read_bf16_u16(&st, "bf16").unwrap(), vec![0x3f80, 0x7fc1]);
    // 1.0 -> 0x3f80, -2.0 -> 0xc000, exact midpoint rounds to even 0x3f80.
    assert_eq!(
        read_bf16_u16(&st, "f32").unwrap(),
        vec![0x3f80, 0xc000, 0x3f80]
    );
    assert_eq!(read_bf16_u16(&st, "f16").unwrap(), vec![0x3fc0]);
    assert!(read_bf16_u16(&st, "i32").is_err());
    assert!(read_bf16_u16(&st, "missing").is_err());

    assert_eq!(read_f32(&st, "f32").unwrap(), vec![1.0, -2.0, 1.00390625]);
    assert_eq!(read_i8_bytes(&st, "i8").unwrap(), &[0xff, 0x00, 0x7f]);
    assert!(read_i8_bytes(&st, "f32").is_err());
    assert!(read_scale_rows(&st, "scale_scalar", 3).unwrap() == vec![0.25; 3]);
    assert_eq!(
        read_scale_rows(&st, "scale_rows", 3).unwrap(),
        vec![0.5, 1.0, 2.0]
    );
    assert!(read_scale_rows(&st, "scale_bad", 3).is_err());

    assert_eq!(
        concat_bf16_rows(&[&[1u16, 2], &[3], &[4, 5, 6]]),
        vec![1, 2, 3, 4, 5, 6]
    );
    assert!(concat_bf16_rows(&[]).is_empty());
}

#[test]
fn prepare_validates_scale_quant_vae_and_budget_before_inference() {
    for scale in [2i32, 4] {
        for format in [WeightFormat::Int8, WeightFormat::Bf16] {
            let dit = temp_path("dit.safetensors");
            let vae = temp_path("vae.safetensors");
            tiny_arch(scale, format).write(&dit.0);
            tiny_flash(scale).write(&vae.0);
            let opts = parse_upscaler_spec("relayvsr").unwrap();
            let prep = prepare(&dit.0, &vae.0, &opts, 32, 32, 3, 7, None).unwrap();
            assert_eq!(prep.arch.upscale_factor, scale);
            assert_eq!(prep.flash.upscale_factor, scale);
            assert_eq!(prep.out_h, 32 * scale as usize);
            assert_eq!(prep.out_w, 32 * scale as usize);
            assert_eq!(prep.keyframes().unwrap(), vec![0, 2]);
            let expect_fmt = match (format, &opts.quant) {
                (_, QuantRequest::Bf16) => (WeightFormat::Bf16, false),
                (WeightFormat::Int8, QuantRequest::Auto) => (WeightFormat::Int8, false),
                (WeightFormat::Bf16, QuantRequest::Auto) => (WeightFormat::Int8, true),
                (_, QuantRequest::Int8) => (WeightFormat::Int8, format == WeightFormat::Bf16),
            };
            assert_eq!((prep.fmt, prep.on_the_fly), expect_fmt);
            // Exact minimum budget is accepted, one byte less is rejected.
            let min_plan = plan_memory(
                &prep.arch,
                &prep.flash,
                prep.fmt,
                32,
                32,
                3,
                15,
                512,
                1024,
                512,
            )
            .unwrap();
            let min_peak = min_plan.peak_bytes;
            let at_min = prepare(&dit.0, &vae.0, &opts, 32, 32, 3, 7, Some(min_peak)).unwrap();
            assert_eq!(at_min.plan.peak_bytes, min_plan.peak_bytes);
            let err = prepare(&dit.0, &vae.0, &opts, 32, 32, 3, 7, Some(min_peak - 1)).unwrap_err();
            assert!(err.contains("insufficient VRAM budget"), "{err}");

            if format == WeightFormat::Bf16 {
                let bf_opts = parse_upscaler_spec("relayvsr:quant=bf16").unwrap();
                let p = prepare(&dit.0, &vae.0, &bf_opts, 32, 32, 3, 7, None).unwrap();
                assert_eq!((p.fmt, p.on_the_fly), (WeightFormat::Bf16, false));
            } else {
                let bf_opts = parse_upscaler_spec("relayvsr:quant=bf16").unwrap();
                assert!(prepare(&dit.0, &vae.0, &bf_opts, 32, 32, 3, 7, None).is_err());
            }

            // Requested scale that contradicts the checkpoint.
            let wrong = parse_upscaler_spec(if scale == 2 {
                "relayvsr:x4"
            } else {
                "relayvsr:x2"
            })
            .unwrap();
            let err = prepare(&dit.0, &vae.0, &wrong, 32, 32, 3, 7, None).unwrap_err();
            assert!(err.to_lowercase().contains("scale"), "{err}");
        }
    }

    let dit = temp_path("dit2.safetensors");
    let vae = temp_path("vae2.safetensors");
    tiny_arch(2, WeightFormat::Bf16).write(&dit.0);
    tiny_flash(2).write(&vae.0);
    let opts = parse_upscaler_spec("relayvsr").unwrap();
    // Zero/oversized shapes are rejected before touching any device memory.
    for (h, w, frames) in [(0, 32, 1), (32, 0, 1), (32, 32, 0), (1 << 21, 32, 1)] {
        assert!(prepare(&dit.0, &vae.0, &opts, h, w, frames, 1, None).is_err());
    }
    // Missing or malformed Flash VAE checkpoint.
    assert!(prepare(
        &dit.0,
        &vae.0.with_extension("nope"),
        &opts,
        32,
        32,
        3,
        1,
        None
    )
    .is_err());
    let bad_vae = tiny_flash(2);
    let mut bad = Synth::new();
    bad.tensors = bad_vae.tensors;
    bad.metadata = None;
    let bad_path = temp_path("bad_vae.safetensors");
    bad.write(&bad_path.0);
    assert!(prepare(&dit.0, &bad_path.0, &opts, 32, 32, 3, 1, None).is_err());
    // Wrong-scale Flash VAE is rejected even when the DiT matches.
    let other_vae = temp_path("vae4.safetensors");
    tiny_flash(4).write(&other_vae.0);
    assert!(prepare(&dit.0, &other_vae.0, &opts, 32, 32, 3, 1, None).is_err());
    // Random safetensors is not accepted as a RelayVSR checkpoint.
    let junk = temp_path("junk.safetensors");
    let mut j = Synth::new();
    j.add_f32("foo", &[4], 1.0);
    j.write(&junk.0);
    assert!(prepare(&junk.0, &vae.0, &opts, 32, 32, 3, 1, None).is_err());
    // Unsupported interval is rejected host-side.
    let bad_opts = RelayOptions {
        interval: 0,
        ..opts.clone()
    };
    assert!(prepare(&dit.0, &vae.0, &bad_opts, 32, 32, 3, 1, None).is_err());
}

#[test]
fn prepare_accepts_real_relayvsr_checkpoint_tensor_layouts() {
    let d = 256usize;
    let mut dit = tiny_arch(2, WeightFormat::Int8);
    dit.tensors.retain(|t| t.0 != "head.modulation");
    dit.add_raw("head.modulation", "BF16", &[1, 2, d], vec![0u8; 2 * d * 2]);
    dit.tensors.retain(|t| t.0 != "blocks.0.modulation");
    dit.add_raw(
        "blocks.0.modulation",
        "BF16",
        &[1, 6, d],
        vec![0u8; 6 * d * 2],
    );
    let dit_path = temp_path("real_layout_dit.safetensors");
    dit.write(&dit_path.0);

    let fd = 128usize;
    let mut vae = tiny_flash(2);
    vae.tensors.retain(|t| t.0 != "lr_encoder.layers.6.weight");
    vae.add_raw(
        "lr_encoder.layers.6.weight",
        "F32",
        &[fd, 128, 1, 1],
        vec![0u8; fd * 128 * 4],
    );
    for name in ["video_type_embedding", "condition_type_embedding"] {
        vae.tensors.retain(|t| t.0 != name);
        vae.add_raw(name, "F32", &[1, 1, fd], vec![0u8; fd * 4]);
    }
    let vae_path = temp_path("real_layout_vae.safetensors");
    vae.write(&vae_path.0);

    let opts = parse_upscaler_spec("relayvsr").unwrap();
    let prep = prepare(&dit_path.0, &vae_path.0, &opts, 32, 32, 3, 7, None).unwrap();
    assert_eq!(prep.arch.prefix, "");
    assert_eq!(prep.arch.dim, d as i32);
    assert_eq!(prep.arch.depth, 1);
    assert_eq!(prep.arch.weight_format, WeightFormat::Int8);
    assert_eq!(prep.flash.dim, fd as i32);
    assert_eq!(prep.flash.upscale_factor, 2);
}

#[test]
fn prepare_non_square_keeps_height_width_and_output_geometry() {
    let dit = temp_path("dit_ns.safetensors");
    let vae = temp_path("vae_ns.safetensors");
    tiny_arch(2, WeightFormat::Bf16).write(&dit.0);
    tiny_flash(2).write(&vae.0);
    let opts = parse_upscaler_spec("relayvsr").unwrap();
    // Landscape h=48, w=64: height is the first dimension, never transposed.
    let land = prepare(&dit.0, &vae.0, &opts, 48, 64, 3, 7, None).unwrap();
    assert_eq!((land.h_in, land.w_in), (48, 64));
    assert_eq!((land.out_h, land.out_w), (96, 128));
    assert_eq!((land.plan.h_lat, land.plan.w_lat), (6, 8));
    assert_eq!((land.plan.hp, land.plan.wp), (3, 4));
    assert_eq!(land.plan.dit_im2col_rows, 24);
    assert_eq!(land.plan.flash_im2col_rows, 192);
    // Portrait h=64, w=48 swaps the latent grid, not the output aspect.
    let port = prepare(&dit.0, &vae.0, &opts, 64, 48, 3, 7, None).unwrap();
    assert_eq!((port.h_in, port.w_in), (64, 48));
    assert_eq!((port.out_h, port.out_w), (128, 96));
    assert_eq!((port.plan.h_lat, port.plan.w_lat), (8, 6));
    assert_eq!((port.plan.hp, port.plan.wp), (4, 3));
    assert_eq!(port.plan.dit_im2col_rows, 24);
    assert_eq!(port.plan.flash_im2col_rows, 192);
    assert_eq!(port.keyframes().unwrap(), vec![0, 2]);
}

#[test]
fn prepare_single_frame_still_image_geometry_schedule_and_budget() {
    for scale in [2i32, 4] {
        let dit = temp_path("img_dit.safetensors");
        let vae = temp_path("img_vae.safetensors");
        tiny_arch(scale, WeightFormat::Bf16).write(&dit.0);
        tiny_flash(scale).write(&vae.0);
        let opts = parse_upscaler_spec("relayvsr").unwrap();
        // Odd, non-16-multiple still image: exact x2/x4 output without video even mask.
        let (h_in, w_in) = (13usize, 17usize);
        let prep = prepare(&dit.0, &vae.0, &opts, h_in, w_in, 1, 7, None).unwrap();
        assert_eq!(prep.frames, 1);
        assert_eq!((prep.h_in, prep.w_in), (h_in, w_in));
        assert_eq!(prep.keyframes().unwrap(), vec![0]);
        assert_eq!(prep.plan.keyframes, 1);
        assert_eq!(prep.plan.chunk_frames, 1);
        assert!(!prep.plan.multi_chunk);
        let (want_w, want_h) = still_image_output_size(17, 13, scale).unwrap();
        assert_eq!((prep.out_w, prep.out_h), (want_w as usize, want_h as usize));
        let (want_hl, want_wl) = relay_latent_size(h_in, w_in, prep.arch.latent_stride).unwrap();
        assert_eq!((prep.plan.h_lat, prep.plan.w_lat), (want_hl, want_wl));
        let sched = still_image_schedule(h_in, w_in, 15, prep.arch.latent_stride).unwrap();
        assert_eq!(sched.keyframes, vec![0]);
        assert_eq!(sched.windows.len(), 1);
        assert_eq!(sched.windows[0].emitted_frames(), 1);
        assert_eq!((sched.h_lat, sched.w_lat), (want_hl, want_wl));

        // Interval is irrelevant for one frame but must still be valid.
        let interval7 = parse_upscaler_spec("relayvsr:interval=7").unwrap();
        let p7 = prepare(&dit.0, &vae.0, &interval7, h_in, w_in, 1, 7, None).unwrap();
        assert_eq!(p7.keyframes().unwrap(), vec![0]);
        assert_eq!(p7.plan.keyframes, 1);

        // The one-frame plan goes through --vram-budget checks unchanged.
        let err = prepare(&dit.0, &vae.0, &opts, h_in, w_in, 1, 7, Some(1 << 20)).unwrap_err();
        assert!(err.contains("insufficient VRAM budget"), "{err}");
        let min = prep.plan.peak_bytes;
        let at_min = prepare(&dit.0, &vae.0, &opts, h_in, w_in, 1, 7, Some(min)).unwrap();
        assert!(at_min.plan.peak_bytes <= min);
    }
}
