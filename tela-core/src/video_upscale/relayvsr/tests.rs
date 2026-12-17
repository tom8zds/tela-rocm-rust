use super::*;
use crate::safetensors::Dtype;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_ID: AtomicU64 = AtomicU64::new(0);

struct TempFile(PathBuf);
impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
        let _ = std::fs::remove_dir_all(self.0.parent().unwrap_or(&self.0));
    }
}

fn temp_path(name: &str) -> TempFile {
    let id = TEST_ID.fetch_add(1, Ordering::Relaxed);
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("target")
        .join("relayvsr-test-tmp");
    std::fs::create_dir_all(&dir).unwrap();
    let unique = dir.join(format!("{}-{}", std::process::id(), id));
    std::fs::create_dir_all(&unique).unwrap();
    let p = unique.join(name);
    TempFile(p)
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
    fn add_bf16(&mut self, name: &str, shape: &[usize], v: u16) {
        let n: usize = shape.iter().product();
        let mut data = Vec::with_capacity(n * 2);
        for _ in 0..n {
            data.extend_from_slice(&v.to_le_bytes());
        }
        self.add_raw(name, "BF16", shape, data);
    }
    fn add_i8(&mut self, name: &str, shape: &[usize], n: usize, shape_vec: Vec<usize>, v: i8) {
        self.add_raw(
            name,
            "I8",
            shape,
            vec![v as u8; shape_vec.into_iter().product::<usize>() * n / n.max(1)],
        );
    }
    fn add_i8_filled(&mut self, name: &str, shape: &[usize], v: i8) {
        let n: usize = shape.iter().product();
        self.add_raw(name, "I8", shape, vec![v as u8; n]);
    }
    fn add_u8(&mut self, name: &str, shape: &[usize], data: &[u8]) {
        self.add_raw(name, "U8", shape, data.to_vec());
    }
    fn remove(&mut self, name: &str) {
        self.tensors.retain(|t| t.0 != name);
    }
    fn shape_mut(&mut self, name: &str, shape: &[usize]) {
        if let Some(t) = self.tensors.iter_mut().find(|t| t.0 == name) {
            t.2 = shape.to_vec();
        }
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

    fn write(&self, path: &std::path::Path) {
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
    let pfx = "";
    s.add_f32(
        &format!("{pfx}positive_conditioning"),
        &[text_len, text_dim],
        0.1,
    );
    s.add_f32(
        &format!("{pfx}lq_proj_in.conv1.weight"),
        &[lq1, c_in, 1, 1],
        0.01,
    );
    s.add_f32(&format!("{pfx}lq_proj_in.conv1.bias"), &[lq1], 0.0);
    s.add_f32(&format!("{pfx}lq_proj_in.norm1.weight"), &[lq1], 1.0);
    s.add_f32(
        &format!("{pfx}lq_proj_in.conv2.weight"),
        &[lq2, lq1, 3, 3],
        0.01,
    );
    s.add_f32(&format!("{pfx}lq_proj_in.conv2.bias"), &[lq2], 0.0);
    s.add_f32(&format!("{pfx}lq_proj_in.norm2.weight"), &[lq2], 1.0);
    s.add_f32(&format!("{pfx}lq_proj_in.linear.weight"), &[d, lq2], 0.01);
    s.add_f32(&format!("{pfx}lq_proj_in.linear.bias"), &[d], 0.0);
    s.add_f32(
        &format!("{pfx}patch_embedding.weight"),
        &[d, 48, 1, 2, 2],
        0.01,
    );
    s.add_f32(&format!("{pfx}patch_embedding.bias"), &[d], 0.0);
    s.add_f32(
        &format!("{pfx}text_embedding.0.weight"),
        &[d, text_dim],
        0.01,
    );
    s.add_f32(&format!("{pfx}text_embedding.0.bias"), &[d], 0.0);
    s.add_f32(&format!("{pfx}text_embedding.2.weight"), &[d, d], 0.01);
    s.add_f32(&format!("{pfx}text_embedding.2.bias"), &[d], 0.0);
    s.add_f32(&format!("{pfx}time_embedding.0.weight"), &[d, freq], 0.01);
    s.add_f32(&format!("{pfx}time_embedding.0.bias"), &[d], 0.0);
    s.add_f32(&format!("{pfx}time_embedding.2.weight"), &[d, d], 0.01);
    s.add_f32(&format!("{pfx}time_embedding.2.bias"), &[d], 0.0);
    s.add_f32(&format!("{pfx}time_projection.1.weight"), &[6 * d, d], 0.01);
    s.add_f32(&format!("{pfx}time_projection.1.bias"), &[6 * d], 0.0);
    s.add_f32(&format!("{pfx}head.modulation"), &[2 * d], 0.0);
    s.add_f32(&format!("{pfx}head.head.weight"), &[4 * 48, d], 0.01);
    s.add_f32(&format!("{pfx}head.head.bias"), &[4 * 48], 0.0);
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

fn duplicate_arch_block(s: &mut Synth, from: usize, to: usize) {
    let src = format!("blocks.{from}.");
    let dst = format!("blocks.{to}.");
    let copies: Vec<_> = s
        .tensors
        .iter()
        .filter_map(|(name, dtype, shape, data)| {
            name.strip_prefix(&src).map(|rest| {
                (
                    format!("{dst}{rest}"),
                    dtype.clone(),
                    shape.clone(),
                    data.clone(),
                )
            })
        })
        .collect();
    for (name, dtype, shape, data) in copies {
        s.add_raw(&name, &dtype, &shape, data);
    }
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
fn probe_valid_tiny_checkpoints_all_prefixes_and_scales() {
    for scale in [2, 4] {
        for fmt in [WeightFormat::Int8, WeightFormat::Bf16] {
            let s = tiny_arch(scale, fmt);
            let p = temp_path("dit.safetensors");
            s.write(&p.0);
            let st = crate::MappedSafeTensors::open(&p.0).unwrap();
            let arch = probe_arch(&st).unwrap().unwrap();
            assert_eq!(arch.upscale_factor, scale);
            assert_eq!(arch.latent_stride, 16 / scale);
            assert_eq!(arch.dim, 256);
            assert_eq!(arch.heads, 2);
            assert_eq!(arch.depth, 1);
            assert_eq!(arch.weight_format, fmt);
            let flash = tiny_flash(scale);
            let fp = temp_path("vae.safetensors");
            flash.write(&fp.0);
            let fst = crate::MappedSafeTensors::open(&fp.0).unwrap();
            let cfg = probe_flash_config(&fst, scale).unwrap();
            assert_eq!(cfg.upscale_factor, scale);
            assert_eq!(cfg.latent_stride, 16 / scale);
            assert_eq!(cfg.cond_win_h, 16);
            assert_eq!(cfg.vid_win_w, 8);
        }
    }
    // prefixed checkpoint
    let mut s = Synth::new();
    s.tensors = tiny_arch(2, WeightFormat::Bf16)
        .tensors
        .into_iter()
        .map(|(n, d, sh, data)| (format!("model.diffusion_model.{n}"), d, sh, data))
        .collect();
    let p = temp_path("prefixed.safetensors");
    s.write(&p.0);
    let st = crate::MappedSafeTensors::open(&p.0).unwrap();
    let arch = probe_arch(&st).unwrap().unwrap();
    assert_eq!(arch.prefix, "model.diffusion_model.");
    assert_eq!(arch.dim, 256);
}

#[test]
fn probe_rejects_malformed_dit_tensors() {
    let mut s = tiny_arch(2, WeightFormat::Int8);
    s.remove("blocks.0.norm3.bias");
    let p = temp_path("missing.safetensors");
    s.write(&p.0);
    let st = crate::MappedSafeTensors::open(&p.0).unwrap();
    assert!(probe_arch(&st).is_err());

    let mut s = tiny_arch(2, WeightFormat::Int8);
    s.shape_mut("blocks.0.ffn.0.weight", &[128, 256]);
    let p = temp_path("shape.safetensors");
    s.write(&p.0);
    let st = crate::MappedSafeTensors::open(&p.0).unwrap();
    assert!(probe_arch(&st).is_err());

    let mut s = tiny_arch(2, WeightFormat::Int8);
    s.remove("blocks.0.self_attn.q.comfy_quant");
    let p = temp_path("cq.safetensors");
    s.write(&p.0);
    let st = crate::MappedSafeTensors::open(&p.0).unwrap();
    assert!(probe_arch(&st).is_err());

    let mut s = tiny_arch(2, WeightFormat::Int8);
    let bad = br#"{"format":"int8_tensorwise","convrot":false,"convrot_groupsize":256}"#;
    s.remove("blocks.0.self_attn.k.comfy_quant");
    s.add_u8("blocks.0.self_attn.k.comfy_quant", &[bad.len()], bad);
    let p = temp_path("cq2.safetensors");
    s.write(&p.0);
    let st = crate::MappedSafeTensors::open(&p.0).unwrap();
    assert!(probe_arch(&st).is_err());

    let mut s = tiny_arch(2, WeightFormat::Int8);
    let bad = br#"{"format":"asym_w4a8_int8","convrot":true,"convrot_groupsize":256}"#;
    s.remove("blocks.0.self_attn.v.comfy_quant");
    s.add_u8("blocks.0.self_attn.v.comfy_quant", &[bad.len()], bad);
    let p = temp_path("cq3.safetensors");
    s.write(&p.0);
    let st = crate::MappedSafeTensors::open(&p.0).unwrap();
    assert!(probe_arch(&st).is_err());

    let mut s = tiny_arch(2, WeightFormat::Int8);
    s.remove("blocks.0.ffn.2.weight_scale");
    let p = temp_path("scale.safetensors");
    s.write(&p.0);
    let st = crate::MappedSafeTensors::open(&p.0).unwrap();
    assert!(probe_arch(&st).is_err());

    let mut s = tiny_arch(2, WeightFormat::Int8);
    s.remove("blocks.0.ffn.2.weight_scale");
    s.add_f32("blocks.0.ffn.2.weight_scale", &[1], -1.0);
    let p = temp_path("scale2.safetensors");
    s.write(&p.0);
    let st = crate::MappedSafeTensors::open(&p.0).unwrap();
    assert!(probe_arch(&st).is_err());

    // Unsupported scale x1 and x8
    for bad_scale in [1, 8] {
        let s = tiny_arch(bad_scale, WeightFormat::Bf16);
        let p = temp_path("scale3.safetensors");
        s.write(&p.0);
        let st = crate::MappedSafeTensors::open(&p.0).unwrap();
        let err = probe_arch(&st).unwrap_err().to_string();
        assert!(err.contains(&format!("x{bad_scale}")), "{err}");
    }

    // Wrong block dtype I32
    let mut s = tiny_arch(2, WeightFormat::Bf16);
    s.add_raw(
        "blocks.0.self_attn.q.weight",
        "I32",
        &[256, 256],
        vec![0u8; 256 * 256 * 4],
    );
    let p = temp_path("dtype.safetensors");
    s.write(&p.0);
    let st = crate::MappedSafeTensors::open(&p.0).unwrap();
    assert!(probe_arch(&st).is_err());
}

#[test]
fn probe_rejects_malformed_flash_metadata_and_tensors() {
    let s = tiny_flash(2);
    let p = temp_path("vae_ok.safetensors");
    s.write(&p.0);
    let st = crate::MappedSafeTensors::open(&p.0).unwrap();
    assert!(probe_flash_config(&st, 4).is_err());

    let mut s = tiny_flash(2);
    s.metadata = None;
    let p = temp_path("vae_nometa.safetensors");
    s.write(&p.0);
    let st = crate::MappedSafeTensors::open(&p.0).unwrap();
    assert!(probe_flash_config(&st, 2).is_err());

    let mut s = tiny_flash(2);
    s.metadata = Some(json!({"config": "{not json"}));
    let p = temp_path("vae_badjson.safetensors");
    s.write(&p.0);
    let st = crate::MappedSafeTensors::open(&p.0).unwrap();
    assert!(probe_flash_config(&st, 2).is_err());

    let mut s = tiny_flash(2);
    s.metadata = Some(
        json!({"config": "{\"upscale_factor\": 2, \"spatial_attention\": {\"video_window_size\": [8]}}"}),
    );
    let p = temp_path("vae_badwin.safetensors");
    s.write(&p.0);
    let st = crate::MappedSafeTensors::open(&p.0).unwrap();
    assert!(probe_flash_config(&st, 2).is_err());

    let mut s = tiny_flash(2);
    s.remove("backbone.blocks.0.feed_forward.down.weight");
    let p = temp_path("vae_missing.safetensors");
    s.write(&p.0);
    let st = crate::MappedSafeTensors::open(&p.0).unwrap();
    assert!(probe_flash_config(&st, 2).is_err());

    let mut s = tiny_flash(2);
    s.shape_mut("spatial_head.0.weight", &[8, 128]);
    let p = temp_path("vae_shape.safetensors");
    s.write(&p.0);
    let st = crate::MappedSafeTensors::open(&p.0).unwrap();
    assert!(probe_flash_config(&st, 2).is_err());

    let mut s = tiny_flash(2);
    s.add_raw(
        "residual_projection.weight",
        "I8",
        &[768, 16],
        vec![0u8; 768 * 16],
    );
    let p = temp_path("vae_dtype.safetensors");
    s.write(&p.0);
    let st = crate::MappedSafeTensors::open(&p.0).unwrap();
    assert!(probe_flash_config(&st, 2).is_err());
}

#[test]
fn probe_accepts_real_dit_and_flash_flat_equivalent_shapes() {
    let d = 256usize;
    for fmt in [WeightFormat::Int8, WeightFormat::Bf16] {
        let mut s = tiny_arch(2, fmt);
        duplicate_arch_block(&mut s, 0, 1);
        for (name, shape) in [
            ("head.modulation".to_string(), vec![1, 2, d]),
            ("blocks.0.modulation".to_string(), vec![1, 6, d]),
            ("blocks.1.modulation".to_string(), vec![1, 6, d]),
        ] {
            s.remove(&name);
            s.add_bf16(&name, &shape, 0);
        }
        let p = temp_path("real_layout_dit.safetensors");
        s.write(&p.0);
        let st = crate::MappedSafeTensors::open(&p.0).unwrap();
        let arch = probe_arch(&st).unwrap().unwrap();
        // Real checkpoints use the top-level (empty) prefix.
        assert_eq!(arch.prefix, "");
        assert_eq!(arch.dim, d as i32);
        assert_eq!(arch.depth, 2);
        assert_eq!(arch.weight_format, fmt);
    }

    // Flash VAE: [1,1,d] type embeddings and a 1x1 conv stored as 4D lr_encoder.layers.6.weight.
    let fd = 128usize;
    let mut f = tiny_flash(2);
    f.remove("lr_encoder.layers.6.weight");
    f.add_f32("lr_encoder.layers.6.weight", &[fd, 128, 1, 1], 0.01);
    for name in ["video_type_embedding", "condition_type_embedding"] {
        f.remove(name);
        f.add_f32(name, &[1, 1, fd], 0.0);
    }
    let fp = temp_path("real_layout_vae.safetensors");
    f.write(&fp.0);
    let fst = crate::MappedSafeTensors::open(&fp.0).unwrap();
    let cfg = probe_flash_config(&fst, 2).unwrap();
    assert_eq!(cfg.upscale_factor, 2);
    assert_eq!(cfg.dim, fd as i32);
    assert_eq!(cfg.depth, 1);
}

#[test]
fn probe_rejects_real_dit_layout_equivalence_violations() {
    let d = 256usize;
    let base = || {
        let mut s = tiny_arch(2, WeightFormat::Int8);
        s.remove("head.modulation");
        s.remove("blocks.0.modulation");
        s.add_bf16("head.modulation", &[1, 2, d], 0);
        s.add_bf16("blocks.0.modulation", &[1, 6, d], 0);
        s
    };
    let probe_err = |s: Synth, file: &str| {
        let p = temp_path(file);
        s.write(&p.0);
        let st = crate::MappedSafeTensors::open(&p.0).unwrap();
        probe_arch(&st).unwrap_err().to_string()
    };

    // numel mismatch
    let mut s = base();
    s.remove("head.modulation");
    s.add_bf16("head.modulation", &[1, 2, d + 1], 0);
    assert!(probe_err(s, "dit_head_numel.safetensors").contains("head.modulation"));

    let mut s = base();
    s.remove("blocks.0.modulation");
    s.add_bf16("blocks.0.modulation", &[1, 6, d - 1], 0);
    assert!(probe_err(s, "dit_block_numel.safetensors").contains("blocks.0.modulation"));

    // wrong dtype (I32 with consistent element count)
    let mut s = base();
    s.remove("head.modulation");
    s.add_raw("head.modulation", "I32", &[1, 2, d], vec![0u8; 2 * d * 4]);
    assert!(probe_err(s, "dit_head_dtype.safetensors").contains("dtype"));

    // transposed/permuted layouts with the same numel must still be rejected
    let mut s = base();
    s.remove("head.modulation");
    s.add_bf16("head.modulation", &[d, 2], 0);
    assert!(probe_err(s, "dit_head_transposed.safetensors").contains("head.modulation"));

    let mut s = base();
    s.remove("blocks.0.modulation");
    s.add_bf16("blocks.0.modulation", &[2, 3, d], 0);
    assert!(probe_err(s, "dit_block_permuted.safetensors").contains("blocks.0.modulation"));

    // 2D linear weights stay strict: a leading-singleton reshape is not accepted
    let mut s = base();
    s.remove("blocks.0.self_attn.q.weight");
    s.add_raw(
        "blocks.0.self_attn.q.weight",
        "I8",
        &[1, d, d],
        vec![1u8; d * d],
    );
    assert!(probe_err(s, "dit_linear_3d.safetensors").contains("self_attn.q.weight"));

    // ConvRot weight_scale shape and numeric checks remain strict
    let mut s = base();
    s.remove("blocks.0.ffn.0.weight_scale");
    s.add_f32("blocks.0.ffn.0.weight_scale", &[2, d], 0.5);
    assert!(probe_err(s, "dit_scale_shape.safetensors").contains("weight_scale"));

    let mut s = base();
    s.remove("blocks.0.ffn.0.weight_scale");
    s.add_raw(
        "blocks.0.ffn.0.weight_scale",
        "F32",
        &[1],
        f32::NAN.to_le_bytes().to_vec(),
    );
    assert!(probe_err(s, "dit_scale_nan.safetensors").contains("weight_scale"));
}

#[test]
fn probe_rejects_real_flash_layout_equivalence_violations() {
    let fd = 128usize;
    let base = || {
        let mut f = tiny_flash(2);
        f.remove("lr_encoder.layers.6.weight");
        f.add_f32("lr_encoder.layers.6.weight", &[fd, 128, 1, 1], 0.01);
        for name in ["video_type_embedding", "condition_type_embedding"] {
            f.remove(name);
            f.add_f32(name, &[1, 1, fd], 0.0);
        }
        f
    };
    let probe_err = |s: Synth, file: &str| {
        let p = temp_path(file);
        s.write(&p.0);
        let st = crate::MappedSafeTensors::open(&p.0).unwrap();
        probe_flash_config(&st, 2).unwrap_err().to_string()
    };

    // type embedding: numel mismatch / trailing-singleton layout / wrong dtype
    let mut f = base();
    f.remove("video_type_embedding");
    f.add_f32("video_type_embedding", &[1, 1, fd + 1], 0.0);
    assert!(probe_err(f, "vae_embed_numel.safetensors").contains("video_type_embedding"));

    let mut f = base();
    f.remove("condition_type_embedding");
    f.add_f32("condition_type_embedding", &[fd, 1], 0.0);
    assert!(probe_err(f, "vae_embed_layout.safetensors").contains("condition_type_embedding"));

    let mut f = base();
    f.remove("video_type_embedding");
    f.add_raw(
        "video_type_embedding",
        "I32",
        &[1, 1, fd],
        vec![0u8; fd * 4],
    );
    assert!(probe_err(f, "vae_embed_dtype.safetensors").contains("dtype"));

    // lr6: 4D non-1x1 kernel, wrong numel, transposed-ish same-numel shape, wrong dtype
    let mut f = base();
    f.remove("lr_encoder.layers.6.weight");
    f.add_f32("lr_encoder.layers.6.weight", &[fd, 128, 3, 1], 0.01);
    assert!(probe_err(f, "vae_lr6_kernel.safetensors").contains("lr_encoder.layers.6.weight"));

    let mut f = base();
    f.remove("lr_encoder.layers.6.weight");
    f.add_f32("lr_encoder.layers.6.weight", &[fd, 64, 1, 1], 0.01);
    assert!(probe_err(f, "vae_lr6_numel.safetensors").contains("lr_encoder.layers.6.weight"));

    let mut f = base();
    f.remove("lr_encoder.layers.6.weight");
    f.add_f32("lr_encoder.layers.6.weight", &[256, 64], 0.01);
    assert!(probe_err(f, "vae_lr6_permuted.safetensors").contains("lr_encoder.layers.6.weight"));

    let mut f = base();
    f.remove("lr_encoder.layers.6.weight");
    f.add_raw(
        "lr_encoder.layers.6.weight",
        "I32",
        &[fd, 128, 1, 1],
        vec![0u8; fd * 128 * 4],
    );
    assert!(probe_err(f, "vae_lr6_dtype.safetensors").contains("lr_encoder.layers.6.weight"));
}

#[test]
fn upscaler_spec_parsing_and_validation() {
    let o = parse_upscaler_spec(
        "relayvsr:x2:detail=0.5:interval=7:seed=42:quant=bf16:vae=custom.safetensors",
    )
    .unwrap();
    assert_eq!(o.scale, Some(2));
    assert!((o.detail - 0.5).abs() < 1e-6);
    assert_eq!(o.interval, 7);
    assert_eq!(o.seed, Some(42));
    assert_eq!(o.quant, QuantRequest::Bf16);
    assert_eq!(o.vae.as_deref(), Some("custom.safetensors"));
    let o = parse_upscaler_spec("relayvsr-x4").unwrap();
    assert_eq!(o.scale, Some(4));
    let o = parse_upscaler_spec("relayvsr").unwrap();
    assert_eq!(o.scale, None);
    assert!((o.detail - 1.0).abs() < 1e-6);
    for bad in [
        "relayvsr:x1",
        "relayvsr:x8",
        "relayvsr:x2:x4",
        "relayvsr:detail=1.5",
        "relayvsr:detail=nan",
        "relayvsr:interval=0",
        "relayvsr:seed=-1",
        "relayvsr:quant=int4",
        "relayvsr:foo=1",
        "relayvsr:",
        "seedvr2",
        "",
    ] {
        assert!(
            parse_upscaler_spec(bad).is_err(),
            "expected rejection: {bad}"
        );
    }
    let arch = ArchConfig {
        dim: 256,
        ffn_dim: 256,
        weight_format: WeightFormat::Bf16,
        ..ArchConfig::default()
    };
    let (fmt, otf) =
        resolve_weight_format(&arch, &parse_upscaler_spec("relayvsr").unwrap()).unwrap();
    assert_eq!((fmt, otf), (WeightFormat::Int8, true));
    let (fmt, otf) =
        resolve_weight_format(&arch, &parse_upscaler_spec("relayvsr:quant=bf16").unwrap()).unwrap();
    assert_eq!((fmt, otf), (WeightFormat::Bf16, false));
    let int8_arch = ArchConfig {
        weight_format: WeightFormat::Int8,
        ..arch.clone()
    };
    assert!(resolve_weight_format(
        &int8_arch,
        &parse_upscaler_spec("relayvsr:quant=bf16").unwrap()
    )
    .is_err());
    let bad_dim = ArchConfig { dim: 128, ..arch };
    assert!(resolve_weight_format(
        &bad_dim,
        &parse_upscaler_spec("relayvsr:quant=int8").unwrap()
    )
    .is_err());
    assert!(check_scale_match(&parse_upscaler_spec("relayvsr:x4").unwrap(), 2).is_err());
    assert!(check_scale_match(&parse_upscaler_spec("relayvsr:x2").unwrap(), 2).is_ok());
}

#[test]
fn schedules_cover_keyframes_latent_chunks_and_flash_windows() {
    assert_eq!(relay_keyframes(1, 15).unwrap(), vec![0]);
    assert_eq!(relay_keyframes(2, 15).unwrap(), vec![0, 1]);
    assert_eq!(relay_keyframes(16, 15).unwrap(), vec![0, 15]);
    assert_eq!(relay_keyframes(31, 15).unwrap(), vec![0, 15, 30]);
    assert_eq!(
        relay_keyframes(73, 15).unwrap(),
        vec![0, 15, 30, 45, 60, 72]
    );
    assert_eq!(relay_latent_size(736, 1312, 8).unwrap(), (92, 164));
    assert_eq!(relay_latent_size(736, 1312, 4).unwrap(), (184, 328));
    assert_eq!(relay_latent_size(720, 1280, 8).unwrap(), (90, 160));
    // hp*wp = 46*82 = 3772 -> chunk = 32768/3772 = 8
    assert_eq!(relay_chunk_size(6, 46, 82).unwrap(), 6);
    assert_eq!(relay_chunk_size(15, 46, 82).unwrap(), 15);
    assert_eq!(relay_chunk_size(16, 46, 82).unwrap(), 8);
    assert_eq!(relay_chunk_size(17, 46, 82).unwrap(), 8);
    // huge spatial tokens -> chunk clamps to 1
    assert_eq!(relay_chunk_size(10, 200, 200).unwrap(), 1);
    assert_eq!(relay_chunk_size(4, 200, 200).unwrap(), 4);
    assert!(relay_keyframes(0, 15).is_err());
    assert!(relay_keyframes(10, 0).is_err());

    let kf = relay_keyframes(73, 15).unwrap();
    let wins = flash_decode_windows(&kf).unwrap();
    assert_eq!(wins.len(), 5);
    assert_eq!(
        wins[0],
        FlashWindow {
            first: 0,
            last: 15,
            emit_first: true
        }
    );
    assert!(wins[0].should_emit(0) && wins[0].should_emit(15));
    assert_eq!(
        wins[1],
        FlashWindow {
            first: 15,
            last: 30,
            emit_first: false
        }
    );
    assert!(!wins[1].should_emit(15) && wins[1].should_emit(16) && wins[1].should_emit(30));
    let emitted: Vec<usize> = wins
        .iter()
        .flat_map(|w| {
            (w.first..=w.last)
                .filter(|&f| w.should_emit(f))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(emitted, (0..73).collect::<Vec<_>>());
    assert_eq!(
        wins.iter().map(FlashWindow::emitted_frames).sum::<usize>(),
        73
    );
    let one = flash_decode_windows(&relay_keyframes(1, 15).unwrap()).unwrap();
    assert_eq!(
        one,
        vec![FlashWindow {
            first: 0,
            last: 0,
            emit_first: true
        }]
    );
    let two = flash_decode_windows(&relay_keyframes(2, 15).unwrap()).unwrap();
    assert_eq!(two.len(), 1);
    assert_eq!(two[0].emitted_frames(), 2);
    assert!(flash_decode_windows(&[0, 0]).is_err());
}

#[test]
fn kv_cache_shift_and_temporal_overlap_stay_chronological() {
    // Simulate chunks of different sizes and verify cache holds the last <=3 frames.
    for chunk in [1usize, 2, 3, 4, 5, 8] {
        for total in [1usize, 2, 3, 5, 9, 17] {
            let num_chunks = total.div_ceil(chunk);
            let multi = num_chunks > 1;
            let mut cache: Vec<usize> = Vec::new();
            let mut cache_frames = 0usize;
            for (ci, start) in (0..total).step_by(chunk).enumerate() {
                let end = (start + chunk).min(total);
                let fc = end - start;
                let upd = kv_cache_update(start, fc, multi);
                assert_eq!(upd.past, start.min(3));
                assert_eq!(cache_frames, upd.past);
                if !multi {
                    continue;
                }
                // Attention temporal frames for each local t: global frame ids.
                for t in 0..fc {
                    let last = t + upd.past;
                    let p_begin = last.saturating_sub(3);
                    let p_end = last + 1;
                    for p in p_begin..p_end {
                        let g = if p < upd.past {
                            cache[p]
                        } else {
                            start + (p - upd.past)
                        };
                        assert!(
                            g <= start + t,
                            "temporal attention cannot see future frames"
                        );
                        assert!(start + t - g <= 3, "temporal window is 4 frames");
                    }
                    // Current frame must be the newest keyframe in its window.
                    assert_eq!(start + t, start + (last - upd.past));
                }
                // Shift cache and store new tail frames as the reference does.
                let mut new_cache = vec![0usize; 0];
                for k in 0..upd.keep_old {
                    new_cache.push(cache[upd.src0 + k]);
                }
                for k in 0..upd.store_new {
                    new_cache.push(start + upd.src_frame0 + k);
                }
                // dst_offset must equal keep_old; remaining trailing slots irrelevant
                assert_eq!(upd.dst_offset, upd.keep_old);
                let need = if ci + 1 < num_chunks { (end).min(3) } else { 0 };
                if ci + 1 < num_chunks {
                    assert_eq!(new_cache.len(), need, "cache frames after chunk {ci}");
                    let expected: Vec<usize> = ((end - need)..end).collect();
                    assert_eq!(new_cache, expected);
                    cache = new_cache;
                    cache_frames = cache.len();
                }
            }
        }
    }
    let upd = kv_cache_update(0, 6, false);
    assert_eq!(upd.past, 0);
    assert_eq!(upd.store_new, 0);
    let upd = kv_cache_update(16, 6, true);
    assert_eq!(
        (
            upd.past,
            upd.store_new,
            upd.keep_old,
            upd.src0,
            upd.dst_offset,
            upd.src_frame0
        ),
        (3, 3, 0, 3, 0, 3)
    );
}

#[test]
fn window_bounds_match_reference_clamp_rules() {
    // Clamp centers windows and pins them inside the image at edges.
    assert_eq!(window2d_bounds(0, 0, 10, 10, 4, 4, true), (0, 4, 0, 4));
    assert_eq!(window2d_bounds(5, 5, 10, 10, 4, 4, true), (3, 4, 3, 4));
    assert_eq!(window2d_bounds(9, 9, 10, 10, 4, 4, true), (6, 4, 6, 4));
    // Clamp shrinks the window when the image is smaller than the window.
    assert_eq!(window2d_bounds(0, 1, 3, 2, 8, 8, true), (0, 3, 0, 2));
    // Non-clamp can produce shorter/empty spans near edges.
    assert_eq!(window2d_bounds(0, 0, 10, 10, 4, 4, false), (0, 2, 0, 2));
    assert_eq!(window2d_bounds(5, 5, 10, 10, 4, 4, false), (3, 4, 3, 4));
    assert_eq!(window2d_bounds(9, 9, 10, 10, 4, 4, false), (7, 3, 7, 3));
}

#[test]
fn vram_planner_covers_budgets_and_rejects_small_limits() {
    let arch = ArchConfig::default();
    let flash = FlashConfig::default();
    let p = plan_memory(
        &arch,
        &flash,
        WeightFormat::Int8,
        736,
        1312,
        73,
        15,
        8192,
        8192,
        4096,
    )
    .unwrap();
    assert_eq!(p.keyframes, 6);
    assert_eq!(p.chunk_frames, 6);
    assert!(!p.multi_chunk);
    assert_eq!((p.h_lat, p.w_lat, p.hp, p.wp), (92, 164, 46, 82));
    assert_eq!(p.dit_state_bytes, 0);
    assert_eq!(
        p.dit_total_bytes,
        p.dit_weights_bytes + p.dit_workspace_bytes + p.dit_io_bytes
    );
    assert_eq!(
        p.flash_total_bytes,
        p.flash_weights_bytes + p.flash_state_bytes + p.flash_scratch_bytes
    );
    assert_eq!(
        p.peak_bytes,
        p.dit_total_bytes.max(p.flash_total_bytes) + WORKSPACE_RESERVE_BYTES
    );
    let bf16_plan = plan_memory(
        &arch,
        &flash,
        WeightFormat::Bf16,
        736,
        1312,
        73,
        15,
        8192,
        8192,
        4096,
    )
    .unwrap();
    assert!(bf16_plan.dit_weights_bytes > p.dit_weights_bytes);
    assert!(
        p.dit_weights_bytes > 4_000_000_000,
        "real int8 DiT weights should be multi-GB"
    );

    // Multi-chunk with tail: 17 keyframes -> chunks 8,8,1; KV cache allocated.
    let long = plan_memory(
        &arch,
        &flash,
        WeightFormat::Int8,
        736,
        1312,
        241,
        15,
        8192,
        8192,
        4096,
    )
    .unwrap();
    assert_eq!(long.keyframes, 17);
    assert_eq!(long.chunk_frames, 8);
    assert!(long.multi_chunk);
    assert!(long.dit_state_bytes > 1_000_000_000);

    // Budget selection picks a fitting chunk size; impossible budgets are rejected.
    let ok = plan_for_budget(
        &arch,
        &flash,
        WeightFormat::Int8,
        736,
        1312,
        73,
        15,
        Some(p.peak_bytes),
    )
    .unwrap();
    assert!(ok.peak_bytes <= p.peak_bytes);
    let err = plan_for_budget(
        &arch,
        &flash,
        WeightFormat::Int8,
        736,
        1312,
        73,
        15,
        Some(1 << 30),
    )
    .unwrap_err();
    assert!(err.contains("insufficient VRAM budget"), "{err}");
    assert!(err.contains("requires at least"));
    let min_plan = plan_memory(
        &arch,
        &flash,
        WeightFormat::Int8,
        736,
        1312,
        73,
        15,
        512,
        1024,
        512,
    )
    .unwrap();
    let err2 = plan_for_budget(
        &arch,
        &flash,
        WeightFormat::Int8,
        736,
        1312,
        73,
        15,
        Some(min_plan.peak_bytes - 1),
    )
    .unwrap_err();
    assert!(err2.contains("insufficient VRAM budget"));
    // Choosing a smaller conv chunk can satisfy a budget below the default plan but at/above minimum.
    if min_plan.peak_bytes < p.peak_bytes {
        let mid = plan_for_budget(
            &arch,
            &flash,
            WeightFormat::Int8,
            736,
            1312,
            73,
            15,
            Some(min_plan.peak_bytes),
        )
        .unwrap();
        assert!(mid.peak_bytes <= min_plan.peak_bytes);
    }

    // Tiny config plan scales with tiny dims.
    let tiny_a = ArchConfig {
        dim: 256,
        heads: 2,
        ffn_dim: 256,
        depth: 1,
        text_len: 4,
        text_dim: 8,
        freq_dim: 8,
        lq_hidden1: 8,
        lq_hidden2: 16,
        ..ArchConfig::default()
    };
    let tiny_f = FlashConfig {
        dim: 128,
        depth: 1,
        num_heads: 2,
        kv_groups: 2,
        hidden_dim: 32,
        spatial_head_dim: 16,
        ..FlashConfig::default()
    };
    let tp = plan_memory(
        &tiny_a,
        &tiny_f,
        WeightFormat::Int8,
        16,
        16,
        4,
        15,
        512,
        1024,
        512,
    )
    .unwrap();
    assert!(tp.peak_bytes - WORKSPACE_RESERVE_BYTES < 100 << 20);
    assert_eq!(tp.keyframes, 2);
    assert_eq!((tp.h_lat, tp.w_lat, tp.rows_max), (2, 2, 2));
}

#[test]
fn ops_math_baselines_and_convrot_rotation() {
    // bf16 rounding & activations
    assert_eq!(bf16(1.0 + 2f32.powi(-8)), 1.0);
    assert_eq!(bf16(1.0 + 2f32.powi(-7)), 1.0 + 2f32.powi(-7));
    assert!((silu_bf16(0.0)).abs() < 1e-7);
    assert!((gelu_tanh(0.0)).abs() < 1e-7);
    let sw = swiglu_bf16(2.0, 3.0);
    assert!((sw - bf16((2.0 / (1.0 + (-2.0f32).exp())) * 3.0)).abs() < 1e-6);

    // RMSNorm/LayerNorm/AdaNorm hand checks
    let r = rms_norm_row(&[3.0, 4.0], &[1.0, 1.0], 0.0);
    let inv = 1.0f32 / (12.5f32).sqrt();
    assert!((r[0] - bf16(3.0 * inv)).abs() < 1e-5 && (r[1] - bf16(4.0 * inv)).abs() < 1e-5);
    let ln = layer_norm_row(&[1.0, 3.0], &[1.0, 1.0], &[0.5, -0.5], 1e-6);
    let inv = 1.0f32 / (1.0f32 + 1e-6).sqrt();
    assert!((ln[0] - bf16(-inv + 0.5)).abs() < 1e-5);
    assert!((ln[1] - bf16(inv - 0.5)).abs() < 1e-5);
    let ada = ada_norm_center_mean_row(&[1.0, 3.0], &[0.1, -0.1], &[0.5, -0.5], 1e-6);
    let inv = 1.0f32 / (1.0f32 + 1e-6).sqrt();
    assert!((ada[0] - bf16((-inv) * (1.5) + 0.1)).abs() < 1e-4);
    let add = rms_norm_add_embed_row(&[3.0, 4.0], &[1.0, 1.0], Some(&[0.25, -0.25]), 0.0);
    let y0 = bf16(3.0 * (1.0 / 12.5f32.sqrt()));
    assert_eq!(add[0], bf16(y0 + 0.25));

    // RMSNorm+RoPE with identity rotation
    let mut x = vec![3.0f32, 4.0, 1.0, 2.0];
    full_rmsnorm_rope_row(&mut x, &[1.0, 1.0, 1.0, 1.0], None, 0.0);
    let inv = 1.0f32 / ((9.0f32 + 16.0 + 1.0 + 4.0) / 4.0).sqrt();
    assert!((x[0] - bf16(3.0 * inv)).abs() < 1e-5);
    let mut x = vec![3.0f32, 4.0, 0.0, 0.0];
    let mut rope = vec![[0.0f32; 2]; 64];
    rope[0] = [0.0, 1.0];
    full_rmsnorm_rope_row(&mut x, &[1.0; 4], Some(&rope), 0.0);
    let inv = 1.0f32 / (25.0f32 / 4.0).sqrt();
    assert!((x[0] - bf16(-4.0 * inv)).abs() < 1e-5);
    assert!((x[1] - bf16(3.0 * inv)).abs() < 1e-5);

    // ConvRot rotation equals dense Hadamard basis transform
    let mut src: Vec<f32> = (0..256)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 17.0)
        .collect();
    let orig = src.clone();
    rotate_convrot_256_inplace(&mut src);
    let dense = rotate_convrot_256_dense(&orig);
    let maxdiff = src
        .iter()
        .zip(&dense)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(maxdiff < 1e-3, "convrot rotation mismatch: {maxdiff}");
    const H: [[f64; 4]; 4] = [
        [1.0, 1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0, 1.0],
    ];
    let mut m: Vec<f64> = H.iter().flatten().map(|v| v / 2.0).collect();
    let mut n = 4usize;
    for _ in 0..3 {
        let mut out = vec![0.0f64; n * 4 * n * 4];
        for i in 0..n {
            for j in 0..n {
                for r in 0..4 {
                    for c in 0..4 {
                        out[(i * 4 + r) * (n * 4) + j * 4 + c] = m[i * n + j] * (H[r][c] / 2.0);
                    }
                }
            }
        }
        m = out;
        n *= 4;
    }
    let hmat = crate::convrot::hadamard256_cached();
    let d2 = hmat
        .iter()
        .zip(&m)
        .map(|(a, b)| (a - *b as f64).abs())
        .fold(0.0f64, f64::max);
    assert!(d2 < 1e-12);

    // Quantization reconstructs a rotated vector within scale
    let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.031 - 3.0).sin()).collect();
    let (q, scale) = quantize_convrot_row(&x).unwrap();
    assert_eq!(q.len(), 256);
    assert!(scale > 0.0);
    let mut rot = x.clone();
    rotate_convrot_256_inplace(&mut rot);
    for (v, &qq) in rot.iter().zip(&q) {
        let err = (v - qq as f32 * scale).abs();
        assert!(err <= scale * 0.501 + 1e-5, "quant err {err} scale {scale}");
    }
    assert!(quantize_convrot_row(&[1.0; 128]).is_err());

    // BF16 linear simple + epilogues
    let y = bf16_linear(
        &[1.0, 2.0],
        &[1.0, 0.0, 0.0, 1.0],
        Some(&[0.5, -0.5]),
        1,
        2,
        2,
        Epilogue::Write,
        None,
        None,
    );
    assert_eq!(y, vec![bf16(1.5), bf16(1.5)]);
    let g = bf16_linear(
        &[1.0, 2.0],
        &[1.0, 0.0, 0.0, 1.0],
        None,
        1,
        2,
        2,
        Epilogue::GateAdd,
        Some(&[0.0, 2.0]),
        Some(&[1.0, 1.0]),
    );
    assert_eq!(g, vec![1.0, bf16(2.0 * 2.0 + 1.0)]);
    let r = bf16_linear(
        &[1.0, 2.0],
        &[1.0, 0.0, 0.0, 1.0],
        Some(&[0.5, 0.0]),
        1,
        2,
        2,
        Epilogue::AddResidual,
        None,
        Some(&[10.0, 0.0]),
    );
    assert_eq!(r, vec![bf16(11.5), bf16(2.0)]);

    // Int8 linear: zero codes return bias; scaling path
    let codes = vec![0i8; 2 * 256];
    let out = int8_convrot_linear(
        &vec![0.5f32; 256],
        &codes,
        &[1.0, 2.0],
        Some(&[0.25, -0.25]),
        1,
        2,
        256,
        Epilogue::Write,
        None,
        None,
    )
    .unwrap();
    assert_eq!(out, vec![0.25, -0.25]);
    let mut codes = vec![0i8; 1 * 256];
    codes.fill(1);
    let out = int8_convrot_linear(
        &vec![0.0f32; 256],
        &codes,
        &[1.0],
        None,
        1,
        1,
        256,
        Epilogue::Write,
        None,
        None,
    )
    .unwrap();
    assert_eq!(out[0], 0.0);

    // Conv2d im2col chunking vs direct reference including tail and padding
    let h = 5usize;
    let w = 7usize;
    let ci = 3usize;
    let co = 4usize;
    let x: Vec<f32> = (0..h * w * ci)
        .map(|i| ((i * 13 % 29) as f32 - 14.0) / 7.0)
        .collect();
    let wt: Vec<f32> = (0..co * 9 * ci)
        .map(|i| ((i * 5 % 17) as f32 - 8.0) / 11.0)
        .collect();
    let bias: Vec<f32> = (0..co).map(|i| i as f32 * 0.1).collect();
    let stride = 2usize;
    let pad = 1i32;
    let h_out = (h + 2 * pad as usize - 3) / stride + 1;
    let w_out = (w + 2 * pad as usize - 3) / stride + 1;
    let rows = h_out * w_out;
    let mut direct = vec![0.0f32; rows * co];
    for oh in 0..h_out {
        for ow in 0..w_out {
            for o in 0..co {
                let mut acc = bias[o];
                for kh in 0..3i32 {
                    for kw in 0..3i32 {
                        let ih = oh as i32 * stride as i32 + kh - pad;
                        let iw = ow as i32 * stride as i32 + kw - pad;
                        if ih >= 0 && ih < h as i32 && iw >= 0 && iw < w as i32 {
                            for c in 0..ci {
                                let tap = (kh * 3 + kw) as usize;
                                acc += x[((ih as usize) * w + iw as usize) * ci + c]
                                    * wt[o * 9 * ci + tap * ci + c];
                            }
                        }
                    }
                }
                direct[(oh * w_out + ow) * co + o] = bf16(acc);
            }
        }
    }
    for split in [1usize, 2, 3, rows] {
        let mut got = vec![0.0f32; rows * co];
        let mut r0 = 0;
        while r0 < rows {
            let n = split.min(rows - r0);
            let col = im2col_2d(&x, h, w, ci, stride, pad, h_out, w_out, r0, n);
            let y = bf16_linear(
                &col,
                &wt,
                Some(&bias),
                n,
                co,
                9 * ci,
                Epilogue::Write,
                None,
                None,
            );
            got[r0 * co..(r0 + n) * co].copy_from_slice(&y);
            r0 += n;
        }
        assert_eq!(got, direct, "im2col split {split} mismatch");
    }
}

#[test]
fn ops_media_helpers_bicubic_and_attention() {
    // Cross attention: constant V and zero Q -> uniform average; one-hot picks value.
    let q = vec![0.0f32; 2 * 2 * 4];
    let k = vec![0.0f32; 3 * 2 * 4];
    let v: Vec<f32> = (0..3 * 2 * 4).map(|i| (i % 4) as f32).collect();
    let out = full_attention(&q, &k, &v, 2, 3, 2, 2, 4);
    assert_eq!(out.len(), 2 * 2 * 4);
    // Each head averages its 3 identical key values (head 0 and head 1 both [0,1,2,3]).
    assert_eq!(&out[0..4], &[0.0, 1.0, 2.0, 3.0]);
    assert_eq!(&out[4..8], &[0.0, 1.0, 2.0, 3.0]);
    assert_eq!(&out[8..12], &[0.0, 1.0, 2.0, 3.0]);
    // GQA: q_heads=4, kv_heads=2
    let q = vec![0.0f32; 1 * 4 * 2];
    let k = vec![0.0f32; 1 * 2 * 2];
    let v: Vec<f32> = vec![0.0, 1.0, 2.0, 3.0];
    let out = full_attention(&q, &k, &v, 1, 1, 4, 2, 2);
    assert_eq!(out, vec![0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 2.0, 3.0]);

    // Windowed attention: clamp vs non-clamp corner window key counts via constant V.
    let h = 4usize;
    let w = 5usize;
    let d = 2usize;
    let q = vec![0.0f32; h * w * d];
    let k_plane = vec![0.0f32; h * w * d];
    let v1: Vec<f32> = vec![1.0; h * w * d];
    let v2: Vec<f32> = vec![3.0; h * w * d];
    let avg = window2d_attend_explicit(&q, &[(&k_plane, &v1, 4, 4)], h, w, 1, 1, d, true);
    assert!(avg.iter().all(|&v| (v - 1.0).abs() < 1e-5));
    let two = window2d_attend_explicit(
        &q,
        &[(&k_plane, &v1, 4, 4), (&k_plane, &v2, 4, 4)],
        h,
        w,
        1,
        1,
        d,
        false,
    );
    assert!(two.iter().all(|&v| (v - 2.0).abs() < 1e-5));
    // Single-key selection: window smaller than 1x1 not allowed, use 1x1 windows.
    let one_plane = window2d_attend_explicit(&q, &[(&v1, &v2, 1, 1)], h, w, 1, 1, d, false);
    assert!(one_plane.iter().all(|&v| (v - 3.0).abs() < 1e-5));

    // u8_to_lq x2: exact pixel copy and [-1,1] scaling
    let mut rgb = vec![0u8; 8 * 8 * 3];
    for y in 0..8 {
        for x in 0..8 {
            rgb[(y * 8 + x) * 3] = (y * 8 + x) as u8;
            rgb[(y * 8 + x) * 3 + 1] = 255;
            rgb[(y * 8 + x) * 3 + 2] = 0;
        }
    }
    let lq = u8_to_lq(&rgb, 1, 8, 8, 1, 1, 2).unwrap();
    assert_eq!(lq.len(), 3 * 64);
    // row 0 col (c=0, dy=1, dx=2): index c*64 + dy*8+dx = 10 -> pixel (1,2) = 10
    assert_eq!(lq[10], bf16(10.0 * 2.0 / 255.0 - 1.0));
    assert_eq!(lq[74], 1.0);
    assert_eq!(lq[138], -1.0);
    // x4 bilinear on constant image keeps value
    let rgb4 = vec![128u8; 4 * 4 * 3];
    let lq4 = u8_to_lq(&rgb4, 1, 4, 4, 1, 1, 4).unwrap();
    assert_eq!(lq4.len(), 3 * 256);
    let expected = bf16(128.0 * 2.0 / 255.0 - 1.0);
    assert!(lq4.iter().all(|&v| v == expected));
    assert!(u8_to_lq(&rgb, 1, 8, 8, 1, 1, 3).is_err());

    // u8_to_lr_padded replication
    let small = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
    let pad = u8_to_lr_padded(&small, 2, 2, 3, 4).unwrap();
    assert_eq!(pad.len(), 3 * 4 * 3);
    assert_eq!(pad[(2 * 4 + 3) * 3], bf16(100.0 * 2.0 / 255.0 - 1.0));
    assert_eq!(pad[(2 * 4 + 3) * 3 + 2], bf16(120.0 * 2.0 / 255.0 - 1.0));
    assert_eq!(pad[2], bf16(30.0 * 2.0 / 255.0 - 1.0));
    assert!(u8_to_lr_padded(&small, 2, 2, 1, 2).is_err());

    // Bicubic weights sum to 1; constant image preserved; residual/detail; clamp output.
    for scale in [2usize, 4] {
        for p in 0..32 {
            let (_, w) = bicubic_taps(scale, p);
            let sum: f32 = w.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-5,
                "scale {scale} p {p} tap sum {sum}"
            );
        }
    }
    let h_lat = 1usize;
    let w_lat = 1usize;
    let scale = 2usize;
    let h_lq = h_lat * (16 / scale);
    let w_lq = w_lat * (16 / scale);
    let mut lr = vec![0.0f32; h_lq * w_lq * 3];
    for i in 0..lr.len() {
        lr[i] = 0.25;
    }
    let rgb = fused_residual_bicubic_u8(None, &lr, h_lat, w_lat, 2, 2, 1.0, scale);
    assert_eq!(rgb.len(), 2 * 2 * 3);
    let expect = (((0.25f32 + 1.0) * 0.5) * 255.0 + 0.5).trunc() as u8;
    assert!(rgb.iter().all(|&v| v == expect));
    let res = vec![0.5f32; 768];
    let rgb2 = fused_residual_bicubic_u8(Some(&res), &lr, h_lat, w_lat, 2, 2, 0.5, scale);
    let expect2 = (((0.25f32 + 0.25 + 1.0) * 0.5) * 255.0 + 0.5).trunc() as u8;
    assert!(rgb2.iter().all(|&v| v == expect2));
    let rgb3 = fused_residual_bicubic_u8(Some(&res), &lr, h_lat, w_lat, 2, 2, 0.0, scale);
    assert_eq!(rgb3, rgb);

    // Philox noise deterministic, standard-normal-like, and seed-sensitive.
    let mut a = vec![0.0f32; 8192];
    let mut b = vec![0.0f32; 8192];
    let mut c = vec![0.0f32; 8192];
    fill_normal_f32(&mut a, 7);
    fill_normal_f32(&mut b, 7);
    fill_normal_f32(&mut c, 8);
    assert_eq!(a, b);
    assert_ne!(a, c);
    let mean = a.iter().sum::<f32>() / a.len() as f32;
    let var = a.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / a.len() as f32;
    assert!(mean.abs() < 0.08, "mean {mean}");
    assert!((var - 1.0).abs() < 0.1, "var {var}");
}

#[test]
fn assets_resolve_aliases_vae_and_missing_files() {
    let id = TEST_ID.fetch_add(1, Ordering::Relaxed);
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("target")
        .join("relayvsr-test-tmp")
        .join(format!("assets-{}-{id}", std::process::id()));
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _c = Cleanup(root.clone());
    let dm = root.join("diffusion_models");
    let vae = root.join("vae");
    std::fs::create_dir_all(&dm).unwrap();
    std::fs::create_dir_all(&vae).unwrap();
    std::fs::write(dm.join(DEFAULT_DIT_BF16), b"x").unwrap();
    std::fs::write(
        dm.join("relayvsr_x2_lightx2v_int8_convrot.safetensors"),
        b"y",
    )
    .unwrap();
    std::fs::write(dm.join("relayvsr_x4_lightx2v_bf16.safetensors"), b"z").unwrap();
    std::fs::write(vae.join("relayvsr_flash_vae_x2_fp32.safetensors"), b"v").unwrap();
    std::fs::write(vae.join("relayvsr_flash_vae_x4_fp32.safetensors"), b"w").unwrap();
    let roots = vec![root.clone()];
    let opts = parse_upscaler_spec("relayvsr").unwrap();
    let ckpt = resolve_checkpoint(&opts, &roots).unwrap();
    assert_eq!(
        ckpt.file_name().unwrap(),
        "relayvsr_x2_lightx2v_int8_convrot.safetensors"
    );
    let v = resolve_vae(&opts, &ckpt, &roots, None).unwrap();
    assert_eq!(
        v.file_name().unwrap(),
        "relayvsr_flash_vae_x2_fp32.safetensors"
    );
    let opts4 = parse_upscaler_spec("relayvsr-x4").unwrap();
    let ckpt4 = resolve_checkpoint(&opts4, &roots).unwrap();
    assert_eq!(
        ckpt4.file_name().unwrap(),
        "relayvsr_x4_lightx2v_bf16.safetensors"
    );
    let v4 = resolve_vae(&opts4, &ckpt4, &roots, None).unwrap();
    assert_eq!(
        v4.file_name().unwrap(),
        "relayvsr_flash_vae_x4_fp32.safetensors"
    );
    let explicit =
        parse_upscaler_spec("relayvsr:vae=relayvsr_flash_vae_x2_fp32.safetensors").unwrap();
    assert!(resolve_vae(&explicit, &ckpt, &roots, None).is_ok());
    let missing = parse_upscaler_spec("relayvsr:vae=nope.safetensors").unwrap();
    assert!(resolve_vae(&missing, &ckpt, &roots, None).is_err());
    let missing_alias = parse_upscaler_spec("relayvsr").unwrap();
    let empty_roots: Vec<PathBuf> = vec![root.join("empty")];
    assert!(resolve_checkpoint(&missing_alias, &empty_roots).is_err());
    let unknown = parse_upscaler_spec("seedvr2");
    assert!(unknown.is_err());
    assert!(is_bare_filename("foo.safetensors"));
    assert!(!is_bare_filename("dir/foo.safetensors"));
    assert!(!is_bare_filename("/abs/foo.safetensors"));
}

struct CleanupDir(PathBuf);
impl Drop for CleanupDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct CleanupFile(PathBuf);
impl Drop for CleanupFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn assets_explicit_vae_bare_name_resolves_under_roots() {
    let id = TEST_ID.fetch_add(1, Ordering::Relaxed);
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("target")
        .join("relayvsr-test-tmp")
        .join(format!("vae-override-{}-{id}", std::process::id()));
    let _c = CleanupDir(root.clone());
    let dm = root.join("diffusion_models");
    let vae = root.join("vae");
    std::fs::create_dir_all(&dm).unwrap();
    std::fs::create_dir_all(&vae).unwrap();
    std::fs::write(dm.join(DEFAULT_DIT_INT8), b"x").unwrap();
    let roots = vec![root.clone()];
    let opts = parse_upscaler_spec("relayvsr").unwrap();
    let ckpt = resolve_checkpoint(&opts, &roots).unwrap();

    // Bare `--vae` name found under <root>/vae/.
    let vae_name = "relayvsr_flash_vae_x2_fp32.safetensors";
    std::fs::write(vae.join(vae_name), b"v").unwrap();
    let resolved = resolve_vae(&opts, &ckpt, &roots, Some(Path::new(vae_name))).unwrap();
    assert_eq!(resolved, vae.join(vae_name));

    // Bare `--vae` name found directly under <root>/ when not in vae/.
    let root_name = "relayvsr_flash_vae_root_only.safetensors";
    std::fs::write(root.join(root_name), b"r").unwrap();
    let resolved = resolve_vae(&opts, &ckpt, &roots, Some(Path::new(root_name))).unwrap();
    assert_eq!(resolved, root.join(root_name));

    // Missing bare override keeps the existing error message style.
    let err = resolve_vae(&opts, &ckpt, &roots, Some(Path::new("nope.safetensors"))).unwrap_err();
    assert_eq!(err, "relayvsr: Flash VAE file not found: nope.safetensors");
}

#[test]
fn assets_explicit_vae_paths_stay_strict() {
    let id = TEST_ID.fetch_add(1, Ordering::Relaxed);
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("target")
        .join("relayvsr-test-tmp")
        .join(format!("vae-strict-{}-{id}", std::process::id()));
    let _c = CleanupDir(root.clone());
    let dm = root.join("diffusion_models");
    let vae = root.join("vae");
    std::fs::create_dir_all(&dm).unwrap();
    std::fs::create_dir_all(&vae).unwrap();
    std::fs::write(dm.join(DEFAULT_DIT_INT8), b"x").unwrap();
    // Same basename exists in the model root, but explicit paths must not search by name.
    let name = "relayvsr_flash_vae_x2_fp32.safetensors";
    std::fs::write(vae.join(name), b"v").unwrap();
    let roots = vec![root.clone()];
    let opts = parse_upscaler_spec("relayvsr").unwrap();
    let ckpt = resolve_checkpoint(&opts, &roots).unwrap();

    let missing_rel = Path::new("missing_dir").join(name);
    let err = resolve_vae(&opts, &ckpt, &roots, Some(&missing_rel)).unwrap_err();
    assert_eq!(
        err,
        format!(
            "relayvsr: Flash VAE file not found: {}",
            missing_rel.display()
        )
    );

    let missing_abs = root.join("missing_dir").join(name);
    assert!(resolve_vae(&opts, &ckpt, &roots, Some(&missing_abs)).is_err());

    // Explicit existing path still resolves as-is.
    let explicit_file = vae.join(name);
    let resolved = resolve_vae(&opts, &ckpt, &roots, Some(&explicit_file)).unwrap();
    assert_eq!(resolved, explicit_file);
}

#[test]
fn assets_explicit_vae_bare_name_prefers_cwd_file() {
    let id = TEST_ID.fetch_add(1, Ordering::Relaxed);
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("target")
        .join("relayvsr-test-tmp")
        .join(format!("vae-cwd-{}-{id}", std::process::id()));
    let _c = CleanupDir(root.clone());
    let dm = root.join("diffusion_models");
    let vae = root.join("vae");
    std::fs::create_dir_all(&dm).unwrap();
    std::fs::create_dir_all(&vae).unwrap();
    std::fs::write(dm.join(DEFAULT_DIT_INT8), b"x").unwrap();
    let roots = vec![root.clone()];
    let opts = parse_upscaler_spec("relayvsr").unwrap();
    let ckpt = resolve_checkpoint(&opts, &roots).unwrap();

    let name = format!("relayvsr-vae-cwd-{}-{id}.safetensors", std::process::id());
    std::fs::write(vae.join(&name), b"v").unwrap();
    std::fs::write(root.join(&name), b"r").unwrap();
    let cwd_copy = std::env::current_dir().unwrap().join(&name);
    std::fs::write(&cwd_copy, b"c").unwrap();
    let _f = CleanupFile(cwd_copy.clone());

    let resolved = resolve_vae(&opts, &ckpt, &roots, Some(Path::new(&name))).unwrap();
    assert_eq!(resolved, PathBuf::from(&name));
}

#[test]
fn non_square_media_geometry_row_order_boundaries_and_reassembly() {
    // Non-square RGB24 row-major layout through u8_to_lq (x2): (y, x) must stay distinct.
    let (h_in, w_in, h_lat, w_lat) = (16usize, 32usize, 2usize, 4usize);
    let mut rgb = vec![0u8; h_in * w_in * 3];
    for y in 0..h_in {
        for x in 0..w_in {
            let i = (y * w_in + x) * 3;
            rgb[i] = ((x * 7 + 3) % 251) as u8;
            rgb[i + 1] = ((y * 13 + 5) % 251) as u8;
            rgb[i + 2] = ((x * 3 + y * 11) % 251) as u8;
        }
    }
    let lq = u8_to_lq(&rgb, 1, h_in, w_in, h_lat, w_lat, 2).unwrap();
    let unshuffle = 8usize;
    let cols = 3 * unshuffle * unshuffle;
    assert_eq!(lq.len(), h_lat * w_lat * cols);
    for ly in 0..h_lat {
        for lx in 0..w_lat {
            for c in 0..3 {
                for dy in 0..unshuffle {
                    for dx in 0..unshuffle {
                        let sy = ly * unshuffle + dy;
                        let sx = lx * unshuffle + dx;
                        let val = rgb[(sy * w_in + sx) * 3 + c] as f32;
                        let expected = bf16(val * (2.0 / 255.0) - 1.0);
                        let row = ly * w_lat + lx;
                        let col = c * unshuffle * unshuffle + dy * unshuffle + dx;
                        assert_eq!(
                            lq[row * cols + col],
                            expected,
                            "u8_to_lq row={ly} col={lx} c={c} dy={dy} dx={dx}"
                        );
                    }
                }
            }
        }
    }
    // Last latent cell of an odd-sized frame clamps to the bottom/right edge (no wrap/transpose).
    let (h_odd, w_odd) = (5usize, 9usize);
    let mut odd = vec![0u8; h_odd * w_odd * 3];
    for y in 0..h_odd {
        for x in 0..w_odd {
            let i = (y * w_odd + x) * 3;
            odd[i] = (y * 17 + 1) as u8;
            odd[i + 1] = (x * 19 + 2) as u8;
            odd[i + 2] = 200;
        }
    }
    let odd_lq = u8_to_lq(&odd, 1, h_odd, w_odd, 2, 2, 2).unwrap();
    let odd_cols = 3 * 8 * 8;
    let edge_index = 3 * odd_cols + 3 * 8 + 6; // latent (ly=1,lx=1), c=0, dy=3, dx=6
    let edge_pixel = odd[((h_odd - 1) * w_odd + (w_odd - 1)) * 3];
    assert_eq!(
        odd_lq[edge_index],
        bf16(edge_pixel as f32 * (2.0 / 255.0) - 1.0)
    );

    // x4 bilinear sampling keeps (y, x) orientation on non-square input.
    let (h4, w4) = (3usize, 5usize);
    let mut rgb4 = vec![0u8; h4 * w4 * 3];
    for y in 0..h4 {
        for x in 0..w4 {
            let i = (y * w4 + x) * 3;
            rgb4[i] = (10 + y * 30 + x * 5) as u8;
            rgb4[i + 1] = (20 + x * 17) as u8;
            rgb4[i + 2] = (30 + y * 23) as u8;
        }
    }
    let lq4 = u8_to_lq(&rgb4, 1, h4, w4, 1, 1, 4).unwrap();
    let (dy, dx) = (6usize, 10usize);
    let fy = ((dy as f32) + 0.5) / 4.0 - 0.5;
    let fx = ((dx as f32) + 0.5) / 4.0 - 0.5;
    let y0f = fy.floor();
    let x0f = fx.floor();
    let wy = fy - y0f;
    let wx = fx - x0f;
    let p = |yy: usize, xx: usize, c: usize| rgb4[(yy * w4 + xx) * 3 + c] as f32;
    for c in 0..3 {
        let y0 = (y0f as i32).clamp(0, h4 as i32 - 1) as usize;
        let y1 = (y0f as i32 + 1).clamp(0, h4 as i32 - 1) as usize;
        let x0 = (x0f as i32).clamp(0, w4 as i32 - 1) as usize;
        let x1 = (x0f as i32 + 1).clamp(0, w4 as i32 - 1) as usize;
        let top = p(y0, x0, c) * (1.0 - wx) + p(y0, x1, c) * wx;
        let bot = p(y1, x0, c) * (1.0 - wx) + p(y1, x1, c) * wx;
        let val = top * (1.0 - wy) + bot * wy;
        let expected = bf16(val * (2.0 / 255.0) - 1.0);
        assert_eq!(lq4[c * 256 + dy * 16 + dx], expected, "x4 c={c}");
    }

    // u8_to_lr_padded keeps row-major order and replicates the bottom/right edge.
    let (h_lr, w_lr) = (3usize, 5usize);
    let mut lr_src = vec![0u8; h_lr * w_lr * 3];
    for y in 0..h_lr {
        for x in 0..w_lr {
            let i = (y * w_lr + x) * 3;
            lr_src[i] = (y * 40 + x) as u8;
            lr_src[i + 1] = (x * 30 + y) as u8;
            lr_src[i + 2] = (y * 7 + x * 13) as u8;
        }
    }
    let (h_lq, w_lq) = (4usize, 8usize);
    let padded = u8_to_lr_padded(&lr_src, h_lr, w_lr, h_lq, w_lq).unwrap();
    for y in 0..h_lq {
        for x in 0..w_lq {
            let sy = y.min(h_lr - 1);
            let sx = x.min(w_lr - 1);
            for c in 0..3 {
                let expected = bf16(lr_src[(sy * w_lr + sx) * 3 + c] as f32 * (2.0 / 255.0) - 1.0);
                assert_eq!(
                    padded[(y * w_lq + x) * 3 + c],
                    expected,
                    "padded ({y},{x}) c={c}"
                );
            }
        }
    }

    // Fused bicubic + residual recombination: row-major output and token/subpixel layout.
    let scale = 2usize;
    let (h_in_b, w_in_b) = (16usize, 24usize);
    let (h_lat_b, w_lat_b) = relay_latent_size(h_in_b, w_in_b, 8).unwrap();
    assert_eq!((h_lat_b, w_lat_b), (2, 4));
    let h_lq_b = h_lat_b * (16 / scale);
    let w_lq_b = w_lat_b * (16 / scale);
    let mut rgb_b = vec![0u8; h_in_b * w_in_b * 3];
    for y in 0..h_in_b {
        for x in 0..w_in_b {
            let i = (y * w_in_b + x) * 3;
            rgb_b[i] = (x * 9) as u8;
            rgb_b[i + 1] = (y * 13) as u8;
            rgb_b[i + 2] = 100;
        }
    }
    let lr_padded_b = u8_to_lr_padded(&rgb_b, h_in_b, w_in_b, h_lq_b, w_lq_b).unwrap();
    let (out_h_b, out_w_b) = (h_in_b * scale, w_in_b * scale);
    let base = fused_residual_bicubic_u8(
        None,
        &lr_padded_b,
        h_lat_b,
        w_lat_b,
        out_h_b,
        out_w_b,
        1.0,
        scale,
    );
    assert_eq!(base.len(), out_h_b * out_w_b * 3);
    for (x, y) in [
        (0usize, 0usize),
        (out_w_b - 1, 0),
        (0, out_h_b - 1),
        (out_w_b - 1, out_h_b - 1),
        (out_w_b / 2, out_h_b / 2),
    ] {
        let rgb = eval_bicubic_pixel(&lr_padded_b, h_lq_b, w_lq_b, scale, y as i32, x as i32);
        for c in 0..3 {
            let u = ((rgb[c] + 1.0) * 0.5).clamp(0.0, 1.0);
            let expected = (u * 255.0 + 0.5).trunc() as u8;
            assert_eq!(
                base[(y * out_w_b + x) * 3 + c],
                expected,
                "bicubic pixel ({x},{y}) c={c}"
            );
        }
    }
    // Place impulses in two distinct (ly, lx, sub=y&15,x&15) tokens.
    let mut res = vec![0.0f32; h_lat_b * w_lat_b * 768];
    let targets = [(17usize, 5usize), (22usize, out_w_b - 1)];
    for (ti, &(ty, tx)) in targets.iter().enumerate() {
        let ly = ty >> 4;
        let lx = tx >> 4;
        let sub = ((ty & 15) << 4) | (tx & 15);
        let tok = (ly * w_lat_b + lx) * 768;
        res[tok + sub] = 0.5 + ti as f32 * 0.25;
        res[tok + 256 + sub] = -0.25;
        res[tok + 512 + sub] = 0.125;
    }
    let with_res = fused_residual_bicubic_u8(
        Some(&res),
        &lr_padded_b,
        h_lat_b,
        w_lat_b,
        out_h_b,
        out_w_b,
        1.0,
        scale,
    );
    for y in 0..out_h_b {
        for x in 0..out_w_b {
            let base_rgb =
                eval_bicubic_pixel(&lr_padded_b, h_lq_b, w_lq_b, scale, y as i32, x as i32);
            let mut rgb = base_rgb;
            let ly = y >> 4;
            let lx = x >> 4;
            let sub = ((y & 15) << 4) | (x & 15);
            let tok = &res[(ly * w_lat_b + lx) * 768..][..768];
            rgb[0] += tok[sub];
            rgb[1] += tok[256 + sub];
            rgb[2] += tok[512 + sub];
            for c in 0..3 {
                let u = ((rgb[c] + 1.0) * 0.5).clamp(0.0, 1.0);
                let expected = (u * 255.0 + 0.5).trunc() as u8;
                assert_eq!(
                    with_res[(y * out_w_b + x) * 3 + c],
                    expected,
                    "recombined pixel ({x},{y}) c={c}"
                );
            }
        }
    }
    let changed: Vec<(usize, usize)> = (0..out_h_b)
        .flat_map(|y| (0..out_w_b).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            with_res[(y * out_w_b + x) * 3..][..3] != base[(y * out_w_b + x) * 3..][..3]
        })
        .collect();
    let expected_changed: Vec<(usize, usize)> = targets.iter().map(|&(y, x)| (x, y)).collect();
    assert_eq!(changed, expected_changed);
}

#[test]
fn vram_planner_non_square_chunk_tail_and_im2col_caps() {
    let arch = ArchConfig::default();
    let flash = FlashConfig::default();
    let land = plan_memory(
        &arch,
        &flash,
        WeightFormat::Int8,
        48,
        64,
        1,
        15,
        8192,
        8192,
        4096,
    )
    .unwrap();
    let port = plan_memory(
        &arch,
        &flash,
        WeightFormat::Int8,
        64,
        48,
        1,
        15,
        8192,
        8192,
        4096,
    )
    .unwrap();
    assert_eq!((land.h_lat, land.w_lat, land.hp, land.wp), (6, 8, 3, 4));
    assert_eq!((port.h_lat, port.w_lat, port.hp, port.wp), (8, 6, 4, 3));
    assert_eq!((land.rows_max, port.rows_max), (12, 12));
    // Confirmed redundancy: im2col allocations are capped to the rows a chunk actually visits.
    assert_eq!(land.dit_im2col_rows, 12);
    assert_eq!(land.flash_im2col_rows, 192); // max(rows=48, conv2 rows2=192)
    assert!(land.dit_im2col_rows < land.conv_chunk);
    assert!(land.flash_im2col_rows < land.conv_chunk);
    let old_dit_im2col = 4096usize * 9 * 768 * 2;
    let new_dit_im2col = land.dit_im2col_rows * 9 * 768 * 2;
    let old_flash_im2col = 4096usize * 9 * 128 * 2;
    let new_flash_im2col = land.flash_im2col_rows * 9 * 128 * 2;
    assert_eq!(old_dit_im2col - new_dit_im2col, 56_457_216);
    assert_eq!(old_flash_im2col - new_flash_im2col, 8_994_816);
    assert_eq!(
        land.peak_bytes,
        land.dit_total_bytes.max(land.flash_total_bytes) + WORKSPACE_RESERVE_BYTES
    );
    assert_eq!(port.peak_bytes, land.peak_bytes);
    assert_eq!(
        land.dit_total_bytes,
        land.dit_weights_bytes
            + land.dit_workspace_bytes
            + land.dit_state_bytes
            + land.dit_io_bytes
    );
    assert_eq!(
        land.flash_total_bytes,
        land.flash_weights_bytes + land.flash_state_bytes + land.flash_scratch_bytes
    );

    // Tail chunk: 17 keyframes at 8 per chunk => 8, 8, 1; the plan is sized by the full 8-frame chunk.
    let tail = plan_memory(
        &arch,
        &flash,
        WeightFormat::Int8,
        1312,
        736,
        241,
        15,
        8192,
        8192,
        4096,
    )
    .unwrap();
    assert_eq!(
        (tail.h_lat, tail.w_lat, tail.hp, tail.wp),
        (164, 92, 82, 46)
    );
    assert_eq!(tail.keyframes, 17);
    assert_eq!(tail.chunk_frames, 8);
    assert!(tail.multi_chunk);
    assert_eq!(tail.rows_max, 8 * 82 * 46);
    let chunks: Vec<usize> = (0..tail.keyframes)
        .step_by(tail.chunk_frames)
        .map(|start| tail.chunk_frames.min(tail.keyframes - start))
        .collect();
    assert_eq!(chunks, vec![8, 8, 1]);
    assert_eq!(
        chunks.iter().map(|c| c * tail.hp * tail.wp).max(),
        Some(tail.rows_max)
    );
    assert!(tail.dit_state_bytes > 0);
    let min_plan = plan_memory(
        &arch,
        &flash,
        WeightFormat::Int8,
        1312,
        736,
        241,
        15,
        512,
        1024,
        512,
    )
    .unwrap();
    let at_min = plan_for_budget(
        &arch,
        &flash,
        WeightFormat::Int8,
        1312,
        736,
        241,
        15,
        Some(min_plan.peak_bytes),
    )
    .unwrap();
    assert!(at_min.peak_bytes <= min_plan.peak_bytes);
    let rejected = plan_for_budget(
        &arch,
        &flash,
        WeightFormat::Int8,
        1312,
        736,
        241,
        15,
        Some(min_plan.peak_bytes - 1),
    )
    .unwrap_err();
    assert!(rejected.contains("insufficient VRAM budget"), "{rejected}");

    // Exact DiT INT8 weight accounting: conv2 has an F32 bias and a BF16 norm weight (no extra BF16 copy).
    let d = arch.dim as usize;
    let f = arch.ffn_dim as usize;
    let lq1 = arch.lq_hidden1 as usize;
    let lq2 = arch.lq_hidden2 as usize;
    let c_in = arch.lq_conv1_in();
    let text_len = arch.text_len as usize;
    let text_dim = arch.text_dim as usize;
    let freq = arch.freq_dim as usize;
    let out_ch = arch.out_channels as usize;
    let bf16 = |n: usize| n as u64 * 2;
    let f32b = |n: usize| n as u64 * 4;
    let linear = |rows: usize, cols: usize| rows as u64 * cols as u64 + rows as u64 * 6;
    let fixed = bf16(text_len * text_dim)
        + bf16(lq1 * c_in)
        + bf16(lq1)
        + bf16(lq1)
        + bf16(lq2 * lq1 * 9)
        + f32b(lq2)
        + bf16(lq2)
        + bf16(d * lq2)
        + bf16(d)
        + f32b(d * 48 * 4)
        + f32b(d)
        + bf16(d * text_dim)
        + bf16(d)
        + bf16(d * d)
        + bf16(d)
        + bf16(d * freq)
        + bf16(d)
        + bf16(d * d)
        + bf16(d)
        + bf16(6 * d * d)
        + bf16(6 * d)
        + bf16(2 * d)
        + bf16(4 * out_ch * d)
        + bf16(4 * out_ch);
    let per_block = bf16(6 * d) + bf16(6 * d) + 8 * linear(d, d) + linear(f, d) + linear(d, f);
    assert_eq!(
        dit_weight_bytes(&arch, WeightFormat::Int8),
        fixed + arch.depth as u64 * per_block
    );
}

#[test]
fn still_image_single_frame_schedule_size_and_planning() {
    // Single frame: exactly one keyframe at frame 0 and one Flash window [0,0]
    // regardless of the configured interval (which must still be positive).
    for interval in [1usize, 7, 15, 1000] {
        let sched = still_image_schedule(13, 17, interval, 8).unwrap();
        assert_eq!(sched.keyframes, vec![0]);
        assert_eq!(
            sched.windows,
            vec![FlashWindow {
                first: 0,
                last: 0,
                emit_first: true
            }]
        );
        assert_eq!(sched.windows[0].emitted_frames(), 1);
        // Latent grid rounds odd dimensions up to the latent stride (16 for x2).
        assert_eq!((sched.h_lat, sched.w_lat), (2, 4));
    }
    assert!(still_image_schedule(13, 17, 0, 8).is_err());
    assert!(still_image_schedule(0, 17, 15, 8).is_err());
    // x4 checkpoint uses latent_stride 4 => stride 8 for latent sizing.
    let x4 = still_image_schedule(13, 17, 15, 4).unwrap();
    assert_eq!((x4.h_lat, x4.w_lat), (4, 6));

    // Exact x2/x4 output dimensions without the video even-dimension mask.
    assert_eq!(still_image_output_size(17, 13, 2).unwrap(), (34, 26));
    assert_eq!(still_image_output_size(17, 13, 4).unwrap(), (68, 52));
    assert_eq!(still_image_output_size(1, 1, 2).unwrap(), (2, 2));
    assert_eq!(still_image_output_size(736, 1312, 2).unwrap(), (1472, 2624));
    assert!(still_image_output_size(0, 13, 2).is_err());
    assert!(still_image_output_size(17, 0, 4).is_err());
    assert!(still_image_output_size(17, 13, 1).is_err());
    assert!(still_image_output_size(17, 13, 3).is_err());
    assert!(still_image_output_size(u32::MAX, 1, 2).is_err());
    assert_eq!(STILL_IMAGE_EXTENSIONS, ["png", "jpg", "jpeg", "webp"]);

    // Memory plan for a one-frame clip reuses the existing RelayVSR planner:
    // one keyframe, no multi-chunk KV cache, latent grid from ceil-to-stride.
    let arch = ArchConfig::default();
    let flash = FlashConfig::default();
    let one = plan_for_budget(&arch, &flash, WeightFormat::Int8, 13, 17, 1, 15, None).unwrap();
    assert_eq!(one.keyframes, 1);
    assert_eq!(one.chunk_frames, 1);
    assert!(!one.multi_chunk);
    assert_eq!(one.dit_state_bytes, 0);
    assert_eq!((one.h_lat, one.w_lat, one.hp, one.wp), (2, 4, 1, 2));
    let small = plan_memory(
        &arch,
        &flash,
        WeightFormat::Int8,
        13,
        17,
        1,
        15,
        8192,
        8192,
        4096,
    )
    .unwrap();
    assert_eq!(small, one);
    assert_eq!(
        one.peak_bytes,
        one.dit_total_bytes.max(one.flash_total_bytes) + WORKSPACE_RESERVE_BYTES
    );
    // Budget enforcement works for the one-frame plan too.
    let min = plan_for_budget(
        &arch,
        &flash,
        WeightFormat::Int8,
        13,
        17,
        1,
        15,
        Some(one.peak_bytes),
    )
    .unwrap();
    assert!(min.peak_bytes <= one.peak_bytes);
    let err = plan_for_budget(
        &arch,
        &flash,
        WeightFormat::Int8,
        13,
        17,
        1,
        15,
        Some(1 << 20),
    )
    .unwrap_err();
    assert!(err.contains("insufficient VRAM budget"), "{err}");
    let full = plan_memory(
        &arch,
        &flash,
        WeightFormat::Int8,
        736,
        1312,
        73,
        15,
        8192,
        8192,
        4096,
    )
    .unwrap();
    assert_eq!(full.keyframes, 6);
    assert!(one.dit_io_bytes < full.dit_io_bytes);
    assert!(one.rows_max < full.rows_max);
}
