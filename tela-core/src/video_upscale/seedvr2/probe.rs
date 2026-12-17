//! Strict checkpoint header probing for SeedVR2 DiT and EMA VAE.
//!
//! Header checks mirror `reference/tela/native/src/models/seedvr2/options.cpp`
//! (`probe_arch` / `verify_convrot_256`) plus a full tensor-manifest validator used
//! by loaders before allocating device memory.

use super::config::*;
use crate::safetensors::{Dtype, TensorMeta};
use crate::video_upscale::relayvsr::probe::StSource;
use serde_json::Value;

fn bad_ckpt(msg: impl Into<String>) -> SeedVr2Error {
    SeedVr2Error(format!("seedvr2 checkpoint: {}", msg.into()))
}

fn require_meta<'a, S: StSource>(st: &'a S, name: &str) -> Result<&'a TensorMeta, SeedVr2Error> {
    st.tensor_meta(name).map_err(|e| {
        SeedVr2Error(format!(
            "seedvr2 checkpoint: missing or unreadable tensor {name}: {e}"
        ))
    })
}

fn is_float_dtype(d: Dtype) -> bool {
    matches!(d, Dtype::F32 | Dtype::F16 | Dtype::BF16)
}

pub fn detect_prefix<S: StSource>(st: &S) -> Option<&'static str> {
    for pfx in ["", "model.diffusion_model.", "diffusion_model."] {
        let has_core = st.has_tensor(&format!("{pfx}vid_in.proj.weight"))
            && st.has_tensor(&format!("{pfx}positive_conditioning"))
            && st.has_tensor(&format!("{pfx}negative_conditioning"));
        let has_blk0 = st.has_tensor(&format!("{pfx}blocks.0.attn.proj_qkv.vid.weight"))
            || st.has_tensor(&format!("{pfx}blocks.0.attn.proj_qkv.all.weight"));
        if has_core && has_blk0 {
            return Some(pfx);
        }
    }
    None
}

/// Full ConvRot-256 INT8 validation for one linear matrix stem (without `.weight`).
pub fn verify_convrot_256<S: StSource>(
    st: &S,
    stem: &str,
    rows: usize,
    cols: usize,
) -> Result<(), SeedVr2Error> {
    if cols == 0 || cols % 256 != 0 {
        return Err(bad_ckpt(format!(
            "{stem}: INT8-ConvRot requires cols > 0 and divisible by 256 (got {cols})"
        )));
    }
    let wname = format!("{stem}.weight");
    let wm = require_meta(st, &wname)?;
    if wm.dtype != Dtype::I8 {
        return Err(bad_ckpt(format!(
            "{wname}: expected I8 for INT8-ConvRot checkpoint, got {:?}",
            wm.dtype
        )));
    }
    if wm.shape != [rows, cols] {
        return Err(bad_ckpt(format!(
            "{wname}: expected shape [{rows}, {cols}], got {:?}",
            wm.shape
        )));
    }
    let cq_name = format!("{stem}.comfy_quant");
    let cq = st
        .tensor_meta(&cq_name)
        .map_err(|e| bad_ckpt(format!("{cq_name}: {e}")))?;
    if cq.dtype != Dtype::U8 || cq.shape.len() != 1 {
        return Err(bad_ckpt(format!(
            "{cq_name}: must be 1D U8, got {:?} {:?}",
            cq.dtype, cq.shape
        )));
    }
    let bytes = cq.end.saturating_sub(cq.start);
    if bytes == 0 || bytes > 4096 {
        return Err(bad_ckpt(format!(
            "{cq_name}: must contain 1..4096 bytes, got {bytes}"
        )));
    }
    let raw = st
        .tensor_bytes(&cq_name)
        .map_err(|e| bad_ckpt(format!("{cq_name}: {e}")))?;
    let j: Value = serde_json::from_slice(raw)
        .map_err(|e| bad_ckpt(format!("{cq_name}: invalid JSON: {e}")))?;
    let obj = j
        .as_object()
        .ok_or_else(|| bad_ckpt(format!("{cq_name}: not a JSON object")))?;
    match obj.get("format").and_then(Value::as_str) {
        Some("int8_tensorwise") => {}
        Some(other) => {
            return Err(bad_ckpt(format!(
                "{cq_name}: uses unsupported format '{other}' (expected 'int8_tensorwise')"
            )))
        }
        None => return Err(bad_ckpt(format!("{cq_name}: missing string 'format'"))),
    }
    if obj.get("convrot").and_then(Value::as_bool) != Some(true) {
        return Err(bad_ckpt(format!("{cq_name}: requires convrot=true")));
    }
    if obj.get("convrot_groupsize").and_then(Value::as_i64) != Some(256) {
        return Err(bad_ckpt(format!(
            "{cq_name}: requires convrot_groupsize=256"
        )));
    }
    let sname = format!("{stem}.weight_scale");
    let sm = st
        .tensor_meta(&sname)
        .map_err(|e| bad_ckpt(format!("{sname}: {e}")))?;
    if sm.dtype != Dtype::F32 {
        return Err(bad_ckpt(format!(
            "{sname}: must be F32, got {:?}",
            sm.dtype
        )));
    }
    let sh = sm.shape.as_slice();
    let is_scalar = sh.is_empty() || sh == [1] || sh == [1, 1];
    let is_row = sh == [rows] || sh == [rows, 1];
    if !is_scalar && !is_row {
        return Err(bad_ckpt(format!(
            "{sname}: unsupported shape {:?} for rows={rows}",
            sm.shape
        )));
    }
    let sraw = st
        .tensor_bytes(&sname)
        .map_err(|e| bad_ckpt(format!("{sname}: {e}")))?;
    let want = if is_scalar { 1 } else { rows };
    if sraw.len() != want * 4 {
        return Err(bad_ckpt(format!(
            "{sname}: unexpected byte size {} (expected {})",
            sraw.len(),
            want * 4
        )));
    }
    for c in sraw.chunks_exact(4) {
        let v = f32::from_le_bytes(c.try_into().unwrap());
        if !v.is_finite() || v <= 0.0 {
            return Err(bad_ckpt(format!(
                "{sname}: scale must be finite and positive"
            )));
        }
    }
    Ok(())
}

fn require_shape_any<S: StSource>(
    st: &S,
    name: &str,
    shapes: &[Vec<usize>],
    float: bool,
) -> Result<(), SeedVr2Error> {
    let m = require_meta(st, name)?;
    if !shapes.iter().any(|s| s.as_slice() == m.shape.as_slice()) {
        let want = shapes
            .iter()
            .map(|s| format!("{s:?}"))
            .collect::<Vec<_>>()
            .join(" or ");
        return Err(bad_ckpt(format!(
            "{name}: expected shape {want}, got {:?}",
            m.shape
        )));
    }
    if float && !is_float_dtype(m.dtype) {
        return Err(bad_ckpt(format!(
            "{name}: expected float tensor, got {:?}",
            m.dtype
        )));
    }
    if m.end.saturating_sub(m.start) != m.numel().saturating_mul(m.dtype.size()) {
        return Err(bad_ckpt(format!(
            "{name}: byte length does not match shape/dtype"
        )));
    }
    Ok(())
}

fn require_shape<S: StSource>(
    st: &S,
    name: &str,
    shape: &[usize],
    float: bool,
) -> Result<(), SeedVr2Error> {
    require_shape_any(st, name, &[shape.to_vec()], float)
}

/// Probe a SeedVR2 DiT checkpoint header. Returns `Ok(None)` when the required
/// SeedVR2 markers are absent (not this model family). Mirrors reference `probe_arch`.
pub fn probe_arch<S: StSource>(st: &S) -> Result<Option<ArchConfig>, SeedVr2Error> {
    let Some(pfx) = detect_prefix(st) else {
        return Ok(None);
    };
    let mut cfg = ArchConfig::default();
    let p = |name: &str| format!("{pfx}{name}");
    cfg.prefix = pfx.to_string();

    let vid_in = require_meta(st, &p("vid_in.proj.weight"))?;
    if vid_in.shape.len() != 2 || vid_in.shape[1] != K_VID_IN_PATCH_COLS as usize {
        return Err(bad_ckpt("vid_in.proj.weight must have shape [D, 132]"));
    }
    cfg.dim = vid_in.shape[0] as i32;
    if cfg.dim <= 0 {
        return Err(bad_ckpt("invalid vid_in dim"));
    }
    let d = cfg.dim as usize;

    let vid_out = require_meta(st, &p("vid_out.proj.weight"))?;
    if vid_out.shape != [K_VID_OUT_PATCH_ROWS as usize, d] {
        return Err(bad_ckpt("vid_out.proj.weight must have shape [64, D]"));
    }
    let txt_in = require_meta(st, &p("txt_in.weight"))?;
    if txt_in.shape != [d, K_TXT_IN_DIM as usize] {
        return Err(bad_ckpt("txt_in.weight must have shape [D, 5120]"));
    }
    let emb_out = require_meta(st, &p("emb_in.proj_out.weight"))?;
    if emb_out.shape != [6 * d, d] {
        return Err(bad_ckpt("emb_in.proj_out.weight must have shape [6*D, D]"));
    }
    let pos = require_meta(st, &p("positive_conditioning"))?;
    if pos.shape.len() != 2 || pos.shape[1] != K_TXT_IN_DIM as usize || pos.shape[0] == 0 {
        return Err(bad_ckpt("positive_conditioning must have shape [L, 5120]"));
    }
    let neg = require_meta(st, &p("negative_conditioning"))?;
    if neg.shape.len() != 2 || neg.shape[1] != K_TXT_IN_DIM as usize || neg.shape[0] == 0 {
        return Err(bad_ckpt("negative_conditioning must have shape [L, 5120]"));
    }
    cfg.pos_txt_len = pos.shape[0] as i32;
    cfg.neg_txt_len = neg.shape[0] as i32;

    while st.has_tensor(&p(&format!("blocks.{}.attn.rope.rope.freqs", cfg.depth))) {
        cfg.depth += 1;
    }
    if cfg.depth <= 0 {
        return Err(bad_ckpt(
            "no contiguous blocks.<i>.attn.rope.rope.freqs found",
        ));
    }
    cfg.mm_layers = cfg.depth;
    for i in 0..cfg.depth {
        if st.has_tensor(&p(&format!("blocks.{i}.attn.proj_qkv.all.weight"))) {
            cfg.mm_layers = i;
            break;
        }
    }
    let b0 = if cfg.mm_layers > 0 { "vid" } else { "all" };
    let nq0 = require_meta(st, &p(&format!("blocks.0.attn.norm_q.{b0}.weight")))?;
    if nq0.shape.len() != 1 || nq0.shape[0] == 0 {
        return Err(bad_ckpt("invalid norm_q weight shape"));
    }
    cfg.head_dim = nq0.shape[0] as i32;
    if cfg.dim % cfg.head_dim != 0 {
        return Err(bad_ckpt("dim must be divisible by head_dim"));
    }
    cfg.heads = cfg.dim / cfg.head_dim;

    let freqs0 = require_meta(st, &p("blocks.0.attn.rope.rope.freqs"))?;
    if freqs0.shape.len() != 1 || freqs0.shape[0] == 0 {
        return Err(bad_ckpt("invalid rope freqs shape"));
    }
    cfg.rope_freqs_per_axis = freqs0.shape[0] as i32;
    cfg.rot_dim = 6 * cfg.rope_freqs_per_axis;
    if cfg.rot_dim > cfg.head_dim {
        return Err(bad_ckpt("rot_dim exceeds head_dim"));
    }
    cfg.rope_kind = if cfg.dim == K_DIM_7B || cfg.rope_freqs_per_axis == 10 {
        RopeKind::Pixel3d
    } else {
        RopeKind::MmLang3d
    };

    let has_gate = st.has_tensor(&p(&format!("blocks.0.mlp.{b0}.proj_in_gate.weight")));
    cfg.mlp_kind = if has_gate {
        MlpKind::Swiglu
    } else {
        MlpKind::GeluTanh
    };
    let mlp_in = require_meta(st, &p(&format!("blocks.0.mlp.{b0}.proj_in.weight")))?;
    if mlp_in.shape.len() != 2 || mlp_in.shape[1] != d || mlp_in.shape[0] == 0 {
        return Err(bad_ckpt("invalid blocks.0.mlp proj_in shape"));
    }
    cfg.mlp_hidden = mlp_in.shape[0] as i32;

    cfg.has_vid_out_norm = st.has_tensor(&p("vid_out_norm.weight"));
    if cfg.has_vid_out_norm {
        require_meta(st, &p("vid_out_ada.out_scale"))?;
        require_meta(st, &p("vid_out_ada.out_shift"))?;
    }
    cfg.is_last_layer_vid_only = cfg.dim != K_DIM_7B;

    let qkv0_name = p(&format!("blocks.0.attn.proj_qkv.{b0}.weight"));
    let qkv0 = require_meta(st, &qkv0_name)?;
    match qkv0.dtype {
        Dtype::I8 => {
            cfg.weight_format = WeightFormat::Int8;
            let h = cfg.mlp_hidden as usize;
            for i in 0..cfg.depth {
                let bp = p(&format!("blocks.{i}."));
                let shared = i >= cfg.mm_layers;
                let last_vid = i == cfg.depth - 1 && cfg.is_last_layer_vid_only;
                let attn_br: &[&str] = if shared { &["all"] } else { &["vid", "txt"] };
                let mlp_br: &[&str] = if shared {
                    &["all"]
                } else if last_vid {
                    &["vid"]
                } else {
                    &["vid", "txt"]
                };
                for b in attn_br {
                    verify_convrot_256(st, &format!("{bp}attn.proj_qkv.{b}"), 3 * d, d)?;
                    verify_convrot_256(st, &format!("{bp}attn.proj_out.{b}"), d, d)?;
                }
                for b in mlp_br {
                    if cfg.mlp_kind == MlpKind::Swiglu {
                        verify_convrot_256(st, &format!("{bp}mlp.{b}.proj_in_gate"), h, d)?;
                    }
                    verify_convrot_256(st, &format!("{bp}mlp.{b}.proj_in"), h, d)?;
                    verify_convrot_256(st, &format!("{bp}mlp.{b}.proj_out"), d, h)?;
                }
            }
        }
        Dtype::F16 | Dtype::BF16 | Dtype::F32 => {
            cfg.weight_format = WeightFormat::Bf16;
        }
        other => {
            return Err(bad_ckpt(format!("unsupported weight dtype {other:?}")));
        }
    }
    Ok(Some(cfg))
}

/// Validate every tensor the DiT loader will read. Called by the engine `prepare`
/// path so a structurally incomplete checkpoint fails before device allocation.
pub fn validate_dit_tensors<S: StSource>(st: &S, cfg: &ArchConfig) -> Result<(), SeedVr2Error> {
    let p = |name: &str| format!("{}{name}", cfg.prefix);
    let d = cfg.dim as usize;
    let hd = cfg.head_dim as usize;
    let h = cfg.mlp_hidden as usize;
    let pos = cfg.pos_txt_len as usize;
    let neg = cfg.neg_txt_len as usize;
    require_shape(
        st,
        &p("positive_conditioning"),
        &[pos, K_TXT_IN_DIM as usize],
        true,
    )?;
    require_shape(
        st,
        &p("negative_conditioning"),
        &[neg, K_TXT_IN_DIM as usize],
        true,
    )?;
    require_shape(
        st,
        &p("vid_in.proj.weight"),
        &[d, K_VID_IN_PATCH_COLS as usize],
        true,
    )?;
    require_shape(st, &p("vid_in.proj.bias"), &[d], true)?;
    require_shape(st, &p("txt_in.weight"), &[d, K_TXT_IN_DIM as usize], true)?;
    require_shape(st, &p("txt_in.bias"), &[d], true)?;
    require_shape(
        st,
        &p("emb_in.proj_in.weight"),
        &[d, K_SINUSOIDAL_DIM as usize],
        true,
    )?;
    require_shape(st, &p("emb_in.proj_in.bias"), &[d], true)?;
    require_shape(st, &p("emb_in.proj_hid.weight"), &[d, d], true)?;
    require_shape(st, &p("emb_in.proj_hid.bias"), &[d], true)?;
    require_shape(st, &p("emb_in.proj_out.weight"), &[6 * d, d], true)?;
    require_shape(st, &p("emb_in.proj_out.bias"), &[6 * d], true)?;
    require_shape(
        st,
        &p("vid_out.proj.weight"),
        &[K_VID_OUT_PATCH_ROWS as usize, d],
        true,
    )?;
    require_shape(
        st,
        &p("vid_out.proj.bias"),
        &[K_VID_OUT_PATCH_ROWS as usize],
        true,
    )?;
    if cfg.has_vid_out_norm {
        require_shape(st, &p("vid_out_norm.weight"), &[d], true)?;
        require_shape(st, &p("vid_out_ada.out_shift"), &[d], true)?;
        require_shape(st, &p("vid_out_ada.out_scale"), &[d], true)?;
    }
    require_shape(
        st,
        &p("blocks.0.attn.rope.rope.freqs"),
        &[cfg.rope_freqs_per_axis as usize],
        true,
    )?;
    let fc1_rows = cfg.fc1_rows() as usize;
    for i in 0..cfg.depth {
        let bp = p(&format!("blocks.{i}."));
        let (shared, last_vid) = cfg.block_branches(i);
        let branches: &[&str] = if shared { &["all"] } else { &["vid", "txt"] };
        for b in branches {
            let skip_mlp = !shared && last_vid && *b == "txt";
            let ap = format!("{bp}ada.{b}.");
            for n in [
                "attn_shift",
                "attn_scale",
                "attn_gate",
                "mlp_shift",
                "mlp_scale",
                "mlp_gate",
            ] {
                require_shape(st, &format!("{ap}{n}"), &[d], true)?;
            }
            require_shape(st, &format!("{bp}attn.norm_q.{b}.weight"), &[hd], true)?;
            require_shape(st, &format!("{bp}attn.norm_k.{b}.weight"), &[hd], true)?;
            require_shape(st, &format!("{bp}attn.proj_out.{b}.bias"), &[d], true)?;
            let lins: Vec<(String, usize, usize)> = if skip_mlp {
                vec![
                    (format!("{bp}attn.proj_qkv.{b}"), 3 * d, d),
                    (format!("{bp}attn.proj_out.{b}"), d, d),
                ]
            } else {
                let mut v = vec![
                    (format!("{bp}attn.proj_qkv.{b}"), 3 * d, d),
                    (format!("{bp}attn.proj_out.{b}"), d, d),
                    (format!("{bp}mlp.{b}.proj_in"), h, d),
                    (format!("{bp}mlp.{b}.proj_out"), d, h),
                ];
                if cfg.mlp_kind == MlpKind::Swiglu {
                    v.push((format!("{bp}mlp.{b}.proj_in_gate"), h, d));
                }
                v
            };
            for (stem, rows, cols) in lins {
                if cfg.weight_format == WeightFormat::Int8 {
                    verify_convrot_256(st, &stem, rows, cols)?;
                } else {
                    require_shape(st, &format!("{stem}.weight"), &[rows, cols], true)?;
                }
            }
            if !skip_mlp && cfg.mlp_kind == MlpKind::GeluTanh {
                require_shape(st, &format!("{bp}mlp.{b}.proj_in.bias"), &[h], true)?;
                require_shape(st, &format!("{bp}mlp.{b}.proj_out.bias"), &[d], true)?;
            }
        }
    }
    let _ = fc1_rows;
    Ok(())
}

/// Verify a SeedVR2 EMA VAE checkpoint header. Mirrors reference pipeline validation
/// (`encoder.conv_in.weight` and `decoder.conv_out.weight` must be present).
pub fn probe_vae<S: StSource>(st: &S) -> Result<(), SeedVr2Error> {
    if !st.has_tensor("encoder.conv_in.weight") || !st.has_tensor("decoder.conv_out.weight") {
        return Err(SeedVr2Error(
            "seedvr2 vae: not a valid SeedVR2 EMA VAE checkpoint (missing encoder.conv_in.weight or decoder.conv_out.weight)"
                .into(),
        ));
    }
    Ok(())
}

/// Validate all VAE encoder/decoder tensors the loader reads.
pub fn validate_vae_tensors<S: StSource>(st: &S) -> Result<(), SeedVr2Error> {
    probe_vae(st)?;
    // Each entry carries the canonical 5D conv shape plus, for 1x1x1 convs, the
    // equivalent 2D Linear `[co, ci]` shape. The real EMA VAE stores mid-block
    // attention projections (`to_q/to_k/to_v/to_out.0`) as 2D `[512, 512]`, and
    // the reference loader reads weights by element count (see
    // `reference/tela/native/src/models/seedvr2/vae_weights.cpp`), so both
    // layouts carry identical data.
    let mut need: Vec<(String, Vec<Vec<usize>>)> = Vec::new();
    fn add_norm(need: &mut Vec<(String, Vec<Vec<usize>>)>, name: &str, c: usize) {
        need.push((format!("{name}.weight"), vec![vec![c]]));
        need.push((format!("{name}.bias"), vec![vec![c]]));
    }
    fn add_conv(
        need: &mut Vec<(String, Vec<Vec<usize>>)>,
        name: &str,
        co: usize,
        ci: usize,
        kt: usize,
        kh: usize,
        kw: usize,
    ) {
        let mut shapes = vec![vec![co, ci, kt, kh, kw]];
        if kt == 1 && kh == 1 && kw == 1 {
            shapes.push(vec![co, ci]);
        }
        need.push((format!("{name}.weight"), shapes));
        need.push((format!("{name}.bias"), vec![vec![co]]));
    }
    fn add_resnet(need: &mut Vec<(String, Vec<Vec<usize>>)>, p: &str, ci: usize, co: usize) {
        add_norm(need, &format!("{p}.norm1"), ci);
        add_conv(need, &format!("{p}.conv1"), co, ci, 3, 3, 3);
        add_norm(need, &format!("{p}.norm2"), co);
        add_conv(need, &format!("{p}.conv2"), co, co, 3, 3, 3);
        if ci != co {
            add_conv(need, &format!("{p}.conv_shortcut"), co, ci, 1, 1, 1);
        }
    }
    fn add_mid(need: &mut Vec<(String, Vec<Vec<usize>>)>, p: &str, c: usize) {
        add_resnet(need, &format!("{p}.resnets.0"), c, c);
        add_norm(need, &format!("{p}.attentions.0.group_norm"), c);
        add_conv(need, &format!("{p}.attentions.0.to_q"), c, c, 1, 1, 1);
        add_conv(need, &format!("{p}.attentions.0.to_k"), c, c, 1, 1, 1);
        add_conv(need, &format!("{p}.attentions.0.to_v"), c, c, 1, 1, 1);
        add_conv(need, &format!("{p}.attentions.0.to_out.0"), c, c, 1, 1, 1);
        add_resnet(need, &format!("{p}.resnets.1"), c, c);
    }

    add_conv(
        &mut need,
        "encoder.conv_in",
        K_ENC_CH[0] as usize,
        3,
        3,
        3,
        3,
    );
    let mut ci = K_ENC_CH[0] as usize;
    for i in 0..4usize {
        let co = K_ENC_CH[i] as usize;
        let bp = format!("encoder.down_blocks.{i}");
        add_resnet(&mut need, &format!("{bp}.resnets.0"), ci, co);
        add_resnet(&mut need, &format!("{bp}.resnets.1"), co, co);
        if i < 3 {
            let kt = if i >= 1 { 3 } else { 1 };
            add_conv(
                &mut need,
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
    add_mid(&mut need, "encoder.mid_block", K_ENC_CH[3] as usize);
    add_norm(&mut need, "encoder.conv_norm_out", K_ENC_CH[3] as usize);
    add_conv(
        &mut need,
        "encoder.conv_out",
        2 * K_LATENT_CHANNELS as usize,
        K_ENC_CH[3] as usize,
        3,
        3,
        3,
    );

    add_conv(
        &mut need,
        "decoder.conv_in",
        K_DEC_CH[0] as usize,
        K_LATENT_CHANNELS as usize,
        3,
        3,
        3,
    );
    add_mid(&mut need, "decoder.mid_block", K_DEC_CH[0] as usize);
    ci = K_DEC_CH[0] as usize;
    for i in 0..4usize {
        let co = K_DEC_CH[i] as usize;
        let bp = format!("decoder.up_blocks.{i}");
        add_resnet(&mut need, &format!("{bp}.resnets.0"), ci, co);
        add_resnet(&mut need, &format!("{bp}.resnets.1"), co, co);
        add_resnet(&mut need, &format!("{bp}.resnets.2"), co, co);
        if i < 3 {
            let tr = if i < 2 { 2 } else { 1 };
            add_conv(
                &mut need,
                &format!("{bp}.upsamplers.0.upscale_conv"),
                co * 4 * tr,
                co,
                1,
                1,
                1,
            );
            add_conv(
                &mut need,
                &format!("{bp}.upsamplers.0.conv"),
                co,
                co,
                3,
                3,
                3,
            );
        }
        ci = co;
    }
    add_norm(&mut need, "decoder.conv_norm_out", K_DEC_CH[3] as usize);
    add_conv(
        &mut need,
        "decoder.conv_out",
        3,
        K_DEC_CH[3] as usize,
        3,
        3,
        3,
    );

    for (name, shapes) in need {
        require_shape_any(st, &name, &shapes, true)?;
    }
    Ok(())
}
