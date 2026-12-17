//! Host-side VRAM planner for RelayVSR DiT and Flash VAE phases.
//!
//! The planner mirrors the buffers the HIP engine allocates. Both phases are
//! sequential (DiT latent output is copied to host before Flash VAE weights are
//! loaded), so the peak is `max(dit_total, flash_total)` plus a fixed 256 MiB
//! allocator/workspace reserve.

use super::config::*;
use super::schedule::*;

pub const MLP_CHUNK_CANDIDATES: [usize; 5] = [8192, 4096, 2048, 1024, 512];
pub const FLASH_MLP_CHUNK_CANDIDATES: [usize; 4] = [8192, 4096, 2048, 1024];
pub const CONV_CHUNK_CANDIDATES: [usize; 4] = [4096, 2048, 1024, 512];
pub const WORKSPACE_RESERVE_BYTES: u64 = 256 << 20;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryPlan {
    pub mlp_chunk: usize,
    pub flash_mlp_chunk: usize,
    pub conv_chunk: usize,
    pub dit_im2col_rows: usize,
    pub flash_im2col_rows: usize,
    pub keyframes: usize,
    pub chunk_frames: usize,
    pub multi_chunk: bool,
    pub rows_max: usize,
    pub h_lat: usize,
    pub w_lat: usize,
    pub hp: usize,
    pub wp: usize,
    pub dit_weights_bytes: u64,
    pub dit_workspace_bytes: u64,
    pub dit_state_bytes: u64,
    pub dit_io_bytes: u64,
    pub dit_total_bytes: u64,
    pub flash_weights_bytes: u64,
    pub flash_state_bytes: u64,
    pub flash_scratch_bytes: u64,
    pub flash_total_bytes: u64,
    pub peak_bytes: u64,
}

fn bf16(n: usize) -> u64 {
    n as u64 * 2
}
fn f32b(n: usize) -> u64 {
    n as u64 * 4
}
fn f2(n: usize) -> u64 {
    n as u64 * 8
}

fn linear_bytes(rows: usize, cols: usize, fmt: WeightFormat) -> u64 {
    let w = match fmt {
        WeightFormat::Int8 => (rows as u64) * (cols as u64) + f32b(rows),
        WeightFormat::Bf16 => bf16(rows * cols),
    };
    w + bf16(rows)
}

pub fn dit_weight_bytes(arch: &ArchConfig, fmt: WeightFormat) -> u64 {
    let d = arch.dim as usize;
    let f = arch.ffn_dim as usize;
    let lq1 = arch.lq_hidden1 as usize;
    let lq2 = arch.lq_hidden2 as usize;
    let c_in = arch.lq_conv1_in();
    let text_len = arch.text_len as usize;
    let text_dim = arch.text_dim as usize;
    let freq = arch.freq_dim as usize;
    let mut b = 0u64;
    // fixed small weights
    b += bf16(text_len * text_dim);
    b += bf16(lq1 * c_in) + bf16(lq1) + bf16(lq1);
    b += bf16(lq2 * lq1 * 9) + f32b(lq2) + bf16(lq2);
    b += bf16(d * lq2) + bf16(d);
    b += f32b(d * 48 * 4) + f32b(d);
    b += bf16(d * text_dim) + bf16(d);
    b += bf16(d * d) + bf16(d);
    b += bf16(d * freq) + bf16(d);
    b += bf16(d * d) + bf16(d);
    b += bf16(6 * d * d) + bf16(6 * d);
    b += bf16(2 * d);
    b += bf16(4 * arch.out_channels as usize * d) + bf16(4 * arch.out_channels as usize);
    // blocks
    let per_block = bf16(6 * d)
        + bf16(6 * d)
        + 8 * linear_bytes(d, d, fmt)
        + linear_bytes(f, d, fmt)
        + linear_bytes(d, f, fmt);
    b + arch.depth as u64 * per_block
}

pub fn flash_weight_bytes(cfg: &FlashConfig) -> u64 {
    let d = cfg.dim as usize;
    let kv = cfg.kv_dim();
    let hd = cfg.hidden_dim as usize;
    let sh = cfg.spatial_head_dim as usize;
    let mut b = 0u64;
    b += bf16(64 * 3 * 9) + f32b(64);
    b += bf16(128 * 64 * 9) + f32b(128);
    b += bf16(128 * 128 * 9) + f32b(128);
    b += bf16(d * 128) + bf16(d) + bf16(d);
    b += bf16(d * cfg.latent_channels as usize) + bf16(d);
    b += bf16(d) + bf16(d) + bf16(d);
    b += bf16(sh * d) + bf16(sh);
    b += bf16(FLASH_RESIDUAL_CHANNELS as usize * sh) + bf16(FLASH_RESIDUAL_CHANNELS as usize);
    let qkv = d + 2 * kv;
    let per_block = bf16(d) * 2
        + bf16(qkv * d)
        + bf16(qkv)
        + bf16(qkv * d)
        + bf16(qkv)
        + bf16(cfg.head_dim as usize) * 2
        + bf16(d * d)
        + bf16(d)
        + bf16(2 * hd * d)
        + bf16(d * hd);
    b + cfg.depth as u64 * per_block
}

pub fn plan_memory(
    arch: &ArchConfig,
    flash: &FlashConfig,
    fmt: WeightFormat,
    h_in: usize,
    w_in: usize,
    frames: usize,
    interval: usize,
    mlp_chunk: usize,
    flash_mlp_chunk: usize,
    conv_chunk: usize,
) -> Result<MemoryPlan, String> {
    if frames == 0 || h_in == 0 || w_in == 0 || interval == 0 {
        return Err("plan_memory: non-positive frame or dimension".into());
    }
    if arch.upscale_factor != flash.upscale_factor {
        return Err("plan_memory: DiT and Flash VAE scales differ".into());
    }
    let kf = relay_keyframes(frames, interval)?;
    let num_kf = kf.len();
    let (h_lat, w_lat) = relay_latent_size(h_in, w_in, arch.latent_stride)?;
    let hp = h_lat / 2;
    let wp = w_lat / 2;
    let chunk = relay_chunk_size(num_kf, hp, wp)?;
    let multi_chunk = num_kf > chunk;
    let rows_max = chunk * hp * wp;
    let d = arch.dim as usize;
    let ffn = arch.ffn_dim as usize;
    let lq1 = arch.lq_hidden1 as usize;
    let lq2 = arch.lq_hidden2 as usize;
    let lq_c_in = arch.lq_conv1_in();
    let text_len = arch.text_len as usize;
    let past_rows = if multi_chunk {
        (WAN_CONTEXT_FRAMES - 1) as usize * hp * wp
    } else {
        0
    };

    let dit_weights_bytes = dit_weight_bytes(arch, fmt);

    // DiT I/O (persistent for the DiT phase)
    let z_elems = num_kf * h_lat * w_lat * arch.out_channels as usize;
    let rope_rows = num_kf * hp * wp;
    let mut dit_io_bytes = 0u64;
    dit_io_bytes += (num_kf * h_in * w_in * 3) as u64; // keyframe RGB u8
    dit_io_bytes += f32b(z_elems); // x1
    dit_io_bytes += bf16(z_elems); // z0
    dit_io_bytes += f2(rope_rows * arch.rope_pairs()); // DiT rope table
    dit_io_bytes += bf16(arch.freq_dim as usize);
    dit_io_bytes += bf16(d) + bf16(6 * d); // e_dev/e0_dev
    dit_io_bytes += bf16(text_len * d); // context
    dit_io_bytes += f32b(arch.depth as usize * 6 * d); // staged mods
    dit_io_bytes += f32b(2 * d); // head shift/scale

    // DiT scratch workspace (sum of distinct allocations)
    let lq_rows = chunk * h_lat * w_lat;
    let mut ws = 0u64;
    ws += bf16(rows_max * d); // hidden
    ws += bf16(rows_max * d); // q
    ws += bf16(rows_max * d); // k
    ws += bf16(rows_max * d); // v
    ws += bf16(rows_max * d); // shared sa_out / norm temp
    ws += bf16(text_len * d) * 2; // k_c, v_c
    ws += bf16(rows_max * 4 * arch.out_channels as usize); // head_out
                                                           // int8 coded activation buffers
    let coded_rows = rows_max.max(text_len);
    let fc_chunk = mlp_chunk.min(rows_max.max(1));
    if fmt == WeightFormat::Int8 {
        ws += coded_rows as u64 * d as u64 + f32b(coded_rows); // self-attn / cross-attn coded
        ws += fc_chunk as u64 * ffn.max(d) as u64 + f32b(fc_chunk); // fc1 quantized (gelu fused) / fc1 input
        if arch.weight_format != WeightFormat::Int8 {
            // On-the-fly INT8 weight quantisation stages one bf16 matrix at a time.
            ws += bf16((d * d).max(ffn * d));
        }
    }
    // FFN fc1 bf16 output chunk and norm chunk temp (norm uses sa_out; fc1 needed for both formats)
    ws += bf16(fc_chunk * ffn);
    // lq preprocessing buffers
    ws += bf16(lq_rows * lq_c_in); // unshuffle
    ws += bf16(lq_rows * lq1); // conv1 out
    ws += bf16(rows_max * lq2); // conv2 out
    ws += f32b(rows_max * 4 * arch.out_channels as usize); // patch_in
                                                           // conv2 im2col chunk buffer: only the rows actually visited by a chunk are needed.
    let dit_im2col_rows = conv_chunk.min(rows_max);
    ws += bf16(dit_im2col_rows * 9 * lq1);
    // temporal past dequant buffers
    if multi_chunk {
        ws += bf16(past_rows * d) * 2;
    }

    // KV cache is persistent only for multi-chunk forwards
    let kv_cache_bytes = if multi_chunk {
        let per_block_codes = 2 * (3 * hp * wp * d) as u64; // int8
        let per_block_scales = 2 * bf16(3 * hp * wp * arch.heads as usize);
        arch.depth as u64 * (per_block_codes + per_block_scales)
    } else {
        0
    };
    let dit_workspace_bytes = ws;
    let dit_state_bytes = kv_cache_bytes;
    let dit_total_bytes = dit_weights_bytes + dit_workspace_bytes + dit_state_bytes + dit_io_bytes;

    // Flash VAE phase
    let fws = flash_weight_bytes(flash);
    let fd = flash.dim as usize;
    let fkv = flash.kv_dim();
    let rows = h_lat * w_lat;
    let h_lq = h_lat * flash.latent_stride as usize;
    let w_lq = w_lat * flash.latent_stride as usize;
    let h1 = h_lq / 2;
    let w1 = w_lq / 2;
    let h2 = h1 / 2;
    let w2 = w1 / 2;
    let rows2 = h2 * w2;
    let out_h = h_in * flash.upscale_factor as usize;
    let out_w = w_in * flash.upscale_factor as usize;
    let hd = flash.hidden_dim as usize;
    let sh = flash.spatial_head_dim as usize;
    // build_flash_rope_3d returns rows * (head_dim/2) pairs (32 for head_dim 64).
    let fs_state = f2(rows * (flash.head_dim as usize / 2)) * 2 + {
        let mut s = 0u64;
        s += bf16(rows * flash.latent_channels as usize); // z0_kf
        s += (h_in * w_in * 3) as u64; // u8_in
        s += bf16(h_lq * w_lq * 3); // lr_padded
        s += (out_h * out_w * 3) as u64; // u8_out
        s += flash.depth as u64 * 2 * 2 * bf16(rows * fkv); // cond slots k/v
        s += flash.depth as u64 * 2 * 2 * bf16(rows * fkv); // hist slots k/v
        s
    };
    let fchunk = flash_mlp_chunk.min(rows.max(1));
    let mut fs = 0u64;
    fs += bf16(rows * fd); // x
    fs += bf16(rows * (fd + 2 * fkv)); // qkv
    fs += bf16(rows * fd); // q
    fs += bf16(rows * fkv) * 2; // k_curr_rot, k_past_rot
    fs += bf16(rows * fd); // shared u/attn y
    fs += bf16(fchunk * fd); // ffn norm chunk
    fs += bf16(fchunk * 2 * hd); // gate_up chunk
    fs += bf16(fchunk * hd); // swiglu chunk
    fs += bf16(h1 * w1 * 64); // c0
    fs += bf16(h2 * w2 * 128); // c2
    fs += bf16(rows * 128); // c4
    let flash_im2col_rows = conv_chunk.min(rows.max(rows2));
    fs += bf16(flash_im2col_rows * 9 * 128); // shared conv2/conv4 im2col
    fs += bf16(rows * sh); // spatial head
    fs += bf16(rows * FLASH_RESIDUAL_CHANNELS as usize); // residual projection
    let flash_weights_bytes = fws;
    let flash_state_bytes = fs_state;
    let flash_scratch_bytes = fs;
    let flash_total_bytes = fws + fs_state + fs;

    let peak_bytes = dit_total_bytes.max(flash_total_bytes) + WORKSPACE_RESERVE_BYTES;
    Ok(MemoryPlan {
        mlp_chunk,
        flash_mlp_chunk,
        conv_chunk,
        dit_im2col_rows,
        flash_im2col_rows,
        keyframes: num_kf,
        chunk_frames: chunk,
        multi_chunk,
        rows_max,
        h_lat,
        w_lat,
        hp,
        wp,
        dit_weights_bytes,
        dit_workspace_bytes,
        dit_state_bytes,
        dit_io_bytes,
        dit_total_bytes,
        flash_weights_bytes,
        flash_state_bytes,
        flash_scratch_bytes,
        flash_total_bytes,
        peak_bytes,
    })
}

/// Pick the largest candidate MLP/chunk sizes that keep `peak_bytes` within
/// `budget_bytes` (when `budget_bytes` is `Some`). Fails if even the smallest
/// chunking does not fit.
pub fn plan_for_budget(
    arch: &ArchConfig,
    flash: &FlashConfig,
    fmt: WeightFormat,
    h_in: usize,
    w_in: usize,
    frames: usize,
    interval: usize,
    budget_bytes: Option<u64>,
) -> Result<MemoryPlan, String> {
    let mut last: Option<MemoryPlan> = None;
    for &mlp in &MLP_CHUNK_CANDIDATES {
        for &fmlp in &FLASH_MLP_CHUNK_CANDIDATES {
            for &conv in &CONV_CHUNK_CANDIDATES {
                let p = plan_memory(
                    arch, flash, fmt, h_in, w_in, frames, interval, mlp, fmlp, conv,
                )?;
                if budget_bytes.is_none_or(|b| p.peak_bytes <= b) {
                    return Ok(p);
                }
                last = Some(p);
            }
        }
    }
    let p = last.unwrap();
    Err(format!(
        "insufficient VRAM budget: RelayVSR requires at least {} MiB (DiT {} MiB, Flash VAE {} MiB, reserve {} MiB), budget {} MiB",
        p.peak_bytes >> 20,
        p.dit_total_bytes >> 20,
        p.flash_total_bytes >> 20,
        WORKSPACE_RESERVE_BYTES >> 20,
        budget_bytes.unwrap_or(0) >> 20
    ))
}
