//! Host-side preflight planner for SeedVR2 DiT + EMA VAE memory, tiling and
//! temporal chunking. Mirrors the reference formulas in
//! `models/seedvr2/{pipeline,dit_weights,vae}.cpp` and `models/common/vram.cpp`.

use super::config::*;
use super::window::{make_temporal_chunks, pick_auto_tile_grid, TemporalChunk, TileRange};

pub const WORKSPACE_RESERVE_BYTES: u64 = 128 << 20;
pub const VAE_TILE_BUDGET_PERCENT: u64 = 88;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingPlan {
    pub resident_layers: i32,
    pub ring_slots: i32,
}

fn sat_add(a: u64, b: u64) -> u64 {
    a.saturating_add(b)
}

fn round_up(v: u64, align: u64) -> u64 {
    if align <= 1 {
        v
    } else {
        v.div_ceil(align) * align
    }
}

/// Reference `pick_auto_batch_frames` from `pipeline.cpp`.
pub fn pick_auto_batch_frames(
    t_lat: i32,
    h_lat: i32,
    w_lat: i32,
    dim: i32,
    usable_bytes: u64,
) -> i32 {
    let t_pixel = 4 * (t_lat - 1) + 1;
    let tok_per_frame = (h_lat / 2) as u64 * (w_lat / 2) as u64;
    let bytes_per_lat_frame = tok_per_frame
        .saturating_mul(dim as u64)
        .saturating_mul(16)
        .saturating_add(32u64 << 20);
    let act_budget = if usable_bytes > (512u64 << 20) {
        (usable_bytes * 65) / 100
    } else {
        256u64 << 20
    };
    let max_lat = (act_budget / bytes_per_lat_frame.max(1)).max(1) as i32;
    if t_lat <= max_lat {
        return 0;
    }
    let clamped_lat = t_lat.min(max_lat.max(1));
    t_pixel.min(4 * (clamped_lat - 1) + 1)
}

/// Simplified port of reference `vram::pick_ring_plan` (PCIe 24 GB/s, 4 ms block time).
pub fn pick_ring_plan(avail_bytes: u64, layer_bytes: &[u64], ring_slot_bytes: u64) -> RingPlan {
    let n = layer_bytes.len();
    if n == 0 {
        return RingPlan {
            resident_layers: 0,
            ring_slots: 0,
        };
    }
    let total: u64 = layer_bytes.iter().copied().fold(0u64, sat_add);
    if total <= avail_bytes {
        return RingPlan {
            resident_layers: n as i32,
            ring_slots: 0,
        };
    }
    let dma_ms = ring_slot_bytes as f64 / (24.0 * 1e6);
    let stall_ms = (dma_ms - 4.0).max(0.15 * dma_ms);
    let mut best: Option<(f64, RingPlan)> = None;
    const EXTRA_MS: [f64; 2] = [0.0, 50.0];
    const RING_FACTOR: [u64; 2] = [2, 1];
    for idx in 0..2 {
        let ring_bytes = sat_add(ring_slot_bytes.saturating_mul(RING_FACTOR[idx]), 0);
        if ring_bytes > avail_bytes {
            continue;
        }
        let budget = avail_bytes - ring_bytes;
        let mut acc = 0u64;
        let mut r = 0usize;
        for &b in layer_bytes {
            let next = sat_add(acc, b);
            if next > budget {
                break;
            }
            acc = next;
            r += 1;
        }
        if r >= n {
            return RingPlan {
                resident_layers: n as i32,
                ring_slots: 0,
            };
        }
        let score = EXTRA_MS[idx] + (n - r) as f64 * (stall_ms + 4.0);
        let cand = RingPlan {
            resident_layers: r as i32,
            ring_slots: if idx == 0 { 2 } else { 1 },
        };
        if best.as_ref().is_none_or(|(s, _)| score < *s) {
            best = Some((score, cand));
        }
    }
    best.map(|(_, p)| p).unwrap_or(RingPlan {
        resident_layers: 0,
        ring_slots: 1,
    })
}

fn linear_bytes(rows: u64, cols: u64, fmt: WeightFormat, has_bias: bool) -> u64 {
    let w = match fmt {
        WeightFormat::Int8 => rows * cols + rows * 4,
        WeightFormat::Bf16 => rows * cols * 2,
    };
    w + if has_bias { rows * 2 } else { 0 }
}

/// Byte offsets for one branch of a DiT block (reference `BranchOffsets`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BranchOffsets {
    pub attn_shift: u64,
    pub attn_scale: u64,
    pub attn_gate: u64,
    pub mlp_shift: u64,
    pub mlp_scale: u64,
    pub mlp_gate: u64,
    pub norm_q: u64,
    pub norm_k: u64,
    pub qkv_w: u64,
    pub qkv_scale: u64,
    pub out_w: u64,
    pub out_scale: u64,
    pub out_bias: u64,
    pub fc1_w: u64,
    pub fc1_scale: u64,
    pub fc1_bias: u64,
    pub fc2_w: u64,
    pub fc2_scale: u64,
    pub fc2_bias: u64,
    pub has_mlp_bias: bool,
}

/// Exact block arena layout shared by the host planner and the HIP weight loader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BlockLayout {
    pub shared: bool,
    pub last_vid_only: bool,
    pub vid: BranchOffsets,
    pub txt: BranchOffsets,
    pub bytes: u64,
}

fn advance(cur: &mut u64, bytes: u64, align: u64) -> u64 {
    *cur = round_up(*cur, align);
    let off = *cur;
    *cur = sat_add(*cur, bytes);
    off
}

fn layout_branch_into(
    arch: &ArchConfig,
    fmt: WeightFormat,
    skip_mlp: bool,
    cur: &mut u64,
) -> BranchOffsets {
    let d = arch.dim as u64;
    let hd = arch.head_dim as u64;
    let h = arch.mlp_hidden as u64;
    let is_i8 = fmt == WeightFormat::Int8;
    let mut o = BranchOffsets::default();
    o.attn_shift = advance(cur, d * 2, 256);
    o.attn_scale = advance(cur, d * 2, 256);
    o.attn_gate = advance(cur, d * 2, 256);
    o.mlp_shift = advance(cur, d * 2, 256);
    o.mlp_scale = advance(cur, d * 2, 256);
    o.mlp_gate = advance(cur, d * 2, 256);
    o.norm_q = advance(cur, hd * 2, 256);
    o.norm_k = advance(cur, hd * 2, 256);
    o.qkv_w = advance(cur, 3 * d * d * if is_i8 { 1 } else { 2 }, 256);
    if is_i8 {
        o.qkv_scale = advance(cur, 3 * d * 4, 256);
    }
    o.out_w = advance(cur, d * d * if is_i8 { 1 } else { 2 }, 256);
    if is_i8 {
        o.out_scale = advance(cur, d * 4, 256);
    }
    o.out_bias = advance(cur, d * 2, 256);
    if skip_mlp {
        return o;
    }
    let fc1_rows = arch.fc1_rows() as u64;
    o.fc1_w = advance(cur, fc1_rows * d * if is_i8 { 1 } else { 2 }, 256);
    if is_i8 {
        o.fc1_scale = advance(cur, fc1_rows * 4, 256);
    }
    o.has_mlp_bias = arch.mlp_kind == MlpKind::GeluTanh;
    if o.has_mlp_bias {
        o.fc1_bias = advance(cur, fc1_rows * 2, 256);
    }
    o.fc2_w = advance(cur, d * h * if is_i8 { 1 } else { 2 }, 256);
    if is_i8 {
        o.fc2_scale = advance(cur, d * 4, 256);
    }
    if o.has_mlp_bias {
        o.fc2_bias = advance(cur, d * 2, 256);
    }
    o
}

/// Layout a single DiT block arena. Shared blocks (i >= mm_layers) reuse one
/// `all`-branch; non-shared blocks store vid and txt branches; the final 3B
/// block skips the txt MLP.
pub fn layout_block(arch: &ArchConfig, fmt: WeightFormat, block_idx: i32) -> BlockLayout {
    let (shared, last_vid) = arch.block_branches(block_idx);
    let mut cur = 0u64;
    let vid = layout_branch_into(arch, fmt, false, &mut cur);
    let mut txt = BranchOffsets::default();
    if !shared {
        txt = layout_branch_into(arch, fmt, last_vid, &mut cur);
    }
    BlockLayout {
        shared,
        last_vid_only: last_vid,
        vid,
        txt,
        bytes: round_up(cur, 256),
    }
}

/// Per-branch weight bytes for one DiT block (aligned arena layout).
pub fn branch_weight_bytes(arch: &ArchConfig, fmt: WeightFormat, skip_mlp: bool) -> u64 {
    let mut cur = 0u64;
    let _ = layout_branch_into(arch, fmt, skip_mlp, &mut cur);
    round_up(cur, 256)
}

/// Exact DiT block arena bytes used by planner and HIP weight loader.
pub fn block_weight_bytes(arch: &ArchConfig, fmt: WeightFormat, block_idx: i32) -> u64 {
    layout_block(arch, fmt, block_idx).bytes
}

pub fn fixed_weight_bytes(arch: &ArchConfig) -> u64 {
    let d = arch.dim as u64;
    let mut b = 0u64;
    b = sat_add(
        b,
        (arch.pos_txt_len as u64 + arch.neg_txt_len as u64) * K_TXT_IN_DIM as u64 * 2,
    );
    b = sat_add(
        b,
        linear_bytes(d, K_VID_IN_PATCH_COLS as u64, WeightFormat::Bf16, true),
    );
    b = sat_add(
        b,
        linear_bytes(d, K_TXT_IN_DIM as u64, WeightFormat::Bf16, true),
    );
    b = sat_add(
        b,
        linear_bytes(d, K_SINUSOIDAL_DIM as u64, WeightFormat::Bf16, true),
    );
    b = sat_add(b, linear_bytes(d, d, WeightFormat::Bf16, true));
    b = sat_add(b, linear_bytes(6 * d, d, WeightFormat::Bf16, true));
    b = sat_add(
        b,
        linear_bytes(K_VID_OUT_PATCH_ROWS as u64, d, WeightFormat::Bf16, true),
    );
    if arch.has_vid_out_norm {
        b = sat_add(b, 3 * d * 2);
    }
    b = sat_add(b, d * 2); // ones
    b = sat_add(b, arch.rope_freqs_per_axis as u64 * 4);
    b
}

pub fn dit_weight_bytes(arch: &ArchConfig, fmt: WeightFormat) -> u64 {
    let blocks: u64 = (0..arch.depth)
        .map(|i| block_weight_bytes(arch, fmt, i))
        .sum();
    sat_add(fixed_weight_bytes(arch), blocks)
}

fn vae_norm_bytes(c: u64) -> u64 {
    2 * c * 4
}
fn vae_conv_bytes(co: u64, ci: u64, kt: u64, kh: u64, kw: u64, im2col_bias: bool) -> u64 {
    let w = co * ci * kt * kh * kw * 2;
    let bias_f32 = co * 4;
    let bias_bf16 = if (kt == 1 && kh == 1 && kw == 1) || im2col_bias {
        co * 2
    } else {
        0
    };
    w + bias_f32 + bias_bf16
}
fn vae_resnet_bytes(ci: u64, co: u64) -> u64 {
    let mut b = vae_norm_bytes(ci) + vae_conv_bytes(co, ci, 3, 3, 3, false);
    b += vae_norm_bytes(co) + vae_conv_bytes(co, co, 3, 3, 3, false);
    if ci != co {
        b += vae_conv_bytes(co, ci, 1, 1, 1, false);
    }
    b
}
fn vae_mid_bytes(c: u64) -> u64 {
    vae_resnet_bytes(c, c)
        + vae_norm_bytes(c)
        + 4 * vae_conv_bytes(c, c, 1, 1, 1, false)
        + vae_resnet_bytes(c, c)
}

pub fn vae_encoder_weight_bytes() -> u64 {
    let mut b = vae_conv_bytes(K_ENC_CH[0] as u64, 3, 3, 3, 3, true);
    let mut ci = K_ENC_CH[0] as u64;
    for i in 0..4usize {
        let co = K_ENC_CH[i] as u64;
        b += vae_resnet_bytes(ci, co) + vae_resnet_bytes(co, co);
        if i < 3 {
            let kt = if i >= 1 { 3 } else { 1 };
            b += vae_conv_bytes(co, co, kt, 3, 3, false);
        }
        ci = co;
    }
    b += vae_mid_bytes(K_ENC_CH[3] as u64);
    b += vae_norm_bytes(K_ENC_CH[3] as u64);
    b += vae_conv_bytes(
        2 * K_LATENT_CHANNELS as u64,
        K_ENC_CH[3] as u64,
        3,
        3,
        3,
        false,
    );
    b
}

pub fn vae_decoder_weight_bytes() -> u64 {
    let mut b = vae_conv_bytes(K_DEC_CH[0] as u64, K_LATENT_CHANNELS as u64, 3, 3, 3, false);
    b += vae_mid_bytes(K_DEC_CH[0] as u64);
    let mut ci = K_DEC_CH[0] as u64;
    for i in 0..4usize {
        let co = K_DEC_CH[i] as u64;
        b += vae_resnet_bytes(ci, co);
        b += vae_resnet_bytes(co, co) * 2;
        if i < 3 {
            let tr = if i < 2 { 2 } else { 1 };
            b += vae_conv_bytes(co * 4 * tr, co, 1, 1, 1, false);
            b += vae_conv_bytes(co, co, 3, 3, 3, false);
        }
        ci = co;
    }
    b += vae_norm_bytes(K_DEC_CH[3] as u64);
    b += vae_conv_bytes(3, K_DEC_CH[3] as u64, 3, 3, 3, false);
    b
}

pub fn exact_enc_bytes(th: i32, tw: i32, s_lat: i32, t_pad: i32) -> u64 {
    let fp = if t_pad == 1 {
        1
    } else {
        t_pad.min(s_lat * 4 + 1)
    };
    let hw = th as u64 * tw as u64;
    let cache_b = if t_pad > fp { hw * 972 * 4 } else { 0 };
    let scratch_b = fp as u64 * hw * 512 * 2 + (128u64 << 20);
    scratch_b + cache_b
}

pub fn exact_dec_bytes(th_l: i32, tw_l: i32, slice_lat: i32, t_lat: i32) -> u64 {
    let hw = (th_l * 8) as u64 * (tw_l * 8) as u64;
    let f_peak = if t_lat == 1 {
        1
    } else {
        (slice_lat * 4 + 1).min((t_lat - 1) * 4 + 1)
    };
    let cache_b = if t_lat > slice_lat { hw * 2161 * 4 } else { 0 };
    let scratch_b = f_peak as u64 * hw * 512 * 2 + (256u64 << 20);
    scratch_b + cache_b
}

/// Pick encode tiles and temporal slice granularity (`encode` helper in reference).
pub fn pick_encode_tiles(
    h_pad: i32,
    w_pad: i32,
    t_pad: i32,
    tile_px: i32,
    tile_overlap_px: i32,
    usable_bytes: u64,
) -> (Vec<TileRange>, i32) {
    let tile_budget = (usable_bytes * VAE_TILE_BUDGET_PERCENT) / 100;
    let mut slice_lat = if usable_bytes < (4u64 << 30) { 1 } else { 2 };
    let mut ov = ((tile_overlap_px / 8).max(0)) * 8;
    if tile_px > 0 {
        let ti = ((tile_px / 16) * 16).max(64);
        ov = ov.min(ti - 16);
        let tiles = if h_pad > ti || w_pad > ti {
            super::window::build_tile_ranges(h_pad, w_pad, ti, ti, ov, ov)
        } else {
            vec![TileRange {
                y0: 0,
                y1: h_pad,
                x0: 0,
                x1: w_pad,
            }]
        };
        (tiles, slice_lat)
    } else {
        if t_pad > 1 && exact_enc_bytes(h_pad, w_pad, 2, t_pad) > tile_budget {
            slice_lat = 1;
        }
        let tiles = pick_auto_tile_grid(h_pad, w_pad, ov, 16, tile_budget as usize, &|th, tw| {
            exact_enc_bytes(th, tw, slice_lat, t_pad) as usize
        });
        (tiles, slice_lat)
    }
}

/// Pick decode tiles (`SeedVr2Vae::decode`).
pub fn pick_decode_tiles(
    h_lat: i32,
    w_lat: i32,
    t_lat: i32,
    tile_px: i32,
    tile_overlap_px: i32,
    usable_bytes: u64,
) -> Vec<TileRange> {
    let tile_budget = (usable_bytes * VAE_TILE_BUDGET_PERCENT) / 100;
    let slice_lat = 1;
    let mut ov_l = (tile_overlap_px / 8).max(0);
    if tile_px > 0 {
        let ti_l = (tile_px / 8).max(8);
        ov_l = ov_l.min(ti_l - 2);
        if h_lat > ti_l || w_lat > ti_l {
            super::window::build_tile_ranges(h_lat, w_lat, ti_l, ti_l, ov_l, ov_l)
        } else {
            vec![TileRange {
                y0: 0,
                y1: h_lat,
                x0: 0,
                x1: w_lat,
            }]
        }
    } else {
        pick_auto_tile_grid(h_lat, w_lat, ov_l, 2, tile_budget as usize, &|th, tw| {
            exact_dec_bytes(th, tw, slice_lat, t_lat) as usize
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeedVr2Plan {
    pub weight_format: WeightFormat,
    pub on_the_fly_int8: bool,
    pub fixed_bytes: u64,
    pub block_bytes: Vec<u64>,
    pub resident_blocks: i32,
    pub streamed_blocks: i32,
    pub ring_slots: i32,
    pub ring_bytes: u64,
    pub dit_weights_bytes: u64,
    pub dit_scratch_bytes: u64,
    pub dit_peak_bytes: u64,
    pub vae_encoder_weight_bytes: u64,
    pub vae_decoder_weight_bytes: u64,
    pub vae_tiles: i32,
    pub vae_tile_px: i32,
    pub vae_slice_latents: i32,
    pub vae_phase_peak_bytes: u64,
    pub batch_frames_effective: i32,
    pub temporal_chunks: Vec<TemporalChunk>,
    pub effective_overlap: i32,
    pub peak_bytes: u64,
    pub within_budget: bool,
    pub input_h: i32,
    pub input_w: i32,
    pub frames: i32,
    pub target_h: i32,
    pub target_w: i32,
    pub out_h: i32,
    pub out_w: i32,
    pub t_lat: i32,
    pub h_lat: i32,
    pub w_lat: i32,
    pub t_pad: i32,
    pub h_pad: i32,
    pub w_pad: i32,
}

/// Compute a full preflight plan for a clip at the requested output scale.
#[allow(clippy::too_many_arguments)]
pub fn plan_memory(
    arch: &ArchConfig,
    opts: &SeedVr2Options,
    width: i32,
    height: i32,
    frames: i32,
    weight_format: WeightFormat,
    on_the_fly_int8: bool,
    usable_bytes: u64,
) -> Result<SeedVr2Plan, SeedVr2Error> {
    if width <= 0 || height <= 0 || frames <= 0 {
        return Err("seedvr2: plan requires positive width/height/frames".into());
    }
    let target_w = ((width as f64) * opts.scale as f64).round().max(2.0) as i32;
    let target_h = ((height as f64) * opts.scale as f64).round().max(2.0) as i32;
    let out_w = if frames > 1 { target_w & !1 } else { target_w };
    let out_h = if frames > 1 { target_h & !1 } else { target_h };
    let (h_pad, w_pad) = super::window::pad_spatial_dims(target_h, target_w, 16);
    let t_pad = super::window::pad_temporal_frames(frames);
    let t_lat = (t_pad - 1) / 4 + 1;
    let h_lat = h_pad / 8;
    let w_lat = w_pad / 8;

    let block_bytes: Vec<u64> = (0..arch.depth)
        .map(|i| block_weight_bytes(arch, weight_format, i))
        .collect();
    let total_blocks: u64 = block_bytes.iter().copied().fold(0u64, sat_add);
    let fixed_bytes = fixed_weight_bytes(arch);
    let max_blk = block_bytes.iter().copied().max().unwrap_or(0);
    // Mirror reference: reserve base work (1200 MiB under 4 GiB budgets, else 900 MiB)
    // plus on-the-fly staging overhead when quantizing FP16/BF16 checkpoints.
    let quant_stage_overhead = if on_the_fly_int8 {
        (arch.mlp_hidden as u64 * arch.dim as u64 * 8).saturating_add(max_blk)
    } else {
        0
    };
    let base_work: u64 = if usable_bytes > 0 && usable_bytes <= (4u64 << 30) {
        1200u64 << 20
    } else {
        900u64 << 20
    };
    let est_work = base_work.max(quant_stage_overhead.saturating_add(256u64 << 20));
    let fixed_small = fixed_bytes.min(usable_bytes / 8);
    let avail_for_blocks = usable_bytes
        .saturating_sub(fixed_small)
        .saturating_sub(est_work);
    let ring = pick_ring_plan(avail_for_blocks, &block_bytes, max_blk);
    let resident_blocks = ring.resident_layers.clamp(0, arch.depth);
    let streamed_blocks = arch.depth - resident_blocks;
    let ring_slots = if streamed_blocks > 0 {
        ring.ring_slots.max(1)
    } else {
        0
    };
    let ring_bytes = if streamed_blocks > 0 {
        max_blk.saturating_mul(ring_slots as u64)
    } else {
        0
    };

    // DiT scratch estimate: activations for one block + fixed staging buffers.
    let d = arch.dim as u64;
    let hp = (h_lat / 2) as i64;
    let wp = (w_lat / 2) as i64;
    let txt_len = arch.pos_txt_len.max(arch.neg_txt_len) as i64;
    let plan_even =
        super::window::build_window_plan(t_lat, h_lat / 2, w_lat / 2, txt_len as i32, false);
    let vid_rows = t_lat as u64 * (h_lat / 2) as u64 * (w_lat / 2) as u64;
    let txt_rows = txt_len as u64;
    let total_rows = plan_even.total_rows.max(0) as u64;
    let _ = (hp, wp);
    let fc1_rows = arch.fc1_rows() as u64;
    let row_hidden = (vid_rows + txt_rows) * d * 2;
    let mut scratch = 0u64;
    scratch = sat_add(scratch, row_hidden * 3); // vid/txt hidden + normed temp
    scratch = sat_add(scratch, (vid_rows + txt_rows) * 3 * d * 2); // qkv_v/t
    scratch = sat_add(scratch, total_rows * 3 * d * 2); // qkv_win
    scratch = sat_add(scratch, total_rows * d * 2); // out_win
    scratch = sat_add(scratch, (vid_rows + txt_rows) * d * 2 * 2); // attn outputs
    scratch = sat_add(scratch, vid_rows.max(txt_rows) * fc1_rows * 2); // fc1
    scratch = sat_add(scratch, vid_rows.max(txt_rows) * d * 2 * 2); // fc2 + gate
    scratch = sat_add(scratch, (arch.depth as u64) * 2 * 6 * d * 4); // staged mods f32
    scratch = sat_add(scratch, 6 * d * 2 + K_SINUSOIDAL_DIM as u64 * 2 + 2 * d * 4);
    scratch = sat_add(scratch, 64u64 << 20); // kernel workspace reserve
    let dit_peak = fixed_bytes
        .saturating_add(total_blocks)
        .saturating_add(ring_bytes)
        .saturating_add(scratch);

    // VAE phase: weights are loaded sequentially after the DiT phase, so peak is max().
    let enc_w = vae_encoder_weight_bytes();
    let dec_w = vae_decoder_weight_bytes();
    let vae_usable = usable_bytes.saturating_sub(ring_bytes.min(usable_bytes / 4));
    let (enc_tiles, slice_lat) = pick_encode_tiles(
        h_pad,
        w_pad,
        t_pad,
        opts.tile_size,
        opts.tile_overlap,
        vae_usable,
    );
    let dec_tiles = pick_decode_tiles(
        h_lat,
        w_lat,
        t_lat,
        opts.tile_size,
        opts.tile_overlap,
        vae_usable,
    );
    let enc_max_tile = enc_tiles
        .iter()
        .map(|t| exact_enc_bytes(t.y1 - t.y0, t.x1 - t.x0, slice_lat, t_pad))
        .max()
        .unwrap_or(0);
    let slice_l = 1;
    let dec_max_tile = dec_tiles
        .iter()
        .map(|t| exact_dec_bytes(t.y1 - t.y0, t.x1 - t.x0, slice_l, t_lat))
        .max()
        .unwrap_or(0);
    let enc_peak = enc_w.saturating_add(enc_max_tile);
    let dec_peak = dec_w.saturating_add(dec_max_tile);
    let vae_phase_peak = enc_peak.max(dec_peak);
    let vae_tiles = enc_tiles.len().max(dec_tiles.len()) as i32;

    let eff_batch = if opts.batch_frames > 0 {
        opts.batch_frames
    } else {
        pick_auto_batch_frames(t_lat, h_lat, w_lat, arch.dim, usable_bytes)
    };
    let mut eff_overlap = 0i32;
    let chunks = make_temporal_chunks(t_lat, eff_batch, opts.temporal_overlap, &mut eff_overlap);

    let est_peak = dit_peak
        .max(vae_phase_peak)
        .saturating_add(WORKSPACE_RESERVE_BYTES);
    Ok(SeedVr2Plan {
        weight_format,
        on_the_fly_int8,
        fixed_bytes,
        block_bytes,
        resident_blocks,
        streamed_blocks,
        ring_slots,
        ring_bytes,
        dit_weights_bytes: fixed_bytes.saturating_add(total_blocks),
        dit_scratch_bytes: scratch,
        dit_peak_bytes: dit_peak,
        vae_encoder_weight_bytes: enc_w,
        vae_decoder_weight_bytes: dec_w,
        vae_tiles,
        vae_tile_px: opts.tile_size,
        vae_slice_latents: slice_lat,
        vae_phase_peak_bytes: vae_phase_peak,
        batch_frames_effective: eff_batch,
        temporal_chunks: chunks,
        effective_overlap: eff_overlap,
        peak_bytes: est_peak,
        within_budget: usable_bytes == 0 || est_peak <= usable_bytes,
        input_h: height,
        input_w: width,
        frames,
        target_h,
        target_w,
        out_h,
        out_w,
        t_lat,
        h_lat,
        w_lat,
        t_pad,
        h_pad,
        w_pad,
    })
}

impl SeedVr2Plan {
    /// Human-readable plan line matching the CLI logging conventions.
    pub fn summary_line(&self) -> String {
        format!(
            "SeedVR2 plan: format={} otf_int8={} blocks resident={}/{} ring_slots={} weights={}MiB scratch={}MiB dit_peak={}MiB vae_peak={}MiB (enc_weights={}MiB dec_weights={}MiB tiles={} slice_lat={}) batch={} chunks={} overlap={} total_peak={}MiB {}x{} -> {}x{} frames={}",
            self.weight_format.name(),
            self.on_the_fly_int8,
            self.resident_blocks,
            self.block_bytes.len(),
            self.ring_slots,
            self.dit_weights_bytes >> 20,
            self.dit_scratch_bytes >> 20,
            self.dit_peak_bytes >> 20,
            self.vae_phase_peak_bytes >> 20,
            self.vae_encoder_weight_bytes >> 20,
            self.vae_decoder_weight_bytes >> 20,
            self.vae_tiles,
            self.vae_slice_latents,
            self.batch_frames_effective,
            self.temporal_chunks.len(),
            self.effective_overlap,
            self.peak_bytes >> 20,
            self.input_w,
            self.input_h,
            self.out_w,
            self.out_h,
            self.frames,
        )
    }
}
