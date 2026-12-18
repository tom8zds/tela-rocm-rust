// SPDX-FileCopyrightText: Copyright (c) 2024 SageAttention team.
// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Modified for Tela H3, gfx1030 only. See the local Comfy Kitchen README.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace sageattn_gfx103x {

// The granularity the Q/K quantizer writes its per-block scales at: one per this
// many keys. These fix the shapes of the scale buffers, so both the launcher and
// whoever allocates those buffers need them, and they are the MIN_BLK_Q /
// MIN_BLK_K in sage_attn_gfx103x.hip under different names.
constexpr int64_t kQuantGroupQ = 32;
constexpr int64_t kQuantGroupK = 16;

// Quantize Q and K to int8 with a per-block scale.
//
// The two outputs' shapes are not derivable here, which is why the caller
// allocates them: q_int8/k_int8 are [B, heads, len, head_dim] int8, and q_scale/
// k_scale are [B, heads, groups] float32 with groups = ceil(len / block). The
// D128 path always pre-quantizes both, including for short sequences.
struct QuantArgs {
    const void* q;
    const void* k;
    // The per-(b,h,d) K mean the quantizer subtracts before narrowing, or null.
    // Unlike the WMMA quantizer in quant_qk_int8.hip this is optional and this is
    // the only caller of it, so there is no case for folding the two together.
    const void* key_mean;
    int8_t* q_int8;
    int8_t* k_int8;
    float* q_scale;
    float* k_scale;
    int64_t batch, q_heads, kv_heads, q_len, kv_len, head_dim;
    int64_t q_stride_b, q_stride_n, q_stride_h;
    int64_t k_stride_b, k_stride_n, k_stride_h;
    int64_t q_groups, k_groups;
    double sm_scale;
};

// Prepacked Q/K, FP16 V, BF16 output. All strides in elements.
struct AttnArgs {
    const int8_t* q;
    const int8_t* k;
    const __half* v;
    void* out;
    const float* q_scale;
    const float* k_scale;
    int64_t batch, q_heads, kv_heads, qo_len, kv_len, head_dim;
    int64_t q_stride_b, q_stride_n, q_stride_h;
    int64_t k_stride_b, k_stride_n, k_stride_h;
    int64_t v_stride_b, v_stride_n, v_stride_h;
    int64_t o_stride_b, o_stride_n, o_stride_h;
    int64_t qs_stride_b, qs_stride_h, ks_stride_b, ks_stride_h;
};

void gfx103x_launch_quant_qk(const QuantArgs& a, hipStream_t stream);
void gfx103x_launch_attn(const AttnArgs& a, hipStream_t stream);

}  // namespace sageattn_gfx103x
