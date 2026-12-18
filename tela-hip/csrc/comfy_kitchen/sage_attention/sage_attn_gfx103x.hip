// SPDX-FileCopyrightText: Copyright (c) 2024 SageAttention team.
// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Modified for Tela H3, gfx1030 only. See the local Comfy Kitchen README.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include "../mma_gfx103x.h"
#include "sage_attn_gfx103x.h"

namespace {

// Shared with the tile header, which is included at file scope and so cannot see
// this namespace's constants. Pulled in unqualified so every use below reads as one
// set rather than two names for the same number.
using sageattn_gfx10::kLog2e;
using sageattn_gfx10::MIN_BLK_K;
using sageattn_gfx10::MIN_BLK_Q;

// The two warp/block maximum reductions the Q/K quantizer needs, and nothing
// else. These came from reduction_utils.cuh, a port of vLLM's reduction set that
// arrived with the rest of the SageAttention reference code. Ten functions came in
// that way and nine were never called from anywhere in the tree; only
// blockReduceMax was, once, in quant_qk_int8_gfx103x below, and it needs
// warpReduceMax to do its work. The header went rather than being trimmed, taking
// a namespace indirection and a warp-mask macro with it.
template <typename T>
__device__ __forceinline__ T warp_reduce_max(T val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        val = max(val, __shfl_xor(val, mask, 32));
    return val;
}

// Maximum over the whole block. The lane-0 slot of each warp goes through shared
// memory, and the second pass reads those slots back with -1e20f in the lanes past
// the warp count. That keeps the reduction total-count agnostic, so blockDim.x need
// not be a multiple of 32.
//
// Two barriers, not one: only the first warp reads partial[], and every warp writes
// it again on the next call (D64 runs this loop four times per block, once per
// quant group). Without the second barrier a fast warp can overwrite the slot a
// slower one is still reading, which mixes two groups' maxima into one amax -- too
// low a maximum clips codes, too high a one throws away precision, and both depend
// on timing, so nothing reproduces them reliably.
template <typename T>
__device__ __forceinline__ T block_reduce_max(T val) {
    __shared__ T partial[32];
    const int lane = threadIdx.x & 0x1f;
    const int wid = threadIdx.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) partial[wid] = val;
    __syncthreads();
    val = (threadIdx.x < (blockDim.x / 32.f)) ? partial[lane] : -1e20f;
    val = warp_reduce_max(val);
    __syncthreads();
    return val;
}

__device__ __forceinline__ float to_float(const __hip_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ int8_t float_to_int8(float x) {
    x += (x >= 0.0f) ? 0.5f : -0.5f;
    int32_t rounded;
    asm volatile("v_cvt_i32_f32 %[dst], %[src]" : [dst] "=v"(rounded) : [src] "v"(x));
    rounded = rounded > 127 ? 127 : rounded;
    rounded = rounded < -128 ? -128 : rounded;
    return static_cast<int8_t>(rounded);
}

template <typename T, int HeadDim, int BLK, int MIN_BLK>
__global__ void quant_qk_int8_hnd_kernel(
    const T* __restrict__ input,
    int8_t* __restrict__ output,
    const T* __restrict__ key_mean,
    float* __restrict__ scale_out,
    const int64_t batch,
    const int64_t heads,
    const int64_t seq_len,
    const int scale_groups,
    const int is_q,
    const float sm_scale_log2e,
    const int64_t in_stride_b,
    const int64_t in_stride_n,
    const int64_t in_stride_h,
    const int64_t groups_per_block) {
    constexpr int Threads = 256;
    constexpr int RATIO = BLK / MIN_BLK;
    constexpr int PackElems = 8;
    __shared__ float shared_amax[RATIO];
    __shared__ uint4 shared_data[(BLK * HeadDim) / 8];

    const int head = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= batch || head >= heads) return;
    const int total_blocks = static_cast<int>((seq_len + BLK - 1) / BLK);
    const float pass1_scale = is_q ? sm_scale_log2e : 1.0f;
    const float extra_scale = is_q ? sm_scale_log2e : 1.0f;

    for (int gi = 0; gi < groups_per_block; ++gi) {
        const int blk = blockIdx.x * groups_per_block + gi;
        if (blk >= total_blocks) break;
        const int64_t base_row = static_cast<int64_t>(blk) * BLK;
        const int tid = threadIdx.x;
        constexpr int Packs = (BLK * HeadDim) / 8;

        float local_amax[RATIO];
#pragma unroll
        for (int r = 0; r < RATIO; ++r) local_amax[r] = 1e-7f;
        for (int p = tid; p < Packs / 2; p += Threads) {
            const int pack = p * 2;
            const int elem_base = pack * PackElems;
            const int row = elem_base / HeadDim;
            const int d = elem_base - row * HeadDim;
            const int64_t seq = base_row + row;
            if (seq < seq_len) {
                const int64_t in_off = static_cast<int64_t>(b) * in_stride_b + seq * in_stride_n + head * in_stride_h + d;
                const uint4 raw0 = *reinterpret_cast<const uint4*>(input + in_off);
                const uint4 raw1 = *reinterpret_cast<const uint4*>(input + in_off + 8);
                shared_data[pack] = raw0;
                shared_data[pack + 1] = raw1;
                const int r = row / MIN_BLK;
                const T* v0 = reinterpret_cast<const T*>(&raw0);
                const T* v1 = reinterpret_cast<const T*>(&raw1);
                float am = local_amax[r];
                if (!is_q && key_mean != nullptr) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float v = to_float(v0[i]) - to_float(key_mean[(b * heads + head) * HeadDim + d + i]);
                        am = fmaxf(am, fabsf(v * pass1_scale));
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float v = to_float(v1[i]) - to_float(key_mean[(b * heads + head) * HeadDim + d + 8 + i]);
                        am = fmaxf(am, fabsf(v * pass1_scale));
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float v = to_float(v0[i]);
                        am = fmaxf(am, fabsf(v * pass1_scale));
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float v = to_float(v1[i]);
                        am = fmaxf(am, fabsf(v * pass1_scale));
                    }
                }
                local_amax[r] = am;
            } else {
                shared_data[pack] = make_uint4(0, 0, 0, 0);
                shared_data[pack + 1] = make_uint4(0, 0, 0, 0);
            }
        }
        for (int r = 0; r < RATIO; ++r) {
            const float block_amax = block_reduce_max(local_amax[r]);
            if (tid == 0) {
                shared_amax[r] = block_amax;
                if (base_row + static_cast<int64_t>(r) * MIN_BLK < seq_len) {
                    scale_out[(static_cast<int64_t>(b) * heads + head) * scale_groups + blk * RATIO + r] =
                        block_amax / 127.0f;
                }
            }
        }
        __syncthreads();
        float inv_scale[RATIO];
#pragma unroll
        for (int r = 0; r < RATIO; ++r) inv_scale[r] = 127.0f / shared_amax[r];

        for (int p = tid; p < Packs / 2; p += Threads) {
            const int pack = p * 2;
            const int elem_base = pack * PackElems;
            const int row = elem_base / HeadDim;
            const int d = elem_base - row * HeadDim;
            const int64_t seq = base_row + row;
            if (seq < seq_len) {
                const int r = row / MIN_BLK;
                const int64_t out_off = (static_cast<int64_t>(b) * heads + head) * seq_len * HeadDim + seq * HeadDim + d;
                const uint4 raw0 = shared_data[pack];
                const uint4 raw1 = shared_data[pack + 1];
                const T* values = reinterpret_cast<const T*>(&raw0);
                const T* values1 = reinterpret_cast<const T*>(&raw1);
                char4 out0, out1, out2, out3;
                float v0 = to_float(values[0]), v1 = to_float(values[1]);
                float v2 = to_float(values[2]), v3 = to_float(values[3]);
                float v4 = to_float(values[4]), v5 = to_float(values[5]);
                float v6 = to_float(values[6]), v7 = to_float(values[7]);
                float w0 = to_float(values1[0]), w1 = to_float(values1[1]);
                float w2 = to_float(values1[2]), w3 = to_float(values1[3]);
                float w4 = to_float(values1[4]), w5 = to_float(values1[5]);
                float w6 = to_float(values1[6]), w7 = to_float(values1[7]);
                if (!is_q && key_mean != nullptr) {
                    const int64_t mean_base = (b * heads + head) * HeadDim + d;
                    v0 -= to_float(key_mean[mean_base + 0]);
                    v1 -= to_float(key_mean[mean_base + 1]);
                    v2 -= to_float(key_mean[mean_base + 2]);
                    v3 -= to_float(key_mean[mean_base + 3]);
                    v4 -= to_float(key_mean[mean_base + 4]);
                    v5 -= to_float(key_mean[mean_base + 5]);
                    v6 -= to_float(key_mean[mean_base + 6]);
                    v7 -= to_float(key_mean[mean_base + 7]);
                    w0 -= to_float(key_mean[mean_base + 8]);
                    w1 -= to_float(key_mean[mean_base + 9]);
                    w2 -= to_float(key_mean[mean_base + 10]);
                    w3 -= to_float(key_mean[mean_base + 11]);
                    w4 -= to_float(key_mean[mean_base + 12]);
                    w5 -= to_float(key_mean[mean_base + 13]);
                    w6 -= to_float(key_mean[mean_base + 14]);
                    w7 -= to_float(key_mean[mean_base + 15]);
                }
                const float iscale = inv_scale[r] * extra_scale;
                out0.x = float_to_int8(v0 * iscale);
                out0.y = float_to_int8(v1 * iscale);
                out0.z = float_to_int8(v2 * iscale);
                out0.w = float_to_int8(v3 * iscale);
                out1.x = float_to_int8(v4 * iscale);
                out1.y = float_to_int8(v5 * iscale);
                out1.z = float_to_int8(v6 * iscale);
                out1.w = float_to_int8(v7 * iscale);
                out2.x = float_to_int8(w0 * iscale);
                out2.y = float_to_int8(w1 * iscale);
                out2.z = float_to_int8(w2 * iscale);
                out2.w = float_to_int8(w3 * iscale);
                out3.x = float_to_int8(w4 * iscale);
                out3.y = float_to_int8(w5 * iscale);
                out3.z = float_to_int8(w6 * iscale);
                out3.w = float_to_int8(w7 * iscale);
                *reinterpret_cast<char4*>(output + out_off) = out0;
                *reinterpret_cast<char4*>(output + out_off + 4) = out1;
                *reinterpret_cast<char4*>(output + out_off + 8) = out2;
                *reinterpret_cast<char4*>(output + out_off + 12) = out3;
            }
        }
        __syncthreads();
    }
}

}

namespace sageattn_gfx103x {
static_assert(kQuantGroupQ == MIN_BLK_Q && kQuantGroupK == MIN_BLK_K);

// One scale per 32 queries / 16 keys. Incorporate sm_scale * log2(e)
// exactly once, in the Q scale consumed by the base-2 online softmax.
void gfx103x_launch_quant_qk(const QuantArgs& a, hipStream_t stream) {
    dim3 grid_q(a.q_groups, a.q_heads, a.batch), grid_k(a.k_groups, a.kv_heads, a.batch);
    quant_qk_int8_hnd_kernel<__hip_bfloat16, 128, MIN_BLK_Q, MIN_BLK_Q>
        <<<grid_q, 256, 0, stream>>>(static_cast<const __hip_bfloat16*>(a.q), a.q_int8,
        nullptr, a.q_scale, a.batch, a.q_heads, a.q_len, a.q_groups, 1,
        static_cast<float>(a.sm_scale) * kLog2e, a.q_stride_b, a.q_stride_n, a.q_stride_h, 1);
    if (hipPeekAtLastError() != hipSuccess) return;
    quant_qk_int8_hnd_kernel<__hip_bfloat16, 128, MIN_BLK_K, MIN_BLK_K>
        <<<grid_k, 256, 0, stream>>>(static_cast<const __hip_bfloat16*>(a.k), a.k_int8,
        static_cast<const __hip_bfloat16*>(a.key_mean), a.k_scale, a.batch, a.kv_heads,
        a.kv_len, a.k_groups, 0, 1.0f, a.k_stride_b, a.k_stride_n, a.k_stride_h, 1);
}

void gfx103x_launch_attn(const AttnArgs& a, hipStream_t stream) {
    dim3 grid((a.qo_len + 127) / 128, a.q_heads, a.batch);
    sageattn_gfx10::attn_kernel_i8q_f16pv_tiled_pv<128, false, 16, 128, __hip_bfloat16, 8>
        <<<grid, 128, 0, stream>>>(
        a.q, a.k, a.v, static_cast<__hip_bfloat16*>(a.out), a.q_scale, a.k_scale,
        a.batch, a.qo_len, a.kv_len, a.q_heads, a.kv_heads,
        a.q_stride_b, a.q_stride_n, a.q_stride_h, a.k_stride_b, a.k_stride_n, a.k_stride_h,
        a.v_stride_b, a.v_stride_n, a.v_stride_h, a.o_stride_b, a.o_stride_n, a.o_stride_h,
        a.qs_stride_b, a.qs_stride_h, a.ks_stride_b, a.ks_stride_h);
}
}  // namespace sageattn_gfx103x
