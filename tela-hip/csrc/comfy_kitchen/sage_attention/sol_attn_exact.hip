// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Modified for H3: query batches, tiled V, optional head pilots, register staging and dispatch ordering.
//
// Sol-Attn exact branch: each query block walks its routed key-block list, then
// the token list sol_attn_token.hip left for its group, resuming the online
// softmax (o / m / l) from the handover.
//
// All-INT8, and transposed like int8_attn.hip: S^T = K @ Q^T puts one query on a
// lane with eight keys in its accumulator, so the softmax is scalar per lane and
// P^T is already the u8 A operand of O^T = V^T @ P^T. That is what the CUDA source
// buys with sol::perm_key instead; neither the keys nor the channels are permuted
// here. K's (scale, bias) pairs are staged alongside the tile because the key index
// is half-wave uniform, so every lane of a half reads the same pair.
//
// The u8 P scale and the per-channel V scale are constant across key blocks and
// fold into the epilogue; l sums the packed bytes so numerator and denominator
// quantize identically.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

#include "sol_common.h"

namespace comfy::hip_backend::sol {
namespace {

constexpr int HD = kHeadDim;
constexpr int BQ = kBlock;  // queries per workgroup: one query block
constexpr int BK = kBlock;  // keys per routed block
constexpr int NWAVE = BQ / 16, kThreads = NWAVE * 32;
constexpr int DT = HD / 16;  // contraction tiles for S = K Q^T
constexpr int KT = BK / 16;  // score key tiles
constexpr int NT = HD / 16;  // output channel tiles

#if defined(COMFY_MMA_GFX11)
constexpr int kLdsPad = 16;
#else
constexpr int kLdsPad = 8;
#endif
constexpr int kStrideK = HD + kLdsPad;
constexpr int kStrideV = BK + kLdsPad;

// qi:  [B,T,H,D] int8                  qs:  [B,T,H] f32
// ki:  [B*H,Tp,D] int8                 ksb: [B*H,Tp] float2 = (ks, bias)
// vT:  [B*H,D,Tp] int8 (transposed)    vsc: [B*H,D] f32
// Pilot 1 uses the existing route. Pilot 2 uses every key and no pooled
// state. The shorter pilots use nested subsets of the same eight strata,
// so offline evaluation always excludes exactly the same 512 query rows.
constexpr int kStrata = 8;
__device__ __forceinline__ int pilot_slot(int sample, int samples) {
    if (samples == 2) return 1 + 5 * sample;        // 1,6
    if (samples == 4) return 2 * sample + int(sample < 2);  // 1,3,4,6
    return sample;
}
// Rank independent jobs *within* each 2048-query launch, longest first.
// One CTA builds the permutation for a launch. Each item owns either a
// whole head or up to eight adjacent queries of that head. The last group
// may be short; its actual width contributes to the exclusive offset.
constexpr int kBatchBlocks = 32;
template<int Group>
__global__ __launch_bounds__(256) void sol_dispatch_order(
        const int32_t* __restrict__ counts, int32_t* __restrict__ jobs, int NQ, int H) {
    static_assert(Group == 8 || Group == kBatchBlocks);
    static_assert(56 * (kBatchBlocks / Group) <= 256);
    __shared__ unsigned keys[256];
    const int first = blockIdx.x * kBatchBlocks;
    const int width = imin(kBatchBlocks, NQ - first);
    const int per_head = (width + Group - 1) / Group;
    const int items = H * per_head, item = threadIdx.x;
    const int head = item / per_head, start = (item % per_head) * Group;
    const int len = imin(Group, width - start);
    unsigned key = 0;
    if (item < items) {
        unsigned cost = 0;
        for (int i = 0; i < len; ++i) cost += counts[head * NQ + first + start + i];
        // At most 32*1024 visits. Tie-break by original head and group.
        key = (cost << 8) | (255u - item);
        keys[item] = key;
    }
    __syncthreads();
    if (item >= items) return;
    int offset = first * H;
    for (int j = 0; j < items; ++j) {
        if (keys[j] > key) offset += imin(Group, width - (j % per_head) * Group);
    }
    for (int i = 0; i < len; ++i) jobs[offset + i] = (head << 16) | (first + start + i);
}

template <typename TOut, bool Tiled = false, bool Mapped = false, int Pilot = 0, int Stage = 0, bool Scheduled = false>
__global__ __launch_bounds__(kThreads) void sol_exact_kernel(
    const int8_t* __restrict__ qi, const float* __restrict__ qs, const int8_t* __restrict__ ki,
    const float2* __restrict__ ksb, const int8_t* __restrict__ vT, const float* __restrict__ vsc,
    const uint16_t* __restrict__ blk_idx, const int32_t* __restrict__ blk_cnt,
    const __bf16* __restrict__ o_part, const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    const int8_t* __restrict__ vRow,  // [B*H, Tp, D] int8, row-major (gathered token tiles)
    const uint32_t* __restrict__ tok_idx, const int32_t* __restrict__ tok_cnt, int n_tok,
    TOut* __restrict__ out, int T, int Tp, int H, int NTB, float scale_log2, int first,
    const int32_t* __restrict__ order, int span) {
    __shared__ __attribute__((aligned(16))) int8_t sK[BK * kStrideK];
    __shared__ __attribute__((aligned(16))) int8_t sVt[HD * kStrideV];
    __shared__ float2 sKsb[BK];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int r = frag_row(lane);
    const int sample = static_cast<int>(blockIdx.x);
    const int pilots = static_cast<int>(gridDim.x);
    // Spatial row permutation and job dispatch are mutually exclusive.
    // Dispatch changes only the launch slot, never the logical query/key ID.
    static_assert(!Scheduled || (Tiled && !Pilot && !Mapped && Stage == 0));
    const unsigned job = Scheduled ? order[first * H + sample] : 0;
    const int q_block = Scheduled ? int(job & 0xffffu) :
        first + (Pilot ? (2 * pilot_slot(sample, pilots) + 1) * span / (2 * kStrata) : sample);
    const int bh = Scheduled ? int(job >> 16) : int(blockIdx.y);
    const int batch = bh / H, head = bh % H;
    const int64_t bh_base = static_cast<int64_t>(batch) * T * H * HD + static_cast<int64_t>(head) * HD;
    const int64_t bh_s = static_cast<int64_t>(batch) * T * H + head;
    const int64_t vT_base = static_cast<int64_t>(bh) * HD * Tp;
    const int64_t vsc_base = static_cast<int64_t>(bh) * HD;
    const int64_t kp_base = static_cast<int64_t>(bh) * Tp;
    const int64_t kd_base = static_cast<int64_t>(bh) * Tp * HD;

    const int q_row = q_block * BQ + wave * 16 + r;
    const int q_clamped = imin(q_row, T - 1);

    typename MmaInt8::Frag q_frag[DT];
    {
        const int8_t* qrow = qi + bh_base + static_cast<int64_t>(q_clamped) * H * HD;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) q_frag[dt] = MmaInt8::load_aligned(qrow, 0, dt * 16, 0, lane);
    }
    const float qsc = qs[bh_s + static_cast<int64_t>(q_clamped) * H] * scale_log2;

    const size_t qb_s = static_cast<size_t>(bh) * NTB + q_block;
    const uint16_t* my_idx = blk_idx + qb_s * NTB;
    const int n_blocks = Pilot == 2 ? NTB : blk_cnt[qb_s];

    // resume route's state: one (o, m, l) per (b, h, query block)
    float o_acc[NT][8] = {};
    float m_r = kNeg, l_r = 0.f;
    if constexpr (Pilot != 2) {
        m_r = m_part[qb_s];
        l_r = l_part[qb_s];
        const __bf16* orow = o_part + qb_s * HD;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) load_o_tile<__bf16>(orow, nt * 16, o_acc[nt], lane);
    }
    float c_r = m_r;   // c_r: scale o_acc / l_r are carried in

    // A staged tile is the same shape either way, so both walks end in this body.
    auto compute_tile = [&]() {
        typename MmaInt8::Acc s_acc[KT];
#pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            s_acc[kt] = MmaInt8::zero();
#pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                s_acc[kt] = MmaInt8::mma(
                    MmaInt8::load_aligned(sK, kt * 16 + r, dt * 16, kStrideK, lane), q_frag[dt],
                    s_acc[kt]);
            }
            if (Tiled && (kt & 1) == 1) __builtin_amdgcn_sched_barrier(0);
        }

        float p_val[KT][8];
        // P is quantized against the block max (floored 2^-20 under the running
        // max) so every block gets the full u8 range
        float bmax = m_r - 20.f;
#pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float2 kb2 = sKsb[kt * 16 + acc_row(lane, e)];
                // A dead key carries a zero scale and a kNeg bias, so its score is kNeg.
                const float s = fmaf(static_cast<float>(s_acc[kt][e]), qsc * kb2.x, kb2.y);
                p_val[kt][e] = s;
                bmax = fmaxf(bmax, s);
            }
        }
        bmax = fmaxf(bmax, swap_half_wave(bmax));
        const float alpha = exp2f(c_r - bmax);
        c_r = bmax;
        m_r = fmaxf(m_r, bmax);

        // u8 P scale folded into the exponent (+log2 255); l carries it too
        const float m_off = bmax - kProbU8Offset;
        typename MmaInt8::Frag p_frag[KT];
        uint32_t li = 0u;
#pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t packed[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                packed[e] = prob_to_u8(exp2f(p_val[kt][e] - m_off));
                li += packed[e];
            }
            p_frag[kt] = pack_prob_frag(packed, lane);
        }
        li += swap_half_wave_b32(li);
        l_r = fmaf(l_r, alpha, static_cast<float>(li));

#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            typename MmaInt8::Acc partial = MmaInt8::zero();
#pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                partial = MmaInt8::mma_ub(
                    MmaInt8::load_aligned(sVt, nt * 16 + r, kt * 16, kStrideV, lane), p_frag[kt],
                    partial);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                o_acc[nt][e] = fmaf(o_acc[nt][e], alpha, static_cast<float>(partial[e]));
            }
            if (Tiled && (nt & 1) == 1) __builtin_amdgcn_sched_barrier(0);
        }
    };

    if constexpr (Stage != 0) {
        // Test-only: group the eight 16-byte loads before the LDS stores.
        // Stage 2 also overlaps the next routed block with compute_tile().
        // The route and global operands are immutable. Only LDS is exchanged
        // across waves, with a fence both before overwrite and before use.
        static_assert(Tiled && !Mapped && !Pilot && (Stage == 1 || Stage == 2));
        static_assert(kThreads == 128 && HD == 128 && BK == 64);
        const int rk = tid / (HD / 16), ck = (tid % (HD / 16)) * 16;
        const int rv = tid / (BK / 16), cv = (tid % (BK / 16)) * 16;
        // Named vectors avoid clang materializing an indexed array in scratch.
        uint4 k0, k1, k2, k3, v0, v1, v2, v3;
        float2 sc;
        auto fetch = [&](int id) {
            const int offset = id * BK * HD;
            const auto* tile_k = reinterpret_cast<const uint4*>(ki + kd_base + offset) + tid;
            const auto* tile_v = reinterpret_cast<const uint4*>(vT + vT_base + offset) + tid;
            k0 = tile_k[0]; k1 = tile_k[kThreads]; k2 = tile_k[2 * kThreads]; k3 = tile_k[3 * kThreads];
            v0 = tile_v[0]; v1 = tile_v[kThreads]; v2 = tile_v[2 * kThreads]; v3 = tile_v[3 * kThreads];
            // Only the first 64 lanes publish scales; keep all reads in bounds.
            sc = ksb[kp_base + id * BK + (tid & (BK - 1))];
        };
        if (Stage == 2 && n_blocks > 0) fetch(my_idx[0]);
        for (int kb = 0; kb < n_blocks; ++kb) {
            if constexpr (Stage == 1) fetch(my_idx[kb]);
            __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
            auto store = [&](int j, uint4 x, uint4 y) {
                *reinterpret_cast<uint4*>(sK + (rk + j * 16) * kStrideK + ck) = x;
                *reinterpret_cast<uint4*>(sVt + (rv + j * 32) * kStrideV + cv) = y;
            };
            store(0, k0, v0); store(1, k1, v1); store(2, k2, v2); store(3, k3, v3);
            if (tid < BK) sKsb[tid] = sc;
            __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
            if (Stage == 2 && kb + 1 < n_blocks) fetch(my_idx[kb + 1]);
            compute_tile();
        }
    } else {
        for (int kb = 0; kb < n_blocks; ++kb) {
            const int64_t k0 = static_cast<int64_t>(Pilot == 2 ? kb : my_idx[kb]) * BK;

            __syncthreads();
            if constexpr (Tiled) {
                // Adjacent lanes fetch adjacent 16-byte fragments of each 8 KiB
                // K and V slab. The LDS pitches retain the original WMMA view.
                const int8_t* tile_k = ki + kd_base + k0 * HD;
                const int8_t* tile_v = vT + vT_base + k0 * HD;
#pragma unroll
                for (int i = tid; i < BK * HD / 16; i += kThreads) {
                    const int rk = i / (HD / 16), ck = (i % (HD / 16)) * 16;
                    const int rv = i / (BK / 16), cv = (i % (BK / 16)) * 16;
                    *reinterpret_cast<uint4*>(sK + rk * kStrideK + ck) =
                        reinterpret_cast<const uint4*>(tile_k)[i];
                    *reinterpret_cast<uint4*>(sVt + rv * kStrideV + cv) =
                        reinterpret_cast<const uint4*>(tile_v)[i];
                }
            } else {
                for (int idx = tid; idx < BK * (HD / 8); idx += kThreads) {
                    const int p = idx / (HD / 8), c8 = (idx % (HD / 8)) * 8;
                    *reinterpret_cast<uint2*>(sK + p * kStrideK + c8) =
                        *reinterpret_cast<const uint2*>(ki + kd_base + (k0 + p) * HD + c8);
                }
                for (int idx = tid; idx < HD * (BK / 8); idx += kThreads) {
                    const int c = idx / (BK / 8), part = (idx % (BK / 8)) * 8;
                    *reinterpret_cast<uint2*>(sVt + c * kStrideV + part) = *reinterpret_cast<const uint2*>(
                        vT + vT_base + static_cast<int64_t>(c) * Tp + k0 + part);
                }
            }
            for (int idx = tid; idx < BK; idx += kThreads) sKsb[idx] = ksb[kp_base + k0 + idx];
            __syncthreads();
            compute_tile();
        }
    }

    // No perm_key here, so a listed token id indexes ki / ksb / vRow directly.
    if (!Tiled && n_tok > 0) {
        const int NG = (NTB + kTokGroup - 1) / kTokGroup;   // one list per group
        const size_t qs_tok = static_cast<size_t>(bh) * NG + q_block / kTokGroup;
        const int n_sel = imin(tok_cnt[qs_tok], n_tok);
        const uint32_t* my_tok = tok_idx + qs_tok * n_tok;
        for (int ti = 0; ti < (n_sel + BK - 1) / BK; ++ti) {
            const int nvalid = imin(BK, n_sel - ti * BK);
            __syncthreads();
            for (int idx = tid; idx < BK * (HD / 8); idx += kThreads) {
                const int p = idx / (HD / 8), c8 = (idx % (HD / 8)) * 8;
                uint2 val = make_uint2(0u, 0u);
                if (p < nvalid) {
                    val = *reinterpret_cast<const uint2*>(
                        ki + kd_base + static_cast<int64_t>(my_tok[ti * BK + p]) * HD + c8);
                }
                *reinterpret_cast<uint2*>(sK + p * kStrideK + c8) = val;
            }
            // a padded slot carries a zero scale and a kNeg bias, like a dead key
            for (int idx = tid; idx < BK; idx += kThreads) {
                sKsb[idx] = idx < nvalid ? ksb[kp_base + my_tok[ti * BK + idx]]
                                         : make_float2(0.f, kNeg);
            }
            // V^T wants keys contiguous per channel, so an arbitrary token set has
            // to come from the row-major copy and be scattered byte by byte
            for (int idx = tid; idx < (HD / 16) * BK; idx += kThreads) {
                const int c16 = (idx / BK) * 16, p = idx % BK;
                __attribute__((aligned(16))) int8_t raw[16] = {0};
                if (p < nvalid) {
                    *reinterpret_cast<uint4*>(raw) = *reinterpret_cast<const uint4*>(
                        vRow + (static_cast<int64_t>(bh) * Tp + my_tok[ti * BK + p]) * HD + c16);
                }
#pragma unroll
                for (int i = 0; i < 16; ++i) sVt[(c16 + i) * kStrideV + p] = raw[i];
            }
            __syncthreads();
            compute_tile();
        }
    }

    if (q_row >= T) return;
    // l is zero only when a row got no mass from either branch; zeros are right there
    const float inv = 1.f / fmaxf(l_r, 1e-30f);
    // Write the original post-RoPE query row. One-to-one mapping means
    // this also works when out reuses the consumed V allocation.
    static_assert(!Pilot || (Tiled && !Mapped));
    const int dst = Pilot ? ((Pilot-1)*pilots + sample)*BQ + wave*16 + r
                          : (Mapped ? order[q_row] : q_row);
    TOut* orow = out + bh_base + static_cast<int64_t>(dst) * H * HD;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        float vals[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            vals[e] = o_acc[nt][e] * inv * vsc[vsc_base + nt * 16 + acc_row(lane, e)];
        }
        store_o_tile<TOut>(orow, nt * 16, vals, lane);
    }
}

// Fixed reduction order; only per-head squared error is needed to rank
// contributions to the global relative L2. No host synchronization.
__global__ __launch_bounds__(256) void pilot_error(const __bf16* paired, float* scores, int H, int samples) {
    const int h = blockIdx.x, tid = threadIdx.x;
    const int count = samples * BQ * HD;
    float sum = 0.f;
    for (int i = tid; i < count; i += 256) {
        const int at = (i / HD * H + h) * HD + i % HD;
        float d = static_cast<float>(paired[at]) - static_cast<float>(paired[at + count * H]);
        sum = fmaf(d, d, sum);
    }
    __shared__ float values[256];
    values[tid] = sum;
    __syncthreads();
    for (int width = 128; width; width >>= 1) {
        if (tid < width) values[tid] += values[tid + width];
        __syncthreads();
    }
    if (tid == 0) scores[h] = values[0];
}

__global__ void select_heads(const float* scores, int* selected, int H, int budget, int zero_heads) {
    const int h = threadIdx.x;
    if (h >= H) return;
    const float value = scores[h];
    int rank = 0;
    for (int i = 0; i < H; ++i) {
        const float other = scores[i];
        rank += other > value || (other == value && i < h);
    }
    // For threshold tiers: 2 = tau 0, 1 = tau 0.5, 0 = leave at tau 1.
    // For full promotion (-1), keep the original 0/1 selection flags.
    selected[h] = rank < zero_heads ? 2 : int(rank < budget);
}

// Replace the entire route state, not just the list. Otherwise the pooled
// tail would double count keys which the promoted head now visits exactly.
__global__ void promote_heads(const int* selected, uint16_t* idx, int32_t* cnt,
                              __bf16* o, float* m, float* l, int NTB) {
    if (!selected[blockIdx.y]) return;
    const int qb = blockIdx.y * NTB + blockIdx.x, tid = threadIdx.x;
    for (int i = tid; i < NTB; i += HD) idx[qb * NTB + i] = static_cast<uint16_t>(i);
    o[qb * HD + tid] = static_cast<__bf16>(0.f);
    if (tid == 0) {
        cnt[qb] = NTB;
        m[qb] = kNeg;
        l[qb] = 0.f;
    }
}

}  // namespace
}  // namespace comfy::hip_backend::sol

using namespace comfy::hip_backend::sol;

void launch_sol_exact(const void* qi, const void* qs, const void* ki, const void* ksb,
                      const void* vT, const void* vsc, const void* blk_idx, const void* blk_cnt,
                      const void* o_part, const void* m_part, const void* l_part,
                      const void* vRow, const void* tok_idx, const void* tok_cnt, int n_tok,
                      void* out, int B, int T, int Tp, int H, int NQ, int NTB, float scale_log2,
                      int elem, hipStream_t stream, bool tiled, const int32_t* query_order, int stage,
                      int32_t* jobs) {
    if (jobs) {
        const int batches = (NQ + kBatchBlocks - 1) / kBatchBlocks;
        auto counts = static_cast<const int32_t*>(blk_cnt);
        if (stage == 3) sol_dispatch_order<32><<<batches, 256, 0, stream>>>(counts, jobs, NQ, H);
        else sol_dispatch_order<8><<<batches, 256, 0, stream>>>(counts, jobs, NQ, H);
        sol_check(hipGetLastError(), "building SOL dispatch order");
    }
    for (int first = 0; first < NQ; first += kBatchBlocks) {
        const int width = NQ - first < kBatchBlocks ? NQ - first : kBatchBlocks;
        dim3 grid = jobs ? dim3(width * H) : dim3(width, B * H);
#define SOLX_LAUNCH(TOut, Tiled, Mapped, Stage, Scheduled)                                             \
    sol_exact_kernel<TOut, Tiled, Mapped, 0, Stage, Scheduled><<<grid, kThreads, 0, stream>>>(     \
        static_cast<const int8_t*>(qi), static_cast<const float*>(qs),                       \
        static_cast<const int8_t*>(ki), static_cast<const float2*>(ksb),                     \
        static_cast<const int8_t*>(vT), static_cast<const float*>(vsc),                      \
        static_cast<const uint16_t*>(blk_idx), static_cast<const int32_t*>(blk_cnt),         \
        static_cast<const __bf16*>(o_part), static_cast<const float*>(m_part),               \
        static_cast<const float*>(l_part), static_cast<const int8_t*>(vRow),                 \
        static_cast<const uint32_t*>(tok_idx), static_cast<const int32_t*>(tok_cnt), n_tok,  \
        static_cast<TOut*>(out), T, Tp, H, NTB, scale_log2, first, jobs ? jobs : query_order, 0)
        if (jobs) {
            SOLX_LAUNCH(__bf16, true, false, 0, true);
        } else if (stage == 2) {
            SOLX_LAUNCH(__bf16, true, false, 2, false);
        } else if (stage == 1) {
            SOLX_LAUNCH(__bf16, true, false, 1, false);
        } else if (query_order) {
            SOLX_LAUNCH(__bf16, true, true, 0, false);
        } else if (tiled) {
            SOLX_LAUNCH(__bf16, true, false, 0, false);
        } else if (elem == kSolFp16) {
            SOLX_LAUNCH(_Float16, false, false, 0, false);
        } else {
            SOLX_LAUNCH(__bf16, false, false, 0, false);
        }
#undef SOLX_LAUNCH
        sol_check(hipGetLastError(), "launching SOL query batch");
    }
}

// Only the H3 diagnostic launches this path. The first 2*samples*64 rows of
// output temporarily hold paired BF16 results, then all T rows are written
// by the regular exact launch. Selection metadata needs 8 bytes per head.
void launch_sol_head_pilot(const void* qi, const void* qs, const void* ki, const void* ksb,
                           const void* vT, const void* vsc, void* idx, void* cnt, void* o,
                           void* m, void* l, void* out, void* stats, int T, int Tp, int H,
                           int NTB, int prefix, int suffix, int budget, float scale, hipStream_t stream,
                           int zero_heads, int samples) {
    const int span = (suffix < T / BQ ? suffix : T / BQ) - prefix;
    auto sample = [&](auto pass) {
        sol_exact_kernel<__bf16, true, false, decltype(pass)::value>
            <<<dim3(samples, H), kThreads, 0, stream>>>(
                static_cast<const int8_t*>(qi), static_cast<const float*>(qs),
                static_cast<const int8_t*>(ki), static_cast<const float2*>(ksb),
                static_cast<const int8_t*>(vT), static_cast<const float*>(vsc),
                static_cast<const uint16_t*>(idx), static_cast<const int32_t*>(cnt),
                static_cast<const __bf16*>(o), static_cast<const float*>(m), static_cast<const float*>(l),
                nullptr, nullptr, nullptr, 0, static_cast<__bf16*>(out), T, Tp, H, NTB, scale,
                prefix, nullptr, span);
        sol_check(hipGetLastError(), "sampling SOL head error");
    };
    sample(std::integral_constant<int, 1>{});
    sample(std::integral_constant<int, 2>{});
    auto* scores = static_cast<float*>(stats);
    auto* selected = reinterpret_cast<int*>(scores + H);
    pilot_error<<<H, 256, 0, stream>>>(static_cast<const __bf16*>(out), scores, H, samples);
    sol_check(hipGetLastError(), "measuring SOL head error");
    select_heads<<<1, 64, 0, stream>>>(scores, selected, H, budget, zero_heads);
    sol_check(hipGetLastError(), "ranking SOL heads");
    if (zero_heads >= 0) return;  // reroute selected heads before the final exact pass
    promote_heads<<<dim3(NTB,H), HD, 0, stream>>>(selected, static_cast<uint16_t*>(idx),
        static_cast<int32_t*>(cnt), static_cast<__bf16*>(o), static_cast<float*>(m),
        static_cast<float*>(l), NTB);
    sol_check(hipGetLastError(), "promoting SOL heads");
}
