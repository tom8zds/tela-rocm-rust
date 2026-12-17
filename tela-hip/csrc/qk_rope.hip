// Fused per-head RMSNorm + split-half RoPE on q and k, bf16 in place.
//
// For every (row, head): normalise the 128 dims with the learned q_norm/k_norm weight, then
// rotate the first `rot_dim` dims in pairs (i, i + rot_dim/2) using the row's angles.
// One CTA per (row, head), one thread per dim, the normalised head staged in shared memory so
// both halves of a pair can be read.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

namespace {

constexpr int kHeadDim = 128;

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffffffffffull, v, off);
  return v;
}

__device__ __forceinline__ float block_sum(float v, float* shared) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) shared[warp] = v;
  __syncthreads();
  const int warps = blockDim.x >> 5;
  v = (threadIdx.x < warps) ? shared[threadIdx.x] : 0.f;
  if (warp == 0) v = warp_sum(v);
  return v;
}

}  // namespace

// q/k: [rows, heads*head_dim]; angles: [rows, rot_dim/2]; weight: [head_dim].
extern "C" __global__ void qk_norm_rope_kernel(__hip_bfloat16* __restrict__ x,
                                               const __hip_bfloat16* __restrict__ weight,
                                               const float* __restrict__ cos,
                                               const float* __restrict__ sin, float eps, int rows,
                                               int heads, int rot_dim) {
  __shared__ float stage[kHeadDim];
  __shared__ float s_inv;

  const int job = blockIdx.x;
  if (job >= rows * heads) return;
  const int row = job / heads;
  const int head = job % heads;
  const int inner = heads * kHeadDim;
  __hip_bfloat16* xr = x + (long long)row * inner + head * kHeadDim;

  float ss = 0.f;
  for (int c = threadIdx.x; c < kHeadDim; c += blockDim.x) {
    const float v = __bfloat162float(xr[c]);
    ss = fmaf(v, v, ss);
  }
  __shared__ float red[32];
  ss = block_sum(ss, red);
  if (threadIdx.x == 0) s_inv = rsqrtf(ss / float(kHeadDim) + eps);
  __syncthreads();
  const float inv = s_inv;

  for (int c = threadIdx.x; c < kHeadDim; c += blockDim.x) {
    stage[c] = __bfloat162float(xr[c]) * inv * __bfloat162float(weight[c]);
  }
  __syncthreads();

  const int half = rot_dim / 2;
  for (int i = threadIdx.x; i < half; i += blockDim.x) {
    const float a = stage[i];
    const float b = stage[i + half];
    const float co = cos[(long long)row * half + i];
    const float si = sin[(long long)row * half + i];
    xr[i] = __float2bfloat16(a * co - b * si);
    xr[i + half] = __float2bfloat16(a * si + b * co);
  }
  // dims past rot_dim are copied through unchanged
  for (int c = rot_dim + threadIdx.x; c < kHeadDim; c += blockDim.x) {
    xr[c] = __float2bfloat16(stage[c]);
  }
}

extern "C" int hip_qk_norm_rope(void* x, const void* weight, const float* cos, const float* sin,
                                float eps, int rows, int heads, int rot_dim) {
  const int jobs = rows * heads;
  qk_norm_rope_kernel<<<jobs, kHeadDim>>>((__hip_bfloat16*)x, (const __hip_bfloat16*)weight, cos,
                                          sin, eps, rows, heads, rot_dim);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

// Diagnostic H3 tiled forward. Input is one local tile of projected BF16
// rows. Outputs and the two angle pointers are offset by the caller.
namespace {
using BF = __hip_bfloat16;
constexpr int kVideoHeads = 56, kInner = kVideoHeads * kHeadDim;
constexpr int kHalfRot = 48;

__device__ __forceinline__ void write_pair(BF* dst, int i, float a, float b, float co, float si) {
  // Preserve the original gfx1100 contraction: round the sine product
  // first in each component. Inlining Q and K can otherwise swap the FMA.
  dst[i] = __float2bfloat16(fmaf(a, co, -(b * si)));
  dst[i + kHalfRot] = __float2bfloat16(fmaf(b, co, a * si));
}

// Same 4-wave tree as qk_norm_rope_kernel. Q and K reductions share the
// barriers, but their partial sums and normalized FP32 channels are distinct.
__global__ __launch_bounds__(128) void video_split_rope_block(
    const BF* __restrict__ src, BF* __restrict__ q, BF* __restrict__ k, BF* __restrict__ v,
    const BF* __restrict__ qw, const BF* __restrict__ kw,
    const float* __restrict__ co, const float* __restrict__ si, float eps) {
  const int job = blockIdx.x, row = job / kVideoHeads, c = threadIdx.x;
  const int out = job * kHeadDim, in = out + 2 * row * kInner;
  const float a = __bfloat162float(src[in + c]);
  const float b = __bfloat162float(src[in + kInner + c]);
  v[out + c] = src[in + 2 * kInner + c];
  __shared__ float qsum[4], ksum[4], qi, ki, x[kHeadDim], y[kHeadDim];
  const float qa = warp_sum(fmaf(a, a, 0.f)), kb = warp_sum(fmaf(b, b, 0.f));
  if (!(c & 31)) { qsum[c >> 5] = qa; ksum[c >> 5] = kb; }
  __syncthreads();
  if (c < 32) {
    const float qs = warp_sum(c < 4 ? qsum[c] : 0.f);
    const float ks = warp_sum(c < 4 ? ksum[c] : 0.f);
    if (!c) {
      qi = rsqrtf(qs / float(kHeadDim) + eps);
      ki = rsqrtf(ks / float(kHeadDim) + eps);
    }
  }
  __syncthreads();
  x[c] = a * qi * __bfloat162float(qw[c]);
  y[c] = b * ki * __bfloat162float(kw[c]);
  __syncthreads();
  if (c < kHalfRot) {
    const int pos = row * kHalfRot + c;
    write_pair(q + out, c, x[c], x[c + kHalfRot], co[pos], si[pos]);
    write_pair(k + out, c, y[c], y[c + kHalfRot], co[pos], si[pos]);
  } else if (c >= 2 * kHalfRot) {
    q[out + c] = __float2bfloat16(x[c]);
    k[out + c] = __float2bfloat16(y[c]);
  }
}

__device__ __forceinline__ void video_wave_one(const BF* src, BF* dst, const BF* weight,
                                              const float* co, const float* si, float eps, int lane) {
  float x[4], sums[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[i] = __bfloat162float(src[lane + i * 32]);
    sums[i] = warp_sum(fmaf(x[i], x[i], 0.f));
  }
  // The old second reduction takes lanes 0+2, 1+3, then adds the two.
  // Only lane zero holds valid quarter sums. Broadcast its result.
  const float ss = (sums[0] + sums[2]) + (sums[1] + sums[3]);
  const float inv = rsqrtf(__shfl_sync(0xffffffffffffffffull, ss, 0, 32) / float(kHeadDim) + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = x[i] * inv * __bfloat162float(weight[lane + i * 32]);
  // Pairs (0..31,48..79) and (32..47,80..95). All lanes participate
  // in the exchanges, including those without a second pair to write.
  const float b0 = __shfl_xor_sync(0xffffffffffffffffull, lane < 16 ? x[2] : x[1], 16, 32);
  const float b1 = __shfl_xor_sync(0xffffffffffffffffull, x[2], 16, 32);
  write_pair(dst, lane, x[0], b0, co[lane], si[lane]);
  if (lane < 16) write_pair(dst, lane + 32, x[1], b1, co[lane + 32], si[lane + 32]);
  dst[lane + 96] = __float2bfloat16(x[3]);
}

template <int Waves>
__global__ __launch_bounds__(32 * Waves) void video_split_rope_wave(
    const BF* __restrict__ src, BF* __restrict__ q, BF* __restrict__ k, BF* __restrict__ v,
    const BF* __restrict__ qw, const BF* __restrict__ kw,
    const float* __restrict__ cos, const float* __restrict__ sin, float eps) {
  static_assert(kVideoHeads % Waves == 0);
  const int job = blockIdx.x * Waves + threadIdx.x / 32;
  const int row = job / kVideoHeads, lane = threadIdx.x & 31;
  const int out = job * kHeadDim, in = out + 2 * row * kInner;
  const float* co = cos + row * kHalfRot;
  const float* si = sin + row * kHalfRot;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v[out + lane + 32 * i] = src[in + 2 * kInner + lane + 32 * i];
  video_wave_one(src + in, q + out, qw, co, si, eps, lane);
  video_wave_one(src + in + kInner, k + out, kw, co, si, eps, lane);
}
}  // namespace

extern "C" int tela_video_split_rope(const BF* src, BF* q, BF* k, BF* v,
                                      const BF* qw, const BF* kw, const float* co,
                                      const float* si, float eps, int rows, int mode) {
  if (rows < 1 || rows > 65535 || !src || !q || !k || !v || !qw || !kw || !co || !si ||
      q == k || q == v || k == v || src == q || src == k || src == v || !(eps > 0.f))
    return int(hipErrorInvalidValue);
  const int jobs = rows * kVideoHeads;
  switch (mode) {
    case 1: video_split_rope_block<<<jobs, 128>>>(src,q,k,v,qw,kw,co,si,eps); break;
    case 2: video_split_rope_wave<1><<<jobs, 32>>>(src,q,k,v,qw,kw,co,si,eps); break;
    case 3: video_split_rope_wave<4><<<jobs / 4, 128>>>(src,q,k,v,qw,kw,co,si,eps); break;
    default: return int(hipErrorInvalidValue);
  }
  return int(hipGetLastError());
}
