// RelayVSR standalone video upscaler kernels: DiT and per-frame Flash VAE.
// Plain HIP SIMT implementations (f32 accumulate) written for correctness.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cmath>
#include <cstdint>
#include <cstddef>

namespace {

using bf16 = __hip_bfloat16;
using u8 = unsigned char;
using i8 = int8_t;

constexpr unsigned long long kWaveMask = 0xffffffffffffffffull;

__device__ __forceinline__ float bf2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float bf2f(const void* p, long long i) {
  return __bfloat162float(reinterpret_cast<const bf16*>(p)[i]);
}
__device__ __forceinline__ bf16 f2bf(float x) {
  uint32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return __ushort_as_bfloat16((unsigned short)((u >> 16) | 0x0040u));
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return __ushort_as_bfloat16((unsigned short)(u >> 16));
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(kWaveMask, v, off, 32);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(kWaveMask, v, off, 32));
  return v;
}
// Block reduction for 256-thread blocks. `red` needs >= 8 floats.
__device__ __forceinline__ float block_sum256(float v, float* red) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float total = 0.0f;
  if (warp == 0) {
    float x = (lane < 8) ? red[lane] : 0.0f;
    x = warp_sum(x);
    if (lane == 0) red[0] = x;
  }
  __syncthreads();
  total = red[0];
  __syncthreads();
  return total;
}
__device__ __forceinline__ float block_max256(float v, float* red) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = warp_max(v);
  if (lane == 0) red[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float x = (lane < 8) ? red[lane] : -INFINITY;
    x = warp_max(x);
    if (lane == 0) red[0] = x;
  }
  __syncthreads();
  const float out = red[0];
  __syncthreads();
  return out;
}

__device__ __forceinline__ float silu_f32(float v) { return v / (1.0f + __expf(-v)); }
__device__ __forceinline__ float gelu_tanh_f32(float x) {
  constexpr float k = 0.7978845608028654f;
  return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
}

// ---------------------------------------------------------------------------
// Deterministic Philox4x32-10 standard normal noise
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t mulhi_u32(uint32_t a, uint32_t b) {
  return (uint32_t)(((uint64_t)a * (uint64_t)b) >> 32);
}
__device__ __forceinline__ uint4 philox_eval(uint4 ctr, uint2 key) {
  constexpr uint32_t m0 = 0xD2511F53u, m1 = 0xCD9E8D57u;
  constexpr uint32_t w0 = 0x9E3779B9u, w1 = 0xBB67AE85u;
#pragma unroll
  for (int round = 0; round < 10; ++round) {
    const uint32_t hi0 = mulhi_u32(m0, ctr.x);
    const uint32_t lo0 = m0 * ctr.x;
    const uint32_t hi1 = mulhi_u32(m1, ctr.z);
    const uint32_t lo1 = m1 * ctr.z;
    ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
    if (round < 9) {
      key.x += w0;
      key.y += w1;
    }
  }
  return ctr;
}
__device__ __forceinline__ void box_muller(uint32_t x, uint32_t y, float& out0, float& out1) {
  constexpr float inv = 2.3283064e-10f;
  constexpr float inv2pi = 2.3283064e-10f * 6.2831855f;
  const float u = (float)x * inv + (inv * 0.5f);
  const float v = (float)y * inv2pi + (inv2pi * 0.5f);
  const float s = sqrtf(-2.0f * logf(u));
  float sn = 0.0f, cs = 0.0f;
  sincosf(v, &sn, &cs);
  out0 = sn * s;
  out1 = cs * s;
}
__global__ void fill_normal_kernel(float* __restrict__ out, long long count, unsigned long long seed) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long base = idx * 4;
  if (base >= count) return;
  const uint2 key = make_uint2((uint32_t)seed, (uint32_t)(seed >> 32));
  const uint4 ctr = make_uint4(0u, 0u, (uint32_t)idx, (uint32_t)((uint64_t)idx >> 32));
  const uint4 w = philox_eval(ctr, key);
  float a0, a1, b0, b1;
  box_muller(w.x, w.y, a0, a1);
  box_muller(w.z, w.w, b0, b1);
  const float vals[4] = {a0, a1, b0, b1};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (base + i < count) out[base + i] = vals[i];
  }
}

// ---------------------------------------------------------------------------
// Low-res unshuffle and padding
// ---------------------------------------------------------------------------
__global__ void u8_to_lq_kernel(const u8* __restrict__ rgb, bf16* __restrict__ out, int frames, int h_in, int w_in,
                                int h_lat, int w_lat, int scale) {
  const int unshuffle = 4 * scale;
  const int upsample = (scale == 2) ? 1 : 4;
  const int cols = 3 * unshuffle * unshuffle;
  const long long total = (long long)frames * h_lat * w_lat * cols;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const long long row = idx / cols;
  const int col = (int)(idx - row * cols);
  const int c = col / (unshuffle * unshuffle);
  const int rem_c = col - c * unshuffle * unshuffle;
  const int dy = rem_c / unshuffle;
  const int dx = rem_c - dy * unshuffle;
  const int lx = (int)(row % w_lat);
  const long long rem_r = row / w_lat;
  const int ly = (int)(rem_r % h_lat);
  const int f = (int)(rem_r / h_lat);
  const u8* plane = rgb + (size_t)f * h_in * w_in * 3;
  float val;
  if (upsample == 1) {
    const int sy = min(ly * unshuffle + dy, h_in - 1);
    const int sx = min(lx * unshuffle + dx, w_in - 1);
    val = (float)plane[((size_t)sy * w_in + sx) * 3 + c];
  } else {
    const float fy = fmaf((float)(ly * unshuffle + dy) + 0.5f, 1.0f / (float)upsample, -0.5f);
    const float fx = fmaf((float)(lx * unshuffle + dx) + 0.5f, 1.0f / (float)upsample, -0.5f);
    const float y0f = floorf(fy), x0f = floorf(fx);
    const float wy = fy - y0f, wx = fx - x0f;
    const int y0 = min(max((int)y0f, 0), h_in - 1);
    const int y1 = min(max((int)y0f + 1, 0), h_in - 1);
    const int x0 = min(max((int)x0f, 0), w_in - 1);
    const int x1 = min(max((int)x0f + 1, 0), w_in - 1);
    const float v00 = (float)plane[((size_t)y0 * w_in + x0) * 3 + c];
    const float v01 = (float)plane[((size_t)y0 * w_in + x1) * 3 + c];
    const float v10 = (float)plane[((size_t)y1 * w_in + x0) * 3 + c];
    const float v11 = (float)plane[((size_t)y1 * w_in + x1) * 3 + c];
    const float top = fmaf(v01 - v00, wx, v00);
    const float bot = fmaf(v11 - v10, wx, v10);
    val = fmaf(bot - top, wy, top);
  }
  out[idx] = f2bf(fmaf(val, 2.0f / 255.0f, -1.0f));
}

__global__ void u8_to_lr_padded_kernel(const u8* __restrict__ rgb, bf16* __restrict__ out, int frames, int h_in,
                                       int w_in, int h_lq, int w_lq) {
  const long long total = (long long)frames * h_lq * w_lq * 3;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = (int)(idx % 3);
  long long rem = idx / 3;
  const int x = (int)(rem % w_lq);
  rem /= w_lq;
  const int y = (int)(rem % h_lq);
  const int f = (int)(rem / h_lq);
  const int sy = min(y, h_in - 1);
  const int sx = min(x, w_in - 1);
  const u8 px = rgb[(((size_t)f * h_in + sy) * w_in + sx) * 3 + c];
  out[idx] = f2bf((float)px * (2.0f / 255.0f) - 1.0f);
}

// ---------------------------------------------------------------------------
// Normalisations and activations
// ---------------------------------------------------------------------------
__global__ void rms_norm_silu_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w, bf16* __restrict__ out,
                                     int cols, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float red[8];
  const bf16* xr = x + (size_t)row * cols;
  bf16* yr = out + (size_t)row * cols;
  float ss = 0.0f;
  for (int c = tid; c < cols; c += 256) {
    const float v = bf2f(xr[c]);
    ss = fmaf(v, v, ss);
  }
  const float inv = rsqrtf(block_sum256(ss, red) / (float)cols + eps);
  for (int c = tid; c < cols; c += 256) {
    const float v = bf2f(xr[c]) * inv * bf2f(w[c]);
    yr[c] = f2bf(silu_f32(v));
  }
}

__global__ void ada_norm_center_kernel(const bf16* __restrict__ x, const float* __restrict__ shift,
                                       const float* __restrict__ scale, bf16* __restrict__ out, int cols, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float red[8];
  const bf16* xr = x + (size_t)row * cols;
  bf16* yr = out + (size_t)row * cols;
  float sum = 0.0f;
  for (int c = tid; c < cols; c += 256) sum += bf2f(xr[c]);
  const float mean = block_sum256(sum, red) / (float)cols;
  float ss = 0.0f;
  for (int c = tid; c < cols; c += 256) {
    const float d = bf2f(xr[c]) - mean;
    ss = fmaf(d, d, ss);
  }
  const float inv = rsqrtf(block_sum256(ss, red) / (float)cols + eps);
  for (int c = tid; c < cols; c += 256) {
    const float normed = (bf2f(xr[c]) - mean) * inv;
    yr[c] = f2bf(fmaf(normed, 1.0f + scale[c], shift[c]));
  }
}

__global__ void layer_norm_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w, const bf16* __restrict__ b,
                                  bf16* __restrict__ out, int cols, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float red[8];
  const bf16* xr = x + (size_t)row * cols;
  bf16* yr = out + (size_t)row * cols;
  float sum = 0.0f;
  for (int c = tid; c < cols; c += 256) sum += bf2f(xr[c]);
  const float mean = block_sum256(sum, red) / (float)cols;
  float ss = 0.0f;
  for (int c = tid; c < cols; c += 256) {
    const float d = bf2f(xr[c]) - mean;
    ss = fmaf(d, d, ss);
  }
  const float inv = rsqrtf(block_sum256(ss, red) / (float)cols + eps);
  for (int c = tid; c < cols; c += 256) {
    const float v = (bf2f(xr[c]) - mean) * inv;
    yr[c] = f2bf(fmaf(v, bf2f(w[c]), bf2f(b[c])));
  }
}

__global__ void rms_norm_bf16_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w, bf16* __restrict__ out,
                                     int cols, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float red[8];
  const bf16* xr = x + (size_t)row * cols;
  bf16* yr = out + (size_t)row * cols;
  float ss = 0.0f;
  for (int c = tid; c < cols; c += 256) {
    const float v = bf2f(xr[c]);
    ss = fmaf(v, v, ss);
  }
  const float inv = rsqrtf(block_sum256(ss, red) / (float)cols + eps);
  for (int c = tid; c < cols; c += 256) yr[c] = f2bf(bf2f(xr[c]) * inv * bf2f(w[c]));
}

__global__ void rms_norm_add_embed_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                          const bf16* __restrict__ embed, bf16* __restrict__ out, int cols, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float red[8];
  const bf16* xr = x + (size_t)row * cols;
  bf16* yr = out + (size_t)row * cols;
  float ss = 0.0f;
  for (int c = tid; c < cols; c += 256) {
    const float v = bf2f(xr[c]);
    ss = fmaf(v, v, ss);
  }
  const float inv = rsqrtf(block_sum256(ss, red) / (float)cols + eps);
  for (int c = tid; c < cols; c += 256) {
    const float y = bf2f(f2bf(bf2f(xr[c]) * inv * bf2f(w[c])));
    const float e = embed ? bf2f(embed[c]) : 0.0f;
    yr[c] = f2bf(y + e);
  }
}

__global__ void full_rmsnorm_rope_kernel(bf16* __restrict__ x, const bf16* __restrict__ w,
                                         const float2* __restrict__ rope, int dim, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int pairs = dim >> 1;
  __shared__ float red[8];
  __shared__ float2 s_rope[64];
  if (rope && tid < 64) s_rope[tid] = rope[(size_t)row * 64 + tid];
  __syncthreads();
  bf16* xr = x + (size_t)row * dim;
  float ss = 0.0f;
  for (int p = tid; p < pairs; p += 256) {
    const float a = bf2f(xr[2 * p]);
    const float b = bf2f(xr[2 * p + 1]);
    ss = fmaf(a, a, fmaf(b, b, ss));
  }
  const float inv = rsqrtf(block_sum256(ss, red) / (float)dim + eps);
  for (int p = tid; p < pairs; p += 256) {
    const float y0 = bf2f(xr[2 * p]) * inv * bf2f(w[2 * p]);
    const float y1 = bf2f(xr[2 * p + 1]) * inv * bf2f(w[2 * p + 1]);
    float r0 = y0, r1 = y1;
    if (rope) {
      const float2 cs = s_rope[p & 63];
      r0 = fmaf(y0, cs.x, -(y1 * cs.y));
      r1 = fmaf(y0, cs.y, y1 * cs.x);
    }
    xr[2 * p] = f2bf(r0);
    xr[2 * p + 1] = f2bf(r1);
  }
}

__global__ void q_rope_hd64_kernel(const bf16* __restrict__ q_in, const float2* __restrict__ rope,
                                   bf16* __restrict__ q_out, int rows, int q_heads, int qkv_stride) {
  const long long total = (long long)rows * q_heads * 32;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int p = (int)(idx % 32);
  const long long t = idx / 32;
  const int h = (int)(t % q_heads);
  const int row = (int)(t / q_heads);
  const bf16* src = q_in + (size_t)row * qkv_stride + (size_t)h * 64 + 2 * p;
  const float2 cs = rope[(size_t)row * 32 + p];
  const float a = bf2f(src[0]), b = bf2f(src[1]);
  bf16* dst = q_out + ((size_t)row * q_heads + h) * 64 + 2 * p;
  dst[0] = f2bf(fmaf(a, cs.x, -(b * cs.y)));
  dst[1] = f2bf(fmaf(a, cs.y, b * cs.x));
}

__global__ void kv_norm_rope_hd64_kernel(const bf16* __restrict__ k_in, const bf16* __restrict__ v_in,
                                         const bf16* __restrict__ key_norm, const bf16* __restrict__ val_norm,
                                         const float2* __restrict__ rope, bf16* __restrict__ k_raw_out,
                                         bf16* __restrict__ k_rot_out, bf16* __restrict__ v_out, int rows,
                                         int kv_heads, int qkv_stride, float eps) {
  const long long total = (long long)rows * kv_heads;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int row = (int)(idx / kv_heads);
  const int h = (int)(idx % kv_heads);
  const bf16* kin = k_in + (size_t)row * qkv_stride + (size_t)h * 64;
  const bf16* vin = v_in + (size_t)row * qkv_stride + (size_t)h * 64;
  const int stride = kv_heads * 64;
  float ssk = 0.0f, ssv = 0.0f;
  for (int i = 0; i < 64; ++i) {
    const float a = bf2f(kin[i]), b = bf2f(vin[i]);
    ssk = fmaf(a, a, ssk);
    ssv = fmaf(b, b, ssv);
  }
  const float invk = rsqrtf(ssk * (1.0f / 64.0f) + eps);
  const float invv = rsqrtf(ssv * (1.0f / 64.0f) + eps);
  bf16* kraw = k_raw_out ? k_raw_out + (size_t)row * stride + (size_t)h * 64 : nullptr;
  bf16* krot = k_rot_out + (size_t)row * stride + (size_t)h * 64;
  bf16* vo = v_out + (size_t)row * stride + (size_t)h * 64;
  for (int p = 0; p < 32; ++p) {
    const float k0 = bf2f(kin[2 * p]) * invk * bf2f(key_norm[2 * p]);
    const float k1 = bf2f(kin[2 * p + 1]) * invk * bf2f(key_norm[2 * p + 1]);
    const bf16 kn0 = f2bf(k0), kn1 = f2bf(k1);
    if (kraw) {
      kraw[2 * p] = kn0;
      kraw[2 * p + 1] = kn1;
    }
    const float2 cs = rope[(size_t)row * 32 + p];
    const float n0 = bf2f(kn0), n1 = bf2f(kn1);
    krot[2 * p] = f2bf(fmaf(n0, cs.x, -(n1 * cs.y)));
    krot[2 * p + 1] = f2bf(fmaf(n0, cs.y, n1 * cs.x));
    vo[2 * p] = f2bf(bf2f(vin[2 * p]) * invv * bf2f(val_norm[2 * p]));
    vo[2 * p + 1] = f2bf(bf2f(vin[2 * p + 1]) * invv * bf2f(val_norm[2 * p + 1]));
  }
}

__global__ void apply_rope_hd64_kernel(const bf16* __restrict__ src, const float2* __restrict__ rope,
                                       bf16* __restrict__ dst, int rows, int heads) {
  const long long total = (long long)rows * heads * 32;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int p = (int)(idx % 32);
  const long long t = idx / 32;
  const int h = (int)(t % heads);
  const int row = (int)(t / heads);
  const bf16* s = src + ((size_t)row * heads + h) * 64 + 2 * p;
  bf16* d = dst + ((size_t)row * heads + h) * 64 + 2 * p;
  const float2 cs = rope[(size_t)row * 32 + p];
  const float a = bf2f(s[0]), b = bf2f(s[1]);
  d[0] = f2bf(fmaf(a, cs.x, -(b * cs.y)));
  d[1] = f2bf(fmaf(a, cs.y, b * cs.x));
}

__global__ void stage_block_mod_kernel(const bf16* __restrict__ e0, const bf16* __restrict__ blk, float* __restrict__ out,
                                       int count) {
  const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < count) out[i] = bf2f(blk[i]) + bf2f(e0[i]);
}
__global__ void stage_head_mod_kernel(const bf16* __restrict__ e, const bf16* __restrict__ head_mod,
                                      float* __restrict__ shift, float* __restrict__ scale, int dim) {
  const int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (d >= dim) return;
  const float ev = bf2f(e[d]);
  shift[d] = bf2f(head_mod[d]) + ev;
  scale[d] = bf2f(head_mod[dim + d]) + ev;
}

// ---------------------------------------------------------------------------
// ConvRot int8 activation/weight quantization
// ---------------------------------------------------------------------------
__device__ __forceinline__ void h4_vals(float a0, float a1, float a2, float a3, float scale, float& r0, float& r1,
                                        float& r2, float& r3) {
  const float s = (a0 + a1) + (a2 + a3);
  r0 = (s - 2.0f * a3) * scale;
  r1 = (s - 2.0f * a2) * scale;
  r2 = (s - 2.0f * a1) * scale;
  r3 = (s - 2.0f * a0) * scale;
}

__device__ __forceinline__ void rotate256_shared(float* b) {
  const int tid = (int)threadIdx.x;
  const int t = tid & 63;
  if (tid < 64) {
    const int i = t;
    float r0, r1, r2, r3;
    h4_vals(b[i], b[i + 64], b[i + 128], b[i + 192], 1.0f, r0, r1, r2, r3);
    b[i] = r0;
    b[i + 64] = r1;
    b[i + 128] = r2;
    b[i + 192] = r3;
  }
  __syncthreads();
  if (tid < 64) {
    const int j = (t / 16) * 64;
    const int i = t - (j / 64) * 16;
    const int k = j + i;
    float r0, r1, r2, r3;
    h4_vals(b[k], b[k + 16], b[k + 32], b[k + 48], 1.0f, r0, r1, r2, r3);
    b[k] = r0;
    b[k + 16] = r1;
    b[k + 32] = r2;
    b[k + 48] = r3;
  }
  __syncthreads();
  if (tid < 64) {
    const int j = (t / 4) * 16;
    const int i = t - (j / 16) * 4;
    const int k = j + i;
    float r0, r1, r2, r3;
    h4_vals(b[k], b[k + 4], b[k + 8], b[k + 12], 1.0f, r0, r1, r2, r3);
    b[k] = r0;
    b[k + 4] = r1;
    b[k + 8] = r2;
    b[k + 12] = r3;
  }
  __syncthreads();
  if (tid < 64) {
    const int k = t * 4;
    float r0, r1, r2, r3;
    h4_vals(b[k], b[k + 1], b[k + 2], b[k + 3], 0.0625f, r0, r1, r2, r3);
    b[k] = r0;
    b[k + 1] = r1;
    b[k + 2] = r2;
    b[k + 3] = r3;
  }
  __syncthreads();
}

__global__ void convrot_quant_bf16_kernel(const bf16* __restrict__ x, int cols, int apply_gelu, i8* __restrict__ q,
                                          float* __restrict__ sx) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int groups = cols / 256;
  __shared__ float buf[256];
  __shared__ float red[8];
  float peak = 0.0f;
  for (int pass = 0; pass < 2; ++pass) {
    float inv = 0.0f;
    float scale = 0.0f;
    if (pass == 1) {
      const float top = fmaxf(peak, 1e-30f);
      scale = top / 127.0f;
      inv = 127.0f / top;
    }
    float local_peak = 0.0f;
    for (int g = 0; g < groups; ++g) {
      float v = bf2f(x[(size_t)row * cols + (size_t)g * 256 + tid]);
      if (apply_gelu) v = gelu_tanh_f32(v);
      buf[tid] = v;
      __syncthreads();
      rotate256_shared(buf);
      const float r = buf[tid];
      if (pass == 0) {
        local_peak = fmaxf(local_peak, fabsf(r));
      } else {
        const float qf = fminf(fmaxf(rintf(r * inv), -127.0f), 127.0f);
        q[(size_t)row * cols + (size_t)g * 256 + tid] = (i8)(int)qf;
      }
      __syncthreads();
    }
    if (pass == 0) {
      peak = block_max256(local_peak, red);
    } else if (tid == 0) {
      sx[row] = scale;
    }
  }
}

// ---------------------------------------------------------------------------
// GEMM (bf16 and int8 ConvRot) with fused epilogues
// ---------------------------------------------------------------------------
__device__ __forceinline__ void store_epilogue(float v, int row, int col, int n, const void* bias_bf16,
                                               const float* bias_f32, int mode, const float* gate,
                                               const bf16* residual, bf16* out) {
  float bias = 0.0f;
  if (bias_bf16) bias = bf2f(bias_bf16, col);
  else if (bias_f32) bias = bias_f32[col];
  const size_t idx = (size_t)row * n + col;
  const float vv = v + bias;
  const bf16 delta = f2bf(vv);
  if (mode == 0) {
    out[idx] = delta;
  } else if (mode == 1) {
    const float old = residual ? bf2f(residual[idx]) : 0.0f;
    out[idx] = f2bf(vv + old);
  } else {
    const float old = residual ? bf2f(residual[idx]) : 0.0f;
    const float g = gate ? gate[col] : 1.0f;
    out[idx] = f2bf(fmaf(bf2f(delta), g, old));
  }
}

constexpr int kGemmBM = 64;
constexpr int kGemmBN = 64;
constexpr int kGemmBK = 16;

__global__ void gemm_bf16_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                 const bf16* __restrict__ bias_bf16, const float* __restrict__ bias_f32,
                                 bf16* __restrict__ out, int m, int n, int k, int mode, const float* __restrict__ gate,
                                 const bf16* __restrict__ residual) {
  __shared__ float sa[kGemmBM][kGemmBK + 1];
  __shared__ float sb[kGemmBN][kGemmBK + 1];
  const int tx = threadIdx.x & 15;
  const int ty = threadIdx.x >> 4;
  const int tid = threadIdx.x;
  const int row0 = blockIdx.y * kGemmBM;
  const int col0 = blockIdx.x * kGemmBN;
  float acc[4][4];
#pragma unroll
  for (int r = 0; r < 4; ++r)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;
  for (int k0 = 0; k0 < k; k0 += kGemmBK) {
    for (int i = tid; i < kGemmBM * kGemmBK; i += 256) {
      const int rr = i / kGemmBK, kk = i % kGemmBK;
      const int gr = row0 + rr, gk = k0 + kk;
      sa[rr][kk] = (gr < m && gk < k) ? bf2f(x[(size_t)gr * k + gk]) : 0.0f;
    }
    for (int i = tid; i < kGemmBN * kGemmBK; i += 256) {
      const int cc = i / kGemmBK, kk = i % kGemmBK;
      const int gc = col0 + cc, gk = k0 + kk;
      sb[cc][kk] = (gc < n && gk < k) ? bf2f(w[(size_t)gc * k + gk]) : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kGemmBK; ++kk) {
      const float a[4] = {sa[ty][kk], sa[ty + 16][kk], sa[ty + 32][kk], sa[ty + 48][kk]};
      const float b[4] = {sb[tx][kk], sb[tx + 16][kk], sb[tx + 32][kk], sb[tx + 48][kk]};
#pragma unroll
      for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = fmaf(a[r], b[c], acc[r][c]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int row = row0 + ty + r * 16;
    if (row >= m) continue;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int col = col0 + tx + c * 16;
      if (col >= n) continue;
      store_epilogue(acc[r][c], row, col, n, bias_bf16, bias_f32, mode, gate, residual, out);
    }
  }
}

constexpr int kGemmBK8 = 32;
__global__ void gemm_int8_kernel(const i8* __restrict__ q, const i8* __restrict__ w, const float* __restrict__ sx,
                                 const float* __restrict__ sw, const bf16* __restrict__ bias_bf16, bf16* __restrict__ out,
                                 int m, int n, int k, int mode, const float* __restrict__ gate,
                                 const bf16* __restrict__ residual) {
  __shared__ i8 sa[kGemmBM][kGemmBK8];
  __shared__ i8 sb[kGemmBN][kGemmBK8];
  const int tx = threadIdx.x & 15;
  const int ty = threadIdx.x >> 4;
  const int tid = threadIdx.x;
  const int row0 = blockIdx.y * kGemmBM;
  const int col0 = blockIdx.x * kGemmBN;
  int acc[4][4];
#pragma unroll
  for (int r = 0; r < 4; ++r)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[r][c] = 0;
  for (int k0 = 0; k0 < k; k0 += kGemmBK8) {
    for (int i = tid; i < kGemmBM * kGemmBK8; i += 256) {
      const int rr = i / kGemmBK8, kk = i % kGemmBK8;
      const int gr = row0 + rr, gk = k0 + kk;
      sa[rr][kk] = (gr < m && gk < k) ? q[(size_t)gr * k + gk] : (i8)0;
    }
    for (int i = tid; i < kGemmBN * kGemmBK8; i += 256) {
      const int cc = i / kGemmBK8, kk = i % kGemmBK8;
      const int gc = col0 + cc, gk = k0 + kk;
      sb[cc][kk] = (gc < n && gk < k) ? w[(size_t)gc * k + gk] : (i8)0;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kGemmBK8; ++kk) {
      const int a[4] = {sa[ty][kk], sa[ty + 16][kk], sa[ty + 32][kk], sa[ty + 48][kk]};
      const int b[4] = {sb[tx][kk], sb[tx + 16][kk], sb[tx + 32][kk], sb[tx + 48][kk]};
#pragma unroll
      for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] += a[r] * b[c];
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int row = row0 + ty + r * 16;
    if (row >= m) continue;
    const float row_scale = sx[row];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int col = col0 + tx + c * 16;
      if (col >= n) continue;
      const float v = ((float)acc[r][c] * row_scale) * sw[col];
      store_epilogue(v, row, col, n, bias_bf16, nullptr, mode, gate, residual, out);
    }
  }
}

__global__ void im2col_2d_kernel(const bf16* __restrict__ x, bf16* __restrict__ col, int frames, int h_in, int w_in,
                                 int c_in, int stride, int pad, int h_out, int w_out, int row_start, int row_count) {
  const int cols = 9 * c_in;
  const long long total = (long long)row_count * cols;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int local_row = (int)(idx / cols);
  const int col_idx = (int)(idx - (long long)local_row * cols);
  const int tap = col_idx / c_in;
  const int c = col_idx - tap * c_in;
  const int gidx = row_start + local_row;
  const int hw = h_out * w_out;
  const int f = gidx / hw;
  const int rem = gidx - f * hw;
  const int oh = rem / w_out;
  const int ow = rem - oh * w_out;
  const int kh = tap / 3, kw = tap - kh * 3;
  const int ih = oh * stride + kh - pad;
  const int iw = ow * stride + kw - pad;
  bf16 v = f2bf(0.0f);
  if (f < frames && ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
    v = x[(((size_t)f * h_in + ih) * w_in + iw) * c_in + c];
  }
  col[idx] = v;
}

__global__ void conv2d_3ch_s2_silu_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w_ohwi,
                                          const float* __restrict__ bias, bf16* __restrict__ out, int h_in, int w_in,
                                          int h_out, int w_out) {
  // 256 threads = 4 groups of 64; each group computes one output pixel's 64 channels.
  __shared__ float patch[4][27];
  __shared__ bf16 sw[64][27];
  __shared__ float sb[64];
  const int tid = threadIdx.x;
  for (int i = tid; i < 64 * 27; i += 256) sw[i / 27][i % 27] = w_ohwi[i];
  if (tid < 64) sb[tid] = bias[tid];
  __syncthreads();
  const int grp = tid >> 6;
  const int co = tid & 63;
  const int total_pix = h_out * w_out;
#pragma unroll
  for (int iter = 0; iter < 4; ++iter) {
    const int pix = (int)blockIdx.x * 16 + iter * 4 + grp;
    const bool valid = pix < total_pix;
    if (co < 27) {
      float v = 0.0f;
      if (valid) {
        const int oh = pix / w_out, ow = pix - oh * w_out;
        const int c = co % 3;
        const int tap = co / 3;
        const int kh = tap / 3, kw = tap - kh * 3;
        const int ih = oh * 2 + kh - 1;
        const int iw = ow * 2 + kw - 1;
        if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) v = bf2f(x[((size_t)ih * w_in + iw) * 3 + c]);
      }
      patch[grp][co] = v;
    }
    __syncthreads();
    if (valid) {
      float acc = sb[co];
#pragma unroll
      for (int k = 0; k < 27; ++k) acc = fmaf(patch[grp][k], bf2f(sw[co][k]), acc);
      out[(size_t)pix * 64 + co] = f2bf(silu_f32(acc));
    }
    __syncthreads();
  }
}

__global__ void silu_inplace_kernel(bf16* __restrict__ x, long long count) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) x[i] = f2bf(silu_f32(bf2f(x[i])));
}
__global__ void gelu_inplace_kernel(bf16* __restrict__ x, long long count) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) x[i] = f2bf(gelu_tanh_f32(bf2f(x[i])));
}
__global__ void swiglu_kernel(const bf16* __restrict__ in, bf16* __restrict__ out, int rows, int cols) {
  const long long total = (long long)rows * cols;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int row = (int)(idx / cols);
  const int col = (int)(idx - (long long)row * cols);
  const bf16* base = in + (size_t)row * 2 * cols;
  const float g = bf2f(base[col]);
  const float u = bf2f(base[cols + col]);
  out[idx] = f2bf(silu_f32(g) * u);
}

// ---------------------------------------------------------------------------
// DiT latent patch helpers and KV cache
// ---------------------------------------------------------------------------
__global__ void patch_gather_kernel(const float* __restrict__ x_cthw, float* __restrict__ out, int total_frames,
                                    int start_frame, int frames, int h_lat, int w_lat, int channels) {
  const int hp = h_lat >> 1, wp = w_lat >> 1;
  const int cols = channels * 4;
  const long long total = (long long)frames * hp * wp * cols;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const long long tok = idx / cols;
  const int col = (int)(idx - tok * cols);
  const int c = col >> 2;
  const int dh = (col >> 1) & 1;
  const int dw = col & 1;
  const int pw = (int)(tok % wp);
  const long long rem = tok / wp;
  const int ph = (int)(rem % hp);
  const int f = (int)(rem / hp);
  const int hh = (ph << 1) + dh;
  const int ww = (pw << 1) + dw;
  out[idx] = x_cthw[((size_t)c * total_frames + (start_frame + f)) * h_lat * w_lat + (size_t)hh * w_lat + ww];
}

__global__ void patch_embed_add_kernel(const float* __restrict__ patch_in, const float* __restrict__ w_f32,
                                       const float* __restrict__ bias_f32, bf16* __restrict__ hidden, int dim,
                                       int patch_cols) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float s_patch[256];
  for (int k = tid; k < patch_cols; k += 256) s_patch[k] = patch_in[(size_t)row * patch_cols + k];
  __syncthreads();
  bf16* hrow = hidden + (size_t)row * dim;
  for (int c = tid; c < dim; c += 256) {
    const float* wr = w_f32 + (size_t)c * patch_cols;
    float acc = 0.0f;
    for (int k = 0; k < patch_cols; ++k) acc = fmaf(s_patch[k], wr[k], acc);
    const bf16 patch_bf = f2bf(acc + bias_f32[c]);
    hrow[c] = f2bf(bf2f(hrow[c]) + bf2f(patch_bf));
  }
}

__global__ void unpatchify_flow_kernel(const bf16* __restrict__ head_out, const float* __restrict__ x1_cthw,
                                       bf16* __restrict__ z0_fhwc, int total_frames, int start_frame, int frames,
                                       int h_lat, int w_lat, int channels) {
  const int hp = h_lat >> 1, wp = w_lat >> 1;
  const long long total = (long long)frames * h_lat * w_lat * channels;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = (int)(idx % channels);
  long long rem = idx / channels;
  const int ww = (int)(rem % w_lat);
  rem /= w_lat;
  const int hh = (int)(rem % h_lat);
  const int f = (int)(rem / h_lat);
  const int ph = hh >> 1, pw = ww >> 1;
  const int dh = hh & 1, dw = ww & 1;
  const long long tok = ((long long)f * hp + ph) * wp + pw;
  const int col = ((dh << 1) | dw) * channels + c;
  const float v = bf2f(head_out[tok * (4 * channels) + col]);
  const size_t cthw_idx = ((size_t)c * total_frames + (start_frame + f)) * h_lat * w_lat + (size_t)hh * w_lat + ww;
  const size_t dst_idx = (((size_t)(start_frame + f) * h_lat + hh) * w_lat + ww) * channels + c;
  z0_fhwc[dst_idx] = f2bf(x1_cthw[cthw_idx] - v);
}

__global__ void kv_quantize_kernel(const bf16* __restrict__ src_k, const bf16* __restrict__ src_v,
                                   i8* __restrict__ cache_k, bf16* __restrict__ scale_k, i8* __restrict__ cache_v,
                                   bf16* __restrict__ scale_v, int src_frames, int store_new, int dst_offset, int hw,
                                   int heads) {
  const long long total_rows = (long long)store_new * hw * heads;
  const long long total = total_rows * 2;
  const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= total) return;
  const bool is_v = gid >= total_rows;
  const long long row = is_v ? (gid - total_rows) : gid;
  const int per_frame = hw * heads;
  const int f_rel = (int)(row / per_frame);
  const int pos_head = (int)(row - (long long)f_rel * per_frame);
  const long long src_row = (long long)(src_frames - store_new + f_rel) * per_frame + pos_head;
  const long long dst_row = (long long)(dst_offset + f_rel) * per_frame + pos_head;
  const bf16* src = (is_v ? src_v : src_k) + src_row * 128;
  i8* dst = (is_v ? cache_v : cache_k) + dst_row * 128;
  bf16* sc_out = (is_v ? scale_v : scale_k) + dst_row;
  float amax = 0.0f;
  float vals[128];
  for (int i = 0; i < 128; ++i) {
    const float v = bf2f(src[i]);
    vals[i] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  const float sc_raw = fmaxf(amax * (1.0f / 127.0f), 1.17549435e-38f);
  const bf16 sc_bf = f2bf(sc_raw);
  *sc_out = sc_bf;
  const float inv = 1.0f / bf2f(sc_bf);
  for (int i = 0; i < 128; ++i) {
    const float r = fminf(fmaxf(rintf(vals[i] * inv), -127.0f), 127.0f);
    dst[i] = (i8)(int)r;
  }
}

__global__ void kv_dequantize_kernel(const i8* __restrict__ cache_k, const bf16* __restrict__ scale_k,
                                     const i8* __restrict__ cache_v, const bf16* __restrict__ scale_v,
                                     bf16* __restrict__ dst_k, bf16* __restrict__ dst_v, long long total_rows) {
  const long long total = total_rows * 2;
  const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= total) return;
  const bool is_v = gid >= total_rows;
  const long long row = is_v ? (gid - total_rows) : gid;
  const i8* src = (is_v ? cache_v : cache_k) + row * 128;
  const float sc = bf2f((is_v ? scale_v : scale_k)[row]);
  bf16* dst = (is_v ? dst_v : dst_k) + row * 128;
  for (int i = 0; i < 128; ++i) dst[i] = f2bf((float)src[i] * sc);
}

__global__ void copy_bytes_kernel(u8* __restrict__ dst, const u8* __restrict__ src, long long bytes) {
  const long long words = bytes / 4;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < words) {
    reinterpret_cast<uint32_t*>(dst)[idx] = reinterpret_cast<const uint32_t*>(src)[idx];
  } else if (idx == words) {
    for (long long i = words * 4; i < bytes; ++i) dst[i] = src[i];
  }
}

// ---------------------------------------------------------------------------
// Attention (SIMT warp-per-(row, head), online softmax in f32)
// ---------------------------------------------------------------------------
struct PlaneSpec {
  const bf16* k;
  const bf16* v;
  int win_h;
  int win_w;
};

__global__ void attn_window_hd64_kernel(const bf16* __restrict__ q, bf16* __restrict__ out, int rows, int H, int W,
                                        int q_heads, int kv_heads, PlaneSpec p0, PlaneSpec p1, PlaneSpec p2,
                                        PlaneSpec p3, int num_planes, int clamp) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps = blockDim.x >> 5;
  const long long job = (long long)blockIdx.x * warps + warp;
  if (job >= (long long)rows * q_heads) return;
  const int row = (int)(job / q_heads);
  const int head = (int)(job - (long long)row * q_heads);
  const int kvh = head / (q_heads / kv_heads);
  const int qy = row / W, qx = row - qy * W;
  const int kv_stride = kv_heads * 64;
  const bf16* qrow = q + (size_t)row * q_heads * 64 + (size_t)head * 64;
  const float q0 = bf2f(qrow[lane]);
  const float q1 = bf2f(qrow[lane + 32]);
  PlaneSpec ps[4] = {p0, p1, p2, p3};
  float m = -INFINITY, l = 0.0f, o0 = 0.0f, o1 = 0.0f;
  const float scale = 0.125f;
  for (int p = 0; p < num_planes; ++p) {
    const PlaneSpec pl = ps[p];
    if (!pl.k) continue;
    const int wh = clamp ? min(pl.win_h, H) : pl.win_h;
    const int ww = clamp ? min(pl.win_w, W) : pl.win_w;
    if (wh <= 0 || ww <= 0) continue;
    const int half_h = wh >> 1, half_w = ww >> 1;
    int ylo, yhi, xlo, xhi;
    if (clamp) {
      const int max_lo_y = max(H - wh, 0);
      const int max_lo_x = max(W - ww, 0);
      int lo = min(max(qy - half_h, 0), max_lo_y);
      ylo = lo;
      yhi = lo + wh;
      lo = min(max(qx - half_w, 0), max_lo_x);
      xlo = lo;
      xhi = lo + ww;
    } else {
      ylo = max(0, qy - half_h);
      yhi = min(H, qy - half_h + wh);
      xlo = max(0, qx - half_w);
      xhi = min(W, qx - half_w + ww);
    }
    for (int ky = ylo; ky < yhi; ++ky) {
      for (int kx = xlo; kx < xhi; ++kx) {
        const size_t idx = ((size_t)ky * W + kx) * kv_stride + (size_t)kvh * 64;
        const float k0 = bf2f(pl.k[idx + lane]);
        const float k1 = bf2f(pl.k[idx + lane + 32]);
        const float dot = warp_sum(fmaf(q0, k0, q1 * k1));
        const float score = dot * scale;
        const float new_m = fmaxf(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - new_m);
        const float pv = __expf(score - new_m);
        l = l * alpha + pv;
        o0 = fmaf(pv, bf2f(pl.v[idx + lane]), o0 * alpha);
        o1 = fmaf(pv, bf2f(pl.v[idx + lane + 32]), o1 * alpha);
        m = new_m;
      }
    }
  }
  const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
  bf16* dst = out + (size_t)row * q_heads * 64 + (size_t)head * 64;
  dst[lane] = f2bf(o0 * inv);
  dst[lane + 32] = f2bf(o1 * inv);
}

__global__ void attn_window_hd128_dit_kernel(const bf16* __restrict__ q, const bf16* __restrict__ k,
                                             const bf16* __restrict__ v, const bf16* __restrict__ k_past,
                                             const bf16* __restrict__ v_past, bf16* __restrict__ out, int fc, int past,
                                             int H, int W, int heads, int win_h, int win_w, int temporal_window) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps = blockDim.x >> 5;
  const int hw = H * W;
  const long long job = (long long)blockIdx.x * warps + warp;
  const long long total = (long long)fc * hw * heads;
  if (job >= total) return;
  const int head = (int)(job % heads);
  const long long tok = job / heads;
  const int t = (int)(tok / hw);
  const int rem = (int)(tok - (long long)t * hw);
  const int qy = rem / W, qx = rem - qy * W;
  const size_t stride = (size_t)heads * 128;
  const bf16* qrow = q + tok * stride + (size_t)head * 128;
  float qv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) qv[i] = bf2f(qrow[lane + 32 * i]);
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float m = -INFINITY, l = 0.0f;
  const int wh = min(win_h, H);
  const int ww = min(win_w, W);
  const int half_h = wh >> 1, half_w = ww >> 1;
  const int max_lo_y = max(H - wh, 0), max_lo_x = max(W - ww, 0);
  const int last = t + past;
  const int p_begin = max(0, last - temporal_window + 1);
  const int p_end = last + 1;
  const float scale = 0.08838834764831845f;
  for (int p = p_begin; p < p_end; ++p) {
    const bf16* kplane;
    const bf16* vplane;
    if (p < past) {
      kplane = k_past + (size_t)p * hw * stride;
      vplane = v_past + (size_t)p * hw * stride;
    } else {
      const int rel = p - past;
      kplane = k + (size_t)rel * hw * stride;
      vplane = v + (size_t)rel * hw * stride;
    }
    const int ylo = min(max(qy - half_h, 0), max_lo_y);
    const int xlo = min(max(qx - half_w, 0), max_lo_x);
    for (int ky = ylo; ky < ylo + wh; ++ky) {
      for (int kx = xlo; kx < xlo + ww; ++kx) {
        const bf16* krow = kplane + ((size_t)ky * W + kx) * stride + (size_t)head * 128;
        const bf16* vrow = vplane + ((size_t)ky * W + kx) * stride + (size_t)head * 128;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], bf2f(krow[lane + 32 * i]), dot);
        const float score = warp_sum(dot) * scale;
        const float new_m = fmaxf(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - new_m);
        const float pv = __expf(score - new_m);
        l = l * alpha + pv;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = fmaf(pv, bf2f(vrow[lane + 32 * i]), acc[i] * alpha);
        m = new_m;
      }
    }
  }
  const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
  bf16* dst = out + tok * stride + (size_t)head * 128;
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = f2bf(acc[i] * inv);
}

__global__ void attn_dense_hd128_kernel(const bf16* __restrict__ q, const bf16* __restrict__ k,
                                        const bf16* __restrict__ v, bf16* __restrict__ out, int rows, int kv_rows,
                                        int heads) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps = blockDim.x >> 5;
  const long long job = (long long)blockIdx.x * warps + warp;
  if (job >= (long long)rows * heads) return;
  const int row = (int)(job / heads);
  const int head = (int)(job - (long long)row * heads);
  const size_t stride = (size_t)heads * 128;
  const bf16* qrow = q + (size_t)row * stride + (size_t)head * 128;
  float qv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) qv[i] = bf2f(qrow[lane + 32 * i]);
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float m = -INFINITY, l = 0.0f;
  const float scale = 0.08838834764831845f;
  for (int j = 0; j < kv_rows; ++j) {
    const bf16* krow = k + (size_t)j * stride + (size_t)head * 128;
    const bf16* vrow = v + (size_t)j * stride + (size_t)head * 128;
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], bf2f(krow[lane + 32 * i]), dot);
    const float score = warp_sum(dot) * scale;
    const float new_m = fmaxf(m, score);
    const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - new_m);
    const float pv = __expf(score - new_m);
    l = l * alpha + pv;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = fmaf(pv, bf2f(vrow[lane + 32 * i]), acc[i] * alpha);
    m = new_m;
  }
  const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
  bf16* dst = out + (size_t)row * stride + (size_t)head * 128;
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = f2bf(acc[i] * inv);
}

// ---------------------------------------------------------------------------
// Flash VAE bicubic residual output
// ---------------------------------------------------------------------------
__device__ __forceinline__ void bicubic_taps_dev(int scale, int p, int& base, float (&w)[4]) {
  constexpr float A = -0.75f;
  const float src = fmaf((float)p + 0.5f, 1.0f / (float)scale, -0.5f);
  const float b = floorf(src);
  const float t = src - b, u = 1.0f - t, t1 = t + 1.0f;
  w[0] = ((A * t1 - 5.0f * A) * t1 + 8.0f * A) * t1 - 4.0f * A;
  w[1] = ((A + 2.0f) * t - (A + 3.0f)) * t * t + 1.0f;
  w[2] = ((A + 2.0f) * u - (A + 3.0f)) * u * u + 1.0f;
  w[3] = 1.0f - w[0] - w[1] - w[2];
  base = (int)b - 1;
}

__global__ void fused_residual_bicubic_u8_kernel(const bf16* __restrict__ res, const bf16* __restrict__ lr_padded,
                                                 u8* __restrict__ out, int h_lat, int w_lat, int out_h, int out_w,
                                                 float detail, int scale) {
  const int x = (int)blockIdx.x * blockDim.x + threadIdx.x;
  const int y = (int)blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= out_w || y >= out_h) return;
  const int stride = 16 / scale;
  const int h_lq = h_lat * stride, w_lq = w_lat * stride;
  int ky0, kx0;
  float wy[4], wx[4];
  bicubic_taps_dev(scale, y, ky0, wy);
  bicubic_taps_dev(scale, x, kx0, wx);
  float rgb[3] = {0.0f, 0.0f, 0.0f};
  for (int i = 0; i < 4; ++i) {
    const int sy = min(max(ky0 + i, 0), h_lq - 1);
    float row_acc[3] = {0.0f, 0.0f, 0.0f};
    for (int j = 0; j < 4; ++j) {
      const int sx = min(max(kx0 + j, 0), w_lq - 1);
      const bf16* px = lr_padded + ((size_t)sy * w_lq + sx) * 3;
      row_acc[0] = fmaf(bf2f(px[0]), wx[j], row_acc[0]);
      row_acc[1] = fmaf(bf2f(px[1]), wx[j], row_acc[1]);
      row_acc[2] = fmaf(bf2f(px[2]), wx[j], row_acc[2]);
    }
    rgb[0] = fmaf(row_acc[0], wy[i], rgb[0]);
    rgb[1] = fmaf(row_acc[1], wy[i], rgb[1]);
    rgb[2] = fmaf(row_acc[2], wy[i], rgb[2]);
  }
  if (detail != 0.0f && res != nullptr) {
    const int ly = y >> 4, lx = x >> 4;
    const int sub = ((y & 15) << 4) | (x & 15);
    const bf16* tok = res + (size_t)(ly * w_lat + lx) * 768;
    rgb[0] = fmaf(bf2f(tok[sub]), detail, rgb[0]);
    rgb[1] = fmaf(bf2f(tok[256 + sub]), detail, rgb[1]);
    rgb[2] = fmaf(bf2f(tok[512 + sub]), detail, rgb[2]);
  }
  u8* dst = out + ((size_t)y * out_w + x) * 3;
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const float u = fminf(fmaxf((rgb[c] + 1.0f) * 0.5f, 0.0f), 1.0f);
    dst[c] = (u8)(u * 255.0f + 0.5f);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// C ABI wrappers
// ---------------------------------------------------------------------------
static inline int grid_for(long long total, int threads) {
  if (total <= 0) return 0;
  return (int)((total + threads - 1) / threads);
}

extern "C" int relay_fill_normal_f32(float* out, long long count, unsigned long long seed) {
  if (count <= 0) return 0;
  const long long vecs = (count + 3) / 4;
  fill_normal_kernel<<<grid_for(vecs, 256), 256>>>(out, count, seed);
  return (int)hipGetLastError();
}

extern "C" int relay_u8_to_lq(const u8* rgb, void* out, int frames, int h_in, int w_in, int h_lat, int w_lat,
                              int scale) {
  const int unshuffle = 4 * scale;
  const long long total = (long long)frames * h_lat * w_lat * 3 * unshuffle * unshuffle;
  u8_to_lq_kernel<<<grid_for(total, 256), 256>>>(rgb, (bf16*)out, frames, h_in, w_in, h_lat, w_lat, scale);
  return (int)hipGetLastError();
}

extern "C" int relay_rms_norm_silu(const void* x, const void* w, void* out, int rows, int cols, float eps) {
  rms_norm_silu_kernel<<<rows, 256>>>((const bf16*)x, (const bf16*)w, (bf16*)out, cols, eps);
  return (int)hipGetLastError();
}
extern "C" int relay_ada_norm_center(const void* x, const float* shift, const float* scale, void* out, int rows,
                                     int cols, float eps) {
  ada_norm_center_kernel<<<rows, 256>>>((const bf16*)x, shift, scale, (bf16*)out, cols, eps);
  return (int)hipGetLastError();
}
extern "C" int relay_layer_norm(const void* x, const void* w, const void* b, void* out, int rows, int cols,
                                float eps) {
  layer_norm_kernel<<<rows, 256>>>((const bf16*)x, (const bf16*)w, (const bf16*)b, (bf16*)out, cols, eps);
  return (int)hipGetLastError();
}
extern "C" int relay_rms_norm_bf16(const void* x, const void* w, void* out, int rows, int cols, float eps) {
  rms_norm_bf16_kernel<<<rows, 256>>>((const bf16*)x, (const bf16*)w, (bf16*)out, cols, eps);
  return (int)hipGetLastError();
}
extern "C" int relay_rms_norm_add_embed(const void* x, const void* w, const void* embed, void* out, int rows, int cols,
                                        float eps) {
  rms_norm_add_embed_kernel<<<rows, 256>>>((const bf16*)x, (const bf16*)w, (const bf16*)embed, (bf16*)out, cols, eps);
  return (int)hipGetLastError();
}
extern "C" int relay_full_rmsnorm_rope_hd128(void* x, const void* w, const float* rope, int rows, int dim, float eps) {
  full_rmsnorm_rope_kernel<<<rows, 256>>>((bf16*)x, (const bf16*)w, (const float2*)rope, dim, eps);
  return (int)hipGetLastError();
}
extern "C" int relay_q_rope_hd64(const void* q_in, const float* rope, void* q_out, int rows, int q_heads,
                                 int qkv_stride) {
  const long long total = (long long)rows * q_heads * 32;
  q_rope_hd64_kernel<<<grid_for(total, 256), 256>>>((const bf16*)q_in, (const float2*)rope, (bf16*)q_out, rows, q_heads,
                                                    qkv_stride);
  return (int)hipGetLastError();
}
extern "C" int relay_kv_norm_rope_hd64(const void* k_in, const void* v_in, const void* key_norm, const void* val_norm,
                                       const float* rope, void* k_raw_out, void* k_rot_out, void* v_out, int rows,
                                       int kv_heads, int qkv_stride, float eps) {
  const long long total = (long long)rows * kv_heads;
  kv_norm_rope_hd64_kernel<<<grid_for(total, 256), 256>>>((const bf16*)k_in, (const bf16*)v_in, (const bf16*)key_norm,
                                                          (const bf16*)val_norm, (const float2*)rope,
                                                          (bf16*)k_raw_out, (bf16*)k_rot_out, (bf16*)v_out, rows,
                                                          kv_heads, qkv_stride, eps);
  return (int)hipGetLastError();
}
extern "C" int relay_apply_rope_hd64(const void* src, const float* rope, void* dst, int rows, int heads) {
  const long long total = (long long)rows * heads * 32;
  apply_rope_hd64_kernel<<<grid_for(total, 256), 256>>>((const bf16*)src, (const float2*)rope, (bf16*)dst, rows, heads);
  return (int)hipGetLastError();
}
extern "C" int relay_stage_block_mod(const void* e0, const void* blk_mod, float* out, int count) {
  stage_block_mod_kernel<<<grid_for(count, 256), 256>>>((const bf16*)e0, (const bf16*)blk_mod, out, count);
  return (int)hipGetLastError();
}
extern "C" int relay_stage_head_mod(const void* e, const void* head_mod, float* shift, float* scale, int dim) {
  stage_head_mod_kernel<<<grid_for(dim, 256), 256>>>((const bf16*)e, (const bf16*)head_mod, shift, scale, dim);
  return (int)hipGetLastError();
}
extern "C" int relay_convrot_quant_bf16(const void* x, int rows, int cols, int apply_gelu, void* q, float* sx) {
  if (rows <= 0 || cols <= 0 || cols % 256 != 0) return (int)hipErrorInvalidValue;
  convrot_quant_bf16_kernel<<<rows, 256>>>((const bf16*)x, cols, apply_gelu, (i8*)q, sx);
  return (int)hipGetLastError();
}
extern "C" int relay_gemm_bf16(const void* x, const void* w, const void* bias_bf16, const float* bias_f32, void* out,
                               int m, int n, int k, int mode, const float* gate, const void* residual) {
  if (m <= 0 || n <= 0 || k <= 0) return 0;
  dim3 grid((n + kGemmBN - 1) / kGemmBN, (m + kGemmBM - 1) / kGemmBM);
  gemm_bf16_kernel<<<grid, 256>>>((const bf16*)x, (const bf16*)w, (const bf16*)bias_bf16, bias_f32, (bf16*)out, m, n, k,
                                  mode, gate, (const bf16*)residual);
  return (int)hipGetLastError();
}
extern "C" int relay_gemm_int8(const void* q, const void* w, const float* sx, const float* sw, const void* bias_bf16,
                               void* out, int m, int n, int k, int mode, const float* gate, const void* residual) {
  if (m <= 0 || n <= 0 || k <= 0) return 0;
  if (k % 16 != 0) return (int)hipErrorInvalidValue;
  dim3 grid((n + kGemmBN - 1) / kGemmBN, (m + kGemmBM - 1) / kGemmBM);
  gemm_int8_kernel<<<grid, 256>>>((const i8*)q, (const i8*)w, sx, sw, (const bf16*)bias_bf16, (bf16*)out, m, n, k, mode,
                                  gate, (const bf16*)residual);
  return (int)hipGetLastError();
}
extern "C" int relay_im2col_2d_bf16(const void* x, void* col, int frames, int h_in, int w_in, int c_in, int stride,
                                     int pad, int h_out, int w_out, int row_start, int row_count) {
  const long long total = (long long)row_count * 9 * c_in;
  im2col_2d_kernel<<<grid_for(total, 256), 256>>>((const bf16*)x, (bf16*)col, frames, h_in, w_in, c_in, stride, pad,
                                                  h_out, w_out, row_start, row_count);
  return (int)hipGetLastError();
}
extern "C" int relay_conv2d_3ch_s2_silu(const void* x, const void* w_ohwi, const float* bias, void* out, int h_in,
                                        int w_in) {
  const int h_out = h_in >> 1, w_out = w_in >> 1;
  const int blocks = (h_out * w_out + 15) / 16;
  conv2d_3ch_s2_silu_kernel<<<blocks, 256>>>((const bf16*)x, (const bf16*)w_ohwi, bias, (bf16*)out, h_in, w_in, h_out,
                                             w_out);
  return (int)hipGetLastError();
}
extern "C" int relay_u8_to_lr_padded(const u8* rgb, void* out, int frames, int h_in, int w_in, int h_lq, int w_lq) {
  const long long total = (long long)frames * h_lq * w_lq * 3;
  u8_to_lr_padded_kernel<<<grid_for(total, 256), 256>>>(rgb, (bf16*)out, frames, h_in, w_in, h_lq, w_lq);
  return (int)hipGetLastError();
}
extern "C" int relay_silu_inplace(void* x, long long count) {
  silu_inplace_kernel<<<grid_for(count, 256), 256>>>((bf16*)x, count);
  return (int)hipGetLastError();
}
extern "C" int relay_gelu_inplace(void* x, long long count) {
  gelu_inplace_kernel<<<grid_for(count, 256), 256>>>((bf16*)x, count);
  return (int)hipGetLastError();
}
extern "C" int relay_swiglu(const void* gate_up, void* out, int rows, int cols) {
  const long long total = (long long)rows * cols;
  swiglu_kernel<<<grid_for(total, 256), 256>>>((const bf16*)gate_up, (bf16*)out, rows, cols);
  return (int)hipGetLastError();
}
extern "C" int relay_patch_gather_2x2_f32(const float* x_cthw, float* out, int total_frames, int start_frame,
                                          int frames, int h_lat, int w_lat, int channels) {
  const long long total = (long long)frames * (h_lat >> 1) * (w_lat >> 1) * channels * 4;
  patch_gather_kernel<<<grid_for(total, 256), 256>>>(x_cthw, out, total_frames, start_frame, frames, h_lat, w_lat,
                                                     channels);
  return (int)hipGetLastError();
}
extern "C" int relay_patch_embed_add(const float* patch_in, const float* w_f32, const float* bias_f32, void* hidden,
                                     int rows, int dim) {
  const int patch_cols = 192;
  patch_embed_add_kernel<<<rows, 256>>>(patch_in, w_f32, bias_f32, (bf16*)hidden, dim, patch_cols);
  return (int)hipGetLastError();
}
extern "C" int relay_unpatchify_flow(const void* head_out, const float* x1_cthw, void* z0, int total_frames,
                                     int start_frame, int frames, int h_lat, int w_lat, int channels) {
  const long long total = (long long)frames * h_lat * w_lat * channels;
  unpatchify_flow_kernel<<<grid_for(total, 256), 256>>>((const bf16*)head_out, x1_cthw, (bf16*)z0, total_frames,
                                                        start_frame, frames, h_lat, w_lat, channels);
  return (int)hipGetLastError();
}
extern "C" int relay_kv_cache_quantize(const void* src_k, const void* src_v, void* cache_k, void* scale_k,
                                       void* cache_v, void* scale_v, int src_frames, int store_new, int dst_offset,
                                       int hw, int heads) {
  if (store_new <= 0) return 0;
  const long long total = (long long)store_new * hw * heads * 2;
  kv_quantize_kernel<<<grid_for(total, 256), 256>>>((const bf16*)src_k, (const bf16*)src_v, (i8*)cache_k, (bf16*)scale_k,
                                                    (i8*)cache_v, (bf16*)scale_v, src_frames, store_new, dst_offset, hw,
                                                    heads);
  return (int)hipGetLastError();
}
extern "C" int relay_kv_cache_dequantize(const void* cache_k, const void* scale_k, const void* cache_v,
                                         const void* scale_v, void* dst_k, void* dst_v, int past_frames, int hw,
                                         int heads) {
  if (past_frames <= 0) return 0;
  const long long rows = (long long)past_frames * hw * heads;
  kv_dequantize_kernel<<<grid_for(rows * 2, 256), 256>>>((const i8*)cache_k, (const bf16*)scale_k, (const i8*)cache_v,
                                                         (const bf16*)scale_v, (bf16*)dst_k, (bf16*)dst_v, rows);
  return (int)hipGetLastError();
}
extern "C" int relay_copy_bytes(void* dst, const void* src, long long bytes) {
  if (bytes <= 0) return 0;
  const long long words = bytes / 4;
  copy_bytes_kernel<<<grid_for(words + 1, 256), 256>>>((u8*)dst, (const u8*)src, bytes);
  return (int)hipGetLastError();
}
extern "C" int relay_attn_window_hd64(const void* q, void* out, int rows, int H, int W, int q_heads, int kv_heads,
                                      const void* k0, const void* v0, int wh0, int ww0, const void* k1, const void* v1,
                                      int wh1, int ww1, const void* k2, const void* v2, int wh2, int ww2,
                                      const void* k3, const void* v3, int wh3, int ww3, int num_planes, int clamp) {
  const long long jobs = (long long)rows * q_heads;
  const int warps_per_block = 8;
  PlaneSpec p0{(const bf16*)k0, (const bf16*)v0, wh0, ww0};
  PlaneSpec p1{(const bf16*)k1, (const bf16*)v1, wh1, ww1};
  PlaneSpec p2{(const bf16*)k2, (const bf16*)v2, wh2, ww2};
  PlaneSpec p3{(const bf16*)k3, (const bf16*)v3, wh3, ww3};
  attn_window_hd64_kernel<<<grid_for(jobs, warps_per_block), warps_per_block * 32>>>(
      (const bf16*)q, (bf16*)out, rows, H, W, q_heads, kv_heads, p0, p1, p2, p3, num_planes, clamp);
  return (int)hipGetLastError();
}
extern "C" int relay_attn_window_hd128_dit(const void* q, const void* k, const void* v, const void* k_past,
                                           const void* v_past, void* out, int fc, int past, int H, int W, int heads,
                                           int win_h, int win_w, int temporal_window) {
  const long long jobs = (long long)fc * H * W * heads;
  const int warps_per_block = 8;
  attn_window_hd128_dit_kernel<<<grid_for(jobs, warps_per_block), warps_per_block * 32>>>(
      (const bf16*)q, (const bf16*)k, (const bf16*)v, (const bf16*)k_past, (const bf16*)v_past, (bf16*)out, fc, past,
      H, W, heads, win_h, win_w, temporal_window);
  return (int)hipGetLastError();
}
extern "C" int relay_attn_dense_hd128(const void* q, const void* k, const void* v, void* out, int rows, int kv_rows,
                                      int heads) {
  const long long jobs = (long long)rows * heads;
  const int warps_per_block = 8;
  attn_dense_hd128_kernel<<<grid_for(jobs, warps_per_block), warps_per_block * 32>>>(
      (const bf16*)q, (const bf16*)k, (const bf16*)v, (bf16*)out, rows, kv_rows, heads);
  return (int)hipGetLastError();
}
extern "C" int relay_fused_residual_bicubic_u8(const void* res, const void* lr_padded, u8* out, int h_lat, int w_lat,
                                               int out_h, int out_w, float detail, int scale) {
  dim3 block(16, 16);
  dim3 grid((out_w + 15) / 16, (out_h + 15) / 16);
  fused_residual_bicubic_u8_kernel<<<grid, block>>>((const bf16*)res, (const bf16*)lr_padded, out, h_lat, w_lat, out_h,
                                                    out_w, detail, scale);
  return (int)hipGetLastError();
}
