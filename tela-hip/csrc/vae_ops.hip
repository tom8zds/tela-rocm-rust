// GPU image-VAE decoder: fp16 storage, FP32 SIMT accumulation and element-wise pieces.
//
// Buffers hold *bf16-rounded* values in fp16 storage: the CPU reference rounds every stage
// output to bf16 (`to_bf16`). Apply the same rounding before storing in FP16.
// The checkpoint's VAE weights are fp16 already, so they upload without loss.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
namespace {

// ---- fp16 GEMM (y = x @ W^T, W stored [n, k] row-major) --------------------------------
//
// Plain SIMT tiles: 32x32 outputs per block, 256 threads, 2x2 outputs per thread, shared
// K-step staging. Deliberately not rocWMMA: the fp16 tensor-core path is the one piece that
// hard-crashed the driver on this stack, and the VAE is small enough that SIMT is fast
// enough (about 1 TFLOP total for the whole decoder at 512px).

constexpr int TILE = 32;
constexpr int KB = 16;

__global__ void gemm_f16_kernel(const __half* __restrict__ a, const __half* __restrict__ b,
                                float* __restrict__ c, int m, int n, int k) {
  __shared__ __half As[TILE][KB];
  __shared__ __half Bs[TILE][KB];
  const int bm = blockIdx.y * TILE;
  const int bn = blockIdx.x * TILE;
  const int tx = threadIdx.x & 15;
  const int ty = threadIdx.x >> 4;

  float acc00 = 0.f, acc01 = 0.f, acc10 = 0.f, acc11 = 0.f;
  for (int k0 = 0; k0 < k; k0 += KB) {
    for (int i = threadIdx.x; i < TILE * KB; i += blockDim.x) {
      const int rr = i / KB;
      const int kk = i % KB;
      const int gk = k0 + kk;
      const int gr = bm + rr;
      const int gn = bn + rr;
      As[rr][kk] = (gr < m && gk < k) ? a[(long long)gr * k + gk] : __float2half(0.f);
      Bs[rr][kk] = (gn < n && gk < k) ? b[(long long)gn * k + gk] : __float2half(0.f);
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < KB; ++kk) {
      const float a0 = __half2float(As[ty * 2][kk]);
      const float a1 = __half2float(As[ty * 2 + 1][kk]);
      const float b0 = __half2float(Bs[tx * 2][kk]);
      const float b1 = __half2float(Bs[tx * 2 + 1][kk]);
      acc00 = fmaf(a0, b0, acc00);
      acc01 = fmaf(a0, b1, acc01);
      acc10 = fmaf(a1, b0, acc10);
      acc11 = fmaf(a1, b1, acc11);
    }
    __syncthreads();
  }

  const int r0 = bm + ty * 2;
  const int r1 = r0 + 1;
  const int c0 = bn + tx * 2;
  const int c1 = c0 + 1;
  if (r0 < m && c0 < n) c[(long long)r0 * n + c0] = acc00;
  if (r0 < m && c1 < n) c[(long long)r0 * n + c1] = acc01;
  if (r1 < m && c0 < n) c[(long long)r1 * n + c0] = acc10;
  if (r1 < m && c1 < n) c[(long long)r1 * n + c1] = acc11;
}

__device__ __forceinline__ __half bf16_h(float v) {
  return __float2half(__bfloat162float(__float2bfloat16(v)));
}

__global__ void gemm_epilogue_kernel(const float* __restrict__ acc, const float* __restrict__ bias,
                                     __half* __restrict__ out, int m, int n) {
  const long long total = (long long)m * n;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (long long)gridDim.x * blockDim.x) {
    const int col = (int)(i % n);
    const float b = (bias != nullptr) ? bias[col] : 0.f;
    out[i] = bf16_h(acc[i] + b);
  }
}

// Image decoder only. 64x64 FP16 projections with the original increasing-K
// FP32 FMA order. The rounding and bias stay after the final FMA, including
// at the tail of the 261-row sequence. Each work item owns a 4x4 microtile.
__global__ __launch_bounds__(256) void image_linear(const __half* __restrict__ a,
    const __half* __restrict__ b, const float* __restrict__ bias,
    __half* __restrict__ out, int m, int n, int k) {
  __shared__ __align__(16) __half left[64][20], right[64][20];
  const int t = threadIdx.x, r = t / 4, col = (t % 4) * 4;
  const int bm = 64 * blockIdx.y, bn = 64 * blockIdx.x;
  const int row = t / 16, lane = t % 16;
  float sum[4][4] = {};
  for (int kk = 0; kk < k; kk += 16) {
    const int off = kk + col;
    const uint2 x = bm + r < m ? *reinterpret_cast<const uint2*>(a + (bm+r)*k + off) : uint2{};
    const uint2 w = *reinterpret_cast<const uint2*>(b + (bn+r)*k + off);
    *reinterpret_cast<uint2*>(&left[r][col]) = x;
    *reinterpret_cast<uint2*>(&right[r][col]) = w;
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 16; ++h) {
      float values[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) values[j] = __half2float(right[lane+16*j][h]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float v = __half2float(left[row+16*i][h]);
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[i][j] = fmaf(v, values[j], sum[i][j]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = bn + lane + 16*j;
    const float add = bias ? bias[c] : 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int y = bm + row + 16*i;
      if (y < m) out[y*n+c] = bf16_h(sum[i][j] + add);
    }
  }
}

// ---- reductions -----------------------------------------------------------------------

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

// ---- RMS norm: out = bf16(x * rsqrt(mean(x^2)+eps) * w) -------------------------------

__global__ void rms_norm_kernel(const __half* __restrict__ x, const float* __restrict__ w,
                                __half* __restrict__ out, int rows, int cols, float eps) {
  const int row = blockIdx.x;
  const __half* xr = x + (long long)row * cols;
  __half* orow = out + (long long)row * cols;

  float ss = 0.f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = __half2float(xr[c]);
    ss = fmaf(v, v, ss);
  }
  __shared__ float shared[32];
  __shared__ float s_inv;
  ss = block_sum(ss, shared);
  if (threadIdx.x == 0) s_inv = rsqrtf(ss / float(cols) + eps);
  __syncthreads();
  const float inv = s_inv;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    orow[c] = bf16_h(__half2float(xr[c]) * inv * w[c]);
  }
}

// ---- qkv split + interleaved 2-D RoPE; q/k stay f32 like the reference -----------------
//
// qkv rows are head-interleaved: [q(dim) | k(dim) | v(dim)] per head. RoPE rotates the first
// `2*rot_pairs` dims as (2p, 2p+1) pairs with the row's (cos, sin); suffix rows use (1, 0).

__global__ void qkv_rope_kernel(const __half* __restrict__ qkv, const float* __restrict__ cos_t,
                                const float* __restrict__ sin_t, float* __restrict__ q,
                                float* __restrict__ k, __half* __restrict__ v, int heads, int dim,
                                int rot_pairs, float eps) {
  const int job = blockIdx.x;
  const int row = job / heads;
  const int head = job % heads;
  const int d = threadIdx.x;
  const int inner = heads * dim;
  const __half* src = qkv + (long long)row * 3 * inner + head * 3 * dim;
  float* qo = q + (long long)row * inner + head * dim;
  float* ko = k + (long long)row * inner + head * dim;
  __half* vo = v + (long long)row * inner + head * dim;

  // Per-head RMS norm (no affine weight), then split-half RoPE, both in f32 — the same
  // order as tela's `interleaved_qkv(...).qk_rms(eps)` flash path.
  __shared__ float sq[64];
  __shared__ float sk[64];
  __shared__ float s_invq, s_invk;
  const float q0 = __half2float(src[d]);
  const float k0 = __half2float(src[dim + d]);
  float sq2 = q0 * q0;
  float sk2 = k0 * k0;
  for (int off = 16; off > 0; off >>= 1) {
    sq2 += __shfl_xor_sync(0xffffffffull, sq2, off);
    sk2 += __shfl_xor_sync(0xffffffffull, sk2, off);
  }
  __shared__ float redq[2], redk[2];
  if ((threadIdx.x & 31) == 0) {
    redq[threadIdx.x >> 5] = sq2;
    redk[threadIdx.x >> 5] = sk2;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    s_invq = rsqrtf((redq[0] + redq[1]) / float(dim) + eps);
    s_invk = rsqrtf((redk[0] + redk[1]) / float(dim) + eps);
  }
  __syncthreads();
  sq[d] = q0 * s_invq;
  sk[d] = k0 * s_invk;
  __syncthreads();

  if (d < 2 * rot_pairs) {
    // Split-half: dim p rotates against dim p + rot_pairs.
    const int p = (d < rot_pairs) ? d : d - rot_pairs;
    const float c = cos_t[row * rot_pairs + p];
    const float s = sin_t[row * rot_pairs + p];
    float qv, kv;
    if (d < rot_pairs) {
      qv = sq[d] * c - sq[d + rot_pairs] * s;
      kv = sk[d] * c - sk[d + rot_pairs] * s;
    } else {
      qv = sq[d - rot_pairs] * s + sq[d] * c;
      kv = sk[d - rot_pairs] * s + sk[d] * c;
    }
    qo[d] = qv;
    ko[d] = kv;
  } else {
    qo[d] = sq[d];
    ko[d] = sk[d];
  }
  vo[d] = src[2 * dim + d];
}

// ---- unmasked attention, online softmax, one warp per (row, head) ----------------------
//
// head_dim = 64 means two dims per lane. The running max/sum keep the kernel O(1) in
// sequence length, so 2048px tiles (seq 16389) do not need a score matrix.

__global__ void attn_kernel(const float* __restrict__ q, const float* __restrict__ k,
                            const __half* __restrict__ v, __half* __restrict__ out, int seq,
                            int heads, int dim, float scale) {
  constexpr int WARPS = 8;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int job = blockIdx.x * WARPS + warp;
  if (job >= seq * heads) return;

  const int row = job / heads;
  const int head = job % heads;
  const int inner = heads * dim;
  const int d0 = lane * 2;

  const float q0 = q[(long long)row * inner + head * dim + d0];
  const float q1 = q[(long long)row * inner + head * dim + d0 + 1];

  float mx = -INFINITY;
  float sum = 0.f;
  float acc0 = 0.f;
  float acc1 = 0.f;
  for (int j = 0; j < seq; ++j) {
    const long long koff = (long long)j * inner + head * dim + d0;
    float part = q0 * k[koff] + q1 * k[koff + 1];
    part = __shfl_sync(0xffffffffffffffffull, warp_sum(part), 0) * scale;
    const float nm = fmaxf(mx, part);
    const float corr = __expf(mx - nm);
    const float p = __expf(part - nm);
    sum = sum * corr + p;
    acc0 = acc0 * corr + p * __half2float(v[koff]);
    acc1 = acc1 * corr + p * __half2float(v[koff + 1]);
    mx = nm;
  }
  const float inv = 1.f / sum;
  __half* orow = out + (long long)row * inner + head * dim;
  orow[d0] = bf16_h(acc0 * inv);
  orow[d0 + 1] = bf16_h(acc1 * inv);
}

// Only lane 0 is consumed after the five additions. Its tree is identical
// to warp_sum: swap the half-waves, then shift left inside each group of 16.
// All lanes from a live wave reach this point, including the last query tail.
template<bool Native>
__device__ __forceinline__ float video_dot(float x) {
#if defined(__gfx1100__)
  if constexpr (Native) {
    const unsigned bits = __float_as_uint(x);
    x += __uint_as_float(__builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false));
    x += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x), 0x108, 15, 15, true));
    x += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x), 0x104, 15, 15, true));
    x += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x), 0x102, 15, 15, true));
    x += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x), 0x101, 15, 15, true));
    return __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(x)));
  }
#endif
  return __shfl_sync(0xffffffffffffffffull, warp_sum(x), 0);
}

// Video decoder only. Reuse a key/value pair across four independent
// queries of the same head. Match the scalar kernel's FP32 dot, reduction,
// online softmax order and BF16 rounding. Keep tails wave-uniform.
template<bool Native>
__global__ void video_attn4(const float* __restrict__ q, const float* __restrict__ k,
                           const __half* __restrict__ v, __half* __restrict__ out, int seq) {
  constexpr int Heads = 32, Dim = 64, Inner = Heads * Dim;
  const int lane = threadIdx.x % 32;
  const int row = (blockIdx.x * 8 + threadIdx.x / 32) * 4;
  if (row >= seq) return;
  const int ch = blockIdx.y * Dim + lane * 2;
  float q0[4], q1[4], mx[4], sum[4] = {}, acc0[4] = {}, acc1[4] = {};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int off = min(row + i, seq - 1) * Inner + ch;
    q0[i] = q[off];
    q1[i] = q[off + 1];
    mx[i] = -INFINITY;
  }
  for (int j = 0; j < seq; ++j) {
    const int off = j * Inner + ch;
    const float k0 = k[off], k1 = k[off + 1];
    const float v0 = __half2float(v[off]), v1 = __half2float(v[off + 1]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float part = q0[i] * k0 + q1[i] * k1;
      part = video_dot<Native>(part) * 0.125f;
      const float nm = fmaxf(mx[i], part);
      const float corr = __expf(mx[i] - nm), p = __expf(part - nm);
      sum[i] = sum[i] * corr + p;
      acc0[i] = acc0[i] * corr + p * v0;
      acc1[i] = acc1[i] * corr + p * v1;
      mx[i] = nm;
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (row + i < seq) {
      const float inv = 1.f / sum[i];
      const int off = (row + i) * Inner + ch;
      out[off] = bf16_h(acc0[i] * inv);
      out[off + 1] = bf16_h(acc1[i] * inv);
    }
  }
}

// ---- out = bf16(silu(gate) * up), gate/up are the two halves of the row ------------------

__global__ void swiglu_kernel(const __half* __restrict__ gu, __half* __restrict__ out, long long n,
                              int inner) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const long long row = i / inner;
  const int c = (int)(i % inner);
  const float g = __half2float(gu[row * 2 * inner + c]);
  const float u = __half2float(gu[row * 2 * inner + inner + c]);
  out[i] = bf16_h((g / (1.f + __expf(-g))) * u);
}

// ---- x = bf16(x + y * scale[col]) ------------------------------------------------------

__global__ void scale_residual_kernel(__half* __restrict__ x, const __half* __restrict__ y,
                                      const float* __restrict__ scale, long long total, int cols) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (long long)gridDim.x * blockDim.x) {
    const int c = (int)(i % cols);
    const float s = (scale != nullptr) ? scale[c] : 1.f;
    x[i] = bf16_h(__half2float(x[i]) + __half2float(y[i]) * s);
  }
}

// ---- LayerNorm with bias over the patch tokens -----------------------------------------

__global__ void layer_norm_kernel(const __half* __restrict__ x, const float* __restrict__ w,
                                  const float* __restrict__ b, __half* __restrict__ out, int rows,
                                  int cols, float eps) {
  const int row = blockIdx.x;
  const __half* xr = x + (long long)row * cols;
  __half* orow = out + (long long)row * cols;

  float s1 = 0.f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) s1 += __half2float(xr[c]);
  __shared__ float shared[32];
  __shared__ float s_mean, s_inv;
  s1 = block_sum(s1, shared);
  if (threadIdx.x == 0) s_mean = s1 / float(cols);
  __syncthreads();
  const float mean = s_mean;

  float s2 = 0.f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float d = __half2float(xr[c]) - mean;
    s2 = fmaf(d, d, s2);
  }
  s2 = block_sum(s2, shared);
  if (threadIdx.x == 0) s_inv = rsqrtf(s2 / float(cols) + eps);
  __syncthreads();
  const float inv = s_inv;

  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    orow[c] = bf16_h((__half2float(xr[c]) - mean) * inv * w[c] + b[c]);
  }
}

// ---- unpatchify + ImageNet de-normalisation into [3, h, w] f32 -------------------------

__global__ void unpatchify_kernel(const __half* __restrict__ px, float* __restrict__ img,
                                  int patches, int w_lat, int h_lat, int patch, int proj) {
  const long long total = 3LL * h_lat * patch * w_lat * patch;
  const int h = h_lat * patch;
  const int w = w_lat * patch;
  const long long plane = (long long)h * w;
  const float mean[3] = {0.485f, 0.456f, 0.406f};
  const float std[3] = {0.229f, 0.224f, 0.225f};
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (long long)gridDim.x * blockDim.x) {
    const int c = (int)(i / plane);
    const int rem = (int)(i - (long long)c * plane);
    const int y = rem / w;
    const int xx = rem % w;
    const int ty = y / patch;
    const int tx = xx / patch;
    const int iy = y % patch;
    const int ix = xx % patch;
    const int p = ty * w_lat + tx;
    const float v = __half2float(px[(long long)p * proj + c * patch * patch + iy * patch + ix]);
    float out = v * std[c] + mean[c];
    img[i] = fminf(fmaxf(out, 0.f), 1.f);
  }
}

}  // namespace

extern "C" int hip_device_sync() { return (int)hipDeviceSynchronize(); }

// Decoder workspaces survive the whole batch. RGB D2H is the fence for
// this projection and the following per-tile unpack kernels.
extern "C" int tela_vd_project_async(const void* a, const void* b, float* acc, int rows) {
  if (!a || !b || !acc || rows < 1 || rows > 4*7*16*16) return int(hipErrorInvalidValue);
  dim3 grid(3072 / TILE, (rows + TILE - 1) / TILE);
  gemm_f16_kernel<<<grid, 256>>>((const __half*)a, (const __half*)b, acc, rows, 3072, 2048);
  return int(hipGetLastError());
}

extern "C" int hip_vae_gemm(const void* a, const void* b, float* acc, int m, int n, int k) {
  if (m <= 0 || n <= 0 || k <= 0) return -2;
  dim3 block(256);
  dim3 grid((n + TILE - 1) / TILE, (m + TILE - 1) / TILE);
  gemm_f16_kernel<<<grid, block>>>((const __half*)a, (const __half*)b, acc, m, n, k);
  return (int)hipDeviceSynchronize();
}

extern "C" int hip_vae_gemm_epilogue(const float* acc, const float* bias, void* out, int m, int n) {
  const int threads = 256;
  const long long total = (long long)m * n;
  int blocks = (int)((total + threads - 1) / threads);
  if (blocks > 65535) blocks = 65535;
  gemm_epilogue_kernel<<<blocks, threads>>>(acc, bias, (__half*)out, m, n);
  return (int)hipDeviceSynchronize();
}

// Keep the synchronous ABI used by the reference encoder and video head.
// In the image decoder all tensors live until the synchronous pixel download.
extern "C" int hip_image_vae_linear(const __half* a, const __half* b, const float* bias,
                                     __half* out, float* acc, int m, int n, int k) {
  if (!a || !b || !out || m <= 0 || m > 320 || n <= 0 || n > 65536 ||
      k <= 0 || k > 65536 || k % 16) return int(hipErrorInvalidValue);
  if (!acc) {
    if (n % 64) return int(hipErrorInvalidValue);
    image_linear<<<dim3(n / 64, (m + 63) / 64), 256>>>(a, b, bias, out, m, n, k);
  } else {
    gemm_f16_kernel<<<dim3((n + TILE - 1) / TILE, (m + TILE - 1) / TILE), 256>>>(a, b, acc, m, n, k);
    const auto rc = hipGetLastError();
    if (rc != hipSuccess) return int(rc);
    gemm_epilogue_kernel<<<(m*n + 255)/256, 256>>>(acc, bias, out, m, n);
  }
  return int(hipGetLastError());
}

extern "C" int hip_vae_rms_norm(const void* x, const float* w, void* out, int rows, int cols,
                                float eps) {
  rms_norm_kernel<<<rows, 256>>>((const __half*)x, w, (__half*)out, rows, cols, eps);
  return (int)hipGetLastError();
}

extern "C" int hip_vae_qkv_rope(const void* qkv, const float* cos_t, const float* sin_t, float* q,
                                float* k, void* v, int seq, int heads, int dim, int rot_pairs,
                                float eps) {
  qkv_rope_kernel<<<seq * heads, dim>>>((const __half*)qkv, cos_t, sin_t, q, k, (__half*)v, heads,
                                        dim, rot_pairs, eps);
  return (int)hipGetLastError();
}

extern "C" int hip_vae_attn(const float* q, const float* k, const void* v, void* out, int seq,
                            int heads, int dim, float scale) {
  const int jobs = seq * heads;
  const int blocks = (jobs + 7) / 8;
  attn_kernel<<<blocks, 256>>>(q, k, (const __half*)v, (__half*)out, seq, heads, dim, scale);
  return (int)hipGetLastError();
}

extern "C" int hip_video_attn4(const float* q, const float* k, const __half* v, __half* out, int seq, int native) {
  if (seq < 1 || seq > 7 * 16 * 16 + 5) return int(hipErrorInvalidValue);
  const dim3 grid((seq + 31) / 32, 32);
  if (native) video_attn4<true><<<grid, 256>>>(q, k, v, out, seq);
  else video_attn4<false><<<grid, 256>>>(q, k, v, out, seq);
  return int(hipGetLastError());
}

extern "C" int hip_vae_swiglu(const void* gu, void* out, long long n, int inner) {
  const int threads = 256;
  const long long blocks = (n + threads - 1) / threads;
  swiglu_kernel<<<(unsigned)blocks, threads>>>((const __half*)gu, (__half*)out, n, inner);
  return (int)hipGetLastError();
}

extern "C" int hip_vae_scale_residual(void* x, const void* y, const float* scale, long long total,
                                      int cols) {
  const int threads = 256;
  long long blocks = (total + threads - 1) / threads;
  if (blocks > 65535) blocks = 65535;
  scale_residual_kernel<<<(unsigned)blocks, threads>>>((__half*)x, (const __half*)y, scale, total,
                                                       cols);
  return (int)hipGetLastError();
}

extern "C" int hip_vae_layer_norm(const void* x, const float* w, const float* b, void* out,
                                  int rows, int cols, float eps) {
  layer_norm_kernel<<<rows, 256>>>((const __half*)x, w, b, (__half*)out, rows, cols, eps);
  return (int)hipGetLastError();
}

extern "C" int hip_vae_unpatchify(const void* px, float* img, int patches, int w_lat, int h_lat,
                                  int patch, int proj) {
  const long long total = 3LL * h_lat * patch * w_lat * patch;
  const int threads = 256;
  long long blocks = (total + threads - 1) / threads;
  if (blocks > 65535) blocks = 65535;
  unpatchify_kernel<<<(unsigned)blocks, threads>>>((const __half*)px, img, patches, w_lat, h_lat,
                                                   patch, proj);
  return (int)hipGetLastError();
}

// Denormalize and project all 24 channels of a latent cell into the
// decoder's zero-padded 32-wide input in one GPU pass.
__global__ void post_quant_24(const float* z, const float* params, __half* out, int cells) {
  // Match the original two f32 rounding points. Some HIP distributions
  // implement __fmul_rn/__fadd_rn as ordinary inline arithmetic, which the
  // compiler can contract into one FMA even when the spelling suggests otherwise.
#pragma clang fp contract(off)
  const int p = blockIdx.x;
  const int c = threadIdx.x;
  float acc = 0.f;
  if (c < 24) {
#pragma unroll
    for (int i = 0; i < 24; ++i) {
      const float v = z[i * cells + p] * params[24 + i] + params[i];
      acc += v * params[48 + 24 * c + i];
    }
    acc += params[48 + 576 + c];
  }
  // Round to nearest even at the BF16 boundary exactly as in tela_core::norm.
  const unsigned bits = __float_as_uint(acc);
  const unsigned rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
  out[p * 32 + c] = __float2half_rn(__uint_as_float(rounded));
}
extern "C" int hip_vae_post_quant(const float* z, const float* params, __half* out, int cells) {
  post_quant_24<<<cells, 32>>>(z, params, out, cells);
  return (int)hipGetLastError();
}
