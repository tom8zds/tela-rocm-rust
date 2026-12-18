//! Small-`m` GEMMs: the text tower and the token refiner have very few rows (one row per
//! prompt token), so the 64-row WMMA tiles waste 30x the weight traffic. These kernels
//! stream the weights once with integer/f16 dot products and reduce across 16 lanes.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>

namespace {

// One block handles `ROWS` output rows of W. Every 16 lanes own one output row: each lane
// walks the K axis with a stride of 16 dwords and keeps `MAX_M` partial sums.
constexpr int ROWS = 8;
constexpr int LANES = 16;
constexpr int MAX_M = 8;

// One 16-lane subgroup can exit at j >= n. Only name participating lanes in the shuffle.
__device__ __forceinline__ void reduce16(int* a, int m) {
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
#pragma unroll
    for (int i = 0; i < MAX_M; ++i) {
      a[i] += __shfl_down_sync(__activemask(), a[i], off, LANES);
    }
  }
}

__device__ __forceinline__ void reduce16f(float* a, int m) {
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
#pragma unroll
    for (int i = 0; i < MAX_M; ++i) {
      a[i] += __shfl_down_sync(__activemask(), a[i], off, LANES);
    }
  }
}

}  // namespace

// acc[m, n] += q[m, k] * W[n, k]^T, int8 inputs, int32 accumulate, exact.
__global__ void gemm_i8_small_m_kernel(const int8_t* __restrict__ q,
                                       const int8_t* __restrict__ w,
                                       int* __restrict__ acc, int m, int n, int k) {
  const int lane = threadIdx.x & (LANES - 1);
  const int j = blockIdx.x * ROWS + (threadIdx.x / LANES);
  if (j >= n) return;

  const int8_t* __restrict__ wrow = w + (size_t)j * k;
  int a[MAX_M];
#pragma unroll
  for (int i = 0; i < MAX_M; ++i) a[i] = 0;

  for (int kk = lane * 4; kk + 3 < k; kk += LANES * 4) {
    int wv;
    __builtin_memcpy(&wv, wrow + kk, 4);

#pragma unroll
    for (int i = 0; i < MAX_M; ++i) {
      if (i < m) {
        int qv;
        __builtin_memcpy(&qv, q + (size_t)i * k + kk, 4);
#if defined(__gfx1030__)
        a[i] = __builtin_amdgcn_sdot4(qv, wv, a[i], false);
#else
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        const int8_t* qb = reinterpret_cast<const int8_t*>(&qv);
        a[i] += (int)qb[0] * wb[0] + (int)qb[1] * wb[1] + (int)qb[2] * wb[2] +
                (int)qb[3] * wb[3];
#endif
      }
    }
  }
  reduce16(a, m);
  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < MAX_M; ++i) {
      if (i < m) acc[(size_t)i * n + j] = a[i];
    }
  }
}

// y[m, n] = x[m, k] * W[n, k]^T + bias, f16 operands, f32 accumulate (refiner path).
__global__ void gemm_f16_small_m_kernel(const __half* __restrict__ x,
                                        const __half* __restrict__ w,
                                        const float* __restrict__ bias,
                                        float* __restrict__ y, int m, int n, int k) {
  const int lane = threadIdx.x & (LANES - 1);
  const int j = blockIdx.x * ROWS + (threadIdx.x / LANES);
  if (j >= n) return;

  const __half* __restrict__ wrow = w + (size_t)j * k;
  float a[MAX_M];
#pragma unroll
  for (int i = 0; i < MAX_M; ++i) a[i] = 0.0f;

  for (int kk = lane * 8; kk + 7 < k; kk += LANES * 8) {
    const half2 w0 = *reinterpret_cast<const half2*>(wrow + kk);
    const half2 w1 = *reinterpret_cast<const half2*>(wrow + kk + 2);
    const half2 w2 = *reinterpret_cast<const half2*>(wrow + kk + 4);
    const half2 w3 = *reinterpret_cast<const half2*>(wrow + kk + 6);
    const float2 f0 = __half22float2(w0);
    const float2 f1 = __half22float2(w1);
    const float2 f2 = __half22float2(w2);
    const float2 f3 = __half22float2(w3);
#pragma unroll
    for (int i = 0; i < MAX_M; ++i) {
      if (i < m) {
        const __half* xrow = x + (size_t)i * k + kk;
        const float2 g0 = __half22float2(*reinterpret_cast<const half2*>(xrow));
        const float2 g1 = __half22float2(*reinterpret_cast<const half2*>(xrow + 2));
        const float2 g2 = __half22float2(*reinterpret_cast<const half2*>(xrow + 4));
        const float2 g3 = __half22float2(*reinterpret_cast<const half2*>(xrow + 6));
        a[i] += g0.x * f0.x + g0.y * f0.y + g1.x * f1.x + g1.y * f1.y + g2.x * f2.x +
                g2.y * f2.y + g3.x * f3.x + g3.y * f3.y;
      }
    }
  }
  reduce16f(a, m);
  if (lane == 0) {
    const float b = bias ? bias[j] : 0.0f;
#pragma unroll
    for (int i = 0; i < MAX_M; ++i) {
      if (i < m) y[(size_t)i * n + j] = a[i] + b;
    }
  }
}

// bf16 -> f16 in place (both are 2 bytes); refiner weights come as bf16 and the small-m
// kernel reads f16.
__global__ void bf16_to_f16_kernel(const unsigned short* __restrict__ in,
                                   unsigned short* __restrict__ out, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const __hip_bfloat16 b = *reinterpret_cast<const __hip_bfloat16*>(in + i);
  out[i] = __half_as_ushort(__float2half(__bfloat162float(b)));
}

extern "C" int hip_bf16_to_f16(const void* src, void* dst, long long n) {
  const int block = 256;
  const long long blocks = (n + block - 1) / block;
  bf16_to_f16_kernel<<<(unsigned)blocks, block>>>((const unsigned short*)src,
                                                  (unsigned short*)dst, n);
  return (int)hipGetLastError();
}

extern "C" int hip_gemm_i8_small_m(const void* q, const void* w, void* acc, int m, int n,
                                   int k) {
  if (m > MAX_M) return -1;
  const dim3 grid((n + ROWS - 1) / ROWS);
  gemm_i8_small_m_kernel<<<grid, ROWS * LANES>>>((const int8_t*)q, (const int8_t*)w,
                                                 (int*)acc, m, n, k);
  return (int)hipGetLastError();
}

extern "C" int hip_gemm_f16_small_m(const void* x, const void* w, const void* bias, void* y,
                                    int m, int n, int k) {
  if (m > MAX_M) return -1;
  const dim3 grid((n + ROWS - 1) / ROWS);
  gemm_f16_small_m_kernel<<<grid, ROWS * LANES>>>((const __half*)x, (const __half*)w,
                                                  (const float*)bias, (float*)y, m, n, k);
  return (int)hipGetLastError();
}
