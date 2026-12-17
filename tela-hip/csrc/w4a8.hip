//! Asymmetric W4A8 weights -> plain int8 (per-row scale), matching ComfyUI's own bridge:
//! `dequant_float = codebook[code] * s_channel[n] * s_rel[n, k/group]`, then re-quantize
//! per output row with `scale = max|row| / 127` (round-half-to-even).
//!
//! Packing: `weight` is `[N, K/2]` int8 where the low nibble is the even K index and the
//! high nibble the odd one (unsigned 0..15). `s_rel` is float8_e4m3fn.

#include <hip/hip_runtime.h>
#include <cstdint>
#include <hip/hip_bf16.h>

namespace {

__device__ __forceinline__ float e4m3_to_f32(unsigned char b) {
  const int sign = (b >> 7) & 1;
  const int e = (b >> 3) & 0xF;
  const int m = b & 0x7;
  float v;
  if (e == 0) {
    v = (float)m * (1.0f / 8.0f) * 0x1p-6f;
  } else {
    v = (1.0f + (float)m * (1.0f / 8.0f)) * exp2f((float)e - 7.0f);
  }
  return sign ? -v : v;
}

// Dequantize + per-row int8 quantize. One block per output row.
__global__ void w4a8_to_i8_kernel(const int8_t* __restrict__ packed,
                                  const float* __restrict__ codebook,
                                  const float* __restrict__ s_channel,
                                  const unsigned char* __restrict__ s_rel,
                                  int8_t* __restrict__ out, float* __restrict__ out_scale,
                                  int n, int k, int group, int num_groups) {
  const int j = blockIdx.x;
  if (j >= n) return;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  const int8_t* __restrict__ prow = packed + (size_t)j * (k / 2);
  const unsigned char* __restrict__ srow = s_rel + (size_t)j * num_groups;
  const float sc = s_channel[j];

  // codebook lives in shared memory: 16 floats, read once per element.
  __shared__ float cb[16];
  if (tid < 16) cb[tid] = codebook[tid];
  __shared__ float s_max;
  __syncthreads();

  float amax = 0.0f;
  for (int t = tid; t < k; t += nt) {
    const int byte = (unsigned char)prow[t >> 1];
    const int code = (t & 1) ? (byte >> 4) : (byte & 0xF);
    const float v = cb[code] * sc * e4m3_to_f32(srow[t / group]);
    amax = fmaxf(amax, fabsf(v));
  }
  // block max
  __shared__ float red[32];
  const float v0 = amax;
  amax = v0;
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down(amax, off));
  if ((tid & 31) == 0) red[tid >> 5] = amax;
  __syncthreads();
  if (tid < 32) {
    float w = (tid < (nt / 32)) ? red[tid] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) w = fmaxf(w, __shfl_down(w, off));
    if (tid == 0) s_max = w;
  }
  __syncthreads();

  const float scale = fmaxf(s_max, 1e-30f) / 127.0f;
  int8_t* __restrict__ qrow = out + (size_t)j * k;
  for (int t = tid; t < k; t += nt) {
    const int byte = (unsigned char)prow[t >> 1];
    const int code = (t & 1) ? (byte >> 4) : (byte & 0xF);
    const float v = cb[code] * sc * e4m3_to_f32(srow[t / group]);
    float r = rintf(v / scale);
    r = fminf(fmaxf(r, -127.0f), 127.0f);
    qrow[t] = (int8_t)r;
  }
  if (tid == 0) out_scale[j] = scale;
}

// Per-row int8 quantization without any rotation (the plain-weight path).
__global__ void quantize_rows_plain_kernel(const float* __restrict__ x, int8_t* __restrict__ q,
                                           float* __restrict__ sx, int m, int k) {
  const int row = blockIdx.x;
  if (row >= m) return;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  const float* __restrict__ src = x + (size_t)row * k;
  float amax = 0.0f;
  for (int t = tid; t < k; t += nt) amax = fmaxf(amax, fabsf(src[t]));
  __shared__ float red[32];
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down(amax, off));
  if ((tid & 31) == 0) red[tid >> 5] = amax;
  __syncthreads();
  __shared__ float s_max;
  if (tid < 32) {
    float w = (tid < (nt / 32)) ? red[tid] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) w = fmaxf(w, __shfl_down(w, off));
    if (tid == 0) s_max = w;
  }
  __syncthreads();
  const float scale = fmaxf(s_max, 1e-30f) / 127.0f;
  int8_t* __restrict__ dst = q + (size_t)row * k;
  for (int t = tid; t < k; t += nt) {
    float r = rintf(src[t] / scale);
    r = fminf(fmaxf(r, -127.0f), 127.0f);
    dst[t] = (int8_t)r;
  }
  if (tid == 0) sx[row] = scale;
}

// Same, reading bf16 activations (the DiT keeps `h` in bf16 on the device).
__global__ void quantize_rows_plain_bf16_kernel(const __hip_bfloat16* __restrict__ x,
                                                int8_t* __restrict__ q, float* __restrict__ sx,
                                                int m, int k) {
  const int row = blockIdx.x;
  if (row >= m) return;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  const __hip_bfloat16* __restrict__ src = x + (size_t)row * k;
  float amax = 0.0f;
  for (int t = tid; t < k; t += nt) amax = fmaxf(amax, fabsf(__bfloat162float(src[t])));
  __shared__ float red[32];
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down(amax, off));
  if ((tid & 31) == 0) red[tid >> 5] = amax;
  __syncthreads();
  __shared__ float s_max;
  if (tid < 32) {
    float w = (tid < (nt / 32)) ? red[tid] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) w = fmaxf(w, __shfl_down(w, off));
    if (tid == 0) s_max = w;
  }
  __syncthreads();
  const float scale = fmaxf(s_max, 1e-30f) / 127.0f;
  int8_t* __restrict__ dst = q + (size_t)row * k;
  for (int t = tid; t < k; t += nt) {
    float r = rintf(__bfloat162float(src[t]) / scale);
    r = fminf(fmaxf(r, -127.0f), 127.0f);
    dst[t] = (int8_t)r;
  }
  if (tid == 0) sx[row] = scale;
}

}  // namespace

extern "C" int hip_w4a8_to_i8(const void* packed, const void* codebook, const void* s_channel,
                              const void* s_rel, void* out, void* out_scale, int n, int k,
                              int group, int num_groups) {
  w4a8_to_i8_kernel<<<n, 256>>>((const int8_t*)packed, (const float*)codebook,
                                (const float*)s_channel, (const unsigned char*)s_rel,
                                (int8_t*)out, (float*)out_scale, n, k, group, num_groups);
  return (int)hipGetLastError();
}

extern "C" int hip_quantize_rows_plain_bf16(const void* x, void* q, void* sx, int m, int k) {
  quantize_rows_plain_bf16_kernel<<<m, 256>>>((const __hip_bfloat16*)x, (int8_t*)q, (float*)sx, m, k);
  return (int)hipGetLastError();
}

extern "C" int hip_quantize_rows_plain(const float* x, void* q, void* sx, int m, int k) {
  quantize_rows_plain_kernel<<<m, 256>>>(x, (int8_t*)q, (float*)sx, m, k);
  return (int)hipGetLastError();
}
